# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal sidebar RPC bridge, root/child session lifecycle execution, and masthead status bars."""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from loguru import logger
from rich.style import Style
from rich.text import Text
from textual.containers import Horizontal
from textual.widgets import Button, Static

from forersi.agent_runtimes.base_runtime import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.agent_runtimes.usage_store import localize_role_noun
from forersi.config import Config, UiLanguage, WorkflowConfig
from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import (
    call_terminal_rpc,
    list_terminal_panes,
    report_terminal_metadata,
    run_terminal,
    terminal_session_snapshot,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import SessionProgress, format_seconds
from forersi.workflow_runtimes.quota_recovery import (
    effective_quota_auto_resume_enabled,
    spawn_detached_session_resume,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_root_owning_session_dir,
)
from forersi.workflow_runtimes.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agent_team_graph import CoordinatorRefreshModal
from .budget_modal import BudgetHarnessModal
from .detail_widgets import display_cell_len, format_action_button
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
    translate,
)
from .pause_recovery import (
    PauseAlertTarget,
    build_pause_bar_spec,
    format_global_alert_metadata,
)
from .session_snapshot import load_off_view_budget_context
from .subworkflow_sessions import (
    InnerSessionSummary,
    NodeInnerSession,
    format_inner_session_catalog_token,
)
from .team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
)

__all__ = [
    "SidebarControlTuple",
    "build_budget_settings_modal",
    "build_coordinator_refresh_modal",
    "consume_sidebar_request_file",
    "find_rotatable_coordinator_member",
    "focus_team_member_pane",
    "format_sidebar_workflow_status",
    "publish_sidebar_resume_metadata",
    "query_terminal_viewer_active",
    "render_masthead_cost_badge",
    "render_masthead_session_status",
    "render_pause_action_bar",
    "resolve_inner_target_directory",
    "resolve_viewed_inner_session_name",
    "resume_child_session",
    "resume_root_session",
    "terminate_root_session",
    "write_coordinator_rotate_request",
]

type SidebarControlTuple = tuple[bool, bool, bool, str, str, str, str, str, str]


# -------------------------------------------------------------------------
# Read-only inner session target resolution and quota auto-resume lookup
# -------------------------------------------------------------------------


def resolve_inner_target_directory(
    session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
    node_inner_sessions: Mapping[str, Sequence[NodeInnerSession]],
    session_name: str,
) -> tuple[Path, str | None] | None:
    """Resolve a verified subworkflow or inner session directory and its parent node ID by name."""
    cleaned = session_name.strip()
    if not cleaned:
        return None
    for entry in root_inner_sessions:
        if entry.name == cleaned and entry.directory.is_dir():
            return (entry.directory, entry.primary_node_id)
    sub_root = (session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    for ns_cid, ns_list in node_inner_sessions.items():
        for ns in ns_list:
            if ns.name == cleaned:
                if ns.directory is not None and ns.directory.is_dir():
                    return (ns.directory.resolve(), ns_cid)
                for base in (sub_root, session_directory.parent):
                    candidate = (base / cleaned).resolve()
                    if candidate.is_dir() and candidate != session_directory:
                        return (candidate, ns_cid)
    nested_direct = (sub_root / cleaned).resolve()
    if nested_direct.is_dir() and nested_direct != session_directory:
        return (nested_direct, None)
    return None


def resolve_viewed_inner_session_name(
    root_session_directory: Path,
    viewed_session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
) -> str:
    """Map `viewed_session_directory` onto the canonical `forersi_inner_catalog` entry name.

    Returns `''` when viewing `root_session_directory`, matches exact or enclosing `entry.directory`
    in `root_inner_sessions` (covering nested drill-downs under a managed inner session), and falls
    back to `viewed_session_directory.name` before the first catalog poll settles.
    """
    root_resolved = root_session_directory.resolve()
    viewed_resolved = viewed_session_directory.resolve()
    if viewed_resolved == root_resolved:
        return ""
    for entry in root_inner_sessions:
        if entry.directory.resolve() == viewed_resolved:
            return entry.name
    for entry in root_inner_sessions:
        entry_resolved = entry.directory.resolve()
        if entry_resolved != root_resolved and viewed_resolved.is_relative_to(entry_resolved):
            return entry.name
    return viewed_resolved.name


def format_sidebar_workflow_status(
    *,
    workflow_state: WorkflowState | None,
    task_stop: TaskStop | None,
    stopping_mode: str | None,
    pause_diagnostic: PauseDiagnostic | None,
) -> str:
    """Derive the canonical root workflow lifecycle token displayed in the left terminal sidebar."""
    if stopping_mode == "finish":
        return "stopping"
    if workflow_state == WorkflowState.RUNNING and task_stop is None:
        return "pausing" if stopping_mode == "pause" else "running"
    if pause_diagnostic is not None:
        return pause_diagnostic.sidebar_token
    if workflow_state == WorkflowState.STOPPED:
        return "paused"
    if workflow_state == WorkflowState.COMPLETED:
        return "completed"
    if workflow_state == WorkflowState.FAILED:
        return "failed"
    if workflow_state == WorkflowState.INTERRUPTED:
        return "interrupted"
    return ""


def find_rotatable_coordinator_member(
    team_snapshot: AgentTeamSnapshot,
    *,
    show_live_progress: bool,
) -> AgentMemberSnapshot | None:
    """Return a live idle `Coordinator` member flagged with `rotation_recommended`, if any."""
    if not show_live_progress:
        return None
    for member in team_snapshot.members:
        if (
            member.workgroup == "global"
            and member.role == "Coordinator"
            and member.rotation_recommended
            and member.state
            not in ({"running", "queued"} | PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
        ):
            return member
    return None


def _effective_session_auto_resume(
    root_session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
    target_directory: Path,
) -> bool:
    """Return effective `auto_resume_on_quota_reset` for `target_directory`, including outer RSI inheritance."""
    resolved_target = target_directory.resolve()
    root_auto = effective_quota_auto_resume_enabled(root_session_directory)
    if resolved_target == root_session_directory.resolve():
        return root_auto
    is_managed_child = any(
        entry.managed and entry.directory.resolve() == resolved_target
        for entry in root_inner_sessions
    )
    return effective_quota_auto_resume_enabled(
        resolved_target,
        fallback_enabled=root_auto and is_managed_child,
    )


# -------------------------------------------------------------------------
# Herdr terminal RPC, request-file consumption, and sidebar metadata sync
# -------------------------------------------------------------------------


async def _resolve_progress_pane_id(herdr_session: str) -> str:
    """Return `HERDR_PANE_ID`, falling back to `forersi.work-progress` lookup via `pane.list`."""
    if env_pane := (os.environ.get("HERDR_PANE_ID") or "").strip():
        return env_pane
    panes = await list_terminal_panes(herdr_session)
    for pane in panes or ():
        pane_id = str(pane.get("pane_id") or "").strip()
        if not pane_id:
            continue
        if pane.get("managed_key") == Config.WORK_PROGRESS_PANE_KEY:
            return pane_id
        tokens = pane.get("tokens")
        if isinstance(tokens, Mapping) and tokens.get("forersi_view") == "progress":
            return pane_id
    return ""


async def focus_team_member_pane(
    root_session_directory: Path,
    *,
    is_root_view: bool,
    viewed_session_directory: Path,
    workgroup: str,
    agent: str,
    root_inner_sessions: Sequence[InnerSessionSummary] = (),
    explicit_inner_session: str = "",
    fallback_agents: Sequence[str] = (),
) -> bool:
    """Focus `(workgroup, agent)`'s live or dormant terminal pane via Herdr RPC when present."""
    term_session = active_terminal_session_name(root_session_directory.name)
    sub_clean = explicit_inner_session.strip()
    if sub_clean:
        target_session_dir = (
            (viewed_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / sub_clean).resolve()
            if not is_root_view
            else (
                resolve_inner_target_directory(
                    root_session_directory,
                    root_inner_sessions,
                    {},
                    sub_clean,
                )
                or ((root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / sub_clean).resolve(), None)
            )[0]
        )
        viewed_inner = resolve_viewed_inner_session_name(
            root_session_directory,
            target_session_dir,
            root_inner_sessions,
        )
    elif is_root_view:
        viewed_inner = ""
    else:
        viewed_inner = resolve_viewed_inner_session_name(
            root_session_directory,
            viewed_session_directory,
            root_inner_sessions,
        )
    snapshot = await terminal_session_snapshot(term_session)
    if not isinstance(snapshot, Mapping):
        return False
    panes = snapshot.get("panes")
    if not isinstance(panes, list):
        return False
    candidate_agents = (agent, *reversed(tuple(fallback_agents)))
    parsed_panes: list[tuple[str, dict[str, str]]] = []
    for raw_pane in panes:
        if not isinstance(raw_pane, Mapping):
            continue
        pane_id = str(raw_pane.get("pane_id") or "").strip()
        raw_tokens = raw_pane.get("tokens")
        if not pane_id or not isinstance(raw_tokens, list):
            continue
        tok_map = {
            str(pair[0]): str(pair[1])
            for pair in raw_tokens
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        }
        parsed_panes.append((pane_id, tok_map))

    for cand_agent in dict.fromkeys(a for a in candidate_agents if a):
        for pane_id, tok_map in parsed_panes:
            if (
                tok_map.get("forersi_group") == workgroup
                and tok_map.get("forersi_member") == cand_agent
                and tok_map.get("forersi_inner_session", "") == viewed_inner
            ):
                focused = await call_terminal_rpc(term_session, "pane.focus", {"pane_id": pane_id})
                if focused is None:
                    with suppress(OSError, subprocess.CalledProcessError):
                        await run_terminal(
                            ["pane", "focus", pane_id],
                            term_session,
                            capture_output=True,
                        )
                return True
    return False


async def query_terminal_viewer_active(root_session_directory: Path) -> bool | None:
    """Query `herdr.sock` `session.snapshot` to detect whether an attached client views this pane."""
    if not inside_forersi_pane():
        return None
    herdr_session = active_terminal_session_name(root_session_directory.name)
    herdr_pane = await _resolve_progress_pane_id(herdr_session)
    if not herdr_pane:
        return None
    with suppress(OSError, subprocess.SubprocessError, ValueError):
        res = await call_terminal_rpc(herdr_session, "session.snapshot")
        if isinstance(res, dict) and isinstance(snap := res.get("snapshot"), dict):
            clients = snap.get("attached_clients")
            attached = int(clients) > 0 if isinstance(clients, int) else True
            viewed = snap.get("viewed_pane_ids")
            pane_visible = (not isinstance(viewed, list)) or (herdr_pane in viewed)
            return attached and pane_visible
    return None


def consume_sidebar_request_file(request_path: Path) -> str:
    """Atomically read and unlink a one-shot sidebar request file, returning stripped text or `''`."""
    if not request_path.is_file():
        return ""
    try:
        return request_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    finally:
        request_path.unlink(missing_ok=True)


async def publish_sidebar_resume_metadata(
    root_session_directory: Path,
    *,
    can_resume: bool,
    can_pause: bool,
    can_finish: bool,
    workflow_status: str,
    budget_attention: str,
    alert_target: PauseAlertTarget | None,
    language: UiLanguage,
    viewed_inner: str,
    inner_sessions: Sequence[InnerSessionSummary],
    prior_controls: SidebarControlTuple | None,
) -> SidebarControlTuple | None:
    """Publish root workflow status, cross-page global alerts, nested catalog, and control tokens."""
    alert_kind, alert_text = format_global_alert_metadata(alert_target, language=language)
    catalog = format_inner_session_catalog_token(inner_sessions)
    controls: SidebarControlTuple = (
        can_resume,
        can_pause,
        can_finish,
        workflow_status,
        budget_attention,
        alert_kind,
        alert_text,
        viewed_inner,
        catalog,
    )
    if controls == prior_controls:
        return prior_controls
    if not inside_forersi_pane():
        return prior_controls
    herdr_session = active_terminal_session_name(root_session_directory.name)
    herdr_pane = await _resolve_progress_pane_id(herdr_session)
    if not herdr_pane:
        return prior_controls
    resolved_root = str(root_session_directory.resolve())
    try:
        await report_terminal_metadata(
            herdr_session,
            "pane",
            herdr_pane,
            {
                "forersi_view": "progress",
                "forersi_session_dir": resolved_root,
                "forersi_root_session_dir": resolved_root,
                "forersi_viewed_inner_session": viewed_inner,
                "forersi_inner_catalog": catalog,
                "forersi_workflow_status": workflow_status,
                "forersi_budget_attention": budget_attention,
                "forersi_alert_kind": alert_kind,
                "forersi_alert_text": alert_text,
                "forersi_can_resume": "1" if can_resume else "0",
                "forersi_can_pause": "1" if can_pause else "0",
                "forersi_can_finish": "1" if can_finish else "0",
            },
        )
        return controls
    except (OSError, subprocess.CalledProcessError) as error:
        logger.debug("Skipping sidebar resume metadata sync: {}", error)
        return prior_controls


# -------------------------------------------------------------------------
# Root and child session resume and stop execution
# -------------------------------------------------------------------------


async def resume_child_session(target_directory: Path) -> bool:
    """Resume a standalone non-root inner session via `resume.request` (SSH/standby) or detached subprocess."""
    resolved_target = target_directory.resolve()
    if resolve_enclosing_parent_session_dir(resolved_target) is not None:
        return False
    child_record = await asyncio.to_thread(WorkflowRunner.read_workflow_session, resolved_target)
    if child_record is not None and child_record.get("state") == WorkflowState.RUNNING.value:
        return False
    if child_record is not None and (
        child_record.get("remote_ssh_target") or child_record.get("standby_live")
    ):
        await asyncio.to_thread(
            write_private_text,
            WorkflowRunner.resume_request_path(resolved_target),
            "resume\n",
        )
    else:
        await asyncio.to_thread(
            spawn_detached_session_resume,
            resolved_target.name,
            resolved_target.parent,
        )
    return True


async def resume_root_session(
    root_session_directory: Path,
    *,
    root_standby_live: bool,
) -> float:
    """Resume the root session via standby/SSH `resume.request` or `start_interactive_host`; return refresh delay."""
    existing_record = WorkflowRunner.read_workflow_session(root_session_directory)
    if root_standby_live or (
        existing_record is not None and bool(existing_record.get("remote_ssh_target"))
    ):
        write_private_text(WorkflowRunner.resume_request_path(root_session_directory), "resume\n")
        return 0.3

    from forersi.cli.parser import parse_args
    from forersi.sessions.host import start_interactive_host
    from forersi.sessions.manager import session_startup

    session_name = root_session_directory.name
    workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or "w1"
    output_dir = root_session_directory.parent
    host_args = ["--session", session_name, "--output-dir", str(output_dir)]
    config = parse_args(["resume", *host_args])
    config.output_dir = output_dir
    record = WorkflowRunner.session_record_path(output_dir, session_name)
    with session_startup(session_name):
        current = WorkflowRunner.read_workflow_session(root_session_directory)
        if current is not None and current.get("state") == WorkflowState.RUNNING.value:
            return 0.1
        if current is not None and (
            current.get("standby_live") or current.get("remote_ssh_target")
        ):
            write_private_text(
                WorkflowRunner.resume_request_path(root_session_directory), "resume\n"
            )
            return 0.3
        await start_interactive_host(
            config,
            record,
            workspace_id,
            host_args,
            mode="resume",
        )
    return 0.3


async def terminate_root_session(
    root_session_directory: Path,
    *,
    root_workflow_state: WorkflowState | None,
    root_standby_live: bool,
) -> None:
    """Signal a live/SSH root host to finish, or finalize a paused session stop directly on disk."""
    existing_record = WorkflowRunner.read_workflow_session(root_session_directory)
    if (
        root_workflow_state == WorkflowState.RUNNING
        or root_standby_live
        or (existing_record is not None and bool(existing_record.get("remote_ssh_target")))
    ):
        write_private_text(WorkflowRunner.stop_request_path(root_session_directory), "finish\n")
        return
    wf_cls = WorkflowRunner.resolve_saved_workflow_class(root_session_directory)
    await wf_cls.finalize_paused_session_stop(root_session_directory, "Stopped from UI")


async def build_budget_settings_modal(
    *,
    active_target: Path,
    viewed_session_directory: Path,
    root_session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
    language: UiLanguage,
    viewed_usage_summary: SessionUsageSummary,
    viewed_workflow_state: WorkflowState | None,
    viewed_pause_diag: PauseDiagnostic | None,
    viewed_live_progress: bool,
    team_snapshot: AgentTeamSnapshot,
    root_auto_resume: bool = False,
) -> BudgetHarnessModal:
    """Construct `BudgetHarnessModal` for `active_target`, loading off-view session state when needed."""
    resolved_target = resolve_root_owning_session_dir(active_target)
    if resolved_target == viewed_session_directory.resolve():
        target_usage = viewed_usage_summary
        target_state = viewed_workflow_state
        target_diag = viewed_pause_diag
        target_notices = team_snapshot.quota_notices if viewed_live_progress else ()
    else:
        target_auto_resume = await asyncio.to_thread(
            _effective_session_auto_resume,
            root_session_directory,
            root_inner_sessions,
            resolved_target,
        )
        off_view = await asyncio.to_thread(
            load_off_view_budget_context,
            resolved_target,
            language=language,
            auto_resume_enabled=target_auto_resume,
        )
        target_usage = off_view.usage_summary
        target_state = off_view.workflow_state
        target_diag = off_view.pause_diag
        target_notices = ()
    is_managed_target = any(
        entry.managed and entry.directory.resolve() == resolved_target
        for entry in root_inner_sessions
    )
    return BudgetHarnessModal(
        session_directory=resolved_target,
        root_session_directory=root_session_directory,
        child_session_directories=[s.directory for s in root_inner_sessions if s.actionable],
        fallback_auto_resume=is_managed_target and root_auto_resume,
        output_dir=root_session_directory.parent,
        language=language,
        usage_summary=target_usage,
        workflow_state=target_state,
        pause_diag=target_diag,
        quota_notices=target_notices,
    )


def build_coordinator_refresh_modal(
    coordinator: AgentMemberSnapshot,
    *,
    language: UiLanguage,
) -> CoordinatorRefreshModal:
    """Construct the confirmation modal for an in-place `Coordinator` context rotation."""
    compactions = max(2, coordinator.compaction_events)
    return CoordinatorRefreshModal(
        title_text=translate(
            "Refresh {agent} conversation ({count} compactions)?",
            language,
        ).format(agent=coordinator.agent, count=compactions),
        body_text=translate(
            "Replaces the degraded context window in place while deterministically carrying over all verbatim user prompts, recent visible replies, and live session ledgers.",
            language,
        ),
        confirm_label=translate("Refresh now [R]", language),
        cancel_label=translate("Cancel [Esc]", language),
    )


def write_coordinator_rotate_request(session_directory: Path, agent_name: str) -> None:
    """Write a one-shot request asking the live host to rotate `agent_name` in place."""
    request_file = BaseWorkflow.coordinator_rotate_request_path(session_directory)
    with suppress(OSError):
        request_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(request_file, f"{agent_name}\n")


# -------------------------------------------------------------------------
# `#pause-bar`, `#session-status`, and `#session-cost` masthead renderers
# -------------------------------------------------------------------------


def render_pause_action_bar(
    pause_bar: Horizontal,
    *,
    target: PauseAlertTarget | None,
    language: UiLanguage,
) -> bool:
    """Update `#pause-bar` message and 1-click recovery buttons, stacking to 2 rows when narrow."""
    if target is None:
        pause_bar.display = False
        return False

    diag = target.diagnostic
    spec = build_pause_bar_spec(target, language=language)
    click_meta = {"@click": "app.open_pause_details"} if spec.details_label is not None else None
    message = Text(no_wrap=True)
    message.append(
        f"{diag.glyph} {spec.headline}",
        style=Style(color=diag.accent_color, bold=True, meta=click_meta),
    )
    if spec.detail:
        message.append(spec.detail, style=Style(dim=True, meta=click_meta))
    pause_bar.query_one("#pause-bar-text", Static).update(message)

    avail_cols = max(0, (pause_bar.app.size.width or 120) - 4)
    buttons_width = 0
    button_specs = (
        ("#pause-btn-details", spec.details_label),
        ("#pause-btn-primary", spec.primary_label),
        ("#pause-btn-autoresume", spec.autoresume_label),
        ("#pause-btn-settings", spec.settings_label),
    )
    for selector, raw_label in button_specs:
        btn = pause_bar.query_one(selector, Button)
        if raw_label is not None:
            bracketed = f"[{raw_label}]"
            if str(btn.label) != bracketed:
                btn.label = Text(bracketed)
                btn.refresh(layout=True)
            btn.display = True
            buttons_width += display_cell_len(bracketed) + 3
        else:
            btn.display = False

    if (
        avail_cols > 0
        and avail_cols < buttons_width
        and spec.autoresume_label is not None
        and spec.settings_label is not None
    ):
        pause_bar.query_one("#pause-btn-autoresume", Button).display = False
        buttons_width -= display_cell_len(f"[{spec.autoresume_label}]") + 3

    pause_bar.set_class(avail_cols > 0 and (avail_cols - buttons_width) < 28, "-stacked")
    pause_bar.display = True
    pause_bar.refresh(layout=True)
    return True


def render_masthead_session_status(
    status_widget: Static,
    *,
    show_live_progress: bool,
    team_snapshot: AgentTeamSnapshot,
    session_progress: SessionProgress,
    language: UiLanguage,
) -> None:
    """Render concise live quota, sign-in, and experiment-blocker notices into `#session-status`."""
    segments: list[Text] = []
    details: list[str] = []
    app_width = status_widget.app.size.width or 120
    narrow = app_width < 68
    oauth_pools = getattr(team_snapshot, "oauth_pools", ()) or ()

    def _find_pool(raw_harness: str):
        badge = display_harness_badge(raw_harness)
        for p in oauth_pools:
            if p.harness == raw_harness or display_harness_badge(p.harness) == badge:
                return p
        return None

    if show_live_progress and team_snapshot.quota_notices:
        qn = team_snapshot.quota_notices[0]
        h_badge = display_harness_badge(qn.harness)
        pool = _find_pool(qn.harness)
        eta = f" ({qn.reset_hint})" if qn.reset_hint else ""
        if (
            pool is not None
            and pool.enabled_count >= 2
            and pool.healthy_count > 0
            and not qn.whole_harness
        ):
            q_color = COLOR_GREEN
            eta_raw = qn.reset_hint or pool.earliest_reset_eta
            if narrow:
                q_txt = (
                    f"● {h_badge} {pool.healthy_count}/{pool.enabled_count} 接力"
                    if language == "zh"
                    else f"● {h_badge} {pool.healthy_count}/{pool.enabled_count} relay"
                )
            elif language == "zh":
                eta_clause = f"，约 {eta_raw} 重置" if eta_raw else ""
                q_txt = f"● {h_badge} 池内接力中（{pool.healthy_count}/{pool.enabled_count} 可用{eta_clause}）"
            else:
                eta_clause = f", resets {eta_raw}" if eta_raw else ""
                q_txt = f"● {h_badge} pool relay ({pool.healthy_count}/{pool.enabled_count} active{eta_clause})"
        elif qn.active_fallbacks:
            q_color = COLOR_AMBER
            fb_short = ", ".join(qn.active_fallbacks[:2])
            q_txt = (
                f"⚡ {h_badge} 额度已满{eta} → {fb_short} 接力中"
                if language == "zh"
                else f"⚡ {h_badge} quota reached{eta} → {fb_short} active"
            )
        else:
            q_color = COLOR_AMBER
            q_txt = (
                f"! {h_badge} 部分额度已满{eta}"
                if language == "zh"
                else f"! {h_badge} partial quota reached{eta}"
            )
        q_seg = Text(no_wrap=True)
        q_seg.append(f"{q_txt} ", style=Style(color=q_color, bold=True))
        if not narrow:
            q_seg.append_text(
                format_action_button(
                    "账号与预算" if language == "zh" else "Accounts",
                    action="app.open_budget_settings",
                    color=COLOR_BLUE if q_color == COLOR_GREEN else COLOR_AMBER,
                )
            )
        segments.append(q_seg)
        details.append(q_txt)
    elif show_live_progress and not narrow:
        relay_pool = next(
            (
                p
                for p in oauth_pools
                if p.enabled_count >= 2 and p.cooling_count > 0 and p.healthy_count > 0
            ),
            None,
        )
        if relay_pool is not None:
            h_badge = display_harness_badge(relay_pool.harness)
            eta_raw = relay_pool.earliest_reset_eta
            if language == "zh":
                eta_clause = f"，约 {eta_raw} 重置" if eta_raw else ""
                q_txt = f"● {h_badge} 池内接力中（{relay_pool.healthy_count}/{relay_pool.enabled_count} 可用{eta_clause}）"
            else:
                eta_clause = f", resets {eta_raw}" if eta_raw else ""
                q_txt = f"● {h_badge} pool relay ({relay_pool.healthy_count}/{relay_pool.enabled_count} active{eta_clause})"
            q_seg = Text(no_wrap=True)
            q_seg.append(f"{q_txt} ", style=Style(color=COLOR_GREEN))
            q_seg.append_text(
                format_action_button(
                    "账号与预算" if language == "zh" else "Accounts",
                    action="app.open_budget_settings",
                )
            )
            segments.append(q_seg)
            details.append(q_txt)

    if show_live_progress and team_snapshot.auth_required_harnesses:
        harnesses_text = ", ".join(team_snapshot.auth_required_harnesses)
        auth_label = translate("Sign in required ({harnesses})", language).format(
            harnesses=harnesses_text
        )
        segments.append(Text(f"! {auth_label}", style=f"bold {COLOR_AMBER}"))
        details.append(auth_label)

    if show_live_progress and session_progress.experiment_blocker:
        title = translate("Experiment team blocked", language)
        reason = " ".join(session_progress.experiment_blocker.split())
        short_reason = reason if len(reason) <= 44 else f"{reason[:41]}..."
        segments.append(Text.assemble((title + ": ", f"bold {COLOR_LAVENDER}"), short_reason))
        details.append(f"{title}: {session_progress.experiment_blocker}")

    line = Text(no_wrap=True)
    for index, part in enumerate(segments):
        if index:
            line.append("   ", style="dim")
        line.append_text(part)
    status_widget.update(line)
    status_widget.tooltip = Text("\n\n".join(details)) if details else None


def render_masthead_cost_badge(
    badge_widget: Static,
    *,
    usage_summary: SessionUsageSummary,
    task_budgets: TaskBudgets,
    language: UiLanguage,
) -> None:
    """Render the clickable `#session-cost` pill (cost/tokens + active runtime/time budget) in `#masthead`."""
    tot = usage_summary.total
    active_sec = float(usage_summary.active_seconds or 0.0)
    has_token_or_cost_cap = (
        task_budgets.cost_budget is not None or task_budgets.token_budget is not None
    )
    has_runtime_or_time_cap = active_sec >= 1.0 or task_budgets.time_budget is not None
    if (
        tot.total_tokens <= 0
        and usage_summary.experiment_seconds <= 0
        and not has_token_or_cost_cap
        and not has_runtime_or_time_cap
    ):
        badge_widget.display = False
        return
    badge_widget.display = True
    avail_cols = getattr(badge_widget.app.size, "width", 0) or 120
    is_narrow_bar = 0 < avail_cols < 62
    show_caps = avail_cols >= 88
    click = {"@click": "app.show_cost"}
    badge = Text(no_wrap=True)
    badge.append("[", Style(color=COLOR_BLUE, dim=True, meta=click))
    wrote_primary = False
    if tot.has_cost or task_budgets.cost_budget is not None:
        if is_narrow_bar and tot.cost_usd >= 100.0:
            prefix = "~$" if usage_summary.unpriced_models else "$"
            cost_str = f"{prefix}{round(tot.cost_usd):,}"
        else:
            cost_str = format_usd(tot.cost_usd, partial=bool(usage_summary.unpriced_models))
        badge.append(cost_str, Style(color=COLOR_GREEN, bold=True, meta=click))
        if show_caps and task_budgets.cost_budget is not None:
            badge.append(
                f" / {format_usd(task_budgets.cost_budget)}",
                Style(dim=True, meta=click),
            )
        wrote_primary = True
    elif tot.total_tokens > 0 or task_budgets.token_budget is not None:
        tok_text = format_token_count(tot.total_tokens)
        if show_caps and task_budgets.token_budget is not None:
            tok_text = f"{tok_text} / {format_token_count(task_budgets.token_budget)}"
        tok_lbl = (
            tok_text if is_narrow_bar else translate("{tokens} tok", language).format(tokens=tok_text)
        )
        badge.append(
            tok_lbl,
            Style(color=COLOR_SKY, bold=True, meta=click),
        )
        wrote_primary = True
    elif not has_runtime_or_time_cap:
        comp_lbl = (
            format_seconds(usage_summary.experiment_seconds)
            if is_narrow_bar
            else f"{translate('Experiment compute', language)} {format_seconds(usage_summary.experiment_seconds)}"
        )
        badge.append(comp_lbl, Style(color=COLOR_AMBER, meta=click))
        wrote_primary = True

    if has_runtime_or_time_cap and not (is_narrow_bar and wrote_primary):
        if wrote_primary:
            badge.append("  ", Style(dim=True, meta=click))
        badge.append(
            format_seconds(round(active_sec)),
            Style(color=COLOR_SKY, bold=True, meta=click),
        )
        if show_caps and task_budgets.time_budget is not None:
            badge.append(
                f" / {format_seconds(round(task_budgets.time_budget))}",
                Style(dim=True, meta=click),
            )
    badge.append("]", Style(color=COLOR_BLUE, dim=True, meta=click))
    badge_widget.update(badge)

    tooltip_lines = [translate("Click for cost & usage details", language)]
    if usage_summary.by_role:
        role_parts = ", ".join(
            f"{localize_role_noun(role, language)} {format_token_count(u.total_tokens)}"
            + (f" ({format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)})" if u.has_cost else "")
            for role, u in usage_summary.by_role.items()
        )
        tooltip_lines.append(role_parts)
    badge_widget.tooltip = Text("\n".join(tooltip_lines))
