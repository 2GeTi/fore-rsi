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
from typing import ClassVar

from loguru import logger
from rich.style import Style
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.screen import ModalScreen
from textual.widgets import Button, Static, Tab, Tabs

from forersi.agent_runtimes.pane_state import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.usage.store import localize_role_noun, split_member_reference
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import Config, UiLanguage, WorkflowConfig
from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
from forersi.ui.tui.work_progress.budget.modal import BudgetHarnessModal
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    DisplayStatus,
    PauseDiagnostic,
    display_harness_badge,
    translate,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    display_cell_len,
    format_action_button,
)
from forersi.ui.tui.work_progress.session.pause_recovery import (
    PauseAlertTarget,
    build_pause_bar_spec,
    format_global_alert_metadata,
)
from forersi.ui.tui.work_progress.session.snapshot import load_off_view_budget_context
from forersi.ui.tui.work_progress.session.subworkflows import (
    InnerSessionSummary,
    NodeInnerSession,
    format_inner_session_catalog_token,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    format_oauth_pool_family_counts,
)
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import (
    call_terminal_rpc,
    list_terminal_panes,
    report_terminal_metadata,
    run_terminal,
    terminal_session_snapshot,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    SessionProgress,
    format_seconds,
)
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    spawn_detached_session_resume,
)
from forersi.workflow_runtimes.runtime.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_root_owning_session_dir,
)
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "CoordinatorRefreshModal",
    "MastheadTabLabelsSig",
    "SidebarControlTuple",
    "available_masthead_cost_columns",
    "build_budget_settings_modal",
    "build_coordinator_refresh_modal",
    "consume_sidebar_request_file",
    "find_rotatable_coordinator_member",
    "focus_exploration_item_pane",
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
    "sync_masthead_tab_labels",
    "terminate_root_session",
    "write_coordinator_rotate_request",
]

type SidebarControlTuple = tuple[bool, bool, bool, str, str, str, str, str, str]
type MastheadTabLabelsSig = tuple[UiLanguage, str, bool, bool, bool, bool]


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
                or (
                    (
                        root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / sub_clean
                    ).resolve(),
                    None,
                )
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
    candidate_agents = tuple(
        dict.fromkeys(a for a in (agent, *reversed(tuple(fallback_agents))) if a)
    )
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

    matched_pane_id = ""
    for cand_agent in candidate_agents:
        for pane_id, tok_map in parsed_panes:
            if (
                tok_map.get("forersi_group") == workgroup
                and tok_map.get("forersi_member") == cand_agent
                and tok_map.get("forersi_inner_session", "") == viewed_inner
            ):
                matched_pane_id = pane_id
                break
        if matched_pane_id:
            break
    if not matched_pane_id and is_root_view and not sub_clean:
        for cand_agent in candidate_agents:
            for pane_id, tok_map in parsed_panes:
                if (
                    tok_map.get("forersi_group") == workgroup
                    and tok_map.get("forersi_member") == cand_agent
                    and tok_map.get("forersi_inner_session", "").startswith("sidecar-")
                ):
                    matched_pane_id = pane_id
                    break
            if matched_pane_id:
                break
    if matched_pane_id:
        focused = await call_terminal_rpc(term_session, "pane.focus", {"pane_id": matched_pane_id})
        if focused is None:
            with suppress(OSError, subprocess.CalledProcessError):
                await run_terminal(
                    ["pane", "focus", matched_pane_id],
                    term_session,
                    capture_output=True,
                )
        return True
    return False


async def focus_exploration_item_pane(
    root_session_directory: Path,
    *,
    is_root_view: bool,
    viewed_session_directory: Path,
    item: ExplorationItem,
    status: DisplayStatus,
    show_live_progress: bool,
    team_snapshot: AgentTeamSnapshot,
    root_inner_sessions: Sequence[InnerSessionSummary] = (),
) -> bool:
    """Focus the live terminal pane working on an active `ExplorationItem`, if present."""
    has_live_bound_member = item.exploration_id is not None and any(
        item.exploration_id in m.item_ids and m.state in ("running", "queued")
        for m in team_snapshot.members
    )
    if (
        item.exploration_id is None
        or item.reused_from
        or item.branch_stop_reason
        or not show_live_progress
        or (
            status not in ACTIVE_STATUSES
            and status != "queued_for_experiment"
            and not has_live_bound_member
        )
    ):
        return False
    eid = item.exploration_id
    best_target: tuple[int, str, str, tuple[str, ...]] | None = None
    for member in team_snapshot.members:
        if eid not in member.item_ids or member.state in TERMINAL_PANE_STATES:
            continue
        rank = 0 if member.state in ("running", "queued") else 1
        cand = (rank, member.workgroup, member.agent, member.prior_agents)
        if best_target is None or cand[0] < best_target[0]:
            best_target = cand
    target_fallbacks: tuple[str, ...] = ()
    if best_target is not None:
        target_wg, target_agent, target_fallbacks = (
            best_target[1],
            best_target[2],
            best_target[3],
        )
    else:
        wg_hint, bare_author = split_member_reference(item.explorer_name)
        if not bare_author:
            return False
        target_wg = item.workgroup_name or wg_hint or "explorers"
        target_agent = bare_author
    return await focus_team_member_pane(
        root_session_directory,
        is_root_view=is_root_view,
        viewed_session_directory=viewed_session_directory,
        workgroup=target_wg,
        agent=target_agent,
        root_inner_sessions=root_inner_sessions,
        fallback_agents=target_fallbacks,
    )


async def query_terminal_viewer_active(root_session_directory: Path) -> bool | None:
    """Query `session.snapshot` across POSIX RPC and Windows CLI to detect active viewers."""
    if not inside_forersi_pane():
        return None
    herdr_session = active_terminal_session_name(root_session_directory.name)
    herdr_pane = await _resolve_progress_pane_id(herdr_session)
    if not herdr_pane:
        return None
    with suppress(OSError, subprocess.SubprocessError, ValueError):
        snap = await terminal_session_snapshot(herdr_session)
        if isinstance(snap, dict):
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


async def resume_child_session(
    target_directory: Path,
    *,
    preserve_pause_at_cost: bool = False,
) -> bool:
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
        payload = "resume_preserve_pause\n" if preserve_pause_at_cost else "resume\n"
        await asyncio.to_thread(
            write_private_text,
            WorkflowRunner.resume_request_path(resolved_target),
            payload,
        )
    else:
        await asyncio.to_thread(
            spawn_detached_session_resume,
            resolved_target.name,
            resolved_target.parent,
            preserve_pause_at_cost=preserve_pause_at_cost,
        )
    return True


async def resume_root_session(
    root_session_directory: Path,
    *,
    root_standby_live: bool,
    preserve_pause_at_cost: bool = False,
) -> float:
    """Resume the root session via standby/SSH `resume.request` or `start_interactive_host`; return refresh delay."""
    existing_record = WorkflowRunner.read_workflow_session(root_session_directory)
    payload = "resume_preserve_pause\n" if preserve_pause_at_cost else "resume\n"
    if root_standby_live or (
        existing_record is not None and bool(existing_record.get("remote_ssh_target"))
    ):
        write_private_text(WorkflowRunner.resume_request_path(root_session_directory), payload)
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
            write_private_text(WorkflowRunner.resume_request_path(root_session_directory), payload)
            return 0.3
        await start_interactive_host(
            config,
            record,
            workspace_id,
            host_args,
            mode="resume",
            preserve_pause_at_cost=preserve_pause_at_cost,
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
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        resolve_effective_session_budget_and_usage,
    )

    effective_budget = await asyncio.to_thread(
        lambda: resolve_effective_session_budget_and_usage(
            resolved_target,
            own_usage=target_usage,
        )
    )
    return BudgetHarnessModal(
        session_directory=resolved_target,
        root_session_directory=root_session_directory,
        child_session_directories=[s.directory for s in root_inner_sessions if s.actionable],
        fallback_auto_resume=is_managed_target and root_auto_resume,
        output_dir=root_session_directory.parent,
        language=language,
        usage_summary=target_usage,
        effective_budget=effective_budget,
        workflow_state=target_state,
        pause_diag=target_diag,
        quota_notices=target_notices,
    )


class CoordinatorRefreshModal(ModalScreen[bool]):
    """Lightweight user-confirmation dialog for in-place lossless `Coordinator` session refresh."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
        Binding("enter,r", "confirm", show=False),
    ]

    CSS = """
    CoordinatorRefreshModal {
        align: center middle;
        background: $background 78%;
        #coord-refresh-dialog {
            width: 72;
            max-width: 94%;
            height: auto;
            background: $background;
            color: $text;
            border: round #c27803;
            padding: 1 2;
        }
        #coord-refresh-title {
            text-style: bold;
            margin-bottom: 1;
        }
        #coord-refresh-body {
            margin-bottom: 1;
        }
        #coord-refresh-actions {
            height: 1;
            align-horizontal: right;
        }
        #coord-refresh-actions > Button {
            height: 1;
            min-height: 1;
            width: auto;
            min-width: 0;
            margin-left: 1;
            padding: 0;
            border: none !important;
            tint: transparent;
            text-style: bold;
        }
        #coord-refresh-confirm {
            padding: 0 1;
            background: #2563eb !important;
            color: #ffffff !important;
        }
        #coord-refresh-confirm:hover, #coord-refresh-confirm:focus {
            background: #1d4ed8 !important;
            color: #ffffff !important;
        }
        #coord-refresh-cancel {
            background: $background !important;
            color: $text-muted !important;
        }
        #coord-refresh-cancel:hover, #coord-refresh-cancel:focus {
            background: $background !important;
            color: $text !important;
        }
    }
    """

    def __init__(
        self,
        *,
        title_text: str,
        body_text: str,
        confirm_label: str,
        cancel_label: str,
    ) -> None:
        """Bind localized dialog strings for operator confirmation."""
        super().__init__()
        self.title_text = title_text
        self.body_text = body_text
        self.confirm_label = confirm_label
        self.cancel_label = cancel_label

    def compose(self) -> ComposeResult:
        """Compose title, Class-1 carry-over explanation, and Confirm / Cancel buttons."""
        cancel_clean = self.cancel_label.strip()
        if not (cancel_clean.startswith("[") and cancel_clean.endswith("]")):
            cancel_clean = f"[{cancel_clean}]"
        with Vertical(id="coord-refresh-dialog"):
            yield Static(self.title_text, id="coord-refresh-title")
            yield Static(self.body_text, id="coord-refresh-body")
            with Horizontal(id="coord-refresh-actions"):
                yield Button(Text(cancel_clean), id="coord-refresh-cancel")
                yield Button(Text(self.confirm_label.strip()), id="coord-refresh-confirm")

    @on(Button.Pressed, "#coord-refresh-confirm")
    def action_confirm(self) -> None:
        """Confirm lossless in-place Coordinator rotation."""
        self.dismiss(True)

    @on(Button.Pressed, "#coord-refresh-cancel")
    def action_cancel(self) -> None:
        """Cancel Coordinator rotation without touching the live terminal pane."""
        self.dismiss(False)


def build_coordinator_refresh_modal(
    coordinator: AgentMemberSnapshot,
    *,
    language: UiLanguage,
) -> CoordinatorRefreshModal:
    """Construct the confirmation modal for an in-place `Coordinator` context rotation."""
    if coordinator.compaction_events >= 2:
        title_text = translate(
            "Refresh {agent} conversation ({count} compactions)?",
            language,
        ).format(agent=coordinator.agent, count=coordinator.compaction_events)
    elif coordinator.compaction_events == 1:
        title_text = translate(
            "Refresh {agent} conversation (1 compaction)?",
            language,
        ).format(agent=coordinator.agent)
    else:
        title_text = translate(
            "Refresh {agent} conversation (context ceiling reached)?",
            language,
        ).format(agent=coordinator.agent)
    return CoordinatorRefreshModal(
        title_text=title_text,
        body_text=translate(
            "Replaces the degraded context window in place while deterministically carrying over all verbatim user prompts, recent visible replies, and live session ledgers.",
            language,
        ),
        confirm_label=translate("Refresh now (R)", language),
        cancel_label=translate("Cancel (Esc)", language),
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


def sync_masthead_tab_labels(
    app: Static | Horizontal | Tabs | object,
    *,
    language: UiLanguage,
    base_graph_label: str,
    is_sidecar_view: bool,
    is_checker_report: bool,
    charts_shown: bool,
    prior_sig: MastheadTabLabelsSig | None,
) -> MastheadTabLabelsSig:
    """Synchronize upper/lower tab labels for `language`, sidecar views, and narrow `#masthead` widths."""
    from textual.app import App

    assert isinstance(app, App)
    term_w = app.size.width
    compact_upper = 0 < term_w < 68
    tight_pad = 0 < term_w < 64
    narrow_lower = 0 < term_w < 62
    ultra_narrow_three = 0 < term_w < 56 and charts_shown
    label_sig: MastheadTabLabelsSig = (
        language,
        base_graph_label,
        is_checker_report,
        compact_upper,
        ultra_narrow_three,
        narrow_lower,
    )
    with suppress(NoMatches, WrongType):
        app.query_one("#masthead", Horizontal).styles.padding = (0, 1 if tight_pad else 2)
        for upper_tid in ("exploration-graph-tab", "team-graph-tab", "charts-graph-tab"):
            app.query_one(f"#{upper_tid}", Tab).styles.padding = (0, 1 if tight_pad else 2)
    if label_sig == prior_sig:
        return label_sig
    if compact_upper and language != "zh":
        graph_label = "Steps" if base_graph_label == "Oversight steps" else "Graph"
        team_label = "Team"
        charts_label = "Charts"
    elif ultra_narrow_three and language == "zh":
        graph_label = "巡检" if base_graph_label == "Oversight steps" else "探索"
        team_label = "Agent team"
        charts_label = "曲线"
    elif narrow_lower and not is_sidecar_view:
        graph_label = "Graph"
        team_label = "Agent team" if language == "zh" else "Team"
        charts_label = "Charts"
    else:
        graph_label = base_graph_label
        team_label = "Agent team"
        charts_label = "Progress charts"

    report_label = "Review report" if is_checker_report else "Watchdog report"
    if narrow_lower:
        lower_specs = (
            ("overview-tab", "Overview"),
            ("cost-tab", "Cost"),
            ("shared-tab", "Shared"),
            ("knowledge-tab", "Knowledge" if language == "zh" else "KB"),
            ("proposal-tab", "Plan"),
            ("experiment", "Results"),
            ("watchdog-tab", "Report"),
        )
    else:
        lower_specs = (
            ("overview-tab", "Overview"),
            ("cost-tab", "Cost & usage"),
            ("shared-tab", "Message space"),
            ("knowledge-tab", "Knowledge"),
            ("proposal-tab", "Proposal"),
            ("experiment", "Experiments"),
            ("watchdog-tab", report_label),
        )
    for tab_id, label in (
        ("exploration-graph-tab", graph_label),
        ("team-graph-tab", team_label),
        ("charts-graph-tab", charts_label),
        *lower_specs,
    ):
        app.query_one(f"#{tab_id}", Tab).label = translate(label, language)
    with suppress(NoMatches, WrongType):
        graph_tabs = app.query_one("#graph-tabs", Tabs)
        graph_tabs.call_after_refresh(graph_tabs._highlight_active)
    return label_sig


def available_masthead_cost_columns(
    app_width: int,
    masthead: Horizontal | None,
    tab_widgets: Sequence[Tab],
    status_widget: Static | None,
    *,
    overflow_bar_active: bool = False,
) -> int | None:
    """Compute exact remaining `#masthead` character columns available to `#session-cost`."""
    if app_width <= 0:
        return None
    masthead_pad = (
        masthead.styles.padding.left + masthead.styles.padding.right if masthead is not None else 4
    )
    inner_w = max(8, app_width - masthead_pad)
    tabs_cells = 0
    visible_tabs = 0
    for tab_widget in tab_widgets:
        if tab_widget.display and not tab_widget.has_class("-hidden"):
            visible_tabs += 1
            tab_pad = tab_widget.styles.padding.left + tab_widget.styles.padding.right
            tabs_cells += Text(str(tab_widget.label), no_wrap=True).cell_len + tab_pad
    tabs_cells += visible_tabs
    status_reserve = 0
    if not overflow_bar_active and status_widget is not None:
        st_plain = (
            status_widget.content.plain
            if isinstance(status_widget.content, Text)
            else str(status_widget.content)
        ).strip()
        if st_plain:
            st_pad = status_widget.styles.padding.left + status_widget.styles.padding.right
            full_status = Text(st_plain, no_wrap=True).cell_len + st_pad
            status_reserve = min(full_status, 10) if app_width < 72 else full_status
    return max(6, inner_w - tabs_cells - status_reserve - 2)


def _masthead_inline_status_budget(status_widget: Static) -> int | None:
    """Return free row-1 `#masthead` columns available to `#session-status` without clipping."""
    app = status_widget.app
    total_w = app.size.width
    if total_w <= 0:
        return None
    masthead_pad = 4
    with suppress(NoMatches, WrongType):
        mh = app.query_one("#masthead", Horizontal)
        masthead_pad = mh.styles.padding.left + mh.styles.padding.right
    tabs_cells = 0
    for tab_id in ("exploration-graph-tab", "team-graph-tab", "charts-graph-tab"):
        with suppress(NoMatches, WrongType):
            tab_w = app.query_one(f"#{tab_id}", Tab)
            if tab_w.display and not tab_w.has_class("-hidden"):
                tab_pad = tab_w.styles.padding.left + tab_w.styles.padding.right
                tabs_cells += Text(str(tab_w.label), no_wrap=True).cell_len + tab_pad
    cost_cells = 0
    with suppress(NoMatches, WrongType):
        cost_w = app.query_one("#session-cost", Static)
        if cost_w.display:
            cost_plain = (
                cost_w.content.plain if isinstance(cost_w.content, Text) else str(cost_w.content)
            ).strip()
            if cost_plain:
                cost_pad = cost_w.styles.padding.left + cost_w.styles.padding.right
                cost_cells = min(Text(cost_plain, no_wrap=True).cell_len + cost_pad, 14)
    return max(0, total_w - masthead_pad - tabs_cells - cost_cells - 2)


def render_masthead_session_status(
    status_widget: Static,
    *,
    show_live_progress: bool,
    team_snapshot: AgentTeamSnapshot,
    session_progress: SessionProgress,
    language: UiLanguage,
    overflow_widget: Static | None = None,
) -> bool:
    """Render live quota, sign-in, and blocker notices in `#session-status` or `#session-status-bar`."""
    details: list[str] = []
    tier_segments: tuple[list[Text], list[Text], list[Text]] = ([], [], [])
    oauth_pools = getattr(team_snapshot, "oauth_pools", ()) or ()

    def _find_pool(raw_harness: str):
        badge = display_harness_badge(raw_harness)
        for p in oauth_pools:
            if p.harness == raw_harness or display_harness_badge(p.harness) == badge:
                return p
        return None

    btn_labels = (
        ("账号与预算", "账号与预算", "预算")
        if language == "zh"
        else ("Accounts", "Accounts", "Acct")
    )

    if show_live_progress and team_snapshot.quota_notices:
        qn = team_snapshot.quota_notices[0]
        h_badge = display_harness_badge(qn.harness)
        pool = _find_pool(qn.harness)
        eta = f" ({qn.reset_hint})" if qn.reset_hint else ""
        if (
            pool is not None
            and pool.enabled_count >= 2
            and pool.healthy_count > 0
            and not pool.has_starved_family
            and not qn.whole_harness
        ):
            q_color = COLOR_GREEN
            btn_color = COLOR_BLUE
            eta_raw = qn.reset_hint or pool.earliest_reset_eta
            counts_txt = format_oauth_pool_family_counts(pool)
            min_counts = format_oauth_pool_family_counts(pool, compact=True)
            if language == "zh":
                eta_clause = f"，约 {eta_raw} 重置" if eta_raw else ""
                q_full = f"● {h_badge} 池内接力中（{counts_txt} 可用{eta_clause}）"
                q_med = f"● {h_badge} {counts_txt} 接力"
            else:
                eta_clause = f", resets {eta_raw}" if eta_raw else ""
                q_full = f"● {h_badge} pool relay ({counts_txt} active{eta_clause})"
                q_med = f"● {h_badge} {counts_txt} relay"
            q_min = f"●{h_badge} {min_counts}"
        elif qn.active_fallbacks:
            q_color = COLOR_AMBER
            btn_color = COLOR_AMBER
            fb_short = ", ".join(qn.active_fallbacks[:2])
            fb_first = qn.active_fallbacks[0]
            if pool is not None and pool.enabled_count >= 2 and pool.has_starved_family:
                counts_txt = format_oauth_pool_family_counts(pool)
                if len(pool.family_pools) < 2:
                    counts_txt = (
                        f"{counts_txt} 可用" if language == "zh" else f"{counts_txt} active"
                    )
                pool_clause = f"（{counts_txt}）" if language == "zh" else f" ({counts_txt})"
            else:
                pool_clause = ""
            q_full = (
                f"⚡ {h_badge} 额度已满{pool_clause}{eta} → {fb_short} 接力中"
                if language == "zh"
                else f"⚡ {h_badge} quota reached{pool_clause}{eta} → {fb_short} active"
            )
            q_med = f"⚡ {h_badge}→{fb_first}"
            q_min = f"⚡{h_badge}→{fb_first}"
        else:
            q_color = COLOR_AMBER
            btn_color = COLOR_AMBER
            eta_raw = qn.reset_hint or (pool.earliest_reset_eta if pool is not None else None)
            eta_disp = f" ({eta_raw})" if eta_raw else ""
            if pool is not None and len(pool.family_pools) >= 2:
                counts_txt = format_oauth_pool_family_counts(pool)
                min_counts = format_oauth_pool_family_counts(pool, compact=True)
                q_full = (
                    f"! {h_badge} 部分额度已满（{counts_txt}）{eta_disp}"
                    if language == "zh"
                    else f"! {h_badge} partial quota reached ({counts_txt}){eta_disp}"
                )
                q_med = f"! {h_badge} {counts_txt}"
                q_min = f"!{h_badge} {min_counts}"
            elif pool is not None and pool.enabled_count >= 2 and pool.has_starved_family:
                counts_txt = format_oauth_pool_family_counts(pool)
                q_full = (
                    f"! {h_badge} 额度已满（{counts_txt} 可用）{eta_disp}"
                    if language == "zh"
                    else f"! {h_badge} quota out ({counts_txt} active){eta_disp}"
                )
                q_med = (
                    f"! {h_badge} {counts_txt} 可用"
                    if language == "zh"
                    else f"! {h_badge} {counts_txt}"
                )
                q_min = f"!{h_badge} {counts_txt}"
            else:
                q_full = (
                    f"! {h_badge} 部分额度已满{eta_disp}"
                    if language == "zh"
                    else f"! {h_badge} partial quota reached{eta_disp}"
                )
                q_med = f"! {h_badge} 限流" if language == "zh" else f"! {h_badge} quota"
                q_min = f"!{h_badge}"
        for tier_idx, (q_txt, btn_lbl) in enumerate(
            zip((q_full, q_med, q_min), btn_labels, strict=True)
        ):
            q_seg = Text(no_wrap=True)
            q_seg.append(f"{q_txt} ", style=Style(color=q_color, bold=True))
            if not (q_color == COLOR_GREEN and tier_idx == 2):
                q_seg.append_text(
                    format_action_button(
                        btn_lbl,
                        action="app.open_budget_settings",
                        color=btn_color,
                    )
                )
            tier_segments[tier_idx].append(q_seg)
        details.append(q_full)
    elif show_live_progress:
        starved_pool = next(
            (p for p in oauth_pools if p.enabled_count >= 2 and p.has_starved_family),
            None,
        )
        relay_pool = next(
            (
                p
                for p in oauth_pools
                if p.enabled_count >= 2
                and p.cooling_count > 0
                and p.healthy_count > 0
                and not p.has_starved_family
            ),
            None,
        )
        if starved_pool is not None:
            h_badge = display_harness_badge(starved_pool.harness)
            eta_raw = starved_pool.earliest_reset_eta
            eta_disp = f" ({eta_raw})" if eta_raw else ""
            counts_txt = format_oauth_pool_family_counts(starved_pool)
            min_counts = format_oauth_pool_family_counts(starved_pool, compact=True)
            if len(starved_pool.family_pools) >= 2:
                q_full = (
                    f"! {h_badge} 部分额度已满（{counts_txt}）{eta_disp}"
                    if language == "zh"
                    else f"! {h_badge} partial quota reached ({counts_txt}){eta_disp}"
                )
                q_med = f"! {h_badge} {counts_txt}"
            else:
                q_full = (
                    f"! {h_badge} 额度已满（{counts_txt} 可用）{eta_disp}"
                    if language == "zh"
                    else f"! {h_badge} quota out ({counts_txt} active){eta_disp}"
                )
                q_med = (
                    f"! {h_badge} {counts_txt} 可用"
                    if language == "zh"
                    else f"! {h_badge} {counts_txt}"
                )
            q_min = f"!{h_badge} {min_counts}"
            for tier_idx, (q_txt, btn_lbl) in enumerate(
                zip((q_full, q_med, q_min), btn_labels, strict=True)
            ):
                q_seg = Text(no_wrap=True)
                q_seg.append(f"{q_txt} ", style=Style(color=COLOR_AMBER, bold=True))
                q_seg.append_text(
                    format_action_button(
                        btn_lbl,
                        action="app.open_budget_settings",
                        color=COLOR_AMBER,
                    )
                )
                tier_segments[tier_idx].append(q_seg)
            details.append(q_full)
        elif relay_pool is not None:
            h_badge = display_harness_badge(relay_pool.harness)
            eta_raw = relay_pool.earliest_reset_eta
            counts_txt = format_oauth_pool_family_counts(relay_pool)
            min_counts = format_oauth_pool_family_counts(relay_pool, compact=True)
            if language == "zh":
                eta_clause = f"，约 {eta_raw} 重置" if eta_raw else ""
                q_full = f"● {h_badge} 池内接力中（{counts_txt} 可用{eta_clause}）"
                q_med = f"● {h_badge} {counts_txt} 接力"
            else:
                eta_clause = f", resets {eta_raw}" if eta_raw else ""
                q_full = f"● {h_badge} pool relay ({counts_txt} active{eta_clause})"
                q_med = f"● {h_badge} {counts_txt} relay"
            q_min = f"●{h_badge} {min_counts}"
            for tier_idx, (q_txt, btn_lbl) in enumerate(
                zip((q_full, q_med, q_min), btn_labels, strict=True)
            ):
                q_seg = Text(no_wrap=True)
                q_seg.append(f"{q_txt} ", style=Style(color=COLOR_GREEN))
                if tier_idx < 2:
                    q_seg.append_text(
                        format_action_button(
                            btn_lbl,
                            action="app.open_budget_settings",
                        )
                    )
                tier_segments[tier_idx].append(q_seg)
            details.append(q_full)

    if show_live_progress and team_snapshot.auth_required_harnesses:
        harnesses_full = ", ".join(team_snapshot.auth_required_harnesses)
        harnesses_compact = ",".join(
            "agy" if h == "antigravity" else h for h in team_snapshot.auth_required_harnesses[:2]
        )
        auth_full = translate("Sign in required ({harnesses})", language).format(
            harnesses=harnesses_full
        )
        auth_med = (
            f"需登录({harnesses_compact})" if language == "zh" else f"Sign in ({harnesses_compact})"
        )
        auth_min = (
            f"登录({harnesses_compact})" if language == "zh" else f"Login({harnesses_compact})"
        )
        for tier_idx, a_txt in enumerate((f"! {auth_full}", f"! {auth_med}", f"!{auth_min}")):
            tier_segments[tier_idx].append(Text(a_txt, style=f"bold {COLOR_AMBER}"))
        details.append(auth_full)

    if show_live_progress and session_progress.experiment_blocker:
        title = translate("Experiment team blocked", language)
        reason = " ".join(session_progress.experiment_blocker.split())
        short_reason = reason if len(reason) <= 44 else f"{reason[:41]}..."
        med_reason = reason if len(reason) <= 20 else f"{reason[:17]}..."
        tier_segments[0].append(
            Text.assemble((title + ": ", f"bold {COLOR_LAVENDER}"), short_reason)
        )
        tier_segments[1].append(Text.assemble((title + ": ", f"bold {COLOR_LAVENDER}"), med_reason))
        tier_segments[2].append(Text(title, style=f"bold {COLOR_LAVENDER}"))
        details.append(f"{title}: {session_progress.experiment_blocker}")

    def _join_tier(parts: Sequence[Text], sep: str) -> Text:
        line = Text(no_wrap=True)
        for index, part in enumerate(parts):
            if index:
                line.append(sep, style="dim")
            line.append_text(part)
        return line

    candidates = (
        _join_tier(tier_segments[0], "   "),
        _join_tier(tier_segments[1], "  "),
        _join_tier(tier_segments[2], " "),
    )
    tooltip = Text("\n\n".join(details)) if details else None
    if not tier_segments[0]:
        status_widget.styles.padding = (0, 0)
        status_widget.update(Text("", no_wrap=True))
        status_widget.tooltip = None
        if overflow_widget is not None:
            overflow_widget.display = False
            overflow_widget.update(Text("", no_wrap=True))
        return False

    inline_budget = _masthead_inline_status_budget(status_widget)
    if inline_budget is None or candidates[0].cell_len <= inline_budget:
        chosen_inline: Text | None = candidates[0]
    elif candidates[1].cell_len <= inline_budget:
        chosen_inline = candidates[1]
    elif overflow_widget is None and candidates[2].cell_len <= inline_budget:
        chosen_inline = candidates[2]
    elif overflow_widget is None:
        chosen_inline = candidates[-1]
    else:
        chosen_inline = None

    if chosen_inline is not None:
        status_widget.styles.padding = (0, 1)
        status_widget.update(chosen_inline)
        status_widget.tooltip = tooltip
        if overflow_widget is not None:
            overflow_widget.display = False
            overflow_widget.update(Text("", no_wrap=True))
        return False

    assert overflow_widget is not None
    status_widget.styles.padding = (0, 0)
    status_widget.update(Text("", no_wrap=True))
    status_widget.tooltip = None
    bar_budget = max(20, (status_widget.app.size.width or 80) - 2)
    chosen_bar = next(
        (cand for cand in candidates if cand.cell_len <= bar_budget),
        candidates[-1],
    )
    overflow_widget.update(chosen_bar)
    overflow_widget.tooltip = tooltip
    overflow_widget.display = True
    return True


def render_masthead_cost_badge(
    badge_widget: Static,
    *,
    usage_summary: SessionUsageSummary,
    task_budgets: TaskBudgets,
    language: UiLanguage,
    available_columns: int | None = None,
) -> None:
    """Render the clickable `#session-cost` pill, adapting cleanly to narrow viewport widths."""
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
    click = {"@click": "app.open_detail_tab('cost-tab')"}

    def _build_candidate(
        *,
        include_primary_cap: bool,
        include_time_cap: bool,
        include_runtime: bool,
        gap: str = "  ",
        compact_runtime: bool = False,
        bare_tokens: bool = False,
    ) -> Text:
        cand = Text(no_wrap=True)
        cand.append("[", Style(color=COLOR_BLUE, dim=True, meta=click))
        wrote_primary = False
        if tot.has_cost or task_budgets.cost_budget is not None:
            if (compact_runtime or is_narrow_bar) and tot.cost_usd >= 100.0:
                prefix = "~$" if usage_summary.unpriced_models else "$"
                cost_str = f"{prefix}{round(tot.cost_usd):,}"
            else:
                cost_str = format_usd(tot.cost_usd, partial=bool(usage_summary.unpriced_models))
            cand.append(cost_str, Style(color=COLOR_GREEN, bold=True, meta=click))
            if include_primary_cap and task_budgets.cost_budget is not None:
                cand.append(
                    f" / {format_usd(task_budgets.cost_budget)}",
                    Style(dim=True, meta=click),
                )
            wrote_primary = True
        elif tot.total_tokens > 0 or task_budgets.token_budget is not None:
            tok_text = format_token_count(tot.total_tokens)
            if include_primary_cap and task_budgets.token_budget is not None:
                tok_text = f"{tok_text} / {format_token_count(task_budgets.token_budget)}"
            tok_display = (
                tok_text
                if (bare_tokens or is_narrow_bar)
                else translate("{tokens} tok", language).format(tokens=tok_text)
            )
            cand.append(
                tok_display,
                Style(color=COLOR_SKY, bold=True, meta=click),
            )
            wrote_primary = True
        elif not has_runtime_or_time_cap:
            exp_dur = format_seconds(usage_summary.experiment_seconds)
            exp_txt = (
                exp_dur
                if (compact_runtime or is_narrow_bar)
                else f"{translate('Experiment compute', language)} {exp_dur}"
            )
            cand.append(exp_txt, Style(color=COLOR_AMBER, meta=click))
            wrote_primary = True

        if has_runtime_or_time_cap and (include_runtime or not wrote_primary):
            if wrote_primary:
                cand.append(gap, Style(dim=True, meta=click))
            rt_str = format_seconds(round(active_sec))
            if compact_runtime:
                rt_str = rt_str.replace(" ", "")
            cand.append(rt_str, Style(color=COLOR_SKY, bold=True, meta=click))
            if include_time_cap and task_budgets.time_budget is not None:
                cap_str = format_seconds(round(task_budgets.time_budget))
                if compact_runtime:
                    cap_str = cap_str.replace(" ", "")
                cand.append(f" / {cap_str}", Style(dim=True, meta=click))
        cand.append("]", Style(color=COLOR_BLUE, dim=True, meta=click))
        return cand

    candidates = (
        _build_candidate(include_primary_cap=True, include_time_cap=True, include_runtime=True),
        _build_candidate(include_primary_cap=True, include_time_cap=False, include_runtime=True),
        _build_candidate(include_primary_cap=False, include_time_cap=False, include_runtime=True),
        _build_candidate(
            include_primary_cap=False,
            include_time_cap=False,
            include_runtime=True,
            gap=" ",
            compact_runtime=True,
        ),
        _build_candidate(
            include_primary_cap=False,
            include_time_cap=False,
            include_runtime=False,
            compact_runtime=True,
        ),
        _build_candidate(
            include_primary_cap=False,
            include_time_cap=False,
            include_runtime=False,
            compact_runtime=True,
            bare_tokens=True,
        ),
    )
    badge = candidates[0]
    if available_columns is not None and available_columns > 0:
        badge = next(
            (cand for cand in candidates if cand.cell_len <= available_columns),
            candidates[-1],
        )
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
