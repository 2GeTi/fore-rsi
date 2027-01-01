# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal sidebar RPC bridge, async root/child lifecycle helpers, and masthead status bars."""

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
from textual.css.query import NoMatches, WrongType
from textual.widgets import Button, Static, Tab, Tabs

from forersi.agent_runtimes.base_runtime import PAUSED_PANE_STATES, TERMINAL_PANE_STATES
from forersi.agent_runtimes.usage.store import localize_role_noun, split_member_reference
from forersi.agent_runtimes.usage.summary import SessionUsageSummary, format_token_count, format_usd
from forersi.config import Config, UiLanguage, WorkflowConfig
from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
from forersi.ui.tui.work_progress.budget.modal import BudgetHarnessModal, load_budget_modal_snapshot
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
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
from forersi.ui.tui.work_progress.panels.modals import CoordinatorRefreshModal
from forersi.ui.tui.work_progress.session.pause_recovery import (
    PauseAlertTarget,
    build_pause_bar_spec,
    format_global_alert_metadata,
)
from forersi.ui.tui.work_progress.session.read_model import load_off_view_budget_context
from forersi.ui.tui.work_progress.session.subworkflows import (
    InnerSessionSummary,
    NodeInnerSession,
    format_inner_session_catalog_token,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    OAuthPoolSummarySnapshot,
    format_oauth_pool_family_counts,
)
from forersi.utils.terminal import (
    call_terminal_rpc,
    list_terminal_panes,
    report_terminal_metadata,
    run_terminal,
    terminal_session_snapshot,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    SessionProgress,
    format_seconds,
)
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.handoffs.quota_recovery import effective_quota_auto_resume_enabled
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.subworkflows import resolve_root_owning_session_dir
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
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
    "sync_masthead_tab_labels",
]

type SidebarControlTuple = tuple[bool, bool, bool, str, str, str, str, str, str]
type MastheadTabLabelsSig = tuple[UiLanguage, str, bool, bool, bool, bool]

_WORKFLOW_TOKENS = {
    WorkflowState.STOPPED: "paused",
    WorkflowState.COMPLETED: "completed",
    WorkflowState.FAILED: "failed",
    WorkflowState.INTERRUPTED: "interrupted",
}
_GRAPH_TAB_IDS = ("exploration-graph-tab", "team-graph-tab", "charts-graph-tab")


def resolve_inner_target_directory(
    session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
    node_inner_sessions: Mapping[str, Sequence[NodeInnerSession]],
    session_name: str,
) -> tuple[Path, str | None] | None:
    """Resolve a subworkflow or inner session directory and parent node ID by name."""
    name = session_name.strip()
    if not name:
        return None
    for entry in root_inner_sessions:
        if entry.name == name and entry.directory.is_dir():
            return (entry.directory, entry.primary_node_id)
    sub_root = (session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    for cid, ns_list in node_inner_sessions.items():
        for ns in ns_list:
            if ns.name != name:
                continue
            if ns.directory is not None and ns.directory.is_dir():
                return (ns.directory.resolve(), cid)
            for base in (sub_root, session_directory.parent):
                cand = (base / name).resolve()
                if cand.is_dir() and cand != session_directory:
                    return (cand, cid)
    nested = (sub_root / name).resolve()
    return (nested, None) if nested.is_dir() and nested != session_directory else None


def resolve_viewed_inner_session_name(
    root_dir: Path, viewed_dir: Path, inner_sessions: Sequence[InnerSessionSummary]
) -> str:
    """Map `viewed_dir` onto the canonical `forersi_inner_catalog` entry name."""
    root_r, view_r = root_dir.resolve(), viewed_dir.resolve()
    if view_r == root_r:
        return ""
    for e in inner_sessions:
        if e.directory.resolve() == view_r:
            return e.name
    for e in inner_sessions:
        er = e.directory.resolve()
        if er != root_r and view_r.is_relative_to(er):
            return e.name
    return view_r.name


def format_sidebar_workflow_status(
    *,
    workflow_state: WorkflowState | None,
    task_stop: TaskStop | None,
    stopping_mode: str | None,
    pause_diagnostic: PauseDiagnostic | None,
) -> str:
    if stopping_mode == "finish":
        return "stopping"
    if stopping_mode == "pause":
        return "pausing"
    if workflow_state == WorkflowState.RUNNING and task_stop is None:
        return "running"
    if pause_diagnostic is not None:
        return pause_diagnostic.sidebar_token
    return _WORKFLOW_TOKENS.get(workflow_state, "") if workflow_state is not None else ""


def find_rotatable_coordinator_member(
    team_snapshot: AgentTeamSnapshot, *, show_live_progress: bool
) -> AgentMemberSnapshot | None:
    if not show_live_progress:
        return None
    blocked = {"running", "queued"} | PAUSED_PANE_STATES | TERMINAL_PANE_STATES
    for m in team_snapshot.members:
        if (
            m.workgroup == "global"
            and m.role == "Coordinator"
            and m.rotation_recommended
            and m.state not in blocked
        ):
            return m
    return None


def _effective_auto_resume(
    root_dir: Path, inner_sessions: Sequence[InnerSessionSummary], target_dir: Path
) -> bool:
    rt = target_dir.resolve()
    root_auto = effective_quota_auto_resume_enabled(root_dir)
    if rt == root_dir.resolve():
        return root_auto
    managed = any(e.managed and e.directory.resolve() == rt for e in inner_sessions)
    return effective_quota_auto_resume_enabled(rt, fallback_enabled=(root_auto and managed))


async def _progress_pane_id(herdr_session: str) -> str:
    if env_pane := (os.environ.get("HERDR_PANE_ID") or "").strip():
        return env_pane
    for pane in await list_terminal_panes(herdr_session) or ():
        if not (pid := str(pane.get("pane_id") or "").strip()):
            continue
        toks = pane.get("tokens")
        is_prog = isinstance(toks, Mapping) and toks.get("forersi_view") == "progress"
        if pane.get("managed_key") == Config.WORK_PROGRESS_PANE_KEY or is_prog:
            return pid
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
    term_session = active_terminal_session_name(root_session_directory.name)
    sub = explicit_inner_session.strip()
    if sub:

        def _resolve_sub() -> str:
            fallback = (
                root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / sub
            ).resolve()
            if not is_root_view:
                tdir = (
                    viewed_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / sub
                ).resolve()
            else:
                hit = resolve_inner_target_directory(
                    root_session_directory, root_inner_sessions, {}, sub
                )
                tdir = hit[0] if hit is not None else fallback
            return resolve_viewed_inner_session_name(
                root_session_directory, tdir, root_inner_sessions
            )

        viewed_inner = await asyncio.to_thread(_resolve_sub)
    elif is_root_view:
        viewed_inner = ""
    else:
        viewed_inner = await asyncio.to_thread(
            resolve_viewed_inner_session_name,
            root_session_directory,
            viewed_session_directory,
            root_inner_sessions,
        )

    snap = await terminal_session_snapshot(term_session)
    if not isinstance(snap, Mapping) or not isinstance(panes := snap.get("panes"), list):
        return False
    cands = tuple(dict.fromkeys(a for a in (agent, *reversed(tuple(fallback_agents))) if a))
    parsed: list[tuple[str, dict[str, str]]] = []
    for rp in panes:
        if (
            isinstance(rp, Mapping)
            and (pid := str(rp.get("pane_id") or "").strip())
            and isinstance(rt := rp.get("tokens"), list)
        ):
            tm = {str(p[0]): str(p[1]) for p in rt if isinstance(p, (list, tuple)) and len(p) == 2}
            parsed.append((pid, tm))

    matched = next(
        (
            pid
            for ca in cands
            for pid, tm in parsed
            if tm.get("forersi_group") == workgroup
            and tm.get("forersi_member") == ca
            and tm.get("forersi_inner_session", "") == viewed_inner
        ),
        "",
    )
    if not matched and is_root_view and not sub:
        matched = next(
            (
                pid
                for ca in cands
                for pid, tm in parsed
                if tm.get("forersi_group") == workgroup
                and tm.get("forersi_member") == ca
                and tm.get("forersi_inner_session", "").startswith("sidecar-")
            ),
            "",
        )
    if not matched:
        return False
    if await call_terminal_rpc(term_session, "pane.focus", {"pane_id": matched}) is None:
        with suppress(OSError, subprocess.CalledProcessError):
            await run_terminal(["pane", "focus", matched], term_session, capture_output=True)
    return True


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
    eid = item.exploration_id
    live_m = [
        m
        for m in team_snapshot.members
        if eid and eid in m.item_ids and m.state not in TERMINAL_PANE_STATES
    ]
    has_live = any(m.state in ("running", "queued") for m in live_m)
    if (
        eid is None
        or item.reused_from
        or item.branch_stop_reason
        or not show_live_progress
        or (status not in ACTIVE_STATUSES and status != "queued_for_experiment" and not has_live)
    ):
        return False
    best = min(live_m, key=lambda m: 0 if m.state in ("running", "queued") else 1, default=None)
    if best is not None:
        wg, ag, fbs = best.workgroup, best.agent, best.prior_agents
    else:
        wgh, bare = split_member_reference(item.explorer_name)
        if not bare:
            return False
        wg, ag, fbs = (item.workgroup_name or wgh or "explorers"), bare, ()
    return await focus_team_member_pane(
        root_session_directory,
        is_root_view=is_root_view,
        viewed_session_directory=viewed_session_directory,
        workgroup=wg,
        agent=ag,
        root_inner_sessions=root_inner_sessions,
        fallback_agents=fbs,
    )


async def query_terminal_viewer_active(root_session_directory: Path) -> bool | None:
    if not inside_forersi_pane():
        return None
    hs = active_terminal_session_name(root_session_directory.name)
    if not (hp := await _progress_pane_id(hs)):
        return None
    with suppress(OSError, subprocess.SubprocessError, ValueError):
        res = await call_terminal_rpc(hs, "session.snapshot")
        if isinstance(res, dict) and isinstance(snap := res.get("snapshot"), dict):
            clients = snap.get("attached_clients")
            attached = (
                int(clients) > 0
                if (isinstance(clients, int) and not isinstance(clients, bool))
                else False
            )
            viewed = snap.get("viewed_pane_ids")
            return attached and (not isinstance(viewed, list) or hp in viewed)
    return None


def consume_sidebar_request_file(request_path: Path) -> str:
    """Atomically read and unlink a one-shot sidebar request file (run via `asyncio.to_thread`)."""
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
    ak, at = format_global_alert_metadata(alert_target, language=language)
    cat = format_inner_session_catalog_token(inner_sessions)
    ctrl: SidebarControlTuple = (
        can_resume,
        can_pause,
        can_finish,
        workflow_status,
        budget_attention,
        ak,
        at,
        viewed_inner,
        cat,
    )
    if ctrl == prior_controls or not inside_forersi_pane():
        return prior_controls
    hs = active_terminal_session_name(root_session_directory.name)
    if not (hp := await _progress_pane_id(hs)):
        return prior_controls
    r_root = str(root_session_directory)
    payload = {
        "forersi_view": "progress",
        "forersi_session_dir": r_root,
        "forersi_root_session_dir": r_root,
        "forersi_viewed_inner_session": viewed_inner,
        "forersi_inner_catalog": cat,
        "forersi_workflow_status": workflow_status,
        "forersi_budget_attention": budget_attention,
        "forersi_alert_kind": ak,
        "forersi_alert_text": at,
        "forersi_can_resume": "1" if can_resume else "0",
        "forersi_can_pause": "1" if can_pause else "0",
        "forersi_can_finish": "1" if can_finish else "0",
    }
    try:
        await report_terminal_metadata(hs, "pane", hp, payload)
        return ctrl
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.debug("Skipping sidebar resume metadata sync: {}", exc)
        return prior_controls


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
    target = await asyncio.to_thread(resolve_root_owning_session_dir, active_target)
    if target == viewed_session_directory.resolve():
        eff = await asyncio.to_thread(
            resolve_effective_session_budget_and_usage,
            target,
            own_usage=viewed_usage_summary,
        )
        usage = eff.combined_usage if eff.is_coupled else viewed_usage_summary
        state, diag = viewed_workflow_state, viewed_pause_diag
        notices = team_snapshot.quota_notices if viewed_live_progress else ()
    else:
        t_auto = await asyncio.to_thread(
            _effective_auto_resume, root_session_directory, root_inner_sessions, target
        )
        ov = await asyncio.to_thread(
            load_off_view_budget_context, target, language=language, auto_resume_enabled=t_auto
        )
        usage, state, diag, notices = ov.usage_summary, ov.workflow_state, ov.pause_diag, ()
    managed = any(e.managed and e.directory.resolve() == target for e in root_inner_sessions)
    child_dirs = [s.directory for s in root_inner_sessions if s.actionable]
    fb_auto = managed and root_auto_resume
    snap = await asyncio.to_thread(
        load_budget_modal_snapshot,
        session_directory=target,
        root_session_directory=root_session_directory,
        child_session_directories=child_dirs,
        language=language,
        pause_diag=diag,
        quota_notices=notices,
        fallback_auto_resume=fb_auto,
    )
    return BudgetHarnessModal(
        session_directory=target,
        root_session_directory=root_session_directory,
        child_session_directories=child_dirs,
        fallback_auto_resume=fb_auto,
        output_dir=root_session_directory.parent,
        language=language,
        usage_summary=usage,
        workflow_state=state,
        pause_diag=diag,
        quota_notices=notices,
        snapshot=snap,
    )


def build_coordinator_refresh_modal(
    coordinator: AgentMemberSnapshot, *, language: UiLanguage
) -> CoordinatorRefreshModal:
    n = coordinator.compaction_events
    if n >= 2:
        t = translate("Refresh {agent} conversation ({count} compactions)?", language).format(
            agent=coordinator.agent, count=n
        )
    elif n == 1:
        t = translate("Refresh {agent} conversation (1 compaction)?", language).format(
            agent=coordinator.agent
        )
    else:
        t = translate("Refresh {agent} conversation (context ceiling reached)?", language).format(
            agent=coordinator.agent
        )
    body = translate(
        "Replaces the degraded context window in place while deterministically carrying over all verbatim user prompts, recent visible replies, and live session ledgers.",
        language,
    )
    return CoordinatorRefreshModal(
        title_text=t,
        body_text=body,
        confirm_label=translate("Refresh now [R]", language),
        cancel_label=translate("Cancel [Esc]", language),
    )


def render_pause_action_bar(
    pause_bar: Horizontal, *, target: PauseAlertTarget | None, language: UiLanguage
) -> bool:
    if target is None:
        pause_bar.display = False
        return False
    diag, spec = target.diagnostic, build_pause_bar_spec(target, language=language)
    ck = {"@click": "app.open_pause_details"} if spec.details_label is not None else None
    msg = Text(
        f"{diag.glyph} {spec.headline}",
        style=Style(color=diag.accent_color, bold=True, meta=ck),
        no_wrap=True,
    )
    if spec.detail:
        msg.append(spec.detail, style=Style(dim=True, meta=ck))
    pause_bar.query_one("#pause-bar-text", Static).update(msg)

    avail, btn_w = max(0, (pause_bar.app.size.width or 120) - 4), 0
    for sel, raw in (
        ("#pause-btn-details", spec.details_label),
        ("#pause-btn-primary", spec.primary_label),
        ("#pause-btn-autoresume", spec.autoresume_label),
        ("#pause-btn-settings", spec.settings_label),
    ):
        btn = pause_bar.query_one(sel, Button)
        if raw is not None:
            brk = f"[{raw}]"
            if str(btn.label) != brk:
                btn.label = Text(brk)
                btn.refresh(layout=True)
            btn.display = True
            btn_w += display_cell_len(brk) + 3
        else:
            btn.display = False
    if 0 < avail < btn_w and spec.autoresume_label and spec.settings_label:
        pause_bar.query_one("#pause-btn-autoresume", Button).display = False
        btn_w -= display_cell_len(f"[{spec.autoresume_label}]") + 3
    pause_bar.set_class(avail > 0 and (avail - btn_w) < 28, "-stacked")
    pause_bar.display = True
    pause_bar.refresh(layout=True)
    return True


def sync_masthead_tab_labels(
    app: object,
    *,
    language: UiLanguage,
    base_graph_label: str,
    is_sidecar_view: bool,
    is_checker_report: bool,
    charts_shown: bool,
    prior_sig: MastheadTabLabelsSig | None,
) -> MastheadTabLabelsSig:
    from textual.app import App

    assert isinstance(app, App)
    tw = app.size.width
    compact_u, tight_p, narrow_l, ultra_3 = (
        0 < tw < 68,
        0 < tw < 64,
        0 < tw < 62,
        (0 < tw < 56 and charts_shown),
    )
    sig: MastheadTabLabelsSig = (
        language,
        base_graph_label,
        is_checker_report,
        compact_u,
        ultra_3,
        narrow_l,
    )
    with suppress(NoMatches, WrongType):
        app.query_one("#masthead", Horizontal).styles.padding = (0, 1 if tight_p else 2)
        for tid in _GRAPH_TAB_IDS:
            app.query_one(f"#{tid}", Tab).styles.padding = (0, 1 if tight_p else 2)
    if sig == prior_sig:
        return sig

    if compact_u and language != "zh":
        gl, tl, cl = (
            ("Steps" if base_graph_label == "Oversight steps" else "Graph"),
            "Team",
            "Charts",
        )
    elif ultra_3 and language == "zh":
        gl, tl, cl = (
            ("巡检" if base_graph_label == "Oversight steps" else "探索"),
            "Agent team",
            "曲线",
        )
    elif narrow_l and not is_sidecar_view:
        gl, tl, cl = "Graph", ("Agent team" if language == "zh" else "Team"), "Charts"
    else:
        gl, tl, cl = base_graph_label, "Agent team", "Progress charts"

    rep_lbl = "Review report" if is_checker_report else "Watchdog report"
    lower_pairs = (
        ("overview-tab", "Overview", "Overview"),
        ("cost-tab", "Cost & usage", "Cost"),
        ("shared-tab", "Message space", "Shared"),
        ("knowledge-tab", "Knowledge", "Knowledge" if language == "zh" else "KB"),
        ("proposal-tab", "Proposal", "Plan"),
        ("experiment", "Experiments", "Results"),
        ("watchdog-tab", rep_lbl, "Report"),
    )
    for tid, lbl in zip(_GRAPH_TAB_IDS, (gl, tl, cl), strict=True):
        app.query_one(f"#{tid}", Tab).label = translate(lbl, language)
    for tid, full, short in lower_pairs:
        app.query_one(f"#{tid}", Tab).label = translate(short if narrow_l else full, language)
    with suppress(NoMatches, WrongType):
        app.query_one("#graph-tabs", Tabs).refresh(layout=True)
    return sig


def _visible_tabs_width(tabs: Sequence[Tab]) -> tuple[int, int]:
    total, count = 0, 0
    for tw in tabs:
        if tw.display and not tw.has_class("-hidden"):
            count += 1
            total += (
                display_cell_len(str(tw.label)) + tw.styles.padding.left + tw.styles.padding.right
            )
    return total, count


def available_masthead_cost_columns(
    app_width: int,
    masthead: Horizontal | None,
    tab_widgets: Sequence[Tab],
    status_widget: Static | None,
    *,
    overflow_bar_active: bool = False,
) -> int | None:
    if app_width <= 0:
        return None
    mpad = (masthead.styles.padding.left + masthead.styles.padding.right) if masthead else 4
    tabs_c, vis_n = _visible_tabs_width(tab_widgets)
    st_res = 0
    if not overflow_bar_active and status_widget is not None:
        sp = (
            status_widget.content.plain
            if isinstance(status_widget.content, Text)
            else str(status_widget.content)
        ).strip()
        if sp:
            full_s = (
                display_cell_len(sp)
                + status_widget.styles.padding.left
                + status_widget.styles.padding.right
            )
            st_res = min(full_s, 10) if app_width < 72 else full_s
    return max(6, max(8, app_width - mpad) - (tabs_c + vis_n) - st_res - 2)


def _inline_status_budget(status_widget: Static) -> int | None:
    app = status_widget.app
    if app.size.width <= 0:
        return None
    mpad, cost_c = 4, 0
    with suppress(NoMatches, WrongType):
        mh = app.query_one("#masthead", Horizontal)
        mpad = mh.styles.padding.left + mh.styles.padding.right
    tab_widgets: list[Tab] = []
    for tid in _GRAPH_TAB_IDS:
        with suppress(NoMatches, WrongType):
            tab_widgets.append(app.query_one(f"#{tid}", Tab))
    tabs_c, _ = _visible_tabs_width(tab_widgets)
    with suppress(NoMatches, WrongType):
        cw = app.query_one("#session-cost", Static)
        if cw.display and (
            cp := (cw.content.plain if isinstance(cw.content, Text) else str(cw.content)).strip()
        ):
            cost_c = min(
                display_cell_len(cp) + cw.styles.padding.left + cw.styles.padding.right, 14
            )
    return max(0, app.size.width - mpad - tabs_c - cost_c - 2)


def _pool_notice_pair(
    hb: str,
    pool: OAuthPoolSummarySnapshot | None,
    zh: bool,
    eta: str | None,
    fallbacks: Sequence[str],
    whole: bool,
) -> tuple[str, str, str, str, bool]:
    ed = f" ({eta})" if eta else ""
    if (
        pool is not None
        and pool.enabled_count >= 2
        and pool.healthy_count > 0
        and not pool.has_starved_family
        and not whole
    ):
        cnt = format_oauth_pool_family_counts(pool)
        ec = (f"，约 {eta} 重置" if zh else f", resets {eta}") if eta else ""
        full = (
            f"● {hb} 池内接力中（{cnt} 可用{ec}）"
            if zh
            else f"● {hb} pool relay ({cnt} active{ec})"
        )
        return (full, f"● {hb} {cnt} {'接力' if zh else 'relay'}", COLOR_GREEN, COLOR_BLUE, True)
    if fallbacks:
        fb = ", ".join(fallbacks[:2])
        full = (
            f"⚡ {hb} 额度已满{ed} → {fb} 接力中"
            if zh
            else f"⚡ {hb} quota reached{ed} → {fb} active"
        )
        return (full, f"⚡ {hb}→{fallbacks[0]}", COLOR_AMBER, COLOR_AMBER, False)
    if pool is not None and (
        len(pool.family_pools) >= 2 or (pool.enabled_count >= 2 and pool.has_starved_family)
    ):
        cnt = format_oauth_pool_family_counts(pool)
        head = (
            "部分额度已满"
            if (zh and len(pool.family_pools) >= 2)
            else (
                "额度已满"
                if zh
                else ("partial quota" if len(pool.family_pools) >= 2 else "quota out")
            )
        )
        full = f"! {hb} {head}（{cnt}）{ed}" if zh else f"! {hb} {head} ({cnt}){ed}"
        return (full, f"! {hb} {cnt}", COLOR_AMBER, COLOR_AMBER, False)
    full = f"! {hb} 部分额度已满{ed}" if zh else f"! {hb} partial quota reached{ed}"
    return (full, f"! {hb} {'限流' if zh else 'quota'}", COLOR_AMBER, COLOR_AMBER, False)


def render_masthead_session_status(
    status_widget: Static,
    *,
    show_live_progress: bool,
    team_snapshot: AgentTeamSnapshot,
    session_progress: SessionProgress,
    language: UiLanguage,
    overflow_widget: Static | None = None,
) -> bool:
    zh = language == "zh"
    details: list[str] = []
    full_parts, short_parts = [], []
    pools = getattr(team_snapshot, "oauth_pools", ()) or ()
    blbl = "账号与预算" if zh else "Accounts"

    def _add_quota(full: str, short: str, qc: str, bc: str, bold: bool = True) -> None:
        for dst, txt in ((full_parts, full), (short_parts, short)):
            seg = Text(f"{txt} ", style=Style(color=qc, bold=bold), no_wrap=True)
            seg.append_text(format_action_button(blbl, action="app.open_budget_settings", color=bc))
            dst.append(seg)
        details.append(full)

    if show_live_progress and team_snapshot.quota_notices:
        qn = team_snapshot.quota_notices[0]
        hb = display_harness_badge(qn.harness)
        pool = next(
            (p for p in pools if p.harness == qn.harness or display_harness_badge(p.harness) == hb),
            None,
        )
        eta = qn.reset_hint or (pool.earliest_reset_eta if pool else None)
        f_t, s_t, qc, bc, _ = _pool_notice_pair(
            hb, pool, zh, eta, qn.active_fallbacks, qn.whole_harness
        )
        _add_quota(f_t, s_t, qc, bc)
    elif show_live_progress:
        starved = next((p for p in pools if p.enabled_count >= 2 and p.has_starved_family), None)
        relay = next(
            (
                p
                for p in pools
                if p.enabled_count >= 2
                and p.cooling_count > 0
                and p.healthy_count > 0
                and not p.has_starved_family
            ),
            None,
        )
        if picked := (starved or relay):
            f_t, s_t, qc, bc, _ = _pool_notice_pair(
                display_harness_badge(picked.harness),
                picked,
                zh,
                picked.earliest_reset_eta,
                (),
                False,
            )
            _add_quota(f_t, s_t, qc, bc, bold=(picked is starved))

    if show_live_progress and team_snapshot.auth_required_harnesses:
        hf = ", ".join(team_snapshot.auth_required_harnesses)
        hc = ",".join(
            "agy" if h == "antigravity" else h for h in team_snapshot.auth_required_harnesses[:2]
        )
        af = translate("Sign in required ({harnesses})", language).format(harnesses=hf)
        full_parts.append(Text(f"! {af}", style=f"bold {COLOR_AMBER}"))
        short_parts.append(
            Text(f"! {'需登录' if zh else 'Sign in'}({hc})", style=f"bold {COLOR_AMBER}")
        )
        details.append(af)

    if show_live_progress and session_progress.experiment_blocker:
        title = translate("Experiment team blocked", language)
        r = " ".join(session_progress.experiment_blocker.split())
        full_parts.append(
            Text.assemble(
                (f"{title}: ", f"bold {COLOR_LAVENDER}"), r if len(r) <= 44 else f"{r[:41]}..."
            )
        )
        short_parts.append(Text(title, style=f"bold {COLOR_LAVENDER}"))
        details.append(f"{title}: {session_progress.experiment_blocker}")

    if not full_parts:
        status_widget.styles.padding = (0, 0)
        status_widget.update(Text("", no_wrap=True))
        status_widget.tooltip = None
        if overflow_widget is not None:
            overflow_widget.display = False
            overflow_widget.update(Text("", no_wrap=True))
        return False

    c_full = Text("   ", style="dim", no_wrap=True).join(full_parts)
    c_short = Text("  ", style="dim", no_wrap=True).join(short_parts)
    tip = Text("\n\n".join(details)) if details else None
    budget = _inline_status_budget(status_widget)
    chosen = (
        c_full
        if (budget is None or c_full.cell_len <= budget)
        else (
            c_short
            if c_short.cell_len <= budget
            else (c_short if overflow_widget is None else None)
        )
    )
    if chosen is not None:
        status_widget.styles.padding = (0, 1)
        status_widget.update(chosen)
        status_widget.tooltip = tip
        if overflow_widget is not None:
            overflow_widget.display = False
            overflow_widget.update(Text("", no_wrap=True))
        return False

    assert overflow_widget is not None
    status_widget.styles.padding = (0, 0)
    status_widget.update(Text("", no_wrap=True))
    status_widget.tooltip = None
    bar_b = max(20, (status_widget.app.size.width or 80) - 2)
    overflow_widget.update(c_full if c_full.cell_len <= bar_b else c_short)
    overflow_widget.tooltip = tip
    overflow_widget.display = True
    return True


def render_masthead_cost_badge(
    badge_widget: Static,
    *,
    usage_summary: SessionUsageSummary,
    task_budgets: TaskBudgets,
    language: UiLanguage,
    available_columns: int | None = None,
    pause_at_cost_usd: float | None = None,
    pause_effective_spent_usd: float | None = None,
    pause_segment_usd: tuple[float, float] | None = None,
    effective_usage_summary: SessionUsageSummary | None = None,
    effective_elapsed_seconds: float | None = None,
) -> None:
    eff_usage = effective_usage_summary
    eff_budgets = task_budgets
    eff_elapsed = effective_elapsed_seconds
    if eff_usage is None:
        eff_snap = getattr(
            getattr(getattr(badge_widget, "app", None), "read_model", None),
            "effective_budget",
            None,
        )
        if eff_snap is not None and getattr(eff_snap, "is_coupled", False):
            eff_usage = eff_snap.combined_usage
            eff_budgets = eff_snap.budgets
            if eff_elapsed is None:
                eff_elapsed = eff_snap.effective_elapsed_seconds
    budget_usage = eff_usage if eff_usage is not None else usage_summary
    tot = budget_usage.total
    act_s = (
        float(eff_elapsed)
        if eff_elapsed is not None
        else float(budget_usage.active_seconds or usage_summary.active_seconds or 0.0)
    )
    has_cap = (
        eff_budgets.cost_budget is not None
        or eff_budgets.token_budget is not None
        or pause_at_cost_usd is not None
    )
    has_rt = act_s >= 1.0 or eff_budgets.time_budget is not None
    if (
        tot.total_tokens <= 0
        and budget_usage.experiment_seconds <= 0
        and usage_summary.experiment_seconds <= 0
        and not has_cap
        and not has_rt
    ):
        badge_widget.display = False
        return
    badge_widget.display = True
    narrow = 0 < (getattr(badge_widget.app.size, "width", 0) or 120) < 62
    ck = {"@click": "app.show_cost"}
    pause_spent = (
        pause_effective_spent_usd if pause_effective_spent_usd is not None else tot.cost_usd
    )
    pause_rem = max(0.0, pause_at_cost_usd - pause_spent) if pause_at_cost_usd is not None else None
    seg_used, seg_cap = (
        pause_segment_usd
        if pause_segment_usd is not None
        else ((pause_spent, pause_at_cost_usd) if pause_at_cost_usd is not None else (0.0, 0.0))
    )
    has_unpriced = bool(usage_summary.unpriced_models or budget_usage.unpriced_models)

    def _usd_clean(
        val: float, compact: bool, *, partial: bool = False, strip_zero: bool = False
    ) -> str:
        if (compact or narrow) and val >= 100.0:
            return f"{'~$' if partial else '$'}{round(val):,}"
        formatted = format_usd(val, partial=partial)
        if strip_zero and formatted.endswith(".00"):
            return formatted[:-3]
        return formatted

    cost_exhausted = eff_budgets.cost_budget is not None and tot.cost_usd >= eff_budgets.cost_budget
    cost_warning = (
        not cost_exhausted
        and eff_budgets.cost_budget is not None
        and eff_budgets.cost_budget > 0.0
        and tot.cost_usd >= 0.9 * eff_budgets.cost_budget
    )
    token_exhausted = (
        eff_budgets.token_budget is not None and tot.total_tokens >= eff_budgets.token_budget
    )
    token_warning = (
        not token_exhausted
        and eff_budgets.token_budget is not None
        and eff_budgets.token_budget > 0
        and tot.total_tokens >= 0.9 * eff_budgets.token_budget
    )
    time_exhausted = eff_budgets.time_budget is not None and act_s >= eff_budgets.time_budget
    time_warning = (
        not time_exhausted
        and eff_budgets.time_budget is not None
        and eff_budgets.time_budget > 0.0
        and act_s >= 0.9 * eff_budgets.time_budget
    )
    any_exhausted = cost_exhausted or token_exhausted or time_exhausted
    bracket_style = (
        Style(color=COLOR_ROSE, bold=True, meta=ck)
        if any_exhausted
        else Style(color=COLOR_BLUE, dim=True, meta=ck)
    )
    cost_val_style = Style(
        color=COLOR_ROSE if cost_exhausted else (COLOR_AMBER if cost_warning else COLOR_GREEN),
        bold=True,
        meta=ck,
    )
    cost_cap_style = (
        Style(color=COLOR_ROSE, bold=True, meta=ck) if cost_exhausted else Style(dim=True, meta=ck)
    )
    tok_val_style = Style(
        color=COLOR_ROSE if token_exhausted else (COLOR_AMBER if token_warning else COLOR_SKY),
        bold=True,
        meta=ck,
    )
    tok_cap_style = (
        Style(color=COLOR_ROSE, bold=True, meta=ck) if token_exhausted else Style(dim=True, meta=ck)
    )
    time_val_style = Style(
        color=COLOR_ROSE if time_exhausted else (COLOR_AMBER if time_warning else COLOR_SKY),
        bold=True,
        meta=ck,
    )
    time_cap_style = (
        Style(color=COLOR_ROSE, bold=True, meta=ck) if time_exhausted else Style(dim=True, meta=ck)
    )

    def _cand(
        *,
        show_pause: bool,
        show_ccap: bool,
        show_tcap: bool,
        show_rt: bool,
        compact: bool = False,
    ) -> Text:
        out, wrote = Text("[", bracket_style, no_wrap=True), False
        unlim = "∞" if (compact or narrow) else translate("Unlimited", language)
        show_pause_active = show_pause and pause_at_cost_usd is not None and seg_cap > 0.0
        if show_pause_active:
            ps_used = _usd_clean(seg_used, compact, partial=has_unpriced, strip_zero=True)
            ps_cap = _usd_clean(seg_cap, compact, strip_zero=True)
            p_lbl = ("暂停" if (compact or narrow) else "花满暂停") if language == "zh" else "Pause"
            out.append(f"{p_lbl} ", Style(color=COLOR_AMBER, meta=ck))
            out.append(ps_used, Style(color=COLOR_AMBER, bold=True, meta=ck))
            out.append(
                f"/{ps_cap}" if compact else f" / {ps_cap}",
                Style(dim=True, meta=ck),
            )
            wrote = True
        if tot.has_cost or eff_budgets.cost_budget is not None or pause_at_cost_usd is not None:
            if wrote:
                out.append(" " if compact else "  ", Style(dim=True, meta=ck))
            if show_pause_active and not (compact or narrow):
                out.append(
                    "累计 " if language == "zh" else "Total ",
                    Style(dim=True, meta=ck),
                )
            cs = _usd_clean(tot.cost_usd, compact, partial=has_unpriced)
            out.append(cs, cost_val_style)
            if show_ccap:
                cap_s = (
                    _usd_clean(eff_budgets.cost_budget, compact, strip_zero=True)
                    if eff_budgets.cost_budget is not None
                    else unlim
                )
                out.append(
                    f" / {cap_s}",
                    cost_cap_style
                    if eff_budgets.cost_budget is not None
                    else Style(dim=True, meta=ck),
                )
            wrote = True
        elif tot.total_tokens > 0 or eff_budgets.token_budget is not None:
            if wrote:
                out.append(" " if compact else "  ", Style(dim=True, meta=ck))
            base_tok = (
                format_token_count(tot.total_tokens)
                if (compact or narrow)
                else translate("{tokens} tok", language).format(
                    tokens=format_token_count(tot.total_tokens)
                )
            )
            out.append(base_tok, tok_val_style)
            if show_ccap:
                tcap_s = (
                    format_token_count(eff_budgets.token_budget)
                    if eff_budgets.token_budget is not None
                    else unlim
                )
                out.append(
                    f" / {tcap_s}",
                    tok_cap_style
                    if eff_budgets.token_budget is not None
                    else Style(dim=True, meta=ck),
                )
            wrote = True
        elif not has_rt:
            ed = format_seconds(budget_usage.experiment_seconds or usage_summary.experiment_seconds)
            out.append(
                ed if (compact or narrow) else f"{translate('Experiment compute', language)} {ed}",
                Style(color=COLOR_AMBER, meta=ck),
            )
            wrote = True
        if has_rt and (show_rt or not wrote):
            if wrote:
                out.append(" " if compact else "  ", Style(dim=True, meta=ck))
            rs = format_seconds(round(act_s))
            out.append(rs.replace(" ", "") if compact else rs, time_val_style)
            if show_tcap:
                if eff_budgets.time_budget is not None:
                    cs = format_seconds(round(eff_budgets.time_budget))
                    out.append(
                        f" / {cs.replace(' ', '') if compact else cs}",
                        time_cap_style,
                    )
                else:
                    out.append(f" / {unlim}", Style(dim=True, meta=ck))
        out.append("]", bracket_style)
        return out

    cands = (
        _cand(show_pause=True, show_ccap=True, show_tcap=True, show_rt=True),
        _cand(show_pause=True, show_ccap=True, show_tcap=False, show_rt=True),
        _cand(show_pause=True, show_ccap=False, show_tcap=False, show_rt=True),
        _cand(show_pause=True, show_ccap=False, show_tcap=False, show_rt=True, compact=True),
        _cand(show_pause=False, show_ccap=False, show_tcap=False, show_rt=True, compact=True),
        _cand(show_pause=False, show_ccap=False, show_tcap=False, show_rt=False, compact=True),
    )
    chosen = (
        next((c for c in cands if c.cell_len <= available_columns), cands[-1])
        if (available_columns and available_columns > 0)
        else cands[0]
    )
    badge_widget.update(chosen)
    tip = [translate("Click for cost & usage details", language)]
    if pause_at_cost_usd is not None and pause_rem is not None:
        tip.append(
            f"{translate('Pause after cost', language)}: "
            f"{format_usd(seg_used)} / {format_usd(seg_cap)} "
            f"({translate('rem', language)} {format_usd(pause_rem)})"
        )
    if has_rt:
        tb_label = (
            format_seconds(round(eff_budgets.time_budget))
            if eff_budgets.time_budget is not None
            else translate("Unlimited", language)
        )
        tip.append(f"{translate('Active runtime', language)}: {tb_label}")
    if budget_usage.by_role:
        role_bits = [
            f"{localize_role_noun(r, language)} {format_token_count(u.total_tokens)}"
            + (f" ({format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)})" if u.has_cost else "")
            for r, u in budget_usage.by_role.items()
        ]
        tip.append(", ".join(role_bits))
    badge_widget.tooltip = Text("\n".join(tip))
