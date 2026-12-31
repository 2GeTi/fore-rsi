# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual viewer shell backed by the single async `SessionReadModel`."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import time
from collections.abc import Coroutine, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal

from rich.text import Text
from rich.theme import Theme
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, WrongType
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Static, Tab, Tabs

from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import UiLanguage, WorkflowConfig, read_ui_language, ui_language_path
from forersi.reporting import ComparisonKey, MeasuredBaseline, Observation
from forersi.sessions.controls import (
    extend_paused_session_budget,
    resume_child_session,
    resume_root_session,
    terminate_root_session,
    write_coordinator_rotate_request,
)
from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
from forersi.ui.tui.work_progress.budget.modal import BudgetHarnessModal, BudgetModalOutcome
from forersi.ui.tui.work_progress.graphs.agent_team_graph import AgentTeamGraph
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    HORIZONTAL_WHEEL_CELLS,
    CanvasPanScrollView,
)
from forersi.ui.tui.work_progress.graphs.charts_view import ProgressChartsView, hide_charts_overlay
from forersi.ui.tui.work_progress.graphs.dag_layout import GraphNode, ProvisionalNode, nodes_equal
from forersi.ui.tui.work_progress.graphs.exploration_graph import ExplorationGraph
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    SidecarViewProjection,
    WatchdogAuditNode,
)
from forersi.ui.tui.work_progress.panels.brand_logo import EmptyBrandState
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    ProgressDivider,
    ProgressPanels,
    install_forersi_ansi_themes,
    resolve_tui_theme_config,
    set_active_syntax_light_theme,
)
from forersi.ui.tui.work_progress.panels.details import (
    SESSION_TABS,
    TAB_PANES,
    DetailTabId,
    NodeTabId,
    ProgressDetails,
)
from forersi.ui.tui.work_progress.panels.scrollbar import install_thin_scrollbar
from forersi.ui.tui.work_progress.panels.sidebar_controls import (
    MastheadTabLabelsSig,
    SidebarControlTuple,
    available_masthead_cost_columns,
    build_budget_settings_modal,
    build_coordinator_refresh_modal,
    consume_sidebar_request_file,
    find_rotatable_coordinator_member,
    focus_exploration_item_pane,
    focus_team_member_pane,
    format_sidebar_workflow_status,
    publish_sidebar_resume_metadata,
    query_terminal_viewer_active,
    render_masthead_cost_badge,
    render_masthead_session_status,
    render_pause_action_bar,
    resolve_inner_target_directory,
    resolve_viewed_inner_session_name,
    sync_masthead_tab_labels,
)
from forersi.ui.tui.work_progress.session.inner_panes import InnerSessionPaneRegistry
from forersi.ui.tui.work_progress.session.node_timing import (
    LiveActiveClock,
    NodePhaseTimings,
    SessionPhaseTimingContext,
    resolve_node_phase_timings,
    resolve_provisional_elapsed_seconds,
)
from forersi.ui.tui.work_progress.session.pause_recovery import (
    PauseAlertResolution,
    PauseAlertTarget,
    PauseDetailModal,
    build_pause_detail_copy_text,
    build_pause_detail_modal,
    copy_to_clipboard_nonblocking,
    resolve_pause_detail_target,
    resolve_sidebar_budget_attention,
    toggle_pause_alert_autoresume,
)
from forersi.ui.tui.work_progress.session.read_model import (
    ClientSignalsSnapshot,
    SessionReadModel,
    SessionViewSnapshot,
)
from forersi.ui.tui.work_progress.session.resource_status import (
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
)
from forersi.ui.tui.work_progress.session.subworkflows import InnerSessionSummary, NodeInnerSession
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentTeamSnapshot,
    NodeStatusProjection,
    NodeVisualState,
    build_active_nodes_timing_signature,
    build_node_status_projection,
    item_matches_provisional_seat,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
)
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocEntry
from forersi.workflow_runtimes.knowledge.store import KnowledgeEntry
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .i18n import (
    COLOR_BLUE,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
    PauseDiagnostic,
    localize_knowledge_category,
    translate,
)
from .runner import enclosing_viewer_pane_alive
from .runtime import progress_runtime_stamp_path, resolve_active_progress_runtime

__all__ = ["WorkProgressApp"]

MAX_SELECTION_REFRESH_DEFER_SECONDS = 10.0
GRAPH_MODE_TO_TAB_ID: dict[str, str] = {
    "exploration": "exploration-graph-tab",
    "team": "team-graph-tab",
    "charts": "charts-graph-tab",
}
MARKDOWN_CONSOLE_THEME = Theme(
    {
        "markdown.code": f"bold {COLOR_SKY}",
        "markdown.code_block": "none",
        "markdown.h1": f"bold {COLOR_BLUE}",
        "markdown.h2": f"bold {COLOR_BLUE}",
        "markdown.h3": "bold",
        "markdown.h4": "bold dim",
        "markdown.block_quote": "dim",
        "markdown.link": COLOR_BLUE,
        "markdown.link_url": f"underline {COLOR_BLUE}",
        "markdown.item.bullet": "dim",
        "markdown.item.number": COLOR_BLUE,
        "markdown.hr": "dim",
        "markdown.table.border": "dim",
        "markdown.table.header": "bold",
    }
)


def _read_language_if_changed(
    path: Path, prev_mtime: int | None, current: UiLanguage
) -> tuple[int | None, UiLanguage]:
    try:
        mtime: int | None = path.stat().st_mtime_ns
    except OSError:
        mtime = None
    return (mtime, current) if mtime == prev_mtime else (mtime, read_ui_language(path))


class WorkProgressApp(App[str | None], inherit_bindings=False):
    """Two-pane Textual viewer backed by the single async `SessionReadModel`."""

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "return_parent_session", show=False),
        Binding("backspace", "return_parent_session", show=False),
        Binding("b,a", "open_budget_settings", show=False),
        Binding("d", "open_pause_details", show=False),
        Binding("r,R", "resume_viewed_session", show=False),
        Binding("1", "switch_upper_view('exploration')", show=False),
        Binding("2", "switch_upper_view('team')", show=False),
        Binding("3", "switch_upper_view('charts')", show=False),
        Binding("o", "open_detail_tab('overview-tab')", show=False),
        Binding("c", "open_detail_tab('cost-tab')", show=False),
        Binding("m", "open_detail_tab('shared-tab')", show=False),
        Binding("k", "open_detail_tab('knowledge-tab')", show=False),
        Binding("h,left_square_bracket", "pan_graph_horizontal(-16)", show=False),
        Binding("l,right_square_bracket", "pan_graph_horizontal(16)", show=False),
        Binding("H", "pan_graph_horizontal(-40)", show=False),
        Binding("L", "pan_graph_horizontal(40)", show=False),
        Binding("y", "cycle_chart_y_mode(1)", show=False),
        Binding("Y", "cycle_chart_y_mode(-1)", show=False),
        Binding("x", "cycle_chart_axis(1)", show=False),
        Binding("X", "cycle_chart_axis(-1)", show=False),
    ]
    CSS_PATH = "styles/work_progress.tcss"

    def __init__(self, session_directory: Path) -> None:
        install_thin_scrollbar()
        resolved = session_directory.resolve()
        ansi_color, theme_name = resolve_tui_theme_config(resolved)
        super().__init__(ansi_color=ansi_color)
        install_forersi_ansi_themes(self)
        if theme_name in self.available_themes:
            self.theme = theme_name
        set_active_syntax_light_theme(not self.current_theme.dark)
        self.animation_level = "none"
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)

        self.session_directory = self.root_session_directory = resolved
        self.read_model = SessionReadModel(resolved)
        self.client_signals = ClientSignalsSnapshot()
        self.view_stack: list[tuple[Path, str | None]] = []
        self.root_inner_sessions: tuple[InnerSessionSummary, ...] = ()
        self.inner_panes = InnerSessionPaneRegistry()

        self.entry_archive_path = resolve_active_progress_runtime()
        self.entry_stamp_path = progress_runtime_stamp_path(self.entry_archive_path)
        self.entry_archive_sig: tuple[int, int] | None = None
        self.ui_package_mtime_ns = 0

        self.refresh_lock = asyncio.Lock()
        self.refresh_pending = False
        self._refresh_timer: Timer | None = None
        self._controls_timer: Timer | None = None
        self._deferred_refresh_timer: Timer | None = None
        self._background_tasks: set[asyncio.Task[object]] = set()
        self._initial_ppid = os.getppid()
        self._hidden_poll_skip = 0
        self._pending_hidden_redraw = False
        self._pool_version = 0
        self._last_dag_render_sig: object = None
        self._last_team_render_sig: object = None
        self._last_tab_labels_sig: MastheadTabLabelsSig | None = None
        self._last_overview_tick_sig: object = None
        self.last_data_signature: object = None
        self.reset_viewed_session_state()

        self.root_task_stop: TaskStop | None = None
        self.root_workflow_state: WorkflowState | None = None
        self.root_stop_reason: str | None = None
        self.root_standby_live = False
        self.last_root_workflow_sig: tuple[int, int] | None = None
        self.auto_resumed_quota_sigs: set[tuple[int, int]] = set()
        self.auto_resumed_child_quota_sigs: set[tuple[str, tuple[int, int]]] = set()
        self.last_pause_toast_at = 0.0
        self.resuming_session = False
        self._opening_budget_modal = False
        self.stopping_mode: Literal["pause", "finish"] | None = None
        self.root_stopping_mode: Literal["pause", "finish"] | None = None
        self.ssh_disconnect_error: str | None = None
        self.root_ssh_disconnect_error: str | None = None
        self.root_auto_resume = False
        self.root_pause_diag: PauseDiagnostic | None = None

        self.language_path = ui_language_path()
        self.language_mtime_ns: int | None = None
        self.language: UiLanguage = "en"
        self.graph_tabs_ready = False
        self.details_visible = True
        self.split_ratio, self.charts_split_ratio = 0.42, 0.68
        self.applied_split_key: tuple[int, bool, int] | None = None
        self.resizing_split = self.initial_redraw_done = False
        self.pointer_down_offset: tuple[int, int] | None = None
        self.pointer_button_down = self.pointer_dragged = False
        self.pointer_down_at = 0.0
        self.deferred_refresh_after_drag = False
        self.viewer_active, self.ssh_pty_viewer_active, self.presence_poll_tick = (
            not inside_forersi_pane(),
            False,
            0,
        )

    @property
    def pool(self) -> ExplorationPool | None:
        return self.read_model.pool

    @property
    def pool_version(self) -> int:
        return self._pool_version

    @property
    def watchdog_reports(self) -> WatchdogReports | None:
        return self.read_model.watchdog_reports

    @property
    def effective_items_by_id(self) -> dict[str, ExplorationItem]:
        if self.items_by_id:
            return self.items_by_id
        p = self.sidecar_projection
        return dict(p.target_items_by_id) if (p and p.target_items_by_id) else {}

    @property
    def effective_baselines(self) -> dict[ComparisonKey, MeasuredBaseline]:
        if self.baselines:
            return self.baselines
        p = self.sidecar_projection
        return dict(p.target_baselines) if (p and p.target_baselines) else {}

    @property
    def selected_exploration_item(self) -> ExplorationItem | None:
        if isinstance(self.selected, ExplorationItem):
            return self.selected
        return self.selected.item if isinstance(self.selected, CheckerVerdictNode) else None

    @property
    def selected_watchdog_report(self) -> Path | None:
        sel = self.selected
        if isinstance(sel, Path):
            return sel
        if isinstance(sel, WatchdogAuditNode):
            return sel.report_path
        if isinstance(sel, CheckerVerdictNode) and sel.report_path is not None:
            return sel.report_path
        p = self.sidecar_projection
        return (
            self.report_paths[-1] if (p and p.family == "checker" and self.report_paths) else None
        )

    @property
    def is_checker_report_view(self) -> bool:
        return self.sidecar_projection is not None and self.sidecar_projection.family == "checker"

    def resolve_item_record_path(self, item: ExplorationItem) -> tuple[Path, Path] | None:
        eid = item.exploration_id
        return self.item_record_paths.get(eid) if eid is not None else None

    def _sidecar_graph_nodes(self) -> tuple[GraphNode, ...]:
        p = self.sidecar_projection
        if p is None:
            return ()
        return (
            p.knowledge_nodes
            if p.family == "knowledge"
            else (p.checker_nodes if p.family == "checker" else p.watchdog_nodes)
        )

    @property
    def is_root_view(self) -> bool:
        return not self.view_stack

    @property
    def effective_viewed_stopping_mode(self) -> Literal["pause", "finish"] | None:
        if self.is_root_view and self.stopping_mode is not None:
            return self.stopping_mode
        return self.viewed_stopping_mode

    @property
    def show_live_progress(self) -> bool:
        return (
            self.task_stop is None
            and self.ssh_disconnect_error is None
            and self.effective_viewed_stopping_mode is None
            and self.workflow_state in (None, WorkflowState.RUNNING)
        )

    @property
    def effective_root_workflow_state(self) -> WorkflowState | None:
        return self.workflow_state if self.is_root_view else self.root_workflow_state

    @property
    def effective_root_task_stop(self) -> TaskStop | None:
        return self.task_stop if self.is_root_view else self.root_task_stop

    @property
    def can_resume_session(self) -> bool:
        stop = self.effective_root_task_stop
        if (
            self.effective_root_workflow_state == WorkflowState.RUNNING
            and stop is not None
            and stop.is_budget_limit
        ):
            return True
        return self.effective_root_workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def can_pause_session(self) -> bool:
        return (
            self.effective_root_workflow_state == WorkflowState.RUNNING
            and self.effective_root_task_stop is None
        )

    @property
    def can_finish_session(self) -> bool:
        stop = self.effective_root_task_stop
        return (stop is None or stop.is_budget_limit) and self.effective_root_workflow_state in {
            WorkflowState.RUNNING,
            WorkflowState.STOPPED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def is_completed_session(self) -> bool:
        return self.workflow_state == WorkflowState.COMPLETED or (
            self.task_stop is not None and self.task_stop.is_natural_completion
        )

    @property
    def provisional_nodes(self) -> tuple[ProvisionalNode, ...]:
        return self.node_projection.provisional_nodes

    @property
    def effective_stopping_mode(self) -> Literal["pause", "finish"] | None:
        if self.stopping_mode is not None:
            return self.stopping_mode
        if self.effective_root_workflow_state == WorkflowState.RUNNING:
            return self.root_stopping_mode
        return None

    def tr(self, text: str) -> str:
        return translate(text, self.language)

    def status_phase_label(self, status: DisplayStatus) -> str:
        return self.tr(STATUS_STYLES[status][0])

    def status_bucket_label(self, status: DisplayStatus) -> str:
        return self.node_projection.status_label_for_key(status)

    def node_visual(self, item: ExplorationItem) -> NodeVisualState:
        if item.exploration_id is not None and (
            c := self._node_visuals_by_id.get(item.exploration_id)
        ):
            return c
        return self.node_projection.visual_for(
            item,
            team_snapshot=self.team_snapshot,
            phase_timing_context=self.phase_timing_context,
            session_progress=self.session_progress,
            baselines=self.effective_baselines,
            items_by_id=self.effective_items_by_id,
        )

    def live_active_seconds(self, *, now_epoch: float | None = None) -> float | None:
        has_turns = any(
            m.state == "running" and m.turn_started_at_seconds is not None
            for m in self.team_snapshot.members
        )
        return self._live_clock.resolve(
            show_live_progress=self.show_live_progress,
            workflow_state=self.workflow_state,
            context=self.phase_timing_context,
            fallback_active_seconds=self.usage_summary.active_seconds,
            has_running_member_turns=has_turns,
            now_epoch=now_epoch,
        )

    def resolve_item_phase_timings(
        self,
        item: ExplorationItem | None,
        *,
        status: DisplayStatus | None = None,
        subphase: str | None = None,
        now_epoch: float | None = None,
    ) -> NodePhaseTimings:
        if item is None:
            return NodePhaseTimings()
        vis = self.node_visual(item)
        now = time.time() if now_epoch is None else now_epoch
        return resolve_node_phase_timings(
            item,
            status=(vis.status if status is None else status),
            subphase=(vis.subphase if subphase is None else subphase),
            inactive=bool(vis.inactive_label),
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=now),
            now_epoch=now,
            context=self.phase_timing_context,
        )

    def resolve_provisional_timing(
        self, node: ProvisionalNode, *, now_epoch: float | None = None
    ) -> tuple[int, bool]:
        now = time.time() if now_epoch is None else now_epoch
        return resolve_provisional_elapsed_seconds(
            node.turn_started_at_seconds,
            workgroup=node.workgroup,
            agent=node.agent,
            step=node.step,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=now),
            context=self.phase_timing_context,
        )

    async def focus_active_item_terminal(self, item: ExplorationItem) -> bool:
        return await focus_exploration_item_pane(
            self.root_session_directory,
            is_root_view=self.is_root_view,
            viewed_session_directory=self.session_directory,
            item=item,
            status=self.node_visual(item).status,
            show_live_progress=self.show_live_progress,
            team_snapshot=self.team_snapshot,
            root_inner_sessions=self.root_inner_sessions,
        )

    def active_nodes_timing_signature(
        self, *, include_minutes: bool, now_epoch: float | None = None
    ) -> tuple[tuple[object, ...], ...]:
        now = time.time() if now_epoch is None else now_epoch
        return build_active_nodes_timing_signature(
            self.items,
            self.node_projection,
            phase_timing_context=self.phase_timing_context,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=now),
            now_epoch=now,
            include_minutes=include_minutes,
        )

    def empty_message(self) -> str:
        if self.sidecar_projection is not None:
            fam_map = {
                "knowledge": "No knowledge entries yet",
                "checker": "Waiting for candidate reviews…",
                "watchdog": "Waiting for Watchdog check-in…",
            }
            return self.tr(fam_map[self.sidecar_projection.family])
        if self.show_live_progress and not self.items:
            if (slots := self.session_progress.explorer_slots) is not None:
                if slots[1] == 0:
                    return self.tr(
                        "New explorations are paused." if slots[0] else "Exploration is paused."
                    )
                return self.tr("Waiting for baseline #0 to be registered…")
            if not self.task_goal and not self.has_task_report:
                return self.tr("Waiting for task submission…")
        return self.tr("No explorations to display")

    def current_pause_diagnostic(self) -> PauseDiagnostic | None:
        return self.pause_diagnostic

    def root_pause_diagnostic(self) -> PauseDiagnostic | None:
        return self.pause_diagnostic if self.is_root_view else self.root_pause_diag

    def resolve_pause_alerts(self) -> PauseAlertResolution:
        return self.pause_alerts

    def compose(self) -> ComposeResult:
        with Horizontal(id="masthead"):
            self.charts_tab = Tab(self.tr("Progress charts"), id="charts-graph-tab")
            gt = Tabs(
                Tab(self.tr("Exploration graph"), id="exploration-graph-tab"),
                Tab(self.tr("Agent team"), id="team-graph-tab"),
                self.charts_tab,
                id="graph-tabs",
            )
            gt.can_focus = False
            yield gt
            for sid, vis in (("session-status", True), ("session-cost", False)):
                w = Static(id=sid, markup=False)
                w.auto_links = False
                w.display = vis
                yield w
        sb = Static(id="session-status-bar", markup=False)
        sb.auto_links = False
        sb.display = False
        yield sb
        pb = Horizontal(id="pause-bar")
        pb.display = False
        with pb:
            pt = Static(id="pause-bar-text", markup=False)
            pt.auto_links = False
            yield pt
            with Horizontal(id="pause-bar-actions"):
                for bid, lbl, cls, vis in (
                    ("pause-btn-details", "Details", "pause-secondary-btn", False),
                    ("pause-btn-primary", "▶ Resume", "", True),
                    ("pause-btn-autoresume", "○ Auto-resume", "pause-secondary-btn", True),
                    ("pause-btn-settings", "Accounts & budgets", "pause-secondary-btn", True),
                ):
                    b = Button(Text(f"[{self.tr(lbl)}]"), id=bid, classes=cls)
                    b.can_focus, b.display = False, vis
                    yield b
        with ProgressPanels(id="progress-panels"):
            with Vertical(id="graphs"):
                yield EmptyBrandState(self.tr("No explorations to display"), id="empty")
                for w in (ExplorationGraph(), AgentTeamGraph(), ProgressChartsView()):
                    w.display = False
                    yield w
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                with Horizontal(id="graph-zoom"):
                    for lbl, bid, act in (
                        ("[−]", "graph-zoom-out", "app.zoom_graph(-1)"),
                        ("[100%]", "graph-zoom-reset", "app.zoom_graph(0)"),
                        ("[+]", "graph-zoom-in", "app.zoom_graph(1)"),
                    ):
                        b = Button(Text(lbl), id=bid, action=act)
                        b.can_focus = False
                        yield b
                tb = Button(self._details_toggle_label(), id="toggle-details")
                tb.can_focus = False
                yield tb
            yield ProgressDetails()

    async def on_mount(self) -> None:
        self.graph = self.query_one(ExplorationGraph)
        self.team_graph = self.query_one(AgentTeamGraph)
        self.charts_view = self.query_one(ProgressChartsView)
        self.details = self.query_one(ProgressDetails)
        if inside_forersi_pane():
            await asyncio.to_thread(hide_charts_overlay, self.root_session_directory, force=True)
        await self._sync_language_async(apply=False)
        await self._sync_client_signals(apply_theme=True)
        await self.sync_terminal_client_presence()
        await self.refresh_items()
        if not self.initial_redraw_done:
            self.redraw()
        if self.graph.display:
            self.graph.focus()
        self._refresh_timer = self.set_interval(1.0, self.refresh_items)
        self._controls_timer = self.set_interval(0.4, self.poll_ui_controls)
        self.call_after_refresh(lambda: setattr(self, "graph_tabs_ready", True))
        self.call_after_refresh(self.apply_split)
        self.call_after_refresh(self.graph.center_initial_viewport)

    def _spawn_background_task(self, coro: Coroutine[Any, Any, object]) -> asyncio.Task[object]:
        t: asyncio.Task[object] = asyncio.create_task(coro)
        self._background_tasks.add(t)
        t.add_done_callback(self._background_tasks.discard)
        return t

    def _schedule_refresh(self, delay: float) -> None:
        if self._deferred_refresh_timer is not None:
            self._deferred_refresh_timer.stop()
            self._deferred_refresh_timer = None
        if delay <= 0.0:
            self.call_later(self.refresh_items)
        else:
            self._deferred_refresh_timer = self.set_timer(delay, self.refresh_items)

    async def on_unmount(self) -> None:
        self.refresh_pending = False
        for t in (self._deferred_refresh_timer, self._refresh_timer, self._controls_timer):
            if t is not None:
                t.stop()
        self._deferred_refresh_timer = self._refresh_timer = self._controls_timer = None
        pending = tuple(self._background_tasks)
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._background_tasks.clear()
        await self.inner_panes.close()
        if inside_forersi_pane():
            await asyncio.to_thread(hide_charts_overlay, self.root_session_directory, force=True)
        async with self.refresh_lock:
            await self.read_model.close()

    def reset_viewed_session_state(self) -> None:
        self.team_snapshot = AgentTeamSnapshot()
        self.node_projection = NodeStatusProjection()
        self._node_visuals_by_id: dict[str, NodeVisualState] = {}
        self._status_overflow_active = False
        self.phase_timing_context = SessionPhaseTimingContext()
        self._live_clock = LiveActiveClock()
        self.node_inner_sessions: dict[str, tuple[NodeInnerSession, ...]] = {}
        self.reference_models: dict[str, str] = {}
        self.viewed_auto_resume = False
        self.pause_diagnostic: PauseDiagnostic | None = None
        self.pause_alerts = PauseAlertResolution(None, None, None)
        self.pause_at_cost_usd: float | None = None
        self.pause_effective_spent_usd: float | None = None
        self.pause_segment_usd: tuple[float, float] | None = None
        self.active_graph_mode: Literal["exploration", "team", "charts"] = "exploration"
        self.user_selected_graph_tab = False
        self.session_progress = SessionProgress()
        self.task_goal = self.workflow_name = self.last_pause_masthead = ""
        self.task_budgets = TaskBudgets()
        self.task_stop: TaskStop | None = None
        self.supports_progress_charts = self.standby_live = self.has_task_report = False
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.viewed_stopping_mode: Literal["pause", "finish"] | None = None
        self.ssh_disconnect_error = None
        self.last_workflow_sig: tuple[int, int] | None = None
        self.published_controls: SidebarControlTuple | None = None
        self.usage_summary = SessionUsageSummary()
        self.report_paths: list[Path] = []
        self.report_timestamps: dict[Path, str] = {}
        self.item_record_paths: dict[str, tuple[Path, Path]] = {}
        self.knowledge_entries: list[KnowledgeEntry] = []
        self.shared_entries: list[SharedDocEntry] = []
        self.items: list[ExplorationItem] = []
        self.items_by_id: dict[str, ExplorationItem] = {}
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.comparable_groups: dict[ComparisonKey, list[Observation]] = {}
        self.resource_telemetry: ResourceTelemetrySnapshot | None = None
        self.inner_experiment_pulse: InnerExperimentPulse | None = None
        self.inner_experiment_pulse_polled = False
        self.sidecar_projection: SidecarViewProjection | None = None
        self.selected: GraphNode | None = None
        self.last_data_signature = self._last_dag_render_sig = self._last_team_render_sig = None
        self._last_tab_labels_sig = None
        self._last_overview_tick_sig = None
        self._last_pool_revision = -1
        self._pool_version += 1

    def is_independently_actionable_session(self, target_dir: Path | None = None) -> bool:
        resolved = (target_dir or self.session_directory).resolve()
        if resolve_enclosing_parent_session_dir(resolved) is not None:
            return False
        if resolved == self.root_session_directory:
            return True
        m = next((s for s in self.root_inner_sessions if s.directory == resolved), None)
        return m.actionable if m is not None else True

    async def _switch_viewed_session(
        self,
        target_dir: Path,
        *,
        next_stack: list[tuple[Path, str | None]],
        return_node_id: str | None = None,
        focus_graph: bool = False,
    ) -> None:
        async with self.refresh_lock:
            resolved = target_dir.resolve()
            self.view_stack, self.session_directory = next_stack, resolved
            await self.read_model.rebind(resolved)
            self.reset_viewed_session_state()
            if hasattr(self, "graph"):
                self.graph.initial_viewport_centered = False
            if hasattr(self, "charts_view"):
                self.charts_view.reset_for_session()
            self.details.file_cache.clear()
            self.details.workspace_progress_cache.clear()
            self.details.pane_signatures.clear()
            self.details.pane_render_history.clear()
            self.details.disclosed_lines_cache.clear()
            self.details.overview_static_cache = self.details.overview_benchmark_cache = None
            self.details.reset_node_state()
            await self.sync_sidebar_resume_metadata()
            await self.poll_session_state()
        target_item = (
            next((it for it in self.items if it.exploration_id == return_node_id), None)
            if return_node_id
            else None
        )
        self.redraw(selection=target_item)
        if focus_graph:
            self._focus_active_upper_graph()

    async def action_open_inner_session(self, session_name: str, from_node_id: str = "") -> None:
        res = await asyncio.to_thread(
            resolve_inner_target_directory,
            self.session_directory,
            self.root_inner_sessions,
            self.node_inner_sessions,
            session_name,
        )
        if res is None or res[0].resolve() == self.session_directory:
            return
        sel_id = (
            self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
        )
        ret = from_node_id.strip() or sel_id or res[1]
        await self._switch_viewed_session(
            res[0], next_stack=[*self.view_stack, (self.session_directory, ret)], focus_graph=True
        )

    async def action_return_parent_session(self) -> None:
        if not self.view_stack:
            return
        pdir, ret = self.view_stack[-1]
        await self._switch_viewed_session(
            pdir, next_stack=self.view_stack[:-1], return_node_id=ret, focus_graph=True
        )

    async def _enclosing_terminal_lost(self) -> bool:
        fallback = self.root_session_directory.name
        ppid = self._initial_ppid

        def _pane_alive() -> bool:
            return enclosing_viewer_pane_alive(
                active_terminal_session_name(fallback),
                ppid,
                in_managed_pane=inside_forersi_pane(),
            )

        return not await asyncio.to_thread(_pane_alive)

    async def refresh_items(self) -> None:
        if await self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self.initial_redraw_done and not self.viewer_active:
            self._hidden_poll_skip += 1
            if self._hidden_poll_skip < 5:
                return
            self._hidden_poll_skip = 0
        else:
            self._hidden_poll_skip = 0
        if self.initial_redraw_done and self.pointer_button_down:
            if (
                self.pointer_down_at > 0.0
                and (time.monotonic() - self.pointer_down_at) <= MAX_SELECTION_REFRESH_DEFER_SECONDS
            ):
                self.deferred_refresh_after_drag = True
                return
            self.release_stale_pointer_drag()
        if self.refresh_lock.locked():
            self.refresh_pending = True
            return
        async with self.refresh_lock:
            while True:
                self.refresh_pending = False
                await self.poll_session_state()
                if not self.refresh_pending:
                    break

    def _apply_snapshot_fields(self, snap: SessionViewSnapshot) -> None:
        self.items = list(snap.items)
        self.items_by_id = {
            it.exploration_id: it for it in self.items if it.exploration_id is not None
        }
        self.session_progress = snap.session_progress
        self.baselines, self.comparable_groups = snap.baselines, snap.comparable_groups
        self.task_goal, self.task_budgets, self.task_stop = (
            snap.task_goal,
            snap.task_budgets,
            snap.task_stop,
        )
        self.workflow_name, self.supports_progress_charts = (
            snap.workflow_name,
            snap.supports_progress_charts,
        )
        self.workflow_state, self.standby_live, self.stop_reason = (
            snap.workflow_state,
            snap.standby_live,
            snap.stop_reason,
        )
        self.viewed_stopping_mode = snap.stopping_mode
        self.report_paths = list(snap.report_paths)
        self.report_timestamps = dict(snap.report_timestamps)
        self.item_record_paths = dict(snap.item_record_paths)
        self.has_task_report, self.usage_summary = snap.has_task_report, snap.usage_summary
        self.knowledge_entries, self.shared_entries = (
            list(snap.knowledge_entries),
            list(snap.shared_entries),
        )
        self.team_snapshot, self.node_projection = snap.team_snapshot, snap.node_projection
        self._node_visuals_by_id = snap.node_projection.status_map()
        self.phase_timing_context = snap.phase_timing_context
        self.node_inner_sessions = snap.node_inner_sessions
        self.resource_telemetry = snap.resource_telemetry
        self.inner_experiment_pulse = snap.inner_experiment_pulse
        self.inner_experiment_pulse_polled = True
        self.sidecar_projection = snap.sidecar_projection
        self.last_workflow_sig = snap.workflow_signature
        self.last_root_workflow_sig = snap.root_workflow_signature
        self.root_workflow_state = snap.root_workflow_state
        self.root_standby_live = snap.root_standby_live
        self.root_stop_reason, self.root_task_stop = snap.root_stop_reason, snap.root_task_stop
        self.root_stopping_mode = snap.root_stopping_mode
        self.ssh_disconnect_error = snap.ssh_disconnect_error
        self.root_ssh_disconnect_error = snap.root_ssh_disconnect_error
        self.reference_models = snap.reference_models
        self.viewed_auto_resume, self.root_auto_resume = (
            snap.viewed_auto_resume,
            snap.root_auto_resume,
        )
        self.pause_diagnostic = snap.pause_diagnostic
        self.root_pause_diag = snap.root_pause_diagnostic
        self.pause_alerts = snap.pause_alerts
        self.pause_at_cost_usd = snap.pause_at_cost_usd
        self.pause_effective_spent_usd = snap.pause_effective_spent_usd
        self.pause_segment_usd = snap.pause_segment_usd

    async def poll_session_state(self) -> None:
        await self._sync_language_async()
        task = asyncio.create_task(
            self.read_model.poll(
                is_root_view=self.is_root_view,
                language=self.language,
                entry_archive_path=self.entry_archive_path,
            )
        )
        try:
            snap = await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=True)
            raise
        if self.read_model.closed or not self.query("#session-status"):
            return
        if self.entry_archive_sig is None:
            self.entry_archive_sig = snap.archive_stamp_sig
        elif (
            snap.archive_stamp_sig is not None and snap.archive_stamp_sig != self.entry_archive_sig
        ):
            self.exit("reload")
            return
        if self.ui_package_mtime_ns == 0:
            self.ui_package_mtime_ns = snap.ui_package_mtime_ns
        elif snap.ui_package_mtime_ns > self.ui_package_mtime_ns:
            self.exit("reload")
            return

        prev_state, prev_wf = self.workflow_state, self.last_workflow_sig
        clock_changed = round(snap.usage_summary.active_seconds or 0.0) != round(
            self.usage_summary.active_seconds or 0.0
        )
        next_sig = snap.data_signature()
        changed = snap.pool_changed or (next_sig != self.last_data_signature)
        if (
            snap.pool_changed
            or snap.pool_revision != self._last_pool_revision
            or len(snap.items) != len(self.items)
        ):
            self._pool_version += 1
        self._last_pool_revision = snap.pool_revision
        self.last_data_signature = next_sig
        self._apply_snapshot_fields(snap)

        if snap.client_signals != self.client_signals:
            await self._apply_client_signals(snap.client_signals, apply_theme=True)

        pd = self.pause_diagnostic
        cur_mh = pd.short_masthead if pd is not None else ""
        if cur_mh != self.last_pause_masthead:
            self.last_pause_masthead = cur_mh
            changed = True
        if (
            pd is not None
            and pd.kind in ("quota", "auth", "budget", "deadline")
            and prev_wf is not None
            and snap.workflow_signature != prev_wf
            and (prev_state == WorkflowState.RUNNING or not snap.standby_live)
            and (time.monotonic() - self.last_pause_toast_at) > 3.5
        ):
            self.last_pause_toast_at = time.monotonic()
            self.notify(pd.toast, severity="warning", timeout=8.0)

        rd = self.root_pause_diagnostic()
        if (
            rd is not None
            and rd.auto_resume_ready
            and snap.root_workflow_signature is not None
            and snap.root_workflow_signature not in self.auto_resumed_quota_sigs
            and self.can_resume_session
            and not self.resuming_session
            and self.stopping_mode is None
            and inside_forersi_pane()
        ):
            self.auto_resumed_quota_sigs.add(snap.root_workflow_signature)
            self.call_later(lambda: self._spawn_background_task(self.action_resume_session()))

        if (
            self.stopping_mode == "pause" and self.root_workflow_state != WorkflowState.RUNNING
        ) or (
            self.stopping_mode == "finish"
            and (
                (self.root_task_stop is not None and not self.root_task_stop.is_budget_limit)
                or self.root_workflow_state in (WorkflowState.COMPLETED, WorkflowState.FAILED)
                or (
                    self.root_workflow_state != WorkflowState.RUNNING
                    and not self.root_standby_live
                    and self.root_stopping_mode is None
                )
            )
        ):
            self.stopping_mode = None
            changed = True

        if self._sync_node_projection_for_live_state():
            changed = True

        if snap.root_inner_sessions != self.root_inner_sessions:
            self.root_inner_sessions = snap.root_inner_sessions
            if self.is_root_view:
                changed = True

        if self.effective_stopping_mode is None and inside_forersi_pane():
            for cname, cparent, dsig in snap.due_child_auto_resumes:
                if (cname, dsig) not in self.auto_resumed_child_quota_sigs:
                    self.auto_resumed_child_quota_sigs.add((cname, dsig))
                    self._spawn_background_task(resume_child_session(cparent / cname))

        charts_shown = self.charts_tab.display and not self.charts_tab.has_class("-hidden")
        if self.charts_view.charts_tab_available() != charts_shown or (
            self.active_graph_mode == "charts"
            and self.charts_view.inline_charts_available() != self.charts_view.display
        ):
            changed = True

        if not self.show_live_progress:
            self._live_clock.reset_live_watermark()
        now = time.time()
        lc = self.live_active_seconds(now_epoch=now)
        lsec = int(lc) if lc is not None else int(now)
        ticked = self.show_live_progress and lsec != self._live_clock.last_tick_second
        if self.show_live_progress:
            self._live_clock.last_tick_second = lsec

        has_any = bool(
            self._sidecar_graph_nodes() or self.items or self.provisional_nodes or self.report_paths
        )
        if changed or (self.selected is None and has_any):
            if self.viewer_active or not self.initial_redraw_done:
                self._pending_hidden_redraw = False
                self.redraw()
            else:
                self._pending_hidden_redraw = True
            if snap.pool_changed and self.viewer_active and self.active_graph_mode != "charts":
                self.charts_view.prewarm_selected_chart()
        elif self.viewer_active:
            if clock_changed:
                self.update_cost_badge()
            if ticked and self.active_graph_mode == "exploration":
                self.graph.tick_live_durations(now_epoch=now)
            if self.details_visible and self._should_refresh_details_on_tick(
                clock_changed=clock_changed, ticked=ticked, now=now
            ):
                self.details.show_selection()

        await self.sync_sidebar_resume_metadata()
        self.presence_poll_tick += 1
        if self.presence_poll_tick >= 3 or not self.viewer_active:
            self.presence_poll_tick = 0
            await self.sync_terminal_client_presence()
        if (
            self.root_inner_sessions
            or self.inner_panes.has_mounted_panes
            or not self.inner_panes.reconciled_server_panes
        ):
            await self.sync_inner_session_sidebar_panes()
        if self.details_visible and self.viewer_active:
            await self.details.refresh_file()

    def _should_refresh_details_on_tick(
        self, *, clock_changed: bool, ticked: bool, now: float
    ) -> bool:
        tab = self.details.tab
        if tab == "cost-tab":
            return clock_changed or ticked
        if not ticked:
            return False
        if tab == "overview-tab":
            tsig = (
                self._pool_version,
                round(self.usage_summary.active_seconds or 0.0) // 60,
                self.active_nodes_timing_signature(include_minutes=True, now_epoch=now),
            )
            if tsig == self._last_overview_tick_sig:
                return False
            self._last_overview_tick_sig = tsig
            return True
        if tab not in ("proposal-tab", "experiment"):
            return False
        if isinstance(self.selected, ProvisionalNode):
            return True
        si = self.selected_exploration_item
        return (
            si is not None
            and self.resolve_item_phase_timings(si, now_epoch=now).active_phase is not None
        )

    def redraw(self, selection: GraphNode | None = None, *, node_clicked: bool = False) -> None:
        self.initial_redraw_done = True
        sel = self.selected if selection is None else selection
        if self.sidecar_projection is not None:
            snodes = self._sidecar_graph_nodes()
            sel = next((n for n in snodes if nodes_equal(n, sel)), None)
            if sel is None and snodes:
                fam = self.sidecar_projection.family
                if fam == "knowledge":
                    sel = snodes[0]
                elif fam == "checker":
                    sel = next(
                        (
                            n
                            for n in snodes
                            if isinstance(n, CheckerVerdictNode) and n.verdict == "reviewing"
                        ),
                        next(
                            (
                                n
                                for n in reversed(snodes)
                                if isinstance(n, CheckerVerdictNode)
                                and n.verdict != "knowledge_verified"
                                and n.exploration_id != "0"
                            ),
                            snodes[-1],
                        ),
                    )
                else:
                    sel = snodes[-1]
        else:
            sel = self._resolve_dag_selection(sel)

        if not nodes_equal(sel, self.selected):
            self.details.reset_node_state()
        self.selected = sel
        self._sync_node_projection_for_live_state()
        self.render_active_upper_graph(
            selection=sel, allow_auto_fallback=not self.user_selected_graph_tab
        )
        self.show_session_status()
        self.details.sync_tabs_for_selection(node_clicked=node_clicked)
        self.apply_split()
        if (
            not self.graph.initial_viewport_centered
            and self.graph.display
            and self.graph.node_regions
        ):
            self.call_after_refresh(self.graph.center_initial_viewport)
        self.details.show_selection()

    def _resolve_dag_selection(self, sel: GraphNode | None) -> GraphNode | None:
        vis, prov = self.items, self.provisional_nodes
        if isinstance(sel, Path) and sel in self.report_paths:
            return sel
        if isinstance(sel, ProvisionalNode):
            if (mp := next((p for p in prov if nodes_equal(p, sel)), None)) is not None:
                return mp
            root_ag = sel.prior_agents[0] if sel.prior_agents else sel.agent
            pre, seat, _ = parse_member_seat_and_generation(root_ag)
            matched = next(
                (
                    it
                    for it in reversed(vis)
                    if it.exploration_id is not None
                    and not it.reused_from
                    and not it.branch_stop_reason
                    and it.status not in ("mature", "reference", "retired", "rejected")
                    and item_matches_provisional_seat(
                        it, workgroup=sel.workgroup, agent=sel.agent, prefix=pre.lower(), seat=seat
                    )
                ),
                None,
            )
            if matched is not None:
                return matched
        elif (
            isinstance(sel, ExplorationItem)
            and (m := next((it for it in vis if it.exploration_id == sel.exploration_id), None))
            is not None
        ):
            return m
        if vis:
            return vis[0]
        if prov:
            return prov[0]
        return self.report_paths[-1] if self.report_paths else None

    def render_active_upper_graph(
        self, *, selection: GraphNode | None, allow_auto_fallback: bool
    ) -> None:
        snodes = self._sidecar_graph_nodes()
        prov = () if self.sidecar_projection is not None else self.provisional_nodes
        has_g = (
            bool(snodes)
            if self.sidecar_projection is not None
            else bool(self.items or prov or self.report_paths)
        )
        has_t = bool(
            self.team_snapshot.members
            or self.team_snapshot.context_cards
            or self.team_snapshot.pending_explorer_slots > 0
        )
        c_sup = self.charts_view.charts_tab_available()
        has_c = c_sup and self.charts_view.inline_charts_available()

        if self.active_graph_mode == "charts" and not c_sup:
            self.user_selected_graph_tab, allow_auto_fallback = False, True
        if allow_auto_fallback:
            self.active_graph_mode = "team" if (not has_g and has_t) else "exploration"
        gt = self.query_one("#graph-tabs", Tabs)
        with gt.prevent(Tabs.TabActivated):
            if gt.active != GRAPH_MODE_TO_TAB_ID[self.active_graph_mode]:
                gt.active = GRAPH_MODE_TO_TAB_ID[self.active_graph_mode]
            self.charts_tab.display = c_sup
            if c_sup and self.charts_tab.has_class("-hidden"):
                gt.show("charts-graph-tab")
            elif not c_sup and not self.charts_tab.has_class("-hidden"):
                gt.hide("charts-graph-tab")

        mode = self.active_graph_mode
        if mode == "team":
            tsig = (
                self.team_snapshot,
                self.show_live_progress,
                self.is_completed_session,
                self.standby_live,
                self.language,
            )
            if tsig != self._last_team_render_sig:
                self._last_team_render_sig = tsig
                self.team_graph.show_team(
                    self.team_snapshot,
                    live=self.show_live_progress,
                    completed=self.is_completed_session,
                    standby_live=self.standby_live,
                )
        elif mode == "charts":
            self.charts_view.refresh()
        else:
            now = time.time()
            tsig_dag = build_active_nodes_timing_signature(
                self.items,
                self.node_projection,
                phase_timing_context=self.phase_timing_context,
                show_live_progress=self.show_live_progress,
                live_active_seconds=self.live_active_seconds(now_epoch=now),
                now_epoch=now,
                include_minutes=False,
            )
            dsig = (
                self._pool_version,
                self.language,
                self.graph.zoom_percent,
                self.graph.provisional_viewport_width_cap() if prov else None,
                self.show_live_progress,
                self.is_completed_session,
                self.task_stop.is_budget_limit if self.task_stop is not None else None,
                self.session_progress.blocked_experiments,
                tuple(self.report_paths),
                self.node_inner_sessions,
                tsig_dag,
                self.sidecar_projection.graph_signature() if self.sidecar_projection else None,
            )
            if dsig != self._last_dag_render_sig:
                self._last_dag_render_sig = dsig
                self.graph.show_items(
                    self.items,
                    selection,
                    self.report_paths,
                    provisional_nodes=prov,
                    sidecar_projection=self.sidecar_projection,
                )
            else:
                if not nodes_equal(selection, self.graph.selected):
                    self.graph.update_selection(selection)
                if self.show_live_progress:
                    self.graph.tick_live_durations()

        empty = self.query_one("#empty", EmptyBrandState)
        self.graph.display = mode == "exploration" and has_g
        self.team_graph.display = mode == "team" and has_t
        self.charts_view.display = mode == "charts" and has_c
        if not self.charts_view.display:
            self.charts_view.hide_overlay()
        show_empty = not (self.graph.display or self.team_graph.display or self.charts_view.display)
        empty.display = show_empty
        if show_empty:
            msg = (
                self.tr("No team members to display")
                if mode == "team"
                else (
                    self.tr("No measured metrics to plot yet")
                    if mode == "charts"
                    else self.empty_message()
                )
            )
            empty.set_message(msg)
        self.graph.sync_animation_timer()
        self.team_graph.sync_animation_timer()
        self.query_one("#graph-zoom").display = self.graph.display
        zo = self.query_one("#graph-zoom-out", Button)
        zr = self.query_one("#graph-zoom-reset", Button)
        zi = self.query_one("#graph-zoom-in", Button)
        zo.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[0]
        zi.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[-1]
        zr.label = Text(f"[{self.graph.zoom_percent}%]")
        zo.tooltip, zr.tooltip, zi.tooltip = (
            self.tr("Zoom out (-)"),
            self.tr("Reset zoom (0)"),
            self.tr("Zoom in (+)"),
        )

    def action_zoom_graph(self, step: int) -> None:
        if self.graph.display:
            self.graph.focus()
            if self.graph.change_zoom(step):
                self._last_dag_render_sig = None
                self.redraw()
                self.graph.call_after_refresh(self.graph.reveal_selection)

    @on(Tabs.TabActivated, "#graph-tabs")
    def on_graph_tab_activated(self, event: Tabs.TabActivated) -> None:
        event.stop()
        if not self.graph_tabs_ready or event.tab.id is None:
            return
        self.user_selected_graph_tab = True
        self.active_graph_mode = (
            "team"
            if event.tab.id == "team-graph-tab"
            else ("charts" if event.tab.id == "charts-graph-tab" else "exploration")
        )
        self.show_session_status()
        self.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)
        self.apply_split()

    def action_switch_upper_view(self, mode: str) -> None:
        tid = GRAPH_MODE_TO_TAB_ID.get(mode)
        hidden_charts = mode == "charts" and (
            not self.charts_tab.display or self.charts_tab.has_class("-hidden")
        )
        if tid and not hidden_charts:
            self.query_one("#graph-tabs", Tabs).active = tid

    async def action_activate_team_member(
        self,
        workgroup: str,
        agent: str,
        fallback_item_id: str = "",
        subworkflow_name: str = "",
        prior_agents: Sequence[str] = (),
    ) -> None:
        priors, subwf = tuple(prior_agents), subworkflow_name
        if (not priors or not subwf) and (
            m := next(
                (
                    m
                    for m in self.team_snapshot.members
                    if m.workgroup == workgroup and (m.agent == agent or agent in m.prior_agents)
                ),
                None,
            )
        ) is not None:
            priors = priors or (m.prior_agents if m.agent == agent else (*m.prior_agents, m.agent))
            subwf = subwf or m.subworkflow_name
        focused = await focus_team_member_pane(
            self.root_session_directory,
            is_root_view=self.is_root_view,
            viewed_session_directory=self.session_directory,
            workgroup=workgroup,
            agent=agent,
            root_inner_sessions=self.root_inner_sessions,
            explicit_inner_session=subwf,
            fallback_agents=priors,
        )
        if not focused and subwf:
            await self.action_open_inner_session(subwf)
        elif not focused and fallback_item_id:
            await self.action_jump_to_node(fallback_item_id, "proposal-tab")

    async def activate_team_context_action(self, action_token: str) -> None:
        if action_token == "open_parent" and self.view_stack:
            await self.action_return_parent_session()
            return
        if action_token in ("open_parent", "open_target"):
            tdir = (
                self.sidecar_projection.target_session_directory
                if self.sidecar_projection
                else None
            )
            if tdir is not None and tdir != self.session_directory:
                await self._switch_viewed_session(
                    tdir,
                    next_stack=[*self.view_stack, (self.session_directory, None)],
                    focus_graph=True,
                )
        elif (
            action_token.startswith("detail_tab:")
            and (tid := action_token.removeprefix("detail_tab:").strip())
            and tid in TAB_PANES
        ):
            await self.action_open_detail_tab(tid)

    def action_select_chart_metric(self, index: int) -> None:
        self.charts_view.select_metric_index(index)

    def action_cycle_chart_metric(self, delta: int) -> None:
        self.charts_view.cycle_metric(delta)

    def action_set_chart_axis(self, axis: str) -> None:
        self.charts_view.set_axis_mode(axis)

    def action_cycle_chart_axis(self, delta: int = 1) -> None:
        if self.active_graph_mode == "charts":
            self.charts_view.cycle_axis_mode(delta)

    def action_set_chart_y_mode(self, mode: str) -> None:
        if (
            self.charts_view.set_y_mode(mode)
            and self.details_visible
            and self.details.tab == "overview-tab"
        ):
            self.details.show_selection()

    def action_cycle_chart_y_mode(self, delta: int = 1) -> None:
        if (
            self.charts_view.cycle_y_mode(delta)
            and self.details_visible
            and self.details.tab == "overview-tab"
        ):
            self.details.show_selection()

    def action_set_chart_kind(self, kind: str) -> None:
        self.charts_view.set_chart_kind(kind)
        if self.details_visible and self.details.tab == "overview-tab":
            self.details.show_selection()

    async def action_open_chart_png(self, kind: str) -> None:
        await self.charts_view.open_chart_png(kind)

    async def action_open_metric_chart_png(
        self, condition: str, metric: str, unit: str, direction: str, kind: str = ""
    ) -> None:
        await self.charts_view.open_chart_png(
            kind or self.charts_view.chart_kind, key=(condition, metric, unit, direction)
        )

    async def select_node(self, selection: GraphNode) -> None:
        node_changed, leaving = (
            not nodes_equal(selection, self.selected),
            self.details.tab in SESSION_TABS,
        )
        if node_changed:
            self.details.reset_node_state()
        self.selected = selection
        self.graph.update_selection(selection)
        kb = (
            selection.entry
            if isinstance(selection, KnowledgeCardNode)
            else (
                selection.knowledge_entry
                if (
                    isinstance(selection, CheckerVerdictNode)
                    and selection.verdict == "knowledge_verified"
                )
                else None
            )
        )
        if kb is not None:
            self.details.expanded_knowledge_keys.add(kb.unique_key)
            cat = localize_knowledge_category(kb.category_title, self.language)
            for k in (
                "kb:all",
                "kb:session",
                "kb:mounted",
                f"kb:all:cat:{cat}",
                f"kb:session:cat:{cat}",
                f"kb:mounted:cat:{cat}",
            ):
                self.details.section_states[k] = True
        self.details.sync_tabs_for_selection(node_clicked=True)
        self.apply_split()
        self.details.show_selection()
        if node_changed or leaving:
            self.details.scroll_active_home()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()

    async def on_exploration_graph_selected(self, event: ExplorationGraph.Selected) -> None:
        await self.select_node(event.item)

    async def _toggle_expanded_key(
        self, target_set: set[str], key: str, *, discard_companions: bool = False
    ) -> None:
        if key in target_set:
            target_set.remove(key)
            if discard_companions:
                self.details.discard_entry_companion_keys(key)
            self.details.show_selection()
            return
        target_set.add(key)
        await self.details.refresh_file()
        self.details.show_selection()

    def _collapse_knowledge_key(
        self, target_set: set[str], key: str, action: str, *, discard_companions: bool = False
    ) -> None:
        if key not in target_set:
            return
        by = self.details.query_one("#knowledge-pane", VerticalScroll).scroll_y
        target_set.discard(key)
        if discard_companions:
            self.details.discard_entry_companion_keys(key)
        self.details.show_selection()
        self.details.scroll_anchor_if_above(
            "knowledge-pane", "knowledge-body", action, before_scroll_y=by
        )

    async def action_toggle_knowledge_entry(self, entry_key: str) -> None:
        await self._toggle_expanded_key(
            self.details.expanded_knowledge_keys, entry_key, discard_companions=True
        )

    def action_collapse_knowledge_entry(self, entry_key: str) -> None:
        self._collapse_knowledge_key(
            self.details.expanded_knowledge_keys,
            entry_key,
            f"app.toggle_knowledge_entry({entry_key!r})",
            discard_companions=True,
        )

    async def action_toggle_knowledge_asset(self, asset_key: str) -> None:
        await self._toggle_expanded_key(self.details.expanded_knowledge_asset_keys, asset_key)

    def action_collapse_knowledge_asset(self, asset_key: str) -> None:
        self._collapse_knowledge_key(
            self.details.expanded_knowledge_asset_keys,
            asset_key,
            f"app.toggle_knowledge_asset({asset_key!r})",
        )

    async def action_toggle_shared_entry(self, entry_key: str) -> None:
        e = next((x for x in self.shared_entries if x.key == entry_key), None)
        is_open = (
            self.details.is_shared_entry_expanded(e)
            if e is not None
            else (entry_key in self.details.expanded_shared_keys)
        )
        self.details.toggled_shared_keys.add(entry_key)
        if is_open:
            self.details.expanded_shared_keys.discard(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_shared_keys.add(entry_key)
        await self.details.refresh_file()
        self.details.show_selection()

    def action_toggle_section(self, section_key: str, default_expanded: bool = True) -> None:
        was = self.details.is_section_expanded(section_key, default=default_expanded)
        anc = {
            "overview:goal_full": "app.toggle_section('overview:goal', True)",
            "overview:pause_diag_full": "app.toggle_section('overview:pause_diag', True)",
        }.get(section_key)
        by = (
            self.details.query_one("#overview-pane", VerticalScroll).scroll_y
            if (was and anc)
            else 0.0
        )
        self.details.toggle_section(section_key, default=default_expanded)
        self.details.show_selection()
        if was and anc is not None:
            self.details.scroll_anchor_if_above(
                "overview-pane", "overview-body", anc, before_scroll_y=by
            )

    async def _jump_and_reveal(
        self, target: GraphNode, *, node_tab: NodeTabId | None = None
    ) -> None:
        switched = self.active_graph_mode != "exploration"
        if switched:
            self.user_selected_graph_tab, self.active_graph_mode = True, "exploration"
            self.redraw(target, node_clicked=True)
        if node_tab is not None:
            self.details.node_tab = node_tab
        await self.select_node(target)
        if self.active_graph_mode == "exploration":
            self.graph.reveal_selection()
            if switched:
                self.graph.call_after_refresh(self.graph.reveal_selection)

    async def action_jump_to_node(
        self, exploration_id: str, target_tab: NodeTabId = "proposal-tab"
    ) -> None:
        target: GraphNode | None = next(
            (it for it in self.items if it.exploration_id == exploration_id), None
        )
        if target is None and self.sidecar_projection is not None:
            target = next(
                (
                    n
                    for n in self.sidecar_projection.checker_nodes
                    if n.exploration_id == exploration_id
                ),
                None,
            )
        if target is not None:
            resolved_tab: NodeTabId = (
                target_tab
                if target_tab in ("proposal-tab", "experiment", "watchdog-tab")
                else "proposal-tab"
            )
            await self._jump_and_reveal(target, node_tab=resolved_tab)

    async def action_jump_to_provisional(self, workgroup: str, agent: str) -> None:
        target = next(
            (
                p
                for p in self.provisional_nodes
                if p.workgroup == workgroup and (p.agent == agent or agent in p.prior_agents)
            ),
            None,
        )
        if target is None:
            await self.action_activate_team_member(workgroup, agent)
            return
        await self._jump_and_reveal(target)

    async def action_open_detail_tab(self, tab_id: DetailTabId) -> None:
        if tab_id not in TAB_PANES:
            return
        self.details.tab, self.details.pinned_session_tab = tab_id, True
        self.apply_split()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()
        self.details.show_selection()

    async def action_show_cost(self) -> None:
        await self.action_open_detail_tab("cost-tab")

    async def _sync_language_async(self, *, apply: bool = True) -> None:
        mtime, lang = await asyncio.to_thread(
            _read_language_if_changed, self.language_path, self.language_mtime_ns, self.language
        )
        self.language_mtime_ns = mtime
        if lang != self.language:
            if apply:
                self.apply_language(lang)
            else:
                self.language = lang

    async def _sync_client_signals(self, *, apply_theme: bool = True) -> None:
        sig = await self.read_model.poll_client_signals()
        if sig != self.client_signals:
            await self._apply_client_signals(sig, apply_theme=apply_theme)

    async def _apply_client_signals(
        self, sig: ClientSignalsSnapshot, *, apply_theme: bool = True
    ) -> None:
        prev = self.client_signals
        self.client_signals = sig
        if sig.client_ssh != self.ssh_pty_viewer_active:
            self.ssh_pty_viewer_active = sig.client_ssh
            if hasattr(self, "graph"):
                self.graph.sync_animation_timer()
            if hasattr(self, "team_graph"):
                self.team_graph.sync_animation_timer()
            if hasattr(self, "charts_view") and self.charts_view.display:
                self.charts_view.refresh()
        if apply_theme and (sig.client_light != prev.client_light or not self.initial_redraw_done):
            await self.sync_client_theme()

    async def sync_client_theme(self) -> None:
        _, desired = resolve_tui_theme_config(
            self.root_session_directory, client_light_override=self.client_signals.client_light
        )
        if desired != self.theme and desired in self.available_themes:
            self.theme = desired
            set_active_syntax_light_theme(not self.current_theme.dark)
            if hasattr(self, "details"):
                self.details.file_cache.clear()
                self.details.pane_signatures.clear()
                self.details.pane_render_history.clear()
                self.details.overview_static_cache = self.details.overview_benchmark_cache = None
                await self.details.refresh_file()
                self.details.show_selection()
            if hasattr(self, "charts_view"):
                self.charts_view.refresh()
            with suppress(NoMatches, WrongType):
                self.query_one("#empty", EmptyBrandState).refresh()
            if self.initial_redraw_done:
                self.redraw()

    async def poll_ui_controls(self) -> None:
        if await self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self.viewer_active:
            await self._sync_language_async()
            await self._sync_client_signals(apply_theme=True)
        await self.watch_sidebar_view_request()
        await self.watch_sidebar_resume_request()
        await self.watch_sidebar_stop_request()

    async def sync_terminal_client_presence(self) -> None:
        if (active := await query_terminal_viewer_active(self.root_session_directory)) is not None:
            self.set_viewer_active(active)

    async def watch_sidebar_view_request(self) -> None:
        req = self.root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".view-request"
        if not (payload := await asyncio.to_thread(consume_sidebar_request_file, req)):
            return
        if payload == "reload":
            self.exit("reload")
            return
        if payload == "open_budget":
            if self._pending_hidden_redraw:
                self._pending_hidden_redraw = False
                self.redraw()
            if isinstance(self.screen, BudgetHarnessModal):
                self.screen.dismiss(None)
            else:
                t = self.pause_alerts.active_bar_target or self.pause_alerts.global_alert_target
                await self.action_open_budget_settings(t.session_directory if t else None)
            return
        if payload == "resume_alert":
            await self.execute_pause_recovery(self.pause_alerts.global_alert_target)
            return
        if payload == "open_alert_detail":
            if self._pending_hidden_redraw:
                self._pending_hidden_redraw = False
                self.redraw()
            if isinstance(self.screen, PauseDetailModal):
                return
            if isinstance(self.screen, ModalScreen):
                self.screen.dismiss(None)
            await self.action_open_pause_details(
                self.pause_alerts.global_alert_target or self.pause_alerts.active_bar_target
            )
            return
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
        if payload == "root" and self.view_stack:
            await self._switch_viewed_session(
                self.root_session_directory, next_stack=[], return_node_id=self.view_stack[0][1]
            )
        elif payload.startswith("inner:"):
            iname = payload.removeprefix("inner:").strip()
            res = await asyncio.to_thread(
                resolve_inner_target_directory,
                self.root_session_directory,
                self.root_inner_sessions,
                self.node_inner_sessions if self.is_root_view else {},
                iname,
            )
            if res is None or res[0].resolve() == self.session_directory:
                return
            sel_id = (
                self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
            )
            ret = self.view_stack[0][1] if self.view_stack else (res[1] or sel_id)
            await self._switch_viewed_session(
                res[0], next_stack=[(self.root_session_directory, ret)]
            )

    async def action_open_budget_settings(self, target_dir: Path | None = None) -> None:
        if self._opening_budget_modal or isinstance(self.screen, BudgetHarnessModal):
            return
        self._opening_budget_modal = True
        try:
            modal = await build_budget_settings_modal(
                active_target=target_dir or self.session_directory,
                viewed_session_directory=self.session_directory,
                root_session_directory=self.root_session_directory,
                root_inner_sessions=self.root_inner_sessions,
                language=self.language,
                viewed_usage_summary=self.usage_summary,
                viewed_workflow_state=self.workflow_state,
                viewed_pause_diag=self.pause_diagnostic,
                viewed_live_progress=self.show_live_progress,
                team_snapshot=self.team_snapshot,
                root_auto_resume=self.root_auto_resume,
            )
            self.push_screen(modal, self.on_budget_modal_closed)
        finally:
            self._opening_budget_modal = False

    async def on_budget_modal_closed(self, outcome: BudgetModalOutcome | None) -> None:
        if outcome is None:
            self.show_session_status()
            return
        if outcome.switch_session_dir is not None:
            if outcome.accounts_mutated:
                self.read_model.invalidate_team_cache()
                await self.refresh_items()
            sw = outcome.switch_session_dir
            self.call_later(
                lambda: self._spawn_background_task(self.action_open_budget_settings(sw))
            )
            return
        if not outcome.saved:
            if outcome.accounts_mutated:
                self.read_model.invalidate_team_cache()
                await self.refresh_items()
            else:
                self.show_session_status()
            if outcome.message:
                self.notify(outcome.message, timeout=7.0)
            return
        was_budget_stop = (
            self.effective_root_task_stop is not None
            and self.effective_root_task_stop.is_budget_limit
        ) or (
            self.pause_diagnostic is not None
            and self.pause_diagnostic.kind in ("budget", "deadline")
        )
        self.read_model.invalidate_task_metadata()
        self.read_model.invalidate_team_cache()
        await self.refresh_items()
        if outcome.message:
            self.notify(outcome.message)
        if outcome.resume_requested:
            await self.resume_target_session(
                outcome.target_session_dir or self.session_directory,
                wake_running_host=was_budget_stop,
            )

    async def execute_pause_recovery(self, target: PauseAlertTarget | None) -> None:
        if target is None:
            await self.action_resume_viewed_session()
            return
        tdir = target.session_directory.resolve()
        if target.diagnostic.kind == "auth":
            await self.action_open_budget_settings(tdir)
            return
        is_budget_stop = target.diagnostic.kind in ("deadline", "budget")
        if (
            is_budget_stop
            and (
                err := await extend_paused_session_budget(
                    tdir,
                    diagnostic_kind=target.diagnostic.kind,
                    viewed_directory=self.session_directory,
                    viewed_usage=self.usage_summary,
                )
            )
            is not None
        ):
            self.notify(err, severity="error", timeout=6.0)
            return
        await self.resume_target_session(tdir, wake_running_host=is_budget_stop)

    def _active_pause_detail_target(self) -> PauseAlertTarget | None:
        return resolve_pause_detail_target(
            self.pause_alerts,
            viewed_directory=self.session_directory,
            viewed_diagnostic=self.pause_diagnostic,
            viewed_auto_resume=self.viewed_auto_resume,
        )

    @on(Button.Pressed, "#pause-btn-details")
    async def action_open_pause_details(
        self, explicit_target: PauseAlertTarget | None = None
    ) -> None:
        if isinstance(self.screen, PauseDetailModal):
            self.screen.dismiss(None)
            return
        if (target := explicit_target or self._active_pause_detail_target()) is None:
            return
        modal = await build_pause_detail_modal(
            target,
            language=self.language,
            actionable=self.is_independently_actionable_session(target.session_directory),
        )

        async def _handle(act: str | None) -> None:
            if act == "recover":
                await self.execute_pause_recovery(target)
            elif act and act.startswith("inner:") and (n := act.removeprefix("inner:").strip()):
                await self.action_open_inner_session(n)
            elif (
                act
                and act.startswith("member:")
                and "/" in (mk := act.removeprefix("member:").strip())
            ):
                wg, ag = mk.split("/", 1)
                await self.action_activate_team_member(wg, ag)

        self.push_screen(modal, _handle)

    async def action_copy_pause_details(self) -> None:
        if (t := self._active_pause_detail_target()) is not None:
            txt = await asyncio.to_thread(build_pause_detail_copy_text, t, self.language)
            copy_to_clipboard_nonblocking(self, txt)
            self.notify(self.tr("Copied full diagnostic details"), timeout=4.0)

    @on(Button.Pressed, "#pause-btn-primary")
    async def handle_pause_bar_primary(self) -> None:
        await self.execute_pause_recovery(self.pause_alerts.active_bar_target)

    @on(Button.Pressed, "#pause-btn-autoresume")
    async def handle_pause_bar_autoresume(self) -> None:
        tdir, en, self.pause_alerts = await toggle_pause_alert_autoresume(
            self.pause_alerts,
            viewed_directory=self.session_directory,
            viewed_auto_resume=self.viewed_auto_resume,
        )
        if tdir == self.session_directory:
            self.viewed_auto_resume = en
        if tdir == self.root_session_directory:
            self.root_auto_resume = en
        self.show_session_status()
        self._schedule_refresh(0.05)

    @on(Button.Pressed, "#pause-btn-settings")
    async def handle_pause_bar_settings(self) -> None:
        t = self.pause_alerts.active_bar_target
        await self.action_open_budget_settings(t.session_directory if t else None)

    async def resume_target_session(
        self, target_dir: Path, *, wake_running_host: bool = False
    ) -> None:
        rt = target_dir.resolve()
        if rt == self.root_session_directory:
            await self.action_resume_session(wake_running_host=wake_running_host)
            return
        if not self.is_independently_actionable_session(rt):
            return
        self.notify(self.tr("Resuming workflow…"))
        self.last_pause_toast_at = 0.0
        if await resume_child_session(rt, wake_running_host=wake_running_host):
            self._schedule_refresh(0.8)

    async def action_resume_viewed_session(self) -> None:
        coord = find_rotatable_coordinator_member(
            self.team_snapshot, show_live_progress=self.show_live_progress
        )
        if not self.can_resume_session and coord is not None:

            def _decide(ok: bool | None) -> None:
                if ok:
                    self._spawn_background_task(
                        asyncio.to_thread(
                            write_coordinator_rotate_request, self.session_directory, coord.agent
                        )
                    )
                    self.notify(
                        self.tr("Refreshing {agent} conversation in place…").format(
                            agent=coord.agent
                        )
                    )

            self.push_screen(
                build_coordinator_refresh_modal(coord, language=self.language), _decide
            )
            return
        if not self.is_independently_actionable_session(self.session_directory):
            if self.can_resume_session:
                await self.action_resume_session()
            return
        await self.resume_target_session(self.session_directory)

    async def sync_sidebar_resume_metadata(self) -> None:
        res, stopping = self.pause_alerts, self.effective_stopping_mode
        ws = format_sidebar_workflow_status(
            workflow_state=self.effective_root_workflow_state,
            task_stop=self.effective_root_task_stop,
            stopping_mode=stopping,
            pause_diagnostic=self.root_pause_diagnostic(),
        )
        viewed_inner = await asyncio.to_thread(
            resolve_viewed_inner_session_name,
            self.root_session_directory,
            self.session_directory,
            self.root_inner_sessions,
        )
        attn = resolve_sidebar_budget_attention(
            root_diag=self.root_pause_diagnostic(),
            child_diag=res.child_target.diagnostic if res.child_target is not None else None,
            quota_notices=self.team_snapshot.quota_notices if self.show_live_progress else (),
            oauth_pools=self.team_snapshot.oauth_pools if self.show_live_progress else (),
        )
        self.published_controls = await publish_sidebar_resume_metadata(
            self.root_session_directory,
            can_resume=(self.can_resume_session and not self.resuming_session and stopping is None),
            can_pause=(self.can_pause_session and stopping is None),
            can_finish=(self.can_finish_session and not self.resuming_session and stopping is None),
            workflow_status=ws,
            budget_attention=attn,
            alert_target=res.global_alert_target,
            language=self.language,
            viewed_inner=viewed_inner,
            inner_sessions=self.root_inner_sessions,
            prior_controls=self.published_controls,
        )

    async def sync_inner_session_sidebar_panes(self) -> None:
        if inside_forersi_pane():
            self.inner_panes.ensure_focus_listener(
                active_terminal_session_name(self.root_session_directory.name),
                self.sync_inner_session_sidebar_panes,
            )
        await self.inner_panes.sync(
            root_session_directory=self.root_session_directory,
            inner_sessions=self.root_inner_sessions,
            language=self.language,
            entry_archive_path=self.entry_archive_path,
        )

    async def watch_sidebar_resume_request(self) -> None:
        if (
            not self.can_resume_session
            or self.root_standby_live
            or self.effective_root_workflow_state == WorkflowState.RUNNING
            or self.resuming_session
        ):
            return
        req = WorkflowRunner.resume_request_path(self.root_session_directory)
        if await asyncio.to_thread(consume_sidebar_request_file, req):
            await self.action_resume_session()

    async def watch_sidebar_stop_request(self) -> None:
        if (
            self.root_standby_live
            or self.root_workflow_state == WorkflowState.RUNNING
            or self.stopping_mode is not None
        ):
            return
        req = WorkflowRunner.stop_request_path(self.root_session_directory)
        mode = (await asyncio.to_thread(consume_sidebar_request_file, req)).lower()
        if mode == "finish" and self.can_finish_session:
            self.stopping_mode = "finish"
            await self.sync_sidebar_resume_metadata()
            self.notify(self.tr("Terminating task…"))
            try:
                await terminate_root_session(
                    self.root_session_directory,
                    root_workflow_state=self.root_workflow_state,
                    root_standby_live=self.root_standby_live,
                )
                self._schedule_refresh(0.3)
            except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
                self.stopping_mode = None
                await self.sync_sidebar_resume_metadata()
                self.notify(str(exc), severity="error")

    async def action_resume_session(self, *, wake_running_host: bool = False) -> None:
        can_wake_live = (
            wake_running_host and self.effective_root_workflow_state == WorkflowState.RUNNING
        )
        if (
            (not self.can_resume_session and not can_wake_live)
            or self.resuming_session
            or self.stopping_mode is not None
        ):
            return
        self.resuming_session = True
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Resuming workflow…"))
        try:
            delay = await resume_root_session(
                self.root_session_directory,
                root_standby_live=self.root_standby_live,
                wake_running_host=wake_running_host,
            )
            self._schedule_refresh(delay)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            self.notify(str(exc), severity="error")
        finally:
            self.resuming_session = False
            await self.sync_sidebar_resume_metadata()

    def _rebuild_node_projection(self) -> None:
        terminal_stopped = (
            self.task_stop is not None and not self.task_stop.is_budget_limit
        ) or self.effective_viewed_stopping_mode == "finish"
        self.node_projection = build_node_status_projection(
            self.items,
            team_snapshot=self.team_snapshot,
            phase_timing_context=self.phase_timing_context,
            session_progress=self.session_progress,
            baselines=self.effective_baselines,
            live=self.show_live_progress,
            completed=self.is_completed_session,
            terminal_stopped=terminal_stopped,
            language=self.language,
        )
        self._node_visuals_by_id = self.node_projection.status_map()

    def _sync_node_projection_for_live_state(self) -> bool:
        expected_terminal = (
            self.task_stop is not None and not self.task_stop.is_budget_limit
        ) or self.effective_viewed_stopping_mode == "finish"
        if (
            self.node_projection.live == self.show_live_progress
            and self.node_projection.terminal_stopped == expected_terminal
        ):
            return False
        self._rebuild_node_projection()
        self._last_dag_render_sig = None
        self._last_team_render_sig = None
        return True

    def show_session_status(self) -> None:
        if self._sync_node_projection_for_live_state() and self.initial_redraw_done:
            self.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)
        render_pause_action_bar(
            self.query_one("#pause-bar", Horizontal),
            target=self.pause_alerts.active_bar_target,
            language=self.language,
        )
        self.sync_tab_labels()
        self.update_cost_badge()
        ov = render_masthead_session_status(
            self.query_one("#session-status", Static),
            show_live_progress=self.show_live_progress,
            team_snapshot=self.team_snapshot,
            session_progress=self.session_progress,
            language=self.language,
            overflow_widget=self.query_one("#session-status-bar", Static),
        )
        if ov != self._status_overflow_active:
            self._status_overflow_active = ov
            self.update_cost_badge()

    def update_cost_badge(self) -> None:
        self.sync_tab_labels()
        mh: Horizontal | None = None
        sw: Static | None = None
        tabs: list[Tab] = []
        with suppress(NoMatches, WrongType):
            mh = self.query_one("#masthead", Horizontal)
            sw = self.query_one("#session-status", Static)
            tabs = [
                self.query_one(f"#{t}", Tab)
                for t in ("exploration-graph-tab", "team-graph-tab", "charts-graph-tab")
            ]
        avail = available_masthead_cost_columns(
            self.size.width, mh, tabs, sw, overflow_bar_active=self._status_overflow_active
        )
        render_masthead_cost_badge(
            self.query_one("#session-cost", Static),
            usage_summary=self.usage_summary,
            task_budgets=self.task_budgets,
            language=self.language,
            available_columns=avail,
            pause_at_cost_usd=self.pause_at_cost_usd,
            pause_effective_spent_usd=self.pause_effective_spent_usd,
            pause_segment_usd=self.pause_segment_usd,
        )

    def apply_language(self, language: UiLanguage) -> None:
        self.language = language
        with suppress(NoMatches, WrongType):
            self.query_one("#toggle-details", Button).label = self._details_toggle_label()
        self._rebuild_node_projection()
        self.redraw()
        if self.initial_redraw_done:
            self._schedule_refresh(0.0)

    def sync_tab_labels(self) -> None:
        bgl = (
            {
                "knowledge": "Knowledge graph",
                "checker": "Review verdicts",
                "watchdog": "Oversight timeline",
            }[self.sidecar_projection.family]
            if self.sidecar_projection is not None
            else (
                "Oversight steps"
                if (not self.items and not self.provisional_nodes and self.report_paths)
                else "Exploration graph"
            )
        )
        charts_shown = bool(
            hasattr(self, "charts_tab")
            and self.charts_tab.display
            and not self.charts_tab.has_class("-hidden")
        )
        self._last_tab_labels_sig = sync_masthead_tab_labels(
            self,
            language=self.language,
            base_graph_label=bgl,
            is_sidecar_view=(self.sidecar_projection is not None),
            is_checker_report=self.is_checker_report_view,
            charts_shown=charts_shown,
            prior_sig=self._last_tab_labels_sig,
        )

    def set_viewer_active(self, active: bool) -> None:
        if active == self.viewer_active:
            return
        self.viewer_active = active
        if hasattr(self, "graph"):
            self.graph.sync_animation_timer()
        if hasattr(self, "team_graph"):
            self.team_graph.sync_animation_timer()
        if active and self.initial_redraw_done:
            self._hidden_poll_skip = 0
            if self._pending_hidden_redraw:
                self._pending_hidden_redraw = False
                self.redraw()
            self.call_later(self.refresh_items)

    def on_resize(self) -> None:
        with suppress(NoMatches, WrongType):
            self.show_session_status()
            if (
                self.initial_redraw_done
                and self.active_graph_mode == "exploration"
                and self.provisional_nodes
            ):
                self.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)

    def on_app_focus(self, _event: events.AppFocus) -> None:
        self.set_viewer_active(True)

    def on_app_blur(self, _event: events.AppBlur) -> None:
        self.release_stale_pointer_drag()
        if hasattr(self, "graph"):
            self.graph.cancel_active_pan()
        if hasattr(self, "team_graph"):
            self.team_graph.cancel_active_pan()
        if inside_forersi_pane():
            self.set_viewer_active(False)

    def release_stale_pointer_drag(self) -> None:
        self.pointer_button_down = self.pointer_dragged = False
        self.pointer_down_offset, self.pointer_down_at = None, 0.0
        if self.screen_stack:
            self.screen.clear_selection()
        self.end_split_drag()
        if self.deferred_refresh_after_drag:
            self.deferred_refresh_after_drag = False
            self.call_later(self.refresh_items)

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, events.MouseDown):
            self.pointer_down_offset = (event.screen_x, event.screen_y)
            self.pointer_button_down, self.pointer_down_at = True, time.monotonic()
            self.pointer_dragged = False
        elif isinstance(event, events.MouseMove):
            if event.button != 0:
                self.pointer_button_down, self.pointer_down_at = True, time.monotonic()
                if self.pointer_down_offset is not None and (
                    abs(event.screen_x - self.pointer_down_offset[0]) >= 2
                    or abs(event.screen_y - self.pointer_down_offset[1]) >= 1
                ):
                    self.pointer_dragged = True
            elif self.pointer_button_down:
                self.release_stale_pointer_drag()
        elif isinstance(event, events.AppBlur):
            if self.pointer_button_down:
                self.release_stale_pointer_drag()
        elif isinstance(event, events.MouseUp):
            doff, was_drag = self.pointer_down_offset, self.pointer_dragged
            self.pointer_button_down = self.pointer_dragged = False
            self.pointer_down_at, self.pointer_down_offset = 0.0, None
            if was_drag:
                self.screen.suppress_click()
            elif (
                doff is not None
                and (event.screen_x, event.screen_y) != doff
                and self.screen.selections
            ):
                self.screen.clear_selection()
            try:
                await super().on_event(event)
            finally:
                if self.deferred_refresh_after_drag:
                    self.deferred_refresh_after_drag = False
                    self.call_later(self.refresh_items)
            return
        await super().on_event(event)

    @on(events.TextSelected)
    def copy_selected_text(self) -> None:
        if sel := self.screen.get_selected_text():
            self.copy_to_clipboard(sel)

    def begin_split_drag(self) -> None:
        if not self.resizing_split:
            self.resizing_split = True
            if hasattr(self, "charts_view"):
                self.charts_view.hide_overlay()
                if self.charts_view.display:
                    self.charts_view.refresh()

    def end_split_drag(self) -> None:
        was = self.resizing_split
        self.resizing_split = False
        with suppress(NoMatches, WrongType):
            div = self.query_one(ProgressDivider)
            if div.dragging:
                div.dragging = False
                div.remove_class("-dragging")
                div.release_mouse()
                div.refresh()
        if was:
            self.call_after_refresh(self.sync_charts_after_split)

    def sync_charts_after_split(self) -> None:
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.charts_view.refresh()

    def apply_split(self) -> None:
        panels = self.query_one("#progress-panels")
        avail = max(0, panels.content_size.height - 1)
        if not avail:
            return
        if self.details_visible:
            mn = min(4, avail // 2)
            ratio = (
                self.charts_split_ratio if self.active_graph_mode == "charts" else self.split_ratio
            )
            upper = max(mn, min(avail - mn, round(avail * ratio)))
        else:
            upper = avail
        skey = (avail, self.details_visible, upper)
        self.query_one("#panel-divider").display = True
        details = self.query_one("#details")
        details.display = self.details_visible
        if skey == self.applied_split_key:
            return
        self.applied_split_key = skey
        self.query_one("#graphs").styles.height = upper
        if self.details_visible:
            details.styles.height = avail - upper
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.call_after_refresh(self.sync_charts_after_split)

    def resize_panels(self, screen_y: int) -> None:
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        avail = max(1, panels.content_size.height - 1)
        mn = min(6, avail // 2)
        upper = max(mn, min(avail - mn, screen_y - panels.content_region.y))
        if self.applied_split_key == (avail, True, upper):
            return
        if self.active_graph_mode == "charts":
            self.charts_split_ratio = upper / avail
        else:
            self.split_ratio = upper / avail
        self.apply_split()

    def _details_toggle_label(self) -> Text:
        glyph = "▴" if self.details_visible else "▸"
        return Text(f"[{glyph} {self.tr('Collapse' if self.details_visible else 'Expand')}]")

    def _focus_active_upper_graph(self) -> None:
        for widget in (self.graph, self.team_graph, self.charts_view):
            if widget.display:
                widget.focus()
                return

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        self.details_visible = not self.details_visible
        self.query_one("#toggle-details", Button).label = self._details_toggle_label()
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self._focus_active_upper_graph()

    def active_pan_canvas(self) -> CanvasPanScrollView | None:
        if self.active_graph_mode == "team" and self.team_graph.display:
            return self.team_graph
        return self.graph if self.graph.display else None

    def pan_active_graph_horizontal(self, delta_x: int) -> bool:
        return (c := self.active_pan_canvas()) is not None and c.pan_horizontal_by(delta_x)

    def action_pan_graph_horizontal(self, delta_x: int) -> None:
        self.pan_active_graph_horizontal(delta_x)

    def _handle_wheel_pan(
        self, event: events.MouseEvent, dx: int, *, require_mod: bool = False
    ) -> None:
        if len(self.screen_stack) > 1 or (
            require_mod and not (event.shift or event.ctrl or event.meta)
        ):
            return
        with suppress(NoMatches, WrongType):
            g = self.query_one("#graphs")
            if (
                g.display
                and g.region.contains(event.screen_x, event.screen_y)
                and self.pan_active_graph_horizontal(dx)
            ):
                event.prevent_default()
                event.stop()

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        self._handle_wheel_pan(event, -HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        self._handle_wheel_pan(event, HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._handle_wheel_pan(event, -HORIZONTAL_WHEEL_CELLS, require_mod=True)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._handle_wheel_pan(event, HORIZONTAL_WHEEL_CELLS, require_mod=True)
