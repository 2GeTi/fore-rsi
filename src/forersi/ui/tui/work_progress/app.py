# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual viewer shell for the exploration graph, agent team, charts, cost, and knowledge."""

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
from textual.dom import DOMNode
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Static, Tab, Tabs

from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    Observation,
)
from forersi.ui.tui.tui_runner import active_terminal_session_name, inside_forersi_pane
from forersi.ui.tui.work_progress.budget.modal import BudgetHarnessModal, BudgetModalOutcome
from forersi.ui.tui.work_progress.graphs.agent_team_graph import AgentTeamGraph
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    HORIZONTAL_WHEEL_CELLS,
    CanvasPanScrollView,
)
from forersi.ui.tui.work_progress.graphs.charts_view import (
    ProgressChartsView,
    client_ssh_active,
    hide_charts_overlay,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import GraphNode, nodes_equal
from forersi.ui.tui.work_progress.graphs.exploration_graph import ExplorationGraph
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    SidecarViewProjection,
    WatchdogAuditNode,
)
from forersi.ui.tui.work_progress.panels.brand_logo import EmptyBrandState
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    WORK_PROGRESS_APP_CSS,
    ProgressDivider,
    ProgressPanels,
    client_light_marker_signature,
    install_forersi_ansi_themes,
    resolve_tui_theme_config,
    set_active_syntax_light_theme,
    with_forersi_css_variables,
)
from forersi.ui.tui.work_progress.panels.details import SESSION_TABS, ProgressDetails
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
    resume_child_session,
    resume_root_session,
    sync_masthead_tab_labels,
    terminate_root_session,
    write_coordinator_rotate_request,
)
from forersi.ui.tui.work_progress.session.inner_panes import InnerSessionPaneRegistry
from forersi.ui.tui.work_progress.session.node_projection import (
    NodeStatusProjection,
    NodeVisualState,
    ProvisionalNode,
    build_active_nodes_timing_signature,
    build_node_status_projection,
    item_matches_provisional_seat,
)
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
    extend_paused_session_budget,
    resolve_pause_detail_target,
    resolve_sidebar_budget_attention,
    toggle_pause_alert_autoresume,
)
from forersi.ui.tui.work_progress.session.resource_status import (
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
)
from forersi.ui.tui.work_progress.session.snapshot import (
    SessionPollCache,
    SessionViewSnapshot,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    InnerSessionSummary,
    NodeInnerSession,
    file_stat_signature,
)
from forersi.ui.tui.work_progress.session.team_snapshot import AgentTeamSnapshot
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
)
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.handoffs.quota_recovery import spawn_detached_session_resume
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocEntry
from forersi.workflow_runtimes.knowledge.store import KnowledgeEntry
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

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
from .runtime import (
    progress_runtime_stamp_path,
    resolve_active_progress_runtime,
)

__all__ = [
    "MARKDOWN_CONSOLE_THEME",
    "WorkProgressApp",
]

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


class WorkProgressApp(App[str | None], inherit_bindings=False):
    """Render the upper exploration/team/chart canvas and lower session/node detail tabs.

    Launched inside the `Work progress` terminal pane by `work_progress.runner.run_embedded_page()`.
    Delegates all background SQLite, JSON, usage, and telemetry reads to `SessionPollCache`,
    displays live cost/quota badges in `#masthead` and `#pause-bar`, syncs the shared UI language
    preference (`~/.config/forersi/ui-language`), and forwards mouse text selections to OSC 52.
    """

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

    CSS = WORK_PROGRESS_APP_CSS

    def get_css_variables(self) -> dict[str, str]:
        """Extend active theme variables with ForeRSI defaults so built-in Textual themes resolve cleanly."""
        return with_forersi_css_variables(super().get_css_variables())

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only poll cache, pane registry, and UI state for `session_directory`."""
        install_thin_scrollbar()
        resolved_session_dir = session_directory.resolve()
        self._initial_client_light_sig = client_light_marker_signature(resolved_session_dir)
        ansi_color, theme_name = resolve_tui_theme_config(
            resolved_session_dir,
            trust_client_light=inside_forersi_pane(),
        )
        super().__init__(ansi_color=ansi_color)
        install_forersi_ansi_themes(self)
        if theme_name in self.available_themes:
            self.theme = theme_name
        set_active_syntax_light_theme(not self.current_theme.dark)
        self.animation_level = "none"
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)

        self.session_directory = resolved_session_dir
        self.root_session_directory = resolved_session_dir
        self.poll_cache = SessionPollCache(resolved_session_dir)
        self.view_stack: list[tuple[Path, str | None]] = []
        self.root_inner_sessions: tuple[InnerSessionSummary, ...] = ()
        self.inner_panes = InnerSessionPaneRegistry()

        self.entry_archive_path = resolve_active_progress_runtime()
        self.entry_stamp_path = progress_runtime_stamp_path(self.entry_archive_path)
        self.entry_archive_sig = file_stat_signature(self.entry_stamp_path)
        self.ui_package_mtime_ns = self.poll_cache.cached_ui_package_mtime_ns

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
        self.stopping_mode: Literal["pause", "finish"] | None = None
        self.root_stopping_mode: Literal["pause", "finish"] | None = None
        self.ssh_disconnect_error: str | None = None
        self.root_ssh_disconnect_error: str | None = None
        self.ssh_sync_warnings: tuple[tuple[str, str, str], ...] = ()
        self._last_ssh_sync_warning_keys: tuple[tuple[str, str], ...] = ()
        self.root_auto_resume = False
        self.root_pause_diag: PauseDiagnostic | None = None

        self.language_path = ui_language_path()
        self.language_mtime_ns: int | None = None
        self.language = self.poll_language_file()
        self.graph_tabs_ready = False
        self.details_visible = True
        self.split_ratio = 0.42
        self.charts_split_ratio = 0.68
        self.applied_split_key: tuple[int, bool, int] | None = None
        self.resizing_split = False
        self.initial_redraw_done = False
        self.pointer_down_offset: tuple[int, int] | None = None
        self.pointer_button_down = False
        self.pointer_down_at = 0.0
        self.pointer_dragged = False
        self.last_mouseup_was_drag = False
        self.deferred_refresh_after_drag = False
        self.viewer_active = True
        self.ssh_pty_viewer_active = client_ssh_active(self.root_session_directory)
        self.presence_poll_tick = 0
        self._disable_tooltips = True

    def _set_pointer_shape(self, shape: str) -> None:
        """Skip OSC 22 pointer-shape PTY writes not forwarded to host terminals."""
        _ = shape

    # -------------------------------------------------------------------------
    # Read-only session queries & derived lifecycle properties
    # -------------------------------------------------------------------------

    @property
    def pool(self) -> ExplorationPool:
        """Return the read-only `ExplorationPool` bound to `self.session_directory`."""
        return self.poll_cache.pool

    @property
    def effective_items_by_id(self) -> dict[str, ExplorationItem]:
        """Return local `items_by_id`, falling back to `sidecar-checker`'s target session items."""
        if self.items_by_id:
            return self.items_by_id
        if self.sidecar_projection is not None and self.sidecar_projection.target_items_by_id:
            return dict(self.sidecar_projection.target_items_by_id)
        return {}

    @property
    def effective_baselines(self) -> dict[ComparisonKey, MeasuredBaseline]:
        """Return local `baselines`, falling back to `sidecar-checker`'s target session baselines."""
        if self.baselines:
            return self.baselines
        if self.sidecar_projection is not None and self.sidecar_projection.target_baselines:
            return dict(self.sidecar_projection.target_baselines)
        return {}

    @property
    def selected_exploration_item(self) -> ExplorationItem | None:
        """Return the selected `ExplorationItem` (including `CheckerVerdictNode.item`), or `None`."""
        if isinstance(self.selected, ExplorationItem):
            return self.selected
        if isinstance(self.selected, CheckerVerdictNode):
            return self.selected.item
        return None

    @property
    def selected_watchdog_report(self) -> Path | None:
        """Return the selected Watchdog or standalone Checker report `Path`, or `None`."""
        if isinstance(self.selected, Path):
            return self.selected
        if isinstance(self.selected, WatchdogAuditNode):
            return self.selected.report_path
        if isinstance(self.selected, CheckerVerdictNode) and self.selected.report_path is not None:
            return self.selected.report_path
        if (
            self.sidecar_projection is not None
            and self.sidecar_projection.family == "checker"
            and self.report_paths
        ):
            return self.report_paths[-1]
        return None

    @property
    def is_checker_report_view(self) -> bool:
        """Return `True` when `#watchdog-tab` displays standalone `Checker` verification reports."""
        return self.sidecar_projection is not None and self.sidecar_projection.family == "checker"

    def resolve_item_record_path(self, item: ExplorationItem) -> tuple[Path, Path] | None:
        """Return off-thread precomputed `(record_path, root_dir)` for `item` with zero disk I/O."""
        if item.exploration_id is None:
            return None
        return self.item_record_paths.get(item.exploration_id)

    def _sidecar_graph_nodes(self) -> tuple[GraphNode, ...]:
        """Return the active sidecar's upper-graph domain nodes when viewing a `sidecar-*` run."""
        proj = self.sidecar_projection
        if proj is None:
            return ()
        if proj.family == "knowledge":
            return proj.knowledge_nodes
        if proj.family == "checker":
            return proj.checker_nodes
        return proj.watchdog_nodes

    @property
    def watchdog_reports(self) -> WatchdogReports:
        """Return the read-only `WatchdogReports` directory bound to `self.session_directory`."""
        return self.poll_cache.watchdog_reports

    @property
    def is_root_view(self) -> bool:
        """Return `True` when inspecting the outer session rather than a nested inner session."""
        return not self.view_stack

    @property
    def show_live_progress(self) -> bool:
        """Return `True` while the workflow is still running without a recorded `TaskStop` or SSH drop."""
        return (
            self.task_stop is None
            and self.ssh_disconnect_error is None
            and self.workflow_state in (None, WorkflowState.RUNNING)
        )

    @property
    def effective_root_workflow_state(self) -> WorkflowState | None:
        """Return active root `WorkflowState`, reading directly from `workflow_state` on root view."""
        return self.workflow_state if self.is_root_view else self.root_workflow_state

    @property
    def effective_root_task_stop(self) -> TaskStop | None:
        """Return active root `TaskStop`, reading directly from `task_stop` on root view."""
        return self.task_stop if self.is_root_view else self.root_task_stop

    @property
    def can_resume_session(self) -> bool:
        """Return `True` whenever the root session is stopped, completed, failed, or interrupted."""
        return self.effective_root_workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def can_pause_session(self) -> bool:
        """Return `True` while a live root workflow is actively running and can be paused."""
        return (
            self.effective_root_workflow_state == WorkflowState.RUNNING
            and self.effective_root_task_stop is None
        )

    @property
    def can_finish_session(self) -> bool:
        """Return `True` when the root task has not been finalized (`condition`/`operator`/`completed`)."""
        stop = self.effective_root_task_stop
        return (stop is None or stop.is_budget_limit) and self.effective_root_workflow_state in {
            WorkflowState.RUNNING,
            WorkflowState.STOPPED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    def tr(self, text: str) -> str:
        """Translate UI label `text` into `self.language`."""
        return translate(text, self.language)

    def status_phase_label(self, status: DisplayStatus) -> str:
        """Return localized phase badge text uniformly across task workflows and meta-workflows."""
        return self.tr(STATUS_STYLES[status][0])

    @property
    def provisional_nodes(self) -> tuple[ProvisionalNode, ...]:
        """Return the current snapshot's pre-computed pre-node `ProvisionalNode` cards in O(1)."""
        return self.node_projection.provisional_nodes

    def node_visual(self, item: ExplorationItem) -> NodeVisualState:
        """Return the current snapshot's single-owner `NodeVisualState` for `item` in O(1)."""
        if item.exploration_id is not None and (
            cached := self._node_visuals_by_id.get(item.exploration_id)
        ):
            return cached
        return self.node_projection.visual_for(
            item,
            team_snapshot=self.team_snapshot,
            phase_timing_context=self.phase_timing_context,
            session_progress=self.session_progress,
            baselines=self.effective_baselines,
            items_by_id=self.effective_items_by_id,
        )

    def status_bucket_label(self, status: DisplayStatus) -> str:
        """Return localized summary bucket text (`Exploring (Paused)`, `Mature`) for `status`."""
        return self.node_projection.status_label_for_key(status)

    def _refresh_local_node_projection(self) -> None:
        """Re-project localized `NodeStatusProjection` synchronously on language switches."""
        terminal_stopped = self.task_stop is not None and not self.task_stop.is_budget_limit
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

    def live_active_seconds(self, *, now_epoch: float | None = None) -> float | None:
        """Return a smooth monotonic 1-second active session clock while running, or static active time."""
        return self._live_clock.resolve(
            show_live_progress=self.show_live_progress,
            workflow_state=self.workflow_state,
            context=self.phase_timing_context,
            fallback_active_seconds=self.usage_summary.active_seconds,
            has_running_member_turns=any(
                m.state == "running" and m.turn_started_at_seconds is not None
                for m in self.team_snapshot.members
            ),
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
        """Resolve single-owner `NodePhaseTimings` for `item` against the current session clock."""
        if item is None:
            return NodePhaseTimings()
        vis = self.node_visual(item)
        resolved_status = vis.status if status is None else status
        resolved_subphase = vis.subphase if subphase is None else subphase
        current_epoch = time.time() if now_epoch is None else now_epoch
        return resolve_node_phase_timings(
            item,
            status=resolved_status,
            subphase=resolved_subphase,
            inactive=bool(vis.inactive_label),
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            now_epoch=current_epoch,
            context=self.phase_timing_context,
        )

    def resolve_provisional_timing(
        self,
        node: ProvisionalNode,
        *,
        now_epoch: float | None = None,
    ) -> tuple[int, bool]:
        """Resolve `(elapsed_seconds, has_elapsed)` for `node` on the pause-excluded active clock."""
        current_epoch = time.time() if now_epoch is None else now_epoch
        return resolve_provisional_elapsed_seconds(
            node.turn_started_at_seconds,
            workgroup=node.workgroup,
            agent=node.agent,
            step=node.step,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            context=self.phase_timing_context,
        )

    async def focus_active_item_terminal(self, item: ExplorationItem) -> bool:
        """Focus the live terminal pane working on an active `ExplorationItem`, if present."""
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
        self,
        *,
        include_minutes: bool,
        now_epoch: float | None = None,
    ) -> tuple[tuple[object, ...], ...]:
        """Return in-flight node status and timing signatures for deduplicated UI render caches."""
        current_epoch = time.time() if now_epoch is None else now_epoch
        return build_active_nodes_timing_signature(
            self.items,
            self.node_projection,
            phase_timing_context=self.phase_timing_context,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            now_epoch=current_epoch,
            include_minutes=include_minutes,
        )

    def empty_message(self) -> str:
        """Return the localized placeholder for an empty exploration graph or overview."""
        if self.sidecar_projection is not None:
            if self.sidecar_projection.family == "knowledge":
                return self.tr("No knowledge entries yet")
            if self.sidecar_projection.family == "checker":
                return self.tr("Waiting for candidate reviews…")
            return self.tr("Waiting for Watchdog check-in…")
        if self.show_live_progress and not self.items:
            if (slots := self.session_progress.explorer_slots) is not None:
                active, quota = slots
                if quota == 0:
                    return self.tr(
                        "New explorations are paused." if active else "Exploration is paused."
                    )
                return self.tr("Waiting for baseline #0 to be registered…")
            if not self.task_goal and not self.has_task_report:
                return self.tr("Waiting for task submission…")
        return self.tr("No explorations to display")

    @property
    def is_completed_session(self) -> bool:
        """Return `True` when the viewed session reached completion or its declared stop condition."""
        return self.workflow_state == WorkflowState.COMPLETED or (
            self.task_stop is not None and self.task_stop.is_natural_completion
        )

    def current_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return off-thread polled localized pause/stop diagnosis for the currently viewed session."""
        return self.pause_diagnostic

    def root_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return off-thread polled localized pause/stop diagnosis for the root session."""
        return self.pause_diagnostic if self.is_root_view else self.root_pause_diag

    def resolve_pause_alerts(self) -> PauseAlertResolution:
        """Return off-thread polled `#pause-bar`, cross-page global alert, and child pause targets."""
        return self.pause_alerts

    @property
    def effective_stopping_mode(self) -> Literal["pause", "finish"] | None:
        """Return active pause/finish transition mode from either local UI action or host shutdown."""
        if self.stopping_mode is not None:
            return self.stopping_mode
        if self.effective_root_workflow_state == WorkflowState.RUNNING:
            return self.root_stopping_mode
        return None

    def sidebar_budget_attention(
        self,
        resolution: PauseAlertResolution | None = None,
    ) -> str:
        """Return sidebar attention tag (`'auth'`, `'ready'`, `'action'`, or `''`) for `账号与预算`."""
        resolved = self.resolve_pause_alerts() if resolution is None else resolution
        return resolve_sidebar_budget_attention(
            root_diag=self.root_pause_diagnostic(),
            child_diag=resolved.child_target.diagnostic
            if resolved.child_target is not None
            else None,
            quota_notices=self.team_snapshot.quota_notices if self.show_live_progress else (),
            oauth_pools=self.team_snapshot.oauth_pools if self.show_live_progress else (),
        )

    # -------------------------------------------------------------------------
    # App composition, lifecycle, snapshot polling, and session drill-down
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the top tab/status masthead, upper graph/chart pane, divider, and lower tabs."""
        with Horizontal(id="masthead"):
            self.charts_tab = Tab(self.tr("Progress charts"), id="charts-graph-tab")
            graph_tabs = Tabs(
                Tab(self.tr("Exploration graph"), id="exploration-graph-tab"),
                Tab(self.tr("Agent team"), id="team-graph-tab"),
                self.charts_tab,
                id="graph-tabs",
            )
            graph_tabs.can_focus = False
            yield graph_tabs
            status = Static(id="session-status", markup=False)
            status.auto_links = False
            yield status
            cost_badge = Static(id="session-cost", markup=False)
            cost_badge.auto_links = False
            cost_badge.display = False
            yield cost_badge
        status_bar = Static(id="session-status-bar", markup=False)
        status_bar.auto_links = False
        status_bar.display = False
        yield status_bar
        pause_bar = Horizontal(id="pause-bar")
        pause_bar.display = False
        with pause_bar:
            pause_txt = Static(id="pause-bar-text", markup=False)
            pause_txt.auto_links = False
            yield pause_txt
            with Horizontal(id="pause-bar-actions"):
                for btn_id, init_lbl, cls_name, shown in (
                    ("pause-btn-details", "[详情]", "pause-secondary-btn", False),
                    ("pause-btn-primary", "[▶ 恢复运行]", "", True),
                    ("pause-btn-autoresume", "[○ 自动续跑]", "pause-secondary-btn", True),
                    ("pause-btn-settings", "[账号与预算]", "pause-secondary-btn", True),
                ):
                    p_btn = Button(Text(init_lbl), id=btn_id, classes=cls_name)
                    p_btn.can_focus = False
                    p_btn.display = shown
                    yield p_btn
        with ProgressPanels(id="progress-panels"):
            with Vertical(id="graphs"):
                yield EmptyBrandState(self.tr("No explorations to display"), id="empty")
                exploration_graph = ExplorationGraph()
                exploration_graph.display = False
                yield exploration_graph
                team_graph = AgentTeamGraph()
                team_graph.display = False
                yield team_graph
                charts_view = ProgressChartsView()
                charts_view.display = False
                self.charts_view = charts_view
                yield charts_view
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                with Horizontal(id="graph-zoom"):
                    for btn_label, btn_id, btn_action in (
                        ("[−]", "graph-zoom-out", "app.zoom_graph(-1)"),
                        ("[100%]", "graph-zoom-reset", "app.zoom_graph(0)"),
                        ("[+]", "graph-zoom-in", "app.zoom_graph(1)"),
                    ):
                        zoom_btn = Button(Text(btn_label), id=btn_id, action=btn_action)
                        zoom_btn.can_focus = False
                        yield zoom_btn
                toggle_btn = Button(self._details_toggle_label(), id="toggle-details")
                toggle_btn.can_focus = False
                yield toggle_btn
            yield ProgressDetails()

    async def on_mount(self) -> None:
        """Load the initial session snapshot, focus the graph, and start state/control timers."""
        self.graph = self.query_one(ExplorationGraph)
        self.team_graph = self.query_one(AgentTeamGraph)
        self.charts_view = self.query_one(ProgressChartsView)
        self.details = self.query_one(ProgressDetails)
        if inside_forersi_pane():
            hide_charts_overlay(self.root_session_directory, force=True)
        await self.sync_terminal_client_presence()
        await self.refresh_items()
        if not self.initial_redraw_done:
            self.redraw()
        if self.graph.display:
            self.graph.focus()
        # Invariant: retain strong Timer references on `self` because Textual stores timers in a
        # `WeakSet` and Python's `asyncio.create_task` + `StreamReaderProtocol` keep weak refs;
        # otherwise cyclic GC can destroy `refresh_items` mid-RPC (`herdr.sock`) and freeze the UI.
        self._refresh_timer = self.set_interval(1.0, self.refresh_items)
        self._controls_timer = self.set_interval(0.4, self.poll_ui_controls)
        self.call_after_refresh(self.mark_graph_tabs_ready)
        self.call_after_refresh(self.apply_split)
        self.call_after_refresh(self.graph.center_initial_viewport)

    def _spawn_background_task(self, coro: Coroutine[Any, Any, object]) -> asyncio.Task[object]:
        """Track a fire-and-forget UI task on `self._background_tasks` so GC cannot cancel it early."""
        task: asyncio.Task[object] = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _schedule_refresh(self, delay: float) -> None:
        """Schedule a strongly referenced one-shot `refresh_items` wake after `delay` seconds."""
        if self._deferred_refresh_timer is not None:
            self._deferred_refresh_timer.stop()
            self._deferred_refresh_timer = None
        if delay <= 0.0:
            self.call_later(self.refresh_items)
            return
        self._deferred_refresh_timer = self.set_timer(delay, self.refresh_items)

    def mark_graph_tabs_ready(self) -> None:
        """Enable user click tracking on `#graph-tabs` once Textual's initial mount settles."""
        self.graph_tabs_ready = True

    async def on_unmount(self) -> None:
        """Clear Kitty chart overlays, stop timers/tasks and focus listeners, and close SQLite."""
        self.refresh_pending = False
        for timer in (self._deferred_refresh_timer, self._refresh_timer, self._controls_timer):
            if timer is not None:
                timer.stop()
        self._deferred_refresh_timer = None
        self._refresh_timer = None
        self._controls_timer = None
        pending_tasks = tuple(self._background_tasks)
        for task in pending_tasks:
            if not task.done():
                task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        self._background_tasks.clear()
        await self.inner_panes.close()
        force_hide = inside_forersi_pane()
        if hasattr(self, "charts_view"):
            self.charts_view.hide_overlay(force=force_hide)
        else:
            hide_charts_overlay(self.root_session_directory, force=force_hide)
        async with self.refresh_lock:
            await asyncio.to_thread(self.poll_cache.close)

    def reset_viewed_session_state(self) -> None:
        """Reset in-memory view fields when initializing or switching outer/inner sessions."""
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
        self.active_graph_mode: Literal["exploration", "team", "charts"] = "exploration"
        self.user_selected_graph_tab = False
        self.session_progress = SessionProgress()
        self.task_goal = ""
        self.task_budgets = TaskBudgets()
        self.task_stop: TaskStop | None = None
        self.workflow_name = ""
        self.supports_progress_charts = False
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.pause_at_cost_usd: float | None = None
        self.pause_effective_spent_usd: float | None = None
        self.standby_live = False
        self.ssh_disconnect_error = None
        self.last_workflow_sig: tuple[int, int] | None = None
        self.last_pause_masthead = ""
        self.published_controls: SidebarControlTuple | None = None
        self.has_task_report = False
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
        self.last_data_signature = None
        self._last_pool_revision: int = -1
        self._pool_version += 1
        self._last_dag_render_sig = None
        self._last_team_render_sig = None
        self._last_tab_labels_sig = None

    def is_independently_actionable_session(self, target_dir: Path | None = None) -> bool:
        """Return `True` when `target_dir` owns a standalone host process eligible for `resume`.

        In-process attached sidecars under `<parent>/subworkflows/<name>` (`actionable=False`) are
        driven by their parent workflow process and must never spawn detached orphan hosts.
        """
        resolved = (target_dir or self.session_directory).resolve()
        if resolve_enclosing_parent_session_dir(resolved) is not None:
            return False
        if resolved == self.root_session_directory.resolve():
            return True
        matched = next(
            (s for s in self.root_inner_sessions if s.directory.resolve() == resolved),
            None,
        )
        return matched.actionable if matched is not None else True

    def rebind_session_directory(self, target_dir: Path) -> None:
        """Re-point read-only session stores to `target_dir` for instant nested-session switching."""
        resolved = target_dir.resolve()
        self.session_directory = resolved
        self.poll_cache.rebind(resolved)
        self.reset_viewed_session_state()
        if hasattr(self, "graph"):
            self.graph.initial_viewport_centered = False
        if hasattr(self, "charts_view"):
            self.charts_view.reset_for_session()
        self.details.pane_signatures.clear()
        self.details.pane_render_history.clear()
        self.details.disclosed_lines_cache.clear()
        self.details.overview_static_cache = None
        self.details.overview_benchmark_cache = None
        self.details.reset_node_state()

    async def _switch_viewed_session(
        self,
        target_dir: Path,
        *,
        next_stack: list[tuple[Path, str | None]],
        return_node_id: str | None = None,
        focus_graph: bool = False,
    ) -> None:
        """Rebind `self.session_directory`, publish sidebar view token immediately, and refresh."""
        async with self.refresh_lock:
            self.view_stack = next_stack
            self.rebind_session_directory(target_dir)
            await self.sync_sidebar_resume_metadata()
            await self.poll_session_state()
        target_item = (
            next((it for it in self.items if it.exploration_id == return_node_id), None)
            if return_node_id
            else None
        )
        self.redraw(selection=target_item)
        if focus_graph and self.graph.display:
            self.graph.focus()

    async def action_open_inner_session(
        self,
        session_name: str,
        from_node_id: str = "",
    ) -> None:
        """Drill down into subordinate task session `session_name` inside the same viewer pane."""
        resolved = resolve_inner_target_directory(
            self.session_directory,
            self.root_inner_sessions,
            self.node_inner_sessions,
            session_name,
        )
        if resolved is None or resolved[0].resolve() == self.session_directory:
            return
        target_dir, fallback_node_id = resolved
        return_node = (
            from_node_id.strip()
            or (
                self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
            )
            or fallback_node_id
        )
        await self._switch_viewed_session(
            target_dir,
            next_stack=[*self.view_stack, (self.session_directory, return_node)],
            focus_graph=True,
        )

    async def action_return_parent_session(self) -> None:
        """Pop back up to the enclosing outer RSI workflow session and re-select the parent node."""
        if not self.view_stack:
            return
        parent_dir, return_node_id = self.view_stack[-1]
        await self._switch_viewed_session(
            parent_dir,
            next_stack=self.view_stack[:-1],
            return_node_id=return_node_id,
            focus_graph=True,
        )

    def check_stamp_reload(self) -> bool:
        """Perform an O(1) runtime stamp stat check when running from a staged macOS directory."""
        if self.entry_stamp_path is None:
            return False
        archive_sig = file_stat_signature(self.entry_stamp_path)
        if archive_sig is not None and archive_sig != self.entry_archive_sig:
            self.exit("reload")
            return True
        return False

    def check_snapshot_reload(self, snapshot: SessionViewSnapshot) -> bool:
        """Exit with `'reload'` when off-thread poll detects an upgraded runtime stamp or UI package."""
        if (
            snapshot.archive_stamp_sig is not None
            and snapshot.archive_stamp_sig != self.entry_archive_sig
        ):
            self.exit("reload")
            return True
        if self.ui_package_mtime_ns and snapshot.ui_package_mtime_ns > self.ui_package_mtime_ns:
            self.exit("reload")
            return True
        return False

    def _enclosing_terminal_lost(self) -> bool:
        """Return `True` when this embedded pane lost its owning `forersi-terminal` server."""
        return not enclosing_viewer_pane_alive(
            active_terminal_session_name(self.root_session_directory.name),
            self._initial_ppid,
            in_managed_pane=inside_forersi_pane(),
        )

    async def refresh_items(self) -> None:
        """Serialize and coalesce incremental session polls across the 1-second timer and manual wakes."""
        if self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self.check_stamp_reload():
            return
        if self.initial_redraw_done and not self.viewer_active:
            self._hidden_poll_skip += 1
            if self._hidden_poll_skip < 5:
                return
            self._hidden_poll_skip = 0
        else:
            self._hidden_poll_skip = 0
        if self.initial_redraw_done and (
            self.pointer_button_down or bool(getattr(self.screen, "_selecting", False))
        ):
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

    async def poll_session_state(self) -> None:
        """Poll off-thread `SessionViewSnapshot`, apply changes on the event loop, and sync panes."""
        if self.check_stamp_reload():
            return
        self.sync_language()

        snapshot_task = asyncio.create_task(
            asyncio.to_thread(
                self.poll_cache.poll,
                is_root_view=self.is_root_view,
                language=self.language,
                entry_archive_path=self.entry_archive_path,
            )
        )
        try:
            snapshot = await asyncio.shield(snapshot_task)
        except asyncio.CancelledError:
            await asyncio.gather(snapshot_task, return_exceptions=True)
            raise
        if (
            self.poll_cache.closed
            or not self.query("#session-status")
            or self.check_snapshot_reload(snapshot)
        ):
            return

        prev_state = self.workflow_state
        prev_wf_sig = self.last_workflow_sig
        clock_changed = round(snapshot.usage_summary.active_seconds or 0.0) != round(
            self.usage_summary.active_seconds or 0.0
        )
        next_sig = snapshot.data_signature()
        changed = snapshot.pool_changed or (next_sig != self.last_data_signature)
        if (
            snapshot.pool_changed
            or snapshot.pool_revision != self._last_pool_revision
            or len(snapshot.items) != len(self.items)
        ):
            self._pool_version += 1
        self._last_pool_revision = snapshot.pool_revision

        self.items = list(snapshot.items)
        self.items_by_id = {
            item.exploration_id: item for item in self.items if item.exploration_id is not None
        }
        self.session_progress = snapshot.session_progress
        self.baselines = snapshot.baselines
        self.comparable_groups = snapshot.comparable_groups
        self.task_goal = snapshot.task_goal
        self.task_budgets = snapshot.task_budgets
        self.task_stop = snapshot.task_stop
        self.workflow_name = snapshot.workflow_name
        self.supports_progress_charts = snapshot.supports_progress_charts
        self.workflow_state = snapshot.workflow_state
        self.standby_live = snapshot.standby_live
        self.stop_reason = snapshot.stop_reason
        self.pause_at_cost_usd = snapshot.pause_at_cost_usd
        self.pause_effective_spent_usd = snapshot.pause_effective_spent_usd
        self.report_paths = list(snapshot.report_paths)
        self.report_timestamps = dict(snapshot.report_timestamps)
        self.item_record_paths = dict(snapshot.item_record_paths)
        self.has_task_report = snapshot.has_task_report
        self.usage_summary = snapshot.usage_summary
        self.knowledge_entries = list(snapshot.knowledge_entries)
        self.shared_entries = list(snapshot.shared_entries)
        self.team_snapshot = snapshot.team_snapshot
        self.node_projection = snapshot.node_projection
        self._node_visuals_by_id = snapshot.node_projection.status_map()
        self.phase_timing_context = snapshot.phase_timing_context
        self.node_inner_sessions = snapshot.node_inner_sessions
        self.resource_telemetry = snapshot.resource_telemetry
        self.inner_experiment_pulse = snapshot.inner_experiment_pulse
        self.inner_experiment_pulse_polled = True
        self.sidecar_projection = snapshot.sidecar_projection
        self.last_data_signature = next_sig

        self.last_workflow_sig = snapshot.workflow_signature
        self.last_root_workflow_sig = snapshot.root_workflow_signature
        self.root_workflow_state = snapshot.root_workflow_state
        self.root_standby_live = snapshot.root_standby_live
        self.root_stop_reason = snapshot.root_stop_reason
        self.root_task_stop = snapshot.root_task_stop
        self.root_stopping_mode = snapshot.root_stopping_mode
        self.ssh_disconnect_error = snapshot.ssh_disconnect_error
        self.root_ssh_disconnect_error = snapshot.root_ssh_disconnect_error
        self.ssh_sync_warnings = snapshot.ssh_sync_warnings
        self._flush_ssh_sync_warning_toast()
        self.reference_models = snapshot.reference_models
        self.viewed_auto_resume = snapshot.viewed_auto_resume
        self.root_auto_resume = snapshot.root_auto_resume
        self.pause_diagnostic = snapshot.pause_diagnostic
        self.root_pause_diag = snapshot.root_pause_diagnostic
        self.pause_alerts = snapshot.pause_alerts

        pause_diag = self.current_pause_diagnostic()
        current_masthead = pause_diag.short_masthead if pause_diag is not None else ""
        if current_masthead != self.last_pause_masthead:
            self.last_pause_masthead = current_masthead
            changed = True
        if (
            pause_diag is not None
            and pause_diag.kind in ("quota", "auth", "budget", "deadline", "spend_pause")
            and prev_wf_sig is not None
            and snapshot.workflow_signature != prev_wf_sig
            and (prev_state == WorkflowState.RUNNING or not snapshot.standby_live)
            and (time.monotonic() - self.last_pause_toast_at) > 3.5
        ):
            self.last_pause_toast_at = time.monotonic()
            self.notify(pause_diag.toast, severity="warning", timeout=8.0)

        root_diag = self.root_pause_diagnostic()
        if (
            root_diag is not None
            and root_diag.auto_resume_ready
            and snapshot.root_workflow_signature is not None
            and snapshot.root_workflow_signature not in self.auto_resumed_quota_sigs
            and self.can_resume_session
            and not self.resuming_session
            and self.stopping_mode is None
            and inside_forersi_pane()
        ):
            self.auto_resumed_quota_sigs.add(snapshot.root_workflow_signature)
            self.call_later(
                lambda: self._spawn_background_task(
                    self.action_resume_session(preserve_pause_at_cost=True)
                )
            )

        if (
            self.stopping_mode == "pause" and self.root_workflow_state != WorkflowState.RUNNING
        ) or (
            self.stopping_mode == "finish"
            and (
                (self.root_task_stop is not None and not self.root_task_stop.is_budget_limit)
                or self.root_workflow_state == WorkflowState.COMPLETED
            )
        ):
            self.stopping_mode = None
            changed = True

        if snapshot.root_inner_sessions != self.root_inner_sessions:
            self.root_inner_sessions = snapshot.root_inner_sessions
            if self.is_root_view:
                changed = True

        if self.effective_stopping_mode is None and inside_forersi_pane():
            for child_name, child_parent_dir, due_sig in snapshot.due_child_auto_resumes:
                if (child_name, due_sig) not in self.auto_resumed_child_quota_sigs:
                    self.auto_resumed_child_quota_sigs.add((child_name, due_sig))
                    self._spawn_background_task(
                        asyncio.to_thread(
                            spawn_detached_session_resume,
                            child_name,
                            child_parent_dir,
                            preserve_pause_at_cost=True,
                        )
                    )

        charts_tab_shown = self.charts_tab.display and not self.charts_tab.has_class("-hidden")
        if self.charts_view.charts_tab_available() != charts_tab_shown or (
            self.active_graph_mode == "charts"
            and self.charts_view.inline_charts_available() != self.charts_view.display
        ):
            changed = True

        if not self.show_live_progress:
            self._live_clock.reset_live_watermark()

        now_epoch = time.time()
        live_clock = self.live_active_seconds(now_epoch=now_epoch)
        live_second = int(live_clock) if live_clock is not None else int(now_epoch)
        live_second_ticked = self.show_live_progress and (
            live_second != self._live_clock.last_tick_second
        )
        if self.show_live_progress:
            self._live_clock.last_tick_second = live_second

        has_any_graph_data = bool(
            self._sidecar_graph_nodes() or self.items or self.provisional_nodes or self.report_paths
        )
        if changed or (self.selected is None and has_any_graph_data):
            if self.viewer_active or not self.initial_redraw_done:
                self._pending_hidden_redraw = False
                self.redraw()
            else:
                self._pending_hidden_redraw = True
            if (
                snapshot.pool_changed
                and self.viewer_active
                and self.active_graph_mode != "charts"
                and hasattr(self.charts_view, "prewarm_selected_chart")
            ):
                self.charts_view.prewarm_selected_chart()
        elif self.viewer_active:
            if clock_changed:
                self.update_cost_badge()
            if live_second_ticked and self.active_graph_mode == "exploration":
                self.graph.tick_live_durations(now_epoch=now_epoch)
            if self.details_visible and (
                (self.details.tab == "cost-tab" and (clock_changed or live_second_ticked))
                or (live_second_ticked and self.details.tab == "overview-tab")
                or (
                    live_second_ticked
                    and self.details.tab in ("proposal-tab", "experiment")
                    and (
                        isinstance(self.selected, ProvisionalNode)
                        or (
                            (sel_item := self.selected_exploration_item) is not None
                            and self.resolve_item_phase_timings(
                                sel_item, now_epoch=now_epoch
                            ).active_phase
                            is not None
                        )
                    )
                )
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

    # -------------------------------------------------------------------------
    # Upper canvas rendering, tab switching, zoom, and selection routing
    # -------------------------------------------------------------------------

    def redraw(self, selection: GraphNode | None = None, *, node_clicked: bool = False) -> None:
        """Re-render the single-row top bar, active upper graph/chart view, and lower detail tabs."""
        self.initial_redraw_done = True
        if selection is None:
            selection = self.selected
        if self.sidecar_projection is not None:
            sidecar_nodes = self._sidecar_graph_nodes()
            matched = next((n for n in sidecar_nodes if nodes_equal(n, selection)), None)
            if matched is not None:
                selection = matched
            elif not sidecar_nodes:
                selection = None
            elif self.sidecar_projection.family == "knowledge":
                selection = sidecar_nodes[0]
            elif self.sidecar_projection.family == "checker":
                selection = next(
                    (
                        n
                        for n in sidecar_nodes
                        if isinstance(n, CheckerVerdictNode) and n.verdict == "reviewing"
                    ),
                    next(
                        (
                            n
                            for n in reversed(sidecar_nodes)
                            if isinstance(n, CheckerVerdictNode)
                            and n.verdict != "knowledge_verified"
                            and n.exploration_id != "0"
                        ),
                        sidecar_nodes[-1],
                    ),
                )
            else:
                selection = sidecar_nodes[-1]
        else:
            visible = list(self.items)
            provisional = list(self.provisional_nodes)
            if isinstance(selection, Path) and selection in self.report_paths:
                pass
            elif isinstance(selection, ProvisionalNode):
                matched_prov = next((p for p in provisional if nodes_equal(p, selection)), None)
                if matched_prov is not None:
                    selection = matched_prov
                else:
                    sel_root = (
                        selection.prior_agents[0] if selection.prior_agents else selection.agent
                    )
                    sel_prefix, sel_seat, _ = parse_member_seat_and_generation(sel_root)
                    selection = next(
                        (
                            it
                            for it in reversed(visible)
                            if it.exploration_id is not None
                            and not it.reused_from
                            and not it.branch_stop_reason
                            and it.status not in ("mature", "retired", "rejected")
                            and item_matches_provisional_seat(
                                it,
                                workgroup=selection.workgroup,
                                agent=selection.agent,
                                prefix=sel_prefix.lower(),
                                seat=sel_seat,
                            )
                        ),
                        None,
                    )
            else:
                old_id = (
                    selection.exploration_id if isinstance(selection, ExplorationItem) else None
                )
                selection = next((item for item in visible if item.exploration_id == old_id), None)
            if selection is None:
                selection = (
                    visible[0]
                    if visible
                    else (
                        provisional[0]
                        if provisional
                        else (self.report_paths[-1] if self.report_paths else None)
                    )
                )
        if not nodes_equal(selection, self.selected):
            self.details.reset_node_state()
        self.selected = selection

        self.render_active_upper_graph(
            selection=selection,
            allow_auto_fallback=not self.user_selected_graph_tab,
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

    def render_active_upper_graph(
        self,
        *,
        selection: GraphNode | None,
        allow_auto_fallback: bool,
    ) -> None:
        """Sync `#graph-tabs`, render the active upper widget, and toggle `#empty` visibility."""
        sidecar_nodes = self._sidecar_graph_nodes()
        provisional = () if self.sidecar_projection is not None else self.provisional_nodes
        has_graph_nodes = (
            bool(sidecar_nodes)
            if self.sidecar_projection is not None
            else bool(self.items or provisional or self.report_paths)
        )
        has_team_nodes = bool(
            self.team_snapshot.members
            or self.team_snapshot.context_cards
            or self.team_snapshot.pending_explorer_slots > 0
        )
        charts_tab_supported = self.charts_view.charts_tab_available()
        has_chart_nodes = charts_tab_supported and self.charts_view.inline_charts_available()

        if self.active_graph_mode == "charts" and not charts_tab_supported:
            self.user_selected_graph_tab = False
            allow_auto_fallback = True
        if allow_auto_fallback:
            self.active_graph_mode = (
                "team" if (not has_graph_nodes and has_team_nodes) else "exploration"
            )
        target_graph_tab = GRAPH_MODE_TO_TAB_ID[self.active_graph_mode]
        graph_tabs = self.query_one("#graph-tabs", Tabs)
        with graph_tabs.prevent(Tabs.TabActivated):
            if graph_tabs.active != target_graph_tab:
                graph_tabs.active = target_graph_tab
            self.charts_tab.display = charts_tab_supported
            if charts_tab_supported:
                if self.charts_tab.has_class("-hidden"):
                    graph_tabs.show("charts-graph-tab")
            elif not self.charts_tab.has_class("-hidden"):
                graph_tabs.hide("charts-graph-tab")

        if self.active_graph_mode == "team":
            team_sig = (
                self.team_snapshot,
                self.show_live_progress,
                self.is_completed_session,
                self.standby_live,
                self.language,
            )
            if team_sig != self._last_team_render_sig:
                self._last_team_render_sig = team_sig
                self.team_graph.show_team(
                    self.team_snapshot,
                    live=self.show_live_progress,
                    completed=self.is_completed_session,
                    standby_live=self.standby_live,
                )
        elif self.active_graph_mode == "charts":
            self.charts_view.refresh()
        else:
            prov_width_cap = self.graph.provisional_viewport_width_cap() if provisional else None
            dag_sig = (
                self._pool_version,
                self.language,
                self.graph.zoom_percent,
                prov_width_cap,
                self.show_live_progress,
                self.is_completed_session,
                self.task_stop.is_budget_limit if self.task_stop is not None else None,
                self.session_progress.blocked_experiments,
                tuple(self.report_paths),
                self.node_inner_sessions,
                self.active_nodes_timing_signature(include_minutes=False),
                self.sidecar_projection.graph_signature()
                if self.sidecar_projection is not None
                else None,
            )
            if dag_sig != self._last_dag_render_sig:
                self._last_dag_render_sig = dag_sig
                self.graph.show_items(
                    self.items,
                    selection,
                    self.report_paths,
                    provisional_nodes=provisional,
                    sidecar_projection=self.sidecar_projection,
                )
            else:
                if not nodes_equal(selection, self.graph.selected):
                    self.graph.update_selection(selection)
                if self.show_live_progress:
                    self.graph.tick_live_durations()

        self.sync_upper_graph_visibility(
            has_graph_nodes=has_graph_nodes,
            has_team_nodes=has_team_nodes,
            has_chart_nodes=has_chart_nodes,
        )

    def sync_upper_graph_visibility(
        self,
        *,
        has_graph_nodes: bool,
        has_team_nodes: bool,
        has_chart_nodes: bool = False,
    ) -> None:
        """Toggle visibility and animations across `ExplorationGraph`, `AgentTeamGraph`, `ProgressChartsView`, and `#empty`."""
        empty = self.query_one("#empty", EmptyBrandState)
        if self.active_graph_mode == "team":
            self.graph.display = False
            self.charts_view.display = False
            self.charts_view.hide_overlay()
            self.team_graph.display = has_team_nodes
            empty.display = not has_team_nodes
            if not has_team_nodes:
                empty.set_message(self.tr("No team members to display"))
        elif self.active_graph_mode == "charts":
            self.graph.display = False
            self.team_graph.display = False
            self.charts_view.display = has_chart_nodes
            empty.display = not has_chart_nodes
            if not has_chart_nodes:
                self.charts_view.hide_overlay()
                empty.set_message(self.tr("No measured metrics to plot yet"))
        else:
            self.team_graph.display = False
            self.charts_view.display = False
            self.charts_view.hide_overlay()
            self.graph.display = has_graph_nodes
            empty.display = not has_graph_nodes
            if not has_graph_nodes:
                empty.set_message(self.empty_message())
        self.graph.sync_animation_timer()
        self.team_graph.sync_animation_timer()
        self.sync_graph_zoom_controls()

    def action_zoom_graph(self, step: int) -> None:
        """Rescale the exploration graph and retain the selected node."""
        if not self.graph.display:
            return
        self.graph.focus()
        if self.graph.change_zoom(step):
            self._last_dag_render_sig = None
            self.redraw()
            self.graph.call_after_refresh(self.graph.reveal_selection)

    def sync_graph_zoom_controls(self) -> None:
        """Show the current scale and disable controls at the limits of the zoom range."""
        self.query_one("#graph-zoom").display = self.graph.display
        zoom_out = self.query_one("#graph-zoom-out", Button)
        zoom_reset = self.query_one("#graph-zoom-reset", Button)
        zoom_in = self.query_one("#graph-zoom-in", Button)
        zoom_out.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[0]
        zoom_in.disabled = self.graph.zoom_percent == self.graph.ZOOM_LEVELS[-1]
        zoom_reset.label = Text(f"[{self.graph.zoom_percent}%]")
        zoom_out.tooltip = self.tr("Zoom out (-)")
        zoom_reset.tooltip = self.tr("Reset zoom (0)")
        zoom_in.tooltip = self.tr("Zoom in (+)")

    @on(Tabs.TabActivated, "#graph-tabs")
    def on_graph_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch upper canvas across `Exploration graph`, `Agent team`, and `Progress charts`."""
        event.stop()
        if not self.graph_tabs_ready or event.tab.id is None:
            return
        self.user_selected_graph_tab = True
        if event.tab.id == "team-graph-tab":
            self.active_graph_mode = "team"
        elif event.tab.id == "charts-graph-tab":
            self.active_graph_mode = "charts"
        else:
            self.active_graph_mode = "exploration"
        self.show_session_status()
        self.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)
        self.apply_split()

    def action_switch_upper_view(self, mode: str) -> None:
        """Switch the upper canvas across `Exploration graph`, `Agent team`, and `Progress charts`."""
        target_id = GRAPH_MODE_TO_TAB_ID.get(mode)
        charts_hidden = not self.charts_tab.display or self.charts_tab.has_class("-hidden")
        if not target_id or (mode == "charts" and charts_hidden):
            return
        self.query_one("#graph-tabs", Tabs).active = target_id

    async def action_activate_team_member(
        self,
        workgroup: str,
        agent: str,
        fallback_item_id: str = "",
        subworkflow_name: str = "",
        prior_agents: Sequence[str] = (),
    ) -> None:
        """Focus `(workgroup, agent)`'s live or dormant terminal pane across all `Work progress` views."""
        resolved_priors = tuple(prior_agents)
        resolved_subwf = subworkflow_name
        if not resolved_priors or not resolved_subwf:
            matched_member = next(
                (
                    m
                    for m in self.team_snapshot.members
                    if m.workgroup == workgroup and (m.agent == agent or agent in m.prior_agents)
                ),
                None,
            )
            if matched_member is not None:
                if not resolved_priors:
                    resolved_priors = (
                        matched_member.prior_agents
                        if matched_member.agent == agent
                        else (*matched_member.prior_agents, matched_member.agent)
                    )
                if not resolved_subwf:
                    resolved_subwf = matched_member.subworkflow_name
        focused = await focus_team_member_pane(
            self.root_session_directory,
            is_root_view=self.is_root_view,
            viewed_session_directory=self.session_directory,
            workgroup=workgroup,
            agent=agent,
            root_inner_sessions=self.root_inner_sessions,
            explicit_inner_session=resolved_subwf,
            fallback_agents=resolved_priors,
        )
        if not focused and resolved_subwf:
            await self.action_open_inner_session(resolved_subwf)
        elif not focused and fallback_item_id:
            target_tab = "experiments-tab" if agent == AUTO_EVAL_AGENT_NAME else "proposal-tab"
            await self.action_jump_to_node(fallback_item_id, target_tab)

    async def activate_team_context_action(self, action_token: str) -> None:
        """Handle clicks on upstream/downstream `TeamContextCard`s in sidecar `AgentTeamGraph`s."""
        if action_token == "open_parent":
            if self.view_stack:
                await self.action_return_parent_session()
            elif (
                self.sidecar_projection is not None
                and self.sidecar_projection.target_session_directory is not None
                and self.sidecar_projection.target_session_directory != self.session_directory
            ):
                await self._switch_viewed_session(
                    self.sidecar_projection.target_session_directory,
                    next_stack=[*self.view_stack, (self.session_directory, None)],
                    focus_graph=True,
                )
        elif action_token == "open_target":
            if (
                self.sidecar_projection is not None
                and self.sidecar_projection.target_session_directory is not None
                and self.sidecar_projection.target_session_directory != self.session_directory
            ):
                await self._switch_viewed_session(
                    self.sidecar_projection.target_session_directory,
                    next_stack=[*self.view_stack, (self.session_directory, None)],
                    focus_graph=True,
                )
        elif action_token.startswith("detail_tab:"):
            tab_id = action_token.removeprefix("detail_tab:").strip()
            if tab_id:
                await self.action_open_detail_tab(tab_id)

    def action_select_chart_metric(self, index: int) -> None:
        """Select metric pill `index` inside `ProgressChartsView`."""
        self.charts_view.select_metric_index(index)

    def action_cycle_chart_metric(self, delta: int) -> None:
        """Step through available metric series inside `ProgressChartsView`."""
        self.charts_view.cycle_metric(delta)

    def action_set_chart_axis(self, axis: str) -> None:
        """Switch X-axis mode (`'time'`, `'step'`, `'cost'`, `'calls'`, `'tokens'`, `'compute'`)."""
        self.charts_view.set_axis_mode(axis)

    def action_cycle_chart_axis(self, delta: int = 1) -> None:
        """Step forward or backward across chart X-axes (`x` / `X`) when `Progress charts` is active."""
        if self.active_graph_mode == "charts":
            self.charts_view.cycle_axis_mode(delta)

    def action_set_chart_y_mode(self, mode: str) -> None:
        """Switch Y-axis scale (`'raw'`, `'gain_pct'`, `'multiple'`) across charts and `Overview`."""
        if (
            self.charts_view.set_y_mode(mode)
            and self.details_visible
            and self.details.tab == "overview-tab"
        ):
            self.details.show_selection()

    def action_cycle_chart_y_mode(self, delta: int = 1) -> None:
        """Cycle Y-axis scale (`y` / `Y`) across `Raw`, `Gain %`, and `Multiple ×`."""
        if (
            self.charts_view.cycle_y_mode(delta)
            and self.details_visible
            and self.details.tab == "overview-tab"
        ):
            self.details.show_selection()

    def action_set_chart_kind(self, kind: str) -> None:
        """Switch active chart view between `'milestones'` and `'search'`."""
        self.charts_view.set_chart_kind(kind)
        if self.details_visible and self.details.tab == "overview-tab":
            self.details.show_selection()

    async def action_open_chart_png(self, kind: str) -> None:
        """Open the active `milestones` or `search` PNG chart in the OS image viewer."""
        await self.charts_view.open_chart_png(kind)

    async def action_open_metric_chart_png(
        self,
        condition: str,
        metric: str,
        unit: str,
        direction: str,
        kind: str = "",
    ) -> None:
        """Open a metric's PNG chart (`self.charts_view.chart_kind` by default) in the OS viewer."""
        resolved_kind = kind or self.charts_view.chart_kind
        await self.charts_view.open_chart_png(
            resolved_kind,
            key=(condition, metric, unit, direction),
        )

    async def select_node(self, selection: GraphNode) -> None:
        """Select a graph node in O(1) without recomputing DAG layout or recomposing footer keys."""
        node_changed = not nodes_equal(selection, self.selected)
        leaving_session_tab = self.details.tab in SESSION_TABS
        if node_changed:
            self.details.reset_node_state()
        self.selected = selection
        self.graph.update_selection(selection)
        kb_entry = (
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
        if kb_entry is not None:
            self.details.expanded_knowledge_keys.add(kb_entry.unique_key)
            cat_label = localize_knowledge_category(kb_entry.category_title, self.language)
            for sec_key in (
                "kb:all",
                "kb:session",
                "kb:mounted",
                f"kb:all:cat:{cat_label}",
                f"kb:session:cat:{cat_label}",
                f"kb:mounted:cat:{cat_label}",
            ):
                self.details.section_states[sec_key] = True
        self.details.sync_tabs_for_selection(node_clicked=True)
        self.apply_split()
        self.details.show_selection()
        if node_changed or leaving_session_tab:
            self.details.scroll_active_home()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()

    async def on_exploration_graph_selected(self, event: ExplorationGraph.Selected) -> None:
        """Handle mouse click or arrow-key selection emitted by `ExplorationGraph`."""
        await self.select_node(event.item)

    async def action_toggle_knowledge_entry(self, entry_key: str) -> None:
        """Expand or collapse one knowledge article inside `ProgressDetails`."""
        if entry_key in self.details.expanded_knowledge_keys:
            self.details.expanded_knowledge_keys.remove(entry_key)
            self.details.discard_entry_companion_keys(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_knowledge_keys.add(entry_key)
        await self.details.refresh_file()
        self.details.show_selection()

    def action_collapse_knowledge_entry(self, entry_key: str) -> None:
        """Collapse `entry_key` from its bottom pill and keep its header smoothly in view."""
        if entry_key not in self.details.expanded_knowledge_keys:
            return
        before_y = self.details.query_one("#knowledge-pane", VerticalScroll).scroll_y
        self.details.expanded_knowledge_keys.discard(entry_key)
        self.details.discard_entry_companion_keys(entry_key)
        self.details.show_selection()
        self.details.scroll_anchor_if_above(
            "knowledge-pane",
            "knowledge-body",
            f"app.toggle_knowledge_entry({entry_key!r})",
            before_scroll_y=before_y,
        )

    async def action_toggle_knowledge_asset(self, asset_key: str) -> None:
        """Expand or collapse one companion file inside an expanded knowledge card."""
        if asset_key in self.details.expanded_knowledge_asset_keys:
            self.details.expanded_knowledge_asset_keys.discard(asset_key)
            self.details.show_selection()
            return
        self.details.expanded_knowledge_asset_keys.add(asset_key)
        await self.details.refresh_file()
        self.details.show_selection()

    def action_collapse_knowledge_asset(self, asset_key: str) -> None:
        """Collapse `asset_key` from its bottom pill and keep its header smoothly in view."""
        if asset_key not in self.details.expanded_knowledge_asset_keys:
            return
        before_y = self.details.query_one("#knowledge-pane", VerticalScroll).scroll_y
        self.details.expanded_knowledge_asset_keys.discard(asset_key)
        self.details.show_selection()
        self.details.scroll_anchor_if_above(
            "knowledge-pane",
            "knowledge-body",
            f"app.toggle_knowledge_asset({asset_key!r})",
            before_scroll_y=before_y,
        )

    async def action_toggle_shared_entry(self, entry_key: str) -> None:
        """Expand or collapse one shared profile, runbook, or benchmark script inside `ProgressDetails`."""
        entry = next((e for e in self.shared_entries if e.key == entry_key), None)
        currently_open = (
            self.details.is_shared_entry_expanded(entry)
            if entry is not None
            else (entry_key in self.details.expanded_shared_keys)
        )
        self.details.toggled_shared_keys.add(entry_key)
        if currently_open:
            self.details.expanded_shared_keys.discard(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_shared_keys.add(entry_key)
        await self.details.refresh_file()
        self.details.show_selection()

    def action_toggle_section(self, section_key: str, default_expanded: bool = True) -> None:
        """Expand or collapse any major or nested section across `Overview`, `Cost`, `Proposal`, or `Experiments`."""
        was_expanded = self.details.is_section_expanded(section_key, default=default_expanded)
        overview_anchor = {
            "overview:goal_full": "app.toggle_section('overview:goal', True)",
            "overview:pause_diag_full": "app.toggle_section('overview:pause_diag', True)",
        }.get(section_key)
        before_y = (
            self.details.query_one("#overview-pane", VerticalScroll).scroll_y
            if (was_expanded and overview_anchor is not None)
            else 0.0
        )
        self.details.toggle_section(section_key, default=default_expanded)
        self.details.show_selection()
        if was_expanded and overview_anchor is not None:
            self.details.scroll_anchor_if_above(
                "overview-pane",
                "overview-body",
                overview_anchor,
                before_scroll_y=before_y,
            )

    async def action_jump_to_node(
        self,
        exploration_id: str,
        target_tab: str = "proposal-tab",
    ) -> None:
        """Select `exploration_id` in the DAG and open `target_tab` when clicked from `Overview`."""
        target: GraphNode | None = next(
            (item for item in self.items if item.exploration_id == exploration_id),
            None,
        )
        if target is None and self.sidecar_projection is not None:
            target = next(
                (
                    node
                    for node in self.sidecar_projection.checker_nodes
                    if node.exploration_id == exploration_id
                ),
                None,
            )
        if target is None:
            return
        switched_mode = False
        if self.active_graph_mode != "exploration":
            self.user_selected_graph_tab = True
            self.active_graph_mode = "exploration"
            self.redraw(target, node_clicked=True)
            switched_mode = True
        self.details.node_tab = target_tab
        await self.select_node(target)
        if self.active_graph_mode == "exploration":
            self.graph.reveal_selection()
            if switched_mode:
                self.graph.call_after_refresh(self.graph.reveal_selection)

    async def action_jump_to_provisional(self, workgroup: str, agent: str) -> None:
        """Select `(workgroup, agent)`'s provisional card on `ExplorationGraph` and open `Proposal`."""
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
        switched_mode = False
        if self.active_graph_mode != "exploration":
            self.user_selected_graph_tab = True
            self.active_graph_mode = "exploration"
            self.redraw(target, node_clicked=True)
            switched_mode = True
        await self.select_node(target)
        if self.active_graph_mode == "exploration":
            self.graph.reveal_selection()
            if switched_mode:
                self.graph.call_after_refresh(self.graph.reveal_selection)

    async def action_open_detail_tab(self, tab_id: str) -> None:
        """Open a session-wide detail tab (`shared-tab`, `knowledge-tab`, `cost-tab`, `overview-tab`)."""
        self.details.tab = tab_id
        self.details.pinned_session_tab = True
        self.apply_split()
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()
        self.details.show_selection()

    async def action_show_cost(self) -> None:
        """Open the session-wide `Cost & usage` tab (`C` shortcut or `#session-cost` click)."""
        await self.action_open_detail_tab("cost-tab")

    # -------------------------------------------------------------------------
    # Sidebar requests, budget settings, pause recovery, and status masthead
    # -------------------------------------------------------------------------

    async def poll_ui_controls(self) -> None:
        """Coalesce language sync, host theme sync, SSH client mode, and sidebar request-file checks."""
        if self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self.check_stamp_reload():
            return
        if not self.viewer_active:
            await self.watch_sidebar_view_request()
            await self.watch_sidebar_resume_request()
            await self.watch_sidebar_stop_request()
            return
        self.sync_language()
        await self.sync_client_theme()
        ssh_now = client_ssh_active(self.root_session_directory)
        if ssh_now != self.ssh_pty_viewer_active:
            self.ssh_pty_viewer_active = ssh_now
            if hasattr(self, "graph"):
                self.graph.sync_animation_timer()
            if hasattr(self, "team_graph"):
                self.team_graph.sync_animation_timer()
            if self.charts_view.display:
                self.charts_view.refresh()
        await self.watch_sidebar_view_request()
        await self.watch_sidebar_resume_request()
        await self.watch_sidebar_stop_request()

    async def sync_terminal_client_presence(self) -> None:
        """Pause 14.3 FPS timers when Herdr reports zero attached viewers on this pane."""
        active = await query_terminal_viewer_active(self.root_session_directory)
        if active is not None:
            self.set_viewer_active(active)

    async def watch_sidebar_view_request(self) -> None:
        """Handle left-sidebar `.view-request` clicks switching between root RSI and inner sessions."""
        request_path = (
            self.root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".view-request"
        )
        payload = consume_sidebar_request_file(request_path)
        if not payload:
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
                resolution = self.resolve_pause_alerts()
                target = resolution.active_bar_target or resolution.global_alert_target
                await self.action_open_budget_settings(
                    target.session_directory if target is not None else None
                )
            return
        if payload == "resume_alert":
            await self.execute_pause_recovery(self.resolve_pause_alerts().global_alert_target)
            return
        if payload == "open_alert_detail":
            if self._pending_hidden_redraw:
                self._pending_hidden_redraw = False
                self.redraw()
            if isinstance(self.screen, PauseDetailModal):
                return
            if isinstance(self.screen, ModalScreen):
                self.screen.dismiss(None)
            resolution = self.resolve_pause_alerts()
            await self.action_open_pause_details(
                resolution.global_alert_target or resolution.active_bar_target
            )
            return
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
        if payload == "root":
            if not self.view_stack:
                return
            await self._switch_viewed_session(
                self.root_session_directory,
                next_stack=[],
                return_node_id=self.view_stack[0][1],
            )
            return
        if payload.startswith("inner:"):
            inner_name = payload.removeprefix("inner:").strip()
            resolved = resolve_inner_target_directory(
                self.root_session_directory,
                self.root_inner_sessions,
                self.node_inner_sessions if self.is_root_view else {},
                inner_name,
            )
            if resolved is None or resolved[0].resolve() == self.session_directory:
                return
            target_dir, primary_node_id = resolved
            root_return_node = (
                self.view_stack[0][1]
                if self.view_stack
                else (
                    primary_node_id
                    or (
                        self.selected.exploration_id
                        if isinstance(self.selected, ExplorationItem)
                        else None
                    )
                )
            )
            await self._switch_viewed_session(
                target_dir,
                next_stack=[(self.root_session_directory, root_return_node)],
            )

    async def action_open_budget_settings(self, target_dir: Path | None = None) -> None:
        """Open the zero-LLM modal for editing subscriptions, sign-in, per-backend caps, and role models."""
        if isinstance(self.screen, BudgetHarnessModal):
            return
        modal = await build_budget_settings_modal(
            active_target=target_dir or self.session_directory,
            viewed_session_directory=self.session_directory,
            root_session_directory=self.root_session_directory,
            root_inner_sessions=self.root_inner_sessions,
            language=self.language,
            viewed_usage_summary=self.usage_summary,
            viewed_workflow_state=self.workflow_state,
            viewed_pause_diag=self.current_pause_diagnostic(),
            viewed_live_progress=self.show_live_progress,
            team_snapshot=self.team_snapshot,
            root_auto_resume=self.root_auto_resume,
        )
        self.push_screen(modal, self.on_budget_modal_closed)

    async def on_budget_modal_closed(self, outcome: BudgetModalOutcome | None) -> None:
        """Refresh budgets or live account bindings immediately after closing the modal."""
        if outcome is None:
            self.show_session_status()
            return
        if outcome.switch_session_dir is not None:
            if outcome.accounts_mutated:
                self.poll_cache.team_state_sig = None
                await self.refresh_items()
            switch_dir = outcome.switch_session_dir
            self.call_later(
                lambda: self._spawn_background_task(self.action_open_budget_settings(switch_dir))
            )
            return
        if not outcome.saved:
            if outcome.accounts_mutated:
                self.poll_cache.team_state_sig = None
                await self.refresh_items()
            else:
                self.show_session_status()
            if outcome.message:
                self.notify(outcome.message, timeout=7.0)
            return
        self.poll_cache.invalidate_task_metadata()
        self.poll_cache.team_state_sig = None
        await self.refresh_items()
        if outcome.resume_requested:
            if outcome.message:
                self.notify(outcome.message)
            await self.resume_target_session(
                outcome.target_session_dir or self.session_directory,
                preserve_pause_at_cost=True,
            )
        elif outcome.message:
            self.notify(outcome.message)

    async def execute_pause_recovery(self, target: PauseAlertTarget | None) -> None:
        """Execute 1-click primary recovery (`resume`, `+2h`, `+budget`, or `auth`) for `target`."""
        if target is None:
            await self.action_resume_viewed_session()
            return
        target_directory = target.session_directory.resolve()
        if target.diagnostic.kind == "auth":
            await self.action_open_budget_settings(target_directory)
            return
        if target.diagnostic.kind in ("deadline", "budget"):
            error_message = await extend_paused_session_budget(
                target_directory,
                diagnostic_kind=target.diagnostic.kind,
                viewed_directory=self.session_directory,
                viewed_usage=self.usage_summary,
            )
            if error_message is not None:
                self.notify(error_message, severity="error", timeout=6.0)
                return
        await self.resume_target_session(target_directory)

    @on(Button.Pressed, "#pause-btn-details")
    async def handle_pause_bar_details(self) -> None:
        """Open `PauseDetailModal` showing full untruncated pause or fault details."""
        await self.action_open_pause_details()

    def _active_pause_detail_target(self) -> PauseAlertTarget | None:
        """Resolve the best available `PauseAlertTarget` for on-demand diagnostic inspection."""
        return resolve_pause_detail_target(
            self.resolve_pause_alerts(),
            viewed_directory=self.session_directory,
            viewed_diagnostic=self.current_pause_diagnostic(),
            viewed_auto_resume=self.viewed_auto_resume,
        )

    async def action_open_pause_details(
        self,
        explicit_target: PauseAlertTarget | None = None,
    ) -> None:
        """Open `PauseDetailModal` off-thread with full untruncated text and trailing log excerpt."""
        if isinstance(self.screen, PauseDetailModal):
            self.screen.dismiss(None)
            return
        target = explicit_target or self._active_pause_detail_target()
        if target is None:
            return
        modal = await build_pause_detail_modal(
            target,
            language=self.language,
            actionable=self.is_independently_actionable_session(target.session_directory),
        )

        async def _handle_detail_outcome(action_token: str | None) -> None:
            if not action_token:
                return
            if action_token == "recover":
                await self.execute_pause_recovery(target)
            elif action_token.startswith("inner:"):
                if inner_name := action_token.removeprefix("inner:").strip():
                    await self.action_open_inner_session(inner_name)
            elif action_token.startswith("member:"):
                member_key = action_token.removeprefix("member:").strip()
                if "/" in member_key:
                    wg_name, ag_name = member_key.split("/", 1)
                    await self.action_activate_team_member(wg_name, ag_name)

        self.push_screen(modal, _handle_detail_outcome)

    async def action_copy_pause_details(self) -> None:
        """Copy full untruncated pause or fault details directly from `Overview`."""
        target = self._active_pause_detail_target()
        if target is None:
            return
        payload = await asyncio.to_thread(build_pause_detail_copy_text, target, self.language)
        copy_to_clipboard_nonblocking(self, payload)
        self.notify(self.tr("Copied full diagnostic details"), timeout=4.0)

    @on(Button.Pressed, "#pause-btn-primary")
    async def handle_pause_bar_primary(self) -> None:
        """Execute the 1-click primary recovery action from `#pause-bar`."""
        await self.execute_pause_recovery(self.resolve_pause_alerts().active_bar_target)

    @on(Button.Pressed, "#pause-btn-autoresume")
    async def handle_pause_bar_autoresume(self) -> None:
        """Toggle `auto_resume_on_quota_reset` off-thread in 1 click directly on `#pause-bar`."""
        target_directory, new_enabled, self.pause_alerts = await toggle_pause_alert_autoresume(
            self.resolve_pause_alerts(),
            viewed_directory=self.session_directory,
            viewed_auto_resume=self.viewed_auto_resume,
        )
        if target_directory == self.session_directory.resolve():
            self.viewed_auto_resume = new_enabled
        if target_directory == self.root_session_directory.resolve():
            self.root_auto_resume = new_enabled
        self.show_session_status()
        self._schedule_refresh(0.05)

    @on(Button.Pressed, "#pause-btn-settings")
    async def handle_pause_bar_settings(self) -> None:
        """Open `BudgetHarnessModal` from `#pause-bar` focused on the alerting session."""
        target = self.resolve_pause_alerts().active_bar_target
        await self.action_open_budget_settings(
            target.session_directory if target is not None else None
        )

    async def resume_target_session(
        self,
        target_dir: Path,
        *,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Resume `target_dir`, dispatching root interactively and standalone child sessions detached/SSH."""
        resolved_target = target_dir.resolve()
        if resolved_target == self.root_session_directory.resolve():
            await self.action_resume_session(preserve_pause_at_cost=preserve_pause_at_cost)
            return
        if not self.is_independently_actionable_session(resolved_target):
            return
        self.notify(self.tr("Resuming workflow…"))
        self.last_pause_toast_at = 0.0
        if await resume_child_session(
            resolved_target,
            preserve_pause_at_cost=preserve_pause_at_cost,
        ):
            self._schedule_refresh(0.8)

    async def action_resume_viewed_session(self) -> None:
        """Resume a stopped standalone session, or confirm in-place Coordinator refresh when live."""
        coord = find_rotatable_coordinator_member(
            self.team_snapshot,
            show_live_progress=self.show_live_progress,
        )
        if not self.can_resume_session and coord is not None:
            modal = build_coordinator_refresh_modal(coord, language=self.language)

            def handle_decision(confirmed: bool | None) -> None:
                if not confirmed:
                    return
                write_coordinator_rotate_request(self.session_directory, coord.agent)
                self.notify(
                    self.tr("Refreshing {agent} conversation in place…").format(agent=coord.agent)
                )

            self.push_screen(modal, handle_decision)
            return
        if not self.is_independently_actionable_session(self.session_directory):
            if self.can_resume_session:
                await self.action_resume_session()
            return
        await self.resume_target_session(self.session_directory)

    async def sync_sidebar_resume_metadata(self) -> None:
        """Publish root workflow status, cross-page global alerts, nested catalog, and control tokens."""
        pause_resolution = self.resolve_pause_alerts()
        stopping = self.effective_stopping_mode
        workflow_status = format_sidebar_workflow_status(
            workflow_state=self.effective_root_workflow_state,
            task_stop=self.effective_root_task_stop,
            stopping_mode=stopping,
            pause_diagnostic=self.root_pause_diagnostic(),
        )
        self.published_controls = await publish_sidebar_resume_metadata(
            self.root_session_directory,
            can_resume=(self.can_resume_session and not self.resuming_session and stopping is None),
            can_pause=self.can_pause_session and stopping is None,
            can_finish=(self.can_finish_session and not self.resuming_session and stopping is None),
            workflow_status=workflow_status,
            budget_attention=self.sidebar_budget_attention(pause_resolution),
            alert_target=pause_resolution.global_alert_target,
            language=self.language,
            viewed_inner=resolve_viewed_inner_session_name(
                self.root_session_directory,
                self.session_directory,
                self.root_inner_sessions,
            ),
            inner_sessions=self.root_inner_sessions,
            prior_controls=self.published_controls,
        )

    async def sync_inner_session_sidebar_panes(self) -> None:
        """Mount or refresh zero-PTY dormant member panes and on-focus Coordinator attaches."""
        if inside_forersi_pane():
            terminal_session = active_terminal_session_name(self.root_session_directory.name)
            self.inner_panes.ensure_focus_listener(
                terminal_session,
                self.sync_inner_session_sidebar_panes,
            )
        await self.inner_panes.sync(
            root_session_directory=self.root_session_directory,
            inner_sessions=self.root_inner_sessions,
            language=self.language,
            entry_archive_path=self.entry_archive_path,
        )

    async def watch_sidebar_resume_request(self) -> None:
        """Fulfill sidebar `resume.request` triggers when no standby workflow host is alive."""
        if not self.can_resume_session or self.root_standby_live or self.resuming_session:
            return
        if consume_sidebar_request_file(
            WorkflowRunner.resume_request_path(self.root_session_directory)
        ):
            await self.action_resume_session()

    async def watch_sidebar_stop_request(self) -> None:
        """Fulfill sidebar `finish` triggers on paused sessions when no workflow host is alive."""
        if (
            self.root_standby_live
            or self.root_workflow_state == WorkflowState.RUNNING
            or self.stopping_mode is not None
        ):
            return
        mode = consume_sidebar_request_file(
            WorkflowRunner.stop_request_path(self.root_session_directory)
        ).lower()
        if mode == "finish" and self.can_finish_session:
            await self.execute_terminate_session()

    async def execute_terminate_session(self) -> None:
        """Execute confirmed task termination requested from the left terminal sidebar."""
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

    async def action_resume_session(self, *, preserve_pause_at_cost: bool = False) -> None:
        """Trigger workflow resumption requested from the left terminal sidebar."""
        if not self.can_resume_session or self.resuming_session or self.stopping_mode is not None:
            return
        self.resuming_session = True
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Resuming workflow…"))
        try:
            delay = await resume_root_session(
                self.root_session_directory,
                root_standby_live=self.root_standby_live,
                preserve_pause_at_cost=preserve_pause_at_cost,
            )
            self._schedule_refresh(delay)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            self.notify(str(exc), severity="error")
        finally:
            self.resuming_session = False
            await self.sync_sidebar_resume_metadata()

    def update_pause_action_bar(self) -> bool:
        """Show or hide `#pause-bar` with co-located 1-click recovery buttons on root and inner views."""
        return render_pause_action_bar(
            self.query_one("#pause-bar", Horizontal),
            target=self.resolve_pause_alerts().active_bar_target,
            language=self.language,
        )

    def show_session_status(self) -> None:
        """Render concise live notices in `#session-status` and paused actions in `#pause-bar`."""
        self.update_pause_action_bar()
        self.sync_tab_labels()
        self.update_cost_badge()
        overflow_active = render_masthead_session_status(
            self.query_one("#session-status", Static),
            show_live_progress=self.show_live_progress,
            team_snapshot=self.team_snapshot,
            session_progress=self.session_progress,
            language=self.language,
            overflow_widget=self.query_one("#session-status-bar", Static),
        )
        if overflow_active != self._status_overflow_active:
            self._status_overflow_active = overflow_active
            self.update_cost_badge()

    def update_cost_badge(self) -> None:
        """Render a clean, minimal clickable `#session-cost` pill in `#masthead`."""
        self.sync_tab_labels()
        masthead: Horizontal | None = None
        status_widget: Static | None = None
        tab_widgets: list[Tab] = []
        with suppress(NoMatches, WrongType):
            masthead = self.query_one("#masthead", Horizontal)
            status_widget = self.query_one("#session-status", Static)
            tab_widgets = [
                self.query_one(f"#{tid}", Tab)
                for tid in ("exploration-graph-tab", "team-graph-tab", "charts-graph-tab")
            ]
        avail_cols = available_masthead_cost_columns(
            self.size.width,
            masthead,
            tab_widgets,
            status_widget,
            overflow_bar_active=self._status_overflow_active,
        )
        render_masthead_cost_badge(
            self.query_one("#session-cost", Static),
            usage_summary=self.usage_summary,
            task_budgets=self.task_budgets,
            language=self.language,
            available_columns=avail_cols,
        )

    # -------------------------------------------------------------------------
    # Panel split sizing, language/theme sync, focus, and pointer/wheel events
    # -------------------------------------------------------------------------

    def poll_language_file(self) -> UiLanguage:
        """Read `self.language_path` only when its `st_mtime_ns` changed on disk."""
        try:
            mtime_ns: int | None = self.language_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = None
        if mtime_ns == self.language_mtime_ns and hasattr(self, "language"):
            return self.language
        self.language_mtime_ns = mtime_ns
        return read_ui_language(self.language_path)

    def sync_language(self) -> None:
        """Apply sidebar language switches within 1 second without re-reading unchanged files."""
        language = self.poll_language_file()
        if language != self.language:
            self.apply_language(language)

    def apply_language(self, language: UiLanguage) -> None:
        """Update all static headings and tab titles to `language` and schedule off-thread re-poll."""
        self.language = language
        with suppress(NoMatches, WrongType):
            toggle_btn = self.query_one("#toggle-details", Button)
            toggle_btn.label = self._details_toggle_label()
            toggle_btn.refresh(layout=True)
            self.query_one("#panel-divider").refresh(layout=True)
        self._refresh_local_node_projection()
        self.sync_tab_labels()
        self.update_pause_action_bar()
        self.redraw()
        if self.initial_redraw_done:
            self._schedule_refresh(0.0)

    def sync_tab_labels(self) -> None:
        """Synchronize tab labels for `self.language`, sidecar views, and narrow masthead widths."""
        if self.sidecar_projection is not None:
            base_graph_label = {
                "knowledge": "Knowledge graph",
                "checker": "Review verdicts",
                "watchdog": "Oversight timeline",
            }[self.sidecar_projection.family]
        elif not self.items and not self.provisional_nodes and self.report_paths:
            base_graph_label = "Oversight steps"
        else:
            base_graph_label = "Exploration graph"
        charts_shown = bool(
            hasattr(self, "charts_tab")
            and self.charts_tab.display
            and not self.charts_tab.has_class("-hidden")
        )
        self._last_tab_labels_sig = sync_masthead_tab_labels(
            self,
            language=self.language,
            base_graph_label=base_graph_label,
            is_sidecar_view=self.sidecar_projection is not None,
            is_checker_report=self.is_checker_report_view,
            charts_shown=charts_shown,
            prior_sig=self._last_tab_labels_sig,
        )

    async def sync_client_theme(self) -> None:
        """Switch between `forersi-ansi-dark` and `forersi-ansi-light` when `.client-light` updates."""
        trust_live = inside_forersi_pane() or (
            client_light_marker_signature(self.root_session_directory)
            != self._initial_client_light_sig
        )
        _, desired_theme = resolve_tui_theme_config(
            self.root_session_directory,
            trust_client_light=trust_live,
        )
        if desired_theme != self.theme and desired_theme in self.available_themes:
            self.theme = desired_theme
            set_active_syntax_light_theme(not self.current_theme.dark)
            if hasattr(self, "details"):
                self.details.file_cache.clear()
                self.details.pane_signatures.clear()
                self.details.pane_render_history.clear()
                self.details.overview_static_cache = None
                self.details.overview_benchmark_cache = None
                await self.details.refresh_file()
                self.details.show_selection()
            if hasattr(self, "charts_view"):
                self.charts_view.refresh()
            with suppress(NoMatches, WrongType):
                self.query_one("#empty", EmptyBrandState).refresh()
            self.redraw()

    def _flush_ssh_sync_warning_toast(self) -> None:
        """Present skipped remote-file warnings once per `(path, reason)` set while the viewer is active."""
        if not self.ssh_sync_warnings:
            self._last_ssh_sync_warning_keys = ()
            return
        if not self.viewer_active:
            return
        warning_keys = tuple((path, reason) for path, reason, _ in self.ssh_sync_warnings)
        if warning_keys == self._last_ssh_sync_warning_keys:
            return
        self._last_ssh_sync_warning_keys = warning_keys
        labels = [label for _, _, label in self.ssh_sync_warnings]
        shown = ", ".join(labels[:3])
        if len(labels) > 3:
            shown += f" (+{len(labels) - 3})"
        notice = self.tr("Remote SSH mirror skipped oversized file(s): {files}").format(
            files=shown
        )
        self.notify(notice, severity="warning", timeout=10.0)

    def set_viewer_active(self, active: bool) -> None:
        """Resume 14.3 FPS animations and flush pending redraws immediately when viewed; throttle when hidden."""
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
            self._flush_ssh_sync_warning_toast()
            self.call_later(self.refresh_items)

    def on_resize(self) -> None:
        """Re-fit compact `#masthead` tabs/cost pill, provisional card width, and `#pause-bar` on resize."""
        with suppress(NoMatches, WrongType):
            self.show_session_status()
            if (
                self.initial_redraw_done
                and self.active_graph_mode == "exploration"
                and self.provisional_nodes
            ):
                self.render_active_upper_graph(
                    selection=self.selected,
                    allow_auto_fallback=False,
                )

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Resume smooth animations the instant the user focuses or switches to `Work progress`."""
        self.set_viewer_active(True)

    def on_app_blur(self, _event: events.AppBlur) -> None:
        """Pause background animations and release any active drag latches when focus leaves."""
        self.release_stale_pointer_drag()
        if hasattr(self, "graph"):
            self.graph.cancel_active_pan()
        if hasattr(self, "team_graph"):
            self.team_graph.cancel_active_pan()
        self.set_viewer_active(False)

    def release_stale_pointer_drag(self) -> None:
        """Clear unclosed mouse-drag latches when `MouseUp` occurred outside the viewer pane."""
        self.pointer_button_down = False
        self.pointer_dragged = False
        self.pointer_down_offset = None
        self.pointer_down_at = 0.0
        if getattr(self.screen, "_selecting", False):
            self.screen._selecting = False  # type: ignore[attr-defined]
        self.end_split_drag()
        if self.deferred_refresh_after_drag:
            self.deferred_refresh_after_drag = False
            self.call_later(self.refresh_items)

    async def on_event(self, event: events.Event) -> None:
        """Track mouse drag vs stationary click so drag-selecting clickable text never fires `@click`."""
        if isinstance(event, events.MouseDown):
            self.pointer_down_offset = (event.screen_x, event.screen_y)
            self.pointer_button_down = True
            self.pointer_down_at = time.monotonic()
            self.pointer_dragged = False
            self.last_mouseup_was_drag = False
        elif isinstance(event, events.MouseMove):
            if event.button != 0:
                self.pointer_button_down = True
                self.pointer_down_at = time.monotonic()
                if self.pointer_down_offset is not None and (
                    abs(event.screen_x - self.pointer_down_offset[0]) >= 2
                    or abs(event.screen_y - self.pointer_down_offset[1]) >= 1
                ):
                    self.pointer_dragged = True
            elif self.pointer_button_down or bool(getattr(self.screen, "_selecting", False)):
                self.release_stale_pointer_drag()
        elif isinstance(event, events.AppBlur):
            if self.pointer_button_down or bool(getattr(self.screen, "_selecting", False)):
                self.release_stale_pointer_drag()
        elif isinstance(event, events.MouseUp):
            down_offset = self.pointer_down_offset
            was_drag = self.pointer_dragged
            self.pointer_button_down = False
            self.pointer_down_at = 0.0
            self.last_mouseup_was_drag = was_drag
            self.pointer_dragged = False
            self.pointer_down_offset = None
            if was_drag:
                self._mouse_down_widget = None
            elif (
                down_offset is not None
                and (event.screen_x, event.screen_y) != down_offset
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

    async def _broker_event(
        self,
        event_name: str,
        event: events.Event,
        default_namespace: DOMNode,
    ) -> bool:
        """Suppress `@click` actions when the user dragged to select text rather than clicking in place."""
        if event_name == "click" and self.last_mouseup_was_drag:
            self.last_mouseup_was_drag = False
            return False
        return await super()._broker_event(event_name, event, default_namespace)

    @on(events.TextSelected)
    def copy_selected_text(self) -> None:
        """Copy mouse-selected text to the clipboard via OSC 52 (forwarded by Herdr to OS clipboard)."""
        if selected := self.screen.get_selected_text():
            self.copy_to_clipboard(selected)

    def begin_split_drag(self) -> None:
        """Suspend Kitty PNG placements while dragging `ProgressDivider` so resizing stays lag-free."""
        if self.resizing_split:
            return
        self.resizing_split = True
        if hasattr(self, "charts_view"):
            self.charts_view.hide_overlay()
            if self.charts_view.display:
                self.charts_view.refresh()

    def end_split_drag(self) -> None:
        """Restore post-layout Kitty PNG placement once `ProgressDivider` drag finishes."""
        was_resizing = self.resizing_split
        self.resizing_split = False
        with suppress(NoMatches, WrongType):
            divider = self.query_one(ProgressDivider)
            if divider.dragging:
                divider.dragging = False
                divider.remove_class("-dragging")
                divider.release_mouse()
                divider.refresh()
        if was_resizing:
            self.call_after_refresh(self.sync_charts_after_split)

    def sync_charts_after_split(self) -> None:
        """Re-render and publish clamped Kitty PNG coordinates after Textual commits split geometry."""
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.charts_view.refresh()

    def apply_split(self) -> None:
        """Partition vertical height between `#graphs` and `#details`, skipping redundant updates."""
        panels = self.query_one("#progress-panels")
        show_details = self.details_visible
        available = max(0, panels.content_size.height - 1)
        if not available:
            return
        if show_details:
            minimum = min(4, available // 2)
            active_ratio = (
                self.charts_split_ratio
                if getattr(self, "active_graph_mode", "exploration") == "charts"
                else self.split_ratio
            )
            upper = max(minimum, min(available - minimum, round(available * active_ratio)))
        else:
            upper = available
        split_key = (available, show_details, upper)
        self.query_one("#panel-divider").display = True
        details = self.query_one("#details")
        details.display = show_details
        if split_key == self.applied_split_key:
            return
        self.applied_split_key = split_key
        graphs = self.query_one("#graphs")
        graphs.styles.height = upper
        if show_details:
            details.styles.height = available - upper
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.call_after_refresh(self.sync_charts_after_split)

    def resize_panels(self, screen_y: int) -> None:
        """Recompute `self.split_ratio` from a mouse-drag `screen_y` coordinate on `ProgressDivider`."""
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        available = max(1, panels.content_size.height - 1)
        minimum = min(6, available // 2)
        upper = max(minimum, min(available - minimum, screen_y - panels.content_region.y))
        if self.applied_split_key == (available, self.details_visible, upper):
            return
        if getattr(self, "active_graph_mode", "exploration") == "charts":
            self.charts_split_ratio = upper / available
        else:
            self.split_ratio = upper / available
        self.apply_split()

    def _details_toggle_label(self) -> Text:
        """Return the unified `[▾ 收起]` / `[▸ 展开]` fold indicator for `#toggle-details`."""
        icon = "▾" if self.details_visible else "▸"
        word = self.tr("Collapse" if self.details_visible else "Expand")
        return Text(f"[{icon} {word}]")

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        """Collapse or expand the lower `#details` pane via the divider button."""
        self.details_visible = not self.details_visible
        button = self.query_one("#toggle-details", Button)
        button.label = self._details_toggle_label()
        button.refresh(layout=True)
        self.query_one("#panel-divider").refresh(layout=True)
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self.graph.focus()

    def active_pan_canvas(self) -> CanvasPanScrollView | None:
        """Return the currently visible upper `CanvasPanScrollView` (`ExplorationGraph` or `AgentTeamGraph`)."""
        if self.active_graph_mode == "team" and self.team_graph.display:
            return self.team_graph
        if self.graph.display:
            return self.graph
        return None

    def pan_active_graph_horizontal(self, delta_x: int) -> bool:
        """Pan the active upper graph canvas horizontally by `delta_x` cells when overflow exists."""
        canvas = self.active_pan_canvas()
        return canvas.pan_horizontal_by(delta_x) if canvas is not None else False

    def action_pan_graph_horizontal(self, delta_x: int) -> None:
        """Pan the active upper graph horizontally from anywhere in `Work progress` via `h`/`l` or `[`/`]`."""
        self.pan_active_graph_horizontal(delta_x)

    def is_pointer_over_upper_graphs(self, event: events.MouseEvent) -> bool:
        """Return `True` only when the mouse/trackpad event originated inside the upper `#graphs` pane."""
        if len(self.screen_stack) > 1:
            return False
        with suppress(NoMatches, WrongType):
            graphs = self.query_one("#graphs")
            return graphs.display and graphs.region.contains(event.screen_x, event.screen_y)
        return False

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Route horizontal trackpad scroll-left inside `#graphs` to the active upper graph."""
        if self.is_pointer_over_upper_graphs(event) and self.pan_active_graph_horizontal(
            -HORIZONTAL_WHEEL_CELLS
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Route horizontal trackpad scroll-right inside `#graphs` to the active upper graph."""
        if self.is_pointer_over_upper_graphs(event) and self.pan_active_graph_horizontal(
            HORIZONTAL_WHEEL_CELLS
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-up inside `#graphs` to horizontal pan."""
        if (
            self.is_pointer_over_upper_graphs(event)
            and (event.shift or event.ctrl or event.meta)
            and self.pan_active_graph_horizontal(-HORIZONTAL_WHEEL_CELLS)
        ):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-down inside `#graphs` to horizontal pan."""
        if (
            self.is_pointer_over_upper_graphs(event)
            and (event.shift or event.ctrl or event.meta)
            and self.pan_active_graph_horizontal(HORIZONTAL_WHEEL_CELLS)
        ):
            event.prevent_default()
            event.stop()
