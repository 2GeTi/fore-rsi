# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual 8 viewer shell for exploration graphs, agent teams, charts, cost, and knowledge.

Architecture:
    SessionPollCache (worker thread) --> SessionViewSnapshot (immutable)
      --> SessionViewState (`self.view`, single-owner state & derived queries)
      --> WorkProgressApp (`app.py`, Textual 8 lifecycle, timers, layout, actions)
            +-- upper `#graphs`: ExplorationGraph | AgentTeamGraph | ProgressChartsView
            +-- lower `#details`: ProgressDetails (single owner of tab/disclosure/file state)
            +-- left terminal sidebar RPC & modals: sidebar_controls, BudgetHarnessModal, PauseDetailModal
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import time
from collections.abc import Coroutine, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from rich.text import Text
from rich.theme import Theme
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.dom import DOMNode
from textual.reactive import reactive, var
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Static, Tab, Tabs

from forersi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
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
)
from forersi.ui.tui.work_progress.panels.brand_logo import EmptyBrandState
from forersi.ui.tui.work_progress.panels.detail_widgets import (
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
from forersi.ui.tui.work_progress.session.node_projection import ProvisionalNode
from forersi.ui.tui.work_progress.session.pause_recovery import (
    PauseAlertTarget,
    PauseDetailModal,
    build_pause_detail_copy_text,
    build_pause_detail_modal,
    copy_to_clipboard_nonblocking,
    extend_paused_session_budget,
    resolve_pause_detail_target,
    toggle_pause_alert_autoresume,
)
from forersi.ui.tui.work_progress.session.snapshot import (
    SessionPollCache,
    SessionViewSnapshot,
)
from forersi.ui.tui.work_progress.session.subworkflows import file_stat_signature
from forersi.ui.tui.work_progress.session.view_state import SessionViewState
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.handoffs.quota_recovery import spawn_detached_session_resume
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

from .i18n import COLOR_BLUE, COLOR_SKY, translate
from .runner import enclosing_viewer_pane_alive
from .runtime import progress_runtime_stamp_path, resolve_active_progress_runtime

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

_NODE_TAB_ALIASES: dict[str, str] = {
    "proposal": "proposal-tab",
    "proposal-tab": "proposal-tab",
    "experiment": "experiment",
    "experiments-tab": "experiment",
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


@dataclass(slots=True)
class _PointerDragState:
    """Mouse drag-selection latches preventing drag-select from firing `@click` or wiping selection."""

    down_offset: tuple[int, int] | None = None
    button_down: bool = False
    down_at: float = 0.0
    dragged: bool = False
    last_mouseup_was_drag: bool = False
    deferred_refresh: bool = False


class WorkProgressApp(App[str | None], inherit_bindings=False):
    """Render the upper exploration/team/chart canvas and lower session/node detail tabs.

    Launched inside the `Work progress` terminal pane by `work_progress.runner.run_embedded_page()`.
    Delegates background disk/SQLite reads to `SessionPollCache`, owns single-source viewed-session
    state via `self.view` (`SessionViewState`), coordinates `#masthead` and `#pause-bar`, syncs the
    shared UI language preference (`~/.config/forersi/ui-language`), and forwards mouse text
    selections to OSC 52.
    """

    ENABLE_COMMAND_PALETTE = False
    CSS_PATH = "work_progress.tcss"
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

    details_visible: reactive[bool] = reactive(True, init=False)
    viewer_active: var[bool] = var(True, init=False)

    def get_css_variables(self) -> dict[str, str]:
        """Extend active theme variables with ForeRSI defaults so built-in Textual themes resolve cleanly."""
        return with_forersi_css_variables(super().get_css_variables())

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only poll cache, single-owner `SessionViewState`, pane registry, and UI chrome."""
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
        self._disable_tooltips = True
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)

        self.view = SessionViewState(resolved_session_dir)
        self._poll_cache = SessionPollCache(resolved_session_dir)
        self._inner_panes = InnerSessionPaneRegistry()

        self._entry_archive_path = resolve_active_progress_runtime()
        self._entry_stamp_path = progress_runtime_stamp_path(self._entry_archive_path)
        self._entry_archive_sig = file_stat_signature(self._entry_stamp_path)
        self._ui_package_mtime_ns = self._poll_cache.cached_ui_package_mtime_ns

        self._refresh_lock = asyncio.Lock()
        self._refresh_pending = False
        self._refresh_timer: Timer | None = None
        self._controls_timer: Timer | None = None
        self._deferred_refresh_timer: Timer | None = None
        self._background_tasks: set[asyncio.Task[object]] = set()
        self._initial_ppid = os.getppid()
        self._hidden_poll_skip = 0
        self._pending_hidden_redraw = False
        self._presence_poll_tick = 0

        self.selected: GraphNode | None = None
        self.active_graph_mode: Literal["exploration", "team", "charts"] = "exploration"
        self.initial_redraw_done = False
        self.ssh_pty_viewer_active = client_ssh_active(resolved_session_dir)
        self._user_selected_graph_tab = False
        self._graph_tabs_ready = False
        self._status_overflow_active = False
        self._published_controls: SidebarControlTuple | None = None
        self._last_dag_render_sig: object = None
        self._last_team_render_sig: object = None
        self._last_tab_labels_sig: MastheadTabLabelsSig | None = None

        self._language_path = ui_language_path()
        self._language_mtime_ns: int | None = None
        self.language: UiLanguage = self._poll_language_file()

        self._split_ratio = 0.42
        self._charts_split_ratio = 0.68
        self._applied_split_key: tuple[int, bool, int] | None = None
        self.resizing_split = False
        self._drag = _PointerDragState()

    def _set_pointer_shape(self, shape: str) -> None:
        """Skip OSC 22 pointer-shape PTY writes not forwarded to host terminals."""
        _ = shape

    @property
    def watchdog_reports_directory(self) -> Path:
        """Return the active session's Watchdog or standalone Checker reports directory."""
        return self._poll_cache.watchdog_reports.directory

    def tr(self, text: str) -> str:
        """Translate UI label `text` into `self.language`."""
        return translate(text, self.language)

    # -------------------------------------------------------------------------
    # App composition, lifecycle, reactive watchers, and snapshot polling
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the top tab/status masthead, upper graph/chart pane, divider, and lower tabs."""
        with Horizontal(id="masthead"):
            self._charts_tab = Tab(self.tr("Progress charts"), id="charts-graph-tab")
            graph_tabs = Tabs(
                Tab(self.tr("Exploration graph"), id="exploration-graph-tab"),
                Tab(self.tr("Agent team"), id="team-graph-tab"),
                self._charts_tab,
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
        """Load the initial session snapshot, focus the graph, and start state/control timers.

        Lifecycle flow:
            query child widgets --> clear stale Kitty overlay --> sync terminal presence
                                --> initial `refresh_items()` + `redraw()` + focus `ExplorationGraph`
                                --> retain strong refs to 1.0s refresh & 0.4s control Timers
        """
        self.graph = self.query_one(ExplorationGraph)
        self.team_graph = self.query_one(AgentTeamGraph)
        self.charts_view = self.query_one(ProgressChartsView)
        self.details = self.query_one(ProgressDetails)
        if inside_forersi_pane():
            hide_charts_overlay(self.view.root_session_directory, force=True)
        await self._sync_terminal_client_presence()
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
        self.call_after_refresh(self._mark_graph_tabs_ready)
        self.call_after_refresh(self.apply_split)
        self.call_after_refresh(self.graph.center_initial_viewport)

    async def on_unmount(self) -> None:
        """Stop timers and tracked tasks, close focus listeners, clear Kitty overlays, and close SQLite.

        Teardown flow:
            stop timers --> cancel & await `_background_tasks` --> close `_inner_panes`
                        --> hide Kitty charts overlay --> acquire `_refresh_lock` --> close `_poll_cache`
        """
        self._refresh_pending = False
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
        await self._inner_panes.close()
        force_hide = inside_forersi_pane()
        if hasattr(self, "charts_view"):
            self.charts_view.hide_overlay(force=force_hide)
        else:
            hide_charts_overlay(self.view.root_session_directory, force=force_hide)
        async with self._refresh_lock:
            await asyncio.to_thread(self._poll_cache.close)

    def watch_viewer_active(self, active: bool) -> None:
        """Sync canvas animations and flush deferred redraws/toasts when viewer visibility flips."""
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

    def watch_details_visible(self, visible: bool) -> None:
        """Keep divider fold button, divider handle, and vertical split heights aligned with `details_visible`."""
        with suppress(NoMatches, WrongType):
            button = self.query_one("#toggle-details", Button)
            button.label = self._details_toggle_label()
            button.refresh(layout=True)
            self.query_one("#panel-divider").refresh(layout=True)
            self.query_one(ProgressDivider).disabled = not visible
            self.apply_split()

    def spawn_background_task(self, coro: Coroutine[Any, Any, object]) -> asyncio.Task[object]:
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

    def _mark_graph_tabs_ready(self) -> None:
        """Enable user click tracking on `#graph-tabs` once Textual's initial mount settles."""
        self._graph_tabs_ready = True

    def _enclosing_terminal_lost(self) -> bool:
        """Return `True` when this embedded pane lost its owning `forersi-terminal` server."""
        return not enclosing_viewer_pane_alive(
            active_terminal_session_name(self.view.root_session_directory.name),
            self._initial_ppid,
            in_managed_pane=inside_forersi_pane(),
        )

    def _check_stamp_reload(self) -> bool:
        """Perform an O(1) runtime stamp stat check when running from a staged macOS directory."""
        if self._entry_stamp_path is None:
            return False
        archive_sig = file_stat_signature(self._entry_stamp_path)
        if archive_sig is not None and archive_sig != self._entry_archive_sig:
            self.exit("reload")
            return True
        return False

    def _check_snapshot_reload(self, snapshot: SessionViewSnapshot) -> bool:
        """Exit with `'reload'` when off-thread poll detects an upgraded runtime stamp or UI package."""
        if (
            snapshot.archive_stamp_sig is not None
            and snapshot.archive_stamp_sig != self._entry_archive_sig
        ):
            self.exit("reload")
            return True
        if self._ui_package_mtime_ns and snapshot.ui_package_mtime_ns > self._ui_package_mtime_ns:
            self.exit("reload")
            return True
        return False

    async def refresh_items(self) -> None:
        """Serialize and coalesce incremental session polls across the 1-second timer and manual wakes.

        Polling flow:
            guard enclosing terminal + runtime stamp + hidden throttle (1/5) + pointer drag deferral
              --> acquire `_refresh_lock` (coalesce concurrent triggers via `_refresh_pending`)
              --> `_poll_session_state()` off-thread via `asyncio.shield`
        """
        if self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self._check_stamp_reload():
            return
        if self.initial_redraw_done and not self.viewer_active:
            self._hidden_poll_skip += 1
            if self._hidden_poll_skip < 5:
                return
            self._hidden_poll_skip = 0
        else:
            self._hidden_poll_skip = 0
        if self.initial_redraw_done and (
            self._drag.button_down or bool(getattr(self.screen, "_selecting", False))
        ):
            if (
                self._drag.down_at > 0.0
                and (time.monotonic() - self._drag.down_at) <= MAX_SELECTION_REFRESH_DEFER_SECONDS
            ):
                self._drag.deferred_refresh = True
                return
            self._release_stale_pointer_drag()
        if self._refresh_lock.locked():
            self._refresh_pending = True
            return
        async with self._refresh_lock:
            while True:
                self._refresh_pending = False
                await self._poll_session_state()
                if not self._refresh_pending:
                    break

    async def _poll_session_state(self) -> None:
        """Poll off-thread `SessionViewSnapshot`, commit to `self.view`, and apply incremental UI updates."""
        if self._check_stamp_reload():
            return
        self._sync_language()

        # Invariant: keep `_refresh_lock` held until the worker thread finishes touching SQLite,
        # even if Textual cancels an interval timer task during shutdown (`on_unmount`).
        snapshot_task = asyncio.create_task(
            asyncio.to_thread(
                self._poll_cache.poll,
                is_root_view=self.view.is_root_view,
                language=self.language,
                entry_archive_path=self._entry_archive_path,
            )
        )
        try:
            snapshot = await asyncio.shield(snapshot_task)
        except asyncio.CancelledError:
            await asyncio.gather(snapshot_task, return_exceptions=True)
            raise
        if (
            self._poll_cache.closed
            or not self.query("#session-status")
            or self._check_snapshot_reload(snapshot)
        ):
            return

        charts_tab_shown = self._charts_tab.display and not self._charts_tab.has_class("-hidden")
        delta = self.view.apply_snapshot(
            snapshot,
            in_managed_pane=inside_forersi_pane(),
            charts_tab_shown=charts_tab_shown,
            charts_tab_available=self.charts_view.charts_tab_available(),
            active_graph_mode=self.active_graph_mode,
            inline_charts_available=self.charts_view.inline_charts_available(),
            charts_displayed=self.charts_view.display,
        )
        self._flush_ssh_sync_warning_toast()

        if delta.pause_toast is not None:
            self.notify(delta.pause_toast, severity="warning", timeout=8.0)
        if delta.should_auto_resume_root:
            self.call_later(
                lambda: self.spawn_background_task(
                    self.action_resume_session(preserve_pause_at_cost=True)
                )
            )
        for child_name, child_parent_dir in delta.due_child_resumes:
            self.spawn_background_task(
                asyncio.to_thread(
                    spawn_detached_session_resume,
                    child_name,
                    child_parent_dir,
                    preserve_pause_at_cost=True,
                )
            )

        if delta.changed or (self.selected is None and delta.has_graph_data):
            if self.viewer_active or not self.initial_redraw_done:
                self._pending_hidden_redraw = False
                self.redraw()
            else:
                self._pending_hidden_redraw = True
            if (
                delta.pool_changed
                and self.viewer_active
                and self.active_graph_mode != "charts"
                and hasattr(self.charts_view, "prewarm_selected_chart")
            ):
                self.charts_view.prewarm_selected_chart()
        elif self.viewer_active:
            if delta.clock_changed:
                self._update_cost_badge()
            if delta.live_second_ticked and self.active_graph_mode == "exploration":
                self.graph.tick_live_durations(now_epoch=delta.now_epoch)
            if self.details_visible and self._needs_live_detail_tick(
                clock_changed=delta.clock_changed,
                live_second_ticked=delta.live_second_ticked,
                now_epoch=delta.now_epoch,
            ):
                self.details.show_selection()

        await self._sync_sidebar_resume_metadata()
        self._presence_poll_tick += 1
        if self._presence_poll_tick >= 3 or not self.viewer_active:
            self._presence_poll_tick = 0
            await self._sync_terminal_client_presence()
        if (
            self.view.snapshot.root_inner_sessions
            or self._inner_panes.has_mounted_panes
            or not self._inner_panes.reconciled_server_panes
        ):
            await self._sync_inner_session_sidebar_panes()
        if self.details_visible and self.viewer_active:
            await self.details.refresh_file()

    def _needs_live_detail_tick(
        self,
        *,
        clock_changed: bool,
        live_second_ticked: bool,
        now_epoch: float,
    ) -> bool:
        """Return `True` when the active lower detail tab displays a live ticking clock."""
        tab = self.details.tab
        if tab == "cost-tab":
            return clock_changed or live_second_ticked
        if not live_second_ticked:
            return False
        if tab == "overview-tab":
            return True
        if tab not in ("proposal-tab", "experiment"):
            return False
        if isinstance(self.selected, ProvisionalNode):
            return True
        sel_item = self.view.selected_exploration_item(self.selected)
        return (
            sel_item is not None
            and self.view.resolve_item_phase_timings(sel_item, now_epoch=now_epoch).active_phase
            is not None
        )

    # -------------------------------------------------------------------------
    # Session drill-down, upper canvas rendering, and navigation actions
    # -------------------------------------------------------------------------

    async def _switch_viewed_session(
        self,
        target_dir: Path,
        *,
        next_stack: list[tuple[Path, str | None]],
        return_node_id: str | None = None,
        focus_graph: bool = False,
    ) -> None:
        """Rebind poll cache and `self.view` to `target_dir`, publish sidebar state, and redraw."""
        resolved = target_dir.resolve()
        async with self._refresh_lock:
            self._poll_cache.rebind(resolved)
            self.view.reset_for_session(resolved, next_stack=next_stack)
            self.selected = None
            self.active_graph_mode = "exploration"
            self._user_selected_graph_tab = False
            self._status_overflow_active = False
            self._published_controls = None
            self._last_dag_render_sig = None
            self._last_team_render_sig = None
            self._last_tab_labels_sig = None
            if hasattr(self, "graph"):
                self.graph.initial_viewport_centered = False
            if hasattr(self, "charts_view"):
                self.charts_view.reset_for_session()
            self.details.reset_for_session()
            await self._sync_sidebar_resume_metadata()
            await self._poll_session_state()
        target_item = self.view.items_by_id.get(return_node_id) if return_node_id else None
        self.redraw(selection=target_item)
        if focus_graph and self.graph.display:
            self.graph.focus()

    async def action_open_inner_session(
        self,
        session_name: str,
        from_node_id: str = "",
    ) -> None:
        """Drill down into subordinate task session `session_name` inside the same viewer pane."""
        snap = self.view.snapshot
        resolved = resolve_inner_target_directory(
            self.view.session_directory,
            snap.root_inner_sessions,
            snap.node_inner_sessions,
            session_name,
        )
        if resolved is None or resolved[0].resolve() == self.view.session_directory:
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
            next_stack=[*self.view.view_stack, (self.view.session_directory, return_node)],
            focus_graph=True,
        )

    async def action_return_parent_session(self) -> None:
        """Pop back up to the enclosing outer RSI workflow session and re-select the parent node."""
        if not self.view.view_stack:
            return
        parent_dir, return_node_id = self.view.view_stack[-1]
        await self._switch_viewed_session(
            parent_dir,
            next_stack=self.view.view_stack[:-1],
            return_node_id=return_node_id,
            focus_graph=True,
        )

    def redraw(self, selection: GraphNode | None = None, *, node_clicked: bool = False) -> None:
        """Re-render masthead, active upper graph/chart view, split layout, and lower detail tabs."""
        self.initial_redraw_done = True
        resolved = self.view.resolve_selection(self.selected, selection)
        if not nodes_equal(resolved, self.selected):
            self.details.reset_node_state()
        self.selected = resolved

        with self.batch_update():
            self.render_active_upper_graph(
                selection=resolved,
                allow_auto_fallback=not self._user_selected_graph_tab,
            )
            self._show_session_status()
            self.details.sync_tabs_for_selection(node_clicked=node_clicked)
            self.apply_split()
            self.details.show_selection()

        if (
            not self.graph.initial_viewport_centered
            and self.graph.display
            and self.graph.node_regions
        ):
            self.call_after_refresh(self.graph.center_initial_viewport)

    def render_active_upper_graph(
        self,
        *,
        selection: GraphNode | None,
        allow_auto_fallback: bool,
    ) -> None:
        """Sync `#graph-tabs`, render the active upper widget, and toggle `#empty` visibility."""
        snap = self.view.snapshot
        provisional = () if snap.sidecar_projection is not None else self.view.provisional_nodes
        has_graph_nodes = self.view.has_graph_nodes
        has_team_nodes = self.view.has_team_nodes
        charts_tab_supported = self.charts_view.charts_tab_available()
        has_chart_nodes = charts_tab_supported and self.charts_view.inline_charts_available()

        if self.active_graph_mode == "charts" and not charts_tab_supported:
            self._user_selected_graph_tab = False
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
            self._charts_tab.display = charts_tab_supported
            if charts_tab_supported:
                if self._charts_tab.has_class("-hidden"):
                    graph_tabs.show("charts-graph-tab")
            elif not self._charts_tab.has_class("-hidden"):
                graph_tabs.hide("charts-graph-tab")

        if self.active_graph_mode == "team":
            team_sig = (
                snap.team_snapshot,
                self.view.show_live_progress,
                self.view.is_completed_session,
                snap.standby_live,
                self.language,
            )
            if team_sig != self._last_team_render_sig:
                self._last_team_render_sig = team_sig
                self.team_graph.show_team(
                    snap.team_snapshot,
                    live=self.view.show_live_progress,
                    completed=self.view.is_completed_session,
                    standby_live=snap.standby_live,
                )
        elif self.active_graph_mode == "charts":
            self.charts_view.refresh()
        else:
            prov_width_cap = self.graph.provisional_viewport_width_cap() if provisional else None
            dag_sig = (
                self.view.pool_version,
                self.language,
                self.graph.zoom_percent,
                prov_width_cap,
                self.view.show_live_progress,
                self.view.is_completed_session,
                snap.task_stop.is_budget_limit if snap.task_stop is not None else None,
                snap.session_progress.blocked_experiments,
                snap.report_paths,
                snap.node_inner_sessions,
                self.view.active_nodes_timing_signature(include_minutes=False),
                snap.sidecar_projection.graph_signature()
                if snap.sidecar_projection is not None
                else None,
            )
            if dag_sig != self._last_dag_render_sig:
                self._last_dag_render_sig = dag_sig
                self.graph.show_items(
                    list(snap.items),
                    selection,
                    snap.report_paths,
                    provisional_nodes=provisional,
                    sidecar_projection=snap.sidecar_projection,
                )
            else:
                if not nodes_equal(selection, self.graph.selected):
                    self.graph.update_selection(selection)
                if self.view.show_live_progress:
                    self.graph.tick_live_durations()

        self._sync_upper_graph_visibility(
            has_graph_nodes=has_graph_nodes,
            has_team_nodes=has_team_nodes,
            has_chart_nodes=has_chart_nodes,
        )

    def _sync_upper_graph_visibility(
        self,
        *,
        has_graph_nodes: bool,
        has_team_nodes: bool,
        has_chart_nodes: bool = False,
    ) -> None:
        """Toggle visibility, Kitty overlay state, and animations across the upper canvas widgets."""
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
                empty.set_message(self.view.empty_message(self.language))
        self.graph.sync_animation_timer()
        self.team_graph.sync_animation_timer()
        self._sync_graph_zoom_controls()

    def _sync_graph_zoom_controls(self) -> None:
        """Show the current scale and disable zoom controls at the limits of the zoom range."""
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

    def action_zoom_graph(self, step: int) -> None:
        """Rescale the exploration graph and keep the selected node centered in view."""
        if not self.graph.display:
            return
        self.graph.focus()
        if self.graph.change_zoom(step):
            self._last_dag_render_sig = None
            self.redraw()
            self.graph.call_after_refresh(self.graph.reveal_selection)

    @on(Tabs.TabActivated, "#graph-tabs")
    def _on_graph_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch upper canvas across `Exploration graph`, `Agent team`, and `Progress charts`."""
        event.stop()
        if not self._graph_tabs_ready or event.tab.id is None:
            return
        self._user_selected_graph_tab = True
        if event.tab.id == "team-graph-tab":
            self.active_graph_mode = "team"
        elif event.tab.id == "charts-graph-tab":
            self.active_graph_mode = "charts"
        else:
            self.active_graph_mode = "exploration"
        with self.batch_update():
            self._show_session_status()
            self.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)
            self.apply_split()

    def action_switch_upper_view(self, mode: str) -> None:
        """Switch the upper canvas across `Exploration graph`, `Agent team`, and `Progress charts`."""
        target_id = GRAPH_MODE_TO_TAB_ID.get(mode)
        charts_hidden = not self._charts_tab.display or self._charts_tab.has_class("-hidden")
        if not target_id or (mode == "charts" and charts_hidden):
            return
        self.query_one("#graph-tabs", Tabs).active = target_id

    async def focus_active_item_terminal(self, item: ExplorationItem) -> bool:
        """Focus the live terminal pane working on an active `ExplorationItem`, if present."""
        snap = self.view.snapshot
        return await focus_exploration_item_pane(
            self.view.root_session_directory,
            is_root_view=self.view.is_root_view,
            viewed_session_directory=self.view.session_directory,
            item=item,
            status=self.view.node_visual(item).status,
            show_live_progress=self.view.show_live_progress,
            team_snapshot=snap.team_snapshot,
            root_inner_sessions=snap.root_inner_sessions,
        )

    async def action_activate_team_member(
        self,
        workgroup: str,
        agent: str,
        fallback_item_id: str = "",
        subworkflow_name: str = "",
        prior_agents: Sequence[str] = (),
    ) -> None:
        """Focus `(workgroup, agent)`'s live or dormant terminal pane across all `Work progress` views."""
        snap = self.view.snapshot
        resolved_priors = tuple(prior_agents)
        resolved_subwf = subworkflow_name
        if not resolved_priors or not resolved_subwf:
            matched_member = next(
                (
                    m
                    for m in snap.team_snapshot.members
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
            self.view.root_session_directory,
            is_root_view=self.view.is_root_view,
            viewed_session_directory=self.view.session_directory,
            workgroup=workgroup,
            agent=agent,
            root_inner_sessions=snap.root_inner_sessions,
            explicit_inner_session=resolved_subwf,
            fallback_agents=resolved_priors,
        )
        if not focused and resolved_subwf:
            await self.action_open_inner_session(resolved_subwf)
        elif not focused and fallback_item_id:
            target_tab = "experiment" if agent == AUTO_EVAL_AGENT_NAME else "proposal-tab"
            await self.action_jump_to_node(fallback_item_id, target_tab)

    async def activate_team_context_action(self, action_token: str) -> None:
        """Handle clicks on upstream/downstream `TeamContextCard`s in sidecar `AgentTeamGraph`s."""
        if action_token == "open_parent" and self.view.view_stack:
            await self.action_return_parent_session()
            return
        if action_token in ("open_parent", "open_target"):
            proj = self.view.snapshot.sidecar_projection
            if (
                proj is not None
                and proj.target_session_directory is not None
                and proj.target_session_directory != self.view.session_directory
            ):
                await self._switch_viewed_session(
                    proj.target_session_directory,
                    next_stack=[*self.view.view_stack, (self.view.session_directory, None)],
                    focus_graph=True,
                )
            return
        if action_token.startswith("detail_tab:"):
            tab_id = action_token.removeprefix("detail_tab:").strip()
            if tab_id:
                await self.action_open_detail_tab(tab_id)

    async def select_node(self, selection: GraphNode) -> None:
        """Select a graph node in O(1) without recomputing DAG layout or recomposing tabs."""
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
            self.details.reveal_knowledge_entry(kb_entry)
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

    async def _reveal_exploration_target(
        self,
        target: GraphNode,
        *,
        node_tab: str | None = None,
    ) -> None:
        """Switch to `Exploration graph` if needed, select `target`, and scroll it into view."""
        switched_mode = False
        if self.active_graph_mode != "exploration":
            self._user_selected_graph_tab = True
            self.active_graph_mode = "exploration"
            self.redraw(target, node_clicked=True)
            switched_mode = True
        if node_tab is not None:
            self.details.node_tab = _NODE_TAB_ALIASES.get(node_tab, node_tab)
        await self.select_node(target)
        if self.active_graph_mode == "exploration":
            self.graph.reveal_selection()
            if switched_mode:
                self.graph.call_after_refresh(self.graph.reveal_selection)

    async def action_jump_to_node(
        self,
        exploration_id: str,
        target_tab: str = "proposal-tab",
    ) -> None:
        """Select `exploration_id` in the DAG and open `target_tab` when clicked from `Overview`."""
        target: GraphNode | None = self.view.items_by_id.get(exploration_id)
        proj = self.view.snapshot.sidecar_projection
        if target is None and proj is not None:
            target = next(
                (node for node in proj.checker_nodes if node.exploration_id == exploration_id),
                None,
            )
        if target is not None:
            await self._reveal_exploration_target(target, node_tab=target_tab)

    async def action_jump_to_provisional(self, workgroup: str, agent: str) -> None:
        """Select `(workgroup, agent)`'s provisional card on `ExplorationGraph` and open `Proposal`."""
        target = next(
            (
                p
                for p in self.view.provisional_nodes
                if p.workgroup == workgroup and (p.agent == agent or agent in p.prior_agents)
            ),
            None,
        )
        if target is None:
            await self.action_activate_team_member(workgroup, agent)
            return
        await self._reveal_exploration_target(target)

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

    # -------------------------------------------------------------------------
    # Cross-pane chart actions (shared across `ProgressChartsView`, `Overview`, and shortcuts)
    # -------------------------------------------------------------------------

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

    async def action_open_metric_chart_png(
        self,
        condition: str,
        metric: str,
        unit: str,
        direction: str,
        kind: str = "",
    ) -> None:
        """Open a metric's PNG chart (`self.charts_view.chart_kind` by default) in the OS viewer."""
        await self.charts_view.open_chart_png(
            kind or self.charts_view.chart_kind,
            key=(condition, metric, unit, direction),
        )

    # -------------------------------------------------------------------------
    # Sidebar control bridge, modals, pause recovery, and masthead updates
    # -------------------------------------------------------------------------

    async def poll_ui_controls(self) -> None:
        """Coalesce language sync, host theme sync, SSH client mode, and sidebar request-file checks."""
        if self._enclosing_terminal_lost():
            self.exit(None)
            return
        if self._check_stamp_reload():
            return
        if self.viewer_active:
            self._sync_language()
            await self._sync_client_theme()
            ssh_now = client_ssh_active(self.view.root_session_directory)
            if ssh_now != self.ssh_pty_viewer_active:
                self.ssh_pty_viewer_active = ssh_now
                if hasattr(self, "graph"):
                    self.graph.sync_animation_timer()
                if hasattr(self, "team_graph"):
                    self.team_graph.sync_animation_timer()
                if self.charts_view.display:
                    self.charts_view.refresh()
        await self._watch_sidebar_view_request()
        await self._watch_sidebar_resume_request()
        await self._watch_sidebar_stop_request()

    async def _sync_terminal_client_presence(self) -> None:
        """Pause 14.3 FPS timers when Herdr reports zero attached viewers on this pane."""
        active = await query_terminal_viewer_active(self.view.root_session_directory)
        if active is not None:
            self.viewer_active = active

    async def _watch_sidebar_view_request(self) -> None:
        """Handle left-sidebar `.view-request` clicks switching between root RSI, inner sessions, and modals."""
        request_path = (
            self.view.root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".view-request"
        )
        payload = consume_sidebar_request_file(request_path)
        if not payload:
            return
        if payload == "reload":
            self.exit("reload")
            return
        if payload == "open_budget":
            self._flush_pending_hidden_redraw()
            if isinstance(self.screen, BudgetHarnessModal):
                self.screen.dismiss(None)
            else:
                resolution = self.view.snapshot.pause_alerts
                target = resolution.active_bar_target or resolution.global_alert_target
                await self.action_open_budget_settings(
                    target.session_directory if target is not None else None
                )
            return
        if payload == "resume_alert":
            await self._execute_pause_recovery(self.view.snapshot.pause_alerts.global_alert_target)
            return
        if payload == "open_alert_detail":
            self._flush_pending_hidden_redraw()
            if isinstance(self.screen, PauseDetailModal):
                return
            if isinstance(self.screen, ModalScreen):
                self.screen.dismiss(None)
            resolution = self.view.snapshot.pause_alerts
            await self.action_open_pause_details(
                resolution.global_alert_target or resolution.active_bar_target
            )
            return
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
        if payload == "root":
            if self.view.view_stack:
                await self._switch_viewed_session(
                    self.view.root_session_directory,
                    next_stack=[],
                    return_node_id=self.view.view_stack[0][1],
                )
            return
        if payload.startswith("inner:"):
            inner_name = payload.removeprefix("inner:").strip()
            snap = self.view.snapshot
            resolved = resolve_inner_target_directory(
                self.view.root_session_directory,
                snap.root_inner_sessions,
                snap.node_inner_sessions if self.view.is_root_view else {},
                inner_name,
            )
            if resolved is None or resolved[0].resolve() == self.view.session_directory:
                return
            target_dir, primary_node_id = resolved
            root_return_node = (
                self.view.view_stack[0][1]
                if self.view.view_stack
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
                next_stack=[(self.view.root_session_directory, root_return_node)],
            )

    def _flush_pending_hidden_redraw(self) -> None:
        """Apply any deferred off-screen redraw immediately before opening a modal."""
        if self._pending_hidden_redraw:
            self._pending_hidden_redraw = False
            self.redraw()

    async def action_open_budget_settings(self, target_dir: Path | None = None) -> None:
        """Open the zero-LLM modal for editing subscriptions, sign-in, per-backend caps, and role models."""
        if isinstance(self.screen, BudgetHarnessModal):
            return
        snap = self.view.snapshot
        modal = await build_budget_settings_modal(
            active_target=target_dir or self.view.session_directory,
            viewed_session_directory=self.view.session_directory,
            root_session_directory=self.view.root_session_directory,
            root_inner_sessions=snap.root_inner_sessions,
            language=self.language,
            viewed_usage_summary=snap.usage_summary,
            viewed_workflow_state=snap.workflow_state,
            viewed_pause_diag=self.view.current_pause_diagnostic(),
            viewed_live_progress=self.view.show_live_progress,
            team_snapshot=snap.team_snapshot,
            root_auto_resume=snap.root_auto_resume,
        )
        self.push_screen(modal, self._on_budget_modal_closed)

    async def _on_budget_modal_closed(self, outcome: BudgetModalOutcome | None) -> None:
        """Refresh budgets or live account bindings immediately after closing `BudgetHarnessModal`."""
        if outcome is None:
            self._show_session_status()
            return
        if outcome.switch_session_dir is not None:
            if outcome.accounts_mutated:
                self._poll_cache.team_state_sig = None
                await self.refresh_items()
            switch_dir = outcome.switch_session_dir
            self.call_later(
                lambda: self.spawn_background_task(self.action_open_budget_settings(switch_dir))
            )
            return
        if not outcome.saved:
            if outcome.accounts_mutated:
                self._poll_cache.team_state_sig = None
                await self.refresh_items()
            else:
                self._show_session_status()
            if outcome.message:
                self.notify(outcome.message, timeout=7.0)
            return
        self._poll_cache.invalidate_task_metadata()
        self._poll_cache.team_state_sig = None
        await self.refresh_items()
        if outcome.resume_requested:
            if outcome.message:
                self.notify(outcome.message)
            await self._resume_target_session(
                outcome.target_session_dir or self.view.session_directory,
                preserve_pause_at_cost=True,
            )
        elif outcome.message:
            self.notify(outcome.message)

    async def _execute_pause_recovery(self, target: PauseAlertTarget | None) -> None:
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
                viewed_directory=self.view.session_directory,
                viewed_usage=self.view.snapshot.usage_summary,
            )
            if error_message is not None:
                self.notify(error_message, severity="error", timeout=6.0)
                return
        await self._resume_target_session(target_directory)

    def _active_pause_detail_target(self) -> PauseAlertTarget | None:
        """Resolve the best available `PauseAlertTarget` for on-demand diagnostic inspection."""
        return resolve_pause_detail_target(
            self.view.snapshot.pause_alerts,
            viewed_directory=self.view.session_directory,
            viewed_diagnostic=self.view.current_pause_diagnostic(),
            viewed_auto_resume=self.view.snapshot.viewed_auto_resume,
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
            actionable=self.view.is_independently_actionable_session(target.session_directory),
        )

        async def _handle_detail_outcome(action_token: str | None) -> None:
            if not action_token:
                return
            if action_token == "recover":
                await self._execute_pause_recovery(target)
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

    @on(Button.Pressed, "#pause-btn-details")
    async def _handle_pause_bar_details(self) -> None:
        """Open `PauseDetailModal` from `#pause-bar`."""
        await self.action_open_pause_details()

    @on(Button.Pressed, "#pause-btn-primary")
    async def _handle_pause_bar_primary(self) -> None:
        """Execute the 1-click primary recovery action from `#pause-bar`."""
        await self._execute_pause_recovery(self.view.snapshot.pause_alerts.active_bar_target)

    @on(Button.Pressed, "#pause-btn-autoresume")
    async def _handle_pause_bar_autoresume(self) -> None:
        """Toggle `auto_resume_on_quota_reset` off-thread in 1 click directly on `#pause-bar`."""
        target_directory, new_enabled, next_alerts = await toggle_pause_alert_autoresume(
            self.view.snapshot.pause_alerts,
            viewed_directory=self.view.session_directory,
            viewed_auto_resume=self.view.snapshot.viewed_auto_resume,
        )
        self.view.apply_autoresume_toggle(
            target_directory,
            enabled=new_enabled,
            pause_alerts=next_alerts,
        )
        self._show_session_status()
        self._schedule_refresh(0.05)

    @on(Button.Pressed, "#pause-btn-settings")
    async def _handle_pause_bar_settings(self) -> None:
        """Open `BudgetHarnessModal` from `#pause-bar` focused on the alerting session."""
        target = self.view.snapshot.pause_alerts.active_bar_target
        await self.action_open_budget_settings(
            target.session_directory if target is not None else None
        )

    async def _resume_target_session(
        self,
        target_dir: Path,
        *,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Resume `target_dir`, dispatching root interactively and standalone children detached/SSH."""
        resolved_target = target_dir.resolve()
        if resolved_target == self.view.root_session_directory:
            await self.action_resume_session(preserve_pause_at_cost=preserve_pause_at_cost)
            return
        if not self.view.is_independently_actionable_session(resolved_target):
            return
        self.notify(self.tr("Resuming workflow…"))
        self.view.reset_pause_toast_cooldown()
        if await resume_child_session(
            resolved_target,
            preserve_pause_at_cost=preserve_pause_at_cost,
        ):
            self._schedule_refresh(0.8)

    async def action_resume_viewed_session(self) -> None:
        """Resume a stopped standalone session, or confirm in-place Coordinator refresh when live."""
        coord = find_rotatable_coordinator_member(
            self.view.snapshot.team_snapshot,
            show_live_progress=self.view.show_live_progress,
        )
        if not self.view.can_resume_session and coord is not None:
            modal = build_coordinator_refresh_modal(coord, language=self.language)

            def handle_decision(confirmed: bool | None) -> None:
                if not confirmed:
                    return
                write_coordinator_rotate_request(self.view.session_directory, coord.agent)
                self.notify(
                    self.tr("Refreshing {agent} conversation in place…").format(agent=coord.agent)
                )

            self.push_screen(modal, handle_decision)
            return
        if not self.view.is_independently_actionable_session(self.view.session_directory):
            if self.view.can_resume_session:
                await self.action_resume_session()
            return
        await self._resume_target_session(self.view.session_directory)

    async def action_resume_session(self, *, preserve_pause_at_cost: bool = False) -> None:
        """Trigger root workflow resumption requested from the left terminal sidebar or shortcut."""
        if (
            not self.view.can_resume_session
            or self.view.resuming_session
            or self.view.stopping_mode is not None
        ):
            return
        self.view.resuming_session = True
        await self._sync_sidebar_resume_metadata()
        self.notify(self.tr("Resuming workflow…"))
        try:
            delay = await resume_root_session(
                self.view.root_session_directory,
                root_standby_live=self.view.snapshot.root_standby_live,
                preserve_pause_at_cost=preserve_pause_at_cost,
            )
            self._schedule_refresh(delay)
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            self.notify(str(exc), severity="error")
        finally:
            self.view.resuming_session = False
            await self._sync_sidebar_resume_metadata()

    async def _execute_terminate_session(self) -> None:
        """Execute confirmed task termination requested from the left terminal sidebar."""
        self.view.stopping_mode = "finish"
        await self._sync_sidebar_resume_metadata()
        self.notify(self.tr("Terminating task…"))
        try:
            await terminate_root_session(
                self.view.root_session_directory,
                root_workflow_state=self.view.snapshot.root_workflow_state,
                root_standby_live=self.view.snapshot.root_standby_live,
            )
            self._schedule_refresh(0.3)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
            self.view.stopping_mode = None
            await self._sync_sidebar_resume_metadata()
            self.notify(str(exc), severity="error")

    async def _sync_sidebar_resume_metadata(self) -> None:
        """Publish root workflow status, cross-page global alerts, nested catalog, and control tokens."""
        snap = self.view.snapshot
        pause_resolution = snap.pause_alerts
        stopping = self.view.effective_stopping_mode
        workflow_status = format_sidebar_workflow_status(
            workflow_state=self.view.effective_root_workflow_state,
            task_stop=self.view.effective_root_task_stop,
            stopping_mode=stopping,
            pause_diagnostic=self.view.root_pause_diagnostic(),
        )
        self._published_controls = await publish_sidebar_resume_metadata(
            self.view.root_session_directory,
            can_resume=(
                self.view.can_resume_session and not self.view.resuming_session and stopping is None
            ),
            can_pause=self.view.can_pause_session and stopping is None,
            can_finish=(
                self.view.can_finish_session and not self.view.resuming_session and stopping is None
            ),
            workflow_status=workflow_status,
            budget_attention=self.view.sidebar_budget_attention(pause_resolution),
            alert_target=pause_resolution.global_alert_target,
            language=self.language,
            viewed_inner=resolve_viewed_inner_session_name(
                self.view.root_session_directory,
                self.view.session_directory,
                snap.root_inner_sessions,
            ),
            inner_sessions=snap.root_inner_sessions,
            prior_controls=self._published_controls,
        )

    async def _sync_inner_session_sidebar_panes(self) -> None:
        """Mount or refresh zero-PTY dormant member panes and on-focus Coordinator attaches."""
        if inside_forersi_pane():
            terminal_session = active_terminal_session_name(self.view.root_session_directory.name)
            self._inner_panes.ensure_focus_listener(
                terminal_session,
                self._sync_inner_session_sidebar_panes,
            )
        await self._inner_panes.sync(
            root_session_directory=self.view.root_session_directory,
            inner_sessions=self.view.snapshot.root_inner_sessions,
            language=self.language,
            entry_archive_path=self._entry_archive_path,
        )

    async def _watch_sidebar_resume_request(self) -> None:
        """Fulfill sidebar `resume.request` triggers when no standby workflow host is alive."""
        if (
            not self.view.can_resume_session
            or self.view.snapshot.root_standby_live
            or self.view.resuming_session
        ):
            return
        if consume_sidebar_request_file(
            WorkflowRunner.resume_request_path(self.view.root_session_directory)
        ):
            await self.action_resume_session()

    async def _watch_sidebar_stop_request(self) -> None:
        """Fulfill sidebar `finish` triggers on paused sessions when no workflow host is alive."""
        snap = self.view.snapshot
        if (
            snap.root_standby_live
            or snap.root_workflow_state == WorkflowState.RUNNING
            or self.view.stopping_mode is not None
        ):
            return
        mode = consume_sidebar_request_file(
            WorkflowRunner.stop_request_path(self.view.root_session_directory)
        ).lower()
        if mode == "finish" and self.view.can_finish_session:
            await self._execute_terminate_session()

    def _update_pause_action_bar(self) -> bool:
        """Show or hide `#pause-bar` with co-located 1-click recovery buttons on root and inner views."""
        return render_pause_action_bar(
            self.query_one("#pause-bar", Horizontal),
            target=self.view.snapshot.pause_alerts.active_bar_target,
            language=self.language,
        )

    def _show_session_status(self) -> None:
        """Render concise live notices in `#session-status` and paused actions in `#pause-bar`."""
        self._update_pause_action_bar()
        self._sync_tab_labels()
        self._update_cost_badge()
        snap = self.view.snapshot
        overflow_active = render_masthead_session_status(
            self.query_one("#session-status", Static),
            show_live_progress=self.view.show_live_progress,
            team_snapshot=snap.team_snapshot,
            session_progress=snap.session_progress,
            language=self.language,
            overflow_widget=self.query_one("#session-status-bar", Static),
        )
        if overflow_active != self._status_overflow_active:
            self._status_overflow_active = overflow_active
            self._update_cost_badge()

    def _update_cost_badge(self) -> None:
        """Render a clean, minimal clickable `#session-cost` pill in `#masthead`."""
        self._sync_tab_labels()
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
        snap = self.view.snapshot
        render_masthead_cost_badge(
            self.query_one("#session-cost", Static),
            usage_summary=snap.usage_summary,
            task_budgets=snap.task_budgets,
            language=self.language,
            available_columns=avail_cols,
        )

    def _sync_tab_labels(self) -> None:
        """Synchronize tab labels for `self.language`, sidecar views, and narrow masthead widths."""
        charts_shown = bool(
            hasattr(self, "_charts_tab")
            and self._charts_tab.display
            and not self._charts_tab.has_class("-hidden")
        )
        self._last_tab_labels_sig = sync_masthead_tab_labels(
            self,
            language=self.language,
            base_graph_label=self.view.base_graph_tab_label(),
            is_sidecar_view=self.view.snapshot.sidecar_projection is not None,
            is_checker_report=self.view.is_checker_report_view,
            charts_shown=charts_shown,
            prior_sig=self._last_tab_labels_sig,
        )

    # -------------------------------------------------------------------------
    # Language & theme sync, focus/drag guards, split-pane layout, and wheels
    # -------------------------------------------------------------------------

    def _poll_language_file(self) -> UiLanguage:
        """Read `self._language_path` only when its `st_mtime_ns` changed on disk."""
        try:
            mtime_ns: int | None = self._language_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = None
        if mtime_ns == self._language_mtime_ns and hasattr(self, "language"):
            return self.language
        self._language_mtime_ns = mtime_ns
        return read_ui_language(self._language_path)

    def _sync_language(self) -> None:
        """Apply sidebar language switches within 1 second without re-reading unchanged files."""
        language = self._poll_language_file()
        if language == self.language:
            return
        self.language = language
        with suppress(NoMatches, WrongType):
            toggle_btn = self.query_one("#toggle-details", Button)
            toggle_btn.label = self._details_toggle_label()
            toggle_btn.refresh(layout=True)
            self.query_one("#panel-divider").refresh(layout=True)
        self.view.reproject_for_language(language)
        self._sync_tab_labels()
        self._update_pause_action_bar()
        self.redraw()
        if self.initial_redraw_done:
            self._schedule_refresh(0.0)

    async def _sync_client_theme(self) -> None:
        """Switch between `forersi-ansi-dark` and `forersi-ansi-light` when `.client-light` updates."""
        root_dir = self.view.root_session_directory
        trust_live = inside_forersi_pane() or (
            client_light_marker_signature(root_dir) != self._initial_client_light_sig
        )
        _, desired_theme = resolve_tui_theme_config(root_dir, trust_client_light=trust_live)
        if desired_theme != self.theme and desired_theme in self.available_themes:
            self.theme = desired_theme
            set_active_syntax_light_theme(not self.current_theme.dark)
            if hasattr(self, "details"):
                await self.details.refresh_for_theme()
            if hasattr(self, "charts_view"):
                self.charts_view.refresh()
            with suppress(NoMatches, WrongType):
                self.query_one("#empty", EmptyBrandState).refresh()
            self.redraw()

    def _flush_ssh_sync_warning_toast(self) -> None:
        """Present skipped remote-file warnings once per `(path, reason)` set while visible."""
        notice = self.view.consume_ssh_sync_warning_notice(
            self.language,
            viewer_active=self.viewer_active,
        )
        if notice is not None:
            self.notify(notice, severity="warning", timeout=10.0)

    def on_resize(self) -> None:
        """Re-fit compact `#masthead` tabs/cost pill, provisional card width, and `#pause-bar` on resize."""
        with suppress(NoMatches, WrongType):
            self._show_session_status()
            if (
                self.initial_redraw_done
                and self.active_graph_mode == "exploration"
                and self.view.provisional_nodes
            ):
                self.render_active_upper_graph(
                    selection=self.selected,
                    allow_auto_fallback=False,
                )

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Resume smooth animations the instant the user focuses or switches to `Work progress`."""
        self.viewer_active = True

    def on_app_blur(self, _event: events.AppBlur) -> None:
        """Pause background animations and release any active drag latches when focus leaves."""
        self._release_stale_pointer_drag()
        if hasattr(self, "graph"):
            self.graph.cancel_active_pan()
        if hasattr(self, "team_graph"):
            self.team_graph.cancel_active_pan()
        self.viewer_active = False

    def _release_stale_pointer_drag(self) -> None:
        """Clear unclosed mouse-drag latches when `MouseUp` occurred outside the viewer pane."""
        self._drag.button_down = False
        self._drag.dragged = False
        self._drag.down_offset = None
        self._drag.down_at = 0.0
        if getattr(self.screen, "_selecting", False):
            self.screen._selecting = False  # type: ignore[attr-defined]
        self.end_split_drag()
        if self._drag.deferred_refresh:
            self._drag.deferred_refresh = False
            self.call_later(self.refresh_items)

    async def on_event(self, event: events.Event) -> None:
        """Track mouse drag vs stationary click so drag-selecting clickable text never fires `@click`."""
        drag = self._drag
        if isinstance(event, events.MouseDown):
            drag.down_offset = (event.screen_x, event.screen_y)
            drag.button_down = True
            drag.down_at = time.monotonic()
            drag.dragged = False
            drag.last_mouseup_was_drag = False
        elif isinstance(event, events.MouseMove):
            if event.button != 0:
                drag.button_down = True
                drag.down_at = time.monotonic()
                if drag.down_offset is not None and (
                    abs(event.screen_x - drag.down_offset[0]) >= 2
                    or abs(event.screen_y - drag.down_offset[1]) >= 1
                ):
                    drag.dragged = True
            elif drag.button_down or bool(getattr(self.screen, "_selecting", False)):
                self._release_stale_pointer_drag()
        elif isinstance(event, events.AppBlur):
            if drag.button_down or bool(getattr(self.screen, "_selecting", False)):
                self._release_stale_pointer_drag()
        elif isinstance(event, events.MouseUp):
            down_offset = drag.down_offset
            was_drag = drag.dragged
            drag.button_down = False
            drag.down_at = 0.0
            drag.last_mouseup_was_drag = was_drag
            drag.dragged = False
            drag.down_offset = None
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
                if drag.deferred_refresh:
                    drag.deferred_refresh = False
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
        if event_name == "click" and self._drag.last_mouseup_was_drag:
            self._drag.last_mouseup_was_drag = False
            return False
        return await super()._broker_event(event_name, event, default_namespace)

    @on(events.TextSelected)
    def _copy_selected_text(self) -> None:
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
            self.call_after_refresh(self._sync_charts_after_split)

    def _sync_charts_after_split(self) -> None:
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
                self._charts_split_ratio
                if self.active_graph_mode == "charts"
                else self._split_ratio
            )
            upper = max(minimum, min(available - minimum, round(available * active_ratio)))
        else:
            upper = available
        split_key = (available, show_details, upper)
        self.query_one("#panel-divider").display = True
        details = self.query_one("#details")
        details.display = show_details
        if split_key == self._applied_split_key:
            return
        self._applied_split_key = split_key
        self.query_one("#graphs").styles.height = upper
        if show_details:
            details.styles.height = available - upper
        if not self.resizing_split and hasattr(self, "charts_view") and self.charts_view.display:
            self.call_after_refresh(self._sync_charts_after_split)

    def resize_panels(self, screen_y: int) -> None:
        """Recompute split ratio from a mouse-drag `screen_y` coordinate on `ProgressDivider`."""
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        available = max(1, panels.content_size.height - 1)
        minimum = min(6, available // 2)
        upper = max(minimum, min(available - minimum, screen_y - panels.content_region.y))
        if self._applied_split_key == (available, self.details_visible, upper):
            return
        if self.active_graph_mode == "charts":
            self._charts_split_ratio = upper / available
        else:
            self._split_ratio = upper / available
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
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self.graph.focus()

    def _active_pan_canvas(self) -> CanvasPanScrollView | None:
        """Return the currently visible upper `CanvasPanScrollView` (`ExplorationGraph` or `AgentTeamGraph`)."""
        if self.active_graph_mode == "team" and self.team_graph.display:
            return self.team_graph
        if self.graph.display:
            return self.graph
        return None

    def _pan_active_graph_horizontal(self, delta_x: int) -> bool:
        """Pan the active upper graph canvas horizontally by `delta_x` cells when overflow exists."""
        canvas = self._active_pan_canvas()
        return canvas.pan_horizontal_by(delta_x) if canvas is not None else False

    def action_pan_graph_horizontal(self, delta_x: int) -> None:
        """Pan the active upper graph horizontally from anywhere in `Work progress` via `h`/`l` or `[`/`]`."""
        self._pan_active_graph_horizontal(delta_x)

    def _route_upper_graph_wheel(
        self,
        event: events.MouseEvent,
        delta_x: int,
        *,
        require_modifier: bool = False,
    ) -> None:
        """Route horizontal trackpad or modifier+wheel scrolls over `#graphs` to the active canvas."""
        if len(self.screen_stack) > 1:
            return
        if require_modifier and not (event.shift or event.ctrl or event.meta):
            return
        try:
            graphs = self.query_one("#graphs")
        except (NoMatches, WrongType):
            return
        if not (graphs.display and graphs.region.contains(event.screen_x, event.screen_y)):
            return
        if self._pan_active_graph_horizontal(delta_x):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Route horizontal trackpad scroll-left inside `#graphs` to the active upper graph."""
        self._route_upper_graph_wheel(event, -HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Route horizontal trackpad scroll-right inside `#graphs` to the active upper graph."""
        self._route_upper_graph_wheel(event, HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-up inside `#graphs` to horizontal pan."""
        self._route_upper_graph_wheel(event, -HORIZONTAL_WHEEL_CELLS, require_modifier=True)

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Route `Shift`/`Ctrl`/`Option` + wheel-down inside `#graphs` to horizontal pan."""
        self._route_upper_graph_wheel(event, HORIZONTAL_WHEEL_CELLS, require_modifier=True)
