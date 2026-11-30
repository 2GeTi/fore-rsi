# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual viewer for exploration lineage, Watchdog review nodes, and session `Overview`."""

import asyncio
import os
from pathlib import Path
from typing import ClassVar

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Static, Tab

from fore_rsi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from fore_rsi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    comparison_baseline,
    group_measurements,
)
from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
)
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.task import TaskStop, read_task_stop
from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

from .details import ProgressDetails
from .exploration_graph import ExplorationGraph, GraphNode, nodes_equal
from .i18n import (
    STATUS_STYLES,
    WORKFLOW_STATUS_LABELS,
    DisplayStatus,
    translate,
)


class WorkProgressApp(App[None], inherit_bindings=False):
    """Render the upper exploration/Watchdog graph and lower `Overview` / `Proposal` / `Experiments` pane.

    Launched inside the `Work progress` terminal pane by `work_progress_runner.run_embedded_page()`.
    Opens `ExplorationPool` in read-only SQLite mode, polls incremental updates every 3 seconds via
    `refresh_items()`, syncs the shared UI language preference (`~/.config/fore-rsi/ui-language`)
    toggled from the terminal sidebar, and forwards mouse text selections to the system clipboard.
    """

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        ("r", "resume_session", "Resume"),
        ("d", "toggle_details", "Toggle details"),
    ]

    CSS = """
    Screen { background: $background; color: $text; }
    Screen * { scrollbar-size: 1 1; }
    #masthead { height: 1; padding: 0 1; }
    #session-status { width: 1fr; height: 1; padding-right: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #resume-session, #toggle-details { height: 1; border: none; background: $background; color: $primary; }
    #resume-session { width: auto; min-width: 10; padding: 0 1; color: $success; text-style: bold; }
    #toggle-details { width: 3; min-width: 3; padding: 0; }
    #progress-panels { height: 1fr; }
    #graphs, #details { height: 1fr; padding: 0 1; }
    #empty { height: 1fr; content-align: center middle; color: $text-muted; }
    #panel-divider { height: 1; }
    #resize-handle { height: 1; width: 1fr; color: $text-muted; }
    #resize-handle:hover { color: $primary; }
    #divider-end { height: 1; width: 1; color: $text-muted; }
    #detail-bar { height: 2; }
    #detail-tabs { height: 2; width: 1fr; }
    #detail-name { width: auto; max-width: 40%; height: 1; padding-right: 2; text-style: bold; text-overflow: ellipsis; text-wrap: nowrap; }
    #detail-parents { width: auto; max-width: 35%; height: 1; padding-left: 2; text-align: right; color: $text-muted; text-overflow: ellipsis; text-wrap: nowrap; }
    Tab { height: 1; padding: 0 1; }
    Tab.-active { color: $primary; text-style: bold; }
    #detail-tabs .underline--bar { color: $primary; background: $background; }
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only pool, Watchdog, report, and language readers for `session_directory`."""
        super().__init__(ansi_color=True if not os.environ.get("TEXTUAL_THEME") else None)
        if not os.environ.get("TEXTUAL_THEME"):
            self.theme = "ansi-dark"
        self.session_directory = session_directory.resolve()
        self.task_report_path = self.session_directory / "report.md"
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.refresh_lock = asyncio.Lock()
        self.refresh_pending = False
        self.session_progress = SessionProgress()
        self.task_stop: TaskStop | None = None
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.standby_live = False
        self.has_task_report = False
        self.watchdog_reports = WatchdogReports(self.session_directory)
        self.report_paths: list[Path] = []
        self.language_path = ui_language_path()
        self.language_mtime_ns: int | None = None
        self.language = self.poll_language_file()
        self.last_filter: str = "retired"
        self.hidden_status: str | None = None
        self.items: list[ExplorationItem] = []
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.selected: GraphNode | None = None
        self.details_visible = True
        self.split_ratio = 0.46
        self.applied_split_key: tuple[int, bool, int] | None = None
        self.last_can_resume: bool | None = None

    # -------------------------------------------------------------------------
    # App composition, lifecycle, polling (`refresh_items`), and node selection
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the single-row masthead, upper graph pane, draggable divider, and lower tab pane."""
        with Horizontal(id="masthead"):
            status = Static(id="session-status", markup=False)
            status.auto_links = False
            yield status
            resume_btn = Button(
                self.tr("Resume (R)"),
                id="resume-session",
                tooltip=self.tr("Resume workflow execution"),
            )
            resume_btn.display = False
            yield resume_btn
        with ProgressPanels(id="progress-panels"):
            with Vertical(id="graphs"):
                yield Static(self.tr("No explorations to display"), id="empty")
                yield ExplorationGraph()
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                yield Button(
                    "─▼─",
                    id="toggle-details",
                    tooltip=self.tr("Collapse details (D)"),
                )
                yield Static("┤", id="divider-end")
            yield ProgressDetails()
        yield ProgressFooter()

    async def on_mount(self) -> None:
        """Load the initial session snapshot, focus the graph, and start state/language timers."""
        self.graph = self.query_one(ExplorationGraph)
        self.details = self.query_one(ProgressDetails)
        await self.refresh_items()
        if self.graph.display:
            self.graph.focus()
        self.set_interval(3, self.refresh_items)
        self.set_interval(1.0, self.sync_language)
        self.call_after_refresh(self.apply_split)

    async def on_unmount(self) -> None:
        """Close the read-only SQLite `PRAGMA data_version` change generator after any in-flight poll."""
        self.refresh_pending = False
        async with self.refresh_lock:
            await asyncio.to_thread(self.pool_changes.close)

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

    @on(events.TextSelected)
    def copy_selected_text(self) -> None:
        """Copy mouse-selected text to the clipboard via OSC 52 (forwarded by Herdr to OS clipboard)."""
        if selected := self.screen.get_selected_text():
            self.copy_to_clipboard(selected)

    async def refresh_items(self) -> None:
        """Serialize and coalesce incremental session polls across the 3-second timer and manual wakes."""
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
        """Poll language, SQLite pool revisions, Watchdog reports, `report.md`, and workflow state."""
        self.sync_language()

        changed = await asyncio.to_thread(next, self.pool_changes, False)
        if changed:
            self.items, self.session_progress = await asyncio.to_thread(self.pool.read_progress)
            baseline_index, groups = group_measurements(self.items)
            self.baselines = {
                key: baseline
                for key, observations in groups.items()
                if (baseline := comparison_baseline(observations, baseline_index)) is not None
            }

        paths, task_stop, workflow, has_report = await asyncio.gather(
            asyncio.to_thread(self.watchdog_reports.list),
            asyncio.to_thread(read_task_stop, self.session_directory),
            asyncio.to_thread(WorkflowRunner.read_workflow_session, self.session_directory),
            asyncio.to_thread(self.task_report_path.is_file),
        )
        state = (
            None
            if workflow is None
            else WorkflowState(str(workflow.get("state", WorkflowState.UNKNOWN)))
        )
        standby_live = bool(workflow.get("standby_live")) if workflow is not None else False
        stop_reason = (
            str(workflow["stop_reason"])
            if workflow is not None and workflow.get("stop_reason")
            else None
        )
        if (task_stop, state, standby_live, stop_reason, paths, has_report) != (
            self.task_stop,
            self.workflow_state,
            self.standby_live,
            self.stop_reason,
            self.report_paths,
            self.has_task_report,
        ):
            (
                self.task_stop,
                self.workflow_state,
                self.standby_live,
                self.stop_reason,
                self.report_paths,
                self.has_task_report,
            ) = (
                task_stop,
                state,
                standby_live,
                stop_reason,
                paths,
                has_report,
            )
            changed = True

        if changed or (self.selected is None and (self.items or self.report_paths)):
            self.redraw()
        if self.details_visible:
            await self.details.refresh_file()

    def redraw(self, selection: GraphNode | None = None, *, node_clicked: bool = False) -> None:
        """Re-render the single-row top bar, exploration/Watchdog graph, and lower detail tabs."""
        self.show_session_status()
        hidden = {
            item.exploration_id
            for item in self.items
            if self.display_status(item) == self.hidden_status
        }
        visible = [item for item in self.items if item.exploration_id not in hidden]
        if selection is None:
            selection = self.selected
        if not isinstance(selection, Path) or selection not in self.report_paths:
            old_id = selection.exploration_id if isinstance(selection, ExplorationItem) else None
            selection = next((item for item in visible if item.exploration_id == old_id), None)
            if selection is None:
                selection = visible[0] if visible else next(iter(self.report_paths), None)
        if not nodes_equal(selection, self.selected):
            self.details.commands_expanded = False
            self.details.controls_expanded = False
            self.details.read_error = ""
        self.selected = selection
        has_graph_nodes = bool(visible or self.report_paths)
        self.graph.display = has_graph_nodes
        self.query_one("#empty").display = not has_graph_nodes
        self.graph.show_items(self.items, selection, hidden, self.report_paths)
        self.details.sync_tabs_for_selection(node_clicked=node_clicked)
        self.apply_split()
        self.details.show_selection()

    async def select_node(self, selection: GraphNode) -> None:
        """Select a graph node in O(1) without recomputing DAG layout or recomposing footer keys."""
        node_changed = not nodes_equal(selection, self.selected)
        leaving_overview = self.details.tab == "overview-tab"
        if node_changed:
            self.details.commands_expanded = False
            self.details.controls_expanded = False
            self.details.read_error = ""
        self.selected = selection
        self.graph.update_selection(selection)
        self.details.sync_tabs_for_selection(node_clicked=True)
        self.apply_split()
        self.details.show_selection()
        if node_changed or leaving_overview:
            self.query_one("#detail-scroll", VerticalScroll).scroll_home(animate=False)
        if not self.details_visible:
            await self.action_toggle_details()
        else:
            await self.details.refresh_file()

    async def on_exploration_graph_selected(self, event: ExplorationGraph.Selected) -> None:
        """Handle mouse click or arrow-key selection emitted by `ExplorationGraph`."""
        await self.select_node(event.item)

    def action_toggle_commands(self) -> None:
        """Expand or collapse the execution-command block inside `ProgressDetails`."""
        self.details.commands_expanded = not self.details.commands_expanded
        self.details.show_selection()

    def action_toggle_controls(self) -> None:
        """Expand or collapse measured parent control baselines inside `ProgressDetails`."""
        self.details.controls_expanded = not self.details.controls_expanded
        self.details.show_selection()

    # -------------------------------------------------------------------------
    # Single-row status + filter masthead, blocker diagnostics, and filtering
    # -------------------------------------------------------------------------

    @property
    def show_live_progress(self) -> bool:
        """Return `True` while the workflow is still running without a recorded `TaskStop`."""
        return self.task_stop is None and self.workflow_state in (None, WorkflowState.RUNNING)

    @property
    def can_resume_session(self) -> bool:
        """Return `True` when a live standby host is ready to resume this session."""
        return self.standby_live and self.workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide the `R Resume` footer binding while the workflow is already running."""
        if action == "resume_session":
            return self.can_resume_session
        return True

    @on(Button.Pressed, "#resume-session")
    def action_resume_session(self) -> None:
        """Trigger live workflow resumption (`R` shortcut or `#resume-session` button)."""
        if not self.can_resume_session:
            return
        try:
            write_private_text(
                self.session_directory / WorkflowConfig.RESUME_REQUEST_NAME, "resume\n"
            )
        except OSError as exc:
            self.notify(str(exc), severity="error")
            return
        self.notify(self.tr("Resuming workflow…"))
        self.set_timer(0.3, self.refresh_items)

    def show_session_status(self) -> None:
        """Render workflow status, active Explorer slots, blockers, and status filters on one row."""
        can_resume = self.can_resume_session
        self.query_one("#resume-session", Button).display = can_resume
        if can_resume != self.last_can_resume:
            self.last_can_resume = can_resume
            self.refresh_bindings()
        status = self.query_one("#session-status", Static)
        segments: list[Text] = []
        details: list[str] = []

        if self.task_stop is not None:
            title = self.tr("Task stopped")
            cause_key = {
                "deadline": "Time budget exhausted",
                "condition": "Stop condition met",
                "operator": "Stopped by user",
            }.get(self.task_stop.cause, "Task stopped")
            segment = Text.assemble((title + ": ", "bold"), self.tr(cause_key))
            if can_resume:
                segment.append(
                    f" · {self.tr('Press R or message Coordinator to resume')}",
                    style="dim",
                )
            segments.append(segment)
            details.append(
                "\n\n".join(
                    part for part in (self.task_stop.reason, self.task_stop.evidence) if part
                )
            )
        elif self.workflow_state in WORKFLOW_STATUS_LABELS:
            segment = Text(self.tr(WORKFLOW_STATUS_LABELS[self.workflow_state]), style="bold")
            if self.stop_reason:
                one_line = " ".join(self.stop_reason.split())
                short = one_line if len(one_line) <= 56 else f"{one_line[:53]}..."
                segment.append(f": {short}")
                details.append(self.stop_reason)
            if can_resume:
                segment.append(
                    f" · {self.tr('Press R or message Coordinator to resume')}",
                    style="dim",
                )
            segments.append(segment)

        if self.show_live_progress and (slots := self.session_progress.explorer_slots) is not None:
            active, quota = slots
            quota_text = quota if quota != "unlimited" else "∞"
            label = f"{self.tr('Exploration groups')} {active}/{quota_text}"
            if quota == 0:
                label += f" ({self.tr('Paused')})"
            segments.append(Text(label, style="bold"))

        if self.show_live_progress and self.session_progress.experiment_blocker:
            title = self.tr("Experiment team blocked")
            reason = " ".join(self.session_progress.experiment_blocker.split())
            short_reason = reason if len(reason) <= 44 else f"{reason[:41]}..."
            segments.append(Text.assemble((title + ": ", "bold magenta"), short_reason))
            details.append(f"{title}: {self.session_progress.experiment_blocker}")

        if filters := self.status_filters():
            segments.append(filters)

        line = Text(no_wrap=True)
        for index, part in enumerate(segments):
            if index:
                line.append("  ·  ", style="dim")
            line.append_text(part)
        status.update(line)
        status.tooltip = Text("\n\n".join(details)) if details else None

    def status_filters(self) -> Text:
        """Build inline clickable status-filter badges (`● Exploring  ○ Retired`) for `#masthead`."""
        badges = Text(no_wrap=True)
        present = {self.display_status(item) for item in self.items}
        for status, (label, color) in STATUS_STYLES.items():
            if status not in present:
                continue
            if badges:
                badges.append("  ")
            hidden = status == self.hidden_status
            click = {"@click": f"app.filter('{status}')"}
            badges.append("○" if hidden else "●", Style(color=color, meta=click))
            badges.append(" " + self.tr(label), Style(dim=hidden, strike=hidden, meta=click))
        return badges

    def display_status(self, item: ExplorationItem) -> DisplayStatus:
        """Return `"blocked"` when `item_blocker(item)` is active, otherwise `item.status`."""
        return "blocked" if self.item_blocker(item) else item.status

    def item_blocker(self, item: ExplorationItem) -> str | None:
        """Return a localized explanation when `item` has unconfirmed cleanup or failed allocation."""
        if item.cleanup_pending:
            next_step = (
                "Verify cleanup and notify the Coordinator."
                if self.show_live_progress and not item.branch_stop_reason
                else "Check that jobs stopped and resources were released."
            )
            return f"{self.tr('Experiment cleanup is unconfirmed.')} {self.tr(next_step)}"
        if (
            item.status == "queued_for_experiment"
            and self.show_live_progress
            and item.exploration_id in self.session_progress.blocked_experiments
        ):
            return self.tr(
                "Resource allocation failed. Ask the Coordinator to resubmit the task to retry."
            )
        return None

    async def action_filter(self, status: str | None = None) -> None:
        """Toggle filtering out explorations matching `status` when clicked in `#masthead`."""
        self.last_filter = status or self.last_filter
        self.hidden_status = None if self.hidden_status == self.last_filter else self.last_filter
        self.redraw()
        await self.details.refresh_file()

    # -------------------------------------------------------------------------
    # Panel split sizing, detail collapse/expand, and bilingual localization
    # -------------------------------------------------------------------------

    def apply_split(self) -> None:
        """Partition vertical height between `#graphs` and `#details`, skipping redundant updates."""
        panels = self.query_one("#progress-panels")
        has_lower = self.selected is not None or self.has_task_report
        show_details = has_lower and self.details_visible
        available = max(0, panels.content_size.height - int(has_lower))
        if not available:
            return
        if show_details:
            minimum = min(6, available // 2)
            upper = max(minimum, min(available - minimum, round(available * self.split_ratio)))
        else:
            upper = available
        split_key = (available, show_details, upper)
        self.query_one("#panel-divider").display = has_lower
        details = self.query_one("#details")
        details.display = show_details
        if split_key == self.applied_split_key:
            return
        self.applied_split_key = split_key
        graphs = self.query_one("#graphs")
        graphs.styles.height = upper
        if show_details:
            details.styles.height = available - upper

    def resize_panels(self, screen_y: int) -> None:
        """Recompute `self.split_ratio` from a mouse-drag `screen_y` coordinate on `ProgressDivider`."""
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        available = max(1, panels.content_size.height - 1)
        minimum = min(6, available // 2)
        upper = max(minimum, min(available - minimum, screen_y - panels.content_region.y))
        self.split_ratio = upper / available
        self.apply_split()

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        """Collapse or expand the lower `#details` pane (`D` shortcut or divider button)."""
        self.details_visible = not self.details_visible
        button = self.query_one("#toggle-details", Button)
        button.label = "─▼─" if self.details_visible else "─▲─"
        button.tooltip = self.tr(
            "Collapse details (D)" if self.details_visible else "Expand details (D)"
        )
        self.query_one("#divider-end", Static).update("┤" if self.details_visible else "┘")
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self.graph.focus()

    def apply_language(self, language: UiLanguage) -> None:
        """Update all static headings, tab titles, tooltips, and footer keys to `language`."""
        self.language = language
        resume_btn = self.query_one("#resume-session", Button)
        resume_btn.label = self.tr("Resume (R)")
        resume_btn.tooltip = self.tr("Resume workflow execution")
        self.query_one("#empty", Static).update(self.tr("No explorations to display"))
        for tab_id, label in (
            ("overview-tab", "Overview"),
            ("proposal-tab", "Proposal"),
            ("experiment", "Experiments"),
            ("watchdog-tab", "Watchdog report"),
        ):
            self.query_one(f"#{tab_id}", Tab).label = self.tr(label)
        toggle_tooltip = (
            "Collapse details (D)" if self.details_visible else "Expand details (D)"
        )
        self.query_one("#toggle-details", Button).tooltip = self.tr(toggle_tooltip)
        self.redraw()
        self.query_one(ProgressFooter).refresh(recompose=True)

    def tr(self, text: str) -> str:
        """Translate UI label `text` into `self.language`."""
        return translate(text, self.language)


class ProgressPanels(Vertical):
    """Vertical split container reapplying `WorkProgressApp.apply_split()` on terminal resize."""

    def on_resize(self) -> None:
        """Recompute upper-graph and lower-detail heights whenever the pane dimensions change."""
        self.app.apply_split()


class ProgressDivider(Static):
    """Draggable horizontal `─` rule separating `#graphs` and `#details`."""

    ALLOW_SELECT = False

    def __init__(self) -> None:
        """Initialize the divider handle in its non-dragging state."""
        super().__init__(id="resize-handle")
        self.dragging = False

    def render(self) -> Text:
        """Fill the divider width with horizontal box-drawing characters."""
        return Text("─" * self.size.width)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Begin mouse-capture resizing when left-clicked."""
        if event.button == 1:
            self.dragging = True
            self.capture_mouse()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Update panel heights continuously while dragging."""
        if self.dragging:
            self.app.resize_panels(event.screen_offset.y)
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Commit the final split position and release mouse capture."""
        if self.dragging:
            self.dragging = False
            self.app.resize_panels(event.screen_offset.y)
            self.release_mouse()
            event.stop()


class ProgressFooter(Footer):
    """Footer widget translating keybinding descriptions and tooltips via `WorkProgressApp.tr`."""

    def compose(self) -> ComposeResult:
        """Yield localized `FooterKey` widgets for the active `WorkProgressApp` language."""
        for key in super().compose():
            key.description = self.app.tr(key.description)
            if key.tooltip:
                key.tooltip = self.app.tr(str(key.tooltip))
            yield key
