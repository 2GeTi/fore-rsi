# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Interactive Textual viewer for session exploration lineage, measurements, and Watchdog reports."""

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
from textual.widgets import Button, Footer, OptionList, Static, Tab, Tabs
from textual.widgets.option_list import Option

from fore_rsi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
    write_ui_language,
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
from .exploration_graph import ExplorationGraph
from .i18n import (
    LANGUAGE_BUTTON_LABELS,
    STATUS_STYLES,
    WORKFLOW_STATUS_LABELS,
    DisplayStatus,
    translate,
)


class WorkProgressApp(App[None], inherit_bindings=False):
    """Render live or archived exploration DAGs, Watchdog reports, and detail tabs for one session.

    Launched inside the `Work progress` terminal pane by `work_progress_runner.run_embedded_page()`.
    Opens `ExplorationPool` in read-only SQLite mode, polls incremental updates every 3 seconds via
    `refresh_items()`, and synchronizes the shared UI language preference with the terminal client.
    """

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        ("r", "resume_session", "Resume"),
        ("f", "filter", "Toggle filter"),
        ("d", "toggle_details", "Toggle details"),
    ]

    CSS = """
    Screen { background: $background; color: $text; }
    #masthead { height: auto; min-height: 1; padding: 0 1; }
    #session-status { width: 1fr; height: auto; padding-right: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #resume-session, #toggle-language, #toggle-details { height: 1; border: none; background: $background; color: $primary; }
    #resume-session { width: auto; min-width: 10; padding: 0 1; color: $success; text-style: bold; }
    #toggle-language { width: auto; min-width: 8; padding: 0 1; }
    #toggle-details { width: 3; min-width: 3; padding: 0; }
    #progress-panels { height: 1fr; }
    #graphs, #details { height: 1fr; }
    #lineage { width: 2fr; padding: 0 1; }
    #report-history { width: 1fr; padding: 0 1; border-left: solid $panel; }
    #report-chain { height: 1fr; background: $background; }
    #reports-title, #explorations-title { height: 1; text-style: bold; }
    #details { padding: 0 1; }
    #panel-divider { height: 1; }
    #resize-handle { height: 1; width: 1fr; color: $text-muted; }
    #resize-handle:hover { color: $primary; }
    #divider-end { height: 1; width: 1; color: $text-muted; }
    #legend { height: auto; }
    #empty { height: 1fr; content-align: center middle; color: $text-muted; }
    #detail-bar { height: 2; }
    #details.-report #detail-bar { height: 1; }
    #details.-report #detail-name { max-width: 100%; }
    #detail-tabs { height: 2; width: 1fr; }
    #detail-name { width: auto; max-width: 40%; height: 1; padding-right: 2; text-style: bold; text-overflow: ellipsis; text-wrap: nowrap; }
    #detail-parents { width: auto; max-width: 35%; height: 1; padding-left: 2; text-align: right; color: $text-muted; text-overflow: ellipsis; text-wrap: nowrap; }
    Tab { height: 1; padding: 0 1; }
    Tab.-active { color: $primary; text-style: bold; }
    #detail-tabs .underline--bar { color: $primary; background: $background; }
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only pool, Watchdog, and language readers for `session_directory`."""
        # Inherit the host terminal's ANSI palette unless `TEXTUAL_THEME` overrides it.
        super().__init__(ansi_color=True if not os.environ.get("TEXTUAL_THEME") else None)
        if not os.environ.get("TEXTUAL_THEME"):
            self.theme = "ansi-dark"
        self.session_directory = session_directory
        self.pool = ExplorationPool(session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.refresh_lock = asyncio.Lock()
        self.refresh_pending = False
        self.session_progress = SessionProgress()
        self.task_stop: TaskStop | None = None
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.standby_live = False
        self.watchdog_reports = WatchdogReports(session_directory)
        self.report_paths: list[Path] = []
        self.language_path = ui_language_path()
        self.language = read_ui_language(self.language_path)
        self.last_filter: str = "retired"
        self.hidden_status: str | None = None
        self.items: list[ExplorationItem] = []
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.selected: ExplorationItem | Path | None = None
        self.details_visible = True
        self.split_ratio = 0.5

    # -------------------------------------------------------------------------
    # App composition, lifecycle, polling (`refresh_items`), and node selection
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the status/language masthead, upper lineage/Watchdog panes, divider, and detail pane."""
        with Horizontal(id="masthead"):
            yield Static(id="session-status", markup=False)
            resume_btn = Button(
                self.tr("Resume (R)"),
                id="resume-session",
                tooltip=self.tr("Resume workflow execution"),
            )
            resume_btn.display = False
            yield resume_btn
            yield Button(
                LANGUAGE_BUTTON_LABELS[self.language],
                id="toggle-language",
                tooltip=self.tr("Switch language"),
            )
        with ProgressPanels(id="progress-panels"):
            with Horizontal(id="graphs"):
                with Vertical(id="lineage"):
                    yield Static(self.tr("Explorations"), id="explorations-title")
                    legend = Static(self.legend(), id="legend")
                    legend.auto_links = False
                    yield legend
                    yield Static(self.tr("No explorations to display"), id="empty")
                    yield ExplorationGraph()
                with Vertical(id="report-history"):
                    yield Static(self.tr("Watchdog reports"), id="reports-title")
                    yield OptionList(id="report-chain", compact=True)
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
        """Load the initial session snapshot, focus the active pane, and start 3-second polling."""
        self.graph = self.query_one(ExplorationGraph)
        self.report_chain = self.query_one("#report-chain", OptionList)
        self.details = self.query_one(ProgressDetails)
        await self.refresh_items()
        if self.selected is not None:
            target = self.report_chain if isinstance(self.selected, Path) else self.graph
            target.focus()
        self.set_interval(3, self.refresh_items)
        self.call_after_refresh(self.apply_split)

    async def on_unmount(self) -> None:
        """Close the read-only SQLite `PRAGMA data_version` change generator after any in-flight poll."""
        self.refresh_pending = False
        async with self.refresh_lock:
            await asyncio.to_thread(self.pool_changes.close)

    async def refresh_items(self) -> None:
        """Serialize and coalesce incremental session polls across the 3-second timer and manual wakes.

        Invoked once in `on_mount()`, every 3 seconds thereafter, and shortly after pressing `R`
        to resume. Coalescing behind `self.refresh_lock` prevents overlapping ticks from calling
        `next(self.pool_changes)` concurrently across worker threads.
        """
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
        """Poll language, SQLite pool revisions, Watchdog reports, and workflow state incrementally.

        Called under `self.refresh_lock` by `refresh_items()`. Preserves the operator's
        current exploration or Watchdog selection across refreshes.

        Incremental refresh pipeline:
            sync external UI language change (from `ui_language_path`)
                --> `asyncio.to_thread(next, pool_changes, False)` changed?
                    +-- True  --> `pool.read_progress()` --> recompute `#0` `baselines` per metric group
                    +-- False --> reuse cached `items` and `baselines`
                --> gather `watchdog_reports.list()`, `read_task_stop()`, `read_workflow_session()`
                --> append newly published Watchdog options (or rebuild if list prefix changed)
                --> [any state changed or `selected is None`] `redraw()`
                --> [`details_visible`] `details.refresh_file()`
        """
        language = read_ui_language(self.language_path)
        if language != self.language:
            self.apply_language(language)

        changed = await asyncio.to_thread(next, self.pool_changes, False)
        if changed:
            self.items, self.session_progress = await asyncio.to_thread(self.pool.read_progress)
            baseline_index, groups = group_measurements(self.items)
            self.baselines = {
                key: baseline
                for key, observations in groups.items()
                if (baseline := comparison_baseline(observations, baseline_index)) is not None
            }

        paths, task_stop, workflow = await asyncio.gather(
            asyncio.to_thread(self.watchdog_reports.list),
            asyncio.to_thread(read_task_stop, self.session_directory),
            asyncio.to_thread(WorkflowRunner.read_workflow_session, self.session_directory),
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
        if (task_stop, state, standby_live, stop_reason) != (
            self.task_stop,
            self.workflow_state,
            self.standby_live,
            self.stop_reason,
        ):
            self.task_stop, self.workflow_state, self.standby_live, self.stop_reason = (
                task_stop,
                state,
                standby_live,
                stop_reason,
            )
            changed = True

        if paths != self.report_paths:
            start = len(self.report_paths)
            if paths[:start] != self.report_paths:
                self.report_chain.clear_options()
                start = 0
            self.report_chain.add_options(
                Option(
                    Text(
                        ("↓\n" if report_index else "") + f"● #{report_index + 1}  {path.name}",
                        no_wrap=True,
                        overflow="ellipsis",
                    ),
                    id=str(path),
                )
                for report_index, path in enumerate(paths[start:], start)
            )
            self.report_paths = paths
            changed = True

        if changed or self.selected is None:
            self.redraw()
        if self.details_visible:
            await self.details.refresh_file()

    def redraw(self, selection: ExplorationItem | Path | None = None) -> None:
        """Re-render the status banner, DAG canvas, Watchdog highlight, legend, and detail header.

        Resolves `selection` (or `self.selected`) by `exploration_id` or report `Path` so pool
        updates never reset the operator's active node; falls back to the first visible item or
        Watchdog report when the prior selection is filtered out.
        """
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
        if selection != self.selected:
            self.details.file = None
            self.details.read_error = ""
        self.selected = selection
        selected_id = selection.exploration_id if isinstance(selection, ExplorationItem) else None
        self.graph.show_items(self.items, selected_id, hidden)
        self.graph.display = bool(visible)
        self.query_one("#empty").display = not visible
        self.query_one("#lineage").display = bool(self.items) or not self.report_paths
        self.query_one("#explorations-title").display = bool(self.report_paths)
        self.query_one("#report-history").display = bool(self.report_paths)
        with self.report_chain.prevent(OptionList.OptionHighlighted):
            self.report_chain.highlighted = (
                self.report_paths.index(selection) if isinstance(selection, Path) else None
            )
        legend = self.query_one("#legend", Static)
        legend.display = bool(self.items)
        legend.update(self.legend())
        self.apply_split()
        self.details.show_selection()

    async def select_node(self, selection: ExplorationItem | Path) -> None:
        """Activate an exploration node or Watchdog report, expanding and scrolling `#details`."""
        changed = selection != self.selected
        if changed:
            self.redraw(selection)
            self.query_one("#detail-scroll", VerticalScroll).scroll_home(animate=False)
        if not self.details_visible:
            await self.action_toggle_details()
        elif changed:
            await self.details.refresh_file()

    async def on_exploration_graph_selected(self, event: ExplorationGraph.Selected) -> None:
        """Handle mouse click or arrow-key selection emitted by `ExplorationGraph`."""
        await self.select_node(event.item)

    async def on_exploration_graph_inspect(self) -> None:
        """Handle `Enter` on `ExplorationGraph` by expanding details and focusing `#detail-tabs`."""
        if not isinstance(self.selected, ExplorationItem):
            if not self.graph.node_regions:
                return
            await self.select_node(next(iter(self.graph.node_regions.values())))
        if not self.details_visible:
            await self.action_toggle_details()
        self.query_one("#detail-tabs", Tabs).focus()

    @on(OptionList.OptionHighlighted, "#report-chain")
    @on(OptionList.OptionSelected, "#report-chain")
    async def select_report(self, event: OptionList.OptionMessage) -> None:
        """Display a Watchdog report in `#details` when highlighted or selected in `#report-chain`."""
        if event.option_id is not None and (path := Path(event.option_id)) in self.report_paths:
            await self.select_node(path)

    @on(events.DescendantFocus, "#report-chain")
    def focus_report_chain(self) -> None:
        """Select the first Watchdog report automatically when `#report-chain` receives focus."""
        if self.report_chain.highlighted is None:
            self.report_chain.action_first()

    # -------------------------------------------------------------------------
    # Session status banner, blocker diagnostics, status legend, and filtering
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
        """Render workflow stop reasons, active Explorer slot usage, and Experiment blockers."""
        self.query_one("#resume-session", Button).display = self.can_resume_session
        self.refresh_bindings()
        status = self.query_one("#session-status", Static)
        lines: list[Text] = []
        details: list[str] = []
        if self.task_stop is not None:
            title = self.tr("Task stopped")
            cause_key = {
                "deadline": "Time budget exhausted",
                "condition": "Stop condition met",
                "operator": "Stopped by user",
            }.get(self.task_stop.cause, "Task stopped")
            cause = self.tr(cause_key)
            line = Text.assemble((title + ": ", "bold"), cause)
            if self.can_resume_session:
                line.append(
                    f"  ·  {self.tr('Press R or message Coordinator to resume')}",
                    style="dim",
                )
            lines.append(line)
            details.append(
                "\n\n".join(
                    part for part in (self.task_stop.reason, self.task_stop.evidence) if part
                )
            )
        elif self.workflow_state in WORKFLOW_STATUS_LABELS:
            line = Text(self.tr(WORKFLOW_STATUS_LABELS[self.workflow_state]), style="bold")
            if self.stop_reason:
                one_line = " ".join(self.stop_reason.split())
                short = one_line if len(one_line) <= 72 else f"{one_line[:69]}..."
                line.append(f": {short}")
                details.append(self.stop_reason)
            if self.can_resume_session:
                line.append(
                    f"  ·  {self.tr('Press R or message Coordinator to resume')}",
                    style="dim",
                )
            lines.append(line)

        if self.show_live_progress and (slots := self.session_progress.explorer_slots) is not None:
            active, quota = slots
            quota_text = quota if quota != "unlimited" else "∞"
            label = f"{self.tr('Exploration groups')} {active}/{quota_text}"
            if quota == 0:
                label += f" · {self.tr('Paused')}"
            lines.append(Text(label))

        if self.show_live_progress and self.session_progress.experiment_blocker:
            title = self.tr("Experiment team blocked")
            reason = self.session_progress.experiment_blocker
            lines.append(Text.assemble((title + ": ", "bold magenta"), " ".join(reason.split())))
            details.append(f"{title}: {reason}")

        status.update(Text("\n").join(lines))
        status.tooltip = Text("\n\n".join(details)) if details else None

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

    def legend(self) -> Text:
        """Build the interactive status legend whose badges toggle `app.filter('<status>')`."""
        legend = Text()
        present = {self.display_status(item) for item in self.items}
        for status, (label, color) in STATUS_STYLES.items():
            if status not in present:
                continue
            if legend:
                legend.append("  ")
            hidden = status == self.hidden_status
            click = {"@click": f"app.filter('{status}')"}
            legend.append("○" if hidden else "●", Style(color=color, meta=click))
            legend.append(" " + self.tr(label), Style(dim=hidden, strike=hidden, meta=click))
        if any(item.parent_exploration_ids for item in self.items):
            legend.append("  ·  " + self.tr("Links show lineage"), style="dim")
        return legend

    async def action_filter(self, status: str | None = None) -> None:
        """Toggle filtering out explorations matching `status` (defaults to `self.last_filter`)."""
        self.last_filter = status or self.last_filter
        self.hidden_status = None if self.hidden_status == self.last_filter else self.last_filter
        self.redraw()
        await self.details.refresh_file()

    # -------------------------------------------------------------------------
    # Panel split sizing, detail collapse/expand, and bilingual localization
    # -------------------------------------------------------------------------

    def apply_split(self) -> None:
        """Partition vertical height between `#graphs` and `#details` using `self.split_ratio`."""
        panels = self.query_one("#progress-panels")
        has_selection = self.selected is not None
        self.query_one("#panel-divider").display = has_selection
        details = self.query_one("#details")
        details.display = has_selection and self.details_visible
        available = max(0, panels.content_size.height - int(has_selection))
        if not available:
            return
        graphs = self.query_one("#graphs")
        if details.display:
            minimum = min(6, available // 2)
            upper = max(minimum, min(available - minimum, round(available * self.split_ratio)))
            graphs.styles.height = upper
            details.styles.height = available - upper
        else:
            graphs.styles.height = available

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
            target = self.report_chain if isinstance(self.selected, Path) else self.graph
            target.focus()

    @on(Button.Pressed, "#toggle-language")
    def action_toggle_language(self) -> None:
        """Switch between English (`en`) and Chinese (`zh`) and persist to `ui_language_path`."""
        language: UiLanguage = "en" if self.language == "zh" else "zh"
        try:
            write_ui_language(self.language_path, language)
        except OSError as exc:
            self.notify(
                f"{self.tr('Cannot save interface language')}: {exc}", severity="error"
            )
            return
        self.apply_language(language)

    def apply_language(self, language: UiLanguage) -> None:
        """Update all static headings, tab titles, tooltips, and footer keys to `language`."""
        self.language = language
        button = self.query_one("#toggle-language", Button)
        button.label = LANGUAGE_BUTTON_LABELS[language]
        button.tooltip = self.tr("Switch language")
        resume_btn = self.query_one("#resume-session", Button)
        resume_btn.label = self.tr("Resume (R)")
        resume_btn.tooltip = self.tr("Resume workflow execution")
        self.query_one("#explorations-title", Static).update(self.tr("Explorations"))
        self.query_one("#reports-title", Static).update(self.tr("Watchdog reports"))
        self.query_one("#empty", Static).update(self.tr("No explorations to display"))
        for tab_id, label in (
            ("overview-tab", "Overview"),
            ("experiment", "Experiments"),
            ("record", "Exploration log"),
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
