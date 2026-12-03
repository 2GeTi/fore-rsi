# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pane Textual viewer for exploration lineage, Watchdog reviews, cost/usage, and knowledge."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Literal

from loguru import logger
from rich.color import Color
from rich.segment import Segment, Segments
from rich.style import Style
from rich.text import Text
from rich.theme import Theme
from textual import events, on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.scrollbar import ScrollBar, ScrollBarRender
from textual.widgets import Button, Static, Tab, Tabs

from fore_rsi.agent_runtimes.usage import (
    SessionUsageSummary,
    collect_session_usage,
    format_token_count,
    format_usd,
    usage_record_path,
)
from fore_rsi.config import (
    UiLanguage,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from fore_rsi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from fore_rsi.ui.tui.tui_runner import inside_fore_rsi_pane
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.terminal import report_terminal_metadata
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
    format_seconds,
)
from fore_rsi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
    KnowledgeEntry,
)
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.shared_docs import SharedDocEntry, SharedDocs
from fore_rsi.workflow_runtimes.task import TASK_DIR_NAME, TaskStop, read_task_stop
from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agent_team_graph import (
    AgentTeamGraph,
    AgentTeamSnapshot,
    build_agent_team_snapshot,
)
from .details import SESSION_TABS, ProgressDetails
from .exploration_graph import ExplorationGraph, GraphNode, nodes_equal
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
    translate,
)


@dataclass(frozen=True)
class TaskBudgets:
    """Declared whole-task time, token, and USD cost caps read from the latest `revision_<N>.json`."""

    time_budget: float | None = None
    token_budget: int | None = None
    cost_budget: float | None = None

    @property
    def has_any(self) -> bool:
        """Return whether at least one whole-task budget cap is configured."""
        return (
            self.time_budget is not None
            or self.token_budget is not None
            or self.cost_budget is not None
        )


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


DEFAULT_SCROLLBAR_BACK = Color.parse("#555555")
DEFAULT_SCROLLBAR_BAR = Color.parse("bright_magenta")


class ThinScrollBarRender(ScrollBarRender):
    """Render 1/8-cell hairline scrollbars (`▕` vertical, `▁` horizontal) instead of full-cell blocks."""

    @classmethod
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = DEFAULT_SCROLLBAR_BACK,
        bar_color: Color = DEFAULT_SCROLLBAR_BAR,
    ) -> Segments:
        """Draw a subtle 1/8-cell thumb while preserving Textual's grab and page-scroll hit targets."""
        width_thickness = thickness if vertical else 1
        blank = " " * width_thickness
        thumb_glyph = ("▕" if vertical else "▁") * width_thickness
        int_size = int(size)
        if (
            int_size > 0
            and window_size > 0
            and virtual_size > window_size
        ):
            bar_ratio = virtual_size / int_size
            thumb_size = max(1.0, window_size / bar_ratio)
            position_ratio = position / (virtual_size - window_size)
            thumb_pos = (int_size - thumb_size) * position_ratio
            start_index = max(0, min(int_size - 1, int(thumb_pos)))
            end_index = max(start_index + 1, min(int_size, ceil(thumb_pos + thumb_size)))

            upper_seg = Segment(blank, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_up"}))
            lower_seg = Segment(blank, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_down"}))
            thumb_seg = Segment(
                thumb_glyph,
                Style(color=bar_color, bgcolor=back_color, meta={"@mouse.down": "grab"}),
            )
            segments = [upper_seg] * int_size
            segments[start_index:end_index] = [thumb_seg] * (end_index - start_index)
            segments[end_index:] = [lower_seg] * (int_size - end_index)
        else:
            segments = [Segment(blank, Style(bgcolor=back_color))] * max(0, int_size)
        if vertical:
            return Segments(segments, new_lines=True)
        return Segments((segments + [Segment.line()]) * thickness, new_lines=False)


ScrollBar.renderer = ThinScrollBarRender


class WorkProgressApp(App[None], inherit_bindings=False):
    """Render the upper exploration/team graph and lower session/node detail tabs.

    Launched inside the `Work progress` terminal pane by `work_progress_runner.run_embedded_page()`.
    Opens `ExplorationPool` in read-only SQLite mode, polls incremental updates every 1 second via
    `refresh_items()`, displays a right-aligned live cost/usage badge in `#masthead`, syncs the
    shared UI language preference (`~/.config/fore-rsi/ui-language`) toggled from the terminal
    sidebar, and forwards mouse text selections to the system clipboard.
    """

    ENABLE_COMMAND_PALETTE = False

    CSS = """
    Screen { background: $background; color: $text; }
    Screen > .screen--selection { background: #dbeafe; color: #1e3a8a; }
    Screen * {
        scrollbar-size: 1 1;
        scrollbar-background: $background;
        scrollbar-background-hover: $background;
        scrollbar-background-active: $background;
        scrollbar-color: $text-muted;
        scrollbar-color-hover: #2f6fed;
        scrollbar-color-active: #2f6fed;
        link-style: none;
        link-background: transparent;
        link-background-hover: transparent;
        link-color-hover: #2f6fed;
        link-style-hover: underline;
    }
    Tooltip, Tooltip:ansi {
        background: $background;
        color: $text;
        border: round $text-muted;
        padding: 0 1;
    }
    #masthead { height: 1; padding: 0 2; }
    #session-status { width: 1fr; height: 1; padding-right: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #session-cost { width: auto; height: 1; padding: 0 0 0 1; text-wrap: nowrap; }
    #toggle-details,
    #toggle-details:hover,
    #toggle-details.-active,
    #toggle-details:focus,
    #graph-zoom > Button,
    #graph-zoom > Button:disabled {
        height: 1;
        border: none !important;
        background: $background !important;
        tint: transparent;
        text-style: none;
    }
    #graph-zoom { width: auto; height: 1; padding: 0 1; }
    #toggle-details, #graph-zoom > Button { width: 3; min-width: 3; padding: 0; color: $text-muted; }
    #graph-zoom > #graph-zoom-reset { width: 6; min-width: 6; }
    #toggle-details:hover, #graph-zoom > Button:hover { color: #2f6fed; }
    #progress-panels { height: 1fr; }
    #graphs { height: 1fr; padding: 0 2; }
    #graph-bar { height: 2; }
    #graph-tabs { height: 2; width: 1fr; }
    #details { height: 1fr; }
    #empty { height: 1fr; content-align: center middle; color: $text-muted; }
    #panel-divider { height: 1; }
    #resize-handle { height: 1; width: 1fr; color: $text-muted; }
    #resize-handle:hover { color: #2f6fed; }
    #divider-end { height: 1; width: 1; color: $text-muted; }
    #detail-bar { height: 2; padding: 0 2; }
    #detail-tabs { height: 2; width: 1fr; }
    #detail-switcher { height: 1fr; }
    .detail-pane { height: 1fr; padding: 1 2; }
    Tab { height: 1; padding: 0 1; background: $background; }
    Tab:hover { color: #2f6fed; background: $background; }
    Tab.-active, #detail-tabs:focus .-active, #graph-tabs:focus .-active {
        color: #2f6fed;
        background: $background;
        text-style: bold;
    }
    #detail-tabs .underline--bar, #detail-tabs:focus .underline--bar,
    #graph-tabs .underline--bar, #graph-tabs:focus .underline--bar {
        color: #2f6fed;
        background: $background;
    }
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only pool, Watchdog, report, and language readers for `session_directory`."""
        super().__init__(ansi_color=True if not os.environ.get("TEXTUAL_THEME") else None)
        if not os.environ.get("TEXTUAL_THEME"):
            self.theme = "ansi-dark"
        self.animation_level = "none"
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)
        self.session_directory = session_directory.resolve()
        self.task_report_path = self.session_directory / "report.md"
        self.task_dir = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        self.checkpoint_path = (
            self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        )
        self.agent_states_path = (
            self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        self.team_state_sig: object = None
        self.team_snapshot = AgentTeamSnapshot()
        self.usage_poll_tick = 0
        self.active_graph_mode: Literal["lineage", "team"] = "lineage"
        self.user_selected_graph_tab = False
        self.graph_tabs_ready = False
        self.usage_path = usage_record_path(self.session_directory)
        self.entry_archive_path = (
            Path(sys.argv[0]).resolve()
            if sys.argv and sys.argv[0].endswith(".pyz")
            else None
        )
        self.entry_archive_sig = file_stat_signature(self.entry_archive_path)
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.refresh_lock = asyncio.Lock()
        self.refresh_pending = False
        self.session_progress = SessionProgress()
        self.task_goal: str = ""
        self.task_budgets = TaskBudgets()
        self.task_goal_sig: tuple[Path, int, int] | None = None
        self.task_stop: TaskStop | None = None
        self.workflow_state: WorkflowState | None = None
        self.stop_reason: str | None = None
        self.standby_live = False
        self.resuming_session = False
        self.stopping_mode: Literal["pause", "finish"] | None = None
        self.published_controls: tuple[bool, bool, bool, str] | None = None
        self.has_task_report = False
        self.usage_summary = SessionUsageSummary()
        self.watchdog_reports = WatchdogReports(self.session_directory)
        self.report_paths: list[Path] = []
        self.knowledge_base = KnowledgeBase(self.session_directory)
        self.knowledge_entries: list[KnowledgeEntry] = []
        self.meta_knowledge_entries: list[KnowledgeEntry] = []
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_entries: list[SharedDocEntry] = []
        self.language_path = ui_language_path()
        self.language_mtime_ns: int | None = None
        self.language = self.poll_language_file()
        self.last_filter: str = "retired"
        self.hidden_status: str | None = None
        self.items: list[ExplorationItem] = []
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.comparable_groups: dict[ComparisonKey, list[Observation]] = {}
        self.selected: GraphNode | None = None
        self.details_visible = True
        self.split_ratio = 0.42
        self.user_resized_split = False
        self.applied_split_key: tuple[int, bool, int] | None = None

    # -------------------------------------------------------------------------
    # App composition, lifecycle, polling (`refresh_items`), and node selection
    # -------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        """Assemble the single-row masthead, upper graph pane, draggable divider, and lower tabs."""
        with Horizontal(id="masthead"):
            status = Static(id="session-status", markup=False)
            status.auto_links = False
            yield status
            cost_badge = Static(id="session-cost", markup=False)
            cost_badge.auto_links = False
            cost_badge.display = False
            yield cost_badge
        with ProgressPanels(id="progress-panels"):
            with Vertical(id="graphs"):
                with Horizontal(id="graph-bar"):
                    graph_tabs = Tabs(
                        Tab(self.tr("Lineage"), id="lineage-graph-tab"),
                        Tab(self.tr("Agent team"), id="team-graph-tab"),
                        id="graph-tabs",
                    )
                    graph_tabs.can_focus = False
                    yield graph_tabs
                yield Static(self.tr("No explorations to display"), id="empty")
                yield ExplorationGraph()
                team_graph = AgentTeamGraph()
                team_graph.display = False
                yield team_graph
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                with Horizontal(id="graph-zoom"):
                    for btn_label, btn_id, btn_action in (
                        ("−", "graph-zoom-out", "app.zoom_graph(-1)"),
                        ("100%", "graph-zoom-reset", "app.zoom_graph(0)"),
                        ("+", "graph-zoom-in", "app.zoom_graph(1)"),
                    ):
                        zoom_btn = Button(btn_label, id=btn_id, action=btn_action)
                        zoom_btn.can_focus = False
                        yield zoom_btn
                toggle_btn = Button("─▼─", id="toggle-details")
                toggle_btn.can_focus = False
                yield toggle_btn
                yield Static("┤", id="divider-end")
            yield ProgressDetails()

    async def on_mount(self) -> None:
        """Load the initial session snapshot, focus the graph, and start state/language timers."""
        self.graph = self.query_one(ExplorationGraph)
        self.team_graph = self.query_one(AgentTeamGraph)
        self.details = self.query_one(ProgressDetails)
        await self.refresh_items()
        if self.graph.display:
            self.graph.focus()
        self.set_interval(1.0, self.refresh_items)
        self.set_interval(1.0, self.sync_language)
        self.set_interval(0.5, self.watch_sidebar_resume_request)
        self.set_interval(0.5, self.watch_sidebar_stop_request)
        self.call_after_refresh(self.mark_graph_tabs_ready)
        self.call_after_refresh(self.apply_split)

    def mark_graph_tabs_ready(self) -> None:
        """Enable user click tracking on `#graph-tabs` once Textual's initial mount settles."""
        self.graph_tabs_ready = True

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
        """Poll language, SQLite pool revisions, task goal, Watchdog reports, and workflow state."""
        if self.entry_archive_path is not None:
            archive_sig = file_stat_signature(self.entry_archive_path)
            if archive_sig is not None and archive_sig != self.entry_archive_sig:
                self.exit("reload")
                return

        self.sync_language()

        (
            changed,
            paths,
            task_goal,
            task_budgets,
            task_stop,
            workflow,
            has_report,
            usage,
            knowledge_entries,
            meta_knowledge_entries,
            shared_entries,
            team_snapshot,
        ) = await asyncio.to_thread(self.poll_disk_snapshot)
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
        if (
            task_goal,
            task_budgets,
            task_stop,
            state,
            standby_live,
            stop_reason,
            paths,
            has_report,
            usage.total,
            usage.experiment_seconds,
            usage.experiment_unit_seconds,
            round(usage.active_seconds or 0.0),
            knowledge_entries,
            meta_knowledge_entries,
            shared_entries,
            team_snapshot,
        ) != (
            self.task_goal,
            self.task_budgets,
            self.task_stop,
            self.workflow_state,
            self.standby_live,
            self.stop_reason,
            self.report_paths,
            self.has_task_report,
            self.usage_summary.total,
            self.usage_summary.experiment_seconds,
            self.usage_summary.experiment_unit_seconds,
            round(self.usage_summary.active_seconds or 0.0),
            self.knowledge_entries,
            self.meta_knowledge_entries,
            self.shared_entries,
            self.team_snapshot,
        ):
            (
                self.task_goal,
                self.task_budgets,
                self.task_stop,
                self.workflow_state,
                self.standby_live,
                self.stop_reason,
                self.report_paths,
                self.has_task_report,
                self.usage_summary,
                self.knowledge_entries,
                self.meta_knowledge_entries,
                self.shared_entries,
                self.team_snapshot,
            ) = (
                task_goal,
                task_budgets,
                task_stop,
                state,
                standby_live,
                stop_reason,
                paths,
                has_report,
                usage,
                knowledge_entries,
                meta_knowledge_entries,
                shared_entries,
                team_snapshot,
            )
            changed = True
        else:
            self.usage_summary = usage

        if (
            (self.stopping_mode == "pause" and self.workflow_state != WorkflowState.RUNNING)
            or (
                self.stopping_mode == "finish"
                and (self.task_stop is not None or self.workflow_state == WorkflowState.COMPLETED)
            )
        ):
            self.stopping_mode = None
            changed = True

        if changed or (self.selected is None and (self.items or self.report_paths)):
            self.redraw()
        await self.sync_sidebar_resume_metadata()
        if self.details_visible:
            await self.details.refresh_file()

    def poll_disk_snapshot(
        self,
    ) -> tuple[
        bool,
        list[Path],
        str,
        TaskBudgets,
        TaskStop | None,
        dict[str, object] | None,
        bool,
        SessionUsageSummary,
        list[KnowledgeEntry],
        list[KnowledgeEntry],
        list[SharedDocEntry],
        AgentTeamSnapshot,
    ]:
        """Execute all synchronous session disk reads inside a single background thread."""
        changed = bool(next(self.pool_changes, False))
        if changed:
            self.items, self.session_progress = self.pool.read_progress()
            baseline_index, groups = group_measurements(self.items)
            self.comparable_groups = comparable_groups(self.items, groups)
            self.baselines = {
                key: baseline
                for key, observations in groups.items()
                if (baseline := comparison_baseline(observations, baseline_index)) is not None
            }

        paths = self.watchdog_reports.list()
        task_goal, task_budgets = self.read_task_metadata()
        task_stop = read_task_stop(self.session_directory)
        workflow = WorkflowRunner.read_workflow_session(self.session_directory)
        has_report = self.task_report_path.is_file()
        knowledge_entries = self.knowledge_base.list_session(KNOWLEDGE_KIND)
        meta_knowledge_entries = self.knowledge_base.list_session(META_KNOWLEDGE_KIND)
        shared_entries = self.shared_docs.list_entries()
        team_snapshot = self.read_team_snapshot(len(paths))

        raw_state = None if workflow is None else str(workflow.get("state", WorkflowState.UNKNOWN))
        state_changed = raw_state != (
            None if self.workflow_state is None else self.workflow_state.value
        )
        scan_usage = changed or state_changed or (self.usage_poll_tick % 3 == 0)
        self.usage_poll_tick += 1
        usage = (
            collect_session_usage(self.session_directory, items=self.items)
            if scan_usage
            else self.usage_summary
        )
        return (
            changed,
            paths,
            task_goal,
            task_budgets,
            task_stop,
            workflow,
            has_report,
            usage,
            knowledge_entries,
            meta_knowledge_entries,
            shared_entries,
            team_snapshot,
        )

    def read_team_snapshot(self, watchdog_count: int) -> AgentTeamSnapshot:
        """Read `runtime/agent_states.json` + `checkpoint.json` + pool into `AgentTeamSnapshot`."""
        states_sig = file_stat_signature(self.agent_states_path)
        ckpt_sig = file_stat_signature(self.checkpoint_path)
        items_sig = tuple(
            (it.exploration_id, it.status, it.workgroup_name, it.experimenter_name)
            for it in self.items
        )
        slots_sig = self.session_progress.explorer_slots
        combined_sig = (states_sig, ckpt_sig, watchdog_count, items_sig, slots_sig)
        if combined_sig == self.team_state_sig:
            return self.team_snapshot
        raw_states = None
        if states_sig is not None:
            try:
                raw_states = json.loads(self.agent_states_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                raw_states = None
        raw_ckpt = None
        if ckpt_sig is not None:
            try:
                raw_ckpt = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                raw_ckpt = None
        self.team_state_sig = combined_sig
        return build_agent_team_snapshot(
            raw_states,
            raw_ckpt,
            items=self.items,
            explorer_slots=slots_sig,
            watchdog_review_count=watchdog_count,
        )

    def read_task_metadata(self) -> tuple[str, TaskBudgets]:
        """Read the latest accepted task goal and budgets from `revision_<N>.json` or `report.md`."""
        revision_number = 1
        latest_revision: Path | None = None
        while (candidate := self.task_dir / f"revision_{revision_number}.json").is_file():
            latest_revision = candidate
            revision_number += 1
        if latest_revision is not None:
            sig = file_stat_signature(latest_revision)
            if sig is not None and (latest_revision, *sig) == self.task_goal_sig:
                return (self.task_goal, self.task_budgets)
            try:
                payload = json.loads(latest_revision.read_text(encoding="utf-8"))
                goal = str(payload.get("goal") or "").strip()
                raw_constraints = payload.get("constraints")
                constraints = raw_constraints if isinstance(raw_constraints, dict) else {}
                raw_time = constraints.get("time_budget")
                raw_tokens = constraints.get("token_budget")
                raw_cost = constraints.get("cost_budget")
                budgets = TaskBudgets(
                    time_budget=(
                        float(raw_time)
                        if isinstance(raw_time, (int, float))
                        and not isinstance(raw_time, bool)
                        and raw_time > 0
                        else None
                    ),
                    token_budget=(
                        int(raw_tokens)
                        if isinstance(raw_tokens, int)
                        and not isinstance(raw_tokens, bool)
                        and raw_tokens > 0
                        else None
                    ),
                    cost_budget=(
                        float(raw_cost)
                        if isinstance(raw_cost, (int, float))
                        and not isinstance(raw_cost, bool)
                        and raw_cost > 0
                        else None
                    ),
                )
                if sig is not None:
                    self.task_goal_sig = (latest_revision, *sig)
                return (goal, budgets)
            except (OSError, UnicodeError, json.JSONDecodeError):
                return (self.task_goal, self.task_budgets)

        sig = file_stat_signature(self.task_report_path)
        if sig is None:
            self.task_goal_sig = None
            return ("", TaskBudgets())
        if (self.task_report_path, *sig) == self.task_goal_sig:
            return (self.task_goal, self.task_budgets)
        try:
            report_text = self.task_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return (self.task_goal, self.task_budgets)
        self.task_goal_sig = (self.task_report_path, *sig)
        return (extract_goal_from_report_markdown(report_text), TaskBudgets())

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
            self.details.reset_node_state()
        self.selected = selection
        has_graph_nodes = bool(visible or self.report_paths)
        has_team_nodes = bool(
            self.team_snapshot.members or self.team_snapshot.pending_explorer_slots > 0
        )
        if not self.user_selected_graph_tab:
            self.active_graph_mode = (
                "team" if (not has_graph_nodes and has_team_nodes) else "lineage"
            )
        target_graph_tab = (
            "team-graph-tab" if self.active_graph_mode == "team" else "lineage-graph-tab"
        )
        graph_tabs = self.query_one("#graph-tabs", Tabs)
        if graph_tabs.active != target_graph_tab:
            with graph_tabs.prevent(Tabs.TabActivated):
                graph_tabs.active = target_graph_tab

        self.graph.show_items(self.items, selection, hidden, self.report_paths)
        self.team_graph.show_team(
            self.team_snapshot,
            live=self.show_live_progress,
            completed=self.workflow_state == WorkflowState.COMPLETED,
        )
        self.sync_upper_graph_visibility(has_graph_nodes=has_graph_nodes, has_team_nodes=has_team_nodes)
        self.details.sync_tabs_for_selection(node_clicked=node_clicked)
        self.apply_split()
        self.details.show_selection()

    def sync_upper_graph_visibility(
        self,
        *,
        has_graph_nodes: bool,
        has_team_nodes: bool,
    ) -> None:
        """Toggle visibility and animations between `ExplorationGraph`, `AgentTeamGraph`, and `#empty`."""
        empty = self.query_one("#empty", Static)
        if self.active_graph_mode == "team":
            self.graph.display = False
            self.team_graph.display = has_team_nodes
            empty.display = not has_team_nodes
            if not has_team_nodes:
                empty.update(self.empty_message())
        else:
            self.team_graph.display = False
            self.graph.display = has_graph_nodes
            empty.display = not has_graph_nodes
            if not has_graph_nodes:
                empty.update(self.empty_message())
        self.graph.sync_animation_timer()
        self.team_graph.sync_animation_timer()
        self.sync_graph_zoom_controls()

    def action_zoom_graph(self, step: int) -> None:
        """Rescale the lineage graph and retain the selected node."""
        if not self.graph.display:
            return
        self.graph.focus()
        if self.graph.change_zoom(step):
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
        zoom_reset.label = f"{self.graph.zoom_percent}%"
        zoom_out.tooltip = self.tr("Zoom out (-)")
        zoom_reset.tooltip = self.tr("Reset zoom (0)")
        zoom_in.tooltip = self.tr("Zoom in (+)")

    @on(Tabs.TabActivated, "#graph-tabs")
    def on_graph_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch upper canvas between `Lineage` and `Agent team` when `#graph-tabs` is clicked."""
        event.stop()
        if not self.graph_tabs_ready or event.tab.id is None:
            return
        self.user_selected_graph_tab = True
        self.active_graph_mode = "team" if event.tab.id == "team-graph-tab" else "lineage"
        hidden = {
            item.exploration_id
            for item in self.items
            if self.display_status(item) == self.hidden_status
        }
        has_graph_nodes = bool(
            any(item.exploration_id not in hidden for item in self.items) or self.report_paths
        )
        has_team_nodes = bool(
            self.team_snapshot.members or self.team_snapshot.pending_explorer_slots > 0
        )
        self.sync_upper_graph_visibility(
            has_graph_nodes=has_graph_nodes, has_team_nodes=has_team_nodes
        )
        self.apply_split()

    async def select_node(self, selection: GraphNode) -> None:
        """Select a graph node in O(1) without recomputing DAG layout or recomposing footer keys."""
        node_changed = not nodes_equal(selection, self.selected)
        leaving_session_tab = self.details.tab in SESSION_TABS
        if node_changed:
            self.details.reset_node_state()
        self.selected = selection
        self.graph.update_selection(selection)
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

    def action_toggle_spec(self) -> None:
        """Expand or collapse the experiment-request section inside `ProgressDetails`."""
        self.details.spec_expanded = not self.details.spec_expanded
        self.details.show_selection()

    def action_toggle_commands(self) -> None:
        """Expand or collapse the Experimenter's executed commands inside `ProgressDetails`."""
        self.details.commands_expanded = not self.details.commands_expanded
        self.details.show_selection()

    def action_toggle_controls(self) -> None:
        """Expand or collapse measured parent control baselines inside `ProgressDetails`."""
        self.details.controls_expanded = not self.details.controls_expanded
        self.details.show_selection()

    async def action_toggle_record(self) -> None:
        """Expand or collapse the node's detailed `record.md` engineering notes inside `ProgressDetails`."""
        self.details.record_expanded = not self.details.record_expanded
        self.details.show_selection()
        if self.details.record_expanded:
            await self.details.refresh_file()

    async def action_toggle_knowledge_entry(self, entry_key: str) -> None:
        """Expand or collapse one session knowledge or meta-knowledge article inside `ProgressDetails`."""
        if entry_key in self.details.expanded_knowledge_keys:
            self.details.expanded_knowledge_keys.remove(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_knowledge_keys.add(entry_key)
        self.details.show_selection()
        await self.details.refresh_file()

    async def action_toggle_shared_entry(self, entry_key: str) -> None:
        """Expand or collapse one shared profile, runbook, or benchmark script inside `ProgressDetails`."""
        if entry_key in self.details.expanded_shared_keys:
            self.details.expanded_shared_keys.remove(entry_key)
            self.details.show_selection()
            return
        self.details.expanded_shared_keys.add(entry_key)
        self.details.show_selection()
        await self.details.refresh_file()

    def action_toggle_members(self) -> None:
        """Expand or collapse per-member token/cost breakdown rows inside `Cost & usage`."""
        self.details.members_expanded = not self.details.members_expanded
        self.details.show_selection()

    def action_toggle_goal(self) -> None:
        """Expand or collapse long task goal descriptions inside `Overview`."""
        self.details.goal_expanded = not self.details.goal_expanded
        self.details.show_selection()

    def action_toggle_experiment_result(self) -> None:
        """Expand or collapse lengthy Markdown experiment notes inside `Experiments`."""
        self.details.result_expanded = not self.details.result_expanded
        self.details.show_selection()

    async def action_jump_to_node(
        self,
        exploration_id: str,
        target_tab: str = "proposal-tab",
    ) -> None:
        """Select `exploration_id` in the DAG and open `target_tab` when clicked from `Overview`."""
        target = next(
            (item for item in self.items if item.exploration_id == exploration_id),
            None,
        )
        if target is None:
            return
        if self.display_status(target) == self.hidden_status:
            self.hidden_status = None
            self.redraw(target, node_clicked=True)
        if target.exploration_id is not None and self.active_graph_mode != "lineage":
            self.user_selected_graph_tab = True
            self.active_graph_mode = "lineage"
            self.redraw(target, node_clicked=True)
        self.details.node_tab = target_tab
        await self.select_node(target)

    async def action_show_cost(self) -> None:
        """Open the session-wide `Cost & usage` tab (`C` shortcut or `#session-cost` click)."""
        self.details.tab = "cost-tab"
        self.details.pinned_session_tab = True
        self.apply_split()
        self.details.show_selection()
        if not self.details_visible:
            await self.action_toggle_details()

    # -------------------------------------------------------------------------
    # Single-row status + filter masthead, blocker diagnostics, and filtering
    # -------------------------------------------------------------------------

    @property
    def show_live_progress(self) -> bool:
        """Return `True` while the workflow is still running without a recorded `TaskStop`."""
        return self.task_stop is None and self.workflow_state in (None, WorkflowState.RUNNING)

    @property
    def can_resume_session(self) -> bool:
        """Return `True` whenever the session is stopped, completed, failed, or interrupted."""
        return self.workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def can_pause_session(self) -> bool:
        """Return `True` while a live workflow is actively running and can be paused."""
        return self.workflow_state == WorkflowState.RUNNING and self.task_stop is None

    @property
    def can_finish_session(self) -> bool:
        """Return `True` when the task has not been terminated or completed yet."""
        return self.task_stop is None and self.workflow_state in {
            WorkflowState.RUNNING,
            WorkflowState.STOPPED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    def sidebar_workflow_status(self) -> str:
        """Return the canonical workflow lifecycle token displayed in the left terminal sidebar."""
        if self.task_stop is not None:
            if self.task_stop.cause == "deadline":
                return "stopped_deadline"
            if self.task_stop.cause == "budget":
                return "stopped_budget"
            if self.task_stop.cause == "condition":
                return "stopped_condition"
            return "stopped"
        if self.workflow_state == WorkflowState.RUNNING:
            return "running"
        if self.workflow_state == WorkflowState.STOPPED:
            return "paused"
        if self.workflow_state == WorkflowState.COMPLETED:
            return "completed"
        if self.workflow_state == WorkflowState.FAILED:
            return "failed"
        if self.workflow_state == WorkflowState.INTERRUPTED:
            return "interrupted"
        return ""

    async def sync_sidebar_resume_metadata(self) -> None:
        """Publish workflow status and `can_resume/pause/finish` tokens for the left terminal sidebar."""
        can_resume = self.can_resume_session and not self.resuming_session and self.stopping_mode is None
        can_pause = self.can_pause_session and self.stopping_mode is None
        can_finish = self.can_finish_session and not self.resuming_session and self.stopping_mode is None
        workflow_status = self.sidebar_workflow_status()
        controls = (can_resume, can_pause, can_finish, workflow_status)
        if controls == self.published_controls:
            return
        herdr_session = os.environ.get("HERDR_SESSION") or self.session_directory.name
        herdr_pane = os.environ.get("HERDR_PANE_ID")
        if not herdr_pane or not inside_fore_rsi_pane():
            return
        try:
            await report_terminal_metadata(
                herdr_session,
                "pane",
                herdr_pane,
                {
                    "fore_rsi_view": "progress",
                    "fore_rsi_session_dir": str(self.session_directory),
                    "fore_rsi_workflow_status": workflow_status,
                    "fore_rsi_can_resume": "1" if can_resume else "0",
                    "fore_rsi_can_pause": "1" if can_pause else "0",
                    "fore_rsi_can_finish": "1" if can_finish else "0",
                },
            )
            self.published_controls = controls
        except (OSError, subprocess.CalledProcessError) as error:
            logger.debug("Skipping sidebar resume metadata sync: {}", error)

    async def watch_sidebar_resume_request(self) -> None:
        """Fulfill sidebar `resume.request` triggers when no standby workflow host is alive."""
        if not self.can_resume_session or self.standby_live or self.resuming_session:
            return
        request = WorkflowRunner.resume_request_path(self.session_directory)
        if not request.is_file():
            return
        request.unlink(missing_ok=True)
        await self.action_resume_session()

    async def watch_sidebar_stop_request(self) -> None:
        """Fulfill sidebar `finish` triggers on paused sessions when no workflow host is alive."""
        if self.standby_live or self.workflow_state == WorkflowState.RUNNING or self.stopping_mode is not None:
            return
        request = WorkflowRunner.stop_request_path(self.session_directory)
        if not request.is_file():
            return
        try:
            mode = request.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            mode = ""
        finally:
            request.unlink(missing_ok=True)
        if mode == "finish" and self.can_finish_session:
            await self.execute_terminate_session()

    async def execute_terminate_session(self) -> None:
        """Execute confirmed task termination requested from the left terminal sidebar."""
        self.stopping_mode = "finish"
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Terminating task…"))
        try:
            if self.workflow_state == WorkflowState.RUNNING or self.standby_live:
                write_private_text(
                    WorkflowRunner.stop_request_path(self.session_directory), "finish\n"
                )
            else:
                from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow

                await asyncio.to_thread(
                    DefaultWorkflow.finalize_paused_session_stop,
                    self.session_directory,
                    "Stopped from UI",
                )
            self.set_timer(0.3, self.refresh_items)
        except Exception as exc:  # noqa: BLE001
            self.stopping_mode = None
            await self.sync_sidebar_resume_metadata()
            self.notify(str(exc), severity="error")

    async def action_resume_session(self) -> None:
        """Trigger workflow resumption requested from the left terminal sidebar."""
        if not self.can_resume_session or self.resuming_session or self.stopping_mode is not None:
            return
        self.resuming_session = True
        await self.sync_sidebar_resume_metadata()
        self.notify(self.tr("Resuming workflow…"))
        try:
            if self.standby_live:
                write_private_text(
                    WorkflowRunner.resume_request_path(self.session_directory), "resume\n"
                )
                self.set_timer(0.3, self.refresh_items)
                return

            from fore_rsi.cli.parser import parse_args
            from fore_rsi.sessions.host import start_interactive_host
            from fore_rsi.sessions.manager import session_startup

            session_name = self.session_directory.name
            workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or "w1"
            output_dir = self.session_directory.parent
            host_args = ["--session", session_name, "--output-dir", str(output_dir)]
            config = parse_args(["resume", *host_args])
            config.output_dir = output_dir
            record = WorkflowRunner.session_record_path(output_dir, session_name)
            with session_startup(session_name):
                current = WorkflowRunner.read_workflow_session(self.session_directory)
                if current is not None and current.get("state") == WorkflowState.RUNNING.value:
                    self.set_timer(0.1, self.refresh_items)
                    return
                if current is not None and current.get("standby_live"):
                    write_private_text(
                        WorkflowRunner.resume_request_path(self.session_directory), "resume\n"
                    )
                    self.set_timer(0.3, self.refresh_items)
                    return
                await start_interactive_host(
                    config,
                    record,
                    workspace_id,
                    host_args,
                    mode="resume",
                )
            self.set_timer(0.3, self.refresh_items)
        except Exception as exc:  # noqa: BLE001
            self.notify(str(exc), severity="error")
        finally:
            self.resuming_session = False
            await self.sync_sidebar_resume_metadata()

    def show_session_status(self) -> None:
        """Render active Explorer slots, experiment blockers, and status filters on one row."""
        status = self.query_one("#session-status", Static)
        segments: list[Text] = []
        details: list[str] = []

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
            segments.append(Text.assemble((title + ": ", f"bold {COLOR_LAVENDER}"), short_reason))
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
        self.update_cost_badge()

    def update_cost_badge(self) -> None:
        """Render the right-aligned clickable `#session-cost` summary in `#masthead`."""
        badge_widget = self.query_one("#session-cost", Static)
        tot = self.usage_summary.total
        budgets = self.task_budgets
        has_token_or_cost_cap = (
            budgets.cost_budget is not None or budgets.token_budget is not None
        )
        if (
            tot.total_tokens <= 0
            and self.usage_summary.experiment_seconds <= 0
            and not has_token_or_cost_cap
        ):
            badge_widget.display = False
            return
        badge_widget.display = True
        click = {"@click": "app.show_cost"}
        badge = Text(no_wrap=True)
        if tot.total_tokens > 0 or has_token_or_cost_cap:
            show_cost = tot.has_cost or budgets.cost_budget is not None
            if show_cost:
                cost_str = format_usd(tot.cost_usd, partial=bool(self.usage_summary.unpriced_models))
                badge.append(cost_str, Style(color=COLOR_GREEN, bold=True, meta=click))
                if budgets.cost_budget is not None:
                    badge.append(
                        f" / {format_usd(budgets.cost_budget)}",
                        Style(dim=True, meta=click),
                    )
                if tot.total_tokens > 0 or budgets.token_budget is not None:
                    badge.append(" · ", Style(dim=True, meta=click))
            if tot.total_tokens > 0 or budgets.token_budget is not None:
                tok_text = format_token_count(tot.total_tokens)
                if budgets.token_budget is not None:
                    tok_text = f"{tok_text} / {format_token_count(budgets.token_budget)}"
                tok_label = self.tr("{tokens} tok").format(tokens=tok_text)
                badge.append(
                    tok_label,
                    Style(
                        color=None if show_cost else COLOR_SKY,
                        bold=not show_cost,
                        meta=click,
                    ),
                )
            if tot.cache_hit_rate is not None and tot.cache_read_tokens > 0:
                badge.append(
                    f" ({tot.cache_hit_rate * 100:.0f}% {self.tr('cache')})",
                    Style(dim=True, meta=click),
                )
        else:
            badge.append(
                f"{self.tr('Experiment compute')} {format_seconds(self.usage_summary.experiment_seconds)}",
                Style(color=COLOR_AMBER, meta=click),
            )
        badge_widget.update(badge)

        tooltip_lines = [self.tr("Click for cost & usage details")]
        if self.usage_summary.by_role:
            role_parts = ", ".join(
                f"{role} {format_token_count(u.total_tokens)}"
                + (
                    f" ({format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)})"
                    if u.has_cost
                    else ""
                )
                for role, u in self.usage_summary.by_role.items()
            )
            tooltip_lines.append(role_parts)
        badge_widget.tooltip = Text("\n".join(tooltip_lines))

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
        show_details = self.details_visible
        available = max(0, panels.content_size.height - 1)
        if not available:
            return
        if show_details:
            minimum = min(4, available // 2)
            upper = max(minimum, min(available - minimum, round(available * self.split_ratio)))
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

    def resize_panels(self, screen_y: int) -> None:
        """Recompute `self.split_ratio` from a mouse-drag `screen_y` coordinate on `ProgressDivider`."""
        if not self.details_visible:
            return
        panels = self.query_one("#progress-panels")
        available = max(1, panels.content_size.height - 1)
        minimum = min(6, available // 2)
        upper = max(minimum, min(available - minimum, screen_y - panels.content_region.y))
        self.user_resized_split = True
        self.split_ratio = upper / available
        self.apply_split()

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        """Collapse or expand the lower `#details` pane via the divider button."""
        self.details_visible = not self.details_visible
        button = self.query_one("#toggle-details", Button)
        button.label = "─▼─" if self.details_visible else "─▲─"
        self.query_one("#divider-end", Static).update("┤" if self.details_visible else "┘")
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            self.graph.focus()

    def apply_language(self, language: UiLanguage) -> None:
        """Update all static headings and tab titles to `language`."""
        self.language = language
        self.query_one("#empty", Static).update(self.empty_message())
        for tab_id, label in (
            ("lineage-graph-tab", "Lineage"),
            ("team-graph-tab", "Agent team"),
            ("overview-tab", "Overview"),
            ("cost-tab", "Cost & usage"),
            ("shared-tab", "Message space"),
            ("knowledge-tab", "Task knowledge"),
            ("proposal-tab", "Proposal"),
            ("experiment", "Experiments"),
            ("watchdog-tab", "Watchdog report"),
        ):
            self.query_one(f"#{tab_id}", Tab).label = self.tr(label)
        self.redraw()

    def empty_message(self) -> str:
        """Return the localized placeholder shown in `#empty` when no graph nodes are visible."""
        if self.items and self.hidden_status:
            return self.tr(
                "All explorations are hidden by the active status filter (click the filter dot above to show)"
            )
        if self.show_live_progress and not self.items and not self.hidden_status:
            if (
                not self.task_goal
                and not self.has_task_report
                and self.session_progress.explorer_slots is None
            ):
                return self.tr("Coordinator is parsing the task and starting the team…")
            return self.tr(
                "Seed team is studying the codebase and environment to register baseline #0…"
            )
        return self.tr("No explorations to display")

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


def file_stat_signature(path: Path | None) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def extract_goal_from_report_markdown(markdown_text: str) -> str:
    """Extract the `## Goal` / `## 优化目标` section body from a standalone `report.md`."""
    in_goal = False
    collected: list[str] = []
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped in ("## Goal", "## 优化目标"):
            in_goal = True
            continue
        if in_goal:
            if stripped.startswith("## "):
                break
            collected.append(line)
    return "\n".join(collected).strip()
