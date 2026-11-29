# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explore a session’s exploration lineage and the publication history of its Watchdog reports."""

import asyncio
import os
from pathlib import Path
from typing import ClassVar

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, OptionList, Static, Tab, Tabs
from textual.widgets.option_list import Option

from fore_rsi.config import (
    UiLanguage,
    read_ui_language,
    ui_language_path,
    write_ui_language,
)
from fore_rsi.rsi_workflows.default.agents.watchdog.reports import WatchdogReports
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    SessionProgress,
)
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.task import TaskStop, read_task_stop
from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

from .details import ProgressDetails
from .exploration_graph import STATUS_STYLES, DisplayStatus, ExplorationGraph

LANGUAGE_BUTTON_LABELS = {"en": "中文", "zh": "English"}
WORKFLOW_STATUS_LABELS = {
    WorkflowState.COMPLETED: "工作流已完成",
    WorkflowState.STOPPED: "工作流已停止",
    WorkflowState.FAILED: "工作流失败",
    WorkflowState.INTERRUPTED: "工作流已中断",
    WorkflowState.UNKNOWN: "工作流状态未知",
}

TRANSLATIONS = {
    "ForeRSI / 工作进展": "ForeRSI / Work progress",
    "暂无可显示的探索节点": "No explorations to display",
    "探索图": "Explorations",
    "巡查报告": "Watchdog reports",
    "无法读取文件": "Cannot read file",
    "正在读取报告…": "Loading report…",
    "概览": "Overview",
    "实验": "Experiments",
    "探索记录": "Exploration log",
    "父节点": "Parents",
    "实验结果": "Experiment result",
    "任务版本": "Task revision",
    "代码工作区": "Code workspace",
    "已停止": "Stopped",
    "任务已停止": "Task stopped",
    "时间预算已用完": "Time budget exhausted",
    "已满足停止条件": "Stop condition met",
    "工作流已完成": "Workflow completed",
    "工作流已停止": "Workflow stopped",
    "工作流失败": "Workflow failed",
    "工作流已中断": "Workflow interrupted",
    "工作流状态未知": "Workflow state unknown",
    "分支停止原因": "Branch stop reason",
    "探索组": "Exploration groups",
    "已暂停": "Paused",
    "实验团队受阻": "Experiment team blocked",
    "资源分配失败。请让协调者重新提交任务以重试。": "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.",
    "实验资源清理尚未确认。": "Experiment cleanup is unconfirmed.",
    "请核实清理后通知协调者。": "Verify cleanup and notify the Coordinator.",
    "请核实作业是否结束、资源是否释放。": "Check that jobs stopped and resources were released.",
    "暂无实验结果": "No experiment result yet",
    "暂无探索记录": "No exploration log yet",
    "外部引用": "External reference",
    "收起详情（D）": "Collapse details (D)",
    "展开详情（D）": "Expand details (D)",
    "切换语言": "Switch language",
    "无法保存界面语言": "Cannot save interface language",
    "切换过滤": "Toggle filter",
    "收起/展开详情": "Toggle details",
    "查看详情": "View details",
    "退出": "Quit",
    **{
        label: status.replace("_", " ").capitalize()
        for status, (label, _) in STATUS_STYLES.items()
    },
}


class ProgressDivider(Static):
    """Capture the mouse while resizing the graph and detail panels."""

    ALLOW_SELECT = False

    def __init__(self) -> None:
        super().__init__(id="resize-handle")
        self.dragging = False

    def render(self) -> Text:
        return Text("─" * self.size.width)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1:
            self.dragging = True
            self.capture_mouse()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self.dragging:
            self.app.resize_panels(event.screen_offset.y)
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self.dragging:
            self.dragging = False
            self.app.resize_panels(event.screen_offset.y)
            self.release_mouse()
            event.stop()


class ProgressPanels(Vertical):
    def on_resize(self) -> None:
        self.app.apply_split()


class ProgressFooter(Footer):
    def compose(self) -> ComposeResult:
        for key in super().compose():
            key.description = self.app.tr(key.description)
            if key.tooltip:
                key.tooltip = self.app.tr(str(key.tooltip))
            yield key


class WorkProgressApp(App[None]):
    """Select a node in either graph to read its session-local evidence."""

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        ("f", "filter", "切换过滤"),
        ("d", "toggle_details", "收起/展开详情"),
        ("q", "quit", "退出"),
        Binding("escape", "quit", show=False),
    ]

    CSS = """
    Screen { background: $background; color: $text; }
    #masthead { height: 1; padding: 0 1; }
    #brand { width: 1fr; text-style: bold; }
    #session-status { height: auto; padding: 0 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #toggle-language, #toggle-details { height: 1; border: none; background: $background; color: $primary; }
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

    def __init__(self, session_directory: Path, *, embedded: bool = False) -> None:
        # ANSI surfaces use the terminal's actual foreground and background in both light and dark profiles.
        super().__init__(
            ansi_color=True if not os.environ.get("TEXTUAL_THEME") else None
        )
        if not os.environ.get("TEXTUAL_THEME"):
            self.theme = "ansi-dark"
        self.session_directory = session_directory
        self.pool = ExplorationPool(session_directory, read_only=True)
        self.pool_changes = self.pool.changes()
        self.session_progress = SessionProgress()
        self.task_stop: TaskStop | None = None
        self.workflow_state: WorkflowState | None = None
        self.watchdog_reports = WatchdogReports(session_directory)
        self.report_paths: list[Path] = []
        self.language_path = ui_language_path()
        self.language = read_ui_language(self.language_path)
        self.embedded = embedded
        self.last_filter = "retired"
        self.hidden_status = None
        self.items: list[ExplorationItem] = []
        self.selected: ExplorationItem | Path | None = None
        self.details_visible = True
        self.split_ratio = 0.5

    def tr(self, text: str) -> str:
        return TRANSLATIONS.get(text, text) if self.language == "en" else text

    def compose(self) -> ComposeResult:
        with Horizontal(id="masthead"):
            yield Static(self.tr("ForeRSI / 工作进展"), id="brand")
            yield Button(
                LANGUAGE_BUTTON_LABELS[self.language],
                id="toggle-language",
                tooltip=self.tr("切换语言"),
            )
        yield Static(id="session-status", markup=False)
        with ProgressPanels(id="progress-panels"):
            with Horizontal(id="graphs"):
                with Vertical(id="lineage"):
                    yield Static(self.tr("探索图"), id="explorations-title")
                    legend = Static(self.legend(), id="legend")
                    # Preserve the status filter actions without automatic link styling.
                    legend.auto_links = False
                    yield legend
                    yield Static(self.tr("暂无可显示的探索节点"), id="empty")
                    yield ExplorationGraph()
                with Vertical(id="report-history"):
                    yield Static(self.tr("巡查报告"), id="reports-title")
                    yield OptionList(id="report-chain", compact=True)
            with Horizontal(id="panel-divider"):
                yield ProgressDivider()
                yield Button(
                    "─▼─", id="toggle-details", tooltip=self.tr("收起详情（D）")
                )
                yield Static("┤", id="divider-end")
            yield ProgressDetails()
        yield ProgressFooter()

    @on(Button.Pressed, "#toggle-language")
    def action_toggle_language(self) -> None:
        """Save the displayed choice before changing the viewer and native sidebar."""
        language = "en" if self.language == "zh" else "zh"
        try:
            write_ui_language(self.language_path, language)
        except OSError as exc:
            self.notify(f"{self.tr('无法保存界面语言')}: {exc}", severity="error")
            return
        self.apply_language(language)

    def apply_language(self, language: UiLanguage) -> None:
        """Translate the mounted widgets without replacing the selected graph or detail tab."""
        self.language = language
        button = self.query_one("#toggle-language", Button)
        button.label = LANGUAGE_BUTTON_LABELS[language]
        button.tooltip = self.tr("切换语言")
        self.query_one("#brand", Static).update(self.tr("ForeRSI / 工作进展"))
        self.query_one("#explorations-title", Static).update(self.tr("探索图"))
        self.query_one("#reports-title", Static).update(self.tr("巡查报告"))
        self.query_one("#empty", Static).update(self.tr("暂无可显示的探索节点"))
        for tab_id, label in (
            ("overview-tab", "概览"),
            ("experiment", "实验"),
            ("record", "探索记录"),
        ):
            self.query_one(f"#{tab_id}", Tab).label = self.tr(label)
        self.query_one("#toggle-details", Button).tooltip = self.tr(
            "收起详情（D）" if self.details_visible else "展开详情（D）"
        )
        self.redraw()
        self.query_one(ProgressFooter).refresh(recompose=True)

    async def on_mount(self) -> None:
        self.graph = self.query_one(ExplorationGraph)
        self.report_chain = self.query_one("#report-chain", OptionList)
        self.details = self.query_one(ProgressDetails)
        await self.refresh_items()
        if self.selected is not None:
            (
                self.report_chain if isinstance(self.selected, Path) else self.graph
            ).focus()
        self.set_interval(3, self.refresh_items)
        self.call_after_refresh(self.apply_split)

    def on_unmount(self) -> None:
        """Release the viewer's SQLite change observer."""
        self.pool_changes.close()

    def apply_split(self) -> None:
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
            upper = max(
                minimum, min(available - minimum, round(available * self.split_ratio))
            )
            graphs.styles.height = upper
            details.styles.height = available - upper
        else:
            graphs.styles.height = available

    def resize_panels(self, screen_y: int) -> None:
        if self.details_visible:
            panels = self.query_one("#progress-panels")
            available = max(1, panels.content_size.height - 1)
            minimum = min(6, available // 2)
            upper = max(
                minimum, min(available - minimum, screen_y - panels.content_region.y)
            )
            self.split_ratio = upper / available
            self.apply_split()

    @on(Button.Pressed, "#toggle-details")
    async def action_toggle_details(self) -> None:
        """Reopen the selected node with its latest notes, or return focus to its graph."""
        self.details_visible = not self.details_visible
        button = self.query_one("#toggle-details", Button)
        button.label = "─▼─" if self.details_visible else "─▲─"
        button.tooltip = self.tr(
            "收起详情（D）" if self.details_visible else "展开详情（D）"
        )
        self.query_one("#divider-end", Static).update(
            "┤" if self.details_visible else "┘"
        )
        self.query_one(ProgressDivider).disabled = not self.details_visible
        self.apply_split()
        if self.details_visible:
            await self.details.refresh_file()
        else:
            (
                self.report_chain if isinstance(self.selected, Path) else self.graph
            ).focus()

    async def refresh_items(self) -> None:
        """Refresh the histories and shared language without stealing the current selection."""
        language = read_ui_language(self.language_path)
        if language != self.language:
            self.apply_language(language)
        changed = next(self.pool_changes)
        if changed:
            self.items, self.session_progress = await asyncio.to_thread(self.pool.read_progress)
        paths, task_stop, workflow = await asyncio.gather(
            asyncio.to_thread(self.watchdog_reports.list),
            asyncio.to_thread(read_task_stop, self.session_directory),
            asyncio.to_thread(WorkflowRunner.read_workflow_session, self.session_directory),
        )
        state = None if workflow is None else WorkflowState(workflow.get("state", WorkflowState.UNKNOWN))
        if (task_stop, state) != (self.task_stop, self.workflow_state):
            self.task_stop, self.workflow_state = task_stop, state
            changed = True
        if paths != self.report_paths:
            # Textual provides cursor navigation, hit testing and scrolling. Each option is a node;
            # a fixed arrow before every node except the root connects them in publication order.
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

    @property
    def show_live_progress(self) -> bool:
        """Expose live scheduling only until a task stop or an inactive host is observed."""
        return self.task_stop is None and self.workflow_state in (None, WorkflowState.RUNNING)

    def show_session_status(self) -> None:
        """Keep task and team status visible above either graph, even before a node exists."""
        status = self.query_one("#session-status", Static)
        lines = []
        details = []
        if self.task_stop is not None:
            title = self.tr("任务已停止")
            cause = self.tr("时间预算已用完" if self.task_stop.cause == "deadline" else "已满足停止条件")
            lines.append(Text.assemble((title + ": ", "bold"), cause))
            details.append("\n\n".join(part for part in (self.task_stop.reason, self.task_stop.evidence) if part))
        elif self.workflow_state in WORKFLOW_STATUS_LABELS:
            lines.append(Text(self.tr(WORKFLOW_STATUS_LABELS[self.workflow_state]), style="bold"))
        if self.show_live_progress and (slots := self.session_progress.explorer_slots) is not None:
            active, quota = slots
            label = f"{self.tr('探索组')} {active}/{quota if quota != 'unlimited' else '∞'}"
            if quota == 0:
                label += f" · {self.tr('已暂停')}"
            lines.append(Text(label))
        if self.show_live_progress and self.session_progress.experiment_blocker:
            title = self.tr("实验团队受阻")
            reason = self.session_progress.experiment_blocker
            lines.append(Text.assemble((title + ": ", "bold magenta"), " ".join(reason.split())))
            details.append(f"{title}: {reason}")
        status.display = bool(lines)
        status.update(Text("\n").join(lines))
        status.tooltip = Text("\n\n".join(details)) if details else None

    def display_status(self, item: ExplorationItem) -> DisplayStatus:
        """Distinguish a reported hold from normal queueing, even for a measurement with earlier evidence."""
        return "blocked" if self.item_blocker(item) else item.status

    def item_blocker(self, item: ExplorationItem) -> str | None:
        """Explain only unresolved blocks recorded for this item or its exact measurement queue."""
        if item.cleanup_pending:
            action = ("请核实清理后通知协调者。" if self.show_live_progress and not item.branch_stop_reason
                      else "请核实作业是否结束、资源是否释放。")
            return f"{self.tr('实验资源清理尚未确认。')} {self.tr(action)}"
        if (item.status == "queued_for_experiment"
                and self.show_live_progress
                and item.exploration_id in self.session_progress.blocked_experiments):
            return self.tr("资源分配失败。请让协调者重新提交任务以重试。")
        return None

    def legend(self) -> Text:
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
            legend.append(
                " " + self.tr(label), Style(dim=hidden, strike=hidden, meta=click)
            )
        return legend

    async def action_filter(self, status: str | None = None) -> None:
        self.last_filter = status or self.last_filter
        self.hidden_status = (
            None if self.hidden_status == self.last_filter else self.last_filter
        )
        self.redraw()
        await self.details.refresh_file()

    def redraw(self, selection: ExplorationItem | Path | None = None) -> None:
        """Keep the selected node by ID or published path across filters, updates and translation."""
        self.show_session_status()
        hidden = {
            item.exploration_id for item in self.items if self.display_status(item) == self.hidden_status
        }
        visible = [item for item in self.items if item.exploration_id not in hidden]
        if selection is None:
            selection = self.selected
        if not isinstance(selection, Path) or selection not in self.report_paths:
            old_id = (
                selection.exploration_id
                if isinstance(selection, ExplorationItem)
                else None
            )
            selection = next((item for item in visible if item.exploration_id == old_id), None)
            if selection is None:
                selection = (
                    visible[0] if visible else next(iter(self.report_paths), None)
                )
        if selection != self.selected:
            self.details.file = None
            self.details.read_error = ""
        self.selected = selection
        selected_id = (
            selection.exploration_id if isinstance(selection, ExplorationItem) else None
        )
        self.graph.show_items(self.items, selected_id, hidden)
        self.graph.display = bool(visible)
        self.query_one("#empty").display = not visible
        self.query_one("#lineage").display = bool(self.items) or not self.report_paths
        self.query_one("#explorations-title").display = bool(self.report_paths)
        self.query_one("#report-history").display = bool(self.report_paths)
        with self.report_chain.prevent(OptionList.OptionHighlighted):
            self.report_chain.highlighted = (
                self.report_paths.index(selection)
                if isinstance(selection, Path)
                else None
            )
        legend = self.query_one("#legend", Static)
        legend.display = bool(self.items)
        legend.update(self.legend())
        self.apply_split()
        self.details.show_selection()

    async def on_exploration_graph_selected(
        self, event: ExplorationGraph.Selected
    ) -> None:
        """Open the selected exploration in the shared detail pane."""
        await self.select_node(event.item)

    @on(OptionList.OptionHighlighted, "#report-chain")
    @on(OptionList.OptionSelected, "#report-chain")
    async def select_report(self, event: OptionList.OptionMessage) -> None:
        """Show a report on click, Enter or keyboard cursor movement."""
        if (
            event.option_id is not None
            and (path := Path(event.option_id)) in self.report_paths
        ):
            await self.select_node(path)

    @on(events.DescendantFocus, "#report-chain")
    def focus_report_chain(self) -> None:
        """Let keyboard users enter the report chain at its first node."""
        if self.report_chain.highlighted is None:
            self.report_chain.action_first()

    async def select_node(self, selection: ExplorationItem | Path) -> None:
        """Reveal and read a user's choice without allowing a background refresh to move their cursor."""
        changed = selection != self.selected
        if changed:
            self.redraw(selection)
            self.query_one("#detail-scroll", VerticalScroll).scroll_home(animate=False)
        if not self.details_visible:
            await self.action_toggle_details()
        elif changed:
            await self.details.refresh_file()

    async def on_exploration_graph_inspect(self) -> None:
        """Enter the exploration tabs, including when arriving from the report chain by keyboard."""
        if not isinstance(self.selected, ExplorationItem):
            if not self.graph.node_regions:
                return
            await self.select_node(next(iter(self.graph.node_regions.values())))
        if not self.details_visible:
            await self.action_toggle_details()
        self.query_one("#detail-tabs", Tabs).focus()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if self.embedded and action in {"quit", "help_quit"}:
            return False
        return super().check_action(action, parameters)
