# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Detail pane rendering for the selected exploration node or Watchdog Markdown report."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static, Tab, Tabs

from fore_rsi.reporting import BASELINE_ID, comparison_key, improvement_percent

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem


class ProgressDetails(Vertical):
    """Render `Overview`, `Experiments`, and `Exploration log` tabs or a Watchdog report.

    Owned by `WorkProgressApp`. Synchronously formats in-memory `ExplorationItem` metadata in
    `show_selection()` while loading on-disk Markdown logs and Watchdog reports asynchronously via
    `refresh_file()` so UI navigation never blocks on filesystem I/O.
    """

    def __init__(self) -> None:
        """Initialize the detail container on the `Overview` tab with an empty file cache."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.file: tuple[Path, str] | None = None
        self.read_error = ""

    def compose(self) -> ComposeResult:
        """Mount the detail title/tabs bar above the scrollable `#body` container."""
        with Horizontal(id="detail-bar"):
            yield Static(id="detail-name", markup=False)
            yield Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Exploration log"), id="record"),
                id="detail-tabs",
            )
            yield Static(id="detail-parents", markup=False)
        with VerticalScroll(id="detail-scroll"):
            yield Static(id="body", markup=False)

    def show_selection(self) -> None:
        """Render `self.app.selected` into `#body` using current pool state and cached file text.

        Called by `WorkProgressApp.redraw()`, `on_tabs_tab_activated()`, and `refresh_file()`.
        Switches between single-pane Watchdog Markdown mode (`-report`) and three-tab exploration
        inspection mode (`Overview`, `Experiments`, `Exploration log`).
        """
        selected = self.app.selected
        is_report = isinstance(selected, Path)
        self.set_class(is_report, "-report")
        self.query_one(Tabs).display = not is_report
        parents = self.query_one("#detail-parents", Static)
        parents.display = not is_report
        title = self.query_one("#detail-name", Static)
        body = self.query_one("#body", Static)

        # Mode 1: Watchdog Markdown report selected from `#report-chain`.
        if is_report:
            number = self.app.report_paths.index(selected) + 1
            title.update(f"{self.app.tr('Watchdog report')} #{number}")
            content: Text | Markdown = Text(self.app.tr("Loading report…"))
            if self.read_error:
                content = Text(f"{self.app.tr('Cannot read file')}: {self.read_error}")
            elif self.file and self.file[0] == selected:
                content = Markdown(self.file[1])
            path = selected.relative_to(self.app.watchdog_reports.directory.parent)
            body.update(Group(Text(str(path), style="dim"), Text(), content))
            return

        # Mode 2: Exploration node selected from `ExplorationGraph`.
        item = selected
        title.update(f"#{item.exploration_id}  {item.name}" if item else "")
        parent_text = ""
        if item and item.parent_exploration_ids:
            parent_ids = ", ".join("#" + parent_id for parent_id in item.parent_exploration_ids)
            parent_text = f"{self.app.tr('Parents')} {parent_ids}"
        parents.update(parent_text)
        parents.tooltip = parent_text or None
        if item is None:
            body.update("")
            return

        revision = (
            f"v{item.task_revision_number}" if item.task_revision_number is not None else "—"
        )
        if self.tab == "experiment":
            report = Table(expand=True, border_style="dim", header_style="bold")
            report.add_column(self.app.tr("Reported outcome"))
            report.add_column(
                self.app.tr("Task revision"),
                width=13 if self.app.language == "en" else 10,
            )
            result = Text()
            if item.experiment_summary:
                result.append(item.experiment_summary + "\n", style="bold")
            result.append(item.experiment_result or self.app.tr("No experiment result yet"))
            report.add_row(result, revision)
            commands = Text("\n".join("$ " + command for command in item.experiment_commands))
            parts: list[Text | Group] = [Text(item.description)]
            if item.measurements:
                parts.append(self.measurements(item))
            body.update(Group(*parts, report, commands))
        elif self.tab == "record":
            content = Text()
            if self.read_error:
                content.append(f"{self.app.tr('Cannot read file')}: {self.read_error}")
            elif self.file:
                path, text = self.file
                content.append(str(path), "bold")
                content.append(
                    "\n\n" + (text if text.strip() else self.app.tr("No exploration log yet"))
                )
            body.update(content)
        else:
            content = Text(item.description)
            content.append(f"\n\n{self.app.tr('Task revision')}  {revision}")
            if item.code_workspace_path:
                content.append(f"\n{self.app.tr('Code workspace')}  {item.code_workspace_path}")
            if item.branch_stop_reason:
                content.append(
                    f"\n\n{self.app.tr('Branch stop reason')}: {item.branch_stop_reason}"
                )
            if blocker := self.app.item_blocker(item):
                content.append(f"\n\n{self.app.tr('Blocked')}: {blocker}")
            body.update(content)

    async def refresh_file(self) -> None:
        """Read the active Watchdog report or `Exploration log` file on a worker thread.

        Called by `WorkProgressApp.refresh_items()`, `select_node()`, `action_toggle_details()`,
        and `on_tabs_tab_activated()`. Discards stale reads if `self.app.selected` or `self.tab`
        changed while `read_document()` was running.
        """
        selected = self.app.selected
        if isinstance(selected, Path):
            path = selected
            directory: Path | None = self.app.watchdog_reports.directory
        elif selected and self.tab == "record":
            path = self.app.pool.exploration_record_path(
                selected.exploration_id, name=selected.name
            )
            directory = None
        else:
            return
        try:
            text = await asyncio.to_thread(read_document, path, directory)
            record, error = (path, text), ""
        except (OSError, UnicodeError) as exc:
            record, error = None, str(exc)
        if self.app.selected != selected or (
            not isinstance(selected, Path) and self.tab != "record"
        ):
            return
        if (self.file, self.read_error) != (record, error):
            self.file, self.read_error = record, error
            self.show_selection()

    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch active exploration tab, reset scroll position, and load `record` if selected."""
        self.tab = event.tab.id
        self.query_one(VerticalScroll).scroll_home(animate=False)
        self.show_selection()
        await self.refresh_file()

    def measurements(self, item: ExplorationItem) -> Group:
        """Build the Rich `Measurements` table comparing `item` against `#0` and parent controls."""
        table = Table(expand=True, border_style="dim", header_style="bold")
        table.add_column(self.app.tr("Measurements"), ratio=2)
        table.add_column(self.app.tr("Measured value"), justify="right")
        table.add_column(self.app.tr("Baseline #0"), justify="right")
        table.add_column(self.app.tr("Gain vs #0"), justify="right")
        controls = Text()
        for result in item.measurements:
            arrow = "↑" if result.direction == "higher" else "↓"
            label = f"{result.metric} ({result.unit}) {arrow}"
            status = {
                "failed": self.app.tr("Failed"),
                "reference": self.app.tr("Reference only"),
            }.get(result.status)
            value = "—" if result.value is None else str(result.value)
            if status:
                value = status if result.value is None else f"{value} ({status})"
            baseline = self.app.baselines.get(comparison_key(result))
            baseline_text = "—" if baseline is None else str(baseline.value)
            if baseline is not None and baseline.source.exploration_id != BASELINE_ID:
                source = self.app.tr("reported by #{source}").format(
                    source=baseline.source.exploration_id
                )
                baseline_text += f"\n({source})"
            gain = (
                None
                if item.exploration_id == BASELINE_ID
                else improvement_percent(result, baseline)
            )
            table.add_row(
                Text(f"{result.condition}\n{label}"),
                Text(value),
                Text(baseline_text),
                f"{gain:+.3g}%" if gain is not None else "—",
            )
            if result.parents:
                controls.append(f"\n{result.condition} · {label}\n")
                for parent in result.parents:
                    controls.append(
                        f"  #{parent.exploration_id}: {parent.value} · {parent.evidence}\n"
                    )
        note = Text(
            self.app.tr(
                "Positive means better. No gain is shown if the baseline is missing or zero."
            ),
            style="dim",
        )
        if not controls:
            return Group(table, note)
        return Group(
            table,
            note,
            Text(self.app.tr("Measured parent controls"), style="bold"),
            controls,
        )


def read_document(path: Path, report_directory: Path | None) -> str:
    """Read UTF-8 text from `path`, enforcing symlink-free containment when `report_directory` is set."""
    if report_directory is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(report_directory)
    ):
        raise PermissionError("Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")
