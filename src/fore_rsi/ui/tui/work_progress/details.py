# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane rendering `Overview`, `Proposal`, `Experiments`, and `Watchdog report`."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static, Tab, Tabs

from fore_rsi.reporting import BASELINE_ID, comparison_key, improvement_percent

from .i18n import TIER_LABELS

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem


class ProgressDetails(Vertical):
    """Render session `Overview` (`report.md`), node `Proposal`/`Experiments`, or `Watchdog report`.

    Owned by `WorkProgressApp`. Keeps `Overview` (`overview-tab`) as the leftmost tab, caches
    parsed Markdown documents by `(path, mtime_ns, size)` so tab switches and 3-second polls do
    zero redundant file I/O, highlights semantic metadata (`Code workspace`, gains/regressions),
    and provides one-click collapsible sections for verbose shell commands and parent controls.
    """

    def __init__(self) -> None:
        """Initialize tab state, collapsible section toggles, and Markdown render caches."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.node_tab = "proposal-tab"
        self.pinned_overview = True
        self.commands_expanded = False
        self.controls_expanded = False
        self.file_cache: dict[Path, tuple[int, int, str, Markdown | None]] = {}
        self.markdown_cache: dict[str, Markdown] = {}
        self.read_error = ""

    def compose(self) -> ComposeResult:
        """Mount the detail title/tabs bar (`Overview` first) above the scrollable `#body`."""
        with Horizontal(id="detail-bar"):
            yield Static(id="detail-name", markup=False)
            yield Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Proposal"), id="proposal-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Watchdog report"), id="watchdog-tab"),
                id="detail-tabs",
            )
            yield Static(id="detail-parents", markup=False)
        with VerticalScroll(id="detail-scroll"):
            yield Static(id="body", markup=False)

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        """Update visible tabs and active tab selection to match `self.app.selected`.

        `overview-tab` stays leftmost in every state. Clicking or arrow-selecting a graph node
        (`node_clicked=True`) switches to `proposal-tab`/`experiment` or `watchdog-tab`.
        """
        selected = self.app.selected
        is_watchdog = isinstance(selected, Path)
        has_item = selected is not None and not is_watchdog

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#proposal-tab", Tab).display = has_item
        self.query_one("#experiment", Tab).display = has_item
        self.query_one("#watchdog-tab", Tab).display = is_watchdog

        if node_clicked:
            self.pinned_overview = False
            self.tab = "watchdog-tab" if is_watchdog else (self.node_tab if has_item else "overview-tab")
        elif (not is_watchdog and not has_item) or (
            self.pinned_overview and (self.app.has_task_report or not has_item)
        ):
            self.tab = "overview-tab"
        elif is_watchdog:
            self.tab = "watchdog-tab"
        else:
            self.tab = self.node_tab

        tabs = self.query_one("#detail-tabs", Tabs)
        if tabs.active != self.tab:
            with tabs.prevent(Tabs.TabActivated):
                tabs.active = self.tab

    def show_selection(self) -> None:
        """Render the active tab (`Overview`, `Proposal`, `Experiments`, or `Watchdog report`) into `#body`."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        title = self.query_one("#detail-name", Static)
        parents = self.query_one("#detail-parents", Static)
        body = self.query_one("#body", Static)

        # Mode 1: Leftmost session-wide `Overview` (`<session>/report.md`).
        if self.tab == "overview-tab":
            report_path = self.app.task_report_path
            title.update(self.app.tr("Overview"))
            parents.update(report_path.name)
            parents.tooltip = str(report_path)
            cached = self.file_cache.get(report_path)
            if self.read_error:
                body.update(Text(f"{self.app.tr('Cannot read file')}: {self.read_error}"))
            elif cached is not None:
                _, _, _, rendered_md = cached
                body.update(
                    rendered_md
                    if rendered_md is not None
                    else Text(self.app.tr("No overview report yet"), style="dim")
                )
            elif not self.app.has_task_report:
                body.update(Text(self.app.tr("No overview report yet"), style="dim"))
            else:
                body.update(Text(self.app.tr("Loading report…"), style="dim"))
            return

        # Mode 2: Watchdog Markdown review selected from the Watchdog chain in `ExplorationGraph`.
        if isinstance(selected, Path):
            number = (
                self.app.report_paths.index(selected) + 1
                if selected in self.app.report_paths
                else 1
            )
            rel_path = selected.relative_to(self.app.session_directory)
            title.update(f"{self.app.tr('Watchdog report')} #{number}")
            parents.update(str(rel_path))
            parents.tooltip = str(selected)
            cached = self.file_cache.get(selected)
            if self.read_error:
                body.update(Text(f"{self.app.tr('Cannot read file')}: {self.read_error}"))
            elif cached is not None and cached[3] is not None:
                body.update(cached[3])
            else:
                body.update(Text(self.app.tr("Loading report…"), style="dim"))
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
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

        if self.tab == "experiment":
            body.update(self.render_experiments_view(item))
            return
        body.update(self.render_proposal_view(item))

    def render_proposal_view(self, item: ExplorationItem) -> RenderableType:
        """Format node metadata callouts (`Code workspace`, conclusions, blockers) and proposal Markdown."""
        parts: list[RenderableType] = []
        meta = Text()
        if item.code_workspace_path:
            self.append_meta_line(
                meta,
                self.app.tr("Code workspace"),
                item.code_workspace_path,
                label_style="bold cyan",
                value_style="cyan",
            )
        if scope := self.format_scope_badge(item):
            self.append_meta_line(
                meta,
                self.app.tr("Evaluation scope"),
                scope,
                label_style="bold yellow",
                value_style="yellow",
            )
        if item.adopted_conditions:
            self.append_meta_line(
                meta,
                self.app.tr("Adopted conditions"),
                ", ".join(item.adopted_conditions),
                label_style="bold green",
                value_style="green",
            )
        if item.analysis_summary:
            summary_style = "bold green" if item.adopted_conditions else "bold cyan"
            self.append_meta_line(
                meta,
                self.app.tr("Conclusion"),
                item.analysis_summary,
                label_style=summary_style,
                value_style="",
            )
        if item.branch_stop_reason:
            self.append_meta_line(
                meta,
                self.app.tr("Branch stop reason"),
                item.branch_stop_reason,
                label_style="bold yellow",
                value_style="yellow",
            )
        if blocker := self.app.item_blocker(item):
            self.append_meta_line(
                meta,
                self.app.tr("Blocked"),
                blocker,
                label_style="bold magenta",
                value_style="magenta",
            )
        if meta:
            parts.append(meta)
            parts.append(Text(""))

        parts.append(self.cached_markdown(item.description))
        if item.experiment_commands:
            parts.append(Text(""))
            parts.extend(self.render_collapsible_commands(item.experiment_commands))
        return Group(*parts)

    def render_experiments_view(self, item: ExplorationItem) -> RenderableType:
        """Format outcome headline, grouped metric table, Markdown report, and collapsible commands."""
        parts: list[RenderableType] = []

        # Section 1: Concise outcome headline & optional screening scope.
        headline = Text()
        if item.experiment_summary:
            headline.append(f"{self.app.tr('Outcome')}  ", style="bold cyan")
            headline.append(item.experiment_summary, style="bold")
        elif item.status == "experimenting":
            headline.append(self.app.tr("Experiment running…"), style="bold blue")
        elif item.status == "queued_for_experiment":
            headline.append(self.app.tr("Queued for experiment"), style="bold yellow")
        elif not item.measurements and not item.experiment_result:
            headline.append(self.app.tr("No experiment result yet"), style="dim")

        if scope := self.format_scope_badge(item):
            if headline:
                headline.append("    ")
            headline.append(f"{self.app.tr('Evaluation scope')}  ", style="bold yellow")
            headline.append(scope, style="yellow")
        if headline:
            parts.append(headline)

        # Section 2: Condition-grouped measurements with green/red delta highlighting.
        if item.measurements:
            if parts:
                parts.append(Text(""))
            parts.extend(self.render_measurements(item))

        # Section 3: Formatted Markdown experiment notes (outside cramped table borders).
        if item.experiment_result:
            if parts:
                parts.append(Text(""))
            parts.append(Text(self.app.tr("Experiment details"), style="bold cyan"))
            parts.append(self.cached_markdown(item.experiment_result))

        # Section 4: Collapsible execution commands (collapsed by default).
        if item.experiment_commands:
            if parts:
                parts.append(Text(""))
            parts.extend(self.render_collapsible_commands(item.experiment_commands))

        return Group(*parts) if parts else Text(self.app.tr("No experiment result yet"), style="dim")

    def render_measurements(self, item: ExplorationItem) -> list[RenderableType]:
        """Build a condition-grouped `Measurements` table with semantic gain/regression colors."""
        table = Table(
            expand=True,
            border_style="dim",
            header_style="bold cyan",
            pad_edge=False,
            box=None,
        )
        table.add_column(self.app.tr("Metric"), ratio=3)
        table.add_column(self.app.tr("Measured value"), justify="right", ratio=1)
        table.add_column(self.app.tr("Baseline #0"), justify="right", ratio=1)
        table.add_column(self.app.tr("Gain vs #0"), justify="right", ratio=1)

        by_condition: dict[str, list] = defaultdict(list)
        for result in item.measurements:
            by_condition[result.condition].append(result)

        control_entries: list[tuple[str, str, list]] = []
        multi_condition = len(by_condition) > 1 or len(item.measurements) > 1
        for group_idx, (condition, group_results) in enumerate(by_condition.items()):
            if multi_condition:
                if group_idx > 0:
                    table.add_row(Text(""), Text(""), Text(""), Text(""))
                table.add_row(
                    Text(f"◆ {condition}", style="bold cyan"),
                    Text(""),
                    Text(""),
                    Text(""),
                )
            for result in group_results:
                arrow = "↑" if result.direction == "higher" else "↓"
                metric_cell = Text()
                if multi_condition:
                    metric_cell.append("  ")
                else:
                    metric_cell.append(f"{condition} · ", style="cyan")
                metric_cell.append(result.metric)
                metric_cell.append(f" ({result.unit}) ", style="dim")
                metric_cell.append(arrow, style="bold cyan")

                if result.status == "failed":
                    status_label = self.app.tr("Failed")
                    val_str = status_label if result.value is None else f"{result.value} ({status_label})"
                    value_cell = Text(val_str, style="bold red")
                elif result.status == "reference":
                    status_label = self.app.tr("Reference only")
                    val_str = status_label if result.value is None else f"{result.value} ({status_label})"
                    value_cell = Text(val_str, style="yellow")
                else:
                    value_cell = Text(
                        "—" if result.value is None else str(result.value),
                        style="bold",
                    )

                baseline = self.app.baselines.get(comparison_key(result))
                baseline_str = "—" if baseline is None else str(baseline.value)
                if baseline is not None and baseline.source.exploration_id != BASELINE_ID:
                    source = self.app.tr("reported by #{source}").format(
                        source=baseline.source.exploration_id
                    )
                    baseline_str += f" ({source})"
                baseline_cell = Text(baseline_str, style="dim")

                gain = (
                    None
                    if item.exploration_id == BASELINE_ID
                    else improvement_percent(result, baseline)
                )
                if gain is None:
                    gain_cell = Text("—", style="dim")
                elif gain > 0:
                    gain_cell = Text(f"{gain:+.3g}%", style="bold green")
                elif gain < 0:
                    gain_cell = Text(f"{gain:+.3g}%", style="bold red")
                else:
                    gain_cell = Text("0%", style="dim")

                table.add_row(metric_cell, value_cell, baseline_cell, gain_cell)
                if result.parents:
                    control_entries.append(
                        (condition, f"{result.metric} ({result.unit})", result.parents)
                    )

        blocks: list[RenderableType] = [table]
        if control_entries:
            blocks.append(Text(""))
            blocks.extend(self.render_collapsible_controls(control_entries))
        return blocks

    def render_collapsible_commands(self, commands: list[str]) -> list[RenderableType]:
        """Render a clickable 1-line toggle header and optional expanded shell command list."""
        click = Style(color="cyan", bold=True, meta={"@click": "app.toggle_commands"})
        hint_style = Style(dim=True, meta={"@click": "app.toggle_commands"})
        icon = "▾" if self.commands_expanded else "▸"
        title = self.app.tr("Commands ({count})").format(count=len(commands))
        hint = self.app.tr("click to collapse" if self.commands_expanded else "click to expand")
        header = Text()
        header.append(f"{icon} {title}", style=click)
        header.append(f"  ({hint})", style=hint_style)
        if not self.commands_expanded:
            return [header]

        cmd_text = Text()
        for idx, command in enumerate(commands):
            if idx:
                cmd_text.append("\n\n")
            lines = command.strip().splitlines()
            for line_idx, line in enumerate(lines):
                if line_idx == 0:
                    cmd_text.append("  $ ", style="bold green")
                else:
                    cmd_text.append("    ")
                cmd_text.append(line, style="cyan")
                if line_idx + 1 < len(lines):
                    cmd_text.append("\n")
        return [header, cmd_text]

    def render_collapsible_controls(
        self, control_entries: list[tuple[str, str, list]],
    ) -> list[RenderableType]:
        """Render a clickable toggle for measured parent control baselines."""
        total = sum(len(parents) for _, _, parents in control_entries)
        click = Style(color="cyan", bold=True, meta={"@click": "app.toggle_controls"})
        hint_style = Style(dim=True, meta={"@click": "app.toggle_controls"})
        icon = "▾" if self.controls_expanded else "▸"
        title = self.app.tr("Parent controls ({count})").format(count=total)
        hint = self.app.tr("click to collapse" if self.controls_expanded else "click to expand")
        header = Text()
        header.append(f"{icon} {title}", style=click)
        header.append(f"  ({hint})", style=hint_style)
        if not self.controls_expanded:
            return [header]

        details = Text()
        for idx, (condition, metric_label, parents) in enumerate(control_entries):
            if idx:
                details.append("\n")
            details.append(f"  {condition} · {metric_label}\n", style="cyan")
            for parent in parents:
                details.append(f"    #{parent.exploration_id}: ", style="bold")
                details.append(f"{parent.value}")
                details.append(f" · {parent.evidence}\n", style="dim")
        return [header, details]

    def format_scope_badge(self, item: ExplorationItem) -> str | None:
        """Return localized screening-tier text only when multi-stage screening is in use."""
        if item.experiment_tier == "full" and not item.prior_experiment_tiers:
            return None
        current = self.app.tr(TIER_LABELS.get(item.experiment_tier, item.experiment_tier))
        if not item.prior_experiment_tiers:
            return current
        prior = " → ".join(
            self.app.tr(TIER_LABELS.get(tier, tier)) for tier in item.prior_experiment_tiers
        )
        return f"{current} ({self.app.tr('Screened')}: {prior})"

    @staticmethod
    def append_meta_line(
        target: Text,
        label: str,
        value: str,
        *,
        label_style: str,
        value_style: str,
    ) -> None:
        """Append one aligned `label  value` metadata line onto `target`."""
        if target:
            target.append("\n")
        target.append(f"{label}  ", style=label_style)
        target.append(value, style=value_style)

    def cached_markdown(self, source: str) -> Markdown:
        """Return a cached Rich `Markdown` instance for `source`, bounding cache size."""
        cached = self.markdown_cache.get(source)
        if cached is not None:
            return cached
        if len(self.markdown_cache) >= 64:
            self.markdown_cache.clear()
        rendered = Markdown(source)
        self.markdown_cache[source] = rendered
        return rendered

    async def refresh_file(self) -> None:
        """Load `report.md` (`overview-tab`) or Watchdog Markdown only when `(mtime_ns, size)` changes."""
        selected = self.app.selected
        if self.tab == "overview-tab":
            path = self.app.task_report_path
            if not self.app.has_task_report:
                if path in self.file_cache or self.read_error:
                    self.file_cache.pop(path, None)
                    self.read_error = ""
                    self.show_selection()
                return
            directory: Path | None = self.app.session_directory.resolve()
        elif isinstance(selected, Path):
            path = selected
            directory = self.app.watchdog_reports.directory
        else:
            return

        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            if path in self.file_cache or self.read_error:
                self.file_cache.pop(path, None)
                self.read_error = ""
                self.show_selection()
            return

        cached = self.file_cache.get(path)
        if cached is not None and cached[:2] == signature and not self.read_error:
            return

        try:
            text = await asyncio.to_thread(read_document, path, directory)
            stripped = text.strip()
            rendered_md = Markdown(stripped) if stripped else None
            entry, error = (signature[0], signature[1], text, rendered_md), ""
        except (OSError, UnicodeError) as exc:
            entry, error = None, str(exc)

        if self.tab == "overview-tab":
            if path != self.app.task_report_path:
                return
        elif self.app.selected != selected:
            return

        if entry is not None:
            self.file_cache[path] = entry
        else:
            self.file_cache.pop(path, None)
        self.read_error = error
        self.show_selection()

    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch active tab, remember node tab preference, reset scroll, and show cached content."""
        if event.tab.id is None:
            return
        self.tab = event.tab.id
        self.pinned_overview = self.tab == "overview-tab"
        if self.tab in ("proposal-tab", "experiment"):
            self.node_tab = self.tab
        self.read_error = ""
        self.query_one(VerticalScroll).scroll_home(animate=False)
        self.show_selection()
        await self.refresh_file()


def read_document(path: Path, report_directory: Path | None) -> str:
    """Read UTF-8 text from `path`, enforcing symlink-free containment when `report_directory` is set."""
    if report_directory is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(report_directory)
    ):
        raise PermissionError("Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")
