# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane for session overview, usage, messages, knowledge, and graph node details."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.markdown import CodeBlock, Heading, Markdown
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Size
from textual.selection import Selection
from textual.widgets import ContentSwitcher, Static, Tab, Tabs

from fore_rsi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    format_model_rate,
    format_token_count,
    format_usd,
    resolve_model_pricing,
    session_overhead_usage,
)
from fore_rsi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparison_key,
    format_improvement_percent,
    improvement_percent,
    relative_improvement_percent,
)
from fore_rsi.workflow_runtimes.exploration_pool import format_seconds
from fore_rsi.workflow_runtimes.knowledge_base import HTML_COMMENT_RE

from .exploration_graph import STATUS_GLYPHS
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
    compact_metric_unit,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.experiment_report import ExperimentMetricResult
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem
    from fore_rsi.workflow_runtimes.knowledge_base import KnowledgeEntry
    from fore_rsi.workflow_runtimes.shared_docs import SharedDocEntry

__all__ = [
    "SESSION_TABS",
    "CleanMarkdown",
    "DisclosureBody",
    "MaxWidthBlock",
    "ProgressDetails",
    "SelectableBody",
    "read_document",
]

SESSION_TABS = ("overview-tab", "cost-tab", "shared-tab", "knowledge-tab")
TAB_PANES: dict[str, tuple[str, str]] = {
    "overview-tab": ("overview-pane", "overview-body"),
    "cost-tab": ("cost-pane", "cost-body"),
    "shared-tab": ("shared-pane", "shared-body"),
    "knowledge-tab": ("knowledge-pane", "knowledge-body"),
    "proposal-tab": ("proposal-pane", "proposal-body"),
    "experiment": ("experiment-pane", "experiment-body"),
    "watchdog-tab": ("watchdog-pane", "watchdog-body"),
}

PROSE_MAX_WIDTH = 96
TABLE_MAX_WIDTH = 116
GOAL_COLLAPSE_CELLS = 168
GOAL_PREVIEW_CELLS = 176
OVERVIEW_NOTE_CELLS = 168
LONG_EXPERIMENT_RESULT_CHARS = 480

OVERVIEW_STATUS_ORDER: tuple[DisplayStatus, ...] = (
    "mature",
    "experimenting",
    "queued_for_experiment",
    "blocked",
    "approved",
    "exploring",
    "pending_confirmation",
    "retired",
    "rejected",
)
OVERVIEW_STATUS_PRIORITY: dict[str, int] = {
    status: idx + 1 for idx, status in enumerate(OVERVIEW_STATUS_ORDER)
}


class ProgressDetails(Vertical):
    """Render session-wide tabs (`Overview`, `Cost & usage`, `Knowledge`) and selected node details.

    Owned by `WorkProgressApp`. Keeps `#detail-bar` strictly static (left-aligned tabs only) and
    switches pre-mounted `ContentSwitcher` panes in O(1) so tab clicks never reflow the tab bar or
    re-measure unchanged tables/Markdown.
    """

    def __init__(self) -> None:
        """Initialize tab state, progressive-disclosure toggles, and per-pane render caches."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.node_tab = "proposal-tab"
        self.pinned_session_tab = True
        self.goal_expanded = False
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.record_expanded = False
        self.result_expanded = False
        self.members_expanded = False
        self.expanded_knowledge_keys: set[str] = set()
        self.expanded_shared_keys: set[str] = set()
        self.file_cache: dict[Path, tuple[int, int, str, Markdown | None]] = {}
        self.markdown_cache: dict[str, Markdown] = {}
        self.pane_signatures: dict[str, object] = {}
        self.read_error = ""

    def compose(self) -> ComposeResult:
        """Mount the static left-aligned tab strip above pre-mounted `ContentSwitcher` panes."""
        with Horizontal(id="detail-bar"):
            tabs = Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Cost & usage"), id="cost-tab"),
                Tab(self.app.tr("Message space"), id="shared-tab"),
                Tab(self.app.tr("Task knowledge"), id="knowledge-tab"),
                Tab(self.app.tr("Proposal"), id="proposal-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Watchdog report"), id="watchdog-tab"),
                id="detail-tabs",
            )
            tabs.can_focus = False
            yield tabs
        with ContentSwitcher(initial="overview-pane", id="detail-switcher"):
            for pane_id, body_id in TAB_PANES.values():
                pane = VerticalScroll(id=pane_id, classes="detail-pane")
                pane.can_focus = False
                with pane:
                    yield SelectableBody(id=body_id)

    # ------------------------------------------------------------------
    # Tab synchronization, selection dispatch, and tab events
    # ------------------------------------------------------------------

    def reset_node_state(self) -> None:
        """Collapse node-scoped disclosures and clear file errors when switching graph nodes."""
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.record_expanded = False
        self.result_expanded = False
        self.read_error = ""

    def scroll_active_home(self) -> None:
        """Reset scroll position of the currently active tab pane without animation."""
        pane_id, _ = TAB_PANES.get(self.tab, ("overview-pane", "overview-body"))
        self.query_one(f"#{pane_id}", VerticalScroll).scroll_home(animate=False)

    def update_pane_if_changed(
        self,
        pane_id: str,
        body_id: str,
        signature: object,
        content: RenderableType,
    ) -> None:
        """Update `#<body_id>` only when `signature` differs from its last rendered value."""
        if self.pane_signatures.get(pane_id) == signature:
            return
        self.pane_signatures[pane_id] = signature
        self.query_one(f"#{body_id}", SelectableBody).set_renderable(content)

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        """Update visible tabs and active tab selection to match `self.app.selected`."""
        selected = self.app.selected
        is_watchdog = isinstance(selected, Path)
        has_item = selected is not None and not is_watchdog
        has_shared = bool(self.app.shared_entries)
        has_knowledge = bool(self.app.knowledge_entries or self.app.meta_knowledge_entries)

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#cost-tab", Tab).display = True
        self.query_one("#shared-tab", Tab).display = has_shared
        self.query_one("#knowledge-tab", Tab).display = has_knowledge
        self.query_one("#proposal-tab", Tab).display = has_item
        self.query_one("#experiment", Tab).display = has_item
        self.query_one("#watchdog-tab", Tab).display = is_watchdog

        if node_clicked:
            self.pinned_session_tab = False
            self.tab = (
                "watchdog-tab"
                if is_watchdog
                else (self.node_tab if has_item else "overview-tab")
            )
        elif self.pinned_session_tab and (
            self.tab == "cost-tab"
            or (self.tab == "shared-tab" and has_shared)
            or (self.tab == "knowledge-tab" and has_knowledge)
        ):
            pass
        elif (not is_watchdog and not has_item) or (
            self.pinned_session_tab
            and (bool(self.app.task_goal) or self.app.has_task_report or not has_item)
        ):
            if (
                self.tab not in ("overview-tab", "cost-tab")
                and not (self.tab == "shared-tab" and has_shared)
                and not (self.tab == "knowledge-tab" and has_knowledge)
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

    def on_resize(self) -> None:
        """Reflow responsive `Overview` and `Experiments` tables when the pane width changes."""
        if self.is_mounted and self.tab in ("overview-tab", "experiment"):
            self.show_selection()

    def available_content_width(self) -> int:
        """Return usable inner character width of `ProgressDetails` for adaptive table layout."""
        raw_width = self.size.width or self.app.size.width or TABLE_MAX_WIDTH
        return max(72, raw_width - 4)

    def show_selection(self) -> None:
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        lang = self.app.language
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        # Mode 1a: Leftmost session-wide `Overview` (concise goal, highlights, metrics, branches).
        if self.tab == "overview-tab":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in sorted(self.app.baselines.items())
            )
            avail_width = self.available_content_width()
            sig = (
                lang,
                avail_width,
                self.app.task_goal,
                self.goal_expanded,
                self.app.workflow_state,
                self.app.task_stop,
                self.app.has_task_report,
                self.app.session_progress,
                self.app.team_snapshot.members,
                tuple(self.app.items),
                baseline_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, self.render_overview_view()
                )
            return

        # Mode 1b: Session-wide `Cost & usage` breakdown (`<session>/runtime/usage.json`).
        if self.tab == "cost-tab":
            usage = self.app.usage_summary
            sig = (
                lang,
                usage.total,
                usage.experiment_seconds,
                usage.experiment_unit_seconds,
                round(usage.active_seconds or 0.0),
                len(usage.members),
                tuple(usage.by_node.items()),
                usage.unpriced_models,
                self.app.task_budgets,
                self.members_expanded,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, self.render_cost_view(usage)
                )
            return

        # Mode 1c: Session-wide `Message space` (`<session>/shared/`).
        if self.tab == "shared-tab":
            expanded_sigs = tuple(
                (entry.key, self.file_cache.get(entry.path, (0, 0))[0])
                for entry in self.app.shared_entries
                if entry.key in self.expanded_shared_keys
            )
            sig = (
                lang,
                tuple(self.app.shared_entries),
                frozenset(self.expanded_shared_keys),
                expanded_sigs,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_shared_view())
            return

        # Mode 1d: Session-wide `Knowledge` & `Meta-knowledge` (`<session>/knowledge_base/`).
        if self.tab == "knowledge-tab":
            expanded_sigs = tuple(
                (
                    key,
                    self.file_cache.get(entry.path, (0, 0))[0],
                    tuple(
                        (asset, self.file_cache.get(asset, (0, 0))[0])
                        for asset in entry.list_asset_files()
                    ),
                )
                for entry in (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
                if (key := f"{entry.kind}/{entry.relative_path}") in self.expanded_knowledge_keys
            )
            sig = (
                lang,
                tuple(self.app.knowledge_entries),
                tuple(self.app.meta_knowledge_entries),
                frozenset(self.expanded_knowledge_keys),
                expanded_sigs,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_knowledge_view())
            return

        # Mode 2: Watchdog Markdown review selected from `ExplorationGraph`.
        if isinstance(selected, Path):
            number = (
                self.app.report_paths.index(selected) + 1
                if selected in self.app.report_paths
                else 1
            )
            rel_path = selected.relative_to(self.app.session_directory)
            cached = self.file_cache.get(selected)
            sig = (lang, selected, number, cached[:2] if cached else None, self.read_error)
            if self.pane_signatures.get(pane_id) == sig:
                return
            header = section_heading(
                f"{self.app.tr('Watchdog report')} #{number}",
                str(rel_path),
            )
            if self.read_error:
                review_body: RenderableType = Text(
                    f"{self.app.tr('Cannot read file')}: {self.read_error}"
                )
            elif cached is not None and cached[3] is not None:
                review_body = MaxWidthBlock(cached[3], max_width=PROSE_MAX_WIDTH, indent="  ")
            else:
                review_body = Text(f"  {self.app.tr('Loading report…')}", style="dim")
            self.update_pane_if_changed(
                pane_id, body_id, sig, Group(header, Text(""), review_body)
            )
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
        item = selected
        if item is None:
            self.update_pane_if_changed(pane_id, body_id, (lang, None), Text(""))
            return

        status_label = self.app.exploration_status_label(self.app.display_status(item), item)
        blocker = self.app.item_blocker(item)
        if self.tab == "experiment":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in self.app.baselines.items()
            )
            parent_id_set = set(item.parent_exploration_ids) | {BASELINE_ID}
            parent_items_sig = tuple(
                it
                for it in self.app.items
                if it.exploration_id in parent_id_set
            )
            sig = (
                lang,
                self.available_content_width(),
                item,
                status_label,
                baseline_sig,
                parent_items_sig,
                self.app.usage_summary.by_node.get(item.exploration_id)
                if item.exploration_id is not None
                else None,
                self.spec_expanded,
                self.commands_expanded,
                self.controls_expanded,
                self.result_expanded,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, self.render_experiments_view(item)
                )
            return

        record_path = self.item_record_path(item)
        record_cached = self.file_cache.get(record_path) if record_path is not None else None
        sig = (
            lang,
            item,
            status_label,
            blocker,
            self.app.usage_summary.by_node.get(item.exploration_id)
            if item.exploration_id is not None
            else None,
            self.spec_expanded,
            self.commands_expanded,
            self.record_expanded,
            record_cached[:2] if record_cached else None,
        )
        if self.pane_signatures.get(pane_id) != sig:
            self.update_pane_if_changed(pane_id, body_id, sig, self.render_proposal_view(item))

    @on(Tabs.TabActivated, "#detail-tabs")
    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch active tab in O(1), remember node tab preference, and load uncached files."""
        if event.tab.id is None:
            return
        self.tab = event.tab.id
        self.pinned_session_tab = self.tab in SESSION_TABS
        if self.tab in ("proposal-tab", "experiment"):
            self.node_tab = self.tab
        self.read_error = ""
        self.show_selection()
        await self.refresh_file()

    # ------------------------------------------------------------------
    # Session-wide views: `Overview`, `Cost & usage`, and `Knowledge`
    # ------------------------------------------------------------------

    def render_overview_view(self) -> RenderableType:
        """Render a calm, progressive-disclosure executive overview."""
        items: list[ExplorationItem] = self.app.items
        goal = clean_goal_display(self.app.task_goal)
        if not goal and not items:
            return Text(self.app.empty_message(), style="dim")

        parts: list[RenderableType] = []

        # Section 1: Actionable resource-cleanup callout (shown only when active).
        pending_cleanup = [
            item.exploration_id for item in items if item.cleanup_pending and item.exploration_id
        ]
        if pending_cleanup:
            warn = Text()
            warn.append(
                f"! {self.app.tr('Experiment cleanup unconfirmed')}  ",
                style=f"bold {COLOR_ROSE}",
            )
            node_list = ", ".join(f"#{eid}" for eid in pending_cleanup)
            warn.append(
                self.app.tr("Verify jobs stopped before reusing resources: {nodes}").format(
                    nodes=node_list
                ),
                style=COLOR_ROSE,
            )
            parts.append(MaxWidthBlock(warn, max_width=PROSE_MAX_WIDTH))

        # Section 2: Concise 1–2 line collapsible task goal.
        if goal:
            if parts:
                parts.append(Text(""))
            parts.append(section_heading(self.app.tr("Goal")))
            compact_goal = " ".join(goal.split())
            is_long_goal = (
                display_cell_len(compact_goal) > GOAL_COLLAPSE_CELLS or goal.count("\n") >= 3
            )
            if not is_long_goal:
                parts.append(
                    MaxWidthBlock(Text(compact_goal), max_width=PROSE_MAX_WIDTH, indent="  ")
                )
            elif not self.goal_expanded:
                snippet = summarize_goal_preview(compact_goal, GOAL_PREVIEW_CELLS)
                preview = Text(snippet)
                preview.append(
                    f"  ▸ {self.app.tr('Show full goal')}",
                    style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                )
                parts.append(MaxWidthBlock(preview, max_width=PROSE_MAX_WIDTH, indent="  "))
            else:
                parts.append(
                    MaxWidthBlock(self.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  ")
                )
                parts.append(
                    Text(
                        f"  ▾ {self.app.tr('Collapse goal')}",
                        style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                    )
                )

        # Section 3: Condition-grouped benchmark tables (shown when numeric measurements exist).
        active_conditions = self.active_benchmark_conditions()
        if active_conditions:
            measurement_blocks = self.render_overview_measurements(active_conditions, items)
            if measurement_blocks:
                if parts:
                    parts.append(Text(""))
                parts.extend(measurement_blocks)

        # Section 4: Complete exploration progress ordered by status and distinguished by color.
        prenode_rows = self.active_prenode_activities()
        if items or prenode_rows:
            if parts:
                parts.append(Text(""))
            parts.extend(self.render_overview_explorations(items, prenode_rows))
        elif not goal:
            if parts:
                parts.append(Text(""))
            parts.append(Text(self.app.empty_message(), style="dim"))

        return Group(*parts)

    def active_benchmark_conditions(
        self,
    ) -> list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]]:
        """Group numeric benchmark series by condition, sorted with `higher` metrics first."""
        comparable: dict[ComparisonKey, list[Observation]] = self.app.comparable_groups
        if not comparable:
            return []
        by_condition: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
        for key, observations in comparable.items():
            by_condition[key[0]].append((key, observations))

        active: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]] = []
        for condition in sorted(by_condition):
            series = by_condition[condition]
            has_numeric = any(
                self.app.baselines.get(key) is not None
                or any(obs.measurement.value is not None for obs in observations)
                for key, observations in series
            )
            if has_numeric:
                series.sort(
                    key=lambda pair: (0 if pair[0][3] == "higher" else 1, pair[0][1], pair[0][2])
                )
                active.append((condition, series))
        return active

    def render_overview_measurements(
        self,
        active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
        items: list[ExplorationItem],
    ) -> list[RenderableType]:
        """Render all measured branches per condition without folding, using status and lineage colors."""
        blocks: list[RenderableType] = []
        single_condition = len(active_conditions) == 1
        if single_condition:
            blocks.append(
                section_heading(self.app.tr("Benchmark comparison"), active_conditions[0][0])
            )
        else:
            blocks.append(section_heading(self.app.tr("Benchmark comparison")))

        for cond_idx, (condition, series) in enumerate(active_conditions):
            if not single_condition:
                if cond_idx > 0:
                    blocks.append(Text(""))
                blocks.append(Text(f"  ◆ {condition}", style=f"bold {COLOR_BLUE}"))

            measured_ids = {
                obs.exploration_id
                for _, observations in series
                for obs in observations
            }
            row_items = [
                item
                for item in items
                if item.exploration_id == BASELINE_ID or item.exploration_id in measured_ids
            ]

            avail_width = self.available_content_width()
            max_metric_cols = max(2, (avail_width - 26) // 18)
            chunks = split_balanced_chunks(series, max_metric_cols)
            for chunk_idx, chunk in enumerate(chunks):
                if chunk_idx > 0:
                    blocks.append(Text(""))
                wide_table = len(chunk) >= 3
                node_max_width = max(24, min(38, avail_width - len(chunk) * 18))
                table = Table(
                    expand=wide_table,
                    padding=(0, 1) if len(chunk) >= 5 else (0, 2),
                    border_style="dim",
                    header_style="bold dim",
                    pad_edge=False,
                    box=None,
                )
                table.add_column(
                    self.app.tr("Node"),
                    min_width=14,
                    max_width=node_max_width,
                    no_wrap=True,
                    overflow="ellipsis",
                )
                obs_by_item: list[tuple[ComparisonKey, dict[str, Observation], float | None]] = []
                for key, observations in chunk:
                    _, metric, unit, direction = key
                    arrow = "↑" if direction == "higher" else "↓"
                    short_unit = compact_metric_unit(unit)
                    col_header = format_metric_column_header(metric, short_unit, arrow)
                    table.add_column(col_header, justify="right")
                    item_map = {obs.exploration_id: obs for obs in observations}
                    best_col_gain: float | None = None
                    baseline = self.app.baselines.get(key)
                    for obs in observations:
                        if obs.exploration_id == BASELINE_ID or obs.measurement.status != "valid":
                            continue
                        g = improvement_percent(obs.measurement, baseline)
                        if g is not None and g >= 0.5 and (best_col_gain is None or g > best_col_gain):
                            best_col_gain = g
                    obs_by_item.append((key, item_map, best_col_gain))

                for item in row_items:
                    eid = item.exploration_id or ""
                    status = self.app.display_status(item)
                    muted_row = eid == BASELINE_ID or status in ("retired", "rejected")
                    id_color: str | None = (
                        None
                        if muted_row
                        else (COLOR_GREEN if status == "mature" else COLOR_BLUE)
                    )
                    click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
                    node_cell = Text(no_wrap=True)
                    node_cell.append(
                        f"#{eid}",
                        style=Style(
                            color=id_color,
                            bold=not muted_row,
                            dim=muted_row,
                            meta=click,
                        ),
                    )
                    short_name = (
                        self.app.tr("Baseline")
                        if eid == BASELINE_ID
                        else " ".join(item.name.split())
                    )
                    if short_name:
                        node_cell.append(
                            f" {short_name}",
                            style=Style(dim=muted_row, meta=click),
                        )

                    cells: list[RenderableType] = [node_cell]
                    for key, item_map, best_col_gain in obs_by_item:
                        cells.append(
                            self.format_overview_metric_cell(
                                eid,
                                key,
                                item_map.get(eid),
                                item_map=item_map,
                                best_col_gain=best_col_gain,
                            )
                        )
                    table.add_row(*cells)
                blocks.append(MaxWidthBlock(table, max_width=avail_width, indent="  "))

        return blocks

    def format_overview_metric_cell(
        self,
        exploration_id: str,
        key: ComparisonKey,
        observation: Observation | None,
        *,
        item_map: dict[str, Observation] | None = None,
        best_col_gain: float | None = None,
    ) -> Text:
        """Format one `value (+gain%)` cell using `#0` and measured-ancestor progress for color."""
        baseline = self.app.baselines.get(key)
        if exploration_id == BASELINE_ID:
            if baseline is not None:
                cell = Text(format_overview_number(baseline.value), style="dim", no_wrap=True)
                if baseline.source.exploration_id != BASELINE_ID:
                    tag = self.app.tr("control #{source}").format(
                        source=baseline.source.exploration_id
                    )
                    cell.append(f" ({tag})", style="dim")
                return cell
            if observation is not None and observation.measurement.status == "failed":
                return Text(self.app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
            return Text("—", style="dim", no_wrap=True)

        if observation is None:
            return Text("—", style="dim", no_wrap=True)
        measurement = observation.measurement
        if measurement.status == "failed":
            return Text(self.app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
        if measurement.status == "reference":
            val = (
                format_overview_number(measurement.value)
                if measurement.value is not None
                else "—"
            )
            return Text(
                f"{val} ({self.app.tr('ref')})",
                style=COLOR_AMBER,
                no_wrap=True,
            )

        val_str = (
            format_overview_number(measurement.value)
            if measurement.value is not None
            else "—"
        )
        gain = improvement_percent(measurement, baseline)
        if gain is None:
            return Text(val_str, style=COLOR_SKY, no_wrap=True)

        # A child that sits above `#0` solely by inheriting a stronger parent, while regressing
        # relative to its own measured ancestor(s), renders muted instead of green.
        regressed_vs_ancestor = False
        ancestor_values: list[float] = []
        for parent_ctrl in measurement.parents:
            if parent_ctrl.exploration_id != BASELINE_ID:
                ancestor_values.append(parent_ctrl.value)
        if item_map:
            for ancestor_id in observation.ancestor_ids:
                if ancestor_id == BASELINE_ID:
                    continue
                anc_obs = item_map.get(ancestor_id)
                if (
                    anc_obs is not None
                    and anc_obs.measurement.status == "valid"
                    and anc_obs.measurement.value is not None
                ):
                    ancestor_values.append(anc_obs.measurement.value)
        for anc_val in ancestor_values:
            anc_gain = relative_improvement_percent(measurement, anc_val)
            if anc_gain is not None and anc_gain < -0.05:
                regressed_vs_ancestor = True
                break

        is_winner = (
            best_col_gain is not None
            and not regressed_vs_ancestor
            and abs(gain - best_col_gain) < 1e-6
        )
        gain_label = format_improvement_percent(gain)
        if gain > 0.05:
            if regressed_vs_ancestor:
                return Text.assemble(
                    (val_str, "dim"),
                    (f" ({gain_label})", "dim"),
                    no_wrap=True,
                )
            return Text.assemble(
                (val_str, "bold" if is_winner else ""),
                (f" ({gain_label})", f"bold {COLOR_GREEN}" if is_winner else COLOR_GREEN),
                no_wrap=True,
            )
        if gain < -0.05:
            return Text.assemble(
                (val_str, "dim"),
                (f" ({gain_label})", COLOR_ROSE),
                no_wrap=True,
            )
        return Text.assemble(
            (val_str, "dim" if regressed_vs_ancestor else ""),
            (" (0%)", "dim"),
            no_wrap=True,
        )

    def active_prenode_activities(self) -> list[tuple[str, str]]:
        """Return `(actor_label, activity_text)` for live members working before registering a `#ID` node."""
        if not self.app.show_live_progress:
            return []
        rows: list[tuple[str, str]] = []
        for member in self.app.team_snapshot.members:
            if member.state != "running" or not member.step:
                continue
            if member.step in (
                "study_framework",
                "prepare_baseline",
                "check_reference_adoption",
                "select_direction",
                "find_next_exploration",
                "check_direction",
            ):
                wg_label = self.app.team_graph.localize_group_badge(member.workgroup)
                actor = f"{wg_label} ({member.agent})"
                activity = self.app.team_graph.describe_member_activity(member, "running")
                rows.append((actor, activity))
        return rows

    def render_overview_explorations(
        self,
        items: list[ExplorationItem],
        prenode_rows: list[tuple[str, str]] = (),
    ) -> list[RenderableType]:
        """Render all exploration branches ordered by status priority and distinguished by color."""
        status_counts: dict[str, int] = defaultdict(int)
        for item in items:
            status_counts[self.app.display_status(item)] += 1

        subtitle_parts = [self.app.tr("{count} nodes").format(count=len(items))]
        for status_key in OVERVIEW_STATUS_ORDER:
            count = status_counts.get(status_key, 0)
            if count:
                subtitle_parts.append(f"{count} {self.app.exploration_status_label(status_key)}")
        blocks: list[RenderableType] = [
            section_heading(self.app.tr("Explorations"), " · ".join(subtitle_parts))
        ]

        ordered_items = sorted(
            items,
            key=lambda it: (
                0
                if it.exploration_id == BASELINE_ID
                else OVERVIEW_STATUS_PRIORITY.get(self.app.display_status(it), 99),
            ),
        )
        if ordered_items:
            self.append_overview_branch_rows(blocks, ordered_items)
        for actor, activity in prenode_rows:
            row = Text("  ")
            row.append("◌ ", style=COLOR_BLUE)
            row.append(actor, style=f"bold {COLOR_BLUE}")
            row.append(f"  ·  {activity}", style="dim")
            blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))

        return blocks

    def append_overview_branch_rows(
        self,
        blocks: list[RenderableType],
        branch_items: list[ExplorationItem],
    ) -> None:
        """Append formatted exploration rows onto `blocks` with smart vertical rhythm."""
        prev_had_body = False
        for idx, item in enumerate(branch_items):
            eid = item.exploration_id or ""
            status = self.app.display_status(item)
            _, color = STATUS_STYLES[status]
            glyph = STATUS_GLYPHS.get(status, "◦")
            muted = status in ("retired", "rejected")
            target_tab = (
                "experiment"
                if (item.measurements or item.experiment_summary or item.experiment_result)
                else "proposal-tab"
            )
            click = {"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"}

            summary_line = self.format_overview_item_summary(item, status, target_tab=target_tab)
            has_body = summary_line is not None
            if idx > 0 and (prev_had_body or has_body):
                blocks.append(Text(""))
            prev_had_body = has_body

            glyph_style = "dim" if muted else (color if color != "default" else COLOR_BLUE)
            row = Text("  ")
            row.append(f"{glyph} ", style=glyph_style)
            row.append(
                f"#{eid}",
                style=Style(
                    color=None if muted else COLOR_BLUE,
                    bold=not muted,
                    dim=muted,
                    meta=click,
                ),
            )
            clean_title = " ".join(item.name.split())
            if clean_title:
                row.append(
                    f"  {clean_title}",
                    style=Style(bold=not muted and has_body, dim=muted, meta=click),
                )

            meta_parts: list[str] = []
            if eid == BASELINE_ID:
                meta_parts.append(self.app.tr("Baseline"))
            elif item.parent_exploration_ids:
                parents = item.parent_exploration_ids
                lineage = (
                    "+".join(f"#{pid}" for pid in parents[:2])
                    if len(parents) <= 2
                    else f"#{parents[0]}+{len(parents) - 1}"
                )
                meta_parts.append(f"← {lineage}")

            status_text = self.app.exploration_status_label(status, item)
            inactive = self.app.inactive_exploration_label(status, item)
            if status == "experimenting" and item.estimated_seconds and not has_body:
                template = "estimated {duration}" if inactive else "Running · est. {duration}"
                timing = self.app.tr(template).format(
                    duration=format_seconds(item.estimated_seconds)
                )
                status_text = f"{status_text} · {timing}" if inactive else timing
            elif (
                not inactive
                and status in ("approved", "exploring")
                and item.prior_stage_durations
                and not has_body
            ):
                status_text = self.app.tr("Stage {stage} · implementing").format(
                    stage=len(item.prior_stage_durations) + 1
                )
            meta_parts.append(status_text)

            row.append("   " + " · ".join(meta_parts), style="dim")
            blocks.append(MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH))

            if summary_line is not None:
                blocks.append(
                    OverviewNoteBlock(summary_line, max_width=PROSE_MAX_WIDTH)
                )

    def format_overview_item_summary(
        self,
        item: ExplorationItem,
        status: str,
        *,
        target_tab: str,
    ) -> Text | None:
        """Build a concise 1–2 line lead takeaway for `item`, linking to `Details →` when long."""
        eid = item.exploration_id or ""
        muted = status in ("retired", "rejected")
        summary = Text()
        if item.adopted_conditions:
            adopted_label = self.app.tr("Adopted {conditions}").format(
                conditions=", ".join(item.adopted_conditions)
            )
            summary.append(adopted_label, style=f"bold {COLOR_GREEN}")

        raw_note = strip_markdown_inline(item.experiment_summary or item.analysis_summary or "")
        if raw_note:
            snippet, truncated = summarize_lead_text(raw_note, OVERVIEW_NOTE_CELLS)
            if summary:
                summary.append(" · ", style="dim")
            summary.append(snippet, style="dim" if muted else "")
            if truncated:
                summary.append(
                    f"  {self.app.tr('Details →')}",
                    style=Style(
                        color=COLOR_BLUE,
                        meta={"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"},
                    ),
                )
            return summary

        if item.measurements:
            footer_text, footer_style = self.app.graph.card_footer(item, status)
            if footer_text:
                if summary:
                    summary.append(" · ", style="dim")
                summary.append(footer_text, style="dim" if muted else footer_style)
                return summary
        if item.branch_stop_reason:
            snippet, _ = summarize_lead_text(item.branch_stop_reason, OVERVIEW_NOTE_CELLS)
            if summary:
                summary.append(" · ", style="dim")
            summary.append(snippet, style="dim")
            return summary
        return summary if summary else None

    def render_cost_view(self, summary: SessionUsageSummary) -> RenderableType:
        """Render a clean KPI strip, 6-column role/model tables, and collapsible member drill-down."""
        budgets = self.app.task_budgets
        if summary.is_empty and not budgets.has_any:
            return Text(self.app.tr("No token or experiment usage recorded yet"), style="dim")

        parts: list[RenderableType] = []
        tot = summary.total

        # Section 1: Clean, breathable KPI strip without nested parenthetical token noise.
        kpi = Text()
        if (
            tot.total_tokens > 0
            or budgets.cost_budget is not None
            or budgets.token_budget is not None
        ):
            kpi.append(f"{self.app.tr('Estimated cost')}  ", style="dim")
            if tot.has_cost or budgets.cost_budget is not None:
                kpi.append(
                    format_usd(tot.cost_usd, partial=bool(summary.unpriced_models)),
                    style=f"bold {COLOR_GREEN}",
                )
                if budgets.cost_budget is not None:
                    kpi.append(f" / {format_usd(budgets.cost_budget)}", style="dim")
            else:
                kpi.append(self.app.tr("Unpriced"), style=f"bold {COLOR_AMBER}")

            kpi.append(f"      {self.app.tr('Total tokens')}  ", style="dim")
            kpi.append(format_token_count(tot.total_tokens), style="bold")
            if budgets.token_budget is not None:
                kpi.append(f" / {format_token_count(budgets.token_budget)}", style="dim")
            if tot.turns > 0:
                kpi.append(
                    " · " + self.app.tr("{turns} calls").format(turns=tot.turns),
                    style="dim",
                )

            if tot.cache_hit_rate is not None:
                pct = tot.cache_hit_rate * 100.0
                hit_style = (
                    f"bold {COLOR_GREEN}"
                    if pct >= 50.0
                    else (COLOR_AMBER if pct >= 20.0 else "dim")
                )
                kpi.append(f"      {self.app.tr('Cache hit')}  ", style="dim")
                kpi.append(f"{pct:.0f}%", style=hit_style)

        if (summary.active_seconds and summary.active_seconds >= 1.0) or budgets.time_budget is not None:
            if kpi:
                kpi.append("      ")
            kpi.append(f"{self.app.tr('Active runtime')}  ", style="dim")
            kpi.append(format_seconds(round(summary.active_seconds or 0.0)))
            if budgets.time_budget is not None:
                kpi.append(f" / {format_seconds(round(budgets.time_budget))}", style="dim")

        if summary.experiment_seconds > 0:
            if kpi:
                kpi.append("      ")
            kpi.append(f"{self.app.tr('Experiment compute')}  ", style="dim")
            wall_str = format_seconds(summary.experiment_seconds)
            if summary.experiment_unit_seconds > summary.experiment_seconds:
                unit_str = format_seconds(summary.experiment_unit_seconds)
                kpi.append(
                    self.app.tr("{wall} ({units} unit-time)").format(
                        wall=wall_str, units=unit_str
                    ),
                    style=COLOR_AMBER,
                )
            else:
                kpi.append(wall_str, style=COLOR_AMBER)
        if kpi:
            parts.append(MaxWidthBlock(kpi, max_width=TABLE_MAX_WIDTH))

        if summary.unpriced_models:
            unpriced_line = Text()
            unpriced_line.append(f"{self.app.tr('Unpriced models')}  ", style=COLOR_AMBER)
            unpriced_line.append(
                self.app.tr("{models} (set rates in ~/.config/fore-rsi/pricing.toml)").format(
                    models=", ".join(summary.unpriced_models)
                ),
                style="dim",
            )
            parts.append(MaxWidthBlock(unpriced_line, max_width=PROSE_MAX_WIDTH))

        # Section 2: Concise 6-column role breakdown table.
        if summary.by_role:
            if parts:
                parts.append(Text(""))
            parts.append(section_heading(self.app.tr("By role")))
            parts.append(
                MaxWidthBlock(
                    self.build_usage_table(
                        self.app.tr("Role"),
                        list(summary.by_role.items()),
                        total=tot,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

        # Section 3: Concise 6-column model breakdown table with resolved per-1M USD rates.
        if summary.by_model:
            if parts:
                parts.append(Text(""))
            parts.append(
                section_heading(
                    self.app.tr("By model"),
                    self.app.tr("($/1M: in/cache/out, ↑ tiered)"),
                )
            )
            parts.append(
                MaxWidthBlock(
                    self.build_usage_table(
                        self.app.tr("Model"),
                        list(summary.by_model.items()),
                        total=tot,
                        show_rates=True,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

        # Section 4: Per-exploration node cost and token breakdown (with session overhead row).
        if summary.by_node:
            if parts:
                parts.append(Text(""))
            item_names = {
                item.exploration_id: (
                    self.app.tr("Baseline") if item.exploration_id == BASELINE_ID else item.name
                )
                for item in self.app.items
                if item.exploration_id is not None
            }
            node_rows: list[tuple[str, TokenUsage]] = [
                (
                    f"#{node_id} {item_names[node_id]}" if node_id in item_names else f"#{node_id}",
                    node_usage,
                )
                for node_id, node_usage in summary.by_node.items()
            ]
            overhead = session_overhead_usage(summary)
            if overhead.total_tokens > 0 or overhead.cost_usd > 0.0:
                node_rows.append((self.app.tr("Session overhead"), overhead))
            parts.append(section_heading(self.app.tr("By node")))
            parts.append(
                MaxWidthBlock(
                    self.build_usage_table(
                        self.app.tr("Node"),
                        node_rows,
                        total=tot,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

        # Section 5: Collapsible per-member drill-down.
        if summary.members:
            if parts:
                parts.append(Text(""))
            parts.extend(self.render_collapsible_members(summary))

        return Group(*parts)

    def build_usage_table(
        self,
        label_header: str,
        rows: list[tuple[str, TokenUsage]],
        *,
        total: TokenUsage,
        show_rates: bool = False,
    ) -> Table:
        """Render a calm 6-column usage breakdown combining input tokens and cache-hit rate."""
        use_cost_share = total.fully_priced and total.cost_usd > 0.0
        sorted_rows = sorted(
            rows,
            key=lambda pair: (
                -(pair[1].cost_usd if use_cost_share else pair[1].total_tokens),
                pair[0],
            ),
        )
        table = Table(
            expand=True,
            padding=(0, 2),
            border_style="dim",
            header_style="bold dim",
            pad_edge=False,
            box=None,
        )
        table.add_column(label_header, ratio=2)
        if show_rates:
            table.add_column(self.app.tr("Rate ($/1M)"), justify="right")
        table.add_column(self.app.tr("Share"), width=15)
        if not show_rates:
            table.add_column(self.app.tr("Calls"), justify="right")
        table.add_column(self.app.tr("Input (cached)"), justify="right")
        table.add_column(self.app.tr("Output"), justify="right")
        table.add_column(self.app.tr("Est. cost"), justify="right")

        denom = total.cost_usd if use_cost_share else float(max(1, total.total_tokens))
        bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE
        for name, u in sorted_rows:
            numer = u.cost_usd if use_cost_share else float(u.total_tokens)
            ratio = min(1.0, max(0.0, numer / denom)) if denom > 0 else 0.0
            filled = round(ratio * 8)
            share_cell = Text.assemble(
                ("█" * filled, bar_color),
                ("░" * (8 - filled), "dim"),
                (f" {ratio * 100:3.0f}%", "dim"),
            )
            prompt_tokens = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
            input_cell = Text(format_token_count(prompt_tokens))
            if u.cache_read_tokens > 0 and u.cache_hit_rate is not None:
                input_cell.append(f" ({u.cache_hit_rate * 100:.0f}%)", style="dim")

            row_cells: list[RenderableType] = [Text(name, style="bold")]
            if show_rates:
                pricing = resolve_model_pricing(name)
                row_cells.append(
                    Text(format_model_rate(pricing), style="dim")
                    if pricing is not None
                    else Text("—", style="dim")
                )
            row_cells.append(share_cell)
            if not show_rates:
                row_cells.append(Text(str(u.turns), style="dim"))
            row_cells.extend(
                (
                    input_cell,
                    Text(format_token_count(u.output_tokens)),
                    self.format_cost_cell(u),
                )
            )
            table.add_row(*row_cells)
        return table

    def render_collapsible_members(self, summary: SessionUsageSummary) -> list[RenderableType]:
        """Render a clickable 1-line toggle and optional per-agent token/cost table."""
        header = self.collapsible_header(
            self.app.tr("Members"),
            expanded=self.members_expanded,
            action="app.toggle_members",
            badge=str(len(summary.members)),
        )
        if not self.members_expanded:
            return [header]

        ordered = sorted(
            summary.members,
            key=lambda m: (-m.usage.cost_usd, -m.usage.total_tokens, m.workgroup, m.agent),
        )
        table = Table(
            expand=True,
            padding=(0, 2),
            border_style="dim",
            header_style="bold dim",
            pad_edge=False,
            box=None,
        )
        table.add_column(self.app.tr("Member"), ratio=2)
        table.add_column(self.app.tr("Role"), ratio=1)
        table.add_column(self.app.tr("Harness"), ratio=1)
        table.add_column(self.app.tr("Model"), ratio=2)
        table.add_column(self.app.tr("Calls"), justify="right")
        table.add_column(self.app.tr("Total"), justify="right")
        table.add_column(self.app.tr("Est. cost"), justify="right")
        for member in ordered:
            u = member.usage
            table.add_row(
                Text(f"{member.workgroup}/{member.agent}", style=COLOR_BLUE),
                Text(member.role),
                Text(member.harness, style="dim"),
                Text(", ".join(member.models) or "—", style="dim"),
                Text(str(u.turns), style="dim"),
                Text(format_token_count(u.total_tokens)),
                self.format_cost_cell(u),
            )
        return [header, DisclosureBody(MaxWidthBlock(table, max_width=TABLE_MAX_WIDTH))]

    def render_knowledge_view(self) -> RenderableType:
        """Render expandable session `knowledge` and `meta-knowledge` entries."""
        knowledge_entries: list[KnowledgeEntry] = self.app.knowledge_entries
        meta_entries: list[KnowledgeEntry] = self.app.meta_knowledge_entries
        if not knowledge_entries and not meta_entries:
            return Text(self.app.tr("No knowledge entries yet"), style="dim")

        parts: list[RenderableType] = []
        sections = (
            ("Domain knowledge ({count})", knowledge_entries),
            ("Meta-knowledge ({count})", meta_entries),
        )
        for label_template, entries in sections:
            if not entries:
                continue
            if parts:
                parts.append(Text(""))
            parts.append(section_heading(self.app.tr(label_template).format(count=len(entries))))
            for idx, entry in enumerate(entries):
                if idx > 0:
                    parts.append(Text(""))
                entry_key = f"{entry.kind}/{entry.relative_path}"
                expanded = entry_key in self.expanded_knowledge_keys
                assets = entry.list_asset_files()
                badge = (
                    f"{entry.category_title} · "
                    + self.app.tr("+{count} files").format(count=len(assets))
                    if assets
                    else entry.category_title
                )
                parts.append(
                    self.collapsible_header(
                        entry.title,
                        expanded=expanded,
                        action=f"app.toggle_knowledge_entry({entry_key!r})",
                        badge=badge,
                        indent="  ",
                    )
                )
                if expanded:
                    body = self.render_disclosed_document(
                        entry.path, fallback=entry.summary, title=entry.title
                    )
                    expanded_blocks: list[RenderableType] = [
                        MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH)
                    ]
                    if assets:
                        assets_root = entry.assets_directory.resolve()
                        expanded_blocks.append(Text(""))
                        expanded_blocks.append(
                            Text(
                                self.app.tr("Companion files ({count})").format(count=len(assets)),
                                style="bold",
                            )
                        )
                        for asset in assets:
                            rel_asset = asset.relative_to(assets_root).as_posix()
                            expanded_blocks.append(Text(f"• {rel_asset}", style="cyan"))
                            cached_asset = self.file_cache.get(asset)
                            if cached_asset is not None and cached_asset[3] is not None:
                                expanded_blocks.append(
                                    MaxWidthBlock(cached_asset[3], max_width=TABLE_MAX_WIDTH)
                                )
                    parts.append(DisclosureBody(Group(*expanded_blocks)))
                elif entry.summary:
                    snippet, _ = summarize_lead_text(entry.summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            Text(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_shared_view(self) -> RenderableType:
        """Render expandable cross-workgroup messages and files from `<session>/shared/`."""
        entries: list[SharedDocEntry] = self.app.shared_entries
        if not entries:
            return Text(self.app.tr("No messages in message space yet"), style="dim")

        by_group: dict[str, list[SharedDocEntry]] = defaultdict(list)
        for entry in entries:
            by_group[entry.group].append(entry)

        group_order = sorted(by_group, key=lambda g: (0 if g == "" else 1, g))
        parts: list[RenderableType] = []
        for group in group_order:
            group_entries = by_group[group]
            if not group_entries:
                continue
            if parts:
                parts.append(Text(""))
            heading = (
                self.app.tr("Message space ({count})").format(count=len(group_entries))
                if group == ""
                else f"{group} ({len(group_entries)})"
            )
            parts.append(section_heading(heading))
            for idx, entry in enumerate(group_entries):
                if idx > 0:
                    parts.append(Text(""))
                expanded = entry.key in self.expanded_shared_keys
                parts.append(
                    self.collapsible_header(
                        entry.title,
                        expanded=expanded,
                        action=f"app.toggle_shared_entry({entry.key!r})",
                        badge=entry.badge,
                        indent="  ",
                    )
                )
                if expanded:
                    body = self.render_disclosed_document(
                        entry.path,
                        fallback=self.app.tr("Loading report…"),
                        title=entry.title if entry.is_markdown else None,
                    )
                    max_w = PROSE_MAX_WIDTH if entry.is_markdown else TABLE_MAX_WIDTH
                    parts.append(DisclosureBody(MaxWidthBlock(body, max_width=max_w)))
                elif entry.summary:
                    snippet, _ = summarize_lead_text(entry.summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            Text(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_disclosed_document(
        self, path: Path, *, fallback: str, title: str | None
    ) -> RenderableType:
        """Render a cached preview, omitting a leading Markdown heading that repeats the title."""
        cached = self.file_cache.get(path)
        if cached is None or cached[3] is None:
            return Text(fallback, style="dim")
        if title is None:
            return cached[3]

        source = cached[2].lstrip("\ufeff").lstrip()
        while comment := HTML_COMMENT_RE.match(source):
            source = source[comment.end():].lstrip()
        heading, _, body = source.partition("\n")
        prefix = re.match(r"#{1,6}[ \t]+", heading)
        if prefix and HTML_COMMENT_RE.sub("", heading[prefix.end():]).strip() == title:
            stripped_body = body.strip()
            return self.cached_markdown(stripped_body) if stripped_body else Text(fallback, style="dim")
        return cached[3]

    # ------------------------------------------------------------------
    # Exploration node views: `Proposal` and `Experiments`
    # ------------------------------------------------------------------

    def localize_workgroup(self, workgroup_name: str) -> str:
        """Localize `workgroup-N` to `工作组-N` in Chinese mode, matching the left sidebar."""
        if self.app.language == "zh" and workgroup_name.startswith("workgroup-"):
            suffix = workgroup_name.removeprefix("workgroup-")
            if suffix:
                return f"工作组-{suffix}"
        return workgroup_name

    def render_node_header_block(self, item: ExplorationItem) -> list[RenderableType]:
        """Build the 2-line node banner: `#ID  Title · Status` + team & metadata subtitle."""
        status = self.app.display_status(item)
        _, color = STATUS_STYLES[status]
        glyph = STATUS_GLYPHS.get(status, "◦")
        status_style = "dim" if status in ("retired", "rejected") else (color if color != "default" else "")

        header = Text()
        header.append(f"#{item.exploration_id}", style=f"bold {COLOR_BLUE}")
        if item.name:
            header.append(f"  {item.name}", style="bold")
        header.append(f"   {glyph} {self.app.exploration_status_label(status, item)}", style=status_style)

        subtitle_parts: list[str] = []
        if item.reused_from:
            subtitle_parts.append(self.app.tr("Reused {source}").format(source=item.reused_from))
        elif item.workgroup_name or item.explorer_name:
            wg_label = self.localize_workgroup(item.workgroup_name) if item.workgroup_name else ""
            members = " / ".join(m for m in (item.explorer_name, item.checker_name) if m)
            if wg_label and members:
                owner_text = f"{wg_label} ({members})"
            else:
                owner_text = wg_label or members
            subtitle_parts.append(f"{self.app.tr('Team')} {owner_text}")
        if item.experimenter_name:
            subtitle_parts.append(f"{self.app.tr('Experimenter')} {item.experimenter_name}")
        if item.parent_exploration_ids:
            parent_ids = ", ".join("#" + parent_id for parent_id in item.parent_exploration_ids)
            subtitle_parts.append(f"{self.app.tr('Parents')} {parent_ids}")
        if timing := self.format_experiment_timing(item):
            subtitle_parts.append(f"{self.app.tr('Duration')} {timing}")
        if (
            item.exploration_id is not None
            and (node_usage := self.app.usage_summary.by_node.get(item.exploration_id)) is not None
            and (node_usage.total_tokens > 0 or node_usage.cost_usd > 0.0)
        ):
            cost_bits: list[str] = []
            if node_usage.has_cost:
                cost_bits.append(
                    format_usd(node_usage.cost_usd, partial=node_usage.unpriced_tokens > 0)
                )
            detail_bits = [
                self.app.tr("{turns} calls").format(turns=node_usage.turns),
                self.app.tr("{tokens} tok").format(
                    tokens=format_token_count(node_usage.total_tokens)
                ),
            ]
            lead = f"{cost_bits[0]} ({' · '.join(detail_bits)})" if cost_bits else " · ".join(detail_bits)
            subtitle_parts.append(f"{self.app.tr('Cost')} {lead}")
        if item.code_workspace_path:
            subtitle_parts.append(self.compact_workspace_path(item.code_workspace_path))

        out: list[RenderableType] = [MaxWidthBlock(header, max_width=TABLE_MAX_WIDTH)]
        if subtitle_parts:
            out.append(
                MaxWidthBlock(
                    Text("  ·  ".join(subtitle_parts), style="dim"),
                    max_width=TABLE_MAX_WIDTH,
                )
            )
        return out

    def render_proposal_view(self, item: ExplorationItem) -> RenderableType:
        """Format node banner, calm conclusions/blockers, editorial proposal, and disclosures."""
        parts: list[RenderableType] = [*self.render_node_header_block(item), Text("")]

        # Section 1: Outcome, adoption, or blocker callouts inside a quiet vertical rail.
        callout = Text()
        if item.analysis_summary:
            summary_style = f"bold {COLOR_GREEN}" if item.adopted_conditions else f"bold {COLOR_BLUE}"
            self.append_meta_line(
                callout,
                self.app.tr("Conclusion"),
                " ".join(item.analysis_summary.split()),
                label_style=summary_style,
                value_style="",
            )
        if item.adopted_conditions:
            self.append_meta_line(
                callout,
                self.app.tr("Adopted conditions"),
                ", ".join(item.adopted_conditions),
                label_style="dim",
                value_style=COLOR_GREEN,
            )
        if item.branch_stop_reason:
            self.append_meta_line(
                callout,
                self.app.tr("Branch stop reason"),
                " ".join(item.branch_stop_reason.split()),
                label_style=f"bold {COLOR_AMBER}",
                value_style="",
            )
        if blocker := self.app.item_blocker(item):
            self.append_meta_line(
                callout,
                self.app.tr("Blocked"),
                blocker,
                label_style=f"bold {COLOR_LAVENDER}",
                value_style=COLOR_LAVENDER,
            )
        if callout:
            parts.append(DisclosureBody(MaxWidthBlock(callout, max_width=PROSE_MAX_WIDTH)))
            parts.append(Text(""))

        # Section 2: Plain-language proposal summary constrained to comfortable reading width.
        parts.append(MaxWidthBlock(self.cached_markdown(item.description), max_width=PROSE_MAX_WIDTH))

        # Section 3: Grouped collapsible engineering details (`Experiment request`, `Commands`, `Technical record`).
        disclosures: list[list[RenderableType]] = []
        if item.experiment_spec:
            disclosures.append(self.render_collapsible_spec(item.experiment_spec))
        if item.experiment_commands:
            disclosures.append(self.render_collapsible_commands(item.experiment_commands))
        if record_group := self.render_collapsible_record(item):
            disclosures.append(record_group)
        self.append_disclosure_groups(parts, disclosures)
        return Group(*parts)

    def render_experiments_view(self, item: ExplorationItem) -> RenderableType:
        """Format node banner, calm outcome summary, metric table, and progressive disclosures."""
        parts: list[RenderableType] = [*self.render_node_header_block(item), Text("")]
        status = self.app.display_status(item)
        inactive = self.app.inactive_exploration_label(status, item)

        # Section 1: Calm normal-weight outcome summary (never multi-line bold walls).
        if item.experiment_summary:
            summary_line = Text()
            summary_line.append(f"{self.app.tr('Outcome')}  ", style=f"bold {COLOR_BLUE}")
            summary_line.append(" ".join(item.experiment_summary.split()))
            parts.append(MaxWidthBlock(summary_line, max_width=PROSE_MAX_WIDTH))
        elif status == "experimenting" and not inactive:
            parts.append(Text(self.app.tr("Experiment running…"), style=f"bold {COLOR_SKY}"))
        elif status == "queued_for_experiment" and not inactive:
            parts.append(Text(self.app.tr("Queued for experiment"), style=f"bold {COLOR_AMBER}"))
        elif not item.measurements and not item.experiment_result:
            parts.append(Text(self.app.tr("No experiment result yet"), style="dim"))

        # Section 2: Condition-grouped measurements constrained to comfortable width.
        if item.measurements:
            parts.append(Text(""))
            parts.extend(self.render_measurements(item))

        # Section 3 & 4: Experiment notes (inline when short or unmeasured, collapsible when lengthy) + disclosures.
        disclosures: list[list[RenderableType]] = []
        if item.experiment_result:
            collapse_notes = bool(item.measurements) and (
                len(item.experiment_result) > LONG_EXPERIMENT_RESULT_CHARS
                or item.experiment_result.count("\n") >= 10
            )
            if collapse_notes:
                disclosures.append(self.render_collapsible_result(item.experiment_result))
            else:
                parts.append(Text(""))
                parts.append(section_heading(self.app.tr("Experiment details")))
                parts.append(
                    MaxWidthBlock(
                        self.cached_markdown(item.experiment_result),
                        max_width=PROSE_MAX_WIDTH,
                        indent="  ",
                    )
                )

        if item.experiment_commands:
            disclosures.append(self.render_collapsible_commands(item.experiment_commands))
        if item.experiment_spec:
            disclosures.append(self.render_collapsible_spec(item.experiment_spec))
        self.append_disclosure_groups(parts, disclosures)

        return (
            Group(*parts)
            if parts
            else Text(self.app.tr("No experiment result yet"), style="dim")
        )

    def render_measurements(self, item: ExplorationItem) -> list[RenderableType]:
        """Build condition-grouped `Measurements` tables comparing against `#0` and direct parents."""
        items_by_id = {
            it.exploration_id: it for it in self.app.items if it.exploration_id is not None
        }
        direct_parents = list(dict.fromkeys(item.parent_exploration_ids))
        non_baseline_parents = [pid for pid in direct_parents if pid != BASELINE_ID]

        if item.exploration_id == BASELINE_ID:
            has_external_control = any(
                (base := self.app.baselines.get(comparison_key(r))) is not None
                and base.source.exploration_id != BASELINE_ID
                for r in item.measurements
            )
            reference_targets: list[str] = [BASELINE_ID] if has_external_control else []
        else:
            reference_targets = [BASELINE_ID, *non_baseline_parents]

        by_condition: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
        control_entries: list[tuple[str, str, list]] = []
        for result in item.measurements:
            by_condition[result.condition].append(result)
            if result.parents:
                short_unit = compact_metric_unit(result.unit)
                control_entries.append(
                    (
                        result.condition,
                        f"{result.metric} ({short_unit or result.unit})",
                        result.parents,
                    )
                )

        avail_width = self.available_content_width()
        max_ref_cols = max(2, (avail_width - 48) // 20)
        ref_chunks: list[list[str]] = (
            split_balanced_chunks(reference_targets, max_ref_cols)
            if reference_targets
            else [[]]
        )
        multi_condition = len(by_condition) > 1 or len(item.measurements) > 1

        blocks: list[RenderableType] = [section_heading(self.app.tr("Measurements"))]
        for chunk_idx, ref_chunk in enumerate(ref_chunks):
            if chunk_idx > 0:
                blocks.append(Text(""))
            table = Table(
                expand=False,
                padding=(0, 2) if len(ref_chunk) >= 3 else (0, 3),
                border_style="dim",
                header_style="bold dim",
                pad_edge=False,
                box=None,
            )
            table.add_column(
                self.app.tr("Metric"),
                min_width=24,
                max_width=max(36, avail_width - 14 - len(ref_chunk) * 18),
                no_wrap=True,
                overflow="ellipsis",
            )
            table.add_column(self.app.tr("Measured value"), justify="right", no_wrap=True)
            for pid in ref_chunk:
                table.add_column(
                    self.format_reference_column_header(item, pid, items_by_id=items_by_id),
                    justify="right",
                    no_wrap=True,
                )

            blank_row = [Text("") for _ in range(2 + len(ref_chunk))]
            for group_idx, (condition, group_results) in enumerate(by_condition.items()):
                if multi_condition:
                    if group_idx > 0:
                        table.add_row(*blank_row)
                    cond_row = [
                        Text(f"◆ {condition}", style=f"bold {COLOR_BLUE}"),
                        *[Text("") for _ in range(1 + len(ref_chunk))],
                    ]
                    table.add_row(*cond_row)
                for result in group_results:
                    metric_cell = self.format_measurement_metric_cell(
                        condition, result, multi_condition=multi_condition
                    )
                    value_cell = self.format_measured_value_cell(result)
                    ref_cells = [
                        self.format_reference_comparison_cell(
                            item,
                            result,
                            pid,
                            items_by_id=items_by_id,
                        )
                        for pid in ref_chunk
                    ]
                    table.add_row(metric_cell, value_cell, *ref_cells)

            blocks.append(MaxWidthBlock(table, max_width=avail_width, indent="  "))

        if control_entries:
            blocks.append(Text(""))
            blocks.extend(self.render_collapsible_controls(control_entries))
        return blocks

    def format_reference_column_header(
        self,
        item: ExplorationItem,
        pid: str,
        *,
        items_by_id: dict[str, ExplorationItem],
    ) -> Text:
        """Format a clickable column header (`较 #0`, `较 #29`) jumping to `#pid`."""
        if item.exploration_id == BASELINE_ID:
            label = self.app.tr("Control baseline")
            return Text(label, style="bold dim", no_wrap=True)
        label = self.app.tr("vs #{id}").format(id=pid)
        if pid in items_by_id:
            return Text(
                label,
                style=Style(
                    color=COLOR_BLUE,
                    bold=True,
                    meta={"@click": f"app.jump_to_node({pid!r}, 'experiment')"},
                ),
                no_wrap=True,
            )
        return Text(label, style="bold dim", no_wrap=True)

    @staticmethod
    def format_measurement_metric_cell(
        condition: str,
        result: ExperimentMetricResult,
        *,
        multi_condition: bool,
    ) -> Text:
        """Format `<metric> (<short_unit>) ↑/↓` for one row of the `Measurements` table."""
        arrow = "↑" if result.direction == "higher" else "↓"
        short_unit = compact_metric_unit(result.unit)
        metric_cell = Text()
        if multi_condition:
            metric_cell.append("  ")
        else:
            metric_cell.append(f"{condition} · ", style=COLOR_BLUE)
        metric_cell.append(result.metric)
        if short_unit:
            metric_cell.append(f" ({short_unit}) ", style="dim")
        else:
            metric_cell.append(" ")
        metric_cell.append(arrow, style=COLOR_SKY)
        return metric_cell

    def format_measured_value_cell(self, result: ExperimentMetricResult) -> Text:
        """Format the current node's own measured value with semantic status styling."""
        if result.status == "failed":
            status_label = self.app.tr("Failed")
            val_str = (
                status_label
                if result.value is None
                else f"{format_overview_number(result.value)} ({status_label})"
            )
            return Text(val_str, style=COLOR_ROSE, no_wrap=True)
        if result.status == "reference":
            status_label = self.app.tr("Reference only")
            val_str = (
                status_label
                if result.value is None
                else f"{format_overview_number(result.value)} ({status_label})"
            )
            return Text(val_str, style=COLOR_AMBER, no_wrap=True)
        return Text(
            "—" if result.value is None else format_overview_number(result.value),
            style="bold",
            no_wrap=True,
        )

    def format_reference_comparison_cell(
        self,
        item: ExplorationItem,
        result: ExperimentMetricResult,
        pid: str,
        *,
        items_by_id: dict[str, ExplorationItem],
    ) -> Text:
        """Format `+gain% (ref_val)` comparing `result` against `#0` or direct parent `#pid`."""
        key = comparison_key(result)
        if item.exploration_id == BASELINE_ID:
            baseline = self.app.baselines.get(key)
            if baseline is not None and baseline.source.exploration_id != BASELINE_ID:
                tag = self.app.tr("control #{source}").format(
                    source=baseline.source.exploration_id
                )
                return Text(
                    f"{format_overview_number(baseline.value)} ({tag})",
                    style="dim",
                    no_wrap=True,
                )
            return Text("—", style="dim", no_wrap=True)

        ref_value: float | None = None
        ref_status = "missing"
        ref_note = ""

        # Priority 1: Explicit same-run control recorded on `result.parents` for `#pid`.
        control = next((c for c in result.parents if c.exploration_id == pid), None)
        if control is not None:
            ref_value = control.value
            ref_status = "valid"
        elif pid == BASELINE_ID:
            baseline = self.app.baselines.get(key)
            if baseline is not None:
                ref_value = baseline.value
                ref_status = "valid"
                if baseline.source.exploration_id != BASELINE_ID:
                    ref_note = f"#{baseline.source.exploration_id}"
            elif (base_item := items_by_id.get(BASELINE_ID)) is not None and any(
                comparison_key(m) == key and m.status == "failed" for m in base_item.measurements
            ):
                ref_status = "failed"
        elif (parent_item := items_by_id.get(pid)) is not None:
            matches = [m for m in parent_item.measurements if comparison_key(m) == key]
            valid_match = next(
                (m for m in matches if m.status == "valid" and m.value is not None),
                None,
            )
            ref_match = next(
                (m for m in matches if m.status == "reference" and m.value is not None),
                None,
            )
            if valid_match is not None:
                ref_value = valid_match.value
                ref_status = "valid"
            elif ref_match is not None:
                ref_value = ref_match.value
                ref_status = "reference"
            elif any(m.status == "failed" for m in matches):
                ref_status = "failed"

        if ref_status == "missing" or (ref_status != "failed" and ref_value is None):
            return Text("—", style="dim", no_wrap=True)
        if ref_status == "failed":
            return Text(self.app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
        assert ref_value is not None
        ref_str = format_overview_number(ref_value)
        if ref_status == "reference":
            return Text(
                f"({ref_str} {self.app.tr('ref')})",
                style="dim",
                no_wrap=True,
            )
        if ref_note:
            ref_str = f"{ref_str}·{ref_note}"

        gain = relative_improvement_percent(result, ref_value)
        if gain is None:
            return Text(f"({ref_str})", style="dim", no_wrap=True)
        gain_label = format_improvement_percent(gain)
        if gain > 0.05:
            return Text.assemble(
                (gain_label, f"bold {COLOR_GREEN}"),
                (f" ({ref_str})", "dim"),
                no_wrap=True,
            )
        if gain < -0.05:
            return Text.assemble(
                (gain_label, COLOR_ROSE),
                (f" ({ref_str})", "dim"),
                no_wrap=True,
            )
        return Text.assemble(("0%", "dim"), (f" ({ref_str})", "dim"), no_wrap=True)

    def render_collapsible_result(self, result_md: str) -> list[RenderableType]:
        """Render a clickable toggle for lengthy Markdown `experiment_result` notes."""
        header = self.collapsible_header(
            self.app.tr("Experiment details"),
            expanded=self.result_expanded,
            action="app.toggle_experiment_result",
        )
        return (
            [
                header,
                DisclosureBody(
                    MaxWidthBlock(self.cached_markdown(result_md), max_width=PROSE_MAX_WIDTH)
                ),
            ]
            if self.result_expanded
            else [header]
        )

    def render_collapsible_spec(self, spec: str) -> list[RenderableType]:
        """Render a minimal clickable toggle and optional guide-railed Markdown experiment spec."""
        header = self.collapsible_header(
            self.app.tr("Experiment request"),
            expanded=self.spec_expanded,
            action="app.toggle_spec",
        )
        return (
            [
                header,
                DisclosureBody(
                    MaxWidthBlock(self.cached_markdown(spec), max_width=PROSE_MAX_WIDTH)
                ),
            ]
            if self.spec_expanded
            else [header]
        )

    def render_collapsible_commands(self, commands: list[str]) -> list[RenderableType]:
        """Render a minimal clickable toggle and optional guide-railed shell command list."""
        header = self.collapsible_header(
            self.app.tr("Commands"),
            expanded=self.commands_expanded,
            action="app.toggle_commands",
            badge=str(len(commands)),
        )
        if not self.commands_expanded:
            return [header]

        cmd_text = Text()
        for idx, command in enumerate(commands):
            if idx:
                cmd_text.append("\n\n")
            lines = command.strip().splitlines()
            for line_idx, line in enumerate(lines):
                if line_idx == 0:
                    cmd_text.append("$ ", style=f"bold {COLOR_BLUE}")
                else:
                    cmd_text.append("  ")
                cmd_text.append(line)
                if line_idx + 1 < len(lines):
                    cmd_text.append("\n")
        return [header, DisclosureBody(MaxWidthBlock(cmd_text, max_width=TABLE_MAX_WIDTH))]

    def render_collapsible_record(self, item: ExplorationItem) -> list[RenderableType]:
        """Render a clickable toggle for the node's detailed `record.md` engineering notes."""
        record_path = self.item_record_path(item)
        if record_path is None or (
            record_path not in self.file_cache and not record_path.is_file()
        ):
            return []
        header = self.collapsible_header(
            self.app.tr("Technical record"),
            expanded=self.record_expanded,
            action="app.toggle_record",
        )
        if not self.record_expanded:
            return [header]
        cached = self.file_cache.get(record_path)
        body: RenderableType = (
            cached[3]
            if cached is not None and cached[3] is not None
            else Text(self.app.tr("Loading report…"), style="dim")
        )
        return [header, DisclosureBody(MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH))]

    def render_collapsible_controls(
        self, control_entries: list[tuple[str, str, list]],
    ) -> list[RenderableType]:
        """Render a clickable toggle for measured parent control baselines."""
        total = sum(len(parents) for _, _, parents in control_entries)
        header = self.collapsible_header(
            self.app.tr("Parent controls"),
            expanded=self.controls_expanded,
            action="app.toggle_controls",
            badge=str(total),
        )
        if not self.controls_expanded:
            return [header]

        details = Text()
        for idx, (condition, metric_label, parents) in enumerate(control_entries):
            if idx:
                details.append("\n")
            details.append(f"{condition} · {metric_label}\n", style="bold")
            for parent in parents:
                details.append(f"  #{parent.exploration_id}: ", style=f"bold {COLOR_BLUE}")
                details.append(f"{parent.value}")
                details.append(f" · {parent.evidence}\n", style="dim")
        return [header, DisclosureBody(MaxWidthBlock(details, max_width=PROSE_MAX_WIDTH))]

    # ------------------------------------------------------------------
    # Shared formatting and Markdown file-caching helpers
    # ------------------------------------------------------------------

    @staticmethod
    def append_disclosure_groups(
        parts: list[RenderableType],
        groups: list[list[RenderableType]],
    ) -> None:
        """Append collapsible groups compactly, adding spacing only around expanded bodies."""
        non_empty = [group for group in groups if group]
        if not non_empty:
            return
        if parts:
            parts.append(Text(""))
        for idx, group in enumerate(non_empty):
            parts.extend(group)
            if len(group) > 1 and idx + 1 < len(non_empty):
                parts.append(Text(""))

    def collapsible_header(
        self,
        title: str,
        *,
        expanded: bool,
        action: str,
        badge: str = "",
        indent: str = "",
    ) -> Text:
        """Build a clean minimal `▸/▾ Title  badge` clickable disclosure header."""
        link_style = Style(color=COLOR_BLUE, bold=expanded, meta={"@click": action})
        icon = "▾" if expanded else "▸"
        header = Text(indent)
        header.append(f"{icon} {title}", style=link_style)
        if badge:
            header.append(f"  {badge}", style="dim")
        return header

    def item_record_path(self, item: ExplorationItem) -> Path | None:
        """Return `<session>/explorations/<id>-<name>/record.md` for `item`, or `None`."""
        if item.exploration_id is None:
            return None
        return self.app.pool.exploration_record_path(item.exploration_id, name=item.name)

    def compact_workspace_path(self, raw_path: str) -> str:
        """Shorten `raw_path` relative to `session_directory` or `~` for quiet metadata display."""
        try:
            resolved = Path(raw_path).resolve()
        except OSError:
            return raw_path
        if resolved.is_relative_to(self.app.session_directory):
            return str(resolved.relative_to(self.app.session_directory))
        home = Path.home().resolve()
        if resolved.is_relative_to(home):
            return f"~/{resolved.relative_to(home)}"
        return raw_path

    def format_cost_cell(self, usage: TokenUsage) -> Text:
        """Format a USD cost cell (`$1.32`, `Unpriced`, or `—`) for usage breakdown tables."""
        if usage.has_cost:
            return Text(
                format_usd(usage.cost_usd, partial=usage.unpriced_tokens > 0),
                style=f"bold {COLOR_GREEN}",
            )
        if usage.unpriced_tokens > 0:
            return Text(self.app.tr("Unpriced"), style=COLOR_AMBER)
        return Text("—", style="dim")

    def format_experiment_timing(self, item: ExplorationItem) -> str | None:
        """Return localized concrete estimated/actual/prior durations when recorded."""
        parts: list[str] = []
        if item.estimated_seconds is not None:
            parts.append(
                self.app.tr("estimated {duration}").format(
                    duration=format_seconds(item.estimated_seconds)
                )
            )
        if item.experiment_duration_seconds is not None:
            parts.append(
                self.app.tr("actual {duration}").format(
                    duration=format_seconds(item.experiment_duration_seconds)
                )
            )
        if item.prior_stage_durations:
            recorded = [format_seconds(s) for s in item.prior_stage_durations if s > 0]
            if recorded:
                parts.append(
                    self.app.tr("prior stages: {stages}").format(stages=" → ".join(recorded))
                )
            else:
                parts.append(
                    self.app.tr("prior stages: {count}").format(
                        count=len(item.prior_stage_durations)
                    )
                )
        return " · ".join(parts) if parts else None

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
        """Return a cached `CleanMarkdown` instance for `source`, bounding cache size."""
        cached = self.markdown_cache.get(source)
        if cached is not None:
            return cached
        if len(self.markdown_cache) >= 64:
            self.markdown_cache.clear()
        rendered = CleanMarkdown(source)
        self.markdown_cache[source] = rendered
        return rendered

    async def cache_markdown_file(
        self,
        path: Path,
        root: Path | None,
        *,
        allow_binary: bool = False,
    ) -> tuple[bool, str]:
        """Update `self.file_cache[path]` when `(mtime_ns, size)` changes, returning `(changed, error)`."""
        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            removed = self.file_cache.pop(path, None) is not None
            return (removed, "")

        cached = self.file_cache.get(path)
        if cached is not None and cached[:2] == signature:
            return (False, "")

        try:
            if allow_binary:
                text, is_binary = await asyncio.to_thread(
                    read_companion_preview, path, root
                )
                if is_binary:
                    rendered_md: Markdown | None = CleanMarkdown(
                        f"*({stat.st_size:,} bytes binary file)*"
                    )
                    self.file_cache[path] = (signature[0], signature[1], "", rendered_md)
                    return (True, "")
            else:
                text = await asyncio.to_thread(read_document, path, root)
            stripped = text.strip()
            if not stripped:
                rendered_md = None
            elif path.suffix.lower() in (".md", ".markdown"):
                rendered_md = CleanMarkdown(stripped)
            else:
                lexer = {
                    ".py": "python",
                    ".sh": "bash",
                    ".bash": "bash",
                    ".cu": "cpp",
                    ".cuh": "cpp",
                    ".cpp": "cpp",
                    ".cc": "cpp",
                    ".c": "c",
                    ".h": "c",
                    ".hpp": "cpp",
                    ".rs": "rust",
                    ".sql": "sql",
                    ".patch": "diff",
                    ".diff": "diff",
                    ".json": "json",
                    ".toml": "toml",
                    ".yaml": "yaml",
                    ".yml": "yaml",
                }.get(path.suffix.lower(), "text")
                rendered_md = CleanMarkdown(f"````{lexer}\n{stripped}\n````")
            self.file_cache[path] = (signature[0], signature[1], text, rendered_md)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        """Load expanded shared/knowledge/record entries or Watchdog Markdown when changed."""
        if self.tab == "shared-tab":
            await self.refresh_expanded_shared_files()
            return
        if self.tab == "knowledge-tab":
            await self.refresh_expanded_knowledge_files()
            return
        selected = self.app.selected
        if (
            self.tab == "proposal-tab"
            and self.record_expanded
            and selected is not None
            and not isinstance(selected, Path)
        ):
            record_path = self.item_record_path(selected)
            if record_path is not None:
                changed, _ = await self.cache_markdown_file(
                    record_path, self.app.pool.directory.resolve()
                )
                if changed and self.app.selected == selected and self.tab == "proposal-tab":
                    self.show_selection()
            return
        if not isinstance(selected, Path):
            return

        changed, error = await self.cache_markdown_file(
            selected, self.app.watchdog_reports.directory
        )
        if self.app.selected != selected:
            return
        if changed or error != self.read_error:
            self.read_error = error
            self.show_selection()

    async def refresh_expanded_shared_files(self) -> None:
        """Load and cache any expanded `Message space` documents or files when changed."""
        updated = False
        for entry in self.app.shared_entries:
            if entry.key not in self.expanded_shared_keys:
                continue
            changed, _ = await self.cache_markdown_file(entry.path, entry.root)
            updated = updated or changed
        if updated and self.tab == "shared-tab":
            self.show_selection()

    async def refresh_expanded_knowledge_files(self) -> None:
        """Load and cache any expanded session knowledge Markdown and companion files when changed."""
        all_entries = (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
        updated = False
        for entry in all_entries:
            entry_key = f"{entry.kind}/{entry.relative_path}"
            if entry_key not in self.expanded_knowledge_keys:
                continue
            entry_root = entry.path.parent.parent.resolve()
            changed, _ = await self.cache_markdown_file(entry.path, entry_root)
            updated = updated or changed
            for asset in entry.list_asset_files():
                asset_changed, _ = await self.cache_markdown_file(
                    asset, entry_root, allow_binary=True
                )
                updated = updated or asset_changed
        if updated and self.tab == "knowledge-tab":
            self.show_selection()


class SelectableBody(Static):
    """Width-aware Rich renderable surface supporting mouse text selection and `@click` actions."""

    def __init__(self, *, id: str | None = None) -> None:
        """Initialize an empty selectable body widget."""
        super().__init__(id=id, markup=False)
        self.raw_renderable: RenderableType = Text("")
        self.cached_width: int = -1
        self.cached_lines: int = 1
        self.cached_visual: Content | None = None

    def set_renderable(self, renderable: RenderableType) -> None:
        """Store `renderable`, invalidate cached visual strips, and trigger layout refresh."""
        self.raw_renderable = renderable
        self.cached_width = -1
        self.cached_visual = None
        self.refresh(layout=True)

    def on_resize(self, event: events.Resize) -> None:
        """Re-wrap `self.raw_renderable` whenever the container width changes."""
        if event.size.width > 0 and event.size.width != self.cached_width:
            self.cached_visual = None
            self.refresh(layout=True)

    def on_show(self) -> None:
        """Re-wrap `self.raw_renderable` if the terminal resized while this tab was hidden."""
        if self.content_size.width > 0 and self.content_size.width != self.cached_width:
            self.cached_visual = None
            self.refresh(layout=True)

    def ensure_visual(self, width: int) -> Content:
        """Render `self.raw_renderable` into a `Content` visual at `width` if not cached."""
        target_width = max(20, width)
        if self.cached_visual is None or target_width != self.cached_width:
            self.cached_width = target_width
            rendered = renderable_to_selectable_text(
                self.app.console, self.raw_renderable, target_width
            )
            self.cached_lines = rendered.plain.count("\n") + 1
            self.cached_visual = Content.from_rich_text(rendered, console=self.app.console)
        return self.cached_visual

    def render(self) -> Content:
        """Return the current width-wrapped `Content` visual with selection offsets intact."""
        width = self.content_size.width or max(20, self.app.size.width - 4)
        return self.ensure_visual(width)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Return exact wrapped line count at `width` for `VerticalScroll` sizing."""
        self.ensure_visual(width)
        return self.cached_lines

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Extract mouse-selected characters from the rendered `Content` visual."""
        width = self.content_size.width or max(20, self.app.size.width - 4)
        return selection.extract(str(self.ensure_visual(width))), "\n"


class MaxWidthBlock:
    """Cap `renderable` to a comfortable reading measure (`max_width`) with optional `indent`."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int = PROSE_MAX_WIDTH,
        indent: str = "",
    ) -> None:
        """Bind `renderable`, maximum total width, and optional left `indent`."""
        self.renderable = renderable
        self.max_width = max_width
        self.indent = indent

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield wrapped lines capped at `self.max_width`."""
        effective = min(options.max_width, self.max_width)
        inner_width = max(16, effective - len(self.indent))
        prefix = Segment(self.indent) if self.indent else None
        newline = Segment.line()
        for line in console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        ):
            if prefix is not None:
                yield prefix
            yield from line
            yield newline


class OverviewNoteBlock:
    """Render an exploration's concise takeaway indented behind a subtle `     │ ` rail."""

    def __init__(self, renderable: RenderableType, *, max_width: int = PROSE_MAX_WIDTH) -> None:
        """Bind `renderable` and maximum total line width."""
        self.renderable = renderable
        self.max_width = max_width

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield lines prefixed with `     │ ` and capped at `self.max_width`."""
        rail_text = "     │ "
        effective = min(options.max_width, self.max_width)
        inner_width = max(16, effective - len(rail_text))
        rail = Segment(rail_text, Style(dim=True))
        newline = Segment.line()
        for line in console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        ):
            yield rail
            yield from line
            yield newline


class DisclosureBody:
    """Render an expanded collapsible body inside a quiet `  │ ` left vertical guide rail."""

    def __init__(self, renderable: RenderableType) -> None:
        """Wrap `renderable` so its rendered lines are indented behind a dim vertical bar."""
        self.renderable = renderable

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield trimmed lines of `self.renderable` prefixed with `  │ `."""
        inner_width = max(12, options.max_width - 4)
        lines = console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        )
        while lines and not any(segment.text.strip() for segment in lines[0]):
            lines.pop(0)
        while lines and not any(segment.text.strip() for segment in lines[-1]):
            lines.pop()
        rail = Segment("  │ ", Style(dim=True))
        newline = Segment.line()
        for line in lines:
            yield rail
            yield from line
            yield newline


class CleanCodeBlock(CodeBlock):
    """Render fenced Markdown code blocks on the terminal's native background with a `│` rail."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield syntax-highlighted lines without opaque dark-theme background boxes."""
        code = str(self.text).rstrip()
        inner_width = max(12, options.max_width - 4)
        syntax = Syntax(
            code,
            self.lexer_name,
            theme="ansi_light",
            word_wrap=True,
            background_color="default",
        )
        rail = Segment("  │ ", Style(dim=True))
        newline = Segment.line()
        for line in console.render_lines(syntax, options.update_width(inner_width), pad=False):
            yield rail
            yield from line
            yield newline


class CleanHeading(Heading):
    """Left-align all Markdown heading levels (`h1`–`h6`) without centered banners."""

    LEVEL_ALIGN: ClassVar[dict[str, str]] = {}


class CleanMarkdown(Markdown):
    """Markdown renderer avoiding centered H1 banners and forced black code backgrounds."""

    elements: ClassVar[dict[str, type]] = {
        **Markdown.elements,
        "heading_open": CleanHeading,
        "fence": CleanCodeBlock,
        "code_block": CleanCodeBlock,
    }


def section_heading(title: str, subtitle: str = "") -> Text:
    """Build a calm `▍ Title  subtitle` visual anchor for major sections."""
    heading = Text()
    heading.append("▍ ", style=f"bold {COLOR_BLUE}")
    heading.append(title, style="bold")
    if subtitle:
        heading.append(f"   {subtitle}", style="dim")
    return heading


def display_cell_len(text: str) -> int:
    """Approximate terminal column width of `text` (2 cells for wide CJK chars, 1 otherwise)."""
    total = 0
    for ch in text:
        total += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return total


def summarize_lead_text(text: str, max_cells: int) -> tuple[str, bool]:
    """Extract a clean lead clause/sentence up to `max_cells` display columns without mid-word cuts."""
    single = " ".join(text.split())
    if display_cell_len(single) <= max_cells:
        return single, False

    chars: list[str] = []
    cells = 0
    best_sentence_cut = -1
    best_clause_cut = -1
    best_space_cut = -1
    min_cut_cells = int(max_cells * 0.52)

    for idx, ch in enumerate(single):
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cells + w > max_cells - 1:
            break
        chars.append(ch)
        cells += w
        if cells >= min_cut_cells:
            next_ch = single[idx + 1] if idx + 1 < len(single) else ""
            if ch in "。！？；" or (ch in ".;" and next_ch == " "):
                best_sentence_cut = len(chars)
            elif ch in "：，" or (ch in ":," and next_ch == " "):
                best_clause_cut = len(chars)
            elif ch == " ":
                best_space_cut = len(chars)

    if best_sentence_cut > 0:
        cut = "".join(chars[:best_sentence_cut]).rstrip(" ；;：:，,")
        return cut, True
    if best_clause_cut > 0:
        cut = "".join(chars[:best_clause_cut]).rstrip(" ；;：:，,") + "…"
        return cut, True
    if best_space_cut > 0:
        cut = "".join(chars[:best_space_cut]).rstrip() + "…"
        return cut, True
    return "".join(chars).rstrip() + "…", True


def strip_markdown_inline(text: str) -> str:
    """Strip noisy leading Markdown list markers and backticks for compact 1-line previews."""
    cleaned = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", text.strip())
    return " ".join(cleaned.replace("`", "").split())


def summarize_goal_preview(goal: str, max_cells: int) -> str:
    """Build a clean 1–2 line goal preview, stripping verbose parenthetical specs when collapsing."""
    de_parenthesized = re.sub(r"\s*[（(][^（）()]{14,}[)）]", "", goal)
    de_parenthesized = " ".join(de_parenthesized.split())
    candidate = de_parenthesized if len(de_parenthesized) >= 24 else goal
    snippet, _ = summarize_lead_text(candidate, max_cells)
    # Close or trim any trailing unclosed parenthesis so previews never dangle mid-parenthetical.
    for open_ch, close_ch in (("（", "）"), ("(", ")")):
        if snippet.count(open_ch) > snippet.count(close_ch):
            pos = snippet.rfind(open_ch)
            if pos >= 12:
                snippet = snippet[:pos].rstrip(" ，,：:；;") + "…"
    return snippet


def split_balanced_chunks(items: list, max_cols: int) -> list[list]:
    """Split `items` into balanced chunks of at most `max_cols` without 1-column orphans."""
    total = len(items)
    if total <= max_cols:
        return [items]
    num_chunks = (total + max_cols - 1) // max_cols
    base_size, remainder = divmod(total, num_chunks)
    chunks: list[list] = []
    offset = 0
    for idx in range(num_chunks):
        size = base_size + (1 if idx < remainder else 0)
        chunks.append(items[offset : offset + size])
        offset += size
    return chunks


def format_metric_column_header(metric: str, short_unit: str, arrow: str) -> str:
    """Format a compact <=2-line benchmark column header (`metric\\n(unit) ↑`)."""
    unit_suffix = f"({short_unit}) {arrow}" if short_unit else arrow
    if len(metric) <= 24 or "_" not in metric:
        return f"{metric}\n{unit_suffix}"
    mid = len(metric) // 2
    splits = [idx for idx, ch in enumerate(metric) if ch == "_"]
    best = min(splits, key=lambda idx: abs(idx - mid))
    return f"{metric[:best]}_\n{metric[best + 1 :]} {unit_suffix}"


def renderable_to_selectable_text(
    console: Console,
    renderable: RenderableType,
    width: int,
) -> Text:
    """Flatten `renderable` at `width` into a `rich.text.Text` preserving styles and `@click` meta."""
    if isinstance(renderable, Text) and "\n" not in renderable.plain and renderable.cell_len <= width:
        return renderable
    lines = console.render_lines(
        renderable, console.options.update_width(max(20, width)), pad=False
    )
    output = Text(no_wrap=True)
    for line_idx, segments in enumerate(lines):
        if line_idx:
            output.append("\n")
        for segment in segments:
            if segment.control:
                continue
            output.append(segment.text, style=segment.style)
    return output


def clean_goal_display(goal: str) -> str:
    """Strip parenthesized commit SHAs (`(297e54fd...)`) from `goal` for clean Overview reading."""
    cleaned = re.sub(
        r"([0-9A-Za-z])\s*[（(][0-9a-fA-F]{12,40}[)）]\s*(?=[\u4e00-\u9fff])",
        r"\1 ",
        goal,
    )
    return re.sub(r"\s*[（(][0-9a-fA-F]{12,40}[)）]", "", cleaned).strip()


def format_overview_number(value: float) -> str:
    """Format a benchmark float concisely (`14723`, `1000`, `28.4`, `0.0125`) without `e+04` noise."""
    if 1_000 <= abs(value) < 1_000_000 or (abs(value) >= 100 and value == round(value)):
        return f"{round(value)}"
    return f"{value:.4g}"


def read_document(path: Path, report_directory: Path | None) -> str:
    """Read UTF-8 text from `path`, enforcing symlink-free containment when `report_directory` is set."""
    resolved_root = report_directory.resolve() if report_directory is not None else None
    if resolved_root is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(resolved_root)
    ):
        raise PermissionError("Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")


def read_companion_preview(
    path: Path, root_directory: Path | None, *, max_bytes: int = 65_536
) -> tuple[str, bool]:
    """Read a bounded preview of companion asset `path`, returning `(text, is_binary)`."""
    resolved_root = root_directory.resolve() if root_directory is not None else None
    if resolved_root is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(resolved_root)
    ):
        raise PermissionError("Companion file is outside its published knowledge directory.")
    with path.open("rb") as handle:
        sample = handle.read(max_bytes + 1)
    if b"\x00" in sample:
        return ("", True)
    truncated = len(sample) > max_bytes
    chunk = sample[:max_bytes]
    try:
        decoded = (
            chunk.decode("utf-8", errors="ignore") + "\n… (truncated preview)"
            if truncated
            else chunk.decode("utf-8")
        )
    except UnicodeDecodeError:
        return ("", True)
    return (decoded, False)
