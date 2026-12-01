# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane for `Overview`, `Cost & usage`, `Knowledge`, node details, and `Watchdog`."""

from __future__ import annotations

import asyncio
import re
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
from textual import events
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
)
from fore_rsi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparison_key,
    improvement_percent,
)
from fore_rsi.workflow_runtimes.exploration_pool import format_seconds
from fore_rsi.workflow_runtimes.run_state import WorkflowState

from .exploration_graph import STATUS_GLYPHS
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    STATUS_STYLES,
    WORKFLOW_STATUS_LABELS,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem
    from fore_rsi.workflow_runtimes.knowledge_base import KnowledgeEntry

__all__ = [
    "SESSION_TABS",
    "CleanMarkdown",
    "DisclosureBody",
    "ProgressDetails",
    "SelectableBody",
    "read_document",
]

SESSION_TABS = ("overview-tab", "cost-tab", "knowledge-tab")
TAB_PANES: dict[str, tuple[str, str]] = {
    "overview-tab": ("overview-pane", "overview-body"),
    "cost-tab": ("cost-pane", "cost-body"),
    "knowledge-tab": ("knowledge-pane", "knowledge-body"),
    "proposal-tab": ("proposal-pane", "proposal-body"),
    "experiment": ("experiment-pane", "experiment-body"),
    "watchdog-tab": ("watchdog-pane", "watchdog-body"),
}


MAX_OVERVIEW_METRIC_COLUMNS = 6
GOAL_COLLAPSE_CHARS = 520


class ProgressDetails(Vertical):
    """Render session-wide tabs (`Overview`, `Cost & usage`, `Knowledge`) and selected node details.

    Owned by `WorkProgressApp`. Keeps `#detail-bar` strictly static (left-aligned tabs only) and
    switches pre-mounted `ContentSwitcher` panes in O(1) so tab clicks never reflow the tab bar or
    re-measure unchanged tables/Markdown.
    """

    def __init__(self) -> None:
        """Initialize tab state, collapsible section toggles, and per-pane render caches."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.node_tab = "proposal-tab"
        self.pinned_session_tab = True
        self.goal_expanded = False
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.record_expanded = False
        self.members_expanded = False
        self.expanded_knowledge_keys: set[str] = set()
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
                Tab(self.app.tr("Knowledge"), id="knowledge-tab"),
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
        has_knowledge = bool(self.app.knowledge_entries or self.app.meta_knowledge_entries)

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#cost-tab", Tab).display = True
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
            self.tab == "cost-tab" or (self.tab == "knowledge-tab" and has_knowledge)
        ):
            pass
        elif (not is_watchdog and not has_item) or (
            self.pinned_session_tab
            and (bool(self.app.task_goal) or self.app.has_task_report or not has_item)
        ):
            if self.tab not in ("overview-tab", "cost-tab") and not (
                self.tab == "knowledge-tab" and has_knowledge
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
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        lang = self.app.language
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        # Mode 1a: Leftmost session-wide `Overview` (concise goal, condition tables, and branches).
        if self.tab == "overview-tab":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in sorted(self.app.baselines.items())
            )
            sig = (
                lang,
                self.app.task_goal,
                self.goal_expanded,
                self.app.task_stop,
                self.app.workflow_state,
                self.app.stop_reason,
                self.app.show_live_progress,
                self.app.session_progress.blocked_experiments,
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
                usage.unpriced_models,
                self.members_expanded,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, self.render_cost_view(usage)
                )
            return

        # Mode 1c: Session-wide `Knowledge` & `Meta-knowledge` (`<session>/knowledge_base/`).
        if self.tab == "knowledge-tab":
            expanded_sigs = tuple(
                (key, self.file_cache.get(entry.path, (0, 0))[0])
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
            header = Text.assemble(
                (f"{self.app.tr('Watchdog report')} #{number}", f"bold {COLOR_SKY}"),
                (f"    {rel_path}", "dim"),
            )
            if self.read_error:
                review_body: RenderableType = Text(
                    f"{self.app.tr('Cannot read file')}: {self.read_error}"
                )
            elif cached is not None and cached[3] is not None:
                review_body = cached[3]
            else:
                review_body = Text(self.app.tr("Loading report…"), style="dim")
            self.update_pane_if_changed(
                pane_id, body_id, sig, Group(header, Text(""), review_body)
            )
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
        item = selected
        if item is None:
            self.update_pane_if_changed(pane_id, body_id, (lang, None), Text(""))
            return

        blocker = self.app.item_blocker(item)
        if self.tab == "experiment":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in self.app.baselines.items()
            )
            sig = (
                lang,
                item,
                baseline_sig,
                self.spec_expanded,
                self.commands_expanded,
                self.controls_expanded,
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
            blocker,
            self.spec_expanded,
            self.commands_expanded,
            self.record_expanded,
            record_cached[:2] if record_cached else None,
        )
        if self.pane_signatures.get(pane_id) != sig:
            self.update_pane_if_changed(pane_id, body_id, sig, self.render_proposal_view(item))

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
        """Render a concise executive overview: alerts, task goal, per-condition metrics, and branches."""
        items: list[ExplorationItem] = self.app.items
        goal = clean_goal_display(self.app.task_goal)
        if (
            not goal
            and not items
            and self.app.task_stop is None
            and not self.app.stop_reason
        ):
            return Text(self.app.empty_message(), style="dim")

        parts: list[RenderableType] = []

        # Section 1: Actionable resource-cleanup or stop status callouts (shown only when active).
        pending_cleanup = [
            item.exploration_id for item in items if item.cleanup_pending and item.exploration_id
        ]
        if pending_cleanup:
            warn = Text()
            warn.append(f"! {self.app.tr('Experiment cleanup unconfirmed')}  ", style=f"bold {COLOR_ROSE}")
            node_list = ", ".join(f"#{eid}" for eid in pending_cleanup)
            warn.append(
                self.app.tr("Verify jobs stopped before reusing resources: {nodes}").format(
                    nodes=node_list
                ),
                style=COLOR_ROSE,
            )
            parts.append(warn)

        status_note = self.format_overview_status_note()
        if status_note is not None:
            parts.append(status_note)

        # Section 2: Task goal (concise inline text, collapsible when lengthy).
        if goal:
            if parts:
                parts.append(Text(""))
            parts.append(Text(self.app.tr("Goal"), style="bold"))
            compact_goal = " ".join(goal.split())
            is_long_goal = len(compact_goal) > GOAL_COLLAPSE_CHARS or goal.count("\n") >= 6
            if not is_long_goal:
                parts.append(Text(goal))
            elif not self.goal_expanded:
                preview = Text(truncate_inline(compact_goal, 320))
                preview.append(
                    f"  ▸ {self.app.tr('Show full goal')}",
                    style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                )
                parts.append(preview)
            else:
                parts.append(self.cached_markdown(goal))
                parts.append(
                    Text(
                        f"▾ {self.app.tr('Collapse goal')}",
                        style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                    )
                )

        # Section 3: Condition-grouped benchmark tables (only when numeric measurements exist).
        measurement_blocks = self.render_overview_measurements(items)
        if measurement_blocks:
            if parts:
                parts.append(Text(""))
            parts.extend(measurement_blocks)

        # Section 4: Compact exploration progress table across branches.
        if parts:
            parts.append(Text(""))
        if not items:
            parts.append(Text(self.app.empty_message(), style="dim"))
        else:
            parts.extend(self.render_overview_explorations(items))

        return Group(*parts)

    def format_overview_status_note(self) -> Text | None:
        """Build a 1-line localized outcome note when a stop or pause reason is recorded."""
        if self.app.task_stop is not None:
            reason = self.app.tr(self.app.task_stop.reason)
            note = Text()
            note.append(f"{self.app.tr('Task stopped')}  ", style=f"bold {COLOR_AMBER}")
            note.append(reason)
            return note
        if self.app.workflow_state in WORKFLOW_STATUS_LABELS and self.app.stop_reason:
            label = self.app.tr(WORKFLOW_STATUS_LABELS[self.app.workflow_state])
            style = (
                f"bold {COLOR_GREEN}"
                if self.app.workflow_state == WorkflowState.COMPLETED
                else f"bold {COLOR_AMBER}"
            )
            note = Text()
            note.append(f"{label}  ", style=style)
            note.append(self.app.tr(self.app.stop_reason.strip()))
            return note
        return None

    def render_overview_measurements(self, items: list[ExplorationItem]) -> list[RenderableType]:
        """Render per-condition benchmark tables without multi-condition horizontal crushing."""
        comparable: dict[ComparisonKey, list[Observation]] = self.app.comparable_groups
        if not comparable:
            return []

        by_condition: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
        for key, observations in comparable.items():
            by_condition[key[0]].append((key, observations))

        active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]] = []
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
                active_conditions.append((condition, series))

        if not active_conditions:
            return []

        blocks: list[RenderableType] = []
        single_condition = len(active_conditions) == 1
        if single_condition:
            cond_name = active_conditions[0][0]
            blocks.append(
                Text.assemble(
                    (self.app.tr("Benchmark comparison"), "bold"),
                    (f"  ·  {cond_name}", f"bold {COLOR_BLUE}"),
                )
            )
        else:
            blocks.append(Text(self.app.tr("Benchmark comparison"), style="bold"))

        for cond_idx, (condition, series) in enumerate(active_conditions):
            if not single_condition:
                if cond_idx > 0:
                    blocks.append(Text(""))
                blocks.append(Text(f"◆ {condition}", style=f"bold {COLOR_BLUE}"))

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

            for chunk_start in range(0, len(series), MAX_OVERVIEW_METRIC_COLUMNS):
                if chunk_start > 0:
                    blocks.append(Text(""))
                chunk = series[chunk_start : chunk_start + MAX_OVERVIEW_METRIC_COLUMNS]
                wide_table = len(chunk) >= 4
                table = Table(
                    expand=wide_table,
                    padding=(0, 1) if wide_table else (0, 2),
                    border_style="dim",
                    header_style="bold dim",
                    pad_edge=False,
                    box=None,
                )
                table.add_column(
                    self.app.tr("Node"),
                    ratio=1 if wide_table else None,
                    min_width=14 if wide_table else 22,
                    max_width=None if wide_table else 42,
                    no_wrap=True,
                    overflow="ellipsis",
                )
                obs_by_item: list[tuple[ComparisonKey, dict[str, Observation]]] = []
                for key, observations in chunk:
                    _, metric, unit, direction = key
                    arrow = "↑" if direction == "higher" else "↓"
                    short_unit = compact_metric_unit(unit)
                    col_header = (
                        f"{metric}\n({short_unit}) {arrow}"
                        if short_unit
                        else f"{metric} {arrow}"
                    )
                    table.add_column(col_header, justify="right")
                    obs_by_item.append(
                        (key, {obs.exploration_id: obs for obs in observations})
                    )

                for item in row_items:
                    eid = item.exploration_id or ""
                    click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
                    node_cell = Text(no_wrap=True)
                    node_cell.append(
                        f"#{eid}",
                        style=Style(color=COLOR_BLUE, bold=True, meta=click),
                    )
                    short_name = (
                        self.app.tr("Baseline")
                        if eid == BASELINE_ID
                        else " ".join(item.name.split())
                    )
                    if short_name:
                        node_cell.append(
                            f" {short_name}",
                            style=Style(dim=(eid == BASELINE_ID), meta=click),
                        )

                    cells: list[RenderableType] = [node_cell]
                    for key, item_map in obs_by_item:
                        cells.append(
                            self.format_overview_metric_cell(eid, key, item_map.get(eid))
                        )
                    table.add_row(*cells)
                blocks.append(table)
        return blocks

    def format_overview_metric_cell(
        self,
        exploration_id: str,
        key: ComparisonKey,
        observation: Observation | None,
    ) -> Text:
        """Format one combined `value (+gain%)` cell inside `Overview`'s benchmark table."""
        baseline = self.app.baselines.get(key)
        if exploration_id == BASELINE_ID:
            if baseline is not None:
                cell = Text(format_overview_number(baseline.value), style="bold", no_wrap=True)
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
            return Text(val_str, style=f"bold {COLOR_SKY}", no_wrap=True)
        if gain > 0.05:
            return Text.assemble(
                (val_str, "bold"),
                (f" ({gain:+.3g}%)", f"bold {COLOR_GREEN}"),
                no_wrap=True,
            )
        if gain < -0.05:
            return Text.assemble(
                (val_str, ""),
                (f" ({gain:+.3g}%)", COLOR_ROSE),
                no_wrap=True,
            )
        return Text.assemble((val_str, ""), (" (0%)", "dim"), no_wrap=True)

    def render_overview_explorations(
        self,
        items: list[ExplorationItem],
    ) -> list[RenderableType]:
        """Render a full-width exploration list with complete, unwrapped summaries per branch."""
        status_counts: dict[str, int] = defaultdict(int)
        for item in items:
            status_counts[self.app.display_status(item)] += 1

        heading = Text.assemble(
            (self.app.tr("Explorations"), "bold"),
            (f"  {self.app.tr('{count} nodes').format(count=len(items))}", "dim"),
        )
        for status_key, (label, color) in STATUS_STYLES.items():
            count = status_counts.get(status_key, 0)
            if count:
                heading.append(" · ", style="dim")
                heading.append(
                    f"{count} {self.app.tr(label)}",
                    style=color if color != "default" else "dim",
                )

        blocks: list[RenderableType] = [heading]
        prev_had_body = True
        for item in items:
            eid = item.exploration_id or ""
            status = self.app.display_status(item)
            status_label_en, color = STATUS_STYLES[status]
            glyph = STATUS_GLYPHS.get(status, "◦")
            muted = status == "retired"
            click = {"@click": f"app.jump_to_node({eid!r}, 'proposal-tab')"}

            summary_line = self.format_overview_item_summary(item, status)
            has_body = summary_line is not None
            if prev_had_body or has_body:
                blocks.append(Text(""))
            prev_had_body = has_body

            row = Text()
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
                    style=Style(bold=not muted, dim=muted, meta=click),
                )
            if eid == BASELINE_ID:
                row.append("  ·  ", style="dim")
                row.append(self.app.tr("Baseline"), style="dim")
            elif item.parent_exploration_ids:
                parents = item.parent_exploration_ids
                lineage = (
                    "+".join(f"#{pid}" for pid in parents[:2])
                    if len(parents) <= 2
                    else f"#{parents[0]}+{len(parents) - 1}"
                )
                row.append("  ·  ", style="dim")
                row.append(f"← {lineage}", style="dim")

            status_text = f"{glyph} {self.app.tr(status_label_en)}"
            if status == "experimenting" and item.estimated_seconds and not has_body:
                status_text = f"{glyph} " + self.app.tr("Running · est. {duration}").format(
                    duration=format_seconds(item.estimated_seconds)
                )
            elif status in ("approved", "exploring") and item.prior_stage_durations and not has_body:
                status_text = f"{glyph} " + self.app.tr("Stage {stage} · implementing").format(
                    stage=len(item.prior_stage_durations)
                )
            status_style = "dim" if muted else (color if color != "default" else "")
            row.append("  ·  ", style="dim")
            row.append(status_text, style=status_style)
            blocks.append(row)

            if summary_line is not None:
                blocks.append(IndentedBlock(summary_line, indent="    "))
        return blocks

    def format_overview_item_summary(
        self,
        item: ExplorationItem,
        status: str,
    ) -> Text | None:
        """Build a full-width summary paragraph when `item` has findings or metrics, else `None`."""
        summary = Text()
        if item.adopted_conditions:
            adopted_label = self.app.tr("Adopted {conditions}").format(
                conditions=", ".join(item.adopted_conditions)
            )
            summary.append(adopted_label, style=f"bold {COLOR_GREEN}")

        raw_note = " ".join((item.experiment_summary or item.analysis_summary or "").split())
        if raw_note:
            if summary:
                summary.append(" · ", style="dim")
            summary.append(
                raw_note,
                style="dim" if status == "retired" else "",
            )
            return summary

        if item.measurements:
            footer_text, footer_style = self.app.graph.card_footer(item, status)
            if footer_text:
                if summary:
                    summary.append(" · ", style="dim")
                summary.append(footer_text, style=footer_style)
                return summary
        if item.branch_stop_reason:
            reason = " ".join(item.branch_stop_reason.split())
            if summary:
                summary.append(" · ", style="dim")
            summary.append(reason, style="dim")
            return summary
        return summary if summary else None

    def render_cost_view(self, summary: SessionUsageSummary) -> RenderableType:
        """Render session KPI strip, role/model share tables, and collapsible member drill-down."""
        if summary.is_empty:
            return Text(self.app.tr("No token or experiment usage recorded yet"), style="dim")

        parts: list[RenderableType] = []
        tot = summary.total

        # Section 1: Two-row KPI strip (LLM cost/tokens/cache hit + runtime & experiment compute).
        if tot.total_tokens > 0:
            kpi = Text()
            kpi.append(f"{self.app.tr('Estimated cost')}  ", style="dim")
            if tot.has_cost:
                kpi.append(
                    format_usd(tot.cost_usd, partial=bool(summary.unpriced_models)),
                    style=f"bold {COLOR_GREEN}",
                )
            else:
                kpi.append(self.app.tr("Unpriced"), style=f"bold {COLOR_AMBER}")

            kpi.append(f"    {self.app.tr('Total tokens')}  ", style="dim")
            kpi.append(format_token_count(tot.total_tokens), style="bold")
            breakdown_tpl = (
                "{turns} calls · {uncached} uncached · {cached} cached · {write} write · {output} out"
                if tot.cache_write_tokens > 0
                else "{turns} calls · {uncached} uncached · {cached} cached · {output} out"
            )
            breakdown = self.app.tr(breakdown_tpl).format(
                turns=tot.turns,
                uncached=format_token_count(tot.input_tokens),
                cached=format_token_count(tot.cache_read_tokens),
                write=format_token_count(tot.cache_write_tokens),
                output=format_token_count(tot.output_tokens),
            )
            kpi.append(f" ({breakdown})", style="dim")

            if tot.cache_hit_rate is not None:
                pct = tot.cache_hit_rate * 100.0
                hit_style = (
                    f"bold {COLOR_GREEN}"
                    if pct >= 50.0
                    else (COLOR_AMBER if pct >= 20.0 else "dim")
                )
                kpi.append(f"    {self.app.tr('Cache hit')}  ", style="dim")
                kpi.append(f"{pct:.0f}%", style=hit_style)
            parts.append(kpi)

        compute_line = Text()
        if summary.active_seconds and summary.active_seconds >= 1.0:
            compute_line.append(f"{self.app.tr('Active runtime')}  ", style="dim")
            compute_line.append(format_seconds(round(summary.active_seconds)))
        if summary.experiment_seconds > 0:
            if compute_line:
                compute_line.append("    ")
            compute_line.append(f"{self.app.tr('Experiment compute')}  ", style="dim")
            wall_str = format_seconds(summary.experiment_seconds)
            if summary.experiment_unit_seconds > summary.experiment_seconds:
                unit_str = format_seconds(summary.experiment_unit_seconds)
                compute_line.append(
                    self.app.tr("{wall} ({units} unit-time)").format(wall=wall_str, units=unit_str),
                    style=COLOR_AMBER,
                )
            else:
                compute_line.append(wall_str, style=COLOR_AMBER)
        if compute_line:
            parts.append(compute_line)

        if summary.unpriced_models:
            unpriced_line = Text()
            unpriced_line.append(f"{self.app.tr('Unpriced models')}  ", style=COLOR_AMBER)
            unpriced_line.append(
                self.app.tr("{models} (set rates in ~/.config/fore-rsi/pricing.toml)").format(
                    models=", ".join(summary.unpriced_models)
                ),
                style="dim",
            )
            parts.append(unpriced_line)

        show_write = tot.cache_write_tokens > 0

        # Section 2: Role breakdown table with proportional cost/token bars.
        if summary.by_role:
            if parts:
                parts.append(Text(""))
            parts.append(Text(self.app.tr("By role"), style="bold"))
            parts.append(
                self.build_usage_table(
                    self.app.tr("Role"),
                    list(summary.by_role.items()),
                    total=tot,
                    show_write=show_write,
                )
            )

        # Section 3: Model breakdown table with resolved per-1M USD rates.
        if summary.by_model:
            if parts:
                parts.append(Text(""))
            model_heading = Text.assemble(
                (self.app.tr("By model"), "bold"),
                ("  " + self.app.tr("($/1M: in/cache/out, ↑ tiered)"), "dim"),
            )
            parts.append(model_heading)
            parts.append(
                self.build_usage_table(
                    self.app.tr("Model"),
                    list(summary.by_model.items()),
                    total=tot,
                    show_write=show_write,
                    show_rates=True,
                )
            )

        # Section 4: Collapsible per-member drill-down.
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
        show_write: bool,
        show_rates: bool = False,
    ) -> Table:
        """Render a Rich breakdown table with proportional share bars and cache-hit percentages."""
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
            border_style="dim",
            header_style="bold dim",
            pad_edge=False,
            box=None,
        )
        table.add_column(label_header, ratio=2)
        if show_rates:
            table.add_column(self.app.tr("Rate ($/1M)"), justify="right")
        table.add_column(self.app.tr("Share"), width=15)
        table.add_column(self.app.tr("Calls"), justify="right")
        table.add_column(self.app.tr("Uncached in"), justify="right")
        table.add_column(self.app.tr("Cache read"), justify="right")
        if show_write:
            table.add_column(self.app.tr("Cache write"), justify="right")
        table.add_column(self.app.tr("Output"), justify="right")
        table.add_column(self.app.tr("Total"), justify="right")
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
            cache_cell = (
                Text(
                    f"{format_token_count(u.cache_read_tokens)} ({u.cache_hit_rate * 100:.0f}%)",
                    style=COLOR_SKY,
                )
                if u.cache_read_tokens > 0 and u.cache_hit_rate is not None
                else Text("0", style="dim")
            )

            row_cells: list[RenderableType] = [Text(name, style="bold")]
            if show_rates:
                pricing = resolve_model_pricing(name)
                row_cells.append(
                    Text(format_model_rate(pricing), style="dim")
                    if pricing is not None
                    else Text("—", style="dim")
                )
            row_cells.extend(
                (
                    share_cell,
                    Text(str(u.turns)),
                    Text(format_token_count(u.input_tokens)),
                    cache_cell,
                )
            )
            if show_write:
                row_cells.append(
                    Text(
                        format_token_count(u.cache_write_tokens),
                        style="" if u.cache_write_tokens else "dim",
                    )
                )
            row_cells.extend(
                (
                    Text(format_token_count(u.output_tokens)),
                    Text(format_token_count(u.total_tokens), style="bold"),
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
        table.add_column(self.app.tr("Cache hit"), justify="right")
        table.add_column(self.app.tr("Total"), justify="right")
        table.add_column(self.app.tr("Est. cost"), justify="right")
        for member in ordered:
            u = member.usage
            hit_str = f"{u.cache_hit_rate * 100:.0f}%" if u.cache_hit_rate is not None else "—"
            table.add_row(
                Text(f"{member.workgroup}/{member.agent}", style=COLOR_BLUE),
                Text(member.role),
                Text(member.harness, style="dim"),
                Text(", ".join(member.models) or "—"),
                Text(str(u.turns)),
                Text(hit_str, style="dim" if hit_str == "—" else ""),
                Text(format_token_count(u.total_tokens), style="bold"),
                self.format_cost_cell(u),
            )
        return [header, DisclosureBody(table)]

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
            parts.append(
                Text(
                    self.app.tr(label_template).format(count=len(entries)),
                    style="bold",
                )
            )
            for idx, entry in enumerate(entries):
                entry_key = f"{entry.kind}/{entry.relative_path}"
                expanded = entry_key in self.expanded_knowledge_keys
                parts.append(
                    self.collapsible_header(
                        entry.title,
                        expanded=expanded,
                        action=f"app.toggle_knowledge_entry({entry_key!r})",
                        badge=entry.category_title,
                    )
                )
                if expanded:
                    cached = self.file_cache.get(entry.path)
                    body: RenderableType = (
                        cached[3]
                        if cached is not None and cached[3] is not None
                        else Text(entry.summary, style="dim")
                    )
                    parts.append(DisclosureBody(body))
                    if idx + 1 < len(entries):
                        parts.append(Text(""))
                else:
                    parts.append(Text(f"  {entry.summary}", style="dim"))
        return Group(*parts)

    # ------------------------------------------------------------------
    # Exploration node views: `Proposal` and `Experiments`
    # ------------------------------------------------------------------

    def render_node_header(self, item: ExplorationItem) -> Text:
        """Build the full-width `#ID  Title    Parents #...` header inside node views."""
        header = Text()
        header.append(f"#{item.exploration_id}", style=f"bold {COLOR_BLUE}")
        if item.name:
            header.append(f"  {item.name}", style="bold")
        if item.parent_exploration_ids:
            parent_ids = ", ".join("#" + parent_id for parent_id in item.parent_exploration_ids)
            header.append(f"    {self.app.tr('Parents')} {parent_ids}", style="dim")
        return header

    def render_proposal_view(self, item: ExplorationItem) -> RenderableType:
        """Format node header, conclusions/blockers, human-first proposal summary, and disclosures."""
        parts: list[RenderableType] = [self.render_node_header(item), Text("")]

        # Section 1: Outcome, adoption, or blocker callouts when present.
        callout = Text()
        if item.analysis_summary:
            summary_style = f"bold {COLOR_GREEN}" if item.adopted_conditions else f"bold {COLOR_BLUE}"
            self.append_meta_line(
                callout,
                self.app.tr("Conclusion"),
                item.analysis_summary,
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
                item.branch_stop_reason,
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
            parts.append(callout)
            parts.append(Text(""))

        # Section 2: Plain-language proposal summary first.
        parts.append(self.cached_markdown(item.description))

        # Section 3: Quiet compact workspace & duration metadata strip.
        meta = Text()
        if item.code_workspace_path:
            meta.append(f"{self.app.tr('Code workspace')}  ", style="dim")
            meta.append(self.compact_workspace_path(item.code_workspace_path), style="dim")
        if timing := self.format_experiment_timing(item):
            if meta:
                meta.append("    ")
            meta.append(f"{self.app.tr('Duration')}  ", style="dim")
            meta.append(timing, style="dim")
        if meta:
            parts.append(Text(""))
            parts.append(meta)

        # Section 4: Grouped collapsible engineering details (`Experiment request`, `Commands`, `Technical record`).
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
        """Format node header, outcome headline, metric table, Markdown notes, and commands."""
        parts: list[RenderableType] = [self.render_node_header(item), Text("")]

        # Section 1: Concise outcome headline & concrete experiment durations.
        headline = Text()
        if item.experiment_summary:
            headline.append(f"{self.app.tr('Outcome')}  ", style="dim")
            headline.append(item.experiment_summary, style="bold")
        elif item.status == "experimenting":
            headline.append(self.app.tr("Experiment running…"), style=f"bold {COLOR_SKY}")
        elif item.status == "queued_for_experiment":
            headline.append(self.app.tr("Queued for experiment"), style=f"bold {COLOR_AMBER}")
        elif not item.measurements and not item.experiment_result:
            headline.append(self.app.tr("No experiment result yet"), style="dim")

        if timing := self.format_experiment_timing(item):
            if headline:
                headline.append("    ")
            headline.append(f"{self.app.tr('Duration')}  ", style="dim")
            headline.append(timing)
        if headline:
            parts.append(headline)

        # Section 2: Condition-grouped measurements with sage-green/coral-rose delta highlighting.
        if item.measurements:
            if parts:
                parts.append(Text(""))
            parts.extend(self.render_measurements(item))

        # Section 3: Formatted Markdown experiment notes.
        if item.experiment_result:
            if parts:
                parts.append(Text(""))
            parts.append(Text(self.app.tr("Experiment details"), style="bold"))
            parts.append(self.cached_markdown(item.experiment_result))

        # Section 4: Grouped collapsible executed commands and experiment request.
        disclosures: list[list[RenderableType]] = []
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
        """Build a condition-grouped `Measurements` table with semantic gain/regression colors."""
        table = Table(
            expand=True,
            border_style="dim",
            header_style="bold dim",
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
                    Text(f"◆ {condition}", style=f"bold {COLOR_BLUE}"),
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
                    metric_cell.append(f"{condition} · ", style=COLOR_BLUE)
                metric_cell.append(result.metric)
                metric_cell.append(f" ({result.unit}) ", style="dim")
                metric_cell.append(arrow, style=COLOR_SKY)

                if result.status == "failed":
                    status_label = self.app.tr("Failed")
                    val_str = (
                        status_label if result.value is None else f"{result.value} ({status_label})"
                    )
                    value_cell = Text(val_str, style=f"bold {COLOR_ROSE}")
                elif result.status == "reference":
                    status_label = self.app.tr("Reference only")
                    val_str = (
                        status_label if result.value is None else f"{result.value} ({status_label})"
                    )
                    value_cell = Text(val_str, style=COLOR_AMBER)
                else:
                    value_cell = Text("—" if result.value is None else str(result.value), style="bold")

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
                    gain_cell = Text(f"{gain:+.3g}%", style=f"bold {COLOR_GREEN}")
                elif gain < 0:
                    gain_cell = Text(f"{gain:+.3g}%", style=f"bold {COLOR_ROSE}")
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

    def render_collapsible_spec(self, spec: str) -> list[RenderableType]:
        """Render a minimal clickable toggle and optional guide-railed Markdown experiment spec."""
        header = self.collapsible_header(
            self.app.tr("Experiment request"),
            expanded=self.spec_expanded,
            action="app.toggle_spec",
        )
        return (
            [header, DisclosureBody(self.cached_markdown(spec))]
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
        return [header, DisclosureBody(cmd_text)]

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
            badge=item.exploration_record_path,
        )
        if not self.record_expanded:
            return [header]
        cached = self.file_cache.get(record_path)
        body: RenderableType = (
            cached[3]
            if cached is not None and cached[3] is not None
            else Text(self.app.tr("Loading report…"), style="dim")
        )
        return [header, DisclosureBody(body)]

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
        return [header, DisclosureBody(details)]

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
    ) -> Text:
        """Build a clean minimal `▸/▾ Title  badge` clickable disclosure header."""
        chevron_style = Style(color=COLOR_BLUE, bold=True, meta={"@click": action})
        title_style = Style(color=COLOR_BLUE, bold=expanded, meta={"@click": action})
        badge_style = Style(dim=True, meta={"@click": action})
        icon = "▾" if expanded else "▸"
        header = Text()
        header.append(f"{icon} ", style=chevron_style)
        header.append(title, style=title_style)
        if badge:
            header.append(f"  {badge}", style=badge_style)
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
        self, path: Path, root: Path | None,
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
            text = await asyncio.to_thread(read_document, path, root)
            stripped = text.strip()
            rendered_md = CleanMarkdown(stripped) if stripped else None
            self.file_cache[path] = (signature[0], signature[1], text, rendered_md)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        """Load expanded knowledge/record entries or Watchdog Markdown when changed."""
        if self.tab == "knowledge-tab":
            await self.refresh_expanded_knowledge_files()
            return
        selected = self.app.selected
        if self.tab == "proposal-tab" and self.record_expanded and selected is not None and not isinstance(selected, Path):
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

        changed, error = await self.cache_markdown_file(selected, self.app.watchdog_reports.directory)
        if self.app.selected != selected:
            return
        if changed or error != self.read_error:
            self.read_error = error
            self.show_selection()

    async def refresh_expanded_knowledge_files(self) -> None:
        """Load and cache any expanded session knowledge Markdown files when changed."""
        kb = self.app.knowledge_base
        all_entries = (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
        updated = False
        for entry in all_entries:
            entry_key = f"{entry.kind}/{entry.relative_path}"
            if entry_key not in self.expanded_knowledge_keys:
                continue
            changed, _ = await self.cache_markdown_file(entry.path, kb.directory)
            updated = updated or changed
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


class IndentedBlock:
    """Wrap `renderable` to `options.max_width - len(indent)` and prefix each line with `indent`."""

    def __init__(self, renderable: RenderableType, *, indent: str = "    ") -> None:
        """Bind `renderable` and left `indent` prefix."""
        self.renderable = renderable
        self.indent = indent

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield wrapped lines prefixed with `self.indent`."""
        inner_width = max(12, options.max_width - len(self.indent))
        prefix = Segment(self.indent)
        newline = Segment.line()
        for line in console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        ):
            yield prefix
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


def compact_metric_unit(unit: str) -> str:
    """Shorten verbose unit strings (`tokens/s` -> `tok/s`, `ms/token` -> `ms/tok`) for table headers."""
    return (
        unit.strip()
        .replace("tokens/s", "tok/s")
        .replace("token/s", "tok/s")
        .replace("ms/token", "ms/tok")
    )


def format_overview_number(value: float) -> str:
    """Format a benchmark float concisely (`1000`, `28.4`, `0.0125`) without trailing `.0` noise."""
    if abs(value) >= 100 and value == round(value):
        return f"{round(value)}"
    return f"{value:.4g}"


def truncate_inline(text: str, max_chars: int) -> str:
    """Collapse whitespace in `text` to one line and truncate cleanly at `max_chars`."""
    single = " ".join(text.split())
    if len(single) <= max_chars:
        return single
    return single[: max_chars - 1].rstrip() + "…"


def read_document(path: Path, report_directory: Path | None) -> str:
    """Read UTF-8 text from `path`, enforcing symlink-free containment when `report_directory` is set."""
    if report_directory is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(report_directory)
    ):
        raise PermissionError("Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")
