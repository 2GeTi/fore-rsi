# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Overview` tab renderer for `ProgressDetails` (`Work progress` TUI)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    format_improvement_percent,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.reporting.chart_layout import localize_metric_identifier
from forersi.workflow_runtimes.exploration_pool import format_seconds

from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    clean_goal_display,
    clean_inline_latex,
    display_cell_len,
    format_action_button,
    format_overview_number,
    split_balanced_chunks,
    strip_markdown_inline,
    summarize_goal_preview,
    summarize_lead_text,
)
from .exploration_graph import STATUS_GLYPHS
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    classify_measurement_gain,
    compact_metric_unit,
    compact_node_owner_badge,
    gain_tier,
    gain_tier_styles,
    localize_system_summary,
    localize_workgroup_name,
    resolve_node_display_color,
)
from .resource_status import (
    InnerExperimentPulse,
    read_inner_experiment_pulse,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

    from .details import ProgressDetails

__all__ = [
    "OVERVIEW_NOTE_CELLS",
    "active_prenode_activities",
    "build_measurement_color_legend",
    "format_overview_metric_cell",
    "format_subworkflow_progress_text",
    "render_overview_view",
]

GOAL_COLLAPSE_CELLS = 168
GOAL_PREVIEW_CELLS = 176
OVERVIEW_NOTE_CELLS = 168
REDUNDANT_NODE_LEAD_RE = re.compile(
    r"^(?:节点|Node)\s*#\d+(?:\s*[（(](?:父节点|Parents?|源自)\s*#[^）)]+[）)])?\s*[:：，,]?\s*",
    flags=re.IGNORECASE,
)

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


def render_overview_view(details: ProgressDetails) -> RenderableType:
    """Render a calm, progressive-disclosure executive overview."""
    app = details.app
    items: list[ExplorationItem] = app.items
    goal = clean_goal_display(app.task_goal)
    pause_diag = app.current_pause_diagnostic()
    if not goal and not items and not app.root_inner_sessions and pause_diag is None:
        return Text(app.empty_message(), style="dim")

    parts: list[RenderableType] = []

    # Section 1: Actionable resource-cleanup callout (shown only when active).
    pending_cleanup = [
        item.exploration_id for item in items if item.cleanup_pending and item.exploration_id
    ]
    if pending_cleanup:
        warn = Text()
        warn.append(
            f"! {app.tr('Experiment cleanup unconfirmed')}  ",
            style=f"bold {COLOR_ROSE}",
        )
        node_list = ", ".join(f"#{eid}" for eid in pending_cleanup)
        warn.append(
            app.tr("Verify jobs stopped before reusing resources: {nodes}").format(nodes=node_list),
            style=COLOR_ROSE,
        )
        parts.append(MaxWidthBlock(warn, max_width=PROSE_MAX_WIDTH))

    # Section 2: Collapsible task goal (major section fold + inline preview/full toggle when long).
    if goal:
        if parts:
            parts.append(Text(""))
        goal_heading, goal_sec_expanded = details.collapsible_section_heading(
            app.tr("Goal"),
            section_key="overview:goal",
        )
        parts.append(goal_heading)
        if goal_sec_expanded:
            compact_goal = clean_inline_latex(" ".join(goal.split()))
            is_long_goal = (
                display_cell_len(compact_goal) > GOAL_COLLAPSE_CELLS or goal.count("\n") >= 3
            )
            if not is_long_goal:
                parts.append(
                    MaxWidthBlock(ProseText(compact_goal), max_width=PROSE_MAX_WIDTH, indent="  ")
                )
            elif not details.is_section_expanded("overview:goal_full", default=False):
                snippet = summarize_goal_preview(compact_goal, GOAL_PREVIEW_CELLS)
                preview = ProseText(snippet)
                preview.append("  ")
                preview.append_text(
                    format_action_button(
                        f"▸ {app.tr('Show full goal')}",
                        action="app.toggle_section('overview:goal_full', False)",
                    )
                )
                parts.append(MaxWidthBlock(preview, max_width=PROSE_MAX_WIDTH, indent="  "))
            else:
                parts.append(
                    MaxWidthBlock(
                        details.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  "
                    )
                )
                collapse_line = Text("  ")
                collapse_line.append_text(
                    format_action_button(
                        f"▾ {app.tr('Collapse goal')}",
                        action="app.toggle_section('overview:goal_full', False)",
                    )
                )
                parts.append(collapse_line)

    active_conditions = active_benchmark_conditions(details)

    # Section 2a: Live inner experiment dashboard on Workflow-layer outer RSI sessions.
    is_root = getattr(app, "is_root_view", True)
    inner_pulse = (
        (
            app.inner_experiment_pulse
            if getattr(app, "inner_experiment_pulse_polled", False)
            else read_inner_experiment_pulse(app.session_directory)
        )
        if is_root
        else None
    )
    if inner_pulse is not None:
        if parts:
            parts.append(Text(""))
        parts.extend(render_inner_experiment_pulse(details, inner_pulse))

    # Section 2b: Subordinate subworkflows and task sessions.
    inner_sessions = getattr(app, "root_inner_sessions", ()) if is_root else ()
    if inner_sessions:
        if parts:
            parts.append(Text(""))
        inner_heading, inner_expanded = details.collapsible_section_heading(
            app.tr("Subworkflows"),
            section_key="overview:inner_sessions",
            subtitle=app.tr("{count} runs").format(count=len(inner_sessions)),
        )
        parts.append(inner_heading)
        if inner_expanded:
            avail_w = min(TABLE_MAX_WIDTH, details.available_content_width())
            prepared_rows: list[tuple[Text, Text, str, str, bool, Text, Text]] = []
            max_name_w = 0
            max_wf_w = 0
            max_prog_w = 0
            open_label = f"[{app.tr('Open →')}]"
            open_w = display_cell_len(open_label)
            for sess in inner_sessions:
                ret_node = sess.primary_node_id or ""
                click_meta = {"@click": f"app.open_inner_session({sess.name!r}, {ret_node!r})"}
                name_txt = f"  {'● ' if sess.live else '○ '}{sess.name}"
                max_name_w = max(max_name_w, display_cell_len(name_txt))
                name_cell = Text("  ")
                name_cell.append(
                    name_txt[2:],
                    style=Style(
                        color=COLOR_SKY if sess.live else COLOR_BLUE,
                        bold=True,
                        meta=click_meta,
                    ),
                )
                wf_label = (
                    sess.workflow_name
                    if sess.workflow_name and sess.workflow_name != sess.name
                    else "—"
                )
                max_wf_w = max(max_wf_w, display_cell_len(wf_label))
                wf_cell = Text(wf_label, style="dim")

                chain = " → ".join(f"#{nid}" for nid in sess.node_ids) if sess.node_ids else ""
                clean_nm = (
                    " ".join(sess.primary_node_name.split())
                    if (sess.node_ids and sess.primary_node_name)
                    else ""
                )

                prog_txt = format_subworkflow_progress_text(
                    app.tr,
                    state=sess.state,
                    node_count=sess.inner_node_count,
                    mature_count=sess.inner_mature_count,
                    knowledge_count=sess.knowledge_count,
                )
                max_prog_w = max(max_prog_w, display_cell_len(prog_txt))
                prog_cell = Text(prog_txt, style=COLOR_SKY if sess.live else "dim")
                open_cell = format_action_button(
                    app.tr("Open →"),
                    action=f"app.open_inner_session({sess.name!r}, {ret_node!r})",
                )
                prepared_rows.append(
                    (name_cell, wf_cell, chain, clean_nm, sess.live, prog_cell, open_cell)
                )

            fixed_w = max_name_w + max_wf_w + max_prog_w + open_w
            col_gap = 2 if fixed_w + 16 + 22 <= avail_w else 1
            node_budget = max(10, avail_w - fixed_w - 4 * (col_gap * 2))
            sess_table = Table(
                box=None,
                pad_edge=False,
                show_header=False,
                padding=(0, col_gap),
                expand=False,
            )
            for _ in range(5):
                sess_table.add_column(no_wrap=True)
            for (
                name_cell,
                wf_cell,
                chain,
                clean_nm,
                is_live,
                prog_cell,
                open_cell,
            ) in prepared_rows:
                node_cell = Text(no_wrap=True)
                if chain:
                    node_cell.append(chain, style=f"bold {COLOR_BLUE}" if is_live else "dim")
                    rem = node_budget - display_cell_len(chain) - 1
                    if clean_nm and rem >= 4:
                        nm_snip, _ = summarize_lead_text(clean_nm, rem)
                        node_cell.append(f" {nm_snip}", style="" if is_live else "dim")
                else:
                    node_cell.append("—", style="dim")
                sess_table.add_row(name_cell, wf_cell, node_cell, prog_cell, open_cell)
            parts.append(MaxWidthBlock(sess_table, max_width=avail_w))

    # Section 3: Condition-grouped benchmark tables (shown when numeric measurements exist).
    if active_conditions:
        measurement_blocks = render_overview_measurements(details, active_conditions, items)
        if measurement_blocks:
            if parts:
                parts.append(Text(""))
            parts.extend(measurement_blocks)

    # Section 4: Complete exploration progress ordered by status and distinguished by color.
    prenode_rows = active_prenode_activities(details)
    if items or prenode_rows:
        if parts:
            parts.append(Text(""))
        parts.extend(render_overview_explorations(details, items, prenode_rows))
    elif not goal:
        if parts:
            parts.append(Text(""))
        parts.append(Text(app.empty_message(), style="dim"))

    return Group(*parts)


def format_subworkflow_progress_text(
    tr: Callable[[str], str],
    *,
    state: str,
    node_count: int,
    mature_count: int,
    knowledge_count: int,
) -> str:
    """Format localized `<state> · <N> nodes (<M> mature) · <K> articles` subworkflow summary."""
    state_labels = {
        "running": tr("Running"),
        "stopped": tr("Paused"),
        "paused": tr("Paused"),
        "completed": tr("Completed"),
        "failed": tr("Failed"),
        "interrupted": tr("Interrupted"),
    }
    progress_parts = [state_labels.get(state, state or "—")]
    if node_count > 0:
        counts_text = (
            tr("{total} nodes ({mature} mature)").format(total=node_count, mature=mature_count)
            if mature_count > 0
            else tr("{total} nodes").format(total=node_count)
        )
        progress_parts.append(counts_text)
    if knowledge_count > 0:
        progress_parts.append(tr("{count} articles").format(count=knowledge_count))
    return " · ".join(progress_parts)


def build_measurement_color_legend(tr: Callable[[str], str]) -> Text:
    """Build a quiet 1-line color legend (`有效提升`, `快筛参考`, `回退/失败`) for metric tables."""
    legend = Text(no_wrap=True)
    for idx, (color, key) in enumerate(
        (
            (COLOR_GREEN, "Improved"),
            (COLOR_AMBER, "Screen reference"),
            (COLOR_ROSE, "Regressed / failed"),
        )
    ):
        if idx > 0:
            legend.append("   ")
        legend.append("● ", style=color)
        legend.append(tr(key), style="dim")
    return legend


def render_inner_experiment_pulse(
    details: ProgressDetails,
    pulse: InnerExperimentPulse,
) -> list[RenderableType]:
    """Render live inner experiment frontier metrics, GPU slots, and active runs on Workflow-layer `Overview`."""
    app = details.app
    subtitle = f"{pulse.session_name}   " + app.tr("{mature} mature / {total} nodes").format(
        mature=pulse.mature_count,
        total=pulse.total_count,
    )
    heading, expanded = details.collapsible_section_heading(
        app.tr("Live experiments"),
        section_key="overview:inner_pulse",
        subtitle=subtitle,
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    ret_node = pulse.observing_candidate_id or ""
    open_meta = {"@click": f"app.open_inner_session({pulse.session_name!r}, {ret_node!r})"}
    strip = ProseText()
    strip.append(
        f"● {pulse.session_name}",
        style=Style(color=COLOR_SKY, bold=True, meta=open_meta),
    )
    if pulse.observing_candidate_id:
        strip.append("   ", style="dim")
        strip.append(
            app.tr("Active workflow #{cid}").format(cid=pulse.observing_candidate_id),
            style=Style(
                color=COLOR_BLUE,
                meta={"@click": f"app.jump_to_node({pulse.observing_candidate_id!r}, 'proposal')"},
            ),
        )
    stat_bits: list[str] = []
    if pulse.mature_count > 0:
        stat_bits.append(app.tr("{count} mature").format(count=pulse.mature_count))
    if pulse.experimenting_count > 0:
        stat_bits.append(app.tr("{count} running").format(count=pulse.experimenting_count))
    if pulse.pending_review_count > 0:
        stat_bits.append(app.tr("{count} awaiting review").format(count=pulse.pending_review_count))
    if pulse.queued_count > 0:
        stat_bits.append(app.tr("{count} queued").format(count=pulse.queued_count))
    if stat_bits:
        strip.append("   ", style="dim")
        strip.append("  ".join(stat_bits))
    strip.append("   ")
    strip.append_text(
        format_action_button(
            app.tr("Open experiments →"),
            action=f"app.open_inner_session({pulse.session_name!r}, {ret_node!r})",
        )
    )
    blocks.append(MaxWidthBlock(strip, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.frontier_metrics:
        show_external = any(
            bool(r.vs_floor_summary or r.vs_target_summary) for r in pulse.frontier_metrics
        )
        mtable = Table(
            box=None,
            padding=(0, 2),
            collapse_padding=True,
            show_edge=False,
            header_style="dim",
        )
        mtable.add_column(app.tr("Condition / Metric"), no_wrap=True)
        mtable.add_column(app.tr("#0 Baseline"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Best valid"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Change"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Node"), no_wrap=True)
        if show_external:
            mtable.add_column(
                "外部参考差距" if app.language == "zh" else "External gap",
                no_wrap=True,
            )
        for row in pulse.frontier_metrics:
            unit_short = compact_metric_unit(row.unit) or row.unit
            unit_suffix = f" {unit_short}" if unit_short else ""
            label_txt = f"{row.condition} · {row.metric}" if row.condition else row.metric
            base_str = (
                f"{format_overview_number(row.baseline_value)}{unit_suffix}"
                if row.baseline_value is not None
                else "—"
            )
            best_str = f"{format_overview_number(row.best_value)}{unit_suffix}"
            if row.gain_pct is not None and abs(row.gain_pct) >= 0.05:
                gain_style = f"bold {COLOR_GREEN}" if row.gain_pct > 0 else COLOR_ROSE
                gain_cell = Text(format_improvement_percent(row.gain_pct), style=gain_style)
                best_style = f"bold {COLOR_GREEN}" if row.gain_pct > 0 else ""
            else:
                gain_cell = Text("—", style="dim")
                best_style = "dim" if row.best_item_id == BASELINE_ID else ""
            node_cell = Text(no_wrap=True)
            if row.best_item_id == BASELINE_ID:
                node_cell.append("#0", style="dim")
                if row.best_new_item_id and row.best_new_value is not None:
                    mark = "✓" if row.best_new_mature else "◌"
                    new_val = format_overview_number(row.best_new_value)
                    node_cell.append(" · ", style="dim")
                    node_cell.append(
                        f"{app.tr('new')} {mark} #{row.best_new_item_id} ({new_val})",
                        style=Style(
                            color=COLOR_BLUE if row.best_new_mature else COLOR_SKY,
                            meta=open_meta,
                        ),
                    )
            elif row.best_item_mature:
                node_cell.append(
                    f"✓ #{row.best_item_id}",
                    style=Style(color=COLOR_GREEN, bold=True, meta=open_meta),
                )
            else:
                node_cell.append(
                    f"◌ #{row.best_item_id} ({app.tr('awaiting review')})",
                    style=Style(color=COLOR_SKY, meta=open_meta),
                )
            row_cells: list[RenderableType] = [
                Text(label_txt),
                Text(base_str, style="dim"),
                Text(best_str, style=best_style),
                gain_cell,
                node_cell,
            ]
            if show_external:
                ext_cell = Text(no_wrap=True)
                if row.vs_floor_summary:
                    floor_style = (
                        COLOR_GREEN
                        if (row.vs_floor_pct is not None and row.vs_floor_pct >= 0.0)
                        else COLOR_AMBER
                    )
                    floor_short, _ = summarize_lead_text(row.vs_floor_summary, 52)
                    ext_cell.append(f"Floor {floor_short}", style=floor_style)
                if row.vs_target_summary:
                    if ext_cell:
                        ext_cell.append(" | ", style="dim")
                    target_style = (
                        COLOR_GREEN
                        if (row.vs_target_pct is not None and row.vs_target_pct >= 0.0)
                        else "dim"
                    )
                    target_short, _ = summarize_lead_text(row.vs_target_summary, 52)
                    ext_cell.append(f"Target {target_short}", style=target_style)
                if not ext_cell:
                    ext_cell.append("-", style="dim")
                row_cells.append(ext_cell)
            mtable.add_row(*row_cells)
        blocks.append(MaxWidthBlock(mtable, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.active_feed:
        avail_w = max(48, min(TABLE_MAX_WIDTH, details.available_content_width()) - 4)
        for feed in pulse.active_feed[:5]:
            line = Text(no_wrap=True)
            if feed.status == "experimenting":
                glyph, st_lbl, st_color = "●", app.tr("Running"), COLOR_SKY
            elif feed.status == "pending_confirmation" or feed.has_valid_measurements:
                glyph, st_lbl, st_color = "◌", app.tr("Awaiting review"), COLOR_GREEN
            elif feed.status == "queued_for_experiment":
                glyph, st_lbl, st_color = "◷", app.tr("Queued"), COLOR_AMBER
            else:
                glyph, st_lbl, st_color = "●", app.tr("Exploring"), "dim"
            line.append(
                f"{glyph} #{feed.item_id} ",
                style=Style(
                    color=st_color if st_color != "dim" else COLOR_BLUE, bold=True, meta=open_meta
                ),
            )
            line.append(st_lbl, style=st_color)
            meta_bits: list[str] = []
            if feed.leased_units:
                meta_bits.append(", ".join(feed.leased_units))
            if feed.owner:
                meta_bits.append(feed.owner)
            if meta_bits:
                line.append(f" ({' · '.join(meta_bits)})", style="dim")
            line.append("  ")
            rem = max(12, avail_w - display_cell_len(line.plain))
            title_snip, _ = summarize_lead_text(" ".join(feed.name.split()), rem)
            line.append(title_snip)
            blocks.append(MaxWidthBlock(line, max_width=TABLE_MAX_WIDTH, indent="  "))
    return blocks


def active_benchmark_conditions(
    details: ProgressDetails,
) -> list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]]:
    """Group numeric benchmark series by condition while preserving canonical `#0` metric order."""
    app = details.app
    comparable: dict[ComparisonKey, list[Observation]] = app.comparable_groups
    if not comparable:
        return []
    by_condition: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
    for key, observations in comparable.items():
        by_condition[key[0]].append((key, observations))

    active: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]] = []
    for condition, series in by_condition.items():
        has_numeric = any(
            app.baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
            for key, observations in series
        )
        if has_numeric:
            active.append((condition, series))
    return active


def build_chart_kind_selector(
    *,
    active_kind: str,
    tr: Callable[[str], str],
) -> Text:
    """Build clickable `[● Milestones chart]  [○ Trajectory chart]` right-aligned selector."""
    selector = Text(no_wrap=True)
    for idx, (kind_val, label_key) in enumerate(
        (("milestones", "Milestones chart"), ("search", "Trajectory chart"))
    ):
        if idx > 0:
            selector.append("  ")
        selected = active_kind == kind_val
        dot = "● " if selected else "○ "
        selector.append(
            f"[{dot}{tr(label_key)}]",
            style=Style(
                color=COLOR_BLUE if selected else None,
                bold=selected,
                dim=not selected,
                meta={"@click": f"app.set_chart_kind({kind_val!r})"},
            ),
        )
    return selector


def render_overview_measurements(
    details: ProgressDetails,
    active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
) -> list[RenderableType]:
    """Render condition-grouped benchmark tables, choosing node columns or node rows to fit the pane."""
    app = details.app
    blocks: list[RenderableType] = []
    single_condition = len(active_conditions) == 1
    avail_width = details.available_content_width()
    is_zh = app.language == "zh"
    charts_view = getattr(app, "charts_view", None)
    active_kind = charts_view.chart_kind if charts_view is not None else "milestones"
    bench_heading, bench_expanded = details.collapsible_section_heading(
        app.tr("Benchmark comparison"),
        section_key="overview:benchmark",
    )
    legend = build_measurement_color_legend(app.tr)
    selector = build_chart_kind_selector(active_kind=active_kind, tr=app.tr)
    single_row_width = (
        display_cell_len(bench_heading.plain)
        + 4
        + display_cell_len(legend.plain)
        + 4
        + display_cell_len(selector.plain)
    )
    inline_legend = single_row_width <= avail_width
    header_right = Text(no_wrap=True)
    if inline_legend:
        header_right.append_text(legend)
        header_right.append("    ")
    header_right.append_text(selector)
    header_bar = Table.grid(expand=True)
    header_bar.add_column(no_wrap=True)
    header_bar.add_column(justify="right", no_wrap=True)
    header_bar.add_row(
        bench_heading,
        header_right,
    )
    blocks.append(header_bar)
    if not bench_expanded:
        return blocks
    if not inline_legend:
        legend_line = Text("  ", no_wrap=True)
        legend_line.append_text(legend)
        blocks.append(legend_line)

    # Stage: lock shared widths across conditions so columns line up without layout shift.
    metric_labels = {
        key: _format_overview_metric_label(key, is_zh=is_zh)
        for _, cond_series in active_conditions
        for key, _ in cond_series
    }
    max_metric_cells = max(
        (display_cell_len(label.plain) for label in metric_labels.values()), default=18
    )
    metric_col_cap = 28 if avail_width < 96 else 36
    metric_col_width = min(metric_col_cap, max(18, max_metric_cells))

    baseline_label_cells = max(
        display_cell_len(f"#{BASELINE_ID}"),
        display_cell_len(app.tr("Baseline")),
    )
    max_baseline_val_cells = max(
        (
            display_cell_len(
                format_overview_metric_cell(
                    details,
                    BASELINE_ID,
                    key,
                    next((o for o in observations if o.exploration_id == BASELINE_ID), None),
                ).plain
            )
            for _, cond_series in active_conditions
            for key, observations in cond_series
        ),
        default=baseline_label_cells,
    )
    baseline_col_width = min(20, max(10, baseline_label_cells, max_baseline_val_cells))

    max_cand_val_cells = max(
        (
            display_cell_len(
                format_overview_metric_cell(
                    details,
                    obs.exploration_id,
                    key,
                    obs,
                ).plain
            )
            for _, cond_series in active_conditions
            for key, observations in cond_series
            for obs in observations
            if obs.exploration_id != BASELINE_ID
        ),
        default=14,
    )
    cand_col_min_width = min(22, max(14, max_cand_val_cells))
    cand_col_slot = cand_col_min_width + 2  # +2 for `padding=(0, 1)` inter-column gap

    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    table_budget = max(44, avail_width - 2)  # -2 for `MaxWidthBlock(..., indent="  ")`

    conditions: list[_BenchmarkCondition] = []
    for condition, series in active_conditions:
        measured_ids = {obs.exploration_id for _, observations in series for obs in observations}
        node_items = [
            item
            for item in items
            if item.exploration_id == BASELINE_ID or item.exploration_id in measured_ids
        ]
        metric_rows: list[_BenchmarkMetricRow] = []
        for key, observations in series:
            baseline = app.baselines.get(key)
            gains = (
                improvement_percent(obs.measurement, baseline)
                for obs in observations
                if obs.exploration_id != BASELINE_ID and obs.measurement.status == "valid"
            )
            best_gain = max(
                (gain for gain in gains if gain is not None and gain >= 0.5), default=None
            )
            metric_rows.append(
                _BenchmarkMetricRow(
                    key=key,
                    label=metric_labels[key],
                    observations={obs.exploration_id: obs for obs in observations},
                    best_gain=best_gain,
                )
            )
        conditions.append(
            _BenchmarkCondition(
                name=condition,
                metric_rows=metric_rows,
                baseline_item=next(
                    (item for item in node_items if item.exploration_id == BASELINE_ID), None
                ),
                candidate_items=[item for item in node_items if item.exploration_id != BASELINE_ID],
            )
        )

    # Stage: nodes-as-rows geometry, one `#ID name` row per node and one column per metric.
    node_label_cells = max(
        (
            display_cell_len(
                _format_overview_node_label(
                    details, item, items_by_id=items_by_id, inline=True
                ).plain
            )
            for cond in conditions
            for item in cond.nodes
        ),
        default=16,
    )
    node_col_width = min(36, max(16, node_label_cells))
    metric_header_cells = max(
        (
            display_cell_len(line)
            for key in metric_labels
            for line in _format_overview_metric_label(
                key, is_zh=is_zh, stacked=True
            ).plain.splitlines()
        ),
        default=12,
    )
    metric_value_col_width = min(
        22, max(12, max_cand_val_cells, max_baseline_val_cells, metric_header_cells)
    )
    max_metric_cols = max(1, (table_budget - node_col_width - 2) // (metric_value_col_width + 2))

    def candidate_columns(cond: _BenchmarkCondition) -> int:
        baseline_span = (baseline_col_width + 2) if cond.baseline_item is not None else 0
        return max(1, (table_budget - (metric_col_width + 2) - baseline_span) // cand_col_slot)

    for cond_idx, cond in enumerate(conditions):
        if cond_idx > 0:
            blocks.append(Text(""))
        if single_condition:
            blocks.append(Text(f"  ◆ {cond.name}", style=f"bold {COLOR_BLUE}"))
        else:
            cond_heading, cond_expanded = details.collapsible_section_heading(
                f"◆ {cond.name}",
                section_key=f"overview:benchmark:{cond.name}",
                indent="  ",
            )
            blocks.append(cond_heading)
            if not cond_expanded:
                continue
        # Stage: pick the orientation that splits this condition into fewer side-by-side chunks.
        # A few nodes read best as columns (metrics as rows, ties included); once the node columns
        # overflow the pane while the metric columns still fit, `#0, #1, #2...` stack down as rows.
        column_chunks = math.ceil(max(1, len(cond.candidate_items)) / candidate_columns(cond))
        row_chunks = math.ceil(max(1, len(cond.metric_rows)) / max_metric_cols)
        if row_chunks < column_chunks:
            blocks.extend(
                _render_nodes_as_rows(
                    details,
                    cond,
                    items_by_id=items_by_id,
                    node_col_width=node_col_width,
                    metric_col_width=metric_value_col_width,
                    max_metric_cols=max_metric_cols,
                    avail_width=avail_width,
                )
            )
        else:
            blocks.extend(
                _render_nodes_as_columns(
                    details,
                    cond,
                    items_by_id=items_by_id,
                    metric_col_width=metric_col_width,
                    baseline_col_width=baseline_col_width,
                    cand_col_min_width=cand_col_min_width,
                    max_candidate_cols=candidate_columns(cond),
                    table_budget=table_budget,
                    avail_width=avail_width,
                )
            )

    return blocks


@dataclass(frozen=True, slots=True)
class _BenchmarkMetricRow:
    """One metric of a benchmark condition with its per-node observations and best gain."""

    key: ComparisonKey
    label: Text
    observations: dict[str, Observation]
    best_gain: float | None


@dataclass(frozen=True, slots=True)
class _BenchmarkCondition:
    """Measured nodes and metric rows of one benchmark condition in `Benchmark comparison`."""

    name: str
    metric_rows: list[_BenchmarkMetricRow]
    baseline_item: ExplorationItem | None
    candidate_items: list[ExplorationItem]

    @property
    def nodes(self) -> list[ExplorationItem]:
        """Return measured nodes with the `#0` baseline always first."""
        head = [self.baseline_item] if self.baseline_item is not None else []
        return [*head, *self.candidate_items]


def _render_nodes_as_columns(
    details: ProgressDetails,
    cond: _BenchmarkCondition,
    *,
    items_by_id: dict[str, ExplorationItem],
    metric_col_width: int,
    baseline_col_width: int,
    cand_col_min_width: int,
    max_candidate_cols: int,
    table_budget: int,
    avail_width: int,
) -> list[RenderableType]:
    """Render metrics as rows with `#0` then candidate nodes as columns, chunked side by side."""
    app = details.app
    baseline_item = cond.baseline_item
    baseline_span = (baseline_col_width + 2) if baseline_item is not None else 0
    remaining_for_candidates = table_budget - (metric_col_width + 2) - baseline_span
    candidate_chunks = (
        split_balanced_chunks(cond.candidate_items, max_candidate_cols)
        if cond.candidate_items
        else [[]]
    )
    cols_per_chunk = len(candidate_chunks[0])
    effective_cand_width = (
        min(20, max(cand_col_min_width, remaining_for_candidates // cols_per_chunk - 2))
        if cols_per_chunk > 0
        else cand_col_min_width
    )
    hint_cells = min(14, max(8, effective_cand_width))
    cand_col_slot = cand_col_min_width + 2

    blocks: list[RenderableType] = []
    for chunk_idx, chunk in enumerate(candidate_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(candidate_chunks) > 1 else 0
        table = Table(
            expand=True,
            padding=(0, 1),
            border_style="dim",
            header_style="bold dim",
            pad_edge=False,
            box=None,
        )
        table.add_column(
            app.tr("Metric"),
            width=metric_col_width,
            no_wrap=True,
            overflow="ellipsis",
        )
        if baseline_item is not None:
            table.add_column(
                _format_overview_node_label(
                    details,
                    baseline_item,
                    items_by_id=items_by_id,
                    max_hint_cells=baseline_col_width,
                ),
                justify="right",
                width=baseline_col_width,
                no_wrap=True,
            )
        for cand_item in chunk:
            table.add_column(
                _format_overview_node_label(
                    details,
                    cand_item,
                    items_by_id=items_by_id,
                    max_hint_cells=hint_cells,
                ),
                justify="right",
                ratio=1,
                no_wrap=True,
            )
        for _ in range(pad_cols):
            table.add_column("", justify="right", ratio=1)

        for row in cond.metric_rows:
            cells: list[RenderableType] = [row.label]
            node_ids = [
                *([BASELINE_ID] if baseline_item is not None else []),
                *(cand_item.exploration_id or "" for cand_item in chunk),
            ]
            cells.extend(
                format_overview_metric_cell(
                    details,
                    eid,
                    row.key,
                    row.observations.get(eid),
                    item_map=row.observations,
                    best_col_gain=row.best_gain,
                )
                for eid in node_ids
            )
            cells.extend(Text("") for _ in range(pad_cols))
            table.add_row(*cells)

        # Cap narrow 1-chunk tables so small node counts stay compact on ultrawide monitors,
        # while allowing wide node counts to use the full available terminal width.
        natural_width = metric_col_width + 2 + baseline_span + cols_per_chunk * (cand_col_slot + 2)
        table_max_width = (
            min(avail_width, natural_width) if len(candidate_chunks) == 1 else avail_width
        )
        blocks.append(MaxWidthBlock(table, max_width=table_max_width, indent="  "))
    return blocks


def _render_nodes_as_rows(
    details: ProgressDetails,
    cond: _BenchmarkCondition,
    *,
    items_by_id: dict[str, ExplorationItem],
    node_col_width: int,
    metric_col_width: int,
    max_metric_cols: int,
    avail_width: int,
) -> list[RenderableType]:
    """Render `#0` then candidate nodes as rows with one column per metric, chunked by metrics."""
    app = details.app
    metric_chunks = split_balanced_chunks(cond.metric_rows, max_metric_cols)
    cols_per_chunk = len(metric_chunks[0]) if metric_chunks else 1
    blocks: list[RenderableType] = []
    for chunk_idx, chunk in enumerate(metric_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(metric_chunks) > 1 else 0
        table = Table(
            expand=True,
            padding=(0, 1),
            border_style="dim",
            header_style="bold dim",
            pad_edge=False,
            box=None,
        )
        table.add_column(
            app.tr("Node"),
            width=node_col_width,
            no_wrap=True,
            overflow="ellipsis",
        )
        for row in chunk:
            table.add_column(
                _format_overview_metric_label(row.key, is_zh=app.language == "zh", stacked=True),
                justify="right",
                ratio=1,
                min_width=metric_col_width,
            )
        for _ in range(pad_cols):
            table.add_column("", justify="right", ratio=1)

        for item in cond.nodes:
            eid = item.exploration_id or ""
            node_observations = [row.observations.get(eid) for row in chunk]
            # A node whose every metric failed reads as one `Failed` instead of a row of dashes.
            all_failed = (
                eid != BASELINE_ID
                and len(node_observations) > 1
                and all(
                    obs is not None
                    and obs.measurement.status == "failed"
                    and obs.measurement.value is None
                    for obs in node_observations
                )
            )
            cells: list[RenderableType] = [
                _format_overview_node_label(details, item, items_by_id=items_by_id, inline=True)
            ]
            for col_idx, row in enumerate(chunk):
                if all_failed:
                    cells.append(
                        Text(app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
                        if col_idx == 0
                        else Text("—", style="dim", no_wrap=True)
                    )
                    continue
                cells.append(
                    format_overview_metric_cell(
                        details,
                        eid,
                        row.key,
                        row.observations.get(eid),
                        item_map=row.observations,
                        best_col_gain=row.best_gain,
                    )
                )
            cells.extend(Text("") for _ in range(pad_cols))
            table.add_row(*cells)

        natural_width = node_col_width + 2 + cols_per_chunk * (metric_col_width + 2)
        table_max_width = (
            min(avail_width, natural_width) if len(metric_chunks) == 1 else avail_width
        )
        blocks.append(MaxWidthBlock(table, max_width=table_max_width, indent="  "))
    return blocks


def _format_overview_metric_label(
    key: ComparisonKey, *, is_zh: bool, stacked: bool = False
) -> Text:
    """Format clickable `<metric> (<short_unit>) ↑/↓`, with the unit on a second line when stacked.

    Metric rows use the one-line form; metric column headers (nodes-as-rows tables) stack the unit
    and arrow under the name so narrow columns keep the full metric name readable.
    """
    cond, metric, unit, direction = key
    arrow = "↑" if direction == "higher" else "↓"
    short_unit = compact_metric_unit(unit)
    disp_metric = localize_metric_identifier(metric, is_zh=is_zh)
    click = {"@click": f"app.open_metric_chart_png({cond!r}, {metric!r}, {unit!r}, {direction!r})"}
    label = Text(no_wrap=True)
    label.append(disp_metric, style=Style(color=COLOR_BLUE, meta=click))
    label.append("\n" if stacked else " ")
    if short_unit:
        label.append(f"({short_unit}) ", style=Style(dim=True, meta=click))
    label.append(arrow, style=Style(color=COLOR_SKY, meta=click))
    return label


def _format_overview_node_label(
    details: ProgressDetails,
    item: ExplorationItem,
    *,
    items_by_id: dict[str, ExplorationItem],
    max_hint_cells: int = 64,
    inline: bool = False,
) -> Text:
    """Format a clickable `#ID` plus compact name, stacked for column headers or inline for rows."""
    app = details.app
    eid = item.exploration_id or ""
    status = app.display_status(item)
    muted = eid == BASELINE_ID or status in ("retired", "rejected")
    node_color = resolve_node_display_color(
        item,
        status,
        baselines=app.baselines,
        items_by_id=items_by_id,
    )
    id_color: str | None = (
        None if muted else (node_color if node_color != "default" else COLOR_BLUE)
    )
    click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
    label = Text(no_wrap=inline)
    label.append(
        f"#{eid}",
        style=Style(color=id_color, bold=not muted, dim=muted, meta=click),
    )
    raw_name = app.tr("Baseline") if eid == BASELINE_ID else " ".join(item.name.split())
    if raw_name and max_hint_cells >= 4:
        hint = raw_name if inline else summarize_lead_text(raw_name, max_hint_cells)[0]
        label.append(" " if inline else "\n")
        label.append(hint, style=Style(dim=True, meta=click))
    return label


def format_overview_metric_cell(
    details: ProgressDetails,
    exploration_id: str,
    key: ComparisonKey,
    observation: Observation | None,
    *,
    item_map: dict[str, Observation] | None = None,
    best_col_gain: float | None = None,
) -> Text:
    """Format one `value (+gain%)` cell using `#0` and measured-ancestor progress for color."""
    app = details.app
    baseline = app.baselines.get(key)
    if exploration_id == BASELINE_ID:
        if baseline is not None:
            cell = Text(format_overview_number(baseline.value), style="dim", no_wrap=True)
            if baseline.source.exploration_id != BASELINE_ID:
                tag = app.tr("control #{source}").format(source=baseline.source.exploration_id)
                cell.append(f" ({tag})", style="dim")
            return cell
        if observation is not None and observation.measurement.status == "failed":
            return Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
        return Text("—", style="dim", no_wrap=True)

    if observation is None:
        return Text("—", style="dim", no_wrap=True)
    measurement = observation.measurement
    if measurement.status == "failed":
        return Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
    if measurement.status == "reference":
        val = format_overview_number(measurement.value) if measurement.value is not None else "—"
        ref_gain = improvement_percent(measurement, baseline, allow_reference=True)
        if ref_gain is None:
            return Text(val, style=COLOR_AMBER, no_wrap=True)
        ref_val_style, ref_gain_style = gain_tier_styles(
            gain_tier(ref_gain, ref_gain), is_reference=True
        )
        return Text.assemble(
            (val, ref_val_style),
            (f" ({format_improvement_percent(ref_gain)})", ref_gain_style),
            no_wrap=True,
        )

    val_str = format_overview_number(measurement.value) if measurement.value is not None else "—"
    gain = improvement_percent(measurement, baseline)
    if gain is None:
        return Text(val_str, style=COLOR_SKY, no_wrap=True)

    items_by_id = {it.exploration_id: it for it in app.items if it.exploration_id is not None}
    item_obj = items_by_id.get(exploration_id)
    tier = (
        classify_measurement_gain(
            item_obj, measurement, baselines=app.baselines, items_by_id=items_by_id
        )
        if item_obj is not None
        else ("parent" if gain > 0.05 else ("regressed" if gain < -0.05 else "neutral"))
    )
    if item_obj is None and item_map and gain > 0.05:
        for ancestor_id in observation.ancestor_ids:
            if ancestor_id == BASELINE_ID:
                continue
            anc_obs = item_map.get(ancestor_id)
            if (
                anc_obs is not None
                and anc_obs.measurement.status == "valid"
                and anc_obs.measurement.value is not None
            ):
                anc_gain = relative_improvement_percent(measurement, anc_obs.measurement.value)
                if anc_gain is not None and anc_gain <= 0.05:
                    tier = "baseline_only"
                    break

    is_winner = best_col_gain is not None and tier == "parent" and abs(gain - best_col_gain) < 1e-6
    gain_label = format_improvement_percent(gain)
    if tier == "parent":
        return Text.assemble(
            (val_str, "bold" if is_winner else ""),
            (f" ({gain_label})", f"bold {COLOR_GREEN}" if is_winner else COLOR_GREEN),
            no_wrap=True,
        )
    if tier in ("baseline_only", "parent_only"):
        return Text.assemble(
            (val_str, ""),
            (f" ({gain_label})", COLOR_LIME),
            no_wrap=True,
        )
    if tier == "regressed":
        # A drop against the strongest measured parent stays rose even while ancestors keep the
        # node above `#0`, so the cross-node table never paints a regression as progress.
        return Text.assemble(
            (val_str, "dim"),
            (f" ({gain_label})", COLOR_ROSE),
            no_wrap=True,
        )
    return Text(val_str, style="dim", no_wrap=True)


def active_prenode_activities(details: ProgressDetails) -> list[tuple[str, str]]:
    """Return `(actor_label, activity_text)` for live members working before registering a `#ID` node."""
    app = details.app
    if not app.show_live_progress:
        return []
    rows: list[tuple[str, str]] = []
    for member in app.team_snapshot.members:
        if member.state != "running" or not member.step:
            continue
        if member.step in (
            "study_framework",
            "study_primary",
            "study_environment",
            "prepare_baseline",
            "check_reference_adoption",
            "adopt_reference",
            "select_direction",
            "resume_guidance",
        ):
            wg_label = localize_workgroup_name(member.workgroup, app.language, role=member.role)
            actor = f"{wg_label} ({member.agent})"
            activity = app.team_graph.describe_member_activity(member, "running")
            rows.append((actor, activity))
    return rows


def render_overview_explorations(
    details: ProgressDetails,
    items: list[ExplorationItem],
    prenode_rows: Sequence[tuple[str, str]] = (),
) -> list[RenderableType]:
    """Render all exploration branches ordered by status priority and distinguished by color."""
    app = details.app
    status_counts: dict[str, int] = defaultdict(int)
    for item in items:
        status_counts[app.display_status(item)] += 1

    subtitle_parts = [app.tr("{count} nodes").format(count=len(items))]
    for status_key in OVERVIEW_STATUS_ORDER:
        count = status_counts.get(status_key, 0)
        if count:
            subtitle_parts.append(f"{count} {app.exploration_status_label(status_key)}")
    exp_heading, exp_expanded = details.collapsible_section_heading(
        app.tr("Explorations"),
        section_key="overview:explorations",
        subtitle=" · ".join(subtitle_parts),
    )
    blocks: list[RenderableType] = [exp_heading]
    if not exp_expanded:
        return blocks

    ordered_items = sorted(
        items,
        key=lambda it: (
            0
            if it.exploration_id == BASELINE_ID
            else OVERVIEW_STATUS_PRIORITY.get(app.display_status(it), 99),
        ),
    )
    primary_items: list[ExplorationItem] = []
    unadopted_items: list[ExplorationItem] = []
    for it in ordered_items:
        if it.exploration_id != BASELINE_ID and app.display_status(it) in ("retired", "rejected"):
            unadopted_items.append(it)
        else:
            primary_items.append(it)

    if primary_items and len(unadopted_items) >= 4:
        append_overview_branch_rows(details, blocks, primary_items)
        blocks.append(Text(""))
        unadopted_heading, unadopted_expanded = details.collapsible_section_heading(
            app.tr("Unadopted"),
            section_key="overview:explorations:unadopted",
            subtitle=str(len(unadopted_items)),
            default_expanded=len(unadopted_items) <= 8,
            indent="  ",
        )
        blocks.append(unadopted_heading)
        if unadopted_expanded:
            append_overview_branch_rows(details, blocks, unadopted_items)
    elif ordered_items:
        append_overview_branch_rows(details, blocks, ordered_items)
    for actor, activity in prenode_rows:
        row = Text("  ")
        row.append("◌ ", style=COLOR_BLUE)
        row.append(actor, style=f"bold {COLOR_BLUE}")
        row.append(f"  ·  {activity}", style="dim")
        blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))

    return blocks


def append_overview_branch_rows(
    details: ProgressDetails,
    blocks: list[RenderableType],
    branch_items: list[ExplorationItem],
) -> None:
    """Append formatted exploration rows onto `blocks` with smart vertical rhythm."""
    app = details.app
    items_by_id = {it.exploration_id: it for it in app.items if it.exploration_id is not None}
    prev_had_body = False
    for idx, item in enumerate(branch_items):
        eid = item.exploration_id or ""
        status = app.display_status(item)
        color = resolve_node_display_color(
            item, status, baselines=app.baselines, items_by_id=items_by_id
        )
        glyph = STATUS_GLYPHS.get(status, "◦")
        muted = status in ("retired", "rejected")
        target_tab = (
            "experiment"
            if (item.measurements or item.experiment_summary or item.experiment_result)
            else "proposal-tab"
        )
        click = {"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"}

        summary_line = format_overview_item_summary(details, item, status, target_tab=target_tab)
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

        meta_parts: list[Text | str] = []
        if eid == BASELINE_ID:
            meta_parts.append(app.tr("Baseline"))
        elif item.parent_exploration_ids:
            parents = item.parent_exploration_ids
            lineage = (
                " ".join(f"#{pid}" for pid in parents[:3])
                if len(parents) <= 3
                else " ".join(f"#{pid}" for pid in parents[:2]) + " …"
            )
            meta_parts.append(f"← {lineage}")
        if owner_badge := compact_node_owner_badge(app, item, max_cells=32):
            meta_parts.append(owner_badge)
        if node_sessions := app.node_inner_sessions.get(eid):
            any_live = any(sess.live for sess in node_sessions)
            prefix = (
                ("● 任务 " if any_live else "任务 ")
                if app.language == "zh"
                else ("● run " if any_live else "run ")
            )
            more = f" +{len(node_sessions) - 1}" if len(node_sessions) > 1 else ""
            sess_click = {"@click": f"app.open_inner_session({node_sessions[0].name!r}, {eid!r})"}
            meta_parts.append(
                Text(
                    f"{prefix}{node_sessions[0].name}{more}",
                    style=Style(
                        color=COLOR_SKY if any_live else COLOR_BLUE,
                        meta=sess_click,
                    ),
                )
            )

        effective_elapsed = (
            app.usage_summary.active_seconds
            if app.show_live_progress or item.active_work_started_at_seconds is not None
            else None
        )
        node_secs = item.node_duration_seconds(effective_elapsed)
        # Single-channel status rule: leading glyph (`✓` mature, `●` active, `○` retired) and
        # session-wide `#pause-bar` already encode primary status & pause state; append text only
        # when a specific sub-phase (`queued`, `running`, `awaiting review`, or `blocked`)
        # adds genuinely new information.
        phase_qualifier = ""
        if status == "experimenting":
            if item.estimated_seconds and not has_body:
                phase_qualifier = app.tr("Running · est. {duration}").format(
                    duration=format_seconds(item.estimated_seconds)
                )
            else:
                phase_qualifier = app.status_phase_label(status)
        elif status in ("queued_for_experiment", "pending_confirmation", "blocked"):
            phase_qualifier = app.status_phase_label(status)
        if phase_qualifier:
            meta_parts.append(phase_qualifier)
        if node_secs is not None and node_secs > 0:
            meta_parts.append(format_seconds(node_secs))

        row.append("   ", style="dim")
        for idx, part in enumerate(meta_parts):
            if idx > 0:
                row.append(" · ", style="dim")
            if isinstance(part, Text):
                row.append_text(part)
            else:
                row.append(part, style="dim")
        blocks.append(MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH))

        if summary_line is not None:
            blocks.append(OverviewNoteBlock(summary_line, max_width=PROSE_MAX_WIDTH))


def format_overview_item_summary(
    details: ProgressDetails,
    item: ExplorationItem,
    status: DisplayStatus,
    *,
    target_tab: str,
) -> Text | None:
    """Build a concise 1–2 line lead takeaway for `item`, linking to `Details →` when long."""
    app = details.app
    eid = item.exploration_id or ""
    muted = status in ("retired", "rejected")
    summary = ProseText()
    if item.adopted_conditions:
        distinct_conds = {cond for cond, *_ in app.comparable_groups}
        if len(distinct_conds) > 1 or len(item.adopted_conditions) > 1:
            adopted_label = app.tr("Adopted {conditions}").format(
                conditions=", ".join(item.adopted_conditions)
            )
        else:
            adopted_label = "已采纳" if app.language == "zh" else "Adopted"
        summary.append(adopted_label, style=f"bold {COLOR_GREEN}")

    preferred_note = (
        (item.experiment_summary or item.analysis_summary or "")
        if status in ("experimenting", "queued_for_experiment")
        else (
            (item.branch_stop_reason or item.analysis_summary or item.experiment_summary or "")
            if muted
            else (item.analysis_summary or item.experiment_summary or "")
        )
    )
    localized_note = localize_system_summary(
        preferred_note,
        app.language,
    )
    raw_note = REDUNDANT_NODE_LEAD_RE.sub("", strip_markdown_inline(localized_note)).strip()
    if raw_note:
        snippet, truncated = summarize_lead_text(raw_note, OVERVIEW_NOTE_CELLS)
        if summary:
            summary.append(" · ", style="dim")
        summary.append(snippet, style="dim" if muted else "")
        if truncated:
            summary.append("  ")
            summary.append_text(
                format_action_button(
                    app.tr("Details →"),
                    action=f"app.jump_to_node({eid!r}, {target_tab!r})",
                )
            )
        return summary

    if item.measurements:
        # Measured rows keep their semantic colors on unadopted nodes, matching graph cards.
        footer = app.graph.card_footer(item, status)
        if footer.plain:
            if summary:
                summary.append("   ")
            summary.append_text(footer)
            return summary
    if item.branch_stop_reason:
        snippet, _ = summarize_lead_text(
            strip_markdown_inline(item.branch_stop_reason), OVERVIEW_NOTE_CELLS
        )
        if summary:
            summary.append(" · ", style="dim")
        summary.append(snippet, style="dim")
        return summary
    return summary if summary else None
