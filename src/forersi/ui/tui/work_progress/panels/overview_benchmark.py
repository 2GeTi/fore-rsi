# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Aligned borderless benchmark tables and scale/legend controls for `Overview` and `Experiments`.

Consumes `BenchmarkSkeletonModel` and `BenchmarkLayoutPlan` from `overview_model.py` and emits
direct single/two-line `rich.text.Text` rows (avoiding `rich.table.Table` solver cost) with
adaptive nodes-as-columns vs nodes-as-rows orientation and narrow-viewport control wrapping.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from rich.console import RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from forersi.reporting import BASELINE_ID, ComparisonKey
from forersi.reporting.chart_layout import (
    ChartScale,
    ChartSessionMeta,
    ChartYMode,
    build_chart_scale,
    resolve_effective_y_mode,
)
from forersi.ui.tui.work_progress.graphs.charts_view import CHART_Y_MODE_OPTIONS
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    gain_tier_styles,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import ProseText
from forersi.ui.tui.work_progress.panels.overview_model import (
    BenchmarkConditionModel,
    BenchmarkConditionSeries,
    BenchmarkLayoutPlan,
    BenchmarkMetricMeta,
    BenchmarkNodeMeta,
    BenchmarkSkeletonModel,
    OverviewRenderContext,
    PreclassifiedCell,
    build_benchmark_skeleton,
    collect_supported_y_modes,
    solve_benchmark_layout,
)
from forersi.ui.tui.work_progress.panels.text_format import (
    display_cell_len,
    split_balanced_chunks,
    summarize_lead_text,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "build_measurement_color_legend",
    "render_overview_benchmarks",
]


def build_measurement_color_legend(
    tr: Callable[[str], str],
    *,
    max_width: int | None = None,
) -> Text:
    """Build a quiet color legend (`Improved`, `Screen reference`, `Regressed / failed`)."""
    full_specs = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen reference")),
        (COLOR_ROSE, tr("Regressed / failed")),
    )
    compact_specs = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen")),
        (COLOR_ROSE, tr("Regressed")),
    )

    def _assemble(specs: tuple[tuple[str, str], ...], sep: str) -> Text:
        out = Text(no_wrap=True)
        for idx, (color, lbl) in enumerate(specs):
            if idx > 0:
                out.append(sep)
            out.append("● ", style=color)
            out.append(lbl, style="dim")
        return out

    full_line = _assemble(full_specs, "   ")
    if max_width is None or display_cell_len(full_line.plain) <= max_width:
        return full_line
    for specs, sep in ((full_specs, "  "), (compact_specs, "  "), (compact_specs, " ")):
        cand = _assemble(specs, sep)
        if display_cell_len(cand.plain) <= max_width:
            return cand

    wrapped = Text(no_wrap=True)
    cur_w = 0
    for idx, (color, lbl) in enumerate(compact_specs):
        item_w = 2 + display_cell_len(lbl)
        if idx > 0:
            if cur_w + 2 + item_w <= max_width:
                wrapped.append("  ")
                cur_w += 2
            else:
                wrapped.append("\n  ")
                cur_w = 0
        wrapped.append("● ", style=color)
        wrapped.append(lbl, style="dim")
        cur_w += item_w
    return wrapped


def render_overview_benchmarks(
    details: ProgressDetails,
    ctx: OverviewRenderContext,
    active_conditions: Sequence[BenchmarkConditionSeries],
    items: Sequence[ExplorationItem],
) -> list[RenderableType]:
    """Render condition-grouped benchmark tables and responsive Y-axis / chart-kind controls.

    Called by `overview_tab.render_overview_view`. Reuses `details.overview_benchmark_cache` across
    `raw` / `gain_pct` / `multiple` toggles and pane resizes so only cell formatting and width
    arithmetic run per refresh.
    """
    app = details.app
    is_zh = app.language == "zh"
    avail_width = ctx.avail_width
    supported_modes = collect_supported_y_modes(details, active_conditions)
    effective_y_mode: ChartYMode = (
        ctx.requested_y_mode if ctx.requested_y_mode in supported_modes else "raw"
    )

    bench_heading, bench_expanded = details.collapsible_section_heading(
        app.tr("Benchmark comparison"),
        section_key="overview:benchmark",
    )
    sub_row_budget = max(16, avail_width - 2)
    full_legend = build_measurement_color_legend(app.tr)
    y_selector = _build_chart_y_mode_selector(
        active_y_mode=effective_y_mode,
        supported_modes=supported_modes,
        tr=app.tr,
        is_zh=is_zh,
    )
    full_selector = _build_chart_kind_selector(active_kind=ctx.active_chart_kind, tr=app.tr)
    controls = Text.assemble(y_selector, "   ", full_selector, no_wrap=True)
    heading_w = display_cell_len(bench_heading.plain)
    controls_w = display_cell_len(controls.plain)
    controls_fit_header = (heading_w + 3 + controls_w) <= avail_width
    inline_legend = (
        heading_w + 3 + display_cell_len(full_legend.plain) + 3 + controls_w
    ) <= avail_width

    header_bar = Table.grid(expand=True)
    header_bar.add_column(no_wrap=True)
    header_bar.add_column(justify="right", no_wrap=True)
    if inline_legend:
        header_bar.add_row(bench_heading, Text.assemble(full_legend, "   ", controls, no_wrap=True))
    elif controls_fit_header:
        header_bar.add_row(bench_heading, controls)
    else:
        header_bar.add_row(bench_heading, Text(""))
    blocks: list[RenderableType] = [header_bar]
    if not bench_expanded:
        return blocks

    if not controls_fit_header:
        blocks.append(Text.assemble("  ", y_selector, no_wrap=True))
        narrow_selector = _build_chart_kind_selector(
            active_kind=ctx.active_chart_kind,
            tr=app.tr,
            max_width=sub_row_budget,
        )
        blocks.append(Text.assemble("  ", narrow_selector, no_wrap=True))
    if not inline_legend:
        narrow_legend = build_measurement_color_legend(app.tr, max_width=sub_row_budget)
        legend_line = Text("  ", no_wrap=True)
        legend_line.append_text(narrow_legend)
        blocks.append(legend_line)

    # Stage: reuse Y-mode- and width-independent skeleton across scale toggles and pane resizes.
    cached_skel = details.overview_benchmark_cache
    if (
        cached_skel is not None
        and cached_skel[0] == ctx.benchmark_skeleton_key
        and isinstance(cached_skel[1], BenchmarkSkeletonModel)
    ):
        skeleton = cached_skel[1]
    else:
        skeleton = build_benchmark_skeleton(details, active_conditions, items, is_zh=is_zh)
        details.overview_benchmark_cache = (ctx.benchmark_skeleton_key, skeleton)

    scales_by_key = _resolve_condition_scales(
        details,
        active_conditions,
        requested_y_mode=ctx.requested_y_mode,
        is_zh=is_zh,
    )

    baseline_label_cells = max(
        display_cell_len(f"#{BASELINE_ID}"),
        display_cell_len(app.tr("Baseline")),
    )
    max_baseline_val_cells = baseline_label_cells
    max_cand_val_cells = 10 if avail_width < 52 else 14
    dash_cell = Text("—", style="dim", no_wrap=True)
    failed_cell = Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)

    formatted_by_cond: list[list[dict[str, Text]]] = []
    for cond in skeleton.conditions:
        cond_rows: list[dict[str, Text]] = []
        for row in cond.rows:
            row_scale = scales_by_key.get(row.meta.key)
            formatted_cells: dict[str, Text] = {}
            for eid, pre_cell in row.cells.items():
                cell = _render_preclassified_cell(
                    pre_cell,
                    row_scale,
                    dash_cell=dash_cell,
                    failed_cell=failed_cell,
                )
                formatted_cells[eid] = cell
                c_w = cell.cell_len
                if eid == BASELINE_ID:
                    max_baseline_val_cells = max(max_baseline_val_cells, c_w)
                elif pre_cell.has_observation:
                    max_cand_val_cells = max(max_cand_val_cells, c_w)
            cond_rows.append(formatted_cells)
        formatted_by_cond.append(cond_rows)

    layout = solve_benchmark_layout(
        skeleton,
        avail_width=avail_width,
        baseline_label_cells=baseline_label_cells,
        max_baseline_val_cells=max_baseline_val_cells,
        max_cand_val_cells=max_cand_val_cells,
    )
    inline_metric_labels = {
        key: _format_metric_label(meta, stacked=False) for key, meta in skeleton.metrics.items()
    }
    stacked_metric_labels = {
        key: _format_metric_label(meta, stacked=True) for key, meta in skeleton.metrics.items()
    }
    inline_node_labels = {
        eid: _format_node_label(meta, inline=True) for eid, meta in skeleton.nodes.items()
    }

    single_condition = len(skeleton.conditions) == 1
    for cond_idx, (cond, cond_cells) in enumerate(
        zip(skeleton.conditions, formatted_by_cond, strict=True)
    ):
        if cond_idx > 0:
            blocks.append(Text(""))
        if single_condition:
            blocks.append(ProseText(f"  ◆\u00a0{cond.name}", style=f"bold {COLOR_BLUE}"))
        else:
            cond_heading, cond_expanded = details.collapsible_section_heading(
                f"◆\u00a0{cond.name}",
                section_key=f"overview:benchmark:{cond.name}",
                indent="  ",
            )
            blocks.append(cond_heading)
            if not cond_expanded:
                continue
        mode, max_cols = layout.orientation_for(cond)
        if mode == "rows":
            blocks.extend(
                _render_nodes_as_rows(
                    details,
                    cond,
                    cond_cells,
                    inline_node_labels=inline_node_labels,
                    stacked_metric_labels=stacked_metric_labels,
                    layout=layout,
                    max_metric_cols=max_cols,
                )
            )
        else:
            blocks.extend(
                _render_nodes_as_columns(
                    details,
                    cond,
                    cond_cells,
                    nodes=skeleton.nodes,
                    inline_metric_labels=inline_metric_labels,
                    layout=layout,
                    max_candidate_cols=max_cols,
                )
            )
    return blocks


def _build_chart_kind_selector(
    *,
    active_kind: str,
    tr: Callable[[str], str],
    max_width: int | None = None,
) -> Text:
    def _assemble_pair(pairs: tuple[tuple[str, str], ...], sep: str) -> Text:
        out = Text(no_wrap=True)
        for idx, (kind_val, lbl) in enumerate(pairs):
            if idx > 0:
                out.append(sep)
            selected = active_kind == kind_val
            dot = "● " if selected else "○ "
            out.append(
                f"[{dot}{lbl}]",
                style=Style(
                    color=COLOR_BLUE if selected else None,
                    bold=selected,
                    dim=not selected,
                    meta={"@click": f"app.set_chart_kind({kind_val!r})"},
                ),
            )
        return out

    full_pairs = (("milestones", tr("Milestones chart")), ("search", tr("Trajectory chart")))
    full_line = _assemble_pair(full_pairs, "  ")
    if max_width is None or display_cell_len(full_line.plain) <= max_width:
        return full_line

    short_pairs = (
        ("milestones", tr("Milestones:").rstrip(":：")),
        ("search", tr("Trajectory")),
    )
    for sep in ("  ", " "):
        cand = _assemble_pair(short_pairs, sep)
        if display_cell_len(cand.plain) <= max_width:
            return cand

    other_kind = "search" if active_kind == "milestones" else "milestones"
    active_short = dict(short_pairs).get(active_kind, tr("Milestones:"))
    return Text.assemble(
        (
            f"[● {active_short} ⇄]",
            Style(
                color=COLOR_BLUE, bold=True, meta={"@click": f"app.set_chart_kind({other_kind!r})"}
            ),
        ),
        no_wrap=True,
    )


def _build_chart_y_mode_selector(
    *,
    active_y_mode: ChartYMode,
    supported_modes: frozenset[ChartYMode],
    tr: Callable[[str], str],
    is_zh: bool,
) -> Text:
    selector = Text(no_wrap=True)
    selector.append(f"{tr('Y-axis')} ", style="dim")
    for idx, (mode_val, en_lbl, zh_lbl) in enumerate(CHART_Y_MODE_OPTIONS):
        if idx > 0:
            selector.append(" ")
        lbl = zh_lbl if is_zh else en_lbl
        selected = mode_val == active_y_mode
        enabled = mode_val in supported_modes
        style = (
            Style(
                color=COLOR_BLUE, bold=True, meta={"@click": f"app.set_chart_y_mode({mode_val!r})"}
            )
            if selected
            else (
                Style(dim=True, meta={"@click": f"app.set_chart_y_mode({mode_val!r})"})
                if enabled
                else Style(color="#64748b", dim=True)
            )
        )
        selector.append(f"[{lbl}]", style=style)
    return selector


def _resolve_condition_scales(
    details: ProgressDetails,
    active_conditions: Sequence[BenchmarkConditionSeries],
    *,
    requested_y_mode: ChartYMode,
    is_zh: bool,
) -> dict[ComparisonKey, ChartScale | None]:
    baselines = details.app.view.snapshot.baselines
    scales_by_key: dict[ComparisonKey, ChartScale | None] = {}
    for _, cond_series in active_conditions:
        for key, observations in cond_series:
            if key in scales_by_key:
                continue
            baseline = baselines.get(key)
            eff_mode = resolve_effective_y_mode(requested_y_mode, key[3], baseline, observations)
            scales_by_key[key] = (
                build_chart_scale(
                    key[3],
                    baseline,
                    ChartSessionMeta(condition=key[0], metric=key[1], unit=key[2], is_zh=is_zh),
                    y_mode=eff_mode,
                    observations=observations,
                )
                if eff_mode != "raw"
                else None
            )
    return scales_by_key


def _render_preclassified_cell(
    pre: PreclassifiedCell,
    scale: ChartScale | None,
    *,
    dash_cell: Text,
    failed_cell: Text,
) -> Text:
    if pre.kind == "failed":
        return failed_cell
    if pre.kind == "plain":
        return Text(pre.val_str, style=COLOR_SKY, no_wrap=True) if pre.val_str else dash_cell
    if pre.kind == "baseline":
        assert pre.raw_value is not None
        lead_txt = (
            f"{scale.badge_text(pre.raw_value, mathtext=False)} ({pre.val_str})"
            if scale is not None
            else pre.val_str
        )
        return Text(f"{lead_txt}{pre.control_suffix}", style="dim", no_wrap=True)
    if pre.kind == "reference":
        if pre.raw_value is None or not pre.gain_label:
            return Text(pre.val_str, style=COLOR_AMBER, no_wrap=True)
        val_style, gain_style = gain_tier_styles(pre.tier, is_reference=True)
        if scale is not None:
            return Text.assemble(
                (scale.badge_text(pre.raw_value, mathtext=False), gain_style),
                (f" ({pre.val_str})", val_style),
                no_wrap=True,
            )
        return Text.assemble(
            (pre.val_str, val_style),
            (f" ({pre.gain_label})", gain_style),
            no_wrap=True,
        )

    assert pre.raw_value is not None
    if pre.tier == "parent":
        gain_style = f"bold {COLOR_GREEN}" if pre.is_winner else COLOR_GREEN
        raw_val_style = "bold" if pre.is_winner else ""
        scaled_val_style = "bold" if pre.is_winner else "dim"
    elif pre.tier in ("baseline_only", "parent_only"):
        gain_style, raw_val_style, scaled_val_style = COLOR_LIME, "", "dim"
    elif pre.tier == "regressed":
        gain_style, raw_val_style, scaled_val_style = COLOR_ROSE, "dim", "dim"
    else:
        if scale is None:
            return Text(pre.val_str, style="dim", no_wrap=True)
        gain_style, raw_val_style, scaled_val_style = "dim", "dim", "dim"

    if scale is not None:
        return Text.assemble(
            (scale.badge_text(pre.raw_value, mathtext=False), gain_style),
            (f" ({pre.val_str})", scaled_val_style),
            no_wrap=True,
        )
    return Text.assemble(
        (pre.val_str, raw_val_style),
        (f" ({pre.gain_label})", gain_style),
        no_wrap=True,
    )


def _fit_aligned_cell(cell: Text, width: int, *, right: bool) -> Text:
    c_len = cell.cell_len
    if c_len == width:
        return cell
    if c_len > width:
        clipped = cell.copy()
        clipped.no_wrap = True
        clipped.truncate(width, overflow="ellipsis")
        return clipped
    pad = " " * (width - c_len)
    if right:
        return Text.assemble(pad, cell, no_wrap=True)
    padded = cell.copy()
    padded.no_wrap = True
    padded.append(pad)
    return padded


def _assemble_aligned_row(
    cells: Sequence[Text],
    widths: Sequence[int],
    *,
    right_flags: Sequence[bool],
    indent: str = "  ",
) -> list[Text]:
    if not any("\n" in c.plain for c in cells):
        line = Text(indent, no_wrap=True)
        for idx, (cell, col_w, is_right) in enumerate(zip(cells, widths, right_flags, strict=True)):
            if idx > 0:
                line.append("  ")
            line.append_text(_fit_aligned_cell(cell, col_w, right=is_right))
        return [line]

    split_cols = [c.split("\n") for c in cells]
    max_lines = max(len(parts) for parts in split_cols)
    out_lines: list[Text] = []
    for line_idx in range(max_lines):
        line = Text(indent, no_wrap=True)
        for col_idx, (parts, col_w, is_right) in enumerate(
            zip(split_cols, widths, right_flags, strict=True)
        ):
            if col_idx > 0:
                line.append("  ")
            offset = max_lines - len(parts)
            sub_cell = parts[line_idx - offset] if line_idx >= offset else Text("", no_wrap=True)
            line.append_text(_fit_aligned_cell(sub_cell, col_w, right=is_right))
        out_lines.append(line)
    return out_lines


def _distribute_equal_widths(
    total_budget: int,
    count: int,
    min_width: int,
    max_width: int = 26,
) -> list[int]:
    if count <= 0:
        return []
    usable = max(count * min_width, total_budget - 2 * (count - 1))
    base, rem = divmod(usable, count)
    return [min(max_width, max(min_width, base + (1 if i < rem else 0))) for i in range(count)]


def _render_nodes_as_columns(
    details: ProgressDetails,
    cond: BenchmarkConditionModel,
    cond_cells: Sequence[dict[str, Text]],
    *,
    nodes: dict[str, BenchmarkNodeMeta],
    inline_metric_labels: dict[ComparisonKey, Text],
    layout: BenchmarkLayoutPlan,
    max_candidate_cols: int,
) -> list[RenderableType]:
    app = details.app
    baseline_id = cond.baseline_id
    baseline_span = (layout.baseline_col_width + 2) if baseline_id is not None else 0
    remaining = max(0, layout.table_budget - (layout.metric_col_width + 2) - baseline_span)
    candidate_chunks = (
        split_balanced_chunks(list(cond.candidate_ids), max_candidate_cols)
        if cond.candidate_ids
        else [[]]
    )
    cols_per_chunk = len(candidate_chunks[0])
    cand_widths = _distribute_equal_widths(
        remaining,
        cols_per_chunk,
        layout.cand_col_min_width,
        max_width=24 if len(candidate_chunks) == 1 else 28,
    )
    hint_cells = min(14, max(8, cand_widths[0] if cand_widths else layout.cand_col_min_width))
    dash_cell = Text("—", style="dim", no_wrap=True)

    blocks: list[RenderableType] = []
    for chunk_idx, chunk in enumerate(candidate_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(candidate_chunks) > 1 else 0
        widths = [
            layout.metric_col_width,
            *([layout.baseline_col_width] if baseline_id is not None else []),
            *cand_widths[: len(chunk) + pad_cols],
        ]
        right_flags = [False, *([True] * (len(widths) - 1))]

        header_cells: list[Text] = [Text(app.tr("Metric"), style="bold dim", no_wrap=True)]
        if baseline_id is not None:
            header_cells.append(
                _format_node_label(nodes[baseline_id], max_hint_cells=layout.baseline_col_width)
            )
        header_cells.extend(
            _format_node_label(nodes[cand_id], max_hint_cells=hint_cells) for cand_id in chunk
        )
        header_cells.extend(Text("", no_wrap=True) for _ in range(pad_cols))
        blocks.extend(_assemble_aligned_row(header_cells, widths, right_flags=right_flags))

        node_ids = [*([baseline_id] if baseline_id is not None else []), *chunk]
        for row, formatted in zip(cond.rows, cond_cells, strict=True):
            row_cells: list[Text] = [
                inline_metric_labels[row.meta.key],
                *(formatted.get(eid, dash_cell) for eid in node_ids),
                *(Text("", no_wrap=True) for _ in range(pad_cols)),
            ]
            blocks.extend(_assemble_aligned_row(row_cells, widths, right_flags=right_flags))
    return blocks


def _render_nodes_as_rows(
    details: ProgressDetails,
    cond: BenchmarkConditionModel,
    cond_cells: Sequence[dict[str, Text]],
    *,
    inline_node_labels: dict[str, Text],
    stacked_metric_labels: dict[ComparisonKey, Text],
    layout: BenchmarkLayoutPlan,
    max_metric_cols: int,
) -> list[RenderableType]:
    app = details.app
    indexed_rows = list(zip(cond.rows, cond_cells, strict=True))
    metric_chunks = split_balanced_chunks(indexed_rows, max_metric_cols)
    cols_per_chunk = len(metric_chunks[0]) if metric_chunks else 1
    remaining = max(0, layout.table_budget - (layout.node_col_width + 2))
    m_widths = _distribute_equal_widths(
        remaining,
        cols_per_chunk,
        layout.metric_value_col_width,
        max_width=24 if len(metric_chunks) == 1 else 28,
    )

    blocks: list[RenderableType] = []
    failed_cell = Text(app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
    dash_cell = Text("—", style="dim", no_wrap=True)
    for chunk_idx, chunk in enumerate(metric_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(metric_chunks) > 1 else 0
        widths = [layout.node_col_width, *m_widths[: len(chunk) + pad_cols]]
        right_flags = [False, *([True] * (len(widths) - 1))]

        header_cells: list[Text] = [
            Text(app.tr("Node"), style="bold dim", no_wrap=True),
            *(stacked_metric_labels[row.meta.key] for row, _ in chunk),
            *(Text("", no_wrap=True) for _ in range(pad_cols)),
        ]
        blocks.extend(_assemble_aligned_row(header_cells, widths, right_flags=right_flags))

        for eid in cond.node_ids:
            all_failed = (
                eid != BASELINE_ID
                and len(chunk) > 1
                and all(
                    (pre := row.cells.get(eid)) is not None and pre.is_failed_blank
                    for row, _ in chunk
                )
            )
            row_cells: list[Text] = [inline_node_labels[eid]]
            for col_idx, (_, formatted) in enumerate(chunk):
                row_cells.append(
                    (failed_cell if col_idx == 0 else dash_cell)
                    if all_failed
                    else formatted.get(eid, dash_cell)
                )
            row_cells.extend(Text("", no_wrap=True) for _ in range(pad_cols))
            blocks.extend(_assemble_aligned_row(row_cells, widths, right_flags=right_flags))
    return blocks


def _format_metric_label(meta: BenchmarkMetricMeta, *, stacked: bool = False) -> Text:
    cond, metric, unit, direction = meta.key
    click = {"@click": f"app.open_metric_chart_png({cond!r}, {metric!r}, {unit!r}, {direction!r})"}
    label = Text(no_wrap=True)
    label.append(meta.display_name, style=Style(color=COLOR_BLUE, meta=click))
    label.append("\n" if stacked else " ")
    if meta.short_unit:
        label.append(f"({meta.short_unit}) ", style=Style(dim=True, meta=click))
    label.append(meta.arrow, style=Style(color=COLOR_SKY, meta=click))
    return label


def _format_node_label(
    meta: BenchmarkNodeMeta,
    *,
    max_hint_cells: int = 64,
    inline: bool = False,
) -> Text:
    id_color: str | None = (
        None if meta.muted else (meta.color if meta.color != "default" else COLOR_BLUE)
    )
    click = {"@click": f"app.jump_to_node({meta.exploration_id!r}, 'experiment')"}
    label = Text(no_wrap=inline)
    label.append(
        f"#{meta.exploration_id}",
        style=Style(color=id_color, bold=not meta.muted, dim=meta.muted, meta=click),
    )
    if meta.raw_name and max_hint_cells >= 4:
        hint = meta.raw_name if inline else summarize_lead_text(meta.raw_name, max_hint_cells)[0]
        label.append(" " if inline else "\n")
        label.append(hint, style=Style(dim=True, meta=click))
    return label
