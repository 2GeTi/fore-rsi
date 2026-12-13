# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib (`FigureCanvasAgg`) milestone and search-trajectory technical figures.

Produces two publication-style PNG figures per comparable `(condition, metric, unit, direction)`
series on open editorial axes with smooth vertical gradient fills and optional external reference
lines:
  1. `<stem>-milestones.png` (`<stem>-time-milestones.png`) — Monotonic milestone curve with raw
     metric Y-values, top-right borderless legend, and two-tier score + mechanism shorthand callouts.
  2. `<stem>-search.png`     (`<stem>-step-search.png`)     — Candidate trial scatter with Pareto
     step-frontier, top-right borderless legend, and collision-free frontier callouts.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from . import BASELINE_ID, MeasuredBaseline, Observation
from .chart_layout import (
    CONTINUOUS_X_AXES,
    FONT_SEMIBOLD,
    INK_DARK,
    INK_MUTED,
    INK_SLATE,
    PAPER_BG,
    VALID_DOT,
    ChartScale,
    ChartSessionMeta,
    ChartXAxis,
    ResolvedXAxis,
    build_chart_scale,
    clip_by_visual_units,
    compute_inflection_weights,
    compute_search_frontier,
    format_compact_number,
    format_mathtext_scientific,
    format_milestone_step_tick,
    has_meaningful_time_axis,
    humanize_identifier,
    infer_fallback_meta,
    place_milestone_callouts,
    place_search_callouts,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
    select_spaced_indices,
    visual_text_units,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

__all__ = [
    "ChartSessionMeta",
    "ChartXAxis",
    "build_chart_scale",
    "has_meaningful_time_axis",
    "render_alternate_axis_charts",
    "render_progress_charts",
    "select_milestone_chain",
]

CURVE_BLUE = "#1668dc"
BASELINE_CORAL = "#e05263"
REFERENCE_INDIGO = "#6366f1"
GRID_LINE = "#eaecf0"


def render_progress_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    *,
    meta: ChartSessionMeta | None = None,
    x_axis: ChartXAxis = "auto",
) -> tuple[str, str]:
    """Render `<stem>-milestones.png` and `<stem>-search.png` into `directory`.

    Called by `reporting.task_report.render_comparisons` and `ProgressChartsView`. Supports
    `x_axis="auto"` (`step` milestones + `time` search when timestamps exist) and explicit
    `time`, `step`, `cost`, `calls`, `tokens`, and `compute` X-axes.

    Rendering pipeline:
        resolve `ChartSessionMeta` & `(milestones_axis, search_axis)`
            --> `render_chart_pair()` (LRU cache lookup -> font context -> `ChartScale`
                -> `render_milestones_chart()` + `render_search_chart()` -> cache store)
            --> return `(milestones_filename, search_filename)`
    """
    effective_meta = meta or infer_fallback_meta(title, observations)
    has_time = has_meaningful_time_axis(observations, baseline, effective_meta)
    if x_axis == "auto":
        milestones_axis: ResolvedXAxis = "step"
        search_axis: ResolvedXAxis = "time" if has_time else "step"
    else:
        milestones_axis = x_axis
        search_axis = x_axis

    return render_chart_pair(
        directory,
        milestones_name=f"{stem}-milestones.png",
        search_name=f"{stem}-search.png",
        milestones_axis=milestones_axis,
        search_axis=search_axis,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
    )


def render_alternate_axis_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    *,
    meta: ChartSessionMeta | None = None,
) -> tuple[str, str] | None:
    """Render `<stem>-time-milestones.png` and `<stem>-step-search.png` when session timing exists."""
    effective_meta = meta or infer_fallback_meta(title, observations)
    if not has_meaningful_time_axis(observations, baseline, effective_meta):
        return None

    return render_chart_pair(
        directory,
        milestones_name=f"{stem}-time-milestones.png",
        search_name=f"{stem}-step-search.png",
        milestones_axis="time",
        search_axis="step",
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
    )


def render_chart_pair(
    directory: Path,
    *,
    milestones_name: str,
    search_name: str,
    milestones_axis: ResolvedXAxis,
    search_axis: ResolvedXAxis,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> tuple[str, str]:
    """Render or serve from LRU cache one `(milestones, search)` PNG pair."""
    milestones_path = directory / milestones_name
    search_path = directory / search_name

    base_sig = build_chart_series_key(
        title, direction, observations, baseline_index, baseline, meta
    )
    time_cap = round(meta.active_seconds) if meta.active_seconds is not None else None
    milestones_key = (
        "milestones-v13",
        milestones_axis,
        base_sig,
        meta.total_explorations,
        meta.total_turns,
        time_cap,
    )
    search_key = (
        "search-v13",
        search_axis,
        base_sig,
        meta.total_explorations,
        meta.total_turns,
        time_cap,
    )
    cached_milestones = lookup_cached_chart_png(milestones_key)
    cached_search = lookup_cached_chart_png(search_key)
    if cached_milestones is not None and cached_search is not None:
        milestones_path.write_bytes(cached_milestones)
        search_path.write_bytes(cached_search)
        return milestones_name, search_name

    from matplotlib import rc_context

    families = resolve_chart_fonts()
    scale = build_chart_scale(direction, observations, baseline, meta)
    with rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": families,
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "regular",
        }
    ):
        if cached_milestones is not None:
            milestones_path.write_bytes(cached_milestones)
        else:
            render_milestones_chart(
                milestones_path,
                title,
                direction,
                observations,
                baseline_index,
                baseline,
                scale,
                meta,
                x_axis=milestones_axis,
            )
            store_cached_chart_png(milestones_key, milestones_path.read_bytes())

        if cached_search is not None:
            search_path.write_bytes(cached_search)
        else:
            render_search_chart(
                search_path,
                title,
                direction,
                observations,
                baseline,
                scale,
                meta,
                x_axis=search_axis,
            )
            store_cached_chart_png(search_key, search_path.read_bytes())
    return milestones_name, search_name


def format_plain_axis_number(val: float) -> str:
    """Format a clean plain numeric tick without redundant unit suffixes or `1e+13` dumps."""
    if abs(val) < 1e-9:
        return "0"
    if abs(val) >= 1_000_000 or (0.0 < abs(val) < 1e-3):
        return format_mathtext_scientific(val, max_decimals=1)
    if abs(val - round(val)) < 1e-5:
        return f"{round(val):,}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Chart 1: Milestone progression (`*-milestones.png`)
# ---------------------------------------------------------------------------


def render_milestones_chart(
    path: Path,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
) -> None:
    """Render an editorial milestone progression curve into `path`."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    figure = Figure(figsize=(8.6, 4.8), dpi=240, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0.105, 0.145, 0.855, 0.720))
    axis.set_facecolor(PAPER_BG)

    stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
    set_editorial_header(figure, meta, fallback_title)

    if not stops:
        draw_empty_notice(
            axis,
            "暂无有效测量" if meta.is_zh else "No validated measurements yet",
        )
        canvas.print_png(path)
        figure.clear()
        return

    ys = [stop.y for stop in stops]
    y_min_data, y_max_data = min(ys), max(ys)
    visible_refs = filter_horizon_references(
        meta,
        scale,
        min_y=y_min_data,
        max_y=y_max_data,
        direction=direction,
    )
    if visible_refs:
        ref_ys_data = [scale.to_y(rv) for _, rv in visible_refs]
        y_min_ext = min(y_min_data, *ref_ys_data)
        y_max_ext = max(y_max_data, *ref_ys_data)
    else:
        y_min_ext, y_max_ext = y_min_data, y_max_data
    span = max(y_max_ext - y_min_ext, max(abs(y_max_ext) * 0.14, 1.0))
    low_bound = y_min_ext - span * 0.12
    if y_min_data >= 0.0 and low_bound < 0.0:
        low_bound = -span * 0.035 if y_min_ext < span * 0.055 else 0.0
    high_bound = y_max_ext + span * 0.25
    axis.set_ylim(low_bound, high_bound)

    is_continuous = x_axis in CONTINUOUS_X_AXES
    xs, end_x, x_label, _ = resolve_milestone_coordinates(
        stops,
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    tail_end: tuple[float, float] | None = None
    if is_continuous:
        raw_range = max((xs[-1] - xs[0]) if len(xs) > 1 else 0.0, end_x - min(0.0, xs[0]))
        fallback_floor = 0.05 if x_axis == "cost" else 0.4
        base_span_x = raw_range if raw_range > 1e-9 else max(abs(end_x) * 0.25, fallback_floor)
        min_gap = base_span_x * (0.010 if len(xs) > 10 else 0.020)
        for idx in range(1, len(xs)):
            xs[idx] = max(xs[idx], xs[idx - 1] + min_gap)
        active_end_x = max(xs[-1], end_x)
        span_x = max(active_end_x - min(0.0, xs[0]), base_span_x)
        x_left = min(0.0, xs[0]) - span_x * 0.035
        x_right = active_end_x + span_x * 0.055
        if active_end_x > xs[-1] + span_x * 0.015:
            tail_end = (active_end_x, ys[-1])
    else:
        active_end_x = end_x
        x_left = -0.42
        x_right = max(0.60, (len(stops) - 1) + 0.48)

    axis.set_xlim(x_left, x_right)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_formatter(
        FuncFormatter(
            lambda val, _: ""
            if (y_min_data >= 0.0 and val < -1e-9)
            else format_plain_axis_number(val)
        )
    )
    axis.grid(
        which="major",
        axis="y",
        color=GRID_LINE,
        lw=0.85,
        linestyle="-",
        zorder=0.6,
    )
    axis.set_ylabel(
        scale.y_label,
        fontsize=10.2,
        fontweight=FONT_SEMIBOLD,
        color=INK_SLATE,
        labelpad=9,
    )

    if scale.baseline_y is not None:
        axis.axhline(
            scale.baseline_y,
            color=BASELINE_CORAL,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.80,
            zorder=1.6,
        )

    if len(xs) >= 2:
        fill_floor = scale.baseline_y if scale.baseline_y is not None else ys[0]
        fill_xs = [*xs, tail_end[0]] if tail_end is not None else list(xs)
        fill_ys = [*ys, tail_end[1]] if tail_end is not None else list(ys)
        draw_gradient_area(
            axis,
            fill_xs,
            fill_ys,
            fill_floor=fill_floor,
            direction=direction,
            step_post=False,
        )

    axis.plot(
        xs,
        ys,
        color=CURVE_BLUE,
        lw=2.35,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4.0,
    )
    if tail_end is not None:
        axis.plot(
            [xs[-1], tail_end[0]],
            [ys[-1], tail_end[1]],
            color=CURVE_BLUE,
            lw=1.5,
            linestyle=(0, (4, 3)),
            alpha=0.45,
            zorder=3.6,
        )

    canvas.draw()
    renderer = canvas.get_renderer()
    node_pixels = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
    ]
    weights = compute_inflection_weights(
        ys,
        synthesis_flags=[not s.is_baseline and len(s.parent_ids) >= 2 for s in stops],
    )
    annotated_indices = select_spaced_indices(
        node_pixels,
        weights,
        include_first=True,
        max_intermediate=5 if len(stops) <= 6 else 4,
        min_px_dist=76.0 if len(stops) <= 6 else 118.0,
        min_dx_px=48.0 if len(stops) <= 6 else 108.0,
    )

    minor_idx = [i for i in range(len(stops)) if i not in annotated_indices]
    major_idx = [i for i in range(len(stops)) if i in annotated_indices]
    if minor_idx:
        axis.scatter(
            [xs[i] for i in minor_idx],
            [ys[i] for i in minor_idx],
            s=26,
            marker="o",
            facecolor=CURVE_BLUE,
            edgecolor=PAPER_BG,
            linewidth=1.0,
            zorder=5.0,
        )
    if major_idx:
        axis.scatter(
            [xs[i] for i in major_idx],
            [ys[i] for i in major_idx],
            s=48,
            marker="o",
            facecolor=CURVE_BLUE,
            edgecolor=PAPER_BG,
            linewidth=1.5,
            zorder=5.2,
        )

    legend_handles: list[Line2D] = []
    legend_labels: list[str] = []
    if scale.baseline_y is not None:
        legend_handles.append(
            Line2D([0], [0], color=BASELINE_CORAL, lw=1.3, linestyle=(0, (5, 3)))
        )
        legend_labels.append("基线" if meta.is_zh else "Baseline")
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=CURVE_BLUE,
            lw=2.2,
            marker="o",
            markersize=5.0,
            markerfacecolor=CURVE_BLUE,
            markeredgecolor=PAPER_BG,
            markeredgewidth=1.0,
        )
    )
    legend_labels.append("当前最优" if meta.is_zh else "Best")
    attach_top_right_legend(axis, legend_handles, legend_labels)

    canvas.draw()
    renderer = canvas.get_renderer()
    ref_line_ys, ref_boxes = draw_external_reference_lines(
        axis,
        renderer,
        visible_refs,
        scale=scale,
        x_left=x_left,
        x_right=x_right,
        direction=direction,
    )
    place_milestone_callouts(
        axis,
        renderer,
        xs,
        ys,
        stops,
        scale,
        tail_end=tail_end,
        reserved_boxes=ref_boxes,
        extra_reference_ys=ref_line_ys,
        annotated_indices=annotated_indices,
    )

    if is_continuous:
        tick_steps = [1, 2, 3, 5, 10] if x_axis in ("time", "compute") else [1, 2, 2.5, 5, 10]
        axis.xaxis.set_major_locator(
            MaxNLocator(nbins=6, steps=tick_steps, integer=(x_axis == "calls"))
        )
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: "" if val < -1e-9 else format_plain_axis_number(val))
        )
    else:
        tick_idx = (
            list(range(len(stops)))
            if len(stops) <= 8
            else sorted(annotated_indices)
        )
        axis.set_xticks(
            [xs[i] for i in tick_idx],
            [format_milestone_step_tick(i) for i in tick_idx],
        )
    axis.set_xlabel(
        x_label,
        fontsize=10.2,
        fontweight=FONT_SEMIBOLD,
        color=INK_SLATE,
        labelpad=8,
    )
    style_clean_axes(axis)

    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Chart 2: Search trajectory & Pareto step-frontier (`*-search.png`)
# ---------------------------------------------------------------------------


def render_search_chart(
    path: Path,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
) -> None:
    """Render an editorial Pareto search trajectory figure into `path`."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    figure = Figure(figsize=(8.6, 4.8), dpi=240, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0.105, 0.145, 0.855, 0.720))
    axis.set_facecolor(PAPER_BG)
    set_editorial_header(figure, meta, fallback_title)

    valid_rows = [
        row
        for row in observations
        if row.measurement.status == "valid" and row.measurement.value is not None
    ]
    ref_numeric = [
        row
        for row in observations
        if row.measurement.status == "reference" and row.measurement.value is not None
    ]

    if not valid_rows and not ref_numeric and baseline is None:
        draw_empty_notice(
            axis,
            "暂无测量数据" if meta.is_zh else "No numeric measurements yet",
        )
        canvas.print_png(path)
        figure.clear()
        return

    numeric_ys = [
        scale.to_y(row.measurement.value)
        for row in (*valid_rows, *ref_numeric)
        if row.measurement.value is not None
    ]
    if scale.baseline_y is not None:
        numeric_ys.append(scale.baseline_y)

    raw_max_y = max(numeric_ys)
    raw_min_y = min(numeric_ys)
    # Prevent extreme worse-than-baseline outlier trials from squashing the active frontier band.
    if scale.baseline_y is not None and len(numeric_ys) >= 3:
        if direction == "lower" and scale.baseline_y > 0:
            core_span = max(scale.baseline_y - raw_min_y, scale.baseline_y * 0.12)
            max_y = min(raw_max_y, scale.baseline_y + core_span * 0.18)
            min_y = raw_min_y
        elif direction == "higher":
            core_span = max(raw_max_y - scale.baseline_y, abs(raw_max_y) * 0.12, 1.0)
            min_y = max(raw_min_y, scale.baseline_y - core_span * 0.18)
            max_y = raw_max_y
        else:
            min_y, max_y = raw_min_y, raw_max_y
    else:
        min_y, max_y = raw_min_y, raw_max_y

    visible_refs = filter_horizon_references(
        meta,
        scale,
        min_y=min_y,
        max_y=max_y,
        direction=direction,
    )
    if visible_refs:
        ref_ys_data = [scale.to_y(rv) for _, rv in visible_refs]
        min_y = min(min_y, *ref_ys_data)
        max_y = max(max_y, *ref_ys_data)
    span = max(max_y - min_y, max(abs(max_y) * 0.16, 1.0))
    y_bottom = min_y - span * 0.12
    if raw_min_y >= 0.0 and y_bottom < 0.0:
        y_bottom = -span * 0.035 if min_y < span * 0.055 else 0.0
    y_top = max_y + span * 0.24
    axis.set_ylim(y_bottom, y_top)

    is_continuous = x_axis in CONTINUOUS_X_AXES
    x_by_row, baseline_x, end_x, x_label, _ = resolve_search_coordinates(
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    plotted_rows = [*valid_rows, *ref_numeric]
    all_xs = [x_by_row[id(row)] for row in (observations or plotted_rows)]
    if baseline is not None:
        all_xs.append(baseline_x)
    min_x = min(0.0, min(all_xs, default=0.0))
    max_x = max(end_x, max(all_xs, default=0.0 if is_continuous else 1.0))
    raw_span = max_x - min_x
    fallback_floor = 0.05 if x_axis == "cost" else (0.25 if is_continuous else 1.0)
    x_span = raw_span if raw_span > 1e-9 else max(abs(max_x) * 0.25, fallback_floor)
    plateau_end = max(max_x, max(all_xs, default=0.0) + x_span * 0.02)
    x_right = plateau_end + (x_span * 0.045 if is_continuous else max(0.50, x_span * 0.05))
    x_left_pad = x_span * 0.035 if is_continuous else max(0.38, x_span * 0.03)
    axis.set_xlim(min_x - x_left_pad, x_right)

    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_formatter(
        FuncFormatter(
            lambda val, _: ""
            if (raw_min_y >= 0.0 and val < -1e-9)
            else format_plain_axis_number(val)
        )
    )

    if is_continuous:
        tick_steps = [1, 2, 3, 5, 10] if x_axis in ("time", "compute") else [1, 2, 2.5, 5, 10]
        axis.xaxis.set_major_locator(
            MaxNLocator(nbins=6, steps=tick_steps, integer=(x_axis == "calls"))
        )
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: "" if val < -1e-9 else format_plain_axis_number(val))
        )
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axis.grid(
        which="major",
        axis="y",
        color=GRID_LINE,
        lw=0.85,
        linestyle="-",
        zorder=0.5,
    )

    frontier_steps, step_xs, step_ys = compute_search_frontier(
        valid_rows,
        baseline,
        scale,
        direction,
        x_by_row=x_by_row,
        baseline_x=baseline_x,
        end_x=plateau_end,
    )

    if baseline is not None and scale.baseline_y is not None:
        axis.axhline(
            scale.baseline_y,
            color=BASELINE_CORAL,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.80,
            label="基线" if meta.is_zh else "Baseline",
            zorder=2.0,
        )

    if len(step_xs) >= 2:
        if scale.baseline_y is not None:
            draw_gradient_area(
                axis,
                step_xs,
                step_ys,
                fill_floor=scale.baseline_y,
                direction=direction,
                step_post=True,
            )
        axis.step(
            step_xs,
            step_ys,
            where="post",
            color=CURVE_BLUE,
            lw=2.35,
            label="当前最优" if meta.is_zh else "Best",
            zorder=4.5,
        )

    jump_ids = {step.exploration_id for step in frontier_steps if not step.is_baseline}
    non_frontier_trials = [
        *(
            row
            for row in valid_rows
            if row.exploration_id != BASELINE_ID and row.exploration_id not in jump_ids
        ),
        *ref_numeric,
    ]
    if non_frontier_trials:
        axis.scatter(
            [x_by_row[id(row)] for row in non_frontier_trials],
            [
                scale.to_y(row.measurement.value)
                for row in non_frontier_trials
                if row.measurement.value is not None
            ],
            s=22,
            facecolor=VALID_DOT,
            alpha=0.45,
            edgecolors="none",
            label="实验点" if meta.is_zh else "Trials",
            zorder=3.1,
        )

    handles, labels = axis.get_legend_handles_labels()
    attach_top_right_legend(axis, handles, labels)

    canvas.draw()
    renderer = canvas.get_renderer()
    ref_line_ys, ref_boxes = draw_external_reference_lines(
        axis,
        renderer,
        visible_refs,
        scale=scale,
        x_left=min_x - x_left_pad,
        x_right=x_right,
        direction=direction,
    )

    if frontier_steps:
        base_steps = [s for s in frontier_steps if s.is_baseline]
        if base_steps:
            axis.scatter(
                [base_steps[0].x],
                [base_steps[0].y],
                s=38,
                facecolor=PAPER_BG,
                edgecolor=CURVE_BLUE,
                linewidth=1.5,
                zorder=5.4,
            )
        all_jumps = [s for s in frontier_steps if not s.is_baseline]
        if all_jumps:
            jump_pixels = [
                (float(px), float(py))
                for px, py in (axis.transData.transform((s.x, s.y)) for s in all_jumps)
            ]
            all_jump_ys = [
                *([scale.baseline_y] if scale.baseline_y is not None else []),
                *(s.y for s in all_jumps),
            ]
            jump_weights = (
                compute_inflection_weights(all_jump_ys)[1:]
                if len(all_jump_ys) > len(all_jumps)
                else compute_inflection_weights([s.y for s in all_jumps])
            )
            chosen_jump_idx = select_spaced_indices(
                jump_pixels,
                jump_weights,
                include_first=False,
                max_intermediate=4 if len(all_jumps) <= 5 else 3,
                min_px_dist=84.0 if len(all_jumps) <= 5 else 124.0,
                min_dx_px=56.0 if len(all_jumps) <= 5 else 112.0,
            )
            minor_jumps = [
                s for i, s in enumerate(all_jumps) if i not in chosen_jump_idx
            ]
            major_jumps = [
                s for i, s in enumerate(all_jumps) if i in chosen_jump_idx
            ]
            if minor_jumps:
                axis.scatter(
                    [s.x for s in minor_jumps],
                    [s.y for s in minor_jumps],
                    s=24,
                    facecolor=CURVE_BLUE,
                    edgecolor=PAPER_BG,
                    linewidth=1.0,
                    zorder=5.5,
                )
            if major_jumps:
                axis.scatter(
                    [s.x for s in major_jumps],
                    [s.y for s in major_jumps],
                    s=48,
                    facecolor=CURVE_BLUE,
                    edgecolor=PAPER_BG,
                    linewidth=1.5,
                    zorder=5.6,
                )
            extra_pts: list[tuple[float, float]] = []
            for row in non_frontier_trials:
                if row.measurement.value is not None:
                    px, py = axis.transData.transform(
                        (x_by_row[id(row)], scale.to_y(row.measurement.value))
                    )
                    extra_pts.append((float(px), float(py)))
            place_search_callouts(
                axis,
                renderer,
                all_jumps,
                step_xs,
                step_ys,
                scale,
                baseline_y=scale.baseline_y,
                safe_bottom_px=None,
                reserved_boxes=ref_boxes,
                extra_reference_ys=ref_line_ys,
                extra_point_pixels=extra_pts,
            )

    axis.set_ylabel(
        scale.y_label,
        fontsize=10.2,
        fontweight=FONT_SEMIBOLD,
        color=INK_SLATE,
        labelpad=9,
    )
    axis.set_xlabel(
        x_label,
        fontsize=10.2,
        fontweight=FONT_SEMIBOLD,
        color=INK_SLATE,
        labelpad=8,
    )
    style_clean_axes(axis)

    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Editorial header, smooth vertical gradient fill, frame styling, and LRU cache
# ---------------------------------------------------------------------------


def filter_horizon_references(
    meta: ChartSessionMeta,
    scale: ChartScale,
    *,
    min_y: float,
    max_y: float,
    direction: str,
) -> list[tuple[str, float]]:
    """Return external reference lines within visual reach of `[min_y, max_y]` without squashing early runs."""
    if not meta.reference_lines:
        return []
    span = max(max_y - min_y, max(abs(max_y) * 0.15, 1.0))
    kept: list[tuple[str, float]] = []
    for label, raw_val in meta.reference_lines:
        ref_y = scale.to_y(raw_val)
        if direction == "higher":
            upper_horizon = max(max_y * 2.45, max_y + span * 0.90)
            lower_horizon = min_y - span * 0.50
        else:
            upper_horizon = max_y + span * 0.50
            lower_horizon = (
                min(min_y / 2.45, min_y - span * 0.90)
                if min_y > 0
                else (min_y - span * 0.90)
            )
        if lower_horizon <= ref_y <= upper_horizon:
            kept.append((label, raw_val))
    return kept


def draw_external_reference_lines(
    axis: Axes,
    renderer: RendererBase,
    visible_refs: Sequence[tuple[str, float]],
    *,
    scale: ChartScale,
    x_left: float,
    x_right: float,
    direction: str,
) -> tuple[list[float], list[Bbox]]:
    """Draw up to 3 pixel-spaced external reference dashed lines with right-aligned inline labels."""
    if not visible_refs:
        return [], []

    import matplotlib.patheffects as pe

    halo = [pe.withStroke(linewidth=2.8, foreground=PAPER_BG, alpha=0.94)]
    ranked = sorted(
        visible_refs,
        key=lambda item: scale.to_y(item[1]),
        reverse=(direction == "higher"),
    )
    base_py = (
        float(axis.transData.transform((x_left, scale.baseline_y))[1])
        if scale.baseline_y is not None
        else None
    )
    chosen_ys_px: list[float] = []
    label_boxes: list[Bbox] = []
    label_x = x_right - (x_right - x_left) * 0.010

    for label, raw_val in ranked:
        if len(chosen_ys_px) >= 3:
            break
        ref_y = scale.to_y(raw_val)
        py = float(axis.transData.transform((x_left, ref_y))[1])
        if base_py is not None and abs(py - base_py) < 14.0:
            continue
        if any(abs(py - prev_py) < 28.0 for prev_py in chosen_ys_px):
            continue

        axis.axhline(
            ref_y,
            color=REFERENCE_INDIGO,
            lw=1.1,
            linestyle=(0, (4, 2.5)),
            alpha=0.72,
            zorder=1.95,
        )
        short_lbl = clip_by_visual_units(label, 12.0) if visual_text_units(label) > 12.0 else label
        txt = axis.annotate(
            f"{short_lbl}  {scale.badge_text(raw_val)}",
            xy=(label_x, ref_y),
            xytext=(0.0, 2.5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.1,
            fontweight=500,
            color="#4f46e5",
            path_effects=halo,
            zorder=5.8,
        )
        chosen_ys_px.append(py)
        label_boxes.append(txt.get_window_extent(renderer).expanded(1.06, 1.14))

    return chosen_ys_px, label_boxes


def set_editorial_header(
    figure: Figure,
    meta: ChartSessionMeta,
    fallback_title: str,
) -> None:
    """Render a clean, understated single-line title aligned with the left plot boundary."""
    if meta.metric:
        metric_txt = humanize_identifier(meta.metric)
        cond_txt = (
            humanize_identifier(meta.condition)
            if meta.condition and meta.condition.lower() != "default"
            else ""
        )
        main_title = f"{metric_txt} ({cond_txt})" if cond_txt else metric_txt
    else:
        main_title = fallback_title
    if visual_text_units(main_title) > 36.0:
        main_title = clip_by_visual_units(main_title, 36.0)

    figure.text(
        0.105,
        0.900,
        main_title,
        fontsize=12.8,
        fontweight=FONT_SEMIBOLD,
        color=INK_DARK,
        ha="left",
        va="baseline",
    )


def attach_top_right_legend(
    axis: Axes,
    handles: Sequence[Artist],
    labels: Sequence[str],
) -> None:
    """Attach a borderless horizontal legend right-aligned on the title band."""
    if not labels:
        return
    legend = axis.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.032),
        ncol=len(labels),
        frameon=False,
        fontsize=9.0,
        labelcolor="#475569",
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.25,
        borderaxespad=0.0,
    )
    legend.set_zorder(6.0)


def draw_gradient_area(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    fill_floor: float,
    direction: str,
    step_post: bool,
) -> None:
    """Fill between `fill_floor` and `(xs, ys)` with a smooth vertical linear RGBA gradient."""
    import numpy as np
    from matplotlib.patches import Polygon

    if len(xs) < 2:
        return
    verts: list[tuple[float, float]] = [(float(xs[0]), float(fill_floor))]
    if step_post:
        for idx in range(len(xs) - 1):
            verts.append((float(xs[idx]), float(ys[idx])))
            verts.append((float(xs[idx + 1]), float(ys[idx])))
        verts.append((float(xs[-1]), float(ys[-1])))
    else:
        for x, y in zip(xs, ys, strict=True):
            verts.append((float(x), float(y)))
    verts.append((float(xs[-1]), float(fill_floor)))

    all_y = [fill_floor, *ys]
    y0, y1 = float(min(all_y)), float(max(all_y))
    if y1 - y0 <= 1e-12:
        return
    x0, x1 = float(min(xs)), float(max(xs))
    if x1 - x0 <= 1e-12:
        return

    steps = 128
    t = np.linspace(0.0, 1.0, steps)
    alphas = (0.015 + 0.195 * (t**1.15)) if direction == "higher" else (0.21 - 0.195 * (t**0.88))
    rgba = np.zeros((steps, 1, 4), dtype=float)
    rgba[:, 0, 0] = 22.0 / 255.0
    rgba[:, 0, 1] = 104.0 / 255.0
    rgba[:, 0, 2] = 220.0 / 255.0
    rgba[:, 0, 3] = np.clip(alphas, 0.0, 0.24)

    xlim_saved = axis.get_xlim()
    ylim_saved = axis.get_ylim()
    img = axis.imshow(
        rgba,
        extent=(x0, x1, y0, y1),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=1.8,
    )
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none")
    axis.add_patch(clip_poly)
    img.set_clip_path(clip_poly)
    axis.set_xlim(xlim_saved)
    axis.set_ylim(ylim_saved)


def style_clean_axes(axis: Axes) -> None:
    """Apply modern open editorial frame (bottom spine + horizontal grid, zero Y-tick stubs)."""
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color("#64748b")
    axis.spines["bottom"].set_linewidth(1.05)
    axis.tick_params(
        axis="y",
        which="major",
        length=0,
        labelsize=9.3,
        labelcolor="#475569",
        pad=7,
    )
    axis.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.2,
        width=0.95,
        color="#64748b",
        labelsize=9.3,
        labelcolor="#334155",
        pad=5,
    )


def draw_empty_notice(axis: Axes, message: str) -> None:
    """Render a centered empty-state message when a series has no numeric data yet."""
    axis.set_xticks([])
    axis.set_yticks([])
    style_clean_axes(axis)
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        color=INK_MUTED,
    )


def resolve_chart_fonts() -> list[str]:
    """Return installed CJK-capable and clean geometric sans-serif font families."""
    from matplotlib.font_manager import fontManager

    available = {font.name for font in fontManager.ttflist}
    preferred = (
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "Heiti SC",
        "STHeiti",
        "Arial Unicode MS",
        "Helvetica Neue",
        "Helvetica",
    )
    return [*(name for name in preferred if name in available), "DejaVu Sans"]


MAX_CACHED_CHART_PNGS = 96
CHART_CACHE_LOCK = threading.Lock()
CHART_PNG_CACHE: OrderedDict[tuple[object, ...], bytes] = OrderedDict()


def build_chart_series_key(
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> tuple[object, ...]:
    """Build an immutable tuple key capturing every series input affecting rendered PNG pixels."""
    obs_tuple = tuple(
        (
            obs.exploration_id,
            obs.index,
            obs.measurement.condition,
            obs.measurement.metric,
            obs.measurement.value,
            obs.measurement.unit,
            obs.measurement.direction,
            obs.measurement.status,
            obs.adopted,
            tuple(obs.parent_ids),
            obs.ancestor_ids,
            obs.item_name,
            round(obs.measured_at_seconds, 2) if obs.measured_at_seconds is not None else None,
            obs.evaluation_step,
            obs.node_duration_seconds,
            obs.reused_from,
            obs.stage,
        )
        for obs in observations
    )
    baseline_tuple = (
        (
            baseline.value,
            baseline.source.exploration_id,
            baseline.source.measurement.status,
            round(baseline.source.measured_at_seconds, 2)
            if baseline.source.measured_at_seconds is not None
            else None,
            baseline.source.node_duration_seconds,
        )
        if baseline is not None
        else None
    )
    return (
        title,
        direction,
        baseline_index,
        baseline_tuple,
        meta.condition,
        meta.metric,
        meta.unit,
        meta.is_zh,
        meta.is_evolving,
        meta.baseline_name,
        meta.reference_lines,
        format_compact_number(meta.total_cost_usd),
        obs_tuple,
    )


def lookup_cached_chart_png(key: tuple[object, ...]) -> bytes | None:
    """Return cached PNG bytes for `key` if already rendered in this process."""
    with CHART_CACHE_LOCK:
        cached = CHART_PNG_CACHE.get(key)
        if cached is not None:
            CHART_PNG_CACHE.move_to_end(key)
        return cached


def store_cached_chart_png(key: tuple[object, ...], png_bytes: bytes) -> None:
    """Store rendered PNG bytes for `key` in the bounded in-memory LRU cache."""
    with CHART_CACHE_LOCK:
        CHART_PNG_CACHE[key] = png_bytes
        CHART_PNG_CACHE.move_to_end(key)
        while len(CHART_PNG_CACHE) > MAX_CACHED_CHART_PNGS:
            CHART_PNG_CACHE.popitem(last=False)
