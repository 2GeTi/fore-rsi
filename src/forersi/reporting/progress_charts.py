# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib (`FigureCanvasAgg`) milestone-roadmap and search-trajectory charts.

Produces two complementary publication-grade PNG visuals per comparable
`(condition, metric, unit, direction)` series:
  1. `<stem>-milestones.png` (`<stem>-time-milestones.png`) — End-to-end milestone progression
     roadmap with span-checked phase bands, translucent gain wash, layered milestone beacons,
     curve-normal two-tier callouts, and honest delivery/evolution tail.
  2. `<stem>-search.png`     (`<stem>-step-search.png`)     — Full autonomous search trajectory
     with valid/screening evaluations, compact bottom failure rail, step-function frontier with
     gain wash, non-crossing leader callouts, hero KPI pill, and editorial session footer.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.exploration_pool import (
    format_compact_duration,
    format_seconds,
)

from . import BASELINE_ID, MeasuredBaseline, Observation
from .chart_layout import (
    BAND_DIVIDER,
    CONTINUOUS_X_AXES,
    FAILED_RED,
    FONT_SEMIBOLD,
    FRONTIER_INDIGO,
    GRID_LIGHT,
    INK_DARK,
    INK_MUTED,
    INK_SLATE,
    PAPER_BG,
    ROADMAP_BLUE,
    ROADMAP_TEAL,
    SCREENING_AMBER,
    SEARCH_GRID,
    SEARCH_PANEL_BG,
    VALID_DOT,
    ChartScale,
    ChartSessionMeta,
    ChartXAxis,
    ResolvedXAxis,
    build_chart_scale,
    build_phase_bands,
    choose_multiplier_tick_step,
    clip_by_visual_units,
    compute_search_frontier,
    format_axis_multiplier,
    format_chart_headline,
    format_chart_subtitle,
    format_compact_number,
    format_compact_token_total,
    format_compact_usd,
    format_continuous_axis_tick,
    format_hero_gain_pill,
    format_milestone_step_tick,
    has_meaningful_time_axis,
    infer_fallback_meta,
    place_milestone_callouts,
    place_search_callouts,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
    select_ring_steps,
    visual_text_units,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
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

PLOT_LEFT = 0.068
PLOT_WIDTH = 0.905
PLOT_RIGHT = PLOT_LEFT + PLOT_WIDTH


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

    Called by `reporting.task_report.render_comparisons`. Supports `x_axis="auto"` (step-spaced
    milestone roadmap with `@ runtime` tick sub-labels + active-time search trajectory when session
    timestamps exist, falling back to completed evaluation steps otherwise), as well as explicit
    `x_axis="time"` and `x_axis="step"` for both templates.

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
    """Render `<stem>-time-milestones.png` and `<stem>-step-search.png` when session timing exists.

    Complements `render_progress_charts(..., x_axis="auto")` (`step` milestones + `time` search)
    so `report.md` exposes both `time` and `step` X-axis views for both templates without rendering
    duplicate charts when timestamps are absent.
    """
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
        "milestones",
        milestones_axis,
        base_sig,
        meta.total_explorations,
        meta.total_turns,
        time_cap,
    )
    search_key = (
        "search",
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


# ---------------------------------------------------------------------------
# Chart 1: End-to-end milestone progression roadmap (`*-milestones.png`)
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
    """Render the phase-banded milestone progression roadmap into `path` (`step` or `time` X-axis).

    Layout stages:
        `select_milestone_chain()` (in true completion order) --> allocate `(13.8, 6.2)` `Figure`
            --> `draw_chart_header()` with top-right hero KPI badge
            --> resolve step or active-time X coordinates & span-checked phase bands
            --> plot `#0` baseline reference, translucent gain wash, curve, layered beacons & tail
            --> solve collision-free, curve-normal `AnnotationBbox` callout cards
            --> format step (`#ID + @time`) or runtime X ticks & `draw_editorial_footer()`
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    figure = Figure(figsize=(13.8, 6.2), dpi=200, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((PLOT_LEFT, 0.176, PLOT_WIDTH, 0.668))
    axis.set_facecolor(PAPER_BG)

    draw_chart_header(
        figure,
        fallback_title=fallback_title,
        kind="milestones",
        observations=observations,
        baseline=baseline,
        meta=meta,
        direction=direction,
        accent_color=ROADMAP_BLUE,
        pill_bg="#eff6ff",
        pill_border="#bfdbfe",
        top_y=0.946,
    )

    stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
    if not stops:
        draw_empty_notice(
            axis,
            "尚无已采纳的有效里程碑测量"
            if meta.is_zh
            else "No validated milestone measurements yet",
        )
        draw_editorial_footer(figure, observations, meta, accent_color=ROADMAP_BLUE)
        canvas.print_png(path)
        figure.clear()
        return

    ys = [stop.y for stop in stops]
    y_min_data, y_max_data = min(ys), max(ys)
    span = max(
        y_max_data - y_min_data,
        0.28 if scale.use_multiplier else max(abs(y_max_data) * 0.15, 1.0),
    )

    # Completed/paused sessions render an honest horizontal delivered plateau (`proj_y = ys[-1]`);
    # actively evolving sessions project a gentle dashed continuation ray.
    upward = scale.use_multiplier or direction == "higher"
    if meta.is_evolving:
        proj_y = ys[-1] + (span * 0.12 if upward else -span * 0.12)
    else:
        proj_y = ys[-1]

    low_bound = min(y_min_data, proj_y) - span * 0.34
    if scale.use_multiplier:
        low_bound = max(0.0, y_min_data - span * 0.34)
    high_bound = max(y_max_data, proj_y) + span * 0.42
    axis.set_ylim(low_bound, high_bound)

    is_continuous = x_axis in CONTINUOUS_X_AXES
    xs, end_x, x_label, unit_suffix = resolve_milestone_coordinates(
        stops,
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    if is_continuous:
        raw_range = max((xs[-1] - xs[0]) if len(xs) > 1 else 0.0, end_x - xs[0])
        fallback_floor = 0.05 if x_axis == "cost" else 0.4
        base_span_x = raw_range if raw_range > 1e-9 else max(abs(end_x) * 0.25, fallback_floor)
        min_gap = base_span_x * 0.022
        for idx in range(1, len(xs)):
            xs[idx] = max(xs[idx], xs[idx - 1] + min_gap)
        span_x = max(xs[-1] - xs[0], base_span_x)
        x_left = min(0.0, xs[0]) - span_x * 0.065
        active_end_x = max(xs[-1], end_x)
        tail_span = span_x * 0.23
        x_right = active_end_x + tail_span
        tail_boundary = active_end_x + tail_span * 0.16
    else:
        active_end_x = end_x
        x_left = -0.58
        tail_span = max(1.32, len(stops) * 0.22)
        x_right = (len(stops) - 1) + tail_span
        tail_boundary = (len(stops) - 1) + 0.46

    axis.set_xlim(x_left, x_right)

    # Stage 1: Span-checked vertical phase bands + rightmost delivery/evolution zone.
    bands = build_phase_bands(
        stops,
        xs,
        meta,
        x_left=x_left,
        tail_boundary=tail_boundary,
        x_right=x_right,
    )
    band_title_artists = []
    for idx, (b_start, b_end, b_title, b_color) in enumerate(bands):
        axis.axvspan(b_start, b_end, facecolor=b_color, alpha=1.0, zorder=0)
        if idx > 0:
            axis.axvline(b_start, color=BAND_DIVIDER, lw=0.85, zorder=1)
        band_title_artists.append(
            axis.text(
                (b_start + b_end) * 0.5,
                0.942,
                b_title,
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=10.4,
                fontweight=FONT_SEMIBOLD,
                color=INK_SLATE,
                zorder=3,
            )
        )

    # Stage 2: Gridlines, `#0` baseline reference, translucent gain wash, and milestone curve.
    if scale.use_multiplier:
        axis.yaxis.set_major_locator(
            MultipleLocator(choose_multiplier_tick_step(high_bound - low_bound, target_ticks=6))
        )
        axis.yaxis.set_major_formatter(FuncFormatter(lambda val, _: format_axis_multiplier(val)))
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.grid(axis="y", color=GRID_LIGHT, lw=0.75, zorder=1)
    axis.set_ylabel(scale.y_label, fontsize=10.5, color=INK_SLATE, labelpad=8)

    if scale.baseline_y is not None:
        axis.axhline(
            scale.baseline_y,
            color="#94a3b8",
            lw=1.0,
            linestyle=(0, (4, 3)),
            alpha=0.65,
            zorder=1.8,
        )

    if len(xs) >= 2:
        fill_floor = scale.baseline_y if scale.baseline_y is not None else ys[0]
        axis.fill_between(
            xs,
            fill_floor,
            ys,
            color=ROADMAP_BLUE,
            alpha=0.075,
            zorder=2.2,
        )

    axis.plot(
        xs,
        ys,
        color=ROADMAP_BLUE,
        lw=2.85,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4.0,
    )

    # Layered node markers: standard stops, teal-accented merge stops, and peak hero beacon.
    merge_indices = [idx for idx, s in enumerate(stops) if len(s.parent_ids) >= 2]
    regular_indices = [idx for idx in range(len(stops)) if idx not in merge_indices]
    if regular_indices:
        axis.scatter(
            [xs[i] for i in regular_indices],
            [ys[i] for i in regular_indices],
            s=66,
            facecolor=ROADMAP_BLUE,
            edgecolor=PAPER_BG,
            linewidth=1.8,
            zorder=5.0,
        )
    if merge_indices:
        axis.scatter(
            [xs[i] for i in merge_indices],
            [ys[i] for i in merge_indices],
            s=112,
            facecolor=PAPER_BG,
            edgecolor=ROADMAP_TEAL,
            linewidth=1.8,
            zorder=5.1,
        )
        axis.scatter(
            [xs[i] for i in merge_indices],
            [ys[i] for i in merge_indices],
            s=42,
            facecolor=ROADMAP_TEAL,
            edgecolor="none",
            zorder=5.2,
        )
    if len(stops) > 1:
        axis.scatter(
            [xs[-1]],
            [ys[-1]],
            s=195,
            facecolor=ROADMAP_BLUE,
            alpha=0.15,
            edgecolor="none",
            zorder=4.8,
        )
        axis.scatter(
            [xs[-1]],
            [ys[-1]],
            s=88,
            facecolor=ROADMAP_BLUE,
            edgecolor=PAPER_BG,
            linewidth=2.2,
            zorder=5.4,
        )

    # Stage 3: Rightmost delivery plateau (settled) or active evolution ray.
    tail_x = x_right - tail_span * 0.10
    axis.plot(
        [xs[-1], tail_x],
        [ys[-1], proj_y],
        color=ROADMAP_TEAL if not meta.is_evolving else ROADMAP_BLUE,
        lw=2.1,
        linestyle=(0, (5, 4)),
        alpha=0.82,
        zorder=3.6,
    )
    if not meta.is_evolving:
        axis.scatter(
            [tail_x],
            [proj_y],
            s=52,
            facecolor=PAPER_BG,
            edgecolor=ROADMAP_TEAL,
            linewidth=2.0,
            zorder=5.0,
        )
    tail_note = (
        ("持续演进中" if meta.is_zh else "In progress")
        if meta.is_evolving
        else (
            f"最终交付 · {scale.badge_text(stops[-1].raw_value)}"
            if meta.is_zh
            else f"Delivered · {scale.badge_text(stops[-1].raw_value)}"
        )
    )
    note_y = proj_y - span * 0.075 if upward else proj_y + span * 0.09
    tail_text_artist = axis.text(
        (tail_boundary + x_right) * 0.5,
        note_y,
        tail_note,
        ha="center",
        va="top" if upward else "bottom",
        fontsize=9.4,
        fontweight=FONT_SEMIBOLD,
        color=ROADMAP_TEAL,
        bbox={
            "boxstyle": "round,pad=0.20,rounding_size=0.32",
            "facecolor": PAPER_BG,
            "edgecolor": "#bbf7d0",
            "linewidth": 0.75,
            "alpha": 0.90,
        },
        zorder=5.3,
    )

    # Stage 4: Place curvature-normal, collision-checked two-tier callout cards.
    canvas.draw()
    renderer = canvas.get_renderer()
    reserved = [
        tail_text_artist.get_window_extent(renderer).expanded(1.06, 1.12),
        *(art.get_window_extent(renderer).expanded(1.04, 1.15) for art in band_title_artists),
    ]
    place_milestone_callouts(
        axis,
        renderer,
        xs,
        ys,
        stops,
        scale,
        tail_end=(tail_x, proj_y),
        reserved_boxes=reserved,
        is_zh=meta.is_zh,
        include_node_id=is_continuous,
    )

    if is_continuous:
        max_tick_x = tail_boundary + span_x * 0.025
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=(x_axis == "calls")))
        axis.xaxis.set_major_formatter(
            FuncFormatter(
                lambda val, _: (
                    ""
                    if val > max_tick_x
                    else format_continuous_axis_tick(
                        x_axis,
                        val,
                        unit_suffix,
                        max_value=active_end_x,
                    )
                )
            )
        )
    else:
        show_tick_times = any(
            (stop.measured_at_seconds is not None and stop.measured_at_seconds > 0)
            or bool(stop.reused_from and not stop.is_baseline)
            for stop in stops
        )
        axis.set_xticks(
            xs,
            [
                format_milestone_step_tick(stop, show_time=show_tick_times, is_zh=meta.is_zh)
                for stop in stops
            ],
        )
    axis.set_xlabel(x_label, fontsize=10.2, color=INK_SLATE, labelpad=6)
    style_clean_axes(axis)
    draw_editorial_footer(figure, observations, meta, accent_color=ROADMAP_BLUE)

    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Chart 2: Full autonomous search trajectory & step-frontier (`*-search.png`)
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
    """Render the full evaluation scatter, step-frontier envelope, and leader callouts into `path`.

    Layout stages:
        `draw_chart_header()` with top-right hero KPI badge
            --> partition observations (`valid`, numeric `reference`, compact bottom failure rail)
            --> resolve active-time or completion-step X coordinates (`resolve_search_coordinates`)
            --> draw 2D grid, compact bottom event strip (if any), and `#0` dashed baseline
            --> plot step-frontier envelope + gain wash, jewel scatter cloud, and peak pill
            --> solve non-crossing, border-safe leader callouts (`place_search_callouts`)
            --> draw inline legend & `draw_editorial_footer()` --> write PNG
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    figure = Figure(figsize=(13.8, 6.9), dpi=200, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((PLOT_LEFT, 0.190, PLOT_WIDTH, 0.656))
    axis.set_facecolor(SEARCH_PANEL_BG)

    draw_chart_header(
        figure,
        fallback_title=fallback_title,
        kind="search",
        observations=observations,
        baseline=baseline,
        meta=meta,
        direction=direction,
        accent_color=FRONTIER_INDIGO,
        pill_bg="#eef2ff",
        pill_border="#c7d2fe",
        top_y=0.948,
    )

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
    failed_rows = [row for row in observations if row.measurement.status == "failed"]
    ref_valueless = [
        row
        for row in observations
        if row.measurement.status == "reference" and row.measurement.value is None
    ]

    if not valid_rows and not ref_numeric and baseline is None:
        draw_empty_notice(
            axis,
            "尚无数值测量结果" if meta.is_zh else "No numeric measurements recorded yet",
        )
        draw_editorial_footer(figure, observations, meta, accent_color=FRONTIER_INDIGO)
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

    max_y = max(numeric_ys)
    min_y = min(numeric_ys)
    span = max(
        max_y - min_y,
        0.35 if scale.use_multiplier else max(abs(max_y) * 0.18, 1.0),
    )
    has_floor_events = bool(failed_rows or ref_valueless)
    rail_sep_y: float | None = None
    if has_floor_events:
        # Dedicated compact bottom strip preserves vertical resolution and avoids fake `0×` space.
        rail_sep_y = min_y - span * 0.115
        floor_y = min_y - span * 0.195
        y_bottom = min_y - span * 0.270
    elif scale.use_multiplier:
        floor_y = max(0.0, min_y - span * 0.16)
        y_bottom = floor_y
    else:
        floor_y = min_y - span * 0.16
        y_bottom = floor_y
    y_top = max_y + span * 0.35
    axis.set_ylim(y_bottom, y_top)

    is_continuous = x_axis in CONTINUOUS_X_AXES
    x_by_row, baseline_x, end_x, x_label, unit_suffix = resolve_search_coordinates(
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    all_xs = [x_by_row[id(row)] for row in observations]
    if baseline is not None:
        all_xs.append(baseline_x)
    min_x = min(0.0, min(all_xs, default=0.0))
    max_x = max(end_x, max(all_xs, default=0.0 if is_continuous else 1.0))
    raw_span = max_x - min_x
    fallback_floor = 0.05 if x_axis == "cost" else (0.25 if is_continuous else 1.0)
    x_span = raw_span if raw_span > 1e-9 else max(abs(max_x) * 0.25, fallback_floor)
    plateau_end = max(max_x, max(all_xs, default=0.0) + x_span * 0.045)
    x_right = plateau_end + (x_span * 0.075 if is_continuous else max(0.65, x_span * 0.075))
    x_left_pad = x_span * 0.035 if is_continuous else max(0.45, x_span * 0.03)
    axis.set_xlim(min_x - x_left_pad, x_right)

    min_tick_y = (rail_sep_y + span * 0.035) if rail_sep_y is not None else (y_bottom - 1e-6)
    if scale.use_multiplier:
        axis.yaxis.set_major_locator(
            MultipleLocator(choose_multiplier_tick_step(y_top - min_y, target_ticks=6))
        )
        axis.yaxis.set_major_formatter(
            FuncFormatter(
                lambda val, _: "" if val < min_tick_y else format_axis_multiplier(val)
            )
        )
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        if rail_sep_y is not None:
            axis.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda val, _: "" if val < min_tick_y else format_compact_number(val)
                )
            )

    if is_continuous:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=(x_axis == "calls")))
        axis.xaxis.set_major_formatter(
            FuncFormatter(
                lambda val, _: format_continuous_axis_tick(
                    x_axis,
                    val,
                    unit_suffix,
                    max_value=max_x,
                )
            )
        )
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axis.grid(which="major", axis="both", color=SEARCH_GRID, lw=0.8, zorder=0.5)

    reserved_artists = []
    if rail_sep_y is not None:
        axis.axhspan(y_bottom, rail_sep_y, facecolor="#f1f5f9", alpha=0.92, zorder=0.9)
        axis.axhline(
            rail_sep_y,
            color="#cbd5e1",
            lw=0.85,
            linestyle=(0, (3, 2)),
            zorder=1.3,
        )
        axis.text(
            x_right - x_span * 0.012,
            floor_y,
            "异常 / 未出数" if meta.is_zh else "Failed / no value",
            ha="right",
            va="center",
            fontsize=8.0,
            color=INK_MUTED,
            zorder=4.0,
        )

    # Stage 1: Monotonic step-function frontier envelope + subtle gain area wash.
    frontier_steps, step_xs, step_ys = compute_search_frontier(
        valid_rows,
        baseline,
        scale,
        direction,
        x_by_row=x_by_row,
        baseline_x=baseline_x,
        end_x=plateau_end,
    )
    if len(step_xs) >= 2:
        if scale.baseline_y is not None:
            axis.fill_between(
                step_xs,
                scale.baseline_y,
                step_ys,
                step="post",
                color=FRONTIER_INDIGO,
                alpha=0.068,
                zorder=1.8,
            )
        axis.step(
            step_xs,
            step_ys,
            where="post",
            color=FRONTIER_INDIGO,
            lw=2.65,
            label="最优前沿" if meta.is_zh else "Best frontier",
            zorder=4.5,
        )

    # Stage 2: Candidate evaluation scatter cloud + compact bottom failure/partial rail.
    non_base_valid = [row for row in valid_rows if row.exploration_id != BASELINE_ID]
    if non_base_valid:
        axis.scatter(
            [x_by_row[id(row)] for row in non_base_valid],
            [
                scale.to_y(row.measurement.value)
                for row in non_base_valid
                if row.measurement.value is not None
            ],
            s=44,
            facecolor=VALID_DOT,
            alpha=0.66,
            edgecolors=PAPER_BG,
            linewidths=0.8,
            label="有效评测" if meta.is_zh else "Valid eval",
            zorder=3.2,
        )
    if ref_numeric:
        axis.scatter(
            [x_by_row[id(row)] for row in ref_numeric],
            [
                scale.to_y(row.measurement.value)
                for row in ref_numeric
                if row.measurement.value is not None
            ],
            s=40,
            facecolor=SCREENING_AMBER,
            alpha=0.84,
            edgecolors=PAPER_BG,
            linewidths=0.75,
            label="阶段筛查" if meta.is_zh else "Screening eval",
            zorder=3.4,
        )
    if ref_valueless:
        axis.scatter(
            [x_by_row[id(row)] for row in ref_valueless],
            [floor_y] * len(ref_valueless),
            s=36,
            facecolor=SCREENING_AMBER,
            alpha=0.88,
            edgecolors=PAPER_BG,
            linewidths=0.7,
            label=("阶段筛查" if meta.is_zh else "Screening eval") if not ref_numeric else None,
            zorder=3.6,
        )
    if failed_rows:
        axis.scatter(
            [x_by_row[id(row)] for row in failed_rows],
            [floor_y] * len(failed_rows),
            s=48,
            marker="x",
            color=FAILED_RED,
            linewidths=1.75,
            label="失败实验" if meta.is_zh else "Failed eval",
            zorder=3.8,
        )

    # Stage 3: Baseline `#0` horizontal dashed reference line + right-aligned label.
    if baseline is not None and scale.baseline_y is not None:
        base_label = (
            f"基线 #0 ({format_compact_number(baseline.value)} {meta.unit})".strip()
            if meta.is_zh
            else f"Baseline #0 ({format_compact_number(baseline.value)} {meta.unit})".strip()
        )
        axis.axhline(
            scale.baseline_y,
            color=INK_SLATE,
            lw=1.25,
            linestyle=(0, (4, 3)),
            alpha=0.85,
            label=base_label,
            zorder=2.4,
        )
        base_dur = (
            baseline.source.node_duration_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else None
        )
        base_dur_suffix = (
            f" · {format_compact_duration(base_dur)}"
            if base_dur is not None and base_dur > 0
            else ""
        )
        base_text_artist = axis.text(
            x_right - x_span * 0.012,
            scale.baseline_y - span * 0.028,
            f"{'基线 #0' if meta.is_zh else 'Baseline #0'} · {scale.badge_text(baseline.value)}{base_dur_suffix}",
            ha="right",
            va="top",
            fontsize=8.6,
            fontweight=FONT_SEMIBOLD,
            color=INK_SLATE,
            bbox={
                "boxstyle": "round,pad=0.14,rounding_size=0.25",
                "facecolor": SEARCH_PANEL_BG,
                "edgecolor": "none",
                "alpha": 0.88,
            },
            zorder=5.0,
        )
        reserved_artists.append(base_text_artist)

    # Stage 4: Highlight breakthrough jumps with double-halo indigo rings + peak pill.
    if frontier_steps:
        jump_steps = select_ring_steps(frontier_steps)
        axis.scatter(
            [step.x for step in jump_steps],
            [step.y for step in jump_steps],
            s=140,
            facecolor=FRONTIER_INDIGO,
            alpha=0.11,
            edgecolor="none",
            zorder=5.5,
        )
        axis.scatter(
            [step.x for step in jump_steps],
            [step.y for step in jump_steps],
            s=76,
            facecolor=PAPER_BG,
            edgecolor=FRONTIER_INDIGO,
            linewidth=2.2,
            zorder=5.8,
        )
        best_step = frontier_steps[-1]
        axis.scatter(
            [best_step.x],
            [best_step.y],
            s=210,
            facecolor=FRONTIER_INDIGO,
            alpha=0.16,
            edgecolor="none",
            zorder=5.9,
        )
        axis.scatter(
            [best_step.x],
            [best_step.y],
            s=90,
            facecolor=FRONTIER_INDIGO,
            edgecolor=PAPER_BG,
            linewidth=2.1,
            zorder=6.0,
        )

        best_dur_tag = (
            f" · {format_compact_duration(best_step.node_duration_seconds)}"
            if best_step.node_duration_seconds is not None and best_step.node_duration_seconds > 0
            else ""
        )
        peak_text = (
            f"最优 #{best_step.exploration_id}  {scale.badge_text(best_step.raw_value)}{best_dur_tag}"
            if meta.is_zh
            else f"Best #{best_step.exploration_id}  {scale.badge_text(best_step.raw_value)}{best_dur_tag}"
        )
        peak_x_frac = (step_xs[-1] - (min_x - x_left_pad)) / max(
            1e-6, x_right - (min_x - x_left_pad)
        )
        peak_anchor_x = step_xs[-1] if peak_x_frac >= 0.35 else best_step.x
        peak_ha = "right" if peak_x_frac >= 0.35 else "left"
        peak_artist = axis.text(
            peak_anchor_x,
            best_step.y + span * 0.048,
            peak_text,
            ha=peak_ha,
            va="bottom",
            fontsize=10.4,
            fontweight=FONT_SEMIBOLD,
            color=FRONTIER_INDIGO,
            bbox={
                "boxstyle": "round,pad=0.24,rounding_size=0.38",
                "facecolor": "#eef2ff",
                "edgecolor": "#c7d2fe",
                "linewidth": 0.9,
                "alpha": 0.96,
            },
            zorder=6.5,
        )
        reserved_artists.append(peak_artist)

        # Stage 5: Exact 2D non-crossing, border-safe leader callouts for intermediate jumps.
        canvas.draw()
        renderer = canvas.get_renderer()
        reserved_boxes: list[Bbox] = [
            art.get_window_extent(renderer).expanded(1.06, 1.12) for art in reserved_artists
        ]
        safe_bottom_px: float | None = None
        if rail_sep_y is not None:
            safe_bottom_px = float(axis.transData.transform((min_x, rail_sep_y))[1]) + 8.0
        place_search_callouts(
            axis,
            renderer,
            jump_steps,
            step_xs,
            step_ys,
            scale,
            baseline_y=scale.baseline_y,
            safe_bottom_px=safe_bottom_px,
            reserved_boxes=reserved_boxes,
        )

    axis.set_ylabel(scale.y_label, fontsize=10.5, color=INK_SLATE, labelpad=8)
    axis.set_xlabel(x_label, fontsize=10.2, color=INK_SLATE, labelpad=6)
    style_clean_axes(axis, subtle_frame=True)

    handles, labels = axis.get_legend_handles_labels()
    if labels:
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.064),
            ncols=min(5, len(labels)),
            frameon=False,
            fontsize=9.1,
            labelcolor=INK_SLATE,
            handletextpad=0.5,
            columnspacing=1.5,
        )

    draw_editorial_footer(figure, observations, meta, accent_color=FRONTIER_INDIGO)
    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Shared editorial header, hero KPI badge, footer, and LRU PNG cache
# ---------------------------------------------------------------------------


def draw_chart_header(
    figure: Figure,
    *,
    fallback_title: str,
    kind: str,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    direction: str,
    accent_color: str,
    pill_bg: str,
    pill_border: str,
    top_y: float,
) -> None:
    """Render the top-left title/subtitle pair and right-aligned hero KPI pill without overlap."""
    headline = format_chart_headline(meta, fallback_title, kind=kind)
    subtitle = format_chart_subtitle(observations, baseline, meta, direction)
    hero_pill = format_hero_gain_pill(observations, baseline, meta, direction)

    max_title_units = 34.0 if hero_pill is not None else 46.0
    if visual_text_units(headline) > max_title_units:
        headline = clip_by_visual_units(headline, max_title_units)

    figure.text(
        PLOT_LEFT,
        top_y,
        headline,
        fontsize=16.2,
        fontweight=FONT_SEMIBOLD,
        color=INK_DARK,
        ha="left",
        va="top",
    )
    figure.text(
        PLOT_LEFT,
        top_y - 0.044,
        subtitle,
        fontsize=9.8,
        color=INK_MUTED,
        ha="left",
        va="top",
    )
    if hero_pill is not None:
        figure.text(
            PLOT_RIGHT,
            top_y - 0.004,
            hero_pill,
            fontsize=11.4,
            fontweight=FONT_SEMIBOLD,
            color=accent_color,
            ha="right",
            va="top",
            bbox={
                "boxstyle": "round,pad=0.34,rounding_size=0.48",
                "facecolor": pill_bg,
                "edgecolor": pill_border,
                "linewidth": 1.0,
            },
        )


def draw_editorial_footer(
    figure: Figure,
    observations: Sequence[Observation],
    meta: ChartSessionMeta,
    *,
    accent_color: str,
) -> None:
    """Draw a cohesive brand signature and session telemetry bar along `[PLOT_LEFT, PLOT_RIGHT]`."""
    stats: list[str] = []
    if meta.total_cost_usd > 0.0:
        stats.append(format_compact_usd(meta.total_cost_usd))
    if meta.total_tokens > 0:
        tok_label = format_compact_token_total(meta.total_tokens)
        stats.append(f"{tok_label} Token" if meta.is_zh else f"{tok_label} tokens")
    if meta.total_turns > 0:
        stats.append(
            f"{meta.total_turns:,} 次调用"
            if meta.is_zh
            else f"{meta.total_turns:,} tool/LLM calls"
        )
    exp_count = max(meta.total_explorations, len({row.exploration_id for row in observations}))
    if exp_count > 0:
        stats.append(f"{exp_count} 个探索节点" if meta.is_zh else f"{exp_count} explorations")
    if meta.active_seconds and meta.active_seconds >= 60:
        hours = meta.active_seconds / 3600.0
        dur_text = f"{hours:.1f}h" if hours >= 1.0 else format_seconds(round(meta.active_seconds))
        stats.append(dur_text)
    elif meta.active_seconds and meta.active_seconds > 0:
        stats.append(format_seconds(max(1, round(meta.active_seconds))))

    bar_ax = figure.add_axes((PLOT_LEFT, 0.015, PLOT_WIDTH, 0.030))
    bar_ax.set_xlim(0.0, 1.0)
    bar_ax.set_ylim(0.0, 1.0)
    bar_ax.axis("off")

    bar_ax.scatter([0.004], [0.5], s=34, color=accent_color, zorder=3)
    brand_tag = "ForeRSI · 自主探索演进" if meta.is_zh else "ForeRSI · Autonomous Optimization"
    left_obj = bar_ax.text(
        0.013,
        0.5,
        brand_tag,
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight=FONT_SEMIBOLD,
        color=INK_MUTED,
    )

    right_obj = None
    if stats:
        right_obj = bar_ax.text(
            1.0,
            0.5,
            " · ".join(stats),
            ha="right",
            va="center",
            fontsize=8.9,
            fontweight=FONT_SEMIBOLD,
            color=INK_SLATE,
        )

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    ax_bbox = bar_ax.get_window_extent(renderer)
    left_bbox = left_obj.get_window_extent(renderer)
    line_start = min(0.92, (left_bbox.x1 - ax_bbox.x0 + 16.0) / max(1.0, ax_bbox.width))
    if right_obj is not None:
        right_bbox = right_obj.get_window_extent(renderer)
        line_end = max(
            line_start,
            (right_bbox.x0 - ax_bbox.x0 - 16.0) / max(1.0, ax_bbox.width),
        )
    else:
        line_end = 1.0
    if line_end - line_start > 0.04:
        bar_ax.plot(
            [line_start, line_end],
            [0.5, 0.5],
            color="#e2e8f0",
            lw=1.0,
            solid_capstyle="round",
            zorder=1,
        )


def style_clean_axes(axis: Axes, *, subtle_frame: bool = False) -> None:
    """Apply clean publication-grade spine and tick styling to `axis`."""
    if subtle_frame:
        for side in ("top", "right", "left"):
            axis.spines[side].set_color("#e2e8f0")
            axis.spines[side].set_linewidth(0.75)
        axis.spines["bottom"].set_color("#cbd5e1")
        axis.spines["bottom"].set_linewidth(0.95)
    else:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#cbd5e1")
        axis.spines["bottom"].set_linewidth(0.95)
    axis.tick_params(axis="both", labelsize=9.2, colors=INK_MUTED, length=0, pad=6)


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
        fontsize=11,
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
        round(meta.total_cost_usd, 4),
        meta.total_tokens,
        meta.experiment_unit_seconds,
        meta.resource_ledger,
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
