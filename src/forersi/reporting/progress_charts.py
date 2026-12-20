# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib milestone and search-trajectory dynamic SVG + Animated PNG (APNG) figures.

Produces paired direct-output kinetic figures (`.svg` vector animation + `.png` 240-DPI APNG with
full `IDAT` poster fallback) per comparable `(condition, metric, unit, direction)` series on open
editorial axes with luminous sapphire-cyan vertical gradient fills and external reference lines:
  1. `<stem>-milestones.{png,svg}` (`<stem>-time-milestones.{png,svg}`) — Monotonic milestone
     curve with raw metric Y-values, top-right borderless legend, crowned peak record beacon,
     gliding photonic comet, and two-tier score + mechanism shorthand callouts.
  2. `<stem>-search.{png,svg}`     (`<stem>-step-search.{png,svg}`)     — Candidate trial scatter
     with Pareto step-frontier, top-right borderless legend, crowned peak record beacon, gliding
     photonic comet, and collision-free frontier callouts.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from forersi.utils.paths import write_private_bytes, write_private_text

from . import BASELINE_ID, MeasuredBaseline, Observation
from .chart_animation import encode_animated_apng, enrich_animated_svg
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
    format_mathtext_scientific,
    format_milestone_step_tick,
    has_meaningful_time_axis,
    humanize_identifier,
    infer_fallback_meta,
    localize_metric_identifier,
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
    from matplotlib.backends.backend_agg import FigureCanvasAgg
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
CURVE_GLOW_CYAN = "#38bdf8"
PEAK_RING_CYAN = "#0ea5e9"
BASELINE_CORAL = "#e05263"
REFERENCE_INDIGO = "#6366f1"
GRID_LINE = "#eaecf0"
CHART_RENDER_LOCK = threading.Lock()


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
    write_svg: bool = True,
    animate: bool = True,
    dpi: int = 240,
    cache_directory: Path | None = None,
) -> tuple[str, str]:
    """Render `<stem>-milestones.{png,svg}` and `<stem>-search.{png,svg}` into `directory`.

    Called by `reporting.task_report.render_comparisons` (`animate=True`, `dpi=240`) and
    `ProgressChartsView` (`animate=False` single-frame static PNG for terminal Kitty overlays).
    Supports `x_axis="auto"` (`step` milestones + `time` search when timestamps exist) and explicit
    `time`, `step`, `cost`, `calls`, `tokens`, and `compute` X-axes.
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
        write_svg=write_svg,
        animate=animate,
        dpi=dpi,
        cache_directory=cache_directory,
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
    write_svg: bool = True,
    cache_directory: Path | None = None,
) -> tuple[str, str] | None:
    """Render `<stem>-time-milestones.{png,svg}` and `<stem>-step-search.{png,svg}` when session timing exists."""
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
        write_svg=write_svg,
        cache_directory=cache_directory,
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
    write_svg: bool = True,
    animate: bool = True,
    dpi: int = 240,
    cache_directory: Path | None = None,
) -> tuple[str, str]:
    """Render or serve from LRU cache one `(milestones, search)` PNG/APNG + optional SVG pair."""
    milestones_path = directory / milestones_name
    search_path = directory / search_name
    milestones_svg_path = milestones_path.with_suffix(".svg")
    search_svg_path = search_path.with_suffix(".svg")

    base_sig = build_chart_series_key(
        title, direction, observations, baseline_index, baseline, meta
    )
    quantized_active_sec = quantize_chart_active_seconds(
        meta.active_seconds, observations, baseline, meta.resource_ledger
    )
    render_meta = (
        replace(meta, active_seconds=quantized_active_sec)
        if quantized_active_sec is not None and meta.active_seconds != quantized_active_sec
        else meta
    )
    mode_tag = f"{'kinetic' if animate else 'static'}-{dpi}-{'svg' if write_svg else 'nosvg'}"
    milestones_key = (
        f"milestones-{mode_tag}-v17",
        milestones_path.stem if write_svg else "",
        milestones_axis,
        base_sig,
        build_axis_budget_key(
            milestones_axis,
            render_meta,
            observations,
            quantized_active_sec,
            is_search=False,
        ),
    )
    search_key = (
        f"search-{mode_tag}-v17",
        search_path.stem if write_svg else "",
        search_axis,
        base_sig,
        build_axis_budget_key(
            search_axis,
            render_meta,
            observations,
            quantized_active_sec,
            is_search=True,
        ),
    )

    from matplotlib import rc_context

    disk_cache_dir = cache_directory if cache_directory is not None else directory
    milestones_digest = chart_cache_key_digest(milestones_key)
    search_digest = chart_cache_key_digest(search_key)

    m_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    s_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    with CHART_RENDER_LOCK:
        cached_milestones = lookup_cached_chart_bundle(milestones_key) or lookup_disk_chart_bundle(
            disk_cache_dir, milestones_name, milestones_digest, write_svg=write_svg
        )
        cached_search = lookup_cached_chart_bundle(search_key) or lookup_disk_chart_bundle(
            disk_cache_dir, search_name, search_digest, write_svg=write_svg
        )
        if cached_milestones is not None and cached_search is not None:
            store_cached_chart_bundle(milestones_key, cached_milestones)
            store_cached_chart_bundle(search_key, cached_search)
        else:
            families = resolve_chart_fonts()
            scale = build_chart_scale(direction, observations, baseline, render_meta)
            with (
                rc_context(
                    {
                        "font.family": "sans-serif",
                        "font.sans-serif": families,
                        "axes.unicode_minus": False,
                        "mathtext.fontset": "dejavusans",
                        "mathtext.default": "regular",
                        "svg.fonttype": "none",
                    }
                ),
                warnings.catch_warnings(),
            ):
                warnings.filterwarnings(
                    "ignore", message=r"Glyph .* missing from font", category=UserWarning
                )
                if cached_milestones is None:
                    m_encoder = render_milestones_chart(
                        milestones_path.stem,
                        title,
                        direction,
                        observations,
                        baseline_index,
                        baseline,
                        scale,
                        render_meta,
                        x_axis=milestones_axis,
                        animate=animate,
                        write_svg=write_svg,
                        dpi=dpi,
                    )
                if cached_search is None:
                    s_encoder = render_search_chart(
                        search_path.stem,
                        title,
                        direction,
                        observations,
                        baseline,
                        scale,
                        render_meta,
                        x_axis=search_axis,
                        animate=animate,
                        write_svg=write_svg,
                        dpi=dpi,
                    )

    if cached_milestones is not None:
        m_bundle = cached_milestones
    else:
        assert m_encoder is not None
        m_bundle = m_encoder()
        store_cached_chart_bundle(milestones_key, m_bundle)
    write_chart_bundle(
        milestones_path,
        milestones_svg_path,
        m_bundle,
        write_svg=write_svg,
    )

    if cached_search is not None:
        s_bundle = cached_search
    else:
        assert s_encoder is not None
        s_bundle = s_encoder()
        store_cached_chart_bundle(search_key, s_bundle)
    write_chart_bundle(
        search_path,
        search_svg_path,
        s_bundle,
        write_svg=write_svg,
    )
    record_disk_chart_digests(
        directory,
        disk_cache_dir,
        {milestones_name: milestones_digest, search_name: search_digest},
    )
    return milestones_name, search_name


def write_chart_bundle(
    png_path: Path,
    svg_path: Path,
    bundle: tuple[bytes, bytes],
    *,
    write_svg: bool,
) -> None:
    """Atomically write cached `(apng_bytes, svg_bytes)` to `png_path` and optionally `svg_path`."""
    png_bytes, svg_bytes = bundle
    write_private_bytes(png_path, png_bytes)
    if write_svg:
        write_private_bytes(svg_path, svg_bytes)


def format_plain_axis_number(val: float) -> str:
    """Format a clean plain numeric tick without redundant unit suffixes or `1e+13` dumps."""
    if abs(val) < 1e-9:
        return "0"
    if abs(val) >= 1_000_000 or (0.0 < abs(val) < 1e-3):
        return format_mathtext_scientific(val, max_decimals=2)
    if abs(val - round(val)) < 1e-5:
        return f"{round(val):,}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Chart 1: Milestone progression (`*-milestones.{png,svg}`)
# ---------------------------------------------------------------------------


def render_milestones_chart(
    scope_key: str,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
    animate: bool = True,
    write_svg: bool = True,
    dpi: int = 240,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render an animated APNG (or single-frame static PNG) + optional SVG milestone curve."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    figure = Figure(figsize=(8.6, 4.8), dpi=dpi, facecolor=PAPER_BG)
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
        return export_static_fallback_bundle(figure, canvas)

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
        x_left = -0.42
        x_right = max(0.60, (len(stops) - 1) + 0.48)

    axis.set_xlim(x_left, x_right)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_formatter(
        FuncFormatter(
            lambda val, _: (
                "" if (y_min_data >= 0.0 and val < -1e-9) else format_plain_axis_number(val)
            )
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
        base_line = axis.axhline(
            scale.baseline_y,
            color=BASELINE_CORAL,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.82,
            zorder=1.6,
        )
        base_line.set_gid("forersi-baseline-line")

    weights = compute_inflection_weights(
        ys,
        synthesis_flags=[not s.is_baseline and len(s.parent_ids) >= 2 for s in stops],
    )
    # Pre-configure X ticks, axes frame, top-right legend, and external reference lines so
    # `rgba_base` captures the complete static backdrop in one clean draw pass.
    legend_handles: list[Line2D] = []
    legend_labels: list[str] = []
    if scale.baseline_y is not None:
        legend_handles.append(Line2D([0], [0], color=BASELINE_CORAL, lw=1.3, linestyle=(0, (5, 3))))
        legend_labels.append("基线" if meta.is_zh else "Baseline")
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=CURVE_BLUE,
            lw=2.3,
            marker="o",
            markersize=5.2,
            markerfacecolor=CURVE_BLUE,
            markeredgecolor=PAPER_BG,
            markeredgewidth=1.0,
        )
    )
    legend_labels.append("当前最优" if meta.is_zh else "Best")
    attach_top_right_legend(axis, legend_handles, legend_labels)

    if is_continuous:
        tick_steps = [1, 2, 3, 5, 10] if x_axis in ("time", "compute") else [1, 2, 2.5, 5, 10]
        axis.xaxis.set_major_locator(
            MaxNLocator(nbins=6, steps=tick_steps, integer=(x_axis == "calls"))
        )
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: "" if val < -1e-9 else format_plain_axis_number(val))
        )
    else:
        prelim_pixels = [
            (float(px), float(py))
            for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
        ]
        prelim_idx = select_spaced_indices(
            prelim_pixels,
            weights,
            include_first=True,
            max_intermediate=5 if len(stops) <= 6 else 4,
            min_px_dist=76.0 if len(stops) <= 6 else 118.0,
            min_dx_px=48.0 if len(stops) <= 6 else 108.0,
        )
        tick_idx = list(range(len(stops))) if len(stops) <= 8 else sorted(prelim_idx)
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
    if ref_line_ys:
        canvas.draw()
        renderer = canvas.get_renderer()
    rgba_base = np.asarray(canvas.buffer_rgba()).copy()

    # Dynamic data & callout layers.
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

    (glow_line,) = axis.plot(
        xs,
        ys,
        color=CURVE_GLOW_CYAN,
        lw=6.2,
        alpha=0.22,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3.8,
    )
    glow_line.set_gid("forersi-frontier-glow")

    (curve_line,) = axis.plot(
        xs,
        ys,
        color=CURVE_BLUE,
        lw=2.45,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=4.1,
    )
    curve_line.set_gid("forersi-frontier-curve")

    if tail_end is not None:
        (tail_line,) = axis.plot(
            [xs[-1], tail_end[0]],
            [ys[-1], tail_end[1]],
            color=CURVE_BLUE,
            lw=1.55,
            linestyle=(0, (4, 3)),
            alpha=0.48,
            zorder=3.7,
        )
        tail_line.set_gid("forersi-frontier-tail")

    node_pixels = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
    ]
    annotated_indices = select_spaced_indices(
        node_pixels,
        weights,
        include_first=True,
        max_intermediate=5 if len(stops) <= 6 else 4,
        min_px_dist=76.0 if len(stops) <= 6 else 118.0,
        min_dx_px=48.0 if len(stops) <= 6 else 108.0,
    )

    peak_idx = (
        max(range(len(ys)), key=lambda i: ys[i])
        if direction == "higher"
        else min(range(len(ys)), key=lambda i: ys[i])
    )
    minor_idx = [i for i in range(len(stops)) if i not in annotated_indices and i != peak_idx]
    major_idx = [i for i in range(len(stops)) if i in annotated_indices and i != peak_idx]
    if minor_idx:
        sc_minor = axis.scatter(
            [xs[i] for i in minor_idx],
            [ys[i] for i in minor_idx],
            s=28,
            marker="o",
            facecolor=CURVE_BLUE,
            edgecolor=PAPER_BG,
            linewidth=1.0,
            zorder=5.0,
        )
        sc_minor.set_gid("forersi-nodes-minor")
    if major_idx:
        sc_major = axis.scatter(
            [xs[i] for i in major_idx],
            [ys[i] for i in major_idx],
            s=50,
            marker="o",
            facecolor=CURVE_BLUE,
            edgecolor=PAPER_BG,
            linewidth=1.5,
            zorder=5.2,
        )
        sc_major.set_gid("forersi-nodes-major")

    peak_halo = axis.scatter(
        [xs[peak_idx]],
        [ys[peak_idx]],
        s=175,
        marker="o",
        facecolor=(56 / 255.0, 189 / 255.0, 248 / 255.0, 0.22),
        edgecolor=PEAK_RING_CYAN,
        linewidth=1.15,
        zorder=5.3,
    )
    peak_halo.set_gid("forersi-peak-halo")
    peak_core = axis.scatter(
        [xs[peak_idx]],
        [ys[peak_idx]],
        s=66,
        marker="o",
        facecolor=CURVE_BLUE,
        edgecolor=PAPER_BG,
        linewidth=1.85,
        zorder=5.5,
    )
    peak_core.set_gid("forersi-peak-node")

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
    callout_delays = tag_callout_artists(axis, x_min=xs[0], x_max=xs[-1])

    curve_data_pts = [*zip(xs, ys, strict=True)]
    if tail_end is not None:
        curve_data_pts.append(tail_end)
    return finalize_kinetic_bundle(
        figure,
        canvas,
        axis,
        rgba_base=rgba_base,
        scope_key=scope_key,
        frontier_data_pts=curve_data_pts,
        peak_data_pt=(xs[peak_idx], ys[peak_idx]),
        callout_delays=callout_delays,
        animate=animate,
        write_svg=write_svg,
    )


# ---------------------------------------------------------------------------
# Chart 2: Search trajectory & Pareto step-frontier (`*-search.{png,svg}`)
# ---------------------------------------------------------------------------


def render_search_chart(
    scope_key: str,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
    animate: bool = True,
    write_svg: bool = True,
    dpi: int = 240,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render an animated APNG (or single-frame static PNG) + optional SVG search trajectory figure."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    figure = Figure(figsize=(8.6, 4.8), dpi=dpi, facecolor=PAPER_BG)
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
        return export_static_fallback_bundle(figure, canvas)

    numeric_ys = [
        scale.to_y(row.measurement.value)
        for row in (*valid_rows, *ref_numeric)
        if row.measurement.value is not None
    ]
    if scale.baseline_y is not None:
        numeric_ys.append(scale.baseline_y)

    raw_max_y = max(numeric_ys)
    raw_min_y = min(numeric_ys)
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
            lambda val, _: (
                "" if (raw_min_y >= 0.0 and val < -1e-9) else format_plain_axis_number(val)
            )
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

    frontier_steps, step_xs, step_ys = compute_search_frontier(
        valid_rows,
        baseline,
        scale,
        direction,
        x_by_row=x_by_row,
        baseline_x=baseline_x,
        end_x=plateau_end,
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

    if baseline is not None and scale.baseline_y is not None:
        base_line = axis.axhline(
            scale.baseline_y,
            color=BASELINE_CORAL,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.82,
            zorder=2.0,
        )
        base_line.set_gid("forersi-baseline-line")

    legend_handles: list[Artist] = []
    legend_labels: list[str] = []
    if baseline is not None and scale.baseline_y is not None:
        legend_handles.append(Line2D([0], [0], color=BASELINE_CORAL, lw=1.3, linestyle=(0, (5, 3))))
        legend_labels.append("基线" if meta.is_zh else "Baseline")
    if len(step_xs) >= 2:
        legend_handles.append(Line2D([0], [0], color=CURVE_BLUE, lw=2.3))
        legend_labels.append("当前最优" if meta.is_zh else "Best")
    if non_frontier_trials:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="o",
                markersize=4.8,
                markerfacecolor=VALID_DOT,
                markeredgecolor="none",
                alpha=0.55,
            )
        )
        legend_labels.append("实验点" if meta.is_zh else "Trials")
    attach_top_right_legend(axis, legend_handles, legend_labels)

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
    if ref_line_ys:
        canvas.draw()
        renderer = canvas.get_renderer()
    rgba_base = np.asarray(canvas.buffer_rgba()).copy()

    # Dynamic data & callout layers.
    step_poly_pts: list[tuple[float, float]] = []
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
        (step_glow,) = axis.step(
            step_xs,
            step_ys,
            where="post",
            color=CURVE_GLOW_CYAN,
            lw=6.2,
            alpha=0.22,
            zorder=4.2,
        )
        step_glow.set_gid("forersi-frontier-glow")
        (step_curve,) = axis.step(
            step_xs,
            step_ys,
            where="post",
            color=CURVE_BLUE,
            lw=2.45,
            zorder=4.5,
        )
        step_curve.set_gid("forersi-frontier-curve")
        for idx in range(len(step_xs) - 1):
            step_poly_pts.append((float(step_xs[idx]), float(step_ys[idx])))
            step_poly_pts.append((float(step_xs[idx + 1]), float(step_ys[idx])))
        step_poly_pts.append((float(step_xs[-1]), float(step_ys[-1])))

    if non_frontier_trials:
        sc_trials = axis.scatter(
            [x_by_row[id(row)] for row in non_frontier_trials],
            [
                scale.to_y(row.measurement.value)
                for row in non_frontier_trials
                if row.measurement.value is not None
            ],
            s=24,
            facecolor=VALID_DOT,
            alpha=0.46,
            edgecolors="none",
            zorder=3.1,
        )
        sc_trials.set_gid("forersi-trial-scatter")

    peak_data_pt: tuple[float, float] | None = None
    if frontier_steps:
        base_steps = [s for s in frontier_steps if s.is_baseline]
        all_jumps = [s for s in frontier_steps if not s.is_baseline]
        if base_steps:
            sc_base = axis.scatter(
                [base_steps[0].x],
                [base_steps[0].y],
                s=40,
                facecolor=PAPER_BG,
                edgecolor=CURVE_BLUE,
                linewidth=1.55,
                zorder=5.4,
            )
            sc_base.set_gid("forersi-nodes-base")
            if not all_jumps:
                peak_data_pt = (float(base_steps[0].x), float(base_steps[0].y))

        if all_jumps:
            peak_jump = (
                max(all_jumps, key=lambda s: s.y)
                if direction == "higher"
                else min(all_jumps, key=lambda s: s.y)
            )
            peak_data_pt = (float(peak_jump.x), float(peak_jump.y))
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
                s
                for i, s in enumerate(all_jumps)
                if i not in chosen_jump_idx and s is not peak_jump
            ]
            major_jumps = [
                s for i, s in enumerate(all_jumps) if i in chosen_jump_idx and s is not peak_jump
            ]
            if minor_jumps:
                sc_minor = axis.scatter(
                    [s.x for s in minor_jumps],
                    [s.y for s in minor_jumps],
                    s=26,
                    facecolor=CURVE_BLUE,
                    edgecolor=PAPER_BG,
                    linewidth=1.0,
                    zorder=5.5,
                )
                sc_minor.set_gid("forersi-nodes-minor")
            if major_jumps:
                sc_major = axis.scatter(
                    [s.x for s in major_jumps],
                    [s.y for s in major_jumps],
                    s=50,
                    facecolor=CURVE_BLUE,
                    edgecolor=PAPER_BG,
                    linewidth=1.5,
                    zorder=5.6,
                )
                sc_major.set_gid("forersi-nodes-major")

            peak_halo = axis.scatter(
                [peak_jump.x],
                [peak_jump.y],
                s=175,
                facecolor=(56 / 255.0, 189 / 255.0, 248 / 255.0, 0.22),
                edgecolor=PEAK_RING_CYAN,
                linewidth=1.15,
                zorder=5.65,
            )
            peak_halo.set_gid("forersi-peak-halo")
            peak_core = axis.scatter(
                [peak_jump.x],
                [peak_jump.y],
                s=66,
                facecolor=CURVE_BLUE,
                edgecolor=PAPER_BG,
                linewidth=1.85,
                zorder=5.75,
            )
            peak_core.set_gid("forersi-peak-node")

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

    x_lo_callout = step_xs[0] if step_xs else min_x
    x_hi_callout = step_xs[-1] if step_xs else plateau_end
    callout_delays = tag_callout_artists(axis, x_min=x_lo_callout, x_max=x_hi_callout)

    return finalize_kinetic_bundle(
        figure,
        canvas,
        axis,
        rgba_base=rgba_base,
        scope_key=scope_key,
        frontier_data_pts=step_poly_pts,
        peak_data_pt=peak_data_pt,
        callout_delays=callout_delays,
        animate=animate,
        write_svg=write_svg,
    )


def tag_callout_artists(
    axis: Axes,
    *,
    x_min: float,
    x_max: float,
) -> dict[str, float]:
    """Assign deterministic `forersi-callout-<k>` GIDs and synchronized reveal delays."""
    delays: dict[str, float] = {}
    span = max(1e-9, float(x_max - x_min))
    for idx, artist in enumerate(axis.artists):
        gid = f"forersi-callout-{idx}"
        artist.set_gid(gid)
        xy = getattr(artist, "xy", None)
        if isinstance(xy, (tuple, list)) and len(xy) >= 2:
            x_frac = max(0.0, min(1.0, (float(xy[0]) - float(x_min)) / span))
        else:
            x_frac = min(1.0, idx / max(1, len(axis.artists)))
        delays[gid] = round(0.18 + 1.52 * x_frac, 3)
    return delays


def export_static_fallback_bundle(
    figure: Figure,
    canvas: FigureCanvasAgg,
) -> Callable[[], tuple[bytes, bytes]]:
    """Export clean static PNG + SVG bytes when a series has no numeric data yet."""
    png_buf = io.BytesIO()
    canvas.print_png(png_buf)
    svg_buf = io.StringIO()
    figure.savefig(svg_buf, format="svg")
    figure.clear()
    bundle = (png_buf.getvalue(), svg_buf.getvalue().encode("utf-8"))
    return lambda: bundle


def finalize_kinetic_bundle(
    figure: Figure,
    canvas: FigureCanvasAgg,
    axis: Axes,
    *,
    rgba_base: np.ndarray,
    scope_key: str,
    frontier_data_pts: Sequence[tuple[float, float]],
    peak_data_pt: tuple[float, float] | None,
    callout_delays: dict[str, float],
    animate: bool = True,
    write_svg: bool = True,
) -> Callable[[], tuple[bytes, bytes]]:
    """Capture Matplotlib buffers under lock and return a GIL-releasing encoder closure."""
    if not animate:
        png_buf = io.BytesIO()
        canvas.print_png(png_buf)
        svg_bytes = b""
        if write_svg:
            svg_buf = io.StringIO()
            figure.savefig(svg_buf, format="svg")
            svg_bytes = svg_buf.getvalue().encode("utf-8")
        figure.clear()
        static_bundle = (png_buf.getvalue(), svg_bytes)
        return lambda: static_bundle

    canvas.draw()
    rgba_final = np.asarray(canvas.buffer_rgba()).copy()
    fig_h = float(figure.bbox.height)
    fig_w = float(figure.bbox.width)
    px_to_pt = 72.0 / float(figure.dpi)

    frontier_img_pts: list[tuple[float, float]] = []
    for dx, dy in frontier_data_pts:
        px, py_mpl = axis.transData.transform((dx, dy))
        frontier_img_pts.append((float(px), float(fig_h - py_mpl)))

    peak_img_pt: tuple[float, float] | None = None
    peak_svg_pt: tuple[float, float] | None = None
    if peak_data_pt is not None:
        p_px, p_py_mpl = axis.transData.transform(peak_data_pt)
        img_y = float(fig_h - p_py_mpl)
        peak_img_pt = (float(p_px), img_y)
        peak_svg_pt = (float(p_px) * px_to_pt, img_y * px_to_pt)

    ax_x0 = round(axis.bbox.x0)
    ax_x1 = round(axis.bbox.x1)
    ax_y_bot = round(fig_h - axis.bbox.y0)
    reveal_bounds_px = (
        max(0, ax_x0 - 24),
        max(0, round(fig_h * 0.115)),
        min(round(fig_w), ax_x1 + 32),
        min(round(fig_h), ax_y_bot + 16),
    )
    reveal_x0_pt = float(axis.bbox.x0) * px_to_pt

    svg_buf = io.StringIO()
    figure.savefig(svg_buf, format="svg")
    svg_raw = svg_buf.getvalue()
    figure.clear()

    def encode_outside_lock() -> tuple[bytes, bytes]:
        animated_svg = enrich_animated_svg(
            svg_raw,
            scope_key=scope_key,
            reveal_x0_pt=reveal_x0_pt,
            peak_pt=peak_svg_pt,
            callout_delays=callout_delays,
        )
        animated_apng = encode_animated_apng(
            rgba_base,
            rgba_final,
            frontier_img_pts=frontier_img_pts,
            peak_img_pt=peak_img_pt,
            reveal_bounds_px=reveal_bounds_px,
        )
        return animated_apng, animated_svg

    return encode_outside_lock


# ---------------------------------------------------------------------------
# Editorial header, luminous vertical gradient fill, frame styling, and LRU cache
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
                min(min_y / 2.45, min_y - span * 0.90) if min_y > 0 else (min_y - span * 0.90)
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
        metric_txt = localize_metric_identifier(meta.metric, is_zh=meta.is_zh)
        cond_txt = (
            humanize_identifier(meta.condition)
            if meta.condition and meta.condition.lower() != "default"
            else ""
        )
        main_title = (
            f"{metric_txt}（{cond_txt}）"
            if (cond_txt and meta.is_zh)
            else (f"{metric_txt} ({cond_txt})" if cond_txt else metric_txt)
        )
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
    """Fill between `fill_floor` and `(xs, ys)` with a luminous sapphire-cyan vertical gradient."""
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

    steps = 144
    t = np.linspace(0.0, 1.0, steps)
    ramp = t if direction == "higher" else (1.0 - t)
    alphas = np.clip(0.016 + 0.235 * (ramp**1.12), 0.0, 0.26)
    rgba = np.empty((steps, 1, 4), dtype=np.uint8)
    # Blend smoothly from deep sapphire (#1668dc) near the base to sky cyan (#0ea5e9) at the crest.
    rgba[:, 0, 0] = np.round(22.0 * (1.0 - 0.35 * ramp) + 14.0 * (0.35 * ramp)).astype(np.uint8)
    rgba[:, 0, 1] = np.round(104.0 * (1.0 - 0.55 * ramp) + 165.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 2] = np.round(220.0 * (1.0 - 0.55 * ramp) + 233.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 3] = np.round(alphas * 255.0).astype(np.uint8)

    xlim_saved = axis.get_xlim()
    ylim_saved = axis.get_ylim()
    img = axis.imshow(
        rgba,
        extent=(x0, x1, y0, y1),
        origin="lower",
        aspect="auto",
        interpolation="bilinear",
        zorder=1.8,
    )
    img.set_gid("forersi-gradient-area")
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
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Microsoft YaHei",
        "Heiti SC",
        "STHeiti",
        "Arial Unicode MS",
        "Helvetica Neue",
        "Helvetica",
        "DejaVu Sans",
        "Droid Sans Fallback",
    )
    resolved = [name for name in preferred if name in available]
    return resolved if "DejaVu Sans" in resolved else [*resolved, "DejaVu Sans"]


MAX_CACHED_CHART_BUNDLES = 512
CHART_CACHE_LOCK = threading.Lock()
CHART_BUNDLE_CACHE: OrderedDict[tuple[object, ...], tuple[bytes, bytes]] = OrderedDict()


def build_chart_series_key(
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> tuple[object, ...]:
    """Build an immutable tuple key capturing every series input affecting rendered chart bytes."""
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
            obs.experiment_unit_seconds,
            obs.reused_from,
            obs.stage,
        )
        for obs in observations
    )
    baseline_tuple = (
        (
            baseline.value,
            baseline.source.exploration_id,
            baseline.source.index,
            baseline.source.stage,
            baseline.source.item_name,
            baseline.source.reused_from,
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
        meta.baseline_name,
        meta.reference_lines,
        obs_tuple,
    )


def quantize_chart_active_seconds(
    active_seconds: float | None,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    resource_ledger: Sequence[object] = (),
) -> float | None:
    """Coarsely bucket trailing `active_seconds` so 1-second clock ticks do not bust chart caches."""
    if active_seconds is None or active_seconds <= 0.0:
        return active_seconds
    obs_times = [
        float(obs.measured_at_seconds)
        for obs in observations
        if obs.measured_at_seconds is not None and obs.measured_at_seconds > 0.0
    ]
    if (
        baseline is not None
        and baseline.source.measured_at_seconds is not None
        and baseline.source.measured_at_seconds > 0.0
    ):
        obs_times.append(float(baseline.source.measured_at_seconds))
    for entry in resource_ledger:
        if getattr(entry, "placed", False):
            entry_sec = getattr(entry, "measured_at_seconds", None)
            if isinstance(entry_sec, int | float) and entry_sec > 0.0:
                obs_times.append(float(entry_sec))
    max_obs_sec = max(obs_times, default=0.0)
    if active_seconds <= max_obs_sec:
        return max_obs_sec
    if active_seconds < 120.0:
        bucket = math.floor(active_seconds / 30.0) * 30.0
        return max(max_obs_sec, bucket)
    if active_seconds < 7200.0:
        bucket = math.floor(active_seconds / 120.0) * 120.0
        return max(max_obs_sec, 120.0, bucket)
    bucket = math.floor(active_seconds / 600.0) * 600.0
    return max(max_obs_sec, 7200.0, bucket)


def build_axis_budget_key(
    axis: ResolvedXAxis,
    meta: ChartSessionMeta,
    observations: Sequence[Observation],
    quantized_active_sec: float | None,
    *,
    is_search: bool,
) -> tuple[object, ...]:
    """Return strictly the axis-specific inputs that affect plotted coordinates on `axis`."""
    quantized_time = round(quantized_active_sec, 1) if quantized_active_sec is not None else None
    if axis == "time":
        return (
            "time",
            quantized_time,
            tuple(
                (
                    entry.exploration_id,
                    entry.index,
                    entry.stage,
                    round(entry.measured_at_seconds, 2)
                    if entry.measured_at_seconds is not None
                    else None,
                    entry.evaluation_step,
                    entry.node_duration_seconds,
                    entry.reused_from,
                )
                for entry in meta.resource_ledger
                if entry.placed
            ),
        )
    if axis == "step":
        has_completion = any(
            obs.evaluation_step is not None
            or obs.measured_at_seconds is not None
            or obs.stage is not None
            for obs in observations
        )
        return ("step", meta.total_explorations if (is_search and not has_completion) else None)
    if axis == "cost":
        return (
            "cost",
            quantized_time,
            round(meta.total_cost_usd, 4),
            tuple(
                (
                    entry.exploration_id,
                    entry.index,
                    entry.stage,
                    entry.placed,
                    round(entry.measured_at_seconds, 2)
                    if entry.measured_at_seconds is not None
                    else None,
                    entry.evaluation_step,
                    entry.node_duration_seconds,
                    entry.reused_from,
                    round(entry.cost_usd, 6),
                )
                for entry in meta.resource_ledger
            ),
        )
    if axis == "calls":
        return (
            "calls",
            quantized_time,
            meta.total_turns,
            tuple(
                (
                    entry.exploration_id,
                    entry.index,
                    entry.stage,
                    entry.placed,
                    round(entry.measured_at_seconds, 2)
                    if entry.measured_at_seconds is not None
                    else None,
                    entry.evaluation_step,
                    entry.node_duration_seconds,
                    entry.reused_from,
                    entry.turns,
                )
                for entry in meta.resource_ledger
            ),
        )
    if axis == "tokens":
        return (
            "tokens",
            quantized_time,
            meta.total_tokens,
            tuple(
                (
                    entry.exploration_id,
                    entry.index,
                    entry.stage,
                    entry.placed,
                    round(entry.measured_at_seconds, 2)
                    if entry.measured_at_seconds is not None
                    else None,
                    entry.evaluation_step,
                    entry.node_duration_seconds,
                    entry.reused_from,
                    entry.tokens,
                )
                for entry in meta.resource_ledger
            ),
        )
    return (
        "compute",
        quantized_time,
        meta.experiment_unit_seconds,
        tuple(
            (
                entry.exploration_id,
                entry.index,
                entry.stage,
                entry.placed,
                round(entry.measured_at_seconds, 2)
                if entry.measured_at_seconds is not None
                else None,
                entry.evaluation_step,
                entry.node_duration_seconds,
                entry.reused_from,
                entry.compute_unit_seconds,
            )
            for entry in meta.resource_ledger
        ),
    )


def lookup_cached_chart_bundle(key: tuple[object, ...]) -> tuple[bytes, bytes] | None:
    """Return cached `(apng_bytes, svg_bytes)` for `key` if already rendered in this process."""
    with CHART_CACHE_LOCK:
        cached = CHART_BUNDLE_CACHE.get(key)
        if cached is not None:
            CHART_BUNDLE_CACHE.move_to_end(key)
        return cached


def store_cached_chart_bundle(key: tuple[object, ...], bundle: tuple[bytes, bytes]) -> None:
    """Store rendered `(apng_bytes, svg_bytes)` for `key` in the bounded in-memory LRU cache."""
    with CHART_CACHE_LOCK:
        CHART_BUNDLE_CACHE[key] = bundle
        CHART_BUNDLE_CACHE.move_to_end(key)
        while len(CHART_BUNDLE_CACHE) > MAX_CACHED_CHART_BUNDLES:
            CHART_BUNDLE_CACHE.popitem(last=False)


CHART_MANIFEST_FILENAME = ".chart-manifest.json"


def chart_cache_key_digest(key: tuple[object, ...]) -> str:
    """Return a compact 128-bit digest identifying all visual inputs in `key`."""
    return hashlib.blake2b(repr(key).encode("utf-8"), digest_size=16).hexdigest()


def read_disk_chart_manifest(directory: Path) -> dict[str, str]:
    """Read `<directory>/.chart-manifest.json`, returning `{png_filename: digest}`."""
    manifest_path = directory / CHART_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return {
                str(k): str(v)
                for k, v in parsed.items()
                if isinstance(k, str) and isinstance(v, str)
            }
    return {}


def lookup_disk_chart_bundle(
    cache_dir: Path,
    png_name: str,
    expected_digest: str,
    *,
    write_svg: bool,
) -> tuple[bytes, bytes] | None:
    """Load `(png_bytes, svg_bytes)` from `cache_dir` when `.chart-manifest.json` matches `expected_digest`."""
    if read_disk_chart_manifest(cache_dir).get(png_name) != expected_digest:
        return None
    png_file = cache_dir / png_name
    svg_file = png_file.with_suffix(".svg")
    if not png_file.is_file() or (write_svg and not svg_file.is_file()):
        return None
    with suppress(OSError):
        return png_file.read_bytes(), (svg_file.read_bytes() if write_svg else b"")
    return None


def record_disk_chart_digests(
    staging_dir: Path,
    fallback_dir: Path,
    updates: dict[str, str],
) -> None:
    """Persist live `{png_filename: digest}` entries into `<staging_dir>/.chart-manifest.json`."""
    with CHART_CACHE_LOCK:
        merged = (
            read_disk_chart_manifest(fallback_dir)
            if staging_dir == fallback_dir
            else read_disk_chart_manifest(staging_dir)
        )
        merged.update(updates)
        live = {name: digest for name, digest in merged.items() if (staging_dir / name).is_file()}
        with suppress(OSError):
            write_private_text(
                staging_dir / CHART_MANIFEST_FILENAME,
                json.dumps(live, sort_keys=True) + "\n",
            )
