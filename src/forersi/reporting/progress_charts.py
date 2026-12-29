# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib milestone and search-trajectory dynamic SVG + high-DPI PNG figures.

Produces paired figures (`.svg` vector animation + `.png` 240-DPI static high-DPI image) per
comparable `(condition, metric, unit, direction)` series across `raw`, `gain_pct`, and `multiple`
Y-axis modes on open editorial axes with luminous sapphire-cyan vertical gradient fills and
synchronized external reference lines:
  1. `<stem>-milestones.{png,svg}` (`<stem>-time-milestones.{png,svg}`) — Monotonic milestone
     curve with mode-aligned Y-values, top-right borderless legend, crowned peak record beacon,
     gliding photonic comet, and two-tier score + node callouts.
  2. `<stem>-search.{png,svg}`     (`<stem>-step-search.{png,svg}`)     — Candidate trial scatter
     with Pareto step-frontier, top-right borderless legend, crowned peak record beacon, gliding
     photonic comet, and collision-free frontier callouts.
"""

from __future__ import annotations

import io
import logging
import math
import os
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from loguru import logger

from forersi.utils.math_text import contains_cjk

from . import BASELINE_ID, MeasuredBaseline, Observation
from .activity_lanes_plot import (
    create_chart_axes,
    draw_frontier_drop_guides,
    fit_chart_gutters,
    render_activity_lanes_panel,
)
from .chart_animation import enrich_animated_svg
from .chart_cache import (
    build_chart_pair_keys,
    chart_cache_key_digest,
    is_target_chart_pair_on_disk_fresh,
    lookup_cached_chart_bundle,
    lookup_disk_chart_bundle,
    read_disk_chart_manifest,
    record_disk_chart_digests,
    store_cached_chart_bundle,
    write_chart_bundle,
)
from .chart_callouts import (
    place_milestone_callouts,
    place_search_callouts,
    select_milestone_callout_indices,
    select_search_callout_indices,
)
from .chart_layout import (
    CONTINUOUS_X_AXES,
    FONT_SEMIBOLD,
    VALID_DOT,
    ChartScale,
    ChartSessionMeta,
    ChartXAxis,
    ChartYMode,
    ResolvedXAxis,
    axis_chart_palette,
    build_chart_scale,
    clip_by_visual_units,
    compute_search_frontier,
    format_plain_axis_number,
    has_meaningful_time_axis,
    infer_fallback_meta,
    resolve_effective_y_mode,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
    visual_text_units,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

type VisibleReference = tuple[str, float, float]

__all__ = [
    "are_cached_progress_charts_fresh",
    "render_alternate_axis_charts",
    "render_progress_charts",
]

_PEAK_RING_CYAN = "#0ea5e9"
_BASELINE_CORAL = "#e05263"
_CHART_RENDER_LOCK = threading.Lock()
_FONT_SUFFIXES = frozenset({".ttf", ".otf", ".ttc"})
_CJK_PROBE_CHARS = "中文基线最优实验"
_LATIN_PROBE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-+%"
_PLACEHOLDER_FONT_FAMILY_SUBSTRINGS: tuple[str, ...] = (
    "last resort",
    "lastresort",
    "adobe blank",
    "notdef",
)
_PREFERRED_CJK_SANS_FONTS: tuple[str, ...] = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "Source Han Sans CN",
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK TC",
    "Noto Sans CJK JP",
    "Heiti SC",
    "STHeiti",
    "SimHei",
    "Arial Unicode MS",
    "Droid Sans Fallback",
)
_PREFERRED_LATIN_SANS_FONTS: tuple[str, ...] = (
    "DejaVu Sans",
    "Helvetica Neue",
    "Helvetica",
    "Liberation Sans",
    "Arial",
)
_SVG_WEB_SANS_FALLBACKS: tuple[str, ...] = (
    "Noto Sans CJK SC",
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
)
_RESOLVED_LATIN_FONTS: tuple[list[str], list[str]] | None = None
_RESOLVED_CJK_FONTS: tuple[list[str], list[str], bool] | None = None
_WARNED_MISSING_CJK_FONT = False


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
    y_mode: ChartYMode = "raw",
    only_kind: Literal["milestones", "search"] | None = None,
    write_svg: bool = True,
    animate: bool = True,
    dpi: int = 240,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
    cache_directory: Path | None = None,
) -> tuple[str, str]:
    """Render `<stem>-milestones.{png,svg}` and `<stem>-search.{png,svg}` into `directory`.

    Called by `reporting.task_report.render_comparisons` (`animate=True`, `dpi=240`, `y_mode="raw"`)
    and `ProgressChartsView` (`animate=False` single-frame static PNG across `raw`, `gain_pct`, and
    `multiple` Y-axis modes). Supports `x_axis="auto"` (`step` milestones + `time` search when
    timestamps exist) and explicit `time`, `step`, `cost`, `calls`, `tokens`, and `compute` X-axes.

    Chart rendering & caching flow:
        resolve effective Y-mode & quantized cache keys --> check in-memory LRU & `.chart-manifest.json`
            --> [cache miss] acquire `_CHART_RENDER_LOCK` & configure Matplotlib Agg canvas
                --> transform series & reference lines via `ChartScale`
                --> draw backdrop + frontier/scatter/callout artists
                --> capture static PNG & raw SVG buffers and clear Figure inside lock
            --> enrich animated SVG outside lock --> atomically write PNG/SVG & manifest
    """
    effective_meta = meta or infer_fallback_meta(title, observations)
    has_time = has_meaningful_time_axis(observations, baseline, effective_meta)
    if x_axis == "auto":
        milestones_axis: ResolvedXAxis = "step"
        search_axis: ResolvedXAxis = "time" if has_time else "step"
    else:
        milestones_axis = x_axis
        search_axis = x_axis

    return _render_chart_pair(
        directory,
        milestones_name=f"{stem}-milestones.png",
        search_name=f"{stem}-search.png",
        milestones_axis=milestones_axis,
        search_axis=search_axis,
        y_mode=y_mode,
        only_kind=only_kind,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
        write_svg=write_svg,
        animate=animate,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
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
    y_mode: ChartYMode = "raw",
    write_svg: bool = True,
    cache_directory: Path | None = None,
) -> tuple[str, str] | None:
    """Render `<stem>-time-milestones.{png,svg}` and `<stem>-step-search.{png,svg}` when timing exists."""
    effective_meta = meta or infer_fallback_meta(title, observations)
    if not has_meaningful_time_axis(observations, baseline, effective_meta):
        return None

    return _render_chart_pair(
        directory,
        milestones_name=f"{stem}-time-milestones.png",
        search_name=f"{stem}-step-search.png",
        milestones_axis="time",
        search_axis="step",
        y_mode=y_mode,
        only_kind=None,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
        write_svg=write_svg,
        cache_directory=cache_directory,
    )


def are_cached_progress_charts_fresh(
    cache_directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    *,
    meta: ChartSessionMeta | None = None,
    x_axis: ResolvedXAxis,
    y_mode: ChartYMode = "raw",
    only_kind: Literal["milestones", "search"] | None = None,
    dpi: int,
    wide_layout: bool = True,
    viewport_aspect: float | None = None,
) -> tuple[Path | None, Path | None, bool]:
    """Check whether cached PNGs in `cache_directory` match `.chart-manifest.json`."""
    milestones_name = f"{stem}-milestones.png"
    search_name = f"{stem}-search.png"
    milestones_path = cache_directory / milestones_name
    search_path = cache_directory / search_name
    has_m = milestones_path.is_file() and milestones_path.stat().st_size > 0
    has_s = search_path.is_file() and search_path.stat().st_size > 0

    effective_meta = meta or infer_fallback_meta(title, observations)
    effective_y_mode = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    _, m_key, s_key = build_chart_pair_keys(
        milestones_stem=milestones_path.stem,
        search_stem=search_path.stem,
        milestones_axis=x_axis,
        search_axis=x_axis,
        y_mode=effective_y_mode,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
        write_svg=False,
        animate=False,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    manifest = read_disk_chart_manifest(cache_directory)
    m_fresh = has_m and manifest.get(milestones_name) == chart_cache_key_digest(m_key)
    s_fresh = has_s and manifest.get(search_name) == chart_cache_key_digest(s_key)
    if only_kind == "milestones":
        fresh = m_fresh
    elif only_kind == "search":
        fresh = s_fresh
    else:
        fresh = m_fresh and s_fresh
    return (
        milestones_path if m_fresh else (milestones_path if has_m else None),
        search_path if s_fresh else (search_path if has_s else None),
        not fresh,
    )


def _render_chart_pair(
    directory: Path,
    *,
    milestones_name: str,
    search_name: str,
    milestones_axis: ResolvedXAxis,
    search_axis: ResolvedXAxis,
    y_mode: ChartYMode,
    only_kind: Literal["milestones", "search"] | None,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    write_svg: bool = True,
    animate: bool = True,
    dpi: int = 240,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
    cache_directory: Path | None = None,
) -> tuple[str, str]:
    """Render or serve from LRU/disk cache one `(milestones, search)` PNG + optional SVG pair."""
    milestones_path = directory / milestones_name
    search_path = directory / search_name
    effective_y_mode = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    render_meta, milestones_key, search_key = build_chart_pair_keys(
        milestones_stem=milestones_path.stem,
        search_stem=search_path.stem,
        milestones_axis=milestones_axis,
        search_axis=search_axis,
        y_mode=effective_y_mode,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=meta,
        write_svg=write_svg,
        animate=animate,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )

    disk_cache_dir = cache_directory if cache_directory is not None else directory
    milestones_digest = chart_cache_key_digest(milestones_key)
    search_digest = chart_cache_key_digest(search_key)
    want_milestones = only_kind in (None, "milestones")
    want_search = only_kind in (None, "search")

    if disk_cache_dir == directory and is_target_chart_pair_on_disk_fresh(
        directory,
        milestones_name=milestones_name if want_milestones else None,
        milestones_digest=milestones_digest,
        search_name=search_name if want_search else None,
        search_digest=search_digest,
        write_svg=write_svg,
    ):
        return milestones_name, search_name

    cached_milestones: tuple[bytes, bytes] | None = None
    cached_search: tuple[bytes, bytes] | None = None
    if want_milestones:
        cached_milestones = lookup_cached_chart_bundle(milestones_key)
        if cached_milestones is None:
            cached_milestones = lookup_disk_chart_bundle(
                disk_cache_dir, milestones_name, milestones_digest, write_svg=write_svg
            )
            if cached_milestones is not None:
                store_cached_chart_bundle(milestones_key, cached_milestones)
    if want_search:
        cached_search = lookup_cached_chart_bundle(search_key)
        if cached_search is None:
            cached_search = lookup_disk_chart_bundle(
                disk_cache_dir, search_name, search_digest, write_svg=write_svg
            )
            if cached_search is not None:
                store_cached_chart_bundle(search_key, cached_search)

    m_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    s_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    if (want_milestones and cached_milestones is None) or (want_search and cached_search is None):
        from matplotlib import rc_context

        with _CHART_RENDER_LOCK:
            if want_milestones and cached_milestones is None:
                cached_milestones = lookup_cached_chart_bundle(
                    milestones_key
                ) or lookup_disk_chart_bundle(
                    disk_cache_dir, milestones_name, milestones_digest, write_svg=write_svg
                )
                if cached_milestones is not None:
                    store_cached_chart_bundle(milestones_key, cached_milestones)
            if want_search and cached_search is None:
                cached_search = lookup_cached_chart_bundle(search_key) or lookup_disk_chart_bundle(
                    disk_cache_dir, search_name, search_digest, write_svg=write_svg
                )
                if cached_search is not None:
                    store_cached_chart_bundle(search_key, cached_search)

            need_m = want_milestones and cached_milestones is None
            need_s = want_search and cached_search is None
            if need_m or need_s:
                needs_cjk = _chart_requires_cjk_fonts(title, render_meta, observations)
                font_families, svg_sans_stack, has_cjk_font = _resolve_chart_fonts(
                    needs_cjk=needs_cjk
                )
                global _WARNED_MISSING_CJK_FONT
                if needs_cjk and not has_cjk_font and not _WARNED_MISSING_CJK_FONT:
                    _WARNED_MISSING_CJK_FONT = True
                    logger.warning(
                        "No CJK-capable font was found in Matplotlib or user/XDG font directories; "
                        "Chinese labels in progress charts may show missing-glyph boxes until a "
                        "CJK sans-serif font (such as Noto Sans CJK SC) is installed."
                    )
                scale = build_chart_scale(
                    direction,
                    baseline,
                    render_meta,
                    y_mode=effective_y_mode,
                    observations=observations,
                )
                with (
                    rc_context(
                        {
                            "font.family": font_families,
                            "font.sans-serif": svg_sans_stack,
                            "axes.unicode_minus": False,
                            "mathtext.fontset": "dejavusans",
                            "mathtext.default": "regular",
                            "svg.fonttype": "none",
                        }
                    ),
                    _filter_matplotlib_font_weight_logs(),
                ):
                    if need_m:
                        m_encoder = _render_milestones_chart(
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
                            wide_layout=wide_layout,
                            viewport_aspect=viewport_aspect,
                        )
                    if need_s:
                        s_encoder = _render_search_chart(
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
                            wide_layout=wide_layout,
                            viewport_aspect=viewport_aspect,
                        )

    digest_updates: dict[str, str] = {}
    for wanted, png_path, png_name, digest, cache_key, cached, encoder in (
        (
            want_milestones,
            milestones_path,
            milestones_name,
            milestones_digest,
            milestones_key,
            cached_milestones,
            m_encoder,
        ),
        (
            want_search,
            search_path,
            search_name,
            search_digest,
            search_key,
            cached_search,
            s_encoder,
        ),
    ):
        if not wanted:
            continue
        if cached is not None:
            bundle = cached
        else:
            assert encoder is not None
            bundle = encoder()
            store_cached_chart_bundle(cache_key, bundle)
        write_chart_bundle(png_path, png_path.with_suffix(".svg"), bundle, write_svg=write_svg)
        digest_updates[png_name] = digest

    if digest_updates:
        record_disk_chart_digests(directory, disk_cache_dir, digest_updates)
    return milestones_name, search_name


def _render_milestones_chart(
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
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render a static high-DPI PNG + optional animated SVG milestone curve."""
    _ = direction
    stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
    active_timeline = (
        meta.activity_timeline
        if (
            x_axis == "time"
            and stops
            and meta.activity_timeline is not None
            and meta.activity_timeline.has_lanes
        )
        else None
    )
    figure, canvas, axis, lanes_axis = create_chart_axes(
        meta,
        fallback_title,
        dpi=dpi,
        timeline=active_timeline,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    if not stops:
        _draw_empty_notice(
            axis,
            "暂无有效测量" if meta.is_zh else "No validated measurements yet",
        )
        return _export_static_chart_bundle(figure, canvas, write_svg=write_svg)

    plot_dir = scale.plot_direction
    ys = [stop.y for stop in stops]
    raw_vals = [stop.raw_value for stop in stops]
    y_min_data, y_max_data = min(ys), max(ys)
    visible_refs = _configure_y_axis_and_horizon_refs(
        axis,
        scale,
        meta,
        raw_values=raw_vals,
        data_min_y=y_min_data,
        min_y=y_min_data,
        max_y=y_max_data,
        top_pad_ratio=0.25,
        grid_zorder=0.6,
        draw_baseline=scale.baseline_y is not None,
        baseline_zorder=1.6,
    )

    is_continuous = x_axis in CONTINUOUS_X_AXES
    xs, end_x, x_label, unit_suffix = resolve_milestone_coordinates(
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

    node_pixels = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
    ]
    annotated_indices = select_milestone_callout_indices(node_pixels, ys, stops)
    _attach_series_legend(
        axis,
        has_baseline=scale.baseline_y is not None,
        has_best=True,
        best_has_markers=True,
        has_trials=False,
        is_zh=meta.is_zh,
    )

    if is_continuous:
        _configure_continuous_x_axis(axis, x_axis)
    else:
        tick_idx = list(range(len(stops))) if len(stops) <= 8 else sorted(annotated_indices)
        axis.set_xticks([xs[i] for i in tick_idx], [str(i) for i in tick_idx])
    _style_clean_axes(axis, x_label=None if lanes_axis is not None else x_label)

    peak_idx = (
        max(range(len(ys)), key=lambda i: ys[i])
        if plot_dir == "higher"
        else min(range(len(ys)), key=lambda i: ys[i])
    )
    time_divisor = {"h": 3600.0, "m": 60.0}.get(unit_suffix, 1.0)
    if lanes_axis is not None and active_timeline is not None:
        _configure_continuous_x_axis(lanes_axis, "time")
        render_activity_lanes_panel(
            lanes_axis,
            axis,
            active_timeline,
            divisor=time_divisor,
            x_left=x_left,
            x_right=x_right,
            x_label=x_label,
            is_zh=meta.is_zh,
        )
        draw_frontier_drop_guides(
            axis,
            lanes_axis,
            [(xs[i], ys[i]) for i in sorted(annotated_indices) if i > 0],
        )

    renderer, ref_line_ys, ref_boxes, drawn_refs = _capture_chart_backdrop(
        canvas,
        axis,
        visible_refs,
        scale=scale,
        x_left=x_left,
        x_right=x_right,
        lanes_axis=lanes_axis,
        curve_points=list(zip(xs, ys, strict=True)),
        reserve_right_summary_rail=bool(wide_layout and lanes_axis is not None),
    )
    if wide_layout and lanes_axis is not None and active_timeline is not None:
        _attach_score_right_summary_rail(
            axis,
            scale=scale,
            best_raw=stops[peak_idx].raw_value,
            best_id=stops[peak_idx].exploration_id,
            visible_refs=drawn_refs,
            valid_count=sum(
                1
                for r in observations
                if r.stage is None
                and r.measurement.status == "valid"
                and r.measurement.value is not None
            ),
            is_zh=meta.is_zh,
        )
        renderer = fit_chart_gutters(canvas, axis, lanes_axis)

    if len(xs) >= 2:
        fill_floor = scale.baseline_y if scale.baseline_y is not None else ys[0]
        fill_xs = [*xs, tail_end[0]] if tail_end is not None else list(xs)
        fill_ys = [*ys, tail_end[1]] if tail_end is not None else list(ys)
        _draw_gradient_area(
            axis,
            fill_xs,
            fill_ys,
            fill_floor=fill_floor,
            direction=plot_dir,
            step_post=False,
        )

    _draw_frontier_curve(axis, xs, ys, step_post=False, zorder_base=3.8)
    pal = axis_chart_palette(axis)
    if tail_end is not None:
        (tail_line,) = axis.plot(
            [xs[-1], tail_end[0]],
            [ys[-1], tail_end[1]],
            color=pal.curve_blue,
            lw=1.55,
            linestyle=(0, (4, 3)),
            alpha=0.48,
            zorder=3.7,
        )
        tail_line.set_gid("forersi-frontier-tail")

    _draw_frontier_nodes_and_peak(
        axis,
        xs,
        ys,
        annotated_indices=annotated_indices,
        peak_index=peak_idx,
        minor_size=28,
        zorder_base=5.0,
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
    callout_delays = _tag_callout_artists(axis, x_min=xs[0], x_max=xs[-1])
    return _finalize_kinetic_bundle(
        figure,
        canvas,
        axis,
        scope_key=scope_key,
        peak_data_pt=(xs[peak_idx], ys[peak_idx]),
        callout_delays=callout_delays,
        animate=animate,
        write_svg=write_svg,
    )


def _render_search_chart(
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
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render a static high-DPI PNG + optional animated SVG search trajectory figure."""
    from matplotlib.ticker import MaxNLocator

    valid_rows = [
        row
        for row in observations
        if row.measurement.status == "valid"
        and row.measurement.value is not None
        and scale.transform(row.measurement.value) is not None
    ]
    ref_numeric = [
        row
        for row in observations
        if row.measurement.status == "reference"
        and row.measurement.value is not None
        and scale.transform(row.measurement.value) is not None
    ]
    has_numeric = bool(valid_rows or ref_numeric or scale.baseline_y is not None)
    active_timeline = (
        meta.activity_timeline
        if (
            x_axis == "time"
            and has_numeric
            and meta.activity_timeline is not None
            and meta.activity_timeline.has_lanes
        )
        else None
    )
    figure, canvas, axis, lanes_axis = create_chart_axes(
        meta,
        fallback_title,
        dpi=dpi,
        timeline=active_timeline,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    if not has_numeric:
        _draw_empty_notice(
            axis,
            "暂无测量数据" if meta.is_zh else "No numeric measurements yet",
        )
        return _export_static_chart_bundle(figure, canvas, write_svg=write_svg)

    plot_dir = scale.plot_direction
    raw_values: list[float] = [
        float(row.measurement.value)
        for row in (*valid_rows, *ref_numeric)
        if row.measurement.value is not None
    ]
    if scale.baseline_raw is not None:
        raw_values.append(scale.baseline_raw)

    numeric_ys = [
        mapped
        for row in (*valid_rows, *ref_numeric)
        if (mapped := scale.transform(row.measurement.value)) is not None
    ]
    if scale.baseline_y is not None:
        numeric_ys.append(scale.baseline_y)

    data_max_y = max(numeric_ys)
    data_min_y = min(numeric_ys)
    if scale.baseline_y is not None and len(numeric_ys) >= 3:
        if plot_dir == "lower" and scale.baseline_y > 0:
            core_span = max(scale.baseline_y - data_min_y, abs(scale.baseline_y) * 0.12)
            max_y = min(data_max_y, scale.baseline_y + core_span * 0.18)
            min_y = data_min_y
        elif plot_dir == "higher":
            span_floor = (
                max(abs(data_max_y - 1.0) * 0.12, 0.04)
                if scale.y_mode == "multiple"
                else max(abs(data_max_y) * 0.12, 1.0)
            )
            core_span = max(data_max_y - scale.baseline_y, span_floor)
            min_y = max(data_min_y, scale.baseline_y - core_span * 0.18)
            max_y = data_max_y
        else:
            min_y, max_y = data_min_y, data_max_y
    else:
        min_y, max_y = data_min_y, data_max_y

    visible_refs = _configure_y_axis_and_horizon_refs(
        axis,
        scale,
        meta,
        raw_values=raw_values,
        data_min_y=data_min_y,
        min_y=min_y,
        max_y=max_y,
        top_pad_ratio=0.24,
        grid_zorder=0.5,
        draw_baseline=baseline is not None and scale.baseline_y is not None,
        baseline_zorder=2.0,
    )

    is_continuous = x_axis in CONTINUOUS_X_AXES
    x_by_row, baseline_x, end_x, x_label, unit_suffix = resolve_search_coordinates(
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
    x_left = min_x - x_left_pad
    axis.set_xlim(x_left, x_right)

    if is_continuous:
        _configure_continuous_x_axis(axis, x_axis)
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    _style_clean_axes(axis, x_label=None if lanes_axis is not None else x_label)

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
    trial_points = [
        (x_by_row[id(row)], mapped_y)
        for row in non_frontier_trials
        if (mapped_y := scale.transform(row.measurement.value)) is not None
    ]

    _attach_series_legend(
        axis,
        has_baseline=baseline is not None and scale.baseline_y is not None,
        has_best=len(step_xs) >= 2,
        best_has_markers=False,
        has_trials=bool(trial_points),
        is_zh=meta.is_zh,
    )

    time_divisor = {"h": 3600.0, "m": 60.0}.get(unit_suffix, 1.0)
    if lanes_axis is not None and active_timeline is not None:
        _configure_continuous_x_axis(lanes_axis, "time")
        render_activity_lanes_panel(
            lanes_axis,
            axis,
            active_timeline,
            divisor=time_divisor,
            x_left=x_left,
            x_right=x_right,
            x_label=x_label,
            is_zh=meta.is_zh,
        )

    renderer, ref_line_ys, ref_boxes, drawn_refs = _capture_chart_backdrop(
        canvas,
        axis,
        visible_refs,
        scale=scale,
        x_left=x_left,
        x_right=x_right,
        lanes_axis=lanes_axis,
        curve_points=list(zip(step_xs, step_ys, strict=True)),
        reserve_right_summary_rail=bool(wide_layout and lanes_axis is not None and frontier_steps),
    )
    if wide_layout and lanes_axis is not None and active_timeline is not None and frontier_steps:
        best_step = (
            max(frontier_steps, key=lambda s: s.y)
            if plot_dir == "higher"
            else min(frontier_steps, key=lambda s: s.y)
        )
        _attach_score_right_summary_rail(
            axis,
            scale=scale,
            best_raw=best_step.raw_value,
            best_id=best_step.exploration_id,
            visible_refs=drawn_refs,
            valid_count=len(valid_rows),
            is_zh=meta.is_zh,
        )
        renderer = fit_chart_gutters(canvas, axis, lanes_axis)

    if len(step_xs) >= 2:
        if scale.baseline_y is not None:
            _draw_gradient_area(
                axis,
                step_xs,
                step_ys,
                fill_floor=scale.baseline_y,
                direction=plot_dir,
                step_post=True,
            )
        _draw_frontier_curve(axis, step_xs, step_ys, step_post=True, zorder_base=4.2)

    pal = axis_chart_palette(axis)
    if trial_points:
        sc_trials = axis.scatter(
            [pt[0] for pt in trial_points],
            [pt[1] for pt in trial_points],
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
                s=44 if not all_jumps else 40,
                facecolor=pal.canvas_bg,
                edgecolor=pal.curve_blue,
                linewidth=1.65 if not all_jumps else 1.55,
                zorder=5.4,
            )
            sc_base.set_gid("forersi-nodes-base")
            if not all_jumps:
                peak_data_pt = (float(base_steps[0].x), float(base_steps[0].y))
                _draw_flat_baseline_badge(
                    axis,
                    x=float(base_steps[0].x),
                    y=float(base_steps[0].y),
                    raw_value=base_steps[0].raw_value,
                    scale=scale,
                    is_zh=meta.is_zh,
                )

        if all_jumps:
            peak_idx = (
                max(range(len(all_jumps)), key=lambda i: all_jumps[i].y)
                if plot_dir == "higher"
                else min(range(len(all_jumps)), key=lambda i: all_jumps[i].y)
            )
            peak_jump = all_jumps[peak_idx]
            peak_data_pt = (float(peak_jump.x), float(peak_jump.y))
            jump_pixels = [
                (float(px), float(py))
                for px, py in (axis.transData.transform((s.x, s.y)) for s in all_jumps)
            ]
            chosen_jump_idx = select_search_callout_indices(
                jump_pixels,
                all_jumps,
                baseline_y=scale.baseline_y,
            )
            if lanes_axis is not None:
                draw_frontier_drop_guides(
                    axis,
                    lanes_axis,
                    [(all_jumps[i].x, all_jumps[i].y) for i in sorted(chosen_jump_idx)],
                )
            _draw_frontier_nodes_and_peak(
                axis,
                [s.x for s in all_jumps],
                [s.y for s in all_jumps],
                annotated_indices=chosen_jump_idx,
                peak_index=peak_idx,
                minor_size=26,
                zorder_base=5.5,
            )

            extra_pts = [
                (float(px), float(py))
                for tx, ty in trial_points
                for px, py in (axis.transData.transform((tx, ty)),)
            ]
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
                annotated_indices=chosen_jump_idx,
            )

    x_lo_callout = step_xs[0] if step_xs else min_x
    x_hi_callout = step_xs[-1] if step_xs else plateau_end
    callout_delays = _tag_callout_artists(axis, x_min=x_lo_callout, x_max=x_hi_callout)

    return _finalize_kinetic_bundle(
        figure,
        canvas,
        axis,
        scope_key=scope_key,
        peak_data_pt=peak_data_pt,
        callout_delays=callout_delays,
        animate=animate,
        write_svg=write_svg,
    )


# ---------------------------------------------------------------------------
# Internal Matplotlib axis, reference-line, marker, gradient, and SVG helpers
# ---------------------------------------------------------------------------


def _configure_y_axis_and_horizon_refs(
    axis: Axes,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    raw_values: Sequence[float],
    data_min_y: float,
    min_y: float,
    max_y: float,
    top_pad_ratio: float,
    grid_zorder: float,
    draw_baseline: bool,
    baseline_zorder: float,
) -> list[VisibleReference]:
    """Configure Y bounds, tick formatter, grid, Y label, and baseline line; return visible refs."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    visible_refs = _filter_horizon_references(
        meta,
        scale=scale,
        raw_values=raw_values,
    )
    if visible_refs:
        ref_ys = [ry for _, _, ry in visible_refs]
        y_min_ext = min(min_y, *ref_ys)
        y_max_ext = max(max_y, *ref_ys)
    else:
        y_min_ext, y_max_ext = min_y, max_y

    floor_frac = 0.14 if top_pad_ratio >= 0.245 else 0.16
    raw_span = y_max_ext - y_min_ext
    if scale.y_mode == "multiple":
        min_span_floor = max(abs(y_max_ext - 1.0) * floor_frac, 0.04)
    elif scale.y_mode == "gain_pct":
        min_span_floor = max(abs(y_max_ext) * floor_frac, 0.8 if raw_span > 1e-6 else 2.0)
    else:
        min_span_floor = (
            max(abs(y_max_ext) * 0.06, 1e-6)
            if raw_span > 1e-9
            else max(abs(y_max_ext) * floor_frac, 1.0)
        )
    span = max(raw_span, min_span_floor)
    low_bound = y_min_ext - span * 0.12
    if scale.y_mode == "raw" and data_min_y >= 0.0 and low_bound < 0.0:
        low_bound = -span * 0.035 if y_min_ext < span * 0.055 else 0.0
    elif scale.y_mode == "multiple" and data_min_y >= 0.0 and low_bound < 0.0:
        low_bound = 0.0
    axis.set_ylim(low_bound, y_max_ext + span * top_pad_ratio)

    hide_neg_ticks = (
        (scale.y_mode == "raw" and data_min_y >= 0.0)
        or (scale.y_mode == "multiple" and data_min_y >= 0.0)
        or (scale.y_mode == "gain_pct" and min(data_min_y, y_min_ext) >= -1e-9)
    )
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_formatter(
        FuncFormatter(
            lambda val, _: "" if (hide_neg_ticks and val < -1e-9) else scale.format_tick(val)
        )
    )
    pal = axis_chart_palette(axis)
    axis.grid(
        which="major",
        axis="y",
        color=pal.grid,
        lw=0.85,
        linestyle="-",
        zorder=grid_zorder,
    )
    axis.set_ylabel(
        scale.y_label,
        fontsize=10.2,
        fontweight=FONT_SEMIBOLD,
        color=pal.ink_slate,
        labelpad=9,
    )
    if draw_baseline and scale.baseline_y is not None:
        base_line = axis.axhline(
            scale.baseline_y,
            color=_BASELINE_CORAL,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.82,
            zorder=baseline_zorder,
        )
        base_line.set_gid("forersi-baseline-line")
    return visible_refs


def _configure_continuous_x_axis(axis: Axes, x_axis: ResolvedXAxis) -> None:
    """Configure major locator and non-negative numeric tick formatter for a continuous X-axis."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    tick_steps = [1, 2, 3, 5, 10] if x_axis in ("time", "compute") else [1, 2, 2.5, 5, 10]
    axis.xaxis.set_major_locator(
        MaxNLocator(nbins=6, steps=tick_steps, integer=(x_axis == "calls"))
    )
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda val, _: "" if val < -1e-9 else format_plain_axis_number(val))
    )


def _attach_score_right_summary_rail(
    axis: Axes,
    *,
    scale: ChartScale,
    best_raw: float,
    best_id: str,
    visible_refs: Sequence[VisibleReference],
    valid_count: int,
    is_zh: bool,
) -> None:
    """Fill the upper-right gutter above `lanes_axis` with a mode-aligned key-metric summary rail."""
    pal = axis_chart_palette(axis)
    rows: list[tuple[str, str, str, int]] = []
    best_tag = f"#{best_id}" if best_id else ""
    best_lbl = f"最优 {best_tag}".strip() if is_zh else f"Best {best_tag}".strip()
    rows.append((best_lbl, scale.badge_text(best_raw), pal.curve_blue, FONT_SEMIBOLD))

    base_raw = scale.baseline_raw
    if scale.y_mode == "raw":
        if base_raw is not None and abs(base_raw) > 1e-12 and best_id != BASELINE_ID:
            gain_pct = (
                ((best_raw - base_raw) if scale.direction == "higher" else (base_raw - best_raw))
                / abs(base_raw)
                * 100.0
            )
            if abs(gain_pct) >= 0.05:
                sign = "+" if gain_pct > 0 else ""
                gain_col = "#16a34a" if gain_pct > 0 else pal.intervention_text
                rows.append(
                    (
                        "较基线" if is_zh else "vs #0",
                        f"{sign}{gain_pct:.1f}%",
                        gain_col,
                        FONT_SEMIBOLD,
                    )
                )
    else:
        raw_txt = scale.raw_badge_text(best_raw)
        if scale.unit.strip() == "%":
            raw_txt = f"{raw_txt}%"
        rows.append(
            (
                "原始值" if is_zh else "Raw",
                raw_txt,
                pal.ink_body,
                500,
            )
        )

    if visible_refs:
        strongest_ref_raw = (
            max(visible_refs, key=lambda item: item[2])[1]
            if scale.plot_direction == "higher"
            else min(visible_refs, key=lambda item: item[2])[1]
        )
        rows.append(
            (
                "参考线" if is_zh else "Target",
                scale.badge_text(strongest_ref_raw),
                pal.ref_text,
                500,
            )
        )

    if base_raw is not None:
        base_display = (
            f"{scale.badge_text(base_raw)} ({scale.raw_badge_text(base_raw)})"
            if scale.y_mode in ("gain_pct", "multiple")
            else scale.badge_text(base_raw)
        )
        if len(base_display) > 13:
            base_display = scale.badge_text(base_raw)
        rows.append(
            (
                "基线 #0" if is_zh else "Base #0",
                base_display,
                pal.ink_secondary,
                400,
            )
        )

    if valid_count > 0:
        rows.append(
            (
                "有效点" if is_zh else "Valid",
                f"{valid_count}",
                pal.ink_muted,
                400,
            )
        )

    # Stage: pack rows at a typographic line pitch from the top, matching the lane rows below.
    n = len(rows)
    top_y = 0.88
    axis_height_in = max(1e-6, float(axis.bbox.height) / max(1.0, float(axis.figure.dpi)))
    line_pitch = (8.45 * 2.2 / 72.0) / axis_height_in
    step_y = min(line_pitch, 0.74 / max(1, n - 1)) if n > 1 else 0.0
    for idx, (lbl, val_txt, col, weight) in enumerate(rows):
        ry = top_y - idx * step_y
        lbl_artist = axis.text(
            1.004,
            ry,
            lbl,
            transform=axis.transAxes,
            ha="left",
            va="center",
            fontsize=8.35,
            fontweight=500 if weight >= FONT_SEMIBOLD else 400,
            color=pal.ink_secondary if weight < FONT_SEMIBOLD else col,
            clip_on=False,
            zorder=4.5,
        )
        lbl_artist.set_gid(f"forersi-score-rail-lbl-{idx}")
        val_artist = axis.text(
            1.245,
            ry,
            val_txt,
            transform=axis.transAxes,
            ha="right",
            va="center",
            fontsize=8.45,
            fontweight=weight,
            color=col,
            clip_on=False,
            zorder=4.5,
        )
        val_artist.set_gid(f"forersi-score-rail-val-{idx}")


def _capture_chart_backdrop(
    canvas: FigureCanvasAgg,
    axis: Axes,
    visible_refs: Sequence[VisibleReference],
    *,
    scale: ChartScale,
    x_left: float,
    x_right: float,
    lanes_axis: Axes | None = None,
    curve_points: Sequence[tuple[float, float]] = (),
    reserve_right_summary_rail: bool = False,
) -> tuple[RendererBase, list[float], list[Bbox], list[VisibleReference]]:
    """Fit gutters, draw external reference lines, and return `(renderer, ref_ys, ref_boxes, drawn_refs)`."""
    _ = reserve_right_summary_rail
    renderer = fit_chart_gutters(canvas, axis, lanes_axis)
    ref_line_ys, ref_boxes, drawn_refs = _draw_external_reference_lines(
        axis,
        renderer,
        visible_refs,
        scale=scale,
        x_left=x_left,
        x_right=x_right,
        curve_points=curve_points,
    )
    if ref_line_ys:
        canvas.draw()
        renderer = canvas.get_renderer()
    return renderer, ref_line_ys, ref_boxes, drawn_refs


def _draw_frontier_nodes_and_peak(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    annotated_indices: set[int],
    peak_index: int,
    minor_size: float,
    zorder_base: float,
) -> None:
    """Render minor nodes, annotated major nodes, and crowned peak beacon onto `axis`."""
    pal = axis_chart_palette(axis)
    minor_idx = [i for i in range(len(xs)) if i not in annotated_indices and i != peak_index]
    major_idx = [i for i in range(len(xs)) if i in annotated_indices and i != peak_index]
    if minor_idx:
        sc_minor = axis.scatter(
            [xs[i] for i in minor_idx],
            [ys[i] for i in minor_idx],
            s=minor_size,
            marker="o",
            facecolor=pal.curve_blue,
            edgecolor=pal.canvas_bg,
            linewidth=1.0,
            zorder=zorder_base,
        )
        sc_minor.set_gid("forersi-nodes-minor")
    if major_idx:
        sc_major = axis.scatter(
            [xs[i] for i in major_idx],
            [ys[i] for i in major_idx],
            s=50,
            marker="o",
            facecolor=pal.curve_blue,
            edgecolor=pal.canvas_bg,
            linewidth=1.5,
            zorder=zorder_base + 0.15,
        )
        sc_major.set_gid("forersi-nodes-major")

    peak_halo = axis.scatter(
        [xs[peak_index]],
        [ys[peak_index]],
        s=175,
        marker="o",
        facecolor=(56 / 255.0, 189 / 255.0, 248 / 255.0, 0.22),
        edgecolor=_PEAK_RING_CYAN,
        linewidth=1.15,
        zorder=zorder_base + 0.25,
    )
    peak_halo.set_gid("forersi-peak-halo")
    peak_core = axis.scatter(
        [xs[peak_index]],
        [ys[peak_index]],
        s=66,
        marker="o",
        facecolor=pal.curve_blue,
        edgecolor=pal.canvas_bg,
        linewidth=1.85,
        zorder=zorder_base + 0.35,
    )
    peak_core.set_gid("forersi-peak-node")


def _export_static_chart_bundle(
    figure: Figure,
    canvas: FigureCanvasAgg,
    *,
    write_svg: bool,
) -> Callable[[], tuple[bytes, bytes]]:
    """Export single-frame static PNG + optional SVG bytes and clear `figure` inside the render lock."""
    png_buf = io.BytesIO()
    canvas.print_png(png_buf)
    svg_bytes = b""
    if write_svg:
        svg_buf = io.StringIO()
        figure.savefig(svg_buf, format="svg")
        svg_bytes = svg_buf.getvalue().encode("utf-8")
    figure.clear()
    bundle = (png_buf.getvalue(), svg_bytes)
    return lambda: bundle


def _finalize_kinetic_bundle(
    figure: Figure,
    canvas: FigureCanvasAgg,
    axis: Axes,
    *,
    scope_key: str,
    peak_data_pt: tuple[float, float] | None,
    callout_delays: dict[str, float],
    animate: bool = True,
    write_svg: bool = True,
) -> Callable[[], tuple[bytes, bytes]]:
    """Capture static PNG + raw SVG buffers under lock and return a GIL-releasing SVG enrichment closure."""
    if not animate or not write_svg:
        return _export_static_chart_bundle(figure, canvas, write_svg=write_svg)

    png_buf = io.BytesIO()
    canvas.print_png(png_buf)
    static_png = png_buf.getvalue()
    fig_h = float(figure.bbox.height)
    px_to_pt = 72.0 / float(figure.dpi)

    peak_svg_pt: tuple[float, float] | None = None
    if peak_data_pt is not None:
        p_px, p_py_mpl = axis.transData.transform(peak_data_pt)
        img_y = float(fig_h - p_py_mpl)
        peak_svg_pt = (float(p_px) * px_to_pt, img_y * px_to_pt)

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
        return static_png, animated_svg

    return encode_outside_lock


def _tag_callout_artists(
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


def _filter_horizon_references(
    meta: ChartSessionMeta,
    *,
    scale: ChartScale,
    raw_values: Sequence[float],
) -> list[VisibleReference]:
    """Filter external reference lines in physical space and transform them into `scale`'s Y space."""
    if not meta.reference_lines or not raw_values:
        return []
    raw_min = min(raw_values)
    raw_max = max(raw_values)
    raw_span = max(raw_max - raw_min, max(abs(raw_max) * 0.15, 1.0))
    kept: list[VisibleReference] = []
    for label, raw_val in meta.reference_lines:
        if not math.isfinite(raw_val):
            continue
        if scale.direction == "higher":
            upper_horizon = max(raw_max * 2.45, raw_max + raw_span * 0.90)
            lower_horizon = raw_min - raw_span * 0.50
        else:
            upper_horizon = raw_max + raw_span * 0.50
            lower_horizon = (
                min(raw_min / 2.45, raw_min - raw_span * 0.90)
                if raw_min > 0
                else (raw_min - raw_span * 0.90)
            )
        if lower_horizon <= raw_val <= upper_horizon:
            mapped_y = scale.transform(raw_val)
            if mapped_y is not None:
                kept.append((label, float(raw_val), mapped_y))
    return kept


def _draw_external_reference_lines(
    axis: Axes,
    renderer: RendererBase,
    visible_refs: Sequence[VisibleReference],
    *,
    scale: ChartScale,
    x_left: float,
    x_right: float,
    curve_points: Sequence[tuple[float, float]] = (),
) -> tuple[list[float], list[Bbox], list[VisibleReference]]:
    """Draw up to 3 pixel-spaced external reference dashed lines anchored on the less-crowded side."""
    if not visible_refs:
        return [], [], []

    import matplotlib.patheffects as pe

    pal = axis_chart_palette(axis)
    halo = [pe.withStroke(linewidth=2.8, foreground=pal.canvas_bg, alpha=0.94)]
    ranked = sorted(
        visible_refs,
        key=lambda item: item[2],
        reverse=(scale.plot_direction == "higher"),
    )
    base_py = (
        float(axis.transData.transform((x_left, scale.baseline_y))[1])
        if scale.baseline_y is not None
        else None
    )
    pt_to_px = float(axis.figure.dpi) / 72.0
    min_base_gap_px = max(14.0, 12.5 * pt_to_px)
    min_ref_gap_px = max(28.0, 16.5 * pt_to_px)
    chosen_ys_px: list[float] = []
    label_boxes: list[Bbox] = []
    drawn_refs: list[VisibleReference] = []
    x_mid = 0.5 * (x_left + x_right)
    right_label_x = x_right - (x_right - x_left) * 0.010
    left_label_x = x_left + (x_right - x_left) * 0.012
    curve_px_pts = [
        (float(px), float(py)) for px, py in (axis.transData.transform(pt) for pt in curve_points)
    ]
    mid_px_x = float(axis.transData.transform((x_mid, 0.0))[0])

    fig_w_in = float(axis.figure.bbox.width) / max(1.0, float(axis.figure.dpi))
    max_ref_units = 46.0 if fig_w_in >= 11.0 else 34.0
    for label, raw_val, ref_y in ranked:
        if len(chosen_ys_px) >= 3:
            break
        py = float(axis.transData.transform((x_left, ref_y))[1])
        if base_py is not None and abs(py - base_py) < min_base_gap_px:
            continue
        if any(abs(py - prev_py) < min_ref_gap_px for prev_py in chosen_ys_px):
            continue

        axis.axhline(
            ref_y,
            color=pal.ref_indigo,
            lw=1.1,
            linestyle=(0, (4, 2.5)),
            alpha=0.72,
            zorder=1.95,
        )
        short_lbl = _format_reference_landmark_label(label, max_units=max_ref_units)
        place_left = False
        if len(curve_px_pts) >= 2:
            right_clearance = min(
                (abs(cpy - py) for cpx, cpy in curve_px_pts if cpx >= mid_px_x),
                default=9999.0,
            )
            left_clearance = min(
                (abs(cpy - py) for cpx, cpy in curve_px_pts if cpx <= mid_px_x),
                default=9999.0,
            )
            if right_clearance < (26.0 * pt_to_px) and left_clearance > right_clearance + (
                12.0 * pt_to_px
            ):
                place_left = True
        txt = axis.annotate(
            f"{short_lbl}  {scale.badge_text(raw_val)}",
            xy=(left_label_x if place_left else right_label_x, ref_y),
            xytext=(0.0, 2.5),
            textcoords="offset points",
            ha="left" if place_left else "right",
            va="bottom",
            fontsize=8.1,
            fontweight=500,
            color=pal.ref_text,
            path_effects=halo,
            zorder=5.8,
        )
        chosen_ys_px.append(py)
        label_boxes.append(txt.get_window_extent(renderer).expanded(1.06, 1.14))
        drawn_refs.append((label, raw_val, ref_y))

    return chosen_ys_px, label_boxes, drawn_refs


def _format_reference_landmark_label(label: str, *, max_units: float) -> str:
    """Keep external reference landmark titles intact, trimming trailing qualifiers cleanly only when oversized."""
    cleaned = " ".join(label.strip().split())
    if visual_text_units(cleaned) <= max_units:
        return cleaned
    for open_ch, close_ch in ((" (", ")"), ("（", "）")):
        idx = cleaned.rfind(open_ch)
        if idx > 0 and cleaned.endswith(close_ch):
            stem = cleaned[:idx].strip()
            if 6.0 <= visual_text_units(stem) <= max_units:
                return stem
    return clip_by_visual_units(cleaned, max_units)


def _draw_flat_baseline_badge(
    axis: Axes,
    *,
    x: float,
    y: float,
    raw_value: float,
    scale: ChartScale,
    is_zh: bool,
) -> None:
    """Label the `#0` anchor point with its exact score when no post-`#0` jump has landed yet."""
    import matplotlib.patheffects as pe

    pal = axis_chart_palette(axis)
    halo = [pe.withStroke(linewidth=3.0, foreground=pal.canvas_bg, alpha=0.95)]
    note = "基线 #0" if is_zh else "Baseline #0"
    badge = f"{scale.badge_text(raw_value)}  {note}"
    txt = axis.annotate(
        badge,
        xy=(x, y),
        xytext=(6.0, 8.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.6,
        fontweight=FONT_SEMIBOLD,
        color=pal.curve_blue,
        path_effects=halo,
        zorder=5.9,
    )
    txt.set_gid("forersi-callout-0")


def _draw_frontier_curve(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    step_post: bool,
    zorder_base: float,
) -> None:
    """Plot the paired cyan glow + sapphire frontier curve (`forersi-frontier-{glow,curve}`)."""
    pal = axis_chart_palette(axis)
    if step_post:
        (glow_line,) = axis.step(
            xs, ys, where="post", color=pal.curve_glow, lw=6.2, alpha=0.22, zorder=zorder_base
        )
        (curve_line,) = axis.step(
            xs, ys, where="post", color=pal.curve_blue, lw=2.45, zorder=zorder_base + 0.3
        )
    else:
        (glow_line,) = axis.plot(
            xs,
            ys,
            color=pal.curve_glow,
            lw=6.2,
            alpha=0.22,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder_base,
        )
        (curve_line,) = axis.plot(
            xs,
            ys,
            color=pal.curve_blue,
            lw=2.45,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder_base + 0.3,
        )
    glow_line.set_gid("forersi-frontier-glow")
    curve_line.set_gid("forersi-frontier-curve")


def _attach_series_legend(
    axis: Axes,
    *,
    has_baseline: bool,
    has_best: bool,
    best_has_markers: bool,
    has_trials: bool,
    is_zh: bool,
) -> None:
    """Attach a borderless horizontal legend right-aligned on the title band."""
    from matplotlib.lines import Line2D

    pal = axis_chart_palette(axis)
    handles: list[Artist] = []
    labels: list[str] = []
    if has_baseline:
        handles.append(Line2D([0], [0], color=_BASELINE_CORAL, lw=1.3, linestyle=(0, (5, 3))))
        labels.append("基线" if is_zh else "Baseline")
    if has_best:
        if best_has_markers:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=pal.curve_blue,
                    lw=2.3,
                    marker="o",
                    markersize=5.2,
                    markerfacecolor=pal.curve_blue,
                    markeredgecolor=pal.canvas_bg,
                    markeredgewidth=1.0,
                )
            )
        else:
            handles.append(Line2D([0], [0], color=pal.curve_blue, lw=2.3))
        labels.append("当前最优" if is_zh else "Best")
    if has_trials:
        handles.append(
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
        labels.append("实验点" if is_zh else "Trials")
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
        labelcolor=pal.ink_secondary,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.25,
        borderaxespad=0.0,
    )
    legend.set_zorder(6.0)


def _draw_gradient_area(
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
    rgba[:, 0, 0] = np.round(22.0 * (1.0 - 0.35 * ramp) + 14.0 * (0.35 * ramp)).astype(np.uint8)
    rgba[:, 0, 1] = np.round(104.0 * (1.0 - 0.55 * ramp) + 165.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 2] = np.round(220.0 * (1.0 - 0.55 * ramp) + 233.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 3] = np.round(alphas * 255.0).astype(np.uint8)

    xlim_saved = axis.get_xlim()
    ylim_saved = axis.get_ylim()
    # Invariant: `interpolation="none"` enables Matplotlib's native unsampled SVG path so
    # `backend_svg` embeds the 144x1 gradient strip directly instead of resampling a 240-DPI bitmap.
    img = axis.imshow(
        rgba,
        extent=(x0, x1, y0, y1),
        origin="lower",
        aspect="auto",
        interpolation="none",
        zorder=1.8,
    )
    img.set_gid("forersi-gradient-area")
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none")
    axis.add_patch(clip_poly)
    img.set_clip_path(clip_poly)
    axis.set_xlim(xlim_saved)
    axis.set_ylim(ylim_saved)


def _style_clean_axes(axis: Axes, *, x_label: str | None = None) -> None:
    """Apply modern open editorial frame (bottom spine + horizontal grid, zero Y-tick stubs)."""
    pal = axis_chart_palette(axis)
    if x_label is not None:
        axis.set_xlabel(
            x_label,
            fontsize=10.2,
            fontweight=FONT_SEMIBOLD,
            color=pal.ink_slate,
            labelpad=8,
        )
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(pal.spine)
    axis.spines["bottom"].set_linewidth(1.05)
    axis.tick_params(
        axis="y",
        which="major",
        length=0,
        labelsize=9.3,
        labelcolor=pal.ink_secondary,
        pad=7,
    )
    axis.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.2,
        width=0.95,
        color=pal.spine,
        labelsize=9.3,
        labelcolor=pal.ink_body,
        pad=5,
    )


def _draw_empty_notice(axis: Axes, message: str) -> None:
    """Render a centered empty-state message when a series has no numeric data yet."""
    pal = axis_chart_palette(axis)
    axis.set_xticks([])
    axis.set_yticks([])
    _style_clean_axes(axis)
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        color=pal.ink_muted,
    )


class _FontWeightFallbackLogFilter(logging.Filter):
    """Drop benign Matplotlib font-weight rounding notices without hiding missing-glyph warnings."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "Failed to find font weight" not in record.getMessage()


@contextmanager
def _filter_matplotlib_font_weight_logs() -> Generator[None]:
    """Attach a narrow `logging.Filter` for weight-fallback spam while preserving missing-glyph alerts."""
    fm_logger = logging.getLogger("matplotlib.font_manager")
    weight_filter = _FontWeightFallbackLogFilter()
    fm_logger.addFilter(weight_filter)
    try:
        yield
    finally:
        fm_logger.removeFilter(weight_filter)


def _chart_requires_cjk_fonts(
    title: str,
    meta: ChartSessionMeta,
    observations: Sequence[Observation],
) -> bool:
    """Return `True` when this chart carries Chinese/CJK labels requiring CJK font discovery."""
    if meta.is_zh:
        return True
    for text in (title, meta.condition, meta.metric, meta.unit, meta.baseline_name):
        if text and contains_cjk(text):
            return True
    if any(contains_cjk(label) for label, _ in meta.reference_lines):
        return True
    if meta.activity_timeline is not None:
        for lane in meta.activity_timeline.lanes:
            if (lane.label and contains_cjk(lane.label)) or (
                lane.group_label and contains_cjk(lane.group_label)
            ):
                return True
    for obs in observations:
        if obs.item_name and contains_cjk(obs.item_name):
            return True
        if contains_cjk(obs.measurement.condition) or contains_cjk(obs.measurement.metric):
            return True
    return False


def _is_placeholder_font_family(family_name: str) -> bool:
    """Return `True` for synthetic last-resort / blank placeholder fonts that draw fallback boxes."""
    lower = family_name.strip().lower()
    return any(tok in lower for tok in _PLACEHOLDER_FONT_FAMILY_SUBSTRINGS)


def _safe_home_directory() -> Path | None:
    """Return `Path.home()` or `None` when `HOME` / passwd entry is unavailable."""
    with suppress(OSError, RuntimeError):
        return Path.home()
    return None


def _safe_expanduser(raw_path: str) -> Path | None:
    """Expand `~` on `raw_path`, returning `None` if home expansion fails."""
    with suppress(OSError, RuntimeError):
        return Path(raw_path).expanduser()
    return None


def _dedupe_existing_directories(candidates: Sequence[Path]) -> list[Path]:
    """Return existing directories from `candidates`, deduplicated by canonical path."""
    resolved_dirs: list[Path] = []
    seen: set[str] = set()
    for directory in candidates:
        with suppress(OSError):
            if not directory.is_dir():
                continue
            key = os.path.normcase(os.path.abspath(directory.resolve()))
            if key not in seen:
                seen.add(key)
                resolved_dirs.append(directory)
    return resolved_dirs


def _candidate_user_font_directories() -> list[Path]:
    """Return lightweight per-user / XDG font directories (e.g. `$XDG_DATA_HOME/fonts`, `~/.local/share/fonts`)."""
    candidates: list[Path] = []
    home = _safe_home_directory()
    if sys.platform == "win32":
        for env_var in ("LOCALAPPDATA", "APPDATA"):
            if (raw := os.environ.get(env_var, "").strip()) and (
                expanded := _safe_expanduser(raw)
            ) is not None:
                candidates.append(expanded / "Microsoft" / "Windows" / "Fonts")
    else:
        if (xdg_data := os.environ.get("XDG_DATA_HOME", "").strip()) and (
            expanded := _safe_expanduser(xdg_data)
        ) is not None:
            candidates.append(expanded / "fonts")
        if home is not None:
            candidates.append(home / ".local" / "share" / "fonts")
            candidates.append(home / ".fonts")
            if sys.platform == "darwin":
                candidates.append(home / "Library" / "Fonts")
    return _dedupe_existing_directories(candidates)


def _candidate_system_font_directories() -> list[Path]:
    """Return system-wide OS / `XDG_DATA_DIRS` font directories consulted when user/cached fonts lack CJK."""
    candidates: list[Path] = []
    if sys.platform == "win32":
        if (windir := os.environ.get("WINDIR", "").strip()) and (
            expanded := _safe_expanduser(windir)
        ) is not None:
            candidates.append(expanded / "Fonts")
    else:
        if xdg_dirs := os.environ.get("XDG_DATA_DIRS", "").strip():
            for raw_dir in xdg_dirs.split(os.pathsep):
                cleaned = raw_dir.strip()
                if cleaned and (expanded := _safe_expanduser(cleaned)) is not None:
                    candidates.append(expanded / "fonts")
        if sys.platform == "darwin":
            candidates.extend((Path("/Library/Fonts"), Path("/System/Library/Fonts")))
    return _dedupe_existing_directories(candidates)


def _collect_font_files_in_dirs(directories: Sequence[Path]) -> list[Path]:
    """Return sorted `.ttf/.otf/.ttc` files under `directories`, skipping unreadable subtrees safely."""
    found: list[Path] = []
    for font_dir in directories:
        for root_str, dirnames, filenames in os.walk(
            font_dir,
            onerror=lambda _err: None,
            followlinks=False,
        ):
            dirnames.sort()
            filenames.sort()
            root_path = Path(root_str)
            for filename in filenames:
                if Path(filename).suffix.lower() not in _FONT_SUFFIXES:
                    continue
                candidate = root_path / filename
                with suppress(OSError):
                    if candidate.is_file():
                        found.append(candidate)
    return found


def _register_font_files(
    font_paths: Sequence[Path],
    registered_paths: set[str],
) -> None:
    """Register unregistered `.ttf/.otf/.ttc` font files into Matplotlib's `fontManager`."""
    from matplotlib.font_manager import fontManager

    for font_path in font_paths:
        if font_path.suffix.lower() not in _FONT_SUFFIXES:
            continue
        norm = os.path.normcase(os.path.abspath(str(font_path)))
        if norm in registered_paths:
            continue
        try:
            fontManager.addfont(str(font_path))
        except Exception:
            # Skip malformed SFNT tables or unreadable user fonts without aborting chart renders.
            continue
        registered_paths.add(norm)


def _font_covers_chars(
    font_faces: Sequence[tuple[str, int]],
    probe_chars: str,
) -> bool:
    """Return `True` when any `(path, face_index)` maps all `probe_chars` to distinct non-`.notdef` glyphs."""
    from matplotlib.ft2font import FT2Font

    needed = tuple(dict.fromkeys(ord(ch) for ch in probe_chars))
    if not needed:
        return True
    seen_faces: set[tuple[str, int]] = set()
    for raw_path, face_idx in font_faces:
        key = (os.path.normcase(os.path.abspath(raw_path)), int(face_idx))
        if key in seen_faces:
            continue
        seen_faces.add(key)
        try:
            face = FT2Font(raw_path, face_index=int(face_idx))
            charmap = face.get_charmap()
        except Exception:
            continue
        glyph_ids = {charmap.get(code, 0) for code in needed}
        if 0 not in glyph_ids and len(glyph_ids) == len(needed):
            return True
    return False


def _resolve_chart_fonts(*, needs_cjk: bool = True) -> tuple[list[str], list[str], bool]:
    """Discover installed CJK + Latin fonts across OS/XDG dirs and build a per-glyph fallback chain.

    Called under `_CHART_RENDER_LOCK` before configuring Matplotlib `rc_context`. Pure-Latin charts
    (`needs_cjk=False`) resolve directly from Matplotlib's in-memory `fontManager.ttflist` without
    scanning user/system directories or invoking `findSystemFonts()`. CJK charts (`needs_cjk=True`)
    progressively scan user/XDG dirs and system fonts, verifying distinct non-`.notdef` FreeType
    glyphs so placeholder fonts like `Last Resort High-Efficiency` are never selected.

    Returns `(font_family_chain, svg_sans_stack, has_cjk_font)` where `font_family_chain` is passed
    to `rcParams["font.family"]` (enabling FreeType per-glyph fallback in Agg) and `svg_sans_stack`
    is passed to `rcParams["font.sans-serif"]` (emitting a cross-platform CSS fallback stack when
    `svg.fonttype = "none"`).
    """
    global _RESOLVED_CJK_FONTS, _RESOLVED_LATIN_FONTS
    if needs_cjk and _RESOLVED_CJK_FONTS is not None:
        return _RESOLVED_CJK_FONTS
    if not needs_cjk and _RESOLVED_LATIN_FONTS is not None:
        latin_chain, latin_svg_stack = _RESOLVED_LATIN_FONTS
        return latin_chain, latin_svg_stack, False

    from matplotlib.font_manager import findSystemFonts, fontManager

    def collect_family_faces() -> dict[str, list[tuple[str, int]]]:
        mapping: dict[str, list[tuple[str, int]]] = {}
        for font_entry in fontManager.ttflist:
            face_idx = int(getattr(font_entry, "index", 0) or 0)
            mapping.setdefault(font_entry.name, []).append((font_entry.fname, face_idx))
        return mapping

    faces_by_family = collect_family_faces()
    if not needs_cjk:
        latin_primary = next(
            (
                name
                for name in _PREFERRED_LATIN_SANS_FONTS
                if not _is_placeholder_font_family(name)
                and (faces := faces_by_family.get(name)) is not None
                and _font_covers_chars(faces, _LATIN_PROBE_CHARS)
            ),
            "DejaVu Sans",
        )
        latin_installed = [latin_primary]
        if "DejaVu Sans" not in latin_installed and "DejaVu Sans" in faces_by_family:
            latin_installed.append("DejaVu Sans")
        latin_chain = [*latin_installed, "sans-serif"]
        latin_svg_stack = list(dict.fromkeys((*latin_installed, *_SVG_WEB_SANS_FALLBACKS)))
        _RESOLVED_LATIN_FONTS = (latin_chain, latin_svg_stack)
        return latin_chain, latin_svg_stack, False

    registered_paths = {
        os.path.normcase(os.path.abspath(entry.fname)) for entry in fontManager.ttflist
    }
    preferred_full_cjk = _PREFERRED_CJK_SANS_FONTS[:-1]

    def has_preferred_full_cjk(mapping: dict[str, list[tuple[str, int]]]) -> bool:
        return any(
            name in mapping and _font_covers_chars(mapping[name], _CJK_PROBE_CHARS)
            for name in preferred_full_cjk
        )

    if not has_preferred_full_cjk(faces_by_family):
        # Stage: register lightweight user/XDG font directories (e.g. `$XDG_DATA_HOME/fonts`)
        # that are often absent from a stale Matplotlib `fontlist-*.json` cache.
        _register_font_files(
            _collect_font_files_in_dirs(_candidate_user_font_directories()),
            registered_paths,
        )
        faces_by_family = collect_family_faces()

    if not has_preferred_full_cjk(faces_by_family):
        # Stage: fall back to `findSystemFonts()` (`fc-list` / `FONTCONFIG_FILE` / CoreText / Win32)
        # and system font directories when user dirs and Matplotlib's cache still lack full CJK.
        system_paths = [
            *(Path(p) for p in findSystemFonts(fontext="ttf")),
            *_collect_font_files_in_dirs(_candidate_system_font_directories()),
        ]
        _register_font_files(system_paths, registered_paths)
        faces_by_family = collect_family_faces()

    chosen_cjk: str | None = None
    cjk_covers_latin = False
    for name in _PREFERRED_CJK_SANS_FONTS:
        faces = faces_by_family.get(name)
        if faces and _font_covers_chars(faces, _CJK_PROBE_CHARS):
            chosen_cjk = name
            cjk_covers_latin = _font_covers_chars(faces, _LATIN_PROBE_CHARS)
            break

    if chosen_cjk is None:
        def _cjk_candidate_rank(family_name: str) -> tuple[int, str]:
            lower = family_name.lower()
            is_sans = any(
                tok in lower
                for tok in ("sans", "hei", "gothic", "pingfang", "yahei", "wqy", "cjk", "han")
            )
            is_mono_or_serif = any(tok in lower for tok in ("mono", "serif", "song", "ming", "kai"))
            return (0 if (is_sans and not is_mono_or_serif) else 1, lower)

        for name in sorted(faces_by_family, key=_cjk_candidate_rank):
            if _is_placeholder_font_family(name):
                continue
            faces = faces_by_family[name]
            if _font_covers_chars(faces, _CJK_PROBE_CHARS):
                chosen_cjk = name
                cjk_covers_latin = _font_covers_chars(faces, _LATIN_PROBE_CHARS)
                break

    latin_primary = next(
        (
            name
            for name in _PREFERRED_LATIN_SANS_FONTS
            if not _is_placeholder_font_family(name)
            and (faces := faces_by_family.get(name)) is not None
            and _font_covers_chars(faces, _LATIN_PROBE_CHARS)
        ),
        "DejaVu Sans",
    )

    installed_chain: list[str] = []
    if chosen_cjk is not None:
        if cjk_covers_latin:
            installed_chain.append(chosen_cjk)
            if latin_primary != chosen_cjk:
                installed_chain.append(latin_primary)
        else:
            installed_chain.append(latin_primary)
            if chosen_cjk != latin_primary:
                installed_chain.append(chosen_cjk)
    else:
        installed_chain.append(latin_primary)

    if "DejaVu Sans" not in installed_chain and "DejaVu Sans" in faces_by_family:
        installed_chain.append("DejaVu Sans")

    font_family_chain = [*installed_chain, "sans-serif"]
    svg_sans_stack = list(dict.fromkeys((*installed_chain, *_SVG_WEB_SANS_FALLBACKS)))
    _RESOLVED_CJK_FONTS = (font_family_chain, svg_sans_stack, chosen_cjk is not None)
    return _RESOLVED_CJK_FONTS
