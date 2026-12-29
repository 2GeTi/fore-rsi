# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Public cache-coordinated entry points for headless milestone and search progress charts.

Coordinates paired `.png` + optional animated `.svg` generation across `raw`, `gain_pct`, and
`multiple` Y-axis modes and `auto`, `time`, `step`, `cost`, `calls`, `tokens`, and `compute`
X-axes:
  1. `<stem>-milestones.{png,svg}` (`<stem>-time-milestones.{png,svg}`) — Monotonic milestone curve.
  2. `<stem>-search.{png,svg}`     (`<stem>-step-search.{png,svg}`)     — Candidate trial scatter
     with Pareto step-frontier.

Keeps top-level imports zero-Matplotlib and zero-NumPy so cache-freshness callers never load C
extensions. Pure series modeling lives in `chart_models.py`, cross-platform font discovery in
`chart_fonts.py`, and headless Matplotlib Agg/SVG rendering in `chart_renderer.py`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from . import MeasuredBaseline, Observation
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
from .chart_fonts import chart_font_context
from .chart_layout import (
    ChartSessionMeta,
    ChartXAxis,
    ChartYMode,
    ResolvedXAxis,
    build_chart_scale,
    has_meaningful_time_axis,
    infer_fallback_meta,
    resolve_effective_y_mode,
)
from .chart_models import build_milestone_chart_model, build_search_chart_model
from .chart_renderer import render_milestone_figure, render_search_figure

__all__ = [
    "are_cached_progress_charts_fresh",
    "render_alternate_axis_charts",
    "render_progress_charts",
]

_CHART_RENDER_LOCK = threading.Lock()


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

    Called by `reporting.chart_worker.main` (`animate=True`, `dpi=240`, `y_mode="raw"`) and
    `ProgressChartsView` (`animate=False` single-frame static PNG across `raw`, `gain_pct`, and
    `multiple` Y-axis modes).

    Chart rendering & caching flow:
        resolve effective Y-mode & quantized cache keys --> check in-memory LRU & `.chart-manifest.json`
            --> [cache miss] acquire `_CHART_RENDER_LOCK` & enter `chart_font_context`
                --> build pure `MilestoneChartModel` / `SearchChartModel`
                --> render Agg/SVG buffers via `chart_renderer` and clear Figure inside lock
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
    fresh = m_fresh if only_kind == "milestones" else (s_fresh if only_kind == "search" else (m_fresh and s_fresh))
    return (
        milestones_path if m_fresh else (milestones_path if has_m else None),
        search_path if s_fresh else (search_path if has_s else None),
        not fresh,
    )


# ---------------------------------------------------------------------------
# Internal cache lookup and lock-coordinated pair rendering
# ---------------------------------------------------------------------------


def _resolve_cached_bundle(
    cache_key: tuple[object, ...],
    disk_cache_dir: Path,
    png_name: str,
    digest: str,
    *,
    write_svg: bool,
) -> tuple[bytes, bytes] | None:
    """Look up `(png_bytes, svg_bytes)` in the in-memory LRU, falling back to `disk_cache_dir`."""
    cached = lookup_cached_chart_bundle(cache_key)
    if cached is not None:
        return cached
    disk_bundle = lookup_disk_chart_bundle(disk_cache_dir, png_name, digest, write_svg=write_svg)
    if disk_bundle is not None:
        store_cached_chart_bundle(cache_key, disk_bundle)
    return disk_bundle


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

    cached_milestones = (
        _resolve_cached_bundle(
            milestones_key, disk_cache_dir, milestones_name, milestones_digest, write_svg=write_svg
        )
        if want_milestones
        else None
    )
    cached_search = (
        _resolve_cached_bundle(
            search_key, disk_cache_dir, search_name, search_digest, write_svg=write_svg
        )
        if want_search
        else None
    )

    m_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    s_encoder: Callable[[], tuple[bytes, bytes]] | None = None
    if (want_milestones and cached_milestones is None) or (want_search and cached_search is None):
        with _CHART_RENDER_LOCK:
            if want_milestones and cached_milestones is None:
                cached_milestones = _resolve_cached_bundle(
                    milestones_key,
                    disk_cache_dir,
                    milestones_name,
                    milestones_digest,
                    write_svg=write_svg,
                )
            if want_search and cached_search is None:
                cached_search = _resolve_cached_bundle(
                    search_key,
                    disk_cache_dir,
                    search_name,
                    search_digest,
                    write_svg=write_svg,
                )

            need_m = want_milestones and cached_milestones is None
            need_s = want_search and cached_search is None
            if need_m or need_s:
                scale = build_chart_scale(
                    direction,
                    baseline,
                    render_meta,
                    y_mode=effective_y_mode,
                    observations=observations,
                )
                with chart_font_context(title, render_meta, observations):
                    if need_m:
                        milestone_model = build_milestone_chart_model(
                            observations,
                            baseline_index,
                            baseline,
                            scale,
                            render_meta,
                            x_axis=milestones_axis,
                        )
                        m_encoder = render_milestone_figure(
                            milestone_model,
                            scope_key=milestones_path.stem,
                            fallback_title=title,
                            scale=scale,
                            meta=render_meta,
                            x_axis=milestones_axis,
                            animate=animate,
                            write_svg=write_svg,
                            dpi=dpi,
                            wide_layout=wide_layout,
                            viewport_aspect=viewport_aspect,
                        )
                    if need_s:
                        search_model = build_search_chart_model(
                            observations,
                            baseline,
                            scale,
                            render_meta,
                            x_axis=search_axis,
                        )
                        s_encoder = render_search_figure(
                            search_model,
                            scope_key=search_path.stem,
                            fallback_title=title,
                            has_baseline=baseline is not None,
                            scale=scale,
                            meta=render_meta,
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
