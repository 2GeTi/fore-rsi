# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bounded in-memory LRU and on-disk `.chart-manifest.json` bundle cache for progress charts.

Owns deterministic cache-key construction across X-axes, Y-modes, themes, and viewport aspects,
plus thread-safe PNG/SVG bundle storage shared by `progress_charts.py` and `ProgressChartsView`.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from forersi.utils.paths import write_private_bytes, write_private_text

from . import MeasuredBaseline, Observation
from .chart_layout import ChartSessionMeta, ChartYMode, NodeResourceEntry, ResolvedXAxis

__all__ = [
    "CHART_MANIFEST_FILENAME",
    "SERIES_DIGEST_PREFIX",
    "build_chart_pair_keys",
    "build_chart_series_digest",
    "chart_cache_key_digest",
    "is_chart_series_on_disk_fresh",
    "is_target_chart_pair_on_disk_fresh",
    "lookup_cached_chart_bundle",
    "lookup_disk_chart_bundle",
    "read_disk_chart_manifest",
    "record_disk_chart_digests",
    "series_manifest_key",
    "store_cached_chart_bundle",
    "write_chart_bundle",
]

CHART_MANIFEST_FILENAME = ".chart-manifest.json"
SERIES_DIGEST_PREFIX = "series:"
_MAX_CACHED_CHART_BUNDLES = 512
_MAX_CACHED_DISK_MANIFESTS = 64

_CHART_CACHE_LOCK = threading.Lock()
_CHART_BUNDLE_CACHE: OrderedDict[tuple[object, ...], tuple[bytes, bytes]] = OrderedDict()
_DISK_MANIFEST_CACHE: OrderedDict[Path, tuple[tuple[int, int], dict[str, str]]] = OrderedDict()


def build_chart_pair_keys(
    *,
    milestones_stem: str,
    search_stem: str,
    milestones_axis: ResolvedXAxis,
    search_axis: ResolvedXAxis,
    y_mode: ChartYMode,
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    write_svg: bool,
    animate: bool,
    dpi: int,
    wide_layout: bool,
    viewport_aspect: float | None = None,
) -> tuple[ChartSessionMeta, tuple[object, ...], tuple[object, ...]]:
    """Compute `(render_meta, milestones_key, search_key)` shared by rendering and freshness checks.

    Called by `progress_charts._render_chart_pair` and `are_cached_progress_charts_fresh`. Pure
    key builder with no disk side effects.
    """
    base_sig = _build_chart_series_key(
        title,
        direction,
        y_mode,
        observations,
        baseline_index,
        baseline,
        meta,
    )
    quantized_active_sec = _quantize_chart_active_seconds(
        meta.active_seconds, observations, baseline, meta.resource_ledger
    )
    render_meta = (
        replace(meta, active_seconds=quantized_active_sec)
        if quantized_active_sec is not None and meta.active_seconds != quantized_active_sec
        else meta
    )
    aspect_tag = (
        f"-ar{viewport_aspect:.2f}"
        if (wide_layout and viewport_aspect is not None and viewport_aspect > 0)
        else ""
    )
    mode_tag = (
        f"{'kinetic' if animate else 'static'}-{dpi}-{y_mode}-"
        f"{'svg' if write_svg else 'nosvg'}{'-wide' if wide_layout else ''}{aspect_tag}"
    )
    milestones_key = (
        f"milestones-{mode_tag}-v30",
        milestones_stem if write_svg else "",
        milestones_axis,
        base_sig,
        _build_axis_budget_key(
            milestones_axis,
            render_meta,
            observations,
            quantized_active_sec,
            is_search=False,
        ),
    )
    search_key = (
        f"search-{mode_tag}-v30",
        search_stem if write_svg else "",
        search_axis,
        base_sig,
        _build_axis_budget_key(
            search_axis,
            render_meta,
            observations,
            quantized_active_sec,
            is_search=True,
        ),
    )
    return render_meta, milestones_key, search_key


def chart_cache_key_digest(key: tuple[object, ...]) -> str:
    """Return a compact 128-bit digest identifying all visual inputs in `key`."""
    return hashlib.blake2b(repr(key).encode("utf-8"), digest_size=16).hexdigest()


def series_manifest_key(png_name: str) -> str:
    """Return the `.chart-manifest.json` key storing the series-only digest for `png_name`."""
    return f"{SERIES_DIGEST_PREFIX}{png_name}"


def build_chart_series_digest(
    *,
    title: str,
    direction: str,
    y_mode: ChartYMode,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    has_time: bool | None = None,
    write_svg: bool = True,
    animate: bool = True,
    dpi: int = 240,
) -> str:
    """Return a 128-bit digest over series data and axis availability (immune to idle clock ticks)."""
    series_key = (
        "series-v30",
        dpi,
        write_svg,
        animate,
        has_time,
        _build_chart_series_key(
            title,
            direction,
            y_mode,
            observations,
            baseline_index,
            baseline,
            meta,
        ),
    )
    return chart_cache_key_digest(series_key)


def is_chart_series_on_disk_fresh(
    directory: Path,
    *,
    png_names: Sequence[str],
    series_digest: str,
    write_svg: bool = True,
) -> bool:
    """Return `True` when every `png_name` (+ optional SVG) exists on disk with matching `series_digest`."""
    if not png_names:
        return True
    manifest = read_disk_chart_manifest(directory)
    for png_name in png_names:
        if manifest.get(series_manifest_key(png_name)) != series_digest:
            return False
        png_path = directory / png_name
        try:
            if png_path.stat().st_size <= 0:
                return False
            if write_svg and png_path.with_suffix(".svg").stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def lookup_cached_chart_bundle(key: tuple[object, ...]) -> tuple[bytes, bytes] | None:
    """Return cached `(png_bytes, svg_bytes)` for `key` if already rendered in this process."""
    with _CHART_CACHE_LOCK:
        cached = _CHART_BUNDLE_CACHE.get(key)
        if cached is not None:
            _CHART_BUNDLE_CACHE.move_to_end(key)
        return cached


def store_cached_chart_bundle(key: tuple[object, ...], bundle: tuple[bytes, bytes]) -> None:
    """Store rendered `(png_bytes, svg_bytes)` for `key` in the bounded in-memory LRU cache."""
    with _CHART_CACHE_LOCK:
        _CHART_BUNDLE_CACHE[key] = bundle
        _CHART_BUNDLE_CACHE.move_to_end(key)
        while len(_CHART_BUNDLE_CACHE) > _MAX_CACHED_CHART_BUNDLES:
            _CHART_BUNDLE_CACHE.popitem(last=False)


def is_target_chart_pair_on_disk_fresh(
    directory: Path,
    *,
    milestones_name: str | None,
    milestones_digest: str,
    search_name: str | None,
    search_digest: str,
    write_svg: bool,
) -> bool:
    """Return `True` when `directory` already holds non-empty PNG (+ optional SVG) files matching digests."""
    if milestones_name is None and search_name is None:
        return True
    manifest = read_disk_chart_manifest(directory)
    if milestones_name is not None and manifest.get(milestones_name) != milestones_digest:
        return False
    if search_name is not None and manifest.get(search_name) != search_digest:
        return False
    for png_name in (milestones_name, search_name):
        if png_name is None:
            continue
        png_path = directory / png_name
        try:
            if png_path.stat().st_size <= 0:
                return False
            if write_svg and png_path.with_suffix(".svg").stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True


def read_disk_chart_manifest(directory: Path) -> dict[str, str]:
    """Read `<directory>/.chart-manifest.json`, cached in memory by `(mtime_ns, size)`."""
    manifest_path = directory / CHART_MANIFEST_FILENAME
    try:
        st = manifest_path.stat()
    except OSError:
        return {}
    sig = (st.st_mtime_ns, st.st_size)
    resolved_dir = directory.resolve()
    with _CHART_CACHE_LOCK:
        cached = _DISK_MANIFEST_CACHE.get(resolved_dir)
        if cached is not None and cached[0] == sig:
            _DISK_MANIFEST_CACHE.move_to_end(resolved_dir)
            return dict(cached[1])
    parsed_map: dict[str, str] = {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            parsed_map = {
                str(k): str(v)
                for k, v in parsed.items()
                if isinstance(k, str) and isinstance(v, str)
            }
    with _CHART_CACHE_LOCK:
        _DISK_MANIFEST_CACHE[resolved_dir] = (sig, parsed_map)
        _DISK_MANIFEST_CACHE.move_to_end(resolved_dir)
        while len(_DISK_MANIFEST_CACHE) > _MAX_CACHED_DISK_MANIFESTS:
            _DISK_MANIFEST_CACHE.popitem(last=False)
    return dict(parsed_map)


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


def write_chart_bundle(
    png_path: Path,
    svg_path: Path,
    bundle: tuple[bytes, bytes],
    *,
    write_svg: bool,
) -> None:
    """Atomically write cached `(png_bytes, svg_bytes)` to `png_path` and optionally `svg_path`."""
    png_bytes, svg_bytes = bundle
    write_private_bytes(png_path, png_bytes)
    if write_svg:
        write_private_bytes(svg_path, svg_bytes)


def record_disk_chart_digests(
    staging_dir: Path,
    fallback_dir: Path,
    updates: dict[str, str],
) -> None:
    """Persist live `{png_filename: digest}` entries into `<staging_dir>/.chart-manifest.json`."""
    manifest_path = staging_dir / CHART_MANIFEST_FILENAME
    existing = (
        read_disk_chart_manifest(fallback_dir)
        if staging_dir == fallback_dir
        else read_disk_chart_manifest(staging_dir)
    )
    merged = dict(existing)
    merged.update(updates)
    live = {
        name: digest
        for name, digest in merged.items()
        if (staging_dir / name.removeprefix(SERIES_DIGEST_PREFIX)).is_file()
    }
    if live == existing and manifest_path.is_file():
        return
    resolved_staging = staging_dir.resolve()
    with _CHART_CACHE_LOCK, suppress(OSError):
        write_private_text(
            manifest_path,
            json.dumps(live, sort_keys=True) + "\n",
        )
        st = manifest_path.stat()
        _DISK_MANIFEST_CACHE[resolved_staging] = ((st.st_mtime_ns, st.st_size), dict(live))
        _DISK_MANIFEST_CACHE.move_to_end(resolved_staging)
        while len(_DISK_MANIFEST_CACHE) > _MAX_CACHED_DISK_MANIFESTS:
            _DISK_MANIFEST_CACHE.popitem(last=False)


# ---------------------------------------------------------------------------
# Internal series and axis key quantizers
# ---------------------------------------------------------------------------


def _build_chart_series_key(
    title: str,
    direction: str,
    y_mode: ChartYMode,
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
            obs.is_mature,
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
        y_mode,
        baseline_index,
        baseline_tuple,
        meta.condition,
        meta.metric,
        meta.unit,
        meta.is_zh,
        meta.dark_theme,
        meta.baseline_name,
        meta.reference_lines,
        obs_tuple,
    )


def _quantize_chart_active_seconds(
    active_seconds: float | None,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    resource_ledger: Sequence[NodeResourceEntry] = (),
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
        if (
            entry.placed
            and entry.measured_at_seconds is not None
            and entry.measured_at_seconds > 0.0
        ):
            obs_times.append(float(entry.measured_at_seconds))
    max_obs_sec = max(obs_times, default=0.0)
    if active_seconds <= max_obs_sec:
        return max_obs_sec
    if active_seconds < 120.0:
        return max(max_obs_sec, math.floor(active_seconds / 30.0) * 30.0)
    if active_seconds < 7200.0:
        return max(max_obs_sec, 120.0, math.floor(active_seconds / 120.0) * 120.0)
    return max(max_obs_sec, 7200.0, math.floor(active_seconds / 600.0) * 600.0)


def _build_axis_budget_key(
    axis: ResolvedXAxis,
    meta: ChartSessionMeta,
    observations: Sequence[Observation],
    quantized_active_sec: float | None,
    *,
    is_search: bool,
) -> tuple[object, ...]:
    """Return strictly the axis-specific inputs that affect plotted coordinates on `axis`."""
    quantized_time = round(quantized_active_sec, 1) if quantized_active_sec is not None else None
    if axis == "step":
        has_completion = any(
            obs.evaluation_step is not None
            or obs.measured_at_seconds is not None
            or obs.stage is not None
            for obs in observations
        )
        return ("step", meta.total_explorations if (is_search and not has_completion) else None)

    axis_totals_and_fields: dict[
        str, tuple[int | float | None, Callable[[NodeResourceEntry], int | float | None]]
    ] = {
        "time": (None, lambda _e: None),
        "cost": (round(meta.total_cost_usd, 4), lambda e: round(e.cost_usd, 6)),
        "calls": (meta.total_turns, lambda e: e.turns),
        "tokens": (meta.total_tokens, lambda e: e.tokens),
        "compute": (meta.experiment_unit_seconds, lambda e: e.compute_unit_seconds),
    }
    session_total, extract_value = axis_totals_and_fields[axis]
    entries = (
        [entry for entry in meta.resource_ledger if entry.placed]
        if axis == "time"
        else meta.resource_ledger
    )
    return (
        axis,
        quantized_time,
        session_total,
        (meta.activity_timeline.cache_digest if meta.activity_timeline is not None else "")
        if axis == "time"
        else "",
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
                extract_value(entry),
            )
            for entry in entries
        ),
    )
