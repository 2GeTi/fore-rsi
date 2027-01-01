# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-matplotlib chart freshness checker and off-process `_chart_worker` dispatcher (#59/#69).

Never imports `matplotlib` or `numpy` in the main host/TUI process, holds zero in-memory chart
bundle caches, and never falls back to in-process rendering if the worker subprocess times out.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path
from typing import Literal

from loguru import logger

from forersi.utils.paths import (
    AGENT_ACCESSIBLE_DIR_MODE,
    write_private_bytes,
    write_private_text,
)

from . import BASELINE_ID, MeasuredBaseline, Observation
from .chart_layout import (
    CONTINUOUS_X_AXES,
    ChartScale,
    ChartSessionMeta,
    ChartXAxis,
    ChartYMode,
    NodeResourceEntry,
    ResolvedXAxis,
    build_chart_scale,
    compute_search_frontier,
    has_meaningful_time_axis,
    infer_fallback_meta,
    resolve_effective_y_mode,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
)

__all__ = [
    "CHART_MANIFEST_FILENAME",
    "CHART_WORKER_TIMEOUT_SECONDS",
    "are_cached_progress_charts_fresh",
    "render_chart_jobs_in_subprocess",
    "render_progress_charts",
]

CHART_MANIFEST_FILENAME = ".chart-manifest.json"
CHART_WORKER_TIMEOUT_SECONDS = 30.0
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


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
    dpi: int = 240,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
    cache_directory: Path | None = None,
) -> tuple[str, str]:
    """Render `<stem>-milestones.{png,svg}` and `<stem>-search.{png,svg}` via off-process worker."""
    eff_meta = meta or infer_fallback_meta(title, observations)
    has_time = has_meaningful_time_axis(observations, baseline, eff_meta)
    m_axis: ResolvedXAxis = "step" if x_axis == "auto" else x_axis
    s_axis: ResolvedXAxis = ("time" if has_time else "step") if x_axis == "auto" else x_axis
    return _render_pair_via_worker(
        directory,
        milestones_name=f"{stem}-milestones.png",
        search_name=f"{stem}-search.png",
        milestones_axis=m_axis,
        search_axis=s_axis,
        y_mode=y_mode,
        only_kind=only_kind,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=eff_meta,
        write_svg=write_svg,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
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
    """Check whether cached PNGs in `cache_directory` match `.chart-manifest.json` on disk."""
    m_name, s_name = f"{stem}-milestones.png", f"{stem}-search.png"
    m_path, s_path = cache_directory / m_name, cache_directory / s_name
    has_m = m_path.is_file() and m_path.stat().st_size > 0
    has_s = s_path.is_file() and s_path.stat().st_size > 0

    eff_meta = meta or infer_fallback_meta(title, observations)
    eff_y = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    _, m_dig, s_dig = _pair_digests(
        milestones_axis=x_axis,
        search_axis=x_axis,
        y_mode=eff_y,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=eff_meta,
        write_svg=False,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    manifest = _read_disk_manifest(cache_directory)
    m_fresh = has_m and manifest.get(m_name) == m_dig
    s_fresh = has_s and manifest.get(s_name) == s_dig
    fresh = (
        m_fresh
        if only_kind == "milestones"
        else (s_fresh if only_kind == "search" else (m_fresh and s_fresh))
    )
    return (m_path if has_m else None, s_path if has_s else None, not fresh)


def prepare_chart_pair_jobs(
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
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    write_svg: bool,
    dpi: int,
    wide_layout: bool,
    viewport_aspect: float | None,
    cache_directory: Path | None,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Build worker payloads for stale charts and copy fresh charts directly from `cache_directory`."""
    eff_y = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    render_meta, m_dig, s_dig = _pair_digests(
        milestones_axis=milestones_axis,
        search_axis=search_axis,
        y_mode=eff_y,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=meta,
        write_svg=write_svg,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    disk_dir = cache_directory if cache_directory is not None else directory
    manifest = _read_disk_manifest(disk_dir)
    jobs: list[dict[str, object]] = []
    digests: dict[str, str] = {}
    scale = build_chart_scale(
        direction, baseline, render_meta, y_mode=eff_y, observations=observations
    )

    for kind, png_name, axis, dig in (
        ("milestones", milestones_name, milestones_axis, m_dig),
        ("search", search_name, search_axis, s_dig),
    ):
        if only_kind is not None and only_kind != kind:
            continue
        digests[png_name] = dig
        target_png = directory / png_name
        src_png = disk_dir / png_name
        src_svg = src_png.with_suffix(".svg")
        if (
            manifest.get(png_name) == dig
            and src_png.is_file()
            and src_png.stat().st_size > 0
            and (not write_svg or (src_svg.is_file() and src_svg.stat().st_size > 0))
        ):
            if disk_dir != directory:
                with suppress(OSError):
                    write_private_bytes(target_png, src_png.read_bytes())
                    if write_svg:
                        write_private_bytes(target_png.with_suffix(".svg"), src_svg.read_bytes())
            continue
        jobs.append(
            _build_worker_job(
                kind=kind,
                output_png=target_png,
                write_svg=write_svg,
                title=title,
                direction=direction,
                observations=observations,
                baseline_index=baseline_index,
                baseline=baseline,
                scale=scale,
                meta=render_meta,
                x_axis=axis,
                dpi=dpi,
                wide_layout=wide_layout,
                viewport_aspect=viewport_aspect,
            )
        )
    return jobs, digests


class _PersistentChartWorker:
    """Single reusable off-process `_chart_worker --serve` daemon (1x matplotlib/font init per host)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._responses: queue.Queue[bytes | None] | None = None

    def close(self) -> None:
        with self._lock:
            self._terminate_locked()

    def _terminate_locked(self) -> None:
        proc, self._proc, self._responses = self._proc, None, None
        if proc is None:
            return
        with suppress(OSError):
            if proc.stdin is not None:
                proc.stdin.close()
        if proc.poll() is None:
            with suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with suppress(OSError):
                    proc.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
        with suppress(OSError):
            if proc.stdout is not None:
                proc.stdout.close()
        with suppress(OSError):
            if proc.stderr is not None:
                proc.stderr.close()

    def _ensure_started_locked(self) -> tuple[subprocess.Popen[bytes], queue.Queue[bytes | None]]:
        if self._proc is not None and self._proc.poll() is None and self._responses is not None:
            return self._proc, self._responses
        self._terminate_locked()
        env = dict(os.environ)
        src_root = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        if src_root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
        proc = subprocess.Popen(
            [sys.executable, "-P", "-m", "forersi.reporting._chart_worker", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=_SUBPROCESS_FLAGS,
        )
        resp_queue: queue.Queue[bytes | None] = queue.Queue()

        def _pump_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    resp_queue.put(line)
            except OSError:
                pass
            finally:
                resp_queue.put(None)

        threading.Thread(
            target=_pump_stdout,
            name="forersi-chart-worker-reader",
            daemon=True,
        ).start()
        self._proc = proc
        self._responses = resp_queue
        self._cold_start = True
        return proc, resp_queue

    def render_job_status(
        self, job: Mapping[str, object], *, timeout_seconds: float
    ) -> Literal["ok", "job_error", "worker_crash"]:
        line = (json.dumps({"jobs": [job]}, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            try:
                proc, resp_queue = self._ensure_started_locked()
                effective_timeout = (
                    max(timeout_seconds, 60.0)
                    if getattr(self, "_cold_start", False)
                    else timeout_seconds
                )
                assert proc.stdin is not None
                proc.stdin.write(line)
                proc.stdin.flush()
            except OSError as error:
                logger.warning("Failed writing to persistent chart worker: {}", error)
                self._terminate_locked()
                return "worker_crash"
            try:
                reply = resp_queue.get(timeout=effective_timeout)
            except queue.Empty:
                logger.warning(
                    "Off-process chart worker timed out after {:.0f}s on job {!r}; restarting worker.",
                    effective_timeout,
                    job.get("output_png"),
                )
                self._terminate_locked()
                return "worker_crash"
            self._cold_start = False
            if reply is None:
                logger.warning(
                    "Persistent chart worker exited unexpectedly; restarting on next job."
                )
                self._terminate_locked()
                return "worker_crash"
            try:
                parsed = json.loads(reply.decode("utf-8", errors="replace"))
            except ValueError:
                self._terminate_locked()
                return "worker_crash"
            if not isinstance(parsed, dict) or not parsed.get("ok"):
                logger.warning(
                    "Off-process chart worker failed on {!r}: {}",
                    job.get("output_png"),
                    parsed.get("error") if isinstance(parsed, dict) else reply[:200],
                )
                return "job_error"
            return "ok"

    def render_job(self, job: Mapping[str, object], *, timeout_seconds: float) -> bool:
        return self.render_job_status(job, timeout_seconds=timeout_seconds) == "ok"


_PERSISTENT_CHART_WORKER = _PersistentChartWorker()
atexit.register(_PERSISTENT_CHART_WORKER.close)

_MAX_CONSECUTIVE_WORKER_CRASHES = 2


def _render_chart_jobs_with_results(
    jobs: Sequence[Mapping[str, object]],
    *,
    timeout_seconds: float = CHART_WORKER_TIMEOUT_SECONDS,
) -> tuple[bool, set[str]]:
    """Run jobs on the persistent worker, recording succeeded paths and bailing after 2 consecutive crashes."""
    if not jobs:
        return True, set()
    all_ok = True
    succeeded: set[str] = set()
    consecutive_crashes = 0
    for idx, job in enumerate(jobs):
        status = _PERSISTENT_CHART_WORKER.render_job_status(job, timeout_seconds=timeout_seconds)
        if status == "ok":
            consecutive_crashes = 0
            if out_png := job.get("output_png"):
                succeeded.add(str(out_png))
        else:
            all_ok = False
            if status == "worker_crash":
                consecutive_crashes += 1
                if consecutive_crashes >= _MAX_CONSECUTIVE_WORKER_CRASHES:
                    remaining = len(jobs) - idx - 1
                    if remaining > 0:
                        logger.warning(
                            "Bailing out of remaining {} chart job(s) after {} consecutive worker crashes.",
                            remaining,
                            consecutive_crashes,
                        )
                    break
            else:
                consecutive_crashes = 0
    return all_ok, succeeded


def render_chart_jobs_in_subprocess(
    jobs: Sequence[Mapping[str, object]],
    *,
    timeout_seconds: float = CHART_WORKER_TIMEOUT_SECONDS,
) -> bool:
    """Execute chart jobs sequentially on a persistent off-process `_chart_worker --serve` daemon.

    Timeout or worker crash terminates/reaps the child and returns `False` cleanly without ever
    importing `matplotlib` into the main host/TUI process (#59/#69). Bails out after 2 consecutive
    worker crashes to avoid multi-minute respawn storms.
    """
    all_ok, _ = _render_chart_jobs_with_results(jobs, timeout_seconds=timeout_seconds)
    return all_ok


def record_disk_chart_digests(
    directory: Path, fallback_dir: Path, updates: Mapping[str, str]
) -> None:
    """Persist `{png_filename: digest}` into `<directory>/.chart-manifest.json`."""
    manifest_path = directory / CHART_MANIFEST_FILENAME
    existing = _read_disk_manifest(fallback_dir if directory == fallback_dir else directory)
    merged = {**existing, **updates}
    live = {name: dig for name, dig in merged.items() if (directory / name).is_file()}
    with suppress(OSError):
        write_private_text(manifest_path, json.dumps(live, sort_keys=True) + "\n")


# ------------------------------------------------------------------
# Internal serialization & disk-digest helpers (zero matplotlib)
# ------------------------------------------------------------------


def _render_pair_via_worker(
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
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    write_svg: bool,
    dpi: int,
    wide_layout: bool,
    viewport_aspect: float | None,
    cache_directory: Path | None,
) -> tuple[str, str]:
    directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    jobs, digests = prepare_chart_pair_jobs(
        directory,
        milestones_name=milestones_name,
        search_name=search_name,
        milestones_axis=milestones_axis,
        search_axis=search_axis,
        y_mode=y_mode,
        only_kind=only_kind,
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=meta,
        write_svg=write_svg,
        dpi=dpi,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
        cache_directory=cache_directory,
    )
    pending_names = {Path(str(job["output_png"])).name for job in jobs}
    if jobs:
        _, succeeded_paths = _render_chart_jobs_with_results(jobs)
        succeeded_names = {Path(path).name for path in succeeded_paths}
    else:
        succeeded_names = set()
    ready_digests = {
        name: dig
        for name, dig in digests.items()
        if (name not in pending_names or name in succeeded_names) and (directory / name).is_file()
    }
    if ready_digests:
        record_disk_chart_digests(directory, cache_directory or directory, ready_digests)
    return milestones_name, search_name


def _read_disk_manifest(directory: Path) -> dict[str, str]:
    path = directory / CHART_MANIFEST_FILENAME
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if path.is_file() and isinstance(
            parsed := json.loads(path.read_text(encoding="utf-8")), dict
        ):
            return {
                str(k): str(v)
                for k, v in parsed.items()
                if isinstance(k, str) and isinstance(v, str)
            }
    return {}


def _quantize_active_seconds(
    active_seconds: float | None,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    ledger: Sequence[NodeResourceEntry],
) -> float | None:
    if active_seconds is None or active_seconds <= 0.0:
        return active_seconds
    obs_times = [
        float(o.measured_at_seconds)
        for o in observations
        if o.measured_at_seconds is not None and o.measured_at_seconds > 0.0
    ]
    if (
        baseline
        and baseline.source.measured_at_seconds
        and baseline.source.measured_at_seconds > 0.0
    ):
        obs_times.append(float(baseline.source.measured_at_seconds))
    obs_times.extend(
        float(e.measured_at_seconds)
        for e in ledger
        if e.placed and e.measured_at_seconds and e.measured_at_seconds > 0.0
    )
    max_t = max(obs_times, default=0.0)
    if active_seconds <= max_t:
        return max_t
    if active_seconds < 120.0:
        return max(max_t, math.floor(active_seconds / 30.0) * 30.0)
    if active_seconds < 7200.0:
        return max(max_t, 120.0, math.floor(active_seconds / 120.0) * 120.0)
    return max(max_t, 7200.0, math.floor(active_seconds / 600.0) * 600.0)


def _axis_resource_signature(axis: ResolvedXAxis, meta: ChartSessionMeta) -> object:
    """Return axis-specific spend, call, token, compute, or activity signature for cache keys."""
    if axis == "time":
        return meta.activity_timeline.cache_digest if meta.activity_timeline else ""
    if axis == "cost":
        return (
            round(meta.total_cost_usd, 4),
            tuple(
                (e.exploration_id, e.stage, e.placed, round(e.cost_usd, 4))
                for e in meta.resource_ledger
            ),
        )
    if axis == "calls":
        return (
            meta.total_turns,
            tuple((e.exploration_id, e.stage, e.placed, e.turns) for e in meta.resource_ledger),
        )
    if axis == "tokens":
        return (
            meta.total_tokens,
            tuple((e.exploration_id, e.stage, e.placed, e.tokens) for e in meta.resource_ledger),
        )
    if axis == "compute":
        return (
            meta.experiment_unit_seconds,
            tuple(
                (e.exploration_id, e.stage, e.placed, e.compute_unit_seconds)
                for e in meta.resource_ledger
            ),
        )
    return ""


def _pair_digests(
    *,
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
    dpi: int,
    wide_layout: bool,
    viewport_aspect: float | None,
) -> tuple[ChartSessionMeta, str, str]:
    q_sec = _quantize_active_seconds(
        meta.active_seconds, observations, baseline, meta.resource_ledger
    )
    render_meta = (
        replace(meta, active_seconds=q_sec)
        if (q_sec is not None and meta.active_seconds != q_sec)
        else meta
    )
    obs_ids = {o.exploration_id for o in observations}
    series_disqualified_ids = tuple(
        sorted(
            {
                e.exploration_id
                for e in meta.resource_ledger
                if e.is_disqualified and e.exploration_id in obs_ids
            }
            | {o.exploration_id for o in observations if getattr(o, "is_disqualified", False)}
        )
    )
    obs_sig = tuple(
        (
            o.exploration_id,
            o.index,
            tuple(o.parent_ids),
            o.measurement.value,
            o.measurement.status,
            o.adopted,
            bool(getattr(o, "is_disqualified", False)),
            round(o.measured_at_seconds, 2) if o.measured_at_seconds is not None else None,
            o.evaluation_step,
            o.stage,
        )
        for o in observations
    )
    base_sig = (
        "v33",
        title,
        direction,
        y_mode,
        baseline_index,
        baseline.value if baseline else None,
        meta.condition,
        meta.metric,
        meta.unit,
        meta.is_zh,
        meta.dark_theme,
        meta.baseline_name,
        meta.reference_lines,
        series_disqualified_ids,
        write_svg,
        dpi,
        wide_layout,
        round(viewport_aspect, 2) if viewport_aspect else None,
        obs_sig,
    )
    m_axis_sig = _axis_resource_signature(milestones_axis, meta)
    s_axis_sig = _axis_resource_signature(search_axis, meta)
    m_q_sec = None if milestones_axis == "step" else q_sec
    s_q_sec = None if search_axis == "step" else q_sec
    m_dig = hashlib.blake2b(
        repr(("m", milestones_axis, m_q_sec, m_axis_sig, base_sig)).encode("utf-8"),
        digest_size=16,
    ).hexdigest()
    s_dig = hashlib.blake2b(
        repr(("s", search_axis, s_q_sec, s_axis_sig, base_sig)).encode("utf-8"),
        digest_size=16,
    ).hexdigest()
    return render_meta, m_dig, s_dig


def _build_worker_job(
    *,
    kind: str,
    output_png: Path,
    write_svg: bool,
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    x_axis: ResolvedXAxis,
    dpi: int,
    wide_layout: bool,
    viewport_aspect: float | None,
) -> dict[str, object]:
    tl_dict = (
        asdict(meta.activity_timeline)
        if (
            x_axis == "time"
            and meta.activity_timeline is not None
            and meta.activity_timeline.has_lanes
        )
        else None
    )
    common: dict[str, object] = {
        "kind": kind,
        "output_png": str(output_png),
        "output_svg": str(output_png.with_suffix(".svg")) if write_svg else None,
        "title": title,
        "condition": meta.condition,
        "metric": meta.metric,
        "unit": meta.unit,
        "is_zh": meta.is_zh,
        "dark_theme": meta.dark_theme,
        "dpi": dpi,
        "wide_layout": wide_layout,
        "viewport_aspect": viewport_aspect,
        "x_axis": x_axis,
        "is_continuous": x_axis in CONTINUOUS_X_AXES,
        "direction": scale.direction,
        "plot_direction": scale.plot_direction,
        "y_mode": scale.y_mode,
        "y_label": scale.y_label,
        "baseline_raw": scale.baseline_raw,
        "baseline_y": scale.baseline_y,
        "reference_lines": [
            [lbl, val, scale.transform(val), scale.badge_text(val, mathtext=False)]
            for lbl, val in meta.reference_lines
        ],
        "activity_timeline": tl_dict,
    }
    if kind == "milestones":
        stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
        xs, end_x, x_label, unit_suffix = resolve_milestone_coordinates(
            stops, observations, baseline, meta, x_axis=x_axis
        )
        common.update(
            {
                "x_label": x_label,
                "unit_suffix": unit_suffix,
                "end_x": end_x,
                "stops": [
                    {
                        "x": x,
                        "y": s.y,
                        "raw": s.raw_value,
                        "badge": scale.badge_text(s.raw_value, mathtext=False),
                        "label": "" if s.is_baseline else s.label,
                        "is_baseline": s.is_baseline,
                    }
                    for x, s in zip(xs, stops, strict=True)
                ],
            }
        )
    else:
        valid_rows = [
            r
            for r in observations
            if r.measurement.status == "valid"
            and r.measurement.value is not None
            and scale.transform(r.measurement.value) is not None
        ]
        ref_rows = [
            r
            for r in observations
            if r.measurement.status == "reference"
            and r.measurement.value is not None
            and scale.transform(r.measurement.value) is not None
        ]
        x_by_row, base_x, end_x, x_label, unit_suffix = resolve_search_coordinates(
            observations, baseline, meta, x_axis=x_axis
        )
        disqualified_ids = frozenset(
            e.exploration_id for e in meta.resource_ledger if e.is_disqualified
        )
        jumps, step_xs, step_ys = compute_search_frontier(
            valid_rows,
            baseline,
            scale,
            direction,
            x_by_row=x_by_row,
            baseline_x=base_x,
            end_x=end_x,
            disqualified_ids=disqualified_ids,
        )
        jump_ids = {j.exploration_id for j in jumps if not j.is_baseline}
        trials = [
            [
                x_by_row[id(r)],
                ty,
                bool(getattr(r, "is_disqualified", False)) or r.exploration_id in disqualified_ids,
            ]
            for r in (*valid_rows, *ref_rows)
            if (
                (r.exploration_id != BASELINE_ID and r.exploration_id not in jump_ids)
                or r.measurement.status == "reference"
            )
            and (ty := scale.transform(r.measurement.value)) is not None
        ]
        common.update(
            {
                "x_label": x_label,
                "unit_suffix": unit_suffix,
                "baseline_x": base_x,
                "end_x": end_x,
                "step_xs": step_xs,
                "step_ys": step_ys,
                "trials": trials,
                "jumps": [
                    {
                        "x": j.x,
                        "y": j.y,
                        "raw": j.raw_value,
                        "badge": scale.badge_text(j.raw_value, mathtext=False),
                        "label": j.label,
                        "is_baseline": j.is_baseline,
                    }
                    for j in jumps
                ],
            }
        )
    return common
