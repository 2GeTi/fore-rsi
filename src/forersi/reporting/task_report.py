# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Markdown and progress-chart publication for session `report.md` snapshots."""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from loguru import logger

from forersi.agent_runtimes.usage.store import localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    session_overhead_usage,
)
from forersi.config import WorkflowConfig
from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import replace_path, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.prompt_renderer import render_prompt
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
    format_item_execution_efficiency,
    format_minute_duration,
    format_seconds,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskBudgets
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ReferenceLandmark,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeEntry, KnowledgeStore
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports

from . import (
    BASELINE_ID,
    CatalogMetricEntry,
    ComparisonKey,
    Observation,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    format_catalog_external_anchor_clauses,
    format_catalog_unbeaten_streak,
    format_improvement_percent,
    format_report_outcome,
    group_measurements,
    improvement_percent,
    match_active_landmarks_for_key,
    parse_catalog_entries,
    resolve_catalog_leader_ids,
)
from .chart_cache import (
    SERIES_DIGEST_PREFIX,
    build_chart_pair_keys,
    build_chart_series_digest,
    chart_cache_key_digest,
    is_chart_series_on_disk_fresh,
    is_target_chart_pair_on_disk_fresh,
    record_disk_chart_digests,
)
from .chart_layout import build_chart_session_meta, has_meaningful_time_axis
from .chart_worker import ChartWorkerTask
from .frontier_brief import write_frontier_brief

__all__ = [
    "REPORT_ASSETS_DIRECTORY",
    "comparison_asset_stems",
    "format_report_metric_value",
    "format_report_outcome",
    "write_task_report",
]

REPORT_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
REPORT_ASSETS_DIRECTORY = Path("report_assets")
MAX_REPORT_METRIC_COLUMNS = 6
MAX_REPORT_EXPLORATIONS_ROWS = 60
MAX_REPORT_CONDITION_ROWS = 40
MAX_REPORT_USAGE_NODE_ROWS = 25
_CHART_WORKER_TIMEOUT_SECONDS = 120.0
_CHART_WORKER_REQUEST_NAME = ".chart-worker-request.pkl"
_CHART_WORKER_RESULT_NAME = ".chart-worker-result.json"
_STAGING_DIR_PREFIX = ".task-report-"
_STALE_STAGING_DIR_MAX_AGE_SECONDS = max(300.0, _CHART_WORKER_TIMEOUT_SECONDS * 2.0)

ZH_STATUS_NAMES: dict[str, str] = {
    "pending_confirmation": "待确认",
    "approved": "已批准",
    "rejected": "已拒绝",
    "exploring": "探索中",
    "queued_for_experiment": "排队中",
    "experimenting": "实验中",
    "retired": "未采纳",
    "mature": "已成熟",
}

EN_STATUS_NAMES: dict[str, str] = {
    "queued_for_experiment": "queued",
}


def write_task_report(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_store: KnowledgeStore | None = None,
    write_brief: bool = True,
    render_charts: bool = True,
    chart_abort_event: threading.Event | None = None,
) -> Path:
    """Render `report.md` and PNG/SVG progress charts from one `pool` and usage snapshot.

    Called serialized by `BaseWorkflow.publish_task_report` whenever exploration state,
    measurements, or task completion changes. Writes `<session>/report.md`, `report_assets/*`,
    and (when `write_brief=True`) `explorations/frontier_brief.md`; returns `report.md`.

    Atomic staging & publication flow:
        pool.list() --> group_measurements(items) & collect_session_usage()
            --> [write_brief] publish `explorations/frontier_brief.md`
            --> [groups] open TemporaryDirectory inside `report_assets/`
                --> render_comparisons(): write PNG/SVG charts into staging directory
            --> render Jinja template `task_report.md.j2` in memory
            --> replace_path() every staged asset into `report_assets/` (same filesystem)
            --> write_private_text(`report.md`) & prune superseded `.png`/`.svg` assets
    """
    directory = pool.directory.parent
    report_path = directory / "report.md"
    items = pool.list()
    if usage is None:
        usage = collect_session_usage(directory, items=items)
    baseline_index, groups = group_measurements(
        items,
        include_stage_history=True,
        current_elapsed_seconds=usage.active_seconds,
    )
    groups = comparable_groups(items, groups)
    canonical_base_sigs = {
        (
            obs.measurement.metric.strip().lower(),
            obs.measurement.unit.strip().lower(),
            f"{float(obs.measurement.value):.6g}",
        )
        for obs_list in groups.values()
        for obs in obs_list
        if obs.exploration_id == BASELINE_ID
        and obs.measurement.status == "valid"
        and obs.measurement.value is not None
    }
    groups = {
        k: obs_list
        for k, obs_list in groups.items()
        if any(obs.exploration_id != BASELINE_ID for obs in obs_list)
        or any(obs.measurement.status == "valid" for obs in obs_list)
        or not all(
            obs.measurement.value is not None
            and not (obs.measurement.scope and obs.measurement.scope.strip().lower() != "global")
            and (
                obs.measurement.metric.strip().lower(),
                obs.measurement.unit.strip().lower(),
                f"{float(obs.measurement.value):.6g}",
            )
            in canonical_base_sigs
            for obs in obs_list
        )
    }
    is_zh = contains_cjk(goal)
    paused = bool(outcome)
    explorations = build_report_exploration_rows(
        pool,
        directory,
        items,
        active_seconds=usage.active_seconds,
        is_zh=is_zh,
        paused=paused,
    )

    baseline_name = (
        items[baseline_index].name
        if baseline_index is not None and 0 <= baseline_index < len(items)
        else ""
    )
    resolved_kb = knowledge_store if knowledge_store is not None else KnowledgeStore(directory)
    if write_brief:
        write_frontier_brief(
            pool,
            goal,
            outcome=outcome,
            items=items,
            usage=usage,
            knowledge_store=resolved_kb,
        )

    needs_assets = bool(groups) and render_charts
    assets_directory = directory / REPORT_ASSETS_DIRECTORY
    if needs_assets:
        assets_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage: stage temporary assets inside `assets_directory` so `replace_path` stays on one
    # filesystem and never leaves partial files or broken Markdown links if rendering fails.
    with (
        TemporaryDirectory(prefix=_STAGING_DIR_PREFIX, dir=assets_directory)
        if needs_assets
        else nullcontext()
    ) as temporary:
        staging = Path(temporary) if temporary is not None else None
        comparisons, staged_digest_updates, staged_asset_names = (
            render_comparisons(
                staging,
                groups,
                baseline_index,
                items=items,
                is_zh=is_zh,
                total_explorations=len(items),
                usage=usage,
                baseline_name=baseline_name,
                reference_landmarks=read_reference_landmarks(directory),
                cache_directory=assets_directory,
                session_directory=directory,
                include_alternate_axes=paused,
                incremental_series_reuse=not paused,
                render_charts=render_charts,
                chart_abort_event=chart_abort_event,
            )
            if groups
            else ([], {}, set())
        )
        catalog_entries = parse_catalog_entries(pool.comparison_catalog())
        valid_leaders, reference_leaders = resolve_catalog_leader_ids(catalog_entries)
        leader_ids = set(valid_leaders | reference_leaders)
        displayed_explorations = select_bounded_report_explorations(
            explorations,
            items=items,
            leader_ids=leader_ids,
        )
        condition_tables = build_condition_tables(
            comparisons,
            explorations,
            leader_ids=leader_ids,
        )
        canonical_catalog = [e for e in catalog_entries if e.is_canonical_series]
        scoped_catalog = [e for e in catalog_entries if not e.is_canonical_series]
        metric_progress = build_metric_progress_rows(canonical_catalog, is_zh=is_zh)
        scoped_ladder_progress = build_metric_progress_rows(scoped_catalog, is_zh=is_zh)
        has_external_landmarks = any(
            bool(row.get("external")) for row in (*metric_progress, *scoped_ladder_progress)
        )
        eff_budget = resolve_effective_session_budget_and_usage(directory, own_usage=usage)
        efficiency_cost = build_efficiency_cost_context(
            usage,
            is_zh=is_zh,
            explorations=explorations,
            items=items,
            budgets=eff_budget.budgets,
            combined_usage=eff_budget.combined_usage if eff_budget.is_coupled else None,
        )
        session_kb_entries = format_knowledge_report_entries(
            directory, list(resolved_kb.list_session())
        )
        mounted_kb_summary = format_mounted_knowledge_summary(
            list(resolved_kb.list_packages()),
            is_zh=is_zh,
        )
        watchdog_paths = WatchdogReports(directory).list()
        latest_watchdog = (
            {
                "number": len(watchdog_paths),
                "url": quote(watchdog_paths[-1].relative_to(directory).as_posix()),
            }
            if watchdog_paths
            else None
        )
        formatted_outcome = format_report_outcome(outcome, is_zh=is_zh)
        operator_blocker = _detect_live_operator_blocker(
            directory,
            pool=pool,
            formatted_outcome=formatted_outcome,
            is_zh=is_zh,
        )
        contents = render_prompt(
            REPORT_TEMPLATE,
            {
                "goal": goal.strip(),
                "is_zh": is_zh,
                "paused": paused,
                "outcome": formatted_outcome,
                "operator_blocker": operator_blocker,
                "latest_watchdog": latest_watchdog,
                "metric_progress": metric_progress,
                "scoped_ladder_progress": scoped_ladder_progress,
                "has_external_landmarks": has_external_landmarks,
                "efficiency_cost": efficiency_cost,
                "explorations": displayed_explorations,
                "total_explorations_count": len(explorations),
                "knowledge_entries": session_kb_entries,
                "mounted_knowledge_summary": mounted_kb_summary,
                "comparisons": comparisons,
                "condition_tables": condition_tables,
                "markdown_cell": escape_markdown_cell,
            },
        )
        active_files: set[str] = set()
        for group in comparisons:
            for url_key in (
                "milestones_url",
                "milestones_svg_url",
                "search_url",
                "search_svg_url",
                "milestones_time_url",
                "milestones_time_svg_url",
                "search_step_url",
                "search_step_svg_url",
            ):
                raw_url = group.get(url_key)
                if isinstance(raw_url, str) and raw_url:
                    active_files.add(Path(raw_url).name)
        if staging is not None:
            for asset_name in sorted(staged_asset_names):
                asset = staging / asset_name
                if asset.is_file() and asset.suffix in {".png", ".svg"}:
                    active_files.add(asset.name)
                    replace_path(asset, assets_directory / asset.name)
            if staged_digest_updates:
                record_disk_chart_digests(assets_directory, assets_directory, staged_digest_updates)
        normalized_contents = re.sub(r"\n{3,}", "\n\n", contents).rstrip() + "\n"
        write_private_text(report_path, normalized_contents)
        if assets_directory.is_dir():
            for existing in assets_directory.iterdir():
                if (
                    existing.is_file()
                    and existing.suffix in {".png", ".svg"}
                    and existing.name not in active_files
                ):
                    existing.unlink(missing_ok=True)
            _prune_stale_staging_directories(assets_directory, active_staging=staging)
            if active_files:
                record_disk_chart_digests(assets_directory, assets_directory, {})
    return report_path


def comparison_asset_stems(
    keys: Sequence[ComparisonKey],
) -> dict[ComparisonKey, str]:
    """Map sorted `ComparisonKey`s to deterministic collision-free `report_assets/` filename stems.

    Called by `render_comparisons` and `ProgressChartsView` so report Markdown links and inline
    terminal chart lookups resolve identical file stems.
    """
    stems: dict[ComparisonKey, str] = {}
    slugs: Counter[str] = Counter()
    for key in sorted(keys):
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        suffix = f"--{slugs[slug]}" if slugs[slug] > 1 else ""
        stems[key] = f"{slug}{suffix}"
    return stems


def format_report_metric_value(value: object) -> str:
    """Format numeric metric values cleanly for human-facing `report.md` tables."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value == 0.0:
            return "0"
        abs_value = abs(value)
        if abs_value >= 1000.0:
            return f"{value:,.2f}".rstrip("0").rstrip(".")
        if abs_value >= 1.0:
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return f"{value:.4g}"
    return str(value)


def build_report_exploration_rows(
    pool: ExplorationPool,
    directory: Path,
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None,
    is_zh: bool,
    paused: bool,
) -> list[dict[str, object]]:
    """Build template context rows for every registered exploration item in `items`."""
    explorations: list[dict[str, object]] = []
    for item in items:
        exploration_id = item.exploration_id
        assert exploration_id is not None
        location = pool.item_directory(exploration_id, item.name).relative_to(directory)
        progress_url = quote((location / PROGRESS_FILENAME).as_posix())
        node_dur = item.node_duration_seconds(active_seconds)
        raw_conclusion = (
            (item.branch_stop_reason or item.analysis_summary)
            if item.status in ("retired", "rejected")
            else (item.analysis_summary or item.branch_stop_reason)
        )
        explorations.append(
            {
                "id": exploration_id,
                "progress_url": progress_url,
                "parents": (
                    ", ".join(f"#{pid}" for pid in item.parent_exploration_ids)
                    if item.parent_exploration_ids
                    else "—"
                ),
                "name": item.name,
                "record_url": quote((location / item.exploration_record_path).as_posix()),
                "status": format_report_status(
                    item.status,
                    is_zh=is_zh,
                    paused=paused and item.status in ACTIVE_EXPLORATION_STATUSES,
                ),
                "duration": format_report_node_duration(
                    item,
                    node_duration_seconds=node_dur,
                    is_zh=is_zh,
                ),
                "duration_seconds": node_dur,
                "reused_from": item.reused_from,
                "branch_stop_reason": item.branch_stop_reason,
                "cleanup_pending": item.cleanup_pending,
                "experiment": compact_report_cell(
                    experiment_outcome(item, is_zh=is_zh, paused=paused), max_chars=200
                ),
                "analysis": (
                    compact_report_cell(raw_conclusion, max_chars=220) if raw_conclusion else None
                ),
                "adopted_conditions": item.adopted_conditions,
                "is_baseline": exploration_id == BASELINE_ID,
            }
        )
    return explorations


def _prune_stale_staging_directories(
    assets_directory: Path,
    *,
    active_staging: Path | None,
) -> None:
    """Remove abandoned `.task-report-*` directories left behind by abruptly killed hosts."""
    cutoff = time.time() - _STALE_STAGING_DIR_MAX_AGE_SECONDS
    for entry in assets_directory.iterdir():
        if (
            entry == active_staging
            or not entry.name.startswith(_STAGING_DIR_PREFIX)
            or not entry.is_dir()
            or entry.is_symlink()
        ):
            continue
        with suppress(OSError):
            if entry.stat().st_mtime <= cutoff:
                shutil.rmtree(entry, ignore_errors=True)


def _nonempty_file(path: Path) -> bool:
    """Return `True` when `path` exists as a non-empty regular file."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _staged_pair_complete(staging: Path, png_name: str) -> bool:
    """Return `True` when both `png_name` and its sibling `.svg` are non-empty inside `staging`."""
    png_path = staging / png_name
    return _nonempty_file(png_path) and _nonempty_file(png_path.with_suffix(".svg"))


def _read_chart_worker_result(
    result_path: Path,
    staging: Path,
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    """Load verified rendered group metadata and staged-only digests from `result_path`."""
    if not result_path.is_file():
        return {}, {}
    parsed = json.loads(result_path.read_text(encoding="utf-8"))
    raw_rendered = parsed.get("rendered") if isinstance(parsed, dict) else None
    raw_digests = parsed.get("digests") if isinstance(parsed, dict) else None
    if not isinstance(raw_rendered, dict) or not isinstance(raw_digests, dict):
        raise RuntimeError("Off-process chart worker returned malformed result metadata.")

    verified_rendered: dict[str, dict[str, object]] = {}
    verified_png_names: set[str] = set()
    for raw_stem, raw_row in raw_rendered.items():
        if not isinstance(raw_row, dict):
            continue
        milestones = raw_row.get("milestones")
        search = raw_row.get("search")
        if not isinstance(milestones, str) or not isinstance(search, str):
            continue
        if not (
            _staged_pair_complete(staging, milestones) and _staged_pair_complete(staging, search)
        ):
            continue
        verified_alt: list[str] | None = None
        raw_alt = raw_row.get("alt")
        if (
            isinstance(raw_alt, list)
            and len(raw_alt) == 2
            and isinstance(raw_alt[0], str)
            and isinstance(raw_alt[1], str)
            and _staged_pair_complete(staging, raw_alt[0])
            and _staged_pair_complete(staging, raw_alt[1])
        ):
            verified_alt = [raw_alt[0], raw_alt[1]]
            verified_png_names.update(verified_alt)
        verified_png_names.add(milestones)
        verified_png_names.add(search)
        verified_rendered[str(raw_stem)] = {
            "milestones": milestones,
            "search": search,
            "alt": verified_alt,
        }

    verified_digests = {
        str(k): str(v)
        for k, v in raw_digests.items()
        if str(k).removeprefix(SERIES_DIGEST_PREFIX) in verified_png_names
    }
    return verified_rendered, verified_digests


def _terminate_chart_worker_process(proc: subprocess.Popen[bytes], *, wait_seconds: float = 1.5) -> None:
    """Terminate an isolated chart worker process cleanly, escalating to `kill()` on stall."""
    if proc.poll() is not None:
        return
    with suppress(OSError):
        proc.terminate()
    try:
        proc.wait(timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            proc.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=wait_seconds)


def _run_chart_worker_subprocess(
    staging: Path,
    *,
    cache_directory: Path | None,
    tasks: Sequence[ChartWorkerTask],
    abort_event: threading.Event | None = None,
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    """Run dirty Matplotlib chart rendering in an isolated single-threaded child process."""
    if abort_event is not None and abort_event.is_set():
        raise InterruptedError("Off-process chart worker aborted before launch for shutdown.")
    request_path = staging / _CHART_WORKER_REQUEST_NAME
    result_path = staging / _CHART_WORKER_RESULT_NAME
    stderr_path = staging / ".chart-worker.stderr"
    with request_path.open("wb") as handle:
        pickle.dump(
            {
                "staging": str(staging),
                "cache_directory": str(cache_directory) if cache_directory is not None else None,
                "tasks": list(tasks),
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    child_env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "NUMPY_MADVISE_HUGEPAGE": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    with stderr_path.open("wb") as stderr_handle:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi.reporting.chart_worker",
                str(request_path),
                str(result_path),
            ],
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_handle,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        deadline = time.monotonic() + _CHART_WORKER_TIMEOUT_SECONDS
        try:
            while True:
                if abort_event is not None and abort_event.is_set():
                    _terminate_chart_worker_process(proc)
                    raise InterruptedError(
                        "Off-process chart worker aborted for workflow shutdown."
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _terminate_chart_worker_process(proc, wait_seconds=2.0)
                    raise TimeoutError(
                        f"Off-process chart worker timed out after {_CHART_WORKER_TIMEOUT_SECONDS:.0f}s."
                    )
                wait_slice = min(remaining, 0.25) if abort_event is not None else remaining
                try:
                    proc.wait(timeout=wait_slice)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            _terminate_chart_worker_process(proc)
            raise

    if proc.returncode != 0 or not result_path.is_file():
        stderr_text = ""
        with suppress(OSError):
            stderr_text = stderr_path.read_bytes().decode("utf-8", errors="replace").strip()[-600:]
        raise RuntimeError(
            f"Off-process chart worker exited with status {proc.returncode}: {stderr_text or 'no output'}"
        )
    return _read_chart_worker_result(result_path, staging)


def _resolve_existing_disk_chart_urls(
    cache_directory: Path | None,
    *,
    milestones_name: str,
    search_name: str,
    alt_pair_names: tuple[str, str] | None,
) -> dict[str, str | None]:
    """Build URL fields pointing only to pre-existing non-empty chart assets on disk."""
    if cache_directory is None or not cache_directory.is_dir():
        return {
            "milestones_url": None,
            "milestones_svg_url": None,
            "search_url": None,
            "search_svg_url": None,
            "milestones_time_url": None,
            "milestones_time_svg_url": None,
            "search_step_url": None,
            "search_step_svg_url": None,
        }

    def existing_pair(png_name: str) -> tuple[str | None, str | None]:
        png_url = (
            (REPORT_ASSETS_DIRECTORY / png_name).as_posix()
            if _nonempty_file(cache_directory / png_name)
            else None
        )
        svg_name = Path(png_name).with_suffix(".svg").name
        svg_url = (
            (REPORT_ASSETS_DIRECTORY / svg_name).as_posix()
            if _nonempty_file(cache_directory / svg_name)
            else None
        )
        return png_url, svg_url

    m_url, m_svg = existing_pair(milestones_name)
    s_url, s_svg = existing_pair(search_name)
    mt_url: str | None = None
    mt_svg: str | None = None
    ss_url: str | None = None
    ss_svg: str | None = None
    if alt_pair_names is not None:
        mt_url, mt_svg = existing_pair(alt_pair_names[0])
        ss_url, ss_svg = existing_pair(alt_pair_names[1])
    return {
        "milestones_url": m_url,
        "milestones_svg_url": m_svg,
        "search_url": s_url,
        "search_svg_url": s_svg,
        "milestones_time_url": mt_url,
        "milestones_time_svg_url": mt_svg,
        "search_step_url": ss_url,
        "search_step_svg_url": ss_svg,
    }


def render_comparisons(
    staging: Path | None,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
    *,
    items: Sequence[ExplorationItem] = (),
    is_zh: bool = False,
    total_explorations: int = 0,
    usage: SessionUsageSummary | None = None,
    baseline_name: str = "",
    reference_landmarks: Sequence[ReferenceLandmark] = (),
    cache_directory: Path | None = None,
    session_directory: Path | None = None,
    include_alternate_axes: bool = True,
    incremental_series_reuse: bool = False,
    render_charts: bool = True,
    chart_abort_event: threading.Event | None = None,
) -> tuple[list[dict[str, object]], dict[str, str], set[str]]:
    """Generate milestone and search PNG/SVG charts incrementally in an isolated subprocess.

    Called by `write_task_report` for sorted `ComparisonKey` groups. Checks on-disk freshness
    in pure Python first so unchanged metric groups stay untouched in `report_assets/` (zero
    Matplotlib/NumPy imports and zero host GIL blocking), dispatching only dirty groups to the
    isolated `forersi.reporting.chart_worker` subprocess. On worker timeout or failure, salvages
    any completed groups from `staging` and retains existing on-disk charts for deferred groups
    without ever falling back to in-process Matplotlib rendering.
    """
    stems_by_key = comparison_asset_stems(list(groups))
    base_meta = build_chart_session_meta(
        condition="",
        metric="",
        unit="",
        is_zh=is_zh,
        items=items,
        usage=usage,
        baseline_name=baseline_name,
        include_stage_history=True,
        session_directory=session_directory,
    )
    if total_explorations > base_meta.total_explorations:
        base_meta = replace(base_meta, total_explorations=total_explorations)
    sorted_items = sorted(groups.items())

    prepared: list[dict[str, object]] = []
    dirty_tasks: list[ChartWorkerTask] = []
    reused_outputs: dict[str, tuple[str, str, tuple[str, str] | None]] = {}
    expected_outputs: dict[str, tuple[str, str, tuple[str, str] | None]] = {}

    for key, observations in sorted_items:
        condition, metric, unit, direction = key
        objective = (
            ("越高越好" if direction == "higher" else "越低越好")
            if is_zh
            else ("Higher is better" if direction == "higher" else "Lower is better")
        )
        title = f"{condition} / {metric} ({unit})" if unit else f"{condition} / {metric}"
        stem = stems_by_key[key]
        baseline = comparison_baseline(observations, baseline_index)
        baseline_source = baseline.source.exploration_id if baseline is not None else None
        baseline_value = baseline.value if baseline is not None else None
        matched_refs = tuple(
            (lm.label, lm.value) for lm in match_active_landmarks_for_key(key, reference_landmarks)
        )
        chart_meta = replace(
            base_meta,
            condition=condition,
            metric=metric,
            unit=unit,
            reference_lines=matched_refs,
        )
        chart_title = f"{title} ({objective})"
        has_time = has_meaningful_time_axis(observations, baseline, chart_meta)
        milestones_name = f"{stem}-milestones.png"
        search_name = f"{stem}-search.png"
        alt_pair_names = (
            (f"{stem}-time-milestones.png", f"{stem}-step-search.png")
            if (include_alternate_axes and has_time)
            else None
        )
        series_digest = build_chart_series_digest(
            title=chart_title,
            direction=direction,
            y_mode="raw",
            observations=observations,
            baseline_index=baseline_index,
            baseline=baseline,
            meta=chart_meta,
            has_time=has_time,
        )

        is_fresh = False
        if cache_directory is not None and cache_directory.is_dir():
            if incremental_series_reuse:
                expected_pngs = [milestones_name, search_name]
                if alt_pair_names is not None:
                    expected_pngs.extend(alt_pair_names)
                is_fresh = is_chart_series_on_disk_fresh(
                    cache_directory,
                    png_names=expected_pngs,
                    series_digest=series_digest,
                    write_svg=True,
                )
            else:
                _, m_key, s_key = build_chart_pair_keys(
                    milestones_stem=Path(milestones_name).stem,
                    search_stem=Path(search_name).stem,
                    milestones_axis="step",
                    search_axis="time" if has_time else "step",
                    y_mode="raw",
                    title=chart_title,
                    direction=direction,
                    observations=observations,
                    baseline_index=baseline_index,
                    baseline=baseline,
                    meta=chart_meta,
                    write_svg=True,
                    animate=True,
                    dpi=240,
                    wide_layout=False,
                )
                primary_fresh = is_target_chart_pair_on_disk_fresh(
                    cache_directory,
                    milestones_name=milestones_name,
                    milestones_digest=chart_cache_key_digest(m_key),
                    search_name=search_name,
                    search_digest=chart_cache_key_digest(s_key),
                    write_svg=True,
                )
                if primary_fresh and alt_pair_names is not None:
                    _, am_key, as_key = build_chart_pair_keys(
                        milestones_stem=Path(alt_pair_names[0]).stem,
                        search_stem=Path(alt_pair_names[1]).stem,
                        milestones_axis="time",
                        search_axis="step",
                        y_mode="raw",
                        title=chart_title,
                        direction=direction,
                        observations=observations,
                        baseline_index=baseline_index,
                        baseline=baseline,
                        meta=chart_meta,
                        write_svg=True,
                        animate=True,
                        dpi=240,
                        wide_layout=False,
                    )
                    is_fresh = is_target_chart_pair_on_disk_fresh(
                        cache_directory,
                        milestones_name=alt_pair_names[0],
                        milestones_digest=chart_cache_key_digest(am_key),
                        search_name=alt_pair_names[1],
                        search_digest=chart_cache_key_digest(as_key),
                        write_svg=True,
                    )
                else:
                    is_fresh = primary_fresh

        expected_outputs[stem] = (milestones_name, search_name, alt_pair_names)
        if render_charts and staging is not None:
            if is_fresh:
                reused_outputs[stem] = (milestones_name, search_name, alt_pair_names)
            else:
                dirty_tasks.append(
                    ChartWorkerTask(
                        stem=stem,
                        chart_title=chart_title,
                        direction=direction,
                        observations=tuple(observations),
                        baseline_index=baseline_index,
                        baseline=baseline,
                        meta=chart_meta,
                        include_alternate_axes=include_alternate_axes,
                        series_digest=series_digest,
                    )
                )

        results: dict[str, dict[str, object]] = {}
        for row in observations:
            if row.stage is not None:
                continue
            measurement = row.measurement
            improvement = (
                None
                if row.exploration_id == BASELINE_ID
                else improvement_percent(measurement, baseline)
            )
            results[row.exploration_id] = {
                "measurement": measurement,
                "formatted_value": (
                    format_report_metric_value(measurement.value)
                    if measurement.value is not None
                    else None
                ),
                "improvement": improvement,
                "improvement_label": (
                    format_improvement_percent(improvement) if improvement is not None else None
                ),
            }

        prepared.append(
            {
                "stem": stem,
                "condition": condition,
                "metric_label": f"{metric} ({unit})" if unit else metric,
                "title": title,
                "objective": objective,
                "direction": direction,
                "baseline": baseline_value,
                "baseline_formatted": (
                    format_report_metric_value(baseline_value)
                    if baseline_value is not None
                    else None
                ),
                "baseline_source": baseline_source,
                "results": results,
            }
        )

    rendered_map: dict[str, dict[str, object]] = {}
    digest_updates: dict[str, str] = {}
    if render_charts and staging is not None and dirty_tasks:
        try:
            rendered_map, digest_updates = _run_chart_worker_subprocess(
                staging,
                cache_directory=cache_directory,
                tasks=dirty_tasks,
                abort_event=chart_abort_event,
            )
        except (OSError, RuntimeError, TimeoutError, ValueError, json.JSONDecodeError) as error:
            # Invariant: Never import Matplotlib/NumPy into the workflow host on worker failure.
            # Salvage any completed groups from staging, keep existing on-disk charts for deferred
            # groups, publish `report.md` normally, and let the next incremental pass retry them.
            with suppress(OSError, RuntimeError, ValueError, json.JSONDecodeError):
                rendered_map, digest_updates = _read_chart_worker_result(
                    staging / _CHART_WORKER_RESULT_NAME,
                    staging,
                )
            salvaged = sum(1 for task in dirty_tasks if task.stem in rendered_map)
            deferred = len(dirty_tasks) - salvaged
            log_fn = logger.info if isinstance(error, InterruptedError) else logger.warning
            log_fn(
                "Off-process chart render stopped ({}); salvaged {}/{} dirty group(s) and deferred "
                "{} group(s) to the next refresh while keeping existing on-disk charts and "
                "avoiding in-process Matplotlib rendering.",
                error,
                salvaged,
                len(dirty_tasks),
                deferred,
            )

    def asset_url(filename: str) -> str:
        return (REPORT_ASSETS_DIRECTORY / filename).as_posix()

    def svg_url(png_filename: str) -> str:
        return (
            REPORT_ASSETS_DIRECTORY / Path(png_filename).with_suffix(".svg").name
        ).as_posix()

    sections: list[dict[str, object]] = []
    staged_asset_names: set[str] = set()
    for entry in prepared:
        stem = str(entry.pop("stem"))
        if stem in reused_outputs:
            milestones, search, alt_charts = reused_outputs[stem]
            entry.update(
                {
                    "milestones_url": asset_url(milestones),
                    "milestones_svg_url": svg_url(milestones),
                    "search_url": asset_url(search),
                    "search_svg_url": svg_url(search),
                    "milestones_time_url": (
                        asset_url(alt_charts[0]) if alt_charts is not None else None
                    ),
                    "milestones_time_svg_url": (
                        svg_url(alt_charts[0]) if alt_charts is not None else None
                    ),
                    "search_step_url": (
                        asset_url(alt_charts[1]) if alt_charts is not None else None
                    ),
                    "search_step_svg_url": (
                        svg_url(alt_charts[1]) if alt_charts is not None else None
                    ),
                }
            )
        elif stem in rendered_map:
            row_out = rendered_map[stem]
            milestones = str(row_out["milestones"])
            search = str(row_out["search"])
            raw_alt = row_out.get("alt")
            alt_charts = (
                (str(raw_alt[0]), str(raw_alt[1]))
                if isinstance(raw_alt, list) and len(raw_alt) == 2
                else None
            )
            for png_name in (
                milestones,
                search,
                *(alt_charts if alt_charts is not None else ()),
            ):
                staged_asset_names.add(png_name)
                staged_asset_names.add(Path(png_name).with_suffix(".svg").name)
            entry.update(
                {
                    "milestones_url": asset_url(milestones),
                    "milestones_svg_url": svg_url(milestones),
                    "search_url": asset_url(search),
                    "search_svg_url": svg_url(search),
                    "milestones_time_url": (
                        asset_url(alt_charts[0]) if alt_charts is not None else None
                    ),
                    "milestones_time_svg_url": (
                        svg_url(alt_charts[0]) if alt_charts is not None else None
                    ),
                    "search_step_url": (
                        asset_url(alt_charts[1]) if alt_charts is not None else None
                    ),
                    "search_step_svg_url": (
                        svg_url(alt_charts[1]) if alt_charts is not None else None
                    ),
                }
            )
        else:
            exp_m, exp_s, exp_alt = expected_outputs[stem]
            entry.update(
                _resolve_existing_disk_chart_urls(
                    cache_directory,
                    milestones_name=exp_m,
                    search_name=exp_s,
                    alt_pair_names=exp_alt,
                )
            )
        sections.append(entry)
    return sections, digest_updates, staged_asset_names


def build_metric_progress_rows(
    entries: Sequence[CatalogMetricEntry],
    *,
    is_zh: bool,
) -> list[dict[str, str]]:
    """Format compact baseline and strongest-node summary rows for `report.md`."""
    if not any(
        entry.baseline_value is not None
        or entry.best_value is not None
        or entry.best_reference_value is not None
        for entry in entries
    ):
        return []

    rows: list[dict[str, str]] = []
    for entry in entries:
        arrow = "↑" if entry.direction == "higher" else "↓"
        unit_lbl = f" ({entry.unit})" if entry.unit else ""
        scope_prefix = (
            f"[{entry.scope}] " if entry.scope and entry.scope.lower() != "global" else ""
        )
        label = f"{scope_prefix}{entry.condition} / {entry.metric}{unit_lbl} {arrow}"

        if entry.baseline_value is not None:
            raw_src = (entry.baseline_source or "").strip()
            if raw_src and raw_src != "#0":
                if is_zh:
                    clean_src = raw_src.replace(" (reference)", "，参考")
                    clean_src = re.sub(r"\s*\(([^()]+)\)", r"，\1", clean_src)
                    src_note = f"（{clean_src}）"
                else:
                    clean_src = re.sub(r"\s*\(([^()]+)\)", r", \1", raw_src)
                    src_note = f" ({clean_src})"
            else:
                src_note = ""
            baseline_cell = f"{format_report_metric_value(entry.baseline_value)}{src_note}"
        elif entry.baseline_settled:
            baseline_cell = "#0 未测此项" if is_zh else "not measured on #0"
        else:
            baseline_cell = "待 #0 实验" if is_zh else "pending #0"

        ref_suffix = ""
        if entry.best_reference_value is not None and entry.best_reference_source is not None:
            ref_val_str = format_report_metric_value(entry.best_reference_value)
            ref_delta = (
                f", {entry.best_reference_vs_baseline}" if entry.best_reference_vs_baseline else ""
            )
            ref_suffix = (
                f"；快筛待转正 {entry.best_reference_source}: {ref_val_str}{ref_delta}"
                if is_zh
                else f"; ref {entry.best_reference_source}: {ref_val_str}{ref_delta}"
            )

        if entry.best_value is not None and entry.best_source is not None:
            best_val_str = format_report_metric_value(entry.best_value)
            parts = [entry.best_source]
            if entry.best_vs_baseline:
                parts.append(entry.best_vs_baseline)
            if streak := format_catalog_unbeaten_streak(
                entry.settled_since_best,
                entry.mature_since_best,
                is_zh=is_zh,
                style="report",
            ):
                parts.append(streak)
            best_cell = f"{best_val_str} ({', '.join(parts)}{ref_suffix})"
        elif entry.best_reference_value is not None and entry.best_reference_source is not None:
            ref_val_str = format_report_metric_value(entry.best_reference_value)
            ref_delta = (
                f" ({entry.best_reference_vs_baseline})" if entry.best_reference_vs_baseline else ""
            )
            best_cell = (
                f"—（快筛待转正 {entry.best_reference_source}: {ref_val_str}{ref_delta}）"
                if is_zh
                else f"— (ref {entry.best_reference_source}: {ref_val_str}{ref_delta})"
            )
        else:
            best_cell = "—"

        ext_clauses = format_catalog_external_anchor_clauses(entry, is_zh=is_zh)
        external_cell = ("；" if is_zh else "; ").join(ext_clauses)
        rows.append(
            {
                "label": label,
                "baseline": baseline_cell,
                "best": best_cell,
                "external": external_cell,
            }
        )
    return rows


def retain_bounded_report_rows(
    rows: Sequence[dict[str, object]],
    *,
    limit: int,
    pinned_ids: set[str],
    is_priority_row: Callable[[dict[str, object]], bool],
) -> list[dict[str, object]]:
    """Retain `pinned_ids`, then recent priority rows, then most-recent rows up to `limit`."""
    if len(rows) <= limit:
        return list(rows)
    selected_ids = set(pinned_ids)
    for row in reversed(rows):
        if len(selected_ids) >= limit:
            break
        eid = str(row["id"])
        if eid not in selected_ids and is_priority_row(row):
            selected_ids.add(eid)
    for row in reversed(rows):
        if len(selected_ids) >= limit:
            break
        selected_ids.add(str(row["id"]))
    return [row for row in rows if str(row["id"]) in selected_ids]


def select_bounded_report_explorations(
    explorations: Sequence[dict[str, object]],
    *,
    items: Sequence[ExplorationItem],
    leader_ids: set[str],
    limit: int = MAX_REPORT_EXPLORATIONS_ROWS,
) -> list[dict[str, object]]:
    """Keep `report.md` readable at 300-500 nodes by retaining baseline, active, leaders, mature, and recent rows."""
    if len(explorations) <= limit:
        return list(explorations)
    status_by_id = {
        item.exploration_id: item.status for item in items if item.exploration_id is not None
    }
    recent_stopped_ids = {
        str(row["id"]) for row in [r for r in explorations if r.get("branch_stop_reason")][-12:]
    }
    pinned_ids = {
        str(row["id"])
        for row in explorations
        if row.get("is_baseline")
        or row.get("cleanup_pending")
        or str(row["id"]) in recent_stopped_ids
        or str(row["id"]) in leader_ids
        or status_by_id.get(str(row["id"])) in ACTIVE_EXPLORATION_STATUSES
    }
    return retain_bounded_report_rows(
        explorations,
        limit=limit,
        pinned_ids=pinned_ids,
        is_priority_row=lambda row: bool(
            row.get("adopted_conditions") or status_by_id.get(str(row["id"])) == "mature"
        ),
    )


def build_condition_tables(
    comparisons: list[dict[str, object]],
    explorations: list[dict[str, object]],
    *,
    leader_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    """Group `comparisons` by `condition` and chunk columns/rows so Markdown tables stay readable."""
    by_condition: dict[str, list[dict[str, object]]] = {}
    for group in comparisons:
        by_condition.setdefault(str(group["condition"]), []).append(group)
    pinned_leaders = leader_ids or set()

    tables: list[dict[str, object]] = []
    for cond, cond_groups in by_condition.items():
        ordered = sorted(
            cond_groups,
            key=lambda g: (0 if g["direction"] == "higher" else 1, str(g["metric_label"])),
        )
        measured_ids = {
            eid for g in ordered if isinstance(res_map := g.get("results"), dict) for eid in res_map
        }
        if not measured_ids:
            continue
        rows = [item for item in explorations if item["is_baseline"] or item["id"] in measured_ids]
        total_rows = len(rows)
        rows = retain_bounded_report_rows(
            rows,
            limit=MAX_REPORT_CONDITION_ROWS,
            pinned_ids={
                str(row["id"])
                for row in rows
                if row.get("is_baseline") or str(row["id"]) in pinned_leaders
            },
            is_priority_row=lambda row: bool(row.get("adopted_conditions")),
        )
        chunks = [
            ordered[idx : idx + MAX_REPORT_METRIC_COLUMNS]
            for idx in range(0, len(ordered), MAX_REPORT_METRIC_COLUMNS)
        ]
        tables.append(
            {
                "condition": cond,
                "group_chunks": chunks,
                "rows": rows,
                "total_rows": total_rows,
            }
        )
    return tables


def build_efficiency_cost_context(
    usage: SessionUsageSummary,
    *,
    is_zh: bool,
    explorations: Sequence[dict[str, object]] = (),
    items: Sequence[ExplorationItem] = (),
    budgets: TaskBudgets | None = None,
    combined_usage: SessionUsageSummary | None = None,
) -> dict[str, object] | None:
    """Format localized runtime, experiment compute, and LLM token/cost rows for `report.md`."""
    exec_eff = summarize_execution_efficiency(items) if items else None
    if (
        usage.is_empty
        and (combined_usage is None or combined_usage.is_empty)
        and (exec_eff is None or exec_eff.total_runs == 0)
    ):
        return None
    resolved_budgets = budgets or TaskBudgets()
    bullets: list[str] = []
    if usage.active_seconds and usage.active_seconds >= 1.0:
        dur = format_seconds(round(usage.active_seconds))
        if resolved_budgets.time_budget is not None:
            dur = f"{dur} / {format_seconds(round(resolved_budgets.time_budget))}"
        bullets.append(f"活跃运行时长：{dur}" if is_zh else f"Active runtime: {dur}")
    if usage.experiment_seconds > 0:
        wall = format_seconds(usage.experiment_seconds)
        if usage.experiment_unit_seconds > usage.experiment_seconds:
            unit_dur = format_seconds(usage.experiment_unit_seconds)
            bullets.append(
                f"实验评测耗时：墙钟累计 {wall}（设备单元时长 {unit_dur}）"
                if is_zh
                else f"Experiment compute: {wall} wall-clock ({unit_dur} device unit-time)"
            )
        else:
            bullets.append(f"实验评测耗时：{wall}" if is_zh else f"Experiment compute: {wall}")
    if exec_eff is not None and exec_eff.total_runs > 0:
        eff_txt = exec_eff.format_summary(is_zh=is_zh)
        bullets.append(
            f"评测复用与耗时：{eff_txt}" if is_zh else f"Evaluation reuse and timing: {eff_txt}"
        )

    tot = usage.total
    if tot.total_tokens > 0:
        hit = f"{tot.cache_hit_rate * 100:.0f}%" if tot.cache_hit_rate is not None else "0%"
        tok_str = format_token_count(tot.total_tokens)
        if resolved_budgets.token_budget is not None:
            tok_str = f"{tok_str} / {format_token_count(resolved_budgets.token_budget)}"
        if is_zh:
            write_clause = (
                f"、缓存写入 {format_token_count(tot.cache_write_tokens)}"
                if tot.cache_write_tokens
                else ""
            )
            bullets.append(
                f"LLM Token 用量：{tok_str}（{tot.turns} 次调用，"
                f"未缓存输入 {format_token_count(tot.input_tokens)}、"
                f"缓存命中 {format_token_count(tot.cache_read_tokens)}{write_clause}、"
                f"输出 {format_token_count(tot.output_tokens)}，缓存命中率 {hit}）"
            )
        else:
            write_clause = (
                f", {format_token_count(tot.cache_write_tokens)} cache write"
                if tot.cache_write_tokens
                else ""
            )
            bullets.append(
                f"LLM token usage: {tok_str} ({tot.turns} calls, "
                f"{format_token_count(tot.input_tokens)} uncached input, "
                f"{format_token_count(tot.cache_read_tokens)} cache read{write_clause}, "
                f"{format_token_count(tot.output_tokens)} output, {hit} cache hit)"
            )
        if tot.has_cost or usage.unpriced_models:
            cost_str = (
                format_usd(tot.cost_usd, partial=bool(usage.unpriced_models))
                if tot.has_cost
                else ("未配置单价" if is_zh else "unpriced")
            )
            if tot.has_cost and resolved_budgets.cost_budget is not None:
                if (
                    combined_usage is not None
                    and combined_usage.total.cost_usd > tot.cost_usd + 1e-4
                ):
                    merged_str = format_usd(
                        combined_usage.total.cost_usd,
                        partial=bool(usage.unpriced_models or combined_usage.unpriced_models),
                    )
                    cost_str = (
                        f"{cost_str}（双层合并 {merged_str} / {format_usd(resolved_budgets.cost_budget)}）"
                        if is_zh
                        else f"{cost_str} (coupled outer+inner {merged_str} / {format_usd(resolved_budgets.cost_budget)})"
                    )
                else:
                    cost_str = f"{cost_str} / {format_usd(resolved_budgets.cost_budget)}"
            if usage.unpriced_models:
                models_note = ", ".join(usage.unpriced_models)
                bullets.append(
                    f"估算 API 成本：{cost_str}（未定价模型：{models_note}）"
                    if is_zh
                    else f"Estimated API cost: {cost_str} (unpriced models: {models_note})"
                )
            else:
                bullets.append(
                    f"估算 API 成本：{cost_str}" if is_zh else f"Estimated API cost: {cost_str}"
                )

    role_rows = [
        format_usage_row(localize_role_noun(role, "zh" if is_zh else "en"), u)
        for role, u in usage.by_role.items()
    ]
    model_rows = (
        [format_usage_row(model, u) for model, u in usage.by_model.items()]
        if len(usage.by_model) > 1
        else []
    )
    node_rows: list[dict[str, str]] = []
    if usage.by_node:
        names_by_id = {
            str(entry["id"]): (
                (
                    str(entry.get("name") or "")
                    if str(entry.get("name") or "").strip().lower() not in ("", "baseline", "基线")
                    else ("基线" if is_zh else "Baseline")
                )
                if entry.get("is_baseline")
                else str(entry.get("name") or "")
            )
            for entry in explorations
            if entry.get("id") is not None
        }
        durations_by_id = {
            str(entry["id"]): str(entry.get("duration") or "—")
            for entry in explorations
            if entry.get("id") is not None
        }
        node_items = list(usage.by_node.items())
        if len(node_items) <= MAX_REPORT_USAGE_NODE_ROWS:
            shown_nodes = node_items
            tail_nodes: list[tuple[str, TokenUsage]] = []
        else:
            shown_nodes = node_items[:MAX_REPORT_USAGE_NODE_ROWS]
            tail_nodes = node_items[MAX_REPORT_USAGE_NODE_ROWS:]
            if BASELINE_ID in usage.by_node and all(nid != BASELINE_ID for nid, _ in shown_nodes):
                baseline_pair = (BASELINE_ID, usage.by_node[BASELINE_ID])
                tail_nodes = [pair for pair in tail_nodes if pair[0] != BASELINE_ID] + [
                    shown_nodes[-1]
                ]
                shown_nodes = [*shown_nodes[:-1], baseline_pair]
        for node_id, node_usage in shown_nodes:
            label = f"#{node_id} {names_by_id.get(node_id, '')}".strip()
            node_rows.append(
                format_usage_row(
                    label,
                    node_usage,
                    duration_label=durations_by_id.get(node_id, "—"),
                )
            )
        if tail_nodes:
            tail_total = TokenUsage()
            for _, tail_usage in tail_nodes:
                tail_total = tail_total.add(tail_usage)
            tail_label = (
                f"其余 {len(tail_nodes)} 个节点" if is_zh else f"Other {len(tail_nodes)} nodes"
            )
            node_rows.append(format_usage_row(tail_label, tail_total))
        overhead = session_overhead_usage(usage)
        if overhead.total_tokens > 0 or overhead.cost_usd > 0.0:
            node_rows.append(
                format_usage_row(
                    "公共协调与审核开销" if is_zh else "Shared coordination overhead",
                    overhead,
                )
            )
    return {
        "bullets": bullets,
        "role_rows": role_rows,
        "model_rows": model_rows,
        "node_rows": node_rows,
    }


def format_usage_row(
    label: str,
    row_usage: TokenUsage,
    *,
    duration_label: str = "—",
) -> dict[str, str]:
    """Convert one `TokenUsage` aggregate into formatted strings for `task_report.md.j2`."""
    cost_cell = (
        format_usd(row_usage.cost_usd, partial=row_usage.unpriced_tokens > 0)
        if row_usage.has_cost
        else "—"
    )
    return {
        "label": label,
        "duration": duration_label,
        "turns": str(row_usage.turns),
        "input": format_token_count(row_usage.input_tokens),
        "cache_read": format_token_count(row_usage.cache_read_tokens),
        "cache_write": format_token_count(row_usage.cache_write_tokens),
        "output": format_token_count(row_usage.output_tokens),
        "total": format_token_count(row_usage.total_tokens),
        "cost": cost_cell,
    }


def format_report_status(status: str, *, is_zh: bool, paused: bool = False) -> str:
    """Return a localized exploration status label for `report.md`."""
    label = (
        ZH_STATUS_NAMES.get(status, status)
        if is_zh
        else EN_STATUS_NAMES.get(status, status.replace("_", " "))
    )
    if paused:
        return f"{label}（已暂停）" if is_zh else f"{label} (paused)"
    return label


def format_report_node_duration(
    item: ExplorationItem,
    *,
    node_duration_seconds: int | None,
    is_zh: bool,
) -> str:
    """Format total node duration (with benchmark share when distinct) for `report.md` tables."""
    exp_secs = item.total_experiment_seconds()
    if node_duration_seconds is not None and node_duration_seconds > 0:
        total_lbl = format_minute_duration(node_duration_seconds)
        if exp_secs > 0 and node_duration_seconds > exp_secs + 5:
            exp_lbl = format_minute_duration(exp_secs)
            return f"{total_lbl}（实验 {exp_lbl}）" if is_zh else f"{total_lbl} (exp {exp_lbl})"
        return total_lbl
    if node_duration_seconds == 0 and item.started_at_seconds is not None and not item.reused_from:
        return "<1m"
    if item.reused_from:
        return "复用" if is_zh else "Reused"
    return "—"


def experiment_outcome(item: ExplorationItem, *, is_zh: bool = False, paused: bool = False) -> str:
    """Return the concise experiment-column label for `item` in `report.md`'s summary table."""
    eff_tag = format_item_execution_efficiency(item, is_zh=is_zh)
    eff_suffix = f" [{eff_tag}]" if eff_tag else ""
    if item.experiment_summary:
        return f"{item.experiment_summary}{eff_suffix}"
    if item.measurements:
        return ("见下方测量表" if is_zh else "See measurements") + eff_suffix
    if item.experiment_result:
        return ("见探索记录" if is_zh else "See exploration record") + eff_suffix
    expected_preview = ""
    if item.exploration_id != BASELINE_ID and item.target_metrics:
        exp_parts: list[str] = []
        for target in item.target_metrics[:2]:
            if target.expected_value is None:
                continue
            unit_s = f" {target.unit}" if target.unit else ""
            val_s = format_report_metric_value(target.expected_value)
            exp_parts.append(f"{target.condition}/{target.metric} {val_s}{unit_s}")
        if exp_parts:
            joined = ", ".join(exp_parts)
            expected_preview = f"（预期 {joined}）" if is_zh else f" (expected {joined})"
    if item.status == "experimenting":
        if paused:
            if item.estimated_seconds is not None:
                est = format_minute_duration(item.estimated_seconds)
                return (
                    f"已暂停（预计 {est}）{expected_preview}"
                    if is_zh
                    else f"Paused (est. {est}){expected_preview}"
                )
            return ("已暂停" if is_zh else "Paused") + expected_preview
        if item.estimated_seconds is not None:
            est = format_minute_duration(item.estimated_seconds)
            return (
                f"评测运行中（预计 {est}）{expected_preview}"
                if is_zh
                else f"Running (est. {est}){expected_preview}"
            )
        return ("评测运行中" if is_zh else "Running") + expected_preview
    if item.status == "queued_for_experiment":
        if paused:
            return ("排队中（已暂停）" if is_zh else "Queued (paused)") + expected_preview
        return ("排队中" if is_zh else "Queued") + expected_preview
    if any(stage.measurements for stage in item.prior_stage_evaluations):
        return "见下方测量表" if is_zh else "See measurements"
    if item.prior_stage_evaluations:
        return "见探索记录" if is_zh else "See exploration record"
    if item.status in {"rejected", "retired", "mature"}:
        return "未测量" if is_zh else "Not measured"
    return ("待测量" if is_zh else "Not measured") + expected_preview


def format_mounted_knowledge_summary(
    entries: Sequence[KnowledgeEntry],
    *,
    is_zh: bool,
) -> str | None:
    """Format a compact one-line summary of mounted reference knowledge packages for `report.md`."""
    if not entries:
        return None
    pkg_counts = Counter(entry.package_name or entry.category_title for entry in entries)
    shown_pkgs = [
        f"`{name}` ({count})" for name, count in pkg_counts.most_common(4) if name
    ]
    more = len(pkg_counts) - len(shown_pkgs)
    pkg_text = ("、".join(shown_pkgs) if is_zh else ", ".join(shown_pkgs)) + (
        (f" 等另 {more} 个知识包" if is_zh else f" (+{more} more)") if more > 0 else ""
    )
    total = len(entries)
    if is_zh:
        return f"已挂载参考知识：共 {total} 张卡片（{pkg_text}），详见 `runtime/knowledge/`。"
    return f"Mounted reference knowledge: {total} cards across {pkg_text} (see `runtime/knowledge/`)."


def format_knowledge_report_entries(
    session_directory: Path,
    entries: list[KnowledgeEntry],
) -> list[dict[str, str]]:
    """Build relative Markdown link descriptors for session `knowledge/` and mounted entries."""
    resolved_session = session_directory.resolve()
    rows: list[dict[str, str]] = []
    for entry in entries:
        resolved_entry = entry.path.resolve()
        try:
            rel_posix = resolved_entry.relative_to(resolved_session).as_posix()
        except ValueError:
            rel_posix = Path(os.path.relpath(resolved_entry, resolved_session)).as_posix()
        rows.append(
            {
                "title": entry.title,
                "category_title": entry.category_title,
                "package_name": entry.package_name if entry.source == "builtin" else "",
                "summary": compact_report_cell(entry.summary, max_chars=220),
                "url": quote(rel_posix),
            }
        )
    return rows


def _detect_live_operator_blocker(
    directory: Path,
    *,
    pool: ExplorationPool,
    formatted_outcome: str | None,
    is_zh: bool,
) -> str | None:
    """Return a concise external/user blocker notice when genuinely present on disk, else `None`."""
    auth_harnesses: list[str] = []
    states_file = directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and isinstance(
                raw_auth := payload.get("auth_required_harnesses"), list
            ):
                auth_harnesses = sorted({str(h).strip() for h in raw_auth if str(h).strip()})
    parts: list[str] = []
    if auth_harnesses and not (
        formatted_outcome
        and ("登录" in formatted_outcome or "sign-in" in formatted_outcome.lower())
    ):
        h_txt = ", ".join(f"`{h}`" for h in auth_harnesses)
        parts.append(
            f"需要外部操作：{h_txt} 登录授权已失效，重新登录后可恢复对应席位。"
            if is_zh
            else f"Waiting on external action: {h_txt} CLI sign-in expired; re-authenticate to restore affected seats."
        )
    blocker = ""
    with suppress(OSError, ValueError):
        _, progress = pool.read_progress()
        blocker = (progress.experiment_blocker or "").strip()
    if blocker and (not formatted_outcome or blocker not in formatted_outcome):
        parts.append(f"当前待解阻塞：{blocker}" if is_zh else f"Active session blocker: {blocker}")
    if not parts:
        return None
    return " ".join(parts)


def escape_markdown_cell(text: str) -> str:
    """Collapse whitespace and backslash-escape Markdown table/link punctuation in `text`."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))
