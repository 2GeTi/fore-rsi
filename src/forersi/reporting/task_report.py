# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Markdown publication for `report.md` with batched off-process chart rendering (#59/#69)."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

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
from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE, replace_path, write_private_text
from forersi.utils.prompt_renderer import render_prompt
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    format_item_execution_efficiency,
    format_minute_duration,
    format_seconds,
    resolve_item_knowledge_refs,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import build_comparison_catalog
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
from .chart_layout import ResolvedXAxis, build_chart_session_meta, has_meaningful_time_axis
from .exploration_map import write_exploration_map
from .progress_charts import (
    CHART_MANIFEST_FILENAME,
    prepare_chart_pair_jobs,
    record_disk_chart_digests,
    render_chart_jobs_in_subprocess,
)

__all__ = [
    "REPORT_ASSETS_DIRECTORY",
    "SessionYieldStats",
    "build_report_comparison_groups",
    "comparison_asset_stems",
    "format_report_metric_value",
    "format_report_outcome",
    "summarize_session_yield",
    "write_task_report",
]

REPORT_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
REPORT_ASSETS_DIRECTORY = Path("report_assets")
MAX_REPORT_METRIC_COLUMNS = 6
MAX_REPORT_EXPLORATIONS_ROWS = 60
MAX_REPORT_CONDITION_ROWS = 40
MAX_REPORT_USAGE_NODE_ROWS = 25
MAX_REPORT_CHART_SERIES = 8

_ZH_STATUS = {
    "selecting": "选方向中",
    "pending_confirmation": "待确认",
    "approved": "已批准",
    "rejected": "已拒绝",
    "exploring": "探索中",
    "queued_for_experiment": "排队中",
    "experimenting": "实验中",
    "reference": "参考",
    "retired": "未采纳",
    "mature": "已成熟",
}
_EN_STATUS = {"selecting": "selecting", "queued_for_experiment": "queued"}


def write_task_report(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_store: KnowledgeStore | None = None,
    write_brief: bool = True,
    is_live_refresh: bool = False,
) -> Path:
    """Render `report.md` directly from SQLite `pool` and dispatch stale charts to `_chart_worker`."""
    directory = pool.directory.parent
    report_path = directory / "report.md"
    items = pool.list()
    if usage is None:
        usage = collect_session_usage(directory, items=items)

    baseline_index, groups = build_report_comparison_groups(
        items, include_stage_history=True, current_elapsed_seconds=usage.active_seconds
    )
    is_zh = contains_cjk(goal)
    paused = bool(outcome)
    explorations = _build_exploration_rows(
        pool, directory, items, usage.active_seconds, is_zh, paused
    )
    baseline_name = (
        items[baseline_index].name
        if baseline_index is not None and 0 <= baseline_index < len(items)
        else ""
    )

    kb = knowledge_store if knowledge_store is not None else KnowledgeStore(directory)
    if write_brief:
        write_exploration_map(
            pool, goal, outcome=outcome, items=items, usage=usage, knowledge_store=kb
        )

    reference_landmarks = read_reference_landmarks(directory)
    disproved_kb_by_card = _collect_disproved_knowledge_cards(items)
    assets_dir = directory / REPORT_ASSETS_DIRECTORY
    if groups:
        assets_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix=".task-report-", dir=assets_dir) if groups else nullcontext()
    ) as tmp:
        staging = Path(tmp) if tmp is not None else None
        comparisons, charts_ok = (
            _render_comparisons(
                staging,
                groups,
                baseline_index,
                items=items,
                is_zh=is_zh,
                total_explorations=len(items),
                usage=usage,
                baseline_name=baseline_name,
                reference_landmarks=reference_landmarks,
                cache_directory=assets_dir,
                session_directory=directory,
                write_svg=not is_live_refresh,
                dpi=150 if is_live_refresh else 240,
            )
            if staging is not None and groups
            else ([], True)
        )
        # Reuse the already-snapshotted `items` rather than re-reading SQLite on a newer commit.
        catalog = parse_catalog_entries(
            build_comparison_catalog(items, landmarks=reference_landmarks)
        )
        valid_leaders, ref_leaders = resolve_catalog_leader_ids(catalog)
        leader_ids = set(valid_leaders | ref_leaders)
        displayed = _select_bounded_explorations(explorations, items, leader_ids)
        cond_tables = _build_condition_tables(comparisons, explorations, leader_ids)
        metric_rows = _build_metric_progress_rows(
            [e for e in catalog if e.is_canonical_series], is_zh=is_zh
        )
        scoped_rows = _build_metric_progress_rows(
            [e for e in catalog if not e.is_canonical_series], is_zh=is_zh
        )
        eff_budget = resolve_effective_session_budget_and_usage(directory, own_usage=usage)
        efficiency = _build_efficiency_context(
            usage,
            is_zh=is_zh,
            explorations=explorations,
            items=items,
            budgets=eff_budget.budgets,
            combined_usage=eff_budget.combined_usage if eff_budget.is_coupled else None,
            effective_elapsed_seconds=(
                eff_budget.effective_elapsed_seconds if eff_budget.is_coupled else None
            ),
        )
        watchdog_paths = WatchdogReports(directory).list()
        latest_wd = (
            {
                "number": len(watchdog_paths),
                "url": quote(watchdog_paths[-1].relative_to(directory).as_posix()),
            }
            if watchdog_paths
            else None
        )
        fmt_outcome = format_report_outcome(outcome, is_zh=is_zh)
        operator_blocker = _detect_operator_blocker(directory, pool, fmt_outcome, is_zh)
        review_snapshot = _build_review_snapshot(
            items=items,
            usage=usage,
            canonical_catalog=[e for e in catalog if e.is_canonical_series],
            operator_blocker=operator_blocker,
            disproved_kb_by_card=disproved_kb_by_card,
            is_zh=is_zh,
        )
        contents = render_prompt(
            REPORT_TEMPLATE,
            {
                "goal": goal.strip(),
                "is_zh": is_zh,
                "paused": paused,
                "outcome": fmt_outcome,
                "operator_blocker": operator_blocker,
                "latest_watchdog": latest_wd,
                "review_snapshot": review_snapshot,
                "metric_progress": metric_rows,
                "scoped_ladder_progress": scoped_rows,
                "has_external_landmarks": any(
                    bool(r.get("external")) for r in (*metric_rows, *scoped_rows)
                ),
                "efficiency_cost": efficiency,
                "explorations": displayed,
                "total_explorations_count": len(explorations),
                "knowledge_entries": _format_knowledge_entries(
                    directory,
                    list(kb.list_session()),
                    disproved_kb_by_card=disproved_kb_by_card,
                    is_zh=is_zh,
                ),
                "mounted_knowledge_summary": _format_mounted_kb_summary(
                    list(kb.list_packages()), is_zh
                ),
                "comparisons": comparisons,
                "condition_tables": cond_tables,
                "markdown_cell": _escape_md_cell,
            },
        )
        active_files: set[str] = set()
        if staging is not None:
            for asset in staging.iterdir():
                active_files.add(asset.name)
                replace_path(asset, assets_dir / asset.name)
        write_private_text(report_path, re.sub(r"\n{3,}", "\n\n", contents).rstrip() + "\n")
        if charts_ok and assets_dir.is_dir():
            for existing in assets_dir.iterdir():
                if (
                    existing.is_file()
                    and existing.suffix in {".png", ".svg"}
                    and existing.name not in active_files
                ):
                    existing.unlink(missing_ok=True)
    return report_path


def comparison_asset_stems(keys: Sequence[ComparisonKey]) -> dict[ComparisonKey, str]:
    """Map sorted `ComparisonKey`s to deterministic collision-free `report_assets/` filename stems."""
    stems: dict[ComparisonKey, str] = {}
    slugs: Counter[str] = Counter()
    for key in sorted(keys):
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        stems[key] = f"{slug}--{slugs[slug]}" if slugs[slug] > 1 else slug
    return stems


def format_report_metric_value(value: object) -> str:
    """Format numeric metric values cleanly for human-facing `report.md` tables."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        if abs(value) >= 1_000_000_000:
            try:
                return f"{float(value):.4g}"
            except OverflowError:
                return str(value)
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value == 0.0:
            return "0"
        av = abs(value)
        if av >= 1e9:
            return f"{value:.4g}"
        if av >= 1000.0:
            return f"{value:,.2f}".rstrip("0").rstrip(".")
        if av >= 1.0:
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return f"{value:.4g}"
    return str(value)


def build_report_comparison_groups(
    items: Sequence[ExplorationItem],
    *,
    include_stage_history: bool = True,
    current_elapsed_seconds: float | None = None,
) -> tuple[int | None, dict[ComparisonKey, list[Observation]]]:
    """Group measurements, keep comparable series, and drop duplicate `#0`-only reference rows."""
    item_list = list(items)
    baseline_index, raw_groups = group_measurements(
        item_list,
        include_stage_history=include_stage_history,
        current_elapsed_seconds=current_elapsed_seconds,
    )
    return baseline_index, _filter_report_groups(comparable_groups(item_list, raw_groups))


@dataclass(frozen=True, slots=True)
class SessionYieldStats:
    """Unified session frontier yield and stall/failure summary for `report.md` and `Cost & usage`."""

    total_count: int = 0
    non_base_count: int = 0
    mature_non_base: int = 0
    reference_count: int = 0
    retired_count: int = 0
    rejected_count: int = 0
    blocked_count: int = 0
    pending_cleanup_count: int = 0
    stopped_count: int = 0
    top_stop_reason: tuple[str, int] | None = None
    failed_evals: int = 0
    best_gain: float | None = None
    canonical_catalog: tuple[CatalogMetricEntry, ...] = ()


def summarize_session_yield(
    items: Sequence[ExplorationItem],
    *,
    canonical_catalog: Sequence[CatalogMetricEntry] | None = None,
) -> SessionYieldStats:
    """Compute unified frontier yield, canonical best gain, and disjoint stall/failure counts."""
    item_list = list(items)
    if canonical_catalog is None:
        raw_catalog = parse_catalog_entries(build_comparison_catalog(item_list))
        canonical = tuple(entry for entry in raw_catalog if entry.is_canonical_series)
    else:
        canonical = tuple(entry for entry in canonical_catalog if entry.is_canonical_series)

    non_base = [it for it in item_list if it.exploration_id and it.exploration_id != BASELINE_ID]
    mature_non_base = sum(
        1 for it in item_list if it.status == "mature" and it.exploration_id != BASELINE_ID
    )
    reference_count = sum(
        1 for it in item_list if it.status == "reference" and it.exploration_id != BASELINE_ID
    )
    retired_count = sum(1 for it in item_list if it.status == "retired" and not it.cleanup_pending)
    rejected_count = sum(
        1 for it in item_list if it.status == "rejected" and not it.cleanup_pending
    )
    pending_cleanup_count = sum(1 for it in item_list if it.cleanup_pending)
    blocked_count = sum(
        1
        for it in item_list
        if it.cleanup_pending
        or (bool(it.branch_stop_reason) and it.status not in ("retired", "rejected"))
    )
    stopped_reasons = Counter(
        compact_report_cell(it.branch_stop_reason, max_chars=48)
        for it in item_list
        if it.branch_stop_reason
    )
    stopped_count = sum(stopped_reasons.values())
    top_stop_reason = stopped_reasons.most_common(1)[0] if stopped_reasons else None
    failed_evals = sum(
        1 for it in item_list for m in it.measurements if m.status == "failed"
    ) + sum(
        1
        for it in item_list
        for rec in it.experiment_results
        if rec.early_stopped or any(not ok for ok in rec.checks.values())
    )

    best_gain: float | None = None
    baseline_tag = f"#{BASELINE_ID}"
    for entry in canonical:
        if not entry.best_source or entry.best_source == baseline_tag:
            continue
        if (
            isinstance(entry.best_value, int | float)
            and not isinstance(entry.best_value, bool)
            and isinstance(entry.baseline_value, int | float)
            and not isinstance(entry.baseline_value, bool)
        ):
            bv = float(entry.best_value)
            base_v = float(entry.baseline_value)
            if math.isfinite(bv) and math.isfinite(base_v) and base_v != 0.0:
                delta = (bv - base_v) if entry.direction == "higher" else (base_v - bv)
                pct = delta / abs(base_v) * 100.0
                if math.isfinite(pct) and (best_gain is None or pct > best_gain):
                    best_gain = pct

    return SessionYieldStats(
        total_count=len(item_list),
        non_base_count=len(non_base),
        mature_non_base=mature_non_base,
        reference_count=reference_count,
        retired_count=retired_count,
        rejected_count=rejected_count,
        blocked_count=blocked_count,
        pending_cleanup_count=pending_cleanup_count,
        stopped_count=stopped_count,
        top_stop_reason=top_stop_reason,
        failed_evals=failed_evals,
        best_gain=best_gain,
        canonical_catalog=canonical,
    )


def _filter_report_groups(
    groups: dict[ComparisonKey, list[Observation]],
) -> dict[ComparisonKey, list[Observation]]:
    canon_sigs = {
        (
            o.measurement.metric.strip().lower(),
            o.measurement.unit.strip().lower(),
            f"{float(o.measurement.value):.6g}",
        )
        for obs in groups.values()
        for o in obs
        if o.exploration_id == BASELINE_ID
        and o.measurement.status == "valid"
        and o.measurement.value is not None
    }
    return {
        k: obs
        for k, obs in groups.items()
        if any(o.exploration_id != BASELINE_ID or o.measurement.status == "valid" for o in obs)
        or not all(
            o.measurement.value is not None
            and not (o.measurement.scope and o.measurement.scope.strip().lower() != "global")
            and (
                o.measurement.metric.strip().lower(),
                o.measurement.unit.strip().lower(),
                f"{float(o.measurement.value):.6g}",
            )
            in canon_sigs
            for o in obs
        )
    }


def _render_comparisons(
    staging: Path,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
    *,
    items: Sequence[ExplorationItem],
    is_zh: bool,
    total_explorations: int,
    usage: SessionUsageSummary | None,
    baseline_name: str,
    reference_landmarks: Sequence[ReferenceLandmark],
    cache_directory: Path,
    session_directory: Path,
    write_svg: bool = True,
    dpi: int = 240,
) -> tuple[list[dict[str, object]], bool]:
    """Prepare all comparison rows and batch all stale chart jobs into ONE off-process worker call."""
    stems = comparison_asset_stems(list(groups))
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

    sorted_entries = sorted(groups.items())
    # Cap chart rendering to top series so sessions with dozens of metrics never spawn 64-chart storms.
    chart_keys = {
        key
        for key, _ in sorted(
            sorted_entries,
            key=lambda kv: (
                -sum(
                    1
                    for o in kv[1]
                    if o.exploration_id != BASELINE_ID and o.measurement.status == "valid"
                ),
                kv[0],
            ),
        )[:MAX_REPORT_CHART_SERIES]
    }

    pending_jobs: list[dict[str, object]] = []
    digests_updates: dict[str, str] = {}
    sections: list[dict[str, object]] = []
    chart_targets: list[tuple[dict[str, object], str, str]] = []

    for key, observations in sorted_entries:
        condition, metric, unit, direction = key
        objective = (
            ("越高越好" if direction == "higher" else "越低越好")
            if is_zh
            else ("Higher is better" if direction == "higher" else "Lower is better")
        )
        title = f"{condition} / {metric} ({unit})" if unit else f"{condition} / {metric}"
        stem = stems[key]
        baseline = comparison_baseline(observations, baseline_index)
        matched_refs = tuple(
            (lm.label, lm.value) for lm in match_active_landmarks_for_key(key, reference_landmarks)
        )

        results: dict[str, dict[str, object]] = {}
        for row in observations:
            if row.stage is not None:
                continue
            m = row.measurement
            imp = None if row.exploration_id == BASELINE_ID else improvement_percent(m, baseline)
            results[row.exploration_id] = {
                "measurement": m,
                "formatted_value": format_report_metric_value(m.value)
                if m.value is not None
                else None,
                "improvement": imp,
                "improvement_label": format_improvement_percent(imp) if imp is not None else None,
            }

        section: dict[str, object] = {
            "condition": condition,
            "metric_label": f"{metric} ({unit})" if unit else metric,
            "title": title,
            "objective": objective,
            "direction": direction,
            "baseline": baseline.value if baseline else None,
            "baseline_formatted": format_report_metric_value(baseline.value) if baseline else None,
            "baseline_source": baseline.source.exploration_id if baseline else None,
            "results": results,
            "milestones_url": None,
            "milestones_svg_url": None,
            "search_url": None,
            "search_svg_url": None,
            "milestones_time_url": None,
            "milestones_time_svg_url": None,
            "search_step_url": None,
            "search_step_svg_url": None,
        }
        sections.append(section)

        if key in chart_keys:
            chart_meta = replace(
                base_meta,
                condition=condition,
                metric=metric,
                unit=unit,
                reference_lines=matched_refs,
            )
            has_time = has_meaningful_time_axis(observations, baseline, chart_meta)
            m_name, s_name = f"{stem}-milestones.png", f"{stem}-search.png"
            s_axis: ResolvedXAxis = "time" if has_time else "step"
            jobs, digs = prepare_chart_pair_jobs(
                staging,
                milestones_name=m_name,
                search_name=s_name,
                milestones_axis="step",
                search_axis=s_axis,
                y_mode="raw",
                only_kind=None,
                title=f"{title} ({objective})",
                direction=direction,
                observations=observations,
                baseline_index=baseline_index,
                baseline=baseline,
                meta=chart_meta,
                write_svg=write_svg,
                dpi=dpi,
                wide_layout=False,
                viewport_aspect=None,
                cache_directory=cache_directory,
            )
            pending_jobs.extend(jobs)
            digests_updates.update(digs)
            chart_targets.append((section, m_name, s_name))

    worker_ok = render_chart_jobs_in_subprocess(pending_jobs) if pending_jobs else True
    completed_digests = {
        name: dig for name, dig in digests_updates.items() if (staging / name).is_file()
    }
    if completed_digests:
        record_disk_chart_digests(staging, cache_directory, completed_digests)
    elif not worker_ok and (cache_directory / CHART_MANIFEST_FILENAME).is_file():
        with suppress(OSError):
            write_private_text(
                staging / CHART_MANIFEST_FILENAME,
                (cache_directory / CHART_MANIFEST_FILENAME).read_text(encoding="utf-8"),
            )

    for section, m_name, s_name in chart_targets:
        if (staging / m_name).is_file():
            section["milestones_url"] = (REPORT_ASSETS_DIRECTORY / m_name).as_posix()
            if (staging / Path(m_name).with_suffix(".svg").name).is_file():
                section["milestones_svg_url"] = (
                    REPORT_ASSETS_DIRECTORY / Path(m_name).with_suffix(".svg").name
                ).as_posix()
        if (staging / s_name).is_file():
            section["search_url"] = (REPORT_ASSETS_DIRECTORY / s_name).as_posix()
            if (staging / Path(s_name).with_suffix(".svg").name).is_file():
                section["search_svg_url"] = (
                    REPORT_ASSETS_DIRECTORY / Path(s_name).with_suffix(".svg").name
                ).as_posix()
    return sections, worker_ok


def _build_exploration_rows(
    pool: ExplorationPool,
    directory: Path,
    items: Sequence[ExplorationItem],
    active_seconds: float | None,
    is_zh: bool,
    paused: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in items:
        eid = item.exploration_id
        assert eid is not None
        loc = pool.item_directory(eid).relative_to(directory)
        dur = item.node_duration_seconds(active_seconds)
        raw_c = (
            item.checker_conclusion
            or item.branch_stop_reason
            or (
                ("Checker 已批准入树" if is_zh else "Checker approved")
                if item.status in ("mature", "reference") and item.checker_name
                else ("待 Checker 审核" if is_zh else "pending Checker review")
            )
        )
        rows.append(
            {
                "id": eid,
                "progress_url": quote((loc / item.exploration_record_path).as_posix()),
                "parents": ", ".join(f"#{p}" for p in item.parent_exploration_ids)
                if item.parent_exploration_ids
                else "—",
                "name": item.name,
                "record_url": quote((loc / item.exploration_record_path).as_posix()),
                "status": _fmt_status(
                    item.status, is_zh, paused and item.status in ACTIVE_EXPLORATION_STATUSES
                ),
                "duration": _fmt_node_duration(item, dur, is_zh),
                "duration_seconds": dur,
                "reused_from": item.reused_from,
                "branch_stop_reason": item.branch_stop_reason,
                "cleanup_pending": item.cleanup_pending,
                "experiment": compact_report_cell(
                    _experiment_outcome(item, is_zh, paused), max_chars=200
                ),
                "analysis": compact_report_cell(raw_c, max_chars=220) if raw_c else None,
                "is_mature": item.status == "mature",
                "is_reference": item.status == "reference",
                "is_baseline": eid == BASELINE_ID,
            }
        )
    return rows


def _build_metric_progress_rows(
    entries: Sequence[CatalogMetricEntry], *, is_zh: bool
) -> list[dict[str, str]]:
    if not any(
        e.baseline_value is not None
        or e.best_value is not None
        or e.best_reference_value is not None
        for e in entries
    ):
        return []
    rows: list[dict[str, str]] = []
    for e in entries:
        arrow = "↑" if e.direction == "higher" else "↓"
        scope = f"[{e.scope}] " if e.scope and e.scope.lower() != "global" else ""
        label = f"{scope}{e.condition} / {e.metric}{f' ({e.unit})' if e.unit else ''} {arrow}"
        if e.baseline_value is not None:
            raw_src = (e.baseline_source or "").strip()
            src_note = ""
            if raw_src and raw_src != "#0":
                clean = re.sub(
                    r"\s*\(([^()]+)\)",
                    (r"，\1" if is_zh else r", \1"),
                    raw_src.replace(" (reference)", "，参考" if is_zh else ", reference"),
                )
                src_note = f"（{clean}）" if is_zh else f" ({clean})"
            base_cell = f"{format_report_metric_value(e.baseline_value)}{src_note}"
        else:
            base_cell = (
                ("#0 未测此项" if is_zh else "not measured on #0")
                if e.baseline_settled
                else ("待 #0 实验" if is_zh else "pending #0")
            )

        ref_suffix = ""
        if e.best_reference_value is not None and e.best_reference_source is not None:
            rv = format_report_metric_value(e.best_reference_value)
            rd = f", {e.best_reference_vs_baseline}" if e.best_reference_vs_baseline else ""
            ref_suffix = (
                f"；快筛待转正 {e.best_reference_source}: {rv}{rd}"
                if is_zh
                else f"; ref {e.best_reference_source}: {rv}{rd}"
            )

        if e.best_value is not None and e.best_source is not None:
            parts = [e.best_source]
            if e.best_vs_baseline:
                parts.append(e.best_vs_baseline)
            if st := format_catalog_unbeaten_streak(
                e.settled_since_best, e.mature_since_best, is_zh=is_zh, style="report"
            ):
                parts.append(st)
            best_cell = (
                f"{format_report_metric_value(e.best_value)} ({', '.join(parts)}{ref_suffix})"
            )
        elif e.best_reference_value is not None and e.best_reference_source is not None:
            rv = format_report_metric_value(e.best_reference_value)
            rd = f" ({e.best_reference_vs_baseline})" if e.best_reference_vs_baseline else ""
            best_cell = (
                f"—（快筛待转正 {e.best_reference_source}: {rv}{rd}）"
                if is_zh
                else f"— (ref {e.best_reference_source}: {rv}{rd})"
            )
        else:
            best_cell = "—"

        ext = ("；" if is_zh else "; ").join(format_catalog_external_anchor_clauses(e, is_zh=is_zh))
        rows.append({"label": label, "baseline": base_cell, "best": best_cell, "external": ext})
    return rows


def _retain_rows(
    rows: Sequence[dict[str, object]],
    limit: int,
    pinned: set[str],
    is_priority: Callable[[dict[str, object]], bool],
) -> list[dict[str, object]]:
    if len(rows) <= limit:
        return list(rows)
    keep = set(pinned)
    for row in reversed(rows):
        if len(keep) >= limit:
            break
        if str(row["id"]) not in keep and is_priority(row):
            keep.add(str(row["id"]))
    for row in reversed(rows):
        if len(keep) >= limit:
            break
        keep.add(str(row["id"]))
    return [row for row in rows if str(row["id"]) in keep]


def _select_bounded_explorations(
    explorations: Sequence[dict[str, object]],
    items: Sequence[ExplorationItem],
    leader_ids: set[str],
) -> list[dict[str, object]]:
    status_by_id = {it.exploration_id: it.status for it in items if it.exploration_id}
    recent_stopped = {
        str(r["id"]) for r in [r for r in explorations if r.get("branch_stop_reason")][-12:]
    }
    pinned = {
        str(r["id"])
        for r in explorations
        if r.get("is_baseline")
        or r.get("cleanup_pending")
        or str(r["id"]) in recent_stopped
        or str(r["id"]) in leader_ids
        or status_by_id.get(str(r["id"])) in ACTIVE_EXPLORATION_STATUSES
    }
    return _retain_rows(
        explorations,
        MAX_REPORT_EXPLORATIONS_ROWS,
        pinned,
        lambda r: status_by_id.get(str(r["id"])) in ("mature", "reference"),
    )


def _build_condition_tables(
    comparisons: list[dict[str, object]],
    explorations: list[dict[str, object]],
    leader_ids: set[str],
) -> list[dict[str, object]]:
    by_cond: dict[str, list[dict[str, object]]] = {}
    for g in comparisons:
        by_cond.setdefault(str(g["condition"]), []).append(g)
    tables: list[dict[str, object]] = []
    for cond, groups in by_cond.items():
        ordered = sorted(
            groups, key=lambda g: (0 if g["direction"] == "higher" else 1, str(g["metric_label"]))
        )
        measured = {
            eid for g in ordered if isinstance(res := g.get("results"), dict) for eid in res
        }
        if not measured:
            continue
        rows = [it for it in explorations if it["is_baseline"] or it["id"] in measured]
        total = len(rows)
        rows = _retain_rows(
            rows,
            MAX_REPORT_CONDITION_ROWS,
            {str(r["id"]) for r in rows if r.get("is_baseline") or str(r["id"]) in leader_ids},
            lambda r: bool(r.get("is_mature") or r.get("is_reference")),
        )
        chunks = [
            ordered[i : i + MAX_REPORT_METRIC_COLUMNS]
            for i in range(0, len(ordered), MAX_REPORT_METRIC_COLUMNS)
        ]
        tables.append(
            {"condition": cond, "group_chunks": chunks, "rows": rows, "total_rows": total}
        )
    return tables


def _build_efficiency_context(
    usage: SessionUsageSummary,
    *,
    is_zh: bool,
    explorations: Sequence[dict[str, object]],
    items: Sequence[ExplorationItem],
    budgets: TaskBudgets | None,
    combined_usage: SessionUsageSummary | None,
    effective_elapsed_seconds: float | None = None,
) -> dict[str, object] | None:
    exec_eff = summarize_execution_efficiency(items) if items else None
    if (
        usage.is_empty
        and (combined_usage is None or combined_usage.is_empty)
        and (exec_eff is None or exec_eff.total_runs == 0)
    ):
        return None
    b = budgets or TaskBudgets()
    bullets: list[str] = []
    own_elapsed = float(usage.active_seconds or 0.0)
    eff_elapsed = (
        float(effective_elapsed_seconds) if effective_elapsed_seconds is not None else own_elapsed
    )
    if own_elapsed >= 1.0 or (combined_usage is not None and eff_elapsed >= 1.0):
        dur = format_seconds(round(own_elapsed if own_elapsed >= 1.0 else eff_elapsed))
        if b.time_budget is not None:
            if (
                combined_usage is not None
                and own_elapsed >= 1.0
                and eff_elapsed > own_elapsed + 1.0
            ):
                dur = (
                    f"{dur}（双层合并 {format_seconds(round(eff_elapsed))} / {format_seconds(round(b.time_budget))}）"
                    if is_zh
                    else f"{dur} (coupled {format_seconds(round(eff_elapsed))} / {format_seconds(round(b.time_budget))})"
                )
            else:
                dur = f"{dur} / {format_seconds(round(b.time_budget))}"
        bullets.append(f"活跃运行时长：{dur}" if is_zh else f"Active runtime: {dur}")
    if usage.experiment_seconds > 0:
        wall = format_seconds(usage.experiment_seconds)
        if usage.experiment_unit_seconds > usage.experiment_seconds:
            u_dur = format_seconds(usage.experiment_unit_seconds)
            bullets.append(
                f"实验评测耗时：墙钟累计 {wall}（设备单元时长 {u_dur}）"
                if is_zh
                else f"Experiment compute: {wall} wall-clock ({u_dur} device unit-time)"
            )
        else:
            bullets.append(f"实验评测耗时：{wall}" if is_zh else f"Experiment compute: {wall}")
    if exec_eff and exec_eff.total_runs > 0:
        bullets.append(
            f"评测复用与耗时：{exec_eff.format_summary(is_zh=True)}"
            if is_zh
            else f"Evaluation reuse and timing: {exec_eff.format_summary(is_zh=False)}"
        )

    tot = usage.total
    if tot.total_tokens > 0:
        hit = f"{tot.cache_hit_rate * 100:.0f}%" if tot.cache_hit_rate is not None else "0%"
        if b.token_budget is not None:
            if combined_usage is not None and combined_usage.total.total_tokens > tot.total_tokens:
                m_tok = format_token_count(combined_usage.total.total_tokens)
                tok = (
                    f"{format_token_count(tot.total_tokens)}（双层合并 {m_tok} / {format_token_count(b.token_budget)}）"
                    if is_zh
                    else f"{format_token_count(tot.total_tokens)} (coupled {m_tok} / {format_token_count(b.token_budget)})"
                )
            else:
                tok = (
                    f"{format_token_count(tot.total_tokens)} / {format_token_count(b.token_budget)}"
                )
        else:
            tok = format_token_count(tot.total_tokens)
        if is_zh:
            wc = (
                f"、缓存写入 {format_token_count(tot.cache_write_tokens)}"
                if tot.cache_write_tokens
                else ""
            )
            bullets.append(
                f"LLM Token 用量：{tok}（{tot.turns} 次调用，未缓存输入 {format_token_count(tot.input_tokens)}、缓存命中 {format_token_count(tot.cache_read_tokens)}{wc}、输出 {format_token_count(tot.output_tokens)}，缓存命中率 {hit}）"
            )
        else:
            wc = (
                f", {format_token_count(tot.cache_write_tokens)} cache write"
                if tot.cache_write_tokens
                else ""
            )
            bullets.append(
                f"LLM token usage: {tok} ({tot.turns} calls, {format_token_count(tot.input_tokens)} uncached input, {format_token_count(tot.cache_read_tokens)} cache read{wc}, {format_token_count(tot.output_tokens)} output, {hit} cache hit)"
            )
        if tot.has_cost or usage.unpriced_models:
            c_str = (
                format_usd(tot.cost_usd, partial=bool(usage.unpriced_models))
                if tot.has_cost
                else ("未配置单价" if is_zh else "unpriced")
            )
            if tot.has_cost and b.cost_budget is not None:
                if combined_usage and combined_usage.total.cost_usd > tot.cost_usd + 1e-4:
                    m_str = format_usd(
                        combined_usage.total.cost_usd,
                        partial=bool(usage.unpriced_models or combined_usage.unpriced_models),
                    )
                    c_str = (
                        f"{c_str}（双层合并 {m_str} / {format_usd(b.cost_budget)}）"
                        if is_zh
                        else f"{c_str} (coupled {m_str} / {format_usd(b.cost_budget)})"
                    )
                else:
                    c_str = f"{c_str} / {format_usd(b.cost_budget)}"
            unp = (
                f"（未定价模型：{', '.join(usage.unpriced_models)}）"
                if (is_zh and usage.unpriced_models)
                else (
                    f" (unpriced: {', '.join(usage.unpriced_models)})"
                    if usage.unpriced_models
                    else ""
                )
            )
            bullets.append(
                f"估算 API 成本：{c_str}{unp}" if is_zh else f"Estimated API cost: {c_str}{unp}"
            )

    role_rows = [
        _usage_row(localize_role_noun(r, "zh" if is_zh else "en"), u)
        for r, u in usage.by_role.items()
    ]
    model_rows = (
        [_usage_row(m, u) for m, u in usage.by_model.items()] if len(usage.by_model) > 1 else []
    )
    node_rows: list[dict[str, str]] = []
    if usage.by_node:
        names = {
            str(e["id"]): (
                str(e.get("name") or "")
                if not e.get("is_baseline")
                or str(e.get("name") or "").strip().lower() not in ("", "baseline", "基线")
                else ("基线" if is_zh else "Baseline")
            )
            for e in explorations
            if e.get("id") is not None
        }
        durs = {
            str(e["id"]): str(e.get("duration") or "—")
            for e in explorations
            if e.get("id") is not None
        }
        n_items = list(usage.by_node.items())
        shown, tail = n_items[:MAX_REPORT_USAGE_NODE_ROWS], n_items[MAX_REPORT_USAGE_NODE_ROWS:]
        if tail and BASELINE_ID in usage.by_node and all(nid != BASELINE_ID for nid, _ in shown):
            tail = [p for p in tail if p[0] != BASELINE_ID] + [shown[-1]]
            shown = [*shown[:-1], (BASELINE_ID, usage.by_node[BASELINE_ID])]
        for nid, nu in shown:
            node_rows.append(
                _usage_row(f"#{nid} {names.get(nid, '')}".strip(), nu, durs.get(nid, "—"))
            )
        if tail:
            t_tot = TokenUsage()
            for _, tu in tail:
                t_tot = t_tot.add(tu)
            node_rows.append(
                _usage_row(
                    f"其余 {len(tail)} 个节点" if is_zh else f"Other {len(tail)} nodes", t_tot
                )
            )
        ov = session_overhead_usage(usage)
        if ov.total_tokens > 0 or ov.cost_usd > 0.0:
            node_rows.append(
                _usage_row("公共协调与审核开销" if is_zh else "Shared coordination overhead", ov)
            )
    return {
        "bullets": bullets,
        "role_rows": role_rows,
        "model_rows": model_rows,
        "node_rows": node_rows,
    }


def _usage_row(label: str, u: TokenUsage, duration: str = "—") -> dict[str, str]:
    return {
        "label": label,
        "duration": duration,
        "turns": str(u.turns),
        "input": format_token_count(u.input_tokens),
        "cache_read": format_token_count(u.cache_read_tokens),
        "cache_write": format_token_count(u.cache_write_tokens),
        "output": format_token_count(u.output_tokens),
        "total": format_token_count(u.total_tokens),
        "cost": format_usd(u.cost_usd, partial=u.unpriced_tokens > 0) if u.has_cost else "—",
    }


def _fmt_status(status: str, is_zh: bool, paused: bool) -> str:
    lbl = (
        _ZH_STATUS.get(status, status)
        if is_zh
        else _EN_STATUS.get(status, status.replace("_", " "))
    )
    return (f"{lbl}（已暂停）" if is_zh else f"{lbl} (paused)") if paused else lbl


def _fmt_node_duration(item: ExplorationItem, dur: int | None, is_zh: bool) -> str:
    exp = item.total_experiment_seconds()
    if dur is not None and dur > 0:
        tot = format_minute_duration(dur)
        if exp > 0 and dur > exp + 5:
            el = format_minute_duration(exp)
            return f"{tot}（实验 {el}）" if is_zh else f"{tot} (exp {el})"
        return tot
    if dur == 0 and item.started_at_seconds is not None and not item.reused_from:
        return "<1m"
    return ("复用" if is_zh else "Reused") if item.reused_from else "—"


def _experiment_outcome(item: ExplorationItem, is_zh: bool, paused: bool) -> str:
    eff = format_item_execution_efficiency(item, is_zh=is_zh)
    suf = f" [{eff}]" if eff else ""
    if item.experiment_summary:
        return f"{item.experiment_summary}{suf}"
    if item.measurements:
        return ("见下方测量表" if is_zh else "See measurements") + suf
    if item.experiment_results:
        parts: list[str] = []
        for rec in item.experiment_results[-3:]:
            tag = f"{rec.label}|early_stopped" if rec.early_stopped else rec.label
            detail_bits: list[str] = []
            if rec.checks:
                passed = sum(1 for ok in rec.checks.values() if ok)
                total = len(rec.checks)
                failed_names = [k for k, ok in rec.checks.items() if not ok]
                if failed_names:
                    f_str = ", ".join(failed_names[:2])
                    detail_bits.append(
                        f"{passed}/{total} 项通过（失败: {f_str}）"
                        if is_zh
                        else f"{passed}/{total} checks passed (failed: {f_str})"
                    )
                else:
                    detail_bits.append(
                        f"{passed}/{total} 项检查通过"
                        if is_zh
                        else f"{passed}/{total} checks passed"
                    )
            if rec.metrics and not rec.checks:
                detail_bits.append(
                    ", ".join(
                        f"{k}={format_report_metric_value(v)}"
                        for k, v in list(rec.metrics.items())[:2]
                    )
                )
            if rec.summary:
                detail_bits.append(rec.summary)
            elif not detail_bits:
                detail_bits.append(
                    ("提前停止" if is_zh else "early stopped")
                    if rec.early_stopped
                    else ("已完成" if is_zh else "completed")
                )
            parts.append(f"[{tag}] {'; '.join(detail_bits)}")
        return ("; ".join(parts)) + suf
    if item.experiment_result:
        return ("见探索记录" if is_zh else "See exploration record") + suf
    prev = ""
    if item.exploration_id != BASELINE_ID and item.target_metrics:
        ep = [
            f"{t.condition}/{t.metric} {format_report_metric_value(t.expected_value)}{f' {t.unit}' if t.unit else ''}"
            for t in item.target_metrics[:2]
            if t.expected_value is not None
        ]
        if ep:
            prev = f"（预期 {', '.join(ep)}）" if is_zh else f" (expected {', '.join(ep)})"
    if item.status == "experimenting":
        est = (
            format_minute_duration(item.estimated_seconds)
            if item.estimated_seconds is not None
            else None
        )
        if paused:
            return (
                (f"已暂停（预计 {est}）{prev}" if is_zh else f"Paused (est. {est}){prev}")
                if est
                else (("已暂停" if is_zh else "Paused") + prev)
            )
        return (
            (f"评测运行中（预计 {est}）{prev}" if is_zh else f"Running (est. {est}){prev}")
            if est
            else (("评测运行中" if is_zh else "Running") + prev)
        )
    if item.status == "queued_for_experiment":
        return (
            ("排队中（已暂停）" if is_zh else "Queued (paused)")
            if paused
            else ("排队中" if is_zh else "Queued")
        ) + prev
    if any(s.measurements for s in item.prior_stage_evaluations):
        return "见下方测量表" if is_zh else "See measurements"
    if item.prior_stage_evaluations:
        return "见探索记录" if is_zh else "See exploration record"
    if item.status in {"rejected", "retired", "reference", "mature"}:
        return "未测量" if is_zh else "Not measured"
    return ("待测量" if is_zh else "Not measured") + prev


def _format_mounted_kb_summary(entries: Sequence[KnowledgeEntry], is_zh: bool) -> str | None:
    if not entries:
        return None
    counts = Counter(e.package_name or e.category_title for e in entries)
    shown = [f"`{n}` ({c})" for n, c in counts.most_common(4) if n]
    more = len(counts) - len(shown)
    txt = ("、".join(shown) if is_zh else ", ".join(shown)) + (
        (f" 等另 {more} 个知识包" if is_zh else f" (+{more} more)") if more > 0 else ""
    )
    return (
        f"已挂载参考知识：共 {len(entries)} 张卡片（{txt}），详见 `runtime/knowledge/`。"
        if is_zh
        else f"Mounted reference knowledge: {len(entries)} cards across {txt} (see `runtime/knowledge/`)."
    )


def _collect_disproved_knowledge_cards(
    items: Sequence[ExplorationItem],
) -> dict[str, list[str]]:
    disproved: dict[str, list[str]] = {}
    for it in items:
        eid = it.exploration_id
        if not eid:
            continue
        for card_path, is_disproved in resolve_item_knowledge_refs(it):
            if is_disproved:
                nodes = disproved.setdefault(card_path, [])
                if eid not in nodes:
                    nodes.append(eid)
    return disproved


def _format_knowledge_entries(
    session_dir: Path,
    entries: list[KnowledgeEntry],
    *,
    disproved_kb_by_card: Mapping[str, Sequence[str]] = {},
    is_zh: bool = False,
) -> list[dict[str, str]]:
    res_s = session_dir.resolve()
    rows: list[dict[str, str]] = []
    for e in entries:
        res_e = e.path.resolve()
        try:
            rel = res_e.relative_to(res_s).as_posix()
        except ValueError:
            rel = Path(os.path.relpath(res_e, res_s)).as_posix()
        summary_txt = compact_report_cell(e.summary, max_chars=220)
        if disproved_by := disproved_kb_by_card.get(rel):
            tag = (
                f"[已被 {', '.join(f'#{eid}' for eid in disproved_by[:3])} 证伪] "
                if is_zh
                else f"[disproved by {', '.join(f'#{eid}' for eid in disproved_by[:3])}] "
            )
            summary_txt = f"{tag}{summary_txt}" if summary_txt else tag.strip()
        rows.append(
            {
                "title": e.title,
                "category_title": e.category_title,
                "package_name": e.package_name if e.source == "builtin" else "",
                "summary": summary_txt,
                "url": quote(rel),
            }
        )
    return rows


def _build_review_snapshot(
    *,
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary,
    canonical_catalog: Sequence[CatalogMetricEntry],
    operator_blocker: str | None,
    disproved_kb_by_card: Mapping[str, Sequence[str]] = {},
    is_zh: bool,
) -> list[str]:
    """Build a 10-second objective review summary for `$50` pause checks (Option A, #139)."""
    if not items and usage.is_empty:
        return []
    bullets: list[str] = []
    lang = "zh" if is_zh else "en"

    if usage.by_role:
        total_cost = sum(u.cost_usd for u in usage.by_role.values() if u.has_cost)
        if total_cost > 0.0:
            ranked = sorted(
                usage.by_role.items(),
                key=lambda kv: (kv[1].cost_usd, kv[1].total_tokens),
                reverse=True,
            )
            parts = [
                f"{localize_role_noun(role, lang)} {format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)} ({u.cost_usd / total_cost * 100:.0f}%)"
                for role, u in ranked[:5]
                if u.cost_usd > 0.0
            ]
            if parts:
                sep = "、" if is_zh else ", "
                bullets.append(
                    f"按角色花费结构：{sep.join(parts)}"
                    if is_zh
                    else f"Spend by role: {sep.join(parts)}"
                )
        else:
            total_tok = sum(u.total_tokens for u in usage.by_role.values())
            if total_tok > 0:
                ranked = sorted(
                    usage.by_role.items(), key=lambda kv: kv[1].total_tokens, reverse=True
                )
                parts = [
                    f"{localize_role_noun(role, lang)} {format_token_count(u.total_tokens)} ({u.total_tokens / total_tok * 100:.0f}%)"
                    for role, u in ranked[:5]
                    if u.total_tokens > 0
                ]
                if parts:
                    sep = "、" if is_zh else ", "
                    bullets.append(
                        f"按角色 Token 结构：{sep.join(parts)}"
                        if is_zh
                        else f"Tokens by role: {sep.join(parts)}"
                    )

    tot = usage.total
    if tot.total_tokens > 0:
        hit_pct = f"{tot.cache_hit_rate * 100:.0f}%" if tot.cache_hit_rate is not None else "0%"
        low_roles = [
            f"{localize_role_noun(r, lang)} {u.cache_hit_rate * 100:.0f}%"
            for r, u in usage.by_role.items()
            if u.turns >= 2
            and (u.input_tokens + u.cache_read_tokens) > 0
            and u.cache_hit_rate is not None
            and u.cache_hit_rate < 0.50
        ]
        low_note = ""
        if low_roles:
            joined = ("、" if is_zh else ", ").join(low_roles[:3])
            low_note = f"；偏低席位：{joined}" if is_zh else f"; low roles: {joined}"
        bullets.append(
            f"缓存命中率：{hit_pct}（缓存读取 {format_token_count(tot.cache_read_tokens)} / 未缓存输入 {format_token_count(tot.input_tokens)}{low_note}）"
            if is_zh
            else f"Prompt cache hit rate: {hit_pct} ({format_token_count(tot.cache_read_tokens)} cache read / {format_token_count(tot.input_tokens)} uncached input{low_note})"
        )

    if items:
        y = summarize_session_yield(items, canonical_catalog=canonical_catalog)
        mature_non_base = y.mature_non_base
        reference_n = y.reference_count
        ref_part = (
            (f"、参考 {reference_n} 个" if is_zh else f", {reference_n} reference")
            if reference_n
            else ""
        )
        gain_parts: list[str] = []
        for entry in y.canonical_catalog:
            if entry.best_source and entry.best_source != "#0":
                if entry.best_vs_baseline:
                    gain_parts.append(
                        f"{entry.condition}/{entry.metric} {entry.best_vs_baseline} ({entry.best_source})"
                    )
                elif entry.best_value is not None:
                    unit_s = f" {entry.unit}" if entry.unit else ""
                    if (
                        entry.baseline_value is not None
                        and isinstance(entry.baseline_value, int | float)
                        and isinstance(entry.best_value, int | float)
                        and (
                            (float(entry.best_value) > float(entry.baseline_value))
                            if entry.direction == "higher"
                            else (float(entry.best_value) < float(entry.baseline_value))
                        )
                    ):
                        gain_parts.append(
                            f"{entry.condition}/{entry.metric} "
                            f"{format_report_metric_value(entry.baseline_value)} -> "
                            f"{format_report_metric_value(entry.best_value)}{unit_s} ({entry.best_source})"
                        )
                    elif entry.baseline_value is None:
                        gain_parts.append(
                            f"{entry.condition}/{entry.metric}="
                            f"{format_report_metric_value(entry.best_value)}{unit_s} ({entry.best_source})"
                        )
            if len(gain_parts) >= 3:
                break
        if gain_parts:
            sep = "；" if is_zh else "; "
            bullets.append(
                f"前沿净增：新增成熟 {mature_non_base} 个{ref_part}（共 {y.total_count} 个节点）；{sep.join(gain_parts)}"
                if is_zh
                else f"Frontier net gain: {mature_non_base} mature beyond #0{ref_part} ({y.total_count} total); {sep.join(gain_parts)}"
            )
        elif not y.canonical_catalog and mature_non_base > 0:
            bullets.append(
                f"前沿净增：新增成熟 {mature_non_base} 个{ref_part}（共 {y.total_count} 个节点）；非标量检查型推进（详见探索进展）"
                if is_zh
                else f"Frontier net gain: {mature_non_base} mature beyond #0{ref_part} ({y.total_count} total); non-scalar check-based progress (see Explorations)"
            )
        else:
            bullets.append(
                f"前沿净增：新增成熟 {mature_non_base} 个{ref_part}（共 {y.total_count} 个节点），暂无相对 #0 的正式指标净增"
                if is_zh
                else f"Frontier net gain: {mature_non_base} mature beyond #0{ref_part} ({y.total_count} total), no validated metric gain over #0 yet"
            )

        dist_parts: list[str] = []
        if y.retired_count or y.rejected_count:
            dist_parts.append(
                f"未采纳 {y.retired_count} / 驳回 {y.rejected_count}"
                if is_zh
                else f"{y.retired_count} retired / {y.rejected_count} rejected"
            )
        if y.stopped_count and y.top_stop_reason is not None:
            top_reason, top_cnt = y.top_stop_reason
            dist_parts.append(
                f"提前停止 {y.stopped_count}（主因：{top_reason} ×{top_cnt}）"
                if is_zh
                else f"{y.stopped_count} stopped early (top: {top_reason} x{top_cnt})"
            )
        if y.failed_evals:
            dist_parts.append(
                f"失败测量 {y.failed_evals} 次"
                if is_zh
                else f"{y.failed_evals} failed measurements"
            )
        if y.pending_cleanup_count:
            dist_parts.append(
                f"待确认清理 {y.pending_cleanup_count} 项"
                if is_zh
                else f"{y.pending_cleanup_count} pending cleanup"
            )
        if operator_blocker:
            dist_parts.append("存在待解外部阻塞" if is_zh else "active external blocker")
        if dist_parts:
            sep = "；" if is_zh else "; "
            bullets.append(
                f"卡顿与失败分布：{sep.join(dist_parts)}"
                if is_zh
                else f"Stalls and failures: {sep.join(dist_parts)}"
            )
        else:
            bullets.append(
                "卡顿与失败分布：无淘汰、驳回或失败测量"
                if is_zh
                else "Stalls and failures: none recorded"
            )
    if disproved_kb_by_card:
        card_bits = [
            (
                f"`{card}`（由 {', '.join(f'#{eid}' for eid in eids[:4])} 证伪）"
                if is_zh
                else f"`{card}` (disproved by {', '.join(f'#{eid}' for eid in eids[:4])})"
            )
            for card, eids in list(disproved_kb_by_card.items())[:8]
        ]
        sep = "；" if is_zh else "; "
        bullets.append(
            f"已证伪知识卡片：{sep.join(card_bits)}"
            if is_zh
            else f"Disproved knowledge cards: {sep.join(card_bits)}"
        )
    return bullets


def _detect_operator_blocker(
    directory: Path, pool: ExplorationPool, fmt_outcome: str | None, is_zh: bool
) -> str | None:
    auth: list[str] = []
    sf = directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if sf.is_file():
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and isinstance(
                ra := raw.get("auth_required_harnesses"), list
            ):
                auth = sorted({str(h).strip() for h in ra if str(h).strip()})
    parts: list[str] = []
    if auth and not (fmt_outcome and ("登录" in fmt_outcome or "sign-in" in fmt_outcome.lower())):
        ht = ", ".join(f"`{h}`" for h in auth)
        parts.append(
            f"需要外部操作：{ht} 登录授权已失效，重新登录后可恢复对应席位。"
            if is_zh
            else f"Waiting on external action: {ht} CLI sign-in expired; re-authenticate to restore affected seats."
        )
    blocker = ""
    with suppress(OSError, ValueError):
        _, prog = pool.read_progress()
        blocker = (prog.experiment_blocker or "").strip()
    if blocker and (not fmt_outcome or blocker not in fmt_outcome):
        parts.append(f"当前待解阻塞：{blocker}" if is_zh else f"Active session blocker: {blocker}")
    return " ".join(parts) if parts else None


def _escape_md_cell(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))
