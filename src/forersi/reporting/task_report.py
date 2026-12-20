# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Markdown and progress-chart publication for session `report.md` snapshots."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from forersi.agent_runtimes.account_profiles import QUOTA_RESET_ETA_RE, compact_reset_eta
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    session_overhead_usage,
)
from forersi.utils.paths import replace_path, write_private_text
from forersi.utils.prompt_renderer import render_prompt
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
    format_seconds,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
    KnowledgeEntry,
)
from forersi.workflow_runtimes.quota_recovery import (
    AUTH_STOP_KEYWORDS,
    ROLLING_QUOTA_KEYWORDS,
    parse_quota_stop_actor_and_model,
)
from forersi.workflow_runtimes.task import TaskBudgets, read_task_budgets
from forersi.workflow_runtimes.task_state import read_reference_landmarks
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

from . import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from .chart_layout import build_chart_session_meta
from .frontier_brief import write_frontier_brief
from .progress_charts import (
    render_alternate_axis_charts,
    render_progress_charts,
)

__all__ = [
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

ZH_STATUS_NAMES: dict[str, str] = {
    "pending_confirmation": "待确认",
    "approved": "已批准",
    "rejected": "已拒绝",
    "exploring": "探索中",
    "queued_for_experiment": "实验排队中",
    "experimenting": "实验中",
    "retired": "未采纳",
    "mature": "已成熟",
}


def write_task_report(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_base: KnowledgeBase | None = None,
    selecting_focuses: Sequence[str] = (),
    write_brief: bool = True,
) -> Path:
    """Render `report.md` and PNG progress charts from one `pool` and usage snapshot.

    Called serialized by `TaskDefaultWorkflow` whenever exploration state, measurements, or task
    completion changes. Returns the published `report.md` path.

    Atomic staging & publication flow:
        pool.list() --> group_measurements(items) & collect_session_usage()
            --> [groups] open TemporaryDirectory inside `report_assets/`
                --> render_comparisons(): write PNG charts
            --> render Jinja template `task_report.md.j2` in memory
            --> replace_path() every staged PNG into `report_assets/` (same filesystem)
            --> write_private_text(`report.md`) & `write_frontier_brief()`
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
    is_zh = contains_cjk(goal)
    paused = bool(outcome)
    explorations: list[dict[str, object]] = []
    for item in items:
        exploration_id = item.exploration_id
        assert exploration_id is not None  # Pool snapshots only expose registered items.
        location = pool.item_directory(exploration_id, item.name).relative_to(directory)
        progress_url = quote((location / PROGRESS_FILENAME).as_posix())
        node_dur = item.node_duration_seconds(usage.active_seconds)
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
                    compact_report_cell(item.analysis_summary, max_chars=220)
                    if item.analysis_summary
                    else None
                ),
                "adopted_conditions": item.adopted_conditions,
                "is_baseline": exploration_id == BASELINE_ID,
            }
        )

    is_evolving = outcome is None
    baseline_name = (
        items[baseline_index].name
        if baseline_index is not None and 0 <= baseline_index < len(items)
        else ""
    )
    resolved_kb = knowledge_base if knowledge_base is not None else KnowledgeBase(directory)
    if write_brief:
        write_frontier_brief(
            pool,
            goal,
            outcome=outcome,
            items=items,
            usage=usage,
            knowledge_base=resolved_kb,
            selecting_focuses=selecting_focuses,
        )

    needs_assets = bool(groups)
    assets_directory = directory / REPORT_ASSETS_DIRECTORY
    if needs_assets:
        assets_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage temporary assets inside `assets_directory` so `replace_path` stays on one filesystem
    # and never leaves partial files or broken Markdown image links if rendering fails.
    with (
        TemporaryDirectory(prefix=".task-report-", dir=assets_directory)
        if needs_assets
        else nullcontext()
    ) as temporary:
        staging = Path(temporary) if temporary is not None else None
        comparisons = (
            render_comparisons(
                staging,
                groups,
                baseline_index,
                items=items,
                is_zh=is_zh,
                is_evolving=is_evolving,
                total_explorations=len(items),
                usage=usage,
                baseline_name=baseline_name,
                reference_landmarks=read_reference_landmarks(directory),
                cache_directory=assets_directory,
            )
            if staging is not None and groups
            else []
        )
        catalog = pool.comparison_catalog()
        leader_ids = {
            norm
            for entry in catalog
            for key in ("best_source", "best_reference_source")
            if isinstance(entry.get(key), str) and (norm := str(entry[key]).strip().lstrip("#"))
        }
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
        metric_progress = build_metric_progress_rows(catalog, is_zh=is_zh)
        efficiency_cost = build_efficiency_cost_context(
            usage,
            is_zh=is_zh,
            explorations=explorations,
            budgets=read_task_budgets(directory),
        )
        knowledge_entries = format_knowledge_report_entries(
            directory, resolved_kb.list_session(KNOWLEDGE_KIND)
        )
        meta_knowledge_entries = format_knowledge_report_entries(
            directory, resolved_kb.list_session(META_KNOWLEDGE_KIND)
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
        contents = render_prompt(
            REPORT_TEMPLATE,
            {
                "goal": goal.strip(),
                "is_zh": is_zh,
                "outcome": format_report_outcome(outcome, is_zh=is_zh),
                "latest_watchdog": latest_watchdog,
                "metric_progress": metric_progress,
                "efficiency_cost": efficiency_cost,
                "explorations": displayed_explorations,
                "total_explorations_count": len(explorations),
                "knowledge_entries": knowledge_entries,
                "meta_knowledge_entries": meta_knowledge_entries,
                "comparisons": comparisons,
                "condition_tables": condition_tables,
                "markdown_cell": escape_markdown_cell,
            },
        )
        active_files: set[str] = set()
        if staging is not None:
            for asset in staging.iterdir():
                active_files.add(asset.name)
                replace_path(asset, assets_directory / asset.name)
        write_private_text(report_path, contents.rstrip() + "\n")
        if assets_directory.is_dir():
            for existing in assets_directory.iterdir():
                if (
                    existing.is_file()
                    and existing.suffix in {".png", ".svg"}
                    and existing.name not in active_files
                ):
                    existing.unlink(missing_ok=True)
    return report_path


def comparison_asset_stems(
    keys: Sequence[ComparisonKey],
) -> dict[ComparisonKey, str]:
    """Map sorted `ComparisonKey`s to deterministic collision-free `report_assets/` filename stems."""
    stems: dict[ComparisonKey, str] = {}
    slugs: Counter[str] = Counter()
    for key in sorted(keys):
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        suffix = f"--{slugs[slug]}" if slugs[slug] > 1 else ""
        stems[key] = f"{slug}{suffix}"
    return stems


def render_comparisons(
    staging: Path,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
    *,
    items: Sequence[ExplorationItem] = (),
    is_zh: bool = False,
    is_evolving: bool = False,
    total_explorations: int = 0,
    usage: SessionUsageSummary | None = None,
    baseline_name: str = "",
    reference_landmarks: Sequence[tuple[str, str, str, float]] = (),
    cache_directory: Path | None = None,
) -> list[dict[str, object]]:
    """Generate milestone and search PNG charts and template context dicts into `staging`.

    Called by `write_task_report()` for sorted `ComparisonKey` groups. Disambiguates slug
    collisions deterministically (`--2`, `--3`, ...) in sorted key order.
    """
    sections: list[dict[str, object]] = []
    stems_by_key = comparison_asset_stems(list(groups))
    base_meta = build_chart_session_meta(
        condition="",
        metric="",
        unit="",
        is_zh=is_zh,
        is_evolving=is_evolving,
        items=items,
        usage=usage,
        baseline_name=baseline_name,
        include_stage_history=True,
    )
    if total_explorations > base_meta.total_explorations:
        base_meta = replace(base_meta, total_explorations=total_explorations)
    sorted_items = sorted(groups.items())

    def render_group_section(
        entry: tuple[ComparisonKey, list[Observation]],
    ) -> dict[str, object]:
        key, observations = entry
        condition, metric, unit, direction = key
        objective = (
            ("越高越好" if direction == "higher" else "越低越好")
            if is_zh
            else ("Higher is better" if direction == "higher" else "Lower is better")
        )
        title = f"{condition} · {metric} ({unit})"
        stem = stems_by_key[key]
        baseline = comparison_baseline(observations, baseline_index)
        baseline_source = baseline.source.exploration_id if baseline is not None else None
        baseline_value = baseline.value if baseline is not None else None
        matched_refs = tuple(
            (lbl, val)
            for ref_cond, ref_metric, lbl, val in reference_landmarks
            if ref_cond == condition and ref_metric == metric
        )
        chart_meta = replace(
            base_meta,
            condition=condition,
            metric=metric,
            unit=unit,
            reference_lines=matched_refs,
        )
        milestones, search = render_progress_charts(
            staging,
            stem,
            f"{title} · {objective}",
            direction,
            observations,
            baseline_index,
            baseline,
            meta=chart_meta,
            cache_directory=cache_directory,
        )
        alt_charts = render_alternate_axis_charts(
            staging,
            stem,
            f"{title} · {objective}",
            direction,
            observations,
            baseline_index,
            baseline,
            meta=chart_meta,
            cache_directory=cache_directory,
        )

        results = {}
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
        milestones_svg = Path(milestones).with_suffix(".svg").name
        search_svg = Path(search).with_suffix(".svg").name
        return {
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
            "milestones_url": (REPORT_ASSETS_DIRECTORY / milestones).as_posix(),
            "milestones_svg_url": (REPORT_ASSETS_DIRECTORY / milestones_svg).as_posix(),
            "search_url": (REPORT_ASSETS_DIRECTORY / search).as_posix(),
            "search_svg_url": (REPORT_ASSETS_DIRECTORY / search_svg).as_posix(),
            "milestones_time_url": (
                (REPORT_ASSETS_DIRECTORY / alt_charts[0]).as_posix()
                if alt_charts is not None
                else None
            ),
            "milestones_time_svg_url": (
                (
                    REPORT_ASSETS_DIRECTORY / Path(alt_charts[0]).with_suffix(".svg").name
                ).as_posix()
                if alt_charts is not None
                else None
            ),
            "search_step_url": (
                (REPORT_ASSETS_DIRECTORY / alt_charts[1]).as_posix()
                if alt_charts is not None
                else None
            ),
            "search_step_svg_url": (
                (
                    REPORT_ASSETS_DIRECTORY / Path(alt_charts[1]).with_suffix(".svg").name
                ).as_posix()
                if alt_charts is not None
                else None
            ),
        }

    if len(sorted_items) <= 1:
        sections.extend(render_group_section(entry) for entry in sorted_items)
        return sections
    import os
    from concurrent.futures import ThreadPoolExecutor

    max_workers = min(8, len(sorted_items), max(2, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
        sections.extend(pool_exec.map(render_group_section, sorted_items))
    return sections


def build_metric_progress_rows(
    catalog: Sequence[dict[str, object]],
    *,
    is_zh: bool,
) -> list[dict[str, str]]:
    """Format compact baseline and strongest-node summary rows for `report.md`."""
    rows: list[dict[str, str]] = []
    has_any_signal = any(
        entry.get("baseline_value") is not None
        or entry.get("best_value") is not None
        or entry.get("best_reference_value") is not None
        for entry in catalog
    )
    if not has_any_signal:
        return rows
    for entry in catalog:
        unit = str(entry.get("unit") or "")
        arrow = "↑" if entry.get("direction") == "higher" else "↓"
        unit_lbl = f" ({unit})" if unit else ""
        label = f"{entry['condition']} · {entry['metric']}{unit_lbl} {arrow}"

        bval = entry.get("baseline_value")
        bsrc = entry.get("baseline_source")
        if bval is not None:
            src_note = f" ({bsrc})" if bsrc and bsrc != "#0" else ""
            baseline_cell = f"{format_report_metric_value(bval)}{src_note}"
        else:
            baseline_cell = "—"

        best_val = entry.get("best_value")
        best_src = entry.get("best_source")
        best_vs_base = entry.get("best_vs_baseline")
        raw_settled = entry.get("settled_since_best")
        settled_since = (
            int(raw_settled)
            if isinstance(raw_settled, int | float | str) and raw_settled != ""
            else 0
        )
        raw_mature = entry.get("mature_since_best")
        mature_since = (
            int(raw_mature) if isinstance(raw_mature, int | float | str) and raw_mature != "" else 0
        )
        ref_val = entry.get("best_reference_value")
        ref_src = entry.get("best_reference_source")
        ref_vs_base = entry.get("best_reference_vs_baseline")
        ref_suffix = ""
        if ref_val is not None and ref_src is not None:
            ref_val_str = format_report_metric_value(ref_val)
            ref_delta = f", {ref_vs_base}" if ref_vs_base else ""
            ref_suffix = (
                f"；快筛待转正 {ref_src}: {ref_val_str}{ref_delta}"
                if is_zh
                else f"; ref {ref_src}: {ref_val_str}{ref_delta}"
            )
        if best_val is not None and best_src is not None:
            best_val_str = format_report_metric_value(best_val)
            parts = [str(best_src)]
            if best_vs_base:
                parts.append(str(best_vs_base))
            if settled_since >= 3:
                if is_zh:
                    parts.append(
                        f"此后 {settled_since} 个结项、{mature_since} 个成熟节点未刷新"
                        if mature_since > 0
                        else f"此后 {settled_since} 个结项节点未刷新"
                    )
                else:
                    parts.append(
                        f"unbeaten for {settled_since} settled / {mature_since} mature nodes"
                        if mature_since > 0
                        else f"unbeaten for {settled_since} nodes"
                    )
            best_cell = f"{best_val_str} ({', '.join(parts)}{ref_suffix})"
        elif ref_val is not None and ref_src is not None:
            ref_val_str = format_report_metric_value(ref_val)
            ref_delta = f" ({ref_vs_base})" if ref_vs_base else ""
            best_cell = (
                f"—（快筛待转正 {ref_src}: {ref_val_str}{ref_delta}）"
                if is_zh
                else f"— (ref {ref_src}: {ref_val_str}{ref_delta})"
            )
        else:
            best_cell = "—"

        rows.append(
            {
                "label": label,
                "baseline": baseline_cell,
                "best": best_cell,
            }
        )
    return rows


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
    must_keep: set[str] = set()
    recent_stopped_ids = {
        str(row["id"]) for row in [r for r in explorations if r.get("branch_stop_reason")][-12:]
    }
    for row in explorations:
        eid = str(row["id"])
        status = status_by_id.get(eid)
        if (
            row.get("is_baseline")
            or row.get("cleanup_pending")
            or eid in recent_stopped_ids
            or eid in leader_ids
            or status in ACTIVE_EXPLORATION_STATUSES
        ):
            must_keep.add(eid)
    selected_ids = set(must_keep)
    # Fill remaining budget with recent adopted/mature nodes, then most recent nodes overall.
    for row in reversed(explorations):
        if len(selected_ids) >= limit:
            break
        eid = str(row["id"])
        if eid not in selected_ids and (
            row.get("adopted_conditions") or status_by_id.get(eid) == "mature"
        ):
            selected_ids.add(eid)
    for row in reversed(explorations):
        if len(selected_ids) >= limit:
            break
        eid = str(row["id"])
        if eid not in selected_ids:
            selected_ids.add(eid)
    return [row for row in explorations if str(row["id"]) in selected_ids]


def build_condition_tables(
    comparisons: list[dict[str, object]],
    explorations: list[dict[str, object]],
    *,
    leader_ids: set[str] | None = None,
) -> list[dict[str, object]]:
    """Group `comparisons` by `condition` and chunk columns/rows so Markdown tables stay readable."""
    by_condition: dict[str, list[dict[str, object]]] = {}
    for group in comparisons:
        cond = str(group["condition"])
        by_condition.setdefault(cond, []).append(group)
    pinned_leaders = leader_ids or set()

    tables: list[dict[str, object]] = []
    for cond, cond_groups in by_condition.items():
        ordered = sorted(
            cond_groups,
            key=lambda g: (
                0 if g["direction"] == "higher" else 1,
                str(g["metric_label"]),
            ),
        )
        measured_ids = {
            eid for g in ordered if isinstance(res_map := g.get("results"), dict) for eid in res_map
        }
        if not measured_ids:
            continue
        rows = [item for item in explorations if item["is_baseline"] or item["id"] in measured_ids]
        total_rows = len(rows)
        if total_rows > MAX_REPORT_CONDITION_ROWS:
            keep_ids = {
                str(row["id"])
                for row in rows
                if row.get("is_baseline") or str(row["id"]) in pinned_leaders
            }
            for row in reversed(rows):
                if len(keep_ids) >= MAX_REPORT_CONDITION_ROWS:
                    break
                if row.get("adopted_conditions"):
                    keep_ids.add(str(row["id"]))
            for row in reversed(rows):
                if len(keep_ids) >= MAX_REPORT_CONDITION_ROWS:
                    break
                keep_ids.add(str(row["id"]))
            rows = [row for row in rows if str(row["id"]) in keep_ids]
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
    budgets: TaskBudgets | None = None,
) -> dict[str, object] | None:
    """Format localized runtime, experiment compute, and LLM token/cost rows for `report.md`."""
    if usage.is_empty:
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

    tot = usage.total
    if tot.total_tokens > 0:
        hit = f"{tot.cache_hit_rate * 100:.0f}%" if tot.cache_hit_rate is not None else "0%"
        tok_str = format_token_count(tot.total_tokens)
        if resolved_budgets.token_budget is not None:
            tok_str = f"{tok_str} / {format_token_count(resolved_budgets.token_budget)}"
        if is_zh:
            bullets.append(
                f"LLM Token 用量：{tok_str}（{tot.turns} 次调用 · "
                f"未缓存输入 {format_token_count(tot.input_tokens)}、缓存命中 {format_token_count(tot.cache_read_tokens)}"
                + (
                    f"、缓存写入 {format_token_count(tot.cache_write_tokens)}"
                    if tot.cache_write_tokens
                    else ""
                )
                + f"、输出 {format_token_count(tot.output_tokens)}，缓存命中率 {hit}）"
            )
        else:
            bullets.append(
                f"LLM token usage: {tok_str} ({tot.turns} calls · "
                f"{format_token_count(tot.input_tokens)} uncached input, "
                f"{format_token_count(tot.cache_read_tokens)} cache read"
                + (
                    f", {format_token_count(tot.cache_write_tokens)} cache write"
                    if tot.cache_write_tokens
                    else ""
                )
                + f", {format_token_count(tot.output_tokens)} output; {hit} cache hit)"
            )
        if tot.has_cost or usage.unpriced_models:
            cost_str = (
                format_usd(tot.cost_usd, partial=bool(usage.unpriced_models))
                if tot.has_cost
                else ("未配置单价" if is_zh else "unpriced")
            )
            if tot.has_cost and resolved_budgets.cost_budget is not None:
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

    def format_usage_row(
        label: str,
        row_usage: TokenUsage,
        *,
        duration_label: str = "—",
    ) -> dict[str, str]:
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

    role_rows = [format_usage_row(role, u) for role, u in usage.by_role.items()]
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
            node_name = names_by_id.get(node_id, "")
            label = f"#{node_id} {node_name}".strip()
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
                format_usage_row("会话公共开销" if is_zh else "Session overhead", overhead)
            )
    return {
        "bullets": bullets,
        "role_rows": role_rows,
        "model_rows": model_rows,
        "node_rows": node_rows,
    }


def format_report_status(status: str, *, is_zh: bool, paused: bool = False) -> str:
    """Return a localized exploration status label for `report.md`."""
    label = ZH_STATUS_NAMES.get(status, status) if is_zh else status.replace("_", " ")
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
        total_lbl = format_seconds(node_duration_seconds)
        if exp_secs > 0 and node_duration_seconds > exp_secs + 5:
            exp_lbl = format_seconds(exp_secs)
            return f"{total_lbl}（实验 {exp_lbl}）" if is_zh else f"{total_lbl} (exp {exp_lbl})"
        return total_lbl
    if node_duration_seconds == 0 and item.started_at_seconds is not None and not item.reused_from:
        return "<1s"
    if item.reused_from:
        return "复用" if is_zh else "Reused"
    return "—"


def experiment_outcome(item: ExplorationItem, *, is_zh: bool = False, paused: bool = False) -> str:
    """Return the concise experiment-column label for `item` in `report.md`'s summary table."""
    if item.experiment_summary:
        return item.experiment_summary
    if item.measurements:
        return "见下方测量表" if is_zh else "See measurements"
    if item.experiment_result:
        return "见探索记录" if is_zh else "See exploration record"
    if item.status == "experimenting":
        if paused:
            if item.estimated_seconds is not None:
                est = format_seconds(item.estimated_seconds)
                return f"已暂停（预计 {est}）" if is_zh else f"Paused (est. {est})"
            return "已暂停" if is_zh else "Paused"
        if item.estimated_seconds is not None:
            est = format_seconds(item.estimated_seconds)
            return f"评测运行中（预计 {est}）" if is_zh else f"Running (est. {est})"
        return "评测运行中" if is_zh else "Running"
    if item.status == "queued_for_experiment":
        if paused:
            return "排队待测（已暂停）" if is_zh else "Queued (paused)"
        return "排队待测" if is_zh else "Queued"
    if item.prior_stage_durations:
        count = len(item.prior_stage_durations)
        durations = [format_seconds(s) for s in item.prior_stage_durations if s > 0]
        if is_zh:
            if durations:
                return f"已完成 {count} 轮阶段实验（{' → '.join(durations)}）"
            return f"已完成 {count} 个阶段"
        suffix = f" ({' -> '.join(durations)})" if durations else ""
        return f"Completed {count} stage(s){suffix}"
    if item.status in {"rejected", "retired", "mature"}:
        return "未测量" if is_zh else "Not measured"
    return "待测量" if is_zh else "Not measured"


def format_knowledge_report_entries(
    session_directory: Path,
    entries: list[KnowledgeEntry],
) -> list[dict[str, str]]:
    """Build relative Markdown link descriptors for session `knowledge_base/` entries."""
    formatted: list[dict[str, str]] = []
    for entry in entries:
        rel_url = quote(entry.path.relative_to(session_directory).as_posix())
        formatted.append(
            {
                "title": entry.title,
                "category_title": entry.category_title,
                "summary": compact_report_cell(entry.summary, max_chars=220),
                "url": rel_url,
            }
        )
    return formatted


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


def format_report_outcome(outcome: str | None, *, is_zh: bool) -> str | None:
    """Localize raw English runtime pause/stop messages cleanly inside Chinese `report.md` snapshots."""
    if outcome is None:
        return None
    cleaned = " ".join(outcome.split())
    if not cleaned or not is_zh or contains_cjk(cleaned):
        return outcome.strip()
    lower = cleaned.lower()
    if "per-harness budget reached" in lower or any(
        keyword in lower for keyword in ROLLING_QUOTA_KEYWORDS
    ):
        _, model_name = parse_quota_stop_actor_and_model(cleaned)
        eta_match = QUOTA_RESET_ETA_RE.search(cleaned)
        eta_text = compact_reset_eta(eta_match.group(1)) if eta_match else ""
        eta_note = f"（预计 {eta_text} 后重置）" if eta_text else ""
        prefix = f"{model_name} 模型额度已用尽" if model_name else "当前模型额度已用尽"
        return (
            f"{prefix}{eta_note}，检查点已保存，额度恢复或切换模型后可运行 `forersi resume` 继续。"
        )
    if any(keyword in lower for keyword in AUTH_STOP_KEYWORDS):
        return "当前运行后端需要完成登录授权，登录后可运行 `forersi resume` 从断点恢复。"
    if "time budget" in lower or "time limit" in lower or "deadline" in lower:
        return "已达到设定的运行时长上限，会话已保存并暂停。"
    if "cost budget" in lower or "token budget" in lower or "budget reached" in lower:
        return "已达到设定的费用或 Token 预算上限，会话已保存并暂停。"
    if lower.startswith(("paused by user", "paused from ui")):
        return "已按用户请求暂停，检查点已保存。"
    if lower.startswith(("stopped by user", "stopped from ui")):
        return "已手动停止会话。"
    return f"运行暂停：{cleaned}"


def escape_markdown_cell(text: str) -> str:
    """Collapse whitespace and backslash-escape Markdown table/link punctuation in `text`."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))
