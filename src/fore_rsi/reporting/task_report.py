# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Markdown and progress-chart publication for session `report.md` snapshots."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from fore_rsi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    session_overhead_usage,
)
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.prompt_renderer import render_prompt
from fore_rsi.utils.text import contains_cjk
from fore_rsi.workflow_runtimes.exploration_pool import (
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
    format_seconds,
)
from fore_rsi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
    KnowledgeEntry,
)
from fore_rsi.workflow_runtimes.task import TaskBudgets, read_task_budgets
from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports

from . import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from .progress_charts import ChartSessionMeta, render_progress_charts

__all__ = ["FRONTIER_BRIEF_FILENAME", "write_frontier_brief", "write_task_report"]

REPORT_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
REPORT_ASSETS_DIRECTORY = Path("report_assets")
FRONTIER_BRIEF_FILENAME = "frontier_brief.md"
MAX_FRONTIER_MATURE_ITEMS = 16
MAX_FRONTIER_ACTIVE_ITEMS = 32
MAX_FRONTIER_RECENT_SETTLED = 12


def write_task_report(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    usage: SessionUsageSummary | None = None,
) -> Path:
    """Render `report.md` and PNG progress charts from one `pool` and usage snapshot.

    Called serialized by `DefaultWorkflow` whenever exploration state, measurements, or task
    completion changes. Returns the published `report.md` path.

    Atomic staging & publication flow:
        pool.list() --> group_measurements(items) & collect_session_usage()
            --> [groups] open TemporaryDirectory inside `report_assets/`
                --> render_comparisons(): write PNG charts
            --> render Jinja template `task_report.md.j2` in memory
            --> os.replace() every staged PNG into `report_assets/` (same filesystem)
            --> write_private_text(`report.md`) & `explorations/frontier_brief.md`
    """
    directory = pool.directory.parent
    report_path = directory / "report.md"
    items = pool.list()
    if usage is None:
        usage = collect_session_usage(directory, items=items)
    baseline_index, groups = group_measurements(items)
    groups = comparable_groups(items, groups)
    is_zh = contains_cjk(goal)
    active_statuses = {
        "pending_confirmation",
        "approved",
        "exploring",
        "queued_for_experiment",
        "experimenting",
    }
    paused = bool(outcome)
    explorations = []
    for item in items:
        exploration_id = item.exploration_id
        assert exploration_id is not None  # Pool snapshots only expose registered items.
        location = pool.item_directory(exploration_id, item.name).relative_to(directory)
        progress_url = quote((location / PROGRESS_FILENAME).as_posix())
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
                    item.status, is_zh=is_zh, paused=paused and item.status in active_statuses,
                ),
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

    is_evolving = outcome is None or any(item.status in active_statuses for item in items)
    baseline_name = (
        items[baseline_index].name
        if baseline_index is not None and 0 <= baseline_index < len(items)
        else ""
    )

    needs_assets = bool(groups)
    assets_directory = directory / REPORT_ASSETS_DIRECTORY
    if needs_assets:
        assets_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage temporary assets inside `assets_directory` so `Path.replace` stays on one filesystem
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
                is_zh=is_zh,
                is_evolving=is_evolving,
                total_explorations=len(items),
                usage=usage,
                baseline_name=baseline_name,
            )
            if staging is not None and groups
            else []
        )
        condition_tables = build_condition_tables(comparisons, explorations)
        efficiency_cost = build_efficiency_cost_context(
            usage,
            is_zh=is_zh,
            explorations=explorations,
            budgets=read_task_budgets(directory),
        )
        knowledge_base = KnowledgeBase(directory)
        knowledge_entries = format_knowledge_report_entries(
            directory, knowledge_base.list_session(KNOWLEDGE_KIND)
        )
        meta_knowledge_entries = format_knowledge_report_entries(
            directory, knowledge_base.list_session(META_KNOWLEDGE_KIND)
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
                "outcome": outcome,
                "latest_watchdog": latest_watchdog,
                "efficiency_cost": efficiency_cost,
                "explorations": explorations,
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
                asset.replace(assets_directory / asset.name)
        write_private_text(report_path, contents.rstrip() + "\n")
        write_frontier_brief(pool, goal, outcome=outcome, items=items)
        if assets_directory.is_dir():
            for existing in assets_directory.iterdir():
                if (
                    existing.is_file()
                    and existing.suffix in {".png", ".csv"}
                    and existing.name not in active_files
                ):
                    existing.unlink(missing_ok=True)
    return report_path


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
) -> Path:
    """Write a bounded O(1)-size `<session>/explorations/frontier_brief.md` summary without Matplotlib.

    Stored inside `pool.directory` (`<session>/explorations/`) rather than `<session>/shared/` so
    `Work progress -> Message space` and `--reference` shared-doc reuse remain strictly scoped to
    team-authored profile/runbook artifacts. Preserves multi-objective Pareto leaders and
    `adopted_conditions` trunks ahead of scalar-gain ranking, and directs deep historical lookups
    to the `query_explorations` MCP tool and `report.md`.
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    catalog = pool.comparison_catalog()
    baseline_index, groups = group_measurements(resolved_items)
    comparable = comparable_groups(resolved_items, groups)
    baselines_by_key = {
        key: comparison_baseline(obs, baseline_index) for key, obs in comparable.items()
    }

    best_gain_by_id: dict[str, float] = {}
    headline_by_id: dict[str, list[str]] = {}
    pareto_leader_ids: set[str] = set()
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines_by_key.get(key)
        valid_obs = [
            obs for obs in obs_list if obs.measurement.status == "valid" and obs.measurement.value is not None
        ]
        if valid_obs:
            peak_val = (
                max(obs.measurement.value for obs in valid_obs if obs.measurement.value is not None)
                if direction == "higher"
                else min(obs.measurement.value for obs in valid_obs if obs.measurement.value is not None)
            )
            for obs in valid_obs:
                if obs.measurement.value == peak_val and obs.exploration_id != BASELINE_ID:
                    pareto_leader_ids.add(obs.exploration_id)
        for obs in valid_obs:
            gain = (
                None
                if obs.exploration_id == BASELINE_ID
                else improvement_percent(obs.measurement, base)
            )
            gain_str = f" ({format_improvement_percent(gain)})" if gain is not None else ""
            headline_by_id.setdefault(obs.exploration_id, []).append(
                f"{condition}/{metric}={obs.measurement.value} {unit}{gain_str}".strip()
            )
            if gain is not None:
                prev = best_gain_by_id.get(obs.exploration_id)
                if prev is None or gain > prev:
                    best_gain_by_id[obs.exploration_id] = gain

    active_count = (
        counts["pending_confirmation"]
        + counts["approved"]
        + counts["exploring"]
        + counts["queued_for_experiment"]
        + counts["experimenting"]
    )
    if is_zh:
        lines: list[str] = [
            "# 会话前沿简报",
            "",
            f"目标：{goal.strip()}",
            (
                f"探索池汇总：共 {len(resolved_items)} 个节点"
                f"（成熟 {counts['mature']}、在途 {active_count}、"
                f"未采纳 {counts['retired']}、已驳回 {counts['rejected']}）"
            ),
        ]
        if outcome:
            lines.append(f"当前状态：{compact_report_cell(outcome, max_chars=180)}")
        lines.append("")
    else:
        lines = [
            "# Session Frontier Brief",
            "",
            f"Goal: {goal.strip()}",
            (
                f"Pool summary: {len(resolved_items)} total "
                f"({counts['mature']} mature, {active_count} active, "
                f"{counts['retired']} retired, {counts['rejected']} rejected)"
            ),
        ]
        if outcome:
            lines.append(f"Outcome: {compact_report_cell(outcome, max_chars=180)}")
        lines.append("")

    if catalog:
        lines.append("## 基准对照指标" if is_zh else "## Canonical Comparison Baselines")
        lines.append("")
        for entry in catalog:
            bval = entry.get("baseline_value")
            bsrc = entry.get("baseline_source")
            if is_zh:
                dir_note = "越高越好" if entry["direction"] == "higher" else "越低越好"
                base_note = f"{bval} {entry['unit']}（来自 {bsrc}）".strip() if bval is not None else "待 #0 实测"
                lines.append(
                    f"- `{entry['condition']} / {entry['metric']}`（{entry['unit']}，{dir_note}）：{base_note}"
                )
            else:
                base_note = (
                    f"{bval} {entry['unit']} from {bsrc}".strip()
                    if bval is not None
                    else "pending #0"
                )
                lines.append(
                    f"- `{entry['condition']} / {entry['metric']}` ({entry['unit']}, {entry['direction']} is better): {base_note}"
                )
        lines.append("")

    mature_items = [
        item for item in resolved_items if item.status == "mature" and item.exploration_id is not None
    ]
    if mature_items:
        baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
        non_baseline = [item for item in mature_items if item.exploration_id != BASELINE_ID]
        ranked_mature = sorted(
            non_baseline,
            key=lambda it: (
                1
                if ((it.exploration_id or "") in pareto_leader_ids or bool(it.adopted_conditions))
                else 0,
                best_gain_by_id.get(it.exploration_id or "", float("-inf")),
                int(it.exploration_id) if (it.exploration_id or "").isdecimal() else -1,
            ),
            reverse=True,
        )[: max(0, MAX_FRONTIER_MATURE_ITEMS - len(baseline_nodes))]
        selected_mature = [*baseline_nodes, *ranked_mature]
        lines.append(
            f"## 成熟前沿节点（展示 {len(selected_mature)} / {len(mature_items)}）"
            if is_zh
            else f"## Mature Frontier (showing {len(selected_mature)} of {len(mature_items)})"
        )
        lines.append("")
        for item in selected_mature:
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or ("根节点" if is_zh else "root")
            rel_progress = pool.item_directory(eid, item.name).relative_to(directory) / PROGRESS_FILENAME
            metrics_text = "; ".join(headline_by_id.get(eid, ())[:3]) or (
                item.experiment_summary
                or item.analysis_summary
                or ("无实测架构里程碑" if is_zh else "unmeasured milestone")
            )
            adopted_tag = (
                f" [adopted: {', '.join(item.adopted_conditions)}]"
                if item.adopted_conditions
                else ""
            )
            lines.append(
                f"- `#{eid}` {item.name} ({'父节点' if is_zh else 'parents'}: {parents}){adopted_tag} — "
                f"{compact_report_cell(metrics_text, max_chars=180)} [{rel_progress.as_posix()}]"
            )
        lines.append("")

    active_statuses = {
        "pending_confirmation",
        "approved",
        "exploring",
        "queued_for_experiment",
        "experimenting",
    }
    active_items = [item for item in resolved_items if item.status in active_statuses]
    if active_items:
        lines.append("## 在途活跃分支" if is_zh else "## Live In-Flight Branches")
        lines.append("")
        for item in active_items[-MAX_FRONTIER_ACTIVE_ITEMS:]:
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or ("根节点" if is_zh else "root")
            owner = item.workgroup_name or "unassigned"
            lines.append(
                f"- `#{eid}` {item.name} (`{item.status}`, {owner}, {'父节点' if is_zh else 'parents'}: {parents}) — "
                f"{compact_report_cell(item.description, max_chars=140)}"
            )
        lines.append("")

    settled_items = [
        item
        for item in resolved_items
        if item.status in ("retired", "rejected") and item.exploration_id is not None
    ]
    if settled_items:
        recent_settled = settled_items[-MAX_FRONTIER_RECENT_SETTLED:]
        lines.append(
            f"## 最近结项与驳回分支（最近 {len(recent_settled)} / {len(settled_items)}）"
            if is_zh
            else f"## Recent Retired / Rejected Attempts (latest {len(recent_settled)} of {len(settled_items)})"
        )
        lines.append("")
        for item in reversed(recent_settled):
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or ("根节点" if is_zh else "root")
            note = (
                item.experiment_summary
                or item.analysis_summary
                or item.branch_stop_reason
                or item.description
            )
            lines.append(
                f"- `#{eid}` {item.name} (`{item.status}`, {'父节点' if is_zh else 'parents'}: {parents}) — "
                f"{compact_report_cell(note, max_chars=160)}"
            )
        if len(settled_items) > len(recent_settled):
            omitted = len(settled_items) - len(recent_settled)
            lines.append(
                f"- （其余 {omitted} 个较早结项节点已折叠；可调用 `query_explorations` 按关键词/父节点/指标检索，或按需查看 `report.md`。）"
                if is_zh
                else f"- ({omitted} older settled nodes omitted; call `query_explorations` or inspect `report.md` for earlier branches.)"
            )
        lines.append("")

    write_private_text(brief_path, "\n".join(lines).rstrip() + "\n")
    return brief_path


def render_comparisons(
    staging: Path,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
    *,
    is_zh: bool = False,
    is_evolving: bool = False,
    total_explorations: int = 0,
    usage: SessionUsageSummary | None = None,
    baseline_name: str = "",
) -> list[dict[str, object]]:
    """Generate milestone and search PNG charts and template context dicts into `staging`.

    Called by `write_task_report()` for sorted `ComparisonKey` groups. Disambiguates slug
    collisions deterministically (`--2`, `--3`, ...) in sorted key order.
    """
    sections: list[dict[str, object]] = []
    slugs: Counter[str] = Counter()
    for key, observations in sorted(groups.items()):
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit})"
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        suffix = f"--{slugs[slug]}" if slugs[slug] > 1 else ""
        stem = f"{slug}{suffix}"
        baseline = comparison_baseline(observations, baseline_index)
        baseline_source = baseline.source.exploration_id if baseline is not None else None
        baseline_value = baseline.value if baseline is not None else None
        chart_meta = ChartSessionMeta(
            condition=condition,
            metric=metric,
            unit=unit,
            is_zh=is_zh,
            is_evolving=is_evolving,
            total_explorations=total_explorations,
            total_turns=usage.total.turns if usage is not None else 0,
            active_seconds=usage.active_seconds if usage is not None else None,
            baseline_name=baseline_name,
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
        )

        results = {}
        for row in observations:
            measurement = row.measurement
            improvement = (
                None
                if row.exploration_id == BASELINE_ID
                else improvement_percent(measurement, baseline)
            )
            results[row.exploration_id] = {
                "measurement": measurement,
                "improvement": improvement,
                "improvement_label": (
                    format_improvement_percent(improvement)
                    if improvement is not None
                    else None
                ),
            }
        sections.append(
            {
                "condition": condition,
                "metric_label": f"{metric} ({unit})" if unit else metric,
                "title": title,
                "objective": objective,
                "direction": direction,
                "baseline": baseline_value,
                "baseline_source": baseline_source,
                "results": results,
                "milestones_url": (REPORT_ASSETS_DIRECTORY / milestones).as_posix(),
                "search_url": (REPORT_ASSETS_DIRECTORY / search).as_posix(),
            }
        )
    return sections


MAX_REPORT_METRIC_COLUMNS = 6


def build_condition_tables(
    comparisons: list[dict[str, object]],
    explorations: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Group `comparisons` by `condition` and chunk columns so Markdown tables stay readable."""
    by_condition: dict[str, list[dict[str, object]]] = {}
    for group in comparisons:
        cond = str(group["condition"])
        by_condition.setdefault(cond, []).append(group)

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
            eid
            for g in ordered
            for eid in g["results"]  # type: ignore[union-attr]
        }
        rows = [
            item
            for item in explorations
            if item["is_baseline"] or item["id"] in measured_ids
        ]
        chunks = [
            ordered[idx : idx + MAX_REPORT_METRIC_COLUMNS]
            for idx in range(0, len(ordered), MAX_REPORT_METRIC_COLUMNS)
        ]
        tables.append(
            {
                "condition": cond,
                "group_chunks": chunks,
                "rows": rows,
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
            bullets.append(
                f"实验评测耗时：{wall}" if is_zh else f"Experiment compute: {wall}"
            )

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

    def format_usage_row(label: str, row_usage: TokenUsage) -> dict[str, str]:
        cost_cell = (
            format_usd(row_usage.cost_usd, partial=row_usage.unpriced_tokens > 0)
            if row_usage.has_cost
            else "—"
        )
        return {
            "label": label,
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
                ("基线" if is_zh else "Baseline")
                if entry.get("is_baseline")
                else str(entry.get("name") or "")
            )
            for entry in explorations
            if entry.get("id") is not None
        }
        for node_id, node_usage in usage.by_node.items():
            node_name = names_by_id.get(node_id, "")
            label = f"#{node_id} {node_name}".strip()
            node_rows.append(format_usage_row(label, node_usage))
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


def format_report_status(status: str, *, is_zh: bool, paused: bool = False) -> str:
    """Return a localized exploration status label for `report.md`."""
    label = ZH_STATUS_NAMES.get(status, status) if is_zh else status.replace("_", " ")
    if paused:
        return f"{label}（已暂停）" if is_zh else f"{label} (paused)"
    return label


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


def compact_report_cell(text: str, *, max_chars: int = 220) -> str:
    """Collapse whitespace and cap overview cells or brief lines at `max_chars` cleanly."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    for sep in ("；", "。", "，", "; ", ". ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars * 2 // 3:
            cut = cut[: idx + (1 if sep in {"；", "。"} else 0)].rstrip(" ,;，；")
            break
    return f"{cut}…"


def escape_markdown_cell(text: str) -> str:
    """Collapse whitespace and backslash-escape Markdown table/link punctuation in `text`."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))
