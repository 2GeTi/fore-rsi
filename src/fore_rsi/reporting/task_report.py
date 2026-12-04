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
    compute_ancestors_map,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from .progress_charts import ChartSessionMeta, render_progress_charts

__all__ = ["FRONTIER_BRIEF_FILENAME", "write_frontier_brief", "write_task_report"]

REPORT_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
REPORT_ASSETS_DIRECTORY = Path("report_assets")
FRONTIER_BRIEF_FILENAME = "frontier_brief.md"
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
    """Write a compact `<session>/explorations/frontier_brief.md` index without Matplotlib.

    Stored inside `pool.directory` (`<session>/explorations/`) rather than `<session>/shared/` so
    `Work progress -> Message space` and `--reference` shared-doc reuse remain strictly scoped to
    team-authored profile/runbook artifacts. Renders a compact multi-hop `Lineage Graph` (including
    `mature` nodes, `active` branches, `retired` continuation bridges, multi-parent merge links, and
    folded terminal `retired`/`rejected` counts), followed by every `mature` node as a clean
    single-line Pareto-ranked metric entry, active in-flight branches, recent settled attempts, and
    advisory synthesis context.
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    catalog = pool.comparison_catalog()
    ancestors_by_id = compute_ancestors_map(resolved_items)
    baseline_index, groups = group_measurements(resolved_items)
    comparable = comparable_groups(resolved_items, groups)
    baselines_by_key = {
        key: comparison_baseline(obs, baseline_index) for key, obs in comparable.items()
    }
    total_comparable_keys = len(comparable)

    active_statuses = {
        "pending_confirmation",
        "approved",
        "exploring",
        "queued_for_experiment",
        "experimenting",
    }

    base_oriented: dict[ComparisonKey, float] = {
        key: (base.value if key[3] == "higher" else -base.value)
        for key, base in baselines_by_key.items()
        if base is not None
    }
    oriented_by_id: dict[str, dict[ComparisonKey, float]] = {}
    gains_by_key_by_id: dict[str, dict[ComparisonKey, tuple[float, str]]] = {}
    headline_by_key_by_id: dict[str, dict[ComparisonKey, str]] = {}
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines_by_key.get(key)
        valid_obs = [
            obs
            for obs in obs_list
            if obs.measurement.status == "valid" and obs.measurement.value is not None
        ]
        for obs in valid_obs:
            assert obs.measurement.value is not None
            val = obs.measurement.value
            oriented_val = val if direction == "higher" else -val
            oriented_by_id.setdefault(obs.exploration_id, {})[key] = oriented_val
            gain = (
                None
                if obs.exploration_id == BASELINE_ID
                else improvement_percent(obs.measurement, base)
            )
            gain_str = f" ({format_improvement_percent(gain)})" if gain is not None else ""
            clause = f"{condition}/{metric}={val} {unit}{gain_str}".strip()
            headline_by_key_by_id.setdefault(obs.exploration_id, {})[key] = clause
            if gain is not None:
                gains_by_key_by_id.setdefault(obs.exploration_id, {})[key] = (gain, clause)
    gains_by_id: dict[str, list[tuple[float, str]]] = {
        eid: list(by_key.values()) for eid, by_key in gains_by_key_by_id.items()
    }
    headline_by_id: dict[str, list[str]] = {
        eid: list(by_key.values()) for eid, by_key in headline_by_key_by_id.items()
    }

    mature_items = [
        item for item in resolved_items if item.status == "mature" and item.exploration_id is not None
    ]
    mature_non_base_ids = [
        item.exploration_id
        for item in mature_items
        if item.exploration_id is not None and item.exploration_id != BASELINE_ID
    ]
    pareto_non_dominated_ids: set[str] = set()
    for uid in mature_non_base_ids:
        u_vec = oriented_by_id.get(uid)
        if not u_vec:
            continue
        dominated = False
        for vid in mature_non_base_ids:
            if vid == uid:
                continue
            v_vec = oriented_by_id.get(vid)
            if not v_vec or not (v_vec.keys() >= u_vec.keys()):
                continue
            extra_keys = v_vec.keys() - u_vec.keys()
            if (
                all(v_vec[k] >= u_vec[k] for k in u_vec)
                and all(k not in base_oriented or v_vec[k] >= base_oriented[k] for k in extra_keys)
                and (any(v_vec[k] > u_vec[k] for k in u_vec) or bool(extra_keys))
            ):
                dominated = True
                break
        if not dominated:
            pareto_non_dominated_ids.add(uid)

    active_count = sum(counts[st] for st in active_statuses)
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

    lineage_lines = render_frontier_lineage_graph(
        resolved_items,
        ancestors_by_id=ancestors_by_id,
        pareto_non_dominated_ids=pareto_non_dominated_ids,
        active_statuses=active_statuses,
        is_zh=is_zh,
    )
    if lineage_lines:
        lines.extend(lineage_lines)

    if mature_items:
        baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
        non_baseline = [item for item in mature_items if item.exploration_id != BASELINE_ID]

        def mature_sort_key(it: ExplorationItem) -> tuple[int, int, float, float, int, float, int]:
            eid = it.exploration_id or ""
            gain_pairs = gains_by_id.get(eid, ())
            gains = [g for g, _ in gain_pairs]
            is_frontier = int(eid in pareto_non_dominated_ids or bool(it.adopted_conditions))
            no_regression = int(bool(gains) and min(gains) >= -0.5)
            mean_g = sum(gains) / len(gains) if gains else float("-inf")
            min_g = min(gains) if gains else float("-inf")
            cov = len(oriented_by_id.get(eid, ()))
            max_g = max(gains) if gains else float("-inf")
            num_id = int(eid) if eid.isdecimal() else -1
            return (is_frontier, no_regression, mean_g, min_g, cov, max_g, num_id)

        selected_mature = [*baseline_nodes, *sorted(non_baseline, key=mature_sort_key, reverse=True)]
        lines.append(
            f"## 成熟节点（全量 {len(selected_mature)} 个）"
            if is_zh
            else f"## Mature Nodes ({len(selected_mature)} total)"
        )
        lines.append("")
        for item in selected_mature:
            eid = item.exploration_id or ""
            badges: list[str] = []
            if eid in pareto_non_dominated_ids:
                badges.append("Pareto")
            if item.adopted_conditions:
                badges.append(
                    f"已采纳: {', '.join(item.adopted_conditions)}"
                    if is_zh
                    else f"adopted: {', '.join(item.adopted_conditions)}"
                )
            badge_str = f" [{' | '.join(badges)}]" if badges else ""

            metrics_text = format_mature_brief_metrics(
                eid,
                item=item,
                gains_by_id=gains_by_id,
                headline_by_id=headline_by_id,
                total_comparable_keys=total_comparable_keys,
                is_zh=is_zh,
            )
            rel_progress = (
                pool.item_directory(eid, item.name).relative_to(directory) / PROGRESS_FILENAME
            )
            lines.append(
                f"- `#{eid}` {item.name}{badge_str} — "
                f"{compact_report_cell(metrics_text, max_chars=150)} [{rel_progress.as_posix()}]"
            )
        lines.append("")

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

    synthesis_lines = render_synthesis_reference_lines(
        resolved_items,
        mature_items=mature_items,
        ancestors_by_id=ancestors_by_id,
        is_zh=is_zh,
    )
    if synthesis_lines:
        lines.extend(synthesis_lines)

    write_private_text(brief_path, "\n".join(lines).rstrip() + "\n")
    return brief_path


def render_frontier_lineage_graph(
    resolved_items: Sequence[ExplorationItem],
    *,
    ancestors_by_id: dict[str, frozenset[str]],
    pareto_non_dominated_ids: set[str],
    active_statuses: set[str],
    is_zh: bool,
) -> list[str]:
    """Render a compact multi-hop ASCII lineage DAG for `explorations/frontier_brief.md`.

    Called by `write_frontier_brief` ahead of `Mature Nodes` so Explorers and Checkers can inspect
    full multi-hop ancestry, `retired` continuation bridges (`#0 -> #3 [retired bridge] -> #5`),
    multi-parent synthesis edges (`merge: #4 + #2` and `merged into #12`), and live active branches
    in one scannable block without repeating 1-hop `(parents; children)` text on every mature row.

    Graph construction flow:
        seed `{#0 (if present)} | mature | active` --> expand transitive `ancestors_by_id`
            --> fold terminal non-backbone `retired` / `rejected` leaves as `(+N retired)` counts
            --> attach each backbone node under its primary cycle-free backbone parent
            --> annotate multi-parent merges on both child (`merge: ...`) and secondary parents
            --> emit deterministic DFS tree inside a fenced ```text block
    """
    items_in_order = [item for item in resolved_items if item.exploration_id is not None]
    if not items_in_order:
        return []
    items_by_id = {
        item.exploration_id: item for item in items_in_order if item.exploration_id is not None
    }

    seed_ids: set[str] = {
        item.exploration_id
        for item in items_in_order
        if item.exploration_id is not None
        and (item.status == "mature" or item.status in active_statuses)
    }
    if BASELINE_ID in items_by_id:
        seed_ids.add(BASELINE_ID)
    if not seed_ids:
        return []

    backbone_ids = set(seed_ids)
    for sid in seed_ids:
        backbone_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)

    # Stage: fold non-backbone terminal `retired`/`rejected` attempts onto their parent counts so
    # dead-end probes never bloat the tree while `retired` continuation bridges stay expanded once.
    folded_retired_by_parent: Counter[str] = Counter()
    folded_rejected_by_parent: Counter[str] = Counter()
    for item in items_in_order:
        eid = item.exploration_id
        if eid is None or eid in backbone_ids:
            continue
        for pid in dict.fromkeys(item.parent_exploration_ids):
            if item.status == "retired":
                folded_retired_by_parent[pid] += 1
            elif item.status == "rejected":
                folded_rejected_by_parent[pid] += 1

    backbone_items = [
        item
        for item in items_in_order
        if item.exploration_id is not None and item.exploration_id in backbone_ids
    ]
    leads_to_mature: set[str] = {
        item.exploration_id
        for item in backbone_items
        if item.exploration_id is not None and item.status == "mature"
    }
    for mid in list(leads_to_mature):
        leads_to_mature.update(aid for aid in ancestors_by_id.get(mid, ()) if aid in backbone_ids)

    # Stage: build a cycle-safe primary-parent spanning forest and secondary-parent merge cross-refs.
    roots: list[ExplorationItem] = []
    children_by_parent: dict[str, list[ExplorationItem]] = {}
    primary_parent_by_id: dict[str, str | None] = {}
    merged_into_mature: dict[str, list[str]] = {}
    merging_into_active: dict[str, list[str]] = {}

    for item in backbone_items:
        eid = item.exploration_id
        assert eid is not None
        parents = list(dict.fromkeys(item.parent_exploration_ids))
        primary_parent = next(
            (
                pid
                for pid in parents
                if pid in backbone_ids
                and pid != eid
                and eid not in ancestors_by_id.get(pid, frozenset())
            ),
            None,
        )
        primary_parent_by_id[eid] = primary_parent
        if primary_parent is None:
            roots.append(item)
        else:
            children_by_parent.setdefault(primary_parent, []).append(item)

        if len(parents) >= 2:
            for pid in parents:
                if pid == primary_parent or pid not in backbone_ids:
                    continue
                if eid in leads_to_mature:
                    merged_into_mature.setdefault(pid, []).append(f"#{eid}")
                else:
                    merging_into_active.setdefault(pid, []).append(f"#{eid}")

    def format_node_line(node: ExplorationItem) -> str:
        nid = node.exploration_id or ""
        parents = list(dict.fromkeys(node.parent_exploration_ids))
        primary_parent = primary_parent_by_id.get(nid)
        if len(parents) >= 2:
            merge_expr = " + ".join(f"#{p}" for p in parents)
            origin = f"（合流: {merge_expr}）" if is_zh else f" (merge: {merge_expr})"
        elif primary_parent is None and parents:
            from_expr = ", ".join(f"#{p}" for p in parents)
            origin = f"（源自 {from_expr}）" if is_zh else f" (from {from_expr})"
        else:
            origin = ""

        tags: list[str] = []
        if node.status == "mature":
            tags.append("mature")
            if nid in pareto_non_dominated_ids:
                tags.append("Pareto")
            if node.adopted_conditions:
                tags.append(
                    f"已采纳: {', '.join(node.adopted_conditions)}"
                    if is_zh
                    else f"adopted: {', '.join(node.adopted_conditions)}"
                )
        elif node.status in active_statuses:
            tags.append(node.status)
            if node.workgroup_name:
                tags.append(node.workgroup_name)
        elif (
            node.status == "retired"
            and nid != BASELINE_ID
            and bool(children_by_parent.get(nid))
        ):
            tags.append("retired 桥接" if is_zh else "retired bridge")
        else:
            tags.append(node.status)

        if merged_into_mature.get(nid):
            targets = ", ".join(merged_into_mature[nid][:4])
            tags.append(f"已合入 {targets}" if is_zh else f"merged into {targets}")
        if merging_into_active.get(nid):
            targets = ", ".join(merging_into_active[nid][:4])
            tags.append(f"合流中 {targets}" if is_zh else f"merging in {targets}")

        ret_cnt = folded_retired_by_parent.get(nid, 0)
        rej_cnt = folded_rejected_by_parent.get(nid, 0)
        folded_parts: list[str] = []
        if ret_cnt:
            folded_parts.append(f"+{ret_cnt} 未采纳" if is_zh else f"+{ret_cnt} retired")
        if rej_cnt:
            folded_parts.append(f"+{rej_cnt} 已驳回" if is_zh else f"+{rej_cnt} rejected")
        folded_suffix = f" ({', '.join(folded_parts)})" if folded_parts else ""

        clean_name = compact_report_cell(node.name, max_chars=48)
        return f"#{nid} {clean_name}{origin} [{', '.join(tags)}]{folded_suffix}"

    tree_lines: list[str] = []
    visited: set[str] = set()

    def emit_node(node: ExplorationItem, prefix: str, connector: str, child_prefix: str) -> None:
        nid = node.exploration_id
        if nid is None or nid in visited:
            return
        visited.add(nid)
        tree_lines.append(f"{prefix}{connector}{format_node_line(node)}")
        children = [
            ch for ch in children_by_parent.get(nid, ()) if ch.exploration_id not in visited
        ]
        for idx, child in enumerate(children):
            is_last = idx == len(children) - 1
            next_connector = "└── " if is_last else "├── "
            next_child_prefix = f"{child_prefix}{'    ' if is_last else '│   '}"
            emit_node(child, child_prefix, next_connector, next_child_prefix)

    for root in roots:
        emit_node(root, "", "", "")
    for item in backbone_items:
        if item.exploration_id is not None and item.exploration_id not in visited:
            emit_node(item, "", "", "")

    return [
        "## 谱系拓扑图" if is_zh else "## Lineage Graph",
        "",
        "```text",
        *tree_lines,
        "```",
        "",
    ]


def format_mature_brief_metrics(
    exploration_id: str,
    *,
    item: ExplorationItem,
    gains_by_id: dict[str, list[tuple[float, str]]],
    headline_by_id: dict[str, list[str]],
    total_comparable_keys: int,
    is_zh: bool,
) -> str:
    """Format a compact multi-condition metric signature preserving both peak and worst deltas."""
    gain_pairs = gains_by_id.get(exploration_id, [])
    if len(gain_pairs) >= 2:
        gains = [g for g, _ in gain_pairs]
        mean_lbl = format_improvement_percent(sum(gains) / len(gains))
        min_lbl = format_improvement_percent(min(gains))
        cov_lbl = (
            f"{len(gain_pairs)}/{total_comparable_keys}"
            if total_comparable_keys > 0
            else str(len(gain_pairs))
        )
        prefix = (
            f"{cov_lbl}项 均值{mean_lbl} 下限{min_lbl}: "
            if is_zh
            else f"{cov_lbl} metrics, avg {mean_lbl}, min {min_lbl}: "
        )
        if len(gain_pairs) <= 3:
            selected = [clause for _, clause in gain_pairs]
        else:
            ordered = sorted(gain_pairs, key=lambda pair: pair[0], reverse=True)
            selected = [
                ordered[0][1],
                ordered[len(ordered) // 2][1],
                ordered[-1][1],
            ]
        return prefix + "; ".join(selected)
    clauses = headline_by_id.get(exploration_id, [])
    if clauses:
        return "; ".join(clauses[:3])
    return (
        item.experiment_summary
        or item.analysis_summary
        or ("无实测架构里程碑" if is_zh else "unmeasured milestone")
    )


def render_synthesis_reference_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    mature_items: Sequence[ExplorationItem],
    ancestors_by_id: dict[str, frozenset[str]],
    is_zh: bool,
) -> list[str]:
    """Render advisory unmerged `mature` leaves and prior multi-parent synthesis outcomes.

    Keeps synthesis guidance purely informational—highlighting independent `mature` leaves that
    have not yet been subsumed into a descendant `mature` node alongside settled/in-flight
    multi-parent attempts (including `retired` syntheses with zero net gain) so agents neither
    overlook clean combinations nor repeat an already-tested parent set.
    """
    mature_ancestors: set[str] = set()
    for item in mature_items:
        if item.exploration_id is None:
            continue
        for aid in ancestors_by_id.get(item.exploration_id, ()):
            if aid != BASELINE_ID:
                mature_ancestors.add(aid)

    unmerged_leaves = [
        item
        for item in mature_items
        if item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and item.exploration_id not in mature_ancestors
    ]
    synthesis_attempts = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.status != "rejected"
        and len(item.parent_exploration_ids) >= 2
    ]
    if len(unmerged_leaves) < 2 and not synthesis_attempts:
        return []

    out: list[str] = ["## 合流参考" if is_zh else "## Synthesis Reference", ""]
    if len(unmerged_leaves) >= 2:
        leaf_tags = ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in unmerged_leaves)
        if is_zh:
            out.append(
                f"- 尚未合流的独立成熟分支：{leaf_tags} —— 若机制互补且便于集成可考虑合流；若路线互斥或不便合并无需强求。"
            )
        else:
            out.append(
                f"- Independent unmerged mature branches: {leaf_tags} — consider synthesizing when "
                "complementary and clean to integrate; skip when mutually exclusive or awkward to merge."
            )
    if synthesis_attempts:
        out.append(
            "- 已记录的多父合流尝试（含无净提升结案的组合，避免重复重测同一父集）："
            if is_zh
            else "- Recorded multi-parent synthesis attempts (including retired no-gain sets; avoid re-testing identical parent sets):"
        )
        for item in synthesis_attempts[-MAX_FRONTIER_RECENT_SETTLED:]:
            eid = item.exploration_id or ""
            parents = " + ".join(f"#{p}" for p in item.parent_exploration_ids)
            note = (
                item.experiment_summary
                or item.analysis_summary
                or item.branch_stop_reason
                or item.description
            )
            out.append(
                f"  - `#{eid}` ({parents}, `{item.status}`) — {compact_report_cell(note, max_chars=140)}"
            )
    out.append("")
    return out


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
