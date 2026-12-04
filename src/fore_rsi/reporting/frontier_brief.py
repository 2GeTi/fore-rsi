# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Compact multi-hop lineage and Pareto frontier index for `explorations/frontier_brief.md`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.text import contains_cjk
from fore_rsi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
)

from . import (
    BASELINE_ID,
    ComparisonKey,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    compute_ancestors_map,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)

__all__ = ["FRONTIER_BRIEF_FILENAME", "write_frontier_brief"]

FRONTIER_BRIEF_FILENAME = "frontier_brief.md"
MAX_FRONTIER_ACTIVE_ITEMS = 32
MAX_FRONTIER_RECENT_SETTLED = 12


@dataclass(frozen=True)
class NodeMetricSummary:
    """Comparable valid measurements and baseline-relative gains for one exploration node."""

    oriented: dict[ComparisonKey, float]
    gains: tuple[tuple[float, str], ...] = ()
    headlines: tuple[str, ...] = ()


@dataclass(frozen=True)
class FrontierMetricSummary:
    """Comparable metric count, per-node summaries, and Pareto frontier IDs across a pool."""

    total_comparable_keys: int
    by_node: dict[str, NodeMetricSummary]
    pareto_ids: frozenset[str]


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
) -> Path:
    """Write a compact `<session>/explorations/frontier_brief.md` index without Matplotlib.

    Called by `write_task_report` (and standalone brief refreshes) to publish an agent-oriented
    frontier snapshot inside `pool.directory` (`<session>/explorations/`) while keeping
    `<session>/shared/` scoped strictly to team-authored profile and runbook artifacts.

    Brief publication flow:
        resolve `items` & `ancestors_by_id` --> summarize_frontier_metrics()
            --> render canonical `#0` comparison catalog
            --> render_frontier_lineage_graph() (multi-hop backbone + folded leaf counts)
            --> rank & format all `mature` nodes, active branches, recent settled attempts,
                and advisory `render_synthesis_reference_lines()`
            --> write_private_text(`explorations/frontier_brief.md`)
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    catalog = pool.comparison_catalog()
    ancestors_by_id = compute_ancestors_map(resolved_items)
    metrics = summarize_frontier_metrics(resolved_items)
    mature_items = [
        item
        for item in resolved_items
        if item.status == "mature" and item.exploration_id is not None
    ]

    active_count = sum(counts[st] for st in ACTIVE_EXPLORATION_STATUSES)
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
                base_note = (
                    f"{bval} {entry['unit']}（来自 {bsrc}）".strip()
                    if bval is not None
                    else "待 #0 实测"
                )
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
        pareto_ids=metrics.pareto_ids,
        is_zh=is_zh,
    )
    if lineage_lines:
        lines.extend(lineage_lines)

    if mature_items:
        baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
        non_baseline = [item for item in mature_items if item.exploration_id != BASELINE_ID]

        def mature_sort_key(it: ExplorationItem) -> tuple[int, int, float, float, int, float, int]:
            eid = it.exploration_id or ""
            node_metrics = metrics.by_node.get(eid)
            gains = [g for g, _ in node_metrics.gains] if node_metrics is not None else []
            is_frontier = int(eid in metrics.pareto_ids or bool(it.adopted_conditions))
            no_regression = int(bool(gains) and min(gains) >= -0.5)
            mean_g = sum(gains) / len(gains) if gains else float("-inf")
            min_g = min(gains) if gains else float("-inf")
            cov = len(node_metrics.oriented) if node_metrics is not None else 0
            max_g = max(gains) if gains else float("-inf")
            num_id = int(eid) if eid.isdecimal() else -1
            return (is_frontier, no_regression, mean_g, min_g, cov, max_g, num_id)

        selected_mature = [
            *baseline_nodes,
            *sorted(non_baseline, key=mature_sort_key, reverse=True),
        ]
        lines.append(
            f"## 成熟节点（全量 {len(selected_mature)} 个）"
            if is_zh
            else f"## Mature Nodes ({len(selected_mature)} total)"
        )
        lines.append("")
        for item in selected_mature:
            eid = item.exploration_id or ""
            badges: list[str] = []
            if eid in metrics.pareto_ids:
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
                metrics=metrics,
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

    active_items = [item for item in resolved_items if item.status in ACTIVE_EXPLORATION_STATUSES]
    if active_items:
        lines.append("## 在途活跃分支" if is_zh else "## Live In-Flight Branches")
        lines.append("")
        for item in active_items[-MAX_FRONTIER_ACTIVE_ITEMS:]:
            eid = item.exploration_id or ""
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or (
                "根节点" if is_zh else "root"
            )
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
            parents = ", ".join(f"#{p}" for p in item.parent_exploration_ids) or (
                "根节点" if is_zh else "root"
            )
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


def summarize_frontier_metrics(items: list[ExplorationItem]) -> FrontierMetricSummary:
    """Summarize per-node comparable gains and non-dominated Pareto IDs across `items`.

    Called by `write_frontier_brief` once per snapshot. Deduplicates valid observations per
    `(exploration_id, ComparisonKey)` and guards extra-key Pareto dominance against baseline `#0`
    regressions so partial-coverage specialists are never dominated by regressed wider sweeps.
    """
    baseline_index, groups = group_measurements(items)
    comparable = comparable_groups(items, groups)
    baselines_by_key = {
        key: comparison_baseline(obs, baseline_index) for key, obs in comparable.items()
    }
    base_oriented: dict[ComparisonKey, float] = {
        key: (base.value if key[3] == "higher" else -base.value)
        for key, base in baselines_by_key.items()
        if base is not None
    }

    oriented_by_id: dict[str, dict[ComparisonKey, float]] = {}
    gains_by_id: dict[str, dict[ComparisonKey, tuple[float, str]]] = {}
    headlines_by_id: dict[str, dict[ComparisonKey, str]] = {}
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines_by_key.get(key)
        for obs in obs_list:
            if obs.measurement.status != "valid" or obs.measurement.value is None:
                continue
            val = obs.measurement.value
            oriented_by_id.setdefault(obs.exploration_id, {})[key] = (
                val if direction == "higher" else -val
            )
            gain = (
                None
                if obs.exploration_id == BASELINE_ID
                else improvement_percent(obs.measurement, base)
            )
            gain_str = f" ({format_improvement_percent(gain)})" if gain is not None else ""
            clause = f"{condition}/{metric}={val} {unit}{gain_str}".strip()
            headlines_by_id.setdefault(obs.exploration_id, {})[key] = clause
            if gain is not None:
                gains_by_id.setdefault(obs.exploration_id, {})[key] = (gain, clause)

    node_ids = oriented_by_id.keys() | gains_by_id.keys() | headlines_by_id.keys()
    by_node = {
        eid: NodeMetricSummary(
            oriented=oriented_by_id.get(eid, {}),
            gains=tuple(gains_by_id.get(eid, {}).values()),
            headlines=tuple(headlines_by_id.get(eid, {}).values()),
        )
        for eid in node_ids
    }

    mature_non_base_ids = [
        item.exploration_id
        for item in items
        if item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
    ]
    pareto_ids: set[str] = set()
    for uid in mature_non_base_ids:
        u_summary = by_node.get(uid)
        if u_summary is None or not u_summary.oriented:
            continue
        u_vec = u_summary.oriented
        dominated = False
        for vid in mature_non_base_ids:
            if vid == uid:
                continue
            v_summary = by_node.get(vid)
            if v_summary is None or not (v_summary.oriented.keys() >= u_vec.keys()):
                continue
            v_vec = v_summary.oriented
            extra_keys = v_vec.keys() - u_vec.keys()
            if (
                all(v_vec[k] >= u_vec[k] for k in u_vec)
                and all(k not in base_oriented or v_vec[k] >= base_oriented[k] for k in extra_keys)
                and (any(v_vec[k] > u_vec[k] for k in u_vec) or bool(extra_keys))
            ):
                dominated = True
                break
        if not dominated:
            pareto_ids.add(uid)

    return FrontierMetricSummary(
        total_comparable_keys=len(comparable),
        by_node=by_node,
        pareto_ids=frozenset(pareto_ids),
    )


def render_frontier_lineage_graph(
    resolved_items: Sequence[ExplorationItem],
    *,
    ancestors_by_id: dict[str, frozenset[str]],
    pareto_ids: frozenset[str],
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
            --> emit deterministic iterative DFS tree inside a fenced ```text block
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
        and (item.status == "mature" or item.status in ACTIVE_EXPLORATION_STATUSES)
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
            if nid in pareto_ids:
                tags.append("Pareto")
            if node.adopted_conditions:
                tags.append(
                    f"已采纳: {', '.join(node.adopted_conditions)}"
                    if is_zh
                    else f"adopted: {', '.join(node.adopted_conditions)}"
                )
        elif node.status in ACTIVE_EXPLORATION_STATUSES:
            tags.append(node.status)
            if node.workgroup_name:
                tags.append(node.workgroup_name)
        elif node.status == "retired" and nid != BASELINE_ID:
            # Every non-#0 `retired` node inside `backbone_ids` is a transitive ancestor of at
            # least one `mature` or `active` node (either as primary parent or secondary synthesis
            # parent), so label it consistently as a continuation bridge.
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

    # Stage: emit the primary-parent forest iteratively so arbitrarily deep continuation chains
    # never hit Python's call-stack recursion limit.
    tree_lines: list[str] = []
    visited: set[str] = set()
    for candidate_root in [*roots, *backbone_items]:
        if candidate_root.exploration_id is None or candidate_root.exploration_id in visited:
            continue
        stack: list[tuple[ExplorationItem, str, str, str]] = [(candidate_root, "", "", "")]
        while stack:
            node, prefix, connector, child_prefix = stack.pop()
            nid = node.exploration_id
            if nid is None or nid in visited:
                continue
            visited.add(nid)
            tree_lines.append(f"{prefix}{connector}{format_node_line(node)}")
            children = [
                ch for ch in children_by_parent.get(nid, ()) if ch.exploration_id not in visited
            ]
            for idx in range(len(children) - 1, -1, -1):
                is_last = idx == len(children) - 1
                next_connector = "└── " if is_last else "├── "
                next_child_prefix = f"{child_prefix}{'    ' if is_last else '│   '}"
                stack.append((children[idx], child_prefix, next_connector, next_child_prefix))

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
    metrics: FrontierMetricSummary,
    is_zh: bool,
) -> str:
    """Format a compact multi-condition metric signature preserving both peak and worst deltas."""
    node_metrics = metrics.by_node.get(exploration_id)
    gain_pairs = node_metrics.gains if node_metrics is not None else ()
    if len(gain_pairs) >= 2:
        gains = [g for g, _ in gain_pairs]
        mean_lbl = format_improvement_percent(sum(gains) / len(gains))
        min_lbl = format_improvement_percent(min(gains))
        cov_lbl = (
            f"{len(gain_pairs)}/{metrics.total_comparable_keys}"
            if metrics.total_comparable_keys > 0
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
    clauses = node_metrics.headlines if node_metrics is not None else ()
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
