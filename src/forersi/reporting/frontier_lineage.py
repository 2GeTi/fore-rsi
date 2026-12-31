# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pareto metric summarization, parsimonious equivalence ranking, and depth-folded ASCII lineage DAG."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.workflow_runtimes.evaluation.metrics import format_landmark_number
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    collect_workspace_code_footprint,
)
from forersi.workflow_runtimes.workspaces.provisioning import is_populated_checkout_directory

from . import (
    BASELINE_ID,
    ComparisonKey,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)

__all__ = [
    "MAX_FRONTIER_ACTIVE_ITEMS",
    "MAX_FRONTIER_GRAPH_LINES",
    "MAX_FRONTIER_GRAPH_NODES",
    "MIN_FOLDED_CHAIN_INTERIOR",
    "PARSIMONY_METRIC_REL_TOL",
    "FrontierMetricSummary",
    "NodeMetricSummary",
    "are_nodes_within_metric_equivalence",
    "format_folded_leaf_counts",
    "format_mature_brief_metrics",
    "is_foundation_milestone",
    "is_stepping_stone_mature",
    "node_equivalence_tier",
    "rank_mature_frontier_nodes",
    "render_frontier_lineage_graph",
    "summarize_frontier_metrics",
    "summarize_item_code_footprint",
]

PARSIMONY_METRIC_REL_TOL = 1e-4
MAX_FRONTIER_GRAPH_NODES = 40
MAX_FRONTIER_GRAPH_LINES = 40
MIN_FOLDED_CHAIN_INTERIOR = 5
MAX_FRONTIER_ACTIVE_ITEMS = 12


@dataclass(frozen=True, slots=True)
class NodeMetricSummary:
    """Comparable valid measurements and baseline-relative gains for one exploration node."""

    oriented: dict[ComparisonKey, float]
    gains: tuple[tuple[float, str], ...] = ()
    headlines: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FrontierMetricSummary:
    """Comparable metric count, per-node summaries, and Pareto frontier IDs across a pool."""

    total_comparable_keys: int
    by_node: dict[str, NodeMetricSummary]
    pareto_ids: frozenset[str]


def rank_mature_frontier_nodes(
    items: Sequence[ExplorationItem],
    *,
    metrics: FrontierMetricSummary | None = None,
    include_baseline: bool = False,
    rel_tol: float = PARSIMONY_METRIC_REL_TOL,
    footprint_cache: dict[str, tuple[int, str, int] | None] | None = None,
) -> list[ExplorationItem]:
    """Rank `mature` nodes: primary metric gain first, code parsimony on `<= rel_tol` ties."""
    item_list = list(items)
    resolved_metrics = metrics if metrics is not None else summarize_frontier_metrics(item_list)
    mature_non_base = [
        it
        for it in item_list
        if it.status == "mature" and it.exploration_id not in (None, BASELINE_ID)
    ]
    baseline_mature = [
        it for it in item_list if it.status == "mature" and it.exploration_id == BASELINE_ID
    ]
    if not mature_non_base:
        return list(baseline_mature) if include_baseline else []

    spawned: Counter[str] = Counter()
    for cand in item_list:
        if cand.status != "rejected":
            for pid in dict.fromkeys(cand.parent_exploration_ids):
                spawned[pid] += 1

    local_fp = footprint_cache if footprint_cache is not None else {}
    for it in mature_non_base:
        eid = it.exploration_id or ""
        if eid not in local_fp:
            local_fp[eid] = summarize_item_code_footprint(it)

    def _non_scalar_maturity_rank(it: ExplorationItem) -> tuple[int, int, int]:
        """Rank non-scalar `mature` milestones by clean verified check coverage then newer settled ID."""
        latest_checks: dict[tuple[str, str], bool] = {}
        for rec in it.experiment_results:
            if rec.early_stopped:
                continue
            lbl = rec.label.strip().lower()
            for check_name, passed in rec.checks.items():
                latest_checks[(lbl, check_name.strip().lower())] = bool(passed)
        has_failure = any(not ok for ok in latest_checks.values())
        passing_count = sum(1 for ok in latest_checks.values() if ok)
        eid = it.exploration_id or ""
        eid_num = int(eid) if eid.isdecimal() else -1
        return (0 if has_failure else 1, passing_count, eid_num)

    def _raw_priority(
        it: ExplorationItem,
    ) -> tuple[int, int, int, int, float, float, float, float, int, int, int]:
        tier, gains, oriented = node_equivalence_tier(it, resolved_metrics)
        fb = 0.0 if tier[1] else float("-inf")
        ov = list(oriented.values())
        non_scalar_tail = (0, 0, 0) if (oriented or gains) else _non_scalar_maturity_rank(it)
        return (
            *tier,
            sum(gains) / len(gains) if gains else fb,
            min(gains) if gains else fb,
            max(gains) if gains else fb,
            sum(ov) / len(ov) if ov else fb,
            *non_scalar_tail,
        )

    ordered = sorted(mature_non_base, key=_raw_priority, reverse=True)
    clusters: dict[str, int] = {}
    cid = 0
    anchor = ordered[0]
    for it in ordered:
        eid = it.exploration_id or ""
        if it is not anchor and not are_nodes_within_metric_equivalence(
            anchor, it, metrics=resolved_metrics, rel_tol=rel_tol
        ):
            cid += 1
            anchor = it
        clusters[eid] = cid

    def _parsimony_key(it: ExplorationItem) -> tuple[int, int, int, int, int]:
        eid = it.exploration_id or ""
        fp = local_fp.get(eid)
        return (
            clusters[eid],
            fp[0] if fp is not None else sys.maxsize,
            fp[2] if fp is not None else sys.maxsize,
            spawned.get(eid, 0),
            int(eid) if eid.isdecimal() else sys.maxsize,
        )

    ranked = sorted(ordered, key=_parsimony_key)
    return [*ranked, *baseline_mature] if include_baseline else ranked


def summarize_frontier_metrics(items: list[ExplorationItem]) -> FrontierMetricSummary:
    """Summarize per-node comparable gains and non-dominated Pareto IDs across `items`."""
    baseline_index, groups = group_measurements(items)
    comparable = comparable_groups(items, groups)
    baselines = {key: comparison_baseline(obs, baseline_index) for key, obs in comparable.items()}
    base_oriented = {
        k: (b.value if k[3] == "higher" else -b.value) for k, b in baselines.items() if b
    }

    oriented_by_id: dict[str, dict[ComparisonKey, float]] = {}
    gains_by_id: dict[str, dict[ComparisonKey, tuple[float, str]]] = {}
    headlines_by_id: dict[str, dict[ComparisonKey, str]] = {}
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines.get(key)
        valid_obs = [
            o
            for o in obs_list
            if o.measurement.status == "valid" and o.measurement.value is not None
        ]
        if not valid_obs:
            continue
        best_candidates = [
            o
            for o in valid_obs
            if (it := items_by_id.get(o.exploration_id)) is not None
            and (
                it.status in ("mature", "reference")
                or (o.exploration_id == BASELINE_ID and it.status not in ("retired", "rejected"))
            )
        ]
        best_obs = (
            max(
                best_candidates,
                key=lambda o: (
                    float(o.measurement.value or 0.0)
                    if direction == "higher"
                    else -float(o.measurement.value or 0.0),
                    1 if (it := items_by_id.get(o.exploration_id)) and it.status == "mature" else 0,
                ),
            )
            if best_candidates
            else None
        )
        best_id = best_obs.exploration_id if best_obs is not None else None
        best_val = best_obs.measurement.value if best_obs is not None else None
        for obs in valid_obs:
            val = obs.measurement.value
            assert val is not None
            oriented_by_id.setdefault(obs.exploration_id, {})[key] = (
                val if direction == "higher" else -val
            )
            gain = (
                None
                if obs.exploration_id == BASELINE_ID
                else improvement_percent(obs.measurement, base)
            )
            vs_best = (
                relative_improvement_percent(obs.measurement, best_val)
                if obs.exploration_id != BASELINE_ID and best_val is not None
                else None
            )
            ann: list[str] = []
            if obs.exploration_id != BASELINE_ID and (item := items_by_id.get(obs.exploration_id)):
                sp = resolve_parent_metric_anchors(
                    item, key, items_by_id, same_run_controls=obs.measurement.parents
                ).strongest_parent
                if (
                    sp is not None
                    and (pg := relative_improvement_percent(obs.measurement, sp.value)) is not None
                ):
                    tag = (
                        f"vs strongest #{sp.resolved_id}"
                        if len(dict.fromkeys(item.parent_exploration_ids)) > 1
                        else f"vs #{sp.resolved_id}"
                    )
                    ann.append(f"{tag} {format_improvement_percent(pg)}")
            if gain is not None:
                ann.append(
                    f"vs #0 {format_improvement_percent(gain)}"
                    if ann
                    else format_improvement_percent(gain)
                )
            if obs.exploration_id != BASELINE_ID and best_id is not None:
                if obs.exploration_id == best_id or (vs_best is not None and abs(vs_best) < 0.005):
                    ann.append("★best")
                elif vs_best is not None:
                    ann.append(f"vs best #{best_id} {format_improvement_percent(vs_best)}")
            clause = f"{condition}/{metric}={format_landmark_number(val)} {unit}" + (
                f" ({', '.join(ann)})" if ann else ""
            )
            clause = clause.strip()
            headlines_by_id.setdefault(obs.exploration_id, {})[key] = clause
            if gain is not None:
                gains_by_id.setdefault(obs.exploration_id, {})[key] = (gain, clause)

    by_node = {
        eid: NodeMetricSummary(
            oriented=oriented_by_id.get(eid, {}),
            gains=tuple(gains_by_id.get(eid, {}).values()),
            headlines=tuple(headlines_by_id.get(eid, {}).values()),
        )
        for eid in (oriented_by_id.keys() | gains_by_id.keys() | headlines_by_id.keys())
    }

    adopting = [
        it.exploration_id
        for it in items
        if it.status == "mature"
        and it.exploration_id not in (None, BASELINE_ID)
        and any(m.status == "valid" and m.value is not None for m in it.measurements)
    ]
    pareto: set[str] = set()
    for uid in adopting:
        u_vec = by_node[uid].oriented if uid in by_node else {}
        if not u_vec:
            continue
        if (
            base_oriented
            and all(k in base_oriented and base_oriented[k] >= u_vec[k] for k in u_vec)
            and any(k in base_oriented and base_oriented[k] > u_vec[k] for k in u_vec)
        ):
            continue
        dominated = any(
            vid != uid
            and vid in by_node
            and by_node[vid].oriented.keys() >= u_vec.keys()
            and all(by_node[vid].oriented[k] >= u_vec[k] for k in u_vec)
            and all(
                k not in base_oriented or by_node[vid].oriented[k] >= base_oriented[k]
                for k in (by_node[vid].oriented.keys() - u_vec.keys())
            )
            and (
                any(by_node[vid].oriented[k] > u_vec[k] for k in u_vec)
                or bool(by_node[vid].oriented.keys() - u_vec.keys())
            )
            for vid in adopting
        )
        if not dominated:
            pareto.add(uid)

    return FrontierMetricSummary(len(comparable), by_node, frozenset(pareto))


def summarize_item_code_footprint(item: ExplorationItem) -> tuple[int, str, int] | None:
    """Return `(total_lines, largest_file_relpath, largest_file_lines)` when a live checkout exists."""
    if not is_populated_checkout_directory(item.code_workspace_path):
        return None
    assert item.code_workspace_path is not None
    static_fp = (
        (item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint)
        if item.status in ("mature", "reference", "retired")
        else None
    )
    fp = collect_workspace_code_footprint(
        Path(item.code_workspace_path), workspace_fingerprint=static_fp
    )
    raw_files, raw_total = fp.get("source_files"), fp.get("total_lines")
    if not isinstance(raw_files, int) or raw_files <= 0 or not isinstance(raw_total, int):
        return None
    raw_top = fp.get("top_largest_files")
    if isinstance(raw_top, list) and raw_top:
        return (raw_total, str(raw_top[0][0]), int(raw_top[0][1]))
    return (raw_total, "", 0)


def render_frontier_lineage_graph(
    resolved_items: Sequence[ExplorationItem],
    *,
    ancestors_by_id: dict[str, frozenset[str]],
    pareto_ids: frozenset[str],
    leader_ids: AbstractSet[str] = frozenset(),
    reference_leader_ids: AbstractSet[str] = frozenset(),
    imported_snapshot_ids: AbstractSet[str] = frozenset(),
    ranked_mature_ids: Sequence[str] = (),
    is_zh: bool,
    max_tree_lines: int = MAX_FRONTIER_GRAPH_LINES,
) -> list[str]:
    """Render a compact, depth-folded ASCII exploration DAG for `exploration_map.md`."""
    ordered = [it for it in resolved_items if it.exploration_id is not None]
    if not ordered:
        return []
    by_id = {it.exploration_id: it for it in ordered if it.exploration_id is not None}
    special_retired = set(leader_ids) | set(reference_leader_ids) | set(imported_snapshot_ids)
    seeds = {
        it.exploration_id
        for it in ordered
        if it.exploration_id is not None
        and (
            it.status in ("mature", "reference")
            or it.status in ACTIVE_EXPLORATION_STATUSES
            or (it.status == "retired" and it.exploration_id in special_retired)
        )
    }
    if BASELINE_ID in by_id:
        seeds.add(BASELINE_ID)
    if not seeds:
        return []

    backbone = set(seeds)
    for sid in seeds:
        backbone.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in by_id)

    if len(backbone) > MAX_FRONTIER_GRAPH_NODES:
        core = [
            *(x for x in (BASELINE_ID,) if x in by_id),
            *(
                s
                for s in sorted(pareto_ids | set(leader_ids) | set(reference_leader_ids))
                if s in by_id and s != BASELINE_ID
            ),
        ]
        active_recent = [
            it.exploration_id
            for it in ordered
            if it.exploration_id and it.status in ACTIVE_EXPLORATION_STATUSES
        ][-MAX_FRONTIER_ACTIVE_ITEMS:]
        reference_recent = [
            it.exploration_id for it in ordered if it.exploration_id and it.status == "reference"
        ][-MAX_FRONTIER_ACTIVE_ITEMS:]
        kept: set[str] = set()
        for sid in core:
            kept.add(sid)
            kept.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in by_id)
        for sid in [*active_recent, *ranked_mature_ids, *reference_recent]:
            if len(kept) >= MAX_FRONTIER_GRAPH_NODES:
                break
            if sid in by_id and sid not in kept:
                extra = {sid, *(aid for aid in ancestors_by_id.get(sid, ()) if aid in by_id)}
                if len(kept | extra) <= MAX_FRONTIER_GRAPH_NODES:
                    kept.update(extra)
        backbone = kept

    folded_m: Counter[str] = Counter()
    folded_ref: Counter[str] = Counter()
    folded_ret: Counter[str] = Counter()
    folded_rej: Counter[str] = Counter()
    for it in ordered:
        if it.exploration_id is None or it.exploration_id in backbone:
            continue
        bucket = {
            "mature": folded_m,
            "reference": folded_ref,
            "retired": folded_ret,
            "rejected": folded_rej,
        }.get(it.status)
        if bucket is not None:
            for pid in dict.fromkeys(it.parent_exploration_ids):
                bucket[pid] += 1

    bb_items = [it for it in ordered if it.exploration_id in backbone]
    leads_mature = {
        it.exploration_id for it in bb_items if it.exploration_id and it.status == "mature"
    }
    for mid in list(leads_mature):
        leads_mature.update(aid for aid in ancestors_by_id.get(mid, ()) if aid in backbone)

    roots: list[ExplorationItem] = []
    children_map: dict[str, list[ExplorationItem]] = {}
    primary_parent: dict[str, str | None] = {}
    merged_m: dict[str, list[str]] = {}
    merging_a: dict[str, list[str]] = {}
    for it in bb_items:
        eid = it.exploration_id
        assert eid is not None
        parents = list(dict.fromkeys(it.parent_exploration_ids))
        pp = next(
            (
                p
                for p in parents
                if p in backbone and p != eid and eid not in ancestors_by_id.get(p, frozenset())
            ),
            None,
        )
        primary_parent[eid] = pp
        (roots if pp is None else children_map.setdefault(pp, [])).append(it)
        if len(parents) >= 2:
            target_map = merged_m if eid in leads_mature else merging_a
            for p in parents:
                if p != pp and p in backbone:
                    target_map.setdefault(p, []).append(f"#{eid}")

    def _fmt_node(node: ExplorationItem) -> str:
        nid = node.exploration_id or ""
        parents = list(dict.fromkeys(node.parent_exploration_ids))
        if len(parents) >= 2:
            m_expr = " ".join(f"#{p}" for p in parents)
            origin = f"（合流: {m_expr}）" if is_zh else f" (merge: {m_expr})"
        elif primary_parent.get(nid) is None and parents:
            f_expr = ", ".join(f"#{p}" for p in parents)
            origin = f"（源自 {f_expr}）" if is_zh else f" (from {f_expr})"
        else:
            origin = ""

        tags: list[str] = []
        if node.status == "mature":
            tags.append("mature")
            if nid in pareto_ids:
                tags.append("Pareto")
            if is_foundation_milestone(node):
                tags.append("里程碑" if is_zh else "milestone")
        elif node.status == "reference":
            tags.append("参考" if is_zh else "reference")
        elif node.status in ACTIVE_EXPLORATION_STATUSES:
            tags.append(node.status)
            if owner := (node.explorer_name or node.workgroup_name):
                tags.append(owner)
        elif node.status == "retired" and nid != BASELINE_ID:
            if nid in leader_ids:
                tags.append("retired, 单项最强" if is_zh else "retired, metric leader")
            elif nid in reference_leader_ids:
                tags.append("retired, 快筛领先待转正" if is_zh else "retired, reference leader")
            elif nid in imported_snapshot_ids:
                tags.append("retired, 导入只读快照" if is_zh else "retired, imported snapshot")
            else:
                tags.append("retired 桥接" if is_zh else "retired bridge")
        else:
            tags.append(node.status)

        if merged_m.get(nid):
            tags.append(
                f"已合入 {', '.join(merged_m[nid][:4])}"
                if is_zh
                else f"merged into {', '.join(merged_m[nid][:4])}"
            )
        if merging_a.get(nid):
            tags.append(
                f"合流中 {', '.join(merging_a[nid][:4])}"
                if is_zh
                else f"merging in {', '.join(merging_a[nid][:4])}"
            )
        folded = format_folded_leaf_counts(
            folded_m.get(nid, 0),
            folded_ret.get(nid, 0),
            folded_rej.get(nid, 0),
            reference_count=folded_ref.get(nid, 0),
            is_zh=is_zh,
        )
        return (
            f"#{nid} {compact_report_cell(node.name, max_chars=48)}{origin} [{', '.join(tags)}]"
            + (f" ({folded})" if folded else "")
        )

    def _foldable(node: ExplorationItem, vis: set[str]) -> bool:
        nid = node.exploration_id
        if nid is None or nid in vis or nid == BASELINE_ID:
            return False
        if (
            nid in pareto_ids
            or nid in leader_ids
            or nid in reference_leader_ids
            or node.status in ACTIVE_EXPLORATION_STATUSES
            or len(dict.fromkeys(node.parent_exploration_ids)) >= 2
            or merged_m.get(nid)
            or merging_a.get(nid)
        ):
            return False
        return len([c for c in children_map.get(nid, ()) if c.exploration_id not in vis]) == 1

    lines: list[str] = []
    visited: set[str] = set()
    for root in [*roots, *bb_items]:
        if root.exploration_id is None or root.exploration_id in visited:
            continue
        stack: list[tuple[ExplorationItem, str, str, str]] = [(root, "", "", "")]
        while stack:
            node, prefix, conn, c_prefix = stack.pop()
            nid = node.exploration_id
            if nid is None or nid in visited:
                continue
            visited.add(nid)
            lines.append(f"{prefix}{conn}{_fmt_node(node)}")
            kids = [c for c in children_map.get(nid, ()) if c.exploration_id not in visited]
            if len(kids) == 1 and _foldable(kids[0], visited):
                chain: list[ExplorationItem] = []
                cur = kids[0]
                seen: set[str] = set()
                while (
                    _foldable(cur, visited)
                    and cur.exploration_id
                    and cur.exploration_id not in seen
                ):
                    chain.append(cur)
                    seen.add(cur.exploration_id)
                    nxt = [
                        c
                        for c in children_map.get(cur.exploration_id, ())
                        if c.exploration_id not in visited and c.exploration_id not in seen
                    ]
                    if len(nxt) != 1:
                        break
                    cur = nxt[0]
                if len(chain) >= MIN_FOLDED_CHAIN_INTERIOR:
                    cids = [s.exploration_id for s in chain if s.exploration_id]
                    visited.update(cids)
                    extra = format_folded_leaf_counts(
                        sum(folded_m.get(c, 0) for c in cids),
                        sum(folded_ret.get(c, 0) for c in cids),
                        sum(folded_rej.get(c, 0) for c in cids),
                        reference_count=sum(folded_ref.get(c, 0) for c in cids),
                        is_zh=is_zh,
                    )
                    ext = f", {extra}" if extra else ""
                    lbl = (
                        f"...（折叠 {len(chain)} 个中间节点：#{cids[0]} -> ... -> #{cids[-1]}{ext}）"
                        if is_zh
                        else f"... ({len(chain)} intermediate nodes: #{cids[0]} -> ... -> #{cids[-1]}{ext})"
                    )
                    lines.append(f"{c_prefix}└── {lbl}")
                    kids = [
                        c for c in children_map.get(cids[-1], ()) if c.exploration_id not in visited
                    ]
                    c_prefix = f"{c_prefix}    "
            for idx in range(len(kids) - 1, -1, -1):
                last = idx == len(kids) - 1
                stack.append(
                    (
                        kids[idx],
                        c_prefix,
                        "└── " if last else "├── ",
                        f"{c_prefix}{'    ' if last else '│   '}",
                    )
                )

    if len(lines) > max_tree_lines:
        keep = max(1, max_tree_lines - 1)
        omitted = len(lines) - keep
        lines = [
            *lines[:keep],
            (
                f"...（另有 {omitted} 行探索图已折叠，详见 explorations/lineage.sqlite3）"
                if is_zh
                else f"... (+{omitted} more graph lines omitted; query explorations/lineage.sqlite3)"
            ),
        ]
    return ["## 探索图" if is_zh else "## Exploration Graph", "", "```text", *lines, "```", ""]


def format_mature_brief_metrics(
    exploration_id: str,
    *,
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
    is_zh: bool,
) -> str:
    """Format a compact multi-condition metric signature preserving peak and worst deltas."""
    nm = metrics.by_node.get(exploration_id)
    pairs = nm.gains if nm else ()
    if len(pairs) >= 2:
        gs = [g for g, _ in pairs]
        cov = (
            f"{len(pairs)}/{metrics.total_comparable_keys}"
            if metrics.total_comparable_keys
            else str(len(pairs))
        )
        avg_s, min_s = (
            format_improvement_percent(sum(gs) / len(gs)),
            format_improvement_percent(min(gs)),
        )
        prefix = (
            f"{cov}项 均值{avg_s} 下限{min_s}: "
            if is_zh
            else f"{cov} metrics, avg {avg_s}, min {min_s}: "
        )
        if len(pairs) <= 3:
            chosen = [c for _, c in pairs]
        else:
            s_pairs = sorted(pairs, key=lambda p: p[0], reverse=True)
            chosen = [s_pairs[0][1], s_pairs[len(s_pairs) // 2][1], s_pairs[-1][1]]
        return prefix + "; ".join(chosen)
    if nm and nm.headlines:
        return "; ".join(nm.headlines[:3])
    return (
        item.checker_conclusion
        or item.experiment_summary
        or item.branch_stop_reason
        or ("非指标型里程碑" if is_zh else "unmeasured milestone")
    )


def is_stepping_stone_mature(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node has no valid quantitative measurements."""
    return (
        item.status == "mature"
        and item.exploration_id not in (None, BASELINE_ID)
        and not any(m.status == "valid" and m.value is not None for m in item.measurements)
    )


def is_foundation_milestone(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node banks a non-metric foundation milestone."""
    return is_stepping_stone_mature(item)


def node_equivalence_tier(
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
) -> tuple[tuple[int, int, int, int], list[float], dict[ComparisonKey, float]]:
    """Return `((is_frontier, is_stepping_stone, no_regression, coverage), gains, oriented)`."""
    eid = item.exploration_id or ""
    sm = metrics.by_node.get(eid)
    oriented = sm.oriented if sm else {}
    gains = [g for g, _ in sm.gains] if sm else []
    tier = (
        int(eid in metrics.pareto_ids or bool(oriented)),
        int(is_stepping_stone_mature(item)),
        int((bool(gains) and min(gains) >= -0.5) or not gains),
        len(oriented),
    )
    return tier, gains, oriented


def are_nodes_within_metric_equivalence(
    anchor: ExplorationItem,
    candidate: ExplorationItem,
    *,
    metrics: FrontierMetricSummary,
    rel_tol: float = PARSIMONY_METRIC_REL_TOL,
) -> bool:
    """Return True when `anchor` and `candidate` sit in the same `<= rel_tol` metric cluster."""
    a_tier, a_gains, a_vec = node_equivalence_tier(anchor, metrics)
    c_tier, c_gains, c_vec = node_equivalence_tier(candidate, metrics)
    if a_tier != c_tier:
        return False
    if a_vec or c_vec:
        return set(a_vec) == set(c_vec) and all(
            abs(a_val - c_vec[k]) <= rel_tol * max(1.0, abs(a_val), abs(c_vec[k]))
            for k, a_val in a_vec.items()
        )
    if a_gains or c_gains:
        if len(a_gains) != len(c_gains):
            return False
        tol = rel_tol * 100.0
        return (
            abs(sum(a_gains) / len(a_gains) - sum(c_gains) / len(c_gains)) <= tol
            and abs(min(a_gains) - min(c_gains)) <= tol
            and abs(max(a_gains) - max(c_gains)) <= tol
        )
    return False


def format_folded_leaf_counts(
    mature_count: int,
    retired_count: int,
    rejected_count: int,
    *,
    reference_count: int = 0,
    is_zh: bool,
) -> str:
    """Format compact folded non-backbone leaf counts attached to a parent graph line."""
    parts = [
        (f"+{n} {zh}" if is_zh else f"+{n} {en}")
        for n, zh, en in (
            (mature_count, "成熟叶", "mature"),
            (reference_count, "参考", "reference"),
            (retired_count, "淘汰", "retired"),
            (rejected_count, "驳回", "rejected"),
        )
        if n > 0
    ]
    return ", ".join(parts)
