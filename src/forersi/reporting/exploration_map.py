# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bounded human-readable Markdown index writer for `<session>/explorations/exploration_map.md`."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    format_token_count,
    normalize_harness_usage_map,
)
from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_RECORD_FILENAME,
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
    collect_workspace_code_footprint,
    find_unabsorbed_adoptable_nodes,
    format_item_execution_efficiency,
    format_seconds,
    format_synthesis_cadence_summary,
    resolve_item_knowledge_refs,
    resolve_top_level_root_map,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import (
    UnabsorbedAdoptableNodes,
    build_comparison_catalog,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ExplorationCadencePolicy,
    read_reference_landmarks,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    TARGET_PROFILE_FILENAME,
    extract_target_profile_top_bottleneck,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeEntry, KnowledgeStore
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import extract_dead_end_triples
from forersi.workflow_runtimes.workspaces.provisioning import (
    is_imported_code_snapshot,
    is_populated_checkout_directory,
    is_screen_verified_lookahead,
    settled_trunk_exploration_ids,
)

from . import (
    BASELINE_ID,
    CatalogMetricEntry,
    compact_report_cell,
    compute_ancestors_map,
    extract_unmatched_catalog_landmarks,
    format_catalog_external_anchor_clauses,
    format_catalog_metric_value,
    format_catalog_unbeaten_streak,
    format_report_outcome,
    parse_catalog_entries,
    resolve_catalog_leader_ids,
)
from .frontier_lineage import (
    MAX_FRONTIER_ACTIVE_ITEMS,
    MAX_FRONTIER_GRAPH_LINES,
    FrontierMetricSummary,
    format_mature_brief_metrics,
    is_foundation_milestone,
    rank_mature_frontier_nodes,
    render_frontier_lineage_graph,
    summarize_frontier_metrics,
    summarize_item_code_footprint,
)

__all__ = [
    "EXPLORATION_MAP_FILENAME",
    "MAX_EXPLORATION_MAP_BYTES",
    "MapBudgetProfile",
    "write_exploration_map",
]

EXPLORATION_MAP_FILENAME = "exploration_map.md"
MAX_EXPLORATION_MAP_BYTES = 65_536
MAX_MAP_CATALOG_ITEMS = 24
MAX_MAP_CAUSAL_ROWS = 40
MAX_MAP_UNMERGED_LEAVES = 16
MAX_MAP_REFERENCE_LEADERS = 12
MAX_MAP_SYNTHESIS_ATTEMPTS = 16
MAX_MAP_KNOWLEDGE_ENTRIES = 16


@dataclass(frozen=True, slots=True)
class MapBudgetProfile:
    """Section sizing limits used to fit `exploration_map.md` inside `MAX_EXPLORATION_MAP_BYTES`."""

    catalog_limit: int
    causal_table_limit: int
    graph_line_limit: int
    mature_desc_chars: int
    mature_metrics_chars: int
    active_limit: int
    active_desc_chars: int
    settled_note_chars: int
    include_synthesis: bool
    kb_limit: int
    goal_max_chars: int | None = None


_BUDGET_PROFILES: tuple[MapBudgetProfile, ...] = tuple(
    MapBudgetProfile(*row)
    for row in (
        (
            MAX_MAP_CATALOG_ITEMS,
            MAX_MAP_CAUSAL_ROWS,
            max(MAX_FRONTIER_GRAPH_LINES, 80),
            180,
            180,
            max(MAX_FRONTIER_ACTIVE_ITEMS, 16),
            150,
            180,
            True,
            MAX_MAP_KNOWLEDGE_ENTRIES,
            None,
        ),
        (20, 24, 48, 130, 130, 12, 110, 130, True, 8, None),
        (16, 16, 32, 95, 100, 8, 90, 95, True, 4, None),
        (12, 10, 20, 70, 80, 6, 70, 70, False, 0, 500),
        (8, 10, 12, 55, 65, 4, 55, 55, False, 0, 300),
    )
)


def write_exploration_map(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_store: KnowledgeStore | None = None,
    filename: str = EXPLORATION_MAP_FILENAME,
) -> Path:
    """Write a compact `<session>/explorations/exploration_map.md` directly from SQLite `pool`."""
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    map_path = pool.directory / filename

    resolved = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts: Counter[ExplorationItemStatus] = Counter(it.status for it in resolved)
    active_count = sum(counts[st] for st in ACTIVE_EXPLORATION_STATUSES)
    budget_line = _format_budget_line(directory, pool=pool, usage=usage, is_zh=is_zh)
    exec_eff = summarize_execution_efficiency(resolved)
    exec_line = (
        (
            f"评测复用与耗时：{exec_eff.format_summary(is_zh=True)}"
            if is_zh
            else f"Evaluation reuse & timing: {exec_eff.format_summary(is_zh=False)}"
        )
        if exec_eff.total_runs > 0
        else None
    )
    cadence = resolve_exploration_cadence_policy(directory)
    cadence_line = (
        f"探索与合流节律策略：{cadence.format_summary(is_zh=True)}"
        if is_zh
        else f"Exploration cadence policy: {cadence.format_summary(is_zh=False)}"
    )

    raw_catalog = list(
        build_comparison_catalog(resolved, landmarks=read_reference_landmarks(directory))
    )
    catalog = parse_catalog_entries(raw_catalog)
    unmatched_landmarks = extract_unmatched_catalog_landmarks(raw_catalog)
    valid_leaders, ref_leaders = resolve_catalog_leader_ids(catalog)
    all_leaders = valid_leaders | ref_leaders
    ancestors = compute_ancestors_map(resolved)
    metrics = summarize_frontier_metrics(resolved)
    mature = [it for it in resolved if it.status == "mature" and it.exploration_id is not None]
    reference = [
        it for it in resolved if it.status == "reference" and it.exploration_id is not None
    ]
    footprints = {
        it.exploration_id: summarize_item_code_footprint(it)
        for it in (*mature, *reference)
        if it.exploration_id is not None
    }
    selected_mature = [
        *[it for it in mature if it.exploration_id == BASELINE_ID],
        *rank_mature_frontier_nodes(
            resolved, metrics=metrics, include_baseline=False, footprint_cache=footprints
        ),
    ]
    ranked_mature_ids = tuple(
        it.exploration_id for it in selected_mature if it.exploration_id is not None
    )

    active = [it for it in resolved if it.status in ACTIVE_EXPLORATION_STATUSES]
    by_id = {it.exploration_id: it for it in resolved if it.exploration_id is not None}
    imported_ids = frozenset(
        eid
        for eid, it in by_id.items()
        if it.status == "retired" and is_imported_code_snapshot(pool, it)
    )
    trunk_ids = settled_trunk_exploration_ids(pool, by_id, leader_ids=set(all_leaders))
    lookahead_ids = frozenset(
        it.exploration_id
        for it in active
        if it.exploration_id and is_screen_verified_lookahead(it.exploration_id, by_id, trunk_ids)
    )
    settled = [
        it
        for it in resolved
        if it.status in ("retired", "rejected") and it.exploration_id is not None
    ]
    kb = knowledge_store if knowledge_store is not None else KnowledgeStore(directory)

    # Hoist all disk I/O and pure cross-profile derivations outside the 5-profile sizing loop.
    root_map = resolve_top_level_root_map(resolved)
    unabs = find_unabsorbed_adoptable_nodes(resolved)
    disproved_kb_by_card = _collect_disproved_knowledge_cards(resolved)
    hot_index_lines = _render_hot_index(
        resolved,
        by_id,
        directory,
        is_zh,
        root_map=root_map,
        unabs=unabs,
        disproved_kb_by_card=disproved_kb_by_card,
    )
    workspace_hints: dict[str, str] = {
        it.exploration_id: _workspace_hint(pool, directory, it, footprints.get(it.exploration_id))
        for it in (*selected_mature, *reference, *settled)
        if it.exploration_id is not None
    }
    active_populated_ids = frozenset(
        it.exploration_id
        for it in active
        if it.exploration_id
        and it.prior_stage_evaluations
        and is_populated_checkout_directory(it.code_workspace_path)
    )

    synth_lines = _render_synthesis_lines(
        resolved,
        mature_items=mature,
        leader_ids=valid_leaders,
        reference_leader_ids=ref_leaders,
        ancestors_by_id=ancestors,
        pool=pool,
        is_zh=is_zh,
        unabs=unabs,
        cadence_policy=cadence,
    )
    mech_lines = _render_mechanism_lines(
        resolved,
        selected_mature=selected_mature,
        reference_items=reference,
        valid_leaders=valid_leaders,
        footprints=footprints,
        is_zh=is_zh,
    )

    kb_loaded = False
    kb_session_entries: list[KnowledgeEntry] = []
    kb_package_entries: list[KnowledgeEntry] = []
    kb_pkg_index_paths: list[Path] = []

    rendered = ""
    for profile in _BUDGET_PROFILES:
        lines = _render_header(
            goal,
            len(resolved),
            counts,
            active_count,
            budget_line,
            exec_line,
            cadence_line,
            outcome,
            profile.goal_max_chars,
            is_zh,
        )
        lines.extend(hot_index_lines)
        lines.extend(
            _render_catalog(
                catalog,
                profile.catalog_limit,
                is_zh,
                unmatched_landmarks=unmatched_landmarks,
            )
        )
        if profile.causal_table_limit > 0:
            lines.extend(
                _render_causal_table(
                    resolved,
                    metrics=metrics,
                    leader_ids=all_leaders,
                    limit=profile.causal_table_limit,
                    is_zh=is_zh,
                    root_map=root_map,
                )
            )
        lines.extend(
            render_frontier_lineage_graph(
                resolved,
                ancestors_by_id=ancestors,
                pareto_ids=metrics.pareto_ids,
                leader_ids=valid_leaders,
                reference_leader_ids=ref_leaders,
                imported_snapshot_ids=imported_ids,
                ranked_mature_ids=ranked_mature_ids,
                is_zh=is_zh,
                max_tree_lines=profile.graph_line_limit,
            )
        )
        lines.extend(
            _render_mature_lines(
                selected_mature, pool, directory, metrics, workspace_hints, profile, is_zh
            )
        )
        lines.extend(
            _render_reference_lines(
                reference, pool, directory, metrics, workspace_hints, profile, is_zh
            )
        )
        lines.extend(
            _render_active_lines(
                active, lookahead_ids, active_populated_ids, directory, profile, is_zh
            )
        )
        lines.extend(
            _render_settled_lines(
                settled,
                pool,
                directory,
                valid_leaders,
                all_leaders,
                imported_ids,
                workspace_hints,
                profile,
                is_zh,
            )
        )
        if profile.include_synthesis:
            lines.extend(synth_lines)
            lines.extend(mech_lines)
        if profile.kb_limit > 0 and not kb_loaded:
            kb_session_entries = list(kb.list_session())
            kb_package_entries = list(kb.list_packages())
            kb_pkg_index_paths = list(kb.active_package_index_paths()) if kb_package_entries else []
            kb_loaded = True
        lines.extend(
            _render_knowledge_lines(
                kb,
                directory,
                is_zh,
                profile.kb_limit,
                sess_entries=kb_session_entries if kb_loaded else None,
                pkg_entries=kb_package_entries if kb_loaded else None,
                pkg_index_paths=kb_pkg_index_paths if kb_loaded else None,
                disproved_kb_by_card=disproved_kb_by_card,
            )
        )
        rendered = "\n".join(lines).rstrip() + "\n"
        if len(rendered.encode("utf-8")) <= MAX_EXPLORATION_MAP_BYTES:
            break

    if len(rendered.encode("utf-8")) > MAX_EXPLORATION_MAP_BYTES:
        rendered = _trim_to_byte_budget(rendered, is_zh=is_zh)
    write_private_text(map_path, rendered)
    return map_path


def _render_causal_table(
    items: Sequence[ExplorationItem],
    *,
    metrics: FrontierMetricSummary,
    leader_ids: AbstractSet[str],
    limit: int,
    is_zh: bool,
    root_map: Mapping[str, str] | None = None,
) -> list[str]:
    """Render a compact 5-second objective causal table straight from SQLite exploration rows."""
    ordered = [it for it in items if it.exploration_id is not None]
    if not ordered:
        return []
    if len(ordered) > limit:
        resolved_root_map = (
            root_map if root_map is not None else resolve_top_level_root_map(ordered)
        )
        latest_settled_by_root: dict[str, str] = {}
        for it in ordered:
            eid = it.exploration_id or ""
            if eid != BASELINE_ID and it.status in ("mature", "reference"):
                root_id = resolved_root_map.get(eid) or eid
                latest_settled_by_root[root_id] = eid
        pinned = {
            it.exploration_id
            for it in ordered
            if it.exploration_id == BASELINE_ID
            or it.exploration_id in leader_ids
            or it.exploration_id in metrics.pareto_ids
            or it.exploration_id in latest_settled_by_root.values()
            or it.status in ACTIVE_EXPLORATION_STATUSES
        }
        keep = set(pinned)
        for it in reversed(ordered):
            if len(keep) >= limit:
                break
            if it.exploration_id not in keep and it.status in ("mature", "reference"):
                keep.add(it.exploration_id)
        for it in reversed(ordered):
            if len(keep) >= limit:
                break
            keep.add(it.exploration_id)
        shown = [it for it in ordered if it.exploration_id in keep]
    else:
        shown = ordered

    lines = [
        "## 探索总览表" if is_zh else "## Exploration Map Table",
        "",
        "| 节点 | 父节点 | 状态 | 方案一句话 | 立项预期 | 客观分项变化 | 官方结论 |"
        if is_zh
        else "| Node | Parents | Status | Approach | Expected | Metric Delta | Official Conclusion |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for it in shown:
        eid = it.exploration_id or ""
        safe_eid = _escape_table_cell(eid)
        parents = _escape_table_cell(", ".join(f"#{p}" for p in it.parent_exploration_ids) or "—")
        approach = _escape_table_cell(compact_report_cell(it.name or it.description, max_chars=44))
        expected_txt = _escape_table_cell(
            compact_report_cell(it.expected_outcome or "—", max_chars=52)
        )
        nm = metrics.by_node.get(eid)
        metric_txt = (
            compact_report_cell("; ".join(nm.headlines[:2]), max_chars=72)
            if (nm and nm.headlines)
            else compact_report_cell(it.experiment_summary or "—", max_chars=48)
        )
        conclusion_raw = (
            it.checker_conclusion
            or (it.branch_stop_reason if it.checker_name else None)
            or (
                ("Checker 已批准入树" if is_zh else "Checker approved")
                if it.status in ("mature", "reference") and it.checker_name
                else (
                    it.branch_stop_reason
                    or ("待 Checker 审核" if is_zh else "pending Checker review")
                )
            )
        )
        conclusion = _escape_table_cell(compact_report_cell(conclusion_raw, max_chars=72))
        lines.append(
            f"| `#{safe_eid}` | {parents} | `{it.status}` | {approach} | {expected_txt} | {_escape_table_cell(metric_txt)} | {conclusion} |"
        )
    if len(ordered) > len(shown):
        om = len(ordered) - len(shown)
        lines.append("")
        lines.append(
            f"（其余 {om} 个历史节点已折叠，完整记录详见 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"({om} earlier nodes folded; query `explorations/lineage.sqlite3` for full history.)"
        )
    lines.append("")
    return lines


def _balance_backticks(text: str) -> str:
    if text.count("`") % 2 == 0:
        return text
    for suffix in ("...", "…"):
        if text.endswith(suffix):
            stem = text[: -len(suffix)]
            if stem.endswith("`"):
                return stem[:-1] + suffix
            return f"{stem}`{suffix}"
    if text.endswith("`"):
        return text[:-1]
    return f"{text}`"


def _escape_table_cell(text: str) -> str:
    collapsed = " ".join(text.split())
    escaped = re.sub(r"(?<!\\)((?:\\\\)*)\|", r"\1\\|", collapsed)
    return _balance_backticks(escaped)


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


def _trim_to_byte_budget(rendered: str, *, is_zh: bool) -> str:
    footer = (
        "\n（完整记录详见 `report.md` 与 `explorations/lineage.sqlite3`。）\n"
        if is_zh
        else "\n(See `report.md` and `explorations/lineage.sqlite3` for full history.)\n"
    )
    footer_bytes = len(footer.encode("utf-8"))
    budget = max(256, MAX_EXPLORATION_MAP_BYTES - footer_bytes)
    out: list[str] = []
    used = 0
    for line in rendered.splitlines():
        sz = len((line + "\n").encode("utf-8"))
        if used + sz > budget:
            break
        out.append(line)
        used += sz
    open_fence_idx: int | None = None
    for idx, line in enumerate(out):
        if line.lstrip().startswith("```"):
            open_fence_idx = idx if open_fence_idx is None else None
    if open_fence_idx is not None:
        del out[open_fence_idx:]
    result = "\n".join(out).rstrip() + footer
    if len(result.encode("utf-8")) > MAX_EXPLORATION_MAP_BYTES:
        result = (
            result.encode("utf-8")[: max(0, MAX_EXPLORATION_MAP_BYTES - footer_bytes)]
            .decode("utf-8", errors="ignore")
            .rstrip()
            + footer
        )
    return result


def _render_header(
    goal: str,
    total: int,
    counts: Counter[ExplorationItemStatus],
    active_count: int,
    budget_line: str | None,
    exec_line: str | None,
    cadence_line: str | None,
    outcome: str | None,
    goal_max_chars: int | None,
    is_zh: bool,
) -> list[str]:
    goal_txt = (
        compact_report_cell(goal.strip(), max_chars=goal_max_chars)
        if goal_max_chars
        else goal.strip()
    )
    lines = [
        "# 会话探索地图" if is_zh else "# Session Exploration Map",
        "",
        f"目标：{goal_txt}" if is_zh else f"Goal: {goal_txt}",
        (
            f"探索池汇总：共 {total} 个节点（成熟 {counts['mature']}、参考 {counts['reference']}、在途 {active_count}、未采纳 {counts['retired']}、已驳回 {counts['rejected']}）"
            if is_zh
            else f"Pool summary: {total} total ({counts['mature']} mature, {counts['reference']} reference, {active_count} active, {counts['retired']} retired, {counts['rejected']} rejected)"
        ),
        (
            "目录约定：节点记录 `explorations/<id>/record.md`、节点代码目录 `workspaces/<id>/`、知识目录 `knowledge/`。"
            if is_zh
            else "Directory layout: records `explorations/<id>/record.md`, checkouts `workspaces/<id>/`, knowledge `knowledge/`."
        ),
    ]
    for opt in (budget_line, exec_line, cadence_line):
        if opt:
            lines.append(opt)
    if outcome:
        fmt_out = format_report_outcome(outcome, is_zh=is_zh) or outcome
        lines.append(
            f"当前状态：{compact_report_cell(fmt_out, max_chars=180)}"
            if is_zh
            else f"Outcome: {compact_report_cell(fmt_out, max_chars=180)}"
        )
    lines.append("")
    return lines


def _format_lineage_diversity_line(
    items: Sequence[ExplorationItem],
    by_id: dict[str, ExplorationItem],
    *,
    is_zh: bool,
    root_map: Mapping[str, str] | None = None,
) -> str | None:
    """Summarize active and settled node counts per top-level root above unabsorbed stepping stones."""
    resolved_root_map = root_map if root_map is not None else resolve_top_level_root_map(items)
    if not resolved_root_map:
        return None
    buckets: dict[str, list[int]] = {}
    rooted_sequence: list[str] = []
    for it in items:
        eid = it.exploration_id
        if not eid or eid not in resolved_root_map:
            continue
        rid = resolved_root_map[eid]
        rooted_sequence.append(eid)
        counts = buckets.setdefault(rid, [0, 0, 0, 0])
        if it.status in ACTIVE_EXPLORATION_STATUSES:
            counts[0] += 1
        elif it.status == "mature":
            counts[1] += 1
        elif it.status == "reference":
            counts[2] += 1
        elif it.status == "retired":
            counts[3] += 1
    if not buckets:
        return None
    last_new_idx = max(
        (idx for idx, eid in enumerate(rooted_sequence) if resolved_root_map.get(eid) == eid),
        default=len(rooted_sequence) - 1,
    )
    since_new = max(0, len(rooted_sequence) - 1 - last_new_idx)
    ranked = sorted(
        buckets.items(),
        key=lambda kv: (
            -kv[1][0],
            -(kv[1][1] + kv[1][2]),
            -sum(kv[1]),
            int(kv[0]) if kv[0].isdigit() else 10**9,
            kv[0],
        ),
    )
    parts: list[str] = []
    for rid, (act, mat, ref, ret) in ranked[:6]:
        r_item = by_id.get(rid)
        r_name = compact_report_cell(r_item.name, max_chars=24) if r_item else ""
        tag = f"`#{rid}` ({r_name})" if r_name else f"`#{rid}`"
        if is_zh:
            parts.append(f"{tag}: 在途 {act} / 成熟 {mat} / 参考 {ref} / 淘汰 {ret}")
        else:
            parts.append(f"{tag}: {act} active / {mat} mature / {ref} ref / {ret} retired")
    if len(ranked) > 6:
        om = len(ranked) - 6
        parts.append(f"其余 {om} 条顶层分支" if is_zh else f"+{om} more root(s)")
    sep = "；" if is_zh else "; "
    if is_zh:
        return f"- 谱系多样性（共 {len(ranked)} 条顶层分支，距上次新开顶层分支已过 {since_new} 个节点）：{sep.join(parts)}"
    return f"- Lineage diversity ({len(ranked)} top-level roots, {since_new} nodes since last new root): {sep.join(parts)}"


def _render_hot_index(
    items: Sequence[ExplorationItem],
    by_id: dict[str, ExplorationItem],
    session_dir: Path,
    is_zh: bool,
    *,
    root_map: Mapping[str, str] | None = None,
    unabs: UnabsorbedAdoptableNodes | None = None,
    disproved_kb_by_card: Mapping[str, Sequence[str]] | None = None,
) -> list[str]:
    resolved_session = session_dir.expanduser().resolve()
    profile_p = resolve_session_brief_path(resolved_session, TARGET_PROFILE_FILENAME)
    profile_rel = profile_p.relative_to(resolved_session).as_posix()
    rows: list[str] = []
    if top_sink := extract_target_profile_top_bottleneck(resolved_session, max_chars=240):
        rows.append(
            f"- 头号未闭合瓶颈占比（`{profile_rel}`）：{top_sink}"
            if is_zh
            else f"- Top unclosed bottleneck (`{profile_rel}`): {top_sink}"
        )
    if lineage_line := _format_lineage_diversity_line(items, by_id, is_zh=is_zh, root_map=root_map):
        rows.append(lineage_line)
    resolved_unabs = unabs if unabs is not None else find_unabsorbed_adoptable_nodes(items)
    if resolved_unabs.has_any:
        bits = [
            f"{lbl}: {', '.join(f'`#{it.exploration_id}` ({it.name})' for it in group[:4])}"
            for lbl, group in (
                (
                    "垫脚石 `adopted=[]`" if is_zh else "stepping stones `adopted=[]`",
                    resolved_unabs.stepping_stones,
                ),
                (
                    "未合流正交分支" if is_zh else "orthogonal mature",
                    resolved_unabs.orthogonal_mature,
                ),
                (
                    "带可复用资产旧节点" if is_zh else "reusable retired",
                    resolved_unabs.reusable_retired,
                ),
            )
            if group
        ]
        if bits:
            rows.append(
                f"- 待合流垫脚石与可复用资产（未并入 `#{resolved_unabs.primary_leader_id}`）：{'; '.join(bits)}"
                if is_zh
                else f"- Unabsorbed stepping stones & reusable assets (outside `#{resolved_unabs.primary_leader_id}`): {'; '.join(bits)}"
            )
    resolved_disproved = (
        disproved_kb_by_card
        if disproved_kb_by_card is not None
        else _collect_disproved_knowledge_cards(items)
    )
    if resolved_disproved:
        card_bits = [
            (
                f"`{card}`（由 {', '.join(f'#{eid}' for eid in eids[:4])} 证伪）"
                if is_zh
                else f"`{card}` (disproved by {', '.join(f'#{eid}' for eid in eids[:4])})"
            )
            for card, eids in list(resolved_disproved.items())[:8]
        ]
        sep = "；" if is_zh else "; "
        rows.append(
            f"- 已证伪知识卡片（引用前须先核查边界或修正）：{sep.join(card_bits)}"
            if is_zh
            else f"- Disproved knowledge cards (verify boundaries or repair before adopting): {sep.join(card_bits)}"
        )
    if triples := extract_dead_end_triples(items, by_id, limit=10):
        rows.append("- 最近已证伪死路三元组：" if is_zh else "- Recent falsified dead-end triples:")
        rows.extend(f"  {t}" for t in triples)
    return (["## 当前要点" if is_zh else "## Current Snapshot", "", *rows, ""]) if rows else []


def _render_catalog(
    entries: Sequence[CatalogMetricEntry],
    limit: int,
    is_zh: bool,
    *,
    unmatched_landmarks: Sequence[Mapping[str, object]] = (),
) -> list[str]:
    if not entries and not unmatched_landmarks:
        return []
    op, cp, sep = ("（", "）", "，") if is_zh else (" (", ")", ", ")
    shown = entries[:limit]

    def _val_u(val: object, unit: str) -> str:
        t, u = format_catalog_metric_value(val), unit.strip()
        return f"{t}{u}" if u == "%" else (f"{t} {u}" if u else t)

    def _bullet(e: CatalogMetricEntry) -> str:
        if e.baseline_value is not None:
            bsrc = (
                (e.baseline_source or "")
                .strip()
                .replace(" (reference)", "，参考" if is_zh else ", reference")
            )
            base_note = f"{_val_u(e.baseline_value, e.unit)}{op}{bsrc}{cp}"
        else:
            base_note = (
                ("#0 未测此项" if is_zh else "not measured on #0")
                if e.baseline_settled
                else ("待 #0 实验" if is_zh else "pending #0")
            )
        ref_only = ""
        ref_clause = ""
        if e.best_reference_value is not None and e.best_reference_source is not None:
            rd = (
                (
                    f"，较基线 {e.best_reference_vs_baseline}"
                    if is_zh
                    else f", {e.best_reference_vs_baseline} vs baseline"
                )
                if e.best_reference_vs_baseline
                else ""
            )
            ref_only = (
                f"{_val_u(e.best_reference_value, e.unit)}{op}{e.best_reference_source}{rd}{cp}"
            )
            ref_clause = f"；另有快筛参考 {ref_only}" if is_zh else f"; ladder reference {ref_only}"
        if e.best_value is not None and e.best_source is not None:
            dd = (
                (
                    f"，较基线 {e.best_vs_baseline}"
                    if is_zh
                    else f", {e.best_vs_baseline} vs baseline"
                )
                if e.best_vs_baseline
                else ""
            )
            st = format_catalog_unbeaten_streak(
                e.settled_since_best, e.mature_since_best, is_zh=is_zh, style="brief"
            )
            best_note = f"{_val_u(e.best_value, e.unit)}{op}{e.best_source}{dd}{sep + st if st else ''}{cp}{ref_clause}"
        else:
            best_note = (
                ref_only
                if (not e.is_canonical_series and ref_only)
                else (("暂无正式评测结果" if is_zh else "no canonical run yet") + ref_clause)
            )
        scope = (
            (f"[作用域: {e.scope}] " if is_zh else f"[scope: {e.scope}] ")
            if e.scope and e.scope.lower() != "global"
            else ""
        )
        ext = format_catalog_external_anchor_clauses(e, is_zh=is_zh)
        ext_s = f" | {' | '.join(ext)}" if ext else ""
        if is_zh:
            lbl = "已入树最高" if e.is_canonical_series else "当前最佳观测"
            return f"- {scope}`{e.condition} / {e.metric}`（{e.unit}，{'越高越好' if e.direction == 'higher' else '越低越好'}）：初始基线 {base_note} | {lbl} {best_note}{ext_s}"
        lbl = "Best settled" if e.is_canonical_series else "Best observed"
        return f"- {scope}`{e.condition} / {e.metric}` ({e.unit}, {e.direction} is better): Baseline {base_note} | {lbl} {best_note}{ext_s}"

    canon = [e for e in shown if e.is_canonical_series]
    scoped = [e for e in shown if not e.is_canonical_series]
    lines = ["## 核心指标进展" if is_zh else "## Metric Progress", ""]
    lines.extend(_bullet(e) for e in canon)
    if scoped:
        if canon:
            lines.extend(
                ["", "### 辅助与快筛指标" if is_zh else "### Supporting & Fast-Screen Metrics", ""]
            )
        lines.extend(_bullet(e) for e in scoped)
    if len(entries) > len(shown):
        om = len(entries) - len(shown)
        lines.append(
            f"- （其余 {om} 项指标已折叠，详见 `report.md`。）"
            if is_zh
            else f"- ({om} more metrics omitted; see `report.md`.)"
        )
    if unmatched_landmarks:
        lm_parts: list[str] = []
        for lm in unmatched_landmarks:
            lbl = str(lm.get("label") or "").strip() or "external"
            cond = str(lm.get("condition") or "default").strip() or "default"
            met = str(lm.get("metric") or "").strip() or "metric"
            val_txt = format_catalog_metric_value(lm.get("value"))
            unit = str(lm.get("unit") or "").strip()
            val_u = (
                f"{val_txt}{unit}" if unit == "%" else (f"{val_txt} {unit}" if unit else val_txt)
            )
            kind = str(lm.get("kind") or "").strip()
            kind_s = f", {kind}" if kind else ""
            lm_parts.append(f"{lbl} (`{cond} / {met}`={val_u}{kind_s})")
        lines.append(
            f"- 外部参考锚点（未匹配本地拆分/指标名）：{'；'.join(lm_parts)}"
            if is_zh
            else f"- External landmarks (unmatched split/metric): {'; '.join(lm_parts)}"
        )
    lines.append("")
    return lines


def _format_node_summary_body(
    eid: str,
    *,
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
    profile: MapBudgetProfile,
    is_zh: bool,
) -> str:
    raw_metrics = format_mature_brief_metrics(eid, item=item, metrics=metrics, is_zh=is_zh)
    m_txt = compact_report_cell(raw_metrics, max_chars=min(profile.mature_metrics_chars, 110))
    conclusion = (item.checker_conclusion or "").strip()
    raw_desc = (
        item.description
        if (conclusion and raw_metrics.strip() == conclusion)
        else (conclusion or item.description)
    )
    desc = compact_report_cell(raw_desc, max_chars=min(profile.mature_desc_chars, 95))
    return f"{m_txt}; {desc}" if (desc and desc != m_txt) else m_txt


def _render_mature_lines(
    selected: Sequence[ExplorationItem],
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    workspace_hints: Mapping[str, str],
    profile: MapBudgetProfile,
    is_zh: bool,
) -> list[str]:
    if not selected:
        return []
    lines = [
        f"## 成熟节点（全量 {len(selected)} 个）"
        if is_zh
        else f"## Mature Nodes ({len(selected)} total)",
        "",
    ]
    for item in selected:
        eid = item.exploration_id or ""
        badges: list[str] = []
        if eid in metrics.pareto_ids:
            badges.append("Pareto")
        if is_foundation_milestone(item):
            badges.append("里程碑" if is_zh else "milestone")
        if eff := format_item_execution_efficiency(item, is_zh=is_zh):
            badges.append(eff)
        badge_s = f" [{' | '.join(badges)}]" if badges else ""
        body = _format_node_summary_body(
            eid, item=item, metrics=metrics, profile=profile, is_zh=is_zh
        )
        rec = _rel_record(pool, directory, eid)
        ws = workspace_hints.get(eid, "")
        lines.append(
            f"- `#{eid}` {item.name} ({_parent_clause(item.parent_exploration_ids, is_zh)}){badge_s}: {body} [record: `{rec}`{ws}]"
        )
    lines.append("")
    return lines


def _render_reference_lines(
    reference_items: Sequence[ExplorationItem],
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    workspace_hints: Mapping[str, str],
    profile: MapBudgetProfile,
    is_zh: bool,
) -> list[str]:
    if not reference_items:
        return []
    lines = [
        f"## 参考节点（全量 {len(reference_items)} 个，保留代码与谱系）"
        if is_zh
        else f"## Reference Nodes ({len(reference_items)} total, preserved workspaces)",
        "",
    ]
    for item in reversed(reference_items):
        eid = item.exploration_id or ""
        body = _format_node_summary_body(
            eid, item=item, metrics=metrics, profile=profile, is_zh=is_zh
        )
        rec = _rel_record(pool, directory, eid)
        ws = workspace_hints.get(eid, "")
        lines.append(
            f"- `#{eid}` {item.name} ({_parent_clause(item.parent_exploration_ids, is_zh)}): {body} [record: `{rec}`{ws}]"
        )
    lines.append("")
    return lines


def _render_active_lines(
    active: Sequence[ExplorationItem],
    lookahead_ids: frozenset[str],
    active_populated_ids: frozenset[str],
    directory: Path,
    profile: MapBudgetProfile,
    is_zh: bool,
) -> list[str]:
    if not active:
        return []
    lines = ["## 在途活跃分支" if is_zh else "## Live In-Flight Branches", ""]
    if profile.active_limit > 0 and len(active) > profile.active_limit:
        # Prioritize oldest in-flight experimenting/pending_confirmation/exploring branches over fresh selecting seats.
        priority = {
            "pending_confirmation": 0,
            "experimenting": 1,
            "queued_for_experiment": 2,
            "exploring": 3,
            "approved": 4,
            "selecting": 5,
        }
        prioritized = sorted(
            enumerate(active),
            key=lambda pair: (priority.get(pair[1].status, 6), pair[0]),
        )
        keep_idx = {idx for idx, _ in prioritized[: profile.active_limit]}
        shown = tuple(it for idx, it in enumerate(active) if idx in keep_idx)
    else:
        shown = tuple(active) if profile.active_limit > 0 else ()
    for item in shown:
        eid = item.exploration_id or ""
        owner = item.explorer_name or item.workgroup_name or "unassigned"
        note = ""
        if item.prior_stage_evaluations and eid in active_populated_ids:
            assert item.code_workspace_path is not None
            st = item.prior_stage_evaluations[-1]
            vals = "; ".join(
                f"{m.condition}/{m.metric}={m.value:g} {m.unit}".strip()
                for m in st.measurements
                if m.value is not None
            )[:120]
            if eid in lookahead_ids:
                lbl = f"阶段{st.stage}已筛查可前瞻分支" if is_zh else f"lookahead stage {st.stage}"
                note = f" [{lbl}{f': {vals}' if vals else ''} | code: `{_rel_posix(Path(item.code_workspace_path), directory)}`]"
            elif vals:
                note = f" [{f'阶段{st.stage}' if is_zh else f'stage {st.stage}'}: {vals}]"
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {owner}, {_parent_clause(item.parent_exploration_ids, is_zh)}){note}: {compact_report_cell(item.description, max_chars=profile.active_desc_chars)}"
        )
    if len(active) > len(shown):
        om = len(active) - len(shown)
        lines.append(
            f"- （其余 {om} 个在途分支详见 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({om} earlier active branches omitted; see `explorations/lineage.sqlite3`.)"
        )
    lines.append("")
    return lines


def _render_settled_lines(
    settled: Sequence[ExplorationItem],
    pool: ExplorationPool,
    directory: Path,
    valid_leaders: frozenset[str],
    all_leaders: frozenset[str],
    imported_ids: frozenset[str],
    workspace_hints: Mapping[str, str],
    profile: MapBudgetProfile,
    is_zh: bool,
) -> list[str]:
    if not settled:
        return []
    lines = [
        f"## 结项与驳回历史（全量 {len(settled)} 个）"
        if is_zh
        else f"## Retired & Rejected History ({len(settled)} total)",
        "",
    ]
    for item in reversed(settled):
        eid = item.exploration_id or ""
        rec = _rel_record(pool, directory, eid)
        hint = workspace_hints.get(eid, "")
        if eid in all_leaders:
            tag = (
                ("单项最强纪录" if is_zh else "metric leader")
                if eid in valid_leaders
                else ("快筛领先待转正" if is_zh else "reference leader (needs valid)")
            )
            badge = f" [{tag} | record: `{rec}`{hint}]"
        elif eid in imported_ids:
            tag = (
                f"导入只读快照 ({item.reused_from})"
                if is_zh
                else f"imported snapshot ({item.reused_from})"
            )
            badge = f" [{tag} | record: `{rec}`{hint}]"
        elif item.status == "retired" and not item.measurements and item.checker_name is None:
            badge = f" [{'未复核单方退役' if is_zh else 'unverified self-retirement'} | record: `{rec}`{hint}]"
        else:
            badge = f" [record: `{rec}`{hint}]"
        note = compact_report_cell(
            _settled_summary(item),
            max_chars=min(profile.settled_note_chars, 95),
        )
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {_parent_clause(item.parent_exploration_ids, is_zh)}){badge}: {note}"
        )
    lines.append("")
    return lines


def _format_budget_line(
    session_dir: Path,
    *,
    pool: ExplorationPool,
    usage: SessionUsageSummary | None,
    is_zh: bool,
) -> str | None:
    eff = resolve_effective_session_budget_and_usage(session_dir, own_usage=usage)
    b = eff.budgets
    if b is None or not b.has_any:
        return None
    elapsed = (
        eff.effective_elapsed_seconds
        if eff.effective_elapsed_seconds > 0.0
        else (pool.sample_elapsed_seconds() or 0.0)
    )
    clauses: list[str] = []
    if b.cost_budget is not None:
        spent_usd = eff.combined_usage.total.cost_usd if eff.combined_usage.total else 0.0
        rem_usd = max(0.0, b.cost_budget - spent_usd)
        clauses.append(
            f"预算剩余 ${rem_usd:.2f} / ${b.cost_budget:.2f}"
            if is_zh
            else f"budget remaining ${rem_usd:.2f} / ${b.cost_budget:.2f}"
        )
    if b.time_budget is not None:
        rem = max(0, round(b.time_budget - elapsed))
        clauses.append(
            f"时长剩余 {format_seconds(rem)} / {format_seconds(round(b.time_budget))}"
            if is_zh
            else f"time remaining {format_seconds(rem)} / {format_seconds(round(b.time_budget))}"
        )
    if b.token_budget is not None:
        rem_t = max(
            0,
            b.token_budget
            - (eff.combined_usage.total.total_tokens if eff.combined_usage.total else 0),
        )
        clauses.append(
            f"Token 剩余 {format_token_count(rem_t)} / {format_token_count(b.token_budget)}"
            if is_zh
            else f"tokens remaining {format_token_count(rem_t)} / {format_token_count(b.token_budget)}"
        )
    by_h = normalize_harness_usage_map(eff.combined_usage.by_harness)
    for hk, spec in b.harness_budgets.items():
        if spec.token_budget is not None:
            rem_h = max(0, spec.token_budget - (by_h[hk].total_tokens if hk in by_h else 0))
            clauses.append(
                f"{hk}: Token 剩余 {format_token_count(rem_h)} / {format_token_count(spec.token_budget)}"
                if is_zh
                else f"{hk}: tokens remaining {format_token_count(rem_h)} / {format_token_count(spec.token_budget)}"
            )
    return (
        (("预算余量：" if is_zh else "Budget status: ") + " | ".join(clauses)) if clauses else None
    )


def _render_synthesis_lines(
    items: Sequence[ExplorationItem],
    *,
    mature_items: Sequence[ExplorationItem],
    leader_ids: AbstractSet[str],
    reference_leader_ids: AbstractSet[str],
    ancestors_by_id: dict[str, frozenset[str]],
    pool: ExplorationPool,
    is_zh: bool,
    unabs: UnabsorbedAdoptableNodes | None = None,
    cadence_policy: ExplorationCadencePolicy | None = None,
) -> list[str]:
    m_anc = {
        aid
        for it in mature_items
        if it.exploration_id
        for aid in ancestors_by_id.get(it.exploration_id, ())
        if aid != BASELINE_ID
    }
    unmerged = [
        it
        for it in items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.exploration_id not in m_anc
        and (it.status == "mature" or (it.status == "retired" and it.exploration_id in leader_ids))
    ]
    unprom_ref = [
        it
        for it in items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.exploration_id not in m_anc
        and it.status == "retired"
        and it.exploration_id in reference_leader_ids
    ]
    attempts = [
        it
        for it in items
        if it.exploration_id and it.status != "rejected" and len(it.parent_exploration_ids) >= 2
    ]
    resolved_unabs = unabs if unabs is not None else find_unabsorbed_adoptable_nodes(items)
    lead_id = resolved_unabs.primary_leader_id or BASELINE_ID
    unabs_mature = [*resolved_unabs.stepping_stones, *resolved_unabs.orthogonal_mature]
    unabs_ret = list(resolved_unabs.reusable_retired)
    if unabs_ret:
        from forersi.workflow_runtimes.workspaces.reclamation import resolve_parent_checkout_source

        unabs_ret = [
            it
            for it in unabs_ret
            if it.exploration_id
            and (
                is_populated_checkout_directory(it.code_workspace_path)
                or resolve_parent_checkout_source(pool, it.exploration_id) is not None
            )
        ]
    if len(unmerged) < 2 and not unabs_mature and not unabs_ret and not unprom_ref and not attempts:
        return []

    out = ["## 合流参考" if is_zh else "## Synthesis Reference", ""]
    cp = (
        cadence_policy
        if cadence_policy is not None
        else resolve_exploration_cadence_policy(pool.directory.parent)
    )
    cad_txt = format_synthesis_cadence_summary(
        items,
        max_inflight_merges=cp.max_inflight_syntheses,
        min_non_merge_spacing=cp.min_non_merge_nodes_between_syntheses,
    )
    out.append(
        f"- 当前合流节律策略：{cp.format_summary(is_zh=True)}（{cad_txt}）。"
        if is_zh
        else f"- Active synthesis cadence: {cad_txt}."
    )
    if unabs_mature:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name})" for it in unabs_mature[:MAX_MAP_UNMERGED_LEAVES]
        )
        out.append(
            f"- 尚未并入 `#{lead_id}` 的成熟垫脚石或正交分支：{tags}。"
            if is_zh
            else f"- Unabsorbed mature stepping stones / orthogonal branches (outside `#{lead_id}`): {tags}."
        )
    elif len(unmerged) >= 2:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name})" for it in unmerged[-MAX_MAP_UNMERGED_LEAVES:]
        )
        out.append(
            f"- 尚未合流的独立成熟分支：{tags}。"
            if is_zh
            else f"- Independent unmerged mature branches: {tags}."
        )
    if unabs_ret:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}: {compact_report_cell('; '.join(it.reusable_contributions), max_chars=80)})"
            for it in unabs_ret[:MAX_MAP_REFERENCE_LEADERS]
        )
        out.append(
            f"- 带可复用资产的已结算节点：{tags}。"
            if is_zh
            else f"- Settled nodes with reusable contributions: {tags}."
        )
    if unprom_ref:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name})" for it in unprom_ref[-MAX_MAP_REFERENCE_LEADERS:]
        )
        out.append(
            f"- 快筛领先待转正分支：{tags}。"
            if is_zh
            else f"- Reference leaders awaiting full valid promotion: {tags}."
        )
    if attempts:
        out.append(
            "- 已记录的多父合流尝试：" if is_zh else "- Recorded multi-parent synthesis attempts:"
        )
        for it in attempts[-MAX_MAP_SYNTHESIS_ATTEMPTS:]:
            ps = " ".join(f"#{p}" for p in dict.fromkeys(it.parent_exploration_ids))
            out.append(
                f"  - `#{it.exploration_id}` ({ps}, `{it.status}`): {compact_report_cell(_settled_summary(it), max_chars=140)}"
            )
    out.append("")
    return out


def _render_mechanism_lines(
    items: Sequence[ExplorationItem],
    *,
    selected_mature: Sequence[ExplorationItem] = (),
    reference_items: Sequence[ExplorationItem] = (),
    valid_leaders: AbstractSet[str] = frozenset(),
    footprints: Mapping[str, tuple[int, str, int] | None] = {},
    is_zh: bool,
) -> list[str]:
    buckets: dict[str, list[ExplorationItem]] = {}
    for it in items:
        if it.exploration_id != BASELINE_ID and it.status != "rejected" and it.mechanism_family:
            buckets.setdefault(it.mechanism_family, []).append(it)
    base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_fp = (
        footprints.get(BASELINE_ID)
        if BASELINE_ID in footprints
        else (summarize_item_code_footprint(base_item) if base_item else None)
    )
    lead: ExplorationItem | None = None
    for cand in selected_mature:
        eid = cand.exploration_id or ""
        if eid != BASELINE_ID and eid in valid_leaders and footprints.get(eid) is not None:
            lead = cand
            break
    if lead is None:
        for cand in selected_mature:
            eid = cand.exploration_id or ""
            if eid != BASELINE_ID and footprints.get(eid) is not None:
                lead = cand
                break
    if lead is None:
        for cand in reversed(reference_items):
            eid = cand.exploration_id or ""
            if footprints.get(eid) is not None:
                lead = cand
                break
    if lead is None and base_item is not None and base_fp is not None:
        lead = base_item
    if lead is None:
        lead = next(
            (
                it
                for it in reversed(items)
                if it.exploration_id != BASELINE_ID
                and it.status in ("mature", "reference")
                and is_populated_checkout_directory(it.code_workspace_path)
            ),
            base_item
            if (
                base_item is not None
                and is_populated_checkout_directory(base_item.code_workspace_path)
            )
            else None,
        )
    fp_line = ""
    if lead and lead.code_workspace_path:
        sfp = (
            (lead.verified_workspace_fingerprint or lead.submitted_workspace_fingerprint)
            if lead.status in ("mature", "reference", "retired")
            else None
        )
        fp = collect_workspace_code_footprint(
            Path(lead.code_workspace_path),
            baseline_total_lines=base_fp[0] if base_fp else None,
            workspace_fingerprint=sfp,
        )
        raw_top = fp.get("top_largest_files")
        top_txt = (
            ", ".join(f"`{n}` ({c}L)" for n, c in raw_top)
            if isinstance(raw_top, list) and raw_top
            else ("无" if is_zh else "none")
        )
        dv = fp.get("delta_vs_baseline_lines")
        dt = (
            (
                f"（较 #0 {'+' if dv >= 0 else ''}{dv}L）"
                if is_zh
                else f" (vs #0 {'+' if dv >= 0 else ''}{dv}L)"
            )
            if isinstance(dv, int)
            else ""
        )
        fp_line = (
            f"- 参考工作区体量（`#{lead.exploration_id}`）：{fp['source_files']} 个源码文件、共 {fp['total_lines']} 行{dt}；Top-3: {top_txt}"
            if is_zh
            else f"- Reference workspace footprint (`#{lead.exploration_id}`): {fp['source_files']} source file(s), {fp['total_lines']} lines{dt}; Top-3: {top_txt}"
        )
    if not buckets and not fp_line:
        return []
    out = [
        "## 机制家族与代码体量" if is_zh else "## Mechanism Families & Code Footprint",
        "",
    ]
    if fp_line:
        out.append(fp_line)
    for fam, flist in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))[:10]:
        mat = ", ".join(f"#{it.exploration_id}" for it in flist if it.status == "mature") or (
            "无" if is_zh else "none"
        )
        act = ", ".join(
            f"#{it.exploration_id}" for it in flist if it.status in ACTIVE_EXPLORATION_STATUSES
        ) or ("无" if is_zh else "none")
        ret = sum(1 for it in flist if it.status == "retired")
        out.append(
            f"- `{fam}`: 共 {len(flist)} 个节点（成熟: {mat}；在途: {act}；淘汰: {ret}）"
            if is_zh
            else f"- `{fam}`: {len(flist)} node(s) (mature: {mat}; active: {act}; retired: {ret})"
        )
    out.append("")
    return out


def _render_knowledge_lines(
    kb: KnowledgeStore,
    session_dir: Path,
    is_zh: bool,
    max_entries: int,
    *,
    sess_entries: Sequence[KnowledgeEntry] | None = None,
    pkg_entries: Sequence[KnowledgeEntry] | None = None,
    pkg_index_paths: Sequence[Path] | None = None,
    disproved_kb_by_card: Mapping[str, Sequence[str]] = {},
) -> list[str]:
    if max_entries <= 0:
        if sess_entries is None and pkg_entries is None:
            return []
        n = len(sess_entries or ()) + len(pkg_entries or ())
        if n <= 0:
            return []
        return [
            f"（知识索引共 {n} 条记录已折叠，详见 `knowledge/`。）"
            if is_zh
            else f"(Knowledge index of {n} entries omitted; inspect `knowledge/` directly.)",
            "",
        ]
    resolved_sess = list(sess_entries) if sess_entries is not None else list(kb.list_session())
    resolved_pkg = list(pkg_entries) if pkg_entries is not None else list(kb.list_packages())
    if not (resolved_sess or resolved_pkg):
        return []
    out = ["## 知识索引" if is_zh else "## Knowledge Index", ""]
    for e in resolved_sess[-max_entries:]:
        rel = _rel_posix(e.path, session_dir)
        code = (
            (
                f"；配套代码：`{_rel_posix(e.assets_directory, session_dir)}/`"
                if is_zh
                else f"; code: `{_rel_posix(e.assets_directory, session_dir)}/`"
            )
            if e.companion_assets
            else ""
        )
        disproved_by = disproved_kb_by_card.get(rel)
        disproved_tag = (
            (
                f" [已被 {', '.join(f'#{eid}' for eid in disproved_by[:3])} 证伪]"
                if is_zh
                else f" [disproved by {', '.join(f'#{eid}' for eid in disproved_by[:3])}]"
            )
            if disproved_by
            else ""
        )
        snip = compact_report_cell(e.summary, max_chars=130)
        out.append(
            f"- [{'本场知识' if is_zh else 'session'}] `{rel}` ({e.title}{code}){disproved_tag}{f': {snip}' if snip else ''}"
        )
    if len(resolved_sess) > max_entries:
        om = len(resolved_sess) - max_entries
        idx = _rel_posix(kb.session_index_path, session_dir)
        out.append(
            f"- （其余 {om} 条已折叠，详见 `{idx}`）"
            if is_zh
            else f"- ({om} earlier entries omitted; see `{idx}`)"
        )
    if resolved_pkg:
        cats = Counter(
            f"{e.package_name}/{e.category}" if e.package_name else e.category for e in resolved_pkg
        )
        cat_s = ", ".join(f"{k}: {v}" for k, v in sorted(cats.items()))
        resolved_idx_paths = (
            list(pkg_index_paths)
            if pkg_index_paths is not None
            else list(kb.active_package_index_paths())
        )
        idxs = ", ".join(f"`{_rel_posix(p, session_dir)}`" for p in resolved_idx_paths)
        out.append(
            f"- [挂载知识包] 共 {len(resolved_pkg)} 条（{cat_s}），索引：{idxs}"
            if is_zh
            else f"- [mounted knowledge] {len(resolved_pkg)} entries ({cat_s}), index: {idxs}"
        )
    out.append("")
    return out


def _settled_summary(item: ExplorationItem) -> str:
    causal = (item.checker_conclusion or item.branch_stop_reason or "").strip()
    exp = (item.experiment_summary or "").strip()
    if causal:
        return f"{causal} ({exp})" if (exp and exp not in causal and len(exp) <= 96) else causal
    return exp or item.description


def _parent_clause(parent_ids: Sequence[str], is_zh: bool) -> str:
    ps = ", ".join(f"#{p}" for p in parent_ids) or ("根节点" if is_zh else "root")
    return f"{'父节点' if is_zh else 'parents'}: {ps}"


def _rel_record(pool: ExplorationPool, session_dir: Path, eid: str) -> str:
    return (
        pool.item_directory(eid).relative_to(session_dir) / EXPLORATION_RECORD_FILENAME
    ).as_posix()


def _workspace_hint(
    pool: ExplorationPool,
    session_dir: Path,
    item: ExplorationItem,
    footprint: tuple[int, str, int] | None = None,
) -> str:
    eid = item.exploration_id or ""
    if is_populated_checkout_directory(item.code_workspace_path):
        assert item.code_workspace_path is not None
        rel_ws = _rel_posix(Path(item.code_workspace_path), session_dir)
        if footprint is not None:
            tot_l, max_f, max_l = footprint
            return f" | code: `{rel_ws}` | LOC: {tot_l}L{f', max: `{max_f}` {max_l}L' if max_f else ''}"
        return f" | code: `{rel_ws}`"
    patch = pool.item_directory(eid) / "workspace.patch"
    return f" | patch: `{_rel_posix(patch, session_dir)}`" if patch.is_file() else ""


def _rel_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix() if path.is_relative_to(base) else path.as_posix()
