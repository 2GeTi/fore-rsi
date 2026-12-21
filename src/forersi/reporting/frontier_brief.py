# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Compact multi-hop lineage and Pareto frontier index for `explorations/frontier_brief.md`."""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
    normalize_harness_usage_map,
)
from forersi.utils.paths import write_private_text
from forersi.utils.research_fetch import extract_untested_corpus_leads
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_RECORD_FILENAME,
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
    collect_workspace_code_footprint,
    format_seconds,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.metric_comparisons import (
    FRONTIER_BRIEF_FILENAME,
    MATURE_ARCHIVE_FILENAME,
)
from forersi.workflow_runtimes.shared_docs import PER_ITEM_WRAPPER_RE, SharedDocs
from forersi.workflow_runtimes.task import read_task_budgets
from forersi.workflow_runtimes.task_state import (
    CostBudgetRemaining,
    compute_cost_budget_remaining,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    is_imported_code_snapshot,
    is_populated_checkout_directory,
    is_screen_verified_lookahead,
    settled_trunk_exploration_ids,
)

from . import (
    BASELINE_ID,
    CatalogMetricEntry,
    ComparisonKey,
    compact_report_cell,
    comparable_groups,
    comparison_baseline,
    compute_ancestors_map,
    format_catalog_external_anchor_clauses,
    format_catalog_unbeaten_streak,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    parse_catalog_entries,
    relative_improvement_percent,
    resolve_catalog_leader_ids,
)

__all__ = [
    "FRONTIER_BRIEF_FILENAME",
    "MATURE_ARCHIVE_FILENAME",
    "PARSIMONY_METRIC_REL_TOL",
    "rank_mature_frontier_nodes",
    "summarize_item_code_footprint",
    "write_frontier_brief",
]

PARSIMONY_METRIC_REL_TOL = 1e-4
MAX_FRONTIER_BRIEF_BYTES = 16_384
MAX_FRONTIER_CATALOG_ITEMS = 16
MAX_FRONTIER_MATURE_UNBOUNDED = 24
MAX_FRONTIER_MATURE_CAPPED = 14
MAX_FRONTIER_GRAPH_NODES = 40
MAX_FRONTIER_GRAPH_LINES = 40
MIN_FOLDED_CHAIN_INTERIOR = 5
MAX_FRONTIER_ACTIVE_ITEMS = 12
MAX_FRONTIER_RECENT_SETTLED = 8
MAX_FRONTIER_PINNED_LEADERS = 6
MAX_FRONTIER_UNMERGED_LEAVES = 10
MAX_FRONTIER_REFERENCE_LEADERS = 6
MAX_FRONTIER_SYNTHESIS_ATTEMPTS = 8
MAX_FRONTIER_KNOWLEDGE_ENTRIES = 10


@dataclass(frozen=True, slots=True)
class BriefBudgetProfile:
    """Section sizing limits used to fit `frontier_brief.md` inside `MAX_FRONTIER_BRIEF_BYTES`."""

    catalog_limit: int
    graph_line_limit: int
    mature_limit: int
    mature_desc_chars: int
    mature_metrics_chars: int
    active_limit: int
    active_desc_chars: int
    settled_limit: int
    settled_note_chars: int
    include_synthesis: bool
    include_shared: bool
    kb_limit: int
    goal_max_chars: int | None = None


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


# ---------------------------------------------------------------------------
# Public frontier brief, parsimonious ranking, and footprint entry points
# ---------------------------------------------------------------------------


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_base: KnowledgeBase | None = None,
    selecting_focuses: Sequence[str] = (),
) -> Path:
    """Write a compact `<session>/explorations/frontier_brief.md` index without Matplotlib.

    Called by `write_task_report` and `BaseWorkflow.publish_frontier_brief` to publish an
    agent-oriented frontier snapshot inside `pool.directory` (`<session>/explorations/`) while
    keeping `<session>/shared/` scoped strictly to team-authored profile and runbook artifacts.

    Brief publication flow:
        resolve `items`, `ancestors_by_id`, & `summarize_frontier_metrics()`
            --> evaluate progressive `BriefBudgetProfile`s until `<= MAX_FRONTIER_BRIEF_BYTES`
            --> [overflow] trim cleanly at line boundary without dangling fenced ```text blocks
            --> sync or remove `explorations/mature_archive.md`
            --> write_private_text(`explorations/frontier_brief.md`)
    """
    directory = pool.directory.parent
    pool.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    brief_path = pool.directory / FRONTIER_BRIEF_FILENAME

    resolved_items = list(items) if items is not None else pool.list()
    is_zh = contains_cjk(goal)
    counts = Counter(item.status for item in resolved_items)
    active_count = sum(counts[st] for st in ACTIVE_EXPLORATION_STATUSES)
    budget_line = format_budget_brief_line(directory, pool=pool, usage=usage, is_zh=is_zh)
    catalog_entries = parse_catalog_entries(pool.comparison_catalog())
    valid_leader_ids, reference_leader_ids = resolve_catalog_leader_ids(catalog_entries)
    catalog_leader_ids = valid_leader_ids | reference_leader_ids

    ancestors_by_id = compute_ancestors_map(resolved_items)
    metrics = summarize_frontier_metrics(resolved_items)
    mature_items = [
        item
        for item in resolved_items
        if item.status == "mature" and item.exploration_id is not None
    ]
    baseline_nodes = [item for item in mature_items if item.exploration_id == BASELINE_ID]
    mature_footprints: dict[str, tuple[int, str, int] | None] = {
        item.exploration_id: summarize_item_code_footprint(item)
        for item in mature_items
        if item.exploration_id is not None
    }
    selected_mature = [
        *baseline_nodes,
        *rank_mature_frontier_nodes(
            resolved_items,
            metrics=metrics,
            include_baseline=False,
            footprint_cache=mature_footprints,
        ),
    ]
    ranked_mature_ids = tuple(
        item.exploration_id for item in selected_mature if item.exploration_id is not None
    )

    active_items = [item for item in resolved_items if item.status in ACTIVE_EXPLORATION_STATUSES]
    items_by_id = {
        item.exploration_id: item for item in resolved_items if item.exploration_id is not None
    }
    imported_snapshot_ids = frozenset(
        eid
        for eid, item in items_by_id.items()
        if item.status == "retired" and is_imported_code_snapshot(pool, item)
    )
    trunk_ids = settled_trunk_exploration_ids(pool, items_by_id, leader_ids=set(catalog_leader_ids))
    lookahead_ids = frozenset(
        item.exploration_id
        for item in active_items
        if item.exploration_id is not None
        and is_screen_verified_lookahead(item.exploration_id, items_by_id, trunk_ids)
    )
    clean_focuses = [f.strip() for f in selecting_focuses if f and f.strip()]
    settled_items = [
        item
        for item in resolved_items
        if item.status in ("retired", "rejected") and item.exploration_id is not None
    ]
    resolved_kb = knowledge_base if knowledge_base is not None else KnowledgeBase(directory)
    synthesis_lines = render_synthesis_reference_lines(
        resolved_items,
        mature_items=mature_items,
        leader_ids=valid_leader_ids,
        reference_leader_ids=reference_leader_ids,
        ancestors_by_id=ancestors_by_id,
        pool=pool,
        is_zh=is_zh,
    )
    mechanism_lines = render_mechanism_and_corpus_lines(
        resolved_items,
        session_directory=directory,
        is_zh=is_zh,
    )
    shared_lines = render_shared_infrastructure_lines(directory, is_zh=is_zh)

    rendered_text = ""
    wrote_truncated_mature = False
    for profile in build_brief_budget_profiles(len(selected_mature), len(resolved_items)):
        lines = render_brief_header_lines(
            goal,
            total_items=len(resolved_items),
            counts=counts,
            active_count=active_count,
            budget_line=budget_line,
            outcome=outcome,
            goal_max_chars=profile.goal_max_chars,
            is_zh=is_zh,
        )
        lines.extend(
            render_brief_catalog_lines(
                catalog_entries,
                limit=profile.catalog_limit,
                is_zh=is_zh,
            )
        )
        lines.extend(
            render_frontier_lineage_graph(
                resolved_items,
                ancestors_by_id=ancestors_by_id,
                pareto_ids=metrics.pareto_ids,
                leader_ids=valid_leader_ids,
                reference_leader_ids=reference_leader_ids,
                imported_snapshot_ids=imported_snapshot_ids,
                ranked_mature_ids=ranked_mature_ids,
                is_zh=is_zh,
                max_tree_lines=profile.graph_line_limit,
            )
        )
        mature_lines, wrote_truncated_mature = render_brief_mature_lines(
            selected_mature,
            pool=pool,
            directory=directory,
            metrics=metrics,
            footprints=mature_footprints,
            profile=profile,
            is_zh=is_zh,
        )
        lines.extend(mature_lines)
        lines.extend(
            render_brief_active_lines(
                active_items,
                clean_focuses,
                lookahead_ids=lookahead_ids,
                directory=directory,
                profile=profile,
                is_zh=is_zh,
            )
        )
        lines.extend(
            render_brief_settled_lines(
                settled_items,
                pool=pool,
                directory=directory,
                valid_leader_ids=valid_leader_ids,
                catalog_leader_ids=catalog_leader_ids,
                imported_snapshot_ids=imported_snapshot_ids,
                profile=profile,
                is_zh=is_zh,
            )
        )
        if synthesis_lines and profile.include_synthesis:
            lines.extend(synthesis_lines)
        if mechanism_lines and profile.include_synthesis:
            lines.extend(mechanism_lines)
        if shared_lines:
            if profile.include_shared:
                lines.extend(shared_lines)
            else:
                lines.append(
                    "（共享工具与脚手架索引详见 `shared/`。）"
                    if is_zh
                    else "(Shared infrastructure index omitted to stay compact; inspect `shared/` directly.)"
                )
                lines.append("")
        lines.extend(
            render_knowledge_index_lines(
                resolved_kb,
                session_directory=directory,
                is_zh=is_zh,
                max_entries=profile.kb_limit,
            )
        )
        rendered_text = "\n".join(lines).rstrip() + "\n"
        if len(rendered_text.encode("utf-8")) <= MAX_FRONTIER_BRIEF_BYTES:
            break

    if len(rendered_text.encode("utf-8")) > MAX_FRONTIER_BRIEF_BYTES:
        if selected_mature:
            wrote_truncated_mature = True
        rendered_text = trim_brief_to_byte_budget(
            rendered_text,
            is_zh=is_zh,
            has_mature=bool(selected_mature),
        )

    mature_archive_path = pool.directory / MATURE_ARCHIVE_FILENAME
    if selected_mature and wrote_truncated_mature:
        archive_lines = [
            f"# 完整成熟节点归档（共 {len(selected_mature)} 个）"
            if is_zh
            else f"# Complete Mature Node Archive ({len(selected_mature)} total)",
            "",
            *(
                format_mature_node_bullet(
                    item,
                    pool=pool,
                    directory=directory,
                    metrics=metrics,
                    footprints=mature_footprints,
                    max_metrics_chars=180,
                    max_desc_chars=180,
                    is_zh=is_zh,
                )
                for item in selected_mature
            ),
            "",
        ]
        write_private_text(mature_archive_path, "\n".join(archive_lines))
    else:
        mature_archive_path.unlink(missing_ok=True)

    write_private_text(brief_path, rendered_text)
    return brief_path


def rank_mature_frontier_nodes(
    items: Sequence[ExplorationItem],
    *,
    metrics: FrontierMetricSummary | None = None,
    include_baseline: bool = False,
    rel_tol: float = PARSIMONY_METRIC_REL_TOL,
    footprint_cache: dict[str, tuple[int, str, int] | None] | None = None,
) -> list[ExplorationItem]:
    """Rank `mature` frontier nodes: primary metric gain strictly first, code parsimony on equivalence ties.

    Called by `write_frontier_brief` and `workflows.task.default.explorer_driver`. Never sacrifices
    genuine primary metric gain outside `rel_tol`; when two `mature` nodes fall within the same
    `<= rel_tol` equivalence cluster against their cluster anchor, prefers smaller workspace code
    footprint (`total_lines`, `max_file_lines`), fewer spawned children, and earlier `num_id`.
    """
    item_list = list(items)
    resolved_metrics = metrics if metrics is not None else summarize_frontier_metrics(item_list)
    mature_non_base = [
        it
        for it in item_list
        if it.status == "mature"
        and it.exploration_id is not None
        and it.exploration_id != BASELINE_ID
    ]
    baseline_mature = [
        it for it in item_list if it.status == "mature" and it.exploration_id == BASELINE_ID
    ]
    if not mature_non_base:
        return list(baseline_mature) if include_baseline else []

    spawned_children_by_id: Counter[str] = Counter()
    for candidate in item_list:
        if candidate.status == "rejected":
            continue
        for parent_id in dict.fromkeys(candidate.parent_exploration_ids):
            spawned_children_by_id[parent_id] += 1

    local_fp = footprint_cache if footprint_cache is not None else {}
    for it in mature_non_base:
        eid = it.exploration_id or ""
        if eid not in local_fp:
            local_fp[eid] = summarize_item_code_footprint(it)

    def raw_metric_priority(
        it: ExplorationItem,
    ) -> tuple[int, int, int, int, float, float, float, float]:
        tier, gains, oriented = node_equivalence_tier(it, resolved_metrics)
        fallback_score = 0.0 if tier[1] else float("-inf")
        oriented_vals = list(oriented.values())
        mean_g = sum(gains) / len(gains) if gains else fallback_score
        min_g = min(gains) if gains else fallback_score
        max_g = max(gains) if gains else fallback_score
        oriented_mean = sum(oriented_vals) / len(oriented_vals) if oriented_vals else fallback_score
        return (*tier, mean_g, min_g, max_g, oriented_mean)

    metric_ordered = sorted(mature_non_base, key=raw_metric_priority, reverse=True)
    cluster_by_id: dict[str, int] = {}
    current_cluster = 0
    cluster_anchor = metric_ordered[0]
    for it in metric_ordered:
        eid = it.exploration_id or ""
        if it is not cluster_anchor and not are_nodes_within_metric_equivalence(
            cluster_anchor,
            it,
            metrics=resolved_metrics,
            rel_tol=rel_tol,
        ):
            current_cluster += 1
            cluster_anchor = it
        cluster_by_id[eid] = current_cluster

    def parsimonious_cluster_key(it: ExplorationItem) -> tuple[int, int, int, int, int]:
        eid = it.exploration_id or ""
        fp_summary = local_fp.get(eid)
        total_lines = fp_summary[0] if fp_summary is not None else sys.maxsize
        max_file_lines = fp_summary[2] if fp_summary is not None else sys.maxsize
        num_id = int(eid) if eid.isdecimal() else sys.maxsize
        return (
            cluster_by_id[eid],
            total_lines,
            max_file_lines,
            spawned_children_by_id.get(eid, 0),
            num_id,
        )

    ranked_non_base = sorted(metric_ordered, key=parsimonious_cluster_key)
    return [*ranked_non_base, *baseline_mature] if include_baseline else ranked_non_base


def summarize_item_code_footprint(
    item: ExplorationItem,
) -> tuple[int, str, int] | None:
    """Return `(total_lines, largest_file_relpath, largest_file_lines)` when a live checkout exists."""
    if not is_populated_checkout_directory(item.code_workspace_path):
        return None
    assert item.code_workspace_path is not None
    fp = collect_workspace_code_footprint(Path(item.code_workspace_path))
    raw_files = fp.get("source_files")
    raw_total = fp.get("total_lines")
    if not isinstance(raw_files, int) or raw_files <= 0 or not isinstance(raw_total, int):
        return None
    raw_top = fp.get("top_largest_files")
    if isinstance(raw_top, list) and raw_top:
        max_name, max_lines = raw_top[0]
        return (raw_total, str(max_name), int(max_lines))
    return (raw_total, "", 0)


# ---------------------------------------------------------------------------
# Progressive budget profiles and section formatters
# ---------------------------------------------------------------------------


def build_brief_budget_profiles(
    mature_count: int,
    total_items: int,
) -> tuple[BriefBudgetProfile, ...]:
    """Return progressive sizing tiers so `frontier_brief.md` stays within `MAX_FRONTIER_BRIEF_BYTES`."""
    truncated = mature_count > MAX_FRONTIER_MATURE_UNBOUNDED
    default_mature = MAX_FRONTIER_MATURE_CAPPED if truncated else mature_count
    default_settled = 6 if total_items > MAX_FRONTIER_GRAPH_NODES else MAX_FRONTIER_RECENT_SETTLED
    specs: tuple[
        tuple[int, int, int, int, int, int, int, int, int, bool, bool, int, int | None],
        ...,
    ] = (
        (
            MAX_FRONTIER_CATALOG_ITEMS,
            MAX_FRONTIER_GRAPH_LINES,
            default_mature,
            110 if truncated else 150,
            115 if truncated else 150,
            MAX_FRONTIER_ACTIVE_ITEMS,
            120,
            default_settled,
            160,
            True,
            True,
            MAX_FRONTIER_KNOWLEDGE_ENTRIES,
            None,
        ),
        (
            14,
            30,
            min(mature_count, MAX_FRONTIER_MATURE_CAPPED),
            100,
            105,
            8,
            90,
            5,
            110,
            True,
            True,
            4,
            None,
        ),
        (12, 22, min(mature_count, 10), 85, 95, 6, 80, 3, 90, False, False, 0, None),
        (8, 16, min(mature_count, 7), 70, 80, 4, 65, 2, 70, False, False, 0, 500),
        (5, 10, min(mature_count, 4), 55, 65, 2, 55, 0, 0, False, False, 0, 300),
    )
    return tuple(BriefBudgetProfile(*row) for row in specs)


def trim_brief_to_byte_budget(
    rendered_text: str,
    *,
    is_zh: bool,
    has_mature: bool,
) -> str:
    """Trim an oversized brief cleanly on line boundaries without leaving open ```text fences."""
    if is_zh:
        footer = (
            f"\n（完整前沿记录详见 `explorations/{MATURE_ARCHIVE_FILENAME}` 与 `explorations/lineage.sqlite3`。）\n"
            if has_mature
            else "\n（完整记录详见 `explorations/lineage.sqlite3`。）\n"
        )
    else:
        footer = (
            f"\n(Full frontier archived in `explorations/{MATURE_ARCHIVE_FILENAME}` and `explorations/lineage.sqlite3`.)\n"
            if has_mature
            else "\n(Query `explorations/lineage.sqlite3` for full history.)\n"
        )

    footer_bytes = len(footer.encode("utf-8"))
    max_body_bytes = max(256, MAX_FRONTIER_BRIEF_BYTES - footer_bytes)
    trimmed_lines: list[str] = []
    used_bytes = 0
    for line in rendered_text.splitlines():
        line_bytes = len((line + "\n").encode("utf-8"))
        if used_bytes + line_bytes > max_body_bytes:
            break
        trimmed_lines.append(line)
        used_bytes += line_bytes
    if trimmed_lines.count("```text") > trimmed_lines.count("```"):
        while trimmed_lines and trimmed_lines[-1] != "```text":
            trimmed_lines.pop()
        if trimmed_lines and trimmed_lines[-1] == "```text":
            trimmed_lines.pop()
    result = "\n".join(trimmed_lines).rstrip() + footer
    if len(result.encode("utf-8")) > MAX_FRONTIER_BRIEF_BYTES:
        head_budget = max(0, MAX_FRONTIER_BRIEF_BYTES - footer_bytes)
        result = (
            result.encode("utf-8")[:head_budget].decode("utf-8", errors="ignore").rstrip() + footer
        )
    return result


def render_brief_header_lines(
    goal: str,
    *,
    total_items: int,
    counts: Counter[ExplorationItemStatus],
    active_count: int,
    budget_line: str | None,
    outcome: str | None,
    goal_max_chars: int | None,
    is_zh: bool,
) -> list[str]:
    """Render localized title, goal, pool status counts, directory conventions, and budget line."""
    goal_text = (
        compact_report_cell(goal.strip(), max_chars=goal_max_chars)
        if goal_max_chars is not None
        else goal.strip()
    )
    title = "# 会话前沿简报" if is_zh else "# Session Frontier Brief"
    goal_line = f"目标：{goal_text}" if is_zh else f"Goal: {goal_text}"
    summary_line = (
        f"探索池汇总：共 {total_items} 个节点（成熟 {counts['mature']}、在途 {active_count}、"
        f"未采纳 {counts['retired']}、已驳回 {counts['rejected']}）"
        if is_zh
        else f"Pool summary: {total_items} total ({counts['mature']} mature, {active_count} active, "
        f"{counts['retired']} retired, {counts['rejected']} rejected)"
    )
    layout_line = (
        "目录约定：节点记录 `explorations/<id>-<slug>/record.md`、节点代码目录 `workspaces/<id>-<slug>/`、"
        "共享脚手架 `shared/`、分类知识库 `knowledge_base/`（直接用文件工具或 `git diff` 按需读取）。"
        if is_zh
        else "Directory layout: node records `explorations/<id>-<slug>/record.md`, node checkouts "
        "`workspaces/<id>-<slug>/`, shared tools `shared/`, knowledge base `knowledge_base/` "
        "(inspect directly via file tools or `git diff`)."
    )
    lines = [title, "", goal_line, summary_line, layout_line]
    if budget_line:
        lines.append(budget_line)
    if outcome:
        prefix = "当前状态：" if is_zh else "Outcome: "
        lines.append(f"{prefix}{compact_report_cell(outcome, max_chars=180)}")
    lines.append("")
    return lines


def render_brief_catalog_lines(
    catalog_entries: Sequence[CatalogMetricEntry],
    *,
    limit: int,
    is_zh: bool,
) -> list[str]:
    """Render canonical `#0` baseline vs strongest-node catalog lines."""
    if not catalog_entries:
        return []
    lines = ["## 核心指标进展" if is_zh else "## Metric Progress", ""]
    open_p, close_p = ("（", "）") if is_zh else (" (", ")")
    comma_sep = "，" if is_zh else ", "
    shown_catalog = catalog_entries[:limit]
    for entry in shown_catalog:
        unit = entry.unit
        streak = format_catalog_unbeaten_streak(
            entry.settled_since_best,
            entry.mature_since_best,
            is_zh=is_zh,
            style="brief",
        )
        base_val_unit = f"{entry.baseline_value} {unit}".strip()
        base_note = (
            f"{base_val_unit}{open_p}{entry.baseline_source}{close_p}"
            if entry.baseline_value is not None
            else ("待 #0 实验" if is_zh else "pending #0")
        )
        ref_clause = ""
        if entry.best_reference_value is not None and entry.best_reference_source is not None:
            ref_val = f"{entry.best_reference_value} {unit}".strip()
            ref_delta = (
                (
                    f"，较基线 {entry.best_reference_vs_baseline}"
                    if is_zh
                    else f", {entry.best_reference_vs_baseline} vs baseline"
                )
                if entry.best_reference_vs_baseline
                else ""
            )
            ref_prefix = "；另有快筛待全量转正 " if is_zh else "; unverified reference "
            ref_clause = (
                f"{ref_prefix}{ref_val}{open_p}{entry.best_reference_source}{ref_delta}{close_p}"
            )
        if entry.best_value is not None and entry.best_source is not None:
            best_val = f"{entry.best_value} {unit}".strip()
            delta_clause = (
                (
                    f"，较基线 {entry.best_vs_baseline}"
                    if is_zh
                    else f", {entry.best_vs_baseline} vs baseline"
                )
                if entry.best_vs_baseline
                else ""
            )
            streak_clause = f"{comma_sep}{streak}" if streak else ""
            best_note = (
                f"{best_val}{open_p}{entry.best_source}{delta_clause}{streak_clause}{close_p}"
                + ref_clause
            )
        else:
            best_note = ("暂无有效实验结果" if is_zh else "no valid run yet") + ref_clause

        ext_clauses = format_catalog_external_anchor_clauses(entry, is_zh=is_zh)
        ext_suffix = f" | {' | '.join(ext_clauses)}" if ext_clauses else ""
        if is_zh:
            dir_note = "越高越好" if entry.direction == "higher" else "越低越好"
            lines.append(
                f"- `{entry.condition} / {entry.metric}`（{unit}，{dir_note}）："
                f"初始基线 {base_note} | 当前最强 {best_note}{ext_suffix}"
            )
        else:
            lines.append(
                f"- `{entry.condition} / {entry.metric}` ({unit}, {entry.direction} is better): "
                f"Baseline {base_note} | Strongest {best_note}{ext_suffix}"
            )
    if len(catalog_entries) > len(shown_catalog):
        omitted_metrics = len(catalog_entries) - len(shown_catalog)
        lines.append(
            f"- （其余 {omitted_metrics} 项指标已折叠，完整结果详见 `report.md` 与 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({omitted_metrics} more metrics omitted; see `report.md` and `explorations/lineage.sqlite3`.)"
        )
    lines.append("")
    return lines


def render_brief_mature_lines(
    selected_mature: Sequence[ExplorationItem],
    *,
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    footprints: dict[str, tuple[int, str, int] | None],
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> tuple[list[str], bool]:
    """Render ranked `Mature Nodes` bullets and report whether excess nodes were truncated."""
    truncated = len(selected_mature) > profile.mature_limit
    if not selected_mature:
        return [], False
    displayed = selected_mature[: profile.mature_limit]
    if truncated:
        heading = (
            f"## 成熟节点（精选 {len(displayed)} / {len(selected_mature)} 个）"
            if is_zh
            else f"## Mature Nodes (top {len(displayed)} of {len(selected_mature)})"
        )
    else:
        heading = (
            f"## 成熟节点（全量 {len(selected_mature)} 个）"
            if is_zh
            else f"## Mature Nodes ({len(selected_mature)} total)"
        )
    lines = [
        heading,
        "",
        *(
            format_mature_node_bullet(
                item,
                pool=pool,
                directory=directory,
                metrics=metrics,
                footprints=footprints,
                max_metrics_chars=profile.mature_metrics_chars,
                max_desc_chars=profile.mature_desc_chars,
                is_zh=is_zh,
            )
            for item in displayed
        ),
    ]
    if truncated:
        omitted = len(selected_mature) - len(displayed)
        lines.append(
            f"- （其余 {omitted} 个成熟节点已归档至 `explorations/{MATURE_ARCHIVE_FILENAME}`，完整记录见 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({omitted} more mature nodes archived in `explorations/{MATURE_ARCHIVE_FILENAME}`; query `explorations/lineage.sqlite3` for full history.)"
        )
    lines.append("")
    return lines, truncated


def render_brief_active_lines(
    active_items: Sequence[ExplorationItem],
    clean_focuses: Sequence[str],
    *,
    lookahead_ids: frozenset[str],
    directory: Path,
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render `Live In-Flight Branches` and active direction-selection focuses."""
    if not active_items and not clean_focuses:
        return []
    lines = ["## 在途活跃分支" if is_zh else "## Live In-Flight Branches", ""]
    shown_active = active_items[-profile.active_limit :] if profile.active_limit > 0 else ()
    for item in shown_active:
        eid = item.exploration_id or ""
        parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
        owner = item.explorer_name or item.workgroup_name or "unassigned"
        lookahead_note = ""
        if item.prior_stage_evaluations and is_populated_checkout_directory(
            item.code_workspace_path
        ):
            assert item.code_workspace_path is not None
            latest_stage = item.prior_stage_evaluations[-1]
            measured_stage_vals = [
                f"{m.condition}/{m.metric}={m.value:g} {m.unit}".strip()
                for m in latest_stage.measurements
                if m.value is not None
            ]
            stage_vals = "; ".join(measured_stage_vals[:3])
            rel_ws = relative_posix_path(Path(item.code_workspace_path), directory)
            if eid in lookahead_ids:
                lookahead_lbl = (
                    f"阶段{latest_stage.stage}已筛查可前瞻分支"
                    if is_zh
                    else f"lookahead stage {latest_stage.stage}"
                )
                val_clause = f": {stage_vals}" if stage_vals else ""
                lookahead_note = f" [{lookahead_lbl}{val_clause} | code: `{rel_ws}`]"
            elif stage_vals:
                stage_lbl = f"阶段{latest_stage.stage}" if is_zh else f"stage {latest_stage.stage}"
                lookahead_note = f" [{stage_lbl}: {stage_vals}]"
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {owner}, {parent_lbl}){lookahead_note}: "
            f"{compact_report_cell(item.description, max_chars=profile.active_desc_chars)}"
        )
    if len(active_items) > len(shown_active):
        omitted_active = len(active_items) - len(shown_active)
        lines.append(
            f"- （其余 {omitted_active} 个在途分支详见 `explorations/lineage.sqlite3`。）"
            if is_zh
            else f"- ({omitted_active} earlier active branches omitted; see `explorations/lineage.sqlite3`.)"
        )
    focus_tag = "选方向调研中" if is_zh else "selecting direction"
    for focus_entry in clean_focuses[:6]:
        lines.append(f"- [{focus_tag}] {compact_report_cell(focus_entry, max_chars=160)}")
    lines.append("")
    return lines


def render_brief_settled_lines(
    settled_items: Sequence[ExplorationItem],
    *,
    pool: ExplorationPool,
    directory: Path,
    valid_leader_ids: frozenset[str],
    catalog_leader_ids: frozenset[str],
    imported_snapshot_ids: frozenset[str],
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render bounded `Recent Retired / Rejected Attempts` with pinned metric leaders."""
    if not settled_items:
        return []
    if profile.settled_limit <= 0:
        return [
            (
                f"（共 {len(settled_items)} 个结项/驳回分支已折叠，详见 `report.md` 与 `explorations/lineage.sqlite3`。）"
                if is_zh
                else f"({len(settled_items)} retired/rejected branches omitted; see `report.md` and `explorations/lineage.sqlite3`.)"
            ),
            "",
        ]

    recent_settled = settled_items[-profile.settled_limit :]
    recent_ids = {item.exploration_id for item in recent_settled}
    pinned_leaders = [
        item
        for item in settled_items
        if (
            item.exploration_id in catalog_leader_ids
            or item.exploration_id in imported_snapshot_ids
        )
        and item.exploration_id not in recent_ids
    ][-MAX_FRONTIER_PINNED_LEADERS:]
    displayed_settled = [*pinned_leaders, *recent_settled]

    lines = [
        (
            f"## 最近结项与驳回分支（显示 {len(displayed_settled)} / {len(settled_items)}）"
            if is_zh
            else f"## Recent Retired / Rejected Attempts (showing {len(displayed_settled)} of {len(settled_items)})"
        ),
        "",
    ]
    for item in reversed(displayed_settled):
        eid = item.exploration_id or ""
        parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
        rel_rec = format_relative_record_path(pool, directory, eid, item.name)
        code_hint = format_workspace_or_patch_hint(pool, directory, item)
        leader_badge = ""
        if eid in catalog_leader_ids:
            leader_tag = (
                ("单项最强纪录" if is_zh else "metric leader")
                if eid in valid_leader_ids
                else ("快筛领先待转正" if is_zh else "reference leader (needs valid)")
            )
            leader_badge = f" [{leader_tag} | record: `{rel_rec}`{code_hint}]"
        elif eid in imported_snapshot_ids:
            snap_tag = (
                f"导入只读快照 ({item.reused_from})"
                if is_zh
                else f"imported snapshot ({item.reused_from})"
            )
            leader_badge = f" [{snap_tag} | record: `{rel_rec}`{code_hint}]"
        elif item.status == "retired" and not item.measurements and item.checker_name is None:
            unverified_tag = "未复核单方退役" if is_zh else "unverified self-retirement"
            leader_badge = (
                f" [{unverified_tag} | record: `{rel_rec}`{code_hint}]"
                if code_hint
                else f" [{unverified_tag}]"
            )
        elif item.status == "retired" and code_hint:
            leader_badge = f" [record: `{rel_rec}`{code_hint}]"
        note = (
            item.experiment_summary
            or item.analysis_summary
            or item.branch_stop_reason
            or item.description
        )
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {parent_lbl}){leader_badge}: "
            f"{compact_report_cell(note, max_chars=profile.settled_note_chars)}"
        )
    if len(settled_items) > len(displayed_settled):
        omitted = len(settled_items) - len(displayed_settled)
        lines.append(
            f"- （其余 {omitted} 个较早结项节点已折叠；可按目录约定查看 `explorations/<id>-<slug>/record.md` 或 `report.md`。）"
            if is_zh
            else f"- ({omitted} older settled nodes omitted; inspect `explorations/<id>-<slug>/record.md` or `report.md` on demand.)"
        )
    lines.append("")
    return lines


def format_mature_node_bullet(
    item: ExplorationItem,
    *,
    pool: ExplorationPool,
    directory: Path,
    metrics: FrontierMetricSummary,
    footprints: dict[str, tuple[int, str, int] | None],
    max_metrics_chars: int,
    max_desc_chars: int,
    is_zh: bool,
) -> str:
    """Format one ranked `mature` bullet with badges, metrics, record path, and LOC footprint."""
    eid = item.exploration_id or ""
    parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
    badges: list[str] = []
    if eid in metrics.pareto_ids:
        badges.append("Pareto")
    if item.adopted_conditions:
        badges.append(
            f"已采纳: {', '.join(item.adopted_conditions)}"
            if is_zh
            else f"adopted: {', '.join(item.adopted_conditions)}"
        )
    elif is_foundation_milestone(item):
        badges.append("里程碑" if is_zh else "milestone")
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    metrics_text = format_mature_brief_metrics(eid, item=item, metrics=metrics, is_zh=is_zh)
    brief_desc = compact_report_cell(
        item.analysis_summary or item.description,
        max_chars=max_desc_chars,
    )
    rel_record = format_relative_record_path(pool, directory, eid, item.name)
    ws_label = format_workspace_or_patch_hint(
        pool,
        directory,
        item,
        footprint=footprints.get(eid),
    )
    return (
        f"- `#{eid}` {item.name} ({parent_lbl}){badge_str}: "
        f"{compact_report_cell(metrics_text, max_chars=max_metrics_chars)}; {brief_desc} "
        f"[record: `{rel_record}`{ws_label}]"
    )


def format_parent_clause(parent_ids: Sequence[str], *, is_zh: bool) -> str:
    """Format localized `parents: #0, #1` or `root` attribution for brief bullets."""
    parents = ", ".join(f"#{pid}" for pid in parent_ids) or ("根节点" if is_zh else "root")
    return f"{'父节点' if is_zh else 'parents'}: {parents}"


def format_relative_record_path(
    pool: ExplorationPool,
    session_directory: Path,
    exploration_id: str,
    name: str,
) -> str:
    """Return relative POSIX path to `<session>/explorations/<id>-<slug>/record.md`."""
    return (
        pool.item_directory(exploration_id, name).relative_to(session_directory)
        / EXPLORATION_RECORD_FILENAME
    ).as_posix()


def format_workspace_or_patch_hint(
    pool: ExplorationPool,
    session_directory: Path,
    item: ExplorationItem,
    *,
    footprint: tuple[int, str, int] | None = None,
) -> str:
    """Format ` | code: ...` (with optional LOC clause) or ` | patch: ...` for `item`."""
    eid = item.exploration_id or ""
    if is_populated_checkout_directory(item.code_workspace_path):
        assert item.code_workspace_path is not None
        rel_ws = relative_posix_path(Path(item.code_workspace_path), session_directory)
        if footprint is not None:
            tot_l, max_f, max_l = footprint
            max_clause = f", max: `{max_f}` {max_l}L" if max_f else ""
            return f" | code: `{rel_ws}` | LOC: {tot_l}L{max_clause}"
        return f" | code: `{rel_ws}`"
    patch_path = pool.item_directory(eid, item.name) / "workspace.patch"
    if patch_path.is_file():
        return f" | patch: `{relative_posix_path(patch_path, session_directory)}`"
    return ""


def relative_posix_path(path: Path, base_directory: Path) -> str:
    """Return `path` relative to `base_directory` as POSIX text when nested, else full POSIX path."""
    return (
        path.relative_to(base_directory).as_posix()
        if path.is_relative_to(base_directory)
        else path.as_posix()
    )


# ---------------------------------------------------------------------------
# Metric equivalence, Pareto frontier summary, and ASCII lineage DAG
# ---------------------------------------------------------------------------


def node_equivalence_tier(
    item: ExplorationItem,
    metrics: FrontierMetricSummary,
) -> tuple[tuple[int, int, int, int], list[float], dict[ComparisonKey, float]]:
    """Return `((is_frontier, is_foundation, no_regression, coverage), gains, oriented)`."""
    eid = item.exploration_id or ""
    summary = metrics.by_node.get(eid)
    oriented = summary.oriented if summary is not None else {}
    gains = [g for g, _ in summary.gains] if summary is not None else []
    tier = (
        int(eid in metrics.pareto_ids or bool(item.adopted_conditions)),
        int(is_foundation_milestone(item)),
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
    """Return True when `anchor` and `candidate` sit in the same `<= rel_tol` metric equivalence cluster."""
    a_tier, a_gains, a_vec = node_equivalence_tier(anchor, metrics)
    c_tier, c_gains, c_vec = node_equivalence_tier(candidate, metrics)
    if a_tier != c_tier:
        return False

    if a_vec or c_vec:
        if set(a_vec) != set(c_vec):
            return False
        for key, a_val in a_vec.items():
            c_val = c_vec[key]
            scale = max(1.0, abs(a_val), abs(c_val))
            if abs(a_val - c_val) > rel_tol * scale:
                return False
        return True

    if a_gains or c_gains:
        if len(a_gains) != len(c_gains):
            return False
        pct_tol = rel_tol * 100.0
        a_mean = sum(a_gains) / len(a_gains)
        c_mean = sum(c_gains) / len(c_gains)
        return (
            abs(a_mean - c_mean) <= pct_tol
            and abs(min(a_gains) - min(c_gains)) <= pct_tol
            and abs(max(a_gains) - max(c_gains)) <= pct_tol
        )
    return True


def is_foundation_milestone(item: ExplorationItem) -> bool:
    """Return True when a non-baseline `mature` node banks a non-metric foundation milestone."""
    return (
        item.status == "mature"
        and item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and not item.adopted_conditions
        and not any(m.status == "valid" for m in item.measurements)
    )


def summarize_frontier_metrics(items: list[ExplorationItem]) -> FrontierMetricSummary:
    """Summarize per-node comparable gains and non-dominated Pareto IDs across `items`.

    Called once per snapshot. Deduplicates valid observations per `(exploration_id, ComparisonKey)`
    and guards extra-key Pareto dominance against baseline `#0` regressions so partial-coverage
    specialists are never dominated by regressed wider sweeps.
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
    status_by_id = {
        item.exploration_id: item.status for item in items if item.exploration_id is not None
    }
    for key, obs_list in sorted(comparable.items()):
        condition, metric, unit, direction = key
        base = baselines_by_key.get(key)
        best_obs = None
        best_oriented: float | None = None
        for obs in obs_list:
            if obs.measurement.status != "valid" or obs.measurement.value is None:
                continue
            oriented_val = (
                obs.measurement.value if direction == "higher" else -obs.measurement.value
            )
            if best_obs is None or best_oriented is None or oriented_val > best_oriented:
                best_obs = obs
                best_oriented = oriented_val
            elif (
                oriented_val == best_oriented
                and status_by_id.get(obs.exploration_id) == "mature"
                and status_by_id.get(best_obs.exploration_id) != "mature"
            ):
                best_obs = obs

        best_id = best_obs.exploration_id if best_obs is not None else None
        best_val = best_obs.measurement.value if best_obs is not None else None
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
            vs_best = (
                relative_improvement_percent(obs.measurement, best_val)
                if obs.exploration_id != BASELINE_ID and best_val is not None
                else None
            )
            annotations: list[str] = []
            if gain is not None:
                annotations.append(format_improvement_percent(gain))
            if obs.exploration_id != BASELINE_ID and best_id is not None:
                if obs.exploration_id == best_id or (vs_best is not None and abs(vs_best) < 0.005):
                    annotations.append("★best")
                elif vs_best is not None:
                    annotations.append(f"vs #{best_id} {format_improvement_percent(vs_best)}")
            gain_str = f" ({', '.join(annotations)})" if annotations else ""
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
            selected = [ordered[0][1], ordered[len(ordered) // 2][1], ordered[-1][1]]
        return prefix + "; ".join(selected)
    clauses = node_metrics.headlines if node_metrics is not None else ()
    if clauses:
        return "; ".join(clauses[:3])
    return (
        item.experiment_summary
        or item.analysis_summary
        or ("非指标型里程碑" if is_zh else "unmeasured milestone")
    )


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
    """Render a compact, depth-folded ASCII exploration DAG for `explorations/frontier_brief.md`.

    Graph construction flow:
        seed `{#0} | mature | active | leaders` --> expand transitive `ancestors_by_id`
            --> prune excess non-frontier mature leaves when `backbone > MAX_FRONTIER_GRAPH_NODES`
            --> fold non-backbone terminal `retired` / `rejected` / pruned `mature` leaves onto parents
            --> attach each backbone node under its primary cycle-free backbone parent
            --> depth-fold interior linear chains (`>= MIN_FOLDED_CHAIN_INTERIOR`) into 1 summary line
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
        and (
            item.status == "mature"
            or item.status in ACTIVE_EXPLORATION_STATUSES
            or (
                item.status == "retired"
                and (
                    item.exploration_id in leader_ids
                    or item.exploration_id in reference_leader_ids
                    or item.exploration_id in imported_snapshot_ids
                )
            )
        )
    }
    if BASELINE_ID in items_by_id:
        seed_ids.add(BASELINE_ID)
    if not seed_ids:
        return []

    full_backbone_ids = set(seed_ids)
    for sid in seed_ids:
        full_backbone_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)

    backbone_ids = set(full_backbone_ids)
    if len(full_backbone_ids) > MAX_FRONTIER_GRAPH_NODES:
        core_seeds: list[str] = []
        if BASELINE_ID in items_by_id:
            core_seeds.append(BASELINE_ID)
        for sid in sorted(pareto_ids | set(leader_ids) | set(reference_leader_ids)):
            if sid in items_by_id and sid not in core_seeds:
                core_seeds.append(sid)
        secondary_seeds: list[str] = []
        active_recent = [
            item.exploration_id
            for item in items_in_order
            if item.exploration_id is not None and item.status in ACTIVE_EXPLORATION_STATUSES
        ][-MAX_FRONTIER_ACTIVE_ITEMS:]
        for sid in [*active_recent, *ranked_mature_ids]:
            if sid in items_by_id and sid not in core_seeds and sid not in secondary_seeds:
                secondary_seeds.append(sid)
        kept_ids: set[str] = set(core_seeds)
        for sid in core_seeds:
            kept_ids.update(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)
        if len(kept_ids) < MAX_FRONTIER_GRAPH_NODES:
            for sid in secondary_seeds:
                if sid in kept_ids:
                    continue
                extra = {sid, *(aid for aid in ancestors_by_id.get(sid, ()) if aid in items_by_id)}
                if len(kept_ids | extra) > MAX_FRONTIER_GRAPH_NODES:
                    continue
                kept_ids.update(extra)
                if len(kept_ids) >= MAX_FRONTIER_GRAPH_NODES:
                    break
        backbone_ids = kept_ids

    # Stage: fold non-backbone terminal `retired`/`rejected` and pruned `mature` leaves onto parents.
    folded_retired_by_parent: Counter[str] = Counter()
    folded_rejected_by_parent: Counter[str] = Counter()
    folded_mature_by_parent: Counter[str] = Counter()
    for item in items_in_order:
        eid = item.exploration_id
        if eid is None or eid in backbone_ids:
            continue
        for pid in dict.fromkeys(item.parent_exploration_ids):
            if item.status == "retired":
                folded_retired_by_parent[pid] += 1
            elif item.status == "rejected":
                folded_rejected_by_parent[pid] += 1
            elif item.status == "mature":
                folded_mature_by_parent[pid] += 1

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
            merge_expr = " ".join(f"#{p}" for p in parents)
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
            elif is_foundation_milestone(node):
                tags.append("里程碑" if is_zh else "milestone")
        elif node.status in ACTIVE_EXPLORATION_STATUSES:
            tags.append(node.status)
            if owner_tag := (node.explorer_name or node.workgroup_name):
                tags.append(owner_tag)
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

        if merged_into_mature.get(nid):
            targets = ", ".join(merged_into_mature[nid][:4])
            tags.append(f"已合入 {targets}" if is_zh else f"merged into {targets}")
        if merging_into_active.get(nid):
            targets = ", ".join(merging_into_active[nid][:4])
            tags.append(f"合流中 {targets}" if is_zh else f"merging in {targets}")

        folded_text = format_folded_leaf_counts(
            folded_mature_by_parent.get(nid, 0),
            folded_retired_by_parent.get(nid, 0),
            folded_rejected_by_parent.get(nid, 0),
            is_zh=is_zh,
        )
        folded_suffix = f" ({folded_text})" if folded_text else ""
        clean_name = compact_report_cell(node.name, max_chars=48)
        return f"#{nid} {clean_name}{origin} [{', '.join(tags)}]{folded_suffix}"

    def is_foldable_interior_node(node: ExplorationItem, visited_ids: set[str]) -> bool:
        nid = node.exploration_id
        if nid is None or nid in visited_ids or nid == BASELINE_ID:
            return False
        if (
            nid in pareto_ids
            or nid in leader_ids
            or nid in reference_leader_ids
            or node.status in ACTIVE_EXPLORATION_STATUSES
            or len(dict.fromkeys(node.parent_exploration_ids)) >= 2
            or bool(merged_into_mature.get(nid))
            or bool(merging_into_active.get(nid))
        ):
            return False
        unvisited_children = [
            ch for ch in children_by_parent.get(nid, ()) if ch.exploration_id not in visited_ids
        ]
        return len(unvisited_children) == 1

    def push_children(items_to_push: Sequence[ExplorationItem], base_prefix: str) -> None:
        for idx in range(len(items_to_push) - 1, -1, -1):
            is_last = idx == len(items_to_push) - 1
            next_connector = "└── " if is_last else "├── "
            next_child_prefix = f"{base_prefix}{'    ' if is_last else '│   '}"
            stack.append((items_to_push[idx], base_prefix, next_connector, next_child_prefix))

    # Stage: emit the primary-parent forest iteratively, collapsing long interior linear chains.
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
            if len(children) == 1 and is_foldable_interior_node(children[0], visited):
                chain: list[ExplorationItem] = []
                cursor = children[0]
                seen_in_chain: set[str] = set()
                while is_foldable_interior_node(cursor, visited) and (
                    cursor.exploration_id is not None and cursor.exploration_id not in seen_in_chain
                ):
                    chain.append(cursor)
                    seen_in_chain.add(cursor.exploration_id)
                    next_candidates = [
                        ch
                        for ch in children_by_parent.get(cursor.exploration_id, ())
                        if ch.exploration_id not in visited
                        and ch.exploration_id not in seen_in_chain
                    ]
                    if len(next_candidates) != 1:
                        break
                    cursor = next_candidates[0]
                if len(chain) >= MIN_FOLDED_CHAIN_INTERIOR:
                    for skipped in chain:
                        if skipped.exploration_id is not None:
                            visited.add(skipped.exploration_id)
                    chain_ids = [s.exploration_id for s in chain if s.exploration_id is not None]
                    extra_text = format_folded_leaf_counts(
                        sum(folded_mature_by_parent.get(cid, 0) for cid in chain_ids),
                        sum(folded_retired_by_parent.get(cid, 0) for cid in chain_ids),
                        sum(folded_rejected_by_parent.get(cid, 0) for cid in chain_ids),
                        is_zh=is_zh,
                    )
                    extra_clause = f", {extra_text}" if extra_text else ""
                    fold_label = (
                        f"...（折叠 {len(chain)} 个中间节点：#{chain_ids[0]} -> ... -> #{chain_ids[-1]}{extra_clause}）"
                        if is_zh
                        else f"... ({len(chain)} intermediate nodes: #{chain_ids[0]} -> ... -> #{chain_ids[-1]}{extra_clause})"
                    )
                    tree_lines.append(f"{child_prefix}└── {fold_label}")
                    tail_next = [
                        ch
                        for ch in children_by_parent.get(chain_ids[-1], ())
                        if ch.exploration_id not in visited
                    ]
                    push_children(tail_next, f"{child_prefix}    ")
                    continue

            push_children(children, child_prefix)

    if len(tree_lines) > max_tree_lines:
        omitted_lines = len(tree_lines) - max(1, max_tree_lines - 1)
        tree_lines = [
            *tree_lines[: max(1, max_tree_lines - 1)],
            (
                f"...（另有 {omitted_lines} 行探索图已折叠，详见 explorations/lineage.sqlite3）"
                if is_zh
                else f"... (+{omitted_lines} more graph lines omitted; query explorations/lineage.sqlite3)"
            ),
        ]

    return [
        "## 探索图" if is_zh else "## Exploration Graph",
        "",
        "```text",
        *tree_lines,
        "```",
        "",
    ]


def format_folded_leaf_counts(
    mature_count: int,
    retired_count: int,
    rejected_count: int,
    *,
    is_zh: bool,
) -> str:
    """Format folded non-backbone leaf counts (`+N mature, +M retired, +K rejected`)."""
    parts: list[str] = []
    if mature_count:
        parts.append(f"+{mature_count} 个成熟" if is_zh else f"+{mature_count} mature")
    if retired_count:
        parts.append(f"+{retired_count} 未采纳" if is_zh else f"+{retired_count} retired")
    if rejected_count:
        parts.append(f"+{rejected_count} 已驳回" if is_zh else f"+{rejected_count} rejected")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Budget status, synthesis guidance, mechanism families, shared & KB indices
# ---------------------------------------------------------------------------


def format_budget_brief_line(
    session_directory: Path,
    *,
    pool: ExplorationPool,
    usage: SessionUsageSummary | None,
    is_zh: bool,
) -> str | None:
    """Format remaining time, token, USD, and per-harness budgets concisely when configured."""
    budgets = read_task_budgets(session_directory)
    if budgets is None or not budgets.has_any:
        return None
    elapsed_seconds = (
        usage.active_seconds
        if usage is not None and usage.active_seconds is not None
        else (pool.sample_elapsed_seconds() or 0.0)
    )
    total_usage = usage.total if usage is not None else None
    partial_cost = bool(usage and usage.unpriced_models) or (
        total_usage is not None and total_usage.unpriced_tokens > 0
    )
    clauses: list[str] = []
    if budgets.time_budget is not None:
        remaining_seconds = max(0, round(budgets.time_budget - elapsed_seconds))
        clauses.append(
            f"时长剩余 {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
            if is_zh
            else f"time remaining {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
        )
    clauses.extend(
        format_token_and_cost_budget_clauses(
            budgets.token_budget,
            budgets.cost_budget,
            used_tokens=total_usage.total_tokens if total_usage is not None else 0,
            used_cost_usd=total_usage.cost_usd if total_usage is not None else 0.0,
            has_cost=total_usage is not None and total_usage.has_cost,
            partial_cost=partial_cost,
            is_zh=is_zh,
        )
    )
    by_harness = normalize_harness_usage_map(usage.by_harness) if usage is not None else {}
    for harness_key, spec in budgets.harness_budgets.items():
        harness_usage = by_harness.get(harness_key)
        harness_parts = format_token_and_cost_budget_clauses(
            spec.token_budget,
            spec.cost_budget,
            used_tokens=harness_usage.total_tokens if harness_usage is not None else 0,
            used_cost_usd=harness_usage.cost_usd if harness_usage is not None else 0.0,
            has_cost=harness_usage is not None and harness_usage.has_cost,
            partial_cost=harness_usage is not None and harness_usage.unpriced_tokens > 0,
            is_zh=is_zh,
        )
        if harness_parts:
            separator = "、" if is_zh else ", "
            clauses.append(f"{harness_key}: {separator.join(harness_parts)}")
    if not clauses:
        return None
    return ("预算余量：" if is_zh else "Budget status: ") + " | ".join(clauses)


def format_token_and_cost_budget_clauses(
    token_budget: int | None,
    cost_budget: float | None,
    *,
    used_tokens: int,
    used_cost_usd: float,
    has_cost: bool,
    partial_cost: bool,
    is_zh: bool,
) -> list[str]:
    """Format token and USD cost budget remaining clauses for whole-task or per-harness specs."""
    parts: list[str] = []
    if token_budget is not None:
        remaining_tokens = max(0, token_budget - used_tokens)
        parts.append(
            f"Token 剩余 {format_token_count(remaining_tokens)} / {format_token_count(token_budget)}"
            if is_zh
            else f"tokens remaining {format_token_count(remaining_tokens)} / {format_token_count(token_budget)}"
        )
    if cost_budget is not None:
        parts.append(
            format_cost_budget_clause(
                compute_cost_budget_remaining(
                    cost_budget,
                    used_tokens=used_tokens,
                    used_cost_usd=used_cost_usd,
                    has_cost=has_cost,
                    partial_cost=partial_cost,
                ),
                is_zh=is_zh,
            )
        )
    return parts


def format_cost_budget_clause(cost_status: CostBudgetRemaining, *, is_zh: bool) -> str:
    """Format one whole-task or per-harness USD cost budget clause with honest unpriced bounds."""
    budget_label = format_usd(cost_status.budget_usd)
    if cost_status.remaining_usd is not None:
        remaining_label = format_usd(cost_status.remaining_usd)
        remaining_text = f"<={remaining_label}" if cost_status.partial else remaining_label
        return (
            f"费用剩余 {remaining_text} / {budget_label}"
            if is_zh
            else f"cost remaining {remaining_text} / {budget_label}"
        )
    return f"费用上限 {budget_label}" if is_zh else f"cost budget {budget_label}"


def render_synthesis_reference_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    mature_items: Sequence[ExplorationItem],
    leader_ids: AbstractSet[str] = frozenset(),
    reference_leader_ids: AbstractSet[str] = frozenset(),
    ancestors_by_id: dict[str, frozenset[str]],
    pool: ExplorationPool | None = None,
    is_zh: bool,
) -> list[str]:
    """Render advisory unmerged `mature` leaves and prior multi-parent synthesis outcomes."""
    mature_ancestors: set[str] = set()
    for item in mature_items:
        if item.exploration_id is None:
            continue
        for aid in ancestors_by_id.get(item.exploration_id, ()):
            if aid != BASELINE_ID:
                mature_ancestors.add(aid)

    unmerged_leaves = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and item.exploration_id not in mature_ancestors
        and (
            item.status == "mature"
            or (item.status == "retired" and item.exploration_id in leader_ids)
        )
    ]
    unpromoted_ref_leaders = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.exploration_id != BASELINE_ID
        and item.exploration_id not in mature_ancestors
        and item.status == "retired"
        and item.exploration_id in reference_leader_ids
    ]
    synthesis_attempts = [
        item
        for item in resolved_items
        if item.exploration_id is not None
        and item.status != "rejected"
        and len(item.parent_exploration_ids) >= 2
    ]
    if len(unmerged_leaves) < 2 and not unpromoted_ref_leaders and not synthesis_attempts:
        return []

    def leaf_source_tag(leaf: ExplorationItem) -> str:
        parts: list[str] = []
        if is_foundation_milestone(leaf):
            parts.append("里程碑" if is_zh else "milestone")
        if is_populated_checkout_directory(leaf.code_workspace_path):
            parts.append("代码可用" if is_zh else "live checkout")
        elif pool is not None and leaf.exploration_id is not None:
            from forersi.workflow_runtimes.git_lineage import resolve_node_snapshot_ref

            if resolve_node_snapshot_ref(pool, leaf.exploration_id) is not None:
                parts.append("Git 快照可重建" if is_zh else "git snapshot")
            else:
                patch_path = pool.item_directory(leaf.exploration_id, leaf.name) / "workspace.patch"
                if patch_path.is_file():
                    parts.append("仅补丁" if is_zh else "patch only")
                elif not is_foundation_milestone(leaf):
                    parts.append("无独立代码" if is_zh else "no checkout")
        return f", {', '.join(parts)}" if parts else ""

    out: list[str] = ["## 合流参考" if is_zh else "## Synthesis Reference", ""]
    if len(unmerged_leaves) >= 2:
        shown_leaves = unmerged_leaves[-MAX_FRONTIER_UNMERGED_LEAVES:]
        leaf_tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}{leaf_source_tag(it)})" for it in shown_leaves
        )
        if len(unmerged_leaves) > len(shown_leaves):
            extra_leaves = len(unmerged_leaves) - len(shown_leaves)
            leaf_tags += f" 等另 {extra_leaves} 个分支" if is_zh else f" (+{extra_leaves} more)"
        if is_zh:
            out.append(
                f"- 尚未合流的独立成熟分支：{leaf_tags}。若机制互补且便于集成可考虑合流（将选定的开发起点排在 `parent_exploration_ids` 第一位）；若路线互斥或不便合并无需强求。"
            )
        else:
            out.append(
                f"- Independent unmerged mature branches: {leaf_tags}. Consider synthesizing when "
                "complementary and clean to integrate (place the chosen starting checkout base first "
                "in `parent_exploration_ids`); skip when mutually exclusive or awkward to merge."
            )
    if unpromoted_ref_leaders:
        shown_refs = unpromoted_ref_leaders[-MAX_FRONTIER_REFERENCE_LEADERS:]
        ref_tags = ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in shown_refs)
        if len(unpromoted_ref_leaders) > len(shown_refs):
            extra_refs = len(unpromoted_ref_leaders) - len(shown_refs)
            ref_tags += f" 等另 {extra_refs} 个" if is_zh else f" (+{extra_refs} more)"
        if is_zh:
            out.append(
                f"- 快筛/单工况领先但尚未完成全量 `valid` 转正的分支：{ref_tags}。代码目录已保留，可直接派生修复兄弟工况并跑完整 `valid` 评测晋级 `mature`。"
            )
        else:
            out.append(
                f"- Unverified reference leaders awaiting full `valid` promotion: {ref_tags}. "
                "Checkouts are retained so branches can fork, repair sibling conditions, and run full `valid` evaluation into `mature`."
            )
    if synthesis_attempts:
        out.append(
            "- 已记录的多父合流尝试（首位为主父起点；含无净提升结案的组合，避免重复重测同一父集）："
            if is_zh
            else "- Recorded multi-parent synthesis attempts (first parent = primary base; including retired no-gain sets; avoid re-testing identical parent sets):"
        )
        for item in synthesis_attempts[-MAX_FRONTIER_SYNTHESIS_ATTEMPTS:]:
            eid = item.exploration_id or ""
            dedup_parents = list(dict.fromkeys(item.parent_exploration_ids))
            primary = dedup_parents[0]
            parents = " ".join(f"#{p}" for p in dedup_parents)
            fallback_tag = ""
            if item.provisioned_from_parent_id and item.provisioned_from_parent_id != primary:
                fallback_tag = (
                    f", 实际起点 #{item.provisioned_from_parent_id}"
                    if is_zh
                    else f", actual base #{item.provisioned_from_parent_id}"
                )
            note = (
                item.experiment_summary
                or item.analysis_summary
                or item.branch_stop_reason
                or item.description
            )
            out.append(
                f"  - `#{eid}` ({parents}, `{item.status}`{fallback_tag}): {compact_report_cell(note, max_chars=140)}"
            )
    out.append("")
    return out


def render_mechanism_and_corpus_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    session_directory: Path,
    is_zh: bool,
) -> list[str]:
    """Summarize mechanism-family node distribution and untested external leads from `research_corpus.md`."""
    family_buckets: dict[str, list[ExplorationItem]] = {}
    tested_refs: list[str] = []
    for item in resolved_items:
        if item.exploration_id == BASELINE_ID or item.status == "rejected":
            continue
        if item.mechanism_family:
            family_buckets.setdefault(item.mechanism_family, []).append(item)
        tested_refs.extend(item.external_refs)
        tested_refs.append(item.description)
        if item.analysis_summary:
            tested_refs.append(item.analysis_summary)

    corpus_path = session_directory / "shared" / "research_corpus.md"
    corpus_text = ""
    if corpus_path.is_file():
        try:
            corpus_text = corpus_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            corpus_text = ""
    untested_leads = extract_untested_corpus_leads(corpus_text, tested_references=tested_refs)

    baseline_item = next((it for it in resolved_items if it.exploration_id == BASELINE_ID), None)
    base_fp_summary = (
        summarize_item_code_footprint(baseline_item) if baseline_item is not None else None
    )
    base_ws_lines = base_fp_summary[0] if base_fp_summary is not None else None

    lead_item = next(
        (
            it
            for it in reversed(resolved_items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment")
            and is_populated_checkout_directory(it.code_workspace_path)
        ),
        baseline_item,
    )
    fp_line = ""
    if lead_item is not None and lead_item.code_workspace_path:
        fp = collect_workspace_code_footprint(
            Path(lead_item.code_workspace_path),
            shared_directory=session_directory / "shared",
            baseline_total_lines=base_ws_lines,
        )
        raw_top = fp["top_largest_files"]
        top_txt = (
            ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)  # type: ignore[union-attr]
            if isinstance(raw_top, list) and raw_top
            else ("无" if is_zh else "none")
        )
        delta_val = fp["delta_vs_baseline_lines"]
        delta_txt = ""
        if isinstance(delta_val, int):
            sign = "+" if delta_val >= 0 else ""
            delta_txt = f"（较 #0 {sign}{delta_val}L）" if is_zh else f" (vs #0 {sign}{delta_val}L)"
        if is_zh:
            fp_line = (
                f"- 主干工作区体量（`#{lead_item.exploration_id}`）："
                f"{fp['source_files']} 个源码文件、共 {fp['total_lines']} 行{delta_txt}；"
                f"最大文件 Top-3: {top_txt}；`shared/` {fp['shared_files']} 个文件（{fp['shared_total_lines']} 行）"
            )
        else:
            fp_line = (
                f"- Trunk footprint (`#{lead_item.exploration_id}`): "
                f"{fp['source_files']} source file(s), {fp['total_lines']} lines{delta_txt}; "
                f"largest Top-3: {top_txt}; `shared/`: {fp['shared_files']} file(s) ({fp['shared_total_lines']} lines)"
            )

    if not family_buckets and not untested_leads and not fp_line:
        return []

    out: list[str] = [
        "## 机制家族、代码体量与待实验外部线索"
        if is_zh
        else "## Mechanism Families, Code Footprint & Untested Leads",
        "",
    ]
    if fp_line:
        out.append(fp_line)
    if family_buckets:
        ordered_families = sorted(
            family_buckets.items(),
            key=lambda kv: (-len(kv[1]), kv[0].lower()),
        )
        for fam, fam_items in ordered_families[:10]:
            mat_ids = [f"#{it.exploration_id}" for it in fam_items if it.status == "mature"]
            act_ids = [
                f"#{it.exploration_id}"
                for it in fam_items
                if it.status in ACTIVE_EXPLORATION_STATUSES
            ]
            ret_count = sum(1 for it in fam_items if it.status == "retired")
            if is_zh:
                detail = (
                    f"共 {len(fam_items)} 个节点（成熟: {', '.join(mat_ids) or '无'}；"
                    f"在途: {', '.join(act_ids) or '无'}；淘汰: {ret_count}）"
                )
            else:
                detail = (
                    f"{len(fam_items)} node(s) (mature: {', '.join(mat_ids) or 'none'}; "
                    f"active: {', '.join(act_ids) or 'none'}; retired: {ret_count})"
                )
            out.append(f"- `{fam}`: {detail}")
    if untested_leads:
        shown_leads = ", ".join(f"`{lead}`" for lead in untested_leads[:8])
        more_leads = (
            (
                f" 等另 {len(untested_leads) - 8} 条"
                if is_zh
                else f" (+{len(untested_leads) - 8} more)"
            )
            if len(untested_leads) > 8
            else ""
        )
        if is_zh:
            out.append(
                f"- `shared/research_corpus.md` 中尚未绑定节点验证的外部线索：{shown_leads}{more_leads}"
            )
        else:
            out.append(
                f"- Untested external leads in `shared/research_corpus.md`: {shown_leads}{more_leads}"
            )
    out.append("")
    return out


def render_shared_infrastructure_lines(
    session_directory: Path,
    *,
    is_zh: bool,
) -> list[str]:
    """Render a balanced index of reusable global tools, harnesses, and docs in `<session>/shared/`."""
    docs = SharedDocs(session_directory)
    reusable_global = [
        entry
        for entry in docs.list_entries(
            viewer_workgroup="explorers",
            viewer_member=None,
            include_messages=False,
        )
        if entry.scope == "global"
        and entry.key
        not in (
            "shared/target_profile.md",
            "shared/experiment_runbook.md",
            "shared/reference_landmarks.json",
        )
        and not PER_ITEM_WRAPPER_RE.search(entry.path.stem)
    ]
    if not reusable_global:
        return []
    buckets: dict[str, list] = {}
    shown: list = []
    for entry in reusable_global:
        if entry.group == "" and len(shown) < MAX_FRONTIER_KNOWLEDGE_ENTRIES:
            shown.append(entry)
        else:
            buckets.setdefault(entry.group, []).append(entry)
    bucket_keys = list(buckets)
    cursor = 0
    while len(shown) < MAX_FRONTIER_KNOWLEDGE_ENTRIES and bucket_keys:
        next_keys: list[str] = []
        for gk in bucket_keys:
            items = buckets[gk]
            if cursor < len(items):
                shown.append(items[cursor])
                if len(shown) >= MAX_FRONTIER_KNOWLEDGE_ENTRIES:
                    break
                if cursor + 1 < len(items):
                    next_keys.append(gk)
        bucket_keys = next_keys
        cursor += 1
    rank = {entry.key: idx for idx, entry in enumerate(reusable_global)}
    shown.sort(key=lambda e: rank[e.key])
    out: list[str] = [
        "## 共享基建与工具索引" if is_zh else "## Shared Infrastructure & Tooling",
        "",
    ]
    for entry in shown:
        desc = compact_report_cell(entry.summary or entry.title, max_chars=140)
        out.append(f"- `{entry.key}`: {desc}" if desc else f"- `{entry.key}`")
    if len(reusable_global) > len(shown):
        omitted = len(reusable_global) - len(shown)
        out.append(
            f"- （其余 {omitted} 项共享工具详见 `shared/`）"
            if is_zh
            else f"- ({omitted} more shared files in `shared/`)"
        )
    out.append("")
    return out


def render_knowledge_index_lines(
    knowledge_base: KnowledgeBase,
    *,
    session_directory: Path,
    is_zh: bool,
    max_entries: int = MAX_FRONTIER_KNOWLEDGE_ENTRIES,
) -> list[str]:
    """Render a compact path-and-title index of session and built-in `knowledge_base/` entries."""
    session_domain = knowledge_base.list_session(KNOWLEDGE_KIND)
    session_meta = knowledge_base.list_session(META_KNOWLEDGE_KIND)
    builtin_domain = knowledge_base.list_builtin(KNOWLEDGE_KIND)
    builtin_meta = knowledge_base.list_builtin(META_KNOWLEDGE_KIND)
    if not (session_domain or session_meta or builtin_domain or builtin_meta):
        return []
    if max_entries <= 0:
        total_entries = (
            len(session_domain) + len(session_meta) + len(builtin_domain) + len(builtin_meta)
        )
        return [
            (
                f"（知识库共 {total_entries} 条记录已折叠，详见 `knowledge_base/`。）"
                if is_zh
                else f"(Knowledge base index of {total_entries} entries omitted to stay compact; inspect `knowledge_base/` directly.)"
            ),
            "",
        ]

    out: list[str] = [
        "## 知识库索引" if is_zh else "## Knowledge Base Index",
        "",
    ]
    for kind, entries, tag_en, tag_zh in (
        (KNOWLEDGE_KIND, session_domain, "knowledge", "领域知识"),
        (META_KNOWLEDGE_KIND, session_meta, "meta-knowledge", "团队元经验"),
    ):
        if not entries:
            continue
        shown = entries[-max_entries:]
        tag = tag_zh if is_zh else tag_en
        for entry in shown:
            rel_entry = relative_posix_path(entry.path, session_directory)
            out.append(f"- [{tag}] `{rel_entry}` ({entry.title})")
        if len(entries) > len(shown):
            omitted = len(entries) - len(shown)
            idx_rel = relative_posix_path(
                knowledge_base.session_index_path(kind),
                session_directory,
            )
            out.append(
                f"- （其余 {omitted} 条已折叠，详见 `{idx_rel}`）"
                if is_zh
                else f"- ({omitted} earlier entries omitted; see `{idx_rel}`)"
            )

    for kind, entries, label_en, label_zh in (
        (KNOWLEDGE_KIND, builtin_domain, "built-in knowledge", "工作流内置知识"),
        (META_KNOWLEDGE_KIND, builtin_meta, "built-in meta-knowledge", "工作流内置元经验"),
    ):
        if not entries:
            continue
        cat_counts = Counter(entry.category for entry in entries)
        cat_summary = ", ".join(f"{cat}: {cnt}" for cat, cnt in sorted(cat_counts.items()))
        idx_paths = ", ".join(
            f"`{p.as_posix()}`" for p in knowledge_base.active_builtin_index_paths(kind)
        )
        if is_zh:
            out.append(f"- [{label_zh}] 共 {len(entries)} 条（{cat_summary}），索引：{idx_paths}")
        else:
            out.append(f"- [{label_en}] {len(entries)} entries ({cat_summary}), index: {idx_paths}")
    out.append("")
    return out
