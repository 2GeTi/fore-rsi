# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Bounded Markdown index writer for `<session>/explorations/frontier_brief.md`."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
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
from forersi.workflow_runtimes.evaluation.metrics import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    CHECKER_FOLLOWUP_NOTES_HEADER,
    EXPLORATION_RECORD_FILENAME,
    ExplorationItem,
    ExplorationItemStatus,
    ExplorationPool,
    collect_workspace_code_footprint,
    extract_checker_followup_notes,
    find_unabsorbed_frontier_nodes,
    format_item_execution_efficiency,
    format_seconds,
    format_synthesis_cadence_summary,
    has_canonical_valid_measurements,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    PER_ITEM_WRAPPER_RE,
    SHARED_DIR_NAME,
    SharedDocs,
    extract_target_profile_top_bottleneck,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.frontier_ledger import extract_dead_end_triples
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
    "FRONTIER_BRIEF_FILENAME",
    "BriefBudgetProfile",
    "write_frontier_brief",
]

MAX_FRONTIER_BRIEF_BYTES = 65_536
MAX_FRONTIER_CATALOG_ITEMS = 24
MAX_FRONTIER_UNMERGED_LEAVES = 16
MAX_FRONTIER_REFERENCE_LEADERS = 12
MAX_FRONTIER_SYNTHESIS_ATTEMPTS = 16
MAX_FRONTIER_KNOWLEDGE_ENTRIES = 16
MAX_FRONTIER_COMPACT_KNOWLEDGE_ENTRIES = 64


@dataclass(frozen=True, slots=True)
class BriefBudgetProfile:
    """Section sizing limits used to fit `frontier_brief.md` inside `MAX_FRONTIER_BRIEF_BYTES`."""

    catalog_limit: int
    graph_line_limit: int
    mature_desc_chars: int
    mature_metrics_chars: int
    active_limit: int
    active_desc_chars: int
    settled_note_chars: int
    include_synthesis: bool
    include_shared: bool
    kb_limit: int
    goal_max_chars: int | None = None


def write_frontier_brief(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    knowledge_store: KnowledgeStore | None = None,
) -> Path:
    """Write a compact `<session>/explorations/frontier_brief.md` index without Matplotlib.

    Called by `write_task_report` and `BaseWorkflow.publish_frontier_brief` to publish an
    agent-oriented frontier snapshot inside `pool.directory` (`<session>/explorations/`) while
    keeping `<session>/shared/` scoped strictly to team-authored profile and runbook artifacts.

    Brief publication flow:
        resolve `items`, `ancestors_by_id`, & `summarize_frontier_metrics()`
            --> evaluate progressive `BriefBudgetProfile`s until `<= MAX_FRONTIER_BRIEF_BYTES`
            --> [overflow] trim cleanly at line boundary without dangling fenced ```text blocks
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
    exec_eff = summarize_execution_efficiency(resolved_items)
    exec_eff_line = (
        (
            f"评测复用与耗时：{exec_eff.format_summary(is_zh=True)}"
            if is_zh
            else f"Evaluation reuse & timing: {exec_eff.format_summary(is_zh=False)}"
        )
        if exec_eff.total_runs > 0
        else None
    )
    cadence_policy = resolve_exploration_cadence_policy(directory)
    cadence_policy_line = (
        f"探索与合流节律策略：{cadence_policy.format_summary(is_zh=True)}"
        if is_zh
        else f"Exploration cadence policy: {cadence_policy.format_summary(is_zh=False)}"
    )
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
    ranked_non_base = rank_mature_frontier_nodes(
        resolved_items,
        metrics=metrics,
        include_baseline=False,
        footprint_cache=mature_footprints,
    )
    selected_mature = [*baseline_nodes, *ranked_non_base]
    ranked_mature_ids = tuple(
        item.exploration_id for item in selected_mature if item.exploration_id is not None
    )
    scored_mature = [
        item
        for item in ranked_non_base
        if item.exploration_id is not None and has_canonical_valid_measurements(item)
    ]
    primary_leader_id = (
        scored_mature[0].exploration_id
        if scored_mature and scored_mature[0].exploration_id
        else (
            ranked_non_base[0].exploration_id
            if ranked_non_base and ranked_non_base[0].exploration_id
            else BASELINE_ID
        )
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
    settled_items = [
        item
        for item in resolved_items
        if item.status in ("retired", "rejected") and item.exploration_id is not None
    ]
    resolved_kb = knowledge_store if knowledge_store is not None else KnowledgeStore(directory)
    synthesis_lines = render_synthesis_reference_lines(
        resolved_items,
        mature_items=selected_mature,
        primary_leader_id=primary_leader_id,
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
    for profile in build_brief_budget_profiles():
        lines = render_brief_header_lines(
            goal,
            total_items=len(resolved_items),
            counts=counts,
            active_count=active_count,
            budget_line=budget_line,
            exec_eff_line=exec_eff_line,
            cadence_policy_line=cadence_policy_line,
            outcome=outcome,
            goal_max_chars=profile.goal_max_chars,
            is_zh=is_zh,
        )
        lines.extend(
            render_brief_hot_index_lines(
                resolved_items,
                items_by_id=items_by_id,
                session_directory=directory,
                primary_leader_id=primary_leader_id,
                knowledge_store=resolved_kb,
                is_zh=is_zh,
            )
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
        lines.extend(
            render_brief_mature_lines(
                selected_mature,
                pool=pool,
                directory=directory,
                metrics=metrics,
                footprints=mature_footprints,
                profile=profile,
                is_zh=is_zh,
            )
        )
        lines.extend(
            render_brief_active_lines(
                active_items,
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
        compact_kb_lines = render_knowledge_index_lines(
            resolved_kb,
            session_directory=directory,
            is_zh=is_zh,
            max_entries=0,
        )
        rendered_text = trim_brief_to_byte_budget(
            rendered_text,
            is_zh=is_zh,
            reserved_tail_lines=compact_kb_lines,
        )

    write_private_text(brief_path, rendered_text)
    return brief_path


# ---------------------------------------------------------------------------
# Progressive budget profiles and primary section formatters
# ---------------------------------------------------------------------------


def build_brief_budget_profiles() -> tuple[BriefBudgetProfile, ...]:
    """Return progressive per-line character tiers so full node histories fit inside `MAX_FRONTIER_BRIEF_BYTES`."""
    specs: tuple[
        tuple[int, int, int, int, int, int, int, bool, bool, int, int | None],
        ...,
    ] = (
        (
            MAX_FRONTIER_CATALOG_ITEMS,
            max(MAX_FRONTIER_GRAPH_LINES, 80),
            180,
            320,
            max(MAX_FRONTIER_ACTIVE_ITEMS, 16),
            150,
            180,
            True,
            True,
            MAX_FRONTIER_KNOWLEDGE_ENTRIES,
            None,
        ),
        (20, 48, 130, 220, 12, 110, 130, True, True, 8, None),
        (16, 32, 95, 100, 8, 90, 95, True, False, 4, None),
        (12, 20, 70, 80, 6, 70, 70, False, False, 0, 500),
        (8, 12, 55, 65, 4, 55, 55, False, False, 0, 300),
    )
    return tuple(BriefBudgetProfile(*row) for row in specs)


def trim_brief_to_byte_budget(
    rendered_text: str,
    *,
    is_zh: bool,
    reserved_tail_lines: Sequence[str] = (),
) -> str:
    """Trim an oversized brief cleanly on line boundaries while always retaining `reserved_tail_lines`."""
    footer = (
        "\n（完整记录详见 `report.md` 与 `explorations/lineage.sqlite3`。）\n"
        if is_zh
        else "\n(See `report.md` and `explorations/lineage.sqlite3` for full history.)\n"
    )
    reserved_tail = "\n".join(reserved_tail_lines).strip()
    tail_block = f"\n\n{reserved_tail}{footer}" if reserved_tail else footer
    tail_bytes = len(tail_block.encode("utf-8"))
    if tail_bytes > MAX_FRONTIER_BRIEF_BYTES - 512:
        tail_block = footer
        tail_bytes = len(tail_block.encode("utf-8"))
        reserved_tail = ""

    max_body_bytes = max(256, MAX_FRONTIER_BRIEF_BYTES - tail_bytes)
    trimmed_lines: list[str] = []
    used_bytes = 0
    kb_heading = "## 知识索引" if is_zh else "## Knowledge Index"
    for line in rendered_text.splitlines():
        if reserved_tail and line.strip() == kb_heading:
            break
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
    result = "\n".join(trimmed_lines).rstrip() + tail_block
    if len(result.encode("utf-8")) > MAX_FRONTIER_BRIEF_BYTES:
        head_budget = max(0, MAX_FRONTIER_BRIEF_BYTES - tail_bytes)
        result = (
            result.encode("utf-8")[:head_budget].decode("utf-8", errors="ignore").rstrip()
            + tail_block
        )
    return result


def render_brief_header_lines(
    goal: str,
    *,
    total_items: int,
    counts: Counter[ExplorationItemStatus],
    active_count: int,
    budget_line: str | None,
    exec_eff_line: str | None = None,
    cadence_policy_line: str | None = None,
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
        "共享脚手架 `shared/`、知识目录 `knowledge/`（直接用文件工具或 `git diff` 按需读取）。"
        if is_zh
        else "Directory layout: node records `explorations/<id>-<slug>/record.md`, node checkouts "
        "`workspaces/<id>-<slug>/`, shared tools `shared/`, knowledge `knowledge/` "
        "(inspect directly via file tools or `git diff`)."
    )
    lines = [title, "", goal_line, summary_line, layout_line]
    if budget_line:
        lines.append(budget_line)
    if exec_eff_line:
        lines.append(exec_eff_line)
    if cadence_policy_line:
        lines.append(cadence_policy_line)
    if outcome:
        formatted_outcome = format_report_outcome(outcome, is_zh=is_zh) or outcome
        prefix = "当前状态：" if is_zh else "Outcome: "
        lines.append(f"{prefix}{compact_report_cell(formatted_outcome, max_chars=180)}")
    lines.append("")
    return lines


def render_brief_hot_index_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    items_by_id: dict[str, ExplorationItem],
    session_directory: Path,
    primary_leader_id: str | None = None,
    knowledge_store: KnowledgeStore | None = None,
    is_zh: bool,
) -> list[str]:
    """Render a compact Screen-1 Hot Index above the full frontier catalog and history."""
    sh_root = session_directory / SHARED_DIR_NAME
    hot_rows: list[str] = []
    if top_sink := extract_target_profile_top_bottleneck(sh_root, max_chars=240):
        hot_rows.append(
            f"- 头号未闭合瓶颈占比（`shared/target_profile.md`）：{top_sink}"
            if is_zh
            else f"- Top unclosed bottleneck share (`shared/target_profile.md`): {top_sink}"
        )
    if knowledge_store is not None and (kb_highlights := knowledge_store.session_card_highlights(limit=4)):
        hot_rows.append(
            "- 本场已过盲审知识卡与可运行探针（优先于同名挂载旧卡）："
            if is_zh
            else "- Newly published blind-verified session knowledge cards & probes (supersede matching mounted cards):"
        )
        for card in kb_highlights:
            card_path = card["path"]
            assert isinstance(card_path, Path)
            rel_card = relative_posix_path(card_path, session_directory)
            title = str(card["title"])
            summary = compact_report_cell(str(card["summary"]), max_chars=120)
            probe_path = card["probe_path"]
            probe_note = (
                (
                    f" | 探针：`{relative_posix_path(probe_path, session_directory)}`"
                    if is_zh
                    else f" | probe: `{relative_posix_path(probe_path, session_directory)}`"
                )
                if isinstance(probe_path, Path)
                else ""
            )
            overrides = card["overrides_packages"]
            override_note = (
                (
                    f" [覆盖挂载旧卡: {', '.join(overrides)}]"
                    if is_zh
                    else f" [overrides mounted: {', '.join(overrides)}]"
                )
                if isinstance(overrides, tuple) and overrides
                else ""
            )
            hot_rows.append(
                f"  - `{rel_card}` ({title}){override_note}{probe_note}: {summary}"
            )
    unabsorbed = find_unabsorbed_frontier_nodes(
        resolved_items,
        primary_leader_id=primary_leader_id,
    )
    if unabsorbed.has_any:
        bits: list[str] = []
        if unabsorbed.unabsorbed_mature:
            tags = ", ".join(
                f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.unabsorbed_mature[:6]
            )
            bits.append(f"未合流成熟分支: {tags}" if is_zh else f"unabsorbed mature: {tags}")
        if unabsorbed.reusable_retired:
            tags = ", ".join(
                f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.reusable_retired[:4]
            )
            bits.append(f"带可复用资产旧节点: {tags}" if is_zh else f"reusable retired: {tags}")
        if bits:
            hot_rows.append(
                f"- 待合流成熟分支与可复用资产（尚未并入主干 `#{unabsorbed.primary_leader_id}`）：{'; '.join(bits)}"
                if is_zh
                else f"- Unabsorbed mature branches & reusable assets (not yet in `#{unabsorbed.primary_leader_id}`): {'; '.join(bits)}"
            )
    if (sh_root / CODEBASE_HOTSPOTS_FILENAME).is_file():
        hot_rows.append(
            f"- 代码热点符号起止行号地图：`shared/{CODEBASE_HOTSPOTS_FILENAME}`（直接跳读 `Lstart-Lend`，免百行切片盲翻）"
            if is_zh
            else f"- Codebase hotspot symbol spans (`Lstart-Lend`): `shared/{CODEBASE_HOTSPOTS_FILENAME}`"
        )
    if triples := extract_dead_end_triples(resolved_items, items_by_id, limit=4):
        hot_rows.append(
            "- 最近已证伪死路三元组：" if is_zh else "- Recent verified falsified dead-end triples:"
        )
        hot_rows.extend(f"  {t}" for t in triples)
    if not hot_rows:
        return []
    return ["## 当前要点" if is_zh else "## Current Snapshot", "", *hot_rows, ""]


def render_brief_catalog_lines(
    catalog_entries: Sequence[CatalogMetricEntry],
    *,
    limit: int,
    is_zh: bool,
) -> list[str]:
    """Render canonical `#0` baseline vs strongest-node catalog lines and scoped ladder progress."""
    if not catalog_entries:
        return []
    open_p, close_p = ("（", "）") if is_zh else (" (", ")")
    comma_sep = "，" if is_zh else ", "
    shown_catalog = catalog_entries[:limit]
    canonical_entries = [e for e in shown_catalog if e.is_canonical_series]
    scoped_entries = [e for e in shown_catalog if not e.is_canonical_series]

    def _format_val_with_unit(val: object, unit: str) -> str:
        val_txt = format_catalog_metric_value(val)
        clean_unit = unit.strip()
        if not clean_unit:
            return val_txt
        return f"{val_txt}{clean_unit}" if clean_unit == "%" else f"{val_txt} {clean_unit}"

    def _format_entry_bullet(entry: CatalogMetricEntry) -> str:
        unit = entry.unit
        streak = format_catalog_unbeaten_streak(
            entry.settled_since_best,
            entry.mature_since_best,
            is_zh=is_zh,
            style="brief",
        )
        base_val_unit = (
            _format_val_with_unit(entry.baseline_value, unit)
            if entry.baseline_value is not None
            else ""
        )
        if entry.baseline_value is not None:
            raw_bsrc = (entry.baseline_source or "").strip()
            clean_bsrc = (
                raw_bsrc.replace(" (reference)", "，参考" if is_zh else ", reference")
                if raw_bsrc
                else ""
            )
            base_note = f"{base_val_unit}{open_p}{clean_bsrc}{close_p}"
        elif entry.baseline_settled:
            base_note = "#0 未测此项" if is_zh else "not measured on #0"
        else:
            base_note = "待 #0 实验" if is_zh else "pending #0"
        ref_clause = ""
        ref_only_note = ""
        if entry.best_reference_value is not None and entry.best_reference_source is not None:
            ref_val = _format_val_with_unit(entry.best_reference_value, unit)
            ref_delta = (
                (
                    f"，较基线 {entry.best_reference_vs_baseline}"
                    if is_zh
                    else f", {entry.best_reference_vs_baseline} vs baseline"
                )
                if entry.best_reference_vs_baseline
                else ""
            )
            ref_only_note = f"{ref_val}{open_p}{entry.best_reference_source}{ref_delta}{close_p}"
            ref_prefix = (
                "；另有阶梯/快筛待正式评测确认 " if is_zh else "; ladder reference "
            )
            ref_clause = f"{ref_prefix}{ref_only_note}"
        if entry.best_value is not None and entry.best_source is not None:
            best_val = _format_val_with_unit(entry.best_value, unit)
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
            best_note = (
                ref_only_note
                if (not entry.is_canonical_series and ref_only_note)
                else ("暂无正式评测结果" if is_zh else "no canonical run yet") + ref_clause
            )

        scope_badge = (
            (f"[作用域: {entry.scope}] " if is_zh else f"[scope: {entry.scope}] ")
            if entry.scope and entry.scope.lower() != "global"
            else ""
        )
        ext_clauses = format_catalog_external_anchor_clauses(entry, is_zh=is_zh)
        ext_suffix = f" | {' | '.join(ext_clauses)}" if ext_clauses else ""
        best_label_zh = "当前最优" if not entry.is_canonical_series else "当前最强"
        best_label_en = "Best" if not entry.is_canonical_series else "Strongest"
        if is_zh:
            dir_note = "越高越好" if entry.direction == "higher" else "越低越好"
            return (
                f"- {scope_badge}`{entry.condition} / {entry.metric}`（{unit}，{dir_note}）："
                f"初始基线 {base_note} | {best_label_zh} {best_note}{ext_suffix}"
            )
        return (
            f"- {scope_badge}`{entry.condition} / {entry.metric}` ({unit}, {entry.direction} is better): "
            f"Baseline {base_note} | {best_label_en} {best_note}{ext_suffix}"
        )

    lines: list[str] = ["## 核心指标进展" if is_zh else "## Metric Progress", ""]
    if canonical_entries:
        lines.extend(_format_entry_bullet(entry) for entry in canonical_entries)
    if scoped_entries:
        if canonical_entries:
            lines.append("")
            lines.append(
                "### 辅助与快筛指标" if is_zh else "### Supporting & Fast-Screen Metrics"
            )
            lines.append("")
        lines.extend(_format_entry_bullet(entry) for entry in scoped_entries)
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
) -> list[str]:
    """Render all ranked `Mature Nodes` bullets without sliding-window truncation."""
    if not selected_mature:
        return []
    heading = (
        f"## 成熟节点（全量 {len(selected_mature)} 个）"
        if is_zh
        else f"## Mature Nodes ({len(selected_mature)} total)"
    )
    return [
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
            for item in selected_mature
        ),
        "",
    ]


def render_brief_active_lines(
    active_items: Sequence[ExplorationItem],
    *,
    lookahead_ids: frozenset[str],
    directory: Path,
    profile: BriefBudgetProfile,
    is_zh: bool,
) -> list[str]:
    """Render `Live In-Flight Branches`."""
    if not active_items:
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
    """Render full `Retired & Rejected History` with `record.md` and `code`/`patch` entry points."""
    if not settled_items:
        return []

    lines = [
        (
            f"## 结项与驳回历史（全量 {len(settled_items)} 个）"
            if is_zh
            else f"## Retired & Rejected History ({len(settled_items)} total)"
        ),
        "",
    ]
    for item in reversed(settled_items):
        eid = item.exploration_id or ""
        parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
        rel_rec = format_relative_record_path(pool, directory, eid, item.name)
        code_hint = format_workspace_or_patch_hint(pool, directory, item)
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
            leader_badge = f" [{unverified_tag} | record: `{rel_rec}`{code_hint}]"
        else:
            leader_badge = f" [record: `{rel_rec}`{code_hint}]"
        note = _format_settled_node_summary(item)
        reusable_clause = _format_reusable_clause(
            item.reusable_contributions,
            max_chars=profile.settled_note_chars,
            is_zh=is_zh,
        )
        lines.append(
            f"- `#{eid}` {item.name} (`{item.status}`, {parent_lbl}){leader_badge}: "
            f"{compact_report_cell(note, max_chars=profile.settled_note_chars)}{reusable_clause}"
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
    """Format one ranked `mature` bullet with badges, metrics, reusable assets, record path, and LOC footprint."""
    eid = item.exploration_id or ""
    parent_lbl = format_parent_clause(item.parent_exploration_ids, is_zh=is_zh)
    badges: list[str] = []
    if eid in metrics.pareto_ids:
        badges.append("Pareto")
    if is_foundation_milestone(item):
        has_ref_only = any(
            m.status == "reference" and m.value is not None for m in item.measurements
        )
        badges.append(
            ("仅快筛" if is_zh else "screen-only")
            if has_ref_only
            else ("里程碑" if is_zh else "milestone")
        )
    if eff_tag := format_item_execution_efficiency(item, is_zh=is_zh):
        badges.append(eff_tag)
    badge_str = f" [{' | '.join(badges)}]" if badges else ""
    metrics_text = format_mature_brief_metrics(eid, item=item, metrics=metrics, is_zh=is_zh)
    brief_desc = compact_report_cell(
        item.analysis_summary or item.description,
        max_chars=max_desc_chars,
    )
    followup_clause = _format_checker_followup_clause(
        item.causal_notes,
        max_chars=max_desc_chars,
        is_zh=is_zh,
    )
    reusable_clause = _format_reusable_clause(
        item.reusable_contributions,
        max_chars=max_desc_chars,
        is_zh=is_zh,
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
        f"{compact_report_cell(metrics_text, max_chars=max_metrics_chars)}; {brief_desc}"
        f"{followup_clause}{reusable_clause} "
        f"[record: `{rel_record}`{ws_label}]"
    )


def _format_settled_node_summary(item: ExplorationItem) -> str:
    """Prioritize `branch_stop_reason` over unaccepted `analysis_summary` on settled `retired`/`rejected` nodes."""
    causal_note = (item.branch_stop_reason or item.analysis_summary or "").strip()
    exp_note = (item.experiment_summary or "").strip()
    if causal_note:
        if exp_note and exp_note not in causal_note and len(exp_note) <= 96:
            return f"{causal_note} ({exp_note})"
        return causal_note
    return exp_note or item.description


def _format_checker_followup_clause(
    causal_notes: str | None,
    *,
    max_chars: int,
    is_zh: bool,
) -> str:
    """Format ` | checker followup: ...` / ` | 盲审备注: ...` when blind Checker logged caveats."""
    block = extract_checker_followup_notes(causal_notes)
    if not block:
        return ""
    notes = [
        line.lstrip("- ").strip()
        for line in block.splitlines()
        if line.strip() and line.strip() != CHECKER_FOLLOWUP_NOTES_HEADER
    ]
    if not notes:
        return ""
    prefix = "盲审备注: " if is_zh else "checker followup: "
    joined = "; ".join(notes)
    return f" | {compact_report_cell(f'{prefix}{joined}', max_chars=max(64, max_chars))}"


def _format_reusable_clause(
    reusable_contributions: Sequence[str],
    *,
    max_chars: int,
    is_zh: bool,
) -> str:
    """Format ` | reusable: ...` / ` | 可复用: ...` when a node recorded reusable assets."""
    cleaned = [entry.strip() for entry in reusable_contributions if entry and entry.strip()]
    if not cleaned:
        return ""
    prefix = "可复用: " if is_zh else "reusable: "
    joined = "; ".join(cleaned)
    return f" | {compact_report_cell(f'{prefix}{joined}', max_chars=max(48, max_chars))}"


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
# Budget status, synthesis guidance, mechanism families, shared & KB indices
# ---------------------------------------------------------------------------


def format_budget_brief_line(
    session_directory: Path,
    *,
    pool: ExplorationPool,
    usage: SessionUsageSummary | None,
    is_zh: bool,
) -> str | None:
    """Format non-dollar remaining time and token budgets concisely when configured."""
    eff_budget = resolve_effective_session_budget_and_usage(
        session_directory,
        own_usage=usage,
    )
    budgets = eff_budget.budgets
    if budgets is None or not budgets.has_any:
        return None
    effective_usage = eff_budget.combined_usage
    elapsed_seconds = (
        eff_budget.effective_elapsed_seconds
        if eff_budget.effective_elapsed_seconds > 0.0
        else (pool.sample_elapsed_seconds() or 0.0)
    )
    total_usage = effective_usage.total
    clauses: list[str] = []
    if budgets.time_budget is not None:
        remaining_seconds = max(0, round(budgets.time_budget - elapsed_seconds))
        clauses.append(
            f"时长剩余 {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
            if is_zh
            else f"time remaining {format_seconds(remaining_seconds)} / {format_seconds(round(budgets.time_budget))}"
        )
    if budgets.token_budget is not None:
        used_tokens = total_usage.total_tokens if total_usage is not None else 0
        rem_tokens = max(0, budgets.token_budget - used_tokens)
        clauses.append(
            f"Token 剩余 {format_token_count(rem_tokens)} / {format_token_count(budgets.token_budget)}"
            if is_zh
            else f"tokens remaining {format_token_count(rem_tokens)} / {format_token_count(budgets.token_budget)}"
        )
    by_harness = normalize_harness_usage_map(effective_usage.by_harness)
    for harness_key, spec in budgets.harness_budgets.items():
        if spec.token_budget is None:
            continue
        harness_usage = by_harness.get(harness_key)
        used_h_tokens = harness_usage.total_tokens if harness_usage is not None else 0
        rem_h_tokens = max(0, spec.token_budget - used_h_tokens)
        clauses.append(
            f"{harness_key}: Token 剩余 {format_token_count(rem_h_tokens)} / {format_token_count(spec.token_budget)}"
            if is_zh
            else f"{harness_key}: tokens remaining {format_token_count(rem_h_tokens)} / {format_token_count(spec.token_budget)}"
        )
    if not clauses:
        return None
    return ("预算余量：" if is_zh else "Budget status: ") + " | ".join(clauses)


def render_synthesis_reference_lines(
    resolved_items: Sequence[ExplorationItem],
    *,
    mature_items: Sequence[ExplorationItem],
    primary_leader_id: str | None = None,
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
    resolved_leader_id = primary_leader_id
    if not resolved_leader_id:
        non_base_mature = [
            it for it in mature_items if it.exploration_id not in (None, BASELINE_ID)
        ]
        scored_mature = [it for it in non_base_mature if has_canonical_valid_measurements(it)]
        resolved_leader_id = (
            scored_mature[0].exploration_id
            if scored_mature and scored_mature[0].exploration_id
            else (
                non_base_mature[0].exploration_id
                if non_base_mature and non_base_mature[0].exploration_id
                else BASELINE_ID
            )
        )
    primary_leader_id = resolved_leader_id
    unabsorbed = find_unabsorbed_frontier_nodes(
        resolved_items,
        primary_leader_id=primary_leader_id,
    )
    unabsorbed_mature_nodes = list(unabsorbed.unabsorbed_mature)
    unabsorbed_reusable_retired = list(unabsorbed.reusable_retired)
    if pool is not None and unabsorbed_reusable_retired:
        from forersi.workflow_runtimes.workspaces.reclamation import resolve_parent_checkout_source

        unabsorbed_reusable_retired = [
            it
            for it in unabsorbed_reusable_retired
            if it.exploration_id is not None
            and (
                is_populated_checkout_directory(it.code_workspace_path)
                or resolve_parent_checkout_source(pool, it.exploration_id) is not None
            )
        ]

    if (
        len(unmerged_leaves) < 2
        and not unabsorbed_mature_nodes
        and not unabsorbed_reusable_retired
        and not unpromoted_ref_leaders
        and not synthesis_attempts
    ):
        return []

    def leaf_source_tag(leaf: ExplorationItem) -> str:
        parts: list[str] = []
        if is_foundation_milestone(leaf):
            has_ref_only = any(
                m.status == "reference" and m.value is not None for m in leaf.measurements
            )
            parts.append(
                ("仅快筛" if is_zh else "screen-only")
                if has_ref_only
                else ("里程碑" if is_zh else "milestone")
            )
        if is_populated_checkout_directory(leaf.code_workspace_path):
            parts.append("代码可用" if is_zh else "live checkout")
        elif pool is not None and leaf.exploration_id is not None:
            from forersi.workflow_runtimes.exploration_pool.git_lineage import (
                resolve_node_snapshot_ref,
            )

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
    if pool is not None:
        cadence_policy = resolve_exploration_cadence_policy(pool.directory.parent)
        cadence_line = format_synthesis_cadence_summary(
            resolved_items,
            max_inflight_merges=cadence_policy.max_inflight_syntheses,
            min_non_merge_spacing=cadence_policy.min_non_merge_nodes_between_syntheses,
        )
        out.append(
            f"- 当前合流节律策略：{cadence_policy.format_summary(is_zh=True)}（{cadence_line}）。"
            if is_zh
            else f"- Active synthesis cadence: {cadence_line}."
        )
    if unabsorbed_mature_nodes:
        shown_unabs = unabsorbed_mature_nodes[:MAX_FRONTIER_UNMERGED_LEAVES]
        unabs_tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}{leaf_source_tag(it)}"
            + (
                f"; {compact_report_cell('; '.join(it.reusable_contributions[:2]), max_chars=96)}"
                if it.reusable_contributions
                else ""
            )
            + ")"
            for it in shown_unabs
        )
        if len(unabsorbed_mature_nodes) > len(shown_unabs):
            extra_unabs = len(unabsorbed_mature_nodes) - len(shown_unabs)
            unabs_tags += f" 等另 {extra_unabs} 个" if is_zh else f" (+{extra_unabs} more)"
        leader_ref_zh = (
            "基线 `#0`" if primary_leader_id == BASELINE_ID else f"当前领跑主干 `#{primary_leader_id}`"
        )
        leader_ref_en = (
            "baseline `#0`"
            if primary_leader_id == BASELINE_ID
            else f"current leader `#{primary_leader_id}`"
        )
        if is_zh:
            out.append(
                f"- 尚未并入{leader_ref_zh}的成熟分支：{unabs_tags}。可直接传入 `parent_exploration_ids` 合流吸纳（将选定的开发起点排在首位），或单独基于它们分叉继续深挖。"
            )
        else:
            out.append(
                f"- Unabsorbed mature branches (not yet merged into {leader_ref_en}): {unabs_tags}. "
                "Pass directly in `parent_exploration_ids` to absorb (placing your chosen starting checkout base first) or branch from them directly."
            )
    elif len(unmerged_leaves) >= 2:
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
    if unabsorbed_reusable_retired:
        shown_reus = unabsorbed_reusable_retired[:MAX_FRONTIER_REFERENCE_LEADERS]
        reus_tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}{leaf_source_tag(it)}: "
            f"{compact_report_cell('; '.join(it.reusable_contributions), max_chars=96)})"
            for it in shown_reus
        )
        if len(unabsorbed_reusable_retired) > len(shown_reus):
            extra_reus = len(unabsorbed_reusable_retired) - len(shown_reus)
            reus_tags += f" 等另 {extra_reus} 个" if is_zh else f" (+{extra_reus} more)"
        if is_zh:
            out.append(
                f"- 尚未被成熟主干吸纳且留有可复用成果的已结算节点：{reus_tags}。可与任一成熟起点同时列入 `parent_exploration_ids`（例如 `['{primary_leader_id}', '<id>']`）吸纳其已验证代码与探针资产。"
            )
        else:
            out.append(
                f"- Unabsorbed settled retired nodes carrying verified `reusable_contributions`: {reus_tags}. "
                f"Pair with a `mature` anchor in `parent_exploration_ids` (for example `['{primary_leader_id}', '<id>']`) to absorb their verified mechanisms or tooling."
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
            note = _format_settled_node_summary(item)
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
    """Summarize mechanism-family node distribution and trunk workspace code footprint."""
    family_buckets: dict[str, list[ExplorationItem]] = {}
    for item in resolved_items:
        if item.exploration_id == BASELINE_ID or item.status == "rejected":
            continue
        if item.mechanism_family:
            family_buckets.setdefault(item.mechanism_family, []).append(item)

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
        lead_static_fp = (
            (lead_item.verified_workspace_fingerprint or lead_item.submitted_workspace_fingerprint)
            if lead_item.status in ("mature", "retired")
            else None
        )
        fp = collect_workspace_code_footprint(
            Path(lead_item.code_workspace_path),
            shared_directory=session_directory / "shared",
            baseline_total_lines=base_ws_lines,
            workspace_fingerprint=lead_static_fp,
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

    if not family_buckets and not fp_line:
        return []

    out: list[str] = [
        "## 机制家族与代码体量" if is_zh else "## Mechanism Families & Code Footprint",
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
        raw_desc = (entry.summary or "").strip()
        if not raw_desc and entry.title.strip() != entry.path.name:
            raw_desc = entry.title.strip()
        desc = compact_report_cell(raw_desc, max_chars=140) if raw_desc else ""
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
    knowledge_store: KnowledgeStore,
    *,
    session_directory: Path,
    is_zh: bool,
    max_entries: int = MAX_FRONTIER_KNOWLEDGE_ENTRIES,
) -> list[str]:
    """Render a path-and-title index of published session `knowledge/` and unshadowed mounted entries.

    Orders published session cards by newest file modification time descending (never alphabetical
    tail truncation) and guarantees a compact one-line-per-card session directory index even under
    tight budget profiles (`max_entries <= 0`) so published knowledge is never collapsed away.
    """
    session_entries = knowledge_store.list_session_recent()
    mounted_entries = knowledge_store.list_packages(include_shadowed=False)
    shadowed_map = knowledge_store.shadowed_package_map()
    if not (session_entries or mounted_entries):
        return []

    out: list[str] = [
        "## 知识索引" if is_zh else "## Knowledge Index",
        "",
    ]
    if session_entries:
        detailed_count = max(0, max_entries)
        compact_cap = max(detailed_count, MAX_FRONTIER_COMPACT_KNOWLEDGE_ENTRIES)
        shown = session_entries[:compact_cap]
        tag = "本场知识" if is_zh else "session"
        for idx, entry in enumerate(shown):
            rel_entry = relative_posix_path(entry.path, session_directory)
            probe_asset = next(
                (asset for asset in entry.companion_assets if asset.path.name == "verify_probe.py"),
                None,
            )
            if idx < detailed_count:
                meta_bits: list[str] = []
                if overridden_pkgs := shadowed_map.get(entry.relative_path):
                    meta_bits.append(
                        f"覆盖挂载旧卡：{', '.join(overridden_pkgs)}"
                        if is_zh
                        else f"overrides mounted: {', '.join(overridden_pkgs)}"
                    )
                if probe_asset is not None:
                    rel_probe = relative_posix_path(probe_asset.path, session_directory)
                    meta_bits.append(f"探针：`{rel_probe}`" if is_zh else f"probe: `{rel_probe}`")
                if entry.companion_assets:
                    rel_assets = relative_posix_path(entry.assets_directory, session_directory)
                    meta_bits.append(
                        f"配套代码：`{rel_assets}/`" if is_zh else f"code: `{rel_assets}/`"
                    )
                sep = "；" if is_zh else "; "
                meta_suffix = f"{sep}{sep.join(meta_bits)}" if meta_bits else ""
                summary_snippet = compact_report_cell(entry.summary, max_chars=130)
                detail = f": {summary_snippet}" if summary_snippet else ""
                out.append(f"- [{tag}] `{rel_entry}` ({entry.title}{meta_suffix}){detail}")
            else:
                compact_title = compact_report_cell(entry.title, max_chars=96)
                probe_suffix = (
                    f" [探针: `{relative_posix_path(probe_asset.path, session_directory)}`]"
                    if is_zh and probe_asset is not None
                    else (
                        f" [probe: `{relative_posix_path(probe_asset.path, session_directory)}`]"
                        if probe_asset is not None
                        else ""
                    )
                )
                out.append(f"- [{tag}] `{rel_entry}` ({compact_title}){probe_suffix}")
        if len(session_entries) > len(shown):
            omitted = len(session_entries) - len(shown)
            idx_rel = relative_posix_path(
                knowledge_store.session_index_path,
                session_directory,
            )
            out.append(
                f"- （其余 {omitted} 条详见 `{idx_rel}`）"
                if is_zh
                else f"- ({omitted} more entries in `{idx_rel}`)"
            )

    if mounted_entries:
        cat_counts = Counter(
            f"{entry.package_name}/{entry.category}" if entry.package_name else entry.category
            for entry in mounted_entries
        )
        cat_summary = ", ".join(f"{cat}: {cnt}" for cat, cnt in sorted(cat_counts.items()))
        idx_paths = ", ".join(
            f"`{relative_posix_path(p, session_directory)}`"
            for p in knowledge_store.active_package_index_paths()
        )
        shadowed_count = len(shadowed_map)
        shadowed_clause = (
            (
                f"；已从挂载快照移除 {shadowed_count} 张被本场新卡覆盖的旧卡"
                if is_zh
                else f"; {shadowed_count} older card(s) pruned and superseded by session `knowledge/`"
            )
            if shadowed_count > 0
            else ""
        )
        if is_zh:
            out.append(
                f"- [挂载知识包] 共 {len(mounted_entries)} 条有效卡片（{cat_summary}{shadowed_clause}），索引：{idx_paths}"
            )
        else:
            out.append(
                f"- [mounted knowledge] {len(mounted_entries)} active entries ({cat_summary}{shadowed_clause}), index: {idx_paths}"
            )
    out.append("")
    return out
