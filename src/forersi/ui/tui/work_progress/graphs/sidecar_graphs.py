# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Incremental off-thread `SidecarGraphPollCache` projecting `sidecar-*` sessions onto graph models.

Owns per-session `mtime_ns` and SQLite WAL caches producing immutable `SidecarViewProjection`
snapshots off the UI thread with zero Textual dependencies:
- `sidecar-knowledge-{live,distill,survey}`: 9-section knowledge cards, Section 8 cross-links,
  runnable `<slug>/` script counts, and 3-stage curation context cards.
- `sidecar-checker`: attached or standalone `--reference` parent-child verdict DAG with
  `review_durations.jsonl` timings and verified session knowledge nodes.
- `sidecar-watchdog`: real `#review_number` supervision timeline, strategic reflection cycles,
  and live target-session pulse context cards.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_baseline,
    group_measurements,
)
from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    CheckerVerdictKind,
    CheckerVerdictNode,
    KnowledgeCardNode,
    SidecarViewProjection,
    TeamContextCard,
    WatchdogAuditNode,
    classify_sidecar_workflow,
    extract_watchdog_review_number,
)
from forersi.ui.tui.work_progress.graphs.sidecar_parsers import (
    StandaloneNodeVerdict,
    extract_reference_names,
    parse_card_links_and_nodes,
    parse_standalone_checker_report,
    parse_watchdog_report_node,
    read_checker_durations,
    read_watchdog_index_names,
    resolve_companion_knowledge_agent,
    resolve_sidecar_reference_dirs,
    resolve_sidecar_target_session_dir,
    resolve_watchdog_reflection_interval,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_SKY,
    COLOR_SLATE,
    clean_model_label,
    translate,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    file_stat_signature,
    read_json_object,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge.shared_docs import count_cached_corpus_entries
from forersi.workflow_runtimes.knowledge.store import (
    KNOWLEDGE_DIR_NAME,
    KnowledgeEntry,
    KnowledgeStore,
    resolve_session_knowledge_directory,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import resolve_cache_subdirs
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir

__all__ = [
    "SidecarGraphPollCache",
]


class SidecarGraphPollCache:
    """Per-session incremental cache computing `SidecarViewProjection` off the UI thread.

    Polling pipeline:
        classify workflow --> resolve target session & mtime-cached SQLite pool
                          --> dispatch to knowledge / checker / watchdog projection builder
                          --> return immutable `SidecarViewProjection` (or `None` for non-sidecars)
    """

    def __init__(self) -> None:
        """Initialize `mtime_ns` caches for sidecar articles, target pools, and review/Watchdog `.md`s."""
        self._kb_card_cache: dict[
            Path, tuple[tuple[int, int], tuple[str, ...], tuple[str, ...]]
        ] = {}
        self._wd_node_cache: dict[
            tuple[Path, bool, bool | None, int, UiLanguage],
            tuple[tuple[int, int], WatchdogAuditNode],
        ] = {}
        self._chk_report_cache: dict[
            Path,
            tuple[tuple[int, int], str, int, tuple[StandaloneNodeVerdict, ...], str],
        ] = {}
        self._pool_cache_by_dir: dict[
            Path,
            tuple[
                tuple[tuple[int, int], tuple[int, int] | None],
                tuple[ExplorationItem, ...],
                dict[str, ExplorationItem],
                dict[ComparisonKey, MeasuredBaseline],
                dict[str, tuple[Path, Path]],
            ],
        ] = {}

    def clear(self) -> None:
        """Reset cached target pool snapshots when rebinding viewed session directory."""
        self._pool_cache_by_dir.clear()

    def poll(
        self,
        *,
        session_directory: Path,
        root_session_directory: Path,
        workflow_name: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection | None:
        """Build an immutable `SidecarViewProjection` when viewing a `sidecar-*` session, else `None`."""
        classified = classify_sidecar_workflow(workflow_name, session_directory)
        if classified is None:
            return None
        family, mode = classified
        target_dir = resolve_sidecar_target_session_dir(
            session_directory,
            root_session_directory=root_session_directory,
            raw_ckpt=raw_ckpt,
        )
        target_name = target_dir.name if target_dir is not None else ""
        target_items, target_by_id, target_baselines, target_records = self._read_target_pool(
            target_dir
        )
        is_nested_view = (
            resolve_enclosing_parent_session_dir(session_directory.resolve()) is not None
            or session_directory.resolve() != root_session_directory.resolve()
        )
        target_click_action = (
            "open_parent"
            if is_nested_view
            else ("open_target" if target_dir is not None and target_dir.is_dir() else "")
        )

        if family == "knowledge":
            return self._build_knowledge_projection(
                mode=mode,
                session_directory=session_directory,
                target_dir=target_dir,
                target_name=target_name,
                target_items=target_items,
                target_click_action=target_click_action,
                raw_ckpt=raw_ckpt,
                knowledge_entries=knowledge_entries,
                language=language,
            )
        if family == "checker":
            return self._build_checker_projection(
                session_directory=session_directory,
                target_dir=target_dir,
                target_name=target_name,
                target_items=target_items,
                target_by_id=target_by_id,
                target_baselines=target_baselines,
                target_records=target_records,
                target_click_action=target_click_action,
                raw_ckpt=raw_ckpt,
                knowledge_entries=knowledge_entries,
                report_paths=report_paths,
                language=language,
            )
        return self._build_watchdog_projection(
            session_directory=session_directory,
            target_dir=target_dir,
            target_name=target_name,
            target_items=target_items,
            target_click_action=target_click_action,
            raw_ckpt=raw_ckpt,
            report_paths=report_paths,
            language=language,
        )

    # ------------------------------------------------------------------
    # Incremental mtime_ns / SQLite WAL caches
    # ------------------------------------------------------------------

    def _read_target_pool(
        self,
        target_dir: Path | None,
    ) -> tuple[
        tuple[ExplorationItem, ...],
        dict[str, ExplorationItem],
        dict[ComparisonKey, MeasuredBaseline],
        dict[str, tuple[Path, Path]],
    ]:
        """Read and cache `(items, items_by_id, baselines, record_paths)` from `target_dir`."""
        if target_dir is None or not target_dir.is_dir():
            return ((), {}, {}, {})
        resolved_target = target_dir.resolve()
        db_path = resolved_target / "explorations" / "lineage.sqlite3"
        main_sig = file_stat_signature(db_path)
        if main_sig is None:
            return ((), {}, {}, {})
        full_sig = (main_sig, file_stat_signature(Path(f"{db_path}-wal")))
        if (cached := self._pool_cache_by_dir.get(resolved_target)) is not None and cached[
            0
        ] == full_sig:
            return (cached[1], cached[2], cached[3], cached[4])

        loaded_list: list[ExplorationItem] = []
        record_paths: dict[str, tuple[Path, Path]] = {}
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(resolved_target, read_only=True)
            loaded_list = pool.list()
            pool_root = pool.directory.resolve()
            for it in loaded_list:
                if it.exploration_id is not None:
                    record_paths[it.exploration_id] = (
                        pool.exploration_record_path(it.exploration_id, name=it.name),
                        pool_root,
                    )
        loaded_items = tuple(loaded_list)
        by_id = {it.exploration_id: it for it in loaded_items if it.exploration_id is not None}
        baseline_index, groups = group_measurements(loaded_list)
        baselines = {
            key: baseline
            for key, obs in groups.items()
            if (baseline := comparison_baseline(obs, baseline_index)) is not None
        }
        self._pool_cache_by_dir[resolved_target] = (
            full_sig,
            loaded_items,
            by_id,
            baselines,
            record_paths,
        )
        return (loaded_items, by_id, baselines, record_paths)

    def _cached_card_links_and_nodes(
        self,
        entry: KnowledgeEntry,
        known_rel_paths: set[str],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Cache raw Section 8 `.md` links and `#ID` refs by `mtime_ns` and filter live targets."""
        sig = file_stat_signature(entry.path)
        if (
            sig is not None
            and (cached := self._kb_card_cache.get(entry.path)) is not None
            and cached[0] == sig
        ):
            raw_related, capped_ids = cached[1], cached[2]
        else:
            raw_related, capped_ids = parse_card_links_and_nodes(entry)
            if sig is not None:
                self._kb_card_cache[entry.path] = (sig, raw_related, capped_ids)
        filtered = tuple(
            rel for rel in raw_related if rel in known_rel_paths and rel != entry.relative_path
        )
        return (filtered, capped_ids)

    def _cached_standalone_checker_report(
        self,
        report_path: Path,
        *,
        fallback_number: int,
    ) -> tuple[str, int, tuple[StandaloneNodeVerdict, ...], str]:
        """Cache standalone `sidecar-checker` Markdown verdict parsing by `mtime_ns`."""
        sig = file_stat_signature(report_path)
        if (
            sig is not None
            and (cached := self._chk_report_cache.get(report_path)) is not None
            and cached[0] == sig
        ):
            return (cached[1], cached[2], cached[3], cached[4])
        parsed = parse_standalone_checker_report(report_path, fallback_number=fallback_number)
        if sig is not None:
            self._chk_report_cache[report_path] = (sig, *parsed)
        return parsed

    def _cached_watchdog_report_node(
        self,
        report_path: Path,
        *,
        fallback_number: int,
        is_intervention: bool,
        reflection_interval: int,
        history_flag: bool | None,
        language: UiLanguage,
    ) -> WatchdogAuditNode:
        """Cache Watchdog audit/reflection Markdown node parsing by `mtime_ns`."""
        sig = file_stat_signature(report_path)
        interval_key = -1 if history_flag is not None else reflection_interval
        cache_key = (report_path, is_intervention, history_flag, interval_key, language)
        if (
            sig is not None
            and (cached := self._wd_node_cache.get(cache_key)) is not None
            and cached[0] == sig
        ):
            return cached[1]
        node = parse_watchdog_report_node(
            report_path,
            fallback_number=fallback_number,
            is_intervention=is_intervention,
            reflection_interval=reflection_interval,
            history_flag=history_flag,
            language=language,
        )
        if sig is not None:
            self._wd_node_cache[cache_key] = (sig, node)
        return node

    # ------------------------------------------------------------------
    # Family projection builders
    # ------------------------------------------------------------------

    def _build_knowledge_projection(
        self,
        *,
        mode: str,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project 9-section knowledge cards, Section 8 cross-links, and 3-stage curation team cards."""
        is_zh = language == "zh"
        session_cards = [e for e in knowledge_entries if e.source == "session"]
        active_cards = session_cards or list(knowledge_entries)
        known_rel_paths = {e.relative_path for e in active_cards}
        curation_turn = (
            int(raw_ckpt.get("curation_turn_number") or 0)
            if isinstance(raw_ckpt, Mapping)
            and isinstance(raw_ckpt.get("curation_turn_number"), int)
            else 0
        )
        origin_literal: Literal["live", "distill", "survey"] = (
            "distill" if mode == "distill" else ("survey" if mode == "survey" else "live")
        )

        card_nodes: list[KnowledgeCardNode] = []
        total_scripts = 0
        for entry in active_cards:
            scripts = tuple(Path(asset.relative_path).name for asset in entry.companion_assets)
            total_scripts += len(scripts)
            related, empirical_ids = self._cached_card_links_and_nodes(entry, known_rel_paths)
            card_nodes.append(
                KnowledgeCardNode(
                    entry=entry,
                    script_names=scripts,
                    related_rel_paths=related,
                    empirical_node_ids=empirical_ids,
                    origin_kind=origin_literal,
                    curation_turn=curation_turn,
                    verified_by_checker=True,
                )
            )

        processed_ids = (
            [str(x) for x in raw_ckpt.get("processed_node_ids", ()) if x is not None]
            if isinstance(raw_ckpt, Mapping)
            and isinstance(raw_ckpt.get("processed_node_ids"), list)
            else []
        )
        settled_nodes = [
            it
            for it in target_items
            if it.exploration_id
            and it.exploration_id != BASELINE_ID
            and it.status in ("mature", "retired", "rejected")
        ]
        mature_nodes = [it for it in settled_nodes if it.status == "mature"]
        pending_batch = max(0, len(settled_nodes) - len(processed_ids))

        if origin_literal == "live":
            src_title = target_name or translate("Parent session", language)
            src_header_left = translate("Empirical stream", language)
            src_header_right = (
                f"{len(mature_nodes)} {translate('Mature', language)}"
                if mature_nodes
                else f"{len(target_items)} {translate('nodes', language)}"
            )
            src_status = (
                f"已归档 {min(len(settled_nodes), len(processed_ids))}/{len(settled_nodes)} 节点"
                + (f"  待整理 {pending_batch}" if pending_batch > 0 else "")
                if is_zh
                else f"Curated {min(len(settled_nodes), len(processed_ids))}/{len(settled_nodes)} nodes"
                + (f"  {pending_batch} new" if pending_batch > 0 else "")
            )
            src_action = target_click_action
        elif origin_literal == "distill":
            ref_dirs = resolve_sidecar_reference_dirs(session_directory, raw_ckpt)
            ref_names = extract_reference_names(session_directory, raw_ckpt) or tuple(
                d.name for d in ref_dirs
            )
            agg_nodes = 0
            agg_mature = 0
            for r_dir in ref_dirs or ((target_dir,) if target_dir is not None else ()):
                r_items, _, _, _ = self._read_target_pool(r_dir)
                agg_nodes += len(r_items)
                agg_mature += sum(1 for it in r_items if it.status == "mature")
            src_title = (
                ", ".join(ref_names[:2]) + (f" +{len(ref_names) - 2}" if len(ref_names) > 2 else "")
                if ref_names
                else (target_name or translate("Reference sessions", language))
            )
            src_header_left = translate("Reference archive", language)
            src_header_right = (
                f"{len(ref_names)} 场会话"
                if (is_zh and ref_names)
                else (f"{len(ref_names)} runs" if ref_names else "")
            )
            src_status = (
                (
                    f"共 {agg_nodes} 节点（{agg_mature} 已成熟）"
                    if agg_mature > 0
                    else f"跨分支对照提炼（{agg_nodes} 节点）"
                )
                if (is_zh and agg_nodes > 0)
                else (
                    (
                        f"{agg_nodes} nodes ({agg_mature} mature)"
                        if agg_mature > 0
                        else f"Cross-branch distillation ({agg_nodes} nodes)"
                    )
                    if agg_nodes > 0
                    else translate("Completed session distillation", language)
                )
            )
            src_action = target_click_action
        else:
            lit_dir, repos_dir = resolve_cache_subdirs(session_directory)
            disk_lit, disk_repos = count_cached_corpus_entries(
                literature_dir=lit_dir,
                repos_dir=repos_dir,
                session_dir=session_directory,
            )
            ckpt_lit = (
                len(raw_lit)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_lit := raw_ckpt.get("cached_literature"), list)
                else 0
            )
            ckpt_repos = (
                len(raw_repos)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_repos := raw_ckpt.get("cached_repos"), list)
                else 0
            )
            topics_n = (
                len(raw_topics)
                if isinstance(raw_ckpt, Mapping)
                and isinstance(raw_topics := raw_ckpt.get("screened_topics"), list)
                else 0
            )
            cache_lit = max(disk_lit, ckpt_lit)
            cache_repos = max(disk_repos, ckpt_repos)
            src_title = "多源文献与开源仓库缓存" if is_zh else "Primary literature & source cache"
            src_header_left = translate("Survey sources", language)
            src_header_right = (
                (
                    f"{topics_n} 主题"
                    if topics_n > 0
                    else (
                        f"{cache_lit + cache_repos} 份源" if (cache_lit + cache_repos) > 0 else ""
                    )
                )
                if is_zh
                else (
                    f"{topics_n} topics"
                    if topics_n > 0
                    else (
                        f"{cache_lit + cache_repos} sources"
                        if (cache_lit + cache_repos) > 0
                        else ""
                    )
                )
            )
            src_status = (
                f"文献 {cache_lit} 篇  源码仓 {cache_repos} 个"
                if (is_zh and (cache_lit or cache_repos))
                else (
                    f"{cache_lit} papers  {cache_repos} repos"
                    if (cache_lit or cache_repos)
                    else translate("Multi-source literature & code survey", language)
                )
            )
            src_action = "detail_tab:shared-tab" if (session_directory / "shared").is_dir() else ""

        categories_count = len({n.entry.category for n in card_nodes})
        kb_dir = resolve_session_knowledge_directory(session_directory, raw_ckpt)
        out_title = (
            f"{kb_dir.parent.name}/knowledge" if kb_dir.name == KNOWLEDGE_DIR_NAME else kb_dir.name
        )
        out_header_right = (
            f"第 {curation_turn} 轮"
            if (is_zh and curation_turn > 0)
            else (f"Turn {curation_turn}" if curation_turn > 0 else "")
        )
        out_status = (
            f"{len(card_nodes)} 篇九小节卡  {categories_count} 分类  +{total_scripts} 脚本"
            if is_zh
            else f"{len(card_nodes)} cards  {categories_count} topics  +{total_scripts} scripts"
        )

        context_cards = (
            TeamContextCard(
                column="upstream",
                group_title="Upstream input",
                title=src_title,
                header_left=src_header_left,
                header_right=src_header_right,
                status_glyph="●" if pending_batch > 0 else "✓",
                status_text=src_status,
                color=COLOR_SKY if pending_batch > 0 else COLOR_BLUE,
                muted=False,
                click_action=src_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Verification & cards",
                title=out_title,
                header_left="✓ Checker" if card_nodes else translate("Knowledge", language),
                header_right=out_header_right,
                status_glyph="✓" if card_nodes else "◌",
                status_text=out_status,
                color=COLOR_GREEN if card_nodes else COLOR_SLATE,
                muted=not bool(card_nodes),
                click_action="detail_tab:knowledge-tab" if card_nodes else "",
            ),
        )
        return SidecarViewProjection(
            family="knowledge",
            mode=mode,
            target_session_directory=target_dir,
            target_session_name=target_name,
            knowledge_nodes=tuple(card_nodes),
            team_context_cards=context_cards,
        )

    def _build_checker_projection(
        self,
        *,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_by_id: Mapping[str, ExplorationItem],
        target_baselines: Mapping[ComparisonKey, MeasuredBaseline],
        target_records: Mapping[str, tuple[Path, Path]],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        knowledge_entries: Sequence[KnowledgeEntry],
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project attached or standalone `--reference` blind reviews for `sidecar-checker`."""
        is_zh = language == "zh"
        is_attached = resolve_enclosing_parent_session_dir(session_directory.resolve()) is not None
        durations_by_item, _ = read_checker_durations(session_directory)
        states = read_json_object(
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        live_reviewing_by_item: dict[str, tuple[str, str]] = {}
        checker_models_by_agent: dict[str, str] = {}
        latest_checker_agent = ""
        latest_checker_rank = (-1, -1, -(10**9))
        if isinstance(states, Mapping) and isinstance(mem_list := states.get("members"), list):
            for raw_m in mem_list:
                if not isinstance(raw_m, Mapping):
                    continue
                ag = str(raw_m.get("agent") or "").strip()
                wg = str(raw_m.get("workgroup") or "").strip()
                mdl = clean_model_label(str(raw_m.get("model") or ""))
                if ag and mdl:
                    checker_models_by_agent[ag] = mdl
                if wg == "checkers" and ag:
                    _, seat_n, gen_n = parse_member_seat_and_generation(ag)
                    rank = (int(raw_m.get("state") != "retired"), gen_n, -seat_n)
                    if rank > latest_checker_rank:
                        latest_checker_rank = rank
                        latest_checker_agent = ag
                if str(raw_m.get("state") or "") not in ("running", "queued"):
                    continue
                raw_ids = raw_m.get("item_ids")
                if isinstance(raw_ids, list):
                    for rid in raw_ids:
                        if rid is not None and str(rid):
                            live_reviewing_by_item[str(rid)] = (ag, mdl)
        if not latest_checker_agent and isinstance(raw_ckpt, Mapping):
            raw_ck = str(raw_ckpt.get("checker_name") or "").strip()
            if raw_ck:
                _, bare_ck = split_member_reference(raw_ck)
                latest_checker_agent = bare_ck or raw_ck

        standalone_by_id: dict[str, StandaloneNodeVerdict] = {}
        unmatched_reports: list[tuple[Path, str, int, str]] = []
        if not is_attached:
            for idx, r_path in enumerate(report_paths):
                chk_ag, rev_num, parsed_verdicts, report_title = (
                    self._cached_standalone_checker_report(
                        r_path,
                        fallback_number=idx + 1,
                    )
                )
                if parsed_verdicts:
                    for sv in parsed_verdicts:
                        standalone_by_id[sv.exploration_id] = sv
                else:
                    unmatched_reports.append((r_path, chk_ag, rev_num, report_title))

        included_ids: set[str] = set()
        reviewed_items: list[ExplorationItem] = []
        for item in target_items:
            eid = item.exploration_id
            if eid is None:
                continue
            if is_attached:
                in_live_review = (
                    eid in live_reviewing_by_item or item.status == "pending_confirmation"
                )
                was_checked = (
                    bool(item.checker_name)
                    or eid in durations_by_item
                    or item.status in ("mature", "rejected")
                )
            else:
                in_live_review = eid in live_reviewing_by_item
                was_checked = eid in standalone_by_id
            if in_live_review or was_checked:
                included_ids.add(eid)
                reviewed_items.append(item)

        def nearest_included_ancestors(item: ExplorationItem) -> tuple[str, ...]:
            resolved: list[str] = []
            for direct_pid in item.parent_exploration_ids:
                if direct_pid in included_ids:
                    key = f"chk:{direct_pid}"
                    if key not in resolved:
                        resolved.append(key)
                    continue
                queue = [direct_pid]
                seen: set[str] = set()
                while queue:
                    anc_id = queue.pop(0)
                    if anc_id in seen:
                        continue
                    seen.add(anc_id)
                    if anc_id in included_ids:
                        key = f"chk:{anc_id}"
                        if key not in resolved:
                            resolved.append(key)
                    elif (anc_item := target_by_id.get(anc_id)) is not None:
                        queue.extend(anc_item.parent_exploration_ids)
            return tuple(resolved)

        verdict_nodes: list[CheckerVerdictNode] = []
        adopted_total = 0
        stepping_total = 0
        rejected_total = 0
        pending_ids: list[str] = []

        for item in reviewed_items:
            eid = item.exploration_id
            assert eid is not None
            live_chk = live_reviewing_by_item.get(eid)
            dur_entry = durations_by_item.get(eid)
            standalone_v = standalone_by_id.get(eid)
            report_path: Path | None = None
            review_num: int | None = None
            verdict_reason = ""

            if live_chk is not None or (is_attached and item.status == "pending_confirmation"):
                verdict: CheckerVerdictKind = "reviewing"
                pending_ids.append(eid)
            elif not is_attached and standalone_v is not None:
                report_path = standalone_v.report_path
                review_num = standalone_v.review_number
                verdict_reason = standalone_v.reason
                if standalone_v.approved:
                    if eid == BASELINE_ID or item.adopted_conditions:
                        verdict = "adopted"
                        adopted_total += 1
                    else:
                        verdict = "stepping_stone"
                        stepping_total += 1
                else:
                    verdict = "rejected"
                    rejected_total += 1
            elif item.status == "mature":
                if eid == BASELINE_ID or item.adopted_conditions:
                    verdict = "adopted"
                    adopted_total += 1
                else:
                    verdict = "stepping_stone"
                    stepping_total += 1
            else:
                verdict = "rejected"
                rejected_total += 1

            _, author_ag = split_member_reference(item.explorer_name)
            _, saved_chk_ag = split_member_reference(item.checker_name)
            if live_chk is not None:
                chk_ag = live_chk[0]
                chk_mdl = live_chk[1] or checker_models_by_agent.get(chk_ag, "")
            elif standalone_v is not None:
                chk_ag = standalone_v.checker_agent
                chk_mdl = checker_models_by_agent.get(chk_ag, "") or (
                    dur_entry[1] if dur_entry is not None else ""
                )
            else:
                chk_ag = saved_chk_ag or (dur_entry[0] if dur_entry is not None else "")
                chk_mdl = clean_model_label(item.checker_model) or (
                    dur_entry[1] if dur_entry is not None else ""
                )

            review_sec = dur_entry[2] if dur_entry is not None else None
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key=f"chk:{eid}",
                    verdict=verdict,
                    parent_keys=nearest_included_ancestors(item),
                    title=item.name,
                    item=item,
                    report_path=report_path,
                    review_number=review_num,
                    verdict_reason=verdict_reason,
                    author_agent=author_ag or (item.explorer_name or ""),
                    author_model=clean_model_label(item.explorer_model),
                    checker_agent=chk_ag,
                    checker_model=chk_mdl,
                    review_seconds=review_sec,
                    adopted_conditions=tuple(item.adopted_conditions),
                )
            )

        for r_path, chk_ag, rev_num, report_title in unmatched_reports:
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key=f"chk-rep:{r_path.name}",
                    verdict="adopted",
                    parent_keys=(),
                    title=report_title,
                    report_path=r_path,
                    review_number=rev_num,
                    checker_agent=chk_ag,
                    checker_model=checker_models_by_agent.get(chk_ag, ""),
                )
            )

        session_kb = [e for e in knowledge_entries if e.source == "session"]
        if not session_kb and is_attached and target_dir is not None:
            session_kb = KnowledgeStore(target_dir).list_session()
        if session_kb and is_attached:
            kb_scripts = sum(len(e.companion_assets) for e in session_kb)
            anchor_parent = ("chk:0",) if "0" in included_ids else ()
            kb_author = resolve_companion_knowledge_agent(target_dir)
            verdict_nodes.append(
                CheckerVerdictNode(
                    node_key="chk-kb:session",
                    verdict="knowledge_verified",
                    parent_keys=anchor_parent,
                    title=(
                        f"九小节本场知识库盲审通过（{len(session_kb)} 篇卡片）"
                        if is_zh
                        else f"Verified 9-section session knowledge ({len(session_kb)} cards)"
                    ),
                    knowledge_entry=session_kb[0],
                    author_agent=kb_author,
                    checker_agent=latest_checker_agent or "checker-1",
                    knowledge_card_count=len(session_kb),
                    knowledge_script_count=kb_scripts,
                )
            )

        total_settled = adopted_total + stepping_total + rejected_total
        if pending_ids:
            queue_status = (
                f"在审 {', '.join('#' + pid for pid in pending_ids[:3])}  已裁决 {total_settled}"
                if is_zh
                else f"In review {', '.join('#' + pid for pid in pending_ids[:3])}  {total_settled} settled"
            )
        elif total_settled > 0 or is_attached:
            queue_status = (
                f"已通过 {adopted_total}  垫脚石 {stepping_total}"
                + (f"  未通过 {rejected_total}" if rejected_total else "")
                if is_zh
                else f"{adopted_total} adopted  {stepping_total} step"
                + (f"  {rejected_total} rejected" if rejected_total else "")
            )
        else:
            cand_n = len(target_items)
            queue_status = (
                f"独立盲审目标（共 {cand_n} 节点）"
                if is_zh
                else f"Standalone audit target ({cand_n} nodes)"
            )

        team_cards: list[TeamContextCard] = [
            TeamContextCard(
                column="upstream",
                group_title="Pending review queue",
                title=target_name or translate("Candidate queue", language),
                header_left=translate("Node verification", language),
                header_right=(
                    f"待审 {len(pending_ids)}"
                    if (is_zh and pending_ids)
                    else (f"{len(pending_ids)} active" if pending_ids else "")
                ),
                status_glyph="●" if pending_ids else ("✓" if total_settled > 0 else "◌"),
                status_text=queue_status,
                color=COLOR_SKY
                if pending_ids
                else (COLOR_GREEN if total_settled > 0 else COLOR_BLUE),
                working=bool(pending_ids),
                item_ids=tuple(pending_ids),
                click_action=target_click_action,
            )
        ]
        if session_kb and is_attached:
            kb_scripts = sum(len(e.companion_assets) for e in session_kb)
            team_cards.append(
                TeamContextCard(
                    column="upstream",
                    group_title="Pending review queue",
                    title="本场九小节知识校验" if is_zh else "9-section knowledge review",
                    header_left=translate("Knowledge", language),
                    header_right=f"{len(session_kb)} 篇" if is_zh else f"{len(session_kb)} cards",
                    status_glyph="✓",
                    status_text=(
                        f"{len(session_kb)} 篇结构与链接全绿  +{kb_scripts} 脚本"
                        if is_zh
                        else f"{len(session_kb)} verified cards  +{kb_scripts} scripts"
                    ),
                    color=COLOR_BLUE,
                    click_action="detail_tab:knowledge-tab",
                )
            )
        if not is_attached and report_paths:
            latest_verif = (
                int(raw_ckpt.get("verification_number") or len(report_paths))
                if isinstance(raw_ckpt, Mapping)
                else len(report_paths)
            )
            team_cards.append(
                TeamContextCard(
                    column="downstream",
                    group_title="Verification & cards",
                    title="独立盲审裁决报告" if is_zh else "Blind verification reports",
                    header_left=translate("Review report", language),
                    header_right=f"#{latest_verif}",
                    status_glyph="✓",
                    status_text=(
                        f"已发布 {len(report_paths)} 份报告（核验 {total_settled} 节点）"
                        if is_zh
                        else f"{len(report_paths)} reports ({total_settled} nodes audited)"
                    ),
                    color=COLOR_GREEN,
                    click_action="detail_tab:watchdog-tab",
                )
            )

        return SidecarViewProjection(
            family="checker",
            mode="checker",
            target_session_directory=target_dir,
            target_session_name=target_name,
            checker_nodes=tuple(verdict_nodes),
            team_context_cards=tuple(team_cards),
            target_items_by_id=target_by_id,
            target_baselines=target_baselines,
            target_record_paths=target_records,
        )

    def _build_watchdog_projection(
        self,
        *,
        session_directory: Path,
        target_dir: Path | None,
        target_name: str,
        target_items: Sequence[ExplorationItem],
        target_click_action: str,
        raw_ckpt: Mapping[str, Any] | None,
        report_paths: Sequence[Path],
        language: UiLanguage,
    ) -> SidecarViewProjection:
        """Project Watchdog supervision & reflection timeline and live target-session pulse cards."""
        is_zh = language == "zh"
        wd_owner_dir = (
            target_dir
            if (
                target_dir
                and (target_dir / "watchdog").is_dir()
                and not (session_directory / "watchdog" / "published.json").is_file()
            )
            else session_directory
        )
        interventions_set = set(read_watchdog_index_names(wd_owner_dir, interventions=True))
        refl_interval = resolve_watchdog_reflection_interval(
            target_dir or session_directory,
            session_directory,
            raw_ckpt,
        )
        history_reflections: dict[int, bool] = {}
        if isinstance(raw_ckpt, Mapping) and isinstance(
            hist := raw_ckpt.get("checkin_history"), list
        ):
            for entry in hist:
                if isinstance(entry, Mapping) and isinstance(entry.get("review_number"), int):
                    history_reflections[int(entry["review_number"])] = bool(
                        entry.get("is_reflection")
                    )

        audit_nodes: list[WatchdogAuditNode] = []
        refl_counter = 0
        for idx, path in enumerate(report_paths):
            is_interv = path.name in interventions_set
            expected_num = extract_watchdog_review_number(path, fallback=idx + 1)
            node = self._cached_watchdog_report_node(
                path,
                fallback_number=expected_num,
                is_intervention=is_interv,
                reflection_interval=refl_interval,
                history_flag=history_reflections.get(expected_num),
                language=language,
            )
            if node.is_reflection:
                refl_counter += 1
                if node.reflection_cycle != refl_counter:
                    node = replace(node, reflection_cycle=refl_counter)
            audit_nodes.append(node)

        mature_n = sum(1 for it in target_items if it.status == "mature")
        running_ids = [
            it.exploration_id
            for it in target_items
            if it.exploration_id and it.status == "experimenting"
        ]
        queued_ids = [
            it.exploration_id
            for it in target_items
            if it.exploration_id and it.status == "queued_for_experiment"
        ]
        exploring_n = sum(1 for it in target_items if it.status == "exploring")

        target_states = (
            read_json_object(target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
            if target_dir is not None
            else None
        )
        lease_units: list[str] = []
        if isinstance(target_states, Mapping) and isinstance(
            leases := target_states.get("hardware_leases"), list
        ):
            for ls in leases:
                if isinstance(ls, Mapping):
                    lid = str(ls.get("item_id") or "")
                    if lid and lid not in running_ids:
                        running_ids.append(lid)
                    if isinstance(us := ls.get("units"), list):
                        for u in us:
                            if u and str(u) not in lease_units:
                                lease_units.append(str(u))

        latest_num = (
            audit_nodes[-1].review_number
            if audit_nodes
            else (int(raw_ckpt.get("review_number") or 0) if isinstance(raw_ckpt, Mapping) else 0)
        )
        posture = (
            str(raw_ckpt.get("horizon_mode") or "normal")
            if isinstance(raw_ckpt, Mapping)
            else "normal"
        )
        snoozed_count = (
            len(raw_snoozed)
            if isinstance(raw_ckpt, Mapping)
            and isinstance(raw_snoozed := raw_ckpt.get("snoozed_member_steps"), Mapping)
            else 0
        )
        next_refl = ((latest_num // refl_interval) + 1) * refl_interval if refl_interval > 0 else 0
        interv_count = sum(1 for n in audit_nodes if n.is_intervention)

        pulse_title = target_name or translate("Monitored target session", language)
        frontier_status = (
            f"已成熟 {mature_n}/{len(target_items)} 节点  探索中 {exploring_n}"
            if is_zh
            else f"{mature_n}/{len(target_items)} mature  {exploring_n} exploring"
        )
        if running_ids:
            run_tag = ", ".join(f"#{rid}" for rid in running_ids[:2])
            q_tag = (
                (f"  排队 {len(queued_ids)}" if is_zh else f"  {len(queued_ids)} queued")
                if queued_ids
                else ""
            )
            queue_status = f"实验中 {run_tag}{q_tag}" if is_zh else f"Running {run_tag}{q_tag}"
            queue_color = COLOR_SKY
        elif queued_ids:
            q_list = ", ".join(f"#{qid}" for qid in queued_ids[:3])
            queue_status = f"排队待测 {q_list}" if is_zh else f"Queued {q_list}"
            queue_color = COLOR_AMBER
        else:
            queue_status = "评测队列空闲" if is_zh else "Evaluation queue idle"
            queue_color = COLOR_GREEN

        posture_zh = {"tight": "紧盯", "normal": "常规脉冲", "relaxed": "宽距静默"}.get(
            posture, posture
        )
        cadence_status = (
            (
                f"{posture_zh}  每{refl_interval}轮反思  下次 #{next_refl}"
                if refl_interval > 0
                else f"{posture_zh}  已干预 {interv_count} 次"
            )
            if is_zh
            else (
                f"{posture}  reflect/{refl_interval}  next #{next_refl}"
                if refl_interval > 0
                else f"{posture}  {interv_count} interventions"
            )
        )
        cadence_right = (
            (f"免打扰 {snoozed_count} 席" if is_zh else f"{snoozed_count} snoozed")
            if snoozed_count > 0
            else (
                f"干预 {interv_count}/{len(audit_nodes)}"
                if is_zh
                else f"act {interv_count}/{len(audit_nodes)}"
            )
        )

        team_cards = (
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=pulse_title,
                header_left=translate("Frontier & seats", language),
                header_right=f"#{latest_num}" if latest_num > 0 else "",
                status_glyph="●" if exploring_n > 0 else "✓",
                status_text=frontier_status,
                color=COLOR_BLUE,
                click_action=target_click_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=(
                    ", ".join(lease_units[:1])
                    if lease_units
                    else ("实验与硬件队列" if is_zh else "Experiment & lease queue")
                ),
                header_left=translate("Eval pipeline", language),
                header_right=(
                    f"{len(lease_units)} 槽占用"
                    if (is_zh and lease_units)
                    else (f"{len(lease_units)} leased" if lease_units else "")
                ),
                status_glyph="●" if running_ids else ("◷" if queued_ids else "✓"),
                status_text=queue_status,
                color=queue_color,
                item_ids=tuple(running_ids[:2]),
                click_action=target_click_action,
            ),
            TeamContextCard(
                column="downstream",
                group_title="Monitored target session",
                title=(
                    audit_nodes[-1].headline
                    if audit_nodes
                    else ("战略反思与熔断节律" if is_zh else "Reflection & circuit-breaker cadence")
                ),
                header_left=translate("Reflection cadence", language),
                header_right=cadence_right,
                status_glyph="★" if (audit_nodes and audit_nodes[-1].is_reflection) else "●",
                status_text=cadence_status,
                color=COLOR_LAVENDER,
                click_action="detail_tab:watchdog-tab" if audit_nodes else "",
            ),
        )
        return SidecarViewProjection(
            family="watchdog",
            mode="watchdog",
            target_session_directory=target_dir,
            target_session_name=target_name,
            watchdog_nodes=tuple(audit_nodes),
            team_context_cards=team_cards,
        )
