# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Natural-language situational check-in briefing and read-only global Stigmergy snapshot builders.

Eliminates sycophancy bias, single-baseline reference illusions, and robotic JSON/tag-wall
numbness with zero LLM token overhead:
  1. `build_zero_prose_telemetry_header(...)` feeds `Checker`, `Watchdog`, and `RsiDefaultWorkflow`
     a clear, conversational human-lead situational briefing grounded 100% in raw on-disk facts
     (zero author self-praise): worker vs oversight LLM spend share (`Watchdog` + `Checker` +
     outer `Supervisor`), `#0` vs frontier vs external floor/target gaps (calling out any untouched
     stronger external floor or cloned repo), workspace and `shared/` code footprint, per-node
     duration/token/USD and multi-anchor measurements (`vs #0`, `vs parent`, `vs Floor`,
     `vs Target`), raw `git diff --numstat` + untracked files, and live `InFlightPulseMonitor`
     context-compaction, unprobed-write, and tool-error streaks.
  2. `build_global_situation_snapshot(...)` projects the shared on-disk Stigmergy state onto a
     readable live team status note for `Coordinator` whenever the human operator interacts or
     tasks are revised, without placing `Coordinator` in the critical path of worker slots.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import WorkflowConfig
from forersi.utils.prompt_renderer import format_human_wake_reasons
from forersi.utils.research_fetch import (
    NETWORK_REACHABILITY_ENV_VAR,
    count_cached_corpus_entries,
    extract_session_untested_leads,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentMetricResult,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    collect_workspace_code_footprint,
    compute_settled_since_primary_advance,
    count_trailing_local_self_retirements,
    count_trailing_zero_hardware_retirements,
    is_zero_hardware_local_retirement,
)
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    build_reference_match_tokens,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    count_nodes_referencing_token,
    evaluate_landmark_gaps,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.workflow_runtimes.oversight_spend import (
    OversightSpendBreakdown,
    collect_richer_session_usage,
    compute_oversight_spend_breakdown,
    format_oversight_split_clause,
    read_checkpoint_json,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.task_state import (
    REFERENCE_LANDMARKS_FILENAME,
    ReferenceLandmark,
    read_latest_task_revision,
    read_reference_landmarks,
    read_task_stop,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_change_ledger import (
    WORKSPACE_PATCH_FILENAME,
    collect_session_shared_diff_lines,
    collect_subsystem_caller_graph,
    collect_workspace_file_deltas,
    collect_workspace_numstat_lines,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_global_situation_snapshot",
    "build_zero_prose_telemetry_header",
    "collect_session_telemetry_metrics",
    "summarize_full_evaluation_durations",
]

_SETTLED_CACHE_MAXSIZE = 512
_SETTLED_CACHE_LOCK = threading.Lock()
_SETTLED_FILE_DELTAS_CACHE: OrderedDict[tuple[object, ...], tuple[tuple[str, int, int], ...]] = (
    OrderedDict()
)
_SETTLED_NUMSTAT_CACHE: OrderedDict[tuple[object, ...], tuple[str, ...]] = OrderedDict()


def _immutable_item_fingerprint(item: ExplorationItem | None) -> str | None:
    """Return a stable content fingerprint strictly for settled `mature` or `retired` nodes."""
    if item is None or item.status not in ("mature", "retired"):
        return None
    fp = (item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint or "").strip()
    return fp or None


def _workspace_file_deltas(
    item: ExplorationItem,
    *,
    ws_path: Path | None,
    parent_item: ExplorationItem | None,
    base_ws: Path | None,
    base_fp: str | None,
    archived_patch_path: Path | None,
) -> tuple[tuple[str, int, int], ...]:
    """Compute `(relative_path, added_lines, deleted_lines)` with O(1) memoization on immutable settled nodes."""
    node_fp = _immutable_item_fingerprint(item)
    parent_fp = _immutable_item_fingerprint(parent_item)
    can_cache = bool(node_fp) and (parent_item is None or bool(parent_fp))
    ws_alive = bool(ws_path is not None and ws_path.is_dir())
    base_alive = bool(base_ws is not None and base_ws.is_dir())
    patch_file = (
        archived_patch_path
        if (archived_patch_path is not None and archived_patch_path.is_file())
        else None
    )
    cache_key: tuple[object, ...] | None = None
    if can_cache and (ws_alive or patch_file is not None):
        patch_mtime = 0
        if not ws_alive and patch_file is not None:
            with suppress(OSError):
                patch_mtime = patch_file.stat().st_mtime_ns
        cache_key = (
            str(ws_path) if ws_path is not None else "",
            ws_alive,
            node_fp,
            str(base_ws) if base_ws is not None else "",
            base_alive,
            parent_fp or (base_fp or ""),
            str(patch_file) if patch_file is not None else "",
            patch_mtime,
        )
        with _SETTLED_CACHE_LOCK:
            if (cached := _SETTLED_FILE_DELTAS_CACHE.get(cache_key)) is not None:
                _SETTLED_FILE_DELTAS_CACHE.move_to_end(cache_key)
                return cached

    computed = collect_workspace_file_deltas(
        ws_path,
        baseline_workspace_path=base_ws,
        baseline_fingerprint=base_fp,
        archived_patch_path=patch_file,
    )
    if cache_key is not None:
        with _SETTLED_CACHE_LOCK:
            _SETTLED_FILE_DELTAS_CACHE[cache_key] = computed
            _SETTLED_FILE_DELTAS_CACHE.move_to_end(cache_key)
            while len(_SETTLED_FILE_DELTAS_CACHE) > _SETTLED_CACHE_MAXSIZE:
                _SETTLED_FILE_DELTAS_CACHE.popitem(last=False)
    return computed


def _workspace_numstat_lines(
    item: ExplorationItem,
    *,
    ws_path: Path,
    parent_item: ExplorationItem | None,
    base_ws: Path | None,
    base_fp: str | None,
    archived_patch_path: Path | None,
    baseline_label: str,
) -> list[str]:
    """Render per-file `+added/-deleted` numstat lines with O(1) memoization on immutable settled nodes."""
    node_fp = _immutable_item_fingerprint(item)
    parent_fp = _immutable_item_fingerprint(parent_item)
    can_cache = bool(node_fp) and (parent_item is None or bool(parent_fp))
    ws_alive = ws_path.is_dir()
    base_alive = bool(base_ws is not None and base_ws.is_dir())
    patch_file = (
        archived_patch_path
        if (archived_patch_path is not None and archived_patch_path.is_file())
        else None
    )
    cache_key: tuple[object, ...] | None = None
    if can_cache and (ws_alive or patch_file is not None):
        patch_mtime = 0
        if not ws_alive and patch_file is not None:
            with suppress(OSError):
                patch_mtime = patch_file.stat().st_mtime_ns
        cache_key = (
            str(ws_path),
            ws_alive,
            node_fp,
            str(base_ws) if base_ws is not None else "",
            base_alive,
            parent_fp or (base_fp or ""),
            str(patch_file) if patch_file is not None else "",
            patch_mtime,
            baseline_label,
        )
        with _SETTLED_CACHE_LOCK:
            if (cached := _SETTLED_NUMSTAT_CACHE.get(cache_key)) is not None:
                _SETTLED_NUMSTAT_CACHE.move_to_end(cache_key)
                return list(cached)

    rendered = collect_workspace_numstat_lines(
        ws_path,
        baseline_workspace_path=base_ws,
        baseline_fingerprint=base_fp,
        archived_patch_path=patch_file,
        baseline_label=baseline_label,
    )
    if cache_key is not None:
        with _SETTLED_CACHE_LOCK:
            _SETTLED_NUMSTAT_CACHE[cache_key] = tuple(rendered)
            _SETTLED_NUMSTAT_CACHE.move_to_end(cache_key)
            while len(_SETTLED_NUMSTAT_CACHE) > _SETTLED_CACHE_MAXSIZE:
                _SETTLED_NUMSTAT_CACHE.popitem(last=False)
    return rendered


# ------------------------------------------------------------------
# Primary first-screen situational briefing and global Stigmergy builders
# ------------------------------------------------------------------


def build_zero_prose_telemetry_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    pulses: Sequence[MemberInFlightPulse] = (),
    wake_reasons: Sequence[str] = (),
    prior_expectation: Mapping[str, object] | None = None,
    first_lap_summary: Mapping[str, object] | None = None,
    network_reachability: str | None = None,
    principle_reanchor_paths: Sequence[str] = (),
    companion_session_directory: Path | None = None,
    review_tree_delta: Mapping[str, object] | None = None,
) -> str:
    """Render an objective, conversational on-disk situational briefing free of author self-praise."""
    resolved = session_directory.expanduser().resolve()
    db_path = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    items: list[ExplorationItem] = []
    pool: ExplorationPool | None = None
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(resolved, read_only=True)
            items = pool.list()
    usage = collect_richer_session_usage(resolved, items=items)
    eff_budget = resolve_effective_session_budget_and_usage(resolved, own_usage=usage)
    spend_split = compute_oversight_spend_breakdown(
        resolved,
        usage,
        companion_session_directory=companion_session_directory,
    )
    landmarks = read_reference_landmarks(resolved)
    metrics = collect_session_telemetry_metrics(
        resolved,
        pulses=pulses,
        network_reachability=network_reachability,
        items=items,
        usage=usage,
        spend_split=spend_split,
    )
    frontier_rows, gain_by_item, baselines_by_key = summarize_frontier_ledger(
        items,
        landmarks=landmarks,
        session_directory=resolved,
    )

    settled_candidates = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    mature_candidates = [it for it in settled_candidates if it.status == "mature"]
    promo_rate = (
        f"{len(mature_candidates)}/{len(settled_candidates)}" if settled_candidates else "0/0"
    )
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}

    wake_clause = (
        f" Why I am checking in with you now: {format_human_wake_reasons(wake_reasons)}."
        if wake_reasons
        else ""
    )
    lines = [
        f"Here is the live on-disk picture for session `{resolved.name}` (please open the raw "
        f"code and `artifacts/` directly before reading any author narrative).{wake_clause}",
    ]

    # Block 1 (Screen-1 Top): Subsystem structural footprint, touched-directory sibling density,
    # parent baseline line delta, upstream/downstream symbol callers, and tree-digest delta.
    baseline_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_ws_lines: int | None = None
    if baseline_item and baseline_item.code_workspace_path:
        base_fp = collect_workspace_code_footprint(
            Path(baseline_item.code_workspace_path),
            workspace_fingerprint=_immutable_item_fingerprint(baseline_item),
        )
        if coerce_int(base_fp["source_files"]) > 0:
            base_ws_lines = coerce_int(base_fp["total_lines"])
    lead_item = next(
        (
            it
            for it in reversed(items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment", "experimenting")
            and it.code_workspace_path
            and Path(it.code_workspace_path).is_dir()
        ),
        baseline_item,
    )
    shared_dir = resolved / SHARED_DIR_NAME
    recent_shared = list_recent_shared_files(shared_dir)
    recent_shared_txt = (
        f"; recently touched in `shared/`: {', '.join(f'`{name}`' for name in recent_shared)}"
        if recent_shared
        else ""
    )
    if lead_item is not None and lead_item.code_workspace_path:
        lead_ws = Path(lead_item.code_workspace_path)
        lead_parent_id = lead_item.provisioned_from_parent_id or (
            lead_item.parent_exploration_ids[0] if lead_item.parent_exploration_ids else None
        )
        lead_parent = (
            items_by_id.get(lead_parent_id)
            if lead_parent_id
            else (baseline_item if lead_item.exploration_id != BASELINE_ID else None)
        )
        parent_ws = (
            Path(lead_parent.code_workspace_path)
            if lead_parent is not None and lead_parent.code_workspace_path
            else None
        )
        parent_ws_lines: int | None = None
        if parent_ws is not None and parent_ws.is_dir():
            parent_fp = collect_workspace_code_footprint(
                parent_ws,
                workspace_fingerprint=_immutable_item_fingerprint(lead_parent),
            )
            if coerce_int(parent_fp["source_files"]) > 0:
                parent_ws_lines = coerce_int(parent_fp["total_lines"])
        lead_deltas = (
            _workspace_file_deltas(
                lead_item,
                ws_path=lead_ws,
                parent_item=lead_parent,
                base_ws=parent_ws,
                base_fp=(
                    lead_parent.verified_workspace_fingerprint if lead_parent is not None else None
                ),
                archived_patch_path=None,
            )
            if lead_item.exploration_id != BASELINE_ID
            else ()
        )
        touched_rels = tuple(rel for rel, _, _ in lead_deltas)
        fp = collect_workspace_code_footprint(
            lead_ws,
            shared_directory=shared_dir,
            baseline_total_lines=base_ws_lines,
            parent_total_lines=parent_ws_lines,
            touched_relative_paths=touched_rels,
            workspace_fingerprint=_immutable_item_fingerprint(lead_item),
        )
        raw_top = fp["top_largest_files"]
        top_txt = (
            ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        delta_clauses: list[str] = []
        parent_delta_val = fp.get("delta_vs_parent_lines")
        if (
            isinstance(parent_delta_val, int)
            and lead_parent is not None
            and lead_parent.exploration_id != BASELINE_ID
        ):
            delta_clauses.append(
                f"{'+' if parent_delta_val >= 0 else ''}{parent_delta_val} lines vs parent `#{lead_parent.exploration_id}`"
            )
        delta_val = fp["delta_vs_baseline_lines"]
        if isinstance(delta_val, int):
            delta_clauses.append(f"{'+' if delta_val >= 0 else ''}{delta_val} lines vs `#0`")
        delta_txt = f" ({', '.join(delta_clauses)})" if delta_clauses else ""
        lines.append(
            f"- Codebase footprint on lead checkout `#{lead_item.exploration_id}`: "
            f"{fp['source_files']} source file(s) totaling {fp['total_lines']} lines{delta_txt}, "
            f"largest files: {top_txt}; `shared/` holds {fp['shared_files']} file(s) "
            f"({fp['shared_total_lines']} lines){recent_shared_txt}."
        )
        touched_dirs = fp.get("touched_directories")
        if isinstance(touched_dirs, list) and touched_dirs:
            dir_clauses: list[str] = []
            for entry in touched_dirs:
                if not isinstance(entry, Mapping):
                    continue
                d_name = str(entry.get("directory") or ".")
                d_files = coerce_int(entry.get("sibling_files"))
                d_lines = coerce_int(entry.get("total_lines"))
                d_top_raw = entry.get("largest_files")
                d_top = (
                    ", ".join(f"`{fn}` {lc}L" for fn, lc in d_top_raw)
                    if isinstance(d_top_raw, list) and d_top_raw
                    else "none"
                )
                dir_clauses.append(
                    f"`{d_name}` ({d_files} sibling file(s), {d_lines}L; top: {d_top})"
                )
            if dir_clauses:
                lines.append(
                    "- Touched subsystem directory structure: " + "; ".join(dir_clauses) + "."
                )
        if touched_rels:
            caller_graph = collect_subsystem_caller_graph(lead_ws, touched_rels)
            up_deps = caller_graph.get("upstream_dependencies") or ()
            down_callers = caller_graph.get("downstream_callers") or ()
            graph_parts: list[str] = []
            if isinstance(up_deps, Sequence) and up_deps:
                graph_parts.append(
                    "upstream local dependencies: " + ", ".join(f"`{dep}`" for dep in up_deps)
                )
            if isinstance(down_callers, Sequence) and down_callers:
                caller_items = [
                    f"`{sym}` (`{origin}`) -> {', '.join(f'`{c}`' for c in callers)}"
                    for sym, origin, callers in down_callers
                ]
                graph_parts.append("downstream callers/consumers: " + "; ".join(caller_items))
            if graph_parts:
                lines.append(
                    "- Modified symbol call-chain map on lead checkout: "
                    + " | ".join(graph_parts)
                    + "."
                )
    elif shared_dir.is_dir():
        fp = collect_workspace_code_footprint(None, shared_directory=shared_dir)
        lines.append(
            f"- Shared directory footprint: {fp['shared_files']} file(s) "
            f"({fp['shared_total_lines']} lines){recent_shared_txt}."
        )

    if review_tree_delta:
        cur_digest = str(review_tree_delta.get("tree_digest") or "")
        prev_digest = str(review_tree_delta.get("prior_tree_digest") or "")
        changed_since = review_tree_delta.get("changed_files")
        unchanged_count = coerce_int(review_tree_delta.get("unchanged_count"))
        if prev_digest:
            if cur_digest == prev_digest:
                lines.append(
                    f"- Tree digest since your last review (`{cur_digest}`): 0 files changed "
                    f"({unchanged_count} tracked workspace/`shared/` file(s) unchanged; skip re-reading untouched files)."
                )
            elif isinstance(changed_since, Sequence):
                shown_changed = ", ".join(f"`{p}`" for p in list(changed_since)[:10]) or "none"
                more_txt = f" (+{len(changed_since) - 10} more)" if len(changed_since) > 10 else ""
                lines.append(
                    f"- Tree digest delta since your last review (`{prev_digest}` -> `{cur_digest}`): "
                    f"{len(changed_since)} file(s) modified or added ({shown_changed}{more_txt}); "
                    f"{unchanged_count} file(s) unchanged."
                )

    # Block 2: Cumulative unmasked runtime, merged $80 budget ledger, and cumulative eval totals.
    companion_note = ""
    if eff_budget.is_coupled:
        budget_cap_note = (
            f" / {format_usd(eff_budget.budgets.cost_budget)} shared outer budget"
            if eff_budget.budgets.cost_budget is not None
            else ""
        )
        companion_note = (
            f", merged outer+inner ledger: "
            f"{format_token_count(eff_budget.combined_usage.total.total_tokens)} tokens / "
            f"{format_usd(eff_budget.combined_usage.total.cost_usd)}{budget_cap_note}"
        )
    elif eff_budget.budgets.cost_budget is not None:
        companion_note = f" / {format_usd(eff_budget.budgets.cost_budget)} budget"
    elif spend_split.companion_session_name is not None and spend_split.companion_layer_label:
        combined_usd = usage.total.cost_usd + spend_split.companion_total_usage.cost_usd
        combined_tok = usage.total.total_tokens + spend_split.companion_total_usage.total_tokens
        companion_note = (
            f", plus {spend_split.companion_layer_label} session "
            f"`{spend_split.companion_session_name}` at "
            f"{format_usd(spend_split.companion_total_usage.cost_usd)} for "
            f"{format_token_count(combined_tok)} tokens / {format_usd(combined_usd)} combined"
        )
    split_clause = format_oversight_split_clause(spend_split)
    lines.append(
        f"- Runtime and spend so far: {int(usage.active_seconds or 0)}s active elapsed, "
        f"{format_token_count(usage.total.total_tokens)} tokens "
        f"({format_usd(usage.total.cost_usd)}{companion_note}). {split_clause}. "
        f"Settled candidate promotions: {promo_rate}."
    )

    formal_eval_nodes = [
        it
        for it in items
        if any(m.value is not None for m in it.measurements) or bool(it.prior_stage_evaluations)
    ]
    non_base_eval_nodes = [it for it in formal_eval_nodes if it.exploration_id != BASELINE_ID]
    last_eval_at = max(
        (
            float(it.measured_at_seconds)
            for it in formal_eval_nodes
            if it.measured_at_seconds is not None
        ),
        default=None,
    )
    last_mature_at = max(
        (
            float(it.completed_at_seconds or it.measured_at_seconds or 0.0)
            for it in mature_candidates
            if (it.completed_at_seconds is not None or it.measured_at_seconds is not None)
        ),
        default=None,
    )
    cur_elapsed = float(eff_budget.effective_elapsed_seconds or usage.active_seconds or 0.0)
    if not formal_eval_nodes:
        lines.append(
            f"- Cumulative evaluation ledger (unmasked since session start): 0 formal `Experimenter` "
            f"evaluations recorded across the entire session ({int(cur_elapsed)}s elapsed, "
            f"{format_usd(eff_budget.combined_usage.total.cost_usd)} combined spent with zero scored nodes)."
        )
    else:
        since_eval_s = (
            max(0, int(cur_elapsed - last_eval_at))
            if last_eval_at is not None
            else int(cur_elapsed)
        )
        since_mature_txt = (
            f"{max(0, int(cur_elapsed - last_mature_at))}s since last promoted `mature` candidate"
            if last_mature_at is not None
            else f"0 non-baseline `mature` promotions across {int(cur_elapsed)}s total runtime"
        )
        lines.append(
            f"- Cumulative evaluation ledger (unmasked since session start): {len(formal_eval_nodes)} "
            f"scored node(s) total ({len(non_base_eval_nodes)} non-baseline), {since_eval_s}s elapsed "
            f"since last formal evaluation, {since_mature_txt}."
        )

    if prior_expectation:
        lines.extend(format_checkin_reconciliation_lines(metrics, prior_expectation))

    budget_left = coerce_int(metrics["budget_remaining_seconds"])
    budget_left_txt = f"{budget_left}s remaining" if budget_left >= 0 else "unbounded time budget"
    slot_comp = (
        ", ".join(f"{p.member} ({p.compaction_events}x)" for p in pulses if p.compaction_events > 0)
        or "none"
    )
    _, full_eval_durations_clause = summarize_full_evaluation_durations(
        items,
        active_seconds=usage.active_seconds,
    )
    distinct_touched_files, recent_file_touches_txt = summarize_settled_file_touches(
        pool,
        settled_candidates,
        items_by_id=items_by_id,
    )
    recent_promotions_txt = summarize_recent_promotion_gains(
        mature_candidates,
        items_by_id=items_by_id,
        baselines_by_key=baselines_by_key,
    )
    profile_path = resolved / SHARED_DIR_NAME / "target_profile.md"
    profile_summary = (
        format_shared_file_footprint(profile_path, "shared/target_profile.md")
        if profile_path.is_file()
        else "`shared/target_profile.md` not written yet"
    )
    intent_path = resolved / SHARED_DIR_NAME / "operator_intent.md"
    intent_summary = (
        format_shared_file_footprint(intent_path, "shared/operator_intent.md")
        if intent_path.is_file()
        else "`shared/operator_intent.md` missing"
    )
    corpus_path = resolved / SHARED_DIR_NAME / "research_corpus.md"
    corpus_summary = (
        f", {format_shared_file_footprint(corpus_path, 'shared/research_corpus.md')}"
        if corpus_path.is_file()
        else ""
    )
    runbook_path = resolved / SHARED_DIR_NAME / "experiment_runbook.md"
    runbook_summary = (
        f", {format_shared_file_footprint(runbook_path, 'shared/experiment_runbook.md')}"
        if runbook_path.is_file()
        else ""
    )
    shared_landmarks_path = resolved / SHARED_DIR_NAME / REFERENCE_LANDMARKS_FILENAME
    if landmarks:
        source_tag = (
            "from task charter + `shared/reference_landmarks.json`"
            if shared_landmarks_path.is_file()
            else "from task charter"
        )
        landmarks_summary = f"{len(landmarks)} external reference anchor(s) ({source_tag})"
    else:
        landmarks_summary = "no external anchors declared yet (open frontier anchored on #0 and target_profile invariants)"

    self_retire_streak = coerce_int(metrics.get("local_self_retire_streak"))
    self_retire_clause = (
        f"{self_retire_streak} consecutive unilateral self-retirement(s) without Checker review, "
        if self_retire_streak > 0
        else ""
    )
    zero_hw_streak = coerce_int(metrics.get("zero_hardware_retire_streak"))
    zero_hw_clause = (
        f"{zero_hw_streak} trailing zero-hardware local self-retirement(s) (`has_experiment=False`), "
        if zero_hw_streak > 0
        else ""
    )
    has_unbeaten_milestone = has_unmet_floor_or_leaderboard_target(items, landmarks)
    advance_label = (
        "settled node(s) without crossing an unbeaten floor/leaderboard target"
        if has_unbeaten_milestone
        else "settled node(s) since last primary frontier advance"
    )
    lines.extend(
        [
            f"- Pacing and context health: {metrics['elapsed_seconds']}s elapsed ({budget_left_txt}), "
            f"settling {metrics['pace_settled_per_min']} node(s)/min with median node duration "
            f"{metrics['node_duration_p50_sec']}s ({full_eval_durations_clause}); "
            f"in-flight context compactions: {slot_comp}.",
            f"- Primary research and shared anchors (network is `{metrics['network_reachability']}`): "
            f"{metrics['study_rounds']} study round(s) completed, {metrics['cached_fulltext_papers']} "
            f"unpacked full-text paper(s) in `cache/literature/`, {metrics['cached_external_repos']} "
            f"cloned external repo(s) in `cache/repos/`, {intent_summary}, {profile_summary}"
            f"{corpus_summary}{runbook_summary}, and {landmarks_summary}.",
            f"- Exploration file-touch diversity and promotion momentum: {distinct_touched_files} "
            f"distinct workspace file(s) modified across {len(settled_candidates)} settled candidate(s), "
            f"{metrics['mature_non_baseline']} promoted non-baseline node(s) ({recent_promotions_txt}), "
            f"{metrics['settled_since_primary_advance']} {advance_label}, "
            f"{self_retire_clause}{zero_hw_clause}{metrics['untested_corpus_leads']} untested "
            f"lead(s) still waiting in `shared/research_corpus.md`; "
            f"recent settled file touches: {recent_file_touches_txt}.",
        ]
    )

    reanchor_members = [p.member for p in pulses if p.compactions_since_principle_read >= 1]
    if reanchor_members:
        paths_txt = (
            ", ".join(f"`{p}`" for p in principle_reanchor_paths)
            or "the primary principle guides and `shared/operator_intent.md`"
        )
        joined_members = ", ".join(f"`{m}`" for m in reanchor_members)
        lines.append(
            f"- Compaction drift watch: {joined_members} compacted context without yet re-reading "
            f"{paths_txt}."
        )
    if first_lap_summary:
        raw_horizon = first_lap_summary.get("verification_horizon_sec")
        horizon_clause = (
            f"within {int(raw_horizon)}s"
            if isinstance(raw_horizon, int | float)
            and not isinstance(raw_horizon, bool)
            and int(raw_horizon) > 0
            else "on the next settled post-switch wave"
        )
        lines.append(
            "- Active workflow-switch first-lap hypothesis: "
            f"mounted `{first_lap_summary.get('switched_workflow_dir', '')}` targeting "
            f"{first_lap_summary.get('target_mechanism', '')}; we expect "
            f"{first_lap_summary.get('expected_observable_delta', '')} {horizon_clause} (falsified if "
            f"{first_lap_summary.get('falsification_signal', '')}); "
            f"{first_lap_summary.get('slots_on_active_workflow', 0)} slot(s) currently run the new "
            f"workflow and {first_lap_summary.get('slots_pinned_to_legacy_workflow', 0)} legacy "
            "slot(s) are still draining."
        )

    lines.append(
        "\nWhere the numbers stand against `#0` and external floors/targets:"
        if landmarks
        else "\nWhere the numbers stand against `#0` baseline:"
    )
    lines.extend(frontier_rows)

    target_set = {str(cid) for cid in candidate_ids if str(cid).strip()}
    inspected_items = (
        [it for it in items if it.exploration_id in target_set]
        if target_set
        else [it for it in items if it.status in ACTIVE_EXPLORATION_STATUSES or it in items[-4:]]
    )
    if inspected_items and pool is not None:
        lines.append(
            "\nNodes to inspect directly on disk (spend, measurements, and raw file changes):"
        )
        for item in inspected_items:
            eid = item.exploration_id or "?"
            node_usage = usage.by_node.get(eid)
            tok_txt = format_token_count(node_usage.total_tokens) if node_usage else "0"
            usd_val = node_usage.cost_usd if node_usage else 0.0
            gain = gain_by_item.get(eid)
            cost_per_pct = (
                f", {format_usd(usd_val / gain)} per 1% gain"
                if (gain is not None and gain > 0.01 and usd_val > 0)
                else ""
            )
            dur_s = item.node_duration_seconds(usage.active_seconds)
            dur_txt = f"{dur_s:.1f}s" if dur_s is not None else "0.0s"
            parents_txt = ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids) or "none"
            adopted_txt = (
                ", ".join(f"`{c}`" for c in item.adopted_conditions)
                if item.adopted_conditions
                else "none (stepping-stone / unpromoted)"
            )
            lines.append(
                f"- Node `#{eid}` ({item.name}, status `{item.status}`, parents: {parents_txt}, "
                f"adopted conditions: {adopted_txt}): {dur_txt} active work, {tok_txt} tokens, "
                f"{format_usd(usd_val)}{cost_per_pct}."
            )
            lines.extend(
                format_candidate_evaluation_lines(
                    pool,
                    item,
                    items_by_id=items_by_id,
                    baselines_by_key=baselines_by_key,
                    landmarks=landmarks,
                )
            )
            if item.code_workspace_path:
                parent_id = item.provisioned_from_parent_id or (
                    item.parent_exploration_ids[0] if item.parent_exploration_ids else None
                )
                parent_item = (
                    items_by_id.get(parent_id)
                    if parent_id
                    else (items_by_id.get(BASELINE_ID) if eid != BASELINE_ID else None)
                )
                baseline_workspace = (
                    Path(parent_item.code_workspace_path)
                    if parent_item is not None and parent_item.code_workspace_path
                    else None
                )
                baseline_fingerprint = (
                    parent_item.verified_workspace_fingerprint if parent_item is not None else None
                )
                baseline_tag = (
                    f"#{parent_item.exploration_id}"
                    if parent_item is not None and parent_item.exploration_id
                    else "HEAD"
                )
                archived_patch = pool.item_file(
                    eid,
                    WORKSPACE_PATCH_FILENAME,
                    name=item.name,
                )
                for diff_line in _workspace_numstat_lines(
                    item,
                    ws_path=Path(item.code_workspace_path),
                    parent_item=parent_item,
                    base_ws=baseline_workspace,
                    base_fp=baseline_fingerprint,
                    archived_patch_path=archived_patch,
                    baseline_label=baseline_tag,
                ):
                    lines.append("  " + diff_line)
                root_baseline = items_by_id.get(BASELINE_ID)
                if (
                    eid != BASELINE_ID
                    and root_baseline is not None
                    and (parent_item is None or parent_item.exploration_id != BASELINE_ID)
                    and Path(item.code_workspace_path).is_dir()
                ):
                    root_ws = (
                        Path(root_baseline.code_workspace_path)
                        if root_baseline.code_workspace_path
                        else None
                    )
                    root_fp = (
                        root_baseline.verified_workspace_fingerprint
                        or root_baseline.submitted_workspace_fingerprint
                    )
                    if (root_ws is not None and root_ws.is_dir()) or root_fp:
                        for cum_line in _workspace_numstat_lines(
                            item,
                            ws_path=Path(item.code_workspace_path),
                            parent_item=root_baseline,
                            base_ws=root_ws,
                            base_fp=root_fp,
                            archived_patch_path=None,
                            baseline_label="baseline #0 (cumulative)",
                        ):
                            lines.append("  " + cum_line)
    shared_diff_lines = collect_session_shared_diff_lines(resolved)
    if shared_diff_lines:
        lines.append("\nShared directory changes since baseline:")
        lines.extend(shared_diff_lines)

    if pulses:
        lines.append("\nLive in-flight worker activity right now:")
        for pulse in pulses:
            degraded_tag = (
                " (heads-up: 3+ context compactions accumulated)"
                if pulse.compaction_events >= 3
                else ""
            )
            active_items = (
                ", ".join(f"`#{iid}`" for iid in pulse.item_ids) if pulse.item_ids else "none"
            )
            tx_clause = (
                f"; live transcript (`session.jsonl`) on disk: `{pulse.transcript_path}`"
                if pulse.transcript_path
                else ""
            )
            lines.append(
                f"- `{pulse.member}` is `{pulse.state}` on step `{pulse.step}` (items: {active_items})"
                f"{degraded_tag}: {format_token_count(pulse.active_tokens)} active tokens "
                f"({format_usd(pulse.active_cost_usd)}) across {pulse.call_count} calls "
                f"(reads={pulse.read_calls}, writes={pulse.write_calls}, execs={pulse.exec_calls}), "
                f"{pulse.compaction_events} compaction(s), "
                f"{pulse.writes_since_last_exec} file write(s) since last shell execution, "
                f"tool error streak {pulse.consecutive_tool_error_streak}, workspace diff "
                f"+{pulse.workspace_added_lines}/-{pulse.workspace_deleted_lines} across "
                f"{pulse.workspace_files_changed} file(s) (+{pulse.workspace_untracked_files} untracked)"
                f"{tx_clause}."
            )
    return "\n".join(lines)


def build_global_situation_snapshot(workflow: TaskPoolWorkflow) -> str:
    """Build a zero-LLM read-only live team and frontier status summary for `Coordinator` turns."""
    session_dir = workflow.session_directory
    items = (
        workflow.exploration_pool.list()
        if not workflow.exploration_pool.read_only
        or (session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
        else []
    )
    usage = workflow.cached_usage_summary or collect_richer_session_usage(session_dir, items=items)
    eff_budget = resolve_effective_session_budget_and_usage(
        session_dir,
        own_usage=usage,
        active_seconds=workflow.task.elapsed_seconds,
    )
    spend_split = compute_oversight_spend_breakdown(session_dir, usage)
    budgets = eff_budget.budgets
    effective_usage = eff_budget.combined_usage
    stop = read_task_stop(session_dir)
    landmarks = read_reference_landmarks(session_dir)
    frontier_rows, _, _ = summarize_frontier_ledger(
        items,
        landmarks=landmarks,
        session_directory=session_dir,
    )

    status_counts: dict[str, int] = {}
    recent_retired: list[str] = []
    for item in items:
        status_counts[item.status] = status_counts.get(item.status, 0) + 1
        if item.status == "retired" and item.exploration_id != BASELINE_ID:
            reason = " ".join((item.branch_stop_reason or "falsified or retired").split())[:140]
            recent_retired.append(f"- `#{item.exploration_id}` ({item.name}): {reason}")

    time_part = f"{eff_budget.effective_elapsed_seconds:.0f}s elapsed" + (
        f" / {budgets.time_budget:.0f}s budget" if budgets.time_budget else ""
    )
    tok_part = f"{format_token_count(effective_usage.total.total_tokens)} tokens" + (
        f" / {format_token_count(budgets.token_budget)}" if budgets.token_budget else ""
    )
    cost_label = "combined spent" if eff_budget.is_coupled else "spent"
    cost_part = f"{format_usd(effective_usage.total.cost_usd)} {cost_label}" + (
        f" / {format_usd(budgets.cost_budget)}" if budgets.cost_budget else ""
    )

    agent_lines: list[str] = []
    states_file = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            raw_agents = payload.get("members") if isinstance(payload, Mapping) else None
            if isinstance(raw_agents, list):
                for entry in raw_agents:
                    if isinstance(entry, Mapping) and entry.get("role") != "Coordinator":
                        raw_items = entry.get("item_ids")
                        items_txt = (
                            ", ".join(f"`#{i}`" for i in raw_items)
                            if isinstance(raw_items, list) and raw_items
                            else "none"
                        )
                        agent_lines.append(
                            f"- `{entry.get('workgroup')}/{entry.get('agent')}` "
                            f"({entry.get('role')}): `{entry.get('state')}` at step "
                            f"`{entry.get('step') or 'idle'}` (items: {items_txt})"
                        )

    kb = KnowledgeBase(session_dir, builtin_roots=workflow.knowledge_base_dirs)
    session_kb_entries = len(kb.list_session("knowledge")) + len(kb.list_session("meta-knowledge"))
    wd_count = len(WatchdogReports(session_dir).list())
    counts_txt = (
        ", ".join(f"{v} {k}" for k, v in sorted(status_counts.items())) or "no nodes registered yet"
    )

    lines = [
        "Current session snapshot on disk:",
        f"- Runtime and budgets: {time_part}, {tok_part}, {cost_part}. "
        f"{format_oversight_split_clause(spend_split)}.",
        f"- Exploration tree: {counts_txt}; {session_kb_entries} session knowledge article(s); "
        f"{wd_count} Watchdog review(s) logged.",
    ]
    if stop is not None:
        lines.append(f"- Recorded stop state: `{stop.cause}` ({stop.reason}).")
    lines.append(
        "\nCurrent scores against `#0` and external reference anchors:"
        if landmarks
        else "\nCurrent scores against `#0` baseline:"
    )
    lines.extend(frontier_rows)
    if agent_lines:
        lines.append("\nLive team members and what each slot is doing:")
        lines.extend(agent_lines)
    if recent_retired:
        lines.append("\nRecently falsified or retired branches:")
        lines.extend(recent_retired[-4:])
    return "\n".join(lines)


def collect_session_telemetry_metrics(
    session_directory: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    network_reachability: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    spend_split: OversightSpendBreakdown | None = None,
) -> dict[str, int | float | str]:
    """Collect deterministic physical pacing, corpus cache, and spend-split telemetry metrics."""
    resolved = session_directory.expanduser().resolve()
    resolved_items: list[ExplorationItem]
    if items is not None:
        resolved_items = list(items)
    else:
        resolved_items = []
        db_path = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_path.is_file():
            with suppress(OSError, sqlite3.Error, ValueError):
                resolved_items = ExplorationPool(resolved, read_only=True).list()

    resolved_usage = (
        usage if usage is not None else collect_richer_session_usage(resolved, items=resolved_items)
    )
    resolved_split = (
        spend_split
        if spend_split is not None
        else compute_oversight_spend_breakdown(resolved, resolved_usage)
    )
    eff_budget = resolve_effective_session_budget_and_usage(
        resolved,
        own_usage=resolved_usage,
    )
    budgets = eff_budget.budgets
    checkpoint_data = read_checkpoint_json(resolved)

    elapsed = int(eff_budget.effective_elapsed_seconds or resolved_usage.active_seconds or 0)
    settled = [
        it
        for it in resolved_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    mature_non_baseline = sum(1 for it in settled if it.status == "mature")
    landmarks = read_reference_landmarks(resolved)
    stagnant = compute_settled_since_primary_advance(resolved_items, landmarks=landmarks)
    self_retire_streak = count_trailing_local_self_retirements(resolved_items)
    zero_hw_retire_streak = count_trailing_zero_hardware_retirements(resolved_items)
    full_eval_p50, _ = summarize_full_evaluation_durations(
        resolved_items,
        active_seconds=resolved_usage.active_seconds,
    )

    corpus_path = resolved / SHARED_DIR_NAME / "research_corpus.md"
    untested_leads = len(extract_session_untested_leads(corpus_path, resolved_items))

    literature_dir, repos_dir = resolve_cache_subdirs(resolved)
    cached_papers, cached_repos = count_cached_corpus_entries(
        literature_dir=literature_dir,
        repos_dir=repos_dir,
    )

    compactions = sum(p.compaction_events for p in pulses)
    durations = [
        d
        for it in settled
        if (d := it.node_duration_seconds(resolved_usage.active_seconds)) is not None and d >= 0
    ]
    node_p50 = round(float(median(durations)), 1) if durations else 0.0
    pace_per_min = round(len(settled) / max(elapsed / 60.0, 1.0), 3) if elapsed > 0 else 0.0

    env_net = os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
    net_state = (
        network_reachability
        or env_net
        or str(checkpoint_data.get("network_reachability") or "").strip()
        or "unknown"
    )
    time_left = (
        max(0, int(budgets.time_budget - elapsed)) if budgets.time_budget is not None else -1
    )

    return {
        "elapsed_seconds": elapsed,
        "budget_remaining_seconds": time_left,
        "nodes_total": len(resolved_items),
        "settled_nodes": len(settled),
        "mature_non_baseline": mature_non_baseline,
        "settled_since_primary_advance": stagnant,
        "local_self_retire_streak": self_retire_streak,
        "zero_hardware_retire_streak": zero_hw_retire_streak,
        "untested_corpus_leads": untested_leads,
        "study_rounds": coerce_int(checkpoint_data.get("study_rounds")),
        "network_reachability": net_state,
        "cached_fulltext_papers": cached_papers,
        "cached_external_repos": cached_repos,
        "compactions": compactions,
        "node_duration_p50_sec": node_p50,
        "full_eval_node_duration_p50_sec": full_eval_p50 if full_eval_p50 is not None else 0.0,
        "pace_settled_per_min": pace_per_min,
        "total_tokens": resolved_usage.total.total_tokens,
        "total_cost_usd": round(resolved_usage.total.cost_usd, 4),
        "worker_tokens": resolved_split.worker_usage.total_tokens,
        "worker_cost_usd": round(resolved_split.worker_usage.cost_usd, 4),
        "oversight_tokens": resolved_split.oversight_usage.total_tokens,
        "oversight_cost_usd": round(resolved_split.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(resolved_split.oversight_share_pct, 2),
    }


# ------------------------------------------------------------------
# Multi-anchor frontier and node evaluation ledgers
# ------------------------------------------------------------------


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    session_directory: Path | None = None,
) -> tuple[list[str], dict[str, float], dict[ComparisonKey, MeasuredBaseline]]:
    """Build `#0` vs best vs external floor/target rows, `item_id -> best_gain_pct`, and baselines."""
    item_list = list(items)
    if not item_list:
        return ["- No exploration nodes have been registered in the pool yet."], {}, {}

    baseline_index, groups = group_measurements(item_list, include_stage_history=False)
    groups = comparable_groups(item_list, groups)
    settled_non_base = [
        it
        for it in item_list
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    rows: list[str] = []
    untested_floor_rows: list[str] = []
    best_gain_by_item: dict[str, float] = {}
    baselines_by_key: dict[ComparisonKey, MeasuredBaseline] = {}

    for key, observations in groups.items():
        valid_only = [
            o
            for o in observations
            if o.measurement.status == "valid" and o.measurement.value is not None
        ]
        candidate_obs = valid_only or [o for o in observations if o.measurement.value is not None]
        if not candidate_obs:
            continue
        condition, metric, unit, direction = key
        base = comparison_baseline(observations, baseline_index)
        if base is not None:
            baselines_by_key[key] = base
        higher = direction == "higher"
        best_obs = max(
            candidate_obs,
            key=lambda o: (
                float(o.measurement.value or 0.0) if higher else -float(o.measurement.value or 0.0)
            ),
        )
        best_val = float(best_obs.measurement.value or 0.0)
        gain = (
            improvement_percent(best_obs.measurement, base)
            if (base is not None and best_obs.exploration_id != BASELINE_ID)
            else None
        )
        ref_tag = " (reference stage)" if best_obs.measurement.status == "reference" else ""
        gain_str = (
            f" ({format_improvement_percent(gain)} vs #{base.source.exploration_id})"
            if (gain is not None and base is not None)
            else ""
        )
        unit_suffix = f" {unit}" if unit else ""
        base_str = (
            f"{format_landmark_number(base.value)}{unit_suffix} on #{base.source.exploration_id}"
            if base is not None
            else "not measured yet"
        )
        best_str = (
            f"{format_landmark_number(best_val)}{unit_suffix} on #{best_obs.exploration_id}"
            f"{ref_tag}{gain_str}"
        )

        clauses = [f"#0 baseline is {base_str}", f"current best is {best_str}"]
        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        for delta in gaps.all_deltas:
            role_prefix = (
                "vs external floor "
                if delta.role == "floor"
                else (
                    "vs theoretical bound "
                    if delta.anchor.kind == "theoretical_bound"
                    else "vs leaderboard target "
                )
            )
            clauses.append(
                role_prefix
                + delta.format_clause(
                    include_label=True,
                    include_source=(delta.role == "floor"),
                    is_zh=False,
                )
            )
        if gaps.vs_floor is not None and gaps.vs_floor.is_behind:
            floor_lm = gaps.vs_floor.anchor
            src_note = ""
            if floor_lm.source_ref:
                cited_cnt = count_nodes_referencing_token(
                    settled_non_base,
                    floor_lm.source_ref,
                )
                if cited_cnt > 0:
                    src_note = (
                        f", `{floor_lm.source_ref}` cited by "
                        f"{cited_cnt}/{len(settled_non_base)} settled nodes without parity or "
                        "Checker-confirmed physical disproof; stall protection stays active"
                    )
                else:
                    src_note = (
                        f", and `{floor_lm.source_ref}` has been cited by "
                        f"0/{len(settled_non_base)} settled nodes"
                    )
            untested_floor_rows.append(
                f"  - Heads-up (untested_stronger_floor on `{condition} / {metric}`): "
                f"external floor `{floor_lm.label}` ({format_landmark_number(floor_lm.value)}"
                f"{unit_suffix}) is still ahead of our best node #{best_obs.exploration_id} "
                f"({gaps.vs_floor.format_delta_only()}; 0/{len(settled_non_base)} settled "
                f"nodes have reached parity with this floor{src_note})."
            )
        else:
            unmet_targets = [
                delta
                for delta in gaps.all_deltas
                if delta.anchor.kind == "leaderboard_target" and delta.is_behind
            ]
            if unmet_targets:
                target_clauses = ", ".join(
                    delta.format_clause(include_label=True, include_source=False, is_zh=False)
                    for delta in unmet_targets
                )
                untested_floor_rows.append(
                    f"  - Heads-up (unmet_leaderboard_target on `{condition} / {metric}`): "
                    f"best node #{best_obs.exploration_id} ({format_landmark_number(best_val)}"
                    f"{unit_suffix}) still trails {len(unmet_targets)} declared leaderboard "
                    f"target(s): {target_clauses}."
                )

        rows.append(
            f"- `{condition}` / `{metric}` ({direction} is better): " + "; ".join(clauses) + "."
        )
        if base is not None:
            for obs in valid_only:
                obs_gain = improvement_percent(obs.measurement, base)
                if obs_gain is not None:
                    prev = best_gain_by_item.get(obs.exploration_id)
                    if prev is None or obs_gain > prev:
                        best_gain_by_item[obs.exploration_id] = obs_gain

    rows.extend(untested_floor_rows)
    if session_directory is not None:
        untested_repos = detect_untested_session_repos(session_directory, item_list, landmarks)
        if untested_repos:
            repo_list = ", ".join(f"`{repo_name}`" for repo_name in untested_repos[:6])
            rows.append(
                f"- Heads-up (untested_stronger_floor in `cache/repos/`): cloned external repo(s) "
                f"{repo_list} are sitting on disk with 0/{len(settled_non_base)} settled nodes "
                "testing or adapting them yet."
            )

    if not rows:
        return ["- No valid comparable measurements have been recorded yet."], best_gain_by_item, {}
    return rows, best_gain_by_item, baselines_by_key


def detect_untested_session_repos(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[str, ...]:
    """Return session-relevant `cache/repos/<dir>` names never cited or tested by any settled node."""
    _, repos_dir = resolve_cache_subdirs(session_directory)
    if not repos_dir.is_dir():
        return ()

    is_session_local_cache = repos_dir.resolve().is_relative_to(session_directory.resolve())
    session_text_parts: list[str] = [
        landmark.source_ref for landmark in landmarks if landmark.source_ref
    ]
    for doc_name in ("target_profile.md", "research_corpus.md"):
        doc_path = session_directory / SHARED_DIR_NAME / doc_name
        if doc_path.is_file():
            with suppress(OSError, UnicodeError):
                session_text_parts.append(doc_path.read_text(encoding="utf-8", errors="ignore"))
    session_corpus_lower = "\n".join(session_text_parts).lower()
    if not is_session_local_cache and not session_corpus_lower.strip():
        return ()

    readonly_env_paths: set[str] = set()
    latest_revision = read_latest_task_revision(session_directory)
    if isinstance(latest_revision, Mapping):
        env_vars = latest_revision.get("environment_variables")
        if isinstance(env_vars, Mapping):
            for env_val in env_vars.values():
                if isinstance(env_val, str) and env_val.strip():
                    readonly_env_paths.add(Path(env_val.strip()).name.lower())

    settled_all = [
        item
        for item in items
        if item.status in ("mature", "retired") and not is_zero_hardware_local_retirement(item)
    ]
    untested: list[str] = []
    with suppress(OSError):
        for entry in sorted(repos_dir.iterdir(), key=lambda path: path.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            entry_lower = entry.name.lower()
            if entry_lower in readonly_env_paths:
                continue
            if "__" not in entry_lower and session_directory.name.lower().startswith(
                f"{entry_lower}-"
            ):
                continue
            tokens = build_reference_match_tokens(entry.name)
            if not tokens:
                continue
            belongs_to_session = (
                is_session_local_cache
                or f"cache/repos/{entry_lower}" in session_corpus_lower
                or ("__" in entry.name and any(tok in session_corpus_lower for tok in tokens))
            )
            if not belongs_to_session:
                continue
            if count_nodes_referencing_token(settled_all, entry.name) == 0:
                untested.append(entry.name)
    return tuple(untested)


def format_candidate_evaluation_lines(
    pool: ExplorationPool,
    item: ExplorationItem,
    *,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline],
    landmarks: Sequence[ReferenceLandmark],
) -> list[str]:
    """Render raw commands and multi-anchor (`vs #0`, `vs parent`, `vs Floor`, `vs Target`) eval lines."""
    eid = item.exploration_id
    if not eid:
        return ["  - evaluation log: missing exploration_id"]
    report_json = pool.item_file(eid, EXPERIMENT_REPORT_FILENAME, name=item.name)
    cmd_count = 0
    if report_json.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(report_json.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                cmds = payload.get("experiment_commands")
                if isinstance(cmds, list):
                    cmd_count = len(cmds)
    if not item.measurements and not item.prior_stage_evaluations:
        return [f"  - evaluation log: no measurements recorded yet ({cmd_count} command(s) logged)"]

    out = [f"  - evaluation log ({cmd_count} command(s) logged):"]
    for stage_eval in item.prior_stage_evaluations:
        stage_parts = [
            f"`{sm.condition} / {sm.metric}`={format_landmark_number(sm.value)}"
            f"{f' {sm.unit}' if sm.unit else ''} ({sm.status})"
            for sm in stage_eval.measurements[:4]
            if sm.value is not None
        ]
        if stage_parts:
            at_txt = (
                f", measured_at={stage_eval.measured_at_seconds:.0f}s"
                if stage_eval.measured_at_seconds is not None
                else ""
            )
            out.append(
                f"    * prior stage {stage_eval.stage} ({stage_eval.duration_seconds}s{at_txt}): "
                + ", ".join(stage_parts)
            )
    for m in item.measurements[:6]:
        m_key = comparison_key(m)
        unit_suffix = f" {m.unit}" if m.unit else ""
        val_txt = (
            f"{format_landmark_number(m.value)}{unit_suffix}" if m.value is not None else "null"
        )
        comparisons: list[str] = []
        if eid != BASELINE_ID and m.value is not None:
            base = baselines_by_key.get(m_key)
            if base is not None and m.status == "valid":
                gain0 = improvement_percent(m, base)
                if gain0 is not None:
                    comparisons.append(
                        f"{format_improvement_percent(gain0)} vs #{base.source.exploration_id} "
                        f"({format_landmark_number(base.value)}{unit_suffix})"
                    )
            for parent_clause in resolve_parent_delta_clauses(
                item,
                m,
                items_by_id=items_by_id,
                baselines_by_key=baselines_by_key,
            ):
                comparisons.append(parent_clause)

            m_gaps = evaluate_landmark_gaps(m_key, m.value, landmarks)
            for delta in m_gaps.all_deltas:
                prefix = (
                    "vs external floor "
                    if delta.role == "floor"
                    else (
                        "vs theoretical bound "
                        if delta.anchor.kind == "theoretical_bound"
                        else "vs leaderboard target "
                    )
                )
                comparisons.append(prefix + delta.format_clause(include_label=True, is_zh=False))

        comp_txt = f" ({'; '.join(comparisons)})" if comparisons else ""
        out.append(
            f"    * `{m.condition} / {m.metric}` ({m.status}): `{val_txt}`{comp_txt} "
            f"(raw evidence: {m.evidence})"
        )
    return out


def resolve_parent_delta_clauses(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline],
) -> list[str]:
    """Format `vs parent #<pid>` percentage deltas across direct parents (exposing multi-parent merges)."""
    if measurement.status != "valid" or measurement.value is None:
        return []
    m_key = comparison_key(measurement)
    unit_suffix = f" {measurement.unit}" if measurement.unit else ""
    explicit_controls = {ctrl.exploration_id: ctrl.value for ctrl in measurement.parents}
    unique_parents = list(dict.fromkeys(item.parent_exploration_ids))
    has_non_baseline_parent = any(pid != BASELINE_ID for pid in unique_parents)

    clauses: list[str] = []
    for pid in unique_parents:
        if pid == BASELINE_ID and has_non_baseline_parent:
            continue
        parent_val: float | None = explicit_controls.get(pid)
        if parent_val is None:
            if pid == BASELINE_ID:
                base = baselines_by_key.get(m_key)
                if base is not None:
                    parent_val = base.value
            elif (parent_item := items_by_id.get(pid)) is not None:
                matched_m = next(
                    (
                        pm
                        for pm in parent_item.measurements
                        if comparison_key(pm) == m_key
                        and pm.status == "valid"
                        and pm.value is not None
                    ),
                    None,
                )
                if matched_m is not None:
                    parent_val = matched_m.value
        if parent_val is not None:
            pct = relative_improvement_percent(measurement, parent_val)
            if pct is not None:
                clauses.append(
                    f"{format_improvement_percent(pct)} vs parent #{pid} "
                    f"({format_landmark_number(parent_val)}{unit_suffix})"
                )
        if len(clauses) >= 3:
            break
    return clauses


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None = None,
    limit: int = 5,
) -> tuple[float | None, str]:
    """Return `(median_full_node_seconds, prose_summary)` for settled nodes with valid full evaluations."""
    full_nodes = [
        item
        for item in items
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired")
        and any(m.status == "valid" and m.value is not None for m in item.measurements)
    ]
    if not full_nodes:
        return None, "no settled full evaluations yet"

    node_durations: list[float] = []
    eval_durations: list[float] = []
    recent_clauses: list[str] = []
    for item in full_nodes:
        total_dur = item.node_duration_seconds(active_seconds)
        exp_dur = float(item.total_experiment_seconds())
        effective_node_dur = (
            float(total_dur) if total_dur is not None and total_dur > 0 else exp_dur
        )
        if effective_node_dur > 0:
            node_durations.append(effective_node_dur)
        if exp_dur > 0:
            eval_durations.append(exp_dur)
    for item in full_nodes[-limit:]:
        eid = item.exploration_id or "?"
        total_dur = item.node_duration_seconds(active_seconds)
        exp_dur = item.total_experiment_seconds()
        if total_dur is not None and total_dur > 0 and exp_dur > 0:
            recent_clauses.append(f"#{eid} {round(total_dur)}s total ({int(exp_dur)}s eval)")
        elif total_dur is not None and total_dur > 0:
            recent_clauses.append(f"#{eid} {round(total_dur)}s total")
        elif exp_dur > 0:
            recent_clauses.append(f"#{eid} {int(exp_dur)}s eval")

    p50_node = round(float(median(node_durations)), 1) if node_durations else None
    p50_eval = round(float(median(eval_durations)), 1) if eval_durations else None
    if p50_node is None:
        return None, "no measured full-evaluation durations yet"
    eval_p50_txt = f", eval p50 {p50_eval}s" if p50_eval is not None else ""
    recent_txt = f": {', '.join(recent_clauses)}" if recent_clauses else ""
    return (
        p50_node,
        f"full-eval node p50 {p50_node}s{eval_p50_txt}; recent full evaluations{recent_txt}",
    )


def has_unmet_floor_or_leaderboard_target(
    items: Sequence[ExplorationItem],
    landmarks: Sequence[ReferenceLandmark],
) -> bool:
    """Return `True` when any comparable axis still trails an unfalsified floor or `leaderboard_target`."""
    if not landmarks or not items:
        return False
    item_list = list(items)
    _, groups = group_measurements(item_list, include_stage_history=False)
    for key, observations in comparable_groups(item_list, groups).items():
        valid_vals = [
            float(obs.measurement.value)
            for obs in observations
            if obs.measurement.status == "valid" and obs.measurement.value is not None
        ]
        cand_vals = valid_vals or [
            float(obs.measurement.value)
            for obs in observations
            if obs.measurement.value is not None
        ]
        best_val = (max(cand_vals) if key[3] == "higher" else min(cand_vals)) if cand_vals else None
        gap_summary = evaluate_landmark_gaps(key, best_val, landmarks)
        if best_val is None:
            if gap_summary.strongest_floor is not None or any(
                lm.kind == "leaderboard_target" for lm in gap_summary.matched_landmarks
            ):
                return True
            continue
        if any(
            delta.is_behind
            and delta.anchor.kind in ("oss_floor", "official_reference", "leaderboard_target")
            for delta in gap_summary.all_deltas
        ):
            return True
    return False


def summarize_recent_promotion_gains(
    mature_candidates: Sequence[ExplorationItem],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline],
    limit: int = 5,
) -> str:
    """Summarize each recent `mature` candidate's signed physical gain and percentage delta vs its parent."""
    if not mature_candidates:
        return "none yet"
    entries: list[str] = []
    for item in mature_candidates[-limit:]:
        eid = item.exploration_id or "?"
        adopted_set = set(item.adopted_conditions)
        if not adopted_set:
            entries.append(f"#{eid} stepping-stone")
            continue
        valid_adopted = [
            m
            for m in item.measurements
            if m.status == "valid" and m.value is not None and m.condition in adopted_set
        ]
        if not valid_adopted:
            entries.append(f"#{eid} (unmeasured)")
            continue
        primary = valid_adopted[0]
        assert primary.value is not None
        m_key = comparison_key(primary)
        unit_suffix = f" {primary.unit}" if primary.unit else ""
        ref_id = item.provisioned_from_parent_id or (
            item.parent_exploration_ids[0] if item.parent_exploration_ids else BASELINE_ID
        )
        ref_val: float | None = next(
            (ctrl.value for ctrl in primary.parents if ctrl.exploration_id == ref_id),
            None,
        )
        if ref_val is None:
            if ref_id == BASELINE_ID and (base := baselines_by_key.get(m_key)) is not None:
                ref_val = base.value
            elif (parent_item := items_by_id.get(ref_id)) is not None:
                ref_val = next(
                    (
                        pm.value
                        for pm in parent_item.measurements
                        if comparison_key(pm) == m_key
                        and pm.status == "valid"
                        and pm.value is not None
                    ),
                    None,
                )
        if ref_val is None and (base := baselines_by_key.get(m_key)) is not None:
            ref_id = base.source.exploration_id
            ref_val = base.value
        val_txt = f"{format_landmark_number(primary.value)}{unit_suffix}"
        if ref_val is not None:
            signed_delta = primary.value - ref_val
            pct = relative_improvement_percent(primary, ref_val)
            pct_txt = f" / {format_improvement_percent(pct)}" if pct is not None else ""
            entries.append(
                f"#{eid} {val_txt} ({format_landmark_number(signed_delta, signed=True)}"
                f"{unit_suffix}{pct_txt} vs #{ref_id})"
            )
        else:
            entries.append(f"#{eid} {val_txt}")
    return ", ".join(entries)


def summarize_settled_file_touches(
    pool: ExplorationPool | None,
    settled_candidates: Sequence[ExplorationItem],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    limit: int = 5,
) -> tuple[int, str]:
    """Return `(distinct_touched_file_count, recent_settled_touches_summary)` from raw workspace diffs."""
    if pool is None or not settled_candidates:
        return 0, "none yet"
    distinct_files: set[str] = set()
    recent_summaries: list[str] = []
    recent_ids = {
        it.exploration_id for it in settled_candidates[-limit:] if it.exploration_id is not None
    }
    for item in settled_candidates:
        eid = item.exploration_id
        if not eid:
            continue
        parent_id = item.provisioned_from_parent_id or (
            item.parent_exploration_ids[0] if item.parent_exploration_ids else BASELINE_ID
        )
        parent_item = items_by_id.get(parent_id) or items_by_id.get(BASELINE_ID)
        base_ws = (
            Path(parent_item.code_workspace_path)
            if parent_item is not None and parent_item.code_workspace_path
            else None
        )
        base_fp = parent_item.verified_workspace_fingerprint if parent_item is not None else None
        patch_path = pool.item_file(eid, WORKSPACE_PATCH_FILENAME, name=item.name)
        ws_path = Path(item.code_workspace_path) if item.code_workspace_path else None
        deltas = _workspace_file_deltas(
            item,
            ws_path=ws_path,
            parent_item=parent_item,
            base_ws=base_ws,
            base_fp=base_fp,
            archived_patch_path=patch_path,
        )
        for rel_file, _, _ in deltas:
            distinct_files.add(rel_file)
        if eid in recent_ids:
            if deltas:
                shown = ", ".join(f"`{rel}` (+{add}/-{rem})" for rel, add, rem in deltas[:3])
                extra = f" (+{len(deltas) - 3} more)" if len(deltas) > 3 else ""
                recent_summaries.append(f"#{eid} [{item.status}]: {shown}{extra}")
            else:
                recent_summaries.append(f"#{eid} [{item.status}]: 0 files (+0/-0)")
    return len(distinct_files), ("; ".join(recent_summaries) if recent_summaries else "none yet")


def format_shared_file_footprint(file_path: Path, display_label: str) -> str:
    """Format exact line count and KB size for a shared reference document on disk."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_count = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    kb_size = len(raw_bytes) / 1024.0
    return f"`{display_label}` ({line_count} lines, {kb_size:.1f} KB on disk)"


def format_checkin_reconciliation_lines(
    metrics: Mapping[str, int | float | str],
    prior_expectation: Mapping[str, object],
) -> list[str]:
    """Render side-by-side prior check-in expectation vs actual elapsed physical deltas in plain prose."""
    expected_text = (
        str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
    )
    prior_reason_raw = str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
    prior_reason = format_human_wake_reasons(prior_reason_raw)
    prev_raw = prior_expectation.get("last_checkin_metrics")
    prev = prev_raw if isinstance(prev_raw, Mapping) else {}

    def int_delta(key: str, label: str, suffix: str = "") -> str:
        cur = coerce_int(metrics.get(key))
        old = coerce_int(prev.get(key))
        diff = cur - old
        sign = "+" if diff >= 0 else ""
        return f"{label} {sign}{diff}{suffix} (now {cur}{suffix})"

    deltas = ", ".join(
        [
            int_delta("elapsed_seconds", "elapsed", "s"),
            int_delta("nodes_total", "total nodes"),
            int_delta("settled_nodes", "settled"),
            int_delta("mature_non_baseline", "promoted mature"),
            int_delta("cached_fulltext_papers", "unpacked papers"),
            int_delta("cached_external_repos", "cloned repos"),
            int_delta("compactions", "compactions"),
        ]
    )
    return [
        f"- What changed since our last check-in (triggered earlier by {prior_reason}): "
        f"last time you expected `{expected_text}`. Since then on disk: {deltas}.",
    ]


def list_recent_shared_files(shared_directory: Path, *, limit: int = 5) -> list[str]:
    """Return relative POSIX names of the most recently modified regular files under `shared/`."""
    if not shared_directory.is_dir():
        return []
    entries: list[tuple[int, str]] = []
    with suppress(OSError):
        for path in shared_directory.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            rel_parts = path.relative_to(shared_directory).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                continue
            entries.append((path.stat().st_mtime_ns, path.relative_to(shared_directory).as_posix()))
    entries.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in entries[:limit]]


def resolve_cache_subdirs(session_dir: Path) -> tuple[Path, Path]:
    """Resolve `cache/literature` and `cache/repos` from `workflow.json` or standard project layout."""
    record_candidates = [
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME,
    ]
    if session_dir.parent.name == "subworkflows":
        record_candidates.append(
            session_dir.parent.parent
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
    for rec_file in record_candidates:
        if not rec_file.is_file():
            continue
        with suppress(OSError, json.JSONDecodeError):
            record = json.loads(rec_file.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                saved_cache = record.get("cache_dir")
                if isinstance(saved_cache, str) and saved_cache.strip():
                    cache_root = Path(saved_cache.strip()).expanduser().resolve()
                    return cache_root / "literature", cache_root / "repos"

    project_sibling_cache = session_dir.parent.parent / "cache"
    parent_cache = session_dir.parent / "cache"
    local_cache = session_dir / "cache"
    for candidate in (project_sibling_cache, parent_cache, local_cache):
        if candidate.is_dir():
            return candidate / "literature", candidate / "repos"
    return project_sibling_cache / "literature", project_sibling_cache / "repos"


def coerce_int(raw: object) -> int:
    """Convert numeric JSON values safely to integers."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return int(raw)
    if isinstance(raw, str) and raw.strip().lstrip("-").isdigit():
        return int(raw.strip())
    return 0
