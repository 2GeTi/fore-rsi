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
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    read_saved_session_usage,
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
)
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    evaluate_landmark_gaps,
    format_improvement_percent,
    format_landmark_number,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.workflow_runtimes.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.task_state import (
    REFERENCE_LANDMARKS_FILENAME,
    ReferenceLandmark,
    read_latest_task_revision,
    read_reference_landmarks,
    read_task_budgets,
    read_task_stop,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_provisioning import run_git

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

OVERSIGHT_ROLE_NAMES: frozenset[str] = frozenset(
    {"watchdog", "auditor", "checker", "verifier", "supervisor"}
)
MAX_SIBLING_OUTER_SESSION_SCAN = 128

__all__ = [
    "OversightSpendBreakdown",
    "build_global_situation_snapshot",
    "build_zero_prose_telemetry_header",
    "collect_session_telemetry_metrics",
    "collect_workspace_code_footprint",
    "collect_workspace_numstat_lines",
]


@dataclass(frozen=True, slots=True)
class OversightSpendBreakdown:
    """Worker-slot vs oversight-and-review (`Watchdog` + `Checker` + outer `Supervisor`) spend."""

    outer_session_name: str | None
    outer_total_usage: TokenUsage
    worker_usage: TokenUsage
    oversight_usage: TokenUsage
    oversight_by_role: tuple[tuple[str, TokenUsage], ...]
    worker_share_pct: float
    oversight_share_pct: float
    share_basis: str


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
    usage = collect_session_usage(resolved, items=items)
    spend_split = compute_oversight_spend_breakdown(resolved, usage)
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

    outer_note = ""
    if spend_split.outer_session_name is not None:
        combined_usd = usage.total.cost_usd + spend_split.outer_total_usage.cost_usd
        combined_tok = usage.total.total_tokens + spend_split.outer_total_usage.total_tokens
        outer_note = (
            f", plus outer session `{spend_split.outer_session_name}` at "
            f"{format_usd(spend_split.outer_total_usage.cost_usd)} for "
            f"{format_token_count(combined_tok)} tokens / {format_usd(combined_usd)} combined"
        )
    split_clause = format_oversight_split_clause(spend_split)

    wake_clause = (
        f" Why I am checking in with you now: {format_human_wake_reasons(wake_reasons)}."
        if wake_reasons
        else ""
    )
    lines = [
        f"Here is the live on-disk picture for session `{resolved.name}` (please open the raw "
        f"code and `artifacts/` directly before reading any author narrative).{wake_clause}",
        f"- Runtime and spend so far: {int(usage.active_seconds or 0)}s active elapsed, "
        f"{format_token_count(usage.total.total_tokens)} tokens "
        f"({format_usd(usage.total.cost_usd)}{outer_note}). {split_clause}. "
        f"Settled candidate promotions: {promo_rate}.",
    ]

    if prior_expectation:
        lines.extend(format_checkin_reconciliation_lines(metrics, prior_expectation))

    budget_left = coerce_int(metrics["budget_remaining_seconds"])
    budget_left_txt = f"{budget_left}s remaining" if budget_left >= 0 else "unbounded time budget"
    slot_comp = (
        ", ".join(f"{p.member} ({p.compaction_events}x)" for p in pulses if p.compaction_events > 0)
        or "none"
    )
    recent_mechs = (
        ", ".join(
            f"#{it.exploration_id} ({it.mechanism_family.strip() or 'unspecified'})"
            for it in settled_candidates[-5:]
        )
        or "none yet"
    )
    profile_path = resolved / SHARED_DIR_NAME / "target_profile.md"
    profile_summary = (
        f"`shared/target_profile.md` ({profile_path.stat().st_size / 1024.0:.1f} KB on disk)"
        if profile_path.is_file()
        else "`shared/target_profile.md` not written yet"
    )
    intent_path = resolved / SHARED_DIR_NAME / "operator_intent.md"
    intent_summary = (
        f"`shared/operator_intent.md` ({intent_path.stat().st_size / 1024.0:.1f} KB)"
        if intent_path.is_file()
        else "`shared/operator_intent.md` missing"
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

    lines.extend(
        [
            f"- Pacing and context health: {metrics['elapsed_seconds']}s elapsed ({budget_left_txt}), "
            f"settling {metrics['pace_settled_per_min']} node(s)/min with median node duration "
            f"{metrics['node_duration_p50_sec']}s; in-flight context compactions: {slot_comp}.",
            f"- Primary research and shared anchors (network is `{metrics['network_reachability']}`): "
            f"{metrics['study_rounds']} study round(s) completed, {metrics['cached_fulltext_papers']} "
            f"unpacked full-text paper(s) in `cache/literature/`, {metrics['cached_external_repos']} "
            f"cloned external repo(s) in `cache/repos/`, {intent_summary}, {profile_summary}, and "
            f"{landmarks_summary}.",
            f"- Exploration diversity and momentum: {metrics['distinct_mechanism_families']} distinct "
            f"mechanism family/families tried, {metrics['mature_non_baseline']} promoted non-baseline "
            f"node(s), {metrics['settled_since_primary_advance']} settled node(s) since the primary "
            f"metric last advanced, {metrics['untested_corpus_leads']} untested lead(s) still waiting "
            f"in `shared/research_corpus.md`, recent mechanisms: {recent_mechs}.",
        ]
    )

    baseline_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_ws_lines: int | None = None
    if baseline_item and baseline_item.code_workspace_path:
        base_fp = collect_workspace_code_footprint(Path(baseline_item.code_workspace_path))
        if coerce_int(base_fp["source_files"]) > 0:
            base_ws_lines = coerce_int(base_fp["total_lines"])
    lead_item = next(
        (
            it
            for it in reversed(items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment")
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
        fp = collect_workspace_code_footprint(
            Path(lead_item.code_workspace_path),
            shared_directory=shared_dir,
            baseline_total_lines=base_ws_lines,
        )
        raw_top = fp["top_largest_files"]
        top_txt = (
            ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        delta_val = fp["delta_vs_baseline_lines"]
        delta_txt = (
            f" ({'+' if int(delta_val) >= 0 else ''}{delta_val} lines vs `#0`)"
            if isinstance(delta_val, int)
            else ""
        )
        lines.append(
            f"- Codebase footprint on lead checkout `#{lead_item.exploration_id}`: "
            f"{fp['source_files']} source file(s) totaling {fp['total_lines']} lines{delta_txt}, "
            f"largest files: {top_txt}; `shared/` holds {fp['shared_files']} file(s) "
            f"({fp['shared_total_lines']} lines){recent_shared_txt}."
        )
    elif shared_dir.is_dir():
        fp = collect_workspace_code_footprint(None, shared_directory=shared_dir)
        lines.append(
            f"- Shared directory footprint: {fp['shared_files']} file(s) "
            f"({fp['shared_total_lines']} lines){recent_shared_txt}."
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
        lines.append(
            "- Active workflow-switch first-lap hypothesis: "
            f"mounted `{first_lap_summary.get('switched_workflow_dir', '')}` targeting "
            f"{first_lap_summary.get('target_mechanism', '')}; we expect "
            f"{first_lap_summary.get('expected_observable_delta', '')} within "
            f"{first_lap_summary.get('verification_horizon_sec', 0)}s (falsified if "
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
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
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
                for diff_line in collect_workspace_numstat_lines(Path(item.code_workspace_path)):
                    lines.append("  " + diff_line)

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
            lines.append(
                f"- `{pulse.member}` is `{pulse.state}` on step `{pulse.step}` (items: {active_items})"
                f"{degraded_tag}: {format_token_count(pulse.active_tokens)} active tokens across "
                f"{pulse.call_count} calls, {pulse.compaction_events} compaction(s), "
                f"{pulse.writes_since_last_exec} file write(s) since last shell execution, "
                f"tool error streak {pulse.consecutive_tool_error_streak}, workspace diff "
                f"+{pulse.workspace_added_lines}/-{pulse.workspace_deleted_lines} across "
                f"{pulse.workspace_files_changed} file(s) (+{pulse.workspace_untracked_files} untracked)."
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
    usage = workflow.cached_usage_summary or collect_session_usage(session_dir, items=items)
    spend_split = compute_oversight_spend_breakdown(session_dir, usage)
    budgets = read_task_budgets(session_dir)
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

    time_part = f"{workflow.task.elapsed_seconds:.0f}s elapsed" + (
        f" / {budgets.time_budget:.0f}s budget" if budgets.time_budget else ""
    )
    tok_part = f"{format_token_count(usage.total.total_tokens)} tokens" + (
        f" / {format_token_count(budgets.token_budget)}" if budgets.token_budget else ""
    )
    cost_part = f"{format_usd(usage.total.cost_usd)} spent" + (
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
        usage if usage is not None else collect_session_usage(resolved, items=resolved_items)
    )
    resolved_split = (
        spend_split
        if spend_split is not None
        else compute_oversight_spend_breakdown(resolved, resolved_usage)
    )
    budgets = read_task_budgets(resolved)
    ckpt = read_checkpoint_json(resolved)

    elapsed = int(resolved_usage.active_seconds or 0)
    settled = [
        it
        for it in resolved_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    mature_non_baseline = sum(1 for it in settled if it.status == "mature")
    stagnant = compute_settled_since_primary_advance(resolved_items)
    families = {
        it.mechanism_family.strip().lower() for it in resolved_items if it.mechanism_family.strip()
    }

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
        or str(ckpt.get("network_reachability") or "").strip()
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
        "distinct_mechanism_families": len(families),
        "untested_corpus_leads": untested_leads,
        "study_rounds": coerce_int(ckpt.get("study_rounds")),
        "network_reachability": net_state,
        "cached_fulltext_papers": cached_papers,
        "cached_external_repos": cached_repos,
        "compactions": compactions,
        "node_duration_p50_sec": node_p50,
        "pace_settled_per_min": pace_per_min,
        "total_tokens": resolved_usage.total.total_tokens,
        "total_cost_usd": round(resolved_usage.total.cost_usd, 4),
        "worker_tokens": resolved_split.worker_usage.total_tokens,
        "worker_cost_usd": round(resolved_split.worker_usage.cost_usd, 4),
        "oversight_tokens": resolved_split.oversight_usage.total_tokens,
        "oversight_cost_usd": round(resolved_split.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(resolved_split.oversight_share_pct, 2),
    }


def collect_workspace_numstat_lines(workspace_path: Path, *, max_files: int = 16) -> list[str]:
    """Return raw `git diff --numstat HEAD` and untracked-file lines for `workspace_path`."""
    if not workspace_path.is_dir():
        return [f"- checkout `{workspace_path}` is not present on disk"]
    lines: list[str] = []
    try:
        numstat = run_git(workspace_path, ["diff", "--numstat", "HEAD"], timeout=4.0)
        raw_rows = [row.strip() for row in numstat.stdout.splitlines() if row.strip()]
        total_added = 0
        total_deleted = 0
        file_summaries: list[str] = []
        for row in raw_rows:
            parts = row.split("\t", 2)
            if len(parts) == 3:
                add_s, del_s, rel_file = parts
                added = int(add_s) if add_s.isdigit() else 0
                deleted = int(del_s) if del_s.isdigit() else 0
                total_added += added
                total_deleted += deleted
                if len(file_summaries) < max_files:
                    file_summaries.append(f"`{rel_file}` (+{added}/-{deleted})")
        untracked_proc = run_git(
            workspace_path, ["ls-files", "--others", "--exclude-standard"], timeout=4.0
        )
        untracked = [u.strip() for u in untracked_proc.stdout.splitlines() if u.strip()]
        lines.append(
            f"- workspace `{workspace_path}` changes vs HEAD (use only to locate files, then read "
            f"full modules): {len(raw_rows)} tracked file(s) (+{total_added}/-{total_deleted} lines), "
            f"{len(untracked)} untracked new file(s)"
        )
        if file_summaries:
            suffix = (
                f" (+{len(raw_rows) - len(file_summaries)} more)"
                if len(raw_rows) > len(file_summaries)
                else ""
            )
            lines.append("  modified files: " + ", ".join(file_summaries) + suffix)
        if untracked:
            shown_u = ", ".join(f"`{u}`" for u in untracked[:8])
            more_u = f" (+{len(untracked) - 8} more)" if len(untracked) > 8 else ""
            lines.append(f"  new untracked files: {shown_u}{more_u}")
    except (OSError, subprocess.SubprocessError):
        lines.append(f"- workspace `{workspace_path}`: git diff stat unavailable")
    return lines


# ------------------------------------------------------------------
# Oversight spend breakdown, multi-anchor frontier, and node ledgers
# ------------------------------------------------------------------


def compute_oversight_spend_breakdown(
    session_dir: Path,
    usage: SessionUsageSummary,
) -> OversightSpendBreakdown:
    """Split cumulative session (+ any managing outer RSI session) spend into workers vs oversight."""
    worker_usage = TokenUsage()
    oversight_usage = TokenUsage()
    role_buckets: dict[str, TokenUsage] = {}

    def canonical_oversight_label(role_name: str) -> str:
        lower = role_name.strip().lower()
        if lower in ("watchdog", "auditor"):
            return "Watchdog"
        if lower in ("checker", "verifier"):
            return "Checker"
        if lower == "supervisor":
            return "Supervisor"
        return role_name.strip()

    if usage.by_role:
        for role_name, role_usage in usage.by_role.items():
            if role_name.strip().lower() in OVERSIGHT_ROLE_NAMES:
                oversight_usage = oversight_usage.add(role_usage)
                canon = canonical_oversight_label(role_name)
                role_buckets[canon] = role_buckets.get(canon, TokenUsage()).add(role_usage)
            else:
                worker_usage = worker_usage.add(role_usage)
    else:
        worker_usage = usage.total

    outer_name: str | None = None
    outer_total = TokenUsage()
    if not any(role_name.strip().lower() == "supervisor" for role_name in usage.by_role):
        outer_match = find_outer_supervisor_usage(session_dir)
        if outer_match is not None:
            outer_name, outer_summary = outer_match
            outer_total = outer_summary.total
            if outer_summary.by_role:
                for role_name, role_usage in outer_summary.by_role.items():
                    if role_name.strip().lower() in OVERSIGHT_ROLE_NAMES:
                        oversight_usage = oversight_usage.add(role_usage)
                        canon = canonical_oversight_label(role_name)
                        role_buckets[canon] = role_buckets.get(canon, TokenUsage()).add(role_usage)
                    else:
                        worker_usage = worker_usage.add(role_usage)
            else:
                oversight_usage = oversight_usage.add(outer_summary.total)
                role_buckets["Supervisor"] = role_buckets.get("Supervisor", TokenUsage()).add(
                    outer_summary.total
                )

    total_cost = worker_usage.cost_usd + oversight_usage.cost_usd
    total_tokens = worker_usage.total_tokens + oversight_usage.total_tokens
    if total_cost > 0.0:
        worker_pct = worker_usage.cost_usd / total_cost * 100.0
        oversight_pct = oversight_usage.cost_usd / total_cost * 100.0
        basis = "usd"
    elif total_tokens > 0:
        worker_pct = worker_usage.total_tokens / total_tokens * 100.0
        oversight_pct = oversight_usage.total_tokens / total_tokens * 100.0
        basis = "tokens"
    else:
        worker_pct = 0.0
        oversight_pct = 0.0
        basis = "usd"

    ordered_roles = tuple(
        sorted(
            (
                (label, bucket)
                for label, bucket in role_buckets.items()
                if bucket.total_tokens > 0 or bucket.cost_usd > 0.0
            ),
            key=lambda pair: (-pair[1].cost_usd, -pair[1].total_tokens, pair[0]),
        )
    )
    return OversightSpendBreakdown(
        outer_session_name=outer_name,
        outer_total_usage=outer_total,
        worker_usage=worker_usage,
        oversight_usage=oversight_usage,
        oversight_by_role=ordered_roles,
        worker_share_pct=worker_pct,
        oversight_share_pct=oversight_pct,
        share_basis=basis,
    )


def find_outer_supervisor_usage(
    inner_session_dir: Path,
) -> tuple[str, SessionUsageSummary] | None:
    """Locate a sibling outer `rsi-default` session managing `inner_session_dir`, if present."""
    parent_dir = inner_session_dir.parent
    if not parent_dir.is_dir():
        return None
    inner_name = inner_session_dir.name
    inner_resolved_str = str(inner_session_dir)

    scanned = 0
    with suppress(OSError):
        for candidate in sorted(parent_dir.iterdir(), key=lambda p: p.name):
            if scanned >= MAX_SIBLING_OUTER_SESSION_SCAN:
                break
            if candidate == inner_session_dir or not candidate.is_dir():
                continue
            scanned += 1
            ckpt_file = (
                candidate
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
                / "checkpoint.json"
            )
            if not ckpt_file.is_file():
                continue
            with suppress(OSError, json.JSONDecodeError):
                ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if not isinstance(ckpt, Mapping):
                    continue
                refs: list[str] = []
                active_ref = ckpt.get("active_inner_session")
                if isinstance(active_ref, str) and active_ref.strip():
                    refs.append(active_ref.strip())
                managed_refs = ckpt.get("managed_inner_sessions")
                if isinstance(managed_refs, list):
                    refs.extend(r.strip() for r in managed_refs if isinstance(r, str) and r.strip())
                matched = any(
                    ref in (inner_name, inner_resolved_str) or Path(ref).name == inner_name
                    for ref in refs
                )
                if matched:
                    outer_usage = read_saved_session_usage(candidate) or collect_session_usage(
                        candidate
                    )
                    if outer_usage.total.total_tokens > 0 or outer_usage.total.cost_usd > 0.0:
                        return candidate.name, outer_usage
    return None


def format_oversight_split_clause(spend_split: OversightSpendBreakdown) -> str:
    """Format worker vs oversight (`Watchdog` + `Checker` + `Supervisor`) share in plain English."""
    if (
        spend_split.share_basis == "tokens"
        and (spend_split.worker_usage.cost_usd + spend_split.oversight_usage.cost_usd) <= 0.0
    ):
        w_val = format_token_count(spend_split.worker_usage.total_tokens)
        o_val = format_token_count(spend_split.oversight_usage.total_tokens)
        role_parts = ", ".join(
            f"{role} {format_token_count(u.total_tokens)}"
            for role, u in spend_split.oversight_by_role
        )
    else:
        w_val = format_usd(spend_split.worker_usage.cost_usd)
        o_val = format_usd(spend_split.oversight_usage.cost_usd)
        role_parts = ", ".join(
            f"{role} {format_usd(u.cost_usd)}" for role, u in spend_split.oversight_by_role
        )
    role_detail = f", broken down into {role_parts}" if role_parts else ""
    return (
        f"Work vs oversight spend: workers took {w_val} ({spend_split.worker_share_pct:.1f}%) "
        f"and oversight took {o_val} ({spend_split.oversight_share_pct:.1f}%{role_detail})"
    )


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
        if gaps.vs_floor is not None:
            clauses.append(
                "vs external floor "
                + gaps.vs_floor.format_clause(
                    include_label=True,
                    include_source=True,
                    is_zh=False,
                )
            )
            if gaps.vs_floor.is_behind:
                floor_lm = gaps.vs_floor.anchor
                src_note = ""
                if floor_lm.source_ref:
                    cited_cnt = count_nodes_referencing_token(
                        settled_non_base,
                        floor_lm.source_ref,
                    )
                    src_note = (
                        f", and `{floor_lm.source_ref}` has been cited by "
                        f"{cited_cnt}/{len(settled_non_base)} settled nodes"
                    )
                untested_floor_rows.append(
                    f"  - Heads-up (untested_stronger_floor on `{condition} / {metric}`): "
                    f"external floor `{floor_lm.label}` ({format_landmark_number(floor_lm.value)}"
                    f"{unit_suffix}) is still ahead of our best node #{best_obs.exploration_id} "
                    f"({gaps.vs_floor.format_delta_only()}; 0/{len(settled_non_base)} settled "
                    f"nodes have reached parity with this floor{src_note})."
                )
        if gaps.vs_target is not None:
            clauses.append(
                "vs target "
                + gaps.vs_target.format_clause(
                    include_label=True,
                    include_source=False,
                    is_zh=False,
                )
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


def count_nodes_referencing_token(
    nodes: Sequence[ExplorationItem],
    raw_token: str,
) -> int:
    """Count how many `nodes` mention `raw_token` (or its `owner/repo` slug) in `external_refs` or notes."""
    variants = build_repo_match_tokens(raw_token)
    if not variants:
        return 0
    matched = 0
    for item in nodes:
        haystack = " ".join(
            [
                item.name,
                item.description,
                item.analysis_summary or "",
                *item.external_refs,
            ]
        ).lower()
        if any(token in haystack for token in variants):
            matched += 1
    return matched


def build_repo_match_tokens(raw_name: str) -> tuple[str, ...]:
    """Derive case-folded substring tokens (`owner__repo`, `owner/repo`, `repo`) for repo matching."""
    cleaned = raw_name.strip().strip("/").lower()
    if not cleaned:
        return ()
    base = cleaned.rsplit("/", 1)[-1]
    tokens: list[str] = [base]
    if "__" in base:
        owner, repo = base.split("__", 1)
        if owner and repo:
            tokens.append(f"{owner}/{repo}")
            if len(repo) >= 5:
                tokens.append(repo)
    return tuple(dict.fromkeys(t for t in tokens if len(t) >= 4))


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
    session_text_parts: list[str] = [lm.source_ref for lm in landmarks if lm.source_ref]
    for doc_name in ("target_profile.md", "research_corpus.md"):
        doc_path = session_directory / SHARED_DIR_NAME / doc_name
        if doc_path.is_file():
            with suppress(OSError, UnicodeError):
                session_text_parts.append(doc_path.read_text(encoding="utf-8", errors="ignore"))
    session_corpus_lower = "\n".join(session_text_parts).lower()
    if not is_session_local_cache and not session_corpus_lower.strip():
        return ()

    readonly_env_paths: set[str] = set()
    latest_rev = read_latest_task_revision(session_directory)
    if isinstance(latest_rev, Mapping):
        env_vars = latest_rev.get("environment_variables")
        if isinstance(env_vars, Mapping):
            for env_val in env_vars.values():
                if isinstance(env_val, str) and env_val.strip():
                    readonly_env_paths.add(Path(env_val.strip()).name.lower())

    settled_all = [it for it in items if it.status in ("mature", "retired")]
    untested: list[str] = []
    with suppress(OSError):
        for entry in sorted(repos_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            entry_lower = entry.name.lower()
            if entry_lower in readonly_env_paths:
                continue
            if "__" not in entry_lower and session_directory.name.lower().startswith(
                f"{entry_lower}-"
            ):
                continue
            tokens = build_repo_match_tokens(entry.name)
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
    if not item.measurements:
        return [f"  - evaluation log: no measurements recorded yet ({cmd_count} command(s) logged)"]

    out = [f"  - evaluation log ({cmd_count} command(s) logged):"]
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
            if m_gaps.vs_floor is not None:
                comparisons.append(
                    "vs external floor "
                    + m_gaps.vs_floor.format_clause(include_label=True, is_zh=False)
                )
            if m_gaps.vs_target is not None:
                comparisons.append(
                    "vs target " + m_gaps.vs_target.format_clause(include_label=True, is_zh=False)
                )

        comp_txt = f" ({'; '.join(comparisons)})" if comparisons else ""
        out.append(
            f"    * `{m.condition} / {m.metric}` [{m.status}]: `{val_txt}`{comp_txt} "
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


def read_checkpoint_json(session_dir: Path) -> dict[str, object]:
    """Read `<session>/runtime/workflow/checkpoint.json` if present without mutating state."""
    ckpt = (
        session_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not ckpt.is_file():
        return {}
    with suppress(OSError, json.JSONDecodeError):
        raw = json.loads(ckpt.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items()}
    return {}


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
