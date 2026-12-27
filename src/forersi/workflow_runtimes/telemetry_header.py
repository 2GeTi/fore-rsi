# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral situational briefing, blind-Checker header, and Stigmergy snapshot builders.

Projects raw on-disk session state into plain conversational check-in briefings with zero LLM
token overhead and zero workflow-specific checkpoint schema leaks:
  1. `build_zero_prose_telemetry_header(...)` gives `Watchdog` and `RsiDefaultWorkflow`
     first-screen structural footprint facts, worker vs oversight spend split with per-node spend
     leaders, evaluation or workflow-authored progress ledgers, genuine-read/genuine-use proof,
     per-node diffs, and live `InFlightPulseMonitor` pulses.
  2. `build_checker_telemetry_header(...)` gives fresh-context blind `Checker` turns an isolated,
     spend-free Screen-1 factual briefing including `#0 -> candidate` cumulative file changes and
     `execution_mode` + startup-load / active-evaluation timings.
  3. `build_global_situation_snapshot(...)` projects live team, budget, and frontier state for
     `Coordinator` turns without placing `Coordinator` on the critical path of worker slots.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage import SessionUsageSummary, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import format_human_list, format_human_wake_reasons
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes import loader, task_state
from forersi.workflow_runtimes import metric_comparisons as mc
from forersi.workflow_runtimes import oversight_spend as spend_mod
from forersi.workflow_runtimes import workspace_change_ledger as ledger_mod
from forersi.workflow_runtimes.experiment_report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    summarize_evaluation_turnaround_telemetry,
)
from forersi.workflow_runtimes.inflight_pulse import (
    InFlightPulseMonitor,
    MemberInFlightPulse,
    TranscriptIncrementalCursor,
    is_live_pid,
    load_agent_states_payload,
    resolve_live_transcript_path,
)
from forersi.workflow_runtimes.knowledge import (
    load_snapshotted_session_knowledge,
    session_knowledge_snapshots_root,
)
from forersi.workflow_runtimes.knowledge_store import KnowledgeStore
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    AnchorDelta,
    ComparisonKey,
    MeasuredBaseline,
    evaluate_landmark_gaps,
)
from forersi.workflow_runtimes.session_location import read_session_workflow_record
from forersi.workflow_runtimes.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    NETWORK_REACHABILITY_ENV_VAR,
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
    extract_target_profile_top_bottleneck,
    list_cached_corpus_entries,
)
from forersi.workflow_runtimes.skills import load_snapshotted_session_skills, session_skills_root
from forersi.workflow_runtimes.task_state import REFERENCE_LANDMARKS_FILENAME, ReferenceLandmark
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

WORKFLOW_TELEMETRY_SUMMARY_FILENAME = "telemetry_summary.json"
_EXPERIMENTER_CACHE: dict[str, bool] = {}
_OWNER_READ_MONITOR = InFlightPulseMonitor()

__all__ = [
    "WORKFLOW_TELEMETRY_SUMMARY_FILENAME",
    "build_checker_telemetry_header",
    "build_global_situation_snapshot",
    "build_screen1_hot_index",
    "build_zero_prose_telemetry_header",
    "collect_session_telemetry_metrics",
    "extract_dead_end_triples",
    "resolve_cache_subdirs",
    "summarize_evaluation_turnaround_telemetry",
    "summarize_full_evaluation_durations",
    "write_workflow_telemetry_summary",
]

_STANDARD_SHARED_DOC_NAMES = frozenset(
    {
        "operator_intent.md",
        "target_profile.md",
        "experiment_runbook.md",
        CODEBASE_HOTSPOTS_FILENAME,
        "reference_landmarks.json",
        "upstream_graduation.md",
        "latest_rsi_review.md",
        "working_register_notes.md",
    }
)
_GENERIC_REF_CONTAINER_TOKENS = frozenset(
    {
        "cache",
        "repos",
        "literature",
        "cache/repos",
        "cache__repos",
        "cache/literature",
        "cache__literature",
        "arxiv.org",
        "arxiv.org/abs",
        "arxiv.org__abs",
        "arxiv.org/pdf",
        "arxiv.org__pdf",
        "github.com",
        "huggingface.co",
    }
)


@dataclass(frozen=True, slots=True)
class _SessionTelemetryContext:
    """Unified read-only on-disk snapshot shared across briefing, snapshot, and metric builders."""

    session_dir: Path
    pool: ExplorationPool | None
    items: tuple[ExplorationItem, ...]
    items_by_id: dict[str, ExplorationItem]
    settled_candidates: tuple[ExplorationItem, ...]
    mature_candidates: tuple[ExplorationItem, ...]
    usage: SessionUsageSummary
    eff_budget: spend_mod.EffectiveSessionBudgetSnapshot
    spend_split: spend_mod.OversightSpendBreakdown
    landmarks: tuple[ReferenceLandmark, ...]
    checkpoint_data: Mapping[str, object]
    latest_revision: Mapping[str, object] | None
    task_submission: Mapping[str, object] | None
    uses_experimenter: bool
    workflow_summary_lines: tuple[str, ...]
    agent_states: dict[str, Mapping[str, object]]
    hardware_leases: tuple[Mapping[str, object], ...] = ()
    ordered_queued_experiments: tuple[Mapping[str, object], ...] = ()
    experiment_resource_units: int = 0
    free_experiment_units: int | None = None
    last_hardware_busy_epoch: float | None = None
    session_skills_dir: Path | None = None
    session_skill_slugs: tuple[str, ...] = ()
    session_knowledge_dir: Path | None = None
    session_knowledge_slugs: tuple[str, ...] = ()
    session_knowledge_articles_count: int = 0
    available_knowledge_articles_count: int = 0
    auth_required_harnesses: tuple[str, ...] = ()
    custom_shared_artifacts: tuple[str, ...] = ()
    exploration_policy: task_state.ExplorationCadencePolicy = field(
        default_factory=task_state.ExplorationCadencePolicy
    )
    experiment_blocker: str | None = None
    quota_notices: tuple[Mapping[str, object], ...] = ()
    pool_read_error: str | None = None

    @property
    def uses_eval_pool(self) -> bool:
        """Return whether the session uses an evaluation pool or has recorded measurements."""
        return self.uses_experimenter or any(
            it.measurements or it.prior_stage_evaluations for it in self.items
        )


@dataclass(frozen=True, slots=True)
class _FrontierSummary:
    """Single-pass `#0` vs frontier vs external floor/target projection and milestone status."""

    rows: list[str]
    baselines_by_key: dict[ComparisonKey, MeasuredBaseline]
    has_unmet_milestone: bool


# ------------------------------------------------------------------
# Primary first-screen situational briefings, Stigmergy snapshot, and metrics
# ------------------------------------------------------------------


def build_checker_telemetry_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render the spend-free Screen-1 factual briefing for fresh-context blind `Checker` turns."""
    return build_zero_prose_telemetry_header(
        session_directory,
        candidate_ids=candidate_ids,
        include_spend=False,
        verification_workspaces=verification_workspaces,
    )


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
    include_spend: bool = True,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render an objective, conversational on-disk situational briefing free of author self-praise."""
    ctx = _load_session_telemetry_context(
        session_directory, companion_session_directory=companion_session_directory
    )
    full_p50, full_eval_clause = summarize_full_evaluation_durations(
        ctx.items, active_seconds=ctx.usage.active_seconds
    )
    metrics = collect_session_telemetry_metrics(
        ctx.session_dir,
        pulses=pulses,
        network_reachability=network_reachability,
        _ctx=ctx,
        _full_eval_p50=full_p50,
    )
    show_eval = ctx.uses_eval_pool
    frontier = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
        )
        if show_eval
        else _FrontierSummary([], {}, False)
    )

    wake_txt = (
        f" Why I am checking in with you now: {format_human_wake_reasons(wake_reasons)}."
        if wake_reasons
        else ""
    )
    hint = "raw code and `artifacts/`" if show_eval else "candidate modules and verification logs"
    settled_n, mature_n = len(ctx.settled_candidates), len(ctx.mature_candidates)
    promo = f"{mature_n}/{settled_n}" if settled_n else "0/0"
    runtime_txt = (
        f"Runtime and spend so far: {_format_budget_and_spend_summary(ctx, own_first=True)}"
        if include_spend
        else f"Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed"
    )
    lines = [
        f"Here is the live on-disk picture for session `{ctx.session_dir.name}` (please open the {hint} directly before reading any author narrative).{wake_txt}",
        *ledger_mod.build_screen1_footprint_lines(
            ctx.session_dir,
            ctx.pool,
            ctx.items,
            ctx.items_by_id,
            ctx.mature_candidates,
            candidate_ids=candidate_ids,
            pulses=pulses,
            review_tree_delta=review_tree_delta,
            verification_workspaces=verification_workspaces,
        ),
        f"- {runtime_txt}. Settled candidate promotions: {promo}.",
    ]
    if ctx.pool_read_error:
        lines.append(
            f"- Storage warning (`explorations/lineage.sqlite3`): read failed ({ctx.pool_read_error}); "
            "exploration items could not be loaded from SQLite."
        )

    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    if show_eval:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        scored = [
            it
            for it in ctx.items
            if it.prior_stage_evaluations or any(m.value is not None for m in it.measurements)
        ]
        if not scored:
            lines.append(
                f"- Cumulative evaluation ledger (unmasked since session start): 0 formal `Experimenter` "
                f"evaluations recorded ({int(cur_elapsed)}s elapsed, zero scored nodes)."
            )
        else:
            non_base = sum(1 for it in scored if it.exploration_id != BASELINE_ID)
            ev_ts = [
                float(it.measured_at_seconds) for it in scored if it.measured_at_seconds is not None
            ]
            since_ev = max(0, int(cur_elapsed - max(ev_ts, default=0.0)))
            mat_ts = [
                float(t)
                for it in ctx.mature_candidates
                if (t := it.completed_at_seconds or it.measured_at_seconds) is not None
            ]
            since_mat = (
                f"{max(0, int(cur_elapsed - max(mat_ts)))}s since last promoted `mature` candidate"
                if mat_ts
                else f"0 non-baseline `mature` promotions across {int(cur_elapsed)}s runtime"
            )
            launch_txt = (
                f" Launch modes: {exec_eff.format_summary(is_zh=False)}."
                if exec_eff.total_runs > 0
                else ""
            )
            lines.append(
                f"- Cumulative evaluation ledger (unmasked since session start): {len(scored)} scored "
                f"node(s) ({non_base} non-baseline), {since_ev}s since last evaluation, {since_mat}.{launch_txt}"
            )
        if include_spend:
            lines.extend(_build_eval_pipeline_lines(ctx, frontier=frontier))

    if ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)
    elif not show_eval:
        active_n = sum(
            1
            for it in ctx.items
            if it.exploration_id != BASELINE_ID
            and it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES
        )
        lines.append(
            f"- Candidate progress ledger (unmasked since session start): {settled_n} settled "
            f"candidate(s) ({mature_n} promoted `mature`), {active_n} active checkout(s) in flight."
        )

    if prior_expectation:
        exp_txt = (
            str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
        )
        reason_txt = format_human_wake_reasons(
            str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
        )
        pmap = (
            prev
            if isinstance(prev := prior_expectation.get("last_checkin_metrics"), Mapping)
            else {}
        )
        specs = (
            ("elapsed_seconds", "elapsed", "s"),
            ("nodes_total", "total nodes", ""),
            ("settled_nodes", "settled", ""),
            ("mature_non_baseline", "promoted mature", ""),
            ("cached_fulltext_papers", "unpacked papers", ""),
            ("cached_external_repos", "cloned repos", ""),
            ("compactions", "compactions", ""),
        )
        d_parts = [
            f"{lbl} {_coerce_int(metrics.get(k)) - _coerce_int(pmap.get(k)):+d}{s} (now {_coerce_int(metrics.get(k))}{s})"
            for k, lbl, s in specs
        ]
        lines.append(
            f"- What changed since our last check-in (triggered earlier by {reason_txt}): "
            f"last time you expected `{exp_txt}`. Since then on disk: {', '.join(d_parts)}."
        )

    def step_age_s(entry: Mapping[str, object] | None) -> int | None:
        raw = (entry or {}).get("turn_started_at_seconds")
        if isinstance(raw, int | float) and not isinstance(raw, bool):
            return max(0, int(cur_elapsed - float(raw)))
        return None

    if include_spend:
        b_left = _coerce_int(metrics["budget_remaining_seconds"])
        b_txt = f"{b_left}s remaining" if b_left >= 0 else "unbounded time budget"
        eval_dur_txt = f" ({full_eval_clause})" if show_eval else ""
        slot_comp = (
            ", ".join(
                f"{p.member} ({p.compaction_events}x)" for p in pulses if p.compaction_events > 0
            )
            or "none"
        )
        pulsed = {p.member for p in pulses}
        unpulsed: list[str] = []
        for m, e in ctx.agent_states.items():
            if m not in pulsed and e.get("role") != "Coordinator" and e.get("state") == "running":
                age = step_age_s(e)
                _, m_sk, m_kb = _resolve_member_mounts(ctx, m)
                age_lbl = f"{age}s in step" if age is not None else "running"
                unpulsed.append(
                    f"`{m}` on `{e.get('step') or 'active_turn'}` ({age_lbl}{_format_member_mount_clause(ctx, m_sk, m_kb)})"
                )
        unsettled_txt = f"; active unsettled steps: {'; '.join(unpulsed)}" if unpulsed else ""
        lines.append(
            f"- Pacing and context health: {metrics['elapsed_seconds']}s elapsed ({b_txt}), "
            f"settling {metrics['pace_settled_per_min']} node(s)/min with median node duration "
            f"{metrics['node_duration_p50_sec']}s{eval_dur_txt}; in-flight context compactions: {slot_comp}{unsettled_txt}."
        )

    sh_root = ctx.session_dir / SHARED_DIR_NAME
    intent_txt = _format_shared_doc(sh_root / "operator_intent.md", "shared/operator_intent.md")
    cache_txt = (
        f"{metrics['cached_fulltext_papers']} unpacked full-text paper(s) in `cache/literature/`, "
        f"{metrics['cached_external_repos']} cloned external repo(s) in `cache/repos/`{_format_cache_recency_clause(ctx)}"
    )
    snap_txt = ""
    if include_spend and ctx.session_skills_dir and ctx.session_skill_slugs:
        snap_txt += f", snapshotted session skills in `{ctx.session_skills_dir}` ({', '.join(f'`{s}`' for s in ctx.session_skill_slugs)})"
    if include_spend and ctx.session_knowledge_dir and ctx.session_knowledge_slugs:
        snap_txt += f", snapshotted knowledge packages in `{ctx.session_knowledge_dir}` ({', '.join(f'`{k}`' for k in ctx.session_knowledge_slugs)})"
    if include_spend and (
        ctx.session_knowledge_articles_count or ctx.available_knowledge_articles_count
    ):
        snap_txt += (
            f", local knowledge cards on disk: {ctx.session_knowledge_articles_count} in `<session>/knowledge/` "
            f"({ctx.available_knowledge_articles_count} total across mounted packages)"
        )

    distinct_files, recent_touches = _summarize_settled_file_touches(ctx)
    net_tag = metrics["network_reachability"]
    if show_eval:
        prof_txt = _format_shared_doc(
            sh_root / "target_profile.md", "shared/target_profile.md", "not written yet"
        )
        opt_docs = (
            f", {_format_shared_doc(sh_root / 'experiment_runbook.md', 'shared/experiment_runbook.md')}"
            if (sh_root / "experiment_runbook.md").is_file()
            else ""
        )
        if (sh_root / CODEBASE_HOTSPOTS_FILENAME).is_file():
            opt_docs += f", {_format_shared_doc(sh_root / CODEBASE_HOTSPOTS_FILENAME, f'shared/{CODEBASE_HOTSPOTS_FILENAME}')}"
        lm_src = (
            "from task requirements + `shared/reference_landmarks.json`"
            if (sh_root / REFERENCE_LANDMARKS_FILENAME).is_file()
            else "from task requirements"
        )
        lm_txt = (
            f"{len(ctx.landmarks)} external reference anchor(s) ({lm_src})"
            if ctx.landmarks
            else "no external anchors declared yet (open frontier anchored on #0 and target_profile invariants)"
        )
        wf_name, session_ext_refs = spend_mod.resolve_session_workflow_and_external_refs(
            ctx.session_dir,
            checkpoint_data=ctx.checkpoint_data,
        )
        cand_total, ext_grounded, mech_fams, closed_streak = pool_mod.summarize_research_grounding(
            ctx.items,
            session_external_refs=session_ext_refs,
            no_external_benchmarks=task_state.read_no_external_benchmarks_confirmed(
                ctx.session_dir
            ),
            workflow_name=wf_name,
        )
        grounding_txt = ""
        if cand_total > 0:
            streak_txt = (
                f", trailing zero-external-source streak: {closed_streak}"
                if closed_streak > 0
                else ""
            )
            grounding_txt = (
                f"; candidate research grounding: {ext_grounded}/{cand_total} non-baseline node(s) "
                f"cite external primary sources across {mech_fams} mechanism family(ies){streak_txt}"
            )
        lines.append(
            f"- Primary research and shared anchors (network is `{net_tag}`): {metrics['study_rounds']} study round(s) "
            f"completed, {cache_txt}{snap_txt}, {intent_txt}, {prof_txt}{opt_docs}, and {lm_txt}{grounding_txt}."
        )
        if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
            lines.append(skill_diag)
        streaks = ""
        if (sr_n := _coerce_int(metrics["local_self_retire_streak"])) > 0:
            streaks += f", {sr_n} consecutive unilateral self-retirement(s) without Checker review"
        if (zh_n := _coerce_int(metrics["zero_hardware_retire_streak"])) > 0:
            streaks += (
                f", {zh_n} trailing zero-hardware local self-retirement(s) (`has_experiment=False`)"
            )
        adv_lbl = (
            "settled node(s) without crossing an unbeaten floor/leaderboard target"
            if frontier.has_unmet_milestone
            else "settled node(s) since last primary frontier advance"
        )
        lines.append(
            f"- Exploration file-touch diversity and promotion momentum: {len(distinct_files)} distinct workspace file(s) "
            f"modified across {settled_n} settled candidate(s), {mature_n} promoted non-baseline node(s) ({_format_recent_promotions_clause(ctx, frontier)}), "
            f"{metrics['settled_since_primary_advance']} {adv_lbl}{streaks}; recent settled touches: {recent_touches}."
        )
    else:
        lines.append(
            f"- Task requirements and primary cache anchors (network is `{net_tag}`): {intent_txt}, {cache_txt}{snap_txt}."
        )
        if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
            lines.append(skill_diag)
        lines.append(
            f"- Candidate file-touch diversity and promotion momentum: {len(distinct_files)} distinct file(s) modified "
            f"across {settled_n} settled candidate(s), {mature_n} promoted non-baseline `mature` candidate(s); recent settled touches: {recent_touches}."
        )

    if include_spend and (show_eval or any(it.exploration_id != BASELINE_ID for it in ctx.items)):
        lines.append(
            _format_synthesis_policy_line(
                ctx, label="Search-tree synthesis cadence and restudy policy"
            )
        )

    if reanchor := [p.member for p in pulses if p.compactions_since_principle_read >= 1]:
        p_txt = (
            ", ".join(f"`{p}`" for p in principle_reanchor_paths)
            if principle_reanchor_paths
            else "the primary principle guides"
        )
        lines.append(
            f"- Compaction drift watch: {', '.join(f'`{m}`' for m in reanchor)} compacted context without yet re-reading {p_txt}."
        )

    if first_lap_summary:
        rh = first_lap_summary.get("verification_horizon_sec")
        h_txt = (
            f"within {int(rh)}s"
            if isinstance(rh, int | float) and not isinstance(rh, bool) and int(rh) > 0
            else "on the next settled post-switch wave"
        )
        lines.append(
            f"- Active workflow-switch first-lap hypothesis: mounted `{first_lap_summary.get('switched_workflow_dir', '')}` "
            f"targeting {first_lap_summary.get('target_mechanism', '')}; we expect {first_lap_summary.get('expected_observable_delta', '')} "
            f"{h_txt} (falsified if {first_lap_summary.get('falsification_signal', '')}); "
            f"{first_lap_summary.get('slots_on_active_workflow', 0)} slot(s) currently run the new workflow and "
            f"{first_lap_summary.get('slots_pinned_to_legacy_workflow', 0)} legacy slot(s) are still draining."
        )

    if show_eval:
        hdr = (
            "\nWhere the numbers stand against `#0` and external floors/targets:"
            if ctx.landmarks
            else "\nWhere the numbers stand against `#0` baseline:"
        )
        lines.extend([hdr, *frontier.rows])

    lines.extend(
        _build_inspected_nodes_lines(
            ctx,
            candidate_ids=candidate_ids,
            frontier=frontier,
            show_eval_pool=show_eval,
            include_spend=include_spend,
            pulses=pulses,
            verification_workspaces=verification_workspaces,
        )
    )
    if shared_diffs := ledger_mod.collect_session_shared_diff_lines(ctx.session_dir):
        lines.extend(["\nShared directory changes since baseline:", *shared_diffs])

    if include_spend and ctx.hardware_leases:
        lease_rows: list[str] = []
        for lrow in ctx.hardware_leases:
            raw_u = lrow.get("units")
            u_txt = (
                ", ".join(f"`{u}`" for u in raw_u) if isinstance(raw_u, list) and raw_u else "none"
            )
            lpid = lrow.get("pid")
            has_pid = isinstance(lpid, int) and not isinstance(lpid, bool) and lpid > 0
            lrun = is_live_pid(lpid) if has_pid else bool(lrow.get("pid_running"))
            if lrun and lpid is not None:
                st_txt = f"detached PID {lpid} running"
            elif lpid is not None:
                st_txt = f"PID {lpid} exited (hardware lease idle)"
            else:
                st_txt = "no detached PID active (hardware lease idle)"
            lease_rows.append(
                f"`#{lrow.get('item_id') or '?'}` on {u_txt} ({lrow.get('owner') or 'unassigned'}, {st_txt})"
            )
        lines.append(f"- Held hardware leases on disk: {'; '.join(lease_rows)}.")

    if pulses:
        lines.append("\nLive in-flight worker activity right now:")
        tot_cache = _coerce_int(metrics["cached_fulltext_papers"]) + _coerce_int(
            metrics["cached_external_repos"]
        )
        for p in pulses:
            lines.append(
                _format_live_pulse_line(
                    ctx, p, step_age_s(ctx.agent_states.get(p.member)), tot_cache
                )
            )
    return "\n".join(lines)


def build_global_situation_snapshot(
    workflow: TaskPoolWorkflow | Path,
    *,
    include_spend: bool = True,
) -> str:
    """Build a zero-LLM read-only live team and frontier status summary for `Coordinator` or handoff turns."""
    if isinstance(workflow, Path):
        sdir = workflow.expanduser().resolve()
        ctx = _load_session_telemetry_context(sdir)
        builtin_kb_roots: tuple[Path, ...] = ()
    else:
        sdir = workflow.session_directory
        has_db = (
            sdir / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME
        ).is_file()
        if not workflow.exploration_pool.read_only or has_db:
            items, progress = workflow.exploration_pool.read_progress()
        else:
            items, progress = [], pool_mod.SessionProgress()
        ctx = _load_session_telemetry_context(
            sdir,
            items=items,
            progress=progress,
            usage=workflow.cached_usage_summary,
            active_seconds=workflow.task.elapsed_seconds,
        )
        builtin_kb_roots = tuple(workflow.effective_knowledge_roots() or workflow.knowledge_dirs)

    counts: dict[str, int] = {}
    retired: list[str] = []
    for it in ctx.items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.status == "retired" and it.exploration_id != BASELINE_ID:
            reason = " ".join((it.branch_stop_reason or "falsified or retired").split())[:140]
            retired.append(f"- `#{it.exploration_id}` ({it.name}): {reason}")

    kb = KnowledgeStore(sdir, package_roots=builtin_kb_roots)
    kb_n = len(kb.list_session())
    pkg_txt = (
        f"; {len(ctx.session_knowledge_slugs)} mounted knowledge package(s) ({', '.join(f'`{s}`' for s in ctx.session_knowledge_slugs)})"
        if ctx.session_knowledge_slugs
        else ""
    )
    counts_txt = (
        ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no nodes registered yet"
    )
    runtime_line = (
        f"- Runtime and budgets: {_format_budget_and_spend_summary(ctx, own_first=False)}."
        if include_spend
        else f"- Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed."
    )
    lines = [
        "Current session snapshot on disk:",
        runtime_line,
        f"- Exploration tree: {counts_txt}; {kb_n} session knowledge article(s){pkg_txt}; {len(WatchdogReports(sdir).list())} Watchdog review(s) logged.",
    ]
    show_eval_snap = ctx.uses_eval_pool
    frontier_snap = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=sdir,
            latest_revision=ctx.latest_revision,
        )
        if show_eval_snap
        else _FrontierSummary([], {}, False)
    )
    if show_eval_snap:
        lines.append(
            _format_synthesis_policy_line(ctx, label="Search-tree synthesis and restudy policy")
        )
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        if exec_eff.total_runs > 0:
            lines.append(f"- Evaluation launch & warm/hot reuse: {exec_eff.format_summary()}.")
        lines.extend(_build_eval_pipeline_lines(ctx, frontier=frontier_snap))
    if skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx):
        lines.append(skill_diag)

    live_auth = tuple(
        sorted({*getattr(workflow, "auth_required_harnesses", ()), *ctx.auth_required_harnesses})
    )
    live_qnotices: Sequence[Mapping[str, object]] = (
        tuple(workflow.agent_scheduler.quota_notices_snapshot())
        if not isinstance(workflow, Path)
        else ()
    ) or ctx.quota_notices
    stop = task_state.read_task_stop(sdir)
    lines.extend(_format_action_ownership_lines(ctx, live_auth, live_qnotices, stop))

    if show_eval_snap:
        hdr = (
            "\nCurrent scores against `#0` and external reference anchors:"
            if ctx.landmarks
            else "\nCurrent scores against `#0` baseline:"
        )
        lines.extend([hdr, *frontier_snap.rows])
    elif ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    agent_lines: list[str] = []
    for m, e in ctx.agent_states.items():
        if e.get("role") != "Coordinator" and e.get("state") != "retired":
            raw_ids = e.get("item_ids")
            its = (
                ", ".join(f"`#{i}`" for i in raw_ids)
                if isinstance(raw_ids, list) and raw_ids
                else "none"
            )
            m_spec, m_sk, m_kb = _resolve_member_mounts(ctx, m)
            spec_tag = f", specialty {m_spec!r}" if m_spec else ""
            mount_tag = _format_member_mount_clause(ctx, m_sk, m_kb, show_empty=True)
            agent_lines.append(
                f"- `{m}` ({e.get('role')}{spec_tag}): `{e.get('state')}` at step `{e.get('step') or 'idle'}` (items: {its}{mount_tag})"
            )
    if agent_lines:
        lines.extend(["\nLive team members and what each slot is doing:", *agent_lines])
    if retired:
        lines.extend(["\nRecently falsified or retired branches:", *retired[-4:]])
    return "\n".join(lines)


def extract_dead_end_triples(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    *,
    limit: int = 5,
) -> list[str]:
    """Extract compact `(mechanism/route | blocking physical premise | measured outcome/#ID)` triples."""
    triples: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in reversed(items):
        eid = item.exploration_id or ""
        if not eid or eid == BASELINE_ID or item.status != "retired" or item.reused_from:
            continue
        key = (eid, " ".join(item.name.split()).lower())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        mech = item.mechanism_family.strip() or " ".join(item.name.split())
        raw_premise = " ".join(
            (
                item.branch_stop_reason
                or item.analysis_summary
                or item.experiment_summary
                or "retired"
            ).split()
        )
        premise = (raw_premise[:137].rstrip() + "...") if len(raw_premise) > 140 else raw_premise
        measured_bits: list[str] = []
        for m in item.measurements[:2]:
            if m.value is None:
                continue
            usuf = f" {m.unit}" if m.unit else ""
            p_sum = mc.resolve_parent_metric_anchors(
                item,
                mc.comparison_key(m),
                items_by_id,
                same_run_controls=m.parents,
            )
            if (sp := p_sum.strongest_parent) is not None:
                delta_str = mc.format_landmark_number(m.value - sp.value, signed=True)
                measured_bits.append(
                    f"{m.condition}/{m.metric}={mc.format_landmark_number(m.value)}{usuf} ({delta_str} vs #{sp.resolved_id})"
                )
            else:
                measured_bits.append(
                    f"{m.condition}/{m.metric}={mc.format_landmark_number(m.value)}{usuf}"
                )
        outcome = (
            "; ".join(measured_bits)
            if measured_bits
            else (
                "local probe disproof (`has_experiment=False`)"
                if pool_mod.is_zero_hardware_local_retirement(item)
                else "retired without valid gain"
            )
        )
        triples.append(f"- `#{eid}` (`{mech[:72]}`) | Premise: {premise} | Outcome: {outcome}")
        if len(triples) >= limit:
            break
    triples.reverse()
    return triples


def build_screen1_hot_index(
    session_directory: Path,
    *,
    max_bytes: int = 3_400,
    include_spend: bool = False,
) -> str:
    """Build a `<= 3.4 KB` Screen-1 Hot Index pairing frontier gaps, stepping stones, bottlenecks, dead-end triples, and cold disk pointers."""
    ctx = _load_session_telemetry_context(session_directory)
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    lines: list[str] = []

    if include_spend:
        lines.append(
            f"- Runtime & budget: {_format_budget_and_spend_summary(ctx, own_first=False)}"
        )

    if ctx.uses_eval_pool:
        frontier = summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
        )
        for frow in frontier.rows[:4]:
            if not frow.startswith("  - "):
                lines.append(frow)
        if (
            promo_clause := _format_recent_promotions_clause(ctx, frontier)
        ) and promo_clause != "none yet":
            lines.append(f"- Latest mature net gains vs own strongest parent: {promo_clause}.")
        if unabs_line := _build_unabsorbed_adoptable_nodes_line(ctx):
            lines.append(unabs_line)

    top_sink = extract_target_profile_top_bottleneck(sh_root, max_chars=240)
    wf_name, _ = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir,
        checkpoint_data=ctx.checkpoint_data,
    )
    stagnant_n = pool_mod.compute_settled_since_primary_advance(
        ctx.items,
        landmarks=ctx.landmarks,
        workflow_name=wf_name,
    )
    if top_sink:
        stag_clause = (
            f" ({stagnant_n} settled node(s) since last primary advance)" if stagnant_n > 0 else ""
        )
        lines.append(
            f"- Top unclosed bottleneck share (`target_profile.md`){stag_clause}: {top_sink}"
        )
    elif stagnant_n > 0:
        lines.append(
            f"- Frontier momentum: {stagnant_n} settled node(s) since last primary advance."
        )

    if triples := extract_dead_end_triples(ctx.items, ctx.items_by_id, limit=5):
        lines.append(
            "- Verified falsified dead-end triples (mechanism | blocking premise | outcome):"
        )
        lines.extend(f"  {t}" for t in triples)

    pointer_specs = (
        (sh_root / "operator_intent.md", "shared/operator_intent.md"),
        (sh_root / CODEBASE_HOTSPOTS_FILENAME, f"shared/{CODEBASE_HOTSPOTS_FILENAME}"),
        (sh_root / "target_profile.md", "shared/target_profile.md"),
        (sh_root / "experiment_runbook.md", "shared/experiment_runbook.md"),
        (
            ctx.session_dir / pool_mod.EXPLORATIONS_DIR_NAME / mc.FRONTIER_BRIEF_FILENAME,
            f"{pool_mod.EXPLORATIONS_DIR_NAME}/{mc.FRONTIER_BRIEF_FILENAME}",
        ),
        (ctx.session_dir / "knowledge" / "index.md", "knowledge/index.md"),
    )
    disk_ptrs = [
        f"`{full_p}` ({_format_shared_doc(full_p, rel_lbl).split('(', 1)[-1]}"
        for full_p, rel_lbl in pointer_specs
        if full_p.is_file() and "(" in _format_shared_doc(full_p, rel_lbl)
    ]
    if disk_ptrs:
        lines.append(
            "- Lossless cold disk archives (open targeted sections on demand): "
            + ", ".join(disk_ptrs)
        )

    if max_bytes <= 0:
        return "\n".join(lines)
    kept: list[str] = []
    used = 0
    for ln in lines:
        cost = len(ln.encode("utf-8")) + (1 if kept else 0)
        if used + cost > max_bytes:
            break
        kept.append(ln)
        used += cost
    return "\n".join(kept)


def collect_session_telemetry_metrics(
    session_directory: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    network_reachability: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    _ctx: _SessionTelemetryContext | None = None,
    _full_eval_p50: float | None = None,
) -> dict[str, int | float | str]:
    """Collect deterministic physical pacing, corpus cache, and spend-split telemetry metrics."""
    ctx = _ctx or _load_session_telemetry_context(session_directory, items=items)
    full_p50 = (
        _full_eval_p50
        if _ctx is not None
        else summarize_full_evaluation_durations(
            ctx.items, active_seconds=ctx.usage.active_seconds
        )[0]
    )
    elapsed = int(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0)
    t_budget = ctx.eff_budget.budgets.time_budget
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    papers_n, repos_n = count_cached_corpus_entries(literature_dir=lit_dir, repos_dir=repos_dir)
    durs = [
        d
        for it in ctx.settled_candidates
        if (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None and d >= 0
    ]
    net_state = (
        network_reachability
        or os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
        or str(ctx.checkpoint_data.get("network_reachability") or "").strip()
        or "unknown"
    )
    sp = ctx.spend_split
    settled_n = len(ctx.settled_candidates)
    exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
    wf_name, session_ext_refs = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir,
        checkpoint_data=ctx.checkpoint_data,
    )
    _, ext_grounded, mech_fams, closed_streak = pool_mod.summarize_research_grounding(
        ctx.items,
        session_external_refs=session_ext_refs,
        no_external_benchmarks=task_state.read_no_external_benchmarks_confirmed(ctx.session_dir),
        workflow_name=wf_name,
    )
    q_stats, _ = _summarize_evaluation_queue_backlog(ctx)
    return {
        "elapsed_seconds": elapsed,
        "budget_remaining_seconds": max(0, int(t_budget - elapsed)) if t_budget is not None else -1,
        "nodes_total": len(ctx.items),
        "exploring_nodes": q_stats["exploring_nodes"],
        "queued_for_experiment_nodes": q_stats["queued_nodes"],
        "non_deferred_queued_nodes": q_stats["non_deferred_queued_nodes"],
        "tier1_screen_verified_full_queued_nodes": q_stats["tier1_queued_nodes"],
        "experimenting_nodes": q_stats["experimenting_nodes"],
        "experiment_resource_units": q_stats["total_units"],
        "free_experiment_units": q_stats["free_units"],
        "oldest_queued_wait_seconds": q_stats["oldest_wait_seconds"],
        "idle_units_with_queue_seconds": q_stats["idle_gap_seconds"],
        "estimated_queue_drain_seconds": q_stats["estimated_drain_seconds"],
        "settled_nodes": settled_n,
        "hardware_settled_nodes": sum(
            1 for it in ctx.settled_candidates if not pool_mod.is_zero_hardware_local_retirement(it)
        ),
        "mature_non_baseline": len(ctx.mature_candidates),
        "settled_since_primary_advance": pool_mod.compute_settled_since_primary_advance(
            ctx.items,
            landmarks=ctx.landmarks,
            workflow_name=wf_name,
        ),
        "local_self_retire_streak": pool_mod.count_trailing_local_self_retirements(ctx.items),
        "zero_hardware_retire_streak": pool_mod.count_trailing_zero_hardware_retirements(ctx.items),
        "closed_door_zero_ref_streak": closed_streak,
        "externally_grounded_nodes": ext_grounded,
        "distinct_mechanism_families": mech_fams,
        "hot_reload_runs": exec_eff.hot_reload_runs,
        "warm_reuse_runs": exec_eff.warm_reuse_runs,
        "cold_start_runs": exec_eff.cold_start_runs,
        "startup_load_seconds": exec_eff.startup_load_seconds,
        "active_eval_seconds": exec_eff.active_eval_seconds,
        "session_knowledge_articles": ctx.session_knowledge_articles_count,
        "available_knowledge_articles": ctx.available_knowledge_articles_count,
        "study_rounds": _coerce_int(ctx.checkpoint_data.get("study_rounds")),
        "network_reachability": net_state,
        "cached_fulltext_papers": papers_n,
        "cached_external_repos": repos_n,
        "compactions": sum(p.compaction_events for p in pulses),
        "node_duration_p50_sec": round(float(median(durs)), 1) if durs else 0.0,
        "full_eval_node_duration_p50_sec": full_p50 if full_p50 is not None else 0.0,
        "pace_settled_per_min": round(settled_n / max(elapsed / 60.0, 1.0), 3)
        if elapsed > 0
        else 0.0,
        "total_tokens": ctx.usage.total.total_tokens,
        "total_cost_usd": round(ctx.usage.total.cost_usd, 4),
        "worker_tokens": sp.worker_usage.total_tokens,
        "worker_cost_usd": round(sp.worker_usage.cost_usd, 4),
        "oversight_tokens": sp.oversight_usage.total_tokens,
        "oversight_cost_usd": round(sp.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(sp.oversight_share_pct, 2),
    }


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None = None,
    limit: int = 5,
) -> tuple[float | None, str]:
    """Return `(median_full_node_seconds, prose_summary)` for settled nodes with valid full evaluations."""
    full_nodes = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID
        and it.reused_from is None
        and it.status in ("mature", "retired")
        and any(m.status == "valid" and m.value is not None for m in it.measurements)
    ]
    if not full_nodes:
        return None, "no settled full evaluations yet"

    node_durs, eval_durs, recent = [], [], []
    tail_start = max(0, len(full_nodes) - limit)
    for idx, item in enumerate(full_nodes):
        tot, exp = item.node_duration_seconds(active_seconds), item.total_experiment_seconds()
        if (eff := float(tot) if tot is not None and tot > 0 else float(exp)) > 0:
            node_durs.append(eff)
        if exp > 0:
            eval_durs.append(float(exp))
        if idx >= tail_start:
            eid = item.exploration_id or "?"
            if tot and tot > 0 and exp > 0:
                recent.append(f"#{eid} {round(tot)}s total ({exp}s eval)")
            elif tot and tot > 0:
                recent.append(f"#{eid} {round(tot)}s total")
            elif exp > 0:
                recent.append(f"#{eid} {exp}s eval")
    if not node_durs:
        return None, "no measured full-evaluation durations yet"
    p50 = round(float(median(node_durs)), 1)
    ev_txt = f", eval p50 {round(float(median(eval_durs)), 1)}s" if eval_durs else ""
    rec_txt = f": {', '.join(recent)}" if recent else ""
    return p50, f"full-eval node p50 {p50}s{ev_txt}; recent full evaluations{rec_txt}"


def write_workflow_telemetry_summary(
    session_dir: Path, lines: Sequence[str], *, uses_experimenter: bool
) -> Path:
    """Persist workflow-authored objective progress bullets to `runtime/workflow/telemetry_summary.json`."""
    rt, wf = WorkflowConfig.RUNTIME_DIR_NAME, WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    target = session_dir.expanduser().resolve() / rt / wf / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    payload = {
        "lines": [ln.strip() for ln in lines if isinstance(ln, str) and ln.strip()],
        "uses_experimenter": uses_experimenter,
    }
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return target


def resolve_cache_subdirs(session_dir: Path) -> tuple[Path, Path]:
    """Resolve `cache/literature` and `cache/repos` from `workflow.json` or standard project layout."""
    roots = [session_dir]
    if session_dir.parent.name == "subworkflows":
        roots.append(session_dir.parent.parent)
    for root_dir in roots:
        rec_file = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        if rec_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
                if (
                    isinstance(rec, Mapping)
                    and isinstance(saved := rec.get("cache_dir"), str)
                    and saved.strip()
                ):
                    croot = Path(saved.strip()).expanduser().resolve()
                    return croot / "literature", croot / "repos"
    sibling = session_dir.parent.parent / "cache"
    for cand in (sibling, session_dir.parent / "cache", session_dir / "cache"):
        if cand.is_dir():
            return cand / "literature", cand / "repos"
    return sibling / "literature", sibling / "repos"


# ------------------------------------------------------------------
# Unified session context loader & queue/mount/spend formatters
# ------------------------------------------------------------------


def _infer_uses_experimenter(
    resolved: Path,
    items: Sequence[ExplorationItem],
    explicit_flag: bool | None,
    sub_map: Mapping[str, object] | None,
    agent_states: Mapping[str, Mapping[str, object]],
) -> bool:
    """Resolve whether `resolved` runs an `Experimenter` role or records formal measurements."""
    if any(it.measurements or it.prior_stage_evaluations for it in items):
        return True
    if explicit_flag is not None:
        return explicit_flag
    rec = read_session_workflow_record(resolved)
    spec = (
        str(rec.get("workflow_spec") or rec.get("workflow_name") or "").strip()
        if isinstance(rec, Mapping)
        else ""
    )
    if not spec and resolved.name.startswith("check-"):
        spec = resolved.name.removeprefix("check-").strip()
    if spec and spec != "generic":
        if (cached := _EXPERIMENTER_CACHE.get(spec)) is not None:
            return cached
        with suppress(Exception):
            wf_cls = loader.load_workflow_class(loader.canonicalize_workflow_spec(spec))
            if isinstance(roles := getattr(wf_cls, "agent_roles", None), Mapping):
                _EXPERIMENTER_CACHE[spec] = "Experimenter" in roles
                return _EXPERIMENTER_CACHE[spec]
    team = sub_map.get("agent_team") if isinstance(sub_map, Mapping) else None
    if isinstance(team, Mapping) and isinstance(roles := team.get("roles"), Mapping) and roles:
        return "Experimenter" in roles
    obs = {
        str(e.get("role") or "")
        for e in agent_states.values()
        if e.get("role") and e.get("role") != "Coordinator"
    }
    return ("Experimenter" in obs) if obs else True


def _load_session_telemetry_context(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    progress: pool_mod.SessionProgress | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    companion_session_directory: Path | None = None,
) -> _SessionTelemetryContext:
    """Load `ExplorationPool`, usage, merged budget, landmarks, and workflow capabilities once."""
    resolved = session_directory.expanduser().resolve()
    pool: ExplorationPool | None = None
    res_items: tuple[ExplorationItem, ...] = tuple(items) if items is not None else ()
    exp_blocker: str | None = (
        (progress.experiment_blocker or "").strip() or None if progress is not None else None
    )
    pool_read_error: str | None = None
    if (resolved / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file():
        try:
            pool = ExplorationPool(resolved, read_only=True)
            if items is None:
                loaded_items, loaded_progress = pool.read_progress()
                res_items = tuple(loaded_items)
                if progress is None:
                    exp_blocker = (loaded_progress.experiment_blocker or "").strip() or None
            elif progress is None:
                _, loaded_progress = pool.read_progress()
                exp_blocker = (loaded_progress.experiment_blocker or "").strip() or None
        except (OSError, sqlite3.Error, ValueError) as error:
            pool_read_error = f"{type(error).__name__}: {' '.join(str(error).split())}"
            logger.warning("Could not read ExplorationPool at {}: {}", resolved, error)

    by_id = {it.exploration_id: it for it in res_items if it.exploration_id is not None}
    settled = tuple(
        it
        for it in res_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    )
    res_usage = usage or spend_mod.collect_richer_session_usage(resolved, items=res_items)
    eff_budget = spend_mod.resolve_effective_session_budget_and_usage(
        resolved, own_usage=res_usage, active_seconds=active_seconds
    )
    res_split = spend_mod.compute_oversight_spend_breakdown(
        resolved, res_usage, companion_session_directory=companion_session_directory
    )
    agent_states: dict[str, Mapping[str, object]] = {}
    hardware_leases: list[Mapping[str, object]] = []
    ordered_queued: list[Mapping[str, object]] = []
    exp_res_units = 0
    free_exp_units: int | None = None
    last_hw_busy: float | None = None
    auth_slots: set[str] = set()
    quota_notices: list[Mapping[str, object]] = []
    if (payload := load_agent_states_payload(resolved)) is not None:
        if isinstance(hl := payload.get("hardware_leases"), list):
            hardware_leases = [row for row in hl if isinstance(row, Mapping)]
        if isinstance(oq := payload.get("ordered_queued_experiments"), list):
            ordered_queued = [row for row in oq if isinstance(row, Mapping)]
        if isinstance(arh := payload.get("auth_required_harnesses"), list):
            auth_slots.update(str(h).strip() for h in arh if str(h).strip())
        if isinstance(qn := payload.get("quota_notices"), list):
            quota_notices = [row for row in qn if isinstance(row, Mapping)]
        if "experiment_resource_units" in payload:
            exp_res_units = max(0, _coerce_int(payload.get("experiment_resource_units")))
        if isinstance(raw_free := payload.get("free_experiment_units"), int) and not isinstance(
            raw_free, bool
        ):
            free_exp_units = max(0, raw_free)
        if (
            isinstance(raw_lhb := payload.get("last_hardware_busy_epoch"), int | float)
            and not isinstance(raw_lhb, bool)
            and float(raw_lhb) > 0.0
        ):
            last_hw_busy = float(raw_lhb)
        if isinstance(members := payload.get("members"), list):
            for e in members:
                if isinstance(e, Mapping):
                    if (
                        e.get("state") == "auth_required"
                        and isinstance(eh := e.get("harness"), str)
                        and eh.strip()
                    ):
                        auth_slots.add(eh.strip())
                    if (wg := str(e.get("workgroup") or "").strip()) and (
                        ag := str(e.get("agent") or "").strip()
                    ):
                        agent_states[f"{wg}/{ag}"] = e
    auth_req_harnesses = tuple(sorted(auth_slots))

    rev_num, latest_rev = task_state.read_latest_task_revision_with_number(resolved)
    raw_sub = (
        latest_rev.get("task_submission", latest_rev) if isinstance(latest_rev, Mapping) else None
    )
    sub_map = raw_sub if isinstance(raw_sub, Mapping) else None
    if (
        exp_res_units == 0
        and isinstance(sub_map, Mapping)
        and isinstance(cons := sub_map.get("constraints"), Mapping)
        and isinstance(res_m := cons.get("resources"), Mapping)
        and isinstance(er := res_m.get("experiment_resources"), Mapping)
        and isinstance(u := er.get("units"), Mapping)
    ):
        exp_res_units = len(u)

    wf_lines: tuple[str, ...] = ()
    exp_flag: bool | None = None
    sum_file = (
        resolved
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    )
    if sum_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            if isinstance(sobj := json.loads(sum_file.read_text(encoding="utf-8")), Mapping):
                if isinstance(rl := sobj.get("lines"), list):
                    wf_lines = tuple(ln.strip() for ln in rl if isinstance(ln, str) and ln.strip())
                if isinstance(ue := sobj.get("uses_experimenter"), bool):
                    exp_flag = ue

    uses_exp = _infer_uses_experimenter(resolved, res_items, exp_flag, sub_map, agent_states)
    ckpt = spend_mod.read_checkpoint_json(resolved)
    snap_skills = load_snapshotted_session_skills(resolved)
    snap_kbs = load_snapshotted_session_knowledge(resolved)
    kb_store = KnowledgeStore(resolved, package_roots=tuple(k.directory for k in snap_kbs))
    sess_kb_count = len(kb_store.list_session())
    avail_kb_count = len(kb_store.list_all())
    custom_shared = tuple(
        rel
        for rel in sorted(ledger_mod.list_non_ephemeral_shared_files(resolved / SHARED_DIR_NAME))
        if rel not in _STANDARD_SHARED_DOC_NAMES and not rel.startswith("workgroups/")
    )
    exp_policy = task_state.resolve_exploration_cadence_policy(
        resolved,
        revision_payload=latest_rev,
        revision_number=rev_num,
        checkpoint_data=ckpt,
    )
    return _SessionTelemetryContext(
        resolved,
        pool,
        res_items,
        by_id,
        settled,
        tuple(it for it in settled if it.status == "mature"),
        res_usage,
        eff_budget,
        res_split,
        tuple(task_state.read_reference_landmarks(resolved)),
        ckpt,
        latest_rev,
        sub_map,
        uses_exp,
        wf_lines,
        agent_states,
        tuple(hardware_leases),
        tuple(ordered_queued),
        exp_res_units,
        free_exp_units,
        last_hw_busy,
        (session_skills_root(resolved) / "skills").resolve() if snap_skills else None,
        tuple(s.slug for s in snap_skills),
        session_knowledge_snapshots_root(resolved).resolve() if snap_kbs else None,
        tuple(kb.slug for kb in snap_kbs),
        sess_kb_count,
        avail_kb_count,
        auth_req_harnesses,
        custom_shared,
        exp_policy,
        exp_blocker,
        tuple(quota_notices),
        pool_read_error,
    )


def _summarize_settled_file_touches(ctx: _SessionTelemetryContext) -> tuple[set[str], str]:
    """Return `(distinct_modified_files, recent_5_settled_touches_summary)`."""
    distinct: set[str] = set()
    recent: list[str] = []
    if ctx.pool is not None and ctx.settled_candidates:
        rec_ids = {it.exploration_id for it in ctx.settled_candidates[-5:] if it.exploration_id}
        for item in ctx.settled_candidates:
            if not (eid := item.exploration_id):
                continue
            deltas = ledger_mod.collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, item)
            distinct.update(rel for rel, _, _ in deltas)
            if eid in rec_ids:
                shown = (
                    ", ".join(f"`{rel}` (+{a}/-{r})" for rel, a, r in deltas[:3])
                    if deltas
                    else "0 files (+0/-0)"
                )
                more = f" (+{len(deltas) - 3} more)" if len(deltas) > 3 else ""
                recent.append(f"#{eid} [{item.status}]: {shown}{more}")
    return distinct, ("; ".join(recent) if recent else "none yet")


def _format_recent_promotions_clause(
    ctx: _SessionTelemetryContext, frontier: _FrontierSummary
) -> str:
    """Format the 5 latest `mature` candidate promotions against each node's strongest parent."""
    entries: list[str] = []
    for it in ctx.mature_candidates[-5:]:
        ieid, ad = it.exploration_id or "?", set(it.adopted_conditions)
        if not ad:
            entries.append(f"#{ieid} stepping-stone")
            continue
        prim = next(
            (
                m
                for m in it.measurements
                if m.condition in ad and m.status == "valid" and m.value is not None
            ),
            None,
        )
        if prim is None or prim.value is None:
            entries.append(f"#{ieid} (unmeasured)")
            continue
        usuf = f" {prim.unit}" if prim.unit else ""
        p_sum = mc.resolve_parent_metric_anchors(
            it, mc.comparison_key(prim), ctx.items_by_id, same_run_controls=prim.parents
        )
        if (sp := p_sum.strongest_parent) is not None:
            rval = sp.value
            if len(p_sum.anchors) > 1:
                r_lbl = f"strongest parent #{sp.resolved_id}"
            elif sp.is_ancestor_fallback:
                r_lbl = f"ancestor #{sp.resolved_id}"
            else:
                r_lbl = f"#{sp.resolved_id}"
        elif (fb := frontier.baselines_by_key.get(mc.comparison_key(prim))) is not None:
            rval, r_lbl = fb.value, f"#{fb.source.exploration_id}"
        else:
            rval, r_lbl = None, f"#{BASELINE_ID}"
        v_txt = f"{mc.format_landmark_number(prim.value)}{usuf}"
        if rval is None:
            entries.append(f"#{ieid} {v_txt}")
        else:
            pct = mc.relative_improvement_percent(prim, rval)
            p_txt = f" / {mc.format_improvement_percent(pct)}" if pct is not None else ""
            entries.append(
                f"#{ieid} {v_txt} ({mc.format_landmark_number(prim.value - rval, signed=True)}{usuf}{p_txt} vs {r_lbl})"
            )
    return ", ".join(entries) or "none yet"


def _format_live_pulse_line(
    ctx: _SessionTelemetryContext,
    p: MemberInFlightPulse,
    age_s: int | None,
    total_cached_entries: int,
) -> str:
    """Format one live worker pulse row including `0..N` slice/silent-step vitals and genuine-read proof."""
    deg = " (3+ context compactions)" if p.compaction_events >= 3 else ""
    its = ", ".join(f"`#{i}`" for i in p.item_ids) if p.item_ids else "none"
    p_spec, p_skills, p_kbs = _resolve_member_mounts(ctx, p.member, pulse=p)
    spec_txt = f"; specialty: {p_spec!r}" if p_spec else ""
    mount_txt = _format_member_mount_clause(
        ctx, p_skills, p_kbs, sep="; ", prefix_mounted=True, show_empty=True
    )
    tx = f"; live transcript (`session.jsonl`): `{p.transcript_path}`" if p.transcript_path else ""
    age_txt = f"{age_s}s in current turn, " if age_s is not None else ""
    slice_txt = (
        f" [{p.turn_file_slice_reads} slice(s), {p.turn_micro_slice_reads} <=120L]"
        if p.turn_file_slice_reads > 0
        else ""
    )
    tot_sl = (
        f" ({p.file_slice_reads} total slice reads, {p.micro_slice_reads} <=120L)"
        if p.file_slice_reads > 0
        else ""
    )
    silent_txt = (
        f", silent tool steps {p.silent_tool_steps} (current 0-prose streak {p.silent_tool_step_streak})"
        if p.silent_tool_step_streak >= 3 or p.silent_tool_steps >= 6
        else ""
    )
    gen_txt = _format_pulse_genuine_use_clause(
        ctx, p, mounted_skills=p_skills, total_cached_entries=total_cached_entries
    )
    lease_txt = ""
    if p.leased_units:
        run_n, idle_n = len(p.running_leased_units), len(p.idle_leased_units)
        idle_tag = (
            f", idle={', '.join(f'`{u}`' for u in p.idle_leased_units)}" if idle_n > 0 else ""
        )
        lease_txt = f", held hardware units={len(p.leased_units)} ({run_n} with running detached PID, {idle_n} idle{idle_tag})"
    return (
        f"- `{p.member}` is `{p.state}` on step `{p.step}` (items: {its}{spec_txt}{mount_txt}){deg}: "
        f"{age_txt}this turn {p.turn_tool_calls} tool call(s) "
        f"(reads={p.turn_read_calls}{slice_txt}, writes={p.turn_write_calls}, execs={p.turn_exec_calls}); "
        f"conversation total {p.tool_calls_total} tool call(s){tot_sl} / {p.call_count} LLM call(s){silent_txt}, "
        f"{format_token_count(p.active_tokens)} active tokens ({format_usd(p.active_cost_usd)}), "
        f"{p.compaction_events} compaction(s), {p.writes_since_last_exec} write(s) since last exec, "
        f"error streak {p.consecutive_tool_error_streak}{gen_txt}{lease_txt}, "
        f"workspace diff +{p.workspace_added_lines}/-{p.workspace_deleted_lines} across "
        f"{p.workspace_files_changed} file(s) (+{p.workspace_untracked_files} untracked){tx}."
    )


def _infer_queued_item_tier(item: ExplorationItem, mode: str) -> str:
    """Infer objective 4-tier queue priority label when reading legacy snapshots."""
    if item.exploration_id == BASELINE_ID:
        return "baseline"
    if mode == "screen":
        return "screen"
    has_screen = any(
        m.status in ("reference", "valid") and m.value is not None
        for st in item.prior_stage_evaluations
        for m in st.measurements
    ) or any(m.status == "reference" and m.value is not None for m in item.measurements)
    return "screen_verified_full" if has_screen else "unscreened_full"


def _summarize_evaluation_queue_backlog(
    ctx: _SessionTelemetryContext,
    *,
    now_epoch: float | None = None,
) -> tuple[dict[str, int], str]:
    """Compute evaluation-queue backlog, oldest wait age, idle-unit gap, and estimated drain time."""
    now = time.time() if now_epoch is None else now_epoch
    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    exploring_n = sum(1 for it in ctx.items if it.status == "exploring")
    standby_lease_ids = {
        str(row.get("item_id") or "").strip()
        for row in ctx.hardware_leases
        if bool(row.get("co_lease_standby")) and str(row.get("item_id") or "").strip()
    }
    experimenting_ids = [
        it.exploration_id
        for it in ctx.items
        if it.exploration_id
        and it.status == "experimenting"
        and it.exploration_id not in standby_lease_ids
    ]
    standby_wave_ids = [
        it.exploration_id
        for it in ctx.items
        if it.exploration_id
        and it.status == "experimenting"
        and it.exploration_id in standby_lease_ids
    ]
    queued_by_id = {
        it.exploration_id: it
        for it in ctx.items
        if it.exploration_id and it.status == "queued_for_experiment"
    }
    leased_units = {
        str(u).strip()
        for row in ctx.hardware_leases
        if isinstance(raw_u := row.get("units"), list)
        for u in raw_u
        if str(u).strip()
    }
    total_units = max(ctx.experiment_resource_units, len(leased_units))
    free_units = (
        min(total_units, ctx.free_experiment_units)
        if ctx.free_experiment_units is not None and total_units > 0
        else max(0, total_units - len(leased_units))
    )

    queue_rows: list[tuple[str, str, str, int, bool, int | None]] = []
    seen_q: set[str] = set()
    for row in ctx.ordered_queued_experiments:
        qid = str(row.get("item_id") or "").strip()
        if not qid or qid not in queued_by_id or qid in seen_q:
            continue
        seen_q.add(qid)
        q_it = queued_by_id[qid]
        mode = str(row.get("evaluation_mode") or "full").strip()
        tier = str(row.get("tier") or _infer_queued_item_tier(q_it, mode)).strip()
        req_u = max(1, _coerce_int(row.get("required_units")) or int(q_it.required_units))
        qat = row.get("queued_at_epoch")
        wait_s = (
            max(0, round(now - float(qat)))
            if isinstance(qat, int | float) and not isinstance(qat, bool) and float(qat) > 0.0
            else None
        )
        queue_rows.append((qid, tier, mode, req_u, bool(row.get("deferred")), wait_s))
    for qid, q_it in queued_by_id.items():
        if qid not in seen_q:
            wait_s = (
                max(0, round(cur_elapsed - float(q_it.started_at_seconds)))
                if q_it.started_at_seconds is not None
                and cur_elapsed >= float(q_it.started_at_seconds)
                else None
            )
            req_u = max(1, int(q_it.required_units))
            queue_rows.append(
                (qid, _infer_queued_item_tier(q_it, "full"), "full", req_u, False, wait_s)
            )

    non_def = [r for r in queue_rows if not r[4]]
    fit_non_def = [r for r in non_def if r[3] <= free_units] if free_units > 0 else []
    oldest_wait_s = max((r[5] for r in non_def if r[5] is not None), default=0)
    oldest_fit_s = max((r[5] for r in fit_non_def if r[5] is not None), default=0)

    idle_gap_s = 0
    if fit_non_def and free_units > 0 and not leased_units and not experimenting_ids:
        if ctx.last_hardware_busy_epoch is not None:
            idle_gap_s = max(0, round(now - ctx.last_hardware_busy_epoch))
            if oldest_fit_s > 0:
                idle_gap_s = min(idle_gap_s, oldest_fit_s)
        elif not any(it.measurements or it.prior_stage_evaluations for it in ctx.items):
            idle_gap_s = oldest_fit_s

    rec_secs = [
        int(it.experiment_duration_seconds)
        for it in ctx.items
        if it.reused_from is None
        and it.experiment_duration_seconds
        and it.experiment_duration_seconds > 0
    ][-6:]
    per_run_s = round(float(median(rec_secs))) if rec_secs else 180
    exp_seats = max(
        1,
        sum(
            1
            for e in ctx.agent_states.values()
            if e.get("role") == "Experimenter" and e.get("state") not in ("retired", "failed")
        ),
    )
    est_drain_s = round(len(non_def) * per_run_s / exp_seats) if non_def else 0
    stats = {
        "exploring_nodes": exploring_n,
        "queued_nodes": len(queue_rows),
        "non_deferred_queued_nodes": len(non_def),
        "tier1_queued_nodes": sum(1 for r in non_def if r[1] == "screen_verified_full"),
        "experimenting_nodes": len(experimenting_ids),
        "total_units": total_units,
        "free_units": free_units,
        "oldest_wait_seconds": oldest_wait_s,
        "idle_gap_seconds": idle_gap_s,
        "estimated_drain_seconds": est_drain_s,
    }
    det_sched = (
        ctx.checkpoint_data.get("deterministic_scheduler")
        if isinstance(ctx.checkpoint_data, Mapping)
        else None
    )
    det_fault_txt = (
        str(det_sched.get("fault_reason") or "").strip() if isinstance(det_sched, Mapping) else ""
    )
    has_det_contract = (
        isinstance(det_sched.get("contract"), Mapping) if isinstance(det_sched, Mapping) else False
    )
    has_det_telemetry = bool(det_fault_txt or has_det_contract)
    if (
        not queue_rows
        and not experimenting_ids
        and not standby_wave_ids
        and total_units <= 0
        and not has_det_telemetry
    ):
        return stats, ""

    superseded = pool_mod.map_superseded_parents(ctx.items) if queue_rows else {}
    tags = [
        f"`#{qid}` [{tier}, mode={mode}"
        f"{f', {req_u}u' if req_u > 1 else ''}"
        f"{f', waiting {w}s' if w is not None else ''}"
        f"{', deferred' if df else ''}"
        f"{f', {superseded[qid]}' if qid in superseded else ''}]"
        for qid, tier, mode, req_u, df, w in queue_rows[:8]
    ]
    if len(queue_rows) > 8:
        tags.append(f"+{len(queue_rows) - 8} more")
    q_txt = f"{len(queue_rows)} queued ({', '.join(tags)})" if queue_rows else "0 queued"
    run_txt = (
        f"{len(experimenting_ids)} running ({', '.join(f'`#{e}`' for e in experimenting_ids)})"
        if experimenting_ids
        else "0 running"
    )
    if standby_wave_ids:
        run_txt += (
            f", {len(standby_wave_ids)} co-leased in wave standby "
            f"({', '.join(f'`#{e}`' for e in standby_wave_ids)})"
        )
    unit_txt = (
        f"{free_units}/{total_units} hardware unit(s) free"
        if total_units > 0
        else "hardware units unconfigured"
    )
    extras: list[str] = []
    if det_fault_txt:
        extras.append(f"0-token deterministic evaluator escalated for repair ({det_fault_txt})")
    elif has_det_contract:
        extras.append("0-token deterministic affinity-wave contract active")
    if fit_non_def and free_units > 0:
        gap_lbl = f" for {idle_gap_s}s" if idle_gap_s > 0 else ""
        extras.append(
            f"IDLE HARDWARE WINDOW: {free_units} free unit(s) sitting unleased{gap_lbl} while {len(fit_non_def)} runnable candidate(s) wait in queue"
        )
    if oldest_wait_s > 0:
        extras.append(f"oldest queued wait {oldest_wait_s}s")
    if est_drain_s > 0:
        extras.append(f"estimated queue drain ~{est_drain_s}s (~{per_run_s}s/run)")
    tail = f"; {'; '.join(extras)}" if extras else ""
    return (
        stats,
        f"- Evaluation queue backlog and hardware pipeline saturation: {q_txt}; {run_txt}; {unit_txt}{tail}.",
    )


def _format_synthesis_policy_line(ctx: _SessionTelemetryContext, *, label: str) -> str:
    """Render active multi-parent synthesis, impasse-restudy, knowledge, and Watchdog reflection cadence."""
    pol = ctx.exploration_policy
    cadence_txt = pool_mod.format_synthesis_cadence_summary(
        ctx.items,
        max_inflight_merges=pol.max_inflight_syntheses,
        min_non_merge_spacing=pol.min_non_merge_nodes_between_syntheses,
    )
    ovr = " (runtime override active)" if pol.has_overrides else ""
    cur_txt = (
        f"every `{pol.knowledge_curation_interval}` settled node(s)"
        if pol.knowledge_curation_interval > 0
        else "`0` (disabled)"
    )
    refl_txt = (
        f"every `{pol.watchdog_reflection_interval}` check-in(s)"
        if pol.watchdog_reflection_interval > 0
        else "`0` (disabled)"
    )
    return (
        f"- {label}{ovr}: {cadence_txt}; impasse restudy streak `{pol.impasse_restudy_streak}`; "
        f"live knowledge curation interval {cur_txt}; Watchdog owner reflection {refl_txt}."
    )


def _build_eval_pipeline_lines(
    ctx: _SessionTelemetryContext, *, frontier: _FrontierSummary
) -> list[str]:
    """Assemble shared evaluation queue backlog, turnaround economics, node velocity/ROI, expected ambition, longitudinal accuracy, and unabsorbed node lines."""
    q_stats, q_line = _summarize_evaluation_queue_backlog(ctx)
    turnaround = summarize_evaluation_turnaround_telemetry(
        ctx.items, oldest_queued_wait_seconds=int(q_stats.get("oldest_wait_seconds") or 0)
    )
    cur_elapsed = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    longitudinal = mc.summarize_longitudinal_expectation_calibration(
        ctx.items,
        ctx.items_by_id,
        frontier.baselines_by_key,
        hardware_leases=ctx.hardware_leases,
        now_epoch=time.time(),
        active_elapsed_seconds=cur_elapsed if cur_elapsed > 0.0 else None,
    )
    candidates = (
        q_line,
        f"- Evaluation turnaround economics: {turnaround}." if turnaround else "",
        _build_node_velocity_and_token_roi_line(ctx, frontier=frontier),
        _build_inflight_expected_ambition_line(ctx, frontier=frontier),
        (
            f"- Longitudinal expectation vs actual trajectory ({longitudinal})."
            if longitudinal
            else ""
        ),
        _build_unabsorbed_adoptable_nodes_line(ctx),
    )
    return [ln for ln in candidates if ln]


def _format_brief_node_seconds(seconds: float) -> str:
    """Format node wall/active seconds compactly as `XhYm`, `Xm`, or `Xs`."""
    total_s = max(0, round(seconds))
    mins, secs = divmod(total_s, 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"{hrs}h{rem_m:02d}m" if rem_m else f"{hrs}h"
    return (
        f"{mins}m{secs:02d}s" if mins > 0 and secs > 0 else (f"{mins}m" if mins > 0 else f"{secs}s")
    )


def _best_node_net_gain_vs_strongest_parent(
    item: ExplorationItem,
    ctx: _SessionTelemetryContext,
    frontier: _FrontierSummary,
) -> tuple[float | None, str]:
    """Return `(best_relative_pct, parent_label)` across `item`'s valid (or reference) measurements."""
    valid_ms = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    pool_ms = valid_ms or [
        m for m in item.measurements if m.status == "reference" and m.value is not None
    ]
    best_pct: float | None = None
    best_lbl = ""
    adopted = set(item.adopted_conditions)
    ordered_ms = sorted(pool_ms, key=lambda m: 0 if m.condition in adopted else 1)
    for m in ordered_ms:
        if m.value is None:
            continue
        ckey = mc.comparison_key(m)
        p_sum = mc.resolve_parent_metric_anchors(
            item, ckey, ctx.items_by_id, same_run_controls=m.parents
        )
        if (sp := p_sum.strongest_parent) is not None:
            rval, rlbl = sp.value, f"#{sp.resolved_id}"
        elif (fb := frontier.baselines_by_key.get(ckey)) is not None:
            rval, rlbl = fb.value, f"#{fb.source.exploration_id}"
        else:
            continue
        pct = mc.relative_improvement_percent(m, rval)
        if pct is not None and (best_pct is None or pct > best_pct):
            best_pct = pct
            best_lbl = f"{rlbl}{' (screen)' if m.status == 'reference' else ''}"
    return best_pct, best_lbl


def _build_node_velocity_and_token_roi_line(
    ctx: _SessionTelemetryContext, *, frontier: _FrontierSummary
) -> str:
    """Summarize wave-over-wave node turnaround acceleration, per-node net breakthrough, and token/USD ROI."""
    ordered_items = [
        it
        for _, it in sorted(
            enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1])
        )
        if it.exploration_id not in (None, BASELINE_ID) and it.reused_from is None
    ]
    settled_emp = [
        it
        for it in ordered_items
        if it.status in ("mature", "retired") and not pool_mod.is_zero_hardware_local_retirement(it)
    ]
    active_items = [
        it
        for it in ctx.items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.reused_from is None
        and it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES
    ]
    if not settled_emp and not active_items:
        return ""

    clauses: list[str] = []
    durs = [
        float(d)
        for _, it in sorted(
            enumerate(ctx.items),
            key=lambda e: (
                float(e[1].started_at_seconds)
                if e[1].started_at_seconds is not None
                else float("inf"),
                e[0],
            ),
        )
        if it.exploration_id not in (None, BASELINE_ID)
        and it.reused_from is None
        and it.status in ("mature", "retired")
        and not pool_mod.is_zero_hardware_local_retirement(it)
        and (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None
        and d > 0
    ]
    settled_p50 = float(median(durs)) if durs else 0.0
    if len(durs) >= 4:
        mid = len(durs) // 2
        early_p50 = float(median(durs[:mid]))
        recent_p50 = float(median(durs[mid:]))
        if early_p50 > 0 and recent_p50 > 0:
            if recent_p50 <= early_p50 * 0.9:
                trend_tag = f"{early_p50 / recent_p50:.1f}x faster"
            elif recent_p50 >= early_p50 * 1.1:
                trend_tag = f"{recent_p50 / early_p50:.1f}x slower"
            else:
                trend_tag = "steady pace"
            clauses.append(
                f"turnaround trend: early wave p50 `{_format_brief_node_seconds(early_p50)}` -> "
                f"recent wave p50 `{_format_brief_node_seconds(recent_p50)}` ({trend_tag})"
            )
    elif durs:
        clauses.append(
            f"settled node turnaround p50 `{_format_brief_node_seconds(settled_p50)}` across {len(durs)} node(s)"
        )

    recent_entries: list[str] = []
    for it in settled_emp[-4:]:
        eid = it.exploration_id or "?"
        nu = ctx.usage.by_node.get(eid)
        dur_val = it.node_duration_seconds(ctx.usage.active_seconds) or 0.0
        pct, plbl = _best_node_net_gain_vs_strongest_parent(it, ctx, frontier)
        if pct is not None:
            gain_tag = f"{mc.format_improvement_percent(pct)} vs {plbl}"
        elif it.status == "mature" and not it.adopted_conditions:
            gain_tag = "stepping-stone `adopted_conditions=[]`"
        else:
            gain_tag = "no valid gain"
        cost_tag = (
            f"{format_usd(nu.cost_usd)} / {format_token_count(nu.total_tokens)} tok"
            if nu is not None and (nu.cost_usd > 0 or nu.total_tokens > 0)
            else "0 tok"
        )
        recent_entries.append(
            f"`#{eid}` (`{it.status}`, {_format_brief_node_seconds(dur_val)}, {cost_tag} -> {gain_tag})"
        )
    if recent_entries:
        clauses.append(f"recent node breakthrough & spend ROI: {', '.join(recent_entries)}")

    zero_win_nodes: list[tuple[str, float, int]] = []
    for it in ordered_items:
        if it.status not in ("mature", "retired"):
            continue
        eid = it.exploration_id or ""
        nu = ctx.usage.by_node.get(eid)
        if nu is None or (nu.cost_usd <= 0.0 and nu.total_tokens <= 0):
            continue
        pct, _ = _best_node_net_gain_vs_strongest_parent(it, ctx, frontier)
        is_positive_or_stone = it.status == "mature" and (
            not it.adopted_conditions or (pct is not None and pct > 0.0)
        )
        if not is_positive_or_stone:
            zero_win_nodes.append((eid, nu.cost_usd, nu.total_tokens))
    if zero_win_nodes:
        zw_usd = sum(r[1] for r in zero_win_nodes)
        zw_tok = sum(r[2] for r in zero_win_nodes)
        top_zw = sorted(zero_win_nodes, key=lambda r: (-r[1], -r[2]))[:2]
        top_txt = ", ".join(
            f"`#{eid}` {format_usd(c)}/{format_token_count(t)} tok" for eid, c, t in top_zw
        )
        clauses.append(
            f"non-advancing settled burn: {format_usd(zw_usd)} ({format_token_count(zw_tok)} tok) "
            f"across {len(zero_win_nodes)} node(s) (heaviest: {top_txt})"
        )

    drag_floor_s = max(settled_p50 * 1.25, 900.0) if settled_p50 > 0 else 1800.0
    inflight_drags: list[str] = []
    for it in active_items:
        eid = it.exploration_id or "?"
        dur_val = float(it.node_duration_seconds(ctx.usage.active_seconds) or 0.0)
        nu = ctx.usage.by_node.get(eid)
        tok = nu.total_tokens if nu is not None else 0
        usd = nu.cost_usd if nu is not None else 0.0
        has_eval = bool(it.measurements or it.prior_stage_evaluations)
        if (
            it.status == "exploring"
            and not has_eval
            and (dur_val >= drag_floor_s or tok >= 250_000)
        ):
            inflight_drags.append(
                f"`#{eid}` (`exploring` {_format_brief_node_seconds(dur_val)}, "
                f"{format_usd(usd)}/{format_token_count(tok)} tok, 0 shared evals yet)"
            )
    if inflight_drags:
        clauses.append(f"in-flight high-burn unqueued watch: {', '.join(inflight_drags[:3])}")

    return (
        f"- Node breakthrough velocity and token/USD ROI: {'; '.join(clauses)}." if clauses else ""
    )


def _resolve_inflight_item_eval_mode(ctx: _SessionTelemetryContext, eid: str) -> str:
    """Resolve requested evaluation mode (`'screen'` or `'full'`) for a queued or leased node."""
    for rows in (ctx.hardware_leases, ctx.ordered_queued_experiments):
        for row in rows:
            if str(row.get("item_id") or row.get("exploration_id") or "").strip() == eid and (
                mode := str(row.get("evaluation_mode") or "").strip()
            ) in ("screen", "full"):
                return mode
    return ""


def _build_inflight_expected_ambition_line(
    ctx: _SessionTelemetryContext, *, frontier: _FrontierSummary
) -> str:
    """Summarize declared `expected_value` net delta and `%` over own strongest parent for active candidates."""
    active = [
        it
        for it in ctx.items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.status in ("exploring", "queued_for_experiment", "experimenting")
    ]
    if not active:
        return ""
    entries: list[str] = []
    for it in active[:8]:
        eid = it.exploration_id or "?"
        mode = _resolve_inflight_item_eval_mode(ctx, eid)
        parents_tag = "+".join(f"#{p}" for p in it.parent_exploration_ids) or "#0"
        summary = mc.format_declared_expected_vs_parents(
            it,
            ctx.items_by_id,
            frontier.baselines_by_key,
            evaluation_mode=mode,
            include_role_tag=True,
        )
        entries.append(
            f"`#{eid}` [{it.status}{f', mode={mode}' if mode else ''}, parents={parents_tag}: {summary}]"
        )
    if len(active) > 8:
        entries.append(f"+{len(active) - 8} more")
    return f"- In-flight candidate expected-gain ambition (relative to each node's own strongest parent): {'; '.join(entries)}."


def _build_unabsorbed_adoptable_nodes_line(ctx: _SessionTelemetryContext) -> str:
    """Surface unabsorbed `mature` stepping stones, orthogonal `mature` branches, and reusable `retired` nodes."""
    unabsorbed = pool_mod.find_unabsorbed_adoptable_nodes(ctx.items)
    if not unabsorbed.has_any:
        return ""
    parts: list[str] = []
    if unabsorbed.stepping_stones:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.stepping_stones[:5]
        )
        parts.append(f"mature stepping stone(s) `adopted_conditions=[]`: {tags}")
    if unabsorbed.orthogonal_mature:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.orthogonal_mature[:5]
        )
        parts.append(f"orthogonal unmerged mature branch(es): {tags}")
    if unabsorbed.reusable_retired:
        tags = ", ".join(
            f"`#{it.exploration_id}` ({it.name}: {'; '.join(it.reusable_contributions[:2])})"
            for it in unabsorbed.reusable_retired[:5]
        )
        parts.append(f"reusable retired node(s): {tags}")
    return (
        f"- Unabsorbed adoptable nodes not yet in leading trunk `#{unabsorbed.primary_leader_id}` ancestry "
        f"(pass in `parent_exploration_ids` to absorb): {'; '.join(parts)}."
    )


def _resolve_member_mounts(
    ctx: _SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """Resolve `(specialty, mounted_skill_slugs, mounted_kb_slugs)` from `pulse` or `agent_states.json`."""
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next(
            (e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short), None
        )

    spec: str | None = None
    if pulse is not None and pulse.specialty:
        spec = pulse.specialty
    elif entry is not None and isinstance(raw_sp := entry.get("specialty"), str) and raw_sp.strip():
        spec = raw_sp.strip()
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )

    def resolve_mount(
        p_items: tuple[str, ...], key: str, defaults: tuple[str, ...]
    ) -> tuple[str, ...]:
        if p_items:
            return p_items
        if entry is not None and key in entry and isinstance(raw := entry.get(key), list):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return () if role_val == "Checker" else defaults

    return (
        spec,
        resolve_mount(pulse.mounted_skills if pulse else (), "skills", ctx.session_skill_slugs),
        resolve_mount(
            pulse.mounted_knowledge if pulse else (),
            "knowledge",
            ctx.session_knowledge_slugs,
        ),
    )


def _format_member_mount_clause(
    ctx: _SessionTelemetryContext,
    skills: Sequence[str],
    kbs: Sequence[str],
    *,
    sep: str = ", ",
    prefix_mounted: bool = False,
    show_empty: bool = False,
) -> str:
    """Format mounted `skills` and `knowledge` tags concisely."""
    prefix = "mounted " if prefix_mounted else ""
    clauses: list[str] = []
    for vals, defaults, noun in (
        (skills, ctx.session_skill_slugs, "skills"),
        (kbs, ctx.session_knowledge_slugs, "knowledge"),
    ):
        if vals:
            clauses.append(f"{prefix}{noun}: {', '.join(f'`{v}`' for v in vals)}")
        elif show_empty and defaults:
            clauses.append(f"{prefix}{noun}: none")
    return "".join(f"{sep}{c}" for c in clauses)


def _format_cache_recency_clause(ctx: _SessionTelemetryContext) -> str:
    """Summarize session-added primary `cache/` entries and newest entry age when non-empty."""
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    lit_entries, repo_entries = list_cached_corpus_entries(
        literature_dir=lit_dir,
        repos_dir=repos_dir,
    )
    mtimes: list[float] = []
    for entry in (*lit_entries, *repo_entries):
        with suppress(OSError):
            mtimes.append(entry.stat().st_mtime)
    if not mtimes:
        return ""
    now_ep = time.time()
    cur_el = float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    birth_ep = now_ep - max(cur_el, 0.0) - 60.0
    rev_file = ctx.session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
    if rev_file.is_file():
        with suppress(OSError):
            birth_ep = min(birth_ep, rev_file.stat().st_mtime - 5.0)
    added_n = sum(1 for mt in mtimes if mt >= birth_ep)
    return f" ({added_n} added/updated in this session, newest entry {max(0, round(now_ep - max(mtimes)))}s ago)"


def _inspect_member_read_cursor(
    ctx: _SessionTelemetryContext, member_key: str
) -> TranscriptIncrementalCursor | None:
    """Return the O(1)-cached `TranscriptIncrementalCursor` for `member_key` when available."""
    if not (clean_key := member_key.strip()):
        return None
    entry = ctx.agent_states.get(clean_key)
    tx_path = resolve_live_transcript_path(
        ctx.session_dir, clean_key, entry.get("transcript_path") if entry is not None else None
    )
    return _OWNER_READ_MONITOR.advance_transcript_cursor(tx_path) if tx_path is not None else None


def _format_pulse_genuine_use_clause(
    ctx: _SessionTelemetryContext,
    pulse: MemberInFlightPulse,
    *,
    mounted_skills: tuple[str, ...],
    total_cached_entries: int,
) -> str:
    """Render side-by-side local `knowledge/` card reads, live external `cache/` reads, `shared/`, and `SKILL.md` proof."""
    role_low = (pulse.role or "").strip().lower()
    if role_low in ("checker", "watchdog", "auditor", "coordinator"):
        return ""
    bits: list[str] = []
    if pulse.knowledge_articles_read:
        more_kb = (
            f" +{len(pulse.knowledge_articles_read) - 3}"
            if len(pulse.knowledge_articles_read) > 3
            else ""
        )
        bits.append(
            f"local knowledge cards opened: {', '.join(f'`{k}`' for k in pulse.knowledge_articles_read[:3])}{more_kb}"
        )
    elif (
        ctx.available_knowledge_articles_count > 0
        and role_low in ("explorer", "maintainer", "")
        and pulse.tool_calls_total >= 6
    ):
        bits.append(f"local knowledge cards opened: 0/{ctx.available_knowledge_articles_count}")
    if pulse.cache_sources_read:
        more = f" +{len(pulse.cache_sources_read) - 4}" if len(pulse.cache_sources_read) > 4 else ""
        bits.append(
            f"external cache opened: {', '.join(f'`{c}`' for c in pulse.cache_sources_read[:4])}{more}"
        )
    elif total_cached_entries > 0 and role_low in ("explorer", "") and pulse.tool_calls_total >= 6:
        bits.append(f"external cache opened: 0/{total_cached_entries}")
    if mounted_skills:
        read_sk = [s for s in mounted_skills if s in pulse.mounted_skills_read]
        if read_sk:
            unread = [s for s in mounted_skills if s not in pulse.mounted_skills_read]
            unr_txt = (
                f", unread: {', '.join(f'`{s}`' for s in unread[:3])}"
                if unread and pulse.tool_calls_total >= 4
                else ""
            )
            bits.append(
                f"SKILL.md opened {len(read_sk)}/{len(mounted_skills)} ({', '.join(f'`{s}`' for s in read_sk[:3])}{unr_txt})"
            )
        elif pulse.tool_calls_total >= 4:
            bits.append(f"SKILL.md opened 0/{len(mounted_skills)}")
    if pulse.shared_artifacts_read:
        bits.append(
            f"`shared/` read: {', '.join(f'`{s}`' for s in pulse.shared_artifacts_read[:4])}"
        )
    elif (
        ctx.custom_shared_artifacts
        and role_low in ("explorer", "maintainer", "")
        and pulse.tool_calls_total >= 6
    ):
        bits.append(f"custom `shared/` diagnostics read: 0/{len(ctx.custom_shared_artifacts)}")
    if pulse.diagnostic_commands_run:
        bits.append(
            f"diag/skill scripts run: {', '.join(f'`{c}`' for c in pulse.diagnostic_commands_run[:3])}"
        )
    return f", genuine-read/use [{'; '.join(bits)}]" if bits else ""


def _build_node_genuine_grounding_line(
    ctx: _SessionTelemetryContext,
    item: ExplorationItem,
    *,
    owner_member: str,
    bound_pulse: MemberInFlightPulse | None,
) -> str:
    """Cross-check `item.external_refs`, mounted skills, and `shared/` artifacts against owner reads."""
    src = bound_pulse if bound_pulse is not None else _inspect_member_read_cursor(ctx, owner_member)
    clauses: list[str] = []
    if item.external_refs:
        lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
        disk_names = [
            p.name.lower()
            for root in (lit_dir, repos_dir)
            if root.is_dir()
            for p in _safe_iterdir(root)
            if not p.name.startswith(".")
        ]
        cache_reads = src.cache_sources_read if src else ()
        read_set = {c.lower() for c in cache_reads} | {
            c.split("/", 1)[-1].lower() for c in cache_reads
        }
        fetch_set = {f.lower() for f in (src.fetched_external_tokens if src else ())}
        opened, cached_unopened, unverified = [], [], []
        for ref in item.external_refs[:6]:
            toks = [
                t
                for raw in mc.build_reference_match_tokens(ref)
                if (t := raw.strip().lower()) and t not in _GENERIC_REF_CONTAINER_TOKENS
            ]
            raw_low = ref.strip().lower()
            if toks and any(any(t == entry or t in entry for entry in read_set) for t in toks):
                opened.append(ref)
            elif toks and any(any(t == dn or t in dn for dn in disk_names) for t in toks):
                cached_unopened.append(ref)
            elif src is not None and not (
                (toks and any(any(t == ft or t in ft for ft in fetch_set) for t in toks))
                or (raw_low and any(raw_low in ft for ft in fetch_set))
            ):
                unverified.append(ref)
            else:
                opened.append(ref)
        ref_bits = [f"{len(item.external_refs)} declared"]
        if opened:
            ref_bits.append(
                "opened/fetched in owner transcript: " + ", ".join(f"`{r}`" for r in opened[:3])
            )
        if cached_unopened:
            ref_bits.append(
                "on disk in `cache/` without direct owner read (check if unread drop): "
                + ", ".join(f"`{r}`" for r in cached_unopened[:3])
            )
        if unverified:
            ref_bits.append(
                "not found in `cache/` or owner transcript fetches: "
                + ", ".join(f"`{r}`" for r in unverified[:3])
            )
        clauses.append(f"`external_refs` check ({'; '.join(ref_bits)})")

    if src is not None:
        if src.knowledge_articles_read:
            more_kb = (
                f" +{len(src.knowledge_articles_read) - 3}"
                if len(src.knowledge_articles_read) > 3
                else ""
            )
            clauses.append(
                "owner opened local `knowledge/` card(s): "
                + ", ".join(f"`{k}`" for k in src.knowledge_articles_read[:3])
                + more_kb
            )
        elif ctx.available_knowledge_articles_count > 0:
            clauses.append(
                f"owner opened 0/{ctx.available_knowledge_articles_count} available local `knowledge/` card(s)"
            )
        _, owner_skills, _ = _resolve_member_mounts(ctx, owner_member, pulse=bound_pulse)
        if owner_skills:
            used_sk = [s for s in owner_skills if s in src.mounted_skills_read]
            sk_tail = f" ({', '.join(f'`{s}`' for s in used_sk[:3])})" if used_sk else ""
            clauses.append(
                f"owner opened {len(used_sk)}/{len(owner_skills)} mounted `SKILL.md`{sk_tail}"
            )
        if ctx.custom_shared_artifacts:
            read_c = [a for a in ctx.custom_shared_artifacts if a in src.shared_artifacts_read]
            sh_tail = f" ({', '.join(f'`{a}`' for a in read_c[:3])})" if read_c else ""
            clauses.append(
                f"owner read {len(read_c)}/{len(ctx.custom_shared_artifacts)} custom `shared/` diagnostic file(s){sh_tail}"
            )
        if src.diagnostic_commands_run:
            clauses.append(
                "owner executed diagnostic/skill script(s): "
                + ", ".join(f"`{d}`" for d in src.diagnostic_commands_run[:3])
            )
    return f"  - grounding & genuine-use proof: {'; '.join(clauses)}" if clauses else ""


def _format_action_ownership_lines(
    ctx: _SessionTelemetryContext,
    live_auth: Sequence[str],
    live_qnotices: Sequence[Mapping[str, object]],
    stop: task_state.TaskStop | None,
) -> list[str]:
    """Render stop state, active model-quota failovers, and user-blocked action ownership lines."""
    out: list[str] = []
    blockers: list[str] = []
    if live_auth:
        blockers.append(
            f"external CLI re-authentication required on {', '.join(f'`{h}`' for h in live_auth)}"
        )
    if ctx.experiment_blocker:
        blockers.append(f"recorded environment/resource blocker: {ctx.experiment_blocker}")
    exh = [m for m, e in ctx.agent_states.items() if e.get("state") == "quota_exhausted"]
    q_blocked, q_failover = [], []
    for qn in live_qnotices:
        hk = str(qn.get("harness") or "").strip()
        raw_m, raw_fb = qn.get("models"), qn.get("active_fallbacks")
        ms = [str(m).strip() for m in raw_m if str(m).strip()] if isinstance(raw_m, list) else []
        fbs = [str(f).strip() for f in raw_fb if str(f).strip()] if isinstance(raw_fb, list) else []
        lbl = (
            f"`{hk}` ({', '.join(f'`{m}`' for m in ms)})"
            if hk and ms and not qn.get("whole_harness")
            else f"`{hk or 'provider'}`"
        )
        hint = f", resets in {rh}" if (rh := str(qn.get("reset_hint") or "").strip()) else ""
        if fbs and not exh:
            q_failover.append(
                f"{lbl} quota depleted{hint} (active fallback: {', '.join(f'`{f}`' for f in fbs)})"
            )
        else:
            q_blocked.append(f"{lbl} quota exhausted{hint}")
    if q_blocked or exh:
        seat_txt = f" on {', '.join(f'`{m}`' for m in exh[:4])}" if exh else ""
        q_txt = "; ".join(q_blocked) if q_blocked else "quota exhausted"
        blockers.append(f"provider/model {q_txt}{seat_txt}")
    if q_failover:
        out.append(f"- Model quota failover active: {'; '.join(q_failover)}.")
    if stop is not None:
        out.append(f"- Recorded stop state: `{stop.cause}` ({stop.reason}).")
        if stop.is_budget_limit:
            blockers.append(f"run stopped on `{stop.cause}` limit ({stop.reason})")
    if blockers:
        out.append(
            f"- Action ownership (blocked on user decision or external action): {'; '.join(blockers)}."
        )
    return out


def _safe_iterdir(directory: Path) -> list[Path]:
    """Return directory entries without raising on transient OS errors."""
    with suppress(OSError):
        return list(directory.iterdir())
    return []


def _build_skills_and_diagnostic_artifacts_line(ctx: _SessionTelemetryContext) -> str:
    """Reconcile per-role mounted skills and knowledge bases against on-disk `shared/` diagnostic artifacts."""
    shared_dir, now_ep = ctx.session_dir / SHARED_DIR_NAME, time.time()
    artifacts: list[tuple[str, int, int]] = []
    for rel in ctx.custom_shared_artifacts:
        with suppress(OSError):
            st = (shared_dir / rel).stat()
            artifacts.append((rel, st.st_size, max(0, round(now_ep - st.st_mtime))))
    if not (ctx.session_skill_slugs or ctx.session_knowledge_slugs or artifacts):
        return ""

    role_sk: dict[str, set[str]] = {}
    role_all_sk: dict[str, bool] = {}
    role_kb: dict[str, set[str]] = {}
    seat_kb: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for m_key, m_entry in sorted(ctx.agent_states.items()):
        r_name = str(m_entry.get("role") or "").strip()
        if m_entry.get("state") == "retired" or not r_name or r_name in ("Coordinator", "Checker"):
            continue
        _, m_sk, m_kb = _resolve_member_mounts(ctx, m_key)
        role_sk.setdefault(r_name, set()).update(m_sk)
        if m_sk and set(m_sk) == set(ctx.session_skill_slugs):
            role_all_sk[r_name] = True
        if ctx.session_knowledge_slugs:
            role_kb.setdefault(r_name, set()).update(m_kb)
            seat_kb.setdefault(r_name, []).append((m_key.rsplit("/", 1)[-1], m_kb))

    need_sk = not role_sk and bool(ctx.session_skill_slugs)
    need_kb = not role_kb and bool(ctx.session_knowledge_slugs)
    team = (
        ctx.task_submission.get("agent_team") if isinstance(ctx.task_submission, Mapping) else None
    )
    roles = team.get("roles") if (need_sk or need_kb) and isinstance(team, Mapping) else None
    if isinstance(roles, Mapping):
        for r_raw, allocs in roles.items():
            if r_raw in ("Coordinator", "Checker") or not isinstance(allocs, list):
                continue
            for alloc in (a for a in allocs if isinstance(a, Mapping) and a.get("quota") != 0):
                for need, key, defaults, dest, mark_all in (
                    (need_sk, "skills", ctx.session_skill_slugs, role_sk, True),
                    (need_kb, "knowledge", ctx.session_knowledge_slugs, role_kb, False),
                ):
                    if not need:
                        continue
                    raw = alloc.get(key)
                    vals = (
                        [str(x).strip() for x in raw if str(x).strip()]
                        if isinstance(raw, list) and raw
                        else list(defaults)
                    )
                    dest.setdefault(str(r_raw), set()).update(vals)
                    if mark_all and not (isinstance(raw, list) and raw):
                        role_all_sk[str(r_raw)] = True

    clauses: list[str] = []
    if role_sk:
        sk_parts = [
            f"{r}: none"
            if not (ms := sorted(role_sk[r]))
            else (
                f"{r}: all {len(ms)} ({', '.join(f'`{s}`' for s in ms[:3])}, ...)"
                if role_all_sk.get(r) and len(ms) > 4
                else f"{r}: {', '.join(f'`{s}`' for s in ms[:5])}{f' (+{len(ms) - 5} more)' if len(ms) > 5 else ''}"
            )
            for r in sorted(role_sk)
        ]
        clauses.append("role skill mounts: " + "; ".join(sk_parts))
    elif ctx.session_skill_slugs:
        clauses.append(f"{len(ctx.session_skill_slugs)} session skill(s) snapshotted")

    if ctx.session_knowledge_slugs:
        if role_kb:
            all_kbs = set(ctx.session_knowledge_slugs)
            kb_parts: list[str] = []
            for r in sorted(role_kb):
                seats = seat_kb.get(r, [])
                if len(seats) > 1 and len({frozenset(kbs) for _, kbs in seats}) > 1:
                    bits = [
                        f"`{sn}`=all {len(sk)}"
                        if all_kbs and set(sk) == all_kbs and len(sk) > 2
                        else (
                            f"`{sn}`=[{', '.join(f'`{k}`' for k in sk)}]" if sk else f"`{sn}`=none"
                        )
                        for sn, sk in seats[:6]
                    ]
                    if len(seats) > 6:
                        bits.append(f"+{len(seats) - 6} more")
                    kb_parts.append(f"{r} (sharded: {', '.join(bits)})")
                else:
                    kb_parts.append(
                        f"{r}: {', '.join(f'`{k}`' for k in sorted(role_kb[r])) or 'none'}"
                    )
            clauses.append("role knowledge mounts: " + "; ".join(kb_parts))
        else:
            clauses.append(
                "snapshotted knowledge: " + ", ".join(f"`{k}`" for k in ctx.session_knowledge_slugs)
            )

    if artifacts:
        art_txt = ", ".join(
            f"`shared/{r}` ({sz / 1024.0:.1f} KB, updated {ag}s ago)" for r, sz, ag in artifacts[:6]
        )
        more = f", +{len(artifacts) - 6} more in `shared/`" if len(artifacts) > 6 else ""
        clauses.append(f"on-disk `shared/` diagnostic/harness artifacts: {art_txt}{more}")
    elif ctx.session_skill_slugs:
        clauses.append("on-disk `shared/` diagnostic/harness artifacts: none produced yet")
    return f"- Skill mounts and diagnostic artifacts on disk: {' | '.join(clauses)}."


def _format_budget_and_spend_summary(ctx: _SessionTelemetryContext, *, own_first: bool) -> str:
    """Format elapsed runtime, merged token & USD spend, worker/oversight split, and node spend leaders."""
    eb, usage, split = ctx.eff_budget, ctx.usage, ctx.spend_split
    b, cu = eb.budgets, eb.combined_usage.total
    split_txt = spend_mod.format_oversight_split_clause(split)
    spent_nodes = sorted(
        ((nid, u.cost_usd) for nid, u in usage.by_node.items() if u.cost_usd > 0),
        key=lambda r: -r[1],
    )
    if spent_nodes:
        leaders = ", ".join(
            f"`#{nid}` {format_usd(cost)} (`{it.status if (it := ctx.items_by_id.get(nid)) else 'unregistered'}`)"
            for nid, cost in spent_nodes[:3]
        )
        ranked = [
            it
            for _, it in sorted(
                enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1])
            )
        ]
        cut = max(
            (
                i
                for i, it in enumerate(ranked)
                if it.status == "mature" and it.exploration_id != BASELINE_ID
            ),
            default=-1,
        )
        sunk_ids = {
            it.exploration_id
            for i, it in enumerate(ranked)
            if it.exploration_id not in (None, BASELINE_ID)
            and it.reused_from is None
            and it.status != "mature"
            and (i > cut or it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES)
        }
        sunk_usd = sum(cost for nid, cost in spent_nodes if nid in sunk_ids)
        anchor = (
            f"since the latest `mature` promotion `#{ranked[cut].exploration_id}`"
            if cut >= 0
            else "with no `mature` promotion yet"
        )
        split_txt += f". Node spend leaders: {leaders}; {format_usd(sunk_usd)} on {len(sunk_ids)} node(s) retired or still in flight {anchor}"

    if own_first:
        note = ""
        if eb.is_coupled:
            cap = (
                f" / {format_usd(b.cost_budget)} shared outer budget"
                if b.cost_budget is not None
                else ""
            )
            note = f", merged outer+inner ledger: {format_token_count(cu.total_tokens)} tokens / {format_usd(cu.cost_usd)}{cap}"
        elif b.cost_budget is not None:
            note = f" / {format_usd(b.cost_budget)} budget"
        elif split.companion_session_name and split.companion_layer_label:
            ctok = usage.total.total_tokens + split.companion_total_usage.total_tokens
            cusd = usage.total.cost_usd + split.companion_total_usage.cost_usd
            note = (
                f", plus {split.companion_layer_label} session `{split.companion_session_name}` "
                f"at {format_usd(split.companion_total_usage.cost_usd)} for {format_token_count(ctok)} tokens / {format_usd(cusd)} combined"
            )
        return f"{int(usage.active_seconds or 0)}s active elapsed, {format_token_count(usage.total.total_tokens)} tokens ({format_usd(usage.total.cost_usd)}{note}). {split_txt}"

    t_cap = f" / {b.time_budget:.0f}s budget" if b.time_budget else ""
    tok_cap = f" / {format_token_count(b.token_budget)}" if b.token_budget else ""
    c_cap = f" / {format_usd(b.cost_budget)}" if b.cost_budget else ""
    lbl = "combined spent" if eb.is_coupled else "spent"
    return f"{eb.effective_elapsed_seconds:.0f}s elapsed{t_cap}, {format_token_count(cu.total_tokens)} tokens{tok_cap}, {format_usd(cu.cost_usd)} {lbl}{c_cap}. {split_txt}"


# ------------------------------------------------------------------
# Multi-anchor frontier and per-node evaluation ledgers
# ------------------------------------------------------------------


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    session_directory: Path | None = None,
    latest_revision: Mapping[str, object] | None = None,
) -> _FrontierSummary:
    """Build `#0` vs best vs external floor/target rows, best gains, baselines, and unmet-milestone flag."""
    item_list = list(items)
    if not item_list:
        return _FrontierSummary(
            ["- No exploration nodes have been registered in the pool yet."], {}, False
        )

    baseline_index, raw_groups = mc.group_measurements(item_list, include_stage_history=False)
    groups = mc.comparable_groups(item_list, raw_groups)
    base_settled = any(
        it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in item_list
    )
    settled_nb = [
        it
        for it in item_list
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    n_set = len(settled_nb)
    rows, heads_up = [], []
    baselines: dict[ComparisonKey, MeasuredBaseline] = {}
    has_unmet = False

    for key, observations in groups.items():
        valid_only = [
            o
            for o in observations
            if o.measurement.status == "valid" and o.measurement.value is not None
        ]
        cand_obs = valid_only or [o for o in observations if o.measurement.value is not None]
        if not cand_obs:
            g0 = evaluate_landmark_gaps(key, None, landmarks)
            if g0.strongest_floor is not None or any(
                lm.kind == "leaderboard_target" for lm in g0.matched_landmarks
            ):
                has_unmet = True
            continue

        cond, metric, unit, direction = key
        if (base := mc.comparison_baseline(observations, baseline_index)) is not None:
            baselines[key] = base
        sign = 1.0 if direction == "higher" else -1.0
        best_obs = max(cand_obs, key=lambda o: sign * float(o.measurement.value or 0.0))
        best_val = float(best_obs.measurement.value or 0.0)
        usuf = f" {unit}" if unit else ""
        ref_tag = " (reference stage)" if best_obs.measurement.status == "reference" else ""
        gain_txt = ""
        base_txt = "not measured on #0" if base_settled else "pending #0"
        if base is not None:
            base_txt = (
                f"{mc.format_landmark_number(base.value)}{usuf} on #{base.source.exploration_id}"
            )
            if (
                best_obs.exploration_id != BASELINE_ID
                and (gain := mc.improvement_percent(best_obs.measurement, base)) is not None
            ):
                gain_txt = (
                    f" ({mc.format_improvement_percent(gain)} vs #{base.source.exploration_id})"
                )

        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        if any(
            d.is_behind
            and d.anchor.kind in ("oss_floor", "official_reference", "leaderboard_target")
            for d in gaps.all_deltas
        ):
            has_unmet = True
        clauses = [
            f"#0 baseline is {base_txt}",
            f"current best is {mc.format_landmark_number(best_val)}{usuf} on #{best_obs.exploration_id}{ref_tag}{gain_txt}",
            *(_format_anchor_delta(d, floor_source=True) for d in gaps.all_deltas),
        ]
        rows.append(f"- `{cond}` / `{metric}` ({direction} is better): {'; '.join(clauses)}.")

        if gaps.vs_floor is not None and gaps.vs_floor.is_behind:
            flm = gaps.vs_floor.anchor
            src_note = ""
            if flm.source_ref:
                cited = mc.count_nodes_referencing_token(settled_nb, flm.source_ref)
                src_note = (
                    f", `{flm.source_ref}` cited by {cited}/{n_set} settled nodes without parity or Checker disproof; stall protection active"
                    if cited > 0
                    else f", and `{flm.source_ref}` cited by 0/{n_set} settled nodes"
                )
            heads_up.append(
                f"  - Heads-up (untested_stronger_floor on `{cond} / {metric}`): external floor `{flm.label}` "
                f"({mc.format_landmark_number(flm.value)}{usuf}) leads best node #{best_obs.exploration_id} "
                f"({gaps.vs_floor.format_delta_only()}; 0/{n_set} settled nodes reached parity{src_note})."
            )
        elif unmet_t := [
            d for d in gaps.all_deltas if d.anchor.kind == "leaderboard_target" and d.is_behind
        ]:
            t_txt = ", ".join(
                d.format_clause(include_label=True, include_source=False, is_zh=False)
                for d in unmet_t
            )
            heads_up.append(
                f"  - Heads-up (unmet_leaderboard_target on `{cond} / {metric}`): best node #{best_obs.exploration_id} "
                f"({mc.format_landmark_number(best_val)}{usuf}) trails {len(unmet_t)} leaderboard target(s): {t_txt}."
            )

    rows.extend(heads_up)
    if (
        session_directory is not None
        and (repos_dir := resolve_cache_subdirs(session_directory)[1]).is_dir()
    ):
        local_cache = repos_dir.resolve().is_relative_to(session_directory.resolve())
        c_parts = [lm.source_ref for lm in landmarks if lm.source_ref]
        if (p := session_directory / SHARED_DIR_NAME / "target_profile.md").is_file():
            with suppress(OSError, UnicodeError):
                c_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
        corpus_low = "\n".join(c_parts).lower()
        if local_cache or corpus_low.strip():
            rev = (
                latest_revision
                if latest_revision is not None
                else task_state.read_latest_task_revision(session_directory)
            )
            env_m = rev.get("environment_variables") if isinstance(rev, Mapping) else None
            ro_envs = {
                Path(v.strip()).name.lower()
                for v in (env_m.values() if isinstance(env_m, Mapping) else ())
                if isinstance(v, str) and v.strip()
            }
            settled_hw = [
                it
                for it in item_list
                if it.status in ("mature", "retired")
                and not pool_mod.is_zero_hardware_local_retirement(it)
            ]
            repos = [
                entry.name
                for entry in sorted(_safe_iterdir(repos_dir), key=lambda p: p.name)
                if entry.is_dir()
                and not (low := entry.name.lower()).startswith(".")
                and low not in ro_envs
                and not ("__" not in low and session_directory.name.lower().startswith(f"{low}-"))
                and (toks := mc.build_reference_match_tokens(entry.name))
                and (
                    local_cache
                    or f"cache/repos/{low}" in corpus_low
                    or ("__" in entry.name and any(t in corpus_low for t in toks))
                )
                and mc.count_nodes_referencing_token(settled_hw, entry.name) == 0
            ]
            if repos:
                rows.append(
                    f"- Heads-up (untested_stronger_floor in `cache/repos/`): cloned external repo(s) "
                    f"{', '.join(f'`{r}`' for r in repos[:6])} sit on disk with 0/{n_set} settled nodes testing them yet."
                )
    return _FrontierSummary(
        rows=rows or ["- No valid comparable measurements have been recorded yet."],
        baselines_by_key=baselines if rows else {},
        has_unmet_milestone=has_unmet,
    )


def _resolve_item_eval_report_metadata(
    pool: ExplorationPool, item: ExplorationItem
) -> tuple[int, str, float | None, float | None]:
    """Return `(cmd_count, execution_mode, startup_load_seconds, active_eval_seconds)` from `item` or `experiment_report.json`."""
    cmd_cnt = len(item.experiment_commands)
    exec_mode = str(item.execution_mode or "").strip()
    load_s = float(item.startup_load_seconds) if item.startup_load_seconds is not None else None
    act_s = float(item.active_eval_seconds) if item.active_eval_seconds is not None else None

    if item.exploration_id and (not cmd_cnt or not exec_mode or (load_s is None and act_s is None)):
        rep = pool.item_file(item.exploration_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
        if rep.is_file():
            with suppress(OSError, json.JSONDecodeError):
                if isinstance(obj := json.loads(rep.read_text(encoding="utf-8")), Mapping):
                    if not cmd_cnt and isinstance(cmds := obj.get("experiment_commands"), list):
                        cmd_cnt = len(cmds)
                    if not exec_mode and isinstance(rm := obj.get("execution_mode"), str):
                        exec_mode = rm.strip()
                    if (
                        load_s is None
                        and isinstance(rl := obj.get("startup_load_seconds"), int | float)
                        and not isinstance(rl, bool)
                    ):
                        load_s = float(rl)
                    if (
                        act_s is None
                        and isinstance(ra := obj.get("active_eval_seconds"), int | float)
                        and not isinstance(ra, bool)
                    ):
                        act_s = float(ra)
    if not exec_mode and item.prior_stage_evaluations:
        last_st = item.prior_stage_evaluations[-1]
        exec_mode = str(last_st.execution_mode or "").strip()
        if load_s is None and last_st.startup_load_seconds is not None:
            load_s = float(last_st.startup_load_seconds)
        if act_s is None and last_st.active_eval_seconds is not None:
            act_s = float(last_st.active_eval_seconds)
    return cmd_cnt, exec_mode, load_s, act_s


def _build_inspected_nodes_lines(
    ctx: _SessionTelemetryContext,
    *,
    candidate_ids: Sequence[str],
    frontier: _FrontierSummary,
    show_eval_pool: bool,
    include_spend: bool,
    pulses: Sequence[MemberInFlightPulse] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
) -> list[str]:
    """Render per-node spend (when included), multi-anchor measurements, parent diffs, and `#0` cumulative diffs."""
    if ctx.pool is None:
        return []
    targets = {str(cid).strip() for cid in candidate_ids if str(cid).strip()}
    tail_ids, active_st = {id(it) for it in ctx.items[-4:]}, pool_mod.ACTIVE_EXPLORATION_STATUSES
    inspected = (
        [it for it in ctx.items if it.exploration_id in targets]
        if targets
        else [it for it in ctx.items if it.status in active_st or id(it) in tail_ids]
    )
    if not inspected:
        return []

    pulse_by_item = {iid: p for p in pulses for iid in p.item_ids}
    state_member_by_item: dict[str, str] = {}
    for m_key, m_entry in ctx.agent_states.items():
        if m_entry.get("role") != "Checker" and isinstance(
            raw_ids := m_entry.get("item_ids"), list
        ):
            for raw_id in raw_ids:
                if cid := str(raw_id).strip():
                    state_member_by_item.setdefault(cid, m_key)

    facets: list[str] = []
    if include_spend:
        facets.append("spend")
    if show_eval_pool:
        facets.append("measurements")
    facets.append("raw file changes")
    out = [
        f"\n{'Nodes' if show_eval_pool else 'Candidates'} to inspect directly on disk ({format_human_list(facets)}):"
    ]
    root_base = ctx.items_by_id.get(BASELINE_ID)

    for item in inspected:
        eid = item.exploration_id or "?"
        ws_ovr = (verification_workspaces or {}).get(eid)
        nu = ctx.usage.by_node.get(eid)
        spend_txt = (
            f", {format_token_count(nu.total_tokens) if nu else '0'} tokens, {format_usd(nu.cost_usd if nu else 0.0)}"
            if include_spend
            else ""
        )
        dur_s = item.node_duration_seconds(ctx.usage.active_seconds)
        parents_txt = ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids) or "none"
        bp = pulse_by_item.get(eid)
        if bp is not None:
            owner = bp.member
        elif eid in state_member_by_item:
            owner = state_member_by_item[eid]
        elif item.workgroup_name and item.explorer_name:
            owner = f"{item.workgroup_name}/{item.explorer_name}"
        else:
            owner = item.explorer_name or ""

        node_sk_txt = ""
        if include_spend and (owner or ctx.session_skill_slugs or ctx.session_knowledge_slugs):
            n_spec, n_sk, n_kb = _resolve_member_mounts(ctx, owner, pulse=bp)
            owner_tag = f", owner `{owner}`" if owner else ""
            spec_tag = f" ({n_spec})" if n_spec else ""
            node_sk_txt = f"{owner_tag}{spec_tag}{_format_member_mount_clause(ctx, n_sk, n_kb, prefix_mounted=True)}"
        adopted_txt = ""
        if show_eval_pool or item.adopted_conditions:
            ac = (
                ", ".join(f"`{c}`" for c in item.adopted_conditions)
                if item.adopted_conditions
                else "none (stepping-stone / unpromoted)"
            )
            adopted_txt = f", adopted conditions: {ac}"
        out.append(
            f"- Node `#{eid}` ({item.name}, status `{item.status}`, parents: {parents_txt}{node_sk_txt}{adopted_txt}): "
            f"{f'{dur_s:.1f}s' if dur_s is not None else '0.0s'} active work{spend_txt}."
        )
        if eid != BASELINE_ID and (
            g_line := _build_node_genuine_grounding_line(
                ctx, item, owner_member=owner, bound_pulse=bp
            )
        ):
            out.append(g_line)

        if show_eval_pool or item.measurements or item.prior_stage_evaluations:
            if not item.exploration_id:
                out.append("  - evaluation log: missing exploration_id")
            else:
                cmd_cnt, exec_mode, load_s, act_s = _resolve_item_eval_report_metadata(
                    ctx.pool, item
                )
                eff_parts: list[str] = []
                if exec_mode:
                    eff_parts.append(f"execution_mode=`{exec_mode}`")
                if load_s is not None or act_s is not None:
                    eff_parts.append(
                        f"load {round(float(load_s or 0.0), 1):g}s / eval {round(float(act_s or 0.0), 1):g}s"
                    )
                if (tot_exp := item.total_experiment_seconds()) > 0:
                    eff_parts.append(f"wall {tot_exp}s")
                eff_hdr = f"; {', '.join(eff_parts)}" if eff_parts else ""
                warm_note = (
                    " (first-class warm/hot formal run: check compatibility pre-check, unwrapped diagnostic counters, & cross-regime/cross-candidate state/cache flush evidence in harness/`artifacts/`; no `cold_start` re-run needed)"
                    if (not include_spend and exec_mode in ("warm_reuse", "hot_reload"))
                    else ""
                )
                if not item.measurements and not item.prior_stage_evaluations:
                    exp_c = mc.format_declared_expected_vs_parents(
                        item,
                        ctx.items_by_id,
                        frontier.baselines_by_key,
                        evaluation_mode=_resolve_inflight_item_eval_mode(ctx, eid),
                        include_role_tag=True,
                    )
                    exp_tail = f"; declared expected: {exp_c}" if exp_c else ""
                    out.append(
                        f"  - evaluation log: no measurements recorded yet ({cmd_cnt} command(s) logged{eff_hdr}{exp_tail})"
                    )
                else:
                    out.append(
                        f"  - evaluation log ({cmd_cnt} command(s) logged{eff_hdr}){warm_note}:"
                    )
                    for st in item.prior_stage_evaluations:
                        s_parts = [
                            f"`{sm.condition} / {sm.metric}`={mc.format_landmark_number(sm.value)}{f' {sm.unit}' if sm.unit else ''} ({sm.status})"
                            for sm in st.measurements[:4]
                            if sm.value is not None
                        ]
                        if s_parts:
                            at_txt = (
                                f", measured_at={st.measured_at_seconds:.0f}s"
                                if st.measured_at_seconds is not None
                                else ""
                            )
                            st_m: list[str] = []
                            if st.execution_mode:
                                st_m.append(f"execution_mode=`{st.execution_mode}`")
                            if (
                                st.startup_load_seconds is not None
                                or st.active_eval_seconds is not None
                            ):
                                st_m.append(
                                    f"load {float(st.startup_load_seconds or 0.0):g}s / eval {float(st.active_eval_seconds or 0.0):g}s"
                                )
                            st_eff = f", {', '.join(st_m)}" if st_m else ""
                            out.append(
                                f"    * prior stage {st.stage} ({st.duration_seconds}s{at_txt}{st_eff}): {', '.join(s_parts)}"
                            )
                    if eid != BASELINE_ID:
                        reconcile_rows = mc.format_node_expectation_reconciliation(
                            item,
                            ctx.items_by_id,
                            frontier.baselines_by_key,
                            exec_mode_override=exec_mode or None,
                            load_seconds_override=load_s,
                            active_eval_seconds_override=act_s,
                        )
                        if reconcile_rows:
                            out.append(
                                "  - pre-run expectation vs actual reconciliation: "
                                + " | ".join(reconcile_rows)
                            )
                    m_rows, align_notes = mc.format_recorded_measurement_comparisons(
                        item,
                        ctx.items_by_id,
                        frontier.baselines_by_key,
                        ctx.landmarks,
                        limit=6,
                        include_evidence=True,
                    )
                    out.extend(f"    * {row}" for row in (*m_rows, *align_notes))

        eff_ws = ws_ovr or (Path(item.code_workspace_path) if item.code_workspace_path else None)
        has_patch = bool(
            ctx.pool
            and item.exploration_id
            and ctx.pool.item_file(
                item.exploration_id, ledger_mod.WORKSPACE_PATCH_FILENAME, name=item.name
            ).is_file()
        )
        if eff_ws is None and not has_patch:
            continue

        out.extend(
            "  " + ln
            for ln in ledger_mod.collect_item_numstat_lines(
                ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
            )
        )
        if eid == BASELINE_ID:
            continue

        if not include_spend:
            basis_lbl, cum_deltas = ledger_mod.resolve_cumulative_baseline_deltas(
                ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
            )
            c_add = sum(a for _, a, _ in cum_deltas)
            c_rem = sum(r for _, _, r in cum_deltas)
            shown = (
                ", ".join(f"`{rel}` (+{a}/-{r})" for rel, a, r in cum_deltas[:12])
                if cum_deltas
                else "0 workspace files modified vs `#0`"
            )
            more = f", +{len(cum_deltas) - 12} more" if len(cum_deltas) > 12 else ""
            out.append(
                f"  - cumulative `#0 -> #{eid}` workspace manifest ({basis_lbl}, {len(cum_deltas)} file(s), +{c_add}/-{c_rem} lines): {shown}{more}"
            )
        elif (
            root_base is not None
            and not (
                (p_item := ledger_mod.resolve_parent_exploration_item(item, ctx.items_by_id))
                and p_item.exploration_id == BASELINE_ID
            )
            and eff_ws is not None
            and eff_ws.is_dir()
            and (
                (root_base.code_workspace_path and Path(root_base.code_workspace_path).is_dir())
                or root_base.verified_workspace_fingerprint
                or root_base.submitted_workspace_fingerprint
            )
        ):
            out.extend(
                "  " + ln
                for ln in ledger_mod.collect_item_numstat_lines(
                    ctx.pool,
                    ctx.items_by_id,
                    item,
                    parent=root_base,
                    baseline_label="baseline #0 (cumulative)",
                    use_patch=False,
                    workspace_override=ws_ovr,
                )
            )
    return out


def _format_anchor_delta(delta: AnchorDelta, *, floor_source: bool = False) -> str:
    """Format an external floor, theoretical bound, or leaderboard target comparison clause."""
    is_tb, is_fl = delta.anchor.kind == "theoretical_bound", delta.role == "floor"
    prefix = (
        "vs external floor "
        if is_fl
        else ("vs theoretical bound " if is_tb else "vs leaderboard target ")
    )
    return prefix + delta.format_clause(
        include_label=True, include_source=floor_source and is_fl, is_zh=False
    )


def _format_shared_doc(file_path: Path, display_label: str, missing_note: str = "missing") -> str:
    """Format exact line count and KB size for a shared reference document on disk."""
    if not file_path.is_file():
        return f"`{display_label}` {missing_note}"
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_n = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    return f"`{display_label}` ({line_n} lines, {len(raw_bytes) / 1024.0:.1f} KB on disk)"


def _coerce_int(raw: object) -> int:
    """Convert numeric JSON values safely to integers."""
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0
