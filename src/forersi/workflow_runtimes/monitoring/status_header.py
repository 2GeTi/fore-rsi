# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-source Screen-1 status header, blind-Checker header, and Stigmergy overview builders.

Projects on-disk session stores into compact, non-overlapping factual briefings at zero LLM tokens:
  - `build_status_header(...)` / `build_checker_header(...)`
  - `build_session_overview(...)` / `build_screen1_hot_index(...)`
  - `collect_session_telemetry_metrics(...)` / `summarize_frontier_ledger(...)`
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

from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.summary import SessionUsageSummary, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.sessions.location import read_session_workflow_record
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.prompt_renderer import (
    format_human_list,
    format_human_wake_reasons,
    summarize_wake_reasons_compact,
)
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import (
    BASELINE_ID,
    AnchorDelta,
    ComparisonKey,
    MeasuredBaseline,
    evaluate_landmark_gaps,
)
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    summarize_evaluation_turnaround_telemetry,
    task_state,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    REFERENCE_LANDMARKS_FILENAME,
    ReferenceLandmark,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    read_kick_respawn_counts,
    read_planned_rotation_counts,
)
from forersi.workflow_runtimes.knowledge.resolver import (
    load_snapshotted_session_knowledge,
    session_knowledge_snapshots_root,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    NETWORK_REACHABILITY_ENV_VAR,
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
    extract_target_profile_top_bottleneck,
    list_cached_corpus_entries,
    list_cached_literature_stubs,
)
from forersi.workflow_runtimes.knowledge.skills import (
    load_snapshotted_session_skills,
    session_skills_root,
)
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
from forersi.workflow_runtimes.monitoring import budget_pacing as spend_mod
from forersi.workflow_runtimes.monitoring.activity_pulse import (
    InFlightPulseMonitor,
    MemberInFlightPulse,
    TranscriptIncrementalCursor,
    load_agent_states_payload,
    resolve_live_transcript_path,
)
from forersi.workflow_runtimes.monitoring.team_queueing import (
    TeamQueueingSnapshot,
    collect_team_queueing_snapshot,
    compute_team_queueing_snapshot,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime import loader
from forersi.workflow_runtimes.workspaces import change_summary as ledger_mod
from forersi.workflow_runtimes.workspaces.reclamation import inspect_workspace_disk_waterline

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

WORKFLOW_TELEMETRY_SUMMARY_FILENAME = "telemetry_summary.json"
_EXPERIMENTER_CACHE: dict[str, bool] = {}
_OWNER_READ_MONITOR = InFlightPulseMonitor()

__all__ = [
    "WORKFLOW_TELEMETRY_SUMMARY_FILENAME",
    "TeamQueueingSnapshot",
    "build_checker_header",
    "build_screen1_hot_index",
    "build_session_overview",
    "build_status_header",
    "collect_session_telemetry_metrics",
    "collect_team_queueing_snapshot",
    "extract_dead_end_triples",
    "resolve_cache_subdirs",
    "summarize_evaluation_turnaround_telemetry",
    "summarize_frontier_ledger",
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
_OVERSIGHT_ROLE_NAMES = frozenset(
    {"coordinator", "watchdog", "auditor", "checker", "verifier"}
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
    landmarks: tuple[ReferenceLandmark, ...] = ()
    checkpoint_data: Mapping[str, object] = field(default_factory=dict)
    latest_revision: Mapping[str, object] | None = None
    task_submission: Mapping[str, object] | None = None
    uses_experimenter: bool = True
    workflow_summary_lines: tuple[str, ...] = ()
    agent_states: dict[str, Mapping[str, object]] = field(default_factory=dict)
    hardware_leases: tuple[Mapping[str, object], ...] = ()
    ordered_queued_experiments: tuple[Mapping[str, object], ...] = ()
    experiment_resource_units: int = 0
    free_experiment_units: int | None = None
    last_hardware_busy_epoch: float | None = None
    last_hardware_busy_elapsed: float | None = None
    own_elapsed_seconds: float = 0.0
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
        return self.uses_experimenter or any(
            it.measurements or it.prior_stage_evaluations for it in self.items
        )


@dataclass(frozen=True, slots=True)
class _FrontierSummary:
    rows: list[str]
    baselines_by_key: dict[ComparisonKey, MeasuredBaseline]
    has_unmet_milestone: bool


def build_checker_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render the spend-free Screen-1 factual briefing for fresh-context blind `Checker` turns."""
    return build_status_header(
        session_directory,
        candidate_ids=candidate_ids,
        include_spend=False,
        verification_workspaces=verification_workspaces,
    )


def build_status_header(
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
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
    incremental_watchdog_turn: bool = False,
    include_spend: bool = True,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Render a single-source Screen-1 factual ledger free of duplicate legacy prose blocks."""
    ctx = _load_session_telemetry_context(
        session_directory, companion_session_directory=companion_session_directory
    )
    full_p50, _ = summarize_full_evaluation_durations(ctx.items, active_seconds=ctx.usage.active_seconds)
    metrics = collect_session_telemetry_metrics(
        ctx.session_dir,
        pulses=pulses,
        network_reachability=network_reachability,
        _ctx=ctx,
        _full_eval_p50=full_p50,
    )
    show_eval = ctx.uses_eval_pool
    if include_spend and not pulses:
        pulses = _OWNER_READ_MONITOR.sample_session(ctx.session_dir, items=ctx.items)
    frontier = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
            max_inline_series=(16 if include_spend else 24),
        )
        if show_eval
        else _FrontierSummary([], {}, False)
    )

    wake_txt = f" Wake trigger: {format_human_wake_reasons(wake_reasons)}." if wake_reasons else ""
    hint = "raw code and `artifacts/`" if show_eval else "candidate modules and verification logs"
    lines = [
        f"Here is the live on-disk picture for session `{ctx.session_dir.name}` (please open the {hint} directly before reading any author narrative).{wake_txt}"
    ]
    if include_spend:
        lines.append(_format_global_structural_io_ledger_line(ctx, metrics))
        if health_pulse := _build_runtime_health_pulse_line(ctx, pulses=pulses):
            lines.append(health_pulse)
    else:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items) if show_eval else None
        eff_tail = (
            f"; launch modes: {exec_eff.format_summary(is_zh=False)}"
            if exec_eff is not None and exec_eff.total_runs > 0
            else ""
        )
        lines.append(
            f"- Session state: {int(ctx.usage.active_seconds or 0)}s active elapsed, "
            f"{len(ctx.mature_candidates)}/{len(ctx.settled_candidates)} settled candidate(s) promoted{eff_tail}."
        )

    lines.extend(
        ledger_mod.build_screen1_footprint_lines(
            ctx.session_dir,
            ctx.pool,
            ctx.items,
            ctx.items_by_id,
            ctx.mature_candidates,
            candidate_ids=candidate_ids,
            pulses=pulses,
            review_tree_delta=review_tree_delta,
            incremental_watchdog_turn=incremental_watchdog_turn,
            verification_workspaces=verification_workspaces,
        )
    )
    if ctx.pool_read_error:
        lines.append(
            f"- Storage warning (`explorations/lineage.sqlite3`): read failed ({ctx.pool_read_error})."
        )
    if (disk_alert := _format_disk_waterline_warning(ctx.session_dir, metrics)) is not None:
        lines.append(disk_alert)
    if show_eval and include_spend:
        lines.extend(_build_eval_pipeline_lines(ctx, frontier=frontier, pulses=pulses))
    if ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    if prior_expectation:
        exp_txt = str(prior_expectation.get("expected_delta_evidence") or "").strip() or "none recorded"
        reason_txt = summarize_wake_reasons_compact(
            str(prior_expectation.get("prior_due_reason") or "").strip() or "initial"
        )
        pmap = prev if isinstance(prev := prior_expectation.get("last_checkin_metrics"), Mapping) else {}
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
            f"expected `{exp_txt}`; on-disk delta: {', '.join(d_parts)}."
        )

    lines.append(_format_research_and_anchors_line(ctx, metrics, include_spend=include_spend))
    if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
        lines.append(skill_diag)
    if include_spend and (show_eval or any(it.exploration_id != BASELINE_ID for it in ctx.items)):
        lines.append(_format_synthesis_policy_line(ctx))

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
            already_reviewed_settled_ids=already_reviewed_settled_ids,
            incremental_watchdog_turn=incremental_watchdog_turn,
            verification_workspaces=verification_workspaces,
        )
    )
    if shared_diffs := ledger_mod.collect_session_shared_diff_lines(ctx.session_dir):
        lines.extend(["\nShared directory changes since baseline:", *shared_diffs])

    if pulses:
        cur_elapsed = (
            ctx.own_elapsed_seconds
            if ctx.own_elapsed_seconds > 0.0
            else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
        )
        tot_cache = _coerce_int(metrics["cached_fulltext_papers"]) + _coerce_int(
            metrics["cached_external_repos"]
        )
        lines.append("\nLive in-flight worker activity:")
        for p in pulses:
            raw_started = (ctx.agent_states.get(p.member) or {}).get("turn_started_at_seconds")
            age_s = (
                max(0, int(cur_elapsed - float(raw_started)))
                if isinstance(raw_started, int | float) and not isinstance(raw_started, bool)
                else None
            )
            lines.append(_format_live_pulse_line(ctx, p, age_s, tot_cache))
    return "\n".join(lines)


def build_session_overview(
    workflow: TaskPoolWorkflow | Path,
    *,
    include_spend: bool = True,
) -> str:
    """Build a zero-LLM read-only live team and frontier status summary for `Coordinator` turns."""
    if isinstance(workflow, Path):
        sdir = workflow.expanduser().resolve()
        ctx = _load_session_telemetry_context(sdir)
        builtin_kb_roots: tuple[Path, ...] = ()
    else:
        sdir = workflow.session_directory
        has_db = (sdir / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file()
        items, progress = (
            workflow.exploration_pool.read_progress()
            if (not workflow.exploration_pool.read_only or has_db)
            else ([], pool_mod.SessionProgress())
        )
        ctx = _load_session_telemetry_context(
            sdir,
            items=items,
            progress=progress,
            usage=workflow.cached_usage_summary,
            active_seconds=workflow.task.elapsed_seconds,
        )
        builtin_kb_roots = tuple(workflow.effective_knowledge_roots() or workflow.knowledge_dirs)

    metrics = collect_session_telemetry_metrics(sdir, _ctx=ctx)
    counts: dict[str, int] = {}
    retired: list[str] = []
    for it in ctx.items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.status == "retired" and it.exploration_id != BASELINE_ID:
            reason = " ".join((it.branch_stop_reason or "falsified or retired").split())[:140]
            retired.append(f"- `#{it.exploration_id}` ({it.name}): {reason}")

    kb_n = len(KnowledgeStore(sdir, package_roots=builtin_kb_roots).list_session())
    pkg_txt = (
        f"; mounted knowledge: {', '.join(f'`{s}`' for s in ctx.session_knowledge_slugs)}"
        if ctx.session_knowledge_slugs
        else ""
    )
    counts_txt = ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no nodes registered yet"
    lines = [
        "Current session snapshot on disk:",
        _format_global_structural_io_ledger_line(ctx, metrics)
        if include_spend
        else f"- Runtime so far: {int(ctx.usage.active_seconds or 0)}s active elapsed.",
        f"- Exploration tree: {counts_txt}; {kb_n} session knowledge card(s){pkg_txt}; "
        f"{len(WatchdogReports(sdir).list())} Watchdog review(s) logged.",
    ]
    from forersi.agent_runtimes.account_profiles import (
        format_session_model_family_readiness_line,
    )

    default_harness_hint = (
        None
        if isinstance(workflow, Path)
        else (workflow.config.harness or workflow.default_agent_config.harness)
    )
    entry_model_hint = None if isinstance(workflow, Path) else workflow.config.entry_model
    if pool_health_line := format_session_model_family_readiness_line(
        sdir,
        default_harness=default_harness_hint,
        entry_model=entry_model_hint,
    ):
        lines.append(pool_health_line)

    show_eval_snap = ctx.uses_eval_pool
    snap_pulses = (
        _OWNER_READ_MONITOR.sample_session(sdir, items=ctx.items)
        if include_spend and show_eval_snap
        else ()
    )
    frontier_snap = (
        summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=sdir,
            latest_revision=ctx.latest_revision,
            max_inline_series=16,
        )
        if show_eval_snap
        else _FrontierSummary([], {}, False)
    )
    if show_eval_snap:
        lines.append(_format_synthesis_policy_line(ctx))
        lines.extend(_build_eval_pipeline_lines(ctx, frontier=frontier_snap, pulses=snap_pulses))
    if include_spend and (skill_diag := _build_skills_and_diagnostic_artifacts_line(ctx)):
        lines.append(skill_diag)
    if (disk_alert := _format_disk_waterline_warning(sdir, metrics)) is not None:
        lines.append(disk_alert)

    live_auth = tuple(
        sorted({*getattr(workflow, "auth_required_harnesses", ()), *ctx.auth_required_harnesses})
    )
    live_qnotices: Sequence[Mapping[str, object]] = (
        tuple(workflow.agent_scheduler.quota_notices_snapshot())
        if not isinstance(workflow, Path)
        else ()
    ) or ctx.quota_notices
    lines.extend(
        _format_action_ownership_lines(ctx, live_auth, live_qnotices, task_state.read_task_stop(sdir))
    )

    if show_eval_snap:
        hdr = (
            "\nCurrent scores against `#0` and external reference anchors:"
            if ctx.landmarks
            else "\nCurrent scores against `#0` baseline:"
        )
        lines.extend([hdr, *frontier_snap.rows])
    elif ctx.workflow_summary_lines:
        lines.extend(ctx.workflow_summary_lines)

    agent_lines = []
    for m, e in ctx.agent_states.items():
        if e.get("role") == "Coordinator" or e.get("state") == "retired":
            continue
        sp, m_sk, m_kb = _resolve_member_mounts(ctx, m)
        mount_tag = _format_member_mount_clause(ctx, m_sk, m_kb, show_empty=True)
        perm_tag = _format_member_permission_tag(str(e.get("role") or ""))
        raw_ids = e.get("item_ids")
        items_txt = (
            ", ".join(f"`#{i}`" for i in raw_ids)
            if isinstance(raw_ids, list) and raw_ids
            else "none"
        )
        agent_lines.append(
            f"- `{m}` ({e.get('role')}"
            + (f", {perm_tag}" if perm_tag else "")
            + (f", specialty {sp!r}" if sp else "")
            + f"): `{e.get('state')}` at step `{e.get('step') or 'idle'}` "
            + f"(items: {items_txt}{mount_tag})"
        )
    if agent_lines:
        lines.extend(["\nLive team seats:", *agent_lines])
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
            (item.branch_stop_reason or item.analysis_summary or item.experiment_summary or "retired").split()
        )
        premise = (raw_premise[:137].rstrip() + "...") if len(raw_premise) > 140 else raw_premise
        measured_bits: list[str] = []
        for m in item.measurements[:2]:
            if m.value is None:
                continue
            usuf = f" {m.unit}" if m.unit else ""
            p_sum = mc.resolve_parent_metric_anchors(
                item, mc.comparison_key(m), items_by_id, same_run_controls=m.parents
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
                "unprobed draft abandoned"
                if pool_mod.is_unprobed_draft_retirement(item)
                else (
                    "local `<15s` probe disproof"
                    if pool_mod.is_zero_hardware_local_retirement(item)
                    else "retired without valid gain"
                )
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
    """Build a `<= 3.4 KB` Screen-1 Hot Index sharing global frontier vision across non-blind seats."""
    ctx = _load_session_telemetry_context(session_directory)
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    lines: list[str] = []
    if include_spend:
        lines.append(
            _format_global_structural_io_ledger_line(
                ctx, collect_session_telemetry_metrics(ctx.session_dir, _ctx=ctx)
            )
        )

    if ctx.uses_eval_pool:
        frontier = summarize_frontier_ledger(
            ctx.items,
            landmarks=ctx.landmarks,
            session_directory=ctx.session_dir,
            latest_revision=ctx.latest_revision,
        )
        lines.extend(frow for frow in frontier.rows[:4] if not frow.startswith("  - "))
        if (promo := _format_recent_promotions_clause(ctx, frontier)) and promo != "none yet":
            lines.append(f"- Latest mature net gains vs own strongest parent: {promo}.")
        if unabs := _build_unabsorbed_adoptable_nodes_line(ctx):
            lines.append(unabs)

    top_sink = extract_target_profile_top_bottleneck(sh_root, max_chars=240)
    wf_name, _ = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir, checkpoint_data=ctx.checkpoint_data
    )
    stagnant_n = pool_mod.compute_settled_since_primary_advance(
        ctx.items, landmarks=ctx.landmarks, workflow_name=wf_name
    )
    if top_sink:
        stag = f" ({stagnant_n} settled node(s) since last primary advance)" if stagnant_n > 0 else ""
        lines.append(f"- Top unclosed bottleneck share (`target_profile.md`){stag}: {top_sink}")
    elif stagnant_n > 0:
        lines.append(f"- Frontier momentum: {stagnant_n} settled node(s) since last primary advance.")

    if triples := extract_dead_end_triples(ctx.items, ctx.items_by_id, limit=5):
        lines.append("- Verified falsified dead-end triples (mechanism | blocking premise | outcome):")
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
        f"`{full_p}` ({fmt.split('(', 1)[-1]}"
        for full_p, rel_lbl in pointer_specs
        if full_p.is_file() and "(" in (fmt := _format_shared_doc(full_p, rel_lbl))
    ]
    if disk_ptrs:
        lines.append("- Cold disk archives (open targeted sections on demand): " + ", ".join(disk_ptrs))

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
        else summarize_full_evaluation_durations(ctx.items, active_seconds=ctx.usage.active_seconds)[0]
    )
    elapsed = int(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0)
    t_budget = ctx.eff_budget.budgets.time_budget
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    papers_n, repos_n = count_cached_corpus_entries(literature_dir=lit_dir, repos_dir=repos_dir)
    stubs_n = len(list_cached_literature_stubs(lit_dir))
    durs = [
        d
        for it in ctx.settled_candidates
        if (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None and d >= 0
    ]
    eval_durs = [
        float(exp_s)
        for it in ctx.items
        if it.reused_from is None and (exp_s := it.total_experiment_seconds()) > 0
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
        ctx.session_dir, checkpoint_data=ctx.checkpoint_data
    )
    cand_total, ext_grounded, mech_fams, closed_streak = pool_mod.summarize_research_grounding(
        ctx.items,
        session_external_refs=session_ext_refs,
        no_external_benchmarks=task_state.read_no_external_benchmarks_confirmed(ctx.session_dir),
        workflow_name=wf_name,
    )
    q_stats, _ = _summarize_evaluation_queue_backlog(ctx)
    io_ledger = _compute_structural_io_ledger(
        ctx, q_stats=q_stats, pulses=pulses, cand_total=cand_total, ext_grounded=ext_grounded
    )
    queueing = compute_team_queueing_snapshot(
        session_dir=ctx.session_dir,
        items=ctx.items,
        usage=ctx.usage,
        agent_states=ctx.agent_states,
        task_submission=ctx.task_submission,
        checkpoint_data=ctx.checkpoint_data,
        hardware_leases=ctx.hardware_leases,
        q_stats=q_stats,
        elapsed_seconds=(
            ctx.own_elapsed_seconds
            if ctx.own_elapsed_seconds > 0.0
            else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
        ),
        uses_eval_pool=ctx.uses_eval_pool,
        cum_hw_util_pct=float(io_ledger.get("eval_hardware_busy_pct") or 0.0),
    )
    disk_status = inspect_workspace_disk_waterline(ctx.session_dir)
    return {
        "elapsed_seconds": elapsed,
        "own_elapsed_seconds": int(ctx.own_elapsed_seconds),
        "disk_free_gib": disk_status.free_gib if disk_status is not None else -1.0,
        "disk_waterline": disk_status.severity if disk_status is not None else "ok",
        "uses_eval_pool": 1 if ctx.uses_eval_pool else 0,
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
        "idle_hardware_empty_queue_seconds": q_stats["idle_empty_queue_seconds"],
        "estimated_queue_drain_seconds": q_stats["estimated_drain_seconds"],
        "settled_nodes": settled_n,
        "hardware_settled_nodes": sum(
            1
            for it in ctx.settled_candidates
            if not pool_mod.is_unprobed_draft_retirement(it)
            and not pool_mod.is_zero_hardware_local_retirement(it)
        ),
        "mature_non_baseline": len(ctx.mature_candidates),
        "settled_since_primary_advance": pool_mod.compute_settled_since_primary_advance(
            ctx.items, landmarks=ctx.landmarks, workflow_name=wf_name
        ),
        "local_self_retire_streak": pool_mod.count_trailing_local_self_retirements(ctx.items),
        "zero_hardware_retire_streak": pool_mod.count_trailing_zero_hardware_retirements(ctx.items),
        "closed_door_zero_ref_streak": closed_streak,
        "externally_grounded_nodes": ext_grounded,
        "non_baseline_candidates": cand_total,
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
        "cached_literature_stubs": stubs_n,
        "cached_external_repos": repos_n,
        "compactions": sum(p.compaction_events for p in pulses),
        "eval_duration_p50_sec": round(float(median(eval_durs)), 1) if eval_durs else 0.0,
        "node_duration_p50_sec": round(float(median(durs)), 1) if durs else 0.0,
        "full_eval_node_duration_p50_sec": full_p50 if full_p50 is not None else 0.0,
        "pace_settled_per_min": round(settled_n / max(elapsed / 60.0, 1.0), 3) if elapsed > 0 else 0.0,
        "total_tokens": ctx.usage.total.total_tokens,
        "total_cost_usd": round(ctx.usage.total.cost_usd, 4),
        "combined_tokens": ctx.eff_budget.combined_usage.total.total_tokens,
        "combined_cost_usd": round(ctx.eff_budget.combined_usage.total.cost_usd, 4),
        "time_budget_seconds": float(t_budget) if t_budget is not None else 0.0,
        "is_coupled_rsi": 1 if ctx.eff_budget.is_coupled else 0,
        "worker_tokens": sp.worker_usage.total_tokens,
        "worker_cost_usd": round(sp.worker_usage.cost_usd, 4),
        "worker_share_pct": round(sp.worker_share_pct, 2),
        "oversight_tokens": sp.oversight_usage.total_tokens,
        "oversight_cost_usd": round(sp.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(sp.oversight_share_pct, 2),
        "knowledge_tokens": sp.knowledge_usage.total_tokens,
        "knowledge_cost_usd": round(sp.knowledge_usage.cost_usd, 4),
        "knowledge_share_pct": round(sp.knowledge_share_pct, 2),
        "non_execution_share_pct": round(sp.non_execution_share_pct, 2),
        "explorer_quota": queueing.explorer_quota,
        "experimenter_quota": queueing.experimenter_quota,
        "checker_quota": queueing.checker_quota,
        "explorer_idle_wait_ratio": queueing.explorer_idle_wait_ratio,
        "experimenter_zero_turn_seats": queueing.experimenter_zero_turn_seats,
        "queued_to_free_units_ratio": queueing.queued_to_free_units_ratio,
        "queued_to_total_units_ratio": queueing.queued_to_total_units_ratio,
        "pending_check_count": queueing.pending_check_count,
        "checker_pressure": queueing.checker_pressure,
        "deterministic_contract_active": 1 if queueing.deterministic_contract_active else 0,
        "t_explore_seconds": round(queueing.t_explore_seconds, 1)
        if queueing.t_explore_seconds is not None
        else 0.0,
        "t_eval_seconds": round(queueing.t_eval_seconds, 1)
        if queueing.t_eval_seconds is not None
        else 0.0,
        "t_check_seconds": round(queueing.t_check_seconds, 1)
        if queueing.t_check_seconds is not None
        else 0.0,
        "explore_to_eval_ratio": queueing.explore_to_eval_ratio
        if queueing.explore_to_eval_ratio is not None
        else -1.0,
        "queue_admit_rate": queueing.queue_admit_rate
        if queueing.queue_admit_rate is not None
        else -1.0,
        "explorer_to_hardware_pressure": queueing.explorer_to_hardware_pressure
        if queueing.explorer_to_hardware_pressure is not None
        else -1.0,
        "physical_cycle_seconds": round(queueing.physical_cycle_seconds, 1),
        **io_ledger,
    }


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None = None,
    limit: int = 5,
) -> tuple[float | None, str]:
    """Return `(median_full_node_seconds, prose_summary)` for settled nodes with valid canonical runs."""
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
    roots = [session_dir, *( [session_dir.parent.parent] if session_dir.parent.name == "subworkflows" else [] )]
    for root_dir in roots:
        rec = read_json_object(
            root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        if rec is not None and isinstance(saved := rec.get("cache_dir"), str) and saved.strip():
            croot = Path(saved.strip()).expanduser().resolve()
            return croot / "literature", croot / "repos"
    sibling = session_dir.parent.parent / "cache"
    for cand in (sibling, session_dir.parent / "cache", session_dir / "cache"):
        if cand.is_dir():
            return cand / "literature", cand / "repos"
    return sibling / "literature", sibling / "repos"


# ------------------------------------------------------------------
# Structural IO ledger, context loader, and EvaluationLadder pipeline formatters
# ------------------------------------------------------------------


def _compute_structural_io_ledger(
    ctx: _SessionTelemetryContext,
    *,
    q_stats: Mapping[str, int],
    pulses: Sequence[MemberInFlightPulse],
    cand_total: int,
    ext_grounded: int,
) -> dict[str, int | float]:
    in_node_usd = sum(u.cost_usd for eid, u in ctx.usage.by_node.items() if eid)
    in_node_tok = sum(u.total_tokens for eid, u in ctx.usage.by_node.items() if eid)
    own_usd = max(0.0, float(ctx.usage.total.cost_usd))
    own_tok = max(0, int(ctx.usage.total.total_tokens))
    clamped_in_usd = min(own_usd, max(0.0, in_node_usd))
    off_node_usd = max(0.0, own_usd - clamped_in_usd)
    if own_usd > 0.0:
        in_share_pct = round(clamped_in_usd / own_usd * 100.0, 1)
        off_share_pct = round(100.0 - in_share_pct, 1)
    elif own_tok > 0:
        in_share_pct = round(min(own_tok, max(0, in_node_tok)) / own_tok * 100.0, 1)
        off_share_pct = round(100.0 - in_share_pct, 1)
    else:
        in_share_pct, off_share_pct = 0.0, 0.0

    zero_diff_retired_nodes = 0
    zero_diff_retired_usd = 0.0
    zero_diff_retired_tok = 0
    for it in ctx.items:
        eid = (it.exploration_id or "").strip()
        if not eid or eid == BASELINE_ID or it.status != "retired" or it.reused_from is not None:
            continue
        if ledger_mod.collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, it):
            continue
        zero_diff_retired_nodes += 1
        if (nu := ctx.usage.by_node.get(eid)) is not None:
            zero_diff_retired_usd += max(0.0, float(nu.cost_usd))
            zero_diff_retired_tok += max(0, int(nu.total_tokens))
    if own_usd > 0.0:
        zero_diff_retired_share_pct = round(min(own_usd, zero_diff_retired_usd) / own_usd * 100.0, 1)
    elif own_tok > 0:
        zero_diff_retired_share_pct = round(min(own_tok, zero_diff_retired_tok) / own_tok * 100.0, 1)
    else:
        zero_diff_retired_share_pct = 0.0

    formal_evals = sum(
        1
        for it in ctx.items
        if it.prior_stage_evaluations or any(m.value is not None for m in it.measurements)
    )
    total_units = max(0, int(q_stats.get("total_units") or 0))
    elapsed_f = max(0.0, float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0))
    now_ep = time.time()
    live_unit_secs = 0.0
    for lrow in ctx.hardware_leases:
        if bool(lrow.get("co_lease_standby")) or bool(lrow.get("interrupted")):
            continue
        u_cnt = len(raw_u) if isinstance(raw_u := lrow.get("units"), list) and raw_u else 1
        st_ep = lrow.get("started_at_epoch")
        if isinstance(st_ep, int | float) and not isinstance(st_ep, bool) and 0.0 < float(st_ep) < now_ep:
            live_unit_secs += (now_ep - float(st_ep)) * u_cnt
    total_unit_secs = float(ctx.usage.experiment_unit_seconds or 0) + live_unit_secs
    if total_units > 0 and elapsed_f >= 1.0:
        hw_busy_pct = min(100.0, round(total_unit_secs / (elapsed_f * total_units) * 100.0, 1))
        hw_idle_pct = round(max(0.0, 100.0 - hw_busy_pct), 1)
    else:
        hw_busy_pct, hw_idle_pct = 0.0, (100.0 if total_units > 0 else 0.0)

    worker_members: set[str] = set()
    ext_reading_seats: set[str] = set()
    for p in pulses:
        if (p.role or "").strip().lower() not in _OVERSIGHT_ROLE_NAMES:
            worker_members.add(p.member)
            if p.cache_sources_read or p.fetched_external_tokens:
                ext_reading_seats.add(p.member)
    for m_key, entry in ctx.agent_states.items():
        if str(entry.get("role") or "").strip().lower() in _OVERSIGHT_ROLE_NAMES:
            continue
        worker_members.add(m_key)
        if (
            m_key not in ext_reading_seats
            and (cur := _inspect_member_read_cursor(ctx, m_key)) is not None
            and (cur.cache_sources_read or cur.fetched_external_tokens)
        ):
            ext_reading_seats.add(m_key)
    ext_seat_pct = round(len(ext_reading_seats) / len(worker_members) * 100.0, 1) if worker_members else 0.0
    ext_grounding_pct = round(ext_grounded / cand_total * 100.0, 1) if cand_total > 0 else ext_seat_pct

    planned_rot = kick_rot = unexpected_rot = 0
    scan_roots: list[Path] = [ctx.session_dir]
    if (sub_root := ctx.session_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).is_dir():
        scan_roots.extend(sorted(p for p in _safe_iterdir(sub_root) if p.is_dir()))
    for rdir in scan_roots:
        wf_rt = rdir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        p_counts, k_counts = read_planned_rotation_counts(wf_rt), read_kick_respawn_counts(wf_rt)
        for wg_name, ag_name in discover_saved_members(rdir):
            if wg_name in ("checkers", "global"):
                continue
            resets = max(0, len(list_saved_member_transcript_files(rdir, wg_name, ag_name)) - 1)
            if resets <= 0:
                continue
            m_id = f"{wg_name}/{ag_name}"
            pl = min(resets, p_counts.get(m_id, 0))
            kr = min(max(0, resets - pl), k_counts.get(m_id, 0))
            planned_rot += pl
            kick_rot += kr
            unexpected_rot += max(0, resets - pl - kr)

    return {
        "formal_evaluations": formal_evals,
        "in_node_cost_usd": round(clamped_in_usd, 4),
        "off_node_cost_usd": round(off_node_usd, 4),
        "in_node_spend_share_pct": in_share_pct,
        "off_node_spend_share_pct": off_share_pct,
        "zero_diff_retired_nodes": zero_diff_retired_nodes,
        "zero_diff_retired_cost_usd": round(zero_diff_retired_usd, 4),
        "zero_diff_retired_tokens": zero_diff_retired_tok,
        "zero_diff_retired_spend_share_pct": zero_diff_retired_share_pct,
        "eval_hardware_busy_pct": hw_busy_pct,
        "eval_hardware_idle_pct": hw_idle_pct,
        "external_primary_read_seats": len(ext_reading_seats),
        "worker_seats_total": len(worker_members),
        "external_primary_grounding_pct": ext_grounding_pct,
        "planned_seat_rotations": planned_rot,
        "kick_respawn_rotations": kick_rot,
        "unexpected_seat_resets": unexpected_rot,
        "abnormal_seat_rotations": kick_rot + unexpected_rot,
    }


def _format_disk_waterline_warning(
    session_dir: Path,
    metrics: Mapping[str, int | float | str],
) -> str | None:
    """Return a concise Screen-1 disk warning line when host free space is below safe waterline."""
    severity = str(metrics.get("disk_waterline") or "ok").strip().lower()
    if severity not in ("low", "critical"):
        return None
    raw_free = metrics.get("disk_free_gib")
    free_gib = (
        float(raw_free)
        if isinstance(raw_free, int | float) and not isinstance(raw_free, bool)
        else -1.0
    )
    if free_gib < 0.0:
        return None
    return (
        f"- Disk space warning ({severity}): {free_gib:.2f} GiB free on `{session_dir}`; "
        "automatic low-waterline CoW workspace reclamation is active (always protecting `#0`, "
        "leading `mature` frontier nodes, active nodes, `workspace.patch`, and `record.md`)."
    )


def _format_global_structural_io_ledger_line(
    ctx: _SessionTelemetryContext,
    metrics: Mapping[str, int | float | str],
) -> str:
    b, cu = ctx.eff_budget.budgets, ctx.eff_budget.combined_usage.total
    elapsed = int(metrics.get("elapsed_seconds") or 0)
    t_cap = f"/{b.time_budget:.0f}s" if b.time_budget else ""
    c_cap = f"/{format_usd(b.cost_budget)}" if b.cost_budget is not None else ""
    top_spent = sorted(
        ((nid, u.cost_usd) for nid, u in ctx.usage.by_node.items() if u.cost_usd > 0),
        key=lambda r: -r[1],
    )[:3]
    leader_tail = (
        f", top nodes {', '.join(f'`#{nid}` {format_usd(c)}' for nid, c in top_spent)}"
        if top_spent
        else ""
    )
    kb_share = float(metrics.get("knowledge_share_pct") or 0.0)
    kb_tail = f", knowledge {kb_share:.0f}%" if kb_share > 0.0 else ""
    zd_n = int(metrics.get("zero_diff_retired_nodes") or 0)
    zd_usd = float(metrics.get("zero_diff_retired_cost_usd") or 0.0)
    zd_tok = int(metrics.get("zero_diff_retired_tokens") or 0)
    zd_pct = float(metrics.get("zero_diff_retired_spend_share_pct") or 0.0)
    zd_tail = (
        f", zero-diff retired {zd_n} node(s) {zd_pct:.0f}%/{format_usd(zd_usd)}"
        f" ({format_token_count(zd_tok)} tok)"
        if zd_n > 0 and (zd_usd > 0.0 or zd_tok > 0)
        else (f", zero-diff retired {zd_n} node(s)" if zd_n > 0 else "")
    )
    spend_clause = (
        f"{elapsed}s{t_cap}, {format_token_count(cu.total_tokens)} tok, "
        f"{format_usd(cu.cost_usd)}{c_cap} (in-node incl. `#0` {float(metrics.get('in_node_spend_share_pct') or 0.0):.0f}%/"
        f"{format_usd(float(metrics.get('in_node_cost_usd') or 0.0))} vs "
        f"off-node {float(metrics.get('off_node_spend_share_pct') or 0.0):.0f}%/"
        f"{format_usd(float(metrics.get('off_node_cost_usd') or 0.0))}, "
        f"oversight {float(metrics.get('oversight_share_pct') or 0.0):.0f}%{kb_tail}{zd_tail}{leader_tail})"
    )
    mature_n = int(metrics.get("mature_non_baseline") or 0)
    settled_n = int(metrics.get("settled_nodes") or 0)
    if ctx.uses_eval_pool:
        exec_eff = pool_mod.summarize_execution_efficiency(ctx.items)
        reuse_tail = f", {exec_eff.format_summary(is_zh=False)}" if exec_eff.total_runs > 0 else ""
        hw_clause = (
            f"eval hardware busy {float(metrics.get('eval_hardware_busy_pct') or 0.0):.0f}%/"
            f"idle {float(metrics.get('eval_hardware_idle_pct') or 0.0):.0f}% "
            f"({int(metrics.get('experimenting_nodes') or 0)} running, "
            f"{int(metrics.get('queued_for_experiment_nodes') or 0)} queued across "
            f"{int(metrics.get('experiment_resource_units') or 0)} unit(s), "
            f"{int(metrics.get('formal_evaluations') or 0)} formal eval(s), "
            f"{mature_n}/{settled_n} promoted{reuse_tail})"
        )
    else:
        hw_clause = f"candidates {mature_n}/{settled_n} promoted"

    ext_clause = (
        f"external primary share {float(metrics.get('external_primary_grounding_pct') or 0.0):.0f}% "
        f"({int(metrics.get('externally_grounded_nodes') or 0)}/{int(metrics.get('non_baseline_candidates') or 0)} candidates, "
        f"{int(metrics.get('external_primary_read_seats') or 0)}/{int(metrics.get('worker_seats_total') or 0)} worker seat(s) opened cache)"
    )
    rot_clause = (
        f"seat rotations planned={int(metrics.get('planned_seat_rotations') or 0)}, "
        f"abnormal={int(metrics.get('abnormal_seat_rotations') or 0)} "
        f"(kick={int(metrics.get('kick_respawn_rotations') or 0)}, "
        f"unexpected={int(metrics.get('unexpected_seat_resets') or 0)})"
    )
    return f"- Global input-output structural ledger: {spend_clause}; {hw_clause}; {ext_clause}; {rot_clause}."


def _build_runtime_health_pulse_line(
    ctx: _SessionTelemetryContext,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    """Render one compact runtime-health pulse covering cache cliffs, account-pool lag, and long Experimenter study."""
    clauses: list[str] = []

    # 1. KV-cache cliff / single-call large uncached cold read (active non-retired seats with >=2 calls).
    pulse_member_names = {p.member for p in pulses}
    retired_seats = {
        m
        for m, e in ctx.agent_states.items()
        if str(e.get("state") or "").strip().lower() in ("retired", "failed")
    }
    cliff_hits: list[tuple[int, str]] = []
    for member_usage in ctx.usage.members:
        trace = member_usage.active_prompt_trace
        if trace is None or trace.call_count < 2:
            continue
        seat = f"{member_usage.workgroup}/{member_usage.agent}"
        if seat in retired_seats:
            continue
        if (
            ctx.agent_states
            and seat not in ctx.agent_states
            and seat not in pulse_member_names
        ):
            continue
        latest_prompt = max(0, int(trace.latest_prompt_tokens))
        latest_ratio = trace.latest_cache_read_ratio
        samples = trace.cache_gap_samples
        uncached_now = (
            round(latest_prompt * (1.0 - latest_ratio))
            if latest_prompt > 0 and latest_ratio is not None
            else 0
        )
        steep_drop = (
            len(samples) >= 2
            and samples[-1].prompt_tokens >= 32_000
            and samples[-1].cache_read_ratio < 0.45
            and (samples[-2].cache_read_ratio - samples[-1].cache_read_ratio) >= 0.40
        )
        if (uncached_now >= 40_000 and latest_ratio is not None and latest_ratio < 0.45) or steep_drop:
            gap_clause = (
                f", gap {round(samples[-1].idle_gap_seconds)}s"
                if samples and samples[-1].idle_gap_seconds >= 1.0
                else ""
            )
            eff_uncached = (
                uncached_now
                if uncached_now > 0
                else round(samples[-1].prompt_tokens * (1.0 - samples[-1].cache_read_ratio))
            )
            eff_ratio = (
                latest_ratio if latest_ratio is not None else samples[-1].cache_read_ratio
            )
            cliff_hits.append(
                (
                    eff_uncached,
                    f"`{seat}` {format_token_count(eff_uncached)} uncached "
                    f"(hit {eff_ratio * 100.0:.0f}%{gap_clause})",
                )
            )
    hit_rate = ctx.usage.total.cache_hit_rate
    if cliff_hits:
        cliff_hits.sort(key=lambda row: -row[0])
        top_cliffs = ", ".join(desc for _, desc in cliff_hits[:3])
        more_c = f" +{len(cliff_hits) - 3}" if len(cliff_hits) > 3 else ""
        sess_hit = f"session {hit_rate * 100.0:.0f}%; " if hit_rate is not None else ""
        clauses.append(f"cache cliff ({sess_hit}{top_cliffs}{more_c})")
    elif hit_rate is not None and ctx.usage.total.total_input_tokens >= 20_000:
        clauses.append(f"cache hit {hit_rate * 100.0:.0f}%")

    # 2. Account-pool lag / quota pressure (scoped strictly to active session harnesses & models).
    pool_alerts: list[str] = []
    exh_seats = [
        m for m, e in ctx.agent_states.items() if str(e.get("state") or "") == "quota_exhausted"
    ]
    if exh_seats:
        pool_alerts.append(f"{len(exh_seats)} seat(s) quota-exhausted")
    if ctx.auth_required_harnesses:
        pool_alerts.append(
            "auth required on " + ", ".join(f"`{h}`" for h in ctx.auth_required_harnesses[:3])
        )
    if ctx.quota_notices:
        q_tags: list[str] = []
        for qn in ctx.quota_notices[:3]:
            hk = str(qn.get("harness") or "provider").strip()
            eta = str(qn.get("reset_hint") or "").strip()
            q_tags.append(f"`{hk}`" + (f" (resets {eta})" if eta else ""))
        pool_alerts.append("quota pressure " + ", ".join(q_tags))
    used_harnesses: set[str] = {
        str(e.get("harness") or "").strip().lower()
        for e in ctx.agent_states.values()
        if str(e.get("harness") or "").strip()
    } | {h.strip().lower() for h in ctx.usage.by_harness if h.strip()}
    for qn in ctx.quota_notices:
        if hk := str(qn.get("harness") or "").strip().lower():
            used_harnesses.add(hk)
    team_cfg = (
        ctx.task_submission.get("agent_team")
        if isinstance(ctx.task_submission, Mapping)
        else None
    )
    roles_cfg = team_cfg.get("roles") if isinstance(team_cfg, Mapping) else None
    if isinstance(roles_cfg, Mapping):
        for allocs in roles_cfg.values():
            if isinstance(allocs, list):
                for alloc in allocs:
                    if isinstance(alloc, Mapping) and (
                        ah := str(alloc.get("harness") or "").strip().lower()
                    ):
                        used_harnesses.add(ah)
    if used_harnesses:
        with suppress(Exception):
            from forersi.agent_runtimes.account_profiles import (
                summarize_session_oauth_pool_health,
            )

            live_member_rows = tuple(ctx.agent_states.values())
            degraded_fams: list[str] = []
            seen_harnesses: set[str] = set()
            for raw_h in sorted(used_harnesses):
                norm_h = "antigravity" if raw_h == "agy" else raw_h
                if norm_h in seen_harnesses:
                    continue
                seen_harnesses.add(norm_h)
                health = summarize_session_oauth_pool_health(
                    norm_h,
                    ctx.session_dir,
                    members=live_member_rows,
                )
                if health.enabled_count <= 0:
                    continue
                short_h = "agy" if health.harness == "antigravity" else health.harness
                if health.family_pools:
                    for fam in health.family_pools:
                        if fam.enabled_count > 0 and (
                            fam.healthy_count == 0 or fam.healthy_count * 2 <= fam.enabled_count
                        ):
                            eta_txt = (
                                f" (resets {fam.earliest_reset_eta})"
                                if fam.earliest_reset_eta
                                else ""
                            )
                            degraded_fams.append(
                                f"`{short_h}` {fam.family} {fam.healthy_count}/{fam.enabled_count}{eta_txt}"
                            )
                elif health.healthy_count == 0 or health.healthy_count * 2 <= health.enabled_count:
                    eta_txt = (
                        f" (resets {health.earliest_reset_eta})"
                        if health.earliest_reset_eta
                        else ""
                    )
                    degraded_fams.append(
                        f"`{short_h}` {health.healthy_count}/{health.enabled_count}{eta_txt}"
                    )
            if degraded_fams:
                pool_alerts.append("pool lag: " + ", ".join(degraded_fams[:3]))
    if pool_alerts:
        clauses.append("account pool: " + "; ".join(pool_alerts))

    # 3. Long-running Experimenter study / unleased profiling turns (strictly current-turn signals).
    cur_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    )
    pulse_by_member = {p.member: p for p in pulses}
    exp_study_alerts: list[str] = []
    seen_exp_members: set[str] = set()
    for p in pulses:
        if (p.role or "").strip() != "Experimenter" or p.state != "running":
            continue
        seen_exp_members.add(p.member)
        step_low = (p.step or "").strip().lower()
        raw_ts = (
            p.turn_started_at_seconds
            if p.turn_started_at_seconds is not None
            else (ctx.agent_states.get(p.member) or {}).get("turn_started_at_seconds")
        )
        age_s = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        is_study = "study" in step_low or "prepare" in step_low or "calibrate" in step_low
        if is_study and ((age_s is not None and age_s >= 180) or p.turn_tool_calls >= 15):
            age_part = f" {_format_brief_node_seconds(age_s)}" if age_s is not None else ""
            exp_study_alerts.append(
                f"`{p.member}` on `{p.step}`{age_part} ({p.turn_tool_calls} turn tools)"
            )
        elif (
            not p.leased_units
            and step_low not in ("await_queue", "await_experiment")
            and age_s is not None
            and age_s >= 300
        ):
            exp_study_alerts.append(
                f"`{p.member}` unleased on `{p.step}` {_format_brief_node_seconds(age_s)} "
                f"({p.turn_tool_calls} turn tools)"
            )
    for m_key, entry in ctx.agent_states.items():
        if (
            m_key in seen_exp_members
            or m_key in pulse_by_member
            or entry.get("role") != "Experimenter"
            or entry.get("state") != "running"
        ):
            continue
        step_name = str(entry.get("step") or "").strip()
        step_low = step_name.lower()
        raw_ts = entry.get("turn_started_at_seconds")
        age_s = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        if (
            ("study" in step_low or "prepare" in step_low or "calibrate" in step_low)
            and age_s is not None
            and age_s >= 180
        ):
            exp_study_alerts.append(
                f"`{m_key}` on `{step_name}` {_format_brief_node_seconds(age_s)}"
            )
    if exp_study_alerts:
        clauses.append("Experimenter setup/study: " + ", ".join(exp_study_alerts[:2]))

    if not clauses:
        return ""
    return f"- Runtime health pulse: {'; '.join(clauses)}."


def _format_research_and_anchors_line(
    ctx: _SessionTelemetryContext,
    metrics: Mapping[str, int | float | str],
    *,
    include_spend: bool,
) -> str:
    sh_root = ctx.session_dir / SHARED_DIR_NAME
    stub_n = _coerce_int(metrics.get("cached_literature_stubs"))
    stub_tail = (
        f" (plus {stub_n} abstract/landing HTML stub(s) excluded from full-text count)"
        if stub_n > 0
        else ""
    )
    cache_txt = (
        f"{metrics['cached_fulltext_papers']} unpacked full-text paper(s) in `cache/literature/`"
        f"{stub_tail}, "
        f"{metrics['cached_external_repos']} cloned external repo(s) in `cache/repos/`"
        f"{_format_cache_recency_clause(ctx)}"
    )
    extras = [_format_shared_doc(sh_root / "operator_intent.md", "shared/operator_intent.md")]
    if ctx.uses_eval_pool:
        extras.append(
            _format_shared_doc(sh_root / "target_profile.md", "shared/target_profile.md", "not written yet")
        )
        for doc_name in ("experiment_runbook.md", CODEBASE_HOTSPOTS_FILENAME):
            if (sh_root / doc_name).is_file():
                extras.append(_format_shared_doc(sh_root / doc_name, f"shared/{doc_name}"))
        if ctx.landmarks:
            src = (
                "task + `shared/reference_landmarks.json`"
                if (sh_root / REFERENCE_LANDMARKS_FILENAME).is_file()
                else "task requirements"
            )
            extras.append(f"{len(ctx.landmarks)} external anchor(s) ({src})")
    if include_spend:
        if ctx.session_skill_slugs:
            extras.append("skills: " + ", ".join(f"`{s}`" for s in ctx.session_skill_slugs))
        if ctx.session_knowledge_articles_count or ctx.available_knowledge_articles_count:
            extras.append(
                f"knowledge cards: {ctx.session_knowledge_articles_count} session / "
                f"{ctx.available_knowledge_articles_count} mounted"
            )
        if ctx.custom_shared_artifacts:
            shown = ", ".join(f"`shared/{r}`" for r in ctx.custom_shared_artifacts[:4])
            more = f" (+{len(ctx.custom_shared_artifacts) - 4})" if len(ctx.custom_shared_artifacts) > 4 else ""
            extras.append(f"diagnostics: {shown}{more}")
    return (
        f"- Primary research and shared anchors (network is `{metrics['network_reachability']}`): "
        f"{metrics['study_rounds']} study round(s) completed, {cache_txt}, {', '.join(extras)}."
    )


def _infer_uses_experimenter(
    resolved: Path,
    items: Sequence[ExplorationItem],
    explicit_flag: bool | None,
    sub_map: Mapping[str, object] | None,
    agent_states: Mapping[str, Mapping[str, object]],
) -> bool:
    if any(it.measurements or it.prior_stage_evaluations for it in items):
        return True
    if explicit_flag is not None:
        return explicit_flag
    rec = read_session_workflow_record(resolved)
    spec = (
        str(rec.get("workflow_spec") or rec.get("workflow_name") or "").strip()
        if isinstance(rec, Mapping)
        else ""
    ) or (resolved.name.removeprefix("check-").strip() if resolved.name.startswith("check-") else "")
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
    obs = {str(e.get("role") or "") for e in agent_states.values() if e.get("role") and e.get("role") != "Coordinator"}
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
    resolved = session_directory.expanduser().resolve()
    pool: ExplorationPool | None = None
    res_items: tuple[ExplorationItem, ...] = tuple(items) if items is not None else ()
    exp_blocker: str | None = (progress.experiment_blocker or "").strip() or None if progress is not None else None
    pool_read_error: str | None = None
    if (resolved / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file():
        try:
            pool = ExplorationPool(resolved, read_only=True)
            loaded_items, loaded_progress = pool.read_progress()
            if items is None:
                res_items = tuple(loaded_items)
            if progress is None:
                exp_blocker = (loaded_progress.experiment_blocker or "").strip() or None
        except (OSError, sqlite3.Error, ValueError) as error:
            pool_read_error = f"{type(error).__name__}: {' '.join(str(error).split())}"
            logger.warning("Could not read ExplorationPool at {}: {}", resolved, error)

    by_id = {it.exploration_id: it for it in res_items if it.exploration_id is not None}
    settled = tuple(
        it for it in res_items if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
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
    last_hw_busy_elapsed: float | None = None
    own_elapsed = (
        max(0.0, float(active_seconds))
        if active_seconds is not None
        else float(
            res_usage.active_seconds or spend_mod._read_persisted_elapsed_seconds(resolved) or 0.0
        )
    )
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
        if isinstance(raw_free := payload.get("free_experiment_units"), int) and not isinstance(raw_free, bool):
            free_exp_units = max(0, raw_free)
        if (
            isinstance(raw_lhb := payload.get("last_hardware_busy_epoch"), int | float)
            and not isinstance(raw_lhb, bool)
            and float(raw_lhb) > 0.0
        ):
            last_hw_busy = float(raw_lhb)
        if (
            isinstance(raw_lhbe := payload.get("last_hardware_busy_elapsed"), int | float)
            and not isinstance(raw_lhbe, bool)
            and float(raw_lhbe) >= 0.0
        ):
            last_hw_busy_elapsed = float(raw_lhbe)
        if isinstance(members := payload.get("members"), list):
            for e in members:
                if isinstance(e, Mapping):
                    if e.get("state") == "auth_required" and isinstance(eh := e.get("harness"), str) and eh.strip():
                        auth_slots.add(eh.strip())
                    if (wg := str(e.get("workgroup") or "").strip()) and (ag := str(e.get("agent") or "").strip()):
                        agent_states[f"{wg}/{ag}"] = e

    rev_num, latest_rev = task_state.read_latest_task_revision_with_number(resolved)
    raw_sub = latest_rev.get("task_submission", latest_rev) if isinstance(latest_rev, Mapping) else None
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
    sobj = read_json_object(sum_file)
    if sobj is not None:
        if isinstance(rl := sobj.get("lines"), list):
            wf_lines = tuple(ln.strip() for ln in rl if isinstance(ln, str) and ln.strip())
        if isinstance(ue := sobj.get("uses_experimenter"), bool):
            exp_flag = ue

    ckpt = spend_mod.read_checkpoint_json(resolved)
    snap_skills = load_snapshotted_session_skills(resolved)
    snap_kbs = load_snapshotted_session_knowledge(resolved)
    kb_store = KnowledgeStore(resolved, package_roots=tuple(k.directory for k in snap_kbs))
    custom_shared = tuple(
        rel
        for rel in sorted(ledger_mod.list_non_ephemeral_shared_files(resolved / SHARED_DIR_NAME))
        if rel not in _STANDARD_SHARED_DOC_NAMES and not rel.startswith("workgroups/")
    )
    return _SessionTelemetryContext(
        session_dir=resolved,
        pool=pool,
        items=res_items,
        items_by_id=by_id,
        settled_candidates=settled,
        mature_candidates=tuple(it for it in settled if it.status == "mature"),
        usage=res_usage,
        eff_budget=eff_budget,
        spend_split=res_split,
        landmarks=tuple(task_state.read_reference_landmarks(resolved)),
        checkpoint_data=ckpt,
        latest_revision=latest_rev,
        task_submission=sub_map,
        uses_experimenter=_infer_uses_experimenter(resolved, res_items, exp_flag, sub_map, agent_states),
        workflow_summary_lines=wf_lines,
        agent_states=agent_states,
        hardware_leases=tuple(hardware_leases),
        ordered_queued_experiments=tuple(ordered_queued),
        experiment_resource_units=exp_res_units,
        free_experiment_units=free_exp_units,
        last_hardware_busy_epoch=last_hw_busy,
        last_hardware_busy_elapsed=last_hw_busy_elapsed,
        own_elapsed_seconds=own_elapsed,
        session_skills_dir=(session_skills_root(resolved) / "skills").resolve() if snap_skills else None,
        session_skill_slugs=tuple(s.slug for s in snap_skills),
        session_knowledge_dir=session_knowledge_snapshots_root(resolved).resolve() if snap_kbs else None,
        session_knowledge_slugs=tuple(kb.slug for kb in snap_kbs),
        session_knowledge_articles_count=len(kb_store.list_session()),
        available_knowledge_articles_count=len(kb_store.list_all()),
        auth_required_harnesses=tuple(sorted(auth_slots)),
        custom_shared_artifacts=custom_shared,
        exploration_policy=task_state.resolve_exploration_cadence_policy(
            resolved, revision_payload=latest_rev, revision_number=rev_num, checkpoint_data=ckpt
        ),
        experiment_blocker=exp_blocker,
        quota_notices=tuple(quota_notices),
        pool_read_error=pool_read_error,
    )


def _format_recent_promotions_clause(
    ctx: _SessionTelemetryContext, frontier: _FrontierSummary
) -> str:
    entries: list[str] = []
    for it in ctx.mature_candidates[-5:]:
        ieid, ad = it.exploration_id or "?", set(it.adopted_conditions)
        if not ad:
            entries.append(f"#{ieid} stepping-stone")
            continue
        prim = next(
            (m for m in it.measurements if m.condition in ad and m.status == "valid" and m.value is not None),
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
            r_lbl = f"strongest parent #{sp.resolved_id}" if len(p_sum.anchors) > 1 else f"#{sp.resolved_id}"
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
    its = ", ".join(f"`#{i}`" for i in p.item_ids) if p.item_ids else "none"
    p_spec, p_skills, p_kbs = _resolve_member_mounts(ctx, p.member, pulse=p)
    spec_txt = f"; specialty {p_spec!r}" if p_spec else ""
    perm_tag = _format_member_permission_tag(p.role or "")
    perm_txt = f"; {perm_tag}" if perm_tag else ""
    mount_txt = _format_member_mount_clause(
        ctx, p_skills, p_kbs, sep="; ", prefix_mounted=True, show_empty=True
    )
    age_txt = f"{age_s}s in turn, " if age_s is not None else ""
    silent_txt = f", silent streak {p.silent_tool_step_streak}" if p.silent_tool_step_streak >= 3 else ""
    gen_txt = _format_pulse_genuine_use_clause(
        ctx,
        p,
        mounted_skills=p_skills,
        total_cached_entries=total_cached_entries,
    )
    lease_txt = (
        f", units={len(p.running_leased_units)} running/{len(p.idle_leased_units)} idle"
        if p.leased_units
        else ""
    )
    tx = f"; transcript=`{p.transcript_path}`" if p.transcript_path else ""
    return (
        f"- `{p.member}` `{p.state}` on `{p.step}` (items: {its}{perm_txt}{spec_txt}{mount_txt}): "
        f"{age_txt}turn tools={p.turn_tool_calls} (r={p.turn_read_calls}/w={p.turn_write_calls}/x={p.turn_exec_calls}), "
        f"total tools={p.tool_calls_total}/{p.call_count} calls{silent_txt}, "
        f"{format_token_count(p.active_tokens)} active tok ({format_usd(p.active_cost_usd)}), "
        f"{p.compaction_events} compaction(s), err_streak={p.consecutive_tool_error_streak}{gen_txt}{lease_txt}, "
        f"diff +{p.workspace_added_lines}/-{p.workspace_deleted_lines} ({p.workspace_files_changed} files){tx}."
    )


def _infer_queued_item_tier(item: ExplorationItem, mode: str) -> str:
    if item.exploration_id == BASELINE_ID:
        return "baseline"
    if (mode or "full").strip().lower() not in ("", "full", "canonical"):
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
    """Single-pass evaluation-queue backlog, oldest wait age, idle-unit gap, and drain estimate."""
    now = time.time() if now_epoch is None else now_epoch
    own_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.usage.active_seconds or 0.0)
    )
    standby_lease_ids = {
        iid
        for row in ctx.hardware_leases
        if bool(row.get("co_lease_standby")) and (iid := str(row.get("item_id") or "").strip())
    }
    exploring_n = 0
    experimenting_ids: list[str] = []
    standby_wave_ids: list[str] = []
    queued_by_id: dict[str, ExplorationItem] = {}
    rec_secs: list[int] = []
    any_measured = False
    for it in ctx.items:
        if it.measurements or it.prior_stage_evaluations:
            any_measured = True
        if it.reused_from is None and it.experiment_duration_seconds and it.experiment_duration_seconds > 0:
            rec_secs.append(int(it.experiment_duration_seconds))
        if it.status == "exploring":
            exploring_n += 1
        elif it.exploration_id and it.status == "experimenting":
            (standby_wave_ids if it.exploration_id in standby_lease_ids else experimenting_ids).append(
                it.exploration_id
            )
        elif it.exploration_id and it.status == "queued_for_experiment":
            queued_by_id[it.exploration_id] = it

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
        mode = str(row.get("evaluation_mode") or "full").strip() or "full"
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
                max(0, round(own_elapsed - float(q_it.started_at_seconds)))
                if q_it.started_at_seconds is not None and own_elapsed >= float(q_it.started_at_seconds)
                else None
            )
            queue_rows.append((qid, _infer_queued_item_tier(q_it, "full"), "full", max(1, int(q_it.required_units)), False, wait_s))

    non_def = [r for r in queue_rows if not r[4]]
    fit_non_def = [r for r in non_def if r[3] <= free_units] if free_units > 0 else []
    oldest_wait_s = max((r[5] for r in non_def if r[5] is not None), default=0)
    oldest_fit_s = max((r[5] for r in fit_non_def if r[5] is not None), default=0)

    idle_gap_s = 0
    idle_empty_q_s = 0
    if fit_non_def and free_units > 0 and not leased_units and not experimenting_ids:
        if ctx.last_hardware_busy_elapsed is not None:
            idle_gap_s = max(0, round(own_elapsed - ctx.last_hardware_busy_elapsed))
            if oldest_fit_s > 0:
                idle_gap_s = min(idle_gap_s, oldest_fit_s)
        elif ctx.last_hardware_busy_epoch is not None:
            idle_gap_s = max(0, round(now - ctx.last_hardware_busy_epoch))
            if oldest_fit_s > 0:
                idle_gap_s = min(idle_gap_s, oldest_fit_s)
        elif not any_measured:
            idle_gap_s = oldest_fit_s
    elif (
        not non_def
        and total_units > 0
        and free_units > 0
        and not leased_units
        and not experimenting_ids
    ):
        if ctx.last_hardware_busy_elapsed is not None:
            idle_empty_q_s = max(0, round(own_elapsed - ctx.last_hardware_busy_elapsed))
        elif ctx.last_hardware_busy_epoch is not None:
            idle_empty_q_s = max(0, round(now - ctx.last_hardware_busy_epoch))
        else:
            own_measured_ends = [
                float(it.completed_at_seconds)
                for it in ctx.items
                if it.reused_from is None
                and it.completed_at_seconds is not None
                and (it.measurements or it.prior_stage_evaluations)
            ]
            if own_measured_ends:
                idle_empty_q_s = max(0, round(own_elapsed - max(own_measured_ends)))
            else:
                idle_empty_q_s = max(0, round(own_elapsed))

    per_run_s = round(float(median(rec_secs[-6:]))) if rec_secs else 180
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
        "idle_empty_queue_seconds": idle_empty_q_s,
        "estimated_drain_seconds": est_drain_s,
    }
    det_sched = ctx.checkpoint_data.get("deterministic_scheduler") if isinstance(ctx.checkpoint_data, Mapping) else None
    det_fault_txt = str(det_sched.get("fault_reason") or "").strip() if isinstance(det_sched, Mapping) else ""
    has_det_contract = isinstance(det_sched.get("contract"), Mapping) if isinstance(det_sched, Mapping) else False
    if not queue_rows and not experimenting_ids and not standby_wave_ids and total_units <= 0 and not (det_fault_txt or has_det_contract):
        return stats, ""

    superseded = pool_mod.map_superseded_parents(ctx.items) if queue_rows else {}
    tags = [
        f"`#{qid}` [{tier}, rung={mode}"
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
        run_txt += f", {len(standby_wave_ids)} wave-standby ({', '.join(f'`#{e}`' for e in standby_wave_ids)})"
    unit_txt = f"{free_units}/{total_units} unit(s) free" if total_units > 0 else "units unconfigured"
    extras: list[str] = []
    if det_fault_txt:
        extras.append(f"0-token evaluator escalated ({det_fault_txt})")
    elif has_det_contract:
        extras.append("0-token EvaluationLadder contract active")
    if fit_non_def and free_units > 0:
        gap_lbl = f" for {idle_gap_s}s" if idle_gap_s > 0 else ""
        extras.append(f"idle window: {free_units} free unit(s){gap_lbl} with {len(fit_non_def)} runnable item(s) waiting")
    if est_drain_s > 0:
        extras.append(f"est. drain ~{est_drain_s}s")
    tail = f"; {'; '.join(extras)}" if extras else ""
    return stats, f"- EvaluationLadder queue & hardware pipeline: {q_txt}; {run_txt}; {unit_txt}{tail}."


def _format_synthesis_policy_line(ctx: _SessionTelemetryContext) -> str:
    pol = ctx.exploration_policy
    cadence_txt = pool_mod.format_synthesis_cadence_summary(
        ctx.items,
        max_inflight_merges=pol.max_inflight_syntheses,
        min_non_merge_spacing=pol.min_non_merge_nodes_between_syntheses,
    )
    ovr = " (override active)" if pol.has_overrides else ""
    cur_txt = f"every `{pol.knowledge_curation_interval}` nodes" if pol.knowledge_curation_interval > 0 else "`0` (off)"
    refl_txt = f"every `{pol.watchdog_reflection_interval}` check-ins" if pol.watchdog_reflection_interval > 0 else "`0` (off)"
    return (
        f"- Cadence policy{ovr}: {cadence_txt}; impasse restudy `{pol.impasse_restudy_streak}`; "
        f"knowledge curation {cur_txt}; Watchdog reflection {refl_txt}."
    )


def _build_eval_pipeline_lines(
    ctx: _SessionTelemetryContext,
    *,
    frontier: _FrontierSummary,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> list[str]:
    q_stats, q_line = _summarize_evaluation_queue_backlog(ctx)
    queueing_line = compute_team_queueing_snapshot(
        session_dir=ctx.session_dir,
        items=ctx.items,
        usage=ctx.usage,
        agent_states=ctx.agent_states,
        task_submission=ctx.task_submission,
        checkpoint_data=ctx.checkpoint_data,
        hardware_leases=ctx.hardware_leases,
        q_stats=q_stats,
        elapsed_seconds=(
            ctx.own_elapsed_seconds
            if ctx.own_elapsed_seconds > 0.0
            else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
        ),
        uses_eval_pool=ctx.uses_eval_pool,
    ).format_ledger_line()
    idle_grind_line = _build_idle_hardware_explorer_grind_line(
        ctx,
        q_stats=q_stats,
        frontier=frontier,
        pulses=pulses,
    )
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
    return [
        ln
        for ln in (
            q_line,
            queueing_line,
            idle_grind_line,
            f"- Evaluation turnaround economics: {turnaround}." if turnaround else "",
            _build_node_velocity_and_token_roi_line(ctx, frontier=frontier),
            _build_inflight_expected_ambition_line(ctx, frontier=frontier),
            f"- Expectation vs actual calibration: {longitudinal}." if longitudinal else "",
            _build_unabsorbed_adoptable_nodes_line(ctx),
        )
        if ln
    ]


def _build_idle_hardware_explorer_grind_line(
    ctx: _SessionTelemetryContext,
    *,
    q_stats: Mapping[str, int],
    frontier: _FrontierSummary,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> str:
    """Surface free evaluation units with an empty queue alongside per-Explorer step duration, micro-slice ratio, probes, and expected net gain."""
    total_u = int(q_stats.get("total_units") or 0)
    free_u = int(q_stats.get("free_units") or 0)
    non_def_q = int(q_stats.get("non_deferred_queued_nodes") or 0)
    if total_u <= 0 or free_u <= 0 or non_def_q > 0:
        return ""

    cur_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
    )
    pulse_by_member = {p.member: p for p in pulses}
    explorer_rows: list[str] = []
    flagged_grind = False

    member_order: list[str] = []
    for p in pulses:
        if (p.role or "").strip() == "Explorer" and p.state == "running":
            member_order.append(p.member)
    for m_key, m_entry in ctx.agent_states.items():
        if (
            m_key not in member_order
            and m_entry.get("role") == "Explorer"
            and m_entry.get("state") == "running"
        ):
            member_order.append(m_key)
    if not member_order:
        return ""

    for m_key in member_order:
        p = pulse_by_member.get(m_key)
        st_entry = ctx.agent_states.get(m_key, {})
        step_name = (p.step if p and p.step else str(st_entry.get("step") or "active_turn")).strip()
        raw_ts = (
            p.turn_started_at_seconds
            if (p is not None and p.turn_started_at_seconds is not None)
            else st_entry.get("turn_started_at_seconds")
        )
        step_age = (
            max(0, round(cur_elapsed - float(raw_ts)))
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        raw_ids = (
            list(p.item_ids)
            if p is not None and p.item_ids
            else (
                [str(x).strip() for x in ids if str(x).strip()]
                if isinstance(ids := st_entry.get("item_ids"), list)
                else []
            )
        )
        bound_id = raw_ids[0] if raw_ids else ""
        bound_item = ctx.items_by_id.get(bound_id) if bound_id else None
        exp_clause = "unbound direction selection"
        if bound_item is not None:
            exp_txt = mc.format_declared_expected_vs_parents(
                bound_item,
                ctx.items_by_id,
                frontier.baselines_by_key,
                evaluation_mode=_resolve_inflight_item_eval_mode(ctx, bound_id),
                include_role_tag=False,
            )
            exp_clause = f"`#{bound_id}`, expected {exp_txt}" if exp_txt else f"`#{bound_id}`"
        elif bound_id:
            exp_clause = f"`#{bound_id}`"

        age_txt = (
            f"step elapsed {_format_brief_node_seconds(step_age)}"
            if step_age is not None
            else "running"
        )
        if p is not None:
            slice_denom = max(p.turn_read_calls, p.turn_file_slice_reads)
            slice_pct = (
                round(100.0 * p.turn_micro_slice_reads / slice_denom)
                if slice_denom > 0
                else 0
            )
            if (
                (step_age is not None and step_age >= 600)
                or p.turn_tool_calls >= 24
                or p.turn_micro_slice_reads >= 8
            ):
                flagged_grind = True
            explorer_rows.append(
                f"`{m_key}` on `{step_name}` ({exp_clause}; {age_txt}, "
                f"{p.turn_tool_calls} turn tool call(s), "
                f"<=120L micro-slices {p.turn_micro_slice_reads}/{slice_denom} [{slice_pct}%], "
                f"probes/execs={p.turn_exec_calls}, "
                f"{format_token_count(p.active_tokens)} tok / {format_usd(p.active_cost_usd)})"
            )
        else:
            if step_age is not None and step_age >= 600:
                flagged_grind = True
            explorer_rows.append(f"`{m_key}` on `{step_name}` ({exp_clause}; {age_txt})")

    idle_empty_s = int(q_stats.get("idle_empty_queue_seconds") or 0)
    if free_u == total_u and idle_empty_s > 0:
        cap_txt = (
            f"{free_u}/{total_u} evaluation unit(s) free with 0 queued runs "
            f"(100% of hardware idle for {_format_brief_node_seconds(idle_empty_s)})"
        )
    else:
        cap_txt = f"{free_u}/{total_u} evaluation unit(s) free with 0 queued runs"
    alert_tag = (
        "IDLE EVALUATION CAPACITY & LONG-TURN GRIND ALERT"
        if (flagged_grind or (free_u == total_u and idle_empty_s >= 600))
        else "Idle evaluation capacity & in-flight Explorer step pacing"
    )
    return f"- {alert_tag}: {cap_txt}; active Explorer seat(s): {'; '.join(explorer_rows)}."


def _format_brief_node_seconds(seconds: float) -> str:
    mins, secs = divmod(max(0, round(seconds)), 60)
    if mins >= 60:
        hrs, rem_m = divmod(mins, 60)
        return f"{hrs}h{rem_m:02d}m" if rem_m else f"{hrs}h"
    return f"{mins}m{secs:02d}s" if mins > 0 and secs > 0 else (f"{mins}m" if mins > 0 else f"{secs}s")


def _best_node_net_gain_vs_strongest_parent(
    item: ExplorationItem,
    ctx: _SessionTelemetryContext,
    frontier: _FrontierSummary,
) -> tuple[float | None, str]:
    valid_ms = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    pool_ms = valid_ms or [m for m in item.measurements if m.status == "reference" and m.value is not None]
    best_pct: float | None = None
    best_lbl = ""
    adopted = set(item.adopted_conditions)
    for m in sorted(pool_ms, key=lambda x: 0 if x.condition in adopted else 1):
        if m.value is None:
            continue
        is_ref = m.status == "reference"
        ckey = mc.comparison_key(m)
        p_sum = mc.resolve_parent_metric_anchors(
            item,
            ckey,
            ctx.items_by_id,
            same_run_controls=m.parents,
            allow_reference=is_ref,
            candidate_is_reference=is_ref,
        )
        if (sp := p_sum.strongest_parent) is not None:
            rval, rlbl = sp.value, f"#{sp.resolved_id}"
        elif (fb := frontier.baselines_by_key.get(ckey)) is not None:
            rval, rlbl = fb.value, f"#{fb.source.exploration_id}"
        else:
            continue
        pct = mc.relative_improvement_percent(m, rval, allow_reference=is_ref)
        if pct is not None and (best_pct is None or pct > best_pct):
            best_pct = pct
            best_lbl = f"{rlbl}{' (screen)' if is_ref else ''}"
    return best_pct, best_lbl


def _build_node_velocity_and_token_roi_line(
    ctx: _SessionTelemetryContext, *, frontier: _FrontierSummary
) -> str:
    ordered = [
        it
        for _, it in sorted(enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1]))
        if it.exploration_id not in (None, BASELINE_ID) and it.reused_from is None
    ]
    settled_emp = [
        it
        for it in ordered
        if it.status in ("mature", "retired") and not pool_mod.is_unprobed_draft_retirement(it)
    ]
    active = [it for it in ordered if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES]
    if not settled_emp and not active:
        return ""

    clauses: list[str] = []
    durs = [
        float(d)
        for it in settled_emp
        if (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None and d > 0
    ]
    settled_p50 = float(median(durs)) if durs else 0.0
    if durs:
        clauses.append(f"p50 `{_format_brief_node_seconds(settled_p50)}` across {len(durs)} empirical node(s)")
    recent_entries: list[str] = []
    for it in settled_emp[-4:]:
        eid = it.exploration_id or "?"
        nu = ctx.usage.by_node.get(eid)
        dur_val = it.node_duration_seconds(ctx.usage.active_seconds) or 0.0
        pct, plbl = _best_node_net_gain_vs_strongest_parent(it, ctx, frontier)
        gain_tag = (
            f"{mc.format_improvement_percent(pct)} vs {plbl}"
            if pct is not None
            else ("stepping-stone" if it.status == "mature" and not it.adopted_conditions else "no gain")
        )
        cost_tag = (
            f"{format_usd(nu.cost_usd)}/{format_token_count(nu.total_tokens)} tok"
            if nu is not None and (nu.cost_usd > 0 or nu.total_tokens > 0)
            else "0 tok"
        )
        recent_entries.append(f"`#{eid}` (`{it.status}`, {_format_brief_node_seconds(dur_val)}, {cost_tag} -> {gain_tag})")
    if recent_entries:
        clauses.append("recent ROI: " + ", ".join(recent_entries))

    drag_floor_s = max(settled_p50 * 1.25, 900.0) if settled_p50 > 0 else 1800.0
    drags: list[str] = []
    for it in active:
        if it.status != "exploring" or it.measurements or it.prior_stage_evaluations:
            continue
        eid = it.exploration_id or ""
        dur_f = float(it.node_duration_seconds(ctx.usage.active_seconds) or 0.0)
        nu = ctx.usage.by_node.get(eid)
        toks = nu.total_tokens if nu is not None else 0
        if dur_f >= drag_floor_s or toks >= 250_000:
            drags.append(f"`#{eid}` ({_format_brief_node_seconds(dur_f)}, {format_token_count(toks)} tok, 0 evals)")
    if drags:
        clauses.append("high-burn unqueued: " + ", ".join(drags[:3]))
    return f"- Node velocity & ROI: {'; '.join(clauses)}." if clauses else ""


def _resolve_inflight_item_eval_mode(ctx: _SessionTelemetryContext, eid: str) -> str:
    for rows in (ctx.hardware_leases, ctx.ordered_queued_experiments):
        for row in rows:
            if str(row.get("item_id") or row.get("exploration_id") or "").strip() == eid and (
                mode := str(row.get("evaluation_mode") or "").strip()
            ):
                return mode
    return ""


def _build_inflight_expected_ambition_line(
    ctx: _SessionTelemetryContext, *, frontier: _FrontierSummary
) -> str:
    active = [
        it
        for it in ctx.items
        if it.exploration_id not in (None, BASELINE_ID)
        and it.status in ("exploring", "queued_for_experiment", "experimenting")
    ]
    if not active:
        return ""
    entries = [
        f"`#{eid}` [{it.status}{f', rung={mode}' if mode else ''}, "
        f"parents={'+'.join(f'#{p}' for p in it.parent_exploration_ids) or '#0'}: "
        f"{mc.format_declared_expected_vs_parents(it, ctx.items_by_id, frontier.baselines_by_key, evaluation_mode=mode, include_role_tag=True)}]"
        for it in active[:8]
        for eid in (it.exploration_id or "?",)
        for mode in (_resolve_inflight_item_eval_mode(ctx, eid),)
    ]
    if len(active) > 8:
        entries.append(f"+{len(active) - 8} more")
    return f"- In-flight expected-gain ambition (vs strongest parent): {'; '.join(entries)}."


def _build_unabsorbed_adoptable_nodes_line(ctx: _SessionTelemetryContext) -> str:
    unabsorbed = pool_mod.find_unabsorbed_adoptable_nodes(ctx.items)
    if not unabsorbed.has_any:
        return ""
    parts: list[str] = []
    if unabsorbed.stepping_stones:
        parts.append(
            "stepping stones: " + ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.stepping_stones[:5])
        )
    if unabsorbed.orthogonal_mature:
        parts.append(
            "orthogonal mature: " + ", ".join(f"`#{it.exploration_id}` ({it.name})" for it in unabsorbed.orthogonal_mature[:5])
        )
    if unabsorbed.reusable_retired:
        parts.append(
            "reusable retired: "
            + ", ".join(
                f"`#{it.exploration_id}` ({it.name}: {'; '.join(it.reusable_contributions[:2])})"
                for it in unabsorbed.reusable_retired[:5]
            )
        )
    return (
        f"- Unabsorbed adoptable nodes outside trunk `#{unabsorbed.primary_leader_id}` "
        f"(absorb via `parent_exploration_ids`): {'; '.join(parts)}."
    )


def _resolve_member_mounts(
    ctx: _SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next((e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short), None)
    spec = (
        pulse.specialty
        if (pulse is not None and pulse.specialty)
        else (
            raw_sp.strip()
            if entry is not None and isinstance(raw_sp := entry.get("specialty"), str) and raw_sp.strip()
            else None
        )
    )
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )

    def resolve_mount(p_items: tuple[str, ...], key: str, defaults: tuple[str, ...]) -> tuple[str, ...]:
        if p_items:
            return p_items
        if entry is not None and key in entry and isinstance(raw := entry.get(key), list):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return () if role_val == "Checker" else defaults

    return (
        spec,
        resolve_mount(pulse.mounted_skills if pulse else (), "skills", ctx.session_skill_slugs),
        resolve_mount(pulse.mounted_knowledge if pulse else (), "knowledge", ctx.session_knowledge_slugs),
    )


def _inspect_member_read_cursor(
    ctx: _SessionTelemetryContext, member_key: str
) -> TranscriptIncrementalCursor | None:
    if not (clean_key := member_key.strip()):
        return None
    entry = ctx.agent_states.get(clean_key)
    tx_path = resolve_live_transcript_path(
        ctx.session_dir, clean_key, entry.get("transcript_path") if entry is not None else None
    )
    return _OWNER_READ_MONITOR.advance_transcript_cursor(tx_path) if tx_path is not None else None


def _build_node_genuine_grounding_line(
    ctx: _SessionTelemetryContext,
    item: ExplorationItem,
    *,
    owner_member: str,
    bound_pulse: MemberInFlightPulse | None,
) -> str:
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
        read_set = {c.lower() for c in cache_reads} | {c.split("/", 1)[-1].lower() for c in cache_reads}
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
            ref_bits.append("opened: " + ", ".join(f"`{r}`" for r in opened[:3]))
        if cached_unopened:
            ref_bits.append("in `cache/` without owner read: " + ", ".join(f"`{r}`" for r in cached_unopened[:3]))
        if unverified:
            ref_bits.append("unverified: " + ", ".join(f"`{r}`" for r in unverified[:3]))
        clauses.append(f"`external_refs` ({'; '.join(ref_bits)})")
    if src is not None:
        if src.knowledge_articles_read:
            clauses.append("opened `knowledge/`: " + ", ".join(f"`{k}`" for k in src.knowledge_articles_read[:3]))
        elif ctx.available_knowledge_articles_count > 0:
            clauses.append(f"opened 0/{ctx.available_knowledge_articles_count} `knowledge/` cards")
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
    out: list[str] = []
    blockers: list[str] = []
    if live_auth:
        blockers.append(f"CLI sign-in required on {', '.join(f'`{h}`' for h in live_auth)}")
    if ctx.experiment_blocker:
        blockers.append(f"resource blocker: {ctx.experiment_blocker}")
    exh = [m for m, e in ctx.agent_states.items() if e.get("state") == "quota_exhausted"]
    q_blocked, q_failover = [], []
    for qn in live_qnotices:
        hk = str(qn.get("harness") or "").strip()
        raw_m, raw_fb = qn.get("models"), qn.get("active_fallbacks")
        ms = [str(m).strip() for m in raw_m if str(m).strip()] if isinstance(raw_m, list) else []
        fbs = [str(f).strip() for f in raw_fb if str(f).strip()] if isinstance(raw_fb, list) else []
        lbl = f"`{hk}` ({', '.join(f'`{m}`' for m in ms)})" if hk and ms and not qn.get("whole_harness") else f"`{hk or 'provider'}`"
        hint = f", resets in {rh}" if (rh := str(qn.get("reset_hint") or "").strip()) else ""
        if fbs and not exh:
            q_failover.append(f"{lbl} depleted{hint} (fallback: {', '.join(f'`{f}`' for f in fbs)})")
        else:
            q_blocked.append(f"{lbl} exhausted{hint}")
    if q_blocked or exh:
        seat_txt = f" on {', '.join(f'`{m}`' for m in exh[:4])}" if exh else ""
        blockers.append(f"quota {'; '.join(q_blocked) or 'exhausted'}{seat_txt}")
    if q_failover:
        out.append(f"- Model quota failover active: {'; '.join(q_failover)}.")
    if stop is not None:
        out.append(f"- Recorded stop state: `{stop.cause}` ({stop.reason}).")
        if stop.is_budget_limit:
            blockers.append(f"stopped on `{stop.cause}` limit ({stop.reason})")
    if blockers:
        out.append(f"- Action ownership (awaiting user or external action): {'; '.join(blockers)}.")
    return out


def _format_member_permission_tag(role_name: str) -> str:
    """Return an explicit read-only boundary tag for roles prohibited from mutating candidate code."""
    low = role_name.strip().lower()
    if low == "experimenter":
        return "read-only candidate workspaces"
    if low in ("checker", "watchdog"):
        return "read-only"
    return ""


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
    return (
        f" ({added_n} added/updated in this session, "
        f"newest entry {max(0, round(now_ep - max(mtimes)))}s ago)"
    )


def _format_pulse_genuine_use_clause(
    ctx: _SessionTelemetryContext,
    pulse: MemberInFlightPulse,
    *,
    mounted_skills: tuple[str, ...],
    total_cached_entries: int,
) -> str:
    """Render side-by-side local `knowledge/`, external `cache/`, `shared/`, and `SKILL.md` read proof."""
    role_low = (pulse.role or "").strip().lower()
    if role_low in _OVERSIGHT_ROLE_NAMES:
        return ""
    bits: list[str] = []
    if pulse.knowledge_articles_read:
        more_kb = (
            f" +{len(pulse.knowledge_articles_read) - 3}"
            if len(pulse.knowledge_articles_read) > 3
            else ""
        )
        bits.append(
            f"local knowledge cards opened: "
            f"{', '.join(f'`{k}`' for k in pulse.knowledge_articles_read[:3])}{more_kb}"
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
    if role_low == "explorer" and pulse.tool_calls_total >= 4:
        own_ext_fetches = pulse.external_research_calls + pulse.external_fetch_commands
        bits.append(f"independent ext search/fetch: {own_ext_fetches}")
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
                f"SKILL.md opened {len(read_sk)}/{len(mounted_skills)} "
                f"({', '.join(f'`{s}`' for s in read_sk[:3])}{unr_txt})"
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
    seat_sk: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    role_kb: dict[str, set[str]] = {}
    seat_kb: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for m_key, m_entry in sorted(ctx.agent_states.items()):
        r_name = str(m_entry.get("role") or "").strip()
        if m_entry.get("state") == "retired" or not r_name or r_name in ("Coordinator", "Checker"):
            continue
        _, m_sk, m_kb = _resolve_member_mounts(ctx, m_key)
        seat_short = m_key.rsplit("/", 1)[-1]
        if ctx.session_skill_slugs:
            role_sk.setdefault(r_name, set()).update(m_sk)
            seat_sk.setdefault(r_name, []).append((seat_short, m_sk))
            if m_sk and set(m_sk) == set(ctx.session_skill_slugs):
                role_all_sk[r_name] = True
        if ctx.session_knowledge_slugs:
            role_kb.setdefault(r_name, set()).update(m_kb)
            seat_kb.setdefault(r_name, []).append((seat_short, m_kb))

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
        all_sk_set = set(ctx.session_skill_slugs)
        sk_parts: list[str] = []
        for r in sorted(role_sk):
            seats = seat_sk.get(r, [])
            if len(seats) > 1 and len({frozenset(sks) for _, sks in seats}) > 1:
                bits = [
                    f"`{sn}`=all {len(sks)}"
                    if all_sk_set and set(sks) == all_sk_set and len(sks) > 3
                    else (
                        f"`{sn}`=[{', '.join(f'`{s}`' for s in sks[:4])}"
                        f"{f' (+{len(sks) - 4})' if len(sks) > 4 else ''}]"
                        if sks
                        else f"`{sn}`=none"
                    )
                    for sn, sks in seats[:6]
                ]
                if len(seats) > 6:
                    bits.append(f"+{len(seats) - 6} more")
                sk_parts.append(f"{r} (sharded: {', '.join(bits)})")
            else:
                ms = sorted(role_sk[r])
                if not ms:
                    sk_parts.append(f"{r}: none")
                elif role_all_sk.get(r) and len(ms) > 4:
                    sk_parts.append(f"{r}: all {len(ms)} ({', '.join(f'`{s}`' for s in ms[:3])}, ...)")
                else:
                    sk_parts.append(
                        f"{r}: {', '.join(f'`{s}`' for s in ms[:5])}"
                        f"{f' (+{len(ms) - 5} more)' if len(ms) > 5 else ''}"
                    )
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


def _safe_iterdir(directory: Path) -> list[Path]:
    with suppress(OSError):
        return list(directory.iterdir())
    return []


# ------------------------------------------------------------------
# Multi-anchor frontier and per-node evaluation ledgers
# ------------------------------------------------------------------


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    session_directory: Path | None = None,
    latest_revision: Mapping[str, object] | None = None,
    max_inline_series: int | None = None,
) -> _FrontierSummary:
    item_list = list(items)
    if not item_list:
        return _FrontierSummary(["- No exploration nodes have been registered in the pool yet."], {}, False)

    baseline_index, raw_groups = mc.group_measurements(item_list, include_stage_history=False)
    groups = mc.comparable_groups(item_list, raw_groups)
    base_settled = any(it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in item_list)
    settled_nb = [it for it in item_list if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")]
    n_set = len(settled_nb)
    primary_pairs: set[tuple[str, str]] = set()
    adopted_conds: set[str] = set()
    for it in item_list:
        if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES or it.status == "mature":
            for tm in it.target_metrics:
                primary_pairs.add((tm.condition, tm.metric))
        if it.status == "mature":
            adopted_conds.update(it.adopted_conditions)

    ranked_rows: list[tuple[tuple[int, int, int], str]] = []
    heads_up: list[str] = []
    baselines: dict[ComparisonKey, MeasuredBaseline] = {}
    has_unmet = False
    adopted_cond_seen: dict[str, int] = {}

    for idx, (key, observations) in enumerate(groups.items()):
        valid_only = [o for o in observations if o.measurement.status == "valid" and o.measurement.value is not None]
        cand_obs = valid_only or [o for o in observations if o.measurement.value is not None]
        if not cand_obs:
            g0 = evaluate_landmark_gaps(key, None, landmarks)
            if g0.strongest_floor is not None or any(lm.kind == "leaderboard_target" for lm in g0.matched_landmarks):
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
            base_txt = f"{mc.format_landmark_number(base.value)}{usuf} on #{base.source.exploration_id}"
            if best_obs.exploration_id != BASELINE_ID and (gain := mc.improvement_percent(best_obs.measurement, base)) is not None:
                gain_txt = f" ({mc.format_improvement_percent(gain)} vs #{base.source.exploration_id})"

        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        if any(d.is_behind and d.anchor.kind in ("oss_floor", "official_reference", "leaderboard_target") for d in gaps.all_deltas):
            has_unmet = True
        clauses = [
            f"#0 baseline is {base_txt}",
            f"current best is {mc.format_landmark_number(best_val)}{usuf} on #{best_obs.exploration_id}{ref_tag}{gain_txt}",
            *(_format_anchor_delta(d, floor_source=True) for d in gaps.all_deltas),
        ]
        row_text = f"- `{cond}` / `{metric}` ({direction} is better): {'; '.join(clauses)}."
        is_adopted_lead = False
        if cond in adopted_conds and adopted_cond_seen.get(cond, 0) < 2:
            adopted_cond_seen[cond] = adopted_cond_seen.get(cond, 0) + 1
            is_adopted_lead = True
        if gaps.matched_landmarks or (cond, metric) in primary_pairs or is_adopted_lead:
            tier = 0
        elif base is not None:
            tier = 1
        else:
            tier = 2
        advanced_rank = 0 if best_obs.exploration_id != BASELINE_ID else 1
        ranked_rows.append(((tier, advanced_rank, idx), row_text))

        if gaps.vs_floor is not None and gaps.vs_floor.is_behind:
            flm = gaps.vs_floor.anchor
            src_note = ""
            if flm.source_ref:
                cited = mc.count_nodes_referencing_token(settled_nb, flm.source_ref)
                src_note = (
                    f", `{flm.source_ref}` cited by {cited}/{n_set} settled nodes without parity or Checker disproof"
                    if cited > 0
                    else f", `{flm.source_ref}` cited by 0/{n_set} settled nodes"
                )
            heads_up.append(
                f"  - Heads-up (untested_stronger_floor on `{cond} / {metric}`): external floor `{flm.label}` "
                f"({mc.format_landmark_number(flm.value)}{usuf}) leads #{best_obs.exploration_id} "
                f"({gaps.vs_floor.format_delta_only()}{src_note})."
            )
        elif unmet_t := [d for d in gaps.all_deltas if d.anchor.kind == "leaderboard_target" and d.is_behind]:
            t_txt = ", ".join(d.format_clause(include_label=True, include_source=False, is_zh=False) for d in unmet_t)
            heads_up.append(
                f"  - Heads-up (unmet_leaderboard_target on `{cond} / {metric}`): #{best_obs.exploration_id} "
                f"({mc.format_landmark_number(best_val)}{usuf}) trails {t_txt}."
            )

    if (
        max_inline_series is not None
        and max_inline_series > 0
        and len(ranked_rows) > max_inline_series
    ):
        tier0_count = sum(1 for (t, _, _), _ in ranked_rows if t == 0)
        keep_limit = max(max_inline_series, tier0_count)
        if len(ranked_rows) > keep_limit:
            selected = sorted(ranked_rows, key=lambda r: r[0])[:keep_limit]
            selected.sort(key=lambda r: r[0][2])
            omitted_n = len(ranked_rows) - len(selected)
            brief_lbl = (
                f"`{(session_directory / pool_mod.EXPLORATIONS_DIR_NAME / mc.FRONTIER_BRIEF_FILENAME).resolve()}`"
                if session_directory is not None
                else f"`{pool_mod.EXPLORATIONS_DIR_NAME}/{mc.FRONTIER_BRIEF_FILENAME}`"
            )
            rows = [txt for _, txt in selected]
            rows.append(
                f"- (+{omitted_n} secondary diagnostic `(condition, metric)` series recorded in {brief_lbl})"
            )
        else:
            rows = [txt for _, txt in ranked_rows]
    else:
        rows = [txt for _, txt in ranked_rows]

    rows.extend(heads_up)
    if session_directory is not None and (repos_dir := resolve_cache_subdirs(session_directory)[1]).is_dir():
        local_cache = repos_dir.resolve().is_relative_to(session_directory.resolve())
        c_parts = [lm.source_ref for lm in landmarks if lm.source_ref]
        if (p := session_directory / SHARED_DIR_NAME / "target_profile.md").is_file():
            with suppress(OSError, UnicodeError):
                c_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
        corpus_low = "\n".join(c_parts).lower()
        if local_cache or corpus_low.strip():
            rev = latest_revision if latest_revision is not None else task_state.read_latest_task_revision(session_directory)
            env_m = rev.get("environment_variables") if isinstance(rev, Mapping) else None
            ro_envs = {
                Path(v.strip()).name.lower()
                for v in (env_m.values() if isinstance(env_m, Mapping) else ())
                if isinstance(v, str) and v.strip()
            }
            settled_hw = [
                it
                for it in item_list
                if it.status in ("mature", "retired") and not pool_mod.is_unprobed_draft_retirement(it)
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
                    f"- Heads-up (untested_stronger_floor in `cache/repos/`): cloned repo(s) "
                    f"{', '.join(f'`{r}`' for r in repos[:6])} have 0/{n_set} settled evaluations."
                )
    return _FrontierSummary(
        rows=rows or ["- No valid comparable measurements have been recorded yet."],
        baselines_by_key=baselines if rows else {},
        has_unmet_milestone=has_unmet,
    )


def _resolve_item_eval_report_metadata(
    pool: ExplorationPool, item: ExplorationItem
) -> tuple[int, str, float | None, float | None]:
    cmd_cnt = len(item.experiment_commands)
    exec_mode = str(item.execution_mode or "").strip()
    load_s = float(item.startup_load_seconds) if item.startup_load_seconds is not None else None
    act_s = float(item.active_eval_seconds) if item.active_eval_seconds is not None else None

    if item.exploration_id and (not cmd_cnt or not exec_mode or (load_s is None and act_s is None)):
        rep = pool.item_file(item.exploration_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
        if (obj := read_json_object(rep)) is not None:
            if not cmd_cnt and isinstance(cmds := obj.get("experiment_commands"), list):
                cmd_cnt = len(cmds)
            if not exec_mode and isinstance(rm := obj.get("execution_mode"), str):
                exec_mode = rm.strip()
            if load_s is None and isinstance(rl := obj.get("startup_load_seconds"), int | float) and not isinstance(rl, bool):
                load_s = float(rl)
            if act_s is None and isinstance(ra := obj.get("active_eval_seconds"), int | float) and not isinstance(ra, bool):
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
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
    incremental_watchdog_turn: bool = False,
    verification_workspaces: Mapping[str, Path] | None = None,
) -> list[str]:
    if ctx.pool is None:
        return []
    targets = {str(cid).strip() for cid in candidate_ids if str(cid).strip()}
    reviewed_settled = (
        {str(cid).strip() for cid in already_reviewed_settled_ids if str(cid).strip()}
        if not targets
        else set()
    )
    tail_ids, active_st = {id(it) for it in ctx.items[-4:]}, pool_mod.ACTIVE_EXPLORATION_STATUSES
    folded_reviewed_settled: list[ExplorationItem] = []
    if targets:
        inspected = [it for it in ctx.items if it.exploration_id in targets]
    else:
        inspected = []
        for it in ctx.items:
            eid = (it.exploration_id or "").strip()
            if it.status in active_st:
                inspected.append(it)
            elif eid and reviewed_settled and it.status in pool_mod.SETTLED_EXPLORATION_STATUSES:
                if eid in reviewed_settled:
                    folded_reviewed_settled.append(it)
                else:
                    inspected.append(it)
            elif id(it) in tail_ids:
                inspected.append(it)
    if not inspected and not folded_reviewed_settled:
        return []

    pulse_by_item = {iid: p for p in pulses for iid in p.item_ids}
    state_member_by_item: dict[str, str] = {}
    for m_key, m_entry in ctx.agent_states.items():
        if m_entry.get("role") != "Checker" and isinstance(raw_ids := m_entry.get("item_ids"), list):
            for raw_id in raw_ids:
                if cid := str(raw_id).strip():
                    state_member_by_item.setdefault(cid, m_key)

    facets = [*(["spend"] if include_spend else []), *(["measurements"] if show_eval_pool else []), "raw file changes"]
    out = [f"\n{'Nodes' if show_eval_pool else 'Candidates'} to inspect on disk ({format_human_list(facets)}):"]
    root_base = ctx.items_by_id.get(BASELINE_ID)

    for item in inspected:
        eid = item.exploration_id or "?"
        ws_ovr = (verification_workspaces or {}).get(eid)
        nu = ctx.usage.by_node.get(eid)
        spend_txt = (
            f", {format_token_count(nu.total_tokens) if nu else '0'} tok, {format_usd(nu.cost_usd if nu else 0.0)}"
            if include_spend
            else ""
        )
        dur_s = item.node_duration_seconds(ctx.usage.active_seconds)
        parents_txt = ", ".join(f"`#{pid}`" for pid in item.parent_exploration_ids) or "none"
        bp = pulse_by_item.get(eid)
        default_owner = (
            f"{item.workgroup_name}/{item.explorer_name}"
            if item.workgroup_name and item.explorer_name
            else (item.explorer_name or "")
        )
        owner = bp.member if bp is not None else state_member_by_item.get(eid, default_owner)
        node_sk_txt = ""
        if include_spend and (owner or ctx.session_skill_slugs or ctx.session_knowledge_slugs):
            n_spec, n_sk, n_kb = _resolve_member_mounts(ctx, owner, pulse=bp)
            owner_tag = f", owner `{owner}`" if owner else ""
            spec_tag = f" ({n_spec})" if n_spec else ""
            custom_sk = () if set(n_sk) == set(ctx.session_skill_slugs) else n_sk
            custom_kb = () if set(n_kb) == set(ctx.session_knowledge_slugs) else n_kb
            node_sk_txt = (
                f"{owner_tag}{spec_tag}"
                f"{_format_member_mount_clause(ctx, custom_sk, custom_kb, prefix_mounted=True)}"
            )
        adopted_txt = (
            f", adopted: {', '.join(f'`{c}`' for c in item.adopted_conditions) if item.adopted_conditions else 'none (stepping-stone / unpromoted)'}"
            if (show_eval_pool or item.adopted_conditions)
            else ""
        )
        out.append(
            f"- Node `#{eid}` ({item.name}, status `{item.status}`, parents: {parents_txt}{node_sk_txt}{adopted_txt}): "
            f"{f'{dur_s:.1f}s' if dur_s is not None else '0.0s'} active work{spend_txt}."
        )
        if eid != BASELINE_ID and (
            g_line := _build_node_genuine_grounding_line(ctx, item, owner_member=owner, bound_pulse=bp)
        ):
            out.append(g_line)

        if (show_eval_pool or item.measurements or item.prior_stage_evaluations) and item.exploration_id:
            cmd_cnt, exec_mode, load_s, act_s = _resolve_item_eval_report_metadata(ctx.pool, item)
            eff_parts = [
                *( [f"execution_mode=`{exec_mode}`"] if exec_mode else [] ),
                *(
                    [f"load {round(float(load_s or 0.0), 1):g}s / eval {round(float(act_s or 0.0), 1):g}s"]
                    if (load_s is not None or act_s is not None)
                    else []
                ),
                *( [f"wall {tot_exp}s"] if (tot_exp := item.total_experiment_seconds()) > 0 else [] ),
            ]
            eff_hdr = f"; {', '.join(eff_parts)}" if eff_parts else ""
            warm_note = (
                " (warm/hot formal run: verify `warm_state_hygiene` receipt, zero residual cache hits, and output workload conservation in `artifacts/`)"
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
                out.append(
                    f"  - evaluation log: no measurements yet ({cmd_cnt} cmd(s){eff_hdr}"
                    f"{f'; declared expected: {exp_c}' if exp_c else ''})"
                )
            else:
                out.append(f"  - evaluation log ({cmd_cnt} cmd(s){eff_hdr}){warm_note}:")
                for st in item.prior_stage_evaluations:
                    s_parts = [
                        f"`{sm.condition} / {sm.metric}`={mc.format_landmark_number(sm.value)}{f' {sm.unit}' if sm.unit else ''} ({sm.status})"
                        for sm in st.measurements[:4]
                        if sm.value is not None
                    ]
                    if s_parts:
                        topo_tag = f", topology=`{st.topology_key}`" if st.topology_key and st.topology_key != "default" else ""
                        mode_tag = f", mode=`{st.execution_mode}`" if st.execution_mode else ""
                        out.append(
                            f"    * prior rung `{st.stage}` ({st.duration_seconds}s{mode_tag}{topo_tag}): {', '.join(s_parts)}"
                        )
                if eid != BASELINE_ID and (
                    reconcile_rows := mc.format_node_expectation_reconciliation(
                        item,
                        ctx.items_by_id,
                        frontier.baselines_by_key,
                        exec_mode_override=exec_mode or None,
                        load_seconds_override=load_s,
                        active_eval_seconds_override=act_s,
                    )
                ):
                    out.append("  - expectation vs actual: " + " | ".join(reconcile_rows))
                m_rows, align_notes = mc.format_recorded_measurement_comparisons(
                    item, ctx.items_by_id, frontier.baselines_by_key, ctx.landmarks, limit=6, include_evidence=True
                )
                out.extend(f"    * {row}" for row in (*m_rows, *align_notes))

        eff_ws = ws_ovr or (Path(item.code_workspace_path) if item.code_workspace_path else None)
        has_patch = bool(
            ctx.pool
            and item.exploration_id
            and ctx.pool.item_file(item.exploration_id, ledger_mod.WORKSPACE_PATCH_FILENAME, name=item.name).is_file()
        )
        if eff_ws is None and not has_patch:
            continue

        out.extend(
            "  " + ln
            for ln in ledger_mod.collect_item_numstat_lines(
                ctx.pool,
                ctx.items_by_id,
                item,
                workspace_override=ws_ovr,
                include_unchanged_inventory=False,
            )
        )
        if eid == BASELINE_ID:
            continue
        if not include_spend:
            basis_lbl, cum_deltas = ledger_mod.resolve_cumulative_baseline_deltas(
                ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
            )
            c_add, c_rem = sum(a for _, a, _ in cum_deltas), sum(r for _, _, r in cum_deltas)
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
            not incremental_watchdog_turn
            and root_base is not None
            and not (
                (p_item := ledger_mod.resolve_parent_exploration_item(item, ctx.items_by_id))
                and p_item.exploration_id == BASELINE_ID
            )
            and eff_ws is not None
            and eff_ws.is_dir()
            and not (
                item.status == "retired"
                and not ledger_mod.collect_item_workspace_deltas(
                    ctx.pool, ctx.items_by_id, item, workspace_override=ws_ovr
                )
            )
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
                    include_unchanged_inventory=False,
                )
            )
    if folded_reviewed_settled:
        recent_folded = folded_reviewed_settled[-8:]
        older_count = len(folded_reviewed_settled) - len(recent_folded)
        older_note = f" (+{older_count} older in `{ctx.pool.directory}/`)" if older_count > 0 else ""
        out.append(
            f"- Previously reviewed settled nodes (1-line folded; open `{ctx.pool.directory}/` "
            f"to re-inspect){older_note}:"
        )
        for fit in recent_folded:
            feid = fit.exploration_id or "?"
            if feid == BASELINE_ID:
                diff_tag = "baseline"
            else:
                f_deltas = ledger_mod.collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, fit)
                if f_deltas:
                    f_add = sum(a for _, a, _ in f_deltas)
                    f_del = sum(r for _, _, r in f_deltas)
                    diff_tag = f"+{f_add}/-{f_del}L across {len(f_deltas)}f"
                else:
                    diff_tag = "+0/-0"
            f_nu = ctx.usage.by_node.get(feid)
            cost_tag = f", {format_usd(f_nu.cost_usd)}" if include_spend and f_nu and f_nu.cost_usd > 0 else ""
            if fit.status == "mature":
                note_tag = (
                    f"adopted {', '.join(f'`{c}`' for c in fit.adopted_conditions[:2])}"
                    if fit.adopted_conditions
                    else "stepping-stone"
                )
            else:
                raw_stop = " ".join((fit.branch_stop_reason or "retired").split())
                note_tag = raw_stop[:80] + ("…" if len(raw_stop) > 80 else "")
            out.append(
                f"  - `#{feid}` (`{fit.status}`, {diff_tag}{cost_tag}): {fit.name} — {note_tag}"
            )
    return out


def _format_anchor_delta(delta: AnchorDelta, *, floor_source: bool = False) -> str:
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
    if not file_path.is_file():
        return f"`{display_label}` {missing_note}"
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        return f"`{display_label}` unreadable"
    line_n = len(raw_bytes.decode("utf-8", errors="replace").splitlines())
    return f"`{display_label}` ({line_n} lines, {len(raw_bytes) / 1024.0:.1f} KB)"


def _coerce_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0
