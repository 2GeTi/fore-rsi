# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only session telemetry snapshot, queue backlog, and structural I/O accounting.

Owns the single on-disk read-only snapshot (`SessionTelemetryContext`), the typed evaluation
queue projection (`EvaluationQueueSnapshot`), and the module-scoped incremental transcript
cursor monitor shared across Watchdog, Coordinator, RSI supervision, and Screen-1 headers.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from statistics import median
from typing import Literal

from loguru import logger

from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
)
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.sessions.location import read_session_workflow_record
from forersi.utils.paths import read_json_object, safe_expanduser, write_private_text
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    task_state,
)
from forersi.workflow_runtimes.exploration_pool.task_state import ReferenceLandmark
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
    load_agent_states_payload,
    resolve_live_transcript_path,
)
from forersi.workflow_runtimes.monitoring.member_tool_counts import (
    list_cached_member_transcript_files,
)
from forersi.workflow_runtimes.monitoring.team_queueing import (
    TeamQueueingSnapshot,
    compute_team_queueing_snapshot,
)
from forersi.workflow_runtimes.monitoring.transcript_cursor import (
    TranscriptCursorStore,
    TranscriptIncrementalCursor,
)
from forersi.workflow_runtimes.runtime import loader
from forersi.workflow_runtimes.workspaces.change_summary import collect_item_workspace_deltas
from forersi.workflow_runtimes.workspaces.diff_collector import list_non_ephemeral_shared_files
from forersi.workflow_runtimes.workspaces.reclamation import inspect_workspace_disk_waterline

__all__ = [
    "CacheCorpusSnapshot",
    "EvaluationQueueSnapshot",
    "QueuedExperimentRow",
    "SessionTelemetryContext",
    "collect_session_telemetry_metrics",
    "collect_watchdog_poll_metrics",
    "compute_session_team_queueing",
    "inspect_member_read_cursor",
    "load_session_telemetry_context",
    "resolve_cache_subdirs",
    "resolve_deterministic_fault_reason",
    "resolve_network_reachability",
    "sample_session_pulses",
    "summarize_cache_corpus",
    "summarize_evaluation_queue_backlog",
    "summarize_full_evaluation_durations",
    "summarize_idle_eval_units",
    "write_workflow_telemetry_summary",
]


class _Unset(Enum):
    TOKEN = "UNSET"


_UNSET = _Unset.TOKEN

_WORKFLOW_TELEMETRY_SUMMARY_FILENAME = "telemetry_summary.json"
_EXPERIMENTER_CACHE: dict[str, bool] = {}
_OWNER_READ_MONITOR = InFlightPulseMonitor()
_OWNER_CURSOR_STORE = TranscriptCursorStore()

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
_OVERSIGHT_ROLE_NAMES = frozenset({"coordinator", "watchdog", "auditor", "checker", "verifier"})


@dataclass(frozen=True, slots=True)
class _AgentStatesSnapshot:
    """Normalized fields parsed from `runtime/agent_states.json`."""

    agent_states: dict[str, Mapping[str, object]] = field(default_factory=dict)
    hardware_leases: tuple[Mapping[str, object], ...] = ()
    ordered_queued: tuple[Mapping[str, object], ...] = ()
    experiment_resource_units: int = 0
    free_experiment_units: int | None = None
    last_hardware_busy_epoch: float | None = None
    last_hardware_busy_elapsed: float | None = None
    auth_required_harnesses: tuple[str, ...] = ()
    quota_notices: tuple[Mapping[str, object], ...] = ()
    deterministic_fault_reason: str | None = None
    deterministic_contract_active: bool | None = None


@dataclass(frozen=True, slots=True)
class CacheCorpusSnapshot:
    """Single-pass read-only snapshot of session-scoped `cache/` papers, stubs, repos, and recency."""

    fulltext_papers: int
    literature_stubs: int
    external_repos: int
    added_in_session: int
    newest_entry_age_seconds: int | None
    entry_names_lower: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class QueuedExperimentRow:
    """Single queued evaluation candidate ordered for pipeline reporting."""

    item_id: str
    tier: str
    evaluation_mode: str
    required_units: int
    deferred: bool
    wait_seconds: int | None


@dataclass(frozen=True, slots=True)
class EvaluationQueueSnapshot:
    """Typed single-pass projection of evaluation queue depth, hardware units, and idle gaps."""

    exploring_nodes: int
    queued_nodes: int
    non_deferred_queued_nodes: int
    tier1_queued_nodes: int
    experimenting_nodes: int
    total_units: int
    free_units: int
    oldest_wait_seconds: int
    idle_gap_seconds: int
    idle_empty_queue_seconds: int
    estimated_drain_seconds: int
    queue_rows: tuple[QueuedExperimentRow, ...] = ()
    experimenting_ids: tuple[str, ...] = ()
    standby_wave_ids: tuple[str, ...] = ()
    fit_non_deferred_count: int = 0
    stalled_queue_seconds: int = 0
    interrupted_lease_count: int = 0
    det_fault_text: str = ""
    has_det_contract: bool = False

    def to_queue_stats_mapping(self) -> dict[str, int]:
        """Return the minimal integer queue summary consumed by `team_queueing`."""
        return {
            "total_units": self.total_units,
            "free_units": self.free_units,
            "non_deferred_queued_nodes": self.non_deferred_queued_nodes,
            "oldest_wait_seconds": self.oldest_wait_seconds,
            "idle_empty_queue_seconds": self.idle_empty_queue_seconds,
        }


@dataclass(frozen=True, slots=True)
class SessionTelemetryContext:
    """Unified read-only on-disk snapshot shared across briefing, overview, and metric builders."""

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
    deterministic_fault_reason: str | None = None
    deterministic_contract_active: bool | None = None
    pool_read_error: str | None = None
    execution_efficiency: pool_mod.ExecutionEfficiencySummary = field(
        default_factory=pool_mod.ExecutionEfficiencySummary
    )

    @property
    def uses_eval_pool(self) -> bool:
        """Return `True` when the session uses an evaluation pool or has recorded measurements."""
        return self.uses_experimenter or any(
            it.measurements or it.prior_stage_evaluations for it in self.items
        )

    @property
    def effective_elapsed_seconds(self) -> float:
        """Return best available active session elapsed seconds (`own_elapsed` -> coupled -> usage)."""
        return (
            self.own_elapsed_seconds
            if self.own_elapsed_seconds > 0.0
            else float(
                self.eff_budget.effective_elapsed_seconds or self.usage.active_seconds or 0.0
            )
        )


def load_session_telemetry_context(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    progress: pool_mod.SessionProgress | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    companion_session_directory: Path | None = None,
    include_spend: bool = True,
) -> SessionTelemetryContext:
    """Load a pure read-only on-disk snapshot of `session_directory` without mutating stores.

    Called by `collect_session_telemetry_metrics` and audience renderers in `status_header.py`.
    Returns an immutable `SessionTelemetryContext` covering read-only `ExplorationPool` state,
    coupled budget/spend splits, `agent_states.json`, skills/knowledge mounts, and cadence policy.
    When `include_spend=False`, skips transcript usage collection and coupled spend/budget scans
    entirely, resolving only persisted `active_seconds` into minimal usage/budget/split records.
    On SQLite read failure, degrades gracefully by recording `pool_read_error` instead of raising.

    Snapshot flow:
        open ExplorationPool(read_only=True) (skip read_progress if caller supplied items & progress)
          +-- [OSError / sqlite3.Error / ValueError] --> capture pool_read_error & keep empty items
          +-> [include_spend=True]  resolve usage, coupled budget & oversight split
          +-> [include_spend=False] lightweight active_seconds only (zero transcript scans)
          --> read runtime/agent_states.json, latest task revision & telemetry_summary.json
          --> scan snapshotted skills, knowledge articles & custom shared/ diagnostics
    """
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
            if items is None or progress is None:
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
        it
        for it in res_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    )
    if include_spend:
        res_usage = usage or spend_mod.collect_richer_session_usage(resolved, items=res_items)
        eff_budget = spend_mod.resolve_effective_session_budget_and_usage(
            resolved,
            own_usage=res_usage,
            active_seconds=active_seconds,
            companion_session_directory=companion_session_directory,
        )
        res_split = spend_mod.compute_oversight_spend_breakdown(
            resolved,
            res_usage,
            companion_session_directory=companion_session_directory,
            effective_budget=eff_budget,
        )
        own_elapsed = (
            max(0.0, float(active_seconds))
            if active_seconds is not None
            else float(
                res_usage.active_seconds
                or spend_mod.read_persisted_elapsed_seconds(resolved)
                or 0.0
            )
        )
    else:
        if usage is not None:
            res_usage = usage
            own_elapsed = (
                max(0.0, float(active_seconds))
                if active_seconds is not None
                else float(
                    usage.active_seconds
                    or spend_mod.read_persisted_elapsed_seconds(resolved)
                    or 0.0
                )
            )
        else:
            persisted_active = _read_lightweight_active_seconds(
                resolved, explicit_seconds=active_seconds
            )
            res_usage = SessionUsageSummary(active_seconds=persisted_active)
            own_elapsed = max(0.0, float(persisted_active or 0.0))
        eff_budget = spend_mod.EffectiveSessionBudgetSnapshot(
            session_directory=resolved,
            authoritative_session_directory=resolved,
            is_coupled=False,
            is_outer_session=False,
            budgets=task_state.TaskBudgets(),
            own_usage=res_usage,
            combined_usage=res_usage,
            effective_elapsed_seconds=own_elapsed,
        )
        empty_usage = TokenUsage()
        res_split = spend_mod.OversightSpendBreakdown(
            outer_session_name=None,
            outer_total_usage=empty_usage,
            worker_usage=empty_usage,
            oversight_usage=empty_usage,
            oversight_by_role=(),
            worker_share_pct=0.0,
            oversight_share_pct=0.0,
            share_basis="usd",
        )
    states = _parse_agent_states_fields(load_agent_states_payload(resolved))
    rev_num, latest_rev, sub_map, exp_res_units = _resolve_task_revision_and_units(
        resolved,
        states.experiment_resource_units,
        always_read_revision=True,
    )
    wf_lines, exp_flag = _read_telemetry_summary(resolved)

    ckpt = spend_mod.read_checkpoint_json(resolved)
    snap_skills = load_snapshotted_session_skills(resolved)
    snap_kbs = load_snapshotted_session_knowledge(resolved)
    kb_store = KnowledgeStore(resolved, package_roots=tuple(k.directory for k in snap_kbs))
    custom_shared = tuple(
        rel
        for rel in sorted(list_non_ephemeral_shared_files(resolved / SHARED_DIR_NAME))
        if rel not in _STANDARD_SHARED_DOC_NAMES and not rel.startswith("workgroups/")
    )
    return SessionTelemetryContext(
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
        uses_experimenter=_infer_uses_experimenter(
            resolved, res_items, exp_flag, sub_map, states.agent_states
        ),
        workflow_summary_lines=wf_lines,
        agent_states=states.agent_states,
        hardware_leases=states.hardware_leases,
        ordered_queued_experiments=states.ordered_queued,
        experiment_resource_units=exp_res_units,
        free_experiment_units=states.free_experiment_units,
        last_hardware_busy_epoch=states.last_hardware_busy_epoch,
        last_hardware_busy_elapsed=states.last_hardware_busy_elapsed,
        own_elapsed_seconds=own_elapsed,
        session_skills_dir=(
            (session_skills_root(resolved) / "skills").resolve() if snap_skills else None
        ),
        session_skill_slugs=tuple(s.slug for s in snap_skills),
        session_knowledge_dir=(
            session_knowledge_snapshots_root(resolved).resolve() if snap_kbs else None
        ),
        session_knowledge_slugs=tuple(kb.slug for kb in snap_kbs),
        session_knowledge_articles_count=len(kb_store.list_session()),
        available_knowledge_articles_count=len(kb_store.list_all()),
        auth_required_harnesses=states.auth_required_harnesses,
        custom_shared_artifacts=custom_shared,
        exploration_policy=task_state.resolve_exploration_cadence_policy(
            resolved, revision_payload=latest_rev, revision_number=rev_num, checkpoint_data=ckpt
        ),
        experiment_blocker=exp_blocker,
        quota_notices=states.quota_notices,
        deterministic_fault_reason=states.deterministic_fault_reason,
        deterministic_contract_active=states.deterministic_contract_active,
        pool_read_error=pool_read_error,
        execution_efficiency=pool_mod.summarize_execution_efficiency(res_items),
    )


def compute_session_team_queueing(
    ctx: SessionTelemetryContext,
    *,
    queue_backlog: EvaluationQueueSnapshot | None = None,
    cum_hw_util_pct: float | None = None,
) -> TeamQueueingSnapshot:
    """Project `ctx` into one read-only `TeamQueueingSnapshot` without re-reading SQLite.

    Called by `collect_session_telemetry_metrics` and `status_header` renderers so metrics
    and Screen-1 pipeline ledgers share a single pass over `activity.jsonl` and consistent
    cumulative hardware utilization.
    """
    q_snap = queue_backlog or summarize_evaluation_queue_backlog(ctx)
    resolved_cum_hw_pct = (
        _compute_cumulative_hardware_busy_pct(
            hardware_leases=ctx.hardware_leases,
            total_units=q_snap.total_units,
            elapsed_seconds=float(
                ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0
            ),
            experiment_unit_seconds=float(ctx.usage.experiment_unit_seconds or 0),
        )[0]
        if cum_hw_util_pct is None
        else float(cum_hw_util_pct)
    )
    elapsed_seconds = ctx.effective_elapsed_seconds
    return compute_team_queueing_snapshot(
        session_dir=ctx.session_dir,
        items=ctx.items,
        usage=ctx.usage,
        agent_states=ctx.agent_states,
        task_submission=ctx.task_submission,
        checkpoint_data=ctx.checkpoint_data,
        hardware_leases=ctx.hardware_leases,
        q_stats=q_snap.to_queue_stats_mapping(),
        elapsed_seconds=elapsed_seconds,
        uses_eval_pool=ctx.uses_eval_pool,
        cum_hw_util_pct=resolved_cum_hw_pct,
        deterministic_fault_reason=q_snap.det_fault_text,
        deterministic_contract_active=q_snap.has_det_contract,
    )


def resolve_deterministic_fault_reason(
    *,
    states_payload: Mapping[str, object] | None = None,
    det_fault_from_states: str | None = None,
    checkpoint_data: Mapping[str, object] | None = None,
) -> str:
    """Resolve `deterministic_fault_reason` from one single source (`agent_states.json` -> checkpoint)."""
    if det_fault_from_states is not None:
        return det_fault_from_states.strip()
    if isinstance(states_payload, Mapping) and "deterministic_fault_reason" in states_payload:
        raw = states_payload.get("deterministic_fault_reason")
        return raw.strip() if isinstance(raw, str) else ""
    det_sched = (
        checkpoint_data.get("deterministic_scheduler")
        if isinstance(checkpoint_data, Mapping)
        else None
    )
    if isinstance(det_sched, Mapping):
        return str(det_sched.get("fault_reason") or "").strip()
    return ""


def resolve_network_reachability(
    ctx: SessionTelemetryContext,
    *,
    network_reachability: str | None = None,
) -> str:
    """Resolve effective network reachability from explicit override, env var, or checkpoint.

    Called by `collect_session_telemetry_metrics` and `status_header` renderers so blind and
    full headers share one single-source resolution rule. Pure read-only lookup.
    """
    return (
        network_reachability
        or os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
        or str(ctx.checkpoint_data.get("network_reachability") or "").strip()
        or "unknown"
    )


def summarize_cache_corpus(
    ctx: SessionTelemetryContext,
    *,
    now_epoch: float | None = None,
) -> CacheCorpusSnapshot:
    """Scan session-scoped `cache/literature/` and `cache/repos/` once for counts, recency, and names.

    Called by `collect_session_telemetry_metrics` and `status_header` renderers so corpus counts,
    recency timestamps, and per-node grounding lookups share a single filesystem pass.
    Pure read-only inspection with zero disk writes.
    """
    lit_dir, repos_dir = resolve_cache_subdirs(ctx.session_dir)
    lit_entries, repo_entries = list_cached_corpus_entries(
        literature_dir=lit_dir,
        repos_dir=repos_dir,
        session_dir=ctx.session_dir,
    )
    stubs_n = len(list_cached_literature_stubs(lit_dir, session_dir=ctx.session_dir))
    mtimes: list[float] = []
    entry_names: set[str] = set()
    for entry in (*lit_entries, *repo_entries):
        entry_names.add(entry.name.lower())
        with suppress(OSError):
            mtimes.append(entry.stat().st_mtime)
    for root in (lit_dir, repos_dir):
        if root.is_dir():
            for child in _safe_iterdir(root):
                if not child.name.startswith("."):
                    entry_names.add(child.name.lower())
    added_n = 0
    newest_age_s: int | None = None
    if mtimes:
        now_ep = time.time() if now_epoch is None else now_epoch
        cur_el = max(
            0.0, float(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0)
        )
        birth_ep = now_ep - cur_el - 60.0
        rev_file = ctx.session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
        if rev_file.is_file():
            with suppress(OSError):
                birth_ep = min(birth_ep, rev_file.stat().st_mtime - 5.0)
        added_n = sum(1 for mt in mtimes if mt >= birth_ep)
        newest_age_s = max(0, round(now_ep - max(mtimes)))
    return CacheCorpusSnapshot(
        fulltext_papers=len(lit_entries),
        literature_stubs=stubs_n,
        external_repos=len(repo_entries),
        added_in_session=added_n,
        newest_entry_age_seconds=newest_age_s,
        entry_names_lower=frozenset(entry_names),
    )


def collect_session_telemetry_metrics(
    session_directory: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    network_reachability: str | None = None,
    items: Sequence[ExplorationItem] | None = None,
    context: SessionTelemetryContext | None = None,
    full_eval_p50: float | Literal[_Unset.TOKEN] | None = _UNSET,
    queue_backlog: EvaluationQueueSnapshot | None = None,
    team_queueing: TeamQueueingSnapshot | None = None,
    cache_corpus: CacheCorpusSnapshot | None = None,
) -> dict[str, int | float | str]:
    """Collect deterministic physical pacing, corpus cache, and spend-split telemetry metrics.

    Called by `sidecar-watchdog`, `rsi-default`, and `status_header` renderers.
    Returns a flat numeric/string dictionary suitable for checkpoint diffing and pacing
    calculations without writing to disk. Reuses `context`, `full_eval_p50` (only when
    explicitly passed), `queue_backlog`, `team_queueing`, and `cache_corpus` when precomputed
    by the caller to avoid redundant SQLite, queue, corpus, or `activity.jsonl` scans.
    """
    ctx = context or load_session_telemetry_context(session_directory, items=items)
    resolved_full_p50 = (
        summarize_full_evaluation_durations(ctx.items, active_seconds=ctx.usage.active_seconds)[0]
        if isinstance(full_eval_p50, _Unset)
        else full_eval_p50
    )
    elapsed = int(ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0)
    t_budget = ctx.eff_budget.budgets.time_budget
    corpus = cache_corpus or summarize_cache_corpus(ctx)
    papers_n = corpus.fulltext_papers
    repos_n = corpus.external_repos
    stubs_n = corpus.literature_stubs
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
    net_state = resolve_network_reachability(ctx, network_reachability=network_reachability)
    sp = ctx.spend_split
    settled_n = len(ctx.settled_candidates)
    exec_eff = ctx.execution_efficiency
    wf_name, session_ext_refs = spend_mod.resolve_session_workflow_and_external_refs(
        ctx.session_dir, checkpoint_data=ctx.checkpoint_data
    )
    cand_total, ext_grounded, closed_streak = pool_mod.summarize_research_grounding(
        ctx.items,
        session_external_refs=session_ext_refs,
        no_external_benchmarks=task_state.read_no_external_benchmarks_confirmed(ctx.session_dir),
        workflow_name=wf_name,
        authorized_roots=task_state.read_authorized_public_ref_roots(ctx.session_dir),
    )
    q_snap = queue_backlog or summarize_evaluation_queue_backlog(ctx)
    precomputed_cum_busy = (
        team_queueing.cumulative_hardware_utilization_pct if team_queueing is not None else None
    )
    io_ledger = _compute_structural_io_ledger(
        ctx,
        queue_backlog=q_snap,
        pulses=pulses,
        cand_total=cand_total,
        ext_grounded=ext_grounded,
        precomputed_cum_hw_busy_pct=precomputed_cum_busy,
    )
    queueing = team_queueing or compute_session_team_queueing(
        ctx,
        queue_backlog=q_snap,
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
        "exploring_nodes": q_snap.exploring_nodes,
        "queued_for_experiment_nodes": q_snap.queued_nodes,
        "non_deferred_queued_nodes": q_snap.non_deferred_queued_nodes,
        "tier1_screen_verified_full_queued_nodes": q_snap.tier1_queued_nodes,
        "experimenting_nodes": q_snap.experimenting_nodes,
        "experiment_resource_units": q_snap.total_units,
        "free_experiment_units": q_snap.free_units,
        "oldest_queued_wait_seconds": q_snap.oldest_wait_seconds,
        "idle_units_with_queue_seconds": q_snap.idle_gap_seconds,
        "stalled_queue_seconds": q_snap.stalled_queue_seconds,
        "interrupted_leases": q_snap.interrupted_lease_count,
        "deterministic_fault_reason": q_snap.det_fault_text,
        "idle_hardware_empty_queue_seconds": q_snap.idle_empty_queue_seconds,
        "estimated_queue_drain_seconds": q_snap.estimated_drain_seconds,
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
        "full_eval_node_duration_p50_sec": (
            resolved_full_p50 if resolved_full_p50 is not None else 0.0
        ),
        "pace_settled_per_min": (
            round(settled_n / max(elapsed / 60.0, 1.0), 3) if elapsed > 0 else 0.0
        ),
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


def collect_watchdog_poll_metrics(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem],
    states_payload: Mapping[str, object] | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    companion_session_directory: Path | None = None,
    check_disk: bool = True,
    cached_disk_status: tuple[float, str] | None = None,
) -> tuple[dict[str, int | float | str], float | None]:
    """Collect the lean Priority-0 circuit-breaker and pacing metrics needed by `wakeup_monitor`.

    Reuses pre-loaded `(items, states_payload, usage)` in a single pass, skipping corpus cache
    walks, `KnowledgeStore` index parsing, `shared/` scans, `activity.jsonl` re-parsing, retired
    workspace diffing, and seat-rotation harness scans. Returns `(metrics_dict, cost_budget_usd)`.
    """
    resolved = session_directory.expanduser().resolve()
    res_items = tuple(items)
    settled = tuple(
        it
        for it in res_items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    )
    res_usage = usage or spend_mod.collect_richer_session_usage(resolved, items=res_items)
    eff_budget = spend_mod.resolve_effective_session_budget_and_usage(
        resolved,
        own_usage=res_usage,
        active_seconds=active_seconds,
        companion_session_directory=companion_session_directory,
    )
    sp = spend_mod.compute_oversight_spend_breakdown(
        resolved,
        res_usage,
        companion_session_directory=companion_session_directory,
        effective_budget=eff_budget,
    )
    own_elapsed = (
        max(0.0, float(active_seconds))
        if active_seconds is not None
        else float(
            res_usage.active_seconds or spend_mod.read_persisted_elapsed_seconds(resolved) or 0.0
        )
    )
    payload = states_payload if states_payload is not None else load_agent_states_payload(resolved)
    states = _parse_agent_states_fields(payload)
    _, _, sub_map, exp_res_units = _resolve_task_revision_and_units(
        resolved,
        states.experiment_resource_units,
        always_read_revision=not states.agent_states,
    )
    _, exp_flag = _read_telemetry_summary(resolved)
    uses_eval_pool = _infer_uses_experimenter(
        resolved, res_items, exp_flag, sub_map, states.agent_states
    )
    fallback_ckpt = (
        spend_mod.read_checkpoint_json(resolved)
        if states.deterministic_fault_reason is None
        else None
    )
    q_snap = _compute_evaluation_queue_snapshot(
        items=res_items,
        hardware_leases=states.hardware_leases,
        ordered_queued_experiments=states.ordered_queued,
        experiment_resource_units=exp_res_units,
        free_experiment_units=states.free_experiment_units,
        agent_states=states.agent_states,
        last_hardware_busy_epoch=states.last_hardware_busy_epoch,
        last_hardware_busy_elapsed=states.last_hardware_busy_elapsed,
        own_elapsed_seconds=(
            own_elapsed if own_elapsed > 0.0 else float(res_usage.active_seconds or 0.0)
        ),
        checkpoint_data=fallback_ckpt,
        det_fault_from_states=states.deterministic_fault_reason,
        det_contract_from_states=states.deterministic_contract_active,
    )
    _, hw_idle_pct = _compute_cumulative_hardware_busy_pct(
        hardware_leases=states.hardware_leases,
        total_units=q_snap.total_units,
        elapsed_seconds=float(
            eff_budget.effective_elapsed_seconds or res_usage.active_seconds or 0.0
        ),
        experiment_unit_seconds=float(res_usage.experiment_unit_seconds or 0),
    )
    _, _, _, off_share_pct = _compute_in_off_node_spend(res_usage)
    formal_evals = _count_formal_evaluations(res_items)
    resolved_full_p50 = summarize_full_evaluation_durations(
        res_items, active_seconds=res_usage.active_seconds
    )[0]
    durs = [
        d
        for it in settled
        if (d := it.node_duration_seconds(res_usage.active_seconds)) is not None and d >= 0
    ]
    eval_durs = [
        float(exp_s)
        for it in res_items
        if it.reused_from is None and (exp_s := it.total_experiment_seconds()) > 0
    ]
    elapsed = int(eff_budget.effective_elapsed_seconds or res_usage.active_seconds or 0)
    t_budget = eff_budget.budgets.time_budget
    if check_disk or cached_disk_status is None:
        disk_status = inspect_workspace_disk_waterline(resolved)
        disk_free_gib = disk_status.free_gib if disk_status is not None else -1.0
        disk_waterline = disk_status.severity if disk_status is not None else "ok"
    else:
        disk_free_gib, disk_waterline = cached_disk_status

    metrics: dict[str, int | float | str] = {
        "elapsed_seconds": elapsed,
        "own_elapsed_seconds": int(own_elapsed),
        "disk_free_gib": disk_free_gib,
        "disk_waterline": disk_waterline,
        "uses_eval_pool": 1 if uses_eval_pool else 0,
        "non_deferred_queued_nodes": q_snap.non_deferred_queued_nodes,
        "tier1_screen_verified_full_queued_nodes": q_snap.tier1_queued_nodes,
        "experimenting_nodes": q_snap.experimenting_nodes,
        "experiment_resource_units": q_snap.total_units,
        "free_experiment_units": q_snap.free_units,
        "oldest_queued_wait_seconds": q_snap.oldest_wait_seconds,
        "idle_units_with_queue_seconds": q_snap.idle_gap_seconds,
        "stalled_queue_seconds": q_snap.stalled_queue_seconds,
        "interrupted_leases": q_snap.interrupted_lease_count,
        "deterministic_fault_reason": q_snap.det_fault_text,
        "idle_hardware_empty_queue_seconds": q_snap.idle_empty_queue_seconds,
        "eval_duration_p50_sec": round(float(median(eval_durs)), 1) if eval_durs else 0.0,
        "node_duration_p50_sec": round(float(median(durs)), 1) if durs else 0.0,
        "full_eval_node_duration_p50_sec": (
            resolved_full_p50 if resolved_full_p50 is not None else 0.0
        ),
        "total_tokens": res_usage.total.total_tokens,
        "total_cost_usd": round(res_usage.total.cost_usd, 4),
        "combined_tokens": eff_budget.combined_usage.total.total_tokens,
        "time_budget_seconds": float(t_budget) if t_budget is not None else 0.0,
        "is_coupled_rsi": 1 if eff_budget.is_coupled else 0,
        "worker_share_pct": round(sp.worker_share_pct, 2),
        "oversight_cost_usd": round(sp.oversight_usage.cost_usd, 4),
        "oversight_share_pct": round(sp.oversight_share_pct, 2),
        "knowledge_share_pct": round(sp.knowledge_share_pct, 2),
        "formal_evaluations": formal_evals,
        "off_node_spend_share_pct": off_share_pct,
        "eval_hardware_idle_pct": hw_idle_pct,
    }
    return metrics, eff_budget.budgets.cost_budget


def summarize_idle_eval_units(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem],
    states_payload: Mapping[str, object] | None = None,
    foundation_ready: bool = True,
) -> tuple[int, int]:
    """Return `(free_units, total_units)` when `foundation_ready` and queue is empty without usage scans."""
    if not foundation_ready:
        return (0, 0)
    resolved = session_directory.expanduser().resolve()
    payload = states_payload if states_payload is not None else load_agent_states_payload(resolved)
    states = _parse_agent_states_fields(payload)
    _, _, _, exp_res_units = _resolve_task_revision_and_units(
        resolved,
        states.experiment_resource_units,
        always_read_revision=False,
    )
    q_snap = _compute_evaluation_queue_snapshot(
        items=items,
        hardware_leases=states.hardware_leases,
        ordered_queued_experiments=states.ordered_queued,
        experiment_resource_units=exp_res_units,
        free_experiment_units=states.free_experiment_units,
        agent_states=states.agent_states,
    )
    if q_snap.total_units <= 0 or q_snap.free_units <= 0 or q_snap.non_deferred_queued_nodes > 0:
        return (0, 0)
    return (q_snap.free_units, q_snap.total_units)


def summarize_evaluation_queue_backlog(
    ctx: SessionTelemetryContext,
    *,
    now_epoch: float | None = None,
) -> EvaluationQueueSnapshot:
    """Compute evaluation-queue depth, wait age, idle-unit gaps, and drain estimate in one pass.

    Called by `collect_session_telemetry_metrics` and `status_header` pipeline formatters.
    Pure computation over `ctx` with zero disk writes or mutations; falls back cleanly to
    `own_elapsed_seconds` when wall-clock timestamps are absent.
    """
    own_elapsed = (
        ctx.own_elapsed_seconds
        if ctx.own_elapsed_seconds > 0.0
        else float(ctx.usage.active_seconds or 0.0)
    )
    return _compute_evaluation_queue_snapshot(
        items=ctx.items,
        hardware_leases=ctx.hardware_leases,
        ordered_queued_experiments=ctx.ordered_queued_experiments,
        experiment_resource_units=ctx.experiment_resource_units,
        free_experiment_units=ctx.free_experiment_units,
        agent_states=ctx.agent_states,
        last_hardware_busy_epoch=ctx.last_hardware_busy_epoch,
        last_hardware_busy_elapsed=ctx.last_hardware_busy_elapsed,
        own_elapsed_seconds=own_elapsed,
        checkpoint_data=ctx.checkpoint_data,
        det_fault_from_states=ctx.deterministic_fault_reason,
        det_contract_from_states=ctx.deterministic_contract_active,
        now_epoch=now_epoch,
    )


def _compute_evaluation_queue_snapshot(
    *,
    items: Sequence[ExplorationItem],
    hardware_leases: Sequence[Mapping[str, object]],
    ordered_queued_experiments: Sequence[Mapping[str, object]],
    experiment_resource_units: int,
    free_experiment_units: int | None,
    agent_states: Mapping[str, Mapping[str, object]] | None = None,
    last_hardware_busy_epoch: float | None = None,
    last_hardware_busy_elapsed: float | None = None,
    own_elapsed_seconds: float = 0.0,
    checkpoint_data: Mapping[str, object] | None = None,
    det_fault_from_states: str | None = None,
    det_contract_from_states: bool | None = None,
    now_epoch: float | None = None,
) -> EvaluationQueueSnapshot:
    """Single-owner queue depth, hardware unit occupancy, and idle-gap calculator."""
    now = time.time() if now_epoch is None else now_epoch
    standby_lease_ids = {
        iid
        for row in hardware_leases
        if bool(row.get("co_lease_standby")) and (iid := str(row.get("item_id") or "").strip())
    }
    interrupted_lease_ids = {
        iid
        for row in hardware_leases
        if bool(row.get("interrupted")) and (iid := str(row.get("item_id") or "").strip())
    }
    exploring_n = 0
    experimenting_ids: list[str] = []
    standby_wave_ids: list[str] = []
    queued_by_id: dict[str, ExplorationItem] = {}
    rec_secs: list[int] = []
    for it in items:
        if (
            it.reused_from is None
            and it.experiment_duration_seconds
            and it.experiment_duration_seconds > 0
        ):
            rec_secs.append(int(it.experiment_duration_seconds))
        if it.status == "exploring":
            exploring_n += 1
        elif it.exploration_id and it.status == "experimenting":
            if it.exploration_id in interrupted_lease_ids:
                continue
            (
                standby_wave_ids if it.exploration_id in standby_lease_ids else experimenting_ids
            ).append(it.exploration_id)
        elif it.exploration_id and it.status == "queued_for_experiment":
            queued_by_id[it.exploration_id] = it

    leased_units = {
        str(u).strip()
        for row in hardware_leases
        if isinstance(raw_u := row.get("units"), list)
        for u in raw_u
        if str(u).strip()
    }
    active_leased_units = {
        str(u).strip()
        for row in hardware_leases
        if not bool(row.get("interrupted"))
        and not bool(row.get("co_lease_standby"))
        and isinstance(raw_u := row.get("units"), list)
        for u in raw_u
        if str(u).strip()
    }
    interrupted_lease_count = sum(1 for row in hardware_leases if bool(row.get("interrupted")))
    total_units = max(experiment_resource_units, len(leased_units))
    free_units = (
        min(total_units, free_experiment_units)
        if free_experiment_units is not None and total_units > 0
        else max(0, total_units - len(leased_units))
    )

    queue_rows: list[QueuedExperimentRow] = []
    seen_q: set[str] = set()
    for row in ordered_queued_experiments:
        qid = str(row.get("item_id") or "").strip()
        if not qid or qid not in queued_by_id or qid in seen_q:
            continue
        seen_q.add(qid)
        q_it = queued_by_id[qid]
        mode = str(row.get("evaluation_mode") or "full").strip() or "full"
        tier = str(row.get("tier") or _infer_queued_item_tier(q_it, mode)).strip()
        req_u = max(1, _coerce_int(row.get("required_units")) or int(q_it.required_units))
        q_el = row.get("queued_at_elapsed")
        qat = row.get("queued_at_epoch")
        if (
            own_elapsed_seconds > 0.0
            and isinstance(q_el, int | float)
            and not isinstance(q_el, bool)
            and float(q_el) >= 0.0
        ):
            wait_s: int | None = max(0, round(own_elapsed_seconds - float(q_el)))
        elif isinstance(qat, int | float) and not isinstance(qat, bool) and float(qat) > 0.0:
            wait_s = max(0, round(now - float(qat)))
        else:
            wait_s = None
        queue_rows.append(
            QueuedExperimentRow(
                item_id=qid,
                tier=tier,
                evaluation_mode=mode,
                required_units=req_u,
                deferred=bool(row.get("deferred")),
                wait_seconds=wait_s,
            )
        )
    for qid, q_it in queued_by_id.items():
        if qid not in seen_q:
            wait_s = (
                max(0, round(own_elapsed_seconds - float(q_it.started_at_seconds)))
                if q_it.started_at_seconds is not None
                and own_elapsed_seconds >= float(q_it.started_at_seconds)
                else None
            )
            queue_rows.append(
                QueuedExperimentRow(
                    item_id=qid,
                    tier=_infer_queued_item_tier(q_it, "full"),
                    evaluation_mode="full",
                    required_units=max(1, int(q_it.required_units)),
                    deferred=False,
                    wait_seconds=wait_s,
                )
            )

    non_def = [r for r in queue_rows if not r.deferred]
    fit_non_def = [r for r in non_def if r.required_units <= free_units] if free_units > 0 else []
    oldest_wait_s: int | None = max(
        (r.wait_seconds for r in non_def if r.wait_seconds is not None),
        default=None,
    )
    oldest_fit_s: int | None = max(
        (r.wait_seconds for r in fit_non_def if r.wait_seconds is not None),
        default=None,
    )

    since_last_busy_s: int | None = None
    if last_hardware_busy_elapsed is not None:
        since_last_busy_s = max(0, round(own_elapsed_seconds - last_hardware_busy_elapsed))
    elif last_hardware_busy_epoch is not None:
        since_last_busy_s = max(0, round(now - last_hardware_busy_epoch))

    idle_gap_s = 0
    stalled_queue_s = 0
    idle_empty_q_s = 0
    if non_def and not active_leased_units and not experimenting_ids:
        if since_last_busy_s is not None and oldest_wait_s is not None:
            stalled_queue_s = min(since_last_busy_s, oldest_wait_s)
        elif oldest_wait_s is not None:
            stalled_queue_s = oldest_wait_s
        elif since_last_busy_s is not None:
            stalled_queue_s = since_last_busy_s
    if fit_non_def and free_units > 0 and not active_leased_units and not experimenting_ids:
        if since_last_busy_s is not None and oldest_fit_s is not None:
            idle_gap_s = min(since_last_busy_s, oldest_fit_s)
        elif oldest_fit_s is not None:
            idle_gap_s = oldest_fit_s
        elif since_last_busy_s is not None:
            idle_gap_s = since_last_busy_s
    elif (
        not non_def
        and total_units > 0
        and free_units > 0
        and not active_leased_units
        and not experimenting_ids
    ):
        if since_last_busy_s is not None:
            idle_empty_q_s = since_last_busy_s
        else:
            own_measured_ends = [
                float(it.completed_at_seconds)
                for it in items
                if it.reused_from is None
                and it.completed_at_seconds is not None
                and (it.measurements or it.prior_stage_evaluations)
            ]
            if own_measured_ends:
                idle_empty_q_s = max(0, round(own_elapsed_seconds - max(own_measured_ends)))
            else:
                idle_empty_q_s = max(0, round(own_elapsed_seconds))

    per_run_s = round(float(median(rec_secs[-6:]))) if rec_secs else 180
    exp_seats = max(
        1,
        sum(
            1
            for e in (agent_states or {}).values()
            if e.get("role") == "Experimenter" and e.get("state") not in ("retired", "failed")
        ),
    )
    est_drain_s = round(len(non_def) * per_run_s / exp_seats) if non_def else 0
    det_sched = (
        checkpoint_data.get("deterministic_scheduler")
        if isinstance(checkpoint_data, Mapping)
        else None
    )
    det_fault_txt = resolve_deterministic_fault_reason(
        det_fault_from_states=det_fault_from_states,
        checkpoint_data=checkpoint_data,
    )
    has_det_contract = (
        det_contract_from_states
        if det_contract_from_states is not None
        else (
            isinstance(det_sched.get("contract"), Mapping)
            if isinstance(det_sched, Mapping)
            else False
        )
    )
    return EvaluationQueueSnapshot(
        exploring_nodes=exploring_n,
        queued_nodes=len(queue_rows),
        non_deferred_queued_nodes=len(non_def),
        tier1_queued_nodes=sum(1 for r in non_def if r.tier == "screen_verified_full"),
        experimenting_nodes=len(experimenting_ids),
        total_units=total_units,
        free_units=free_units,
        oldest_wait_seconds=oldest_wait_s or 0,
        idle_gap_seconds=idle_gap_s,
        idle_empty_queue_seconds=idle_empty_q_s,
        estimated_drain_seconds=est_drain_s,
        queue_rows=tuple(queue_rows),
        experimenting_ids=tuple(experimenting_ids),
        standby_wave_ids=tuple(standby_wave_ids),
        fit_non_deferred_count=len(fit_non_def),
        stalled_queue_seconds=stalled_queue_s,
        interrupted_lease_count=interrupted_lease_count,
        det_fault_text=det_fault_txt,
        has_det_contract=has_det_contract,
    )


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float | None = None,
    limit: int = 5,
) -> tuple[float | None, str]:
    """Return `(median_full_node_seconds, prose_summary)` for settled nodes with valid canonical runs.

    Called by `collect_session_telemetry_metrics`, `explorer_driver`, `rsi-default`, and
    `sidecar-knowledge-live` to size proportional pacing and horizon expectations.
    Pure computation over `items` with zero side effects.
    """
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
    """Persist workflow-authored objective progress bullets to `runtime/workflow/telemetry_summary.json`.

    Called by `LeadCheckerPoolWorkflow` and `forersi-maintain` after stage settlements.
    Writes a private JSON summary atomically under `session_dir/runtime/workflow/` and returns its path.
    """
    rt, wf = WorkflowConfig.RUNTIME_DIR_NAME, WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    target = session_dir.expanduser().resolve() / rt / wf / _WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    payload = {
        "lines": [ln.strip() for ln in lines if isinstance(ln, str) and ln.strip()],
        "uses_experimenter": uses_experimenter,
    }
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return target


def resolve_cache_subdirs(session_dir: Path) -> tuple[Path, Path]:
    """Resolve `(cache/literature, cache/repos)` from `workflow.json` or standard project layout.

    Called by telemetry collectors, frontier analysis, knowledge sidecars, handoff registers,
    and TUI sidecar graphs. Pure read-only path resolution with zero disk creation.
    """
    roots = [
        session_dir,
        *([session_dir.parent.parent] if session_dir.parent.name == "subworkflows" else []),
    ]
    for root_dir in roots:
        rec = read_json_object(
            root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        if (
            rec is not None
            and isinstance(saved := rec.get("cache_dir"), str)
            and saved.strip()
            and (expanded_cache := safe_expanduser(saved.strip())) is not None
        ):
            croot = expanded_cache.resolve()
            return croot / "literature", croot / "repos"
    sibling = session_dir.parent.parent / "cache"
    for cand in (sibling, session_dir.parent / "cache", session_dir / "cache"):
        if cand.is_dir():
            return cand / "literature", cand / "repos"
    return sibling / "literature", sibling / "repos"


def sample_session_pulses(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
) -> tuple[MemberInFlightPulse, ...]:
    """Sample live member transcript pulses through the single module-scoped cursor monitor.

    Called by `status_header` renderers when the caller did not supply pre-sampled pulses.
    Pure read-only inspection over saved transcripts and workspaces; advances only in-memory seek offsets.
    """
    return _OWNER_READ_MONITOR.sample_session(session_dir, items=items)


def inspect_member_read_cursor(
    ctx: SessionTelemetryContext, member_key: str
) -> TranscriptIncrementalCursor | None:
    """Advance and return the incremental transcript read cursor for `member_key` if available.

    Called by structural I/O accounting and genuine-grounding proof rendering.
    Pure read-only transcript inspection; returns `None` when no transcript file exists on disk.
    """
    if not (clean_key := member_key.strip()):
        return None
    entry = ctx.agent_states.get(clean_key)
    tx_path = resolve_live_transcript_path(
        ctx.session_dir, clean_key, entry.get("transcript_path") if entry is not None else None
    )
    return _OWNER_CURSOR_STORE.advance(tx_path) if tx_path is not None else None


# ------------------------------------------------------------------
# Internal structural I/O accounting and metadata inference helpers
# ------------------------------------------------------------------


def _read_lightweight_active_seconds(
    session_dir: Path,
    *,
    explicit_seconds: float | None = None,
) -> float | None:
    """Resolve persisted active seconds from `explicit_seconds`, `elapsed.json`, or `usage.json` with zero transcript scans."""
    if explicit_seconds is not None:
        return max(0.0, float(explicit_seconds))
    persisted = spend_mod.read_persisted_elapsed_seconds(session_dir)
    if persisted > 0.0:
        return persisted
    saved = read_saved_session_usage(session_dir)
    if saved is not None and saved.active_seconds is not None and saved.active_seconds > 0.0:
        return float(saved.active_seconds)
    return None


def _resolve_task_revision_and_units(
    resolved: Path,
    exp_res_units: int,
    *,
    always_read_revision: bool,
) -> tuple[int, Mapping[str, object] | None, Mapping[str, object] | None, int]:
    """Read the latest task revision when needed and fall back to declared `experiment_resources`."""
    if not always_read_revision and exp_res_units > 0:
        return 0, None, None, exp_res_units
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
        and isinstance(units := er.get("units"), Mapping)
    ):
        exp_res_units = len(units)
    return rev_num, latest_rev, sub_map, exp_res_units


def _read_telemetry_summary(resolved: Path) -> tuple[tuple[str, ...], bool | None]:
    """Read optional workflow-authored summary lines and `uses_experimenter` flag."""
    sum_file = (
        resolved
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / _WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    )
    sobj = read_json_object(sum_file)
    if sobj is None:
        return (), None
    wf_lines = (
        tuple(ln.strip() for ln in rl if isinstance(ln, str) and ln.strip())
        if isinstance(rl := sobj.get("lines"), list)
        else ()
    )
    exp_flag = ue if isinstance(ue := sobj.get("uses_experimenter"), bool) else None
    return wf_lines, exp_flag


def _sum_active_lease_unit_seconds(
    hardware_leases: Sequence[Mapping[str, object]],
    *,
    now_epoch: float,
    cap_seconds: float | None = None,
) -> tuple[float, bool]:
    """Sum active non-standby, non-interrupted lease unit-seconds and report whether any lease is live."""
    live_unit_secs = 0.0
    has_live_lease = False
    for lrow in hardware_leases:
        if bool(lrow.get("co_lease_standby")) or bool(lrow.get("interrupted")):
            continue
        has_live_lease = True
        u_cnt = len(raw_u) if isinstance(raw_u := lrow.get("units"), list) and raw_u else 1
        st_ep = lrow.get("started_at_epoch")
        if (
            isinstance(st_ep, int | float)
            and not isinstance(st_ep, bool)
            and 0.0 < float(st_ep) < now_epoch
        ):
            dur = now_epoch - float(st_ep)
            live_unit_secs += (min(dur, cap_seconds) if cap_seconds is not None else dur) * u_cnt
    return live_unit_secs, has_live_lease


def _compute_cumulative_hardware_busy_pct(
    *,
    hardware_leases: Sequence[Mapping[str, object]],
    total_units: int,
    elapsed_seconds: float,
    experiment_unit_seconds: float,
) -> tuple[float, float]:
    """Return `(busy_pct, idle_pct)` across completed unit-seconds plus live active leases."""
    clamped_units = max(0, total_units)
    elapsed_f = max(0.0, float(elapsed_seconds))
    live_unit_secs, _ = _sum_active_lease_unit_seconds(hardware_leases, now_epoch=time.time())
    total_unit_secs = float(experiment_unit_seconds) + live_unit_secs
    if clamped_units > 0 and elapsed_f >= 1.0:
        hw_busy_pct = min(100.0, round(total_unit_secs / (elapsed_f * clamped_units) * 100.0, 1))
        return hw_busy_pct, round(max(0.0, 100.0 - hw_busy_pct), 1)
    return 0.0, (100.0 if clamped_units > 0 else 0.0)


def _compute_recent_rolling_window_ledger(
    ctx: SessionTelemetryContext,
    queue_backlog: EvaluationQueueSnapshot,
    *,
    zero_diff_retired_ids: set[str],
    cum_hw_busy_pct: float,
    cum_hw_idle_pct: float,
) -> dict[str, int | float]:
    """Compute smooth rolling recent-window hardware utilization and zero-diff retirement churn."""
    own_elapsed = max(0.0, ctx.effective_elapsed_seconds)
    recent_window_s = (
        min(own_elapsed, 1800.0 * own_elapsed / (own_elapsed + 1800.0))
        if own_elapsed > 0.0
        else 0.0
    )
    window_start = max(0.0, own_elapsed - recent_window_s)
    total_units = max(0, queue_backlog.total_units)

    # 1. Recent rolling hardware busy/idle percentage across completed runs and live leases.
    live_unit_secs, has_live_lease = _sum_active_lease_unit_seconds(
        ctx.hardware_leases,
        now_epoch=time.time(),
        cap_seconds=recent_window_s,
    )

    recent_completed_unit_secs = 0.0
    any_hw_item_timestamped = False
    for it in ctx.items:
        if it.reused_from is not None:
            continue
        tot_exp = float(it.total_experiment_seconds())
        if tot_exp <= 0.0:
            continue
        t_end_raw = (
            it.measured_at_seconds
            if it.measured_at_seconds is not None
            else it.completed_at_seconds
        )
        if t_end_raw is None or float(t_end_raw) <= 0.0:
            continue
        any_hw_item_timestamped = True
        t_end = float(t_end_raw)
        t_start = max(0.0, t_end - tot_exp)
        overlap = max(0.0, min(t_end, own_elapsed) - max(t_start, window_start))
        if overlap > 0.0:
            recent_completed_unit_secs += overlap * max(1, int(it.required_units or 1))

    if total_units <= 0 or recent_window_s < 1.0:
        recent_hw_busy_pct = cum_hw_busy_pct
        recent_hw_idle_pct = cum_hw_idle_pct
    elif (
        not has_live_lease
        and ctx.last_hardware_busy_elapsed is not None
        and ctx.last_hardware_busy_elapsed <= window_start
    ) or (
        not has_live_lease
        and (
            queue_backlog.idle_empty_queue_seconds >= recent_window_s
            or queue_backlog.idle_gap_seconds >= recent_window_s
        )
    ):
        recent_hw_busy_pct = 0.0
        recent_hw_idle_pct = 100.0
    elif (
        not has_live_lease
        and not any_hw_item_timestamped
        and float(ctx.usage.experiment_unit_seconds or 0) > 0.0
        and ctx.last_hardware_busy_elapsed is None
    ):
        recent_hw_busy_pct = cum_hw_busy_pct
        recent_hw_idle_pct = cum_hw_idle_pct
    else:
        recent_unit_secs = recent_completed_unit_secs + live_unit_secs
        recent_hw_busy_pct = min(
            100.0,
            round(recent_unit_secs / (recent_window_s * total_units) * 100.0, 1),
        )
        recent_hw_idle_pct = round(max(0.0, 100.0 - recent_hw_busy_pct), 1)

    # 2. Recent rolling settled & zero-diff retired nodes.
    settled_ordered = [
        item
        for _, item in sorted(
            enumerate(ctx.items),
            key=lambda entry: pool_mod.item_settlement_order_key(entry[0], entry[1]),
        )
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired", "rejected")
    ]
    any_settled_timestamped = any(
        it.completed_at_seconds is not None or it.measured_at_seconds is not None
        for it in settled_ordered
    )
    if any_settled_timestamped and recent_window_s > 0.0:
        recent_settled = [
            it
            for it in settled_ordered
            if (
                (
                    ts := it.completed_at_seconds
                    if it.completed_at_seconds is not None
                    else it.measured_at_seconds
                )
                is not None
                and float(ts) >= window_start
            )
        ]
    else:
        slot_tail = max(4, task_state.count_active_or_configured_explorer_slots(ctx.session_dir))
        recent_settled = settled_ordered[-slot_tail:] if settled_ordered else []

    recent_settled_n = len(recent_settled)
    recent_hw_settled_n = sum(
        1
        for it in recent_settled
        if not pool_mod.is_unprobed_draft_retirement(it)
        and not pool_mod.is_zero_hardware_local_retirement(it)
    )
    recent_zd_nodes = 0
    recent_zd_usd = 0.0
    recent_zd_tok = 0
    recent_total_usd = 0.0
    recent_total_tok = 0
    for it in recent_settled:
        eid = (it.exploration_id or "").strip()
        nu = ctx.usage.by_node.get(eid) if eid else None
        node_usd = max(0.0, float(nu.cost_usd)) if nu is not None else 0.0
        node_tok = max(0, int(nu.total_tokens)) if nu is not None else 0
        recent_total_usd += node_usd
        recent_total_tok += node_tok
        if eid in zero_diff_retired_ids:
            recent_zd_nodes += 1
            recent_zd_usd += node_usd
            recent_zd_tok += node_tok

    recent_zd_ratio_pct = (
        round(recent_zd_nodes / recent_settled_n * 100.0, 1) if recent_settled_n > 0 else 0.0
    )
    if recent_total_usd > 0.0:
        recent_zd_spend_pct = round(
            min(recent_total_usd, recent_zd_usd) / recent_total_usd * 100.0, 1
        )
    elif recent_total_tok > 0:
        recent_zd_spend_pct = round(
            min(recent_total_tok, recent_zd_tok) / recent_total_tok * 100.0, 1
        )
    else:
        recent_zd_spend_pct = 0.0

    return {
        "recent_window_seconds": round(recent_window_s),
        "recent_eval_hardware_busy_pct": recent_hw_busy_pct,
        "recent_eval_hardware_idle_pct": recent_hw_idle_pct,
        "recent_settled_nodes": recent_settled_n,
        "recent_hardware_settled_nodes": recent_hw_settled_n,
        "recent_zero_diff_retired_nodes": recent_zd_nodes,
        "recent_zero_diff_retired_ratio_pct": recent_zd_ratio_pct,
        "recent_zero_diff_retired_cost_usd": round(recent_zd_usd, 4),
        "recent_zero_diff_retired_spend_share_pct": recent_zd_spend_pct,
    }


def _parse_agent_states_fields(payload: Mapping[str, object] | None) -> _AgentStatesSnapshot:
    """Extract normalized runtime member, lease, queue, and hardware fields from `agent_states.json`."""
    if payload is None:
        return _AgentStatesSnapshot()
    agent_states: dict[str, Mapping[str, object]] = {}
    hardware_leases = (
        tuple(row for row in hl if isinstance(row, Mapping))
        if isinstance(hl := payload.get("hardware_leases"), list)
        else ()
    )
    ordered_queued = (
        tuple(row for row in oq if isinstance(row, Mapping))
        if isinstance(oq := payload.get("ordered_queued_experiments"), list)
        else ()
    )
    auth_slots: set[str] = (
        {str(h).strip() for h in arh if str(h).strip()}
        if isinstance(arh := payload.get("auth_required_harnesses"), list)
        else set()
    )
    quota_notices = (
        tuple(row for row in qn if isinstance(row, Mapping))
        if isinstance(qn := payload.get("quota_notices"), list)
        else ()
    )
    exp_res_units = (
        max(0, _coerce_int(payload.get("experiment_resource_units")))
        if "experiment_resource_units" in payload
        else 0
    )
    free_exp_units = (
        max(0, raw_free)
        if isinstance(raw_free := payload.get("free_experiment_units"), int)
        and not isinstance(raw_free, bool)
        else None
    )
    last_hw_busy = (
        float(raw_lhb)
        if isinstance(raw_lhb := payload.get("last_hardware_busy_epoch"), int | float)
        and not isinstance(raw_lhb, bool)
        and float(raw_lhb) > 0.0
        else None
    )
    last_hw_busy_elapsed = (
        float(raw_lhbe)
        if isinstance(raw_lhbe := payload.get("last_hardware_busy_elapsed"), int | float)
        and not isinstance(raw_lhbe, bool)
        and float(raw_lhbe) >= 0.0
        else None
    )
    if isinstance(members := payload.get("members"), list):
        for entry in members:
            if isinstance(entry, Mapping):
                if (
                    entry.get("state") == "auth_required"
                    and isinstance(eh := entry.get("harness"), str)
                    and eh.strip()
                ):
                    auth_slots.add(eh.strip())
                if (wg := str(entry.get("workgroup") or "").strip()) and (
                    ag := str(entry.get("agent") or "").strip()
                ):
                    agent_states[f"{wg}/{ag}"] = entry
    det_fault_val: str | None = None
    if "deterministic_fault_reason" in payload:
        raw_df = payload.get("deterministic_fault_reason")
        det_fault_val = raw_df.strip() if isinstance(raw_df, str) else ""
    det_contract_val: bool | None = (
        raw_dc if isinstance(raw_dc := payload.get("deterministic_contract_active"), bool) else None
    )
    return _AgentStatesSnapshot(
        agent_states=agent_states,
        hardware_leases=hardware_leases,
        ordered_queued=ordered_queued,
        experiment_resource_units=exp_res_units,
        free_experiment_units=free_exp_units,
        last_hardware_busy_epoch=last_hw_busy,
        last_hardware_busy_elapsed=last_hw_busy_elapsed,
        auth_required_harnesses=tuple(sorted(auth_slots)),
        quota_notices=quota_notices,
        deterministic_fault_reason=det_fault_val,
        deterministic_contract_active=det_contract_val,
    )


def _compute_in_off_node_spend(usage: SessionUsageSummary) -> tuple[float, float, float, float]:
    """Return `(clamped_in_usd, off_node_usd, in_share_pct, off_share_pct)` for `usage`."""
    in_node_usd = sum(u.cost_usd for eid, u in usage.by_node.items() if eid)
    in_node_tok = sum(u.total_tokens for eid, u in usage.by_node.items() if eid)
    own_usd = max(0.0, float(usage.total.cost_usd))
    own_tok = max(0, int(usage.total.total_tokens))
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
    return clamped_in_usd, off_node_usd, in_share_pct, off_share_pct


def _count_formal_evaluations(items: Sequence[ExplorationItem]) -> int:
    """Count items with recorded formal or prior-stage measurements."""
    return sum(
        1
        for it in items
        if it.prior_stage_evaluations or any(m.value is not None for m in it.measurements)
    )


def _count_trailing_zero_diff_local_retirements(
    ctx: SessionTelemetryContext,
    *,
    zero_diff_retired_ids: Collection[str] | None = None,
) -> int:
    """Count trailing substantive zero-hardware retired nodes with zero workspace code changes (`+0/-0`)."""
    ordered = [
        it
        for _, it in sorted(
            enumerate(ctx.items),
            key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1]),
        )
        if it.exploration_id not in (None, BASELINE_ID)
        and it.reused_from is None
        and it.status in ("mature", "retired")
    ]
    streak = 0
    for it in reversed(ordered):
        if pool_mod.is_unprobed_draft_retirement(it):
            continue
        eid = (it.exploration_id or "").strip()
        if not eid or it.status != "retired" or not pool_mod.is_zero_hardware_local_retirement(it):
            break
        is_zero_diff = (
            eid in zero_diff_retired_ids
            if zero_diff_retired_ids is not None
            else not collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, it)
        )
        if is_zero_diff:
            streak += 1
    return streak


def _compute_structural_io_ledger(
    ctx: SessionTelemetryContext,
    *,
    queue_backlog: EvaluationQueueSnapshot,
    pulses: Sequence[MemberInFlightPulse],
    cand_total: int,
    ext_grounded: int,
    precomputed_cum_hw_busy_pct: float | None = None,
) -> dict[str, int | float]:
    own_usd = max(0.0, float(ctx.usage.total.cost_usd))
    own_tok = max(0, int(ctx.usage.total.total_tokens))
    clamped_in_usd, off_node_usd, in_share_pct, off_share_pct = _compute_in_off_node_spend(
        ctx.usage
    )

    zero_diff_retired_ids: set[str] = set()
    zero_diff_retired_nodes = 0
    zero_diff_retired_usd = 0.0
    zero_diff_retired_tok = 0
    for it in ctx.items:
        eid = (it.exploration_id or "").strip()
        if not eid or eid == BASELINE_ID or it.status != "retired" or it.reused_from is not None:
            continue
        if collect_item_workspace_deltas(ctx.pool, ctx.items_by_id, it):
            continue
        zero_diff_retired_ids.add(eid)
        zero_diff_retired_nodes += 1
        if (nu := ctx.usage.by_node.get(eid)) is not None:
            zero_diff_retired_usd += max(0.0, float(nu.cost_usd))
            zero_diff_retired_tok += max(0, int(nu.total_tokens))
    if own_usd > 0.0:
        zero_diff_retired_share_pct = round(
            min(own_usd, zero_diff_retired_usd) / own_usd * 100.0, 1
        )
    elif own_tok > 0:
        zero_diff_retired_share_pct = round(
            min(own_tok, zero_diff_retired_tok) / own_tok * 100.0, 1
        )
    else:
        zero_diff_retired_share_pct = 0.0

    formal_evals = _count_formal_evaluations(ctx.items)
    if precomputed_cum_hw_busy_pct is not None:
        hw_busy_pct = round(float(precomputed_cum_hw_busy_pct), 1)
        hw_idle_pct = (
            round(max(0.0, 100.0 - hw_busy_pct), 1) if queue_backlog.total_units > 0 else 0.0
        )
    else:
        hw_busy_pct, hw_idle_pct = _compute_cumulative_hardware_busy_pct(
            hardware_leases=ctx.hardware_leases,
            total_units=queue_backlog.total_units,
            elapsed_seconds=float(
                ctx.eff_budget.effective_elapsed_seconds or ctx.usage.active_seconds or 0.0
            ),
            experiment_unit_seconds=float(ctx.usage.experiment_unit_seconds or 0),
        )
    recent_ledger = _compute_recent_rolling_window_ledger(
        ctx,
        queue_backlog,
        zero_diff_retired_ids=zero_diff_retired_ids,
        cum_hw_busy_pct=hw_busy_pct,
        cum_hw_idle_pct=hw_idle_pct,
    )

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
            and (cur := inspect_member_read_cursor(ctx, m_key)) is not None
            and (cur.cache_sources_read or cur.fetched_external_tokens)
        ):
            ext_reading_seats.add(m_key)
    ext_seat_pct = (
        round(len(ext_reading_seats) / len(worker_members) * 100.0, 1) if worker_members else 0.0
    )
    ext_grounding_pct = (
        round(ext_grounded / cand_total * 100.0, 1) if cand_total > 0 else ext_seat_pct
    )

    planned_rot = kick_rot = unexpected_rot = 0
    scan_roots: list[Path] = [ctx.session_dir]
    if (sub_root := ctx.session_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).is_dir():
        scan_roots.extend(sorted(p for p in _safe_iterdir(sub_root) if p.is_dir()))
    for rdir in scan_roots:
        wf_rt = rdir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        p_counts = read_planned_rotation_counts(wf_rt)
        k_counts = read_kick_respawn_counts(wf_rt)
        for wg_name, ag_name in discover_saved_members(rdir):
            if wg_name in ("checkers", "global"):
                continue
            resets = max(0, len(list_cached_member_transcript_files(rdir, wg_name, ag_name)) - 1)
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
        "trailing_zero_diff_local_retire_streak": _count_trailing_zero_diff_local_retirements(
            ctx, zero_diff_retired_ids=zero_diff_retired_ids
        ),
        "zero_diff_retired_cost_usd": round(zero_diff_retired_usd, 4),
        "zero_diff_retired_tokens": zero_diff_retired_tok,
        "zero_diff_retired_spend_share_pct": zero_diff_retired_share_pct,
        "eval_hardware_busy_pct": hw_busy_pct,
        "eval_hardware_idle_pct": hw_idle_pct,
        **recent_ledger,
        "external_primary_read_seats": len(ext_reading_seats),
        "worker_seats_total": len(worker_members),
        "external_primary_grounding_pct": ext_grounding_pct,
        "planned_seat_rotations": planned_rot,
        "kick_respawn_rotations": kick_rot,
        "unexpected_seat_resets": unexpected_rot,
        "abnormal_seat_rotations": kick_rot + unexpected_rot,
    }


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
    ) or (
        resolved.name.removeprefix("check-").strip() if resolved.name.startswith("check-") else ""
    )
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


def _safe_iterdir(directory: Path) -> list[Path]:
    with suppress(OSError):
        return list(directory.iterdir())
    return []


def _coerce_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0
