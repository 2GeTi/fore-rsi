# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only Screen-1 diagnostic aggregation with zero prose or heavy runtime dependencies.

Single owner of typed diagnostic projections consumed by `status_header.py` and
`status_node_views.py`:
  - runtime health signals (KV-cache cliffs, quota/auth pressure, long Experimenter study turns)
  - idle-hardware Explorer grind rows and empirical node velocity / token-ROI summaries
  - member and per-role skill/knowledge mounts plus custom `shared/` diagnostic file stats
  - per-node external-ref / corpus grounding, evaluation report metadata, and inspected selection

Strictly free of Markdown/prose formatting and heavy dependencies (`account_profiles`,
`workspaces.change_summary`, `KnowledgeStore`, `WatchdogReports`, `prompt_renderer`,
`usage.summary` formatters, and `TaskPoolWorkflow`).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, Protocol

from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation import metrics as mc
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.knowledge.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.monitoring.frontier_ledger import (
    best_node_net_gain_vs_strongest_parent,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
    from forersi.workflow_runtimes.monitoring.activity_pulse import MemberInFlightPulse
    from forersi.workflow_runtimes.monitoring.frontier_ledger import FrontierSummary
    from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
        EvaluationQueueSnapshot,
        SessionTelemetryContext,
    )

__all__ = [
    "CacheCliffSignal",
    "EvalReportMetadata",
    "ExperimenterStudySignal",
    "ExplorerGrindRow",
    "HighBurnNodeRow",
    "IdleHardwareGrindSummary",
    "InspectedNodesSelection",
    "MemberMountProfile",
    "MemberReadCursorProtocol",
    "NodeGroundingSummary",
    "NodeVelocitySummary",
    "RecentNodeRoiRow",
    "RoleMountGroup",
    "RoleMountsSummary",
    "RuntimeHealthSummary",
    "SharedArtifactStat",
    "analyze_idle_hardware_explorer_grind",
    "analyze_node_grounding",
    "analyze_node_velocity_and_roi",
    "analyze_runtime_health",
    "resolve_inflight_item_eval_mode",
    "resolve_item_eval_report_metadata",
    "resolve_member_mounts",
    "select_inspected_nodes",
    "summarize_role_mounts_and_artifacts",
]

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


class MemberReadCursorProtocol(Protocol):
    """Structural read-only transcript cursor satisfied by `MemberInFlightPulse` and `TranscriptIncrementalCursor`."""

    @property
    def cache_sources_read(self) -> Sequence[str]: ...

    @property
    def fetched_external_tokens(self) -> Sequence[str]: ...

    @property
    def knowledge_articles_read(self) -> Sequence[str]: ...

    @property
    def mounted_skills_read(self) -> Sequence[str]: ...

    @property
    def shared_artifacts_read(self) -> Sequence[str]: ...

    @property
    def diagnostic_commands_run(self) -> Sequence[str]: ...


@dataclass(frozen=True, slots=True)
class CacheCliffSignal:
    """Single active seat exhibiting a large uncached cold read or steep cache-hit drop."""

    seat: str
    uncached_tokens: int
    cache_hit_ratio: float
    idle_gap_seconds: float | None


@dataclass(frozen=True, slots=True)
class ExperimenterStudySignal:
    """Active `Experimenter` seat spending extended time in setup/study or unleased profiling."""

    member: str
    step: str
    age_seconds: int | None
    turn_tool_calls: int | None
    unleased: bool


@dataclass(frozen=True, slots=True)
class RuntimeHealthSummary:
    """Runtime health signals across KV-cache cliffs, quota pressure, and Experimenter study."""

    session_cache_hit_rate: float | None
    session_total_input_tokens: int
    cache_cliffs: tuple[CacheCliffSignal, ...]
    quota_exhausted_seats: tuple[str, ...]
    auth_required_harnesses: tuple[str, ...]
    quota_notice_tags: tuple[tuple[str, str], ...]
    used_harnesses: tuple[str, ...]
    experimenter_study_alerts: tuple[ExperimenterStudySignal, ...]


@dataclass(frozen=True, slots=True)
class ExplorerGrindRow:
    """Running `Explorer` seat pacing while evaluation units sit idle with an empty queue."""

    member: str
    step: str
    bound_item_id: str
    bound_item: ExplorationItem | None
    evaluation_mode: str
    step_age_seconds: int | None
    turn_tool_calls: int | None
    turn_micro_slice_reads: int
    slice_denominator: int
    turn_exec_calls: int
    active_tokens: int
    active_cost_usd: float


@dataclass(frozen=True, slots=True)
class IdleHardwareGrindSummary:
    """Free evaluation capacity with an empty queue paired with active `Explorer` pacing."""

    total_units: int
    free_units: int
    idle_empty_queue_seconds: int
    flagged_grind: bool
    explorer_rows: tuple[ExplorerGrindRow, ...]


@dataclass(frozen=True, slots=True)
class RecentNodeRoiRow:
    """Settled empirical node duration, token/USD spend, and net gain vs strongest parent."""

    exploration_id: str
    status: str
    duration_seconds: float
    cost_usd: float
    total_tokens: int
    gain_pct: float | None
    parent_label: str
    has_valid_measurements: bool


@dataclass(frozen=True, slots=True)
class HighBurnNodeRow:
    """Active exploring node accumulating high wall duration or token spend with zero evals."""

    exploration_id: str
    duration_seconds: float
    total_tokens: int


@dataclass(frozen=True, slots=True)
class NodeVelocitySummary:
    """Empirical node settlement p50, recent token-ROI rows, advance lag, and high-burn drags."""

    empirical_node_count: int
    settled_p50_seconds: float | None
    recent_rows: tuple[RecentNodeRoiRow, ...]
    high_burn_rows: tuple[HighBurnNodeRow, ...]
    settled_since_primary_advance: int = 0
    elapsed_since_primary_advance_seconds: float | None = None
    has_unmet_external_goal: bool = False


@dataclass(frozen=True, slots=True)
class MemberMountProfile:
    """Resolved specialty, mounted skills, and mounted knowledge slugs for one team seat."""

    specialty: str | None
    skills: tuple[str, ...]
    knowledge: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RoleMountGroup:
    """Aggregated mount sets per role alongside per-seat sharded assignments."""

    role: str
    all_slugs: tuple[str, ...]
    covers_all_session_defaults: bool
    seat_assignments: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def is_sharded(self) -> bool:
        """Return `True` when multiple seats under this role carry distinct mount sets."""
        return (
            len(self.seat_assignments) > 1
            and len({frozenset(slugs) for _, slugs in self.seat_assignments}) > 1
        )


@dataclass(frozen=True, slots=True)
class SharedArtifactStat:
    """On-disk size and age metadata for one custom `shared/` diagnostic or harness file."""

    rel_path: str
    size_bytes: int
    age_seconds: int


@dataclass(frozen=True, slots=True)
class RoleMountsSummary:
    """Role-grouped mounted skills/knowledge reconciled against on-disk `shared/` diagnostics."""

    skill_groups: tuple[RoleMountGroup, ...]
    knowledge_groups: tuple[RoleMountGroup, ...]
    shared_artifacts: tuple[SharedArtifactStat, ...]


@dataclass(frozen=True, slots=True)
class NodeGroundingSummary:
    """Per-node external-ref, local knowledge, `SKILL.md`, `shared/`, and diagnostic read proof."""

    declared_external_ref_count: int
    opened_external_refs: tuple[str, ...]
    cached_unopened_external_refs: tuple[str, ...]
    unverified_external_refs: tuple[str, ...]
    has_cursor: bool
    knowledge_articles_read: tuple[str, ...]
    owner_skills_total: int
    owner_skills_read: tuple[str, ...]
    custom_shared_total: int
    custom_shared_read: tuple[str, ...]
    diagnostic_commands_run: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvalReportMetadata:
    """Merged evaluation command count, launch mode, and load/eval split from pool + report JSON."""

    command_count: int
    execution_mode: str
    startup_load_seconds: float | None
    active_eval_seconds: float | None


@dataclass(frozen=True, slots=True)
class InspectedNodesSelection:
    """Partition of candidate nodes into full inspection rows vs 1-line folded reviewed nodes."""

    inspected: tuple[ExplorationItem, ...]
    folded_reviewed_settled: tuple[ExplorationItem, ...]
    pulse_by_item: dict[str, MemberInFlightPulse]
    state_member_by_item: dict[str, str]


# ------------------------------------------------------------------
# Primary pure diagnostic aggregators
# ------------------------------------------------------------------


def analyze_runtime_health(
    ctx: SessionTelemetryContext,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> RuntimeHealthSummary:
    """Extract KV-cache cliffs, quota/auth pressure, used harnesses, and long Experimenter turns.

    Called by `status_header.py` when rendering the Screen-1 runtime health pulse line.
    Pure read-only analysis; OAuth pool lag queries stay outside this leaf in `status_header.py`.
    """
    pulse_by_member = {p.member: p for p in pulses}
    retired_seats = {
        m
        for m, e in ctx.agent_states.items()
        if str(e.get("state") or "").strip().lower() in ("retired", "failed")
    }
    cliff_hits: list[CacheCliffSignal] = []
    for member_usage in ctx.usage.members:
        trace = member_usage.active_prompt_trace
        if trace is None or trace.call_count < 2:
            continue
        seat = f"{member_usage.workgroup}/{member_usage.agent}"
        if seat in retired_seats:
            continue
        if ctx.agent_states and seat not in ctx.agent_states and seat not in pulse_by_member:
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
        if (
            uncached_now >= 40_000 and latest_ratio is not None and latest_ratio < 0.45
        ) or steep_drop:
            eff_uncached = (
                uncached_now
                if uncached_now > 0
                else round(samples[-1].prompt_tokens * (1.0 - samples[-1].cache_read_ratio))
            )
            eff_ratio = latest_ratio if latest_ratio is not None else samples[-1].cache_read_ratio
            gap_s = (
                float(samples[-1].idle_gap_seconds)
                if samples and samples[-1].idle_gap_seconds >= 1.0
                else None
            )
            cliff_hits.append(CacheCliffSignal(seat, eff_uncached, eff_ratio, gap_s))
    cliff_hits.sort(key=lambda row: -row.uncached_tokens)

    cur_elapsed = ctx.effective_elapsed_seconds
    exp_alerts: list[ExperimenterStudySignal] = []
    for member_key, pulse, entry in _iter_running_role_seats(ctx, pulses, "Experimenter"):
        step_name = (
            pulse.step if pulse and pulse.step else str((entry or {}).get("step") or "")
        ).strip()
        step_low = step_name.lower()
        raw_ts = (
            pulse.turn_started_at_seconds
            if (pulse is not None and pulse.turn_started_at_seconds is not None)
            else (entry or {}).get("turn_started_at_seconds")
        )
        age_s = _compute_turn_age_seconds(cur_elapsed, raw_ts)
        is_study = "study" in step_low or "prepare" in step_low or "calibrate" in step_low
        if is_study and (
            (age_s is not None and age_s >= 180)
            or (pulse is not None and pulse.turn_tool_calls >= 15)
        ):
            exp_alerts.append(
                ExperimenterStudySignal(
                    member=member_key,
                    step=step_name,
                    age_seconds=age_s,
                    turn_tool_calls=pulse.turn_tool_calls if pulse is not None else None,
                    unleased=False,
                )
            )
        elif (
            pulse is not None
            and not pulse.leased_units
            and step_low not in ("await_queue", "await_experiment")
            and age_s is not None
            and age_s >= 300
        ):
            exp_alerts.append(
                ExperimenterStudySignal(
                    member=member_key,
                    step=step_name,
                    age_seconds=age_s,
                    turn_tool_calls=pulse.turn_tool_calls,
                    unleased=True,
                )
            )

    return RuntimeHealthSummary(
        session_cache_hit_rate=ctx.usage.total.cache_hit_rate,
        session_total_input_tokens=ctx.usage.total.total_input_tokens,
        cache_cliffs=tuple(cliff_hits),
        quota_exhausted_seats=tuple(
            m for m, e in ctx.agent_states.items() if str(e.get("state") or "") == "quota_exhausted"
        ),
        auth_required_harnesses=ctx.auth_required_harnesses,
        quota_notice_tags=tuple(
            (str(qn.get("harness") or "provider").strip(), str(qn.get("reset_hint") or "").strip())
            for qn in ctx.quota_notices[:3]
        ),
        used_harnesses=_collect_used_session_harnesses(ctx),
        experimenter_study_alerts=tuple(exp_alerts),
    )


def analyze_idle_hardware_explorer_grind(
    ctx: SessionTelemetryContext,
    *,
    queue_backlog: EvaluationQueueSnapshot,
    pulses: Sequence[MemberInFlightPulse] = (),
) -> IdleHardwareGrindSummary | None:
    """Detect free evaluation units with an empty queue paired with active `Explorer` step pacing.

    Called by `status_header.py` evaluation pipeline rendering.
    Returns `None` when no evaluation units are free, the non-deferred queue is non-empty, or no
    running `Explorer` seat exists. Pure read-only computation.
    """
    total_u, free_u = queue_backlog.total_units, queue_backlog.free_units
    if total_u <= 0 or free_u <= 0 or queue_backlog.non_deferred_queued_nodes > 0:
        return None
    running_explorers = list(_iter_running_role_seats(ctx, pulses, "Explorer"))
    if not running_explorers:
        return None

    cur_elapsed = ctx.effective_elapsed_seconds
    rows: list[ExplorerGrindRow] = []
    flagged_grind = False
    for m_key, p, st_entry in running_explorers:
        entry = st_entry or {}
        step_name = (p.step if p and p.step else str(entry.get("step") or "active_turn")).strip()
        raw_ts = (
            p.turn_started_at_seconds
            if (p is not None and p.turn_started_at_seconds is not None)
            else entry.get("turn_started_at_seconds")
        )
        step_age = _compute_turn_age_seconds(cur_elapsed, raw_ts)
        raw_ids = (
            list(p.item_ids)
            if p is not None and p.item_ids
            else (
                [str(x).strip() for x in ids if str(x).strip()]
                if isinstance(ids := entry.get("item_ids"), list)
                else []
            )
        )
        bound_id = raw_ids[0] if raw_ids else ""
        slice_denom = max(p.turn_read_calls, p.turn_file_slice_reads) if p is not None else 0
        if (step_age is not None and step_age >= 600) or (
            p is not None and (p.turn_tool_calls >= 24 or p.turn_micro_slice_reads >= 8)
        ):
            flagged_grind = True
        rows.append(
            ExplorerGrindRow(
                member=m_key,
                step=step_name,
                bound_item_id=bound_id,
                bound_item=ctx.items_by_id.get(bound_id) if bound_id else None,
                evaluation_mode=resolve_inflight_item_eval_mode(ctx, bound_id) if bound_id else "",
                step_age_seconds=step_age,
                turn_tool_calls=p.turn_tool_calls if p is not None else None,
                turn_micro_slice_reads=p.turn_micro_slice_reads if p is not None else 0,
                slice_denominator=slice_denom,
                turn_exec_calls=p.turn_exec_calls if p is not None else 0,
                active_tokens=p.active_tokens if p is not None else 0,
                active_cost_usd=p.active_cost_usd if p is not None else 0.0,
            )
        )

    idle_empty_s = queue_backlog.idle_empty_queue_seconds
    return IdleHardwareGrindSummary(
        total_units=total_u,
        free_units=free_u,
        idle_empty_queue_seconds=idle_empty_s,
        flagged_grind=flagged_grind or (free_u == total_u and idle_empty_s >= 600),
        explorer_rows=tuple(rows),
    )


def analyze_node_velocity_and_roi(
    ctx: SessionTelemetryContext,
    *,
    frontier: FrontierSummary,
    workflow_name: str = "",
) -> NodeVelocitySummary | None:
    """Compute settled empirical node p50, recent token-ROI rows, advance lag, and high-burn drags.

    Called by `status_header.py` evaluation pipeline rendering.
    Returns `None` when no non-baseline empirical settled or active nodes produce any row.
    """
    ordered = [
        it
        for _, it in sorted(
            enumerate(ctx.items), key=lambda e: pool_mod.item_settlement_order_key(e[0], e[1])
        )
        if it.exploration_id not in (None, BASELINE_ID) and it.reused_from is None
    ]
    settled_emp = [
        it
        for it in ordered
        if it.status in ("mature", "retired") and not pool_mod.is_unprobed_draft_retirement(it)
    ]
    active = [it for it in ordered if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES]
    if not settled_emp and not active:
        return None

    durs = [
        float(d)
        for it in settled_emp
        if (d := it.node_duration_seconds(ctx.usage.active_seconds)) is not None and d > 0
    ]
    settled_p50 = float(median(durs)) if durs else None
    recent_rows: list[RecentNodeRoiRow] = []
    for it in settled_emp[-4:]:
        eid = it.exploration_id or "?"
        nu = ctx.usage.by_node.get(eid)
        pct, plbl = best_node_net_gain_vs_strongest_parent(it, ctx.items_by_id, frontier)
        recent_rows.append(
            RecentNodeRoiRow(
                exploration_id=eid,
                status=it.status,
                duration_seconds=float(it.node_duration_seconds(ctx.usage.active_seconds) or 0.0),
                cost_usd=float(nu.cost_usd) if nu is not None else 0.0,
                total_tokens=int(nu.total_tokens) if nu is not None else 0,
                gain_pct=pct,
                parent_label=plbl,
                has_valid_measurements=pool_mod.has_canonical_valid_measurements(it),
            )
        )

    settled_since_advance = (
        pool_mod.compute_settled_since_primary_advance(
            ctx.items,
            landmarks=ctx.landmarks,
            workflow_name=workflow_name,
        )
        if settled_emp
        else 0
    )
    elapsed_since_advance: float | None = None
    if settled_since_advance > 0 and settled_emp:
        anchor_idx = len(settled_emp) - settled_since_advance - 1
        anchor_it = settled_emp[anchor_idx] if anchor_idx >= 0 else ctx.items_by_id.get(BASELINE_ID)
        if anchor_it is not None:
            raw_end = (
                anchor_it.completed_at_seconds
                if anchor_it.completed_at_seconds is not None
                else anchor_it.measured_at_seconds
            )
            if raw_end is not None:
                elapsed_since_advance = round(
                    max(0.0, max(0.0, ctx.effective_elapsed_seconds) - float(raw_end)),
                    1,
                )

    drag_floor_s = max(settled_p50 * 1.25, 900.0) if settled_p50 is not None else 1800.0
    high_burn: list[HighBurnNodeRow] = []
    for it in active:
        if it.status != "exploring" or it.measurements or it.prior_stage_evaluations:
            continue
        eid = it.exploration_id or ""
        dur_f = float(it.node_duration_seconds(ctx.usage.active_seconds) or 0.0)
        nu = ctx.usage.by_node.get(eid)
        toks = int(nu.total_tokens) if nu is not None else 0
        if dur_f >= drag_floor_s or toks >= 250_000:
            high_burn.append(HighBurnNodeRow(eid, dur_f, toks))
    if not durs and not recent_rows and not high_burn and settled_since_advance <= 0:
        return None
    return NodeVelocitySummary(
        empirical_node_count=len(durs),
        settled_p50_seconds=settled_p50,
        recent_rows=tuple(recent_rows),
        high_burn_rows=tuple(high_burn),
        settled_since_primary_advance=settled_since_advance,
        elapsed_since_primary_advance_seconds=elapsed_since_advance,
        has_unmet_external_goal=frontier.has_unmet_milestone,
    )


def resolve_inflight_item_eval_mode(ctx: SessionTelemetryContext, eid: str) -> str:
    """Resolve the active or queued evaluation rung name for `eid`, or empty string when absent.

    Called by `analyze_idle_hardware_explorer_grind`, `status_header.py`, and `status_node_views.py`.
    """
    for rows in (ctx.hardware_leases, ctx.ordered_queued_experiments):
        for row in rows:
            if str(row.get("item_id") or row.get("exploration_id") or "").strip() == eid and (
                mode := str(row.get("evaluation_mode") or "").strip()
            ):
                return mode
    return ""


def resolve_member_mounts(
    ctx: SessionTelemetryContext,
    member_key: str,
    *,
    pulse: MemberInFlightPulse | None = None,
) -> MemberMountProfile:
    """Resolve specialty, mounted skills, and mounted knowledge slugs for `member_key`.

    Called by `status_header.py`, `status_node_views.py`, `summarize_role_mounts_and_artifacts`,
    and `analyze_node_grounding`. Preserves blind `Checker` empty-mount defaults. Pure lookup.
    """
    clean_key = member_key.strip()
    entry = ctx.agent_states.get(clean_key)
    if entry is None and clean_key:
        short = clean_key.rsplit("/", 1)[-1]
        entry = next(
            (e for k, e in ctx.agent_states.items() if k.rsplit("/", 1)[-1] == short), None
        )
    spec = (
        pulse.specialty
        if (pulse is not None and pulse.specialty)
        else (
            raw_sp.strip()
            if entry is not None
            and isinstance(raw_sp := entry.get("specialty"), str)
            and raw_sp.strip()
            else None
        )
    )
    role_val = (pulse.role if pulse is not None and pulse.role else None) or (
        str(entry.get("role") or "") if entry is not None else ""
    )

    def _resolve(p_items: tuple[str, ...], key: str, defaults: tuple[str, ...]) -> tuple[str, ...]:
        if p_items:
            return p_items
        if entry is not None and key in entry and isinstance(raw := entry.get(key), list):
            return tuple(str(x).strip() for x in raw if str(x).strip())
        return () if role_val == "Checker" else defaults

    return MemberMountProfile(
        specialty=spec,
        skills=_resolve(pulse.mounted_skills if pulse else (), "skills", ctx.session_skill_slugs),
        knowledge=_resolve(
            pulse.mounted_knowledge if pulse else (), "knowledge", ctx.session_knowledge_slugs
        ),
    )


def summarize_role_mounts_and_artifacts(
    ctx: SessionTelemetryContext,
    *,
    now_epoch: float | None = None,
) -> RoleMountsSummary | None:
    """Aggregate per-role skill/knowledge mounts and stat custom on-disk `shared/` diagnostics.

    Called by `status_node_views.format_skills_and_diagnostic_artifacts_line`.
    Falls back to `task_submission.agent_team.roles` when no active non-retired seat states exist.
    Returns `None` when no skills, knowledge bases, or custom `shared/` diagnostics exist.
    """
    shared_dir = ctx.session_dir / SHARED_DIR_NAME
    now_ep = time.time() if now_epoch is None else now_epoch
    artifacts: list[SharedArtifactStat] = []
    for rel in ctx.custom_shared_artifacts:
        with suppress(OSError):
            st = (shared_dir / rel).stat()
            artifacts.append(
                SharedArtifactStat(rel, st.st_size, max(0, round(now_ep - st.st_mtime)))
            )
    if not (ctx.session_skill_slugs or ctx.session_knowledge_slugs or artifacts):
        return None

    buckets: dict[str, dict[str, set[str]]] = {"skills": {}, "knowledge": {}}
    seats_by_kind: dict[str, dict[str, list[tuple[str, tuple[str, ...]]]]] = {
        "skills": {},
        "knowledge": {},
    }
    covers_all: dict[str, dict[str, bool]] = {"skills": {}, "knowledge": {}}
    default_sets = {
        "skills": set(ctx.session_skill_slugs),
        "knowledge": set(ctx.session_knowledge_slugs),
    }
    for m_key, m_entry in sorted(ctx.agent_states.items()):
        r_name = str(m_entry.get("role") or "").strip()
        if m_entry.get("state") == "retired" or not r_name or r_name in ("Coordinator", "Checker"):
            continue
        profile = resolve_member_mounts(ctx, m_key)
        seat_short = m_key.rsplit("/", 1)[-1]
        for kind, vals in (("skills", profile.skills), ("knowledge", profile.knowledge)):
            if default_sets[kind]:
                buckets[kind].setdefault(r_name, set()).update(vals)
                seats_by_kind[kind].setdefault(r_name, []).append((seat_short, vals))
                if vals and set(vals) == default_sets[kind]:
                    covers_all[kind][r_name] = True

    team = (
        ctx.task_submission.get("agent_team") if isinstance(ctx.task_submission, Mapping) else None
    )
    roles = team.get("roles") if isinstance(team, Mapping) else None
    need_kinds = [k for k in ("skills", "knowledge") if not buckets[k] and default_sets[k]]
    if need_kinds and isinstance(roles, Mapping):
        for r_raw, allocs in roles.items():
            if r_raw in ("Coordinator", "Checker") or not isinstance(allocs, list):
                continue
            for alloc in (a for a in allocs if isinstance(a, Mapping) and a.get("quota") != 0):
                for kind in need_kinds:
                    raw = alloc.get(kind)
                    explicit = isinstance(raw, list) and bool(raw)
                    vals = (
                        [str(x).strip() for x in raw if str(x).strip()]
                        if explicit
                        else list(
                            ctx.session_skill_slugs
                            if kind == "skills"
                            else ctx.session_knowledge_slugs
                        )
                    )
                    buckets[kind].setdefault(str(r_raw), set()).update(vals)
                    if not explicit:
                        covers_all[kind][str(r_raw)] = True

    def _build_groups(kind: str) -> tuple[RoleMountGroup, ...]:
        return tuple(
            RoleMountGroup(
                role=r,
                all_slugs=tuple(sorted(buckets[kind][r])),
                covers_all_session_defaults=bool(covers_all[kind].get(r)),
                seat_assignments=tuple(seats_by_kind[kind].get(r, ())),
            )
            for r in sorted(buckets[kind])
        )

    return RoleMountsSummary(
        skill_groups=_build_groups("skills"),
        knowledge_groups=_build_groups("knowledge"),
        shared_artifacts=tuple(artifacts),
    )


def analyze_node_grounding(
    ctx: SessionTelemetryContext,
    item: ExplorationItem,
    *,
    owner_member: str,
    bound_pulse: MemberInFlightPulse | None,
    owner_cursor: MemberReadCursorProtocol | None,
    cache_disk_names: frozenset[str],
) -> NodeGroundingSummary:
    """Reconcile a node's declared `external_refs` and mounts against the owner's transcript cursor.

    Called by `status_node_views.py` inspected-node rendering. Accepts pre-resolved `owner_cursor`
    and `cache_disk_names` so this leaf performs zero global cursor mutation or `cache/` walks.
    """
    src = bound_pulse if bound_pulse is not None else owner_cursor
    opened: list[str] = []
    cached_unopened: list[str] = []
    unverified: list[str] = []
    if item.external_refs:
        cache_reads = src.cache_sources_read if src else ()
        read_set = {c.lower() for c in cache_reads} | {
            c.split("/", 1)[-1].lower() for c in cache_reads
        }
        fetch_set = {f.lower() for f in (src.fetched_external_tokens if src else ())}
        for ref in item.external_refs[:6]:
            toks = [
                t
                for raw in mc.build_reference_match_tokens(ref)
                if (t := raw.strip().lower()) and t not in _GENERIC_REF_CONTAINER_TOKENS
            ]
            raw_low = ref.strip().lower()
            if toks and any(any(t == entry or t in entry for entry in read_set) for t in toks):
                opened.append(ref)
            elif toks and any(any(t == dn or t in dn for dn in cache_disk_names) for t in toks):
                cached_unopened.append(ref)
            elif src is not None and not (
                (toks and any(any(t == ft or t in ft for ft in fetch_set) for t in toks))
                or (raw_low and any(raw_low in ft for ft in fetch_set))
            ):
                unverified.append(ref)
            else:
                opened.append(ref)

    if src is None:
        return NodeGroundingSummary(
            len(item.external_refs),
            tuple(opened),
            tuple(cached_unopened),
            tuple(unverified),
            False,
            (),
            0,
            (),
            0,
            (),
            (),
        )
    owner_profile = resolve_member_mounts(ctx, owner_member, pulse=bound_pulse)
    return NodeGroundingSummary(
        declared_external_ref_count=len(item.external_refs),
        opened_external_refs=tuple(opened),
        cached_unopened_external_refs=tuple(cached_unopened),
        unverified_external_refs=tuple(unverified),
        has_cursor=True,
        knowledge_articles_read=tuple(src.knowledge_articles_read),
        owner_skills_total=len(owner_profile.skills),
        owner_skills_read=tuple(s for s in owner_profile.skills if s in src.mounted_skills_read),
        custom_shared_total=len(ctx.custom_shared_artifacts),
        custom_shared_read=tuple(
            a for a in ctx.custom_shared_artifacts if a in src.shared_artifacts_read
        ),
        diagnostic_commands_run=tuple(src.diagnostic_commands_run),
    )


def resolve_item_eval_report_metadata(
    pool: ExplorationPool, item: ExplorationItem
) -> EvalReportMetadata:
    """Resolve command count, launch mode, and startup/eval seconds from `item`, JSON, or prior rung.

    Called by `status_node_views.format_inspected_nodes_lines`. Pure read-only inspection.
    """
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
    return EvalReportMetadata(cmd_cnt, exec_mode, load_s, act_s)


def select_inspected_nodes(
    ctx: SessionTelemetryContext,
    *,
    candidate_ids: Sequence[str],
    pulses: Sequence[MemberInFlightPulse] = (),
    already_reviewed_settled_ids: Sequence[str] | set[str] | frozenset[str] = (),
) -> InspectedNodesSelection:
    """Partition pool items into full inspected nodes vs 1-line folded previously-reviewed nodes.

    Called by `status_node_views.format_inspected_nodes_lines`. Pure selection over `ctx` and `pulses`.
    """
    targets = {str(cid).strip() for cid in candidate_ids if str(cid).strip()}
    reviewed_settled = (
        {str(cid).strip() for cid in already_reviewed_settled_ids if str(cid).strip()}
        if not targets
        else set()
    )
    tail_ids = {id(it) for it in ctx.items[-4:]}
    folded: list[ExplorationItem] = []
    if targets:
        inspected = [it for it in ctx.items if it.exploration_id in targets]
    else:
        inspected = []
        for it in ctx.items:
            eid = (it.exploration_id or "").strip()
            if it.status in pool_mod.ACTIVE_EXPLORATION_STATUSES:
                inspected.append(it)
            elif eid and reviewed_settled and it.status in pool_mod.SETTLED_EXPLORATION_STATUSES:
                (folded if eid in reviewed_settled else inspected).append(it)
            elif id(it) in tail_ids:
                inspected.append(it)

    state_member_by_item: dict[str, str] = {}
    for m_key, m_entry in ctx.agent_states.items():
        if m_entry.get("role") != "Checker" and isinstance(
            raw_ids := m_entry.get("item_ids"), list
        ):
            for raw_id in raw_ids:
                if cid := str(raw_id).strip():
                    state_member_by_item.setdefault(cid, m_key)

    return InspectedNodesSelection(
        inspected=tuple(inspected),
        folded_reviewed_settled=tuple(folded),
        pulse_by_item={iid: p for p in pulses for iid in p.item_ids},
        state_member_by_item=state_member_by_item,
    )


# ------------------------------------------------------------------
# Pure internal helpers
# ------------------------------------------------------------------


def _iter_running_role_seats(
    ctx: SessionTelemetryContext,
    pulses: Sequence[MemberInFlightPulse],
    role_name: str,
) -> Sequence[tuple[str, MemberInFlightPulse | None, Mapping[str, object] | None]]:
    pulse_by_member = {p.member: p for p in pulses}
    seen: set[str] = set()
    rows: list[tuple[str, MemberInFlightPulse | None, Mapping[str, object] | None]] = []
    for p in pulses:
        if (p.role or "").strip() == role_name and p.state == "running" and p.member not in seen:
            seen.add(p.member)
            rows.append((p.member, p, ctx.agent_states.get(p.member)))
    for m_key, entry in ctx.agent_states.items():
        if (
            m_key not in seen
            and m_key not in pulse_by_member
            and entry.get("role") == role_name
            and entry.get("state") == "running"
        ):
            seen.add(m_key)
            rows.append((m_key, None, entry))
    return rows


def _collect_used_session_harnesses(ctx: SessionTelemetryContext) -> tuple[str, ...]:
    used: set[str] = {
        str(e.get("harness") or "").strip().lower()
        for e in ctx.agent_states.values()
        if str(e.get("harness") or "").strip()
    } | {h.strip().lower() for h in ctx.usage.by_harness if h.strip()}
    for qn in ctx.quota_notices:
        if hk := str(qn.get("harness") or "").strip().lower():
            used.add(hk)
    team_cfg = (
        ctx.task_submission.get("agent_team") if isinstance(ctx.task_submission, Mapping) else None
    )
    roles_cfg = team_cfg.get("roles") if isinstance(team_cfg, Mapping) else None
    if isinstance(roles_cfg, Mapping):
        for allocs in roles_cfg.values():
            if isinstance(allocs, list):
                for alloc in allocs:
                    if isinstance(alloc, Mapping) and (
                        ah := str(alloc.get("harness") or "").strip().lower()
                    ):
                        used.add(ah)
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_h in sorted(used):
        norm_h = "antigravity" if raw_h == "agy" else raw_h
        if norm_h not in seen:
            seen.add(norm_h)
            normalized.append(norm_h)
    return tuple(normalized)


def _compute_turn_age_seconds(cur_elapsed: float, raw_started: object) -> int | None:
    if isinstance(raw_started, int | float) and not isinstance(raw_started, bool):
        return max(0, round(cur_elapsed - float(raw_started)))
    return None
