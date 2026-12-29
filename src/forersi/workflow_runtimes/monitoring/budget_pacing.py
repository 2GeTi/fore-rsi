# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-layer worker vs supervisory LLM spend accounting and existing-session link resolution.

Partitions single-session and two-layer (`rsi-default` outer + managed inner task session) usage
summaries into worker roles (`Explorer`, `Experimenter`, `Maintainer`) vs supervisory and blind
review roles (`outer Supervisor`, `outer Watchdog`, `outer Checker`, `inner Watchdog`,
`inner Checker`), ensuring live subworkflow transcripts are never masked by older saved summaries.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    extract_summary_knowledge_review_usage,
    format_token_count,
    format_usd,
    read_saved_session_usage,
    sum_checker_role_usage,
)
from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    is_foreign_os_path,
    read_session_workflow_record,
)
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_KNOWLEDGE_CURATION_INTERVAL,
    TASK_DIR_NAME,
    TASK_ELAPSED_FILENAME,
    TaskBudgets,
    count_active_or_configured_explorer_slots,
    read_task_budgets,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

OVERSIGHT_ROLE_NAMES: frozenset[str] = frozenset(
    {"coordinator", "watchdog", "auditor", "checker", "verifier", "supervisor"}
)
SIDECAR_KNOWLEDGE_ROLE_NAMES: frozenset[str] = frozenset({"knowledge"})
NON_EXECUTION_ROLE_NAMES: frozenset[str] = OVERSIGHT_ROLE_NAMES | SIDECAR_KNOWLEDGE_ROLE_NAMES
DEFAULT_COMBINED_COST_BUDGET_USD = 80.0
PARENT_OUTER_SESSION_FILENAME = "parent_outer_session.json"
MAX_SIBLING_OUTER_SESSION_SCAN = 128
REFERENCE_HORIZON_SECONDS = 3600.0
_SPEND_CONFIDENCE_TOKENS = 200_000.0
_MIN_PROACTIVE_KNOWLEDGE_CYCLES = 1.25
_PROACTIVE_INFRA_PAYBACK_SECONDS = 180.0
_LLM_ORCHESTRATION_OVERHEAD_SECONDS = 35.0

__all__ = [
    "DEFAULT_COMBINED_COST_BUDGET_USD",
    "NON_EXECUTION_ROLE_NAMES",
    "OVERSIGHT_ROLE_NAMES",
    "PARENT_OUTER_SESSION_FILENAME",
    "REFERENCE_HORIZON_SECONDS",
    "SIDECAR_KNOWLEDGE_ROLE_NAMES",
    "EffectiveSessionBudgetSnapshot",
    "OversightSpendBreakdown",
    "ProportionalPacingSnapshot",
    "accumulate_role_spend_buckets",
    "canonicalize_oversight_role_label",
    "collect_richer_session_usage",
    "compute_oversight_spend_breakdown",
    "compute_proportional_pacing",
    "find_managed_inner_directories",
    "find_managed_inner_usage",
    "find_outer_supervisor_directory",
    "find_outer_supervisor_usage",
    "format_oversight_split_clause",
    "horizon_depth_scale",
    "is_outer_supervising_session",
    "parent_outer_session_path",
    "read_checkpoint_json",
    "read_parent_outer_session_dir",
    "read_persisted_elapsed_seconds",
    "redact_worker_budget_figures",
    "resolve_effective_session_budget_and_usage",
    "resolve_session_proportional_pacing",
    "resolve_session_reference_directory",
    "resolve_session_workflow_and_external_refs",
    "select_richer_session_usage",
    "write_parent_outer_session_pointer",
]


@dataclass(frozen=True, slots=True)
class OversightSpendBreakdown:
    """Worker-slot vs oversight (`Watchdog` + `Checker` + `Supervisor`) vs knowledge-sidecar spend."""

    outer_session_name: str | None
    outer_total_usage: TokenUsage
    worker_usage: TokenUsage
    oversight_usage: TokenUsage
    oversight_by_role: tuple[tuple[str, TokenUsage], ...]
    worker_share_pct: float
    oversight_share_pct: float
    share_basis: str
    companion_layer_label: str | None = None
    companion_session_name: str | None = None
    companion_total_usage: TokenUsage = field(default_factory=TokenUsage)
    knowledge_usage: TokenUsage = field(default_factory=TokenUsage)
    knowledge_share_pct: float = 0.0
    non_execution_share_pct: float = 0.0

    @property
    def non_execution_usage(self) -> TokenUsage:
        """Combined governance, blind-review, and background knowledge-sidecar usage."""
        return self.oversight_usage.add(self.knowledge_usage)

    @property
    def total_usage(self) -> TokenUsage:
        """Total accounted usage across execution workers, oversight, and knowledge sidecars."""
        return self.worker_usage.add(self.oversight_usage).add(self.knowledge_usage)


@dataclass(frozen=True, slots=True)
class ProportionalPacingSnapshot:
    """Continuous physical-ratio pacing parameters derived from task horizon, eval speed, and spend share."""

    horizon_scale: float
    time_budget_seconds: float | None
    elapsed_seconds: float
    remaining_time_seconds: float | None
    remaining_time_ratio: float
    estimated_node_cycle_seconds: float
    estimated_remaining_cycles: float | None
    spend_confidence: float
    worker_share: float
    oversight_share: float
    knowledge_share: float
    non_execution_share: float
    outer_spend_share: float
    target_non_execution_share: float
    target_knowledge_share: float
    target_outer_share: float
    overhead_dilation: float
    knowledge_overhead_dilation: float
    outer_overhead_dilation: float
    watchdog_fallback_seconds: int
    cold_start_stall_seconds: int
    outer_min_review_gap_seconds: float
    outer_verification_horizon_seconds: int
    proactive_knowledge_scout_allowed: bool
    knowledge_scope_max_cards: int
    default_knowledge_curation_interval: int

    def resolve_outer_check_horizon_seconds(self, configured_check_seconds: int) -> float:
        """Compute smoothly monotonic outer check-in horizon with bounded overhead dilation."""
        extra_ratio = 1.0 - (1.0 / max(1.0, self.outer_overhead_dilation))
        verif_target = max(1.0, float(self.outer_verification_horizon_seconds))
        cfg = max(0.0, float(configured_check_seconds))
        bounded_base = (cfg * verif_target) / (cfg + verif_target)
        dilated = cfg + bounded_base * extra_ratio
        return float(max(round(self.outer_min_review_gap_seconds), round(dilated)))

    def is_proactive_infra_amortized(
        self,
        *,
        eval_duration_p50_seconds: float,
        startup_load_p50_seconds: float,
        explorer_slots: int = 1,
        include_deterministic_contract_savings: bool = False,
    ) -> bool:
        """Return `True` when expected remaining runs amortize an LLM eval-infra optimization turn."""
        if self.estimated_remaining_cycles is None:
            return True
        if self.estimated_remaining_cycles <= 0.0:
            return False
        safe_load = _finite_non_negative(startup_load_p50_seconds)
        safe_eval = _finite_non_negative(eval_duration_p50_seconds)
        per_run_saveable = max(0.0, safe_load, 0.25 * safe_eval)
        if include_deterministic_contract_savings:
            per_run_saveable += _LLM_ORCHESTRATION_OVERHEAD_SECONDS
        expected_remaining_runs = self.estimated_remaining_cycles * max(1, int(explorer_slots))
        return (expected_remaining_runs * per_run_saveable) >= _PROACTIVE_INFRA_PAYBACK_SECONDS


def _finite_non_negative(value: float | None, *, default: float = 0.0) -> float:
    """Return a finite non-negative float, falling back to `default` on `None`, `NaN`, or `inf`."""
    if value is None:
        return default
    numeric = float(value)
    if not math.isfinite(numeric):
        return default
    return max(0.0, numeric)


def _finite_positive(value: float | None) -> float | None:
    """Return a finite positive float, or `None` when unset, non-positive, `NaN`, or `inf`."""
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        return None
    return numeric


def horizon_depth_scale(time_budget_seconds: float | None) -> float:
    """Map finite `time_budget_seconds` smoothly into `(0, 1]` via `B / (B + 3600)` (`1.0` unbounded)."""
    budget = _finite_positive(time_budget_seconds)
    if budget is None:
        return 1.0
    return budget / (budget + REFERENCE_HORIZON_SECONDS)


def _compute_overhead_dilation(
    actual_share: float,
    target_share: float,
    *,
    confidence: float,
) -> float:
    """Compute smooth `>= 1.0` routine wakeup dilation when overhead exceeds its proportional share."""
    clamped_actual = min(1.0, _finite_non_negative(actual_share))
    clamped_target = min(0.95, max(0.05, _finite_non_negative(target_share, default=0.2)))
    clamped_conf = min(1.0, _finite_non_negative(confidence))
    if clamped_actual <= clamped_target or clamped_conf <= 0.0:
        return 1.0
    excess = (clamped_actual - clamped_target) / max(0.05, 1.0 - clamped_target)
    return 1.0 + 4.0 * clamped_conf * (excess**1.5)


def _compute_knowledge_overhead_dilation(
    actual_share: float,
    target_share: float,
    *,
    confidence: float,
) -> float:
    """Compute smooth `>= 1.0` knowledge-curation dilation from relative knowledge-share overrun."""
    clamped_actual = min(1.0, _finite_non_negative(actual_share))
    clamped_target = min(0.5, max(0.02, _finite_non_negative(target_share, default=0.05)))
    clamped_conf = min(1.0, _finite_non_negative(confidence))
    if clamped_actual <= clamped_target or clamped_conf <= 0.0:
        return 1.0
    overrun_ratio = (clamped_actual - clamped_target) / clamped_target
    return 1.0 + clamped_conf * (overrun_ratio**1.2)


def compute_proportional_pacing(
    *,
    time_budget_seconds: float | None,
    elapsed_seconds: float = 0.0,
    total_tokens: int = 0,
    worker_share: float = 0.0,
    oversight_share: float = 0.0,
    knowledge_share: float = 0.0,
    outer_spend_share: float = 0.0,
    is_coupled_rsi: bool = False,
    eval_duration_p50_seconds: float | None = None,
    node_duration_p50_seconds: float | None = None,
    explorer_slots: int = 1,
    configured_watchdog_default: int = 1800,
) -> ProportionalPacingSnapshot:
    """Derive cliff-free continuous pacing parameters from physical horizon, node cycle, and overhead shares."""
    valid_budget = _finite_positive(time_budget_seconds)
    safe_elapsed = _finite_non_negative(elapsed_seconds)
    h_scale = horizon_depth_scale(valid_budget)

    if valid_budget is not None:
        remaining_time: float | None = max(0.0, valid_budget - safe_elapsed)
        remaining_ratio = remaining_time / valid_budget
    else:
        remaining_time = None
        remaining_ratio = 1.0

    eval_p50 = _finite_positive(eval_duration_p50_seconds) or 0.0
    node_p50 = _finite_positive(node_duration_p50_seconds) or 0.0
    if node_p50 > 0.0:
        est_cycle = max(node_p50, 2.0 * eval_p50, 60.0)
    elif eval_p50 > 0.0:
        est_cycle = max(120.0, 3.0 * eval_p50)
    else:
        est_cycle = 180.0

    est_remaining_cycles = (remaining_time / est_cycle) if remaining_time is not None else None

    safe_tokens = max(0, int(total_tokens))
    confidence = safe_tokens / (safe_tokens + _SPEND_CONFIDENCE_TOKENS) if safe_tokens > 0 else 0.0
    clamped_worker = min(1.0, _finite_non_negative(worker_share))
    clamped_oversight = min(1.0, _finite_non_negative(oversight_share))
    clamped_knowledge = min(1.0, _finite_non_negative(knowledge_share))
    non_exec_share = min(1.0, clamped_oversight + clamped_knowledge)
    clamped_outer = min(1.0, _finite_non_negative(outer_spend_share))

    base_non_exec_target = 0.26 if is_coupled_rsi else 0.18
    target_non_exec = base_non_exec_target * (0.55 + 0.45 * h_scale)
    target_knowledge = 0.06 * (0.65 + 0.35 * h_scale)
    target_outer = 0.14 * (0.55 + 0.45 * h_scale)

    dilation = _compute_overhead_dilation(non_exec_share, target_non_exec, confidence=confidence)
    knowledge_dilation = _compute_knowledge_overhead_dilation(
        clamped_knowledge,
        target_knowledge,
        confidence=confidence,
    )
    outer_dilation = _compute_overhead_dilation(clamped_outer, target_outer, confidence=confidence)

    base_default = max(60, int(configured_watchdog_default))
    if valid_budget is None:
        base_wd = base_default
        max_wd = base_default * 2
    else:
        # Smooth continuous scaling: ~0.43*B on short sprints, saturating at configured_default on multi-hour runs.
        raw_wd = valid_budget * (0.45 - 0.15 * h_scale)
        base_wd = min(base_default, max(min(120, round(valid_budget * 0.45)), round(raw_wd)))
        max_wd = max(base_wd, min(base_default, round(valid_budget * 0.75)))
    wd_fallback = max(60, min(max_wd, round(base_wd * dilation)))

    if valid_budget is None:
        cold_stall = 600
    else:
        cold_stall = max(
            min(240, round(valid_budget * 0.45)),
            min(600, round(valid_budget * (0.45 - 0.15 * h_scale))),
        )

    team_cycle = est_cycle / math.sqrt(max(1, int(explorer_slots)))
    routine_floor = 60.0 + 120.0 * h_scale
    gap_scale = max(routine_floor, float(base_default) * 0.25)
    raw_cycle_gap = team_cycle * (0.75 + 0.25 * h_scale)
    excess_cycle = max(0.0, raw_cycle_gap - routine_floor)
    outer_base_gap = routine_floor + gap_scale * (excess_cycle / (excess_cycle + gap_scale))
    smooth_outer_dilation = 2.0 - (1.0 / max(1.0, outer_dilation))
    outer_min_gap = min(float(base_default), outer_base_gap * smooth_outer_dilation)
    if valid_budget is not None:
        outer_min_gap = min(outer_min_gap, max(60.0, valid_budget * 0.45))

    verif_floor = 120.0 + 180.0 * h_scale
    outer_verif_horizon = round(min(float(base_default), max(team_cycle * 1.25, verif_floor)))
    if valid_budget is not None:
        outer_verif_horizon = min(outer_verif_horizon, max(120, round(valid_budget * 0.5)))

    has_cycle_headroom = (
        est_remaining_cycles is None or est_remaining_cycles >= _MIN_PROACTIVE_KNOWLEDGE_CYCLES
    )
    has_knowledge_headroom = confidence < 0.35 or clamped_knowledge <= (target_knowledge * 1.5)
    has_combined_headroom = confidence < 0.35 or non_exec_share <= (target_non_exec + 0.18)
    proactive_kb_allowed = bool(
        has_cycle_headroom and has_knowledge_headroom and has_combined_headroom
    )
    kb_max_cards = max(1, min(3, round(1.0 + 2.0 * (h_scale**1.3) / dilation)))
    long_kb_interval = max(DEFAULT_KNOWLEDGE_CURATION_INTERVAL, max(1, int(explorer_slots)))
    default_kb_interval = max(
        2,
        round(1.5 + (long_kb_interval - 1.5) * (h_scale**1.25)),
    )

    return ProportionalPacingSnapshot(
        horizon_scale=round(h_scale, 4),
        time_budget_seconds=valid_budget,
        elapsed_seconds=round(safe_elapsed, 1),
        remaining_time_seconds=(round(remaining_time, 1) if remaining_time is not None else None),
        remaining_time_ratio=round(remaining_ratio, 4),
        estimated_node_cycle_seconds=round(est_cycle, 1),
        estimated_remaining_cycles=(
            round(est_remaining_cycles, 2) if est_remaining_cycles is not None else None
        ),
        spend_confidence=round(confidence, 4),
        worker_share=round(clamped_worker, 4),
        oversight_share=round(clamped_oversight, 4),
        knowledge_share=round(clamped_knowledge, 4),
        non_execution_share=round(non_exec_share, 4),
        outer_spend_share=round(clamped_outer, 4),
        target_non_execution_share=round(target_non_exec, 4),
        target_knowledge_share=round(target_knowledge, 4),
        target_outer_share=round(target_outer, 4),
        overhead_dilation=round(dilation, 3),
        knowledge_overhead_dilation=round(knowledge_dilation, 3),
        outer_overhead_dilation=round(outer_dilation, 3),
        watchdog_fallback_seconds=int(wd_fallback),
        cold_start_stall_seconds=int(cold_stall),
        outer_min_review_gap_seconds=round(outer_min_gap, 1),
        outer_verification_horizon_seconds=int(outer_verif_horizon),
        proactive_knowledge_scout_allowed=proactive_kb_allowed,
        knowledge_scope_max_cards=kb_max_cards,
        default_knowledge_curation_interval=default_kb_interval,
    )


def resolve_session_proportional_pacing(
    session_dir: Path,
    *,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    eval_duration_p50_seconds: float | None = None,
    node_duration_p50_seconds: float | None = None,
    companion_session_directory: Path | None = None,
    configured_watchdog_default: int = 1800,
) -> ProportionalPacingSnapshot:
    """Resolve `ProportionalPacingSnapshot` for `session_dir` from single-owner coupled budgets & spend."""
    resolved = session_dir.expanduser().resolve()
    eff = resolve_effective_session_budget_and_usage(
        resolved,
        own_usage=usage,
        active_seconds=active_seconds,
        companion_session_directory=companion_session_directory,
    )
    split = compute_oversight_spend_breakdown(
        resolved,
        eff.own_usage,
        companion_session_directory=companion_session_directory,
        effective_budget=eff,
    )
    combined_total = eff.combined_usage.total
    outer_total = eff.own_usage.total if eff.is_outer_session else split.outer_total_usage
    if eff.is_coupled:
        if combined_total.cost_usd > 0.0:
            outer_share = outer_total.cost_usd / combined_total.cost_usd
        elif combined_total.total_tokens > 0:
            outer_share = outer_total.total_tokens / combined_total.total_tokens
        else:
            outer_share = 0.0
    else:
        outer_share = 0.0

    slot_source_dir = (
        companion_session_directory.expanduser().resolve()
        if eff.is_outer_session
        and companion_session_directory is not None
        and companion_session_directory.expanduser().is_dir()
        else resolved
    )
    return compute_proportional_pacing(
        time_budget_seconds=eff.budgets.time_budget,
        elapsed_seconds=eff.effective_elapsed_seconds,
        total_tokens=combined_total.total_tokens,
        worker_share=split.worker_share_pct / 100.0,
        oversight_share=split.oversight_share_pct / 100.0,
        knowledge_share=split.knowledge_share_pct / 100.0,
        outer_spend_share=outer_share,
        is_coupled_rsi=eff.is_coupled,
        eval_duration_p50_seconds=eval_duration_p50_seconds,
        node_duration_p50_seconds=node_duration_p50_seconds,
        explorer_slots=max(1, count_active_or_configured_explorer_slots(slot_source_dir)),
        configured_watchdog_default=configured_watchdog_default,
    )


def compute_oversight_spend_breakdown(
    session_dir: Path,
    usage: SessionUsageSummary,
    *,
    companion_session_directory: Path | None = None,
    effective_budget: EffectiveSessionBudgetSnapshot | None = None,
) -> OversightSpendBreakdown:
    """Split cumulative session (+ paired outer/inner RSI session) spend into workers vs oversight."""
    if effective_budget is not None:
        outer_session = effective_budget.is_outer_session
        outer_match = None if outer_session else effective_budget.companion_usage
        inner_match = effective_budget.companion_usage if outer_session else None
        is_coupled = effective_budget.is_coupled
    else:
        outer_session = is_outer_supervising_session(session_dir, usage)
        outer_match = (
            None
            if outer_session
            else find_outer_supervisor_usage(
                session_dir,
                companion_outer_directory=companion_session_directory,
            )
        )
        inner_match = (
            find_managed_inner_usage(
                session_dir,
                companion_inner_directory=companion_session_directory,
            )
            if outer_session
            else None
        )
        is_coupled = outer_session or (outer_match is not None)

    worker_usage = TokenUsage()
    oversight_usage = TokenUsage()
    role_buckets: dict[str, TokenUsage] = {}
    worker_usage, oversight_usage = accumulate_role_spend_buckets(
        usage,
        layer_is_outer=outer_session,
        is_coupled=is_coupled,
        worker_usage=worker_usage,
        oversight_usage=oversight_usage,
        role_buckets=role_buckets,
    )

    outer_name: str | None = None
    outer_total = TokenUsage()
    companion_label: str | None = None
    companion_name: str | None = None
    companion_total = TokenUsage()

    if outer_match is not None:
        outer_name, outer_summary = outer_match
        outer_total = outer_summary.total
        companion_label = "outer"
        companion_name = outer_name
        companion_total = outer_total
        worker_usage, oversight_usage = accumulate_role_spend_buckets(
            outer_summary,
            layer_is_outer=True,
            is_coupled=True,
            worker_usage=worker_usage,
            oversight_usage=oversight_usage,
            role_buckets=role_buckets,
        )
    elif inner_match is not None:
        inner_name, inner_summary = inner_match
        companion_label = "inner"
        companion_name = inner_name
        companion_total = inner_summary.total
        worker_usage, oversight_usage = accumulate_role_spend_buckets(
            inner_summary,
            layer_is_outer=False,
            is_coupled=True,
            worker_usage=worker_usage,
            oversight_usage=oversight_usage,
            role_buckets=role_buckets,
        )

    knowledge_usage = TokenUsage()
    for role_label, bucket in role_buckets.items():
        if role_label.lower().endswith("knowledge"):
            knowledge_usage = knowledge_usage.add(bucket)

    total_cost = worker_usage.cost_usd + oversight_usage.cost_usd + knowledge_usage.cost_usd
    total_tokens = (
        worker_usage.total_tokens + oversight_usage.total_tokens + knowledge_usage.total_tokens
    )
    if total_cost > 0.0:
        worker_pct = worker_usage.cost_usd / total_cost * 100.0
        oversight_pct = oversight_usage.cost_usd / total_cost * 100.0
        knowledge_pct = knowledge_usage.cost_usd / total_cost * 100.0
        basis = "usd"
    elif total_tokens > 0:
        worker_pct = worker_usage.total_tokens / total_tokens * 100.0
        oversight_pct = oversight_usage.total_tokens / total_tokens * 100.0
        knowledge_pct = knowledge_usage.total_tokens / total_tokens * 100.0
        basis = "tokens"
    else:
        worker_pct = 0.0
        oversight_pct = 0.0
        knowledge_pct = 0.0
        basis = "usd"
    non_exec_pct = oversight_pct + knowledge_pct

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
        companion_layer_label=companion_label,
        companion_session_name=companion_name,
        companion_total_usage=companion_total,
        knowledge_usage=knowledge_usage,
        knowledge_share_pct=knowledge_pct,
        non_execution_share_pct=non_exec_pct,
    )


def format_oversight_split_clause(spend_split: OversightSpendBreakdown) -> str:
    """Format worker vs oversight (`Watchdog` + `Checker` + `Supervisor`) and knowledge-sidecar share."""
    has_knowledge = (
        spend_split.knowledge_usage.total_tokens > 0 or spend_split.knowledge_usage.cost_usd > 0.0
    )
    if spend_split.share_basis == "tokens" and spend_split.total_usage.cost_usd <= 0.0:
        worker_value = format_token_count(spend_split.worker_usage.total_tokens)
        oversight_value = format_token_count(spend_split.oversight_usage.total_tokens)
        knowledge_value = format_token_count(spend_split.knowledge_usage.total_tokens)
        role_parts = ", ".join(
            f"{role} {format_token_count(bucket.total_tokens)}"
            for role, bucket in spend_split.oversight_by_role
        )
    else:
        worker_value = format_usd(spend_split.worker_usage.cost_usd)
        oversight_value = format_usd(spend_split.oversight_usage.cost_usd)
        knowledge_value = format_usd(spend_split.knowledge_usage.cost_usd)
        role_parts = ", ".join(
            f"{role} {format_usd(bucket.cost_usd)}"
            for role, bucket in spend_split.oversight_by_role
        )
    role_detail = f", broken down into {role_parts}" if role_parts else ""
    if has_knowledge:
        detail_clause = f"; overhead breakdown: {role_parts}" if role_parts else ""
        return (
            f"Work vs overhead spend: workers took {worker_value} ({spend_split.worker_share_pct:.1f}%), "
            f"oversight took {oversight_value} ({spend_split.oversight_share_pct:.1f}%), "
            f"and knowledge sidecar took {knowledge_value} ({spend_split.knowledge_share_pct:.1f}%)"
            f"{detail_clause}"
        )
    return (
        f"Work vs oversight spend: workers took {worker_value} ({spend_split.worker_share_pct:.1f}%) "
        f"and oversight took {oversight_value} ({spend_split.oversight_share_pct:.1f}%{role_detail})"
    )


def select_richer_session_usage(
    first: SessionUsageSummary,
    second: SessionUsageSummary | None,
) -> SessionUsageSummary:
    """Return whichever summary reports higher total tokens (breaking ties by higher USD cost)."""
    if second is not None and (
        second.total.total_tokens > first.total.total_tokens
        or (
            second.total.total_tokens == first.total.total_tokens
            and second.total.cost_usd > first.total.cost_usd
        )
    ):
        return second
    return first


def collect_richer_session_usage(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
) -> SessionUsageSummary:
    """Collect live transcript usage for `session_dir`, preferring saved `usage.json` only if richer."""
    live = collect_session_usage(session_dir, items=items)
    saved = read_saved_session_usage(session_dir)
    return select_richer_session_usage(live, saved)


def is_outer_supervising_session(session_dir: Path, usage: SessionUsageSummary) -> bool:
    """Return `True` when `session_dir` is a workflow-layer supervising session (`rsi-default`)."""
    if any(role.strip().lower() == "supervisor" for role in usage.by_role):
        return True
    checkpoint_data = read_checkpoint_json(session_dir)
    if "active_inner_session" in checkpoint_data or "managed_inner_sessions" in checkpoint_data:
        return True
    session_record = read_session_workflow_record(session_dir)
    if isinstance(session_record, Mapping):
        workflow_name = str(session_record.get("workflow_name") or "").strip()
        workflow_spec = str(session_record.get("workflow_spec") or "").strip()
        if workflow_name == "rsi-default" or workflow_spec == "rsi-default":
            return True
    return False


def canonicalize_oversight_role_label(role_name: str, *, layer_prefix: str = "") -> str:
    """Normalize supervisory role names (`outer Supervisor`, `inner Coordinator`, `inner Watchdog`)."""
    lower = role_name.strip().lower()
    if lower in ("watchdog", "auditor"):
        base_label = "Watchdog"
    elif lower in ("checker", "verifier"):
        base_label = "Checker"
    elif lower == "supervisor":
        base_label = "Supervisor"
    elif lower == "coordinator":
        base_label = "Coordinator"
    elif lower == "knowledge":
        base_label = "Knowledge"
    else:
        base_label = role_name.strip()
    return f"{layer_prefix} {base_label}".strip()


def _clamp_token_usage(usage: TokenUsage, ceiling: TokenUsage) -> TokenUsage:
    """Bound `usage` component-wise by `ceiling` so reclassifications preserve exact totals."""
    if (usage.total_tokens <= 0 and usage.cost_usd <= 0.0) or (
        ceiling.total_tokens <= 0 and ceiling.cost_usd <= 0.0
    ):
        return TokenUsage()
    input_tokens = min(usage.input_tokens, ceiling.input_tokens)
    cache_read_tokens = min(usage.cache_read_tokens, ceiling.cache_read_tokens)
    cache_write_tokens = min(usage.cache_write_tokens, ceiling.cache_write_tokens)
    output_tokens = min(usage.output_tokens, ceiling.output_tokens)
    clamped_total = input_tokens + cache_read_tokens + cache_write_tokens + output_tokens
    priced_tokens = min(usage.priced_tokens, ceiling.priced_tokens, clamped_total)
    unpriced_tokens = min(
        usage.unpriced_tokens,
        ceiling.unpriced_tokens,
        max(0, clamped_total - priced_tokens),
    )
    return TokenUsage(
        turns=min(usage.turns, ceiling.turns),
        input_tokens=input_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        output_tokens=output_tokens,
        cost_usd=min(usage.cost_usd, ceiling.cost_usd),
        priced_tokens=priced_tokens,
        unpriced_tokens=unpriced_tokens,
    )


def accumulate_role_spend_buckets(
    summary: SessionUsageSummary,
    *,
    layer_is_outer: bool,
    is_coupled: bool,
    worker_usage: TokenUsage,
    oversight_usage: TokenUsage,
    role_buckets: dict[str, TokenUsage],
) -> tuple[TokenUsage, TokenUsage]:
    """Partition one session's `SessionUsageSummary` into worker vs oversight vs knowledge-sidecar buckets."""
    layer_prefix = ("outer" if layer_is_outer else "inner") if is_coupled else ""
    if summary.by_role:
        for role_name, role_usage in summary.by_role.items():
            role_low = role_name.strip().lower()
            if role_low in OVERSIGHT_ROLE_NAMES:
                oversight_usage = oversight_usage.add(role_usage)
                canonical_label = canonicalize_oversight_role_label(
                    role_name,
                    layer_prefix=layer_prefix,
                )
                role_buckets[canonical_label] = role_buckets.get(
                    canonical_label,
                    TokenUsage(),
                ).add(role_usage)
            elif role_low in SIDECAR_KNOWLEDGE_ROLE_NAMES:
                canonical_label = canonicalize_oversight_role_label(
                    role_name,
                    layer_prefix=layer_prefix,
                )
                role_buckets[canonical_label] = role_buckets.get(
                    canonical_label,
                    TokenUsage(),
                ).add(role_usage)
            else:
                worker_usage = worker_usage.add(role_usage)
        kb_review = _clamp_token_usage(
            extract_summary_knowledge_review_usage(summary),
            sum_checker_role_usage(summary),
        )
        if kb_review.total_tokens > 0 or kb_review.cost_usd > 0.0:
            oversight_usage = oversight_usage.subtract(kb_review)
            checker_label = canonicalize_oversight_role_label("checker", layer_prefix=layer_prefix)
            if checker_label in role_buckets:
                role_buckets[checker_label] = role_buckets[checker_label].subtract(kb_review)
            kb_label = canonicalize_oversight_role_label("knowledge", layer_prefix=layer_prefix)
            role_buckets[kb_label] = role_buckets.get(kb_label, TokenUsage()).add(kb_review)
    elif layer_is_outer:
        oversight_usage = oversight_usage.add(summary.total)
        fallback_label = canonicalize_oversight_role_label(
            "Supervisor",
            layer_prefix=layer_prefix,
        )
        role_buckets[fallback_label] = role_buckets.get(
            fallback_label,
            TokenUsage(),
        ).add(summary.total)
    else:
        worker_usage = worker_usage.add(summary.total)
    return worker_usage, oversight_usage


@dataclass(frozen=True, slots=True)
class EffectiveSessionBudgetSnapshot:
    """Single-source-of-truth budget and merged real-time spend across coupled outer/inner RSI layers."""

    session_directory: Path
    authoritative_session_directory: Path
    is_coupled: bool
    is_outer_session: bool
    budgets: TaskBudgets
    own_usage: SessionUsageSummary
    combined_usage: SessionUsageSummary
    effective_elapsed_seconds: float
    outer_session_directory: Path | None = None
    managed_inner_directories: tuple[Path, ...] = ()
    companion_usage: tuple[str, SessionUsageSummary] | None = None


def parent_outer_session_path(session_dir: Path) -> Path:
    """Return `<session>/runtime/parent_outer_session.json` linking a managed inner session to its outer supervisor."""
    return session_dir / WorkflowConfig.RUNTIME_DIR_NAME / PARENT_OUTER_SESSION_FILENAME


def write_parent_outer_session_pointer(
    inner_session_dir: Path,
    outer_session_dir: Path,
) -> Path:
    """Persist a portable `parent_outer_session` pointer inside `inner_session_dir` without copying static budgets."""
    resolved_inner = inner_session_dir.resolve()
    resolved_outer = outer_session_dir.resolve()
    if resolved_inner == resolved_outer:
        raise ValueError("Managed inner session cannot point to itself as `parent_outer_session`.")
    pointer_path = parent_outer_session_path(resolved_inner)
    pointer_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "name": resolved_outer.name,
        "directory": str(resolved_outer),
    }
    write_private_text(pointer_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return pointer_path


def read_parent_outer_session_dir(
    inner_session_dir: Path,
    *,
    output_dir: Path | None = None,
) -> Path | None:
    """Read and relocate `<inner>/runtime/parent_outer_session.json` when present on disk."""
    resolved_inner = inner_session_dir.resolve()
    pointer_path = parent_outer_session_path(resolved_inner)
    if not pointer_path.is_file():
        return None
    with suppress(OSError, json.JSONDecodeError):
        payload = json.loads(pointer_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            return None
        default_out = (output_dir or resolved_inner.parent).resolve()
        raw_dir = str(payload.get("directory") or "").strip()
        raw_name = str(payload.get("name") or "").strip()
        for candidate_ref in (raw_dir, raw_name):
            if not candidate_ref:
                continue
            resolved_outer = resolve_session_reference_directory(default_out, candidate_ref)
            if resolved_outer is not None and resolved_outer != resolved_inner:
                return resolved_outer
    return None


def find_managed_inner_directories(
    outer_session_dir: Path,
    *,
    companion_inner_directory: Path | None = None,
) -> tuple[Path, ...]:
    """Return deduplicated on-disk managed inner session directories recorded on `outer_session_dir`."""
    raw_refs: list[str] = []
    if companion_inner_directory is not None and companion_inner_directory.is_dir():
        raw_refs.append(str(companion_inner_directory))
    checkpoint_data = read_checkpoint_json(outer_session_dir)
    active_ref = checkpoint_data.get("active_inner_session")
    if isinstance(active_ref, str) and active_ref.strip():
        raw_refs.append(active_ref.strip())
    managed_refs = checkpoint_data.get("managed_inner_sessions")
    if isinstance(managed_refs, list):
        raw_refs.extend(ref.strip() for ref in managed_refs if isinstance(ref, str) and ref.strip())
    if not raw_refs:
        return ()

    outer_resolved = outer_session_dir.resolve()
    parent_dir = outer_resolved.parent
    resolved_dirs: list[Path] = []
    seen_resolved: set[Path] = set()
    for ref in raw_refs:
        candidate = resolve_session_reference_directory(parent_dir, ref)
        if candidate is None or candidate in seen_resolved or candidate == outer_resolved:
            continue
        seen_resolved.add(candidate)
        resolved_dirs.append(candidate)
    return tuple(resolved_dirs)


def _merge_usage_summaries(summaries: Sequence[SessionUsageSummary]) -> SessionUsageSummary:
    """Sum `total`, `by_role`, `by_harness`, and `knowledge_review_usage` across coupled RSI sessions."""
    merged_total = TokenUsage()
    merged_by_role: dict[str, TokenUsage] = {}
    merged_by_harness: dict[str, TokenUsage] = {}
    merged_kb_review = TokenUsage()
    max_active_seconds = 0.0
    total_exp_seconds = 0
    total_unit_seconds = 0
    for item in summaries:
        merged_total = merged_total.add(item.total)
        merged_kb_review = merged_kb_review.add(
            _clamp_token_usage(
                extract_summary_knowledge_review_usage(item),
                sum_checker_role_usage(item),
            )
        )
        for role_name, role_usage in item.by_role.items():
            merged_by_role[role_name] = merged_by_role.get(role_name, TokenUsage()).add(role_usage)
        for harness_name, harness_usage in item.by_harness.items():
            merged_by_harness[harness_name] = merged_by_harness.get(
                harness_name,
                TokenUsage(),
            ).add(harness_usage)
        max_active_seconds = max(max_active_seconds, float(item.active_seconds or 0.0))
        total_exp_seconds += int(item.experiment_seconds or 0)
        total_unit_seconds += int(item.experiment_unit_seconds or 0)
    return SessionUsageSummary(
        total=merged_total,
        by_role=merged_by_role,
        by_harness=merged_by_harness,
        knowledge_review_usage=merged_kb_review,
        active_seconds=max_active_seconds,
        experiment_seconds=total_exp_seconds,
        experiment_unit_seconds=total_unit_seconds,
    )


def find_managed_inner_usage(
    outer_session_dir: Path,
    *,
    companion_inner_directory: Path | None = None,
) -> tuple[str, SessionUsageSummary] | None:
    """Resolve and aggregate usage across managed inner sessions recorded on an outer RSI session."""
    resolved_dirs = find_managed_inner_directories(
        outer_session_dir,
        companion_inner_directory=companion_inner_directory,
    )
    if not resolved_dirs:
        return None
    summaries = [collect_richer_session_usage(inner_dir) for inner_dir in resolved_dirs]
    label = (
        resolved_dirs[0].name
        if len(resolved_dirs) == 1
        else f"{resolved_dirs[0].name} (+{len(resolved_dirs) - 1})"
    )
    return label, _merge_usage_summaries(summaries)


def find_outer_supervisor_directory(
    inner_session_dir: Path,
    *,
    companion_outer_directory: Path | None = None,
) -> Path | None:
    """Locate the outer `rsi-default` session directory managing `inner_session_dir`, preferring `parent_outer_session.json`."""
    inner_resolved = inner_session_dir.resolve()
    if companion_outer_directory is not None and companion_outer_directory.is_dir():
        outer_resolved = companion_outer_directory.resolve()
        if outer_resolved != inner_resolved:
            return outer_resolved

    pointer_outer = read_parent_outer_session_dir(inner_resolved)
    if pointer_outer is not None:
        return pointer_outer

    search_roots: list[Path] = []
    if inner_resolved.parent.is_dir():
        search_roots.append(inner_resolved.parent)
    if len(inner_resolved.parents) >= 3:
        sandbox_sibling_outputs = inner_resolved.parents[2] / "outputs"
        if sandbox_sibling_outputs.is_dir() and sandbox_sibling_outputs not in search_roots:
            search_roots.append(sandbox_sibling_outputs)

    inner_name = inner_resolved.name
    inner_resolved_str = str(inner_resolved)
    scanned = 0
    for root_dir in search_roots:
        with suppress(OSError):
            for candidate in sorted(root_dir.iterdir(), key=lambda entry: entry.name):
                if scanned >= MAX_SIBLING_OUTER_SESSION_SCAN:
                    return None
                if not candidate.is_dir() or candidate.resolve() == inner_resolved:
                    continue
                scanned += 1
                checkpoint_data = read_checkpoint_json(candidate)
                if not checkpoint_data:
                    continue
                refs: list[str] = []
                active_ref = checkpoint_data.get("active_inner_session")
                if isinstance(active_ref, str) and active_ref.strip():
                    refs.append(active_ref.strip())
                managed_refs = checkpoint_data.get("managed_inner_sessions")
                if isinstance(managed_refs, list):
                    refs.extend(
                        ref.strip() for ref in managed_refs if isinstance(ref, str) and ref.strip()
                    )
                if not refs:
                    continue
                for ref in refs:
                    if ref in (inner_name, inner_resolved_str) or Path(ref).name == inner_name:
                        return candidate.resolve()
                    target_dir = resolve_session_reference_directory(candidate.parent, ref)
                    if target_dir is not None and target_dir == inner_resolved:
                        return candidate.resolve()
    return None


def find_outer_supervisor_usage(
    inner_session_dir: Path,
    *,
    companion_outer_directory: Path | None = None,
) -> tuple[str, SessionUsageSummary] | None:
    """Locate the outer `rsi-default` session managing `inner_session_dir` and return its usage."""
    outer_dir = find_outer_supervisor_directory(
        inner_session_dir,
        companion_outer_directory=companion_outer_directory,
    )
    if outer_dir is None:
        return None
    return outer_dir.name, collect_richer_session_usage(outer_dir)


def read_persisted_elapsed_seconds(session_dir: Path) -> float:
    """Read `<session>/runtime/task/elapsed.json` without instantiating a mutable `Task` clock.

    Called by coupled budget resolvers, team-queueing collectors, and read-only telemetry
    snapshot loaders. Returns elapsed active seconds (`>= 0.0`) with zero disk mutations;
    falls back to `0.0` when the persisted file is missing, unreadable, or malformed.
    """
    elapsed_path = (
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME / TASK_ELAPSED_FILENAME
    )
    if not elapsed_path.is_file():
        return 0.0
    with suppress(OSError, json.JSONDecodeError, TypeError, ValueError):
        payload = json.loads(elapsed_path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            raw_val = payload.get("elapsed_seconds")
            if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                return max(0.0, float(raw_val))
    return 0.0


def resolve_effective_session_budget_and_usage(
    session_dir: Path,
    *,
    own_usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    companion_session_directory: Path | None = None,
) -> EffectiveSessionBudgetSnapshot:
    """Resolve authoritative `TaskBudgets` and merged real-time spend across coupled outer/inner RSI sessions.

    When `session_dir` is an outer `rsi-default` session or a managed inner session linked via
    `parent_outer_session.json` (or outer `checkpoint.json`), budget ceilings read directly from the
    outer session's latest `TaskRevision` while usage sums the outer session plus every current and
    historical managed inner session on disk.
    """
    resolved_session = session_dir.resolve()
    local_usage = (
        select_richer_session_usage(own_usage, read_saved_session_usage(resolved_session))
        if own_usage is not None
        else collect_richer_session_usage(resolved_session)
    )
    is_outer = is_outer_supervising_session(resolved_session, local_usage)
    outer_dir = (
        resolved_session
        if is_outer
        else find_outer_supervisor_directory(
            resolved_session,
            companion_outer_directory=companion_session_directory,
        )
    )

    if outer_dir is None:
        elapsed = (
            float(active_seconds)
            if active_seconds is not None
            else float(
                local_usage.active_seconds or read_persisted_elapsed_seconds(resolved_session)
            )
        )
        return EffectiveSessionBudgetSnapshot(
            session_directory=resolved_session,
            authoritative_session_directory=resolved_session,
            is_coupled=False,
            is_outer_session=False,
            budgets=read_task_budgets(resolved_session),
            own_usage=local_usage,
            combined_usage=local_usage,
            effective_elapsed_seconds=elapsed,
            outer_session_directory=None,
            managed_inner_directories=(),
            companion_usage=None,
        )

    inner_dirs = list(
        find_managed_inner_directories(
            outer_dir,
            companion_inner_directory=(
                companion_session_directory if is_outer else resolved_session
            ),
        )
    )
    if not is_outer and resolved_session not in inner_dirs:
        inner_dirs.append(resolved_session)

    outer_usage = local_usage if is_outer else collect_richer_session_usage(outer_dir)
    inner_summaries: list[SessionUsageSummary] = []
    for inner_dir in inner_dirs:
        if inner_dir == resolved_session and not is_outer:
            inner_summaries.append(local_usage)
        else:
            inner_summaries.append(collect_richer_session_usage(inner_dir))
    combined_usage = _merge_usage_summaries([outer_usage, *inner_summaries])
    companion_usage: tuple[str, SessionUsageSummary] | None
    if is_outer:
        if inner_dirs:
            inner_label = (
                inner_dirs[0].name
                if len(inner_dirs) == 1
                else f"{inner_dirs[0].name} (+{len(inner_dirs) - 1})"
            )
            companion_usage = (inner_label, _merge_usage_summaries(inner_summaries))
        else:
            companion_usage = None
    else:
        companion_usage = (outer_dir.name, outer_usage)

    outer_budgets = read_task_budgets(outer_dir)
    if (
        outer_budgets.cost_budget is None
        and outer_budgets.token_budget is None
        and outer_budgets.time_budget is None
        and not outer_budgets.harness_budgets
        and not is_outer
    ):
        outer_budgets = read_task_budgets(resolved_session)

    outer_elapsed = float(outer_usage.active_seconds or read_persisted_elapsed_seconds(outer_dir))
    local_elapsed = (
        float(active_seconds)
        if active_seconds is not None
        else float(local_usage.active_seconds or read_persisted_elapsed_seconds(resolved_session))
    )
    effective_elapsed = max(outer_elapsed, local_elapsed)

    return EffectiveSessionBudgetSnapshot(
        session_directory=resolved_session,
        authoritative_session_directory=outer_dir,
        is_coupled=True,
        is_outer_session=is_outer,
        budgets=outer_budgets,
        own_usage=local_usage,
        combined_usage=combined_usage,
        effective_elapsed_seconds=effective_elapsed,
        outer_session_directory=outer_dir,
        managed_inner_directories=tuple(inner_dirs),
        companion_usage=companion_usage,
    )


def resolve_session_reference_directory(
    default_output_dir: Path,
    raw_reference: str,
) -> Path | None:
    """Resolve a session name or path reference to an existing on-disk session directory."""
    cleaned = raw_reference.strip()
    if not cleaned or cleaned in {".", ".."}:
        return None
    normalized = cleaned.replace("\\", "/").rstrip("/")
    foreign_path = is_foreign_os_path(cleaned)
    if not foreign_path:
        direct_candidate = safe_expanduser(cleaned)
        if (
            direct_candidate is not None
            and ("/" in normalized or direct_candidate.is_absolute())
            and direct_candidate.is_dir()
        ):
            return direct_candidate.resolve()
    leaf_name = normalized.rsplit("/", 1)[-1].strip()
    if not leaf_name or leaf_name in {".", ".."}:
        return None
    sibling_candidate = default_output_dir / leaf_name
    if sibling_candidate.is_dir():
        return sibling_candidate.resolve()
    coupled_sandbox = default_output_dir.parent / "coupled_inner" / "outputs" / leaf_name
    if coupled_sandbox.is_dir():
        return coupled_sandbox.resolve()
    return None


def read_checkpoint_json(session_dir: Path) -> dict[str, object]:
    """Read `<session>/runtime/workflow/checkpoint.json` if present without mutating state."""
    checkpoint_file = (
        session_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not checkpoint_file.is_file():
        return {}
    with suppress(OSError, json.JSONDecodeError):
        raw = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k): v for k, v in raw.items()}
    return {}


def resolve_session_workflow_and_external_refs(
    session_dir: Path,
    *,
    checkpoint_data: Mapping[str, object] | None = None,
    workflow_name: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Resolve `(canonical_workflow_name, session_external_primary_references)` from `session_dir`."""
    ckpt = checkpoint_data if checkpoint_data is not None else read_checkpoint_json(session_dir)
    raw_refs = ckpt.get("external_primary_references")
    ext_refs = (
        tuple(r.strip() for r in raw_refs if isinstance(r, str) and r.strip())
        if isinstance(raw_refs, list)
        else ()
    )
    clean_wf = workflow_name.strip().lower()
    if not clean_wf:
        rec = read_session_workflow_record(session_dir)
        if isinstance(rec, Mapping):
            clean_wf = (
                str(rec.get("workflow_name") or rec.get("workflow_spec") or "").strip().lower()
            )
    if not clean_wf:
        if (
            "external_primary_references" in ckpt
            or "planned_slices" in ckpt
            or "maintainer_name" in ckpt
        ):
            clean_wf = "forersi-maintain"
        elif (
            "managed_inner_sessions" in ckpt
            or "supervisor_review_number" in ckpt
            or "active_inner_session" in ckpt
        ):
            clean_wf = "rsi-default"
    return clean_wf, ext_refs


def redact_worker_budget_figures(text: str) -> str:
    """Strip explicit USD dollar figures from worker-visible `branch_stop_reason` strings.

    Called by workflow stop and retirement paths (`BaseWorkflow`, `TaskPoolWorkflow`,
    `LeadCheckerPoolWorkflow`, `TaskDefaultWorkflow`, and `lease_teardown`) so global spend
    dollars remain confined to supervisory/orchestration layers.
    """
    if not text or ("$" not in text and "USD" not in text):
        return text
    without_parens = re.sub(r"\s*\([^()\n]*(?:\$\d|\bUSD\b)[^()\n]*\)", "", text)
    redacted = re.sub(
        r"(?:<=|>=|<|>|~)?\$\d[\d,]*(?:\.\d+)?(?:\s*USD)?|\b\d[\d,]*(?:\.\d+)?\s*USD\b",
        "configured budget",
        without_parens,
    )
    return " ".join(redacted.split()).strip()
