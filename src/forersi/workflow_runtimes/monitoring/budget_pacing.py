# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-layer worker vs supervisory LLM spend accounting and existing-session link resolution.

Partitions single-session and two-layer (`rsi-default` outer + managed inner task session) usage
summaries into worker roles (`Explorer`, `Experimenter`, `Maintainer`) vs supervisory and blind
review roles (`outer Supervisor`, `outer Watchdog`, `outer Checker`, `inner Watchdog`,
`inner Checker`), ensuring live subworkflow transcripts are never masked by older saved summaries.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
    normalize_harness_usage_map,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig, user_state_dir
from forersi.sessions.location import (
    is_foreign_os_path,
    read_session_workflow_record,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_KNOWLEDGE_CURATION_INTERVAL,
    TASK_DIR_NAME,
    TASK_ELAPSED_FILENAME,
    TaskBudgets,
    normalize_budget_harness_key,
    read_task_budgets,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

_OVERSIGHT_ROLE_NAMES: frozenset[str] = frozenset(
    {"coordinator", "watchdog", "auditor", "checker", "verifier", "supervisor"}
)
_SIDECAR_KNOWLEDGE_ROLE_NAMES: frozenset[str] = frozenset({"knowledge"})
DEFAULT_COMBINED_COST_BUDGET_USD = 80.0
PARENT_OUTER_SESSION_FILENAME = "parent_outer_session.json"
OPERATOR_PAUSE_STATE_DIR_NAME = "operator_pause"
MAX_SIBLING_OUTER_SESSION_SCAN = 128
REFERENCE_HORIZON_SECONDS = 3600.0
_SPEND_CONFIDENCE_TOKENS = 200_000.0
_MIN_PROACTIVE_KNOWLEDGE_CYCLES = 1.25
_PROACTIVE_INFRA_PAYBACK_SECONDS = 180.0
_LLM_ORCHESTRATION_OVERHEAD_SECONDS = 35.0

__all__ = [
    "DEFAULT_COMBINED_COST_BUDGET_USD",
    "PARENT_OUTER_SESSION_FILENAME",
    "EffectiveSessionBudgetSnapshot",
    "OperatorPauseState",
    "OversightSpendBreakdown",
    "ProportionalPacingSnapshot",
    "arm_operator_pause_after_cost",
    "check_and_latch_operator_pause_state",
    "clear_triggered_operator_pause_state",
    "collect_richer_session_usage",
    "compute_oversight_spend_breakdown",
    "compute_proportional_pacing",
    "ensure_inner_session_attachable",
    "exhausted_budget_axes",
    "find_managed_inner_directories",
    "format_oversight_split_clause",
    "is_outer_supervising_session",
    "is_owned_by_outer_session",
    "operator_pause_state_path",
    "parent_outer_session_path",
    "read_operator_pause_state",
    "read_parent_outer_session_dir",
    "resolve_effective_session_budget_and_usage",
    "write_parent_outer_session_pointer",
]


@dataclass(frozen=True, slots=True)
class OperatorPauseState:
    """Operator-only segmented spend pause threshold stored strictly under `<user_state_dir>`."""

    pause_after_cost_usd: float
    baseline_cost_usd: float
    target_cost_usd: float
    triggered: bool = False
    triggered_at_cost_usd: float | None = None
    triggered_at_utc: str | None = None

    @property
    def active_target_cost_usd(self) -> float | None:
        """Return the armed cumulative USD target while untriggered, or `None` once triggered."""
        return None if self.triggered else self.target_cost_usd

    @property
    def triggered_pause(self) -> tuple[float, float] | None:
        """Return `(triggered_at_cost_usd, target_cost_usd)` when latched, else `None`."""
        if self.triggered and self.triggered_at_cost_usd is not None:
            return (self.triggered_at_cost_usd, self.target_cost_usd)
        return None


def exhausted_budget_axes(
    budgets: TaskBudgets,
    usage: SessionUsageSummary,
) -> tuple[bool, bool]:
    """Return `(cost_exhausted, token_exhausted)` across overall and per-harness caps."""
    cost_exhausted = budgets.cost_budget is not None and usage.total.cost_usd >= budgets.cost_budget
    token_exhausted = (
        budgets.token_budget is not None and usage.total.total_tokens >= budgets.token_budget
    )
    normalized_usage = normalize_harness_usage_map(usage.by_harness)
    for raw_key, cap in budgets.harness_budgets.items():
        harness_usage = normalized_usage.get(normalize_budget_harness_key(raw_key))
        cost_exhausted = cost_exhausted or (
            cap.cost_budget is not None
            and (harness_usage.cost_usd if harness_usage else 0.0) >= cap.cost_budget
        )
        token_exhausted = token_exhausted or (
            cap.token_budget is not None
            and (harness_usage.total_tokens if harness_usage else 0) >= cap.token_budget
        )
    if not cost_exhausted and not token_exhausted:
        return (
            (False, True)
            if (budgets.token_budget is not None and budgets.cost_budget is None)
            else (True, False)
        )
    return (cost_exhausted, token_exhausted)


def operator_pause_state_path(session_dir: Path) -> Path:
    """Return `<user_state_dir>/operator_pause/<sha256>.json`, physically invisible to session agents."""
    digest = hashlib.sha256(str(session_dir.expanduser().resolve()).encode("utf-8")).hexdigest()[
        :24
    ]
    return user_state_dir() / OPERATOR_PAUSE_STATE_DIR_NAME / f"{digest}.json"


def _read_num(raw: Mapping[str, object], key: str) -> float | None:
    val = raw.get(key)
    return float(val) if isinstance(val, int | float) and not isinstance(val, bool) else None


def read_operator_pause_state(session_dir: Path) -> OperatorPauseState | None:
    """Read the operator-only segmented pause state for `session_dir`, or `None` when absent."""
    state_path = operator_pause_state_path(session_dir)
    if not state_path.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            return None
        pause_after = _finite_positive(_read_num(raw, "pause_after_cost_usd"))
        target_cost = _finite_positive(_read_num(raw, "target_cost_usd"))
        if pause_after is None or target_cost is None:
            return None
        trig_cost = _read_num(raw, "triggered_at_cost_usd")
        raw_utc = raw.get("triggered_at_utc")
        return OperatorPauseState(
            pause_after_cost_usd=pause_after,
            baseline_cost_usd=_finite_non_negative(_read_num(raw, "baseline_cost_usd")),
            target_cost_usd=target_cost,
            triggered=bool(raw.get("triggered", False)),
            triggered_at_cost_usd=_finite_non_negative(trig_cost)
            if trig_cost is not None
            else None,
            triggered_at_utc=raw_utc.strip()
            if isinstance(raw_utc, str) and raw_utc.strip()
            else None,
        )
    return None


def _write_operator_pause_state(session_dir: Path, state: OperatorPauseState) -> Path:
    """Persist `state` privately (`0o600`) under `<user_state_dir>/operator_pause/`."""
    state_path = operator_pause_state_path(session_dir)
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "pause_after_cost_usd": round(state.pause_after_cost_usd, 6),
        "baseline_cost_usd": round(state.baseline_cost_usd, 6),
        "target_cost_usd": round(state.target_cost_usd, 6),
        "triggered": state.triggered,
        "triggered_at_cost_usd": (
            round(state.triggered_at_cost_usd, 6)
            if state.triggered_at_cost_usd is not None
            else None
        ),
        "triggered_at_utc": state.triggered_at_utc,
    }
    write_private_text(state_path, json.dumps(payload, indent=2) + "\n")
    return state_path


def arm_operator_pause_after_cost(
    session_dir: Path,
    pause_after_cost_usd: float,
    *,
    current_cost_usd: float | None = None,
) -> OperatorPauseState:
    """Arm an operator-only pause segment of `pause_after_cost_usd` above current spend."""
    delta = _finite_positive(pause_after_cost_usd)
    if delta is None:
        raise ValueError("--pause-after-cost must be a positive USD amount.")
    resolved = session_dir.resolve()
    baseline = (
        _finite_non_negative(current_cost_usd)
        if current_cost_usd is not None
        else (
            resolve_effective_session_budget_and_usage(resolved).combined_usage.total.cost_usd
            if resolved.is_dir()
            else 0.0
        )
    )
    state = OperatorPauseState(
        pause_after_cost_usd=delta,
        baseline_cost_usd=baseline,
        target_cost_usd=baseline + delta,
    )
    _write_operator_pause_state(session_dir, state)
    return state


def clear_triggered_operator_pause_state(session_dir: Path) -> None:
    """Unlink the operator pause state file on resume once its prior segment triggered."""
    if (existing := read_operator_pause_state(session_dir)) is not None and existing.triggered:
        with suppress(OSError):
            operator_pause_state_path(session_dir).unlink(missing_ok=True)


def check_and_latch_operator_pause_state(
    session_dir: Path,
    *,
    current_cost_usd: float,
) -> OperatorPauseState | None:
    """Latch `triggered=True` and return the state once `current_cost_usd >= target_cost_usd`."""
    state = read_operator_pause_state(session_dir)
    if state is None or state.triggered:
        return None
    observed = _finite_non_negative(current_cost_usd)
    if observed < state.target_cost_usd:
        return None
    latched = OperatorPauseState(
        pause_after_cost_usd=state.pause_after_cost_usd,
        baseline_cost_usd=state.baseline_cost_usd,
        target_cost_usd=state.target_cost_usd,
        triggered=True,
        triggered_at_cost_usd=observed,
        triggered_at_utc=datetime.now(UTC).isoformat(),
    )
    _write_operator_pause_state(session_dir, latched)
    return latched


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
    primary_study_target_sources: int
    primary_study_target_leads: int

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

    outer_base_gap = max(est_cycle, 180.0 + 420.0 * h_scale)
    outer_min_gap = outer_base_gap * outer_dilation
    if valid_budget is not None:
        outer_min_gap = min(outer_min_gap, max(120.0, valid_budget * 0.55))

    outer_verif_horizon = round(max(est_cycle * 1.25, 180.0 + 300.0 * h_scale))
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
    study_sources = max(1, round(1.0 + 13.0 * h_scale))
    study_leads = max(3, round(3.0 + 27.0 * h_scale))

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
        primary_study_target_sources=study_sources,
        primary_study_target_leads=study_leads,
    )


def compute_oversight_spend_breakdown(
    session_dir: Path,
    usage: SessionUsageSummary,
    *,
    companion_session_directory: Path | None = None,
) -> OversightSpendBreakdown:
    """Split cumulative session (+ paired outer/inner RSI session) spend into workers vs oversight."""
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


def collect_richer_session_usage(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
) -> SessionUsageSummary:
    """Collect live transcript usage for `session_dir`, preferring saved `usage.json` only if richer."""
    live = collect_session_usage(session_dir, items=items)
    saved = read_saved_session_usage(session_dir)
    if saved is not None and (
        saved.total.total_tokens > live.total.total_tokens
        or (
            saved.total.total_tokens == live.total.total_tokens
            and saved.total.cost_usd > live.total.cost_usd
        )
    ):
        return saved
    return live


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
            if role_low in _OVERSIGHT_ROLE_NAMES:
                oversight_usage = oversight_usage.add(role_usage)
                canonical_label = canonicalize_oversight_role_label(
                    role_name,
                    layer_prefix=layer_prefix,
                )
                role_buckets[canonical_label] = role_buckets.get(
                    canonical_label,
                    TokenUsage(),
                ).add(role_usage)
            elif role_low in _SIDECAR_KNOWLEDGE_ROLE_NAMES:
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
    prefer_sibling: bool = False,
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
            resolved_outer = _resolve_session_reference_directory(
                default_out,
                candidate_ref,
                prefer_sibling=prefer_sibling,
            )
            if resolved_outer is not None and resolved_outer != resolved_inner:
                return resolved_outer
    return None


def is_owned_by_outer_session(
    inner_session_dir: Path,
    outer_session_dir: Path,
) -> bool:
    """Return `True` when `inner_session_dir` is unowned or points to `outer_session_dir`."""
    resolved_outer = outer_session_dir.resolve()
    owner = read_parent_outer_session_dir(inner_session_dir)
    return owner is None or owner == resolved_outer


def ensure_inner_session_attachable(
    inner_session_dir: Path,
    requesting_outer_dir: Path,
) -> None:
    """Reject attaching `inner_session_dir` while a different live outer session owns it."""
    from forersi.workflow_runtimes.types import WorkflowState
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    resolved_inner = inner_session_dir.resolve()
    resolved_outer = requesting_outer_dir.resolve()
    prev_outer = read_parent_outer_session_dir(resolved_inner)
    if prev_outer is None or prev_outer == resolved_outer:
        return
    rec = WorkflowRunner.read_workflow_session(prev_outer)
    if (
        isinstance(rec, Mapping)
        and str(rec.get("state") or "").strip().lower() == WorkflowState.RUNNING.value
    ):
        raise ValueError(
            f"Inner session {resolved_inner.name!r} is currently managed by running outer "
            f"session {prev_outer.name!r}; stop or pause {prev_outer.name!r} first."
        )


def find_managed_inner_directories(
    outer_session_dir: Path,
    *,
    companion_inner_directory: Path | None = None,
) -> tuple[Path, ...]:
    """Return deduplicated on-disk managed inner session directories currently owned by `outer_session_dir`."""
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

    parent_dir = outer_session_dir.parent
    outer_resolved = outer_session_dir.resolve()
    resolved_dirs: list[Path] = []
    seen_resolved: set[Path] = set()
    for ref in raw_refs:
        candidate = _resolve_session_reference_directory(parent_dir, ref)
        if (
            candidate is None
            or candidate in seen_resolved
            or candidate == outer_resolved
            or not is_owned_by_outer_session(candidate, outer_resolved)
        ):
            continue
        seen_resolved.add(candidate)
        resolved_dirs.append(candidate)
    return tuple(resolved_dirs)


def _merge_usage_summaries(summaries: Sequence[SessionUsageSummary]) -> SessionUsageSummary:
    """Sum `total`, `by_role`, and `by_harness` across coupled outer and managed inner sessions."""
    merged_total = TokenUsage()
    merged_by_role: dict[str, TokenUsage] = {}
    merged_by_harness: dict[str, TokenUsage] = {}
    max_active_seconds = 0.0
    total_exp_seconds = 0
    total_unit_seconds = 0
    for item in summaries:
        merged_total = merged_total.add(item.total)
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


_OUTER_SUPERVISOR_NEGATIVE_CACHE: dict[Path, float] = {}
_OUTER_SUPERVISOR_NEGATIVE_TTL_SECONDS = 60.0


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
        _OUTER_SUPERVISOR_NEGATIVE_CACHE.pop(inner_resolved, None)
        return pointer_outer

    now_mono = time.monotonic()
    cached_miss_at = _OUTER_SUPERVISOR_NEGATIVE_CACHE.get(inner_resolved)
    if (
        cached_miss_at is not None
        and (now_mono - cached_miss_at) < _OUTER_SUPERVISOR_NEGATIVE_TTL_SECONDS
    ):
        return None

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
                    target_dir = _resolve_session_reference_directory(candidate.parent, ref)
                    if target_dir is not None and target_dir == inner_resolved:
                        _OUTER_SUPERVISOR_NEGATIVE_CACHE.pop(inner_resolved, None)
                        return candidate.resolve()
    _OUTER_SUPERVISOR_NEGATIVE_CACHE[inner_resolved] = now_mono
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


def _read_persisted_elapsed_seconds(session_dir: Path) -> float:
    """Read `<session>/runtime/task/elapsed.json` without instantiating a mutable `Task` clock."""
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
) -> EffectiveSessionBudgetSnapshot:
    """Resolve authoritative `TaskBudgets` and merged real-time spend across coupled outer/inner RSI sessions.

    When `session_dir` is an outer `rsi-default` session or a managed inner session linked via
    `parent_outer_session.json` (or outer `checkpoint.json`), budget ceilings read directly from the
    outer session's latest `TaskRevision` while usage sums the outer session plus every current and
    historical managed inner session on disk.
    """
    resolved_session = session_dir.resolve()
    local_usage = (
        own_usage if own_usage is not None else collect_richer_session_usage(resolved_session)
    )
    is_outer = is_outer_supervising_session(resolved_session, local_usage)
    outer_dir = resolved_session if is_outer else find_outer_supervisor_directory(resolved_session)

    if outer_dir is None:
        elapsed = (
            float(active_seconds)
            if active_seconds is not None
            else float(
                local_usage.active_seconds or _read_persisted_elapsed_seconds(resolved_session)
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
        )

    inner_dirs = list(
        find_managed_inner_directories(
            outer_dir,
            companion_inner_directory=None if is_outer else resolved_session,
        )
    )
    if not is_outer and resolved_session not in inner_dirs:
        inner_dirs.append(resolved_session)

    outer_usage = local_usage if is_outer else collect_richer_session_usage(outer_dir)
    component_summaries: list[SessionUsageSummary] = [outer_usage]
    for inner_dir in inner_dirs:
        if inner_dir == resolved_session and not is_outer:
            component_summaries.append(local_usage)
        else:
            component_summaries.append(collect_richer_session_usage(inner_dir))
    combined_usage = _merge_usage_summaries(component_summaries)

    outer_budgets = read_task_budgets(outer_dir)
    if (
        outer_budgets.cost_budget is None
        and outer_budgets.token_budget is None
        and outer_budgets.time_budget is None
        and not outer_budgets.harness_budgets
        and not is_outer
    ):
        outer_budgets = read_task_budgets(resolved_session)

    outer_elapsed = float(outer_usage.active_seconds or _read_persisted_elapsed_seconds(outer_dir))
    local_elapsed = (
        float(active_seconds)
        if active_seconds is not None
        else float(local_usage.active_seconds or _read_persisted_elapsed_seconds(resolved_session))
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
    )


def _resolve_session_reference_directory(
    default_output_dir: Path,
    raw_reference: str,
    *,
    prefer_sibling: bool = False,
) -> Path | None:
    """Resolve a session name or path reference to an existing on-disk session directory."""
    cleaned = raw_reference.strip()
    if not cleaned or cleaned in {".", ".."}:
        return None
    normalized = cleaned.replace("\\", "/").rstrip("/")
    foreign_path = is_foreign_os_path(cleaned)
    leaf_name = normalized.rsplit("/", 1)[-1].strip()
    if prefer_sibling and leaf_name and leaf_name not in {".", ".."}:
        sibling_candidate = default_output_dir / leaf_name
        if sibling_candidate.is_dir():
            return sibling_candidate.resolve()
    if not foreign_path:
        direct_candidate = Path(cleaned).expanduser()
        if ("/" in normalized or direct_candidate.is_absolute()) and direct_candidate.is_dir():
            return direct_candidate.resolve()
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
