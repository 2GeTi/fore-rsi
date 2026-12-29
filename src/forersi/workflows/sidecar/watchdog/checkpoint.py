# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `SidecarWatchdogCheckpoint`, wakeup policy, streak watermarks, and intervention ledger."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forersi.agent_runtimes.usage.summary import TokenUsage, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    count_trailing_zero_hardware_retirements,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_authorized_public_ref_roots,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.monitoring.activity_pulse import (
    InFlightWakeCriteria,
    MemberInFlightPulse,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    collect_richer_session_usage,
    compute_oversight_spend_breakdown,
    resolve_session_workflow_and_external_refs,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    count_settled_candidates_behind_external_reference,
    count_trailing_non_mature_candidates,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.types import SingleLineText

AUDITORS_WORKGROUP_NAME = "watchdogs"
DEFAULT_FRONTIER_STALL_THRESHOLD = 3
DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS = 90_000
_DEFAULT_WATCHDOG_STEP_CHURN_CALLS = 64
_DEFAULT_WATCHDOG_MICRO_SLICE_READS = 16
_DEFAULT_WATCHDOG_UNPROBED_WRITES = 6
_MAX_CHECKIN_HISTORY_SAMPLES = 24

_ROLLBACK_WATERMARK_FIELDS: set[str] = {
    "seen_target_profile_ready",
    "seen_experiment_runbook_ready",
    "seen_baseline_settled",
    "seen_settled_candidate_count",
    "seen_settled_node_ids",
    "seen_retired_streak_watermark",
    "seen_reference_lag_watermark",
    "seen_self_retire_streak_watermark",
    "seen_zero_hardware_retire_watermark",
    "seen_closed_door_streak_watermark",
    "seen_idle_queue_gap_watermark",
    "seen_stalled_queue_watermark",
    "seen_deterministic_fault_reason",
    "seen_idle_empty_hw_watermark",
    "seen_queue_backlog_watermark",
    "seen_zero_eval_burn_watermark",
    "seen_off_node_imbalance_watermark",
    "seen_low_disk_free_gib_watermark",
    "seen_experiment_blocker",
    "seen_target_settled_turns",
    "seen_inner_watchdog_stopped_state",
    "seen_inner_experiment_blocker",
    "seen_inner_deterministic_fault_reason",
    "seen_inner_retired_streak_watermark",
    "seen_inner_reference_lag_watermark",
    "seen_inner_self_retire_streak_watermark",
    "seen_inner_zero_hardware_retire_watermark",
    "seen_inner_closed_door_streak_watermark",
    "next_check_after_seconds",
    "next_check_at_epoch",
    "quiet_until_epoch",
    "snoozed_member_steps",
    "deferred_wake_reasons",
    "pending_urgent_wake_reasons",
}

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "DEFAULT_FRONTIER_STALL_THRESHOLD",
    "DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS",
    "PoolAnomalyStreaks",
    "SidecarWatchdogCheckpoint",
    "WatchdogCheckinSample",
    "WatchdogInterventionRecord",
    "WatchdogWakePolicy",
    "build_inflight_criteria",
    "capture_applied_interventions",
    "compute_pool_anomaly_streaks",
    "format_active_wake_policy_summary",
    "format_watchdog_self_utilization_telemetry",
    "member_matches_policy_list",
    "merge_pending_interventions",
    "normalize_watchdog_member_key",
    "read_pending_agent_inboxes",
    "reconcile_pending_interventions",
]


@dataclass(frozen=True, slots=True)
class PoolAnomalyStreaks:
    """Pure read-only snapshot of pool stagnation and external-grounding streak counters."""

    slots: int = 0
    retired_streak: int = 0
    self_retire_streak: int = 0
    zero_hw_streak: int = 0
    zero_hw_floor: int = 2
    reference_lag: int = 0
    closed_door_streak: int = 0


def compute_pool_anomaly_streaks(
    session_dir: Path,
    items: Sequence[ExplorationItem],
    *,
    zero_hw_multiplier: int = 1,
) -> PoolAnomalyStreaks:
    """Compute read-only pool anomaly streak counters from `session_dir` and `items`.

    Safe to run inside `asyncio.to_thread(...)` without touching `SidecarWatchdogCheckpoint`;
    callers apply the returned `PoolAnomalyStreaks` back on the event loop thread.
    """
    if not items:
        return PoolAnomalyStreaks()
    landmarks = read_reference_landmarks(session_dir)
    no_benchmarks = read_no_external_benchmarks_confirmed(session_dir)
    wf_name, session_ext_refs = resolve_session_workflow_and_external_refs(session_dir)
    slots = read_active_explorer_slot_count(session_dir)
    item_list = list(items)

    streak = max(
        count_trailing_non_mature_candidates(item_list),
        compute_settled_since_primary_advance(
            item_list,
            landmarks=landmarks,
            workflow_name=wf_name,
        ),
    )
    self_retire = measure_self_retire_escalation(item_list, active_explorer_slots=slots)
    zero_hw = count_trailing_zero_hardware_retirements(item_list)
    zero_hw_floor = max(2, slots) * max(1, zero_hw_multiplier)
    ref_lag = count_settled_candidates_behind_external_reference(session_dir, item_list)
    closed_door = count_trailing_closed_door_candidates(
        item_list,
        session_external_refs=session_ext_refs,
        no_external_benchmarks=no_benchmarks,
        workflow_name=wf_name,
        authorized_roots=read_authorized_public_ref_roots(session_dir),
    )
    return PoolAnomalyStreaks(
        slots=slots,
        retired_streak=streak,
        self_retire_streak=self_retire,
        zero_hw_streak=zero_hw,
        zero_hw_floor=zero_hw_floor,
        reference_lag=ref_lag,
        closed_door_streak=closed_door,
    )


def normalize_watchdog_member_key(raw_key: str) -> str:
    """Strip outer whitespace, single/double quotes, and backticks from a target member identifier."""
    cleaned = raw_key.strip()
    while len(cleaned) >= 2 and cleaned[0] in "'\"`" and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("'\"` \t\r\n")


def member_matches_policy_list(member: str, entries: Sequence[str]) -> bool:
    """Return whether `member` (`workgroup/agent`) matches any full or short name in `entries`."""
    if not entries:
        return False
    short = member.rsplit("/", 1)[-1]
    return any(entry in (member, short) for entry in entries)


class WatchdogInterventionRecord(BaseModel):
    """Physical baseline for one prior Watchdog intervention awaiting cross-turn follow-through."""

    model_config = ConfigDict(extra="ignore")

    review_number: int
    action: str
    target: str
    directive_summary: str
    message_fingerprint: str = ""
    baseline_step: str = ""
    baseline_item_ids: list[str] = Field(default_factory=list)
    baseline_turn_started_at: float | None = None
    baseline_tool_calls: int = 0
    baseline_exec_calls: int = 0
    baseline_write_calls: int = 0
    baseline_transcript_path: str = ""


class WatchdogCheckinSample(BaseModel):
    """Compact telemetry sample for one completed Watchdog check-in (`checkin_history`)."""

    model_config = ConfigDict(extra="ignore")

    review_number: int
    wall_epoch: float
    action: str
    is_reflection: bool = False
    is_intervention: bool = False
    report_published: bool = False
    horizon_mode: str = "normal"
    horizon_seconds: int | None = None
    wake_reasons: list[str] = Field(default_factory=list)


class WatchdogWakePolicy(BaseModel):
    """Self-controlled routine wakeup thresholds, quiet window, and member focus/snooze rules."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _strip_retired_growth_fields(cls, data: object) -> object:
        """Drop retired mid-turn workspace-growth threshold keys from older `checkpoint.json` files."""
        if isinstance(data, Mapping) and (
            "min_workspace_growth_added_lines" in data or "min_workspace_untracked_files" in data
        ):
            cleaned = dict(data)
            cleaned.pop("min_workspace_growth_added_lines", None)
            cleaned.pop("min_workspace_untracked_files", None)
            return cleaned
        return data

    min_quiet_seconds: int = Field(
        default=180,
        ge=0,
        le=1800,
        description=(
            "Routine quiet window in seconds (defaults to `180`s; pass `0` to disable) during which "
            "non-emergency routine signals (`step_churn`, `micro_slice`, `unprobed_edits`, routine "
            "`operator_intent_updated`, single-seat parks with active peers, and single-node "
            "settlements below `settle_batch_size`) stay buffered at zero tokens."
        ),
    )
    step_churn_tool_calls: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Override routine single-turn tool-call count wakeup stride (`0` disables; defaults "
            "to `64`, doubled to `128` on zero-micro-slice clean turns)."
        ),
    )
    max_turn_micro_slice_reads: int | None = Field(
        default=None,
        ge=0,
        description="Wake with `inflight_micro_slice_churn` after `N` `<=120`-line slice reads in a step (`0` disables; defaults to `16`).",
    )
    min_unprobed_writes: int | None = Field(
        default=None,
        ge=0,
        description="Override consecutive file-edit count without an execution probe (`0` disables; defaults to `6`).",
    )
    focus_members: list[SingleLineText] = Field(
        default_factory=list,
        description="Members under close follow-up; focused members bypass `min_quiet_seconds` and step-snoozes.",
    )
    snooze_members_until_step_change: list[SingleLineText] = Field(
        default_factory=list,
        description="Members whose current `(step, item_ids)` turn is approved, muting routine pulse wakeups until `(step, item_ids)` changes.",
    )
    unsnooze_members: list[SingleLineText] = Field(
        default_factory=list,
        description="Members to remove from active step-snoozes without clearing other snoozed members.",
    )
    settle_batch_size: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Wake after `N` newly settled substantive candidates accumulate (`1` wakes per candidate; `2`-`4` batches multi-slot waves).",
    )
    wake_on_intent_update: bool = Field(
        default=True,
        description="When `False`, routine `operator_intent_updated` edits stay buffered until the next scheduled or milestone check-in.",
    )
    frontier_stall_threshold: int = Field(
        default=DEFAULT_FRONTIER_STALL_THRESHOLD,
        ge=1,
        le=50,
        description="Consecutive non-advancing settled candidates (or external-reference lag / closed-door stride) before waking (`3` default).",
    )
    high_spend_zero_probe_tokens: int = Field(
        default=DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS,
        ge=0,
        description="Active turn token threshold (`>= 4` writes with `0` exec calls) before waking (`0` disables; `90000` default).",
    )

    @field_validator(
        "focus_members",
        "snooze_members_until_step_change",
        "unsnooze_members",
        mode="before",
    )
    @classmethod
    def _normalize_member_lists(cls, raw_members: object) -> object:
        """Normalize member keys and drop empty or duplicate entries."""
        if raw_members is None:
            return []
        if not isinstance(raw_members, Sequence) or isinstance(raw_members, str | bytes):
            return raw_members
        cleaned: list[str] = []
        for item in raw_members:
            if not isinstance(item, str):
                raise ValueError("Member list entries must be member name strings.")
            norm = normalize_watchdog_member_key(item)
            if norm and norm not in cleaned:
                cleaned.append(norm)
        return cleaned


class SidecarWatchdogCheckpoint(LeadCheckerCheckpoint):
    """Checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    auditor_name: str | None = None
    target_session: str | None = None
    review_number: int = 0
    observed_node_ids: list[str] = Field(default_factory=list)
    seen_target_profile_ready: bool = False
    seen_experiment_runbook_ready: bool = False
    seen_baseline_settled: bool = False
    seen_settled_candidate_count: int = 0
    seen_settled_node_ids: list[str] = Field(default_factory=list)
    seen_retired_streak_watermark: int = 0
    seen_reference_lag_watermark: int = 0
    seen_self_retire_streak_watermark: int = 0
    seen_zero_hardware_retire_watermark: int = 0
    seen_closed_door_streak_watermark: int = 0
    seen_idle_queue_gap_watermark: int = 0
    seen_stalled_queue_watermark: int = 0
    seen_deterministic_fault_reason: str = ""
    seen_idle_empty_hw_watermark: int = 0
    seen_queue_backlog_watermark: int = 0
    seen_zero_eval_burn_watermark: int = 0
    seen_off_node_imbalance_watermark: int = 0
    seen_low_disk_free_gib_watermark: float | None = None
    seen_reviewed_settled_ids: list[str] = Field(default_factory=list)
    seen_experiment_blocker: str = ""
    seen_target_settled_turns: int = 0
    seen_inner_watchdog_stopped_state: str = ""
    seen_inner_experiment_blocker: str = ""
    seen_inner_deterministic_fault_reason: str = ""
    seen_inner_retired_streak_watermark: int = 0
    seen_inner_reference_lag_watermark: int = 0
    seen_inner_self_retire_streak_watermark: int = 0
    seen_inner_zero_hardware_retire_watermark: int = 0
    seen_inner_closed_door_streak_watermark: int = 0
    initial_checkin_done: bool = False
    next_check_after_seconds: int | None = None
    next_check_at_epoch: float | None = None
    expected_delta_evidence: str = ""
    horizon_mode: str = "normal"
    prior_due_reason: str = ""
    last_heartbeat_summary: str = ""
    last_checkin_metrics: dict[str, int | float | str] = Field(default_factory=dict)
    last_reviewed_tree_digest: str = ""
    last_reviewed_file_digests: dict[str, str] = Field(default_factory=dict)
    wake_policy: WatchdogWakePolicy = Field(default_factory=WatchdogWakePolicy)
    quiet_until_epoch: float | None = None
    snoozed_member_steps: dict[str, tuple[str, list[str]]] = Field(default_factory=dict)
    deferred_wake_reasons: list[str] = Field(default_factory=list)
    pending_urgent_wake_reasons: list[str] = Field(default_factory=list)
    pending_interventions: list[WatchdogInterventionRecord] = Field(default_factory=list)
    watchdog_reflection_interval_override: int | None = None
    reflection_policy_revision: int = 0
    reflection_count: int = 0
    last_reflection_review_number: int = 0
    checkin_history: list[WatchdogCheckinSample] = Field(default_factory=list)

    def record_checkin_sample(
        self,
        *,
        review_number: int,
        wall_epoch: float,
        action: str,
        is_reflection: bool,
        is_intervention: bool,
        report_published: bool,
        horizon_mode: str,
        horizon_seconds: int | None,
        wake_reasons: Sequence[str],
    ) -> None:
        """Append one completed check-in sample while keeping `checkin_history` bounded."""
        if is_reflection:
            self.reflection_count = max(
                self.reflection_count,
                sum(1 for sample in self.checkin_history if sample.is_reflection),
            ) + 1
            self.last_reflection_review_number = max(
                self.last_reflection_review_number,
                review_number,
            )
        self.checkin_history.append(
            WatchdogCheckinSample(
                review_number=review_number,
                wall_epoch=wall_epoch,
                action=action,
                is_reflection=is_reflection,
                is_intervention=is_intervention,
                report_published=report_published,
                horizon_mode=horizon_mode,
                horizon_seconds=horizon_seconds,
                wake_reasons=list(wake_reasons)[:6],
            )
        )
        if len(self.checkin_history) > _MAX_CHECKIN_HISTORY_SAMPLES:
            self.checkin_history = self.checkin_history[-_MAX_CHECKIN_HISTORY_SAMPLES:]

    def snapshot_watermarks(self) -> dict[str, Any]:
        """Capture mutable wakeup watermarks before sleeping so aborted turns roll back cleanly."""
        return self.model_dump(mode="python", include=_ROLLBACK_WATERMARK_FIELDS)

    def restore_watermarks(self, snapshot: Mapping[str, Any]) -> None:
        """Restore pre-wait watermarks when an audit turn aborts before `decision_applied`."""
        for field_name, prior_val in snapshot.items():
            setattr(self, field_name, prior_val)

    def unseen_settled_candidates(
        self,
        settled_items: Sequence[ExplorationItem],
    ) -> list[ExplorationItem]:
        """Return settled candidates not yet reported to Watchdog, upgrading legacy count-only checkpoints."""
        if not self.seen_settled_node_ids and self.seen_settled_candidate_count > 0:
            self.seen_settled_node_ids = [
                item.exploration_id
                for item in settled_items[: self.seen_settled_candidate_count]
                if item.exploration_id
            ]
        seen_ids = set(self.seen_settled_node_ids)
        return [
            item
            for item in settled_items
            if item.exploration_id and item.exploration_id not in seen_ids
        ]

    def record_seen_settled_candidates(self, items: Sequence[ExplorationItem]) -> None:
        """Mark newly reported settled candidates as seen while keeping `seen_settled_candidate_count` aligned."""
        seen_ids = set(self.seen_settled_node_ids)
        for item in items:
            if item.exploration_id and item.exploration_id not in seen_ids:
                self.seen_settled_node_ids.append(item.exploration_id)
                seen_ids.add(item.exploration_id)
        self.seen_settled_candidate_count = len(self.seen_settled_node_ids)

    def reset_for_causal_replacement(self) -> None:
        """Clear prior observation, policy, snooze, and intervention state on causal Watchdog replacement."""
        self.observed_node_ids.clear()
        self.seen_reviewed_settled_ids.clear()
        self.wake_policy = WatchdogWakePolicy()
        self.quiet_until_epoch = None
        self.snoozed_member_steps.clear()
        self.deferred_wake_reasons.clear()
        self.pending_urgent_wake_reasons.clear()
        self.pending_interventions.clear()

    def sync_pool_anomaly_watermarks(
        self,
        session_dir: Path,
        items: Sequence[ExplorationItem],
        *,
        stall_step: int,
        base_stall_floor: int,
        zero_hw_multiplier: int = 1,
        check_closed_door: bool = True,
        inner: bool = False,
        precomputed_streaks: PoolAnomalyStreaks | None = None,
    ) -> None:
        """Advance streak watermarks for already-thresholded anomalies audited in a completed review.

        Sub-threshold streaks reset to `0` so the first crossing of `stall_step` still fires on
        future evaluations instead of being masked by intermediate settled-node check-ins.
        Must be called on the event loop thread owning this checkpoint; pass `precomputed_streaks`
        from `asyncio.to_thread(compute_pool_anomaly_streaks, ...)` to keep disk I/O off-loop.
        """
        if not items:
            return
        attr_prefix = "seen_inner_" if inner else "seen_"
        streaks = (
            precomputed_streaks
            if precomputed_streaks is not None
            else compute_pool_anomaly_streaks(
                session_dir,
                items,
                zero_hw_multiplier=zero_hw_multiplier,
            )
        )
        effective_step = max(1, int(stall_step))
        effective_floor = max(1, int(base_stall_floor))
        setattr(
            self,
            f"{attr_prefix}retired_streak_watermark",
            streaks.retired_streak if streaks.retired_streak >= effective_step else 0,
        )
        setattr(self, f"{attr_prefix}self_retire_streak_watermark", streaks.self_retire_streak)
        setattr(
            self,
            f"{attr_prefix}zero_hardware_retire_watermark",
            streaks.zero_hw_streak if streaks.zero_hw_streak >= streaks.zero_hw_floor else 0,
        )
        setattr(
            self,
            f"{attr_prefix}reference_lag_watermark",
            streaks.reference_lag if streaks.reference_lag >= effective_step else 0,
        )
        setattr(
            self,
            f"{attr_prefix}closed_door_streak_watermark",
            streaks.closed_door_streak
            if (
                check_closed_door
                and streaks.closed_door_streak >= max(effective_step, effective_floor, streaks.slots)
            )
            else 0,
        )

    def evaluate_pool_anomaly_streaks(
        self,
        session_dir: Path,
        items: Sequence[ExplorationItem],
        *,
        blocker: str,
        stall_step: int,
        base_stall_floor: int,
        zero_hw_multiplier: int = 1,
        check_closed_door: bool = True,
        allow_routine_streaks: bool = True,
        inner: bool = False,
        precomputed_streaks: PoolAnomalyStreaks | None = None,
    ) -> list[str]:
        """Advance pool blocker and routine streak watermarks uniformly on the event loop thread.

        Priority-0 `exploration_pool_blocked` always fires immediately; routine stagnation streaks
        (`frontier_stall_streak`, `external_reference_lag_streak`, self-retire, zero-hardware,
        and closed-door streaks) respect `allow_routine_streaks` so active `min_quiet_seconds`
        windows stay undisturbed until expiry or `horizon_mode='tight'`. Pass `precomputed_streaks`
        from `asyncio.to_thread(compute_pool_anomaly_streaks, ...)` to avoid blocking the loop.
        """
        attr_prefix = "seen_inner_" if inner else "seen_"
        reason_prefix = f"inner_session({session_dir.name}): " if inner else ""
        reasons: list[str] = []

        blocker_attr = f"{attr_prefix}experiment_blocker"
        if not blocker:
            setattr(self, blocker_attr, "")
        elif blocker != getattr(self, blocker_attr):
            setattr(self, blocker_attr, blocker)
            reasons.append(f"{reason_prefix}exploration_pool_blocked({blocker})")

        if not items or not allow_routine_streaks:
            return reasons

        streaks = (
            precomputed_streaks
            if precomputed_streaks is not None
            else compute_pool_anomaly_streaks(
                session_dir,
                items,
                zero_hw_multiplier=zero_hw_multiplier,
            )
        )

        retired_attr = f"{attr_prefix}retired_streak_watermark"
        if streaks.retired_streak == 0:
            setattr(self, retired_attr, 0)
        elif (
            streaks.retired_streak >= stall_step
            and streaks.retired_streak >= getattr(self, retired_attr) + stall_step
        ):
            setattr(self, retired_attr, streaks.retired_streak)
            reasons.append(
                f"{reason_prefix}frontier_stall_streak(non_advancing={streaks.retired_streak})"
            )

        sr_attr = f"{attr_prefix}self_retire_streak_watermark"
        if streaks.self_retire_streak == 0:
            setattr(self, sr_attr, 0)
        elif streaks.self_retire_streak > getattr(self, sr_attr):
            setattr(self, sr_attr, streaks.self_retire_streak)
            reasons.append(
                f"{reason_prefix}local_self_retire_without_promotion_streak("
                f"streak={streaks.self_retire_streak},slots={streaks.slots})"
            )

        zhw_attr = f"{attr_prefix}zero_hardware_retire_watermark"
        if streaks.zero_hw_streak < streaks.zero_hw_floor:
            setattr(self, zhw_attr, 0)
        elif streaks.zero_hw_streak > getattr(self, zhw_attr):
            setattr(self, zhw_attr, streaks.zero_hw_streak)
            reasons.append(
                f"{reason_prefix}zero_hardware_local_self_retire_streak("
                f"streak={streaks.zero_hw_streak},slots={streaks.slots})"
            )

        ref_attr = f"{attr_prefix}reference_lag_watermark"
        if streaks.reference_lag == 0:
            setattr(self, ref_attr, 0)
        elif (
            streaks.reference_lag >= stall_step
            and streaks.reference_lag >= getattr(self, ref_attr) + stall_step
        ):
            setattr(self, ref_attr, streaks.reference_lag)
            reasons.append(
                f"{reason_prefix}external_reference_lag_streak("
                f"settled_behind_reference={streaks.reference_lag})"
            )

        cd_attr = f"{attr_prefix}closed_door_streak_watermark"
        if streaks.closed_door_streak < base_stall_floor:
            setattr(self, cd_attr, 0)
        elif (
            check_closed_door
            and streaks.closed_door_streak >= max(stall_step, streaks.slots)
            and streaks.closed_door_streak >= getattr(self, cd_attr) + stall_step
        ):
            setattr(self, cd_attr, streaks.closed_door_streak)
            reasons.append(
                f"{reason_prefix}closed_door_zero_external_ref_streak("
                f"streak={streaks.closed_door_streak},slots={streaks.slots})"
            )
        return reasons

    def unsnooze_role_members(
        self,
        pulses: Sequence[MemberInFlightPulse],
        role_name: str,
    ) -> None:
        """Drop active step-snoozes matching `role_name` when a Priority-0 throughput alert fires."""
        if not self.snoozed_member_steps:
            return
        role_prefix = role_name.lower()
        role_members = {p.member for p in pulses if (p.role or "") == role_name}
        for key in list(self.snoozed_member_steps):
            short = key.rsplit("/", 1)[-1].lower()
            if key in role_members or short == role_prefix or short.startswith(f"{role_prefix}-"):
                self.snoozed_member_steps.pop(key, None)

    def resolve_suppressed_routine_members(
        self,
        pulses: Sequence[MemberInFlightPulse],
        *,
        in_quiet_window: bool,
    ) -> frozenset[str]:
        """Prune expired step-snoozes and return members whose routine pulse wakeups are currently muted."""
        suppressed: set[str] = set()
        for pulse in pulses:
            cur_anchor = ((pulse.step or "").strip().lower(), list(pulse.item_ids))
            short = pulse.member.rsplit("/", 1)[-1]
            snooze_key = (
                pulse.member
                if pulse.member in self.snoozed_member_steps
                else (short if short in self.snoozed_member_steps else None)
            )
            is_snoozed = False
            if snooze_key is not None:
                if self.snoozed_member_steps[snooze_key] == cur_anchor:
                    is_snoozed = True
                else:
                    self.snoozed_member_steps.pop(snooze_key, None)
            if member_matches_policy_list(pulse.member, self.wake_policy.focus_members):
                continue
            if in_quiet_window or is_snoozed:
                suppressed.add(pulse.member)
        return frozenset(suppressed)

    def update_snoozed_member_steps(
        self,
        *,
        next_policy: WatchdogWakePolicy | None,
        pulses: Sequence[MemberInFlightPulse],
        intervened_targets: Sequence[str] = (),
    ) -> None:
        """Incrementally merge `(step, item_ids)` step-snoozes and drop unsnoozed, focused, or steered members."""
        policy = next_policy if next_policy is not None else self.wake_policy
        pulse_by_key: dict[str, MemberInFlightPulse] = {}
        for pulse in pulses:
            pulse_by_key[pulse.member] = pulse
            pulse_by_key.setdefault(pulse.member.rsplit("/", 1)[-1], pulse)

        merged: dict[str, tuple[str, list[str]]] = {}
        for member_name, anchor in self.snoozed_member_steps.items():
            if member_matches_policy_list(
                member_name, policy.focus_members
            ) or member_matches_policy_list(member_name, policy.unsnooze_members):
                continue
            matched = pulse_by_key.get(member_name)
            if (
                matched is not None
                and ((matched.step or "").strip().lower(), list(matched.item_ids)) == anchor
            ):
                merged[matched.member] = anchor

        if next_policy is not None:
            for target in policy.snooze_members_until_step_change:
                if member_matches_policy_list(
                    target, policy.focus_members
                ) or member_matches_policy_list(target, policy.unsnooze_members):
                    continue
                if (matched := pulse_by_key.get(target)) is not None:
                    merged[matched.member] = (
                        (matched.step or "").strip().lower(),
                        list(matched.item_ids),
                    )

        for target in intervened_targets:
            merged.pop(target, None)
            for existing in list(merged):
                if existing.rsplit("/", 1)[-1] == target:
                    merged.pop(existing, None)
        self.snoozed_member_steps = merged


def build_inflight_criteria(policy: WatchdogWakePolicy) -> InFlightWakeCriteria:
    """Translate `WatchdogWakePolicy` into an `InFlightWakeCriteria` snapshot."""
    return InFlightWakeCriteria(
        step_churn_tool_calls=(
            policy.step_churn_tool_calls
            if policy.step_churn_tool_calls is not None
            else _DEFAULT_WATCHDOG_STEP_CHURN_CALLS
        ),
        max_turn_micro_slice_reads=(
            policy.max_turn_micro_slice_reads
            if policy.max_turn_micro_slice_reads is not None
            else _DEFAULT_WATCHDOG_MICRO_SLICE_READS
        ),
        min_unprobed_writes=(
            policy.min_unprobed_writes
            if policy.min_unprobed_writes is not None
            else _DEFAULT_WATCHDOG_UNPROBED_WRITES
        ),
    )


def format_active_wake_policy_summary(
    policy: WatchdogWakePolicy,
    *,
    snoozed_member_steps: Mapping[str, tuple[str, list[str]]] | None = None,
) -> str:
    """Format non-default `WatchdogWakePolicy` settings in plain natural prose."""
    parts: list[str] = []
    if policy.min_quiet_seconds > 0:
        parts.append(f"quiet window {policy.min_quiet_seconds}s")
    for val, label, unit in (
        (policy.step_churn_tool_calls, "step-churn", "calls"),
        (policy.max_turn_micro_slice_reads, "micro-slice", "reads"),
        (policy.min_unprobed_writes, "unprobed-writes", ""),
    ):
        if val is not None:
            parts.append(
                f"{label} wakeup disabled"
                if val == 0
                else f"{label} threshold {val}{f' {unit}' if unit else ''}"
            )
    if policy.settle_batch_size > 1:
        parts.append(f"settle batch size {policy.settle_batch_size}")
    if policy.frontier_stall_threshold != DEFAULT_FRONTIER_STALL_THRESHOLD:
        parts.append(f"frontier stall threshold {policy.frontier_stall_threshold}")
    if policy.high_spend_zero_probe_tokens != DEFAULT_HIGH_SPEND_ZERO_PROBE_TOKENS:
        parts.append(
            "zero-probe spend wakeup disabled"
            if policy.high_spend_zero_probe_tokens == 0
            else f"zero-probe spend threshold {policy.high_spend_zero_probe_tokens:,} tokens"
        )
    if not policy.wake_on_intent_update:
        parts.append("routine intent updates buffered")
    if policy.focus_members:
        parts.append("focused on " + ", ".join(f"`{m}`" for m in policy.focus_members))
    active_snoozed = (
        list(snoozed_member_steps)
        if snoozed_member_steps
        else list(policy.snooze_members_until_step_change)
    )
    if active_snoozed:
        parts.append("step-snoozed on " + ", ".join(f"`{m}`" for m in active_snoozed))
    return "; ".join(parts)


def _compact_directive_summary(raw_text: str, *, max_chars: int = 140) -> str:
    """Condense a multi-line intervention message into one readable human-prose summary phrase."""
    single = " ".join(raw_text.split()).strip()
    return single if len(single) <= max_chars else single[: max_chars - 1].rstrip() + "…"


def _lookup_member_entry[T](
    member: str,
    mapping: Mapping[str, T],
) -> T | None:
    """Resolve `member` against `mapping` by exact key, normalized key, or unique short agent name."""
    if (direct := mapping.get(member)) is not None:
        return direct
    target_norm = normalize_watchdog_member_key(member)
    if not target_norm:
        return None
    target_short = target_norm.rsplit("/", 1)[-1]
    short_matches: list[T] = []
    for key, val in mapping.items():
        key_norm = normalize_watchdog_member_key(key)
        if key_norm == target_norm:
            return val
        if key_norm.rsplit("/", 1)[-1] == target_short:
            short_matches.append(val)
    return short_matches[0] if len(short_matches) == 1 else None


def _extract_member_live_tuple(
    member: str,
    pulse_by_member: Mapping[str, MemberInFlightPulse],
    state_by_member: Mapping[str, Mapping[str, object]],
) -> tuple[MemberInFlightPulse | None, str, str, list[str], float | None, str]:
    """Resolve `(pulse, state, step, item_ids, turn_started_at, transcript_path)` for `member`."""
    p = _lookup_member_entry(member, pulse_by_member)
    st = _lookup_member_entry(member, state_by_member) or {}
    cur_state = p.state if p is not None else str(st.get("state") or "idle")
    cur_step = str((p.step if p is not None else st.get("step")) or "").strip()
    raw_ids = list(p.item_ids) if p is not None else (st.get("item_ids") or [])
    cur_items = (
        [str(cid) for cid in raw_ids if str(cid).strip()] if isinstance(raw_ids, list) else []
    )
    raw_ts = p.turn_started_at_seconds if p is not None else st.get("turn_started_at_seconds")
    cur_ts = (
        float(raw_ts) if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool) else None
    )
    cur_tx = str((p.transcript_path if p is not None else st.get("transcript_path")) or "")
    return p, cur_state, cur_step, cur_items, cur_ts, cur_tx


def capture_applied_interventions(
    *,
    action: str,
    steers: Mapping[str, str],
    queued_steers: Mapping[str, str],
    kick_target_member: str | None,
    summary: str,
    invalidate_node_ids: Sequence[str],
    demote_mature_node_ids: Sequence[str],
    role_quotas: Mapping[str, object],
    intent_ambiguity_notice: str | None,
    pulses: Sequence[MemberInFlightPulse],
    agent_state_rows: Sequence[Mapping[str, object]],
    review_number: int,
) -> list[WatchdogInterventionRecord]:
    """Capture physical baselines for interventions issued on `review_number`."""
    pulse_by_member = {p.member: p for p in pulses}
    state_by_member = {
        str(r.get("member") or ""): r
        for r in agent_state_rows
        if str(r.get("member") or "").strip()
    }

    def snapshot_member(kind: str, member: str, text: str) -> WatchdogInterventionRecord:
        p, _, cur_step, item_ids, turn_ts, cur_tx = _extract_member_live_tuple(
            member, pulse_by_member, state_by_member
        )
        return WatchdogInterventionRecord(
            review_number=review_number,
            action=kind,
            target=member,
            directive_summary=_compact_directive_summary(text),
            message_fingerprint=" ".join(text.split()).strip()[:200],
            baseline_step=cur_step,
            baseline_item_ids=item_ids,
            baseline_turn_started_at=turn_ts,
            baseline_tool_calls=p.tool_calls_total if p is not None else 0,
            baseline_exec_calls=p.exec_calls if p is not None else 0,
            baseline_write_calls=p.write_calls if p is not None else 0,
            baseline_transcript_path=cur_tx,
        )

    out: list[WatchdogInterventionRecord] = []
    queued_map = {**(dict(steers) if action == "queue_steer" else {}), **dict(queued_steers)}
    for member, msg in queued_map.items():
        out.append(snapshot_member("queue_steer", member, msg))
    if action == "preempt_steer":
        for member, msg in steers.items():
            out.append(snapshot_member("preempt_steer", member, msg))
    elif action == "kick_respawn" and kick_target_member:
        out.append(
            snapshot_member("kick_respawn", kick_target_member, summary or "kick_and_respawn")
        )
    elif action == "repair_pool":
        touched = [*invalidate_node_ids, *demote_mature_node_ids]
        target_lbl = ", ".join(f"#{nid.lstrip('#')}" for nid in touched) or "pool_policy"
        out.append(
            WatchdogInterventionRecord(
                review_number=review_number,
                action="repair_pool",
                target=target_lbl,
                directive_summary=_compact_directive_summary(
                    summary or str(dict(role_quotas) or "pool repair")
                ),
            )
        )
    if intent_ambiguity_notice and intent_ambiguity_notice.strip():
        out.append(
            WatchdogInterventionRecord(
                review_number=review_number,
                action="escalate_coordinator",
                target="global/coordinator",
                directive_summary=_compact_directive_summary(intent_ambiguity_notice),
            )
        )
    return out


def merge_pending_interventions(
    still_open: Sequence[WatchdogInterventionRecord],
    new_records: Sequence[WatchdogInterventionRecord],
) -> list[WatchdogInterventionRecord]:
    """Merge unread prior interventions with newly issued ones without slicing away open steers."""
    merged: list[WatchdogInterventionRecord] = []
    for rec in (*still_open, *new_records):
        dedup_key = (
            rec.action,
            normalize_watchdog_member_key(rec.target),
            rec.message_fingerprint or rec.directive_summary,
        )
        merged = [
            existing
            for existing in merged
            if (
                existing.action,
                normalize_watchdog_member_key(existing.target),
                existing.message_fingerprint or existing.directive_summary,
            )
            != dedup_key
        ]
        merged.append(rec)
    return merged


def read_pending_agent_inboxes(
    target_dir: Path,
    *,
    parent_workflow: object | None = None,
) -> dict[str, list[dict[str, str]]] | None:
    """Read live (or persisted `checkpoint.json`) `pending_agent_inboxes`, or `None` if unavailable."""
    raw_inboxes: Mapping[str, object] | None = None
    if parent_workflow is not None:
        workgroups = getattr(parent_workflow, "workgroups", None)
        snap_fn = getattr(workgroups, "snapshot_pending_inboxes", None)
        if callable(snap_fn):
            with suppress(Exception):
                snap = snap_fn()
                if isinstance(snap, Mapping):
                    raw_inboxes = snap
    if raw_inboxes is None:
        ckpt_file = (
            target_dir
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / CHECKPOINT_FILENAME
        )
        if ckpt_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(parsed, Mapping) and isinstance(
                    disk_inboxes := parsed.get("pending_agent_inboxes"), Mapping
                ):
                    raw_inboxes = disk_inboxes
    if raw_inboxes is None:
        return None
    if not raw_inboxes:
        return {}

    normalized: dict[str, list[dict[str, str]]] = {}
    for raw_member, raw_entries in raw_inboxes.items():
        member_key = str(raw_member or "").strip()
        if not member_key or not isinstance(raw_entries, Sequence) or isinstance(
            raw_entries, str | bytes
        ):
            continue
        cleaned_entries: list[dict[str, str]] = []
        for entry in raw_entries:
            if isinstance(entry, Mapping):
                sender = str(entry.get("sender") or "").strip()
                msg = str(entry.get("message") or "").strip()
                ckey = str(entry.get("coalesce_key") or "").strip()
            else:
                sender = str(getattr(entry, "sender", "") or "").strip()
                msg = str(getattr(entry, "message", "") or "").strip()
                ckey = str(getattr(entry, "coalesce_key", "") or "").strip()
            if msg:
                cleaned_entries.append({"sender": sender, "message": msg, "coalesce_key": ckey})
        if cleaned_entries:
            normalized[member_key] = cleaned_entries
    return normalized


def _is_intervention_pending_in_inbox(
    rec: WatchdogInterventionRecord,
    pending_agent_inboxes: Mapping[str, Sequence[Mapping[str, object]]],
) -> bool:
    """Return `True` when `rec`'s notice is still sitting unread inside `pending_agent_inboxes`."""
    if not pending_agent_inboxes:
        return False
    target_norm = normalize_watchdog_member_key(rec.target)
    target_short = target_norm.rsplit("/", 1)[-1]
    matched_notices: list[Mapping[str, object]] = []
    for member_key, entries in pending_agent_inboxes.items():
        key_norm = normalize_watchdog_member_key(str(member_key))
        if key_norm == target_norm or key_norm.rsplit("/", 1)[-1] == target_short:
            matched_notices.extend(entries)
    if not matched_notices:
        return False

    fp = " ".join(rec.message_fingerprint.split()).strip()
    summary_prefix = " ".join(rec.directive_summary.rstrip("…").split()).strip()
    for notice in matched_notices:
        msg = " ".join(str(notice.get("message") or "").split()).strip()
        sender = str(notice.get("sender") or "").strip().lower()
        if not msg:
            continue
        if fp and (msg.startswith(fp) or fp in msg):
            return True
        if summary_prefix and len(summary_prefix) >= 12 and summary_prefix in msg:
            return True
        if not fp and ("watchdog" in sender or "auditor" in sender):
            return True
    return False


def reconcile_pending_interventions(
    records: Sequence[WatchdogInterventionRecord],
    *,
    pulses: Sequence[MemberInFlightPulse],
    agent_state_rows: Sequence[Mapping[str, object]],
    items: Sequence[ExplorationItem],
    pending_agent_inboxes: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
    current_review_number: int | None = None,
) -> tuple[list[str], list[WatchdogInterventionRecord]]:
    """Reconcile prior Watchdog interventions against `pending_agent_inboxes`, live steps, and node outcomes."""
    if not records:
        return [], []
    pulse_by_member = {p.member: p for p in pulses}
    state_by_member = {
        str(r.get("member") or ""): r
        for r in agent_state_rows
        if str(r.get("member") or "").strip()
    }
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id}

    followups: list[str] = []
    still_open: list[WatchdogInterventionRecord] = []
    for rec in records:
        if rec.action in ("queue_steer", "preempt_steer", "kick_respawn"):
            p, cur_state, cur_step, cur_items, cur_ts, cur_tx = _extract_member_live_tuple(
                rec.target, pulse_by_member, state_by_member
            )
            still_unread_in_inbox = (
                pending_agent_inboxes is not None
                and rec.action in ("queue_steer", "preempt_steer")
                and _is_intervention_pending_in_inbox(rec, pending_agent_inboxes)
            )
            if still_unread_in_inbox:
                kind_lbl = "queued note" if rec.action == "queue_steer" else "steer notice"
                age_clause = (
                    f" for {max(1, current_review_number - rec.review_number)} check-in(s)"
                    if current_review_number is not None and current_review_number > rec.review_number
                    else ""
                )
                followups.append(
                    f"Check-in #{rec.review_number} {kind_lbl} to `{rec.target}` "
                    f'("{rec.directive_summary}"): still unread in `pending_agent_inboxes`'
                    f"{age_clause} (`{rec.target}` is currently `{cur_state}` on "
                    f"`{cur_step or 'idle'}`; do not pile up duplicate `queue_steer` notes or "
                    "repeat passive `observe` if blockage persists; inspect live state and "
                    "escalate causally via `preempt_steer` or `kick_respawn`)."
                )
                still_open.append(rec)
                continue

            same_inflight_turn = (
                cur_state == "running"
                and cur_step == rec.baseline_step
                and cur_items == rec.baseline_item_ids
                and cur_ts == rec.baseline_turn_started_at
                and (
                    not rec.baseline_transcript_path
                    or not cur_tx
                    or cur_tx == rec.baseline_transcript_path
                )
            )
            if pending_agent_inboxes is None and rec.action == "queue_steer" and same_inflight_turn:
                age_clause = (
                    f" across {max(1, current_review_number - rec.review_number)} check-in(s)"
                    if current_review_number is not None and current_review_number > rec.review_number
                    else ""
                )
                followups.append(
                    f"Check-in #{rec.review_number} queued note to `{rec.target}` "
                    f'("{rec.directive_summary}"): still waiting for next step boundary'
                    f"{age_clause} (`{rec.target}` is still inside its in-flight "
                    f"`{cur_step or 'active'}` turn; avoid stacking duplicate `queue_steer` notes "
                    "and escalate via `preempt_steer` or `kick_respawn` if the seat is stuck)."
                )
                still_open.append(rec)
                continue

            cur_it_txt = ", ".join(f"`#{nid}`" for nid in cur_items) or "none"
            delta_txt = ""
            if p is not None and (
                not rec.baseline_transcript_path or cur_tx == rec.baseline_transcript_path
            ):
                delta_txt = (
                    f", +{max(0, p.exec_calls - rec.baseline_exec_calls)} exec(s), "
                    f"+{max(0, p.write_calls - rec.baseline_write_calls)} write(s)"
                )
            prior_nodes = [
                f"`#{nid}` -> `{items_by_id[nid].status}`"
                for nid in rec.baseline_item_ids
                if nid in items_by_id
            ]
            node_clause = f"; prior bound node(s): {', '.join(prior_nodes)}" if prior_nodes else ""
            if rec.action == "queue_steer":
                if cur_state in ("retired", "failed"):
                    followups.append(
                        f"Check-in #{rec.review_number} queued note to `{rec.target}` "
                        f'("{rec.directive_summary}"): target seat is now `{cur_state}` '
                        f"(not active; items: {cur_it_txt}{node_clause})."
                    )
                else:
                    inbox_verified = (
                        "drained from `pending_agent_inboxes`"
                        if pending_agent_inboxes is not None
                        else "delivered across step boundary"
                    )
                    followups.append(
                        f"Check-in #{rec.review_number} queued note to `{rec.target}` "
                        f'("{rec.directive_summary}"): {inbox_verified} -> `{rec.target}` '
                        f"is now `{cur_state}` on `{cur_step or 'idle'}` (items: {cur_it_txt}{delta_txt}{node_clause})."
                    )
            elif rec.action == "preempt_steer":
                followups.append(
                    f"Check-in #{rec.review_number} mid-turn preempt steer to `{rec.target}` "
                    f'("{rec.directive_summary}"): `{rec.target}` is now `{cur_state}` on '
                    f"`{cur_step or 'idle'}` (items: {cur_it_txt}{delta_txt}{node_clause})."
                )
            else:
                respawned = bool(
                    cur_tx != rec.baseline_transcript_path or cur_ts != rec.baseline_turn_started_at
                )
                followups.append(
                    f"Check-in #{rec.review_number} kick-and-respawn on `{rec.target}` "
                    f'("{rec.directive_summary}"): '
                    f"{'fresh Turn-1 conversation active' if respawned else 'reset applied'}, "
                    f"now `{cur_state}` on `{cur_step or 'idle'}` (items: {cur_it_txt}{node_clause})."
                )
        elif rec.action == "repair_pool":
            nids = [
                tok.strip().lstrip("#") for tok in rec.target.split(",") if tok.strip().lstrip("#")
            ]
            statuses = [
                f"`#{nid}`=`{items_by_id[nid].status}`" for nid in nids if nid in items_by_id
            ]
            followups.append(
                f'Check-in #{rec.review_number} pool repair ("{rec.directive_summary}"): '
                f"verified on disk ({', '.join(statuses) if statuses else 'applied on pool/policy'})."
            )
        else:
            followups.append(
                f"Check-in #{rec.review_number} escalation to `Coordinator` "
                f'("{rec.directive_summary}"): check `shared/operator_intent.md` '
                "for any updated task arbitration."
            )
    return followups, still_open


def _format_duration_brief(seconds: float) -> str:
    """Format positive wall-clock seconds as `Xm Ys` or `Xs`."""
    rounded = max(0, round(seconds))
    mins, secs = divmod(rounded, 60)
    if mins >= 60:
        hrs, rem_mins = divmod(mins, 60)
        return f"{hrs}h {rem_mins}m"
    return f"{mins}m {secs}s" if mins > 0 else f"{secs}s"


def format_watchdog_self_utilization_telemetry(
    checkpoint: SidecarWatchdogCheckpoint,
    *,
    target_dir: Path,
    sidecar_dir: Path,
    inner_dir: Path | None = None,
    review_number: int,
    reflection_interval: int,
    detailed: bool = False,
    landed_intervention_count: int = 0,
    open_intervention_count: int = 0,
    now_epoch: float | None = None,
) -> str:
    """Render objective Watchdog spend share, recent wakeup pacing, and intervention hit-rate telemetry."""
    import time

    now_ts = now_epoch if now_epoch is not None else time.time()
    target_usage = collect_richer_session_usage(target_dir)
    breakdown = compute_oversight_spend_breakdown(
        target_dir,
        target_usage,
        companion_session_directory=inner_dir,
    )
    watchdog_usage = TokenUsage()
    for role_label, role_usage in breakdown.oversight_by_role:
        if "watchdog" in role_label.lower() or "auditor" in role_label.lower():
            watchdog_usage = watchdog_usage.add(role_usage)
    resolved_sidecar = sidecar_dir.resolve()
    resolved_target = target_dir.resolve()
    if (
        watchdog_usage.total_tokens == 0
        and resolved_sidecar != resolved_target
        and not resolved_sidecar.is_relative_to(resolved_target)
    ):
        watchdog_usage = collect_richer_session_usage(resolved_sidecar).total

    total_usage = breakdown.total_usage
    if total_usage.cost_usd > 0.0:
        wd_share = round(watchdog_usage.cost_usd / total_usage.cost_usd * 100.0, 1)
    elif total_usage.total_tokens > 0:
        wd_share = round(watchdog_usage.total_tokens / total_usage.total_tokens * 100.0, 1)
    else:
        wd_share = 0.0

    experimenter_clause = ""
    for role_key, r_usage in target_usage.by_role.items():
        if role_key.strip().lower() == "experimenter" and (
            r_usage.cost_usd > 0.0 or r_usage.total_tokens > 0
        ):
            experimenter_clause = (
                f"; `Experimenter` {format_usd(r_usage.cost_usd)} "
                f"({format_token_count(r_usage.total_tokens)} tok)"
            )
            break

    kb_clause = (
        f"; knowledge sidecar {format_usd(breakdown.knowledge_usage.cost_usd)} "
        f"(`{breakdown.knowledge_share_pct:.1f}%`)"
        if (breakdown.knowledge_usage.total_tokens > 0 or breakdown.knowledge_usage.cost_usd > 0.0)
        else ""
    )
    spend_line = (
        f"Watchdog spend {format_usd(watchdog_usage.cost_usd)} "
        f"({format_token_count(watchdog_usage.total_tokens)} tok, `{wd_share}%` of session "
        f"{format_usd(total_usage.cost_usd)}); total oversight "
        f"{format_usd(breakdown.oversight_usage.cost_usd)} (`{breakdown.oversight_share_pct:.1f}%`)"
        f"{kb_clause} vs execution workers {format_usd(breakdown.worker_usage.cost_usd)}{experimenter_clause}"
    )

    window_size = max(1, reflection_interval if reflection_interval > 0 else 5)
    window = checkpoint.checkin_history[-window_size:]
    if not window:
        return f"Watchdog self-utilization pulse (check-in #{review_number}): {spend_line}; first check-in."

    timestamps = [sample.wall_epoch for sample in window if sample.wall_epoch > 0.0]
    if timestamps and now_ts > timestamps[-1]:
        timestamps = [*timestamps, now_ts]
    gaps = [
        timestamps[idx] - timestamps[idx - 1]
        for idx in range(1, len(timestamps))
        if timestamps[idx] >= timestamps[idx - 1]
    ]
    avg_gap_txt = (
        f"avg wakeup interval `{_format_duration_brief(sum(gaps) / len(gaps))}` "
        f"(min `{_format_duration_brief(min(gaps))}`, max `{_format_duration_brief(max(gaps))}`)"
        if gaps
        else "wakeup interval `<1s`"
    )
    tight_count = sum(1 for s in window if s.horizon_mode == "tight")
    quiet_obs_count = sum(
        1
        for s in window
        if s.action == "observe" and not s.is_intervention and not s.report_published
    )
    interv_count = sum(1 for s in window if s.is_intervention)
    reports_count = sum(1 for s in window if s.report_published)
    span_lbl = f"#{window[0].review_number}..#{window[-1].review_number}"

    if not detailed:
        return (
            f"Watchdog self-utilization pulse: {spend_line}; recent {len(window)} check-in(s) "
            f"({span_lbl}): {avg_gap_txt}, `tight` posture `{tight_count}/{len(window)}`, "
            f"quiet `observe` `{quiet_obs_count}`, active interventions `{interv_count}`, "
            f"`watchdog/*.md` reports `{reports_count}`."
        )

    all_interventions = sum(1 for s in checkpoint.checkin_history if s.is_intervention)
    all_reports = sum(1 for s in checkpoint.checkin_history if s.report_published)
    return "\n".join(
        [
            "Watchdog self-utilization & ROI ledger (objective ground truth for your self-reflection):",
            f"- Cumulative Watchdog spend & share: {spend_line}.",
            (
                f"- Recent {len(window)} check-in(s) ({span_lbl}): {avg_gap_txt}; posture mix "
                f"`tight={tight_count}`, `normal/relaxed={len(window) - tight_count}`; "
                f"silent zero-report `observe` turns `{quiet_obs_count}/{len(window)}`."
            ),
            (
                f"- Intervention & disk-report footprint: `{interv_count}` active intervention "
                f"turn(s) and `{reports_count}` `watchdog/*.md` report(s) in recent window "
                f"(recorded history total: `{all_interventions}` intervention turn(s), "
                f"`{all_reports}` report(s); `{landed_intervention_count}` prior intervention(s) "
                f"reconciled on this turn, `{open_intervention_count}` queued note(s) still awaiting "
                "a step boundary)."
            ),
        ]
    )
