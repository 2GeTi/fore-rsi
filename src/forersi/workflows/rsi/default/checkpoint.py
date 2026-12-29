# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `RsiCheckpoint` persistence for `RsiDefaultWorkflow` (`Coordinator`, `Supervisor`, `Checker`).

Preserves all `RSI_CHECKPOINT_KEYS` (`candidate_inner_sessions`, `managed_inner_sessions`,
`active_inner_session`, `observing_candidate_id`) read by `Work progress` (`subworkflow_sessions.py`
and `resource_status.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator

from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.monitoring.session_monitor import SessionSnapshot

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "DEFAULT_OUTER_WAKE_EVENTS",
    "MIN_OUTER_WAKE_EVENTS",
    "SUPERVISORS_WORKGROUP_NAME",
    "FirstLapHypothesis",
    "InnerSleepBaseline",
    "RsiCheckpoint",
]

SUPERVISORS_WORKGROUP_NAME = "supervisors"
MIN_OUTER_WAKE_EVENTS = 2
DEFAULT_OUTER_WAKE_EVENTS = 6


class InnerSleepBaseline(BaseModel):
    """Portable inner-session progress watermark persisted across outer pause/resume cycles."""

    model_config = ConfigDict(extra="ignore")

    state: str = "missing"
    active_workflow_status: str | None = None
    experiment_blocker: str | None = None
    upstream_graduation_bytes: int = 0
    settled_items: int = 0
    hardware_settled_items: int = 0
    non_baseline_mature_items: int | None = None
    failed_attempts: int = 0
    non_advancing_streak: int = 0
    external_reference_lag_count: int = 0
    self_retire_escalation_streak: int = 0
    zero_hardware_retire_streak: int = 0
    kick_respawns_count: int = 0
    kick_counts: dict[str, int] | None = None
    overlay_workflow_dir: str | None = None
    overlay_settled_items: int | None = None

    @classmethod
    def from_snapshot(
        cls,
        snapshot: SessionSnapshot,
        *,
        kick_counts: Mapping[str, int] | None = None,
        overlay_workflow_dir: str | None = None,
        overlay_settled_items: int | None = None,
    ) -> InnerSleepBaseline:
        """Capture portable wakeup counters from a live `SessionSnapshot` at sleep entry."""
        clean_kicks: dict[str, int] | None = (
            {
                str(member): max(0, int(count))
                for member, count in kick_counts.items()
                if str(member).strip() and int(count) > 0
            }
            if kick_counts is not None
            else None
        )
        clean_overlay_dir = (overlay_workflow_dir or "").strip() or None
        return cls(
            state=snapshot.state,
            active_workflow_status=snapshot.active_workflow_status,
            experiment_blocker=snapshot.experiment_blocker,
            upstream_graduation_bytes=max(0, int(snapshot.upstream_graduation_bytes)),
            settled_items=max(0, int(snapshot.settled_items)),
            hardware_settled_items=max(0, int(snapshot.hardware_settled_items)),
            non_baseline_mature_items=max(0, int(snapshot.non_baseline_mature_items)),
            failed_attempts=max(0, int(snapshot.failed_attempts)),
            non_advancing_streak=max(0, int(snapshot.non_advancing_streak)),
            external_reference_lag_count=max(0, int(snapshot.external_reference_lag_count)),
            self_retire_escalation_streak=max(0, int(snapshot.self_retire_escalation_streak)),
            zero_hardware_retire_streak=max(0, int(snapshot.zero_hardware_retire_streak)),
            kick_respawns_count=max(0, int(snapshot.kick_respawns_count)),
            kick_counts=clean_kicks,
            overlay_workflow_dir=clean_overlay_dir,
            overlay_settled_items=(
                max(0, int(overlay_settled_items))
                if clean_overlay_dir is not None and overlay_settled_items is not None
                else None
            ),
        )

    def align_snapshot(self, current: SessionSnapshot) -> SessionSnapshot:
        """Overlay persisted review-boundary watermarks onto live `current` without losing events."""
        aligned_state = (
            WorkflowState.RUNNING.value
            if current.state == WorkflowState.RUNNING.value
            or (
                self.state == WorkflowState.RUNNING.value
                and current.state in (WorkflowState.FAILED.value, WorkflowState.COMPLETED.value)
            )
            else current.state
        )
        return replace(
            current,
            state=aligned_state,
            active_workflow_status=self.active_workflow_status,
            experiment_blocker=self.experiment_blocker,
            upstream_graduation_bytes=min(
                self.upstream_graduation_bytes, current.upstream_graduation_bytes
            ),
            settled_items=min(self.settled_items, current.settled_items),
            hardware_settled_items=min(self.hardware_settled_items, current.hardware_settled_items),
            non_baseline_mature_items=(
                min(self.non_baseline_mature_items, current.non_baseline_mature_items)
                if self.non_baseline_mature_items is not None
                else current.non_baseline_mature_items
            ),
            failed_attempts=min(self.failed_attempts, current.failed_attempts),
            non_advancing_streak=min(self.non_advancing_streak, current.non_advancing_streak),
            external_reference_lag_count=min(
                self.external_reference_lag_count, current.external_reference_lag_count
            ),
            self_retire_escalation_streak=min(
                self.self_retire_escalation_streak, current.self_retire_escalation_streak
            ),
            zero_hardware_retire_streak=min(
                self.zero_hardware_retire_streak, current.zero_hardware_retire_streak
            ),
            kick_respawns_count=min(self.kick_respawns_count, current.kick_respawns_count),
        )


class FirstLapHypothesis(BaseModel):
    """Structured mechanism verification contract attached upon live `.workflow-switch` deployment."""

    model_config = ConfigDict(extra="ignore")

    switched_workflow_dir: str
    target_mechanism: str = ""
    expected_observable_delta: str = ""
    falsification_signal: str = ""
    verification_horizon_sec: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Re-check horizon in seconds chosen from measured inner full-evaluation durations "
            "(when omitted, derived from observed inner full-evaluation or active-lease durations)."
        ),
    )
    switched_at_elapsed: float | None = None


class RsiCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    supervisor_name: str | None = None
    supervisor_review_number: int = 0
    current_stage: str | None = None
    blind_check_candidate_id: str | None = None
    cold_start_baseline: bool = False
    active_inner_session: str | None = None
    managed_inner_sessions: list[str] = Field(default_factory=list)
    candidate_inner_sessions: dict[str, list[str]] = Field(default_factory=dict)
    observing_candidate_id: str | None = None
    next_check_after_seconds: int = 1800
    wake_after_inner_events: int | None = None
    first_lap_hypothesis: FirstLapHypothesis | None = None
    upstream_host_gaps: list[dict[str, str]] = Field(default_factory=list)
    watchdog_graduation_notes: list[dict[str, object]] = Field(default_factory=list)
    exploration_policy_revision: int = 0
    knowledge_curation_interval_override: int | None = None
    watchdog_reflection_interval_override: int | None = None
    pending_inner_knowledge_flush: bool = False
    pending_inner_scout_focuses: list[str] = Field(default_factory=list)
    staged_inner_workflow: str | None = None
    staged_inner_roles: dict[str, list[dict[str, object]]] = Field(default_factory=dict)
    staged_inner_task_file: str | None = None
    auto_launch_inner_session: bool | None = None
    last_reviewed_graduation_bytes: int = 0
    last_review_completed_elapsed_seconds: float | None = None
    sleep_started_elapsed_seconds: float | None = None
    last_review_sleep_baselines: dict[str, InnerSleepBaseline] = Field(default_factory=dict)
    last_stagnation_settled_count: int = 0
    last_self_retire_escalation_watermark: int = 0
    last_zero_eval_burn_bucket: int = 0
    last_process_imbalance_bucket: int = 0
    last_inner_deterministic_fault_reason: str = ""
    last_inner_stalled_queue_bucket: int = 0

    @field_validator("wake_after_inner_events", mode="after")
    @classmethod
    def enforce_outer_wake_events_floor(cls, value: int | None) -> int | None:
        """Preserve unset (`None`) adaptive wave sizing while clamping explicit counts to `MIN_OUTER_WAKE_EVENTS`."""
        if value is None:
            return None
        return max(MIN_OUTER_WAKE_EVENTS, int(value))
