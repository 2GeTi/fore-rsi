# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `RsiCheckpoint` persistence for `RsiDefaultWorkflow` (`Coordinator`, `Supervisor`, `Checker`).

Preserves all `RSI_CHECKPOINT_KEYS` (`candidate_inner_sessions`, `managed_inner_sessions`,
`active_inner_session`, `observing_candidate_id`) read by `Work progress` (`subworkflow_sessions.py`
and `resource_status.py`).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "DEFAULT_OUTER_WAKE_EVENTS",
    "MIN_OUTER_WAKE_EVENTS",
    "SUPERVISORS_WORKGROUP_NAME",
    "FirstLapHypothesis",
    "RsiCheckpoint",
]

SUPERVISORS_WORKGROUP_NAME = "supervisors"
MIN_OUTER_WAKE_EVENTS = 3
DEFAULT_OUTER_WAKE_EVENTS = 6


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
    inner_session_active_watermarks: dict[str, float] = Field(default_factory=dict)
    observing_candidate_id: str | None = None
    next_check_after_seconds: int = 1800
    wake_after_inner_events: int = DEFAULT_OUTER_WAKE_EVENTS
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
    last_zero_eval_burn_bucket: int = 0
    last_process_imbalance_bucket: int = 0

    @field_validator("wake_after_inner_events", mode="after")
    @classmethod
    def enforce_outer_wake_events_floor(cls, value: int) -> int:
        """Upgrade legacy saved `wake_after_inner_events < 3` values cleanly on resume."""
        return max(MIN_OUTER_WAKE_EVENTS, int(value))
