# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `RsiCheckpoint` persistence for `RsiDefaultWorkflow`."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from forersi.workflow_runtimes.lead_checker_workflow import (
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
    """Expected observable behavioral delta attached when switching an inner session."""

    model_config = ConfigDict(extra="ignore")
    switched_workflow_dir: str
    previous_workflow_dir: str | None = None
    target_mechanism: str = ""
    expected_observable_delta: str = ""
    falsification_signal: str = ""
    verification_horizon_sec: int = Field(default=1800, ge=60)
    switched_at_elapsed: float = 0.0


class RsiCheckpoint(LeadCheckerCheckpoint):
    """Durable checkpoint preserving TUI keys and pause-safe active-clock timers."""

    model_config = ConfigDict(extra="ignore")
    supervisor_name: str | None = None
    supervisor_review_number: int = 0
    current_stage: str | None = None
    blind_check_candidate_id: str | None = None
    active_inner_session: str | None = None
    managed_inner_sessions: list[str] = Field(default_factory=list)
    candidate_inner_sessions: dict[str, list[str]] = Field(default_factory=dict)
    observing_candidate_id: str | None = None
    next_check_after_seconds: int | None = None
    wake_after_inner_events: int = DEFAULT_OUTER_WAKE_EVENTS
    last_review_elapsed_seconds: float | None = None
    sleep_started_elapsed_seconds: float | None = None
    first_lap_hypothesis: FirstLapHypothesis | None = None
    staged_inner_session: str | None = None
    staged_inner_workflow: str | None = None
    staged_inner_roles: dict[str, list[dict[str, object]]] = Field(default_factory=dict)
    staged_inner_task_file: str | None = None
    auto_launch_inner_session: bool | None = None
    last_reviewed_issues_bytes: int = 0
    pause_cost_baseline_usd: float = 0.0

    @field_validator("wake_after_inner_events", mode="after")
    @classmethod
    def enforce_outer_wake_events_floor(cls, value: int) -> int:
        return max(MIN_OUTER_WAKE_EVENTS, int(value))
