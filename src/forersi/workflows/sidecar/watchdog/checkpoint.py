# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarWatchdogCheckpoint` persistence for `SidecarWatchdogWorkflow`."""

from __future__ import annotations

from pydantic import ConfigDict, Field

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)

from .watchdog_loop import WatchdogWakePolicy

AUDITORS_WORKGROUP_NAME = "watchdogs"

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "WatchdogWakePolicy",
]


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
    seen_retired_streak_watermark: int = 0
    seen_reference_lag_watermark: int = 0
    seen_self_retire_streak_watermark: int = 0
    seen_zero_hardware_retire_watermark: int = 0
    seen_closed_door_streak_watermark: int = 0
    seen_idle_queue_gap_watermark: int = 0
    seen_queue_backlog_watermark: int = 0
    seen_experiment_blocker: str = ""
    seen_target_settled_turns: int = 0
    seen_inner_watchdog_stopped_state: str = ""
    seen_inner_experiment_blocker: str = ""
    seen_inner_retired_streak_watermark: int = 0
    seen_inner_reference_lag_watermark: int = 0
    seen_inner_self_retire_streak_watermark: int = 0
    seen_inner_zero_hardware_retire_watermark: int = 0
    seen_inner_closed_door_streak_watermark: int = 0
    initial_checkin_done: bool = False
    next_check_after_seconds: int | None = None
    next_check_at_epoch: float | None = None
    expected_delta_evidence: str = ""
    horizon_mode: str = "tight"
    prior_due_reason: str = ""
    last_heartbeat_summary: str = ""
    last_checkin_metrics: dict[str, int | float | str] = Field(default_factory=dict)
    last_reviewed_tree_digest: str = ""
    last_reviewed_file_digests: dict[str, str] = Field(default_factory=dict)
    wake_policy: WatchdogWakePolicy = Field(default_factory=WatchdogWakePolicy)
    quiet_until_epoch: float | None = None
    snoozed_member_steps: dict[str, tuple[str, list[str]]] = Field(default_factory=dict)
    deferred_wake_reasons: list[str] = Field(default_factory=list)
