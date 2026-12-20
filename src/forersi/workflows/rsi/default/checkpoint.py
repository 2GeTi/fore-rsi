# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `RsiCheckpoint` persistence for `RsiDefaultWorkflow` (`Coordinator`, `Supervisor`, `Checker`).

Preserves all `RSI_CHECKPOINT_KEYS` (`candidate_inner_sessions`, `managed_inner_sessions`,
`active_inner_session`, `observing_candidate_id`) read by `Work progress` (`subworkflow_sessions.py`
and `resource_status.py`).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ConfigDict, Field

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
    load_pool_checkpoint,
    pool_checkpoint_path,
    save_pool_checkpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "RsiCheckpoint",
    "load_rsi_checkpoint",
    "rsi_checkpoint_path",
    "save_rsi_checkpoint",
]

SUPERVISORS_WORKGROUP_NAME = "supervisors"


class RsiCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    supervisor_name: str | None = None
    supervisor_review_number: int = 0
    cold_start_baseline: bool = False
    active_inner_session: str | None = None
    managed_inner_sessions: list[str] = Field(default_factory=list)
    candidate_inner_sessions: dict[str, list[str]] = Field(default_factory=dict)
    inner_session_active_watermarks: dict[str, float] = Field(default_factory=dict)
    observing_candidate_id: str | None = None
    current_stage: str = "diagnose_inner"
    next_check_after_seconds: int = 1800
    wake_after_inner_events: int = 4
    upstream_host_gaps: list[dict[str, str]] = Field(default_factory=list)


def rsi_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_rsi_checkpoint(session_directory: Path) -> RsiCheckpoint:
    """Read `RsiCheckpoint` from disk, returning an empty checkpoint if absent."""
    return load_pool_checkpoint(session_directory, RsiCheckpoint)


def save_rsi_checkpoint(session_directory: Path, checkpoint: RsiCheckpoint) -> None:
    """Atomically write `RsiCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
