# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarWatchdogCheckpoint` persistence for `SidecarWatchdogWorkflow`."""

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
    "AUDITORS_WORKGROUP_NAME",
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "load_watchdog_checkpoint",
    "save_watchdog_checkpoint",
    "watchdog_checkpoint_path",
]

AUDITORS_WORKGROUP_NAME = "auditors"


class SidecarWatchdogCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    auditor_name: str | None = None
    review_number: int = 0
    target_session: str | None = None
    next_review_after_seconds: int = 1800
    wake_after_settled_nodes: int | None = 4
    current_stage: str = "inspection"
    last_audited_node_id: str | None = None
    last_audited_total_turns: int = 0
    last_audited_cost_usd: float = 0.0
    plane_last_audited_review: dict[str, int] = Field(default_factory=dict)


def watchdog_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_watchdog_checkpoint(session_directory: Path) -> SidecarWatchdogCheckpoint:
    """Read `SidecarWatchdogCheckpoint` from disk, returning an empty checkpoint if absent."""
    return load_pool_checkpoint(session_directory, SidecarWatchdogCheckpoint)


def save_watchdog_checkpoint(
    session_directory: Path,
    checkpoint: SidecarWatchdogCheckpoint,
) -> None:
    """Atomically write `SidecarWatchdogCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
