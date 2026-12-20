# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarWatchdogCheckpoint` persistence for `SidecarWatchdogWorkflow`."""

from __future__ import annotations

from pathlib import Path

from pydantic import ConfigDict, Field

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
    load_pool_checkpoint,
    pool_checkpoint_path,
    save_pool_checkpoint,
)

AUDITORS_WORKGROUP_NAME = "watchdogs"

__all__ = [
    "AUDITORS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarWatchdogCheckpoint",
    "load_watchdog_checkpoint",
    "save_watchdog_checkpoint",
    "watchdog_checkpoint_path",
]


class SidecarWatchdogCheckpoint(LeadCheckerCheckpoint):
    """Checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    auditor_name: str | None = None
    target_session: str | None = None
    review_number: int = 0
    observed_node_ids: list[str] = Field(default_factory=list)
    seen_retired_streak_watermark: int = 0


def watchdog_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_watchdog_checkpoint(session_directory: Path) -> SidecarWatchdogCheckpoint:
    """Read `SidecarWatchdogCheckpoint` from disk, returning defaults if absent."""
    return load_pool_checkpoint(session_directory, SidecarWatchdogCheckpoint)


def save_watchdog_checkpoint(
    session_directory: Path,
    checkpoint: SidecarWatchdogCheckpoint,
) -> None:
    """Atomically write `SidecarWatchdogCheckpoint` to `checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
