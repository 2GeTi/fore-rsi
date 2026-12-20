# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarCheckerCheckpoint` persistence for `SidecarCheckerWorkflow`."""

from __future__ import annotations

from pathlib import Path

from pydantic import ConfigDict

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
    "SidecarCheckerCheckpoint",
    "checker_checkpoint_path",
    "load_checker_checkpoint",
    "save_checker_checkpoint",
]


class SidecarCheckerCheckpoint(LeadCheckerCheckpoint):
    """Checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    target_session: str | None = None
    verification_number: int = 0


def checker_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_checker_checkpoint(session_directory: Path) -> SidecarCheckerCheckpoint:
    """Read `SidecarCheckerCheckpoint` from disk, returning defaults if absent."""
    return load_pool_checkpoint(session_directory, SidecarCheckerCheckpoint)


def save_checker_checkpoint(
    session_directory: Path,
    checkpoint: SidecarCheckerCheckpoint,
) -> None:
    """Atomically write `SidecarCheckerCheckpoint` to `checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
