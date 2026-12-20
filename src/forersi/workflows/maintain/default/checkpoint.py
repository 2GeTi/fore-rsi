# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `ForersiMaintainCheckpoint` persistence for `ForersiMaintainWorkflow` (`Coordinator`, `Maintainer`, `Checker`)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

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
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
    "forersi_maintain_checkpoint_path",
    "load_forersi_maintain_checkpoint",
    "save_forersi_maintain_checkpoint",
]

MAINTAINERS_WORKGROUP_NAME = "maintainers"


class ForersiMaintainCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    maintainer_name: str | None = None
    review_number: int = 0
    repository_root: str | None = None
    active_candidate_id: str | None = None
    active_mode: Literal["evolve", "audit", "review_pr"] = "evolve"
    allow_remote_pr_actions: bool = False
    current_stage: str = "scope_and_design"
    candidate_base_revisions: dict[str, str] = Field(default_factory=dict)
    zero_code_disproofs: dict[str, dict[str, str | None]] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def drop_retired_checkpoint_fields(cls, data: object) -> object:
        """Ignore retired `verification_receipts` when loading older maintenance checkpoints."""
        if isinstance(data, dict) and "verification_receipts" in data:
            cleaned = dict(data)
            cleaned.pop("verification_receipts", None)
            return cleaned
        return data


def forersi_maintain_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return pool_checkpoint_path(session_directory)


def load_forersi_maintain_checkpoint(session_directory: Path) -> ForersiMaintainCheckpoint:
    """Read `ForersiMaintainCheckpoint` from disk, returning an empty checkpoint if absent."""
    return load_pool_checkpoint(session_directory, ForersiMaintainCheckpoint)


def save_forersi_maintain_checkpoint(
    session_directory: Path,
    checkpoint: ForersiMaintainCheckpoint,
) -> None:
    """Atomically write `ForersiMaintainCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    save_pool_checkpoint(session_directory, checkpoint)
