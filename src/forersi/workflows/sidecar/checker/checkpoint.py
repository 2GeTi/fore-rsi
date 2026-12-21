# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `SidecarCheckerCheckpoint` persistence for `SidecarCheckerWorkflow`."""

from __future__ import annotations

from pydantic import ConfigDict

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SidecarCheckerCheckpoint",
]


class SidecarCheckerCheckpoint(LeadCheckerCheckpoint):
    """Checkpoint persisted at `<sidecar>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    target_session: str | None = None
    verification_number: int = 0
