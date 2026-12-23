# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `KnowledgeCheckpoint` persistence for `SidecarKnowledgeWorkflow`."""

from __future__ import annotations

from forersi.workflow_runtimes.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "CURATORS_WORKGROUP_NAME",
    "KnowledgeCheckpoint",
]

CURATORS_WORKGROUP_NAME = "curators"


class KnowledgeCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    curator_name: str | None = None
    active_candidate_id: str | None = None
    active_candidate_continue_turns: int = 0
    sync_target_dir: str | None = None
