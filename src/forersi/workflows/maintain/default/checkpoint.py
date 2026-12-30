# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Minimal durable `ForersiMaintainCheckpoint` persistence for `ForersiMaintainWorkflow`."""

from __future__ import annotations

from pydantic import ConfigDict, Field

from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "MAINTAINERS_WORKGROUP_NAME",
    "ForersiMaintainCheckpoint",
]

MAINTAINERS_WORKGROUP_NAME = "maintainers"


class ForersiMaintainCheckpoint(LeadCheckerCheckpoint):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    maintainer_name: str | None = None
    review_number: int = 0
    repository_root: str | None = None
    active_candidate_id: str | None = None
    blind_check_candidate_id: str | None = None
    allow_remote_pr_actions: bool = False
    current_stage: str = "work"
    candidate_base_revisions: dict[str, str] = Field(default_factory=dict)
    published_report_names: list[str] = Field(default_factory=list)
