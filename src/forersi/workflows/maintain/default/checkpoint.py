# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `ForersiMaintainCheckpoint` persistence for `ForersiMaintainWorkflow`."""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    LeadCheckerCheckpoint,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation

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
    published_report_names: list[str] = Field(default_factory=list)
    repository_root: str | None = None
    active_candidate_id: str | None = None
    blind_check_candidate_id: str | None = None
    active_mode: Literal["evolve", "audit", "review_pr"] = "evolve"
    locked_mode: Literal["evolve", "audit", "review_pr"] | None = None
    active_scope: Literal["small_local", "major_structural"] = "major_structural"
    allow_remote_pr_actions: bool = False
    current_stage: str = "scope_and_design"
    candidate_base_revisions: dict[str, str] = Field(default_factory=dict)
    zero_code_disproofs: dict[str, dict[str, str | None]] = Field(default_factory=dict)
    planned_slices: list[dict[str, object]] = Field(default_factory=list)
    completed_slice_ids: list[str] = Field(default_factory=list)
    external_primary_references: list[str] = Field(default_factory=list)
    readonly_prototype_path: str | None = None
    slice_relay_count: int = 0
    watchdog_auto_allocation: AgentAllocation | None = None
    exploration_policy_revision: int = 0
    knowledge_curation_interval_override: int | None = None
    watchdog_reflection_interval_override: int | None = None
