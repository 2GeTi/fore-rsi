# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable `DesignOrder` queue and `EvolutionCheckpoint` persistence for `DefaultMetaWorkflow`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint

__all__ = [
    "CHECKPOINT_FILENAME",
    "DESIGNERS_WORKGROUP_NAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "WORKFLOW_PROFILE_FILENAME",
    "DesignOrder",
    "DesignOrderStatus",
    "EvolutionCheckpoint",
    "EvolutionSwitchMode",
    "evolution_checkpoint_path",
    "load_evolution_checkpoint",
    "save_evolution_checkpoint",
]

SUPERVISORS_WORKGROUP_NAME = "supervisors"
DESIGNERS_WORKGROUP_NAME = "designers"
WORKFLOW_PROFILE_FILENAME = "workflow_profile.md"
CHECKPOINT_FILENAME = "checkpoint.json"

type EvolutionSwitchMode = Literal[
    "hot_switch",
    "resume_reload",
    "new_session",
    "offline_only",
]
type DesignOrderStatus = Literal[
    "pending",
    "in_progress",
    "awaiting_review",
    "rework_requested",
    "approved",
    "cancelled",
]


class DesignOrder(BaseModel):
    """Structured workflow design or refinement order dispatched by `Supervisor` to `Designer`."""

    model_config = ConfigDict(extra="forbid")

    order_id: str
    title: str
    parent_exploration_ids: list[str] = Field(default_factory=list)
    primary_evidence: str
    upstream_root_cause: str
    symmetric_paths: list[str] = Field(default_factory=list)
    acceptance_criteria: str
    recommended_switch_tier: EvolutionSwitchMode = "hot_switch"
    status: DesignOrderStatus = "pending"
    assigned_designer: str | None = None
    candidate_id: str | None = None
    rework_rounds: int = 0
    designer_summary: str | None = None
    review_summary: str | None = None


class EvolutionCheckpoint(BaseModel):
    """Durable runtime checkpoint persisted at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="forbid")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    supervisor_name: str | None = None
    designer_name: str | None = None
    designer_conversation_order_id: str | None = None
    supervisor_review_number: int = 0
    order_sequence: int = 0
    design_orders: list[DesignOrder] = Field(default_factory=list)
    active_inner_session: str | None = None
    managed_inner_sessions: list[str] = Field(default_factory=list)
    observing_candidate_id: str | None = None
    next_check_after_seconds: int = 300
    wake_after_inner_events: int = 1
    pending_feedback: str | None = None
    pending_wake_reasons: list[str] = Field(default_factory=list)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)


def evolution_checkpoint_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def load_evolution_checkpoint(session_directory: Path) -> EvolutionCheckpoint:
    """Read `EvolutionCheckpoint` from disk, returning an empty checkpoint if absent."""
    path = evolution_checkpoint_path(session_directory)
    if not path.is_file():
        return EvolutionCheckpoint()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvolutionCheckpoint.model_validate(raw)


def save_evolution_checkpoint(session_directory: Path, checkpoint: EvolutionCheckpoint) -> None:
    """Atomically write `EvolutionCheckpoint` to `<session>/runtime/workflow/checkpoint.json`."""
    path = evolution_checkpoint_path(session_directory)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        path,
        json.dumps(checkpoint.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
    )
