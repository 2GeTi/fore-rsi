# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `SidecarKnowledgeWorkflow`'s Coordinator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import SidecarKnowledgeWorkflow

__all__ = [
    "resume_workflow",
    "steer_curator",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: SidecarKnowledgeWorkflow,
) -> dict[str, int]:
    """Convert the user's knowledge-curation goal, sources, and target directory into a task declaration.

    `sidecar-knowledge` uses a 3-role team (`Coordinator`, `Curator`, `Checker`). Allocate `Curator`
    (`quota: 1`) for primary-source research and tree consolidation, and `Checker` (`quota: 1`,
    preferentially a distinct model family) for independent blind verification. Omit `Coordinator`
    from `agent_team.roles`.
    """
    return await submit_lead_checker_task(
        task_submission,
        workflow=workflow,
        role_guidance="(`Curator` and `Checker`).",
    )


async def steer_curator(
    note: RequiredText,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    *,
    workflow: SidecarKnowledgeWorkflow,
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction or topic priority update to Curator."""
    return await steer_lead_member_tool(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
        workflow=workflow,
    )


async def resume_workflow(*, workflow: SidecarKnowledgeWorkflow) -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby knowledge-curation session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: SidecarKnowledgeWorkflow,
) -> dict[str, object]:
    """Pause resumably (`finish_task=false`) or terminate (`finish_task=true`) this session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)
