# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `SidecarWatchdogWorkflow`'s Coordinator."""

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
    from ...workflow import SidecarWatchdogWorkflow

__all__ = [
    "resume_workflow",
    "steer_auditor",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: SidecarWatchdogWorkflow,
) -> dict[str, int]:
    """Convert the user's watchdog oversight goal and target session into a task declaration.

    `sidecar-watchdog` uses a 3-role team (`Coordinator`, `Auditor`, `Checker`). Allocate
    `Auditor` (`quota: 1`) for continuous telemetry diagnosis and direct file/session repairs, and
    `Checker` (`quota: 1`, preferentially a distinct model family) for independent blind review
    of high-impact interventions. Omit `Coordinator` from `agent_team.roles`.
    """
    return await submit_lead_checker_task(
        task_submission,
        workflow=workflow,
        role_guidance="(`Auditor` and `Checker`).",
    )


async def steer_auditor(
    note: RequiredText,
    *,
    workflow: SidecarWatchdogWorkflow,
) -> dict[str, str]:
    """Deliver an immediate operator oversight instruction to Auditor."""
    return await steer_lead_member_tool(note, workflow=workflow)


async def resume_workflow(*, workflow: SidecarWatchdogWorkflow) -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby watchdog session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: SidecarWatchdogWorkflow,
) -> dict[str, object]:
    """Pause resumably (`finish_task=false`) or terminate (`finish_task=true`) this session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)
