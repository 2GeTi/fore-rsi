# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `RsiDefaultWorkflow`'s Coordinator."""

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
    from ...workflow import RsiDefaultWorkflow

__all__ = [
    "resume_workflow",
    "steer_supervisor",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: RsiDefaultWorkflow,
) -> dict[str, int]:
    """Convert the user's RSI workflow requirements into a structured task declaration (`Supervisor` + `Checker`)."""
    return await submit_lead_checker_task(
        task_submission,
        workflow=workflow,
        role_guidance=(
            "(do not allocate inner Task-layer `Explorer` or `Experimenter` roles or sidecar "
            "`Watchdog`; `Supervisor` authors workflow directories and leads inner sessions while "
            "`Checker` independently audits `mature` promotions and `finish` claims)."
        ),
    )


async def steer_supervisor(
    note: RequiredText,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    *,
    workflow: RsiDefaultWorkflow,
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction and expanded checks to `Supervisor`."""
    return await steer_lead_member_tool(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
        workflow=workflow,
    )


async def resume_workflow(*, workflow: RsiDefaultWorkflow) -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby RSI workflow session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: RsiDefaultWorkflow,
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) the RSI workflow session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)
