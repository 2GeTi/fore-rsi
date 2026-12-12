# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to `RsiDefaultWorkflow`'s Coordinator."""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    commit_coordinator_task_submission,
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
    workflow: "RsiDefaultWorkflow",
) -> dict[str, int]:
    """Convert the user's RSI workflow requirements into a structured task declaration.

    Submit every field on initial intake and on updates. `rsi-default` uses a 3-role team
    (`Coordinator`, `Supervisor`, `Checker`) without Task-Layer `Explorer`, `Experimenter`, or
    `Watchdog` roles (`Supervisor` serves as unified workflow architect and inner-session lead, and
    `Checker` independently audits `mature` promotions and final `finish` claims). Allocate flagship
    reasoning models (`effort='high'` or `'xhigh'`) for `Supervisor` (quota 1) and `Checker`
    (quota 1, preferentially a distinct model family when available). Omit `Coordinator` from
    `agent_team.roles`. Set `watchdog_interval_seconds` to the supervision polling ceiling (for
    example `300` or `600`) or `null`.
    """
    roles = task_submission.agent_team.roles
    if "Coordinator" in roles:
        raise ToolError(
            "Task declaration was not accepted: omit Coordinator from agent_team.roles "
            "(Coordinator uses the session's entry --harness / --model / --effort)."
        )
    for role_name in roles:
        if role_name not in workflow.agent_scheduler.role_classes:
            available = ", ".join(sorted(workflow.agent_scheduler.role_classes))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available roles in `rsi-default`: {available} "
                "(do not allocate Task-Layer `Explorer`, `Experimenter`, or `Watchdog` roles; "
                "`Supervisor` authors workflow directories and leads inner sessions while "
                "`Checker` independently audits `mature` promotions and `finish` claims)."
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in ("Supervisor", "Checker")
    )
    if not has_any_lead:
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            "`Supervisor` and `Checker` in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in ("Supervisor", "Checker"):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    had_prior_task = workflow.task.current_task is not None
    _, revision = await commit_coordinator_task_submission(
        workflow,
        task_submission,
        effective_roles,
    )
    await workflow.activate_from_coordinator()
    if had_prior_task:
        await workflow.notify_task_revision_updated(revision)
    else:
        workflow.notify_operator_interrupt()
    return {"revision_number": revision.revision_number}


async def steer_supervisor(
    note: RequiredText,
    *,
    workflow: "RsiDefaultWorkflow",
) -> dict[str, str]:
    """Deliver an immediate operator steering instruction or inner-session focus update to Supervisor."""
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task with `submit_task` before steering Supervisor.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_supervisor_steering(note)
    return {"steered": note}


async def resume_workflow(*, workflow: "RsiDefaultWorkflow") -> dict[str, object]:
    """Resume execution of a paused, stopped, or standby RSI workflow session."""
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator()
    workflow.notify_operator_interrupt()
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: "RsiDefaultWorkflow",
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) the RSI workflow session."""
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)
