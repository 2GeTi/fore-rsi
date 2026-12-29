# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared Coordinator MCP tool handlers for 3-role `LeadCheckerPoolWorkflow` subclasses.

Owns task declaration validation (`submit_lead_checker_task`) and operator steering dispatch
(`steer_lead_member_tool`) used by Layer-2 `rsi-default`, Layer-3 `forersi-maintain`, and the
`sidecar-{checker,watchdog,knowledge}` Coordinators.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    commit_coordinator_task_submission,
    resolve_coordinator_task_submission,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
        LeadCheckerPoolWorkflow,
    )

__all__ = [
    "steer_lead_member_tool",
    "submit_lead_checker_task",
]


async def submit_lead_checker_task(
    task_submission: TaskSubmission | None,
    submission_file: str | None = None,
    *,
    workflow: LeadCheckerPoolWorkflow[Any],
    role_guidance: str,
) -> dict[str, int]:
    """Validate 3-role `Coordinator` + `Lead` + `Checker` allocations and publish `task_submission`.

    Called by `CoordinatorAgent.submit_task` across `LeadCheckerPoolWorkflow` subclasses.
    Raises `ToolError` on unknown roles, explicit `Coordinator` allocation, or zero active
    lead/checker quota so the Coordinator corrects the declaration in the same turn.
    """
    resolved_submission = resolve_coordinator_task_submission(
        task_submission,
        submission_file,
        session_directory=workflow.session_directory,
    )
    roles = resolved_submission.agent_team.roles
    coordinator_role = workflow.coordinator_role_cls.role_name
    lead_role = workflow.lead_role_cls.role_name
    checker_role = workflow.checker_role_cls.role_name
    if coordinator_role in roles:
        raise ToolError(
            f"Task declaration was not accepted: omit {coordinator_role} from agent_team.roles "
            f"({coordinator_role} uses the session's entry --harness / --model / --effort)."
        )
    allowed_roles = {
        *workflow.agent_scheduler.role_classes,
        *workflow.agent_scheduler.companion_role_names,
    }
    for role_name in roles:
        if role_name not in allowed_roles:
            available = ", ".join(sorted(allowed_roles))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. "
                f"Available roles in `{workflow.workflow_name}`: {available} {role_guidance}"
            )

    has_any_lead = any(
        any(item.quota != 0 for item in roles.get(role_name, ()))
        for role_name in (lead_role, checker_role)
    )
    if not has_any_lead:
        role_label = (
            f"`{checker_role}`"
            if lead_role == checker_role
            else f"`{lead_role}` and `{checker_role}`"
        )
        raise ToolError(
            "Task declaration was not accepted: allocate at least one non-zero quota for "
            f"{role_label} in `agent_team.roles`."
        )

    effective_roles = workflow.effective_team_roles(roles)
    for required_role in (lead_role, checker_role):
        if not any(item.quota != 0 for item in effective_roles.get(required_role, ())):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{required_role} "
                "must contain at least one non-zero allocation."
            )

    had_prior_task = workflow.task.current_task is not None
    previous, revision = await commit_coordinator_task_submission(
        workflow,
        resolved_submission,
        effective_roles,
    )
    await workflow.activate_from_coordinator()
    if had_prior_task:
        await workflow.notify_task_revision_updated(revision, previous=previous)
    else:
        workflow.notify_operator_interrupt()
    return {"revision_number": revision.revision_number}


async def steer_lead_member_tool(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    urgent: bool = False,
    workflow: LeadCheckerPoolWorkflow[Any],
) -> dict[str, str]:
    """Validate active task state and deliver an operator steering note to `workflow.lead_role_cls`.

    Called by `CoordinatorAgent` steering tools in `LeadCheckerPoolWorkflow` subclasses.
    Raises `ToolError` when the session is already stopped or no task revision is active yet.
    """
    lead_role = workflow.lead_role_cls.role_name
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError(f"Submit a task with `submit_task` before steering {lead_role}.")
    await workflow.activate_from_coordinator()
    await workflow.deliver_lead_steering(
        note,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
        urgent=urgent,
    )
    return {"steered": note}
