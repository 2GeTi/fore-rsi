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
    """Convert the user's RSI workflow requirements into a structured task declaration.

    Submit every field on initial intake and on updates. `rsi-default` uses a 3-role team
    (`Coordinator`, `Supervisor`, `Checker`) without inner Task-layer `Explorer` or `Experimenter`
    roles or sidecar `Watchdog` (`Supervisor` serves as unified workflow architect and inner-session
    lead, and `Checker` independently audits `mature` promotions and final `finish` claims). Allocate
    flagship reasoning models (`effort='high'` or `'xhigh'`) for `Supervisor` (quota 1) and `Checker`
    (quota 1, preferentially a distinct model family when available). Omit `Coordinator` from
    `agent_team.roles`. Set `watchdog_interval_seconds` to the fallback supervision ceiling (default
    `1800`, since inner settlements and alerts wake `Supervisor` immediately via `SessionMonitor`) or
    `null`.
    """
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
    """Deliver an immediate operator steering instruction with deep intent interpretation to Supervisor.

    Users often give brief, casual feedback pointing at one visible symptom. Pass the user's exact
    words in `note`, explain the deeper underlying motivation and quality bar in `interpreted_intent`,
    and expand implied sibling surfaces, symmetric lifecycle paths, and acceptance checks in
    `expanded_checks` so `shared/operator_intent.md` guides `Supervisor` and blind `Checker` cleanly.
    """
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
