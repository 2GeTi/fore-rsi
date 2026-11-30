# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to the `default` workflow's Coordinator.

Each function's docstring is served directly to the Coordinator LLM over MCP; internal
scheduling, transaction, and ordering invariants are documented in inline `#` comments.
"""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.agent_runtimes import get_agent_runtime_class
from fore_rsi.workflow_runtimes.task import TaskSubmission
from fore_rsi.workflow_runtimes.types import RequiredText

from ..watchdog.agent import WatchdogAgent

if TYPE_CHECKING:
    from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: "DefaultWorkflow",
) -> dict[str, int]:
    """Convert the user's requirements into a complete and accurate task declaration for the team.

    Submit every field on the first submission and on updates. Preserve unchanged requirements. Use empty
    collections where appropriate. In agent_team.roles, provide at least one model, effort, and quota
    allocation for both Explorer and Checker. Use quota 0 to pause a role. Keep credentials in the host environment.

    The tool returns revision_number after publication and quota application. An unchanged declaration
    returns the same revision number and can retry a blocked experiment allocation.
    """
    roles = task_submission.agent_team.roles
    if workflow.default_agent_config.harness == "pi":
        runtime_class = get_agent_runtime_class("pi")
        distinct_models = list(
            dict.fromkeys(
                allocation.model
                for allocations in roles.values()
                for allocation in allocations
                if allocation.model and allocation.quota != 0
            )
        )
        for model in distinct_models:
            if not await runtime_class.can_open_standby(model=model):
                raise ToolError(
                    f"Task declaration was not accepted: Pi credentials are missing for model "
                    f"{model!r} (configure its provider with `pi auth login` or select an authenticated model)."
                )
    try:
        # Stage 1: Validate role contracts, Watchdog cadence, and experiment execution mode inside the
        # scheduler's transactional quota update so rejected declarations roll back quota changes.
        async with workflow.agent_scheduler.role_quota_update(roles):
            for role in workflow.exploration_roles:
                if not roles.get(role.role_name):
                    raise ValueError(f"agent_team.roles.{role.role_name} must contain at least one allocation.")
            watchdog_enabled = any(allocation.quota for allocation in roles.get(WatchdogAgent.role_name, ()))
            if watchdog_enabled and task_submission.agent_team.watchdog_interval_seconds is None:
                raise ValueError("agent_team.watchdog_interval_seconds is required when Watchdog is enabled.")
            workflow.ensure_subflows_restored()
            workflow.experiments.validate_execution_mode(task_submission)
            previous = workflow.task.current_task
            task_revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
            )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error

    # Stage 2: Invariant — `role_quota_update` commits new quotas before subflows react to `task_revision`,
    # then `request_team_update` schedules Experimenter pool resizing and resource re-coordination.
    workflow.experiments.request_team_update(previous, task_revision)
    await workflow.activate_from_coordinator()
    return {"revision_number": task_revision.revision_number}


async def resume_workflow(*, workflow: "DefaultWorkflow") -> dict[str, object]:
    """Resume team execution of a paused, stopped, or completed session under its current accepted task.

    Call this when the user asks to continue a stopped, paused, or completed session without
    changing the task declaration. If the task previously stopped due to an exhausted time_budget
    or confirmed stop_conditions, update the task with submit_task instead.
    """
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the team.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget or "
                "constraints.stop_conditions with submit_task to continue."
            )
    await workflow.activate_from_coordinator(force_search_slots=True)
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: "DefaultWorkflow",
) -> dict[str, object]:
    """Stop or pause the workflow when the user asks to halt execution.

    Leave finish_task false when the user asks to pause or stop for now so in-flight explorations
    and checkpoints remain resumable via `fore-rsi resume` or `resume_workflow`. Set finish_task
    true when the user asks to end or conclude the entire task, retiring unfinished branches and
    writing the final report.
    """
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


async def request_exploration_direction(direction: RequiredText, *, workflow: "DefaultWorkflow") -> dict[str, str]:
    """Request an additional independent investigation and explain what the new group should examine.

    Use this for a concrete line of work, not to change parallelism. The assigned Explorer submits
    a proposed item, and its Checker reviews the direction before implementation.
    """
    # Guard against pre-startup or stopped-session direction requests before waking `ExplorationSubflow`.
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task to an active workflow before requesting another direction.")
    await workflow.activate_from_coordinator()
    workflow.exploration.request_direction(direction)
    return {"requested_direction": direction}


async def relay_experiment_result(exploration_id: RequiredText, *, workflow: "DefaultWorkflow") -> dict[str, str]:
    """Read the operator's experiment report from the item identified by exploration_id.

    Write the JSON file at the report path in the item's exploration record. Include exploration_id,
    report (Markdown), experiment_summary (one line), resources_released (true after operator confirmation),
    and measurements (each condition, metric, unit, direction higher/lower, status valid/reference/failed,
    value or null, evidence, and optional parents with exploration_id, value and evidence for measured
    ancestor configurations such as baseline #0 or direct parents). Use [] if there are no quantitative
    measurements or identifiable metric attempts.
    """
    # Validates `<item>/experiment_report.json` and resolves the waiting Explorer's Future.
    try:
        workflow.experiments.record_external_report(exploration_id)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}


async def confirm_experiment_cleanup(
    exploration_id: RequiredText, evidence: RequiredText, *, workflow: "DefaultWorkflow",
) -> dict[str, str]:
    """Release a held measurement environment after its operator confirms the run is stopped.

    Relay the observed cleanup of the identified experiment's services, jobs and reserved hardware.
    This returns its existing report to the Explorer without running the measurement again.
    """
    # Clears `cleanup_pending` on an interrupted team experiment and unblocks its Explorer & Experimenter.
    try:
        workflow.experiments.confirm_cleanup(exploration_id, evidence)
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}
