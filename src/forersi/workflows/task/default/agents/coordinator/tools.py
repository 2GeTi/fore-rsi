# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to the `task-default` workflow's Coordinator.

Each function's docstring is served directly to the Coordinator LLM over MCP; internal
scheduling, transaction, and ordering invariants are documented in inline `#` comments.
"""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    commit_coordinator_task_submission,
    record_operator_intent,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import TaskDefaultWorkflow

__all__ = [
    "confirm_experiment_cleanup",
    "relay_experiment_result",
    "request_exploration_direction",
    "resume_workflow",
    "stop_workflow",
    "submit_task",
]


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: "TaskDefaultWorkflow",
) -> dict[str, int]:
    """Convert the user's requirements into a complete and accurate task declaration for the team.

    Submit every field on the first submission and on updates. Preserve unchanged requirements. Use empty
    collections where appropriate. In agent_team.roles, provide at least one allocation (model, effort,
    quota, and optional harness: 'pi', 'codex', 'claude', or 'agy', or null to inherit the session
    default --harness) for both Explorer and Checker, and include a Watchdog allocation (quota 1 by
    default, scaling watchdog_interval_seconds from 1800 to the session budget so foundation and
    anomaly checks stay active; omit or set quota 0 only when the user or task explicitly disables
    Watchdog or asks for a brief single-shot check). Set
    agent_team.context_window_tokens and
    agent_team.auto_compact_percent when stated (defaulting to 500000 and 80 when null). Use quota 0 to
    pause a role. Keep credentials in the host environment.

    The tool returns revision_number after publication and quota application. An unchanged declaration
    returns the same revision number and can retry a blocked experiment allocation.
    """
    roles = task_submission.agent_team.roles
    if "Coordinator" in roles:
        raise ToolError(
            "Task declaration was not accepted: omit Coordinator from agent_team.roles "
            "(Coordinator uses the session's entry --harness / --model / --effort)."
        )
    allowed_roles = {
        *workflow.agent_scheduler.role_classes,
        *workflow.companion_role_names,
    } - {"Coordinator"}
    for role_name in roles:
        if role_name not in allowed_roles:
            available = ", ".join(sorted(allowed_roles))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. Available roles: {available}."
            )
    for req_role_name in workflow.required_team_role_names:
        if not roles.get(req_role_name):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{req_role_name} must contain at least one allocation."
            )
    watchdog_enabled = any(allocation.quota for allocation in roles.get("Watchdog", ()))
    if watchdog_enabled and task_submission.agent_team.watchdog_interval_seconds is None:
        raise ToolError(
            "Task declaration was not accepted: agent_team.watchdog_interval_seconds is required when Watchdog is enabled."
        )
    effective_roles = workflow.effective_team_roles(roles)
    workflow.ensure_subflows_restored()

    def validate_experiments() -> None:
        try:
            workflow.experiments.validate_execution_mode(task_submission)
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    previous, task_revision = await commit_coordinator_task_submission(
        workflow,
        task_submission,
        effective_roles,
        before_backend_check=validate_experiments,
    )

    # Stage 2: Invariant — `role_quota_update` commits new quotas before subflows react to `task_revision`,
    # then `request_team_update` schedules Experimenter pool resizing and resource re-coordination.
    workflow.experiments.request_team_update(previous, task_revision)
    await workflow.activate_from_coordinator()
    return {"revision_number": task_revision.revision_number}


async def resume_workflow(*, workflow: "TaskDefaultWorkflow") -> dict[str, object]:
    """Resume team execution of a paused, stopped, or completed session under its current accepted task.

    Call this when the user asks to continue a stopped, paused, or completed session without
    changing the task declaration. If the task previously stopped due to an exhausted time_budget,
    token_budget, or cost_budget, or confirmed stop_conditions, update the task with submit_task instead.
    """
    revision = await resume_pool_workflow(workflow)
    await workflow.activate_from_coordinator(force_search_slots=True)
    return {"resumed": True, "revision_number": revision.revision_number}


async def stop_workflow(
    reason: RequiredText,
    finish_task: bool = False,
    *,
    workflow: "TaskDefaultWorkflow",
) -> dict[str, object]:
    """Stop or pause the workflow when the user asks to halt execution.

    Leave finish_task false when the user asks to pause or stop for now so in-flight explorations
    and checkpoints remain resumable via `forersi resume` or `resume_workflow`. Set finish_task
    true when the user asks to end or conclude the entire task, retiring unfinished branches and
    writing the final report.
    """
    return stop_pool_workflow(workflow, reason, finish_task=finish_task)


async def request_exploration_direction(
    direction: RequiredText,
    interpreted_intent: str | None = None,
    expanded_checks: list[str] | None = None,
    *,
    workflow: "TaskDefaultWorkflow",
) -> dict[str, str]:
    """Request an additional independent investigation and persist interpreted operator intent.

    Pass the user's request in `direction`, explain the underlying motivation in `interpreted_intent`,
    and list implied sibling/symmetric verification checks in `expanded_checks` so
    `shared/operator_intent.md` guides `Explorer`, `Watchdog`, and blind `Checker`.
    """
    # Guard against pre-startup or stopped-session direction requests before waking `ExplorationSubflow`.
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task to an active workflow before requesting another direction.")
    await workflow.activate_from_coordinator()
    record_operator_intent(
        workflow.session_directory,
        source="Operator exploration direction (`Coordinator`)",
        note=direction,
        interpreted_intent=interpreted_intent,
        expanded_checks=expanded_checks,
    )
    workflow.exploration.request_direction(direction)
    return {"requested_direction": direction}


async def relay_experiment_result(
    exploration_id: RequiredText, *, workflow: "TaskDefaultWorkflow"
) -> dict[str, str]:
    """Read the operator's experiment report from the item identified by exploration_id.

    Write the detailed Markdown narrative directly to `experiment_report.md` beside `experiment_report.json`,
    and write the structured JSON file at the report path in the item's exploration record with
    `exploration_id`, `experiment_summary` (one line), `resources_released` (true after operator
    confirmation), and `measurements` (each `condition`, `metric`, `unit`, `direction` higher/lower,
    `status` valid/reference/failed, `value` or null, `evidence`, and optional `parents` with
    `exploration_id`, `value` and `evidence` for measured ancestor configurations; use
    `status='reference'` or `'failed'` on screening stages and reserve `status='valid'` for full
    evaluations). Use `[]` if there are no quantitative measurements or identifiable metric attempts.
    """
    # Validates `<item>/experiment_report.json` and resolves the waiting Explorer's Future.
    try:
        measured_fp = await workflow.experiments.compute_item_workspace_fingerprint(exploration_id)
        workflow.experiments.record_external_report(
            exploration_id,
            measured_workspace_fingerprint=measured_fp,
            fingerprint_checked=True,
        )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}


async def confirm_experiment_cleanup(
    exploration_id: RequiredText,
    evidence: RequiredText,
    *,
    workflow: "TaskDefaultWorkflow",
) -> dict[str, str]:
    """Release a held measurement environment after its operator confirms the run is stopped.

    Relay the observed cleanup of the identified experiment's services, jobs and reserved hardware.
    This returns its existing report to the Explorer without running the measurement again.
    """
    # Clears `cleanup_pending` on an interrupted team experiment and unblocks its Explorer & Experimenter.
    try:
        measured_fp = await workflow.experiments.compute_item_workspace_fingerprint(exploration_id)
        workflow.experiments.confirm_cleanup(
            exploration_id,
            evidence,
            measured_workspace_fingerprint=measured_fp,
            fingerprint_checked=True,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}
