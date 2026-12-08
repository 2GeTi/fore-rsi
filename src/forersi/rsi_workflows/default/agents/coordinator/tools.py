# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed exclusively to the `default` workflow's Coordinator.

Each function's docstring is served directly to the Coordinator LLM over MCP; internal
scheduling, transaction, and ordering invariants are documented in inline `#` comments.
"""

from subprocess import CalledProcessError
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.pricing import (
    pricing_slug_candidates,
    resolve_model_pricing,
)
from forersi.agent_runtimes.usage import SessionUsageSummary
from forersi.config import user_pricing_path
from forersi.workflow_runtimes.agent_scheduler import ModelTier
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.types import RequiredText

from ..watchdog.agent import WatchdogAgent

if TYPE_CHECKING:
    from forersi.rsi_workflows.default.workflow import DefaultWorkflow


async def submit_task(
    task_submission: TaskSubmission,
    *,
    workflow: "DefaultWorkflow",
) -> dict[str, int]:
    """Convert the user's requirements into a complete and accurate task declaration for the team.

    Submit every field on the first submission and on updates. Preserve unchanged requirements. Use empty
    collections where appropriate. In agent_team.roles, provide at least one allocation (model, effort,
    quota, and optional harness: 'pi', 'codex', 'claude', or 'agy', or null to inherit the session
    default --harness) for both Explorer and Checker, and include a Watchdog allocation (quota 1, with
    watchdog_interval_seconds defaulting to 3600 when no cadence is stated) unless the user or task
    explicitly disables Watchdog monitoring. Set agent_team.context_window_tokens and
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
    for role_name in roles:
        if role_name not in workflow.agent_scheduler.role_classes:
            available = ", ".join(sorted(workflow.agent_scheduler.role_classes))
            raise ToolError(
                f"Task declaration was not accepted: Unknown agent role {role_name!r}. Available roles: {available}."
            )
    for role in workflow.exploration_roles:
        if not roles.get(role.role_name):
            raise ToolError(
                f"Task declaration was not accepted: agent_team.roles.{role.role_name} must contain at least one allocation."
            )
    watchdog_enabled = any(allocation.quota for allocation in roles.get(WatchdogAgent.role_name, ()))
    if watchdog_enabled and task_submission.agent_team.watchdog_interval_seconds is None:
        raise ToolError(
            "Task declaration was not accepted: agent_team.watchdog_interval_seconds is required when Watchdog is enabled."
        )
    effective_roles = workflow.effective_team_roles(roles)
    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
    )
    if task_submission.constraints.cost_budget is not None and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )

    workflow.ensure_subflows_restored()
    try:
        workflow.experiments.validate_execution_mode(task_submission)
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    try:
        # Commit quotas and the persisted revision atomically under `role_quota_update`.
        team = task_submission.agent_team
        async with workflow.agent_scheduler.role_quota_update(
            effective_roles,
            context_window_tokens=team.effective_context_window_tokens,
            auto_compact_percent=team.effective_auto_compact_percent,
        ):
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
    changing the task declaration. If the task previously stopped due to an exhausted time_budget,
    token_budget, or cost_budget, or confirmed stop_conditions, update the task with submit_task instead.
    """
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the team.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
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
    and checkpoints remain resumable via `forersi resume` or `resume_workflow`. Set finish_task
    true when the user asks to end or conclude the entire task, retiring unfinished branches and
    writing the final report.
    """
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


async def request_exploration_direction(
    direction: RequiredText,
    tier: ModelTier | None = None,
    *,
    workflow: "DefaultWorkflow",
) -> dict[str, str]:
    """Request an additional independent investigation and explain what the next Explorer should examine.

    Use this for a concrete line of work, not to change parallelism. Pass optional `tier="fast"`
    when queuing a well-scoped refinement variant atop an existing `mature` architecture for
    `fast` Explorer slots, or omit/`"strong"` for open-ended architectural or synthesis directions.
    """
    # Guard against pre-startup or stopped-session direction requests before waking `ExplorationSubflow`.
    if (stop_reason := workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    if workflow.task.current_task is None or workflow.task.submissions_closed:
        raise ToolError("Submit a task to an active workflow before requesting another direction.")
    await workflow.activate_from_coordinator()
    resolved_tier = workflow.exploration.request_direction(direction, tier=tier)
    out: dict[str, str] = {"requested_direction": direction}
    if resolved_tier is not None:
        out["tier"] = resolved_tier
    return out


async def relay_experiment_result(exploration_id: RequiredText, *, workflow: "DefaultWorkflow") -> dict[str, str]:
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


# ------------------------------------------------------------------
# Backend readiness and model-pricing validation helpers
# ------------------------------------------------------------------


async def check_team_backends_ready(
    workflow: "DefaultWorkflow",
    roles: dict[str, list] | None = None,
) -> str | None:
    """Install any missing team CLIs and verify non-interactive credentials, returning a blocker or `None`."""
    if roles is None:
        revision = workflow.task.current_task
        if revision is None:
            return None
        roles = workflow.effective_team_roles(revision.task_submission.agent_team.roles)
    default_harness = canonical_harness_name(workflow.default_agent_config.harness)
    distinct_targets = list(
        dict.fromkeys(
            (
                canonical_harness_name(allocation.harness)
                if allocation.harness is not None
                else default_harness,
                allocation.model,
            )
            for role_name, allocations in roles.items()
            if role_name != "Coordinator" and any(item.quota != 0 for item in allocations)
            for allocation in allocations
        )
    )
    installed_harnesses: set[str] = set()
    for target_harness, model in distinct_targets:
        runtime_class = get_agent_runtime_class(target_harness)
        if target_harness not in installed_harnesses:
            try:
                await runtime_class.ensure_installed()
            except (OSError, CalledProcessError, RuntimeError) as error:
                return f"could not install or locate {target_harness!r} CLI: {error}"
            installed_harnesses.add(target_harness)
        if not await runtime_class.can_open_standby(model=model):
            return (
                f"{target_harness!r} credentials (or workspace trust) are missing for model {model!r}. "
                f"Authenticate {target_harness!r} in a shell or select an authenticated backend/model."
            )
    return None


def find_unpriced_budget_models(
    workflow: "DefaultWorkflow",
    roles: dict[str, list],
    usage_summary: SessionUsageSummary,
) -> tuple[str, ...]:
    """Return distinct active or standby-fallback models lacking USD pricing rules for `cost_budget`."""
    priced_slugs = {
        slug
        for model_name, usage in usage_summary.by_model.items()
        if usage.unpriced_tokens == 0 and usage.has_cost
        for slug in pricing_slug_candidates(model_name)
    }
    unpriced: list[str] = list(usage_summary.unpriced_models)
    seen_slugs = {slug for name in unpriced for slug in pricing_slug_candidates(name)}
    candidates: list[str] = []
    if workflow.config.entry_model:
        candidates.append(workflow.config.entry_model)
    for role_name, allocations in roles.items():
        if role_name != "Coordinator" and any(item.quota != 0 for item in allocations):
            for allocation in allocations:
                candidates.append(allocation.model)
    for model_name in candidates:
        slugs = pricing_slug_candidates(model_name)
        if (
            model_name not in unpriced
            and not (slugs and any(slug in priced_slugs or slug in seen_slugs for slug in slugs))
            and resolve_model_pricing(model_name) is None
        ):
            unpriced.append(model_name)
            seen_slugs.update(slugs)
    return tuple(unpriced)
