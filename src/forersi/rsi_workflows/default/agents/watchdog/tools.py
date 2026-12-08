# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handler publishing the Watchdog's completed Markdown review and live team controls."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import WatchdogAgent


async def submit_watchdog_report(
    report_path: RequiredText,
    nudges: dict[str, str] | None = None,
    requested_directions: list[RequiredText] | None = None,
    fast_directions: list[RequiredText] | None = None,
    cancel_queued_experiments: dict[str, str] | None = None,
    role_quotas: dict[str, int | Literal["unlimited"]] | None = None,
    explorer_model_quotas: dict[str, int | Literal["unlimited"]] | None = None,
    experiment_resource_units: dict[str, str] | None = None,
    next_review_after_seconds: int | None = None,
    wake_after_settled_nodes: int | None = None,
    *,
    watchdog: "WatchdogAgent",
) -> dict[str, object]:
    """Publish an existing Markdown review by absolute path and steer, rebalance, or schedule next wakeups.

    Write the review at the path assigned to this audit before calling the tool. Pass optional
    `nudges` mapping active internal `"workgroup/member"` names (such as
    `"experimenters/experimenter-1"` or `"explorers/explorer-2"`) to concise, evidence-backed
    course corrections, optional `requested_directions` to queue high-ceiling architectural or
    multi-parent synthesis directions for `strong` Explorers, optional `fast_directions` to queue
    well-scoped refinement variants atop a `mature` architecture for `fast` Explorers, optional
    `cancel_queued_experiments` (`{"<exploration_id>": "<reason>"}`) to retire duplicate or
    already-falsified unstarted `queued_for_experiment` items, optional `role_quotas`
    (`{"Experimenter": 7, "Explorer": 6}`) or `explorer_model_quotas` (`{"fast": 0}` or
    `{"<model_name>": 0}` to zero out unproductive `fast` Explorer allocations while keeping
    `strong` Explorers active), optional `experiment_resource_units` (`{"slot-1": "...", ...}`)
    to align logical measurement units with verified physical capacity, and optional
    `next_review_after_seconds` (`>= 60`) / `wake_after_settled_nodes` (`>= 1`) to set your own
    next audit timer and settled-node wakeup condition matched to the live task pace.
    """
    watchdog.require_tool_submission(submit_watchdog_report.__name__)
    workflow = watchdog.workflow
    reviewed_revision = watchdog.review_revision
    try:
        workflow.configure_watchdog_wakeup(
            next_review_after_seconds=next_review_after_seconds,
            wake_after_settled_nodes=wake_after_settled_nodes,
            validate_only=True,
        )
        await workflow.apply_watchdog_rebalance(
            reviewed_revision=reviewed_revision,
            role_quotas=role_quotas,
            explorer_model_quotas=explorer_model_quotas,
            experiment_resource_units=experiment_resource_units,
            validate_only=True,
        )
        path = watchdog.reports.publish(Path(report_path), watchdog.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    workflow.request_report_refresh()
    cancelled: list[str] = []
    skipped_cancellations: list[str] = []
    requirements_unchanged = workflow.same_task_requirements(
        reviewed_revision, workflow.task.current_task
    )
    if (
        cancel_queued_experiments
        and requirements_unchanged
        and not workflow.task.should_stop
        and hasattr(workflow, "experiments")
    ):
        for raw_id, raw_reason in cancel_queued_experiments.items():
            item_id = raw_id.strip()
            reason = raw_reason.strip()
            if not item_id or not reason:
                continue
            if workflow.experiments.cancel_queued_experiment(item_id, reason):
                cancelled.append(item_id)
            else:
                skipped_cancellations.append(item_id)
    queued: list[str] = []
    queued_fast: list[str] = []
    if (
        (requested_directions or fast_directions)
        and requirements_unchanged
        and not workflow.task.should_stop
        and hasattr(workflow, "exploration")
    ):
        for raw_direction in dict.fromkeys(
            d.strip() for d in (requested_directions or ()) if d.strip()
        ):
            resolved_tier = workflow.exploration.request_direction(raw_direction)
            if resolved_tier == "fast":
                queued_fast.append(raw_direction)
            else:
                queued.append(raw_direction)
        for raw_fast in dict.fromkeys(d.strip() for d in (fast_directions or ()) if d.strip()):
            workflow.exploration.request_direction(raw_fast, tier="fast")
            queued_fast.append(raw_fast)
    await workflow.deliver_watchdog_nudges(watchdog, path, nudges)
    try:
        rebalance_result = await workflow.apply_watchdog_rebalance(
            reviewed_revision=reviewed_revision,
            role_quotas=role_quotas,
            explorer_model_quotas=explorer_model_quotas,
            experiment_resource_units=experiment_resource_units,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
    schedule_result = workflow.configure_watchdog_wakeup(
        next_review_after_seconds=next_review_after_seconds,
        wake_after_settled_nodes=wake_after_settled_nodes,
    )
    result: dict[str, object] = {"report_path": str(path)}
    if cancelled:
        result["cancelled_queued_experiments"] = cancelled
    if skipped_cancellations:
        result["skipped_queued_cancellations"] = skipped_cancellations
    if queued:
        result["queued_directions"] = queued
    if queued_fast:
        result["queued_fast_directions"] = queued_fast
    result.update(rebalance_result)
    result.update(schedule_result)
    return result
