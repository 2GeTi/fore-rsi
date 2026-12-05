# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handler publishing the Watchdog's completed Markdown review report."""

from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import WatchdogAgent


async def submit_watchdog_report(
    report_path: RequiredText,
    nudges: dict[str, str] | None = None,
    requested_directions: list[RequiredText] | None = None,
    *,
    watchdog: "WatchdogAgent",
) -> dict[str, object]:
    """Publish an existing Markdown report by absolute path and steer internal team work directly.

    Write the report at the path assigned to this review before calling the tool. Pass optional
    `nudges` mapping active internal `"workgroup/member"` names (such as
    `"experiments/experimenter-1"` or `"workgroup-2/explorer-2"`) to concise, evidence-backed
    course corrections, and pass optional `requested_directions` to queue concrete overlooked
    directions or multi-parent syntheses directly onto `ExplorationSubflow` without involving the
    user-facing Coordinator.
    """
    watchdog.require_tool_submission(submit_watchdog_report.__name__)
    # Verifies `report_path` is a non-empty `.md` file at `watchdog.review_path` and updates `published.json`.
    try:
        path = watchdog.reports.publish(Path(report_path), watchdog.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error

    workflow = watchdog.workflow
    workflow.request_report_refresh()
    queued: list[str] = []
    if (
        requested_directions
        and watchdog.review_revision is workflow.task.current_task
        and not workflow.task.should_stop
        and hasattr(workflow, "exploration")
    ):
        for raw_direction in dict.fromkeys(d.strip() for d in requested_directions if d.strip()):
            workflow.exploration.request_direction(raw_direction)
            queued.append(raw_direction)
    await workflow.deliver_watchdog_nudges(watchdog, path, nudges)
    result: dict[str, object] = {"report_path": str(path)}
    if queued:
        result["queued_directions"] = queued
    return result
