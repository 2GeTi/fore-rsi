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
    *,
    watchdog: "WatchdogAgent",
) -> dict[str, str]:
    """Publish an existing Markdown report by absolute path and deliver any urgent nudges natively.

    Write the report at the path assigned to this review before calling the tool. Pass optional
    `nudges` mapping active `"workgroup/member"` names (such as `"global/coordinator"`,
    `"experiments/experimenter-1"`, or `"workgroup-2/explorer-2"`) to concise, evidence-backed
    actions when immediate intervention is warranted.
    """
    watchdog.require_tool_submission(submit_watchdog_report.__name__)
    # Verifies `report_path` is a non-empty `.md` file at `watchdog.review_path` and updates `published.json`.
    try:
        path = watchdog.reports.publish(Path(report_path), watchdog.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    watchdog.workflow.request_report_refresh()
    await watchdog.workflow.deliver_watchdog_nudges(watchdog, path, nudges)
    return {"report_path": str(path)}
