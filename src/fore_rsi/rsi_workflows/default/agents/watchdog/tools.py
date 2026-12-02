# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handler publishing the Watchdog's completed Markdown review report."""

from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import WatchdogAgent


async def submit_watchdog_report(report_path: RequiredText, *, watchdog: "WatchdogAgent") -> dict[str, str]:
    """Publish an existing Markdown report by absolute path and return its location.

    Write the report at the path assigned to this review before calling the tool.
    Send any actionable reminders directly with send_team_message; they are not part of this submission.
    """
    watchdog.require_tool_submission(submit_watchdog_report.__name__)
    # Verifies `report_path` is a non-empty `.md` file at `watchdog.review_path` and updates `published.json`.
    try:
        path = watchdog.reports.publish(Path(report_path), watchdog.review_path)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    watchdog.workflow.report_requested.set()
    return {"report_path": str(path)}
