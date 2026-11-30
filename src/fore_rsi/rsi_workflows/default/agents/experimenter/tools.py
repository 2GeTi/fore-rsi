# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for resource claims and report publication.

Docstrings on `set_experiment_resources` and `submit_experiment_report` are surfaced
directly to the Experimenter LLM; exclusivity and validation rules live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import ExperimenterAgent


async def set_experiment_resources(
    resource_ids: list[RequiredText], reason: RequiredText, *, experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Declare the full set of task resources you will use. An empty list means standby.

    Keep any units still in use. Omit a unit only after checking that your jobs no longer use it.
    Coordinate changes with teammates by message. Only this tool's successful result changes your
    allocation: you can claim free units, never units another member still holds.
    """
    # Delegates atomic conflict detection, unit updates, and peer inbox notices to `ExperimentSubflow`.
    try:
        return experimenter.workflow.experiments.set_member_resources(experimenter, resource_ids, reason)
    except ValueError as error:
        raise ToolError(str(error)) from error


async def submit_experiment_report(*, experimenter: "ExperimenterAgent") -> dict[str, str]:
    """Read and validate the report at the assigned item path and acknowledge its item ID."""
    experimenter.require_tool_submission(submit_experiment_report.__name__)
    # Validates `<item>/experiment_report.json` and cited local evidence before storing `experimenter.report`.
    try:
        item_id = experimenter.workflow.experiments.record_member_report(experimenter)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": item_id}
