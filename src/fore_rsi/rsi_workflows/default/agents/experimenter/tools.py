# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Accept an Experimenter's resource allocation and its observed run report."""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    ExperimentReport,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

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
    try:
        return experimenter.workflow.experiments.set_member_resources(experimenter, resource_ids, reason)
    except ValueError as error:
        raise ToolError(str(error)) from error


async def submit_experiment_report(
    report: RequiredText,
    experiment_summary: SingleLineText,
    resources_released: bool,
    measurements: list[ExperimentMetricResult],
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, bool]:
    """Submit the observed measurements, detailed report, node label and cleanup status.

    Use one line for experiment_summary, e.g. 'throughput +20%', '3/3 passed' or 'no data'.
    List each condition and metric once in measurements, with the observed value and its source.
    Use [] for work with no quantitative observations or identifiable metric attempts. Cite a parent
    only if its configuration was actually measured under the same conditions. In report, identify
    the measured revision, commands, comparison results and outstanding jobs. Set resources_released
    to true only when the allocation is safe for the next experiment; use false if cleanup is unconfirmed.
    """
    experimenter.require_tool_submission(submit_experiment_report.__name__)
    submission = ExperimentReport(
        text=report, summary=experiment_summary, resources_released=resources_released, measurements=measurements,
    )
    try:
        experimenter.workflow.experiments.record_member_report(experimenter, submission)
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {"submitted": True}
