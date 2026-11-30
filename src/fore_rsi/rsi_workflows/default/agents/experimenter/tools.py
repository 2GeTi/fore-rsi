# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for resource claims, background tracking, and reports.

Docstrings on `set_experiment_resources`, `track_experiment`, `list_experiments`, and
`submit_experiment_report` are surfaced directly to the Experimenter LLM; exclusivity,
background PID/timer reminders, and validation rules live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

if TYPE_CHECKING:
    from .agent import ExperimenterAgent


async def set_experiment_resources(
    resource_ids: list[RequiredText], reason: RequiredText, *, experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Declare the full set of task resources you will use. An empty list means standby.

    Keep all units pinned by your active background experiments or unconfirmed cleanup holds (pass
    `resource_ids` to `track_experiment` when a background run uses only a subset of your units so
    unused units remain releasable). Coordinate changes with teammates by message. Only this tool's
    successful result changes your allocation: you can claim free units, never units another member
    still holds.
    """
    # Delegates atomic conflict detection, unit updates, and peer inbox notices to `ExperimentSubflow`.
    try:
        return experimenter.workflow.experiments.set_member_resources(experimenter, resource_ids, reason)
    except ValueError as error:
        raise ToolError(str(error)) from error


async def track_experiment(
    exploration_id: RequiredText,
    state: Literal["running", "waiting_for_capacity"],
    note: SingleLineText,
    pid: int | None = None,
    check_after_seconds: float = 60.0,
    resource_ids: list[RequiredText] | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for an assigned exploration item.

    Use `state="running"` after launching a non-trivial experiment in the background so your turn
    settles immediately and additional non-conflicting experiments can run concurrently. Supply
    `pid` for a local process to receive an immediate wakeup as soon as it exits, set
    `check_after_seconds` (5-1800s) for periodic status reminders (including remote, Slurm, or
    Kubernetes jobs where no local PID applies; pass `pid=0` to clear a prior local PID), and
    optionally pass `resource_ids` (a subset of your held units) to pin only the units this run uses.

    Use `state="waiting_for_capacity"` before starting commands only when your currently running
    background experiments already occupy the resources this item needs; it will automatically
    re-enter dispatch once one of your active runs finishes.

    Keep `note` a concise single-line summary of used devices/ports, log or job identifiers, and
    current progress.
    """
    experimenter.require_tool_submission(track_experiment.__name__, allow_multiple=True)
    try:
        return experimenter.workflow.experiments.track_member_experiment(
            experimenter,
            exploration_id,
            state,
            note,
            pid=pid,
            check_after_seconds=check_after_seconds,
            resource_ids=resource_ids,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def list_experiments(*, experimenter: "ExperimenterAgent") -> dict[str, object]:
    """Query your active background experiments, PID liveness, reminder timers, resources, and queue."""
    return experimenter.workflow.experiments.list_member_experiments(experimenter)


async def submit_experiment_report(
    exploration_id: RequiredText | None = None, *, experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Read, validate, and publish `<item>/experiment_report.json` for `exploration_id`.

    Pass `exploration_id` explicitly whenever multiple experiments are assigned to you; it may be
    omitted only when you hold a single unsettled experiment.
    """
    experimenter.require_tool_submission(submit_experiment_report.__name__, allow_multiple=True)
    try:
        item_id = experimenter.workflow.experiments.record_member_report(experimenter, exploration_id)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": item_id}
