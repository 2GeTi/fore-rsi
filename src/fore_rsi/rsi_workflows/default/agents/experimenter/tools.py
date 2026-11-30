# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for per-experiment leases, tracking, and reports.

Docstrings on `set_experiment_resources`, `track_experiment`, `list_experiments`, and
`submit_experiment_report` are surfaced directly to the Experimenter LLM; shared-pool
exclusivity, anti-starvation coalescing, and PID/timer reminders live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

if TYPE_CHECKING:
    from .agent import ExperimenterAgent


async def set_experiment_resources(
    resource_ids: list[RequiredText],
    reason: RequiredText,
    exploration_id: RequiredText | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Expand, shrink, or swap the resource units leased for an assigned experiment.

    Units in the shared free pool (`free_resources`) can be claimed directly in a single call
    without messaging teammates; units leased by another Experimenter or awaiting cleanup cannot
    be claimed. Pass `exploration_id` explicitly whenever multiple unsettled experiments are
    assigned to you. `resource_ids` cannot be empty—to defer an unstarted item and return its
    pre-leased units to the shared pool, call `track_experiment(..., state="waiting_for_capacity")`.
    """
    try:
        return experimenter.workflow.experiments.set_member_resources(
            experimenter, resource_ids, reason, exploration_id=exploration_id
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def track_experiment(
    exploration_id: RequiredText,
    state: Literal["running", "waiting_for_capacity"],
    note: SingleLineText,
    pid: int | None = None,
    check_after_seconds: float = 60.0,
    resource_ids: list[RequiredText] | None = None,
    required_units: int | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for an assigned exploration item.

    Use `state="running"` after launching a non-trivial experiment in the background so your turn
    settles immediately and additional non-conflicting experiments can run concurrently. Supply
    `pid` for a local process to receive an immediate wakeup when it exits, set
    `check_after_seconds` (5-1800s) for periodic status reminders (pass `pid=0` when no local PID
    applies), and optionally pass `resource_ids` to adjust the exact units leased by this run.

    Use `state="waiting_for_capacity"` before starting commands when active experiments across the
    team currently occupy the units or capacity this item requires; its pre-leased units return to
    the shared free pool immediately, and passing `required_units` (for example `2` or `4` for a
    multi-GPU run) lets the scheduler coalesce enough free units without starvation before
    re-dispatching.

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
            required_units=required_units,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def list_experiments(*, experimenter: "ExperimenterAgent") -> dict[str, object]:
    """Query your active background experiments, shared free resources, active leases, and queue."""
    return experimenter.workflow.experiments.list_member_experiments(experimenter)


async def submit_experiment_report(
    exploration_id: RequiredText | None = None, *, experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Read, validate, and publish `<item>/experiment_report.json` for `exploration_id`.

    When `resources_released` is `true`, the units leased for `exploration_id` return automatically
    to the shared free pool. Pass `exploration_id` explicitly whenever multiple experiments are
    assigned to you; it may be omitted only when you hold a single unsettled experiment.
    """
    experimenter.require_tool_submission(submit_experiment_report.__name__, allow_multiple=True)
    try:
        item_id = experimenter.workflow.experiments.record_member_report(experimenter, exploration_id)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": item_id}
