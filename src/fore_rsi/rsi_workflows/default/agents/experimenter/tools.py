# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for per-experiment leases, capacity, tracking, and reports.

Docstrings on `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`,
`list_experiments`, and `submit_experiment_report` are surfaced directly to the Experimenter LLM;
shared-pool exclusivity, proactive concurrency opt-in, anti-starvation coalescing, and PID/timer
reminders live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import PositiveInt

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


async def set_experiment_capacity(
    accept_additional: bool,
    reason: RequiredText,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Proactively advertise or pause capacity to take another concurrent experiment alongside active runs.

    By default, once you track a background experiment, the scheduler never stuffs new experiments
    onto your already-leased units. Call `set_experiment_capacity(accept_additional=True, reason=...)`
    when your active background work leaves sufficient headroom (for example a CPU-only build phase,
    a lightweight exploratory check, or spare cores/devices/memory within your leased share) and you
    can safely accept another queued item concurrently; the grant is consumed when the next item is
    dispatched so you can reassess load on each launch. Call `set_experiment_capacity(accept_additional=False,
    reason=...)` when your active run saturates the host or session and no new items should be
    dispatched to you until an active run finishes.
    """
    try:
        return experimenter.workflow.experiments.set_member_capacity(
            experimenter, accept_additional, reason
        )
    except ValueError as error:
        raise ToolError(str(error)) from error


async def track_experiment(
    exploration_id: RequiredText,
    state: Literal["running", "waiting_for_capacity"],
    note: SingleLineText,
    experiment_commands: list[RequiredText] | None = None,
    estimated_seconds: PositiveInt | None = None,
    pid: int | None = None,
    check_after_seconds: float = 60.0,
    resource_ids: list[RequiredText] | None = None,
    required_units: int | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for an assigned exploration item.

    Before starting commands, estimate the run's wall-clock duration (`estimated_seconds`). Use
    `state="running"` after launching a non-trivial experiment in the background, passing the
    concrete `experiment_commands` launched and your `estimated_seconds` on initial launch (optional
    on later status refreshes unless adding commands). Supply `pid` for a local wrapper process to
    receive an immediate wakeup when it exits, set `check_after_seconds` (5-1800s) for periodic
    status reminders (pass `pid=0` when no local PID applies), and optionally pass `resource_ids`
    to adjust the exact units leased by this run.

    Use `state="waiting_for_capacity"` before starting commands when active experiments across the
    team currently occupy the units or capacity this item requires; its pre-leased units return to
    the shared free pool immediately, and passing `required_units` (for example `2` or `4` for a
    multi-unit run) lets the scheduler coalesce enough free units without starvation before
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
            experiment_commands=experiment_commands,
            estimated_seconds=estimated_seconds,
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
