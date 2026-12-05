# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for leases, capacity, tracking, cleanup, and reports.

Docstrings on `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`,
`list_experiments`, `confirm_experiment_cleanup`, and `submit_experiment_report` are surfaced
directly to the Experimenter LLM; shared-pool exclusivity, proactive concurrency opt-in,
anti-starvation coalescing, and PID/timer reminders live in `ExperimentSubflow`.
"""

from typing import TYPE_CHECKING, Literal

from loguru import logger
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
    be claimed until released. Pass `exploration_id` explicitly whenever multiple unsettled
    experiments are assigned to you. `resource_ids` cannot be empty—to defer an unstarted item and
    return its pre-leased units to the shared pool, call
    `track_experiment(..., state="waiting_for_capacity")`.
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
    pause_member: bool = False,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Control concurrent multiplexing on your already-leased units or pause host-saturated dispatches.

    Dedicated free units in `free_resources` dispatch to idle Experimenters automatically once your
    foreground turn settles—you do NOT need to call this tool to take queued work onto free pool
    units, and `accept_additional=False` (with `pause_member=False`) never blocks free-unit dispatch.
    By default, the scheduler never stuffs extra experiments onto units you have already leased.
    Call `set_experiment_capacity(accept_additional=True, reason=...)` when an active background run
    leaves sufficient headroom on your already-leased unit(s) to multiplex 1 concurrent 1-unit item
    (consumed on the next dispatch). Pass `pause_member=True` (`accept_additional=False`) only when
    shared host CPU, RAM, or I/O is saturated and no new items (even from `free_resources`) should
    be dispatched to you until one of your active runs finishes.
    """
    try:
        return experimenter.workflow.experiments.set_member_capacity(
            experimenter,
            accept_additional,
            reason,
            pause_member=pause_member,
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
    check_after_seconds: float | None = None,
    resource_ids: list[RequiredText] | None = None,
    required_units: int | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for an assigned exploration item.

    Before starting commands, estimate the run's wall-clock duration (`estimated_seconds`). For any
    non-trivial background run, detach a local wrapper process immediately and call `state="running"`
    with `experiment_commands`, `estimated_seconds`, and `pid` (the local wrapper PID) so the runtime
    wakes you automatically within 2 seconds as soon as that PID exits—omit `check_after_seconds`
    when `pid` is provided so mid-run polling turns never block you from dispatching other free
    units (set `check_after_seconds` in 5-1800s only when `pid=0` / no local PID applies or when
    an explicit mid-run check is needed), and optionally pass `resource_ids` to adjust leased units.

    Use `state="waiting_for_capacity"` before starting commands when active experiments across the
    team currently occupy the units or co-located host capacity this item requires; its pre-leased
    units return to the shared free pool immediately, and passing `required_units` (for example `3`
    when an experiment needs 3 GPUs simultaneously) lets the scheduler coalesce enough free units
    without starvation before re-dispatching.

    Keep `note` a concise single-line summary of host, `CUDA_VISIBLE_DEVICES`/devices, ports, and
    log identifiers so peer Experimenters see your live physical placement at a glance. May also
    be called during reactive background-task wakeups between scheduled check turns.
    """
    in_step = experimenter.active_step_calls is not None
    if in_step:
        experimenter.require_tool_submission(track_experiment.__name__, allow_multiple=True)
    try:
        result = experimenter.workflow.experiments.track_member_experiment(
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
    if not in_step:
        logger.info(
            "{} tracked experiment {} out of step (state={})",
            experimenter.get_full_name(),
            exploration_id,
            state,
        )
    return result


async def list_experiments(*, experimenter: "ExperimenterAgent") -> dict[str, object]:
    """Query your active background experiments, shared free resources, active leases, and queue."""
    return experimenter.workflow.experiments.list_member_experiments(experimenter)


async def confirm_experiment_cleanup(
    exploration_id: RequiredText,
    evidence: RequiredText,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Release a `cleanup-pending` resource hold after verifying leftover jobs/devices on the host are clean.

    Inspect live processes, GPU memory, and ports on the host first; once any orphan processes from
    `exploration_id` are terminated and the held units are confirmed clean for reuse, pass concise
    verification `evidence` to return those units to the shared free pool.
    """
    try:
        experimenter.workflow.experiments.confirm_cleanup(exploration_id, evidence)
    except ValueError as error:
        raise ToolError(str(error)) from error
    return {"exploration_id": exploration_id}


async def submit_experiment_report(
    exploration_id: RequiredText | None = None, *, experimenter: "ExperimenterAgent",
) -> dict[str, str]:
    """Read, validate, and publish `<item>/experiment_report.md` + `<item>/experiment_report.json`.

    Write the detailed Markdown narrative to `<item>/experiment_report.md` and structured fields
    (`exploration_id`, `experiment_commands`, `estimated_seconds`, `experiment_summary`,
    `resources_released`, `measurements`) to `<item>/experiment_report.json` before calling.
    When `resources_released` is `true`, the units leased for `exploration_id` return automatically
    to the shared free pool. Pass `exploration_id` explicitly whenever multiple experiments are
    assigned to you; it may be omitted only when you hold a single unsettled experiment. May also
    be called immediately on reactive background-task completion without waiting for a check poll.
    """
    in_step = experimenter.active_step_calls is not None
    if in_step:
        experimenter.require_tool_submission(submit_experiment_report.__name__, allow_multiple=True)
    try:
        item_id = experimenter.workflow.experiments.record_member_report(experimenter, exploration_id)
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    if not in_step:
        logger.info(
            "{} submitted experiment report for item {} out of step",
            experimenter.get_full_name(),
            item_id,
        )
    return {"exploration_id": item_id}
