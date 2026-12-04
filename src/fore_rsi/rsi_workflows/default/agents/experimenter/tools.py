# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers exposed to `ExperimenterAgent` for per-experiment leases, capacity, tracking, and reports.

Docstrings on `set_experiment_resources`, `set_experiment_capacity`, `track_experiment`,
`list_experiments`, and `submit_experiment_report` are surfaced directly to the Experimenter LLM;
shared-pool exclusivity, proactive concurrency opt-in, anti-starvation coalescing, and PID/timer
reminders live in `ExperimentSubflow`.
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
    reusable_tags: list[SingleLineText] | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Proactively advertise or pause capacity to take another concurrent experiment alongside active runs.

    By default, once you track a background experiment, the scheduler never stuffs new experiments
    onto your already-leased units. Call `set_experiment_capacity(accept_additional=True, reason=...,
    reusable_tags=[...])` when your active background work leaves sufficient headroom and/or keeps
    ephemeral warm state (such as a loaded service, dataset, or daemon) that matching queued items
    should reuse immediately while hot; the grant is consumed when the next item is dispatched so
    you can reassess load on each launch. Call `set_experiment_capacity(accept_additional=False,
    reason=...)` when your active run saturates the host or session and no new items should be
    dispatched to you until an active run finishes.
    """
    try:
        return experimenter.workflow.experiments.set_member_capacity(
            experimenter,
            accept_additional,
            reason,
            reusable_tags=reusable_tags,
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
    reusable_tags: list[SingleLineText] | None = None,
    *,
    experimenter: "ExperimenterAgent",
) -> dict[str, object]:
    """Register or refresh background execution or capacity deferral for an assigned exploration item.

    Before starting commands, estimate the run's wall-clock duration (`estimated_seconds`). For any
    run exceeding ~45s, detach a local wrapper process immediately and call `state="running"` with
    `experiment_commands`, `estimated_seconds`, and `pid` (the local wrapper PID) so the runtime
    wakes you automatically within 2 seconds as soon as that PID exits—omit `check_after_seconds`
    when `pid` is provided so mid-run polling turns never block you from dispatching other free
    units (set `check_after_seconds` in 5-1800s only when `pid=0` / no local PID applies or when
    an explicit mid-run check is needed). Optionally pass `resource_ids` to adjust leased units and
    `reusable_tags` to advertise warm state left or held by this run.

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
            reusable_tags=reusable_tags,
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
