# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Wave-0 and Wave-1 `shared/target_profile.md` coordination lifecycle."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.workflow_runtimes.base_agent import (
    AgentTransientTurnError,
    extract_quota_errors,
)

from .explorer_pool import explorer_sort_key

if TYPE_CHECKING:
    from .explorer_pool import ExplorerPoolBase, ExplorerSlot

__all__ = [
    "prepare_target_profile_before_step",
    "start_cold_start_target_profile",
]


# ------------------------------------------------------------------
# Primary entry points: cold-start Wave-0 peer launch & Wave-1 barrier
# ------------------------------------------------------------------


def start_cold_start_target_profile(
    subflow: ExplorerPoolBase,
    *,
    exclude_slot: ExplorerSlot,
    tasks: asyncio.TaskGroup,
) -> ExplorerSlot | None:
    """Schedule a peer Explorer slot under `tasks` to write `target_profile.md` alongside `#0`.

    Runs synchronously inside `explorer-1`'s `llm_step_gate` so `#0` never blocks on peer
    runtime startup or aborts if a second model fails transiently:

        `start_cold_start_target_profile(subflow, exclude_slot=explorer-1, tasks=tasks)`
            +-- quota < 2 / already attempted --> return None (`explorer-1` writes after `#0` queues)
            +-- quota >= 2                    --> reserve `explorer-2`, claim barrier,
                                                  launch `run_cold_start_target_profile` in `tasks`
                +-- quota shrinks < 2 / overlay cap 1 --> abort startup, park dormant, release barrier
                +-- transient error                   --> discard failed member, release barrier for healthy peers
                +-- completes before `#0` ready       --> `park_slot_waiting` (frees scheduler slot, keeps warm session)
                +-- completes after `#0` ready        --> hand warm `explorer-2` directly into Wave 1 `run_slot`
    """
    quota = subflow.explorer_pool_quota()
    if (
        subflow.is_stopping()
        or not subflow.workflow.needs_target_profile_study()
        or subflow.target_profile.attempted
        or (quota != "unlimited" and quota < 2)
    ):
        return None
    profile_slot = next(
        (
            slot
            for slot in sorted(
                subflow.slots.values(),
                key=lambda s: explorer_sort_key(s.explorer_name),
            )
            if slot is not exclude_slot and (slot.driver_task is None or slot.driver_task.done())
        ),
        None,
    )
    if profile_slot is None:
        profile_slot = subflow.reserve_new_slot()
    profile_slot.dormant = False
    profile_slot.idle_search_state = None
    profile_slot.waiting_on_backpressure = False
    profile_slot.studying_target_profile = True
    # Leave `round_started_at = None` during session-level `study_framework` so Wave-1
    # `select_direction` records the candidate's real start timestamp instead of `t = 0`.
    profile_slot.round_started_at = None
    profile_slot.begin_round()
    subflow.target_profile.claim(has_profile=subflow.workflow.has_target_profile())
    profile_slot.driver_task = tasks.create_task(
        run_cold_start_target_profile(subflow, profile_slot)
    )
    profile_slot.driver_task.add_done_callback(lambda done_task: subflow.wake_dispatcher())
    subflow.publish_explorer_slots()
    subflow.workflow.save_checkpoint()
    return profile_slot


async def prepare_target_profile_before_step(
    subflow: ExplorerPoolBase,
    slot: ExplorerSlot,
    *,
    allow_over_quota: bool = False,
) -> Literal["ready", "yielded", "stopped"]:
    """Ensure `target_profile.md` is ready before a candidate step without holding `llm_step_gate` while waiting.

    Single-owner barrier flow:
        `prepare_target_profile_before_step(subflow, slot)`
            +-- `target_profile.done` unset   --> wait outside `llm_step_gate`, yielding immediately
            |                                     on Priority-1 conclusions, fast-fixes, surplus, or backpressure
            +-- study unneeded / refresh live --> return `"ready"` (or `"yielded"` if waited)
            +-- surplus slot (`not allow_over_quota`) --> return `"yielded"` so caller parks dormant
            +-- study needed & unclaimed      --> claim barrier --> `run_target_profile_study_once`
                                                  --> release barrier --> `"yielded"` (or retry on `quota==0`)
    """
    yield_on_surplus_or_abort = not allow_over_quota
    barrier = subflow.target_profile
    did_yield = False
    while not subflow.is_stopping():
        if not barrier.done.is_set():
            if not allow_over_quota:
                if should_yield_target_profile_wait(subflow, slot):
                    return "yielded"
                if (
                    subflow.explorer_pool_quota() != 0
                    and slot.explorer is not None
                    and not subflow.can_reuse_slot(slot)
                ):
                    await subflow.replace_reconfigured_slot_member(slot)
            did_yield = True
            state_changed = subflow.state_changed
            quota_changed = subflow.workflow.agent_scheduler.quota_changed
            if not barrier.done.is_set() and not subflow.is_stopping():
                if not allow_over_quota:
                    if should_yield_target_profile_wait(subflow, slot):
                        return "yielded"
                    await subflow.wait_for_signal(
                        barrier.done,
                        state_changed,
                        quota_changed,
                        subflow.workflow.stop_requested,
                    )
                else:
                    await subflow.wait_for_signal(
                        barrier.done,
                        subflow.workflow.stop_requested,
                    )
            continue
        if not subflow.baseline_initialized or not subflow.workflow.needs_target_profile_study():
            return "yielded" if did_yield else "ready"
        if barrier.attempted:
            # Either study already ran once or an in-flight `--reference` refresh owns the file.
            return "yielded" if did_yield else "ready"
        if yield_on_surplus_or_abort and subflow.should_park_surplus(slot):
            return "yielded"
        if subflow.explorer_pool_quota() == 0:
            state_changed = subflow.state_changed
            quota_changed = subflow.workflow.agent_scheduler.quota_changed
            if subflow.explorer_pool_quota() == 0 and not subflow.is_stopping():
                await subflow.wait_for_signal(
                    state_changed, quota_changed, subflow.workflow.stop_requested
                )
            continue
        did_yield = True
        study_completed = False
        claimed_mode = subflow.workflow.target_profile_study_mode() or "cold_start"
        barrier.claim(has_profile=subflow.workflow.has_target_profile())
        try:
            outcome = await run_target_profile_study_once(
                subflow,
                slot,
                allow_over_quota=allow_over_quota,
                min_quota=1,
                abort_if_surplus=yield_on_surplus_or_abort,
            )
            study_completed = outcome == "completed"
        finally:
            next_mode = subflow.workflow.target_profile_study_mode()
            barrier.release(
                study_completed=study_completed,
                needs_study=next_mode is not None,
                next_mode_ready=(next_mode is not None and next_mode != claimed_mode),
            )
            subflow.wake_dispatcher()
        if outcome == "stopped" or subflow.is_stopping():
            return "stopped"
        if outcome == "aborted":
            if yield_on_surplus_or_abort:
                return "yielded"
            continue
        return "yielded"
    return "stopped"


# ------------------------------------------------------------------
# Study execution and waiting-slot yield helpers
# ------------------------------------------------------------------


async def run_cold_start_target_profile(
    subflow: ExplorerPoolBase,
    slot: ExplorerSlot,
) -> None:
    """Drive parallel cold-start `study_framework` on `slot`, freeing quota if `#0` is still running."""
    study_completed = False
    slot.studying_target_profile = True
    try:
        while not subflow.is_stopping() and subflow.workflow.needs_target_profile_study():
            quota = subflow.explorer_pool_quota()
            if quota != "unlimited" and quota < 2:
                await subflow.park_slot_dormant(slot)
                return
            try:
                outcome = await run_target_profile_study_once(
                    subflow,
                    slot,
                    allow_over_quota=False,
                    min_quota=2,
                )
                if outcome != "completed":
                    return
                study_completed = True
                slot.clear_pause()
                slot.transient_recoveries = 0
                await release_cold_start_profile_slot(subflow, slot)
                return
            except AgentTransientTurnError as error:
                # Release the cold-start barrier and active scheduler slot immediately instead
                # of cooling down or holding quota while `#0` runs; a healthy Explorer takes over next.
                await subflow.discard_failed_slot_member(slot)
                await release_cold_start_profile_slot(subflow, slot)
                subflow.workflow.save_checkpoint()
                logger.warning(
                    "Cold-start {} hit transient error during target_profile study; releasing barrier for healthy peers: {}",
                    slot.explorer_name,
                    error,
                )
                return
            except BaseException as error:
                if (
                    not isinstance(error, asyncio.CancelledError)
                    and (quota_err := await subflow.try_recover_quota_fault(error)) is not None
                ):
                    await subflow.replace_reconfigured_slot_member(slot)
                    subflow.workflow.save_checkpoint()
                    current_quota = subflow.explorer_pool_quota()
                    if current_quota != "unlimited" and current_quota < 2:
                        await subflow.park_slot_dormant(slot)
                        logger.warning(
                            "Model quota exhausted on {} during target_profile study (remaining Explorer quota={}); yielding to healthy lead Explorer: {}",
                            slot.explorer_name,
                            current_quota,
                            quota_err,
                        )
                        return
                    logger.warning(
                        "Model quota exhausted on {} during target_profile study; failing over to remaining healthy model slots: {}",
                        slot.explorer_name,
                        quota_err,
                    )
                    subflow.wake_dispatcher()
                    continue
                if not isinstance(error, asyncio.CancelledError) and extract_quota_errors(error):
                    await subflow.discard_slot_member(slot)
                    subflow.workflow.save_checkpoint()
                raise
    finally:
        slot.studying_target_profile = False
        if slot.driver_task is asyncio.current_task():
            slot.driver_task = None
        next_mode = subflow.workflow.target_profile_study_mode()
        subflow.target_profile.release(
            study_completed=study_completed,
            needs_study=next_mode is not None,
            next_mode_ready=(next_mode is not None and next_mode != "cold_start"),
        )
        subflow.wake_dispatcher()


async def run_target_profile_study_once(
    subflow: ExplorerPoolBase,
    slot: ExplorerSlot,
    *,
    allow_over_quota: bool,
    min_quota: int,
    abort_if_surplus: bool = False,
) -> Literal["completed", "aborted", "stopped"]:
    """Execute one `llm_step_gate`-bounded `study_framework` pass on `slot`."""

    def should_abort_before_gate() -> bool:
        quota = subflow.explorer_pool_quota()
        return (
            quota == 0
            or (min_quota >= 2 and quota != "unlimited" and quota < min_quota)
            or (abort_if_surplus and subflow.should_park_surplus(slot))
        )

    was_studying = slot.studying_target_profile
    slot.studying_target_profile = True
    try:
        async with subflow.llm_step_gate(slot, abort_if=should_abort_before_gate):
            abort_status = await subflow.abort_slot_explorer_start_if_needed(
                slot,
                min_quota=min_quota,
                abort_if_surplus=abort_if_surplus,
            )
            if abort_status is not None:
                return abort_status
            await subflow.replace_reconfigured_slot_member(slot, allow_over_quota=allow_over_quota)
            explorer = await subflow.await_slot_explorer_start(
                slot,
                allow_over_quota=allow_over_quota,
                min_quota=min_quota,
                abort_if_surplus=abort_if_surplus,
            )
            if explorer is None or subflow.is_stopping():
                return "stopped" if subflow.is_stopping() else "aborted"
            study_mode = subflow.workflow.target_profile_study_mode() or "cold_start"
            had_measured_baseline = subflow.workflow.has_measured_baseline()
            explorer.active_study_mode = study_mode
            try:
                await explorer.study_framework(subflow.workflow.task.current_revision_file)
            finally:
                explorer.active_study_mode = None
            if subflow.is_stopping():
                return "stopped"
            subflow.workflow.complete_target_profile_study(
                study_mode,
                had_measured_baseline=had_measured_baseline,
                exclude_explorer=explorer,
            )
            subflow.workflow.save_checkpoint()
            subflow.workflow.maybe_request_foundation_watchdog_review()
        return "completed"
    finally:
        slot.studying_target_profile = was_studying


def should_yield_target_profile_wait(
    subflow: ExplorerPoolBase,
    slot: ExplorerSlot,
) -> bool:
    """Return True when a candidate slot waiting on `target_profile.md` has higher-priority work or must park."""
    if subflow.should_park_surplus(slot) or not subflow.can_start_new_direction():
        return True
    if slot.direction_feedback is not None:
        return False
    return (
        subflow.next_claimable_baseline_publication_id(slot.explorer_name, excluded_ids=set())
        is not None
        or subflow.next_claimable_conclusion_id(slot.explorer_name, excluded_ids=set()) is not None
        or subflow.next_claimable_implementation_id(
            slot.explorer_name, excluded_ids=set(), fast_fix_only=True
        )
        is not None
    )


async def release_cold_start_profile_slot(
    subflow: ExplorerPoolBase,
    slot: ExplorerSlot,
) -> None:
    """Park `slot` dormant if surplus before `#0` init or non-reusable, else free active quota while `#0` runs."""
    current_quota = subflow.explorer_pool_quota()
    if not subflow.can_reuse_slot(slot) or (
        not subflow.baseline_initialized and current_quota != "unlimited" and current_quota < 2
    ):
        await subflow.park_slot_dormant(slot)
    elif not subflow.baseline_initialized:
        await subflow.park_slot_waiting(slot)
