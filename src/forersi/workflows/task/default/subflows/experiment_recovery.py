# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session resume, interrupted-run PID re-attachment, and Experimenter fault recovery."""

from __future__ import annotations

import asyncio
from collections import deque
from time import monotonic, time
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
)

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    TaskDefaultWorkflowCheckpoint,
)
from .experiment_leases import (
    cleanup_blocked_units,
    clear_member_deferrals,
    detach_member_warm_ownership,
    free_units_excluding,
    record_unit_warm_state,
    reusable_member_units,
)
from .experiment_tracking import (
    EXTERNAL_CAPACITY_BACKOFF_SECONDS,
    MIN_CHECK_INTERVAL_SECONDS,
    ExperimentEntry,
    RunningExperiment,
    derive_resource_units,
    is_tracked_pid_running,
)

if TYPE_CHECKING:
    from .experiment_subflow import ExperimentSubflow

__all__ = [
    "adopt_interrupted_runs",
    "discard_experimenter_member",
    "failover_exhausted_experimenter",
    "record_fast_shutdown_interruption",
    "recover_transient_experimenter",
    "requeue_saved_experiment",
    "restore_from_checkpoint",
    "settle_abandoned_member_affinities",
    "settle_failed_member_runs",
    "snapshot_interrupted_runs",
]


def restore_from_checkpoint(
    subflow: ExperimentSubflow,
    checkpoint: TaskDefaultWorkflowCheckpoint,
) -> None:
    """Stage saved queue hints, interrupted-run pins, and prioritized Experimenter group names."""
    if subflow.workflow.task.current_task is not None:
        subflow.resource_units = derive_resource_units(
            subflow.workflow.task.current_task.task_submission
        )
    subflow.restored_pins = {
        item_id: entry.model_copy(deep=True)
        for item_id, entry in checkpoint.interrupted_runs.items()
    }
    subflow.restored_hints = {
        item_id: hint.model_copy(deep=True)
        for item_id, hint in checkpoint.experiment_queue_hints.items()
    }
    priority_owners = {
        entry.owner for entry in checkpoint.interrupted_runs.values() if entry.owner is not None
    }
    ordered_names = sorted(
        dict.fromkeys(checkpoint.experimenter_pool_agents),
        key=lambda name: (
            0
            if (
                name in priority_owners
                or f"{EXPERIMENTERS_WORKGROUP_NAME}/{name}" in priority_owners
            )
            else 1
        ),
    )
    subflow.saved_experimenter_names = deque(ordered_names)


def requeue_saved_experiment(
    subflow: ExperimentSubflow,
    exploration_item_id: str,
) -> asyncio.Future[str]:
    """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume.

    Resume routing for `experimenting` items (never deleting `experiment_report.json`):
        +-- valid `experiment_report.json` & tracked PID not running --> `finish_measurement`
        +-- tracked PID still alive                                  --> keep `experimenting`; re-attach in `adopt_interrupted_runs`
        +-- dead or absent PID                                       --> head-queue with owner affinity & saved units
    """
    item = subflow.exploration_pool.get(exploration_item_id)
    revision = subflow.workflow.task.current_task
    assert revision is not None
    if not subflow.resource_units:
        subflow.resource_units = derive_resource_units(revision.task_submission)
    team_measures = bool(
        subflow.workflow.effective_team_roles(revision.task_submission.agent_team.roles).get(
            ExperimenterAgent.role_name
        )
    )
    completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    saved_pin = subflow.restored_pins.pop(exploration_item_id, None)
    saved_hint = subflow.restored_hints.pop(exploration_item_id, None) or ExperimentQueueHint()
    entry = ExperimentEntry(
        exploration_id=exploration_item_id,
        completion=completion,
        mode="team" if team_measures else "external",
        resume_pin=saved_pin,
        hint=saved_hint,
    )

    if item.cleanup_pending and item.experiment_result is not None:
        if item.branch_stop_reason is not None:
            subflow.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
        if team_measures:
            if saved_pin is None:
                locked = free_units_excluding(subflow, exploration_item_id)
            else:
                locked = tuple(
                    unit
                    for unit in dict.fromkeys(saved_pin.units)
                    if unit in subflow.resource_units
                )
            entry.hold_for_cleanup(locked)
        subflow.entries[exploration_item_id] = entry
        subflow.dispatch_requested.set()
        return completion

    was_running = item.status == "experimenting"
    if was_running:
        pid_alive = (
            saved_pin is not None
            and saved_pin.pid is not None
            and is_tracked_pid_running(saved_pin.pid, saved_pin.pid_created_at)
        )
        report_path = subflow.exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
        )
        if report_path.is_file():
            try:
                report = subflow.read_experiment_report(
                    exploration_item_id, external=not team_measures
                )
            except (OSError, ValueError) as error:
                if saved_pin is None:
                    saved_pin = InterruptedRunCheckpoint()
                    entry.resume_pin = saved_pin
                validation_note = (
                    f"existing {EXPERIMENT_REPORT_FILENAME} failed validation ({error})"
                )
                saved_pin.note = (
                    f"{saved_pin.note}; {validation_note}" if saved_pin.note else validation_note
                )
            else:
                if not pid_alive:
                    subflow.entries[exploration_item_id] = entry
                    subflow.finish_measurement(exploration_item_id, report)
                    return completion
                assert saved_pin is not None and saved_pin.pid is not None
                live_note = (
                    f"{EXPERIMENT_REPORT_FILENAME} is present on disk while PID {saved_pin.pid} "
                    "is still running; verify cleanup before submitting"
                )
                saved_pin.note = f"{saved_pin.note}; {live_note}" if saved_pin.note else live_note

        if team_measures:
            if entry.resume_pin is None:
                entry.resume_pin = InterruptedRunCheckpoint()
            if pid_alive:
                if item.branch_stop_reason is not None:
                    subflow.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
            else:
                subflow.exploration_pool.update(
                    exploration_item_id,
                    status="queued_for_experiment",
                    cleanup_pending=False,
                    experiment_result=None,
                    experiment_summary=None,
                    measurements=[],
                    branch_stop_reason=None,
                )
        elif item.branch_stop_reason is not None:
            subflow.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
    else:
        entry.resume_pin = None
        if item.branch_stop_reason is not None or (
            item.experiment_result is None and item.experiment_summary is not None
        ):
            subflow.exploration_pool.update(
                exploration_item_id,
                branch_stop_reason=None,
                experiment_summary=(
                    None if item.experiment_result is None else item.experiment_summary
                ),
            )

    if team_measures and exploration_item_id == BASELINE_ID:
        subflow.entries = {exploration_item_id: entry, **subflow.entries}
    elif team_measures and was_running:
        head = {
            item_id: cur
            for item_id, cur in subflow.entries.items()
            if cur.mode == "team" and (item_id == BASELINE_ID or cur.resume_pin is not None)
        }
        tail = {item_id: cur for item_id, cur in subflow.entries.items() if item_id not in head}
        subflow.entries = {**head, exploration_item_id: entry, **tail}
    else:
        subflow.entries[exploration_item_id] = entry
    subflow.dispatch_requested.set()
    return completion


def adopt_interrupted_runs(subflow: ExperimentSubflow) -> None:
    """Bind resume-pinned entries to live Experimenters, re-attach live PIDs, and pin leases.

    Called by `prepare_experiment_team` after `resize_team` so active processes and cleanup
    holds preserve their hardware units exclusively:
        +-- unstarted owner / unreachable PID  --> settle into `cleanup_pending`
        +-- owner restarted & PID alive        --> `entry.start_running(...)`
        +-- owner restarted & PID dead/none    --> keep head-queued with `resume_pin`
    """
    pinned_entries = [
        entry
        for entry in subflow.entries.values()
        if entry.mode == "team" and entry.resume_pin is not None
    ]
    if not pinned_entries:
        return
    members_by_id: dict[str, ExperimenterAgent] = {}
    for member in subflow.members:
        if member.state not in (AgentState.RETIRED, AgentState.FAILED):
            members_by_id[member.get_full_name()] = member
            members_by_id[member.agent_name] = member

    claimed_units: set[str] = cleanup_blocked_units(subflow) | {
        unit
        for entry in subflow.entries.values()
        if entry.mode == "team" and entry.resume_pin is None
        for unit in entry.leased_units
        if unit in subflow.resource_units
    }

    # Order (0) missing-owner entries first, (1) explicit saved-unit runs second, and
    # (2) unit-less fallback runs last so fallbacks never steal saved or cleanup units.
    ordered_entries = sorted(
        pinned_entries,
        key=lambda entry: (
            0
            if (
                entry.resume_pin is not None
                and entry.resume_pin.owner is not None
                and entry.resume_pin.owner not in members_by_id
            )
            else (1 if (entry.resume_pin and entry.resume_pin.units) else 2)
        ),
    )
    for entry in ordered_entries:
        item_id = entry.exploration_id
        saved = entry.resume_pin
        if saved is None:
            continue
        pid_alive = saved.pid is not None and is_tracked_pid_running(
            saved.pid, saved.pid_created_at
        )
        owner = members_by_id.get(saved.owner) if saved.owner is not None else None
        if saved.owner is None and members_by_id:
            owner = next(iter(members_by_id.values()))

        owner_leased = set(reusable_member_units(subflow, owner)) if owner is not None else set()
        blocked_cleanup = cleanup_blocked_units(subflow)
        valid_units = tuple(
            unit
            for unit in dict.fromkeys(saved.units)
            if unit in subflow.resource_units
            and (
                unit not in claimed_units or (unit in owner_leased and unit not in blocked_cleanup)
            )
        )

        if owner is None and (saved.owner is not None or pid_alive):
            if valid_units:
                entry.leased_units = valid_units
                claimed_units.update(valid_units)
            pid_info = f" (PID {saved.pid})" if saved.pid is not None else ""
            note_info = f": {saved.note}" if saved.note else ""
            owner_label = saved.owner or "Prior Experimenter"
            subflow.finish_measurement(
                item_id,
                ExperimentReport(
                    f"No experiment report was received.\n\n"
                    f"{owner_label}{pid_info} could not be resumed{note_info}.\n"
                    "Resource cleanup is unconfirmed.",
                    "Interrupted (cleanup unconfirmed)",
                    resources_released=False,
                ),
            )
            continue

        if owner is None:
            entry.resume_pin = None
            continue

        if pid_alive:
            assert saved.pid is not None
            leased_now = valid_units
            if not leased_now:
                fallback = next(
                    (unit for unit in subflow.resource_units if unit not in claimed_units),
                    None,
                )
                if fallback is not None:
                    leased_now = (fallback,)
                elif owner_leased:
                    leased_now = (next(iter(owner_leased)),)
            if not leased_now:
                note_info = f": {saved.note}" if saved.note else ""
                subflow.finish_measurement(
                    item_id,
                    ExperimentReport(
                        f"No experiment report was received.\n\n"
                        f"Running PID {saved.pid} has no available resource unit after pool update{note_info}.\n"
                        "Resource cleanup is unconfirmed.",
                        "Interrupted (cleanup unconfirmed)",
                        resources_released=False,
                    ),
                )
                continue
            now = monotonic()
            prior_elapsed = (
                max(0.0, time() - saved.pid_created_at) if saved.pid_created_at is not None else 0.0
            )
            adopted_item = subflow.exploration_pool.get(item_id)
            adopted_note = saved.note or "Re-attached running process on session resume"
            claimed_units.update(leased_now)
            entry.start_running(
                owner,
                leased_now,
                RunningExperiment(
                    started_at=now - prior_elapsed,
                    next_check_at=now + MIN_CHECK_INTERVAL_SECONDS,
                    note=adopted_note,
                    pid=saved.pid,
                    pid_created_at=saved.pid_created_at,
                    pid_exited=False,
                ),
            )
            record_unit_warm_state(
                subflow,
                leased_now,
                owner=owner,
                item_id=item_id,
                parent_ids=adopted_item.parent_exploration_ids,
                note=adopted_note,
                now=now,
            )
            subflow.exploration_pool.update(
                item_id,
                status="experimenting",
                experiment_summary=None,
                branch_stop_reason=None,
            )
            subflow.tracking_changed.set()
            continue

        item = subflow.exploration_pool.get(item_id)
        report_file = subflow.exploration_pool.item_file(
            item_id,
            EXPERIMENT_REPORT_FILENAME,
            name=item.name,
        )
        if report_file.is_file():
            try:
                disk_report = subflow.read_experiment_report(item_id)
            except (OSError, ValueError) as error:
                logger.warning(
                    "Skipping invalid on-disk experiment_report.json for interrupted item #{}: {}",
                    item_id,
                    error,
                )
            else:
                if valid_units:
                    entry.leased_units = valid_units
                    if not disk_report.resources_released:
                        claimed_units.update(valid_units)
                entry.owner = owner
                entry.resume_pin = None
                subflow.finish_measurement(item_id, disk_report)
                continue

        saved.owner = owner.get_full_name()
        saved.units = list(valid_units)
        claimed_units.update(valid_units)
        if item.status == "experimenting":
            subflow.exploration_pool.update(
                item_id,
                status="queued_for_experiment",
                experiment_summary=(
                    None if item.experiment_result is None else item.experiment_summary
                ),
                branch_stop_reason=None,
            )


def record_fast_shutdown_interruption(
    subflow: ExperimentSubflow,
    exploration_item_id: str,
    *,
    fallback_owner: ExperimenterAgent | None = None,
    clear_owner: bool = False,
) -> None:
    """Suspend an in-flight `ExperimentEntry` into a `resume_pin` when a session pauses or fails over."""
    entry = subflow.entries.get(exploration_item_id)
    if entry is None or entry.mode != "team" or entry.phase == "cleanup_pending":
        return
    pin = entry.suspend_for_resume(fallback_owner=fallback_owner, clear_owner=clear_owner)
    pid_part = f"PID {pin.pid}, " if pin.pid is not None else ""
    summary_text = f"{pid_part}{pin.note}".strip(", ")
    detail = f" ({summary_text})" if summary_text else ""
    record_note = (
        f"\nSession stopped while measurement was in progress{detail}; "
        "Experimenter will inspect and resume on restart.\n"
    )
    item = subflow.exploration_pool.get(exploration_item_id)
    if item.experiment_result is None:
        subflow.exploration_pool.update(
            exploration_item_id,
            experiment_summary=None,
            record_entry=record_note,
        )
    else:
        subflow.exploration_pool.append_record(exploration_item_id, record_note)


def snapshot_interrupted_runs(
    subflow: ExperimentSubflow,
) -> dict[str, InterruptedRunCheckpoint]:
    """Serialize resumable interrupted, live, and cleanup-pending leases for `checkpoint.json`."""
    snapshots = {
        item_id: pin.model_copy(deep=True) for item_id, pin in subflow.restored_pins.items()
    }
    for item_id, entry in subflow.entries.items():
        if (checkpoint_entry := entry.to_interrupted_checkpoint()) is not None:
            snapshots[item_id] = checkpoint_entry
    return dict(sorted(snapshots.items()))


async def discard_experimenter_member(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    *,
    clear_saved_name: bool = False,
) -> None:
    """Detach `member` from `ExperimentSubflow` state and close its workgroup pane cleanly."""
    subflow.busy_members.discard(member)
    subflow.member_capacity.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    clear_member_deferrals(subflow, member)
    if member in subflow.members:
        subflow.members.remove(member)
    group = member.workgroup
    if (
        clear_saved_name
        and group.saved_agent_names.get(ExperimenterAgent.role_name) == member.agent_name
    ):
        group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
    await group.discard_member(member)
    if not group.agents and group.workgroup_name != subflow.workflow.config.GLOBAL_WORKGROUP_NAME:
        subflow.retain_retired_group_records(group)
        subflow.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)


async def failover_exhausted_experimenter(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    error: AgentQuotaExhaustedError,
) -> None:
    """Fail over an exhausted Experimenter to remaining healthy model slots while preserving active runs."""
    if not await subflow.workflow.agent_scheduler.report_quota_exhausted(member, reason=str(error)):
        subflow.workflow.shutting_down = True
        raise error

    identities = {member.get_full_name(), member.agent_name}
    for item_id, entry in tuple(subflow.entries.items()):
        if entry.is_active_assignment and entry.owner is member:
            record_fast_shutdown_interruption(
                subflow, item_id, fallback_owner=member, clear_owner=True
            )
        elif entry.resume_pin is not None and entry.resume_pin.owner in identities:
            entry.resume_pin.owner = None

    await discard_experimenter_member(subflow, member, clear_saved_name=True)
    subflow.schedule_team_recovery()
    subflow.workflow.save_checkpoint()
    subflow.dispatch_requested.set()
    logger.warning(
        "Model quota exhausted on {}; failing over to remaining healthy Experimenter slots: {}",
        member.get_full_name(),
        error,
    )


async def recover_transient_experimenter(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    error: AgentTransientTurnError,
) -> None:
    """Keep a healthy Experimenter and its active PIDs in place across transient turn errors."""
    if subflow.consecutive_team_failures >= subflow.workflow.config.max_attempts:
        subflow.workflow.shutting_down = True
        raise error
    subflow.consecutive_team_failures += 1
    backoff_until = monotonic() + EXTERNAL_CAPACITY_BACKOFF_SECONDS

    if member.state != AgentState.FAILED:
        for item_id, entry in tuple(subflow.entries.items()):
            if not entry.is_active_assignment or entry.owner is not member:
                continue
            if entry.phase == "running" and entry.running is not None:
                entry.running.next_check_at = max(entry.running.next_check_at, backoff_until)
            else:
                record_fast_shutdown_interruption(subflow, item_id, fallback_owner=member)
                entry.retry_not_before = max(entry.retry_not_before, backoff_until)
        subflow.tracking_changed.set()
        subflow.workflow.save_checkpoint()
        subflow.dispatch_requested.set()
        logger.warning(
            "Transient runtime failure on {} (recovery {}/{}); keeping warm session and active runs in place: {}",
            member.get_full_name(),
            subflow.consecutive_team_failures,
            subflow.workflow.config.max_attempts,
            error,
        )
        return

    for item_id, entry in tuple(subflow.entries.items()):
        if entry.is_active_assignment and entry.owner is member:
            record_fast_shutdown_interruption(subflow, item_id, fallback_owner=member)

    saved_name = member.agent_name
    await discard_experimenter_member(subflow, member)
    if saved_name not in subflow.saved_experimenter_names:
        subflow.saved_experimenter_names.appendleft(saved_name)
    subflow.schedule_team_recovery()
    subflow.workflow.save_checkpoint()
    subflow.dispatch_requested.set()
    logger.warning(
        "Transient runtime failure on {} (recovery {}/{}); preserving active runs and reopening saved session: {}",
        member.get_full_name(),
        subflow.consecutive_team_failures,
        subflow.workflow.config.max_attempts,
        error,
    )


def settle_failed_member_runs(subflow: ExperimentSubflow, member: ExperimenterAgent) -> None:
    """Convert any remaining background or affine resumed runs on a `FAILED` Experimenter into cleanup holds."""
    if member.state != AgentState.FAILED or subflow.workflow.shutting_down:
        return
    subflow.member_capacity.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    for item_id, entry in tuple(subflow.entries.items()):
        if entry.phase == "running" and entry.owner is member:
            note = entry.running.note if entry.running is not None else ""
            subflow.finish_measurement(
                item_id,
                member.unsettled_report(
                    f"Experimenter failed while background experiment was active ({note})."
                ),
            )
    settle_abandoned_member_affinities(
        subflow, member, "Experimenter failed before resuming interrupted measurement."
    )
    subflow.schedule_team_recovery()


def settle_abandoned_member_affinities(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    reason: str,
) -> None:
    """Convert queued `resume_pin` entries pinned to `member` into `cleanup_pending` holds."""
    identities = {member.get_full_name(), member.agent_name}
    for item_id, entry in tuple(subflow.entries.items()):
        if (
            entry.is_team_waiting
            and entry.resume_pin is not None
            and entry.resume_pin.owner in identities
        ):
            if entry.resume_pin.units:
                entry.leased_units = tuple(
                    unit for unit in entry.resume_pin.units if unit in subflow.resource_units
                )
            subflow.finish_measurement(item_id, member.unsettled_report(reason))
