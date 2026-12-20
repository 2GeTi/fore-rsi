# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session resume, interrupted-run PID re-attachment, and Experimenter fault recovery."""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from time import monotonic, time
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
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
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter.agent import (
    ExperimenterAgent,
    is_actionable_experimenter_notice,
)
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
    MIN_CHECK_INTERVAL_SECONDS,
    PROCESS_TREE_STALL_SECONDS,
    ExperimentEntry,
    RunningExperiment,
    derive_resource_units,
    is_tracked_pid_running,
)

if TYPE_CHECKING:
    from .experiment_subflow import ExperimentSubflow

__all__ = [
    "adopt_interrupted_runs",
    "adopt_interrupted_runs_async",
    "discard_experimenter_member",
    "failover_exhausted_experimenter",
    "has_spawnable_saved_inbox",
    "purge_exhausted_saved_experimenter",
    "reactivatable_dormant_experimenters",
    "reconcile_experiment_ownership",
    "reconcile_experiment_ownership_async",
    "record_fast_shutdown_interruption",
    "recover_transient_experimenter",
    "requeue_saved_experiment",
    "restore_from_checkpoint",
    "retire_removed_experimenter_role",
    "settle_abandoned_member_affinities",
    "settle_failed_member_runs",
    "snapshot_interrupted_runs",
    "sync_experimenter_workgroup",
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
    normalized_calibration: list[dict[str, object]] = []
    for entry in checkpoint.experiment_calibration_history[-12:]:
        row = dict(entry)
        if "actual_vs_frontier_pct" not in row and "actual_vs_baseline_pct" in row:
            row["actual_vs_frontier_pct"] = row.pop("actual_vs_baseline_pct")
        else:
            row.pop("actual_vs_baseline_pct", None)
        normalized_calibration.append(row)
    subflow.calibration_history = normalized_calibration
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
    if existing := subflow.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME):
        kept = [slot_name for slot_name in ordered_names if slot_name not in existing.agents]
        if kept:
            orphan_candidates = dict.fromkeys(
                (
                    *existing.saved_member_names,
                    *(
                        slot_name
                        for slot_name in existing.saved_inboxes
                        if is_experimenter_slot_name(slot_name)
                    ),
                )
            )
            for old_slot in [
                slot_name
                for slot_name in orphan_candidates
                if slot_name not in kept and slot_name not in existing.agents
            ]:
                if old_entries := existing.saved_inboxes.pop(old_slot, ()):
                    existing.stash_saved_inbox(kept[0], old_entries)
        existing.saved_member_names = kept
    group = sync_experimenter_workgroup(subflow)
    if group is not None and len(group.saved_member_names) == 1 and not ordered_names:
        primary_slot = group.saved_member_names[0]
        for orphan_slot in [
            slot_name
            for slot_name in tuple(group.saved_inboxes)
            if slot_name != primary_slot
            and slot_name not in group.agents
            and is_experimenter_slot_name(slot_name)
        ]:
            if orphan_entries := group.saved_inboxes.pop(orphan_slot, ()):
                group.stash_saved_inbox(primary_slot, orphan_entries)


def can_reconcile_team_ownership(subflow: ExperimentSubflow) -> bool:
    """Return True when active team Experimenter ownership reconciliation may run."""
    workflow = subflow.workflow
    revision = workflow.task.current_task
    return not (
        workflow.shutting_down
        or workflow.task.should_stop
        or workflow.stop_requested.is_set()
        or revision is None
        or not workflow.has_team_experimenter(revision)
    )


def is_entry_owner_lost(subflow: ExperimentSubflow, owner: ExperimenterAgent | None) -> bool:
    """Return True when `owner` is absent, no longer in `subflow.members`, or retired/failed."""
    return (
        owner is None
        or owner not in subflow.members
        or owner.state in (AgentState.RETIRED, AgentState.FAILED)
    )


def finish_with_optional_fingerprint(
    subflow: ExperimentSubflow,
    item_id: str,
    report: ExperimentReport,
    precomputed: dict[str, str | None] | None,
) -> None:
    """Settle `item_id` using its precomputed workspace fingerprint when available."""
    if precomputed is not None and item_id in precomputed:
        subflow.finish_measurement(
            item_id,
            report,
            measured_workspace_fingerprint=precomputed[item_id],
            fingerprint_checked=True,
        )
    else:
        subflow.finish_measurement(item_id, report)


def reconcile_experiment_ownership(
    subflow: ExperimentSubflow,
    now: float,
    *,
    precomputed_fingerprints: dict[str, str | None] | None = None,
    refresh_pids: bool = True,
) -> None:
    """Restore missing completion watchers and recover abandoned team measurements.

    SQLite experimenting --> missing owner or missed check without a live PID
        +-- validated report and no live PID --> normal settlement
        +-- otherwise --> hold leases for independent cleanup verification
    """
    if not can_reconcile_team_ownership(subflow):
        return
    workflow = subflow.workflow

    for item in subflow.exploration_pool.list(statuses=("queued_for_experiment", "experimenting")):
        item_id = item.exploration_id
        if item_id is None:
            continue
        entry = subflow.entries.get(item_id)
        if entry is None:
            if item.status == "queued_for_experiment" or (
                item.cleanup_pending and item.experiment_result is not None
            ):
                completion = requeue_saved_experiment(subflow, item_id)
                workflow.exploration.register_in_flight_experiment(item_id, completion)
                continue
            # Treat a missing dispatch record as an interrupted launch, never as queued work.
            entry = ExperimentEntry(
                item_id, asyncio.get_running_loop().create_future(), phase="launching"
            )
            subflow.entries[item_id] = entry
            watcher = None
        elif entry.mode != "team":
            continue
        else:
            watcher = workflow.exploration.in_flight_experiments.get(item_id)

        if entry.completion.done():
            entry.completion = asyncio.get_running_loop().create_future()
            watcher = None
        if watcher is None or watcher.done() or watcher.cancelling():
            workflow.exploration.register_in_flight_experiment(item_id, entry.completion)

        if entry.phase == "cleanup_pending":
            if (
                not entry.cleanup_escalated
                and now >= entry.cleanup_since + PROCESS_TREE_STALL_SECONDS
            ):
                entry.cleanup_escalated = True
                workflow.request_watchdog_review(
                    f"Experiment #{item_id} cleanup_pending for at least {PROCESS_TREE_STALL_SECONDS:g}s. "
                    f"Verify cleanup of {entry.leased_units} before reuse."
                )
            continue
        if not entry.is_active_assignment:
            continue
        reason = check_experiment_progress(subflow, entry, now, refresh_pids=refresh_pids)
        if reason is None:
            continue

        run = entry.running
        if run is not None and run.is_pid_alive():
            reason += f" PID {run.pid} may still be running. {run.note}"
            report = None
        else:
            try:
                report = subflow.read_experiment_report(item_id)
            except (OSError, ValueError):
                report = None
        if report is None:
            report = ExperimentReport(
                f"{reason} Verify process and resource cleanup before releasing the lease.",
                "Experiment interrupted (cleanup unconfirmed)",
                resources_released=False,
            )
        logger.warning("Recovering experiment #{}: {}", item_id, reason)
        finish_with_optional_fingerprint(subflow, item_id, report, precomputed_fingerprints)
        subflow.dispatch_requested.set()
        workflow.save_checkpoint()


async def reconcile_experiment_ownership_async(subflow: ExperimentSubflow, now: float) -> None:
    """Async variant of `reconcile_experiment_ownership` that offloads PID probes and workspace fingerprints."""
    if not can_reconcile_team_ownership(subflow):
        return
    await subflow.refresh_active_run_pids_async(now)
    precomputed: dict[str, str | None] = {}
    for item in subflow.exploration_pool.list(statuses=("experimenting",)):
        item_id = item.exploration_id
        if item_id is None:
            continue
        entry = subflow.entries.get(item_id)
        if entry is not None and (entry.mode != "team" or not entry.is_active_assignment):
            continue
        report_path = subflow.exploration_pool.item_file(
            item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
        )
        if not report_path.is_file():
            continue
        if entry is None:
            if not (item.cleanup_pending and item.experiment_result is not None):
                precomputed[item_id] = await subflow.compute_item_workspace_fingerprint(item_id)
            continue
        run = entry.running
        overdue = entry.owner not in subflow.busy_members and (
            (
                run is None
                and entry.started_at is not None
                and now >= entry.started_at + PROCESS_TREE_STALL_SECONDS
            )
            or (
                run is not None
                and not run.is_pid_alive()
                and now >= run.next_check_at + PROCESS_TREE_STALL_SECONDS
            )
        )
        if is_entry_owner_lost(subflow, entry.owner) or overdue:
            precomputed[item_id] = await subflow.compute_item_workspace_fingerprint(item_id)
    reconcile_experiment_ownership(
        subflow,
        now,
        precomputed_fingerprints=precomputed or None,
        refresh_pids=False,
    )


def check_experiment_progress(
    subflow: ExperimentSubflow,
    entry: ExperimentEntry,
    now: float,
    *,
    refresh_pids: bool = True,
) -> str | None:
    """Request an independent check for a stall. Return a reason only for interrupted runs."""
    owner = entry.owner
    if is_entry_owner_lost(subflow, owner):
        return "Experiment assignment lost its owner."
    assert owner is not None

    # A status check can span a PID exit, the next launch and report submission.
    if owner in subflow.busy_members:
        return None

    run = entry.running
    if run is None:
        if entry.started_at is None or now < entry.started_at + PROCESS_TREE_STALL_SECONDS:
            return None
    elif run.is_pid_alive() or now < run.next_check_at + PROCESS_TREE_STALL_SECONDS:
        if run.stall_wake_count >= 2:
            review_stalled_run(subflow, entry, owner, run, now)
        return None
    elif run.pid is None:
        # A remote job can still produce artifacts during an overdue check.
        if refresh_pids:
            artifacts, estimate = subflow.item_artifacts_and_estimate(entry.exploration_id)
            run.refresh_pid(now, artifacts_dir=artifacts, estimated_seconds=estimate)
            if run.exited_at is not None:
                subflow.finish_background_active_work(entry.exploration_id, ended_at=run.exited_at)
        if not run.stall_wake_count and now < run.last_activity_at + PROCESS_TREE_STALL_SECONDS:
            return None
    return "Experimenter missed the scheduled check and no live local PID was found."


def review_stalled_run(
    subflow: ExperimentSubflow,
    entry: ExperimentEntry,
    owner: ExperimenterAgent,
    run: RunningExperiment,
    now: float,
) -> None:
    """Escalate once per uninterrupted stall and transfer exclusive leases at a turn boundary."""
    if run.stalled_owner is None:
        run.stalled_owner = owner.agent_name
        subflow.workflow.request_watchdog_review(
            f"Experiment #{entry.exploration_id} on {owner.agent_name} stalled twice. "
            f"Inspect PID {run.pid}, artifacts and units {entry.leased_units}."
        )
    if owner.agent_name != run.stalled_owner:
        return
    leases = set(entry.leased_units)
    if any(
        other is not entry and not leases.isdisjoint(other.claimed_units(subflow.resource_units))
        for other in subflow.entries.values()
    ):
        return
    retiring = subflow.planned_retiring_members()
    for peer in subflow.members:
        if (
            peer is owner
            or peer in retiring
            or peer in subflow.busy_members
            or peer.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            continue
        subflow.exploration_pool.update(
            entry.exploration_id,
            experimenter_name=peer.agent_name,
            experimenter_model=peer.agent_runtime.agent_config.model,
        )
        entry.owner = peer
        if not subflow.member_running_ids(owner):
            subflow.member_capacity.pop(owner, None)
        run.next_check_at = now
        run.wake_reason = "stall_takeover"
        for unit in entry.leased_units:
            if warm := subflow.unit_warm_states.get(unit):
                warm.owner = peer
        subflow.tracking_changed.set()
        subflow.dispatch_requested.set()
        subflow.workflow.save_checkpoint()
        break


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
    team_measures = subflow.workflow.has_team_experimenter(revision)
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
            if item.measured_at_seconds is not None:
                entry.cleanup_since -= max(
                    0, subflow.workflow.task.elapsed_seconds - item.measured_at_seconds
                )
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


def adopt_interrupted_runs(
    subflow: ExperimentSubflow,
    *,
    precomputed_fingerprints: dict[str, str | None] | None = None,
) -> None:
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
        if not pid_alive:
            subflow.finish_background_active_work(item_id)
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
            subflow.finish_measurement(
                item_id,
                unconfirmed_interruption_report(
                    f"{saved.owner or 'Prior Experimenter'}{pid_info} could not be resumed{note_info}."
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
                    unconfirmed_interruption_report(
                        f"Running PID {saved.pid} has no available resource unit after pool update{note_info}."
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
            subflow.start_background_active_work(item_id)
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
                finish_with_optional_fingerprint(
                    subflow, item_id, disk_report, precomputed_fingerprints
                )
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


async def adopt_interrupted_runs_async(subflow: ExperimentSubflow) -> None:
    """Async variant of `adopt_interrupted_runs` that precomputes recovered report fingerprints off-thread."""
    precomputed: dict[str, str | None] = {}
    for entry in subflow.entries.values():
        if entry.mode != "team" or entry.resume_pin is None:
            continue
        item = subflow.exploration_pool.get(entry.exploration_id)
        report_file = subflow.exploration_pool.item_file(
            entry.exploration_id,
            EXPERIMENT_REPORT_FILENAME,
            name=item.name,
        )
        if report_file.is_file():
            precomputed[entry.exploration_id] = await subflow.compute_item_workspace_fingerprint(
                entry.exploration_id
            )
    adopt_interrupted_runs(subflow, precomputed_fingerprints=precomputed or None)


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
    running = entry.running
    if (
        subflow.is_stopping()
        or subflow.workflow.shutting_down
        or running is None
        or running.exited_at is not None
        or running.is_pid_alive() is not True
    ):
        subflow.finish_background_active_work(
            exploration_item_id,
            ended_at=running.exited_at if running is not None else None,
        )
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


def is_experimenter_slot_name(name: str) -> bool:
    """Return True when `name` matches `"experimenter"` or `"experimenter-<N>"`."""
    return name == "experimenter" or (
        name.startswith("experimenter-") and name.removeprefix("experimenter-").isdecimal()
    )


def sync_experimenter_workgroup(
    subflow: ExperimentSubflow,
    workgroup_name: str = EXPERIMENTERS_WORKGROUP_NAME,
) -> Workgroup | None:
    """Sync `experimenters` saved slots when configured, or clear saved slots in external mode."""
    if (
        workgroup_name == EXPERIMENTERS_WORKGROUP_NAME
        and not subflow.workflow.has_team_experimenter()
    ):
        if existing := subflow.workflow.workgroups.workgroups_by_name.get(workgroup_name):
            existing.saved_member_names.clear()
            subflow.prune_empty_workgroup(existing)
        return subflow.workflow.workgroups.workgroups_by_name.get(workgroup_name)
    active_names = {member.agent_name for member in (*subflow.members, *subflow.dormant_members)}
    saved_names = [
        slot_name for slot_name in subflow.saved_experimenter_names if slot_name not in active_names
    ]
    group = subflow.workflow.workgroups.ensure(workgroup_name, saved_member_names=saved_names)
    if (
        workgroup_name == EXPERIMENTERS_WORKGROUP_NAME
        and not saved_names
        and not group.agents
        and not active_names
        and not group.saved_member_names
    ):
        reusable_slot = next(
            (
                slot_name
                for slot_name in group.saved_inboxes
                if is_experimenter_slot_name(slot_name)
            ),
            None,
        )
        next_index = subflow.workflow.agent_scheduler.agent_name_counters["experimenter"] + 1
        group.saved_member_names.append(reusable_slot or f"experimenter-{next_index}")
    return group


def reactivatable_dormant_experimenters(subflow: ExperimentSubflow) -> list[ExperimenterAgent]:
    """Return parked `dormant_members` currently eligible for in-place `reactivate_agent`."""
    scheduler = subflow.workflow.agent_scheduler
    occupied = Counter(scheduler.active_agents.values())
    eligible: list[ExperimenterAgent] = []
    for dormant in subflow.dormant_members:
        if dormant.agent_runtime.closed or subflow.is_member_unusable(dormant):
            continue
        if (slot := scheduler.dormant_agents.get(dormant)) is None:
            continue
        limit = scheduler.quotas.get(slot[0], {}).get(slot[1], 0)
        if limit == "unlimited" or occupied[slot] < int(limit):
            occupied[slot] += 1
            eligible.append(dormant)
    return eligible


def has_spawnable_saved_inbox(subflow: ExperimentSubflow, remaining_slots: int) -> bool:
    """Return True when `remaining_slots` launches can consume an actionable saved `experimenters` notice."""
    group = subflow.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
    if remaining_slots <= 0 or group is None or not group.saved_inboxes:
        return False
    active_names = {member.agent_name for member in (*subflow.members, *subflow.dormant_members)}
    role_saved = group.saved_agent_names.get(ExperimenterAgent.role_name, "")
    candidates = (*subflow.saved_experimenter_names, *group.saved_member_names, role_saved)
    ordered = list(
        dict.fromkeys(
            slot_name for slot_name in candidates if slot_name and slot_name not in active_names
        )
    )
    reserved = {*active_names, *ordered}
    orphaned = [
        slot_name
        for slot_name in group.saved_inboxes
        if slot_name not in reserved and is_experimenter_slot_name(slot_name)
    ]
    direct_targets = ordered[:remaining_slots]
    orphan_slots = remaining_slots - sum(
        1 for slot_name in direct_targets if group.saved_inboxes.get(slot_name)
    )
    return any(
        any(
            is_actionable_experimenter_notice(inbox_entry)
            for inbox_entry in group.saved_inboxes.get(slot_name, ())
        )
        for slot_name in (*direct_targets, *orphaned[: max(0, orphan_slots)])
    )


def purge_exhausted_saved_experimenter(
    subflow: ExperimentSubflow,
    group: Workgroup,
    dead_name: str | None,
) -> None:
    """Purge quota-exhausted `dead_name` and route unread notices to a healthy peer or failover slot."""
    if not dead_name:
        return
    counters = subflow.workflow.agent_scheduler.agent_name_counters
    if dead_name == "experimenter":
        counters["experimenter"] = max(counters["experimenter"], 1)
    elif (
        dead_name.startswith("experimenter-")
        and (suffix := dead_name.removeprefix("experimenter-")).isdecimal()
    ):
        counters["experimenter"] = max(counters["experimenter"], int(suffix))
    while dead_name in subflow.saved_experimenter_names:
        subflow.saved_experimenter_names.remove(dead_name)
    if dead_name in group.saved_member_names:
        group.saved_member_names.remove(dead_name)
    if group.saved_agent_names.get(ExperimenterAgent.role_name) == dead_name:
        group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
    dead_entries = group.saved_inboxes.pop(dead_name, ())
    sync_experimenter_workgroup(subflow, group.workgroup_name)
    if not dead_entries:
        return
    active_candidates = (
        *subflow.members,
        *(agent for agent in group.agents.values() if isinstance(agent, ExperimenterAgent)),
    )
    active_peer = next(
        (
            candidate
            for candidate in dict.fromkeys(active_candidates)
            if candidate.workgroup is group
            and candidate.state not in (AgentState.RETIRED, AgentState.FAILED)
            and not subflow.is_member_unusable(candidate)
        ),
        None,
    )
    dormant_peer = next(
        (
            candidate
            for candidate in reactivatable_dormant_experimenters(subflow)
            if candidate.workgroup is group
        ),
        None,
    )
    recipient_peer = active_peer or dormant_peer
    if recipient_peer is not None:
        for entry in dead_entries:
            raw_key = entry.get("coalesce_key")
            recipient_peer.add_to_inbox(
                str(entry["message"]),
                sender=str(entry.get("sender", "workflow")),
                coalesce_key=raw_key if isinstance(raw_key, str) else None,
            )
        return
    failover_slot = next(
        (
            slot_name
            for slot_name in (*group.saved_member_names, *subflow.saved_experimenter_names)
            if slot_name and slot_name != dead_name
        ),
        f"experimenter-{counters['experimenter'] + 1}",
    )
    if (
        subflow.workflow.has_team_experimenter()
        and failover_slot not in group.saved_member_names
        and failover_slot not in group.agents
    ):
        group.saved_member_names.append(failover_slot)
    group.stash_saved_inbox(failover_slot, dead_entries)


async def discard_experimenter_member(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    *,
    clear_saved_name: bool = False,
) -> None:
    """Detach `member` from `ExperimentSubflow` state and close its workgroup pane cleanly."""
    subflow.busy_members.discard(member)
    subflow.member_capacity.pop(member, None)
    subflow.member_retry_not_before.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    clear_member_deferrals(subflow, member)
    if member in subflow.members:
        subflow.members.remove(member)
    group = member.workgroup
    await group.discard_member(member)
    if clear_saved_name:
        purge_exhausted_saved_experimenter(subflow, group, member.agent_name)
    subflow.prune_empty_workgroup(group)


async def retire_removed_experimenter_role(subflow: ExperimentSubflow) -> None:
    """Discard parked Experimenters and unregister `experimenters` after switching to external mode."""
    for dormant in tuple(subflow.dormant_members):
        subflow.dormant_members.remove(dormant)
        await discard_experimenter_member(
            subflow, dormant, clear_saved_name=subflow.is_member_unusable(dormant)
        )
    subflow.saved_experimenter_names.clear()
    if group := subflow.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME):
        group.saved_member_names.clear()
        group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
        group.saved_inboxes.clear()
        subflow.prune_empty_workgroup(group)


async def failover_exhausted_experimenter(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    error: AgentQuotaExhaustedError,
) -> None:
    """Rotate Experimenter onto a backup account (preserving conversation) or healthy model slots."""
    scheduler = subflow.workflow.agent_scheduler
    if not await scheduler.report_quota_exhausted(member, reason=str(error)):
        subflow.workflow.shutting_down = True
        raise error

    agent_config = member.agent_runtime.agent_config
    same_pair_retained = not scheduler.is_pair_exhausted(
        canonical_harness_name(agent_config.harness),
        agent_config.model,
    )
    identities = {member.get_full_name(), member.agent_name}
    for item_id, entry in tuple(subflow.entries.items()):
        if entry.is_active_assignment and entry.owner is member:
            record_fast_shutdown_interruption(
                subflow,
                item_id,
                fallback_owner=member,
                clear_owner=not same_pair_retained,
            )
        elif (
            not same_pair_retained
            and entry.resume_pin is not None
            and entry.resume_pin.owner in identities
        ):
            entry.resume_pin.owner = None

    await discard_experimenter_member(
        subflow,
        member,
        clear_saved_name=not same_pair_retained,
    )
    if same_pair_retained and member.agent_name not in subflow.saved_experimenter_names:
        subflow.saved_experimenter_names.appendleft(member.agent_name)
    subflow.schedule_team_recovery(clear_backoff=True)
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
    """Keep a healthy Experimenter and its active PIDs in place across transient turn errors with exponential backoff."""
    if subflow.consecutive_team_failures >= subflow.workflow.config.max_attempts:
        subflow.workflow.shutting_down = True
        raise error
    subflow.consecutive_team_failures += 1
    backoff_seconds = subflow.next_team_recovery_backoff()
    backoff_until = monotonic() + backoff_seconds

    for item_id, entry in tuple(subflow.entries.items()):
        if not entry.is_active_assignment or entry.owner is not member:
            continue
        if (
            member.state != AgentState.FAILED
            and entry.phase == "running"
            and entry.running is not None
        ):
            entry.running.next_check_at = max(entry.running.next_check_at, backoff_until)
        else:
            record_fast_shutdown_interruption(subflow, item_id, fallback_owner=member)
        entry.retry_not_before = max(entry.retry_not_before, backoff_until)

    if member.state != AgentState.FAILED:
        subflow.member_retry_not_before[member] = max(
            subflow.member_retry_not_before.get(member, 0.0), backoff_until
        )
        subflow.tracking_changed.set()
        action = "keeping warm session and active runs in place"
    else:
        saved_name = member.agent_name
        await discard_experimenter_member(subflow, member)
        if saved_name not in subflow.saved_experimenter_names:
            subflow.saved_experimenter_names.appendleft(saved_name)
        sync_experimenter_workgroup(subflow)
        subflow.schedule_team_recovery(backoff_seconds=backoff_seconds)
        action = "preserving active runs and reopening saved session"
    subflow.workflow.save_checkpoint()
    subflow.dispatch_requested.set()
    logger.warning(
        "Transient runtime failure on {} (recovery {}/{}; backing off {:.0f}s); {}: {}",
        member.get_full_name(),
        subflow.consecutive_team_failures,
        subflow.workflow.config.max_attempts,
        backoff_seconds,
        action,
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


def unconfirmed_interruption_report(detail: str) -> ExperimentReport:
    """Build an `Interrupted (cleanup unconfirmed)` report preserving hardware cleanup holds."""
    return ExperimentReport(
        f"No experiment report was received.\n\n{detail}\nResource cleanup is unconfirmed.",
        "Interrupted (cleanup unconfirmed)",
        resources_released=False,
    )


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
