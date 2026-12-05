# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session resume, interrupted-run PID re-attachment, and Experimenter fault recovery."""

from __future__ import annotations

import asyncio
from collections import deque
from time import monotonic
from typing import TYPE_CHECKING

from loguru import logger

from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
)
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
)

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    ExperimenterGroupCheckpoint,
    InterruptedRunCheckpoint,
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
    DEFAULT_CHECK_INTERVAL_SECONDS,
    MIN_CHECK_INTERVAL_SECONDS,
    RunningExperiment,
    derive_resource_units,
    is_tracked_pid_running,
)

if TYPE_CHECKING:
    from .experiment_subflow import ExperimentSubflow

__all__ = [
    "adopt_interrupted_runs",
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
    checkpoint: DefaultWorkflowCheckpoint,
) -> None:
    """Restore prioritized resident Experimenter group names and `interrupted_runs`."""
    if subflow.workflow.task.current_task is not None:
        subflow.resource_units = derive_resource_units(
            subflow.workflow.task.current_task.task_submission
        )
    subflow.interrupted_runs = {
        item_id: entry.model_copy(deep=True)
        for item_id, entry in checkpoint.interrupted_runs.items()
    }
    subflow.queue_hints = {
        item_id: hint.model_copy(deep=True)
        for item_id, hint in checkpoint.experiment_queue_hints.items()
    }
    priority_owners = {
        entry.owner for entry in subflow.interrupted_runs.values() if entry.owner is not None
    }
    ordered_groups = sorted(
        (entry.model_copy(deep=True) for entry in checkpoint.experimenter_groups),
        key=lambda entry: 0
        if (
            entry.experimenter_name in priority_owners
            or f"{entry.workgroup_name}/{entry.experimenter_name}" in priority_owners
        )
        else 1,
    )
    subflow.saved_experimenter_groups = deque(ordered_groups)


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
        revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
    )
    completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    saved_run = subflow.interrupted_runs.get(exploration_item_id)
    if item.cleanup_pending and item.experiment_result is not None:
        if item.branch_stop_reason is not None:
            subflow.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
        if team_measures:
            subflow.awaiting_cleanup.add(exploration_item_id)
            subflow.team_experiments[exploration_item_id] = completion
            subflow.interrupted_runs.pop(exploration_item_id, None)
            if saved_run is None:
                unclaimed = free_units_excluding(subflow, exploration_item_id)
                if unclaimed:
                    subflow.experiment_leases[exploration_item_id] = unclaimed
            elif saved_run.units:
                valid = tuple(unit for unit in saved_run.units if unit in subflow.resource_units)
                if valid:
                    subflow.experiment_leases[exploration_item_id] = valid
        else:
            subflow.external_experiments[exploration_item_id] = completion
        subflow.dispatch_requested.set()
        return completion

    was_running = item.status == "experimenting"
    if was_running:
        pid_alive = (
            saved_run is not None
            and saved_run.pid is not None
            and is_tracked_pid_running(saved_run.pid, saved_run.pid_created_at)
        )
        report_path = subflow.exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
        )
        if report_path.is_file():
            try:
                report = subflow.read_experiment_report(exploration_item_id)
            except (OSError, ValueError) as error:
                if saved_run is None:
                    saved_run = InterruptedRunCheckpoint()
                    subflow.interrupted_runs[exploration_item_id] = saved_run
                validation_note = (
                    f"existing {EXPERIMENT_REPORT_FILENAME} failed validation ({error})"
                )
                saved_run.note = (
                    f"{saved_run.note}; {validation_note}" if saved_run.note else validation_note
                )
            else:
                if not pid_alive:
                    if team_measures:
                        subflow.team_experiments[exploration_item_id] = completion
                    else:
                        subflow.external_experiments[exploration_item_id] = completion
                    subflow.finish_measurement(exploration_item_id, report)
                    return completion
                assert saved_run is not None and saved_run.pid is not None
                live_note = (
                    f"{EXPERIMENT_REPORT_FILENAME} is present on disk while PID {saved_run.pid} "
                    "is still running; verify cleanup before submitting"
                )
                saved_run.note = f"{saved_run.note}; {live_note}" if saved_run.note else live_note

        if team_measures:
            if saved_run is None:
                saved_run = InterruptedRunCheckpoint()
                subflow.interrupted_runs[exploration_item_id] = saved_run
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
        subflow.interrupted_runs.pop(exploration_item_id, None)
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

    if team_measures:
        if exploration_item_id == BASELINE_ID:
            subflow.team_experiments = {
                exploration_item_id: completion,
                **subflow.team_experiments,
            }
        elif was_running:
            head = {
                item_id: fut
                for item_id, fut in subflow.team_experiments.items()
                if item_id == BASELINE_ID or item_id in subflow.interrupted_runs
            }
            tail = {
                item_id: fut
                for item_id, fut in subflow.team_experiments.items()
                if item_id not in head
            }
            subflow.team_experiments = {**head, exploration_item_id: completion, **tail}
        else:
            subflow.team_experiments[exploration_item_id] = completion
    else:
        subflow.external_experiments[exploration_item_id] = completion
    subflow.dispatch_requested.set()
    return completion


def adopt_interrupted_runs(subflow: ExperimentSubflow) -> None:
    """Bind resumed `interrupted_runs` to live Experimenters, re-attach live PIDs, and pin leases.

    Called by `prepare_experiment_team` after `resize_team` so active processes and cleanup
    holds preserve their hardware units exclusively:
        +-- cleanup hold / unstarted owner  --> lock `experiment_leases` in `awaiting_cleanup`
        +-- owner restarted & PID alive     --> re-attach `RunningExperiment` & lock `experiment_leases`
        +-- owner restarted & PID dead/none --> keep head-queued with owner affinity & saved units
    """
    if not subflow.interrupted_runs:
        return
    members_by_id: dict[str, ExperimenterAgent] = {}
    for member in subflow.members:
        if member.state not in (AgentState.RETIRED, AgentState.FAILED):
            members_by_id[member.get_full_name()] = member
            members_by_id[member.agent_name] = member

    claimed_units: set[str] = cleanup_blocked_units(subflow) | {
        unit
        for item_id, units in subflow.experiment_leases.items()
        if item_id not in subflow.interrupted_runs
        for unit in units
        if unit in subflow.resource_units
    }

    # Order (0) unstarted-owner / cleanup holds first, (1) explicit saved-unit runs second,
    # and (2) unit-less fallback runs last so fallbacks never steal saved or cleanup units.
    ordered_runs = sorted(
        subflow.interrupted_runs.items(),
        key=lambda entry: (
            0
            if (
                entry[0] in subflow.awaiting_cleanup
                or (entry[1].owner is not None and entry[1].owner not in members_by_id)
            )
            else (1 if entry[1].units else 2)
        ),
    )
    for item_id, saved in ordered_runs:
        if item_id not in subflow.team_experiments:
            subflow.interrupted_runs.pop(item_id, None)
            continue
        if item_id in subflow.awaiting_cleanup:
            valid_cleanup = tuple(
                unit
                for unit in dict.fromkeys(saved.units)
                if unit in subflow.resource_units
                and unit not in (claimed_units - set(subflow.experiment_leases.get(item_id, ())))
            )
            if valid_cleanup:
                subflow.experiment_leases[item_id] = valid_cleanup
                claimed_units.update(valid_cleanup)
            else:
                subflow.experiment_leases.pop(item_id, None)
            subflow.interrupted_runs.pop(item_id, None)
            continue

        pid_alive = (
            saved.pid is not None and is_tracked_pid_running(saved.pid, saved.pid_created_at)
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
                unit not in claimed_units
                or (unit in owner_leased and unit not in blocked_cleanup)
            )
        )

        if owner is None and (saved.owner is not None or pid_alive):
            if valid_units:
                subflow.experiment_leases[item_id] = valid_units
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
            subflow.interrupted_runs.pop(item_id, None)
            continue

        if owner is None:
            subflow.interrupted_runs.pop(item_id, None)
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
                subflow.interrupted_runs.pop(item_id, None)
                continue
            now = monotonic()
            adopted_item = subflow.exploration_pool.get(item_id)
            adopted_note = saved.note or "Re-attached running process on session resume"
            subflow.assigned_experiments[item_id] = owner
            subflow.experiment_leases[item_id] = leased_now
            claimed_units.update(leased_now)
            subflow.running_experiments[item_id] = RunningExperiment(
                exploration_id=item_id,
                owner=owner,
                started_at=now,
                next_check_at=now + MIN_CHECK_INTERVAL_SECONDS,
                check_interval_seconds=DEFAULT_CHECK_INTERVAL_SECONDS,
                note=adopted_note,
                pid=saved.pid,
                pid_created_at=saved.pid_created_at,
                pid_exited=False,
                units=leased_now,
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
            subflow.interrupted_runs.pop(item_id, None)
            subflow.exploration_pool.update(
                item_id,
                status="experimenting",
                experiment_summary=None,
                branch_stop_reason=None,
            )
            subflow.tracking_changed.set()
            continue

        saved.owner = owner.get_full_name()
        saved.units = list(valid_units)
        claimed_units.update(valid_units)
        item = subflow.exploration_pool.get(item_id)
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
    run: RunningExperiment | None = None,
    *,
    owner: ExperimenterAgent | None = None,
) -> None:
    """Record owner, leased units, and tracked process metadata when a session stops fast."""
    subflow.running_experiments.pop(exploration_item_id, None)
    assigned_owner = subflow.assigned_experiments.pop(exploration_item_id, None)
    leased_units = subflow.experiment_leases.pop(exploration_item_id, ())
    effective_owner = (
        run.owner if run is not None else (owner if owner is not None else assigned_owner)
    )
    prior = subflow.interrupted_runs.get(exploration_item_id)
    units: tuple[str, ...] = ()
    if leased_units:
        units = leased_units
    elif run is not None and run.units:
        units = run.units
    elif prior is not None and prior.units:
        units = tuple(prior.units)

    note = run.note if run is not None else (prior.note if prior is not None else "")
    pid = run.pid if run is not None else (prior.pid if prior is not None else None)
    pid_created_at = (
        run.pid_created_at
        if run is not None
        else (prior.pid_created_at if prior is not None else None)
    )
    owner_name = (
        effective_owner.get_full_name()
        if effective_owner is not None
        else (prior.owner if prior is not None else None)
    )
    subflow.interrupted_runs[exploration_item_id] = InterruptedRunCheckpoint(
        owner=owner_name,
        units=list(units),
        pid=pid,
        pid_created_at=pid_created_at,
        note=note,
    )
    pid_part = f"PID {pid}, " if pid is not None else ""
    summary_text = f"{pid_part}{note}".strip(", ")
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
    snapshot: dict[str, InterruptedRunCheckpoint] = {
        item_id: entry.model_copy(deep=True)
        for item_id, entry in subflow.interrupted_runs.items()
    }
    for item_id, run in subflow.running_experiments.items():
        snapshot[item_id] = InterruptedRunCheckpoint(
            owner=run.owner.get_full_name(),
            units=list(subflow.experiment_leases.get(item_id, run.units)),
            pid=run.pid,
            pid_created_at=run.pid_created_at,
            note=run.note,
        )
    for item_id, owner in subflow.assigned_experiments.items():
        if item_id in snapshot:
            continue
        snapshot[item_id] = InterruptedRunCheckpoint(
            owner=owner.get_full_name(),
            units=list(subflow.experiment_leases.get(item_id, ())),
        )
    for item_id in subflow.awaiting_cleanup:
        if item_id not in snapshot and subflow.experiment_leases.get(item_id):
            snapshot[item_id] = InterruptedRunCheckpoint(
                units=list(subflow.experiment_leases[item_id]),
            )
    return dict(sorted(snapshot.items()))


async def failover_exhausted_experimenter(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    error: AgentQuotaExhaustedError,
) -> None:
    """Fail over an exhausted Experimenter to remaining healthy model slots while preserving active runs."""
    if not await subflow.workflow.agent_scheduler.report_quota_exhausted(member):
        subflow.workflow.shutting_down = True
        raise error

    identities = {member.get_full_name(), member.agent_name}
    for item_id, run in tuple(subflow.running_experiments.items()):
        if run.owner is member:
            record_fast_shutdown_interruption(subflow, item_id, run, owner=member)
            if item_id in subflow.interrupted_runs:
                subflow.interrupted_runs[item_id].owner = None
    for item_id, assigned_owner in tuple(subflow.assigned_experiments.items()):
        if assigned_owner is member and item_id not in subflow.awaiting_cleanup:
            record_fast_shutdown_interruption(subflow, item_id, owner=member)
            if item_id in subflow.interrupted_runs:
                subflow.interrupted_runs[item_id].owner = None
    for saved in subflow.interrupted_runs.values():
        if saved.owner in identities:
            saved.owner = None

    subflow.busy_members.discard(member)
    subflow.member_capacity_overrides.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    clear_member_deferrals(subflow, member)
    if member in subflow.members:
        subflow.members.remove(member)
    group = member.workgroup
    if group.saved_agent_names.get(ExperimenterAgent.role_name) == member.agent_name:
        group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
    await group.discard_member(member)
    if (
        not group.agents
        and group.workgroup_name != subflow.workflow.config.GLOBAL_WORKGROUP_NAME
    ):
        subflow.retain_retired_group_records(group)
        subflow.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)
    if subflow.pending_team_revision is None:
        subflow.pending_team_revision = subflow.workflow.task.current_task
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
    """Preserve active runs in `interrupted_runs` and restart `member`, or pause on repeated outages."""
    if subflow.consecutive_team_failures >= subflow.workflow.config.max_attempts:
        subflow.workflow.shutting_down = True
        raise error
    subflow.consecutive_team_failures += 1

    for item_id, run in tuple(subflow.running_experiments.items()):
        if run.owner is member:
            record_fast_shutdown_interruption(subflow, item_id, run, owner=member)
    for item_id, assigned_owner in tuple(subflow.assigned_experiments.items()):
        if assigned_owner is member and item_id not in subflow.awaiting_cleanup:
            record_fast_shutdown_interruption(subflow, item_id, owner=member)

    subflow.busy_members.discard(member)
    subflow.member_capacity_overrides.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    clear_member_deferrals(subflow, member)
    if member in subflow.members:
        subflow.members.remove(member)
    group = member.workgroup
    saved_entry = ExperimenterGroupCheckpoint(
        workgroup_name=group.workgroup_name,
        experimenter_name=member.agent_name,
    )
    await group.discard_member(member)
    if (
        not group.agents
        and group.workgroup_name != subflow.workflow.config.GLOBAL_WORKGROUP_NAME
    ):
        subflow.retain_retired_group_records(group)
        subflow.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)
    if saved_entry not in subflow.saved_experimenter_groups:
        subflow.saved_experimenter_groups.appendleft(saved_entry)
    if subflow.pending_team_revision is None:
        subflow.pending_team_revision = subflow.workflow.task.current_task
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
    """Convert any remaining background or affine interrupted runs on a `FAILED` Experimenter into cleanup holds."""
    if member.state != AgentState.FAILED or subflow.workflow.shutting_down:
        return
    subflow.member_capacity_overrides.pop(member, None)
    detach_member_warm_ownership(subflow, member)
    for item_id, run in tuple(subflow.running_experiments.items()):
        if run.owner is member:
            subflow.finish_measurement(
                item_id,
                member.unsettled_report(
                    f"Experimenter failed while background experiment was active ({run.note})."
                ),
            )
    settle_abandoned_member_affinities(
        subflow, member, "Experimenter failed before resuming interrupted measurement."
    )
    if subflow.pending_team_revision is None:
        subflow.pending_team_revision = subflow.workflow.task.current_task


def settle_abandoned_member_affinities(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    reason: str,
) -> None:
    """Convert unassigned `interrupted_runs` pinned to `member` into `cleanup_pending` holds."""
    identities = {member.get_full_name(), member.agent_name}
    for item_id, saved in tuple(subflow.interrupted_runs.items()):
        if (
            saved.owner in identities
            and item_id in subflow.team_experiments
            and item_id not in subflow.assigned_experiments
            and item_id not in subflow.awaiting_cleanup
        ):
            if saved.units:
                valid = tuple(unit for unit in saved.units if unit in subflow.resource_units)
                if valid:
                    subflow.experiment_leases[item_id] = valid
            subflow.finish_measurement(item_id, member.unsettled_report(reason))
            subflow.interrupted_runs.pop(item_id, None)
