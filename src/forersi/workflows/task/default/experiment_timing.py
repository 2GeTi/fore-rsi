# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner experiment queue-wait ledger, pause-safe lease hydration, and median runtime calibration.

Centralizes all per-node experiment lifecycle timing decisions for `TaskDefaultWorkflow`:
  1. `calibrate_experiment_duration_estimate`: rolling 7-run median pre-run estimate calibrated per
     `evaluation_mode` (`"screen"` vs `"full"`) from settled single-node actual durations.
  2. `open_queue_wait` / `close_queue_wait`: pause-excluded active-clock queue-wait accounting.
  3. `restore_checkpoint_leases_and_queue`: pause-safe reconstruction of active leases and FIFO
     queues across `forersi resume` so multi-hour offline pauses never inflate active runtimes.
  4. `resolve_settled_experiment_timing`: authoritative post-run `(duration_seconds, unit_seconds,
     estimated_seconds)` settlement preserving pre-run calibrated estimates while honoring
     self-measured `startup_load_seconds + active_eval_seconds` on co-leased or across-pause runs.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task import project_wall_epoch_to_active_clock

from .state_machine import ActiveExperimentLease, CompletedUnreportedRun

if TYPE_CHECKING:
    from forersi.workflow_runtimes.experiment_report import ExperimentReportSubmission

    from .checkpoint import EvaluationMode
    from .experimenter_driver import ExperimentLeaseTable

__all__ = [
    "calibrate_experiment_duration_estimate",
    "close_queue_wait",
    "has_overlapping_active_runner",
    "open_queue_wait",
    "pop_active_lease_and_advance_standby",
    "reconcile_completed_lease_queue_wait",
    "resolve_settled_experiment_timing",
    "restore_checkpoint_leases_and_queue",
    "settle_lease_standby_wait",
]


def calibrate_experiment_duration_estimate(
    items: Sequence[ExplorationItem],
    evaluation_mode: EvaluationMode,
) -> tuple[int, bool]:
    """Return `(estimated_seconds, has_same_mode_history)` from recent settled single-node medians.

    Separates fast-screen (`status='reference'` only) runs from canonical (`status='valid'`) runs,
    excludes unmeasured `--reference` imports and failed/zero-duration runs, and takes the median of
    the 7 most recent completed evaluations in the requested `evaluation_mode`.
    """
    screen_samples: list[tuple[float, int]] = []
    full_samples: list[tuple[float, int]] = []
    for idx, item in enumerate(items):
        if item.reused_from or item.status == "rejected":
            continue
        for stage in item.prior_stage_evaluations:
            stage_dur = stage.effective_duration_seconds()
            if stage_dur <= 0:
                continue
            usable = [
                m
                for m in stage.measurements
                if m.status in ("valid", "reference") and m.value is not None
            ]
            if not usable:
                continue
            order_key = (
                float(stage.measured_at_seconds)
                if stage.measured_at_seconds is not None
                else float(stage.evaluation_step or (idx * 10 + stage.stage))
            )
            target_bucket = (
                full_samples if any(m.status == "valid" for m in usable) else screen_samples
            )
            target_bucket.append((order_key, stage_dur))

        cur_dur = item.current_experiment_seconds()
        if item.status == "experimenting" or cur_dur <= 0:
            continue
        usable_cur = [
            m
            for m in item.measurements
            if m.status in ("valid", "reference") and m.value is not None
        ]
        if not usable_cur:
            continue
        cur_order = (
            float(item.measured_at_seconds)
            if item.measured_at_seconds is not None
            else float(item.evaluation_step or (idx * 10 + 9))
        )
        cur_bucket = (
            full_samples if any(m.status == "valid" for m in usable_cur) else screen_samples
        )
        cur_bucket.append((cur_order, cur_dur))

    screen_recent = [dur for _, dur in sorted(screen_samples)[-7:]]
    full_recent = [dur for _, dur in sorted(full_samples)[-7:]]
    same_recent = screen_recent if evaluation_mode == "screen" else full_recent
    if same_recent:
        return max(1, round(statistics.median(same_recent))), True
    if evaluation_mode == "full" and screen_recent:
        return max(60, round(statistics.median(screen_recent) * 2.5)), False
    if evaluation_mode == "screen" and full_recent:
        return max(15, round(statistics.median(full_recent) * 0.4)), False
    return (60 if evaluation_mode == "screen" else 180), False


def open_queue_wait(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    now_epoch: float | None = None,
) -> None:
    """Record active-clock and wall-clock entry timestamps when `exploration_id` enters the queue."""
    eid = exploration_id.strip()
    if not eid:
        return
    table.queued_since_epoch.setdefault(
        eid,
        time.time() if now_epoch is None else now_epoch,
    )
    table.queued_since_elapsed.setdefault(
        eid,
        round(table.workflow.sample_active_work_clock(), 3),
    )


def close_queue_wait(table: ExperimentLeaseTable, exploration_id: str) -> float:
    """Close any open queue-wait window on `exploration_id` and accumulate active queued seconds."""
    eid = exploration_id.strip()
    table.queued_since_epoch.pop(eid, None)
    started_elapsed = table.queued_since_elapsed.pop(eid, None)
    if started_elapsed is None:
        return 0.0
    delta = max(0.0, table.workflow.sample_active_work_clock() - started_elapsed)
    if delta > 0.0:
        table.node_queued_seconds[eid] = round(
            table.node_queued_seconds.get(eid, 0.0) + delta,
            3,
        )
    return delta


def has_overlapping_active_runner(
    table: ExperimentLeaseTable,
    lease: ActiveExperimentLease,
) -> bool:
    """Return `True` when another active non-standby lease holds units overlapping `lease.units`."""
    lease_units = set(lease.units)
    return any(
        not other.co_lease_standby
        and (bool(set(other.units) & lease_units) if (other.units and lease_units) else True)
        for other in table.active_leases.values()
        if other.item_id != lease.item_id
    )


def settle_lease_standby_wait(
    table: ExperimentLeaseTable,
    lease: ActiveExperimentLease,
    *,
    now_elapsed: float | None = None,
    now_epoch: float | None = None,
    now_monotonic: float | None = None,
) -> float:
    """Fold a co-leased standby lease's waiting span into `node_queued_seconds` and advance its start clock."""
    if not lease.co_lease_standby:
        return 0.0
    cur_elapsed = (
        round(table.workflow.sample_active_work_clock(), 3)
        if now_elapsed is None
        else round(now_elapsed, 3)
    )
    cur_epoch = time.time() if now_epoch is None else now_epoch
    cur_mono = time.monotonic() if now_monotonic is None else now_monotonic
    delta = (
        max(0.0, cur_elapsed - lease.started_at_elapsed)
        if lease.started_at_elapsed is not None
        else 0.0
    )
    if delta > 0.0:
        table.node_queued_seconds[lease.item_id] = round(
            table.node_queued_seconds.get(lease.item_id, 0.0) + delta,
            3,
        )
        lease.promoted_standby_seconds = round(lease.promoted_standby_seconds + delta, 3)
    lease.started_at_elapsed = cur_elapsed
    lease.started_at_epoch = cur_epoch
    lease.started_at_monotonic = cur_mono
    lease.co_lease_standby = False
    return delta


def _promote_unblocked_standby_leases(
    table: ExperimentLeaseTable,
    *,
    now_elapsed: float,
    now_epoch: float,
    now_monotonic: float,
) -> None:
    """Promote the earliest waiting standby lease on each unit set that no longer has an active runner."""
    for candidate in table.active_leases.values():
        if candidate.co_lease_standby and not has_overlapping_active_runner(table, candidate):
            settle_lease_standby_wait(
                table,
                candidate,
                now_elapsed=now_elapsed,
                now_epoch=now_epoch,
                now_monotonic=now_monotonic,
            )


def pop_active_lease_and_advance_standby(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    settle_released_standby: bool = True,
    now_elapsed: float | None = None,
    now_epoch: float | None = None,
    now_monotonic: float | None = None,
) -> ActiveExperimentLease | None:
    """Remove `exploration_id`'s active lease, optionally settle aborted standby wait, and promote siblings.

    Pass `settle_released_standby=False` on benchmark-completion paths (`finish_hardware_run_and_release_units`
    and `publish_report_from_disk`) so `released.started_at_monotonic` stays intact for duration
    measurement and `reconcile_completed_lease_queue_wait` credits only non-executing wait residuals.
    """
    eid = exploration_id.strip()
    released = table.active_leases.pop(eid, None)
    if released is None:
        return None
    cur_elapsed = (
        round(table.workflow.sample_active_work_clock(), 3)
        if now_elapsed is None
        else round(now_elapsed, 3)
    )
    cur_epoch = time.time() if now_epoch is None else now_epoch
    cur_mono = time.monotonic() if now_monotonic is None else now_monotonic
    if settle_released_standby and released.co_lease_standby:
        settle_lease_standby_wait(
            table,
            released,
            now_elapsed=cur_elapsed,
            now_epoch=cur_epoch,
            now_monotonic=cur_mono,
        )
    _promote_unblocked_standby_leases(
        table,
        now_elapsed=cur_elapsed,
        now_epoch=cur_epoch,
        now_monotonic=cur_mono,
    )
    return released


def reconcile_completed_lease_queue_wait(
    table: ExperimentLeaseTable,
    exploration_id: str,
    *,
    lease: ActiveExperimentLease | None,
    pre_released: CompletedUnreportedRun | None,
    settled_duration_seconds: int | None,
    end_elapsed: float,
) -> None:
    """Reconcile co-lease standby wait in `node_queued_seconds` when an evaluation run completes.

    Handles both out-of-order foreground completion while `co_lease_standby` is still `True`
    (crediting `max(0, standby_window - actual_run_seconds)` to queue wait) and same-turn batch
    settlement right after a sibling release promoted `lease` (reclassifying any portion of
    `promoted_standby_seconds` that actually executed before promotion out of `node_queued_seconds`).
    """
    eid = exploration_id.strip()
    if not eid:
        return
    actual_run = max(0.0, float(settled_duration_seconds or 0))
    unsettled_standby = 0.0
    promoted_standby = 0.0
    post_promote = 0.0
    if lease is not None:
        if lease.co_lease_standby and lease.started_at_elapsed is not None:
            unsettled_standby = max(0.0, end_elapsed - lease.started_at_elapsed)
        elif lease.promoted_standby_seconds > 0.0:
            promoted_standby = lease.promoted_standby_seconds
            post_promote = (
                max(0.0, end_elapsed - lease.started_at_elapsed)
                if lease.started_at_elapsed is not None
                else float("inf")
            )
    elif pre_released is not None:
        unsettled_standby = pre_released.unsettled_standby_window
        promoted_standby = pre_released.promoted_standby_seconds
        post_promote = pre_released.post_promote_window

    if unsettled_standby > 0.0:
        residual_wait = max(0.0, unsettled_standby - actual_run)
        if residual_wait > 0.0:
            table.node_queued_seconds[eid] = round(
                table.node_queued_seconds.get(eid, 0.0) + residual_wait,
                3,
            )
    if promoted_standby > 0.0 and actual_run > post_promote:
        overlap = min(promoted_standby, actual_run - post_promote)
        if overlap > 0.0:
            updated = round(max(0.0, table.node_queued_seconds.get(eid, 0.0) - overlap), 3)
            if updated > 0.0:
                table.node_queued_seconds[eid] = updated
            else:
                table.node_queued_seconds.pop(eid, None)


def restore_checkpoint_leases_and_queue(table: ExperimentLeaseTable) -> None:
    """Rehydrate `node_queued_seconds`, pause-safe `active_leases`, and `fifo_queue` on resume."""
    workflow = table.workflow
    ckpt = workflow.checkpoint
    table.node_queued_seconds = {
        clean_id: float(sec)
        for raw_id, sec in ckpt.node_queued_seconds.items()
        if (clean_id := str(raw_id).strip().lstrip("#")) and float(sec) > 0.0
    }
    table.queued_since_elapsed = {
        clean_id: float(sec)
        for raw_id, sec in ckpt.queued_since_elapsed.items()
        if (clean_id := str(raw_id).strip().lstrip("#")) and float(sec) >= 0.0
    }
    pool_snapshot = workflow.exploration_pool.list()
    now_active_clock = workflow.sample_active_work_clock()
    now_epoch = time.time()
    now_mono = time.monotonic()

    for eid, saved in ckpt.interrupted_runs.items():
        with suppress(FileNotFoundError):
            item = workflow.exploration_pool.get(eid)
            if item.status != "experimenting" and not saved.interrupted:
                continue
            restored_epoch = (
                float(saved.started_at_epoch)
                if saved.started_at_epoch is not None and saved.started_at_epoch > 0.0
                else None
            )
            restored_elapsed = (
                float(saved.started_at_elapsed)
                if saved.started_at_elapsed is not None and saved.started_at_elapsed >= 0.0
                else (
                    project_wall_epoch_to_active_clock(
                        restored_epoch,
                        workflow.task.active_windows,
                        current_elapsed=now_active_clock,
                        clock_running=(workflow.task.active_since is not None),
                        now_epoch=now_epoch,
                    )
                    if restored_epoch is not None
                    else None
                )
            )
            # Anchor monotonic elapsed strictly to pause-excluded active-clock delta so offline
            # pause windows never inflate measured or displayed experiment durations.
            if restored_elapsed is not None:
                restored_mono: float | None = now_mono - max(
                    0.0, now_active_clock - restored_elapsed
                )
            elif restored_epoch is not None:
                restored_mono = now_mono - max(0.0, now_epoch - restored_epoch)
            else:
                restored_mono = None
            mode: EvaluationMode = saved.evaluation_mode or "full"
            table.queued_modes[eid] = mode
            restored_estimate = (
                saved.estimated_seconds
                if saved.estimated_seconds is not None
                else (
                    item.estimated_seconds
                    if item.estimated_seconds is not None
                    else calibrate_experiment_duration_estimate(pool_snapshot, mode)[0]
                )
            )
            restored_cmds = tuple(saved.experiment_commands)
            if saved.co_lease_standby is not None:
                is_standby = bool(saved.co_lease_standby)
            else:
                saved_unit_set = set(saved.units)
                is_standby = (
                    bool(saved.shared_pipeline)
                    and saved.pid is None
                    and not restored_cmds
                    and any(
                        not prior.co_lease_standby
                        and (
                            bool(set(prior.units) & saved_unit_set)
                            if (prior.units and saved_unit_set)
                            else True
                        )
                        for prior in table.active_leases.values()
                    )
                )
            table.active_leases[eid] = ActiveExperimentLease(
                item_id=eid,
                owner=saved.owner or "",
                units=tuple(saved.units),
                unit_descriptions={
                    uid: (
                        saved.unit_descriptions[uid]
                        if uid in saved.unit_descriptions
                        else table.resource_units[uid]
                    )
                    for uid in saved.units
                    if uid in saved.unit_descriptions or uid in table.resource_units
                },
                evaluation_mode=mode,
                pid=saved.pid,
                note=saved.note,
                cleanup_command=saved.cleanup_command,
                interrupted=bool(saved.interrupted),
                last_cleanup_status=saved.last_cleanup_status,
                due_at_monotonic=0.0,
                started_at_monotonic=restored_mono,
                started_at_epoch=restored_epoch,
                started_at_elapsed=restored_elapsed,
                experiment_commands=restored_cmds,
                estimated_seconds=restored_estimate,
                shared_pipeline=bool(saved.shared_pipeline),
                co_lease_standby=is_standby,
                promoted_standby_seconds=max(0.0, float(saved.promoted_standby_seconds)),
            )

    if table.active_leases:
        _promote_unblocked_standby_leases(
            table,
            now_elapsed=round(now_active_clock, 3),
            now_epoch=now_epoch,
            now_monotonic=now_mono,
        )
        table.last_hardware_busy_epoch = now_epoch

    pending = {
        item.exploration_id: item.status
        for item in pool_snapshot
        if item.exploration_id
        and item.status in ("queued_for_experiment", "experimenting")
        and item.exploration_id not in table.active_leases
    }
    for stale_qid in list(table.queued_since_elapsed):
        if stale_qid not in pending:
            table.queued_since_elapsed.pop(stale_qid, None)
    saved_modes = dict(ckpt.queued_experiments)
    for eid in pending:
        saved_modes.setdefault(eid, "full")
    for eid, mode in saved_modes.items():
        if eid not in pending or eid in table.fifo_queue:
            continue
        orphaned = pending[eid] == "experimenting"
        if orphaned:
            workflow.exploration_pool.update(
                eid,
                status="queued_for_experiment",
                estimated_seconds=None,
            )
        table.queued_modes[eid] = mode
        open_queue_wait(table, eid, now_epoch=now_epoch)
        if eid == BASELINE_ID or orphaned:
            table.fifo_queue.appendleft(eid)
        else:
            table.fifo_queue.append(eid)


def resolve_settled_experiment_timing(
    *,
    submission: ExperimentReportSubmission,
    item: ExplorationItem,
    lease: ActiveExperimentLease | None,
    pre_released: CompletedUnreportedRun | None,
    end_mono: float,
    end_epoch: float,
    fallback_started_monotonic: float | None,
    max_inventory_units: int,
) -> tuple[int | None, int | None, int | None]:
    """Resolve `(duration_seconds, unit_seconds, estimated_seconds)` on `publish_report_from_disk`.

    Preserves the pre-run `estimated_seconds` recorded on `lease` or `item` (using
    `submission.estimated_seconds` strictly as a manual external-relay fallback when no pre-run
    estimate exists), uses `startup_load_seconds + active_eval_seconds` on `shared_pipeline`
    co-leased batches, and honors self-measured remote benchmark runtime bounded by physical wall
    span when a detached remote run genuinely executed across a host pause window.
    """
    pre_run_estimate = (
        lease.estimated_seconds
        if lease is not None and lease.estimated_seconds is not None
        else item.estimated_seconds
    )
    resolved_estimate = (
        pre_run_estimate if pre_run_estimate is not None else submission.estimated_seconds
    )

    duration_seconds: int | None = None
    leased_unit_count = max(1, int(item.required_units or 1))
    reported_eval_span = (
        float(submission.startup_load_seconds) + float(submission.active_eval_seconds)
        if (
            submission.startup_load_seconds is not None
            and submission.active_eval_seconds is not None
        )
        else 0.0
    )
    is_shared_pipeline = bool(
        (lease is not None and lease.shared_pipeline)
        or (pre_released is not None and pre_released.shared_pipeline)
    )
    if lease is not None:
        duration_seconds = lease.measured_duration_seconds(
            now_monotonic=end_mono,
            now_epoch=end_epoch,
        )
        if lease.units:
            leased_unit_count = max(1, len(lease.units))
    elif pre_released is not None:
        duration_seconds = pre_released.duration_seconds
        leased_unit_count = max(1, pre_released.leased_unit_count)
    elif fallback_started_monotonic is not None:
        raw_span = max(0.0, end_mono - fallback_started_monotonic)
        duration_seconds = max(1, round(raw_span)) if raw_span > 0.0 else 0
        leased_unit_count = max(
            1,
            min(int(item.required_units or 1), max(1, max_inventory_units)),
        )

    if (is_shared_pipeline or duration_seconds is None) and reported_eval_span > 0.0:
        duration_seconds = max(1, round(reported_eval_span))
    elif (
        reported_eval_span > 0.0
        and duration_seconds is not None
        and round(reported_eval_span) > duration_seconds
    ):
        wall_cap = (
            max(duration_seconds, round(max(0.0, end_epoch - lease.started_at_epoch)))
            if (lease is not None and lease.started_at_epoch is not None)
            else round(reported_eval_span)
        )
        duration_seconds = max(duration_seconds, min(wall_cap, round(reported_eval_span)))

    unit_seconds = duration_seconds * leased_unit_count if duration_seconds is not None else None
    return duration_seconds, unit_seconds, resolved_estimate
