# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner background wave supervisor, per-unit-group runner loop, and async report settlement.

Exclusively owns the background `asyncio.Task` lifecycles (`_supervisor_task`, `_runners`,
`_settlement_tasks`, `_settlement_tasks_by_id`) for `DeterministicEvalScheduler`:

    _run_wave_supervisor
        --> reconcile_pending_resume_cleanups (if any)
        --> planner.dispatch_waves (when healthy & not draining for shared/ write)
        +-- [transient SQLite/OSError] --> bounded 3x exponential backoff (0.5s, 1s, 2s)
        +-- [repeated / unexpected]    --> release_all_unstarted_auto_leases + urgent fault

    _run_unit_group_wave(unit_group)
        --> _acquire_next_group_lease (under wave_dispatch_lock; yields cleanly on shared/ drain)
        --> await_ancestor_settlements(item) --> re-check contract/fault/drain
        --> [standalone #0 cal]  --> _run_standalone_baseline_calibration
        --> [standard eval run]  --> execute_leased_deterministic_run (under shared_rw_lock read)
            +-- [cleanup fail]       --> quarantine_dirty_lease + trip_eval_fault
            +-- [aborted/cancelled]  --> release & drain if contract/fault changed
            +-- [settled]            --> optional #0 rung calibration + early unit release
                                         + async _settle_completed_wave_report + replan group
            +-- [candidate_bounced]  --> return_queued_item + replan group + wake Explorers
            +-- [candidate_crashed]  --> write_candidate_crash_report + fault on >= 2 streak
            +-- [tamper / infra]     --> bounce on tamper + release group + trip_eval_fault
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Coroutine, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.deterministic_runner import DeterministicEvalResult
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    DeterministicEvalContract,
)
from forersi.workflow_runtimes.evaluation.metrics import compute_ancestors_map
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ParentMetricValue,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem

from .baseline_calibration import auto_calibrate_baseline_screen_on_leased_units
from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EvaluationMode, is_canonical_evaluation_mode
from .deterministic_execution import (
    execute_leased_deterministic_run,
    reconcile_pending_resume_cleanups,
    render_lease_cleanup_for_item,
    requeue_unsettled_item_to_front,
    write_candidate_crash_report,
)
from .experiment_timing import pop_active_lease_and_advance_standby
from .lease_teardown import is_pid_alive
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler

__all__ = [
    "WaveRunnerPool",
]


class WaveRunnerPool:
    """Single natural owner of 0-token wave supervisor, unit-group runners, and async settlements."""

    def __init__(self, scheduler: DeterministicEvalScheduler) -> None:
        self._scheduler = scheduler
        self._supervisor_task: asyncio.Task[None] | None = None
        self._runners: dict[tuple[str, ...], asyncio.Task[None]] = {}
        self._settlement_tasks: set[asyncio.Task[None]] = set()
        self._settlement_tasks_by_id: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # Read-only task-pool queries and lifecycle control
    # ------------------------------------------------------------------

    def active_runner_groups(self) -> tuple[tuple[str, ...], ...]:
        """Return unit groups that currently have a live, unfinished wave runner task."""
        return tuple(grp for grp, task in self._runners.items() if not task.done())

    def has_active_runners(self) -> bool:
        """Return `True` when any unit-group wave runner task is currently tracked."""
        return bool(self._runners)

    def prune_finished_runners(self) -> None:
        """Drop completed unit-group runner handles from `_runners`."""
        for finished_grp in [grp for grp, task in list(self._runners.items()) if task.done()]:
            self._runners.pop(finished_grp, None)

    def ensure_supervisor_and_runners(self) -> None:
        """Start the wave supervisor and any across-pause preserved live-PID group runners."""
        scheduler = self._scheduler
        if scheduler.workflow.should_stop_execution() or (
            not scheduler.pending_resume_cleanup_ids
            and (scheduler.contract is None or scheduler.fault_reason is not None)
        ):
            return
        with suppress(RuntimeError):
            asyncio.get_running_loop()
            if self._supervisor_task is None or self._supervisor_task.done():
                self._supervisor_task = self._spawn_task(self._run_wave_supervisor())
            for lease in list(scheduler.table.active_leases.values()):
                if (
                    lease.owner == AUTO_EVAL_AGENT_NAME
                    and not lease.interrupted
                    and not lease.co_lease_standby
                    and lease.units
                ):
                    self.ensure_group_runner(lease.units, check_active_lease=False)

    def ensure_group_runner(
        self,
        unit_group: tuple[str, ...],
        *,
        check_active_lease: bool = True,
    ) -> None:
        """Spawn a wave runner for `unit_group` when missing/done and eligible leases exist."""
        existing = self._runners.get(unit_group)
        if existing is not None and not existing.done():
            return
        if check_active_lease and not any(
            lease.owner == AUTO_EVAL_AGENT_NAME
            and lease.units == unit_group
            and not lease.interrupted
            for lease in self._scheduler.table.active_leases.values()
        ):
            return
        self._runners[unit_group] = self._spawn_task(self._run_unit_group_wave(unit_group))

    def stop_all_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Cancel background wave supervisor and unit-group runner tasks on pool teardown."""
        handles: list[asyncio.Task[None]] = []
        if self._supervisor_task is not None and not self._supervisor_task.done():
            self._supervisor_task.cancel()
            handles.append(self._supervisor_task)
        self._supervisor_task = None
        for runner in tuple(self._runners.values()):
            if not runner.done():
                runner.cancel()
                handles.append(runner)
        self._runners.clear()
        return tuple(handles)

    async def drain_settlements(self) -> None:
        """Await any in-flight asynchronous single-node report commits before workflow exit."""
        if pending := [t for t in tuple(self._settlement_tasks) if not t.done()]:
            await asyncio.gather(*pending, return_exceptions=True)
        self._settlement_tasks.clear()
        self._settlement_tasks_by_id.clear()

    async def await_ancestor_settlements(self, item: ExplorationItem) -> None:
        """Await in-flight wave report settlements for `#0` and all transitive ancestors of `item`."""
        if item.exploration_id == BASELINE_ID or not self._settlement_tasks_by_id:
            return
        ancestors_map = compute_ancestors_map(self._scheduler.workflow.exploration_pool.list())
        eid = (item.exploration_id or "").strip()
        anc_ids = set(ancestors_map.get(eid, ()))
        if not anc_ids and item.parent_exploration_ids:
            anc_ids.update(item.parent_exploration_ids)
            for pid in item.parent_exploration_ids:
                anc_ids.update(ancestors_map.get(pid, ()))
        ref_ids = dict.fromkeys([BASELINE_ID, *item.parent_exploration_ids, *sorted(anc_ids)])
        pending = [
            task
            for ref_id in ref_ids
            if (task := self._settlement_tasks_by_id.get(ref_id)) is not None and not task.done()
        ]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    # ------------------------------------------------------------------
    # Group lease release helpers (unstarted-only vs full group drain)
    # ------------------------------------------------------------------

    def release_unstarted_group_leases(self, unit_group: tuple[str, ...]) -> None:
        """Release all unstarted 0-token leases on `unit_group` without disturbing any live PID."""
        scheduler = self._scheduler
        pinned = scheduler.planner.pinned_active_lease(unit_group)
        for other_eid, other_lease in list(scheduler.table.active_leases.items()):
            if (
                other_lease.owner == AUTO_EVAL_AGENT_NAME
                and other_lease.units == unit_group
                and not other_lease.interrupted
                and other_lease is not pinned
                and other_lease.pid is None
                and not other_lease.experiment_commands
            ):
                scheduler.planner.discard(other_eid)
                scheduler.table.release_item_lease(other_eid, requeue=True)

    def release_all_unstarted_auto_leases(self) -> None:
        """Release all unstarted 0-token leases across every unit group without disturbing live PIDs."""
        groups = {
            lease.units
            for lease in self._scheduler.table.active_leases.values()
            if lease.owner == AUTO_EVAL_AGENT_NAME and not lease.interrupted
        }
        for unit_group in groups:
            self.release_unstarted_group_leases(unit_group)

    def release_group_auto_leases(self, unit_group: tuple[str, ...]) -> None:
        """Release all non-interrupted 0-token leases on `unit_group` back to the queue."""
        scheduler = self._scheduler
        for other_eid, other_lease in list(scheduler.table.active_leases.items()):
            if (
                other_lease.owner == AUTO_EVAL_AGENT_NAME
                and other_lease.units == unit_group
                and not other_lease.interrupted
            ):
                scheduler.planner.discard(other_eid)
                scheduler.table.release_item_lease(other_eid, requeue=True)

    # ------------------------------------------------------------------
    # Private wave supervisor, unit-group runner, and async settlement
    # ------------------------------------------------------------------

    def _spawn_task(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        workflow = self._scheduler.workflow
        if workflow.active_pool_workspace_id is not None:
            return workflow.spawn_pool_worker_task(coro)
        return asyncio.create_task(coro)

    async def _run_wave_supervisor(self) -> None:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        consecutive_transient_errors = 0
        while not workflow.should_stop_execution():
            wake_signal = table.queue_wake
            try:
                if scheduler.pending_resume_cleanup_ids:
                    await reconcile_pending_resume_cleanups(scheduler)
                if (
                    scheduler.contract is not None
                    and scheduler.fault_reason is None
                    and not scheduler.is_draining_for_shared_write
                    and (table.runbook_ready or workflow.runbook_path.is_file())
                ):
                    await scheduler.planner.dispatch_waves()
                consecutive_transient_errors = 0
            except asyncio.CancelledError:
                raise
            except (sqlite3.OperationalError, OSError) as io_err:
                consecutive_transient_errors += 1
                logger.exception(
                    "Deterministic wave supervisor encountered transient I/O/SQLite error ({}/3): {}",
                    consecutive_transient_errors,
                    io_err,
                )
                if consecutive_transient_errors >= 3:
                    self.release_all_unstarted_auto_leases()
                    scheduler.trip_eval_fault(
                        f"Deterministic wave supervisor failed after {consecutive_transient_errors} "
                        f"consecutive I/O/SQLite errors ({type(io_err).__name__}: {io_err})",
                        urgent_watchdog=True,
                    )
                    consecutive_transient_errors = 0
                else:
                    backoff = min(5.0, 0.5 * (2 ** (consecutive_transient_errors - 1)))
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            workflow.wait_for_first_signal(
                                workflow.stop_requested.wait(),
                                workflow.task.wait_for_stop(),
                            ),
                            timeout=backoff,
                        )
                    continue
            except Exception as err:
                logger.exception(
                    "Deterministic wave supervisor failed unexpectedly; releasing unstarted leases "
                    "and tripping eval fault: {}",
                    err,
                )
                consecutive_transient_errors = 0
                self.release_all_unstarted_auto_leases()
                scheduler.trip_eval_fault(
                    f"Deterministic wave supervisor unexpected error ({type(err).__name__}: {err})",
                    urgent_watchdog=True,
                )
            await workflow.wait_for_first_signal(
                wake_signal.wait(),
                workflow.stop_requested.wait(),
                workflow.task.wait_for_stop(),
            )

    def _group_has_live_reattach_pid(self, unit_group: tuple[str, ...]) -> bool:
        return any(
            lease.owner == AUTO_EVAL_AGENT_NAME
            and lease.units == unit_group
            and not lease.interrupted
            and lease.pid is not None
            and is_pid_alive(lease.pid)
            for lease in self._scheduler.table.active_leases.values()
        )

    def _drain_group_and_checkpoint(self, unit_group: tuple[str, ...]) -> None:
        self.release_group_auto_leases(unit_group)
        self._scheduler.workflow.save_checkpoint()
        self._scheduler.workflow.publish_agent_states()

    async def _acquire_next_group_lease(
        self,
        unit_group: tuple[str, ...],
    ) -> tuple[ActiveExperimentLease | None, bool]:
        """Select the next lease on `unit_group` under `wave_dispatch_lock`; returns `(lease, drained)`."""
        scheduler = self._scheduler
        async with scheduler.wave_dispatch_lock:
            if scheduler.is_draining_for_shared_write and not self._group_has_live_reattach_pid(
                unit_group
            ):
                self._drain_group_and_checkpoint(unit_group)
                return None, True
            await scheduler.planner.ensure_group_topology_prechecks(unit_group)
            if scheduler.is_draining_for_shared_write and not self._group_has_live_reattach_pid(
                unit_group
            ):
                self._drain_group_and_checkpoint(unit_group)
                return None, True
            scheduler.planner.replan_unit_group_wave_order(unit_group)
            return self._select_and_lock_next_group_lease(unit_group), False

    async def _replan_group_after_step(self, unit_group: tuple[str, ...]) -> None:
        scheduler = self._scheduler
        if scheduler.is_draining_for_shared_write:
            return
        async with scheduler.wave_dispatch_lock:
            await scheduler.planner.ensure_group_topology_prechecks(unit_group)
            scheduler.planner.replan_unit_group_wave_order(unit_group)

    async def _run_unit_group_wave(self, unit_group: tuple[str, ...]) -> None:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        group_label = ",".join(unit_group)
        try:
            while (
                not workflow.should_stop_execution()
                and scheduler.contract is not None
                and scheduler.fault_reason is None
            ):
                active_lease, drained = await self._acquire_next_group_lease(unit_group)
                if drained:
                    return
                if active_lease is None:
                    if scheduler.is_draining_for_shared_write:
                        return
                    await scheduler.planner.dispatch_waves()
                    active_lease, drained = await self._acquire_next_group_lease(unit_group)
                    if drained or active_lease is None:
                        return

                if scheduler.contract is None:
                    if not self._group_has_live_reattach_pid(unit_group):
                        self._drain_group_and_checkpoint(unit_group)
                    return
                eid = active_lease.item_id
                try:
                    item = workflow.exploration_pool.get(eid)
                except FileNotFoundError:
                    table.release_item_lease(eid, requeue=False)
                    continue

                await self.await_ancestor_settlements(item)
                contract = scheduler.contract
                if contract is None or scheduler.fault_reason is not None:
                    if not self._group_has_live_reattach_pid(unit_group):
                        self._drain_group_and_checkpoint(unit_group)
                    elif scheduler.fault_reason is not None:
                        self.release_unstarted_group_leases(unit_group)
                    return
                if scheduler.is_draining_for_shared_write and not (
                    active_lease.pid is not None and is_pid_alive(active_lease.pid)
                ):
                    table.release_item_lease(eid, requeue=True)
                    self._drain_group_and_checkpoint(unit_group)
                    return
                try:
                    item = workflow.exploration_pool.get(eid)
                except FileNotFoundError:
                    table.release_item_lease(eid, requeue=False)
                    continue

                eval_mode = active_lease.evaluation_mode
                planned_mode: ExecutionMode = active_lease.execution_mode or "cold_start"
                topo_key = active_lease.topology_key or "default"
                with suppress(ValueError):
                    table.claim_units(
                        eid,
                        owner=AUTO_EVAL_AGENT_NAME,
                        resource_ids=list(unit_group),
                        note=active_lease.note,
                        experimenter_model=None,
                        execution_mode=planned_mode,
                        topology_key=topo_key,
                        recalibrate_estimate=True,
                    )
                resident_topo = scheduler.resident_topology_by_group.get(group_label)
                item_dir = workflow.exploration_pool.item_directory(eid, item.name)
                reattaching_pid = (
                    active_lease.pid
                    if (active_lease.pid is not None and is_pid_alive(active_lease.pid))
                    else None
                )
                prior_elapsed_s = float(active_lease.elapsed_seconds()) if reattaching_pid else 0.0

                if (
                    eid == BASELINE_ID
                    and not is_canonical_evaluation_mode(eval_mode, contract)
                    and item.status != "experimenting"
                    and any(m.status == "valid" for m in item.measurements)
                ):
                    if not await self._run_standalone_baseline_calibration(
                        contract=contract,
                        unit_group=unit_group,
                        active_lease=active_lease,
                        eval_mode=eval_mode,
                        reattaching_pid=reattaching_pid,
                        prior_elapsed_s=prior_elapsed_s,
                    ):
                        return
                    continue

                result, ancestors_baselines, started_mono = await execute_leased_deterministic_run(
                    scheduler,
                    contract=contract,
                    lease=active_lease,
                    item=item,
                    item_dir=item_dir,
                    evaluation_mode=eval_mode,
                    planned_exec=planned_mode,
                    resident_topology=resident_topo,
                    topology_key=topo_key,
                    inline=False,
                    activity_workgroup=EXPERIMENTERS_WORKGROUP_NAME,
                    activity_agent=AUTO_EVAL_AGENT_NAME,
                    activity_role="Experimenter",
                    activity_step=f"auto_eval_{eval_mode}",
                    reattach_pid=reattaching_pid,
                    prior_elapsed_seconds=prior_elapsed_s,
                )
                scheduler.planner.discard(eid)
                scheduler.update_resident_topology(unit_group, result)

                if not result.cleanup_ok:
                    scheduler.clear_aborted(eid)
                    scheduler.quarantine_dirty_lease(
                        eid,
                        reason=f"auto_eval_{eval_mode}",
                        cleanup_detail=result.cleanup_detail or result.reason,
                        rendered_cleanup=result.rendered_cleanup_command,
                    )
                    scheduler.trip_eval_fault(
                        f"Deterministic evaluator cleanup failed on `#{eid}` ({result.kind}): "
                        f"{result.reason}",
                        urgent_watchdog=(result.kind == "tamper_detected"),
                    )
                    return

                if eid in scheduler.aborted_eval_items or result.kind == "cancelled":
                    was_aborted = eid in scheduler.aborted_eval_items
                    scheduler.clear_aborted(eid)
                    if workflow.should_stop_execution():
                        return
                    if not was_aborted and (
                        scheduler.contract is None
                        or scheduler.fault_reason is not None
                        or not scheduler.contract.command_for(eval_mode)
                    ):
                        table.release_item_lease(eid, requeue=True)
                        self.release_group_auto_leases(unit_group)
                        return
                    continue

                if result.kind == "settled":
                    if not await self._handle_settled_wave_result(
                        contract=contract,
                        unit_group=unit_group,
                        eid=eid,
                        eval_mode=eval_mode,
                        started_mono=started_mono,
                    ):
                        return
                    continue

                if result.kind == "candidate_bounced":
                    table.return_queued_item(eid, reason=result.reason, retire=False)
                    await self._replan_group_after_step(unit_group)
                    workflow.explorers.wake_all()
                    workflow.save_checkpoint()
                    continue

                if result.kind == "candidate_crashed":
                    if not await self._handle_crashed_wave_result(
                        unit_group=unit_group,
                        item=item,
                        item_dir=item_dir,
                        result=result,
                        planned_mode=planned_mode,
                        ancestors_baselines=ancestors_baselines,
                        started_mono=started_mono,
                    ):
                        return
                    continue

                table.release_item_lease(eid, requeue=(result.kind != "tamper_detected"))
                if result.kind == "tamper_detected":
                    table.return_queued_item(
                        eid,
                        reason=f"Read-only evaluation integrity violation: {result.reason}",
                        retire=False,
                    )
                    workflow.explorers.wake_all()
                self.release_group_auto_leases(unit_group)
                scheduler.trip_eval_fault(
                    f"Deterministic evaluator {result.kind} on `#{eid}`: {result.reason}",
                    urgent_watchdog=(result.kind == "tamper_detected"),
                )
                return
        except asyncio.CancelledError:
            raise
        except Exception as wave_err:
            self._handle_wave_runner_exception(unit_group, group_label, wave_err)
        finally:
            if self._runners.get(unit_group) is asyncio.current_task():
                self._runners.pop(unit_group, None)
            table.notify_queue()

    async def _handle_settled_wave_result(
        self,
        *,
        contract: DeterministicEvalContract,
        unit_group: tuple[str, ...],
        eid: str,
        eval_mode: EvaluationMode,
        started_mono: float,
    ) -> bool:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        scheduler.reset_consecutive_crashes()
        cal_rows: list[ExperimentMetricResult] = []
        cal_cmds: list[str] = []
        cal_rungs = (
            contract.calibration_rungs_for_baseline()
            if (eid == BASELINE_ID and is_canonical_evaluation_mode(eval_mode, contract))
            else ()
        )
        if cal_rungs:
            try:
                for cal_rung in cal_rungs:
                    cur_cal_lease = table.active_leases.get(eid)
                    if (
                        scheduler.fault_reason is not None
                        or scheduler.contract is None
                        or scheduler.is_draining_for_shared_write
                        or (cur_cal_lease is not None and cur_cal_lease.interrupted)
                    ):
                        break
                    rung_rows, rung_cmd = await auto_calibrate_baseline_screen_on_leased_units(
                        scheduler,
                        contract=contract,
                        unit_group=unit_group,
                        calibration_mode=cal_rung.rung_id,
                    )
                    cal_rows.extend(rung_rows)
                    if rung_cmd and rung_cmd not in cal_cmds:
                        cal_cmds.append(rung_cmd)
            except asyncio.CancelledError:
                cur_l = table.active_leases.get(eid)
                keep_lease = bool(
                    cur_l is not None and (cur_l.interrupted or is_pid_alive(cur_l.pid))
                )
                with suppress(ValueError, OSError, RuntimeError):
                    table.reports.publish_report_from_disk(
                        eid,
                        experimenter_name=AUTO_EVAL_AGENT_NAME,
                        experimenter_model=None,
                        fallback_started_monotonic=started_mono,
                        retain_active_lease=keep_lease,
                    )
                if cur_l is not None and not keep_lease:
                    table.release_item_lease(eid, requeue=False)
                workflow.save_checkpoint()
                raise

        cur_lease_after_run = table.active_leases.get(eid)
        interrupted_after_run = bool(
            cur_lease_after_run is not None and cur_lease_after_run.interrupted
        )
        if interrupted_after_run:
            self.release_group_auto_leases(unit_group)
        else:
            with suppress(ValueError):
                table.reports.finish_hardware_run_and_release_units(eid, owner=AUTO_EVAL_AGENT_NAME)
        self._spawn_settlement_task(
            eid,
            started_monotonic=started_mono,
            baseline_reference_rows=cal_rows,
            baseline_reference_cmd="; ".join(cal_cmds),
        )
        if scheduler.fault_reason is not None or interrupted_after_run:
            if not interrupted_after_run:
                self.release_group_auto_leases(unit_group)
            return False
        await self._replan_group_after_step(unit_group)
        return True

    async def _handle_crashed_wave_result(
        self,
        *,
        unit_group: tuple[str, ...],
        item: ExplorationItem,
        item_dir: Path,
        result: DeterministicEvalResult,
        planned_mode: ExecutionMode,
        ancestors_baselines: dict[tuple[str, str, str], tuple[ParentMetricValue, ...]],
        started_mono: float,
    ) -> bool:
        scheduler = self._scheduler
        eid = item.exploration_id or ""
        await asyncio.to_thread(
            write_candidate_crash_report,
            item=item,
            item_dir=item_dir,
            result=result,
            planned_execution_mode=planned_mode,
            ancestor_baselines=ancestors_baselines,
        )
        with suppress(ValueError):
            scheduler.table.reports.finish_hardware_run_and_release_units(
                eid, owner=AUTO_EVAL_AGENT_NAME
            )
        self._spawn_settlement_task(eid, started_monotonic=started_mono)
        crashes = scheduler.increment_consecutive_crashes()
        if crashes >= 2:
            self.release_group_auto_leases(unit_group)
            scheduler.trip_eval_fault(
                f"{crashes} consecutive candidate crashes "
                f"without `{EXPERIMENT_REPORT_FILENAME}` (latest on `#{eid}`: "
                f"{result.reason}). Verify shared host/harness health."
            )
            return False
        await self._replan_group_after_step(unit_group)
        return True

    def _handle_wave_runner_exception(
        self,
        unit_group: tuple[str, ...],
        group_label: str,
        wave_err: Exception,
    ) -> None:
        scheduler = self._scheduler
        table = scheduler.table
        logger.exception(
            "Deterministic wave runner on unit group {} failed unexpectedly: {}",
            group_label,
            wave_err,
        )
        self.release_unstarted_group_leases(unit_group)
        contract_cleanup = (
            scheduler.contract.cleanup_command.strip() if scheduler.contract is not None else ""
        )
        for other_eid, other_lease in list(table.active_leases.items()):
            if (
                other_lease.owner != AUTO_EVAL_AGENT_NAME
                or other_lease.units != unit_group
                or other_lease.interrupted
            ):
                continue
            raw_cleanup = other_lease.cleanup_command.strip() or contract_cleanup
            has_live_pid = other_lease.pid is not None and is_pid_alive(other_lease.pid)
            if has_live_pid or (not other_lease.co_lease_standby and bool(raw_cleanup)):
                rendered_cleanup = raw_cleanup
                if raw_cleanup:
                    with suppress(Exception):
                        rendered_cleanup = render_lease_cleanup_for_item(
                            scheduler, other_eid, other_lease, raw_cleanup
                        )
                scheduler.quarantine_dirty_lease(
                    other_eid,
                    reason="wave_runner_exception",
                    cleanup_detail=f"{type(wave_err).__name__}: {wave_err}",
                    rendered_cleanup=rendered_cleanup,
                )
            else:
                scheduler.planner.discard(other_eid)
                table.release_item_lease(other_eid, requeue=True)
        scheduler.trip_eval_fault(
            f"Deterministic wave runner on unit group `{group_label}` failed unexpectedly "
            f"({type(wave_err).__name__}: {wave_err})",
            urgent_watchdog=True,
        )

    async def _run_standalone_baseline_calibration(
        self,
        *,
        contract: DeterministicEvalContract,
        unit_group: tuple[str, ...],
        active_lease: ActiveExperimentLease,
        eval_mode: EvaluationMode,
        reattaching_pid: int | None,
        prior_elapsed_s: float,
    ) -> bool:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        cal_reattach_pid = (
            reattaching_pid
            if reattaching_pid is not None
            else (
                active_lease.pid
                if (
                    active_lease.pid is not None
                    and (workflow.runtime_directory / "eval_tmp" / "baseline_screen_cal").is_dir()
                )
                else None
            )
        )
        (
            cal_rows_reattached,
            cal_cmd_reattached,
        ) = await auto_calibrate_baseline_screen_on_leased_units(
            scheduler,
            contract=contract,
            unit_group=unit_group,
            calibration_mode=eval_mode,
            reattach_pid=cal_reattach_pid,
            prior_elapsed_seconds=prior_elapsed_s,
        )
        scheduler.planner.discard(BASELINE_ID)
        if cal_rows_reattached:
            try:
                await asyncio.to_thread(
                    table.reports.record_baseline_reference_measurements,
                    cal_rows_reattached,
                    summary="Auto-calibrated #0 fast-screen reference baseline.",
                    experiment_commands=([cal_cmd_reattached] if cal_cmd_reattached else ()),
                    experimenter_name=AUTO_EVAL_AGENT_NAME,
                    experimenter_model=None,
                )
            except (ValueError, OSError, RuntimeError) as cal_err:
                logger.warning(
                    "Failed to persist #0 auto-calibrated reference measurements ({} mode): {}",
                    eval_mode,
                    cal_err,
                )
        cur_cal_lease = table.active_leases.get(BASELINE_ID)
        if cur_cal_lease is not None and cur_cal_lease.interrupted:
            self.release_group_auto_leases(unit_group)
            workflow.save_checkpoint()
            return False
        pop_active_lease_and_advance_standby(table, BASELINE_ID)
        table.queued_modes.pop(BASELINE_ID, None)
        if scheduler.fault_reason is not None or scheduler.is_draining_for_shared_write:
            self._drain_group_and_checkpoint(unit_group)
            if scheduler.fault_reason is None:
                workflow.explorers.wake_all()
            return False
        await self._replan_group_after_step(unit_group)
        workflow.save_checkpoint()
        workflow.publish_agent_states()
        workflow.explorers.wake_all()
        return True

    def _select_and_lock_next_group_lease(
        self,
        unit_group: tuple[str, ...],
    ) -> ActiveExperimentLease | None:
        contract = self._scheduler.contract
        if contract is None:
            return None
        active = next(
            (
                lease
                for lease in self._scheduler.table.active_leases.values()
                if lease.owner == AUTO_EVAL_AGENT_NAME
                and lease.units == unit_group
                and not lease.interrupted
                and not lease.co_lease_standby
            ),
            None,
        )
        if (
            active is not None
            and not active.experiment_commands
            and (cmd_tmpl := (contract.command_for(active.evaluation_mode) or ""))
        ):
            active.experiment_commands = (cmd_tmpl,)
        return active

    async def _settle_completed_wave_report(
        self,
        exploration_id: str,
        *,
        started_monotonic: float,
        baseline_reference_rows: Sequence[ExperimentMetricResult] = (),
        baseline_reference_cmd: str = "",
    ) -> None:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        eid = exploration_id.strip()
        try:
            await table.reports.publish_report_from_disk_async(
                eid,
                experimenter_name=AUTO_EVAL_AGENT_NAME,
                experimenter_model=None,
                fallback_started_monotonic=started_monotonic,
            )
            if eid == BASELINE_ID and baseline_reference_rows:
                try:
                    await asyncio.to_thread(
                        table.reports.record_baseline_reference_measurements,
                        baseline_reference_rows,
                        summary="Auto-calibrated #0 fast-screen reference baseline.",
                        experiment_commands=(
                            [baseline_reference_cmd] if baseline_reference_cmd else ()
                        ),
                        experimenter_name=AUTO_EVAL_AGENT_NAME,
                        experimenter_model=None,
                    )
                except (ValueError, OSError, RuntimeError) as cal_err:
                    logger.warning(
                        "Failed to persist #0 auto-calibrated reference measurements during "
                        "wave settlement: {}",
                        cal_err,
                    )
            workflow.save_checkpoint()
            workflow.explorers.wake_all()
        except (ValueError, OSError, RuntimeError) as err:
            table.reports.restore_unreported_standby_wait(eid)
            if eid not in table.active_leases:
                requeue_unsettled_item_to_front(scheduler, eid, only_if_experimenting=True)
            workflow.publish_agent_states()
            scheduler.trip_eval_fault(f"Deterministic report validation failed on `#{eid}`: {err}")

    def _spawn_settlement_task(
        self,
        exploration_id: str,
        *,
        started_monotonic: float,
        baseline_reference_rows: Sequence[ExperimentMetricResult] = (),
        baseline_reference_cmd: str = "",
    ) -> None:
        eid = exploration_id.strip()
        task = asyncio.create_task(
            self._settle_completed_wave_report(
                eid,
                started_monotonic=started_monotonic,
                baseline_reference_rows=baseline_reference_rows,
                baseline_reference_cmd=baseline_reference_cmd,
            )
        )
        self._settlement_tasks.add(task)
        self._settlement_tasks_by_id[eid] = task

        def _clear_done(done_task: asyncio.Task[None], bound_eid: str = eid) -> None:
            self._settlement_tasks.discard(done_task)
            if self._settlement_tasks_by_id.get(bound_eid) is done_task:
                self._settlement_tasks_by_id.pop(bound_eid, None)

        task.add_done_callback(_clear_done)
