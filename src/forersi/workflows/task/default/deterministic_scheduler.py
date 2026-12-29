# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner 0-token deterministic evaluation contract, checkpoint, and lock facade.

Owns durable contract/checkpoint state (`contract`, `contract_owner`, `readonly_manifest`,
`fault_reason`, `resident_topology_by_group`), synchronization locks (`shared_rw_lock`,
`wave_dispatch_lock`), and fault/quarantine escalation on `ExperimentLeaseTable.deterministic`,
composing orthogonal single-owner sibling modules via strictly relative package imports (required
by Layer-2 `.workflow-switch` dynamic cloning):
  - `harness_rw_lock.py`: `SharedHarnessRWLock` & `shared/` edit-scope contract sealing.
  - `deterministic_execution.py`: read-locked execution, deferred cleanup rendering, SSH retries,
    resume cleanup reconciliation, ancestor baselines, and crash report synthesis.
  - `deterministic_wave_planner.py`: `WaveAffinityPlanner` (two-phase wave dispatch, arrival
    queue, off-lease pre-check cache, affinity batch packing, wide guard, and idle work-stealing).
  - `deterministic_wave_runner.py`: `WaveRunnerPool` (wave supervisor, per-unit-group runner loop,
    and asynchronous report settlement).
  - `baseline_calibration.py`: `#0` non-canonical ladder reference calibration and delta formatting.
  - `inline_fast_screen.py`: non-exclusive `<= 300s` in-process `Explorer` fast-screen channel.

Wave orchestration lifecycle:
    commit_shared_update --> seal ReadonlyIntegrityManifest under SharedHarnessRWLock write lock
        --> WaveAffinityPlanner.dispatch_waves (under wave_dispatch_lock; never acquires write lock)
            --> Priority 0 `#0` reference calibration + off-lease parallel pre-checks
            --> Phase 1 synchronous zero-await claim_units --> Phase 2 topology pre-checks & runners
                --> WaveRunnerPool._run_unit_group_wave (read-locked 0-token run; bounded SSH retry)
                    +-- [settled / crashed] --> replan unstarted group leases + async report commit
                    +-- [candidate_bounced] --> keep warm service + replan unstarted group leases
                    +-- [cleanup failed]    --> quarantine_dirty_lease (out of free_units()) + fault
                    +-- [tamper / infra]    --> trip_eval_fault & wake Experimenter LLM repair
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.deterministic_runner import (
    DeterministicEvalResult,
    cleanup_orphan_eval_tmp_dirs,
)
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    DeterministicEvalContract,
)
from forersi.workflow_runtimes.evaluation.readonly_integrity import (
    ReadonlyIntegrityManifest,
    relock_shared_readonly_paths,
    unlock_shared_readonly_paths,
)
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult

from .baseline_calibration import (
    notify_new_reference_condition_observed,
    pending_baseline_calibration_rungs,
)
from .checkpoint import DeterministicSchedulerCheckpoint, EvaluationMode
from .deterministic_execution import (
    render_lease_cleanup_for_item,
    requeue_unsettled_item_to_front,
)
from .deterministic_wave_planner import WaveAffinityPlanner
from .deterministic_wave_runner import WaveRunnerPool
from .experiment_timing import pop_active_lease_and_advance_standby
from .harness_rw_lock import (
    SharedHarnessRWLock,
    StagedSharedFileUpdate,
    apply_staged_shared_file_updates,
    authorized_shared_edit_scope,
    prepare_shared_file_updates,
    restore_shared_files,
    seal_contract_for_active_writer,
    validate_contract_registration,
)
from .inline_fast_screen import can_run_inline_fast_screen, execute_inline_fast_screen
from .lease_teardown import is_pid_alive
from .promotion_hooks import publish_runtime_hook_alert
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "DeterministicEvalScheduler",
    "SharedCommitResult",
    "is_deterministic_lease",
]


@dataclass(frozen=True, slots=True)
class SharedCommitResult:
    """Outcome of a non-blocking MCP `shared/` contract or file update."""

    deferred: bool
    sealed_files: int | None
    promoted_files: tuple[str, ...]
    active_readers: int
    contract_active: bool


class _SupersededDeferredCommit(Exception):
    """Internal signal that a queued deferred `shared/` commit was superseded before applying."""


@dataclass(frozen=True, slots=True)
class _PendingDeferredCommit:
    """Single-owner uncommitted payload tracked for the active deferred `shared/` writer task."""

    task: asyncio.Task[None]
    owner: str | None
    contract: DeterministicEvalContract | None
    staged_files: tuple[StagedSharedFileUpdate, ...]
    clear: bool


def is_deterministic_lease(lease: ActiveExperimentLease) -> bool:
    """Return `True` when `lease` is owned by 0-token wave execution or inline fast-screen."""
    return bool(lease.is_inline_fast_screen or (lease.owner or "").strip() == AUTO_EVAL_AGENT_NAME)


class DeterministicEvalScheduler:
    """Single owner of 0-token evaluation contracts, checkpoint state, locks, and fault barriers."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self.contract: DeterministicEvalContract | None = None
        self.contract_owner: str | None = None
        self.readonly_manifest: ReadonlyIntegrityManifest | None = None
        self.fault_reason: str | None = None
        self.resident_topology_by_group: dict[str, str] = {}
        self.shared_rw_lock: SharedHarnessRWLock = SharedHarnessRWLock()
        self.wave_dispatch_lock: asyncio.Lock = asyncio.Lock()
        self._commit_dispatch_lock: asyncio.Lock = asyncio.Lock()
        self.attempted_baseline_cal_rungs: set[str] = set()
        self.aborted_eval_items: set[str] = set()
        self.pending_resume_cleanup_ids: set[str] = set()
        self.planner: WaveAffinityPlanner = WaveAffinityPlanner(self)
        self.runners: WaveRunnerPool = WaveRunnerPool(self)
        self._consecutive_unknown_crashes: int = 0
        self.outer_write_sealed: bool = False
        self.shared_write_epoch: int = 0
        self._pending_deferred_commit: _PendingDeferredCommit | None = None
        self._last_deferred_epoch_advance: tuple[str, int, int] | None = None

    def _check_concurrent_commit_guard(
        self,
        *,
        allow_clear_fault: bool,
        expected_shared_epoch: int | None,
    ) -> None:
        if not allow_clear_fault and (
            self.fault_reason is not None or self.table.maintenance.study_in_progress
        ):
            reason = self.fault_reason or "exclusive `shared/` study or fault repair in progress"
            raise ValueError(
                f"Exclusive `shared/` maintenance or fault repair is active (`{reason}`); "
                "aborting concurrent maintenance commit so dedicated recovery completes cleanly."
            )
        if expected_shared_epoch is not None and self.shared_write_epoch != expected_shared_epoch:
            raise ValueError(
                "`shared/` or `evaluation_contract` was updated by another exclusive write during "
                "this concurrent maintenance turn; inspect the latest `shared/` state before committing."
            )

    @property
    def workflow(self) -> TaskDefaultWorkflow:
        return self.table.workflow

    # ------------------------------------------------------------------
    # Read-only eligibility queries and checkpoint serialization
    # ------------------------------------------------------------------

    def is_pending_resume_cleanup(self, exploration_id: str) -> bool:
        """Return `True` while `exploration_id` awaits 0-token resume cleanup reconciliation."""
        return exploration_id.strip() in self.pending_resume_cleanup_ids

    def has_active_runs(self) -> bool:
        """Return `True` while any 0-token read-locked run or non-interrupted deterministic lease is active."""
        if self.shared_rw_lock.active_readers > 0:
            return True
        return any(
            is_deterministic_lease(lease) and not lease.interrupted
            for lease in self.table.active_leases.values()
        )

    def has_pending_work(self) -> bool:
        """Return `True` when 0-token waves have pending resume cleanups, `#0` calibrations, or queued candidates."""
        if self.pending_resume_cleanup_ids:
            return True
        if self.contract is None or self.fault_reason is not None:
            return False
        if not (self.table.runbook_ready or self.workflow.runbook_path.is_file()):
            return False
        if pending_baseline_calibration_rungs(self):
            return True
        return any(
            self.can_evaluate(eid) for eid in self.table.ordered_queued_ids(exclude_deferred=True)
        )

    @property
    def is_draining_for_shared_write(self) -> bool:
        """Return `True` while an urgent/oversight or queued `shared/` write awaits cutover."""
        return self.shared_rw_lock.has_writer_or_waiting or self.table.has_pending_oversight_inbox()

    def covers_item(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> bool:
        """Return `True` when `self.contract` owns `exploration_id` (even while `fault_reason` awaits repair)."""
        if self.contract is None:
            return False
        eid = exploration_id.strip()
        mode: EvaluationMode = (
            evaluation_mode
            if evaluation_mode is not None
            else self.table.queued_modes.get(eid, "full")
        )
        if not self.contract.command_for(mode):
            return False
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError:
            return False
        return int(item.required_units or 1) <= max(1, len(self.table.resource_units))

    def can_evaluate(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> bool:
        """Return `True` when `exploration_id` is covered by an active, healthy 0-token contract."""
        if not (self.table.runbook_ready or self.workflow.runbook_path.is_file()):
            return False
        if self.fault_reason is not None or not self.covers_item(
            exploration_id,
            evaluation_mode=evaluation_mode,
        ):
            return False
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        total_units = max(1, len(self.table.resource_units))
        dirty_units = {
            u
            for other in self.table.active_leases.values()
            if other.interrupted
            for u in other.units
        }
        return (total_units - len(dirty_units)) >= max(1, int(item.required_units or 1))

    def can_run_inline_fast_screen(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "screen",
        required_units: int = 1,
    ) -> bool:
        """Return `True` when non-exclusive `t_rung <= 300s` ladder rung can execute in-process."""
        return can_run_inline_fast_screen(
            self,
            exploration_id,
            evaluation_mode=evaluation_mode,
            required_units=required_units,
        )

    def should_preserve_process_on_cancel(self) -> bool:
        """Return `True` when a resumable pause or budget stop should keep healthy wave PIDs alive."""
        task_stop = self.workflow.task.recorded_stop
        if task_stop is not None and not task_stop.is_budget_limit:
            return False
        return bool(
            self.workflow.pausing_on_shutdown
            or self.workflow.standby
            or self.workflow.operator_pause_reason is not None
            or bool(self.workflow.stop_reason)
            or (task_stop is not None and task_stop.is_budget_limit)
        )

    def snapshot(self) -> DeterministicSchedulerCheckpoint | None:
        """Serialize unified 0-token contract, owner seat, read-only seal, fault, and resident topologies."""
        if (
            self.contract is None
            and self.contract_owner is None
            and self.readonly_manifest is None
            and self.fault_reason is None
            and not self.resident_topology_by_group
        ):
            return None
        return DeterministicSchedulerCheckpoint(
            contract=self.contract,
            contract_owner=self.contract_owner,
            readonly_manifest=self.readonly_manifest,
            fault_reason=self.fault_reason,
            resident_topology_by_group=dict(self.resident_topology_by_group),
        )

    # ------------------------------------------------------------------
    # Contract lifecycle, `shared/` edit scope, resume, and queue hooks
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self, det: DeterministicSchedulerCheckpoint | None) -> None:
        """Hydrate contract, owner seat, read-only seal, preserved wave PIDs, and orphan tmp cleanup on resume."""
        self.contract = det.contract if det is not None else None
        self.contract_owner = (
            det.contract_owner.strip()
            if det is not None and det.contract_owner and det.contract_owner.strip()
            else None
        )
        self.readonly_manifest = det.readonly_manifest if det is not None else None
        self.fault_reason = det.fault_reason if det is not None else None
        self.resident_topology_by_group = (
            dict(det.resident_topology_by_group) if det is not None else {}
        )
        self.pending_resume_cleanup_ids.clear()
        preserved_live_ids: set[str] = set()
        for eid, lease in list(self.table.active_leases.items()):
            if not is_deterministic_lease(lease) or lease.interrupted:
                continue
            if (
                not lease.is_inline_fast_screen
                and self.contract is not None
                and lease.pid is not None
                and is_pid_alive(lease.pid)
            ):
                lease.owner = AUTO_EVAL_AGENT_NAME
                lease.co_lease_standby = False
                preserved_live_ids.add(eid)
                continue

            raw_cleanup = lease.cleanup_command.strip() or (
                self.contract.cleanup_command.strip() if self.contract is not None else ""
            )
            if not lease.co_lease_standby and raw_cleanup:
                lease.cleanup_command = render_lease_cleanup_for_item(self, eid, lease, raw_cleanup)
                lease.pid = None
                lease.owner = AUTO_EVAL_AGENT_NAME
                lease.is_inline_fast_screen = False
                lease.co_lease_standby = False
                lease.interrupted = True
                lease.last_cleanup_status = (
                    "cleanup_pending (resume_offline_exited_lease): local PID exited while "
                    "session was paused; awaiting `cleanup_command` verification."
                )
                lease.due_at_monotonic = 0.0
                self.pending_resume_cleanup_ids.add(eid)
                self.runners.release_group_auto_leases(lease.units)
                continue

            pop_active_lease_and_advance_standby(self.table, eid)
            requeue_unsettled_item_to_front(self, eid, register_wave_entry=False)
        cleanup_orphan_eval_tmp_dirs(self.workflow.runtime_directory, preserved_live_ids)
        self.planner.reset_for_queue(tuple(self.table.fifo_queue))
        if self.readonly_manifest is not None:
            relock_shared_readonly_paths(self.workflow.session_directory, self.readonly_manifest)

    def on_enqueued(self, exploration_id: str) -> None:
        """Record deterministic arrival order when `exploration_id` enters `fifo_queue`."""
        self.planner.record_arrival(exploration_id)

    def on_item_released(
        self,
        exploration_id: str,
        *,
        requeued: bool = False,
        aborted_calibration_mode: str | None = None,
    ) -> None:
        """Reconcile wave tracking when `exploration_id` leaves `active_leases` or `fifo_queue`."""
        eid = exploration_id.strip()
        if requeued:
            self.planner.record_arrival(eid)
        else:
            self.planner.discard(eid)
        if eid == BASELINE_ID and aborted_calibration_mode:
            self.attempted_baseline_cal_rungs.discard(aborted_calibration_mode.strip().lower())

    def on_new_reference_condition_observed(
        self,
        measurements: Sequence[ExperimentMetricResult],
    ) -> None:
        """Trigger priority `#0` incremental reference re-calibration when a new reference condition appears."""
        notify_new_reference_condition_observed(self, measurements)

    def mark_aborted(self, exploration_id: str) -> None:
        """Signal any running 0-token evaluation on `exploration_id` to terminate immediately."""
        eid = exploration_id.strip()
        if not eid:
            return
        if eid in self.table.active_leases or self.runners.has_active_runners():
            self.aborted_eval_items.add(eid)
        self.planner.discard(eid)

    def clear_aborted(self, exploration_id: str) -> None:
        """Clear any stale abort flag for `exploration_id` before launching a fresh run."""
        self.aborted_eval_items.discard(exploration_id.strip())

    def increment_consecutive_crashes(self) -> int:
        """Increment and return the count of consecutive candidate crashes without a report."""
        self._consecutive_unknown_crashes += 1
        return self._consecutive_unknown_crashes

    def reset_consecutive_crashes(self) -> None:
        """Reset consecutive unknown-crash streak after any clean settlement."""
        self._consecutive_unknown_crashes = 0

    def update_resident_topology(
        self,
        unit_group: tuple[str, ...],
        result: DeterministicEvalResult,
    ) -> None:
        """Record or clear the resident topology key left warm on `unit_group` after a run."""
        group_label = ",".join(unit_group)
        if result.cleanup_ran or not result.settled_topology_key:
            cleared_topo = self.resident_topology_by_group.pop(group_label, None)
            self.planner.evict_stale_prechecks(
                cleared_topo=cleared_topo,
                still_resident=set(self.resident_topology_by_group.values()),
                cleanup_ran=result.cleanup_ran,
            )
        else:
            self.resident_topology_by_group[group_label] = result.settled_topology_key

    @asynccontextmanager
    async def authorized_shared_edit_scope(
        self,
        *,
        owner_id: str | None = None,
    ) -> AsyncGenerator[None]:
        """Acquire exclusive `shared/` write access, unlock read-only bits, and re-seal on exit."""
        async with authorized_shared_edit_scope(self, owner_id=owner_id):
            yield

    async def _apply_staged_commit_under_write_lock(
        self,
        *,
        contract: DeterministicEvalContract | None,
        staged_files: Sequence[StagedSharedFileUpdate],
        owner_id: str | None,
        clear: bool,
        allow_clear_fault: bool,
    ) -> tuple[ReadonlyIntegrityManifest | None, list[str]]:
        """Apply validated contract clear/update and staged files while holding `shared_rw_lock` write."""
        shared_root = (self.workflow.session_directory.resolve() / "shared").resolve()
        if clear:
            prior_manifest = self.readonly_manifest
            if prior_manifest is not None:
                await asyncio.to_thread(
                    unlock_shared_readonly_paths,
                    self.workflow.session_directory,
                    prior_manifest,
                )
            promoted = (
                (
                    await asyncio.to_thread(
                        apply_staged_shared_file_updates,
                        staged_files,
                        shared_root=shared_root,
                    )
                )[0]
                if staged_files
                else []
            )
            self.contract = None
            self.contract_owner = None
            self.readonly_manifest = None
            if allow_clear_fault:
                self.fault_reason = None
                self._consecutive_unknown_crashes = 0
            for eid, lease in list(self.table.active_leases.items()):
                if (
                    lease.owner == AUTO_EVAL_AGENT_NAME
                    and not lease.interrupted
                    and not (lease.pid is not None and is_pid_alive(lease.pid))
                ):
                    self.planner.discard(eid)
                    self.table.release_item_lease(eid, requeue=True)
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            self.shared_write_epoch += 1
            return None, promoted

        target_contract = contract if contract is not None else self.contract
        promoted, snapshots = (
            await asyncio.to_thread(
                apply_staged_shared_file_updates,
                staged_files,
                shared_root=shared_root,
            )
            if staged_files
            else ([], {})
        )
        try:
            manifest = (
                await seal_contract_for_active_writer(self, target_contract)
                if target_contract is not None
                else None
            )
        except BaseException:
            if snapshots:
                await asyncio.to_thread(restore_shared_files, snapshots, shared_root=shared_root)
            raise
        if contract is not None:
            self.contract = contract
            if owner_id is not None:
                self.contract_owner = owner_id
            if allow_clear_fault:
                self.fault_reason = None
            if self.fault_reason is None:
                self._consecutive_unknown_crashes = 0
            self.attempted_baseline_cal_rungs.clear()
            self.planner.reset_for_queue(tuple(self.table.fifo_queue))
        if manifest is not None:
            self.readonly_manifest = manifest
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            if self.shared_rw_lock.active_writers == 1:
                self.outer_write_sealed = True
        self.shared_write_epoch += 1
        return self.readonly_manifest, promoted

    def _wake_after_shared_commit(self, *, cleared: bool) -> None:
        if cleared:
            self.workflow.ensure_worker_pool_capacity()
            self.table.notify_queue()
            self.workflow.explorers.wake_all()
            return
        if self.contract is not None:
            self.ensure_wave_supervisor()
            self.workflow.ensure_worker_pool_capacity()
            self.table.notify_queue()
            self.workflow.explorers.wake_all()
            self.workflow.coordinator_wake_event.set()

    def _clear_deferred_commit_refs(self, task: asyncio.Task[None] | None = None) -> None:
        if task is not None and (
            self._pending_deferred_commit is None
            or self._pending_deferred_commit.task is not task
        ):
            return
        self._pending_deferred_commit = None

    def _resolve_self_deferred_epoch(
        self,
        clean_owner: str | None,
        expected_shared_epoch: int | None,
    ) -> int | None:
        if (
            expected_shared_epoch is not None
            and clean_owner is not None
            and self._last_deferred_epoch_advance
            == (clean_owner, expected_shared_epoch, self.shared_write_epoch)
        ):
            return self.shared_write_epoch
        return expected_shared_epoch

    async def _cancel_deferred_commit(self) -> _PendingDeferredCommit | None:
        """Cancel a queued deferred commit (or wait if already write-locked) and return its uncommitted payload."""
        pending = self._pending_deferred_commit
        if pending is None or pending.task is asyncio.current_task():
            return None
        task = pending.task
        if task.done():
            self._clear_deferred_commit_refs(task)
            return None
        if self.shared_rw_lock.is_write_task(task):
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
            self._clear_deferred_commit_refs(task)
            return None
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            if not task.cancelled():
                raise
        finally:
            self._clear_deferred_commit_refs(task)
        return pending if task.cancelled() else None

    async def _run_deferred_shared_commit(
        self,
        *,
        contract: DeterministicEvalContract | None,
        staged_files: tuple[StagedSharedFileUpdate, ...],
        owner_id: str | None,
        clear: bool,
        allow_clear_fault: bool,
        expected_shared_epoch: int | None,
        sync_outcome: list[SharedCommitResult | Exception] | None = None,
    ) -> None:
        """Queue directly on `shared_rw_lock` write access and apply snapshotted updates once drained."""
        current = asyncio.current_task()
        try:
            async with self.authorized_shared_edit_scope(owner_id=None):
                try:
                    self._check_concurrent_commit_guard(
                        allow_clear_fault=allow_clear_fault,
                        expected_shared_epoch=expected_shared_epoch,
                    )
                except ValueError as stale_err:
                    raise _SupersededDeferredCommit(str(stale_err)) from stale_err
                pre_epoch = self.shared_write_epoch
                manifest, promoted = await self._apply_staged_commit_under_write_lock(
                    contract=contract,
                    staged_files=staged_files,
                    owner_id=owner_id,
                    clear=clear,
                    allow_clear_fault=allow_clear_fault,
                )
                self._last_deferred_epoch_advance = (
                    (owner_id, pre_epoch, self.shared_write_epoch)
                    if owner_id is not None
                    else None
                )
            sealed = (
                len(manifest.entries) + len(manifest.workspace_entries)
                if manifest is not None
                else None
            )
            if sync_outcome is not None:
                sync_outcome.append(
                    SharedCommitResult(
                        deferred=False,
                        sealed_files=sealed,
                        promoted_files=tuple(promoted),
                        active_readers=0,
                        contract_active=self.contract is not None,
                    )
                )
            logger.info(
                "Applied deferred `shared/` cutover after active evaluations drained "
                "(clear={}, contract_updated={}, promoted_files={})",
                clear,
                contract is not None,
                promoted,
            )
            self._wake_after_shared_commit(cleared=clear)
        except _SupersededDeferredCommit as stale_err:
            logger.warning("Dropping superseded deferred `shared/` update: {}", stale_err)
            if sync_outcome is not None:
                sync_outcome.append(ValueError(str(stale_err)))
            self.table.notify_queue()
        except (ValueError, OSError) as apply_err:
            self.trip_eval_fault(
                f"Deferred `shared/` contract/file cutover failed after reader drain: {apply_err}"
            )
            if sync_outcome is not None:
                sync_outcome.append(apply_err)
        except asyncio.CancelledError:
            raise
        finally:
            self._clear_deferred_commit_refs(current)

    def _reject_conflicting_exclusive_writer(
        self,
        clean_owner: str | None,
        *,
        pending_task: asyncio.Task[None] | None = None,
    ) -> None:
        if self.shared_rw_lock.is_write_owner(clean_owner):
            return
        if pending_task is not None and not pending_task.done():
            has_other_writer = (
                self.shared_rw_lock.waiting_writers > 0
                if self.shared_rw_lock.is_write_task(pending_task)
                else (
                    self.shared_rw_lock.active_writers > 0
                    or self.shared_rw_lock.waiting_writers > 1
                )
            )
        else:
            has_other_writer = self.shared_rw_lock.has_writer_or_waiting
        if has_other_writer:
            raise ValueError(
                "Another exclusive `shared/` maintenance or repair turn currently holds or awaits "
                "the write lock; let it complete rather than retrying this update."
            )

    async def _apply_immediate_shared_commit(
        self,
        *,
        contract: DeterministicEvalContract | None,
        staged_files: tuple[StagedSharedFileUpdate, ...],
        clean_owner: str | None,
        clear: bool,
        allow_clear_fault: bool,
        expected_shared_epoch: int | None,
    ) -> SharedCommitResult:
        async with self.authorized_shared_edit_scope(owner_id=clean_owner):
            self._check_concurrent_commit_guard(
                allow_clear_fault=allow_clear_fault,
                expected_shared_epoch=expected_shared_epoch,
            )
            manifest, promoted = await self._apply_staged_commit_under_write_lock(
                contract=contract,
                staged_files=staged_files,
                owner_id=clean_owner,
                clear=clear,
                allow_clear_fault=allow_clear_fault,
            )
            self._last_deferred_epoch_advance = None
        sealed = (
            len(manifest.entries) + len(manifest.workspace_entries)
            if manifest is not None
            else None
        )
        self._wake_after_shared_commit(cleared=clear)
        return SharedCommitResult(
            deferred=False,
            sealed_files=sealed,
            promoted_files=tuple(promoted),
            active_readers=0,
            contract_active=self.contract is not None,
        )

    async def commit_shared_update(
        self,
        contract: DeterministicEvalContract | None = None,
        *,
        owner_id: str | None = None,
        shared_file_updates: Mapping[str, str] | None = None,
        clear: bool = False,
        allow_clear_fault: bool = True,
        expected_shared_epoch: int | None = None,
        allow_defer: bool = True,
    ) -> SharedCommitResult:
        """Validate upfront and apply immediately, or queue one managed background writer on `shared_rw_lock`.

        Purpose:
            Keep MCP calls (`complete_environment_study`, `register_evaluation_contract`) non-blocking
            while 0-token evaluations hold `shared_rw_lock` read locks, serializing admission,
            cancellation/coalescing, and dispatch under `_commit_dispatch_lock` without holding it
            while waiting for readers to drain.
        Callers:
            `ExperimenterAgent._commit_shared_contract_update` (`allow_defer=True`) and
            `ExperimenterMaintenanceController.run_deterministic_fault_repair` (`allow_defer=False`).
        """
        clean_owner = (owner_id or "").strip() or None
        if clear:
            contract = None
        fast_epoch = self._resolve_self_deferred_epoch(clean_owner, expected_shared_epoch)
        self._check_concurrent_commit_guard(
            allow_clear_fault=allow_clear_fault,
            expected_shared_epoch=fast_epoch,
        )
        if contract is not None:
            validate_contract_registration(contract, self.table.resource_units)
        staged_files: tuple[StagedSharedFileUpdate, ...] = (
            await asyncio.to_thread(
                prepare_shared_file_updates,
                shared_file_updates,
                session_directory=self.workflow.session_directory,
                shared_cache_root=self.workflow.shared_cache.root,
            )
            if shared_file_updates
            else ()
        )

        # Serialize admission, deferred-task cancellation/coalescing, and single-writer dispatch.
        # Blocking reader-drain waits (`allow_defer=False` with active readers) run after exit.
        block_for_drain = False
        async with self._commit_dispatch_lock:
            expected_shared_epoch = self._resolve_self_deferred_epoch(
                clean_owner, expected_shared_epoch
            )
            self._check_concurrent_commit_guard(
                allow_clear_fault=allow_clear_fault,
                expected_shared_epoch=expected_shared_epoch,
            )
            if allow_defer:
                pending = self._pending_deferred_commit
                has_live_deferred = pending is not None and not pending.task.done()
                if (
                    has_live_deferred
                    and pending is not None
                    and not (pending.owner is not None and pending.owner == clean_owner)
                    and not allow_clear_fault
                ):
                    owner_label = pending.owner or "another seat"
                    raise ValueError(
                        f"Another validated `shared/` update from `{owner_label}` is "
                        "already queued for reader drain; wait for it to settle before submitting another update."
                    )
                self._reject_conflicting_exclusive_writer(
                    clean_owner,
                    pending_task=pending.task if pending is not None else None,
                )

            cancelled = await self._cancel_deferred_commit()
            if cancelled is not None and clean_owner is not None and cancelled.owner == clean_owner:
                if cancelled.staged_files:
                    if staged_files:
                        merged_by_dst = {entry.dst: entry for entry in cancelled.staged_files}
                        for entry in staged_files:
                            merged_by_dst[entry.dst] = entry
                        staged_files = tuple(merged_by_dst.values())
                    else:
                        staged_files = cancelled.staged_files
                if not clear and contract is None:
                    if cancelled.clear:
                        clear = True
                    elif cancelled.contract is not None:
                        contract = cancelled.contract

            expected_shared_epoch = self._resolve_self_deferred_epoch(
                clean_owner, expected_shared_epoch
            )
            self._check_concurrent_commit_guard(
                allow_clear_fault=allow_clear_fault,
                expected_shared_epoch=expected_shared_epoch,
            )
            if allow_defer:
                self._reject_conflicting_exclusive_writer(clean_owner)

            can_apply_without_drain = self.shared_rw_lock.is_write_owner(clean_owner) or (
                self.shared_rw_lock.active_readers == 0
                and not self.shared_rw_lock.has_writer_or_waiting
            )
            if can_apply_without_drain:
                return await self._apply_immediate_shared_commit(
                    contract=contract,
                    staged_files=staged_files,
                    clean_owner=clean_owner,
                    clear=clear,
                    allow_clear_fault=allow_clear_fault,
                    expected_shared_epoch=expected_shared_epoch,
                )
            if not allow_defer:
                block_for_drain = True
            else:
                sync_outcome: list[SharedCommitResult | Exception] = []
                coro = self._run_deferred_shared_commit(
                    contract=contract,
                    staged_files=staged_files,
                    owner_id=clean_owner,
                    clear=clear,
                    allow_clear_fault=allow_clear_fault,
                    expected_shared_epoch=expected_shared_epoch,
                    sync_outcome=sync_outcome,
                )
                task = (
                    self.workflow.spawn_pool_worker_task(coro)
                    if self.workflow.active_pool_workspace_id is not None
                    else asyncio.create_task(coro)
                )
                self._pending_deferred_commit = _PendingDeferredCommit(
                    task=task,
                    owner=clean_owner,
                    contract=None if clear else contract,
                    staged_files=staged_files,
                    clear=clear,
                )
                # Yield one tick so the task enters `shared_rw_lock.acquire_write()` immediately
                # and activates writer-preference draining before releasing `_commit_dispatch_lock`.
                await asyncio.sleep(0)
                if task.done():
                    self._clear_deferred_commit_refs(task)
                    if sync_outcome:
                        outcome = sync_outcome[0]
                        if isinstance(outcome, Exception):
                            raise outcome
                        return outcome
                    if task.cancelled():
                        self._check_concurrent_commit_guard(
                            allow_clear_fault=allow_clear_fault,
                            expected_shared_epoch=expected_shared_epoch,
                        )
                        raise ValueError(
                            "Queued `shared/` update was superseded before applying; inspect the latest `shared/` state."
                        )
                    elif (exc := task.exception()) is not None:
                        raise exc
                self.table.notify_queue()
                return SharedCommitResult(
                    deferred=True,
                    sealed_files=None,
                    promoted_files=tuple(entry.rel_path for entry in staged_files),
                    active_readers=self.shared_rw_lock.active_readers,
                    contract_active=not clear
                    and (contract is not None or self.contract is not None),
                )

        assert block_for_drain
        return await self._apply_immediate_shared_commit(
            contract=contract,
            staged_files=staged_files,
            clean_owner=clean_owner,
            clear=clear,
            allow_clear_fault=allow_clear_fault,
            expected_shared_epoch=expected_shared_epoch,
        )

    def ensure_wave_supervisor(self) -> None:
        """Start the 0-token wave supervisor and any across-pause preserved PID runners."""
        self.runners.ensure_supervisor_and_runners()

    def stop_wave_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Cancel background wave supervisor, deferred commit, and unit-group runner tasks on teardown."""
        handles = list(self.runners.stop_all_tasks())
        pending = self._pending_deferred_commit
        if pending is not None and not pending.task.done():
            pending.task.cancel()
            handles.append(pending.task)
        self._clear_deferred_commit_refs()
        self._last_deferred_epoch_advance = None
        return tuple(handles)

    async def drain_settlements(self) -> None:
        """Await any in-flight asynchronous single-node report commits before workflow exit."""
        await self.runners.drain_settlements()

    async def execute_inline_fast_screen(
        self,
        exploration_id: str,
        *,
        explorer_name: str,
        evaluation_mode: EvaluationMode = "screen",
        required_units: int = 1,
        rounds_used_after: int = 1,
        max_rounds_in_turn: int = 4,
    ) -> dict[str, object] | None:
        """Execute a non-exclusive `t_rung <= 300s` read-only ladder screen in-process for `Explorer`."""
        return await execute_inline_fast_screen(
            self,
            exploration_id,
            explorer_name=explorer_name,
            evaluation_mode=evaluation_mode,
            required_units=required_units,
            rounds_used_after=rounds_used_after,
            max_rounds_in_turn=max_rounds_in_turn,
        )

    def quarantine_dirty_lease(
        self,
        exploration_id: str,
        *,
        reason: str,
        cleanup_detail: str,
        rendered_cleanup: str = "",
    ) -> None:
        """Retain `exploration_id`'s active lease as `interrupted=True` so dirty units stay out of `free_units()`."""
        eid = exploration_id.strip()
        lease = self.table.active_leases.get(eid)
        if lease is None:
            return
        unit_group = lease.units
        local_alive = is_pid_alive(lease.pid)
        if not local_alive:
            lease.pid = None
        if rendered_cleanup:
            lease.cleanup_command = rendered_cleanup
        elif (
            self.contract is not None
            and self.contract.cleanup_command
            and not lease.cleanup_command
        ):
            lease.cleanup_command = render_lease_cleanup_for_item(
                self, eid, lease, self.contract.cleanup_command
            )
        detail = cleanup_detail.strip() or "cleanup_command failed"
        failure_detail = (
            f"cleanup_incomplete ({reason}): local_pid_dead={not local_alive}, {detail}"
        )
        already_interrupted = lease.interrupted
        lease.owner = AUTO_EVAL_AGENT_NAME
        lease.is_inline_fast_screen = False
        lease.co_lease_standby = False
        lease.interrupted = True
        lease.last_cleanup_status = failure_detail
        lease.due_at_monotonic = 0.0
        self.runners.release_group_auto_leases(unit_group)
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        if not already_interrupted:
            publish_runtime_hook_alert(
                self.workflow,
                f"Experiment lease #{eid} (units={list(unit_group)}) retained as interrupted after "
                f"incomplete cleanup: {failure_detail}",
            )
        self.table.notify_queue()

    def trip_eval_fault(self, reason: str) -> None:
        """Latch `fault_reason`, persist checkpoint & states, alert Watchdog/Coordinator, and wake Experimenter."""
        cleaned = " ".join(reason.split())
        logger.warning("Deterministic evaluator escalated to Experimenter LLM: {}", cleaned)
        self.fault_reason = cleaned
        pending = self._pending_deferred_commit
        if (
            pending is not None
            and not pending.task.done()
            and pending.task is not asyncio.current_task()
            and not self.shared_rw_lock.is_write_task(pending.task)
        ):
            pending.task.cancel()
        self._last_deferred_epoch_advance = None
        self.shared_write_epoch += 1
        self.table.maintenance.preempt_concurrent_maintenance(
            reason=f"Deterministic evaluation fault triggered (`{cleaned}`); dedicated fault repair takes precedence."
        )
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        self.workflow.ensure_worker_pool_capacity()
        safe_reason = cleaned[:180].replace("(", "[").replace(")", "]")
        publish_runtime_hook_alert(
            self.workflow,
            f"deterministic_eval_fault(reason={safe_reason})",
        )
        if self.workflow.is_resident_coordinator_enabled():
            self.workflow.emit_coordinator_event(
                kind=(
                    "intent_notice"
                    if self.workflow.watchdog_sidecar_running
                    else "escalation_request"
                ),
                source="deterministic_scheduler",
                summary=f"Deterministic evaluator fell back to fault state: {cleaned}",
                coalesce_key="deterministic_eval_fault",
                relay_to_team=False,
            )
        self.table.notify_queue()
