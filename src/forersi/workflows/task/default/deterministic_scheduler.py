# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner 0-token deterministic wave scheduler, `shared/` read-write guard, and inline screen.

Owns the 0-token deterministic execution plane composed on `ExperimentLeaseTable.deterministic`:
`DeterministicEvalContract`, `ReadonlyIntegrityManifest`, `_SharedHarnessRWLock` (serializing
authorized `Experimenter` `shared/` edits against concurrent wave and inline evaluations),
off-lease batch pre-checks with per-topology cache isolation, affinity wave replanning over
`ExperimentLeaseTable.active_leases`, `#0` fast-screen reference auto-calibration, and
non-exclusive `<= 60s` in-process `Explorer` fast-screen runs:

    register_contract --> seal ReadonlyIntegrityManifest under _SharedHarnessRWLock write lock
        --> dispatch_deterministic_waves (off-lease parallel pre-check; instant bounce on invalid)
            --> co-lease onto parallel unit groups & order_wave_candidates_by_affinity
                --> _run_unit_group_wave (read-locked 0-token subprocess; <5ms unit release)
                    +-- [settled / crashed] --> replan unstarted group leases + async report commit
                    +-- [candidate_bounced] --> keep warm service + replan unstarted group leases
                    +-- [tamper / infra]    --> trip fault_reason & wake Experimenter LLM repair
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import time
from collections import deque
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    DETERMINISTIC_EVAL_LOG_RELPATH,
    MAX_AFFINITY_BYPASS_COUNT,
    MAX_INLINE_FAST_SCREEN_SECONDS,
    CandidatePrecheckOutcome,
    DeterministicEvalContract,
    DeterministicEvalResult,
    PlannedWaveRun,
    ReadonlyIntegrityManifest,
    WaveCandidateDescriptor,
    cleanup_orphan_eval_tmp_dirs,
    execute_deterministic_evaluation,
    order_wave_candidates_by_affinity,
    relock_shared_readonly_paths,
    render_contract_cleanup_command,
    run_candidate_wave_precheck,
    seal_readonly_integrity_manifest,
    unlock_shared_readonly_paths,
    validate_contract_env_references,
)
from forersi.workflow_runtimes.evaluation.metrics import (
    ComparisonKey,
    comparison_key,
    compute_ancestors_map,
    format_recorded_measurement_comparisons,
    resolve_parent_metric_anchors,
    select_item_key_measurement,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    ParentMetricValue,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks
from forersi.workflow_runtimes.monitoring.activity_log import ActivityRecord, append_activity_record

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EXPLORERS_WORKGROUP_NAME,
    DeterministicSchedulerCheckpoint,
    EvaluationMode,
    is_canonical_evaluation_mode,
)
from .experiment_timing import (
    calibrate_experiment_duration_estimate,
    pop_active_lease_and_advance_standby,
)
from .lease_teardown import (
    find_units_requiring_cleanup_command,
    is_pid_alive,
    resolve_cleanup_item_paths,
    run_lease_cleanup_command,
)
from .promotion_hooks import publish_runtime_hook_alert
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "DeterministicEvalScheduler",
    "is_deterministic_lease",
]

_ARTIFACTS_DIR_NAME = "artifacts"
_MAX_CO_LEASE_STANDBY_PER_GROUP = 1
_SSH_TRANSPORT_MAX_RETRIES = 2
_SSH_TRANSPORT_BACKOFF_SECONDS: tuple[float, ...] = (3.0, 8.0)
_SSH_TRANSPORT_FAULT_SIGNATURES: tuple[str, ...] = (
    "exited with code 255",
    "connection closed by remote host",
    "connection reset by peer",
    "broken pipe",
    "kex_exchange_identification",
    "ssh_exchange_identification",
    "client_loop: send disconnect",
    "connection timed out",
)


def _is_transient_ssh_transport_fault(result: DeterministicEvalResult) -> bool:
    """Return `True` when a deterministic run failed with a clean transient SSH/transport disconnect."""
    if result.kind != "infra_fault" or not result.cleanup_ok:
        return False
    if result.exit_code == 255:
        return True
    reason_low = (result.reason or "").lower()
    return any(sig in reason_low for sig in _SSH_TRANSPORT_FAULT_SIGNATURES)


@dataclass(slots=True)
class _QueuedWaveEntry:
    """Arrival order, anti-starvation count, and `(fingerprint, resident_topology)` pre-check cache."""

    arrival_order: int
    affinity_bypasses: int = 0
    bypassed_by: set[str] = field(default_factory=set)
    precheck_cache: dict[tuple[str, str], CandidatePrecheckOutcome] = field(default_factory=dict)


class _SharedHarnessRWLock:
    """Cancellation-safe owner-reentrant async RW lock serializing `shared/` edits vs 0-token runs."""

    def __init__(self) -> None:
        self._readers: int = 0
        self._active_writers: int = 0
        self._waiting_writers: int = 0
        self._write_owner: str | None = None
        self._anon_seq: int = 0
        self._read_waiters: deque[asyncio.Future[None]] = deque()
        self._write_waiters: deque[asyncio.Future[None]] = deque()

    @property
    def has_writer_or_waiting(self) -> bool:
        return self._active_writers > 0 or self._waiting_writers > 0

    @property
    def active_writers(self) -> int:
        return self._active_writers

    async def acquire_read(self) -> None:
        loop = asyncio.get_running_loop()
        while self._active_writers > 0 or self._waiting_writers > 0:
            fut: asyncio.Future[None] = loop.create_future()
            self._read_waiters.append(fut)
            try:
                await fut
            finally:
                with suppress(ValueError):
                    self._read_waiters.remove(fut)
        self._readers += 1

    def release_read(self) -> None:
        self._readers = max(0, self._readers - 1)
        self._wake()

    async def acquire_write(self, owner_id: str | None = None) -> bool:
        """Acquire shared-maintenance write access for `owner_id`; returns `True` on outermost entry."""
        clean_owner = (owner_id or "").strip()
        if not clean_owner:
            self._anon_seq += 1
            clean_owner = f"_anon_writer_{self._anon_seq}"
        if self._active_writers > 0 and self._write_owner == clean_owner:
            self._active_writers += 1
            return False
        loop = asyncio.get_running_loop()
        self._waiting_writers += 1
        acquired = False
        try:
            while self._active_writers > 0 or self._readers > 0:
                fut: asyncio.Future[None] = loop.create_future()
                self._write_waiters.append(fut)
                try:
                    await fut
                finally:
                    with suppress(ValueError):
                        self._write_waiters.remove(fut)
            self._write_owner = clean_owner
            self._active_writers = 1
            acquired = True
            return True
        finally:
            self._waiting_writers = max(0, self._waiting_writers - 1)
            if not acquired:
                self._wake()

    def release_write(self) -> bool:
        """Release write access; returns `True` when outermost `1 -> 0` writer exits."""
        self._active_writers = max(0, self._active_writers - 1)
        is_outermost = self._active_writers == 0
        if is_outermost:
            self._write_owner = None
            self._wake()
        return is_outermost

    def _wake(self) -> None:
        if self._active_writers > 0:
            return
        if self._write_waiters:
            if self._readers == 0:
                while self._write_waiters:
                    w = self._write_waiters.popleft()
                    if not w.done():
                        w.set_result(None)
                        return
            return
        while self._read_waiters:
            r = self._read_waiters.popleft()
            if not r.done():
                r.set_result(None)


def is_deterministic_lease(lease: ActiveExperimentLease) -> bool:
    """Return `True` when `lease` is owned by 0-token wave execution or inline fast-screen."""
    return bool(lease.is_inline_fast_screen or (lease.owner or "").strip() == AUTO_EVAL_AGENT_NAME)


def _precheck_uses_resident_topology(contract: DeterministicEvalContract) -> bool:
    """Return `True` when `contract.precheck_command` reads `{resident_topology}` or `FRSI_RESIDENT_TOPOLOGY`."""
    cmd = contract.precheck_command or ""
    return "{resident_topology}" in cmd or "FRSI_RESIDENT_TOPOLOGY" in cmd


class DeterministicEvalScheduler:
    """Single owner of 0-token evaluation contracts, `shared/` RW sealing, waves, and inline screen."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self.contract: DeterministicEvalContract | None = None
        self.contract_owner: str | None = None
        self.readonly_manifest: ReadonlyIntegrityManifest | None = None
        self.fault_reason: str | None = None
        self.resident_topology_by_group: dict[str, str] = {}
        self._consecutive_unknown_crashes: int = 0
        self._wave_supervisor_task: asyncio.Task[None] | None = None
        self._wave_runners: dict[tuple[str, ...], asyncio.Task[None]] = {}
        self._wave_entries: dict[str, _QueuedWaveEntry] = {}
        self._wave_arrival_counter: int = 0
        self._aborted_eval_items: set[str] = set()
        self._pending_resume_cleanup_ids: set[str] = set()
        self._attempted_baseline_cal_rungs: set[str] = set()
        self._settlement_tasks: set[asyncio.Task[None]] = set()
        self._settlement_tasks_by_id: dict[str, asyncio.Task[None]] = {}
        self._shared_rw_lock: _SharedHarnessRWLock = _SharedHarnessRWLock()
        self._wave_dispatch_lock: asyncio.Lock = asyncio.Lock()

    @property
    def workflow(self) -> TaskDefaultWorkflow:
        return self.table.workflow

    # ------------------------------------------------------------------
    # Read-only eligibility queries and checkpoint serialization
    # ------------------------------------------------------------------

    def is_pending_resume_cleanup(self, exploration_id: str) -> bool:
        """Return `True` while `exploration_id` awaits 0-token `reconcile_pending_resume_cleanups`."""
        return exploration_id.strip() in self._pending_resume_cleanup_ids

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
        total_units = max(1, len(self.table.resource_units))
        return int(item.required_units or 1) <= total_units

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
        needed = int(item.required_units or 1)
        dirty_units = {
            u
            for other in self.table.active_leases.values()
            if other.interrupted
            for u in other.units
        }
        return (total_units - len(dirty_units)) >= max(1, needed)

    def estimated_fast_screen_seconds(
        self,
        evaluation_mode: EvaluationMode = "screen",
        *,
        explorer_expected_seconds: int | None = None,
        target_scopes: Sequence[str | None] = (),
        topology_key: str | None = None,
    ) -> float | None:
        """Return empirical 4D-bucket rung median, explicit candidate duration, or `declared_seconds`."""
        if (
            self.contract is None
            or self.contract.is_canonical_mode(evaluation_mode)
            or not self.contract.command_for(evaluation_mode)
        ):
            return None
        rung = self.contract.resolve_rung(evaluation_mode)
        eff_scopes = tuple(target_scopes) if target_scopes else ((rung.scope,) if rung else ())
        pool_items = self.workflow.exploration_pool.list()
        calibrated, has_screen_history = calibrate_experiment_duration_estimate(
            pool_items,
            evaluation_mode,
            explorer_expected_seconds=explorer_expected_seconds,
            target_scopes=eff_scopes,
            topology_key=topology_key,
        )
        if has_screen_history:
            return float(calibrated)
        if explorer_expected_seconds is not None and int(explorer_expected_seconds) > 0:
            return float(explorer_expected_seconds)
        return self.contract.declared_seconds_for(evaluation_mode)

    def can_run_inline_fast_screen(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "screen",
        required_units: int = 1,
    ) -> bool:
        """Return `True` when non-exclusive `t_rung <= 60s` ladder rung can execute in-process."""
        eid = exploration_id.strip()
        if (
            eid == BASELINE_ID
            or self._shared_rw_lock.has_writer_or_waiting
            or self.contract is None
            or self.contract.is_canonical_mode(evaluation_mode)
            or not self.can_evaluate(eid, evaluation_mode=evaluation_mode)
        ):
            return False
        if self.contract.exclusive_service:
            return False
        exp_dur: int | None = None
        item_scopes: tuple[str | None, ...] = ()
        item_topo: str | None = None
        with suppress(FileNotFoundError):
            cand_item = self.workflow.exploration_pool.get(eid)
            exp_dur = cand_item.expected_duration_seconds
            item_scopes = tuple(tm.scope for tm in cand_item.target_metrics if tm.scope)
            item_topo = cand_item.topology_key
        screen_sec = self.estimated_fast_screen_seconds(
            evaluation_mode,
            explorer_expected_seconds=exp_dur,
            target_scopes=item_scopes,
            topology_key=item_topo,
        )
        if screen_sec is None or screen_sec > MAX_INLINE_FAST_SCREEN_SECONDS:
            return False
        needed = max(1, min(int(required_units or 1), max(1, len(self.table.resource_units))))
        free_now = self.table.free_units()
        if len(free_now) < needed:
            return False
        higher_priority_units = 0
        for qid in self.table.ordered_queued_ids(exclude_deferred=True):
            if qid == eid:
                continue
            with suppress(FileNotFoundError):
                q_item = self.workflow.exploration_pool.get(qid)
                if self.table.queue_priority_tier(qid, q_item) < 2:
                    higher_priority_units += max(1, int(q_item.required_units or 1))
        return (len(free_now) - needed) >= higher_priority_units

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
    # Contract lifecycle, `shared/` RW lock, queue hooks, and wave dispatch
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
        self._wave_entries.clear()
        self._pending_resume_cleanup_ids.clear()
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
                rendered_cleanup = self._render_lease_cleanup_for_item(eid, lease, raw_cleanup)
                lease.pid = None
                lease.owner = AUTO_EVAL_AGENT_NAME
                lease.is_inline_fast_screen = False
                lease.co_lease_standby = False
                lease.cleanup_command = rendered_cleanup
                lease.interrupted = True
                lease.last_cleanup_status = (
                    "cleanup_pending (resume_offline_exited_lease): local PID exited while "
                    "session was paused; awaiting `cleanup_command` verification."
                )
                lease.due_at_monotonic = 0.0
                self._pending_resume_cleanup_ids.add(eid)
                self._release_wave_standby_leases(lease.units)
                continue

            pop_active_lease_and_advance_standby(self.table, eid)
            self._requeue_unsettled_item_to_front(eid, register_wave_entry=False)
        cleanup_orphan_eval_tmp_dirs(self.workflow.runtime_directory, preserved_live_ids)
        for qid in self.table.fifo_queue:
            self._ensure_wave_entry(qid)
        if self.readonly_manifest is not None:
            relock_shared_readonly_paths(self.workflow.session_directory, self.readonly_manifest)

    def on_enqueued(self, exploration_id: str) -> None:
        """Record deterministic arrival order when `exploration_id` enters `fifo_queue`."""
        self._ensure_wave_entry(exploration_id)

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
            self._ensure_wave_entry(eid)
        else:
            self._wave_entries.pop(eid, None)
        if eid == BASELINE_ID and aborted_calibration_mode:
            self._attempted_baseline_cal_rungs.discard(aborted_calibration_mode.strip().lower())

    def mark_aborted(self, exploration_id: str) -> None:
        """Signal any running 0-token evaluation on `exploration_id` to terminate immediately."""
        eid = exploration_id.strip()
        if not eid:
            return
        if eid in self.table.active_leases or bool(self._wave_runners):
            self._aborted_eval_items.add(eid)
        self._wave_entries.pop(eid, None)

    @asynccontextmanager
    async def authorized_shared_edit_scope(
        self,
        *,
        owner_id: str | None = None,
    ) -> AsyncGenerator[None]:
        """Acquire owner-bound exclusive `shared/` write access, unlock read-only bits, and re-seal on exit."""
        outermost_entry = await self._shared_rw_lock.acquire_write(owner_id)
        if outermost_entry and self.readonly_manifest is not None:
            await asyncio.to_thread(
                unlock_shared_readonly_paths,
                self.workflow.session_directory,
                self.readonly_manifest,
            )
        try:
            yield
        finally:
            if self._shared_rw_lock.active_writers == 1 and self.contract is not None:
                try:
                    manifest = await asyncio.to_thread(
                        seal_readonly_integrity_manifest,
                        self.workflow.session_directory,
                        self.contract,
                    )
                    self.readonly_manifest = manifest
                    self.workflow.save_checkpoint()
                except ValueError as seal_err:
                    self._trip_eval_fault(
                        f"Failed to re-seal read-only evaluation paths after maintenance: {seal_err}"
                    )
            is_outermost_exit = self._shared_rw_lock.release_write()
            if is_outermost_exit:
                self.ensure_wave_supervisor()
                self.table.notify_queue()

    async def register_contract(
        self,
        contract: DeterministicEvalContract,
        *,
        owner_id: str | None = None,
    ) -> ReadonlyIntegrityManifest:
        """Validate contract env refs and remote cleanup rules, seal read-only paths, and arm waves."""
        commands = [
            cmd for cmd in contract.all_commands() if cmd and cmd != contract.precheck_command
        ]
        remote_units = find_units_requiring_cleanup_command(
            self.table.resource_units.keys(),
            self.table.resource_units,
            experiment_commands=commands,
        )
        registration_errors = validate_contract_env_references(
            contract,
            allowed_env_vars=os.environ,
        )
        if remote_units and not contract.cleanup_command:
            registration_errors.append(
                f"Remote or off-box evaluation unit(s) {remote_units} require a non-empty "
                "`cleanup_command` in `evaluation_contract` so timeouts, kicks, or early stops "
                "reclaim remote compute cleanly."
            )
        if registration_errors:
            raise ValueError(
                registration_errors[0]
                if len(registration_errors) == 1
                else "Multiple `evaluation_contract` validation errors:\n- "
                + "\n- ".join(registration_errors)
            )
        clean_owner = (owner_id or "").strip() or None
        async with self.authorized_shared_edit_scope(owner_id=clean_owner):
            manifest = await asyncio.to_thread(
                seal_readonly_integrity_manifest,
                self.workflow.session_directory,
                contract,
            )
            if self._shared_rw_lock.active_writers > 1:
                await asyncio.to_thread(
                    unlock_shared_readonly_paths,
                    self.workflow.session_directory,
                    manifest,
                )
            self.contract = contract
            if clean_owner is not None:
                self.contract_owner = clean_owner
            self.readonly_manifest = manifest
            self.fault_reason = None
            self._consecutive_unknown_crashes = 0
            self._attempted_baseline_cal_rungs.clear()
            self._wave_entries.clear()
            for qid in self.table.fifo_queue:
                self._ensure_wave_entry(qid)
            self.workflow.save_checkpoint()
        self.ensure_wave_supervisor()
        self.workflow.ensure_worker_pool_capacity()
        self.table.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.coordinator_wake_event.set()
        assert self.readonly_manifest is not None
        return self.readonly_manifest

    async def clear_contract(self, *, owner_id: str | None = None) -> None:
        """Disarm 0-token deterministic execution and restore `Experimenter` LLM measurement turns."""
        async with self.authorized_shared_edit_scope(owner_id=owner_id):
            prior_manifest = self.readonly_manifest
            self.contract = None
            self.contract_owner = None
            self.readonly_manifest = None
            self.fault_reason = None
            self._consecutive_unknown_crashes = 0
            if prior_manifest is not None:
                await asyncio.to_thread(
                    unlock_shared_readonly_paths,
                    self.workflow.session_directory,
                    prior_manifest,
                )
            self.workflow.save_checkpoint()
        self.workflow.ensure_worker_pool_capacity()
        self.table.notify_queue()
        self.workflow.explorers.wake_all()

    def stop_wave_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Cancel background wave supervisor and unit-group runner tasks on pool teardown."""
        handles: list[asyncio.Task[None]] = []
        if self._wave_supervisor_task is not None and not self._wave_supervisor_task.done():
            self._wave_supervisor_task.cancel()
            handles.append(self._wave_supervisor_task)
        self._wave_supervisor_task = None
        for runner in tuple(self._wave_runners.values()):
            if not runner.done():
                runner.cancel()
                handles.append(runner)
        self._wave_runners.clear()
        return tuple(handles)

    async def drain_settlements(self) -> None:
        """Await any in-flight asynchronous single-node report commits before workflow exit."""
        if pending := [t for t in tuple(self._settlement_tasks) if not t.done()]:
            await asyncio.gather(*pending, return_exceptions=True)
        self._settlement_tasks.clear()
        self._settlement_tasks_by_id.clear()

    async def reconcile_pending_resume_cleanups(self) -> None:
        """Verify `cleanup_command` on offline-exited leases before freeing units on `forersi resume`."""
        if not self._pending_resume_cleanup_ids:
            return
        for eid in list(self._pending_resume_cleanup_ids):
            lease = self.table.active_leases.get(eid)
            if lease is None or not lease.cleanup_command:
                self._pending_resume_cleanup_ids.discard(eid)
                continue
            try:
                cleanup_item_dir, cleanup_ws_path, cleanup_parent_ws = resolve_cleanup_item_paths(
                    self.workflow.exploration_pool, eid
                )
                resolved_rung = (
                    self.contract.resolve_rung(lease.evaluation_mode)
                    if self.contract is not None
                    else None
                )
                ok, summary, _ = await run_lease_cleanup_command(
                    self.workflow.session_directory,
                    self.workflow.runtime_directory,
                    eid,
                    lease.cleanup_command,
                    reason="resume_offline_exited_lease",
                    leased_units=lease.units,
                    shared_directory=self.workflow.shared_directory,
                    item_directory=cleanup_item_dir,
                    workspace_path=cleanup_ws_path,
                    parent_workspace_path=cleanup_parent_ws,
                    resident_topology=self.resident_topology_by_group.get(",".join(lease.units)),
                    evaluation_mode=lease.evaluation_mode,
                    rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                    evaluation_scope=(
                        self.contract.scope_for(lease.evaluation_mode)
                        if self.contract is not None
                        else None
                    ),
                    execution_mode=lease.execution_mode,
                    topology_key=lease.topology_key,
                    milestone_file=(
                        self.contract.milestone_file if self.contract is not None else None
                    ),
                )
                if ok:
                    pop_active_lease_and_advance_standby(self.table, eid)
                    self._requeue_unsettled_item_to_front(eid)
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                else:
                    self._quarantine_dirty_lease(
                        eid,
                        reason="resume_offline_exited_lease",
                        cleanup_detail=summary,
                        rendered_cleanup=lease.cleanup_command,
                    )
                    self._trip_eval_fault(
                        f"Offline-exited evaluation lease `#{eid}` cleanup failed on resume: {summary}"
                    )
            finally:
                self._pending_resume_cleanup_ids.discard(eid)
                self.table.notify_queue()

    def ensure_wave_supervisor(self) -> None:
        """Start the 0-token wave supervisor and any across-pause preserved PID runners."""
        if self.workflow.should_stop_execution() or (
            not self._pending_resume_cleanup_ids
            and (self.contract is None or self.fault_reason is not None)
        ):
            return
        with suppress(RuntimeError):
            asyncio.get_running_loop()
            spawn = (
                self.workflow.spawn_pool_worker_task
                if self.workflow.active_pool_workspace_id is not None
                else asyncio.create_task
            )
            if self._wave_supervisor_task is None or self._wave_supervisor_task.done():
                self._wave_supervisor_task = spawn(self._run_wave_supervisor())
            for lease in list(self.table.active_leases.values()):
                if (
                    lease.owner == AUTO_EVAL_AGENT_NAME
                    and not lease.interrupted
                    and not lease.co_lease_standby
                    and lease.units
                ):
                    existing = self._wave_runners.get(lease.units)
                    if existing is None or existing.done():
                        self._wave_runners[lease.units] = spawn(
                            self._run_unit_group_wave(lease.units)
                        )

    def pending_baseline_calibration_rungs(self) -> tuple[str, ...]:
        """Return non-canonical ladder rungs needing priority `#0` reference calibration after `#0` settled."""
        contract = self.contract
        if contract is None or self.fault_reason is not None:
            return ()
        if BASELINE_ID in self.table.active_leases:
            return ()
        try:
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return ()
        if base_item.status != "mature":
            return ()
        if not any(m.status == "valid" and m.value is not None for m in base_item.measurements):
            return ()

        cal_rungs = contract.calibration_rungs_for_baseline()
        if not cal_rungs:
            return ()

        base_covered_pairs = {
            (m.condition, m.metric)
            for m in base_item.measurements
            if m.status in ("valid", "reference") and m.value is not None
        }
        base_covered_rungs = {
            (m.rung_id or "").strip().lower()
            for m in base_item.measurements
            if m.status == "reference" and m.value is not None and (m.rung_id or "").strip()
        }
        pool_items = self.workflow.exploration_pool.list()
        missing_rungs_from_candidates: set[str] = set()
        has_any_missing_ref = False
        for cand in pool_items:
            if cand.exploration_id == BASELINE_ID or cand.status == "rejected":
                continue
            for row in (
                *cand.measurements,
                *(m for st in cand.prior_stage_evaluations for m in st.measurements),
            ):
                if (
                    row.status == "reference"
                    and row.value is not None
                    and (row.condition, row.metric) not in base_covered_pairs
                ):
                    has_any_missing_ref = True
                    if row.rung_id and row.rung_id.strip():
                        missing_rungs_from_candidates.add(row.rung_id.strip().lower())

        pending: list[str] = []
        for rung in cal_rungs:
            key = rung.rung_id.lower()
            if key in self._attempted_baseline_cal_rungs:
                continue
            if key in missing_rungs_from_candidates or (
                key not in base_covered_rungs
                and (
                    not any(m.status == "reference" for m in base_item.measurements)
                    or has_any_missing_ref
                )
            ):
                pending.append(rung.rung_id)
        return tuple(pending)

    def on_new_reference_condition_observed(
        self,
        measurements: Sequence[ExperimentMetricResult],
    ) -> None:
        """Trigger priority `#0` incremental reference re-calibration when a new reference condition appears."""
        if self.contract is None or self.fault_reason is not None:
            return
        try:
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return
        if not any(m.status == "valid" and m.value is not None for m in base_item.measurements):
            return
        base_covered = {
            (m.condition, m.metric)
            for m in base_item.measurements
            if m.status in ("valid", "reference") and m.value is not None
        }
        missing_rows = [
            m
            for m in measurements
            if m.status == "reference"
            and m.value is not None
            and (m.condition, m.metric) not in base_covered
        ]
        if not missing_rows:
            return
        for row in missing_rows:
            if row.rung_id and row.rung_id.strip():
                self._attempted_baseline_cal_rungs.discard(row.rung_id.strip().lower())
            else:
                for rung in self.contract.calibration_rungs_for_baseline():
                    self._attempted_baseline_cal_rungs.discard(rung.rung_id.lower())
        self.ensure_wave_supervisor()
        self.table.notify_queue()

    async def dispatch_deterministic_waves(self) -> None:
        """Pre-check queued batches off-lease, pack parallel unit groups, and co-lease affinity waves."""
        async with self._wave_dispatch_lock:
            for finished_grp in [
                grp for grp, task in list(self._wave_runners.items()) if task.done()
            ]:
                self._wave_runners.pop(finished_grp, None)

            contract = self.contract
            if (
                contract is None
                or self.fault_reason is not None
                or self._shared_rw_lock.has_writer_or_waiting
                or not (self.table.runbook_ready or self.workflow.runbook_path.is_file())
            ):
                return

            # Priority 0: incremental `#0` reference calibration when `#0` is already settled/mature
            # and a new non-canonical rung or candidate reference condition needs aligned `#0` parity.
            pending_cal_rungs = self.pending_baseline_calibration_rungs()
            if pending_cal_rungs and BASELINE_ID not in self.table.active_leases:
                next_cal_rung = pending_cal_rungs[0]
                with suppress(FileNotFoundError):
                    base_item = self.workflow.exploration_pool.get(BASELINE_ID)
                    total_u = max(1, len(self.table.resource_units))
                    needed_u = max(1, min(int(base_item.required_units or 1), total_u))
                    free_u = list(self.table.free_units())
                    cal_group: tuple[str, ...] | None = None
                    if len(free_u) >= needed_u:
                        cal_group = tuple(free_u[:needed_u])
                    else:
                        cal_group = next(
                            (
                                grp
                                for grp, task in self._wave_runners.items()
                                if not task.done() and len(grp) == needed_u
                            ),
                            None,
                        )
                    if cal_group is not None:
                        prev_queued_mode = self.table.queued_modes.get(BASELINE_ID)
                        self.table.queued_modes[BASELINE_ID] = next_cal_rung
                        try:
                            self.table.claim_units(
                                BASELINE_ID,
                                owner=AUTO_EVAL_AGENT_NAME,
                                resource_ids=list(cal_group),
                                note=f"0-token #0 ladder calibration ({next_cal_rung})",
                                allow_mature_baseline_calibration=True,
                            )
                        except ValueError:
                            if prev_queued_mode is None:
                                self.table.queued_modes.pop(BASELINE_ID, None)
                            else:
                                self.table.queued_modes[BASELINE_ID] = prev_queued_mode
                        else:
                            self._attempted_baseline_cal_rungs.add(next_cal_rung.lower())
                            self._replan_unit_group_wave_order(cal_group)
                            existing_runner = self._wave_runners.get(cal_group)
                            if existing_runner is None or existing_runner.done():
                                spawn = (
                                    self.workflow.spawn_pool_worker_task
                                    if self.workflow.active_pool_workspace_id is not None
                                    else asyncio.create_task
                                )
                                self._wave_runners[cal_group] = spawn(
                                    self._run_unit_group_wave(cal_group)
                                )
                            self.workflow.save_checkpoint()
                            self.workflow.publish_agent_states()

            candidate_ids = [
                eid
                for eid in self.table.ordered_queued_ids(exclude_deferred=True)
                if self.can_evaluate(eid)
            ]
            has_stealable_standby = bool(self.table.free_units()) and any(
                lease.owner == AUTO_EVAL_AGENT_NAME
                and not lease.interrupted
                and lease.co_lease_standby
                and lease.pid is None
                and not lease.experiment_commands
                and self._pinned_active_lease(lease.units) is not None
                for lease in self.table.active_leases.values()
            )
            if not candidate_ids and not has_stealable_standby:
                return

            surviving: list[tuple[str, ExplorationItem, str, _QueuedWaveEntry]] = []
            if candidate_ids:
                uses_res_topo = _precheck_uses_resident_topology(contract)
                if uses_res_topo:
                    topo_set = {
                        (self._unit_group_effective_topology(grp) or "").strip()
                        for grp, task in self._wave_runners.items()
                        if not task.done()
                    } | {t.strip() for t in self.resident_topology_by_group.values() if t.strip()}
                    if self.table.free_units() or not topo_set:
                        topo_set.add("")
                    target_topos: tuple[str, ...] = tuple(sorted(topo_set))
                else:
                    target_topos = ("",)

                pool_items = self.workflow.exploration_pool.list()
                items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id}
                need_precheck: list[tuple[str, ExplorationItem, str, str]] = []
                for eid in candidate_ids:
                    item = items_by_id.get(eid)
                    if item is None or item.status != "queued_for_experiment":
                        continue
                    entry = self._ensure_wave_entry(eid)
                    fp = item.submitted_workspace_fingerprint or ""
                    for topo_key in target_topos:
                        if (fp, topo_key) not in entry.precheck_cache:
                            need_precheck.append((eid, item, fp, topo_key))

                if need_precheck:
                    outcomes = await asyncio.gather(
                        *(
                            self._run_item_precheck(
                                contract,
                                item,
                                evaluation_mode=self.table.queued_modes.get(eid, "full"),
                                resident_topology=(topo_key or None) if uses_res_topo else None,
                            )
                            for eid, item, _, topo_key in need_precheck
                        )
                    )
                    bounced_ids: set[str] = set()
                    for (eid, _, fp, topo_key), outcome in zip(
                        need_precheck, outcomes, strict=True
                    ):
                        if eid in bounced_ids:
                            continue
                        if outcome.is_infra_fault:
                            self._trip_eval_fault(
                                f"Off-lease pre-check fault on `#{eid}`: {outcome.bounce_reason}"
                            )
                            return
                        if not outcome.ok and eid != BASELINE_ID:
                            bounced_ids.add(eid)
                            self.table.return_queued_item(
                                eid,
                                reason=outcome.bounce_reason or "Rejected by pre-check.",
                                retire=False,
                            )
                        else:
                            entry = self._ensure_wave_entry(eid)
                            entry.precheck_cache[(fp, topo_key)] = outcome
                    if bounced_ids:
                        self.workflow.explorers.wake_all()
                        self.workflow.save_checkpoint()

                for eid in self.table.ordered_queued_ids(exclude_deferred=True):
                    if not self.can_evaluate(eid):
                        continue
                    with suppress(FileNotFoundError):
                        live_item = self.workflow.exploration_pool.get(eid)
                        if live_item.status != "queued_for_experiment":
                            continue
                        entry = self._ensure_wave_entry(eid)
                        surviving.append(
                            (
                                eid,
                                live_item,
                                live_item.submitted_workspace_fingerprint or "",
                                entry,
                            )
                        )

            total_units = max(1, len(self.table.resource_units))
            available_free = list(self.table.free_units())
            target_groups_by_size: dict[int, list[tuple[str, ...]]] = {}
            for active_grp, runner_task in self._wave_runners.items():
                if not runner_task.done():
                    target_groups_by_size.setdefault(len(active_grp), []).append(active_grp)

            standby_count_by_group: dict[tuple[str, ...], int] = {}
            for lease in self.table.active_leases.values():
                if (
                    lease.owner == AUTO_EVAL_AGENT_NAME
                    and not lease.interrupted
                    and lease.co_lease_standby
                    and lease.pid is None
                    and not lease.experiment_commands
                ):
                    standby_count_by_group[lease.units] = (
                        standby_count_by_group.get(lease.units, 0) + 1
                    )

            assigned_by_group: dict[
                tuple[str, ...], list[tuple[str, CandidatePrecheckOutcome]]
            ] = {}
            rr_cursor: dict[int, int] = {}
            blocked_wider_needed = 0
            blocked_wider_key: tuple[int, int] | None = None
            for eid, item, _, _ in surviving:
                needed = max(1, min(int(item.required_units or 1), total_units))
                if (
                    needed > 1
                    and len(available_free) < needed
                    and not target_groups_by_size.get(needed)
                ):
                    key = self.table.queue_priority_key(eid, item)
                    if blocked_wider_key is None or key < blocked_wider_key:
                        blocked_wider_key = key
                        blocked_wider_needed = needed
                    elif key == blocked_wider_key:
                        blocked_wider_needed = max(blocked_wider_needed, needed)

            for eid, item, fp, entry in surviving:
                needed = max(1, min(int(item.required_units or 1), total_units))
                key = self.table.queue_priority_key(eid, item)
                if (
                    blocked_wider_key is not None
                    and needed < blocked_wider_needed
                    and key >= blocked_wider_key
                ):
                    continue
                if len(available_free) >= needed:
                    new_grp = tuple(available_free[:needed])
                    del available_free[:needed]
                    target_groups_by_size.setdefault(needed, []).append(new_grp)
                    grp_topo = self.resident_topology_by_group.get(",".join(new_grp))
                    outcome = self._lookup_entry_precheck(contract, entry, fp, grp_topo)
                    assigned_by_group.setdefault(new_grp, []).append((eid, outcome))
                    continue
                matching_groups = target_groups_by_size.get(needed, [])
                if not matching_groups:
                    if needed > 1:
                        if blocked_wider_key is None or key < blocked_wider_key:
                            blocked_wider_key = key
                            blocked_wider_needed = needed
                        elif key == blocked_wider_key:
                            blocked_wider_needed = max(blocked_wider_needed, needed)
                    continue
                eligible_groups = [
                    grp
                    for grp in matching_groups
                    if standby_count_by_group.get(grp, 0) < _MAX_CO_LEASE_STANDBY_PER_GROUP
                ]
                if not eligible_groups:
                    continue
                preferred = next(
                    (
                        grp
                        for grp in eligible_groups
                        if (eff_topo := self._unit_group_effective_topology(grp))
                        and self._matches_group_affinity(
                            self._lookup_entry_precheck(contract, entry, fp, eff_topo),
                            eff_topo,
                        )
                    ),
                    None,
                )
                if preferred is None:
                    idx = rr_cursor.get(needed, 0) % len(eligible_groups)
                    rr_cursor[needed] = idx + 1
                    preferred = eligible_groups[idx]
                standby_count_by_group[preferred] = standby_count_by_group.get(preferred, 0) + 1
                pref_topo = self._unit_group_effective_topology(preferred)
                outcome = self._lookup_entry_precheck(contract, entry, fp, pref_topo)
                assigned_by_group.setdefault(preferred, []).append((eid, outcome))

            released_narrow_standby = False
            if blocked_wider_needed > 0 and blocked_wider_key is not None:
                for s_eid, s_lease in list(self.table.active_leases.items()):
                    if (
                        s_eid != BASELINE_ID
                        and s_lease.owner == AUTO_EVAL_AGENT_NAME
                        and not s_lease.interrupted
                        and s_lease.co_lease_standby
                        and s_lease.pid is None
                        and not s_lease.experiment_commands
                        and len(s_lease.units) < blocked_wider_needed
                    ):
                        s_key: tuple[int, int] = (3, 0)
                        with suppress(FileNotFoundError):
                            s_item = self.workflow.exploration_pool.get(s_eid)
                            s_key = self.table.queue_priority_key(
                                s_eid, s_item, evaluation_mode=s_lease.evaluation_mode
                            )
                        if s_key >= blocked_wider_key:
                            self.table.release_item_lease(s_eid, requeue=True)
                            released_narrow_standby = True

            mature_cal_stolen_modes: dict[str, EvaluationMode] = {}
            if available_free and blocked_wider_needed == 0:
                stealable: list[tuple[tuple[int, int], int, str, ActiveExperimentLease]] = []
                for s_eid, s_lease in list(self.table.active_leases.items()):
                    if (
                        s_lease.owner == AUTO_EVAL_AGENT_NAME
                        and not s_lease.interrupted
                        and s_lease.co_lease_standby
                        and s_lease.pid is None
                        and not s_lease.experiment_commands
                        and self._pinned_active_lease(s_lease.units) is not None
                    ):
                        s_key = (3, 0)
                        with suppress(FileNotFoundError):
                            s_item = self.workflow.exploration_pool.get(s_eid)
                            s_key = self.table.queue_priority_key(
                                s_eid, s_item, evaluation_mode=s_lease.evaluation_mode
                            )
                        s_entry = self._ensure_wave_entry(s_eid)
                        stealable.append((s_key, s_entry.arrival_order, s_eid, s_lease))
                stealable.sort(key=lambda row: (row[0], row[1]))
                for _, _, s_eid, s_lease in stealable:
                    needed = len(s_lease.units)
                    if needed <= 0 or len(available_free) < needed:
                        continue
                    live_lease = self.table.active_leases.get(s_eid)
                    if (
                        live_lease is None
                        or not live_lease.co_lease_standby
                        or live_lease.pid is not None
                        or bool(live_lease.experiment_commands)
                    ):
                        continue
                    s_fp = ""
                    is_mature_base_cal = False
                    with suppress(FileNotFoundError):
                        s_item_now = self.workflow.exploration_pool.get(s_eid)
                        s_fp = s_item_now.submitted_workspace_fingerprint or ""
                        is_mature_base_cal = s_eid == BASELINE_ID and s_item_now.status == "mature"
                    stolen_mode = live_lease.evaluation_mode
                    new_grp = tuple(available_free[:needed])
                    del available_free[:needed]
                    self.table.release_item_lease(s_eid, requeue=True)
                    if is_mature_base_cal:
                        mature_cal_stolen_modes[s_eid] = stolen_mode
                        self.table.queued_modes[s_eid] = stolen_mode
                    grp_topo = self.resident_topology_by_group.get(",".join(new_grp))
                    outcome = self._lookup_entry_precheck(
                        contract, self._ensure_wave_entry(s_eid), s_fp, grp_topo
                    )
                    assigned_by_group.setdefault(new_grp, []).append((s_eid, outcome))

            if not assigned_by_group:
                if released_narrow_standby:
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                return

            # Phase 1 (synchronous, zero `await`): atomically claim all assigned & stolen leases
            # so no freed unit or requeued work-steal item can be observed half-claimed across awaits.
            claimed_any = False
            claimed_groups: list[tuple[str, ...]] = []
            for unit_group, batch_pairs in assigned_by_group.items():
                group_claimed = False
                for eid, outcome in batch_pairs:
                    stolen_cal_mode = mature_cal_stolen_modes.get(eid)
                    with suppress(ValueError):
                        self.table.claim_units(
                            eid,
                            owner=AUTO_EVAL_AGENT_NAME,
                            resource_ids=list(unit_group),
                            note=(
                                f"0-token #0 ladder calibration ({stolen_cal_mode})"
                                if stolen_cal_mode is not None
                                else "0-token deterministic affinity wave"
                            ),
                            experimenter_model=None,
                            topology_key=outcome.topology_key,
                            allow_mature_baseline_calibration=(stolen_cal_mode is not None),
                        )
                        if stolen_cal_mode is not None:
                            self._attempted_baseline_cal_rungs.add(stolen_cal_mode.lower())
                        self._aborted_eval_items.discard(eid)
                        claimed_any = True
                        group_claimed = True
                if group_claimed:
                    claimed_groups.append(unit_group)

            # Phase 2: run topology pre-checks, replan wave order, and spawn runners; if an earlier
            # group's pre-check trips `fault_reason`, release all unstarted leases on remaining groups.
            for idx, unit_group in enumerate(claimed_groups):
                if self.fault_reason is not None or self.contract is None:
                    for rem_group in claimed_groups[idx:]:
                        self._release_unstarted_group_leases(rem_group)
                    break
                await self._ensure_group_topology_prechecks(unit_group)
                if self.fault_reason is not None or self.contract is None:
                    for rem_group in claimed_groups[idx:]:
                        self._release_unstarted_group_leases(rem_group)
                    break
                self._replan_unit_group_wave_order(unit_group)
                existing_runner = self._wave_runners.get(unit_group)
                if (existing_runner is None or existing_runner.done()) and any(
                    lease.owner == AUTO_EVAL_AGENT_NAME
                    and lease.units == unit_group
                    and not lease.interrupted
                    for lease in self.table.active_leases.values()
                ):
                    spawn = (
                        self.workflow.spawn_pool_worker_task
                        if self.workflow.active_pool_workspace_id is not None
                        else asyncio.create_task
                    )
                    self._wave_runners[unit_group] = spawn(self._run_unit_group_wave(unit_group))
            if claimed_any or released_narrow_standby:
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()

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
        """Execute a non-exclusive `t_rung <= 60s` read-only ladder screen in-process for `Explorer`."""
        eid = exploration_id.strip()
        try:
            pre_item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError:
            return None
        await self._await_ancestor_settlements(pre_item)
        contract = self.contract
        if contract is None or not self.can_run_inline_fast_screen(
            eid,
            evaluation_mode=evaluation_mode,
            required_units=required_units,
        ):
            return None

        inline_owner = f"{EXPLORERS_WORKGROUP_NAME}/{explorer_name}"
        needed = max(1, min(int(required_units or 1), max(1, len(self.table.resource_units))))
        async with self._wave_dispatch_lock:
            if not self.can_run_inline_fast_screen(
                eid,
                evaluation_mode=evaluation_mode,
                required_units=needed,
            ):
                return None
            chosen_units = list(self.table.free_units()[:needed])
            self.table.queued_modes[eid] = evaluation_mode
            try:
                lease = self.table.claim_units(
                    eid,
                    owner=inline_owner,
                    resource_ids=chosen_units,
                    note=f"0-token inline read-only ladder ({evaluation_mode})",
                    experimenter_model=None,
                    is_inline_fast_screen=True,
                )
            except ValueError:
                return None
            self._aborted_eval_items.discard(eid)

        item = self.workflow.exploration_pool.get(eid)
        await self._await_ancestor_settlements(item)
        if self.contract is None or self.fault_reason is not None:
            self.table.release_item_lease(eid, requeue=True)
            return None
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        precheck = await self._run_item_precheck(
            contract,
            item,
            evaluation_mode=evaluation_mode,
            resident_topology=None,
        )
        if precheck.is_infra_fault:
            self.table.release_item_lease(eid, requeue=True)
            self._trip_eval_fault(
                f"Inline fast-screen pre-check fault on `#{eid}`: {precheck.bounce_reason}"
            )
            return None
        if not precheck.ok:
            self.table.return_queued_item(
                eid,
                reason=precheck.bounce_reason or "Rejected by pre-check.",
                retire=False,
            )
            self.workflow.save_checkpoint()
            return {
                "exploration_id": eid,
                "status": "exploring",
                "inline_fast_screen": True,
                "evaluation_mode": evaluation_mode,
                "bounced": True,
                "bounce_reason": precheck.bounce_reason or "Rejected by pre-check.",
                "next_guidance": (
                    "Fix the reported issue in your checkout and call `submit_exploration_update` "
                    "again in this turn, or retire cleanly with `has_experiment=False, disproof_summary=...`."
                ),
            }

        planned_exec = precheck.explicit_execution_mode or "cold_start"
        self.table.claim_units(
            eid,
            owner=inline_owner,
            resource_ids=list(lease.units),
            note=lease.note,
            experimenter_model=None,
            execution_mode=planned_exec,
            topology_key=precheck.topology_key,
            is_inline_fast_screen=True,
        )
        try:
            (
                result,
                ancestors_baselines,
                started_mono,
            ) = await self._execute_leased_deterministic_run(
                contract=contract,
                lease=lease,
                item=item,
                item_dir=item_dir,
                evaluation_mode=evaluation_mode,
                planned_exec=planned_exec,
                resident_topology=None,
                topology_key=precheck.topology_key,
                inline=True,
                activity_workgroup=EXPLORERS_WORKGROUP_NAME,
                activity_agent=explorer_name,
                activity_role="Explorer",
                activity_step="inline_fast_screen",
            )
        except BaseException:
            cur_lease = self.table.active_leases.get(eid)
            if cur_lease is not None and not cur_lease.interrupted:
                self.table.release_item_lease(eid, requeue=False)
                with suppress(FileNotFoundError):
                    self.workflow.exploration_pool.update(
                        eid,
                        status="exploring",
                        estimated_seconds=None,
                    )
            elif cur_lease is not None and cur_lease.interrupted:
                self._trip_eval_fault(
                    f"Inline fast-screen cancelled with unconfirmed cleanup on `#{eid}`: "
                    f"{cur_lease.last_cleanup_status}"
                )
            raise
        self._aborted_eval_items.discard(eid)

        if not result.cleanup_ok:
            self._quarantine_dirty_lease(
                eid,
                reason="inline_fast_screen",
                cleanup_detail=result.cleanup_detail or result.reason,
                rendered_cleanup=result.rendered_cleanup_command,
            )
            self._trip_eval_fault(
                f"Inline fast-screen cleanup failed on `#{eid}` ({result.kind}): {result.reason}",
                urgent_watchdog=(result.kind == "tamper_detected"),
            )
            return None

        if result.kind == "tamper_detected":
            self.table.return_queued_item(
                eid,
                reason=f"Read-only evaluation integrity violation: {result.reason}",
                retire=False,
            )
            self._trip_eval_fault(
                f"Inline fast-screen tamper_detected on `#{eid}`: {result.reason}",
                urgent_watchdog=True,
            )
            raise ValueError(
                f"Read-only evaluation integrity check failed ({result.reason}). "
                "Candidate measurement was discarded and `shared/` read-only locks were restored."
            )
        if result.kind in ("infra_fault", "cancelled"):
            self.table.release_item_lease(eid, requeue=True)
            if result.kind == "infra_fault":
                self._trip_eval_fault(
                    f"Inline fast-screen infra_fault on `#{eid}`: {result.reason}"
                )
            return None
        if result.kind == "candidate_bounced":
            self.table.return_queued_item(eid, reason=result.reason, retire=False)
            self.workflow.save_checkpoint()
            return {
                "exploration_id": eid,
                "status": "exploring",
                "inline_fast_screen": True,
                "evaluation_mode": evaluation_mode,
                "bounced": True,
                "bounce_reason": result.reason,
                "artifacts_log": str(item_dir / DETERMINISTIC_EVAL_LOG_RELPATH),
                "next_guidance": (
                    "Inspect the log and fix your checkout to re-screen in this turn, or retire "
                    "cleanly via `submit_exploration_update(..., has_experiment=False, disproof_summary=...)`."
                ),
            }

        if result.kind == "candidate_crashed":
            await asyncio.to_thread(
                self._write_candidate_crash_report,
                item=item,
                item_dir=item_dir,
                result=result,
                planned_execution_mode=planned_exec,
                ancestor_baselines=ancestors_baselines,
            )
            self._consecutive_unknown_crashes += 1
            if self._consecutive_unknown_crashes >= 2:
                self._trip_eval_fault(
                    f"{self._consecutive_unknown_crashes} consecutive candidate crashes without "
                    f"`{EXPERIMENT_REPORT_FILENAME}` (latest inline screen on `#{eid}`: {result.reason})."
                )
        else:
            self._consecutive_unknown_crashes = 0

        try:
            submission = await self.table.publish_report_from_disk_async(
                eid,
                experimenter_name=inline_owner,
                experimenter_model=None,
                fallback_started_monotonic=started_mono,
            )
        except (ValueError, OSError, RuntimeError) as val_err:
            self.table.release_item_lease(eid, requeue=True)
            self._trip_eval_fault(
                f"Inline fast-screen report validation failed on `#{eid}`: {val_err}"
            )
            return None

        self.workflow.save_checkpoint()
        comparison_lines = await asyncio.to_thread(self._format_settled_item_comparisons, eid)
        remaining_screens = max(0, max_rounds_in_turn - rounds_used_after)
        refine_clause = (
            f"refine code and run another inline `evaluation_mode={evaluation_mode!r}` ({remaining_screens} "
            "inline round(s) remaining in this turn), "
            if remaining_screens > 0
            else "inline screen rounds for this turn are now complete, so "
        )
        return {
            "exploration_id": eid,
            "status": "exploring",
            "inline_fast_screen": True,
            "evaluation_mode": evaluation_mode,
            "inline_rounds_used": rounds_used_after,
            "inline_rounds_remaining": remaining_screens,
            "early_stopped": result.early_stopped,
            "wall_seconds": round(result.wall_seconds, 2),
            "experiment_summary": submission.experiment_summary,
            "measurements": [m.model_dump(mode="json") for m in submission.measurements],
            "comparisons_vs_parent_and_baseline": comparison_lines,
            "report_json_path": str(item_dir / EXPERIMENT_REPORT_FILENAME),
            "artifacts_directory": str(item_dir / _ARTIFACTS_DIR_NAME),
            "next_guidance": (
                f"Inspect `artifacts/` and the deltas above: {refine_clause}"
                "fast-track an unchanged winning checkout directly to formal evaluation in this "
                "same turn via `submit_exploration_update(..., evaluation_mode='full')` (preserving "
                "`verified_workspace_fingerprint` with zero extra LLM turn), retire a disproved "
                "route in 1 step via `submit_exploration_update(..., has_experiment=False, "
                "disproof_summary=...)`, or end this turn with the verified checkout untouched "
                "to enter `CONCLUDE_EXPLORATION`."
            ),
        }

    # ------------------------------------------------------------------
    # Private wave runners, affinity replanning, and settlement helpers
    # ------------------------------------------------------------------

    def _ensure_wave_entry(self, exploration_id: str) -> _QueuedWaveEntry:
        eid = exploration_id.strip()
        if existing := self._wave_entries.get(eid):
            return existing
        self._wave_arrival_counter += 1
        created = _QueuedWaveEntry(arrival_order=self._wave_arrival_counter)
        self._wave_entries[eid] = created
        return created

    @staticmethod
    def _lookup_entry_precheck(
        contract: DeterministicEvalContract,
        entry: _QueuedWaveEntry,
        fingerprint: str,
        resident_topology: str | None,
    ) -> CandidatePrecheckOutcome:
        topo_key = (
            (resident_topology or "").strip() if _precheck_uses_resident_topology(contract) else ""
        )
        if cached := entry.precheck_cache.get((fingerprint, topo_key)):
            return cached
        if fallback := entry.precheck_cache.get((fingerprint, "")):
            return fallback
        return CandidatePrecheckOutcome(
            ok=True,
            warm_reuse_compatible=contract.supports_warm_reuse,
        )

    @staticmethod
    def _matches_group_affinity(
        outcome: CandidatePrecheckOutcome,
        effective_topology: str,
    ) -> bool:
        if outcome.explicit_execution_mode == "cold_start":
            return False
        if outcome.explicit_execution_mode in ("hot_reload", "warm_reuse"):
            return outcome.topology_key == effective_topology
        return outcome.topology_key == effective_topology and (
            outcome.hot_reload_compatible or outcome.warm_reuse_compatible
        )

    def _pinned_active_lease(
        self,
        unit_group: tuple[str, ...],
    ) -> ActiveExperimentLease | None:
        """Return only the lease that has physically entered execution on `unit_group`."""
        return next(
            (
                lease
                for lease in self.table.active_leases.values()
                if lease.owner == AUTO_EVAL_AGENT_NAME
                and lease.units == unit_group
                and not lease.interrupted
                and not lease.co_lease_standby
                and (lease.pid is not None or bool(lease.experiment_commands))
            ),
            None,
        )

    def _unit_group_effective_topology(self, unit_group: tuple[str, ...]) -> str | None:
        if (pinned := self._pinned_active_lease(unit_group)) is not None:
            return pinned.topology_key or "default"
        return self.resident_topology_by_group.get(",".join(unit_group))

    async def _ensure_group_topology_prechecks(self, unit_group: tuple[str, ...]) -> None:
        """Populate per-group `(fingerprint, anchor_topology)` pre-checks when `precheck_command` reads topology."""
        contract = self.contract
        if contract is None or not _precheck_uses_resident_topology(contract):
            return
        anchor_topo = (self._unit_group_effective_topology(unit_group) or "").strip()
        pinned = self._pinned_active_lease(unit_group)
        targets: list[tuple[str, ExplorationItem, str]] = []
        for lease in list(self.table.active_leases.values()):
            if (
                lease.owner != AUTO_EVAL_AGENT_NAME
                or lease.units != unit_group
                or lease.interrupted
                or lease is pinned
            ):
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(lease.item_id)
                fp = item.submitted_workspace_fingerprint or ""
                entry = self._ensure_wave_entry(lease.item_id)
                if (fp, anchor_topo) not in entry.precheck_cache:
                    targets.append((lease.item_id, item, fp))
        if not targets:
            return

        outcomes = await asyncio.gather(
            *(
                self._run_item_precheck(
                    contract,
                    item,
                    evaluation_mode=(
                        self.table.active_leases[eid].evaluation_mode
                        if eid in self.table.active_leases
                        else self.table.queued_modes.get(eid, "full")
                    ),
                    resident_topology=anchor_topo or None,
                )
                for eid, item, _ in targets
            )
        )
        bounced = False
        for (eid, _, fp), outcome in zip(targets, outcomes, strict=True):
            if outcome.is_infra_fault:
                self._release_unstarted_group_leases(unit_group)
                self._trip_eval_fault(f"Group pre-check fault on `#{eid}`: {outcome.bounce_reason}")
                return
            if not outcome.ok and eid != BASELINE_ID:
                self.table.return_queued_item(
                    eid,
                    reason=outcome.bounce_reason or "Rejected by pre-check.",
                    retire=False,
                )
                bounced = True
            else:
                self._ensure_wave_entry(eid).precheck_cache[(fp, anchor_topo)] = outcome
        if bounced:
            self.workflow.explorers.wake_all()
            self.workflow.save_checkpoint()

    def _replan_unit_group_wave_order(self, unit_group: tuple[str, ...]) -> None:
        """Reorder unstarted co-leased candidates on `unit_group` against live resident topology."""
        contract = self.contract
        if contract is None:
            return
        group_label = ",".join(unit_group)
        group_leases = [
            lease
            for lease in self.table.active_leases.values()
            if lease.owner == AUTO_EVAL_AGENT_NAME
            and lease.units == unit_group
            and not lease.interrupted
        ]
        if not group_leases:
            return

        pinned_active = self._pinned_active_lease(unit_group)
        reorder_targets = [
            lease for lease in group_leases if pinned_active is None or lease is not pinned_active
        ]
        anchor_topology = (
            (pinned_active.topology_key or "default")
            if pinned_active is not None
            else self.resident_topology_by_group.get(group_label)
        )

        descriptors: list[WaveCandidateDescriptor] = []
        for idx, lease in enumerate(reorder_targets):
            eid = lease.item_id
            try:
                item = self.workflow.exploration_pool.get(eid)
            except FileNotFoundError:
                continue
            tier = self.table.queue_priority_tier(
                eid,
                item,
                evaluation_mode=lease.evaluation_mode,
            )
            entry = self._ensure_wave_entry(eid)
            meta = self._lookup_entry_precheck(
                contract,
                entry,
                item.submitted_workspace_fingerprint or "",
                anchor_topology,
            )
            descriptors.append(
                WaveCandidateDescriptor(
                    exploration_id=eid,
                    priority_tier=tier,
                    estimated_seconds=max(1, int(lease.estimated_seconds or 60)),
                    topology_key=meta.topology_key,
                    hot_reload_compatible=meta.hot_reload_compatible,
                    warm_reuse_compatible=meta.warm_reuse_compatible,
                    explicit_execution_mode=meta.explicit_execution_mode,
                    affinity_bypasses=entry.affinity_bypasses,
                    arrival_order=entry.arrival_order or idx,
                )
            )

        planned_runs: list[PlannedWaveRun] = order_wave_candidates_by_affinity(
            descriptors,
            resident_topology=anchor_topology,
            max_affinity_bypasses=MAX_AFFINITY_BYPASS_COUNT,
        )
        if not planned_runs and pinned_active is None:
            return

        for run_slot in planned_runs:
            if target_lease := self.table.active_leases.get(run_slot.exploration_id):
                with suppress(ValueError):
                    self.table.claim_units(
                        target_lease.item_id,
                        owner=target_lease.owner,
                        resource_ids=list(target_lease.units),
                        note=target_lease.note,
                        experimenter_model=None,
                        execution_mode=run_slot.planned_execution_mode,
                        topology_key=run_slot.topology_key,
                    )
            for bypassed_eid in run_slot.bypassed_ids:
                b_entry = self._ensure_wave_entry(bypassed_eid)
                if run_slot.exploration_id not in b_entry.bypassed_by:
                    b_entry.bypassed_by.add(run_slot.exploration_id)
                    b_entry.affinity_bypasses += 1

        ordered_group_ids: list[str] = []
        if pinned_active is not None:
            ordered_group_ids.append(pinned_active.item_id)
        ordered_group_ids.extend(r.exploration_id for r in planned_runs)
        self.table.reorder_unit_group_leases(unit_group, ordered_group_ids)

    async def _run_wave_supervisor(self) -> None:
        consecutive_transient_errors = 0
        while not self.workflow.should_stop_execution():
            wake_signal = self.table.queue_wake
            try:
                if self._pending_resume_cleanup_ids:
                    await self.reconcile_pending_resume_cleanups()
                if (
                    self.contract is not None
                    and self.fault_reason is None
                    and not self._shared_rw_lock.has_writer_or_waiting
                    and (self.table.runbook_ready or self.workflow.runbook_path.is_file())
                ):
                    await self.dispatch_deterministic_waves()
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
                    self._release_all_unstarted_auto_leases()
                    self._trip_eval_fault(
                        f"Deterministic wave supervisor failed after {consecutive_transient_errors} "
                        f"consecutive I/O/SQLite errors ({type(io_err).__name__}: {io_err})",
                        urgent_watchdog=True,
                    )
                    consecutive_transient_errors = 0
                else:
                    backoff = min(5.0, 0.5 * (2 ** (consecutive_transient_errors - 1)))
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self.workflow.wait_for_first_signal(
                                self.workflow.stop_requested.wait(),
                                self.workflow.task.wait_for_stop(),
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
                self._release_all_unstarted_auto_leases()
                self._trip_eval_fault(
                    f"Deterministic wave supervisor unexpected error ({type(err).__name__}: {err})",
                    urgent_watchdog=True,
                )
            await self.workflow.wait_for_first_signal(
                wake_signal.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )

    async def _run_unit_group_wave(self, unit_group: tuple[str, ...]) -> None:
        group_label = ",".join(unit_group)
        try:
            while (
                not self.workflow.should_stop_execution()
                and self.contract is not None
                and self.fault_reason is None
            ):
                active_lease: ActiveExperimentLease | None = None
                async with self._wave_dispatch_lock:
                    await self._ensure_group_topology_prechecks(unit_group)
                    self._replan_unit_group_wave_order(unit_group)
                    active_lease = self._select_and_lock_next_group_lease(unit_group)

                if active_lease is None:
                    await self.dispatch_deterministic_waves()
                    async with self._wave_dispatch_lock:
                        await self._ensure_group_topology_prechecks(unit_group)
                        self._replan_unit_group_wave_order(unit_group)
                        active_lease = self._select_and_lock_next_group_lease(unit_group)
                    if active_lease is None:
                        return

                contract = self.contract
                if contract is None:
                    return
                eid = active_lease.item_id
                try:
                    item = self.workflow.exploration_pool.get(eid)
                except FileNotFoundError:
                    self.table.release_item_lease(eid, requeue=False)
                    continue

                await self._await_ancestor_settlements(item)
                contract = self.contract
                if contract is None or self.fault_reason is not None:
                    if self.fault_reason is not None:
                        self._release_wave_standby_leases(unit_group)
                    return
                try:
                    item = self.workflow.exploration_pool.get(eid)
                except FileNotFoundError:
                    self.table.release_item_lease(eid, requeue=False)
                    continue

                eval_mode = active_lease.evaluation_mode
                planned_mode: ExecutionMode = active_lease.execution_mode or "cold_start"
                topo_key = active_lease.topology_key or "default"
                with suppress(ValueError):
                    self.table.claim_units(
                        eid,
                        owner=AUTO_EVAL_AGENT_NAME,
                        resource_ids=list(unit_group),
                        note=active_lease.note,
                        experimenter_model=None,
                        execution_mode=planned_mode,
                        topology_key=topo_key,
                        recalibrate_estimate=True,
                    )
                resident_topo = self.resident_topology_by_group.get(group_label)

                item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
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
                    cal_reattach_pid = (
                        reattaching_pid
                        if reattaching_pid is not None
                        else (
                            active_lease.pid
                            if (
                                active_lease.pid is not None
                                and (
                                    self.workflow.runtime_directory
                                    / "eval_tmp"
                                    / "baseline_screen_cal"
                                ).is_dir()
                            )
                            else None
                        )
                    )
                    (
                        cal_rows_reattached,
                        cal_cmd_reattached,
                    ) = await self._auto_calibrate_baseline_screen_on_leased_units(
                        contract=contract,
                        unit_group=unit_group,
                        calibration_mode=eval_mode,
                        reattach_pid=cal_reattach_pid,
                        prior_elapsed_seconds=prior_elapsed_s,
                    )
                    self._wave_entries.pop(eid, None)
                    if cal_rows_reattached:
                        try:
                            await asyncio.to_thread(
                                self.table.record_baseline_reference_measurements,
                                cal_rows_reattached,
                                summary="Auto-calibrated #0 fast-screen reference baseline.",
                                experiment_commands=(
                                    [cal_cmd_reattached] if cal_cmd_reattached else ()
                                ),
                                experimenter_name=AUTO_EVAL_AGENT_NAME,
                                experimenter_model=None,
                            )
                        except (ValueError, OSError, RuntimeError) as cal_err:
                            logger.warning(
                                "Failed to persist #0 auto-calibrated reference measurements "
                                "({} mode): {}",
                                eval_mode,
                                cal_err,
                            )
                    cur_cal_lease = self.table.active_leases.get(eid)
                    if cur_cal_lease is not None and cur_cal_lease.interrupted:
                        self._release_wave_standby_leases(unit_group)
                        self.workflow.save_checkpoint()
                        return
                    pop_active_lease_and_advance_standby(self.table, eid)
                    self.table.queued_modes.pop(eid, None)
                    if self.fault_reason is not None:
                        self._release_wave_standby_leases(unit_group)
                        self.workflow.save_checkpoint()
                        return
                    async with self._wave_dispatch_lock:
                        await self._ensure_group_topology_prechecks(unit_group)
                        self._replan_unit_group_wave_order(unit_group)
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                    self.workflow.explorers.wake_all()
                    continue

                (
                    result,
                    ancestors_baselines,
                    started_mono,
                ) = await self._execute_leased_deterministic_run(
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
                self._wave_entries.pop(eid, None)

                if result.cleanup_ran or not result.settled_topology_key:
                    self.resident_topology_by_group.pop(group_label, None)
                else:
                    self.resident_topology_by_group[group_label] = result.settled_topology_key

                if not result.cleanup_ok:
                    self._aborted_eval_items.discard(eid)
                    self._quarantine_dirty_lease(
                        eid,
                        reason=f"auto_eval_{eval_mode}",
                        cleanup_detail=result.cleanup_detail or result.reason,
                        rendered_cleanup=result.rendered_cleanup_command,
                    )
                    self._trip_eval_fault(
                        f"Deterministic evaluator cleanup failed on `#{eid}` ({result.kind}): "
                        f"{result.reason}",
                        urgent_watchdog=(result.kind == "tamper_detected"),
                    )
                    return

                if eid in self._aborted_eval_items or result.kind == "cancelled":
                    self._aborted_eval_items.discard(eid)
                    if self.workflow.should_stop_execution():
                        return
                    continue

                if result.kind == "settled":
                    self._consecutive_unknown_crashes = 0
                    cal_rows: list[ExperimentMetricResult] = []
                    cal_cmds: list[str] = []
                    cal_rungs = (
                        contract.calibration_rungs_for_baseline()
                        if (
                            eid == BASELINE_ID and is_canonical_evaluation_mode(eval_mode, contract)
                        )
                        else ()
                    )
                    if cal_rungs:
                        try:
                            for cal_rung in cal_rungs:
                                (
                                    rung_rows,
                                    rung_cmd,
                                ) = await self._auto_calibrate_baseline_screen_on_leased_units(
                                    contract=contract,
                                    unit_group=unit_group,
                                    calibration_mode=cal_rung.rung_id,
                                )
                                cal_rows.extend(rung_rows)
                                if rung_cmd and rung_cmd not in cal_cmds:
                                    cal_cmds.append(rung_cmd)
                        except asyncio.CancelledError:
                            cur_l = self.table.active_leases.get(eid)
                            keep_lease = bool(
                                cur_l is not None and (cur_l.interrupted or is_pid_alive(cur_l.pid))
                            )
                            with suppress(ValueError, OSError, RuntimeError):
                                self.table.publish_report_from_disk(
                                    eid,
                                    experimenter_name=AUTO_EVAL_AGENT_NAME,
                                    experimenter_model=None,
                                    fallback_started_monotonic=started_mono,
                                    retain_active_lease=keep_lease,
                                )
                            if cur_l is not None and not keep_lease:
                                self.table.release_item_lease(eid, requeue=False)
                            self.workflow.save_checkpoint()
                            raise

                    cur_lease_after_run = self.table.active_leases.get(eid)
                    interrupted_after_run = bool(
                        cur_lease_after_run is not None and cur_lease_after_run.interrupted
                    )
                    if interrupted_after_run:
                        self._release_wave_standby_leases(unit_group)
                    else:
                        with suppress(ValueError):
                            self.table.finish_hardware_run_and_release_units(
                                eid,
                                owner=AUTO_EVAL_AGENT_NAME,
                            )
                    self._spawn_settlement_task(
                        eid,
                        started_monotonic=started_mono,
                        baseline_reference_rows=cal_rows,
                        baseline_reference_cmd="; ".join(cal_cmds),
                    )
                    if self.fault_reason is not None or interrupted_after_run:
                        if not interrupted_after_run:
                            self._release_wave_standby_leases(unit_group)
                        return
                    async with self._wave_dispatch_lock:
                        await self._ensure_group_topology_prechecks(unit_group)
                        self._replan_unit_group_wave_order(unit_group)
                    continue

                if result.kind == "candidate_bounced":
                    self.table.return_queued_item(eid, reason=result.reason, retire=False)
                    async with self._wave_dispatch_lock:
                        await self._ensure_group_topology_prechecks(unit_group)
                        self._replan_unit_group_wave_order(unit_group)
                    self.workflow.explorers.wake_all()
                    self.workflow.save_checkpoint()
                    continue

                if result.kind == "candidate_crashed":
                    await asyncio.to_thread(
                        self._write_candidate_crash_report,
                        item=item,
                        item_dir=item_dir,
                        result=result,
                        planned_execution_mode=planned_mode,
                        ancestor_baselines=ancestors_baselines,
                    )
                    with suppress(ValueError):
                        self.table.finish_hardware_run_and_release_units(
                            eid,
                            owner=AUTO_EVAL_AGENT_NAME,
                        )
                    self._spawn_settlement_task(
                        eid,
                        started_monotonic=started_mono,
                    )
                    self._consecutive_unknown_crashes += 1
                    if self._consecutive_unknown_crashes >= 2:
                        self._release_wave_standby_leases(unit_group)
                        self._trip_eval_fault(
                            f"{self._consecutive_unknown_crashes} consecutive candidate crashes "
                            f"without `{EXPERIMENT_REPORT_FILENAME}` (latest on `#{eid}`: "
                            f"{result.reason}). Verify shared host/harness health."
                        )
                        return
                    async with self._wave_dispatch_lock:
                        await self._ensure_group_topology_prechecks(unit_group)
                        self._replan_unit_group_wave_order(unit_group)
                    continue

                self.table.release_item_lease(eid, requeue=(result.kind != "tamper_detected"))
                if result.kind == "tamper_detected":
                    self.table.return_queued_item(
                        eid,
                        reason=f"Read-only evaluation integrity violation: {result.reason}",
                        retire=False,
                    )
                    self.workflow.explorers.wake_all()
                self._release_wave_standby_leases(unit_group)
                self._trip_eval_fault(
                    f"Deterministic evaluator {result.kind} on `#{eid}`: {result.reason}",
                    urgent_watchdog=(result.kind == "tamper_detected"),
                )
                return
        except asyncio.CancelledError:
            raise
        except Exception as wave_err:
            logger.exception(
                "Deterministic wave runner on unit group {} failed unexpectedly: {}",
                group_label,
                wave_err,
            )
            self._release_unstarted_group_leases(unit_group)
            contract_cleanup = (
                self.contract.cleanup_command.strip() if self.contract is not None else ""
            )
            for other_eid, other_lease in list(self.table.active_leases.items()):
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
                            rendered_cleanup = self._render_lease_cleanup_for_item(
                                other_eid,
                                other_lease,
                                raw_cleanup,
                            )
                    self._quarantine_dirty_lease(
                        other_eid,
                        reason="wave_runner_exception",
                        cleanup_detail=f"{type(wave_err).__name__}: {wave_err}",
                        rendered_cleanup=rendered_cleanup,
                    )
                else:
                    self._wave_entries.pop(other_eid, None)
                    self.table.release_item_lease(other_eid, requeue=True)
            self._trip_eval_fault(
                f"Deterministic wave runner on unit group `{group_label}` failed unexpectedly "
                f"({type(wave_err).__name__}: {wave_err})",
                urgent_watchdog=True,
            )
        finally:
            if self._wave_runners.get(unit_group) is asyncio.current_task():
                self._wave_runners.pop(unit_group, None)
            self.table.notify_queue()

    def _select_and_lock_next_group_lease(
        self,
        unit_group: tuple[str, ...],
    ) -> ActiveExperimentLease | None:
        """Select the lead unpaused lease on `unit_group` and mark its command locked in-flight."""
        contract = self.contract
        if contract is None:
            return None
        active = next(
            (
                lease
                for lease in self.table.active_leases.values()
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

    async def _execute_leased_deterministic_run(
        self,
        *,
        contract: DeterministicEvalContract,
        lease: ActiveExperimentLease,
        item: ExplorationItem,
        item_dir: Path,
        evaluation_mode: EvaluationMode,
        planned_exec: ExecutionMode,
        resident_topology: str | None,
        topology_key: str,
        inline: bool,
        activity_workgroup: str,
        activity_agent: str,
        activity_role: str,
        activity_step: str,
        reattach_pid: int | None = None,
        prior_elapsed_seconds: float = 0.0,
    ) -> tuple[
        DeterministicEvalResult,
        dict[tuple[str, str, str], tuple[ParentMetricValue, ...]],
        float,
    ]:
        """Run one leased 0-token evaluation under `_shared_rw_lock`, with bounded SSH transport retries."""
        eid = lease.item_id
        ws_path = (
            Path(item.code_workspace_path).resolve()
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else None
        )
        parent_ws = self._resolve_primary_parent_workspace(item)
        ancestors_baselines = self._build_ancestor_baselines_map(eid)
        resolved_rung = contract.resolve_rung(evaluation_mode)
        effective_rung_id = resolved_rung.rung_id if resolved_rung is not None else evaluation_mode
        effective_scope = contract.scope_for(evaluation_mode)
        if contract.cleanup_command:
            lease.cleanup_command = render_contract_cleanup_command(
                contract.cleanup_command,
                session_directory=self.workflow.session_directory,
                shared_directory=self.workflow.shared_directory,
                item_directory=item_dir,
                workspace_path=ws_path,
                parent_workspace_path=parent_ws,
                exploration_id=eid,
                evaluation_mode=evaluation_mode,
                leased_units=lease.units,
                resident_topology=resident_topology,
                expected_execution_mode=planned_exec,
                topology_key=topology_key,
                milestone_file=contract.milestone_file,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
            )
        if cmd_tmpl := (contract.command_for(evaluation_mode) or ""):
            lease.experiment_commands = (cmd_tmpl,)
        self.workflow.publish_agent_states()

        started_clock = self.workflow.sample_active_work_clock()
        started_mono = time.monotonic()

        def _bind_pid(pid: int) -> None:
            lease.pid = pid
            self.workflow.publish_agent_states()

        async def _run_cleanup(rendered_cleanup_cmd: str, cleanup_reason: str) -> tuple[bool, str]:
            if eid in self._aborted_eval_items and eid not in self.table.active_leases:
                return True, "already_cleaned_by_lease_teardown"
            ok, summary, _ = await run_lease_cleanup_command(
                self.workflow.session_directory,
                self.workflow.runtime_directory,
                eid,
                rendered_cleanup_cmd,
                reason=cleanup_reason,
                leased_units=lease.units,
                shared_directory=self.workflow.shared_directory,
                item_directory=item_dir,
                workspace_path=ws_path,
                parent_workspace_path=parent_ws,
                resident_topology=resident_topology,
                evaluation_mode=evaluation_mode,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
                execution_mode=planned_exec,
                topology_key=topology_key,
                milestone_file=contract.milestone_file,
            )
            return ok, summary

        def _on_cleanup_result(ok: bool, detail: str, rendered_cmd: str) -> None:
            if rendered_cmd:
                lease.cleanup_command = rendered_cmd
            if not ok:
                self._quarantine_dirty_lease(
                    eid,
                    reason=activity_step,
                    cleanup_detail=detail,
                    rendered_cleanup=rendered_cmd,
                )
                self._trip_eval_fault(
                    f"Deterministic evaluator cleanup failed on `#{eid}` ({activity_step}): "
                    f"{detail}"
                )

        active_span_opened = False
        if not inline:
            active_span_start = (
                max(0.0, started_clock - prior_elapsed_seconds)
                if (
                    reattach_pid is not None
                    and prior_elapsed_seconds > 0.0
                    and item.active_work_seconds is None
                    and item.active_work_started_at_seconds is None
                )
                else started_clock
            )
            self.workflow.begin_member_active_work((eid,), started_at_elapsed=active_span_start)
            active_span_opened = True

        preserved_on_cancel = False
        attempt = 0
        cur_reattach = reattach_pid
        cur_prior_elapsed = prior_elapsed_seconds
        active_contract = contract
        try:
            while True:
                await self._shared_rw_lock.acquire_read()
                try:
                    if attempt > 0:
                        latest_contract = self.contract
                        if (
                            latest_contract is None
                            or self.fault_reason is not None
                            or self.workflow.should_stop_execution()
                            or eid in self._aborted_eval_items
                        ):
                            break
                        active_contract = latest_contract
                    result = await execute_deterministic_evaluation(
                        contract=active_contract,
                        manifest=self.readonly_manifest,
                        session_directory=self.workflow.session_directory,
                        shared_directory=self.workflow.shared_directory,
                        runtime_directory=self.workflow.runtime_directory,
                        item_directory=item_dir,
                        workspace_path=ws_path,
                        parent_workspace_path=parent_ws,
                        exploration_id=eid,
                        evaluation_mode=evaluation_mode,
                        leased_units=lease.units,
                        planned_execution_mode=planned_exec,
                        resident_topology=resident_topology,
                        topology_key=topology_key,
                        target_metrics=item.target_metrics,
                        ancestor_baselines=ancestors_baselines,
                        inline=inline,
                        reattach_pid=cur_reattach,
                        prior_elapsed_seconds=cur_prior_elapsed,
                        on_pid_started=_bind_pid,
                        should_abort=lambda: self._should_abort_run(eid, inline=inline),
                        preserve_process_on_cancel=(
                            None if inline else self._should_preserve_process_on_cancel
                        ),
                        run_cleanup_fn=_run_cleanup,
                        on_cleanup_result=_on_cleanup_result,
                    )
                finally:
                    self._shared_rw_lock.release_read()
                if (
                    attempt >= _SSH_TRANSPORT_MAX_RETRIES
                    or self.workflow.should_stop_execution()
                    or eid in self._aborted_eval_items
                    or not _is_transient_ssh_transport_fault(result)
                ):
                    break
                backoff = _SSH_TRANSPORT_BACKOFF_SECONDS[
                    min(attempt, len(_SSH_TRANSPORT_BACKOFF_SECONDS) - 1)
                ]
                attempt += 1
                logger.warning(
                    "Transient SSH transport fault on `#{}` ({} mode, exit_code={}); "
                    "0-token transport retry {}/{} in {:.1f}s without waking Experimenter LLM: {}",
                    eid,
                    evaluation_mode,
                    result.exit_code,
                    attempt,
                    _SSH_TRANSPORT_MAX_RETRIES,
                    backoff,
                    result.reason[:200],
                )
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.workflow.wait_for_first_signal(
                            self.workflow.stop_requested.wait(),
                            self.workflow.task.wait_for_stop(),
                        ),
                        timeout=backoff,
                    )
                if (
                    self.workflow.should_stop_execution()
                    or eid in self._aborted_eval_items
                    or self.contract is None
                    or self.fault_reason is not None
                ):
                    break
                cur_reattach = None
                cur_prior_elapsed = 0.0
        except asyncio.CancelledError:
            preserved_on_cancel = bool(
                not inline and self._should_preserve_process_on_cancel() and is_pid_alive(lease.pid)
            )
            raise
        finally:
            if not preserved_on_cancel and not is_pid_alive(lease.pid):
                lease.pid = None
            ended_clock = self.workflow.sample_active_work_clock()
            if active_span_opened:
                self.workflow.end_member_active_work_span(eid, ended_at_elapsed=ended_clock)
            self._record_eval_activity_span(
                workgroup=activity_workgroup,
                agent=activity_agent,
                role=activity_role,
                step=activity_step,
                exploration_id=eid,
                started_clock=started_clock,
                ended_clock=ended_clock,
            )
        return result, ancestors_baselines, started_mono

    async def _settle_completed_wave_report(
        self,
        exploration_id: str,
        *,
        started_monotonic: float,
        baseline_reference_rows: Sequence[ExperimentMetricResult] = (),
        baseline_reference_cmd: str = "",
    ) -> None:
        eid = exploration_id.strip()
        try:
            await self.table.publish_report_from_disk_async(
                eid,
                experimenter_name=AUTO_EVAL_AGENT_NAME,
                experimenter_model=None,
                fallback_started_monotonic=started_monotonic,
            )
            if eid == BASELINE_ID and baseline_reference_rows:
                try:
                    await asyncio.to_thread(
                        self.table.record_baseline_reference_measurements,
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
            self.workflow.save_checkpoint()
            self.workflow.explorers.wake_all()
        except (ValueError, OSError, RuntimeError) as err:
            self.table.restore_unreported_standby_wait(eid)
            if eid not in self.table.active_leases:
                self._requeue_unsettled_item_to_front(eid, only_if_experimenting=True)
            self.workflow.publish_agent_states()
            self._trip_eval_fault(f"Deterministic report validation failed on `#{eid}`: {err}")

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

    async def _await_ancestor_settlements(self, item: ExplorationItem) -> None:
        """Await in-flight wave report settlements for `#0` and all transitive ancestors of `item`."""
        if item.exploration_id == BASELINE_ID or not self._settlement_tasks_by_id:
            return
        pool_items = self.workflow.exploration_pool.list()
        ancestors_map = compute_ancestors_map(pool_items)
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

    def _quarantine_dirty_lease(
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
            lease.cleanup_command = self._render_lease_cleanup_for_item(
                eid,
                lease,
                self.contract.cleanup_command,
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
        self._release_wave_standby_leases(unit_group)
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        if not already_interrupted:
            publish_runtime_hook_alert(
                self.workflow,
                f"Experiment lease #{eid} (units={list(unit_group)}) retained as interrupted after "
                f"incomplete cleanup: {failure_detail}",
            )
        self.table.notify_queue()

    def _release_unstarted_group_leases(self, unit_group: tuple[str, ...]) -> None:
        """Release all unstarted 0-token leases on `unit_group` without disturbing any live running PID."""
        pinned = self._pinned_active_lease(unit_group)
        for other_eid, other_lease in list(self.table.active_leases.items()):
            if (
                other_lease.owner == AUTO_EVAL_AGENT_NAME
                and other_lease.units == unit_group
                and not other_lease.interrupted
                and other_lease is not pinned
                and other_lease.pid is None
                and not other_lease.experiment_commands
            ):
                self._wave_entries.pop(other_eid, None)
                self.table.release_item_lease(other_eid, requeue=True)

    def _release_all_unstarted_auto_leases(self) -> None:
        """Release all unstarted 0-token leases across every unit group without disturbing live PIDs."""
        groups = {
            lease.units
            for lease in self.table.active_leases.values()
            if lease.owner == AUTO_EVAL_AGENT_NAME and not lease.interrupted
        }
        for unit_group in groups:
            self._release_unstarted_group_leases(unit_group)

    def _release_wave_standby_leases(self, unit_group: tuple[str, ...]) -> None:
        for other_eid, other_lease in list(self.table.active_leases.items()):
            if (
                other_lease.owner == AUTO_EVAL_AGENT_NAME
                and other_lease.units == unit_group
                and not other_lease.interrupted
            ):
                self._wave_entries.pop(other_eid, None)
                self.table.release_item_lease(other_eid, requeue=True)

    def _trip_eval_fault(self, reason: str, *, urgent_watchdog: bool = False) -> None:
        cleaned = " ".join(reason.split())
        logger.warning("Deterministic evaluator escalated to Experimenter LLM: {}", cleaned)
        self.fault_reason = cleaned
        self.workflow.save_checkpoint()
        self.workflow.ensure_worker_pool_capacity()
        publish_runtime_hook_alert(self.workflow, f"Deterministic evaluator alert: {cleaned}")
        if urgent_watchdog and self.workflow.watchdog_sidecar_running:
            self.workflow.request_watchdog_review(
                f"deterministic_eval_tamper_or_fault: {cleaned}",
                urgent=True,
            )
        self.table.notify_queue()

    async def _auto_calibrate_baseline_screen_on_leased_units(
        self,
        *,
        contract: DeterministicEvalContract,
        unit_group: tuple[str, ...],
        calibration_mode: EvaluationMode = "screen",
        reattach_pid: int | None = None,
        prior_elapsed_seconds: float = 0.0,
    ) -> tuple[list[ExperimentMetricResult], str]:
        """Run `#0` non-canonical ladder calibration on leased units when distinct from canonical `#0`."""
        try:
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return [], ""
        base_dir = self.workflow.exploration_pool.item_directory(BASELINE_ID, base_item.name)
        base_rep_file = base_dir / EXPERIMENT_REPORT_FILENAME
        has_settled_base = any(m.status == "valid" for m in base_item.measurements)
        if not base_rep_file.is_file() and not has_settled_base:
            return [], ""
        base_lease = self.table.active_leases.get(BASELINE_ID)
        eff_lease = base_lease or ActiveExperimentLease(
            item_id=BASELINE_ID,
            owner=AUTO_EVAL_AGENT_NAME,
            units=unit_group,
            unit_descriptions={},
            evaluation_mode=calibration_mode,
        )
        group_label = ",".join(unit_group)
        resident_topo = self.resident_topology_by_group.get(group_label)
        topo_key = resident_topo or "default"
        calib_dir = (self.workflow.runtime_directory / "eval_tmp" / "baseline_screen_cal").resolve()
        planned_cal_exec: ExecutionMode = (
            "warm_reuse" if (contract.supports_warm_reuse and bool(resident_topo)) else "cold_start"
        )
        cal_rung = contract.resolve_rung(calibration_mode)
        eff_rung_id = cal_rung.rung_id if cal_rung is not None else calibration_mode
        eff_scope = contract.scope_for(calibration_mode)
        if reattach_pid is None:
            await asyncio.to_thread(shutil.rmtree, calib_dir, True)
        await asyncio.to_thread(calib_dir.mkdir, 0o700, True, True)
        preserved_on_cancel = False
        try:
            cal_item = base_item.model_copy(update={"target_metrics": []})
            screen_res, _, _ = await self._execute_leased_deterministic_run(
                contract=contract,
                lease=eff_lease,
                item=cal_item,
                item_dir=calib_dir,
                evaluation_mode=calibration_mode,
                planned_exec=planned_cal_exec,
                resident_topology=resident_topo,
                topology_key=topo_key,
                inline=False,
                activity_workgroup=EXPERIMENTERS_WORKGROUP_NAME,
                activity_agent=AUTO_EVAL_AGENT_NAME,
                activity_role="Experimenter",
                activity_step="auto_eval_screen_calibration",
                reattach_pid=reattach_pid,
                prior_elapsed_seconds=prior_elapsed_seconds,
            )

            if screen_res.cleanup_ran or not screen_res.settled_topology_key:
                self.resident_topology_by_group.pop(group_label, None)
            else:
                self.resident_topology_by_group[group_label] = screen_res.settled_topology_key

            if not screen_res.cleanup_ok:
                self._quarantine_dirty_lease(
                    BASELINE_ID,
                    reason="baseline_screen_calibration",
                    cleanup_detail=screen_res.cleanup_detail or screen_res.reason,
                    rendered_cleanup=screen_res.rendered_cleanup_command,
                )
                self._trip_eval_fault(
                    f"Baseline `#0` fast-screen calibration cleanup failed: {screen_res.reason}",
                    urgent_watchdog=(screen_res.kind == "tamper_detected"),
                )
                return [], ""
            if screen_res.kind == "tamper_detected":
                self._trip_eval_fault(
                    f"Baseline `#0` fast-screen calibration tamper_detected: {screen_res.reason}",
                    urgent_watchdog=True,
                )
                return [], ""

            rep_file = calib_dir / EXPERIMENT_REPORT_FILENAME
            if screen_res.kind != "settled" or not rep_file.is_file():
                return [], ""
            screen_sub = ExperimentReportSubmission.model_validate_json(
                await asyncio.to_thread(rep_file.read_text, "utf-8")
            )
            full_rows: Sequence[ExperimentMetricResult] = (
                ExperimentReportSubmission.model_validate_json(
                    await asyncio.to_thread(base_rep_file.read_text, "utf-8")
                ).measurements
                if base_rep_file.is_file()
                else base_item.measurements
            )
            valid_conditions = {m.condition for m in full_rows if m.status == "valid"}
            covered_pairs = {
                (m.condition, m.metric)
                for m in full_rows
                if m.status in ("valid", "reference") and m.value is not None
            }
            canonical_metric_values = {
                (m.metric.strip().lower(), m.unit.strip().lower(), f"{float(m.value):.6g}")
                for m in full_rows
                if m.status == "valid" and m.value is not None
            }
            safe_rung_dir = "".join(
                ch if ch.isalnum() or ch in "-_." else "_" for ch in eff_rung_id
            )
            rel_cal_dir = (
                "baseline_screen_calibration"
                if safe_rung_dir in ("", "screen")
                else f"baseline_calibration_{safe_rung_dir}"
            )
            cal_dst = base_dir / _ARTIFACTS_DIR_NAME / rel_cal_dir
            if (cal_src := calib_dir / _ARTIFACTS_DIR_NAME).is_dir():
                await asyncio.to_thread(shutil.rmtree, cal_dst, True)
                await asyncio.to_thread(shutil.copytree, cal_src, cal_dst)
            extra_rows: list[ExperimentMetricResult] = []
            for row in screen_sub.measurements:
                if (
                    row.value is None
                    or row.status == "failed"
                    or (row.condition, row.metric) in covered_pairs
                    or row.condition in valid_conditions
                ):
                    continue
                row_scope = (row.scope or eff_scope or "global").strip().lower()
                if (
                    row_scope == "global"
                    and (
                        row.metric.strip().lower(),
                        row.unit.strip().lower(),
                        f"{float(row.value):.6g}",
                    )
                    in canonical_metric_values
                ):
                    continue
                ev = row.evidence.strip()
                if ev.startswith("artifacts/"):
                    ev = f"artifacts/{rel_cal_dir}/{ev.removeprefix('artifacts/')}"
                elif ev and not Path(ev).is_absolute() and (cal_dst / ev).exists():
                    ev = f"artifacts/{rel_cal_dir}/{ev}"
                extra_rows.append(
                    row.model_copy(
                        update={
                            "status": "reference",
                            "rung_id": row.rung_id or eff_rung_id,
                            "scope": row.scope or (eff_scope if eff_scope != "global" else None),
                            "evidence": (ev or f"artifacts/{rel_cal_dir}/deterministic_eval.log"),
                        }
                    )
                )
            return extra_rows, screen_res.executed_command
        except asyncio.CancelledError:
            preserved_on_cancel = bool(
                self._should_preserve_process_on_cancel()
                and base_lease is not None
                and is_pid_alive(base_lease.pid)
            )
            if preserved_on_cancel and base_lease is not None:
                base_lease.evaluation_mode = calibration_mode
                base_lease.note = f"0-token #0 ladder calibration ({eff_rung_id})"
            raise
        except (OSError, ValueError, RuntimeError) as cal_err:
            logger.debug("Skipped optional #0 fast-screen auto-calibration: {}", cal_err)
            return [], ""
        finally:
            if not preserved_on_cancel:
                await asyncio.to_thread(shutil.rmtree, calib_dir, True)

    def _requeue_unsettled_item_to_front(
        self,
        exploration_id: str,
        *,
        register_wave_entry: bool = True,
        only_if_experimenting: bool = False,
    ) -> None:
        with suppress(FileNotFoundError):
            item = self.workflow.exploration_pool.get(exploration_id)
            eligible = (
                item.status == "experimenting"
                if only_if_experimenting
                else item.status in ("experimenting", "queued_for_experiment")
            )
            if eligible:
                if item.status == "experimenting":
                    self.workflow.exploration_pool.update(
                        exploration_id,
                        status="queued_for_experiment",
                        estimated_seconds=None,
                    )
                self.table.open_queue_wait(exploration_id)
                if exploration_id not in self.table.fifo_queue:
                    self.table.fifo_queue.appendleft(exploration_id)
                    if register_wave_entry:
                        self._ensure_wave_entry(exploration_id)
            elif not only_if_experimenting:
                self.table.queued_modes.pop(exploration_id, None)

    async def _run_item_precheck(
        self,
        contract: DeterministicEvalContract,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode,
        resident_topology: str | None,
    ) -> CandidatePrecheckOutcome:
        eid = item.exploration_id or ""
        return await run_candidate_wave_precheck(
            contract=contract,
            session_directory=self.workflow.session_directory,
            shared_directory=self.workflow.shared_directory,
            item_directory=self.workflow.exploration_pool.item_directory(eid, item.name),
            workspace_path=(
                Path(item.code_workspace_path).resolve()
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
                else None
            ),
            parent_workspace_path=self._resolve_primary_parent_workspace(item),
            exploration_id=eid,
            evaluation_mode=evaluation_mode,
            experiment_spec=item.experiment_spec,
            resident_topology=resident_topology,
        )

    def _resolve_primary_parent_workspace(self, item: ExplorationItem) -> Path | None:
        parent_id = item.provisioned_from_parent_id or (
            item.parent_exploration_ids[0] if item.parent_exploration_ids else None
        )
        if not parent_id:
            return None
        with suppress(FileNotFoundError):
            parent_item = self.workflow.exploration_pool.get(parent_id)
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                return Path(parent_item.code_workspace_path).resolve()
        return None

    def _resolve_ancestor_evidence_path(
        self,
        anc_id: str,
        anc_item: ExplorationItem,
        raw_evidence: str,
    ) -> str:
        ref_dir = self.workflow.exploration_pool.item_directory(anc_id, anc_item.name)
        raw_ev = raw_evidence.strip()
        ev_base, _, ev_tail = raw_ev.partition("#")
        ev_frag = f"#{ev_tail}" if "#" in raw_ev else ""
        if ev_base.strip() and not Path(ev_base.strip()).is_absolute():
            cand_ev = (ref_dir / ev_base.strip()).resolve()
            if cand_ev.exists():
                return f"{cand_ev}{ev_frag}"
            if (ref_dir / EXPERIMENT_REPORT_FILENAME).is_file():
                return str((ref_dir / EXPERIMENT_REPORT_FILENAME).resolve())
            return f"exploration #{anc_id} recorded measurement"
        return raw_ev or f"exploration #{anc_id}"

    def _build_ancestor_baselines_map(
        self,
        exploration_id: str,
    ) -> dict[tuple[str, str, str], tuple[ParentMetricValue, ...]]:
        pool_items = self.workflow.exploration_pool.list()
        items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id}
        cand = items_by_id.get(exploration_id)
        if cand is None or exploration_id == BASELINE_ID:
            return {}
        cand_ancestors = compute_ancestors_map(pool_items).get(exploration_id, frozenset())
        if not cand_ancestors:
            return {}

        ordered_keys: list[ComparisonKey] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for anc_id in cand_ancestors:
            if (ref_item := items_by_id.get(anc_id)) is None:
                continue
            rows = (
                *ref_item.measurements,
                *(r for st in reversed(ref_item.prior_stage_evaluations) for r in st.measurements),
            )
            for row in rows:
                if row.value is not None and row.status in ("valid", "reference"):
                    triple = (row.condition, row.metric, row.unit)
                    if triple not in seen_triples:
                        seen_triples.add(triple)
                        ordered_keys.append(comparison_key(row))

        mapping: dict[tuple[str, str, str], tuple[ParentMetricValue, ...]] = {}
        base_item = items_by_id.get(BASELINE_ID) if BASELINE_ID in cand_ancestors else None
        for ckey in ordered_keys:
            resolved_rows: list[ParentMetricValue] = []
            used_ids: set[str] = set()
            if (
                base_item is not None
                and (
                    base_hit := select_item_key_measurement(
                        base_item,
                        ckey,
                        allow_reference=True,
                    )
                )
                is not None
            ):
                resolved_rows.append(
                    ParentMetricValue(
                        exploration_id=BASELINE_ID,
                        value=base_hit[0],
                        evidence=self._resolve_ancestor_evidence_path(
                            BASELINE_ID,
                            base_item,
                            base_hit[2],
                        ),
                    )
                )
                used_ids.add(BASELINE_ID)

            summary = resolve_parent_metric_anchors(
                cand,
                ckey,
                items_by_id,
                allow_reference=True,
            )
            for anchor in summary.anchors:
                if anchor.resolved_id in used_ids:
                    continue
                anc_item = items_by_id.get(anchor.resolved_id)
                if anc_item is None:
                    continue
                used_ids.add(anchor.resolved_id)
                resolved_rows.append(
                    ParentMetricValue(
                        exploration_id=anchor.resolved_id,
                        value=anchor.value,
                        evidence=self._resolve_ancestor_evidence_path(
                            anchor.resolved_id,
                            anc_item,
                            anchor.evidence,
                        ),
                    )
                )
            if resolved_rows:
                mapping[(ckey[0], ckey[1], ckey[2])] = tuple(resolved_rows)
        return mapping

    @staticmethod
    def _write_candidate_crash_report(
        *,
        item: ExplorationItem,
        item_dir: Path,
        result: DeterministicEvalResult,
        planned_execution_mode: ExecutionMode,
        ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
    ) -> None:
        failed_rows = [
            ExperimentMetricResult(
                condition=t.condition,
                metric=t.metric,
                unit=t.unit,
                direction=t.direction,
                status="failed",
                value=None,
                evidence=DETERMINISTIC_EVAL_LOG_RELPATH,
                parents=list(ancestor_baselines.get((t.condition, t.metric, t.unit), ())),
            )
            for t in item.target_metrics
        ]
        submission = ExperimentReportSubmission(
            exploration_id=item.exploration_id or "",
            experiment_commands=[result.executed_command] if result.executed_command else [],
            execution_mode=planned_execution_mode,
            startup_load_seconds=0.0,
            active_eval_seconds=round(result.wall_seconds, 2),
            experiment_summary=" ".join(f"Candidate evaluation failed: {result.reason}".split())[
                :240
            ],
            resources_released=True,
            measurements=failed_rows,
        )
        write_private_text(
            item_dir / EXPERIMENT_REPORT_FILENAME,
            submission.model_dump_json(indent=2) + "\n",
        )

    def _format_settled_item_comparisons(self, exploration_id: str) -> list[str]:
        pool_items = self.workflow.exploration_pool.list()
        items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id}
        item = items_by_id.get(exploration_id)
        if item is None or not item.measurements:
            return []
        base_idx, m_groups = group_measurements(pool_items)
        baselines_by_key = {
            k: comparison_baseline(obs, base_idx)
            for k, obs in comparable_groups(pool_items, m_groups).items()
        }
        rows, notes = format_recorded_measurement_comparisons(
            item,
            items_by_id,
            baselines_by_key,
            read_reference_landmarks(self.workflow.session_directory),
        )
        return [*rows, *notes]

    def _render_lease_cleanup_for_item(
        self,
        exploration_id: str,
        lease: ActiveExperimentLease,
        raw_cleanup: str,
    ) -> str:
        eid = exploration_id.strip()
        item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            item = self.workflow.exploration_pool.get(eid)
        if (
            eid == BASELINE_ID
            and not is_canonical_evaluation_mode(lease.evaluation_mode, self.contract)
            and item is not None
            and item.status != "experimenting"
        ):
            item_dir = (
                self.workflow.runtime_directory / "eval_tmp" / "baseline_screen_cal"
            ).resolve()
        elif item is not None:
            item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        else:
            item_dir = (self.workflow.runtime_directory / "eval_tmp" / f"eval-{eid}").resolve()
        ws_path = (
            Path(item.code_workspace_path).resolve()
            if item is not None
            and item.code_workspace_path
            and Path(item.code_workspace_path).is_dir()
            else None
        )
        parent_ws = self._resolve_primary_parent_workspace(item) if item is not None else None
        group_label = ",".join(lease.units)
        resolved_rung = (
            self.contract.resolve_rung(lease.evaluation_mode) if self.contract is not None else None
        )
        return render_contract_cleanup_command(
            raw_cleanup,
            session_directory=self.workflow.session_directory,
            shared_directory=self.workflow.shared_directory,
            item_directory=item_dir,
            workspace_path=ws_path,
            parent_workspace_path=parent_ws,
            exploration_id=eid,
            evaluation_mode=lease.evaluation_mode,
            leased_units=lease.units,
            resident_topology=self.resident_topology_by_group.get(group_label),
            expected_execution_mode=lease.execution_mode or "cold_start",
            topology_key=lease.topology_key or "default",
            milestone_file=(
                self.contract.milestone_file
                if self.contract is not None
                else "artifacts/milestones.jsonl"
            ),
            rung_id=(
                resolved_rung.rung_id if resolved_rung is not None else lease.evaluation_mode
            ),
            evaluation_scope=(
                self.contract.scope_for(lease.evaluation_mode)
                if self.contract is not None
                else "global"
            ),
        )

    def _should_abort_run(self, exploration_id: str, *, inline: bool) -> bool:
        if exploration_id in self._aborted_eval_items:
            return True
        if not self.workflow.should_stop_execution():
            return False
        return inline or not self._should_preserve_process_on_cancel()

    def _should_preserve_process_on_cancel(self) -> bool:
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

    def _record_eval_activity_span(
        self,
        *,
        workgroup: str,
        agent: str,
        role: str,
        step: str,
        exploration_id: str,
        started_clock: float,
        ended_clock: float,
    ) -> None:
        if self.workflow.storage_abandoned or ended_clock <= started_clock:
            return
        with suppress(OSError):
            append_activity_record(
                self.workflow.runtime_directory,
                ActivityRecord(
                    workgroup=workgroup,
                    agent=agent,
                    role=role,
                    kind="measuring",
                    step=step,
                    node_ids=(exploration_id,),
                    start_seconds=round(started_clock, 3),
                    end_seconds=round(ended_clock, 3),
                ),
            )
