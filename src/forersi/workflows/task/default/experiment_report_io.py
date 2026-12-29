# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentReportIO` for report commits, `#0` reference baselines, and run archives.

Exclusively owns `_completed_unreported_runs` (the handoff archive capturing measured hardware
runtime between early `release_experiment_units` and final `submit_experiment_report`), validates
and commits `<item_dir>/experiment_report.json` into `ExplorationPool`, and persists `#0`
fast-screen `status='reference'` calibrations without ever overwriting canonical `status='valid'`
baseline measurements:

    finish_hardware_run_and_release_units(eid, owner)
        --> verify non-shared local PID exited --> pop active lease & advance standby
        --> archive CompletedUnreportedRun[eid] --> notify queue
            +-- [turn exits before report] --> requeue_unreported_runs_for_owner(owner)
            +-> [submit_experiment_report] --> publish_report_from_disk_async(eid, ...)
                    --> async interrupted cleanup & off-loop workspace fingerprint
                    --> publish_report_from_disk(...) --> validate JSON + reconcile timing
                    --> update ExplorationPool + wake Explorer + notify queue
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.evaluation.metrics import compute_ancestors_map
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint

from .experiment_timing import (
    close_queue_wait,
    open_queue_wait,
    pop_active_lease_and_advance_standby,
    reconcile_completed_lease_queue_wait,
    resolve_settled_experiment_timing,
)
from .lease_teardown import (
    is_pid_alive,
    resolve_cleanup_item_paths,
    run_lease_cleanup_command,
    terminate_local_pid_tree,
)
from .state_machine import ActiveExperimentLease, CompletedUnreportedRun

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable

__all__ = [
    "ExperimentReportIO",
]


class ExperimentReportIO:
    """Single natural owner of report validation/commits, `#0` reference writes, and unreported-run archive."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self._completed_unreported_runs: dict[str, CompletedUnreportedRun] = {}

    # ------------------------------------------------------------------
    # Read-only unreported-run archive query
    # ------------------------------------------------------------------

    def unreported_run_ids(self) -> tuple[str, ...]:
        """Return item IDs whose units were released early while awaiting `submit_experiment_report`."""
        return tuple(self._completed_unreported_runs)

    # ------------------------------------------------------------------
    # Early hardware-unit release, unreported-run recovery, & report commits
    # ------------------------------------------------------------------

    def finish_hardware_run_and_release_units(
        self,
        exploration_id: str,
        *,
        owner: str,
    ) -> list[str]:
        """Free `exploration_id`'s leased hardware units right after benchmark exit and archive timing.

        Purpose:
            Let an `Experimenter` hand hardware back to queued peers before writing
            `experiment_report.json`, while preserving measured runtime and standby-wait windows
            inside `_completed_unreported_runs` for accurate timing attribution on settlement.
        Callers:
            `ExperimenterAgent.release_experiment_units` and `DeterministicEvalScheduler`.
        Outputs & side effects:
            Returns newly freed unit IDs; pops `table.active_leases[eid]`, advances co-leased
            standby siblings, records `CompletedUnreportedRun`, updates hardware-busy watermarks,
            publishes agent states, and wakes the queue.
        Failure & rollback invariants:
            Raises `ValueError` without freeing units if a non-shared local `lease.pid` is still
            alive or if `owner` mismatches; idempotent (`[]`) when `eid` is already archived.
        """
        eid = exploration_id.strip()
        lease = self.table.active_leases.get(eid)
        if lease is None:
            if eid in self._completed_unreported_runs:
                return []
            raise ValueError(f"Item `#{eid}` does not hold an active hardware lease.")
        if lease.owner and lease.owner != owner:
            raise ValueError(f"Item `#{eid}` is leased by `{lease.owner}`, not `{owner}`.")
        sibling_pids = {
            other.pid
            for other_eid, other in self.table.active_leases.items()
            if other_eid != eid and other.pid is not None
        }
        if lease.pid is not None and lease.pid not in sibling_pids and is_pid_alive(lease.pid):
            raise ValueError(
                f"Tracked detached PID {lease.pid} on `#{eid}` is still alive; wait for benchmark "
                "completion (or terminate leftover child processes) before releasing hardware units."
            )
        still_leased = {
            u
            for other_eid, other in self.table.active_leases.items()
            if other_eid != eid
            for u in other.units
        }
        freed_units = [u for u in lease.units if u not in still_leased]
        now_mono = time.monotonic()
        now_epoch = time.time()
        cur_elapsed = round(self.table.workflow.sample_active_work_clock(), 3)
        duration_seconds = lease.measured_duration_seconds(
            now_monotonic=now_mono,
            now_epoch=now_epoch,
        )
        unsettled_standby = (
            max(0.0, cur_elapsed - lease.started_at_elapsed)
            if (lease.co_lease_standby and lease.started_at_elapsed is not None)
            else 0.0
        )
        promoted_standby = 0.0 if lease.co_lease_standby else lease.promoted_standby_seconds
        post_promote = (
            0.0
            if lease.co_lease_standby
            else (
                max(0.0, cur_elapsed - lease.started_at_elapsed)
                if lease.started_at_elapsed is not None
                else float("inf")
            )
        )
        unit_count = max(1, len(lease.units))
        is_shared = lease.shared_pipeline
        pop_active_lease_and_advance_standby(
            self.table,
            eid,
            settle_released_standby=False,
            now_elapsed=cur_elapsed,
            now_epoch=now_epoch,
            now_monotonic=now_mono,
        )
        self._completed_unreported_runs[eid] = CompletedUnreportedRun(
            owner=owner,
            duration_seconds=duration_seconds,
            leased_unit_count=unit_count,
            shared_pipeline=is_shared,
            unsettled_standby_window=unsettled_standby,
            promoted_standby_seconds=promoted_standby,
            post_promote_window=post_promote,
        )
        self.table.last_hardware_busy_epoch = now_epoch
        self.table.last_hardware_busy_elapsed = cur_elapsed
        self.table.deferred_until_queue_change.clear()
        self.table.workflow.publish_agent_states()
        self.table.notify_queue()
        return freed_units

    def requeue_unreported_runs_for_owner(self, owner: str) -> None:
        """Re-queue any run whose units were released mid-turn if the turn exited before reporting.

        Purpose:
            Guard `finally` and fault-recovery paths against ghost `experimenting` items left
            without an active hardware lease after early unit release.
        Callers:
            `ExperimentLeaseTable.run_experimenter_worker` and `_execute_measurement_turn`.
        Outputs & side effects:
            Pops matching archived runs, restores unsettled standby wait onto `node_queued_seconds`,
            resets pool status to `queued_for_experiment`, prepends to `fifo_queue`, and wakes queue.
        Failure & rollback invariants:
            Skips entries owned by other workers; tolerates deleted pool items via `FileNotFoundError`.
        """
        requeued_any = False
        for eid, unreported in list(self._completed_unreported_runs.items()):
            if unreported.owner and unreported.owner != owner:
                continue
            self._completed_unreported_runs.pop(eid, None)
            if unreported.unsettled_standby_window > 0.0:
                self.table.node_queued_seconds[eid] = round(
                    self.table.node_queued_seconds.get(eid, 0.0)
                    + unreported.unsettled_standby_window,
                    3,
                )
            with suppress(FileNotFoundError):
                item = self.table.workflow.exploration_pool.get(eid)
                if item.status == "experimenting" and eid not in self.table.active_leases:
                    self.table.workflow.exploration_pool.update(
                        eid,
                        status="queued_for_experiment",
                        estimated_seconds=None,
                    )
                    open_queue_wait(self.table, eid)
                    if eid not in self.table.fifo_queue:
                        self.table.fifo_queue.appendleft(eid)
                    requeued_any = True
        if requeued_any:
            self.table.workflow.publish_agent_states()
            self.table.notify_queue()

    def restore_unreported_standby_wait(self, exploration_id: str) -> None:
        """Roll back pre-released standby timing onto `node_queued_seconds` on bounce or report failure.

        Purpose:
            Ensure standby wait accrued before early unit release is never lost when a run is
            returned/bounced or fails report settlement.
        Callers:
            `ExperimentLeaseTable.return_queued_item` and `DeterministicEvalScheduler`.
        Outputs & side effects:
            Removes `exploration_id` from `_completed_unreported_runs` and credits any positive
            `unsettled_standby_window` onto `table.node_queued_seconds`.
        Failure & rollback invariants:
            No-op when `exploration_id` is not archived.
        """
        eid = exploration_id.strip()
        unreported = self._completed_unreported_runs.pop(eid, None)
        if unreported is not None and unreported.unsettled_standby_window > 0.0:
            self.table.node_queued_seconds[eid] = round(
                self.table.node_queued_seconds.get(eid, 0.0) + unreported.unsettled_standby_window,
                3,
            )

    def publish_report_from_disk(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        verified_workspace_fingerprint: str | None = None,
        settled_at_monotonic: float | None = None,
        settled_at_epoch: float | None = None,
        settled_at_elapsed: float | None = None,
        fallback_started_monotonic: float | None = None,
        retain_active_lease: bool = False,
        _prechecked_item: ExplorationItem | None = None,
    ) -> ExperimentReportSubmission:
        """Validate `<item_dir>/experiment_report.json` (plus optional `.md`), commit pool rows, and free lease.

        Purpose:
            Enforce schema, measurement/artifact, non-shared local PID, interrupted-lease, and
            workflow hook validation before settling an experiment back to `exploring` and waking
            its waiting `Explorer`.
        Callers:
            `publish_report_from_disk_async` and `DeterministicEvalScheduler`.
        Outputs & side effects:
            Returns validated `ExperimentReportSubmission`; releases active lease (unless retained
            by `AUTO_EVAL_AGENT_NAME`), reconciles duration and queue wait, updates `ExplorationPool`,
            refreshes baseline profile digest or reference-condition calibration, and wakes waiters.
        Failure & rollback invariants:
            Raises `ValueError` before mutating `active_leases`, `_completed_unreported_runs`, or
            `ExplorationPool` whenever PID/interrupted/JSON/measurement validation fails.
        """
        workflow = self.table.workflow
        eid = exploration_id.strip()
        if _prechecked_item is not None:
            item = _prechecked_item
            cur_lease_pre = self.table.active_leases.get(eid)
        else:
            item, cur_lease_pre, pid_shared, _ = self._inspect_settlement_lease_state(
                eid,
                experimenter_name,
            )
            if cur_lease_pre is not None and experimenter_name != AUTO_EVAL_AGENT_NAME:
                if (
                    cur_lease_pre.pid is not None
                    and not pid_shared
                    and is_pid_alive(cur_lease_pre.pid)
                ):
                    raise ValueError(
                        f"Tracked local PID {cur_lease_pre.pid} on `#{eid}` is still alive; "
                        "terminate leftover processes (or verify cleanup and call "
                        "`release_interrupted_lease`) before submitting `experiment_report.json`."
                    )
                if cur_lease_pre.interrupted:
                    raise ValueError(
                        f"Hardware lease on `#{eid}` (units={list(cur_lease_pre.units)}) is marked "
                        f"`interrupted=True` with unconfirmed cleanup "
                        f"({cur_lease_pre.last_cleanup_status or 'cleanup pending'}); verify host "
                        "cleanup and call `release_interrupted_lease` before freeing leased units."
                    )
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        if not report_json.is_file():
            raise ValueError(f"Write `{report_json}` before calling `submit_experiment_report`.")

        raw_payload = json.loads(report_json.read_text(encoding="utf-8"))
        submission = ExperimentReportSubmission.model_validate(raw_payload)
        if submission.exploration_id.strip() != eid:
            raise ValueError(
                f"`experiment_report.json` exploration_id {submission.exploration_id!r} mismatches {eid!r}."
            )
        report = submission.report_for(eid, report_markdown_path=report_md)
        pre_exec_mode = (
            submission.execution_mode
            if submission.execution_mode is not None
            else (
                cur_lease_pre.execution_mode if cur_lease_pre is not None else item.execution_mode
            )
        )
        if report.execution_mode is None and pre_exec_mode is not None:
            report = replace(report, execution_mode=pre_exec_mode)
        ancestors_map = compute_ancestors_map(workflow.exploration_pool.list())
        local_roots = [item_dir, workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())
        report.validate_measurements(
            ancestor_ids=ancestors_map.get(eid, frozenset()),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )
        workflow.validate_experiment_report(item, report)

        if verified_workspace_fingerprint is not None:
            verified_fp: str | None = verified_workspace_fingerprint
        elif item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            verified_fp = compute_workspace_fingerprint(Path(item.code_workspace_path))
        else:
            verified_fp = item.submitted_workspace_fingerprint

        end_mono = time.monotonic() if settled_at_monotonic is None else settled_at_monotonic
        end_epoch = time.time() if settled_at_epoch is None else settled_at_epoch
        end_elapsed = (
            round(workflow.sample_active_work_clock(), 3)
            if settled_at_elapsed is None
            else round(settled_at_elapsed, 3)
        )
        cur_lease = self.table.active_leases.get(eid)
        if (
            cur_lease is not None
            and (cur_lease.interrupted or retain_active_lease)
            and experimenter_name == AUTO_EVAL_AGENT_NAME
        ):
            lease: ActiveExperimentLease | None = cur_lease
        else:
            lease = pop_active_lease_and_advance_standby(
                self.table,
                eid,
                settle_released_standby=False,
                now_elapsed=end_elapsed,
                now_epoch=end_epoch,
                now_monotonic=end_mono,
            )
        if lease is not None:
            self.table.last_hardware_busy_epoch = end_epoch
            self.table.last_hardware_busy_elapsed = end_elapsed
        if eid in self.table.fifo_queue:
            self.table.fifo_queue.remove(eid)
        self.table.queued_modes.pop(eid, None)
        self.table.deterministic.on_item_released(eid, requeued=False)
        close_queue_wait(self.table, eid)
        self.table.deferred_until_queue_change.clear()

        resolved_commands = (
            list(submission.experiment_commands)
            or (
                list(lease.experiment_commands)
                if lease is not None and lease.experiment_commands
                else []
            )
            or list(item.experiment_commands)
        )
        pre_released = self._completed_unreported_runs.pop(eid, None)
        if pre_released is not None and lease is None:
            self.table.last_hardware_busy_epoch = end_epoch
            self.table.last_hardware_busy_elapsed = end_elapsed
        duration_seconds, unit_seconds, resolved_estimate = resolve_settled_experiment_timing(
            submission=submission,
            item=item,
            lease=lease,
            pre_released=pre_released,
            end_mono=end_mono,
            end_epoch=end_epoch,
            fallback_started_monotonic=fallback_started_monotonic,
            max_inventory_units=len(self.table.resource_units),
        )
        reconcile_completed_lease_queue_wait(
            self.table,
            eid,
            lease=lease,
            pre_released=pre_released,
            settled_duration_seconds=duration_seconds,
            end_elapsed=end_elapsed,
        )

        resolved_exec_mode = (
            submission.execution_mode
            if submission.execution_mode is not None
            else (lease.execution_mode if lease is not None else item.execution_mode)
        )
        resolved_topology_key = (
            (lease.topology_key if lease is not None and lease.topology_key else item.topology_key)
            or "default"
        ).strip() or "default"
        pool_updates: dict[str, object] = {
            "status": "exploring",
            "experiment_result": report.text,
            "experiment_summary": submission.experiment_summary,
            "measurements": list(submission.measurements),
            "experiment_commands": resolved_commands,
            "estimated_seconds": resolved_estimate,
            "execution_mode": resolved_exec_mode,
            "topology_key": resolved_topology_key,
            "startup_load_seconds": submission.startup_load_seconds,
            "active_eval_seconds": submission.active_eval_seconds,
            "profile_paths": list(submission.profile_paths),
            "experimenter_name": experimenter_name,
            "experimenter_model": experimenter_model,
            "verified_workspace_fingerprint": verified_fp,
        }
        if duration_seconds is not None and unit_seconds is not None:
            pool_updates["experiment_duration_seconds"] = duration_seconds
            pool_updates["experiment_unit_seconds"] = unit_seconds

        workflow.exploration_pool.update(
            eid,
            pool_updates,
            parent_entries=report.parent_record_entries(),
        )
        if eid == BASELINE_ID and any(
            m.status != "failed" and m.value is not None for m in submission.measurements
        ):
            workflow.record_baseline_measured_profile_digest()
        elif eid != BASELINE_ID:
            self.table.deterministic.on_new_reference_condition_observed(submission.measurements)
        if ev := self.table.item_events.get(eid):
            ev.set()
        workflow.publish_agent_states()
        self.table.notify_queue()
        return submission

    async def publish_report_from_disk_async(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        fallback_started_monotonic: float | None = None,
        retain_active_lease: bool = False,
    ) -> ExperimentReportSubmission:
        """Resolve async interrupted-lease teardown and fingerprint off-loop before report commit.

        Purpose:
            Run bounded `cleanup_command` / local PID teardown on interrupted leases and compute
            `compute_workspace_fingerprint` via `asyncio.to_thread` without stalling the event loop.
        Callers:
            `CoordinatorAgent.relay_experiment_result`, `ExperimenterAgent.submit_experiment_report`,
            and `DeterministicEvalScheduler`.
        Outputs & side effects:
            Returns validated `ExperimentReportSubmission`; persists `interrupted=True` and
            `last_cleanup_status` on checkpoint whenever cleanup fails.
        Failure & rollback invariants:
            Never frees units if a non-shared local PID remains alive or an interrupted lease's
            `cleanup_command` exits non-zero.
        """
        workflow = self.table.workflow
        settled_mono = time.monotonic()
        settled_epoch = time.time()
        settled_elapsed = round(workflow.sample_active_work_clock(), 3)
        eid = exploration_id.strip()
        item, cur_lease, pid_shared, cleanup_shared = self._inspect_settlement_lease_state(
            eid,
            experimenter_name,
        )
        if cur_lease is not None and experimenter_name != AUTO_EVAL_AGENT_NAME:
            has_unshared_pid = cur_lease.pid is not None and not pid_shared
            if cur_lease.interrupted:
                if not cur_lease.cleanup_command and not has_unshared_pid:
                    raise ValueError(
                        f"Hardware lease on `#{eid}` (units={list(cur_lease.units)}) is marked "
                        f"`interrupted=True` ({cur_lease.last_cleanup_status or 'cleanup pending'}); "
                        "verify host cleanup and call `release_interrupted_lease` with a "
                        "`verification_note` before freeing leased units."
                    )
                if cur_lease.cleanup_command and not cleanup_shared:
                    cleanup_item_dir, cleanup_ws_path, cleanup_parent_ws = (
                        resolve_cleanup_item_paths(workflow.exploration_pool, eid)
                    )
                    contract = self.table.deterministic.contract
                    resolved_rung = (
                        contract.resolve_rung(cur_lease.evaluation_mode)
                        if contract is not None
                        else None
                    )
                    cmd_ok, cmd_status, _ = await run_lease_cleanup_command(
                        workflow.session_directory,
                        workflow.runtime_directory,
                        eid,
                        cur_lease.cleanup_command,
                        reason=f"Experimenter submit_experiment_report ({experimenter_name})",
                        leased_units=cur_lease.units,
                        shared_directory=workflow.shared_directory,
                        item_directory=cleanup_item_dir,
                        workspace_path=cleanup_ws_path,
                        parent_workspace_path=cleanup_parent_ws,
                        resident_topology=self.table.deterministic.resident_topology_by_group.get(
                            ",".join(cur_lease.units)
                        ),
                        evaluation_mode=cur_lease.evaluation_mode,
                        rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                        evaluation_scope=(
                            contract.scope_for(cur_lease.evaluation_mode)
                            if contract is not None
                            else None
                        ),
                        execution_mode=cur_lease.execution_mode,
                        topology_key=cur_lease.topology_key,
                        milestone_file=contract.milestone_file if contract is not None else None,
                    )
                    if not cmd_ok:
                        cur_lease.interrupted = True
                        cur_lease.last_cleanup_status = cmd_status
                        workflow.save_checkpoint()
                        raise ValueError(
                            f"Registered `cleanup_command` on interrupted lease `#{eid}` did not "
                            f"exit 0 ({cmd_status}). Inspect the target host directly and call "
                            "`release_interrupted_lease` (with `run_cleanup_command=False` once "
                            f"verified clean) before releasing units {list(cur_lease.units)}."
                        )
                if (
                    has_unshared_pid
                    and is_pid_alive(cur_lease.pid)
                    and not await terminate_local_pid_tree(cur_lease.pid)
                ):
                    cur_lease.interrupted = True
                    cur_lease.last_cleanup_status = f"local_pid_alive:{cur_lease.pid}"
                    workflow.save_checkpoint()
                    raise ValueError(
                        f"Local PID {cur_lease.pid} on interrupted lease `#{eid}` is still alive; "
                        f"terminate it and call `release_interrupted_lease` before releasing units "
                        f"{list(cur_lease.units)}."
                    )
                cur_lease.interrupted = False
                cur_lease.last_cleanup_status = ""
                if not pid_shared:
                    cur_lease.pid = None
            elif has_unshared_pid and is_pid_alive(cur_lease.pid):
                raise ValueError(
                    f"Tracked local PID {cur_lease.pid} on `#{eid}` is still alive; wait for "
                    "benchmark completion or terminate leftover child processes before calling "
                    "`submit_experiment_report`."
                )
        verified_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, Path(item.code_workspace_path))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else item.submitted_workspace_fingerprint
        )
        return self.publish_report_from_disk(
            eid,
            experimenter_name=experimenter_name,
            experimenter_model=experimenter_model,
            verified_workspace_fingerprint=verified_fp,
            settled_at_monotonic=settled_mono,
            settled_at_epoch=settled_epoch,
            settled_at_elapsed=settled_elapsed,
            fallback_started_monotonic=fallback_started_monotonic,
            retain_active_lease=retain_active_lease,
            _prechecked_item=item,
        )

    def record_baseline_reference_measurements(
        self,
        measurements: Sequence[ExperimentMetricResult],
        *,
        summary: str = "",
        experiment_commands: Sequence[str] = (),
        experimenter_name: str,
        experimenter_model: str | None = None,
    ) -> tuple[int, list[str]]:
        """Append or update `status='reference'` fast-screen baselines on `#0` without altering `valid` rows.

        Purpose:
            Persist aligned `#0` fast-screen reference baselines so downstream candidates can compare
            against `#0` on non-canonical screen rungs without altering `#0.status` or canonical data.
        Callers:
            `ExperimenterAgent.record_baseline_reference_measurements` and
            `DeterministicEvalScheduler`.
        Outputs & side effects:
            Returns `(count_recorded, touched_conditions)`; updates `#0` measurements, commands, and
            `record.md` note in `ExplorationPool`, atomically updates `<#0>/experiment_report.json`
            if present, requests a report refresh, and saves checkpoint.
        Failure & rollback invariants:
            Strictly forbids overwriting any existing `status='valid'` row on `#0` or reusing a
            pending `valid` condition on unsettled `#0`, raising `ValueError` before any write.
        """
        workflow = self.table.workflow
        if not workflow.has_baseline_item():
            raise ValueError(
                "Baseline `#0` is not registered yet; wait until `#0` exists before recording reference baselines."
            )
        if not measurements:
            raise ValueError(
                "Pass at least one `status='reference'` measurement for baseline `#0`."
            )
        incoming = list(measurements)
        for row in incoming:
            if row.status != "reference" or row.value is None:
                raise ValueError(
                    f"Every measurement in `record_baseline_reference_measurements` must have "
                    f"`status='reference'` and a finite numeric `value` (got condition={row.condition!r}, "
                    f"metric={row.metric!r}, status={row.status!r}, value={row.value!r})."
                )

        item = workflow.exploration_pool.get(BASELINE_ID)
        item_dir = workflow.exploration_pool.item_directory(BASELINE_ID, item.name)
        local_roots = [item_dir, workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())

        clean_commands = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
        validation_report = ExperimentReport(
            text=summary.strip() or "Baseline #0 reference calibration",
            summary=summary.strip() or None,
            resources_released=True,
            measurements=incoming,
            experiment_commands=clean_commands,
        )
        validation_report.validate_measurements(
            ancestor_ids=frozenset(),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )

        valid_conditions = {m.condition for m in item.measurements if m.status == "valid"}
        merged = list(item.measurements)
        index_by_pair = {(m.condition, m.metric): idx for idx, m in enumerate(merged)}
        touched_conditions: list[str] = []
        for row in incoming:
            pair = (row.condition, row.metric)
            if pair in index_by_pair and merged[index_by_pair[pair]].status == "valid":
                raise ValueError(
                    f"Baseline `#0` already has a canonical `status='valid'` measurement for "
                    f"`{row.condition} / {row.metric}`; `record_baseline_reference_measurements` "
                    "never overwrites `valid` baselines."
                )
            if row.condition in valid_conditions and item.status not in ("mature", "retired"):
                raise ValueError(
                    f"Condition {row.condition!r} carries pending `status='valid'` measurements on "
                    "unsettled `#0`; promote `#0` first or use a distinct `<condition>_screen` name."
                )
            if pair in index_by_pair:
                merged[index_by_pair[pair]] = row
            else:
                index_by_pair[pair] = len(merged)
                merged.append(row)
            if row.condition not in touched_conditions:
                touched_conditions.append(row.condition)

        merged_commands = list(item.experiment_commands)
        for cmd in clean_commands:
            if cmd not in merged_commands:
                merged_commands.append(cmd)

        updates: dict[str, object] = {
            "measurements": merged,
            "experiment_commands": merged_commands,
        }
        if item.measured_at_seconds is not None:
            updates["measured_at_seconds"] = item.measured_at_seconds
        if not item.experimenter_name:
            updates["experimenter_name"] = experimenter_name
            updates["experimenter_model"] = experimenter_model
        if not item.experiment_summary and summary.strip():
            updates["experiment_summary"] = " ".join(summary.split())

        note_lines = [
            f"### Reference Baseline Calibration ({', '.join(f'`{c}`' for c in touched_conditions)})"
        ]
        if summary.strip():
            note_lines.append(summary.strip())
        for row in incoming:
            note_lines.append(
                f"- `{row.condition} / {row.metric}`: {row.value} {row.unit} "
                f"({row.direction} is better; `reference`) — `{row.evidence}`"
            )
        workflow.exploration_pool.update(
            BASELINE_ID,
            updates,
            record_entry="\n".join(note_lines),
        )

        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        try:
            payload = read_json_object(report_json)
            if payload is not None:
                payload["measurements"] = [m.model_dump(mode="json") for m in merged]
                if merged_commands:
                    payload["experiment_commands"] = merged_commands
                write_private_text(report_json, json.dumps(payload, indent=2) + "\n")
        except OSError as error:
            logger.warning("Failed to update baseline report JSON {}: {}", report_json, error)

        workflow.request_report_refresh()
        workflow.save_checkpoint()
        return len(incoming), touched_conditions

    # ------------------------------------------------------------------
    # Private settlement eligibility & sibling-sharing inspection
    # ------------------------------------------------------------------

    def _allowed_report_settlement_statuses(self, experimenter_name: str) -> tuple[str, ...]:
        if not self.table.workflow.has_team_experimenter() and experimenter_name == "coordinator":
            return ("exploring", "queued_for_experiment", "experimenting")
        return ("queued_for_experiment", "experimenting")

    def _inspect_settlement_lease_state(
        self,
        eid: str,
        experimenter_name: str,
    ) -> tuple[ExplorationItem, ActiveExperimentLease | None, bool, bool]:
        """Validate item settlement eligibility and return `(item, lease, pid_shared, cleanup_shared)`."""
        item = self.table.workflow.exploration_pool.get(eid)
        if item.status not in self._allowed_report_settlement_statuses(experimenter_name):
            raise ValueError(
                f"Item `#{eid}` is already `{item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        cur_lease = self.table.active_leases.get(eid)
        if cur_lease is None or experimenter_name == AUTO_EVAL_AGENT_NAME:
            return item, cur_lease, False, False
        siblings = [other for other_id, other in self.table.active_leases.items() if other_id != eid]
        pid_shared = bool(
            cur_lease.pid is not None and any(other.pid == cur_lease.pid for other in siblings)
        )
        cleanup_shared = bool(
            cur_lease.cleanup_command
            and any(other.cleanup_command == cur_lease.cleanup_command for other in siblings)
        )
        return item, cur_lease, pid_shared, cleanup_shared
