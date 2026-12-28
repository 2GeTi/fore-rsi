# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner experiment queue-wait ledger, pause-safe lease hydration, and stratified runtime calibration.

Centralizes all per-node experiment lifecycle timing decisions for `TaskDefaultWorkflow`:
  1. `calibrate_experiment_duration_estimate`: immutable pre-run rolling 7-run median runtime
     baseline stratified strictly by `(rung, scope, execution_mode, topology_key)` using
     mode-and-topology-isolated `startup_load_seconds` (`cold_start` vs `hot_reload` /
     `warm_reuse`, never cross-bleeding warm startup times into cold boots or cold boots into warm
     runs) plus complete-sweep `active_eval_seconds`, honoring Explorer's explicit
     `expected_duration_seconds` whenever the exact 4D bucket lacks sufficient completed sweeps.
  2. `resolve_tracked_lease_duration_targets`: resolves `(calibrated_baseline_seconds,
     live_target_seconds)` on `claim_experiment` / `track_experiment` so wall-clock polling and
     mid-run `remaining_seconds` updates never ratchet or overwrite the persisted pre-run
     `estimated_seconds` baseline used by `Watchdog` overrun checks and post-run reconciliation.
  3. `open_queue_wait` / `close_queue_wait`: pause-excluded active-clock queue-wait accounting.
  4. `restore_checkpoint_leases_and_queue`: pause-safe reconstruction of active leases and FIFO
     queues across `forersi resume` so multi-hour offline pauses never inflate active runtimes.
  5. `resolve_settled_experiment_timing`: authoritative post-run `(duration_seconds, unit_seconds,
     estimated_seconds)` settlement preserving pre-run calibrated estimates while honoring
     self-measured `startup_load_seconds + active_eval_seconds` on co-leased or across-pause runs.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.report import (
    ExecutionMode,
    ExperimentMetricResult,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task import project_wall_epoch_to_active_clock

from .checkpoint import is_canonical_evaluation_mode
from .state_machine import ActiveExperimentLease, CompletedUnreportedRun

if TYPE_CHECKING:
    from forersi.workflow_runtimes.evaluation.report import ExperimentReportSubmission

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
    "resolve_tracked_lease_duration_targets",
    "restore_checkpoint_leases_and_queue",
    "settle_lease_standby_wait",
]


@dataclass(frozen=True, slots=True)
class _HistoricalTimingSample:
    """One completed evaluation stage or node timing observation stratified by 4D bucket keys."""

    order_key: float
    eval_mode: str
    is_canonical: bool
    scope_signature: tuple[str, ...]
    condition_signature: tuple[str, ...]
    topology_key: str
    required_units: int
    exec_mode: ExecutionMode | None
    load_seconds: float | None
    active_eval_seconds: float | None
    benchmark_seconds: int
    complete_sweep: bool


def _normalize_condition_signature(conditions: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({c.strip().lower() for c in conditions if str(c).strip()}))


def _normalize_topology_key(topology_key: str | None) -> str:
    cleaned = (topology_key or "").strip().lower()
    return cleaned or "default"


def _normalize_scope_signature(
    scopes: Sequence[str | None],
    *,
    eval_mode: str = "",
) -> tuple[str, ...]:
    extracted = {str(s).strip().lower() for s in scopes if s is not None and str(s).strip()}
    if not extracted:
        norm_mode = (eval_mode or "").strip().lower()
        if ":" in norm_mode:
            _, _, mode_scope = norm_mode.partition(":")
            if mode_scope.strip():
                extracted.add(mode_scope.strip())
    if not extracted:
        return ("global",)
    return tuple(sorted(extracted))


def _collect_historical_timing_samples(
    items: Sequence[ExplorationItem],
) -> list[_HistoricalTimingSample]:
    """Extract chronological load, active-eval, and benchmark-span samples from settled evaluations."""
    samples: list[_HistoricalTimingSample] = []

    def record_observation(
        *,
        order_key: float,
        required_units: int,
        exec_mode: ExecutionMode | None,
        topology_key: str | None,
        load_s: float | None,
        eval_s: float | None,
        wall_s: int,
        measurements: Sequence[ExperimentMetricResult],
    ) -> None:
        usable = [
            m for m in measurements if m.status in ("valid", "reference") and m.value is not None
        ]
        if not usable:
            return
        is_canon = any(m.status == "valid" for m in usable)
        explicit_rung = next(
            (m.rung_id.strip().lower() for m in usable if m.rung_id and m.rung_id.strip()),
            "",
        )
        eval_mode = explicit_rung or ("full" if is_canon else "screen")
        scope_sig = _normalize_scope_signature(
            [m.scope for m in usable],
            eval_mode=eval_mode,
        )
        cond_sig = _normalize_condition_signature([m.condition for m in usable])
        norm_topo = _normalize_topology_key(topology_key)
        has_failed_row = any(m.status == "failed" for m in measurements)
        clean_load = float(load_s) if (load_s is not None and float(load_s) >= 0.0) else None
        clean_eval = float(eval_s) if (eval_s is not None and float(eval_s) > 0.0) else None
        component_span = (
            round(float(clean_load or 0.0) + clean_eval)
            if (clean_load is not None and clean_eval is not None)
            else 0
        )
        benchmark_s = component_span if component_span > 0 else int(wall_s)
        if benchmark_s <= 0 and clean_load is None and clean_eval is None:
            return
        samples.append(
            _HistoricalTimingSample(
                order_key=order_key,
                eval_mode=eval_mode,
                is_canonical=is_canon,
                scope_signature=scope_sig,
                condition_signature=cond_sig,
                topology_key=norm_topo,
                required_units=max(1, int(required_units or 1)),
                exec_mode=exec_mode,
                load_seconds=clean_load,
                active_eval_seconds=clean_eval if not has_failed_row else None,
                benchmark_seconds=max(0, benchmark_s),
                complete_sweep=(not has_failed_row and benchmark_s > 0),
            )
        )

    for idx, item in enumerate(items):
        if item.reused_from or item.status == "rejected":
            continue
        req_units = max(1, int(item.required_units or 1))
        for stage in item.prior_stage_evaluations:
            order_key = (
                float(stage.measured_at_seconds)
                if stage.measured_at_seconds is not None
                else float(stage.evaluation_step or (idx * 10 + stage.stage))
            )
            record_observation(
                order_key=order_key,
                required_units=req_units,
                exec_mode=stage.execution_mode,
                topology_key=stage.topology_key,
                load_s=stage.startup_load_seconds,
                eval_s=stage.active_eval_seconds,
                wall_s=stage.effective_duration_seconds(),
                measurements=stage.measurements,
            )

        if item.status == "experimenting":
            continue
        cur_order = (
            float(item.measured_at_seconds)
            if item.measured_at_seconds is not None
            else float(item.evaluation_step or (idx * 10 + 9))
        )
        record_observation(
            order_key=cur_order,
            required_units=req_units,
            exec_mode=item.execution_mode,
            topology_key=item.topology_key,
            load_s=item.startup_load_seconds,
            eval_s=item.active_eval_seconds,
            wall_s=item.current_experiment_seconds(),
            measurements=item.measurements,
        )

    samples.sort(key=lambda s: s.order_key)
    return samples


def _resolve_expected_startup_load(
    ordered_samples: Sequence[_HistoricalTimingSample],
    execution_mode: ExecutionMode | None,
    *,
    topology_key: str = "default",
) -> tuple[float | None, bool]:
    """Resolve `(startup_load_median, load_mode_matched)` isolated by `(exec_mode, topology_key)`.

    Prefers same-`topology_key` load samples before falling back across topologies within the same
    launch family, while enforcing strict physical isolation between cold launches (`cold_start`)
    and resident warm/hot launches (`hot_reload`, `warm_reuse`).
    """
    norm_topo = _normalize_topology_key(topology_key)

    def _select_pool(pool: Sequence[_HistoricalTimingSample]) -> Sequence[_HistoricalTimingSample]:
        topo_matched = [s for s in pool if s.topology_key == norm_topo and s.load_seconds is not None]
        return topo_matched if topo_matched else pool

    working_samples = _select_pool(ordered_samples)
    by_exec: dict[ExecutionMode, list[float]] = {
        "cold_start": [],
        "hot_reload": [],
        "warm_reuse": [],
    }
    untyped_loads: list[float] = []
    latest_exec_mode: ExecutionMode | None = None
    has_classified_load = any(
        s.exec_mode is not None and s.load_seconds is not None for s in ordered_samples
    )
    for sample in ordered_samples:
        if sample.exec_mode is not None:
            latest_exec_mode = sample.exec_mode
    for sample in working_samples:
        if sample.load_seconds is None:
            continue
        if sample.exec_mode is not None:
            by_exec[sample.exec_mode].append(sample.load_seconds)
        else:
            untyped_loads.append(sample.load_seconds)

    target_exec = execution_mode if execution_mode is not None else latest_exec_mode
    if target_exec in ("hot_reload", "warm_reuse"):
        exact = by_exec[target_exec][-7:]
        if exact:
            return float(statistics.median(exact)), True
        warm_pool = [
            s.load_seconds
            for s in working_samples
            if s.load_seconds is not None and s.exec_mode in ("hot_reload", "warm_reuse")
        ][-7:]
        if not warm_pool:
            warm_pool = [
                s.load_seconds
                for s in ordered_samples
                if s.load_seconds is not None and s.exec_mode in ("hot_reload", "warm_reuse")
            ][-7:]
        if warm_pool:
            return float(statistics.median(warm_pool)), True
        return 0.0, True

    if target_exec == "cold_start":
        cold_recent = by_exec["cold_start"][-7:]
        if not cold_recent:
            cold_recent = [
                s.load_seconds
                for s in ordered_samples
                if s.load_seconds is not None and s.exec_mode == "cold_start"
            ][-7:]
        if cold_recent:
            return float(statistics.median(cold_recent)), True
        fallback_untyped = untyped_loads or [
            s.load_seconds
            for s in ordered_samples
            if s.load_seconds is not None and s.exec_mode is None
        ]
        if not has_classified_load and fallback_untyped:
            return float(statistics.median(fallback_untyped[-7:])), True
        return None, False

    if untyped_loads:
        return float(statistics.median(untyped_loads[-7:])), True
    return None, False


def calibrate_experiment_duration_estimate(
    items: Sequence[ExplorationItem],
    evaluation_mode: EvaluationMode,
    *,
    execution_mode: ExecutionMode | None = None,
    explorer_expected_seconds: int | None = None,
    target_conditions: Sequence[str] = (),
    target_scopes: Sequence[str | None] = (),
    topology_key: str | None = None,
    required_units: int | None = None,
) -> tuple[int, bool]:
    """Return `(estimated_seconds, has_same_bucket_history)` stratified by `(rung, scope, exec_mode, topology_key)`.

    Calibration priority:
      1. When the exact 4D bucket `(rung, scope, exec_mode, topology_key)` (plus `target_conditions`
         and `required_units` when specified) already holds sufficient complete-sweep observations
         (`>= 2` samples when `explorer_expected_seconds > 0` was explicitly declared, or `>= 1`
         sample when omitted), returns that exact bucket's rolling 7-run median so repeated sweeps
         on the same workload anchor to ground-truth measurements.
      2. When `explorer_expected_seconds > 0` is explicitly declared and the exact 4D bucket lacks
         sufficient empirical sweeps (for example, moving from a `142s` scoped sub-problem to a
         `480s` full circuit or a heavier topology), preserves `explorer_expected_seconds` directly
         without bleeding unrelated short-bucket medians across scopes or topologies.
      3. When `explorer_expected_seconds` is omitted and the exact 4D bucket is empty, relaxes
         gracefully across `(rung, scope)` -> `(rung)` -> scaled cross-rung fallback.
    """
    ordered = _collect_historical_timing_samples(items)
    norm_mode = (evaluation_mode or "full").strip().lower() or "full"
    target_is_canon = is_canonical_evaluation_mode(norm_mode)
    target_scope_sig = _normalize_scope_signature(target_scopes, eval_mode=norm_mode)
    target_cond_sig = _normalize_condition_signature(target_conditions)
    target_topo = _normalize_topology_key(topology_key)
    target_units = max(1, int(required_units)) if required_units is not None else None
    has_explicit_pred = explorer_expected_seconds is not None and int(explorer_expected_seconds) > 0
    has_any_classified_exec = any(s.exec_mode is not None for s in ordered)
    target_family: Literal["cold", "warm"] | None = (
        "cold"
        if execution_mode == "cold_start"
        else ("warm" if execution_mode in ("hot_reload", "warm_reuse") else None)
    )

    def _matches_exec_family(
        sample_exec: ExecutionMode | None,
        family: Literal["cold", "warm"] | None,
    ) -> bool:
        if family is None:
            return True
        if family == "cold":
            return sample_exec == "cold_start" or (
                sample_exec is None and not has_any_classified_exec
            )
        return sample_exec in ("hot_reload", "warm_reuse")

    def _matches_rung(sample: _HistoricalTimingSample) -> bool:
        if sample.eval_mode == norm_mode:
            return True
        if ":" in norm_mode or ":" in sample.eval_mode:
            return False
        if norm_mode in ("full", "canonical"):
            return sample.is_canonical
        if norm_mode == "screen":
            return not sample.is_canonical
        return False

    exact_4d_pool = [
        s
        for s in ordered
        if _matches_rung(s)
        and s.scope_signature == target_scope_sig
        and s.topology_key == target_topo
        and _matches_exec_family(s.exec_mode, target_family)
        and (not target_cond_sig or s.condition_signature == target_cond_sig)
        and (target_units is None or s.required_units == target_units)
    ]
    load_est, load_matched = _resolve_expected_startup_load(
        ordered,
        execution_mode,
        topology_key=target_topo,
    )

    def _estimate_from_pool(
        pool: Sequence[_HistoricalTimingSample],
        *,
        min_samples: int,
    ) -> int | None:
        eval_vals = [
            s.active_eval_seconds
            for s in pool
            if s.complete_sweep and s.active_eval_seconds is not None
        ][-7:]
        if len(eval_vals) >= min_samples and (load_matched or target_family is None):
            combined = (load_est if load_est is not None else 0.0) + float(
                statistics.median(eval_vals)
            )
            return max(1, round(combined))
        whole_vals = [
            s.benchmark_seconds
            for s in pool
            if s.complete_sweep and _matches_exec_family(s.exec_mode, target_family)
        ][-7:]
        if not whole_vals and target_family is None:
            whole_vals = [s.benchmark_seconds for s in pool if s.benchmark_seconds > 0][-7:]
        if len(whole_vals) >= min_samples:
            return max(1, round(statistics.median(whole_vals)))
        return None

    min_exact_samples = 2 if has_explicit_pred else 1
    if (exact_est := _estimate_from_pool(exact_4d_pool, min_samples=min_exact_samples)) is not None:
        return exact_est, True

    if has_explicit_pred:
        return max(1, int(explorer_expected_seconds or 1)), False

    def _filter_relaxed_pool(
        pool: Sequence[_HistoricalTimingSample],
    ) -> list[_HistoricalTimingSample]:
        scoped = [s for s in pool if s.scope_signature == target_scope_sig]
        working = scoped if scoped else list(pool)
        topo_matched = [s for s in working if s.topology_key == target_topo]
        if topo_matched:
            working = topo_matched
        if target_cond_sig:
            exact_cond = [
                s
                for s in working
                if s.condition_signature == target_cond_sig
                and (target_units is None or s.required_units == target_units)
            ]
            if exact_cond:
                return exact_cond
            cond_only = [s for s in working if s.condition_signature == target_cond_sig]
            if cond_only:
                return cond_only
        if target_units is not None:
            unit_matched = [s for s in working if s.required_units == target_units]
            if unit_matched:
                return unit_matched
        return working

    mode_pool = _filter_relaxed_pool([s for s in ordered if _matches_rung(s)])
    if (relaxed_est := _estimate_from_pool(mode_pool, min_samples=1)) is not None:
        return relaxed_est, True
    if target_family == "cold":
        cold_eval_only = [
            s.active_eval_seconds for s in mode_pool if s.active_eval_seconds is not None
        ][-7:]
        if cold_eval_only:
            return max(1, round(float(statistics.median(cold_eval_only)))), False

    other_pool = [
        s
        for s in ordered
        if s.is_canonical != target_is_canon and s.scope_signature == target_scope_sig
    ] or [s for s in ordered if s.is_canonical != target_is_canon]
    scale = 2.5 if target_is_canon else 0.4
    floor_s = 60 if target_is_canon else 15
    other_eval = [s.active_eval_seconds for s in other_pool if s.active_eval_seconds is not None][
        -7:
    ]
    if other_eval and (load_matched or target_family is None):
        scaled_eval = float(statistics.median(other_eval)) * scale
        total = (load_est if load_est is not None else 0.0) + scaled_eval
        return max(floor_s, round(total)), False
    other_whole = [
        s.benchmark_seconds
        for s in other_pool
        if s.complete_sweep and _matches_exec_family(s.exec_mode, target_family)
    ][-7:]
    if not other_whole and target_family is None:
        other_whole = [s.benchmark_seconds for s in other_pool if s.benchmark_seconds > 0][-7:]
    if other_whole:
        return max(floor_s, round(statistics.median(other_whole) * scale)), False
    return (180 if target_is_canon else 60), False


def resolve_tracked_lease_duration_targets(
    items: Sequence[ExplorationItem],
    *,
    lease: ActiveExperimentLease,
    explorer_expected_seconds: int | None = None,
    target_conditions: Sequence[str] = (),
    target_scopes: Sequence[str | None] = (),
    topology_key: str | None = None,
    required_units: int | None = None,
    execution_mode: ExecutionMode | None = None,
    previous_execution_mode: ExecutionMode | None = None,
    previous_topology_key: str | None = None,
    explicit_estimated_seconds: int | None = None,
    remaining_seconds: int | None = None,
    now_monotonic: float | None = None,
    now_epoch: float | None = None,
) -> tuple[int, int | None]:
    """Return `(calibrated_baseline_seconds, live_target_seconds)` for an active lease.

    Keeps two orthogonal timing roles strictly separated:
      1. `calibrated_baseline_seconds` (`lease.estimated_seconds` & `ExplorationItem.estimated_seconds`):
         the immutable pre-run / launch-mode baseline for `(rung, scope, execution_mode, topology_key)`.
         Recalculates ONLY when `lease.estimated_seconds is None`, when `execution_mode` or
         `topology_key` newly arrives or changes, or when no same-bucket history exists yet and
         `Experimenter` supplies an initial `explicit_estimated_seconds`. Never ratchets upward
         with elapsed wall-clock polling so `Watchdog` overrun detection and post-run duration
         reconciliation always compare against the true pre-run baseline.
      2. `live_target_seconds` (`lease.live_target_seconds`): optional mid-run dynamic completion
         estimate (`elapsed + remaining_seconds`, or an explicit mid-run upward revision above the
         calibrated baseline) consumed solely by the live TUI display without overwriting
         `ExplorationItem.estimated_seconds`.
    """
    eff_exec_mode = execution_mode if execution_mode is not None else lease.execution_mode
    eff_topo = _normalize_topology_key(
        topology_key if topology_key is not None else lease.topology_key
    )
    prev_topo = (
        _normalize_topology_key(previous_topology_key)
        if previous_topology_key is not None
        else eff_topo
    )
    mode_changed = (
        execution_mode is not None and execution_mode != previous_execution_mode
    ) or (previous_topology_key is not None and eff_topo != prev_topo)
    calibrated, has_same_mode_history = calibrate_experiment_duration_estimate(
        items,
        lease.evaluation_mode,
        execution_mode=eff_exec_mode,
        explorer_expected_seconds=explorer_expected_seconds,
        target_conditions=target_conditions,
        target_scopes=target_scopes,
        topology_key=eff_topo,
        required_units=required_units,
    )
    has_explicit_explorer_pred = (
        explorer_expected_seconds is not None and int(explorer_expected_seconds) > 0
    )

    if lease.estimated_seconds is None or mode_changed:
        if (
            not has_same_mode_history
            and not has_explicit_explorer_pred
            and explicit_estimated_seconds is not None
            and int(explicit_estimated_seconds) > 0
        ):
            baseline_s = max(1, int(explicit_estimated_seconds))
        else:
            baseline_s = calibrated
    elif (
        not has_same_mode_history
        and not has_explicit_explorer_pred
        and explicit_estimated_seconds is not None
        and int(explicit_estimated_seconds) > 0
    ):
        baseline_s = max(1, int(explicit_estimated_seconds))
    else:
        baseline_s = max(1, int(lease.estimated_seconds))

    elapsed_s = (
        0
        if lease.co_lease_standby
        else lease.elapsed_seconds(now_monotonic=now_monotonic, now_epoch=now_epoch)
    )
    live_target: int | None = None if mode_changed else lease.live_target_seconds
    if remaining_seconds is not None and int(remaining_seconds) >= 0:
        live_target = max(1, elapsed_s + int(remaining_seconds))
    elif (
        explicit_estimated_seconds is not None
        and int(explicit_estimated_seconds) > baseline_s
        and (has_same_mode_history or has_explicit_explorer_pred)
    ):
        live_target = int(explicit_estimated_seconds)

    return baseline_s, live_target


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
            is_preserved_baseline_screen_cal = (
                eid == BASELINE_ID
                and not is_canonical_evaluation_mode(saved.evaluation_mode)
                and not saved.co_lease_standby
                and not saved.is_inline_fast_screen
                and (saved.pid is not None or bool(saved.cleanup_command))
                and any(m.status == "valid" for m in item.measurements)
            )
            if (
                item.status != "experimenting"
                and not saved.interrupted
                and not is_preserved_baseline_screen_cal
            ):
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
            exec_mode: ExecutionMode | None = saved.execution_mode or item.execution_mode
            if item.status in ("experimenting", "queued_for_experiment"):
                table.queued_modes[eid] = mode
            restored_estimate = (
                saved.estimated_seconds
                if saved.estimated_seconds is not None
                else (
                    item.estimated_seconds
                    if item.estimated_seconds is not None
                    else calibrate_experiment_duration_estimate(
                        pool_snapshot,
                        mode,
                        execution_mode=exec_mode,
                        explorer_expected_seconds=item.expected_duration_seconds,
                        target_conditions=[tm.condition for tm in item.target_metrics],
                        target_scopes=[tm.scope for tm in item.target_metrics],
                        topology_key=saved.topology_key or item.topology_key,
                        required_units=item.required_units,
                    )[0]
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
                execution_mode=exec_mode,
                topology_key=str(saved.topology_key or "default").strip() or "default",
                is_inline_fast_screen=bool(saved.is_inline_fast_screen),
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
                live_target_seconds=(
                    saved.live_target_seconds
                    if (saved.live_target_seconds is not None and saved.live_target_seconds > 0)
                    else None
                ),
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
        table.last_hardware_busy_elapsed = round(now_active_clock, 3)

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
