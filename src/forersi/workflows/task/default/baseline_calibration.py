# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` reference auto-calibration and inline settled comparison formatting.

Owns the `#0` non-canonical ladder reference parity plane supporting `DeterministicEvalScheduler`,
`WaveRunnerPool`, and `inline_fast_screen`:
  1. Incremental `#0` non-canonical ladder reference detection (`pending_baseline_calibration_rungs`,
     `notify_new_reference_condition_observed`) and leased-unit execution
     (`auto_calibrate_baseline_screen_on_leased_units`) with deduplication against canonical `#0`
     measurements and pause-safe process preservation.
  2. Read-only comparison delta formatting (`format_settled_item_comparisons`) for inline
     fast-screen turn responses.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    PRIVATE_EVAL_SUBDIR,
    DeterministicEvalContract,
    private_eval_directory_for_item,
)
from forersi.workflow_runtimes.evaluation.metrics import format_recorded_measurement_comparisons
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EvaluationMode
from .deterministic_execution import execute_leased_deterministic_run
from .lease_teardown import is_pid_alive
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "auto_calibrate_baseline_screen_on_leased_units",
    "format_settled_item_comparisons",
    "notify_new_reference_condition_observed",
    "pending_baseline_calibration_rungs",
]

_ARTIFACTS_DIR_NAME = "artifacts"


def pending_baseline_calibration_rungs(
    scheduler: DeterministicEvalScheduler,
) -> tuple[str, ...]:
    """Return non-canonical ladder rungs needing priority `#0` reference calibration after `#0` settled.

    Purpose: identify uncalibrated non-canonical rungs so `#0` produces aligned `"reference"`
        parity rows whenever a contract defines screening rungs or candidates introduce new
        reference conditions.
    Caller: `DeterministicEvalScheduler.has_pending_work`,
        `WaveAffinityPlanner._try_claim_pending_baseline_calibration`.
    Output and side effects: pure read-only inspection of `scheduler.contract`, `active_leases`,
        `attempted_baseline_cal_rungs`, and `exploration_pool`.
    Failure invariants: returns `()` when `#0` is absent, non-mature, already leased, or lacks
        canonical `valid` rows.
    """
    contract = scheduler.contract
    if contract is None or scheduler.fault_reason is not None:
        return ()
    if BASELINE_ID in scheduler.table.active_leases:
        return ()
    try:
        base_item = scheduler.workflow.exploration_pool.get(BASELINE_ID)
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
    pool_items = scheduler.workflow.exploration_pool.list()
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
        if key in scheduler.attempted_baseline_cal_rungs:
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


def notify_new_reference_condition_observed(
    scheduler: DeterministicEvalScheduler,
    measurements: Sequence[ExperimentMetricResult],
) -> None:
    """Trigger priority `#0` incremental reference re-calibration when a new reference condition appears.

    Purpose: clear prior attempt markers for any rung covering a newly observed candidate reference
        `(condition, metric)` missing from `#0`, then wake the wave supervisor to calibrate it.
    Caller: `DeterministicEvalScheduler.on_new_reference_condition_observed` (invoked on report
        publication).
    Output and side effects: removes matching rung keys from `scheduler.attempted_baseline_cal_rungs`
        and wakes the wave supervisor and queue when gaps exist.
    Failure invariants: no-op if contract is inactive/faulted or `#0` has no canonical `valid` row.
    """
    contract = scheduler.contract
    if contract is None or scheduler.fault_reason is not None:
        return
    try:
        base_item = scheduler.workflow.exploration_pool.get(BASELINE_ID)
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
            scheduler.attempted_baseline_cal_rungs.discard(row.rung_id.strip().lower())
        else:
            for rung in contract.calibration_rungs_for_baseline():
                scheduler.attempted_baseline_cal_rungs.discard(rung.rung_id.lower())
    scheduler.ensure_wave_supervisor()
    scheduler.table.notify_queue()


async def auto_calibrate_baseline_screen_on_leased_units(
    scheduler: DeterministicEvalScheduler,
    *,
    contract: DeterministicEvalContract,
    unit_group: tuple[str, ...],
    calibration_mode: EvaluationMode = "screen",
    reattach_pid: int | None = None,
    prior_elapsed_seconds: float = 0.0,
) -> tuple[list[ExperimentMetricResult], str]:
    """Run `#0` non-canonical ladder calibration on leased units when distinct from canonical `#0`.

    Purpose: execute a screening/proxy rung against baseline `#0` in a temporary staging directory,
        copy its artifacts under `#0/artifacts/baseline_*`, filter out rows already covered by
        canonical `#0` valid metrics, and return normalized `"reference"` rows for persistence.
    Caller: `WaveRunnerPool._handle_settled_wave_result`,
        `WaveRunnerPool._run_standalone_baseline_calibration`.
    Output and side effects: executes a read-locked 0-token run on `unit_group`, updates
        `resident_topology_by_group`, copies calibration artifacts into `#0`'s item directory,
        and cleans up `<runtime>/eval_tmp/baseline_screen_cal` unless preserved on pause cancel.
    Failure invariants: quarantines dirty leases and trips eval fault if cleanup fails or tamper
        is detected; on `asyncio.CancelledError` during a resumable pause with a live PID, preserves
        `baseline_screen_cal` and updates `base_lease.evaluation_mode` for clean reattachment.
    """
    if scheduler.fault_reason is not None or scheduler.contract is None:
        return [], ""
    base_lease = scheduler.table.active_leases.get(BASELINE_ID)
    unit_set = set(unit_group)
    if (base_lease is not None and base_lease.interrupted) or any(
        other.interrupted and bool(unit_set.intersection(other.units))
        for other in scheduler.table.active_leases.values()
    ):
        return [], ""
    workflow = scheduler.workflow
    try:
        base_item = workflow.exploration_pool.get(BASELINE_ID)
    except FileNotFoundError:
        return [], ""
    base_dir = workflow.exploration_pool.item_directory(BASELINE_ID, base_item.name)
    base_rep_file = base_dir / EXPERIMENT_REPORT_FILENAME
    has_settled_base = any(m.status == "valid" for m in base_item.measurements)
    if not base_rep_file.is_file() and not has_settled_base:
        return [], ""

    eff_lease = base_lease or ActiveExperimentLease(
        item_id=BASELINE_ID,
        owner=AUTO_EVAL_AGENT_NAME,
        units=unit_group,
        unit_descriptions={},
        evaluation_mode=calibration_mode,
    )
    group_label = ",".join(unit_group)
    resident_topo = scheduler.resident_topology_by_group.get(group_label)
    topo_key = resident_topo or "default"
    calib_dir = (workflow.runtime_directory / "eval_tmp" / "baseline_screen_cal").resolve()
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
        screen_res, _, _ = await execute_leased_deterministic_run(
            scheduler,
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
        scheduler.update_resident_topology(unit_group, screen_res)

        if not screen_res.cleanup_ok:
            scheduler.quarantine_dirty_lease(
                BASELINE_ID,
                reason="baseline_screen_calibration",
                cleanup_detail=screen_res.cleanup_detail or screen_res.reason,
                rendered_cleanup=screen_res.rendered_cleanup_command,
            )
            scheduler.trip_eval_fault(
                f"Baseline `#0` fast-screen calibration cleanup failed: {screen_res.reason}"
            )
            return [], ""
        if screen_res.kind == "tamper_detected":
            scheduler.trip_eval_fault(
                f"Baseline `#0` fast-screen calibration tamper_detected: {screen_res.reason}"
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
        safe_rung_dir = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in eff_rung_id)
        rel_cal_dir = (
            "baseline_screen_calibration"
            if safe_rung_dir in ("", "screen")
            else f"baseline_calibration_{safe_rung_dir}"
        )
        cal_dst = base_dir / _ARTIFACTS_DIR_NAME / rel_cal_dir
        if (cal_src := calib_dir / _ARTIFACTS_DIR_NAME).is_dir():
            await asyncio.to_thread(shutil.rmtree, cal_dst, True)
            await asyncio.to_thread(shutil.copytree, cal_src, cal_dst)
        cal_priv_src = calib_dir / PRIVATE_EVAL_SUBDIR
        priv_dst = (
            private_eval_directory_for_item(workflow.session_directory, BASELINE_ID) / rel_cal_dir
        )

        def _sync_private_eval_calibration() -> None:
            if not cal_priv_src.is_dir() or not any(cal_priv_src.iterdir()):
                return
            priv_dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.rmtree(priv_dst, ignore_errors=True)
            shutil.copytree(cal_priv_src, priv_dst)

        await asyncio.to_thread(_sync_private_eval_calibration)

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
            scheduler.should_preserve_process_on_cancel()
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


def format_settled_item_comparisons(
    workflow: TaskDefaultWorkflow,
    exploration_id: str,
) -> list[str]:
    """Format settled measurement deltas against parent, `#0`, and `reference_landmarks.json`.

    Purpose: give `Explorer` immediate, structured quantitative feedback at the end of an inline
        fast-screen turn.
    Caller: `execute_inline_fast_screen` (via `asyncio.to_thread`).
    Output and side effects: pure read-only formatting returning a list of comparison lines.
    Failure invariants: returns `[]` when the item is missing or has no recorded measurements.
    """
    pool_items = workflow.exploration_pool.list()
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
        read_reference_landmarks(workflow.session_directory),
    )
    return [*rows, *notes]
