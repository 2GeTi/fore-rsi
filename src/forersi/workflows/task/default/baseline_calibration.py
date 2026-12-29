# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` reference auto-calibration, ancestor evidence anchors, and crash report helpers.

Owns the reference-parity and diagnostic-evidence helpers supporting `DeterministicEvalScheduler`
and `inline_fast_screen`:
  1. Incremental `#0` non-canonical ladder reference detection (`pending_baseline_calibration_rungs`,
     `notify_new_reference_condition_observed`) and leased-unit execution
     (`auto_calibrate_baseline_screen_on_leased_units`) with deduplication against canonical `#0`
     measurements and pause-safe process preservation.
  2. Read-only ancestor workspace and metric-anchor resolution (`resolve_primary_parent_workspace`,
     `build_ancestor_baselines_map`, `format_settled_item_comparisons`).
  3. Structured crash report synthesis (`write_candidate_crash_report`) when a candidate exits
     without writing `experiment_report.json`.
"""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Mapping, Sequence
from contextlib import suppress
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
from forersi.workflow_runtimes.evaluation.deterministic_runner import DeterministicEvalResult
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    DETERMINISTIC_EVAL_LOG_RELPATH,
    DeterministicEvalContract,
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
    split_evidence_locator,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EvaluationMode
from .lease_teardown import is_pid_alive
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "auto_calibrate_baseline_screen_on_leased_units",
    "build_ancestor_baselines_map",
    "format_settled_item_comparisons",
    "notify_new_reference_condition_observed",
    "pending_baseline_calibration_rungs",
    "resolve_primary_parent_workspace",
    "write_candidate_crash_report",
]

_ARTIFACTS_DIR_NAME = "artifacts"


def pending_baseline_calibration_rungs(
    scheduler: DeterministicEvalScheduler,
) -> tuple[str, ...]:
    """Return non-canonical ladder rungs needing priority `#0` reference calibration after `#0` settled.

    Purpose: identify uncalibrated non-canonical rungs so `#0` produces aligned `"reference"`
        parity rows whenever a contract defines screening rungs or candidates introduce new
        reference conditions.
    Caller: `DeterministicEvalScheduler._try_claim_pending_baseline_calibration`.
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
    Caller: `DeterministicEvalScheduler._run_unit_group_wave`.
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
        screen_res, _, _ = await scheduler.execute_leased_deterministic_run(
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
                f"Baseline `#0` fast-screen calibration cleanup failed: {screen_res.reason}",
                urgent_watchdog=(screen_res.kind == "tamper_detected"),
            )
            return [], ""
        if screen_res.kind == "tamper_detected":
            scheduler.trip_eval_fault(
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


def resolve_primary_parent_workspace(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve the on-disk checkout directory of `item`'s primary parent, if still present.

    Purpose: provide `{parent_workspace}` / `FRSI_PARENT_WORKSPACE` to off-lease pre-checks,
        deterministic runners, and cleanup command templates.
    Caller: `DeterministicEvalScheduler.run_item_precheck`,
        `DeterministicEvalScheduler.execute_leased_deterministic_run`,
        `DeterministicEvalScheduler._render_lease_cleanup_for_item`.
    Output and side effects: pure read-only lookup returning a resolved `Path` or `None`.
    Failure invariants: swallows missing parent records and returns `None` if reclaimed.
    """
    parent_id = item.provisioned_from_parent_id or (
        item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    )
    if not parent_id:
        return None
    with suppress(FileNotFoundError):
        parent_item = workflow.exploration_pool.get(parent_id)
        if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
            return Path(parent_item.code_workspace_path).resolve()
    return None


def build_ancestor_baselines_map(
    workflow: TaskDefaultWorkflow,
    exploration_id: str,
) -> dict[tuple[str, str, str], tuple[ParentMetricValue, ...]]:
    """Build `(condition, metric, unit) -> (ParentMetricValue, ...)` anchors across ancestors.

    Purpose: feed live `#0` and nearest-ancestor baseline values with verified evidence paths into
        progressive milestone early-stop checks and candidate crash reports.
    Caller: `DeterministicEvalScheduler.execute_leased_deterministic_run`.
    Output and side effects: pure read-only query over `workflow.exploration_pool`.
    Failure invariants: returns `{}` for `#0` or items without recorded ancestors.
    """
    pool_items = workflow.exploration_pool.list()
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
                    evidence=_resolve_ancestor_evidence_path(
                        workflow,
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
                    evidence=_resolve_ancestor_evidence_path(
                        workflow,
                        anchor.resolved_id,
                        anc_item,
                        anchor.evidence,
                    ),
                )
            )
        if resolved_rows:
            mapping[(ckey[0], ckey[1], ckey[2])] = tuple(resolved_rows)
    return mapping


def write_candidate_crash_report(
    *,
    item: ExplorationItem,
    item_dir: Path,
    result: DeterministicEvalResult,
    planned_execution_mode: ExecutionMode,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> None:
    """Synthesize a structured `experiment_report.json` when a candidate crashes without one.

    Purpose: ensure crashed candidates still settle cleanly through standard report publication
        with `status="failed"` rows, ancestor references, and the deterministic log path.
    Caller: `DeterministicEvalScheduler._run_unit_group_wave`, `execute_inline_fast_screen`
        (via `asyncio.to_thread`).
    Output and side effects: atomically writes `<item_dir>/experiment_report.json` with `0o600`
        permissions.
    Failure invariants: pure file write; leaves pool state untouched until report publication runs.
    """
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
        experiment_summary=" ".join(f"Candidate evaluation failed: {result.reason}".split())[:240],
        resources_released=True,
        measurements=failed_rows,
    )
    write_private_text(
        item_dir / EXPERIMENT_REPORT_FILENAME,
        submission.model_dump_json(indent=2) + "\n",
    )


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


def _resolve_ancestor_evidence_path(
    workflow: TaskDefaultWorkflow,
    anc_id: str,
    anc_item: ExplorationItem,
    raw_evidence: str,
) -> str:
    ref_dir = workflow.exploration_pool.item_directory(anc_id, anc_item.name)
    raw_ev = raw_evidence.strip()
    if raw_ev and not Path(raw_ev).is_absolute():
        direct_cand = (ref_dir / raw_ev).resolve()
        if direct_cand.exists():
            return str(direct_cand)
    ev_base, ev_frag = split_evidence_locator(raw_ev)
    if ev_base and not Path(ev_base).is_absolute():
        cand_ev = (ref_dir / ev_base).resolve()
        if cand_ev.is_file() if ev_frag else cand_ev.exists():
            return f"{cand_ev}{ev_frag}"
        if (ref_dir / EXPERIMENT_REPORT_FILENAME).is_file():
            return str((ref_dir / EXPERIMENT_REPORT_FILENAME).resolve())
        return f"exploration #{anc_id} recorded measurement"
    return raw_ev or f"exploration #{anc_id}"
