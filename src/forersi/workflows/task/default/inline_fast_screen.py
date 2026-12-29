# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Non-exclusive `<= 300s` in-process `Explorer` fast-screen evaluation channel.

Owns eligibility gating, 4D-bucket rung duration estimation, and end-to-end execution of
non-exclusive read-only ladder screens run directly inside an `Explorer` turn without waking
`Experimenter` or disturbing higher-priority queued benchmarks:

    can_run_inline_fast_screen (non-#0, no shared/ writer, non-exclusive, t_rung <= 300s,
                                free units cover candidate + all higher-priority tier < 2 runs)
        --> execute_inline_fast_screen
            --> await_ancestor_settlements
            --> claim_units(is_inline_fast_screen=True) under wave_dispatch_lock
            --> release wave_dispatch_lock --> off-lease pre-check
                +-- [invalid]      --> bounce back to Explorer in-turn with guidance
                +-- [infra_fault]  --> release/requeue + trip_eval_fault
            --> execute_leased_deterministic_run(inline=True) under shared_rw_lock.read_lock()
                +-- [cleanup fail] --> quarantine_dirty_lease + trip_eval_fault
                +-- [tamper]       --> bounce + urgent Watchdog fault + raise ValueError
                +-- [bounced]      --> return log path & next_guidance
                +-- [crashed]      --> write_candidate_crash_report (+ fault at >= 2 consecutive)
                +-- [settled]      --> publish_report_from_disk_async + return deltas & guidance
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.ladder import (
    DETERMINISTIC_EVAL_LOG_RELPATH,
    MAX_INLINE_FAST_SCREEN_SECONDS,
)
from forersi.workflow_runtimes.evaluation.report import EXPERIMENT_REPORT_FILENAME

from .baseline_calibration import format_settled_item_comparisons
from .checkpoint import EXPLORERS_WORKGROUP_NAME, EvaluationMode
from .deterministic_execution import (
    execute_leased_deterministic_run,
    write_candidate_crash_report,
)
from .deterministic_wave_planner import run_item_precheck
from .experiment_timing import calibrate_experiment_duration_estimate

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler

__all__ = [
    "can_run_inline_fast_screen",
    "execute_inline_fast_screen",
]

_ARTIFACTS_DIR_NAME = "artifacts"


def _estimate_fast_screen_seconds(
    scheduler: DeterministicEvalScheduler,
    evaluation_mode: EvaluationMode = "screen",
    *,
    explorer_expected_seconds: int | None = None,
    target_scopes: Sequence[str | None] = (),
    topology_key: str | None = None,
) -> float | None:
    """Return empirical 4D-bucket rung median, explicit candidate duration, or `declared_seconds`."""
    contract = scheduler.contract
    if (
        contract is None
        or contract.is_canonical_mode(evaluation_mode)
        or not contract.command_for(evaluation_mode)
    ):
        return None
    rung = contract.resolve_rung(evaluation_mode)
    eff_scopes = tuple(target_scopes) if target_scopes else ((rung.scope,) if rung else ())
    pool_items = scheduler.workflow.exploration_pool.list()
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
    return contract.declared_seconds_for(evaluation_mode)


def can_run_inline_fast_screen(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    *,
    evaluation_mode: EvaluationMode = "screen",
    required_units: int = 1,
) -> bool:
    """Return `True` when a non-exclusive `t_rung <= 300s` ladder rung can run in-process.

    Purpose: verify that inline execution will not contend with `#0`, exclusive resident services,
        active/pending `shared/` writers, or higher-priority (`tier < 2`) queued evaluations.
    Caller: `DeterministicEvalScheduler.can_run_inline_fast_screen`, `execute_inline_fast_screen`,
        `ExplorerAgent`, `ExplorerPoolDriver`.
    Output and side effects: pure read-only eligibility decision with zero state mutation.
    Failure invariants: returns `False` conservatively whenever prerequisites or free-unit headroom
        are unsatisfied.
    """
    eid = exploration_id.strip()
    contract = scheduler.contract
    if (
        eid == BASELINE_ID
        or scheduler.is_draining_for_shared_write
        or contract is None
        or contract.is_canonical_mode(evaluation_mode)
        or not scheduler.can_evaluate(eid, evaluation_mode=evaluation_mode)
    ):
        return False
    if contract.exclusive_service:
        return False

    exp_dur: int | None = None
    item_scopes: tuple[str | None, ...] = ()
    item_topo: str | None = None
    with suppress(FileNotFoundError):
        cand_item = scheduler.workflow.exploration_pool.get(eid)
        exp_dur = cand_item.expected_duration_seconds
        item_scopes = tuple(tm.scope for tm in cand_item.target_metrics if tm.scope)
        item_topo = cand_item.topology_key

    screen_sec = _estimate_fast_screen_seconds(
        scheduler,
        evaluation_mode,
        explorer_expected_seconds=exp_dur,
        target_scopes=item_scopes,
        topology_key=item_topo,
    )
    if screen_sec is None or screen_sec > MAX_INLINE_FAST_SCREEN_SECONDS:
        return False

    needed = max(1, min(int(required_units or 1), max(1, len(scheduler.table.resource_units))))
    free_now = scheduler.table.free_units()
    if len(free_now) < needed:
        return False
    higher_priority_units = 0
    for qid in scheduler.table.ordered_queued_ids(exclude_deferred=True):
        if qid == eid:
            continue
        with suppress(FileNotFoundError):
            q_item = scheduler.workflow.exploration_pool.get(qid)
            if scheduler.table.queue_priority_tier(qid, q_item) < 2:
                higher_priority_units += max(1, int(q_item.required_units or 1))
    return (len(free_now) - needed) >= higher_priority_units


async def execute_inline_fast_screen(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    *,
    explorer_name: str,
    evaluation_mode: EvaluationMode = "screen",
    required_units: int = 1,
    rounds_used_after: int = 1,
    max_rounds_in_turn: int = 4,
) -> dict[str, object] | None:
    """Execute a non-exclusive `t_rung <= 300s` read-only ladder screen in-process for `Explorer`.

    Purpose: run a bounded fast screen directly inside an `Explorer` tool turn so valid candidates
        see immediate baseline deltas and can refine or fast-track to formal evaluation without an
        extra queue wait or LLM handoff.
    Caller: `DeterministicEvalScheduler.execute_inline_fast_screen` (invoked by `ExplorerAgent`).
    Output and side effects: claims and releases an inline lease on `scheduler.table`, writes
        artifacts/report on disk, publishes settled measurements to `exploration_pool`, updates
        checkpoint state, and returns a structured payload (or `None` to fall back to async queue).
    Failure invariants: releases `wave_dispatch_lock` before any pre-check or read-locked run;
        on cancellation/exception releases un-interrupted leases and restores `"exploring"` status,
        quarantines dirty units when `cleanup_command` fails, and aborts immediately on pause
        (never preserving inline fast-screen processes across pause).
    """
    table = scheduler.table
    workflow = scheduler.workflow
    eid = exploration_id.strip()
    try:
        pre_item = workflow.exploration_pool.get(eid)
    except FileNotFoundError:
        return None
    await scheduler.runners.await_ancestor_settlements(pre_item)

    contract = scheduler.contract
    if contract is None or not can_run_inline_fast_screen(
        scheduler,
        eid,
        evaluation_mode=evaluation_mode,
        required_units=required_units,
    ):
        return None

    # Stage: reserve free units atomically under `wave_dispatch_lock`, then drop the lock before
    # running pre-checks or acquiring `shared_rw_lock.read_lock()`.
    inline_owner = f"{EXPLORERS_WORKGROUP_NAME}/{explorer_name}"
    needed = max(1, min(int(required_units or 1), max(1, len(table.resource_units))))
    async with scheduler.wave_dispatch_lock:
        if not can_run_inline_fast_screen(
            scheduler,
            eid,
            evaluation_mode=evaluation_mode,
            required_units=needed,
        ):
            return None
        chosen_units = list(table.free_units()[:needed])
        table.queued_modes[eid] = evaluation_mode
        try:
            lease = table.claim_units(
                eid,
                owner=inline_owner,
                resource_ids=chosen_units,
                note=f"0-token inline read-only ladder ({evaluation_mode})",
                experimenter_model=None,
                is_inline_fast_screen=True,
            )
        except ValueError:
            return None
        scheduler.clear_aborted(eid)

    lease_settled = False
    try:
        item = workflow.exploration_pool.get(eid)
        await scheduler.runners.await_ancestor_settlements(item)
        if (
            scheduler.contract is None
            or scheduler.fault_reason is not None
            or scheduler.is_draining_for_shared_write
        ):
            table.release_item_lease(eid, requeue=True)
            lease_settled = True
            return None

        # Stage: off-lease pre-check before launching subprocess on claimed units.
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
        precheck = await run_item_precheck(
            scheduler,
            contract,
            item,
            evaluation_mode=evaluation_mode,
            resident_topology=None,
        )
        if (
            precheck is None
            or scheduler.contract is None
            or scheduler.fault_reason is not None
            or scheduler.is_draining_for_shared_write
        ):
            table.release_item_lease(eid, requeue=True)
            lease_settled = True
            return None
        if precheck.is_infra_fault:
            table.release_item_lease(eid, requeue=True)
            lease_settled = True
            scheduler.trip_eval_fault(
                f"Inline fast-screen pre-check fault on `#{eid}`: {precheck.bounce_reason}"
            )
            return None
        if not precheck.ok:
            table.return_queued_item(
                eid,
                reason=precheck.bounce_reason or "Rejected by pre-check.",
                retire=False,
            )
            lease_settled = True
            workflow.save_checkpoint()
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

        # Stage: execute inline 0-token run under `shared_rw_lock` read protection.
        planned_exec = precheck.explicit_execution_mode or "cold_start"
        table.claim_units(
            eid,
            owner=inline_owner,
            resource_ids=list(lease.units),
            note=lease.note,
            experimenter_model=None,
            execution_mode=planned_exec,
            topology_key=precheck.topology_key,
            is_inline_fast_screen=True,
        )
        (
            result,
            ancestors_baselines,
            started_mono,
        ) = await execute_leased_deterministic_run(
            scheduler,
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
        scheduler.clear_aborted(eid)
        scheduler.update_resident_topology(tuple(lease.units), result)

        # Stage: reconcile cleanup integrity, faults, bounces, crashes, and report publication.
        if not result.cleanup_ok:
            scheduler.quarantine_dirty_lease(
                eid,
                reason="inline_fast_screen",
                cleanup_detail=result.cleanup_detail or result.reason,
                rendered_cleanup=result.rendered_cleanup_command,
            )
            lease_settled = True
            scheduler.trip_eval_fault(
                f"Inline fast-screen cleanup failed on `#{eid}` ({result.kind}): {result.reason}",
                urgent_watchdog=(result.kind == "tamper_detected"),
            )
            return None

        if result.kind == "tamper_detected":
            table.return_queued_item(
                eid,
                reason=f"Read-only evaluation integrity violation: {result.reason}",
                retire=False,
            )
            lease_settled = True
            scheduler.trip_eval_fault(
                f"Inline fast-screen tamper_detected on `#{eid}`: {result.reason}",
                urgent_watchdog=True,
            )
            raise ValueError(
                f"Read-only evaluation integrity check failed ({result.reason}). "
                "Candidate measurement was discarded and `shared/` read-only locks were restored."
            )
        if result.kind in ("infra_fault", "cancelled"):
            table.release_item_lease(eid, requeue=True)
            lease_settled = True
            if result.kind == "infra_fault":
                scheduler.trip_eval_fault(
                    f"Inline fast-screen infra_fault on `#{eid}`: {result.reason}"
                )
            return None
        if result.kind == "candidate_bounced":
            table.return_queued_item(eid, reason=result.reason, retire=False)
            lease_settled = True
            workflow.save_checkpoint()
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
                write_candidate_crash_report,
                item=item,
                item_dir=item_dir,
                result=result,
                planned_execution_mode=planned_exec,
                ancestor_baselines=ancestors_baselines,
            )
            crashes = scheduler.increment_consecutive_crashes()
            if crashes >= 2:
                scheduler.trip_eval_fault(
                    f"{crashes} consecutive candidate crashes without "
                    f"`{EXPERIMENT_REPORT_FILENAME}` (latest inline screen on `#{eid}`: {result.reason})."
                )
        else:
            scheduler.reset_consecutive_crashes()

        try:
            submission = await table.reports.publish_report_from_disk_async(
                eid,
                experimenter_name=inline_owner,
                experimenter_model=None,
                fallback_started_monotonic=started_mono,
            )
        except (ValueError, OSError, RuntimeError) as val_err:
            table.release_item_lease(eid, requeue=True)
            lease_settled = True
            scheduler.trip_eval_fault(
                f"Inline fast-screen report validation failed on `#{eid}`: {val_err}"
            )
            return None
        lease_settled = True
    finally:
        if not lease_settled:
            scheduler.clear_aborted(eid)
            cur_lease = table.active_leases.get(eid)
            if cur_lease is not None and not cur_lease.interrupted:
                table.release_item_lease(eid, requeue=False)
                with suppress(FileNotFoundError):
                    workflow.exploration_pool.update(
                        eid,
                        status="exploring",
                        estimated_seconds=None,
                    )
            elif cur_lease is not None and cur_lease.interrupted:
                scheduler.trip_eval_fault(
                    f"Inline fast-screen aborted with unconfirmed cleanup on `#{eid}`: "
                    f"{cur_lease.last_cleanup_status}"
                )

    workflow.save_checkpoint()
    comparison_lines = await asyncio.to_thread(format_settled_item_comparisons, workflow, eid)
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
