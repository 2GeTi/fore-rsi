# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-run 0-token lease execution, deferred read-lock rendering, SSH retries, and resume cleanup.

Owns the single-execution plane beneath `DeterministicEvalScheduler`, `WaveRunnerPool`,
`inline_fast_screen`, and `baseline_calibration` without importing any higher-layer wave planner
or runner module:
  1. `execute_leased_deterministic_run`: acquires `shared_rw_lock.read_lock()`, refreshes the
     latest `DeterministicEvalContract` and lazily renders `lease.cleanup_command` inside the
     read lock, executes `execute_deterministic_evaluation`, retries clean transient SSH exit-255
     disconnects up to twice at zero tokens with interruptible backoff, and records active-work
     spans plus `activity.jsonl` rows with pause-safe PID preservation.
  2. Unified `EvalCommandContext` & cleanup helpers (`render_lease_cleanup_for_item`,
     `run_item_lease_cleanup`, `reconcile_pending_resume_cleanups`,
     `requeue_unsettled_item_to_front`).
  3. Read-only ancestor workspace/baseline resolution (`resolve_primary_parent_workspace`,
     `build_ancestor_baselines_map`) and crash report synthesis (`write_candidate_crash_report`).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.deterministic_runner import (
    DeterministicEvalResult,
    execute_deterministic_evaluation,
)
from forersi.workflow_runtimes.evaluation.ladder import (
    DEFAULT_MILESTONES_RELPATH,
    DETERMINISTIC_EVAL_LOG_RELPATH,
    DeterministicEvalContract,
    EvalCommandContext,
    render_deterministic_command,
)
from forersi.workflow_runtimes.evaluation.metrics import (
    ComparisonKey,
    comparison_key,
    compute_ancestors_map,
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
from forersi.workflow_runtimes.monitoring.activity_log import ActivityRecord, append_activity_record

from .checkpoint import EvaluationMode, is_canonical_evaluation_mode
from .experiment_timing import open_queue_wait, pop_active_lease_and_advance_standby
from .lease_teardown import is_pid_alive, resolve_cleanup_item_paths, run_lease_cleanup_command
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "build_ancestor_baselines_map",
    "execute_leased_deterministic_run",
    "reconcile_pending_resume_cleanups",
    "render_lease_cleanup_for_item",
    "requeue_unsettled_item_to_front",
    "resolve_primary_parent_workspace",
    "run_item_lease_cleanup",
    "write_candidate_crash_report",
]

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


# ------------------------------------------------------------------
# Primary single-run execution and resume cleanup reconciliation
# ------------------------------------------------------------------


async def execute_leased_deterministic_run(
    scheduler: DeterministicEvalScheduler,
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
    """Run one leased 0-token evaluation under `shared_rw_lock` read access with SSH retries.

    Purpose: refresh `scheduler.contract` and lazily render `lease.cleanup_command` inside
        `shared_rw_lock.read_lock()`, execute `execute_deterministic_evaluation`, retry clean
        transient SSH exit-255 disconnects up to twice with interruptible backoff (3s / 8s) at
        zero tokens, and record active-work spans plus `activity.jsonl` rows.
    Caller: `WaveRunnerPool._run_unit_group_wave`, `execute_inline_fast_screen`,
        `auto_calibrate_baseline_screen_on_leased_units`.
    Output and side effects: updates `lease.cleanup_command`, `lease.experiment_commands`,
        `lease.pid`, active-work clock spans, and `activity.jsonl`; returns
        `(result, ancestors_baselines, started_monotonic)`.
    Failure invariants: never called while holding `wave_dispatch_lock`; `read_lock()` releases
        symmetrically before backoff sleep and on cancellation; preserves live PIDs strictly on
        non-inline resumable pauses (`should_preserve_process_on_cancel()`).

    Execution flow:
        open active-work span (non-inline)
            --> loop (up to 2 transient SSH transport retries):
                acquire shared_rw_lock.read_lock()
                    --> re-check contract / fault / stop / abort
                    --> lazily render lease.cleanup_command & bind experiment_commands
                    --> execute_deterministic_evaluation(...)
                release read_lock()
                +-- [clean SSH exit-255 / disconnect & retries left]
                    --> interruptible backoff sleep (3s, 8s) --> re-check contract/stop --> retry
                +-> break
        [CancelledError] --> preserve live PID only on non-inline resumable pause --> re-raise
        finally: clear dead PID + close active-work span + append activity.jsonl
    """
    workflow = scheduler.workflow
    eid = lease.item_id
    ws_path = (
        Path(item.code_workspace_path).resolve()
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
        else None
    )
    parent_ws = resolve_primary_parent_workspace(workflow, item)
    ancestors_baselines = build_ancestor_baselines_map(workflow, eid)
    started_clock = workflow.sample_active_work_clock()
    started_mono = time.monotonic()

    def _bind_pid(pid: int) -> None:
        lease.pid = pid
        workflow.publish_agent_states()

    async def _run_cleanup(rendered_cleanup_cmd: str, cleanup_reason: str) -> tuple[bool, str]:
        if eid in scheduler.aborted_eval_items and eid not in scheduler.table.active_leases:
            return True, "already_cleaned_by_lease_teardown"
        return await run_item_lease_cleanup(
            scheduler,
            exploration_id=eid,
            cleanup_command=rendered_cleanup_cmd,
            reason=cleanup_reason,
            leased_units=lease.units,
            evaluation_mode=evaluation_mode,
            execution_mode=planned_exec,
            topology_key=topology_key,
            contract=active_contract,
            item_directory=item_dir,
            workspace_path=ws_path,
            parent_workspace_path=parent_ws,
            resident_topology=resident_topology,
        )

    def _on_cleanup_result(ok: bool, detail: str, rendered_cmd: str) -> None:
        if rendered_cmd:
            lease.cleanup_command = rendered_cmd
        if not ok:
            scheduler.quarantine_dirty_lease(
                eid,
                reason=activity_step,
                cleanup_detail=detail,
                rendered_cleanup=rendered_cmd,
            )
            scheduler.trip_eval_fault(
                f"Deterministic evaluator cleanup failed on `#{eid}` ({activity_step}): {detail}"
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
        workflow.begin_member_active_work((eid,), started_at_elapsed=active_span_start)
        active_span_opened = True

    preserved_on_cancel = False
    attempt = 0
    cur_reattach = reattach_pid
    cur_prior_elapsed = prior_elapsed_seconds
    active_contract = contract
    result: DeterministicEvalResult | None = None
    try:
        while True:
            async with scheduler.shared_rw_lock.read_lock():
                latest_contract = _active_contract_for_launch(scheduler, eid, evaluation_mode)
                if latest_contract is None:
                    result = _cancelled_result(
                        result,
                        "Evaluation skipped before launch because contract or stop "
                        "state changed while waiting for `shared/` read lock.",
                    )
                    break
                active_contract = latest_contract
                if active_contract.cleanup_command:
                    cleanup_ctx = _build_eval_command_context(
                        workflow=workflow,
                        contract=active_contract,
                        exploration_id=eid,
                        evaluation_mode=evaluation_mode,
                        leased_units=lease.units,
                        item_directory=item_dir,
                        workspace_path=ws_path,
                        parent_workspace_path=parent_ws,
                        resident_topology=resident_topology,
                        expected_execution_mode=planned_exec,
                        topology_key=topology_key,
                    )
                    lease.cleanup_command = render_deterministic_command(
                        active_contract.cleanup_command, cleanup_ctx
                    )[0]
                else:
                    lease.cleanup_command = ""
                if cmd_tmpl := (active_contract.command_for(evaluation_mode) or ""):
                    lease.experiment_commands = (cmd_tmpl,)
                workflow.publish_agent_states()
                result = await execute_deterministic_evaluation(
                    contract=active_contract,
                    manifest=scheduler.readonly_manifest,
                    session_directory=workflow.session_directory,
                    shared_directory=workflow.shared_directory,
                    runtime_directory=workflow.runtime_directory,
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
                    should_abort=lambda: _should_abort_run(scheduler, eid, inline=inline),
                    preserve_process_on_cancel=(
                        None if inline else scheduler.should_preserve_process_on_cancel
                    ),
                    run_cleanup_fn=_run_cleanup,
                    on_cleanup_result=_on_cleanup_result,
                )
            if (
                attempt >= _SSH_TRANSPORT_MAX_RETRIES
                or workflow.should_stop_execution()
                or eid in scheduler.aborted_eval_items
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
                    workflow.wait_for_first_signal(
                        workflow.stop_requested.wait(),
                        workflow.task.wait_for_stop(),
                    ),
                    timeout=backoff,
                )
            if _active_contract_for_launch(scheduler, eid, evaluation_mode) is None:
                result = _cancelled_result(
                    result,
                    "Evaluation retry skipped because contract or stop state changed "
                    "during transient SSH retry backoff.",
                )
                break
            cur_reattach = None
            cur_prior_elapsed = 0.0
    except asyncio.CancelledError:
        preserved_on_cancel = bool(
            not inline and scheduler.should_preserve_process_on_cancel() and is_pid_alive(lease.pid)
        )
        raise
    finally:
        if not preserved_on_cancel and not is_pid_alive(lease.pid):
            lease.pid = None
        ended_clock = workflow.sample_active_work_clock()
        if active_span_opened:
            workflow.end_member_active_work_span(eid, ended_at_elapsed=ended_clock)
        _record_eval_activity_span(
            workflow,
            workgroup=activity_workgroup,
            agent=activity_agent,
            role=activity_role,
            step=activity_step,
            exploration_id=eid,
            started_clock=started_clock,
            ended_clock=ended_clock,
        )
    assert result is not None
    return result, ancestors_baselines, started_mono


async def reconcile_pending_resume_cleanups(scheduler: DeterministicEvalScheduler) -> None:
    """Verify `cleanup_command` on offline-exited leases before freeing units on `forersi resume`.

    Purpose: prevent hardware collisions after a paused session resumes with dead local PIDs by
        running each lease's rendered `cleanup_command` before returning the item to the queue.
    Caller: `WaveRunnerPool._run_wave_supervisor`.
    Output and side effects: on exit 0 pops the interrupted lease and requeues the item to the
        front of `fifo_queue`; on failure quarantines the dirty lease and trips `fault_reason`.
    Failure invariants: always discards each processed ID from `pending_resume_cleanup_ids` and
        wakes queue waiters in `finally`.
    """
    if not scheduler.pending_resume_cleanup_ids:
        return
    table, workflow = scheduler.table, scheduler.workflow
    for eid in list(scheduler.pending_resume_cleanup_ids):
        lease = table.active_leases.get(eid)
        if lease is None or not lease.cleanup_command:
            scheduler.pending_resume_cleanup_ids.discard(eid)
            continue
        try:
            item_dir, ws_path, parent_ws = resolve_cleanup_item_paths(
                workflow.exploration_pool, eid
            )
            ok, summary = await run_item_lease_cleanup(
                scheduler,
                exploration_id=eid,
                cleanup_command=lease.cleanup_command,
                reason="resume_offline_exited_lease",
                leased_units=lease.units,
                evaluation_mode=lease.evaluation_mode,
                execution_mode=lease.execution_mode,
                topology_key=lease.topology_key,
                contract=scheduler.contract,
                item_directory=item_dir,
                workspace_path=ws_path,
                parent_workspace_path=parent_ws,
                resident_topology=scheduler.resident_topology_by_group.get(",".join(lease.units)),
            )
            if ok:
                pop_active_lease_and_advance_standby(table, eid)
                requeue_unsettled_item_to_front(scheduler, eid)
                workflow.save_checkpoint()
                workflow.publish_agent_states()
            else:
                scheduler.quarantine_dirty_lease(
                    eid,
                    reason="resume_offline_exited_lease",
                    cleanup_detail=summary,
                    rendered_cleanup=lease.cleanup_command,
                )
                scheduler.trip_eval_fault(
                    f"Offline-exited evaluation lease `#{eid}` cleanup failed on resume: {summary}"
                )
        finally:
            scheduler.pending_resume_cleanup_ids.discard(eid)
            table.notify_queue()


async def run_item_lease_cleanup(
    scheduler: DeterministicEvalScheduler,
    *,
    exploration_id: str,
    cleanup_command: str,
    reason: str,
    leased_units: Sequence[str],
    evaluation_mode: EvaluationMode,
    execution_mode: ExecutionMode | None,
    topology_key: str,
    contract: DeterministicEvalContract | None,
    item_directory: Path | None,
    workspace_path: Path | None,
    parent_workspace_path: Path | None,
    resident_topology: str | None,
) -> tuple[bool, str]:
    """Execute one bounded `cleanup_command` with full `FRSI_*` environment propagation."""
    workflow = scheduler.workflow
    resolved_rung = contract.resolve_rung(evaluation_mode) if contract is not None else None
    ok, summary, _ = await run_lease_cleanup_command(
        workflow.session_directory,
        workflow.runtime_directory,
        exploration_id,
        cleanup_command,
        reason=reason,
        leased_units=leased_units,
        shared_directory=workflow.shared_directory,
        item_directory=item_directory,
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        resident_topology=resident_topology,
        evaluation_mode=evaluation_mode,
        rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
        evaluation_scope=(contract.scope_for(evaluation_mode) if contract is not None else None),
        execution_mode=execution_mode,
        topology_key=topology_key,
        milestone_file=(contract.milestone_file if contract is not None else None),
    )
    return ok, summary


def render_lease_cleanup_for_item(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    lease: ActiveExperimentLease,
    raw_cleanup: str,
) -> str:
    """Render `raw_cleanup` against `lease`'s item paths, rung, scope, and resident topology."""
    cleaned = raw_cleanup.strip()
    if not cleaned:
        return ""
    workflow = scheduler.workflow
    eid = exploration_id.strip()
    item: ExplorationItem | None = None
    with suppress(FileNotFoundError):
        item = workflow.exploration_pool.get(eid)
    if (
        eid == BASELINE_ID
        and not is_canonical_evaluation_mode(lease.evaluation_mode, scheduler.contract)
        and item is not None
        and item.status != "experimenting"
    ):
        item_dir = (workflow.runtime_directory / "eval_tmp" / "baseline_screen_cal").resolve()
    elif item is not None:
        item_dir = workflow.exploration_pool.item_directory(eid, item.name)
    else:
        item_dir = (workflow.runtime_directory / "eval_tmp" / f"eval-{eid}").resolve()
    ws_path = (
        Path(item.code_workspace_path).resolve()
        if item is not None and item.code_workspace_path and Path(item.code_workspace_path).is_dir()
        else None
    )
    ctx = _build_eval_command_context(
        workflow=workflow,
        contract=scheduler.contract,
        exploration_id=eid,
        evaluation_mode=lease.evaluation_mode,
        leased_units=lease.units,
        item_directory=item_dir,
        workspace_path=ws_path,
        parent_workspace_path=(
            resolve_primary_parent_workspace(workflow, item) if item is not None else None
        ),
        resident_topology=scheduler.resident_topology_by_group.get(",".join(lease.units)),
        expected_execution_mode=lease.execution_mode or "cold_start",
        topology_key=lease.topology_key or "default",
    )
    return render_deterministic_command(cleaned, ctx)[0]


def requeue_unsettled_item_to_front(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    *,
    register_wave_entry: bool = True,
    only_if_experimenting: bool = False,
) -> None:
    """Return an unsettled item to the front of `fifo_queue` and reopen its queue-wait timer."""
    table, workflow = scheduler.table, scheduler.workflow
    with suppress(FileNotFoundError):
        item = workflow.exploration_pool.get(exploration_id)
        eligible = (
            item.status == "experimenting"
            if only_if_experimenting
            else item.status in ("experimenting", "queued_for_experiment")
        )
        if eligible:
            if item.status == "experimenting":
                workflow.exploration_pool.update(
                    exploration_id,
                    status="queued_for_experiment",
                    estimated_seconds=None,
                )
            open_queue_wait(table, exploration_id)
            if exploration_id not in table.fifo_queue:
                table.fifo_queue.appendleft(exploration_id)
                if register_wave_entry:
                    scheduler.planner.record_arrival(exploration_id)
        elif not only_if_experimenting:
            table.queued_modes.pop(exploration_id, None)


# ------------------------------------------------------------------
# Read-only ancestor anchors and crash report synthesis
# ------------------------------------------------------------------


def resolve_primary_parent_workspace(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve the on-disk checkout directory of `item`'s primary parent, if still present."""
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
    """Build `(condition, metric, unit) -> (ParentMetricValue, ...)` anchors across ancestors."""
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
            and (base_hit := select_item_key_measurement(base_item, ckey, allow_reference=True))
            is not None
        ):
            resolved_rows.append(
                ParentMetricValue(
                    exploration_id=BASELINE_ID,
                    value=base_hit[0],
                    evidence=_resolve_ancestor_evidence_path(
                        workflow, BASELINE_ID, base_item, base_hit[2]
                    ),
                )
            )
            used_ids.add(BASELINE_ID)

        summary = resolve_parent_metric_anchors(cand, ckey, items_by_id, allow_reference=True)
        for anchor in summary.anchors:
            if anchor.resolved_id in used_ids:
                continue
            if (anc_item := items_by_id.get(anchor.resolved_id)) is None:
                continue
            used_ids.add(anchor.resolved_id)
            resolved_rows.append(
                ParentMetricValue(
                    exploration_id=anchor.resolved_id,
                    value=anchor.value,
                    evidence=_resolve_ancestor_evidence_path(
                        workflow, anchor.resolved_id, anc_item, anchor.evidence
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
    """Synthesize a structured `experiment_report.json` when a candidate crashes without one."""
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


# ------------------------------------------------------------------
# Private command-context, fault-classification, and telemetry helpers
# ------------------------------------------------------------------


def _active_contract_for_launch(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    evaluation_mode: EvaluationMode,
) -> DeterministicEvalContract | None:
    latest = scheduler.contract
    if (
        latest is None
        or scheduler.fault_reason is not None
        or scheduler.workflow.should_stop_execution()
        or exploration_id in scheduler.aborted_eval_items
        or not latest.command_for(evaluation_mode)
    ):
        return None
    return latest


def _cancelled_result(
    prior: DeterministicEvalResult | None,
    reason: str,
) -> DeterministicEvalResult:
    return DeterministicEvalResult(
        kind="cancelled",
        executed_command=prior.executed_command if prior is not None else "",
        reason=reason,
    )


def _build_eval_command_context(
    *,
    workflow: TaskDefaultWorkflow,
    contract: DeterministicEvalContract | None,
    exploration_id: str,
    evaluation_mode: EvaluationMode,
    leased_units: Sequence[str],
    item_directory: Path,
    workspace_path: Path | None,
    parent_workspace_path: Path | None,
    resident_topology: str | None,
    expected_execution_mode: ExecutionMode,
    topology_key: str,
) -> EvalCommandContext:
    resolved_rung = contract.resolve_rung(evaluation_mode) if contract is not None else None
    return EvalCommandContext.for_item(
        session_directory=workflow.session_directory,
        shared_directory=workflow.shared_directory,
        item_directory=item_directory,
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        leased_units=leased_units,
        resident_topology=resident_topology,
        expected_execution_mode=expected_execution_mode,
        topology_key=topology_key,
        milestone_file=(
            contract.milestone_file if contract is not None else DEFAULT_MILESTONES_RELPATH
        ),
        rung_id=(resolved_rung.rung_id if resolved_rung is not None else evaluation_mode),
        evaluation_scope=(
            contract.scope_for(evaluation_mode) if contract is not None else "global"
        ),
    )


def _is_transient_ssh_transport_fault(result: DeterministicEvalResult) -> bool:
    if result.kind != "infra_fault" or not result.cleanup_ok:
        return False
    if result.exit_code == 255:
        return True
    reason_low = (result.reason or "").lower()
    return any(sig in reason_low for sig in _SSH_TRANSPORT_FAULT_SIGNATURES)


def _should_abort_run(
    scheduler: DeterministicEvalScheduler,
    exploration_id: str,
    *,
    inline: bool,
) -> bool:
    if exploration_id in scheduler.aborted_eval_items:
        return True
    if not scheduler.workflow.should_stop_execution():
        return False
    return inline or not scheduler.should_preserve_process_on_cancel()


def _record_eval_activity_span(
    workflow: TaskDefaultWorkflow,
    *,
    workgroup: str,
    agent: str,
    role: str,
    step: str,
    exploration_id: str,
    started_clock: float,
    ended_clock: float,
) -> None:
    if workflow.storage_abandoned or ended_clock <= started_clock:
        return
    with suppress(OSError):
        append_activity_record(
            workflow.runtime_directory,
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
