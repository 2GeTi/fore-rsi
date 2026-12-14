# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Supervisor` + lazy `Checker` subflow for `RsiDefaultWorkflow`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    archive_retired_workspace,
    reclaim_retired_workspaces,
)

from ..agents.checker import CheckerAgent
from ..agents.checker.tools import WorkflowCheckDecision
from ..agents.supervisor import SupervisionTurnDecision, SupervisorAgent
from ..agents.supervisor.tools import resolve_parent_workspace_path

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import RsiDefaultWorkflow

__all__ = [
    "evaluate_rsi_stage_machine",
    "execute_supervision_decision",
    "resolve_supervision_wait_bounds",
    "run_resilient_checker_audit",
    "run_supervision_subflow",
    "settlement_reserve_seconds",
]


async def run_supervision_subflow(workflow: RsiDefaultWorkflow, workspace_id: str) -> None:
    """Drive reactive `Supervisor` turns, lazy independent `Checker` audits, and inner monitoring.

    Supervision loop:
        `ensure_supervisor_member` + snapshot inner session + drain queued wake reasons
            --> `supervisor.run_supervision_turn` (`supervisor/supervise.j2`)
            --> `execute_supervision_decision`:
                  +-- `observe`           --> sleep at 0 tokens on `SessionMonitor`
                  +-- `retire_candidate`  --> archive snapshot + mark `retired` + reclaim workspace
                  +-- `promote_candidate` --> independent `Checker.review_workflow_submission`:
                  |                             +-- `approved=True`  --> settle `mature` (+ optional stop)
                  |                             +-- `approved=False` --> immediate `Supervisor` rework
                  +-- `finish`            --> independent `Checker.review_workflow_submission`:
                                                +-- `approved=True`  --> `COMPLETED`
                                                +-- `approved=False` --> immediate `Supervisor` rework
    """
    wake_reasons: tuple[str, ...] = (
        ("session_resumed",) if workflow.resume else ("initial_bootstrap",)
    )
    transient_failures = 0
    pre_deadline_woken = False
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break

        time_budget = revision.task_submission.constraints.time_budget
        if (
            not pre_deadline_woken
            and time_budget is not None
            and time_budget > 0
            and (float(time_budget) - workflow.task.elapsed_seconds)
            <= settlement_reserve_seconds(float(time_budget)) * 1.05
        ):
            pre_deadline_woken = True
            if "initial_bootstrap" not in wake_reasons:
                wake_reasons = tuple(
                    dict.fromkeys((*wake_reasons, "approaching_outer_time_budget"))
                )

        supervisor = await workflow.ensure_supervisor_member(workspace_id)
        workflow.sync_inner_session_candidate_bindings()
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        queued_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued_reasons:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued_reasons)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()

        try:
            decision = await supervisor.run_supervision_turn(
                revision,
                wake_reasons=wake_reasons,
                inner_snapshot=inner_snapshot,
                feedback=feedback,
            )
            transient_failures = 0
            workflow.checkpoint.supervisor_review_number = supervisor.review_number
            workflow.checkpoint.next_check_after_seconds = decision.next_check_after_seconds
            workflow.checkpoint.wake_after_inner_events = decision.wake_after_inner_events
            if decision.active_inner_session:
                workflow.register_managed_inner_session(
                    decision.active_inner_session, make_active=True
                )
            workflow.sync_inner_session_candidate_bindings()
            workflow.save_checkpoint()
            workflow.request_report_refresh()

            latest_rev = workflow.task.current_task or revision
            finished, immediate_reasons = await execute_supervision_decision(
                workflow,
                latest_rev,
                decision,
                workspace_id=workspace_id,
                supervisor=supervisor,
            )
        except AgentTransientTurnError as transient_error:
            workflow.checkpoint.pending_feedback = feedback
            transient_failures += 1
            workflow.save_checkpoint()
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Supervisor turn interrupted by transient error (recovery {}/{}); retrying in 30s on existing session: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(30.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            workflow.checkpoint.pending_feedback = feedback
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else SupervisorAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(exhausted_role,)
            ):
                wake_reasons = ("quota_failover_retry",)
                continue
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            workflow.save_checkpoint()
            return

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return
        if immediate_reasons:
            wake_reasons = immediate_reasons
            continue
        if workflow.operator_interrupt.is_set() or workflow.checkpoint.pending_wake_reasons:
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or ("operator_steering",)
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        timeout_s, min_routine_s = resolve_supervision_wait_bounds(
            workflow,
            latest_rev,
            requested_seconds=decision.next_check_after_seconds,
            pre_deadline_woken=pre_deadline_woken,
        )
        _, next_reasons = await workflow.inner_monitor.wait_for_wakeup(
            workflow.checkpoint.active_inner_session,
            extra_session_refs=tuple(workflow.checkpoint.managed_inner_sessions),
            timeout_seconds=timeout_s,
            wake_after_events=decision.wake_after_inner_events,
            min_routine_interval_seconds=min_routine_s,
            interrupt_event=workflow.operator_interrupt,
            on_poll=workflow.refresh_combined_budget_usage,
        )
        extra = tuple(workflow.checkpoint.pending_wake_reasons)
        workflow.checkpoint.pending_wake_reasons.clear()
        wake_reasons = tuple(dict.fromkeys((*extra, *next_reasons))) or ("scheduled_check_window",)


async def execute_supervision_decision(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    decision: SupervisionTurnDecision,
    *,
    workspace_id: str = "rsi-workspace",
    supervisor: SupervisorAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Execute `Supervisor` retirements and independent `Checker`-gated promotions / completion."""
    if decision.action == "observe":
        return False, ()

    sup_name = supervisor.agent_name if supervisor is not None else "supervisor"
    sup_model = supervisor.agent_runtime.agent_config.model if supervisor is not None else None

    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="retired",
            checker_name=sup_name,
            checker_model=sup_model,
            experiment_result="failed",
            experiment_summary=decision.experiment_summary or "Retired workflow candidate.",
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            record_entry=f"\n## Retired by Supervisor\n\n{decision.analysis_summary}\n",
        )
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        reclaim_retired_workspaces(
            workflow.exploration_pool,
            workflow.workspaces_directory,
            shared_cache=workflow.shared_cache,
        )
        if decision.continue_immediately:
            return False, ("candidate_retired_continue",)
        return False, ()

    if decision.action == "promote_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        prior_status = candidate.status
        if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
            cand_dir = workflow.exploration_pool.item_directory(
                decision.candidate_id,
                candidate.name,
            )
            archive_retired_workspace(
                Path(candidate.code_workspace_path),
                cand_dir / "workspace.patch",
                base_checkout=resolve_parent_workspace_path(workflow, candidate),
            )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="pending_confirmation",
        )
        try:
            active_checker, verdict = await run_resilient_checker_audit(
                workflow,
                revision,
                decision=decision,
                candidate_id=decision.candidate_id,
                workspace_id=workspace_id,
                checker=checker,
            )
        except BaseException:
            restored = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else (prior_status if prior_status != "pending_confirmation" else "exploring")
            )
            workflow.exploration_pool.update(decision.candidate_id, status=restored)
            raise

        chk_name = active_checker.agent_name
        chk_model = active_checker.agent_runtime.agent_config.model
        if not verdict.approved:
            restored_status = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else "exploring"
            )
            workflow.exploration_pool.update(
                decision.candidate_id,
                status=restored_status,
                checker_name=chk_name,
                checker_model=chk_model,
                record_entry=(
                    f"\n## Independent Checker Audit (REWORK REQUESTED)\n\n{verdict.reason}\n"
                ),
            )
            notice = (
                f"[Checker rejected mature promotion for #{decision.candidate_id}] {verdict.reason}"
            )
            prev = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = f"{prev}\n\n{notice}" if prev else notice
            return False, ("checker_rework_requested",)

        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        adopted = list(
            dict.fromkeys(m.condition for m in settled_measurements if m.status == "valid")
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            experimenter_name=candidate.experimenter_name or sup_name,
            experimenter_model=candidate.experimenter_model or sup_model,
            checker_name=chk_name,
            checker_model=chk_model,
            experiment_result="succeeded",
            experiment_summary=(
                decision.experiment_summary or "Empirically verified mature workflow directory."
            ),
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            adopted_conditions=adopted,
            record_entry=(
                f"\n## Independent Checker Audit (APPROVED — MATURE)\n\n"
                f"{verdict.reason}\n\n"
                f"### Supervisor Settlement Summary\n\n"
                f"{decision.analysis_summary}\n"
            ),
        )
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        if verdict.confirmed_stop_condition:
            workflow.task.confirm_stop_condition(
                revision,
                verdict.confirmed_stop_condition,
                verdict.reason,
            )
            return True, ()
        if decision.continue_immediately:
            return False, ("candidate_promoted_continue",)
        return False, ()

    _, verdict = await run_resilient_checker_audit(
        workflow,
        revision,
        decision=decision,
        candidate_id=None,
        workspace_id=workspace_id,
        checker=checker,
    )

    if not verdict.approved:
        notice = f"[Checker rejected session finish] {verdict.reason}"
        prev = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = f"{prev}\n\n{notice}" if prev else notice
        return False, ("checker_finish_rejected",)

    stop_cond = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    if stop_cond:
        workflow.task.confirm_stop_condition(
            revision,
            stop_cond,
            verdict.reason,
        )
    return True, ()


async def run_resilient_checker_audit(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    decision: SupervisionTurnDecision,
    candidate_id: str | None,
    workspace_id: str,
    checker: CheckerAgent | None = None,
) -> tuple[CheckerAgent, WorkflowCheckDecision]:
    """Run `Checker.review_workflow_submission` with in-place transient backoff and quota failover."""

    async def invoke(active_checker: CheckerAgent) -> WorkflowCheckDecision:
        inner_snap = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        cand_item = (
            workflow.exploration_pool.get(candidate_id) if candidate_id is not None else None
        )
        return await active_checker.review_workflow_submission(
            revision,
            decision=decision,
            candidate=cand_item,
            inner_snapshot=inner_snap,
        )

    return await workflow.run_resilient_checker_turn(
        workspace_id,
        invoke,
        explicit_checker=checker,
        retry_delay_seconds=30.0,
    )


def settlement_reserve_seconds(time_budget: float) -> float:
    """Return the pre-expiry outer reserve window (`30s..1500s`) for final `Checker`-audited promotion."""
    return min(1500.0, max(30.0, min(180.0, time_budget * 0.25), time_budget * 0.12))


def evaluate_rsi_stage_machine(
    workflow: RsiDefaultWorkflow,
    inner_snapshot: object | None,
    inner_context: dict[str, object] | None,
    *,
    pre_deadline_woken: bool = False,
) -> dict[str, object]:
    """Deterministically detect inner health signals and select one focused step-by-step RSI stage.

    Stage transitions:
        [any blocking fault: overlay rollback/reject, blocker, resets, low SSD, unexpected stop]
            --> `anomaly_repair` (preempts normal cycle until resolved)
        [outerpool empty or inner #0 unsettled]
            --> `bootstrap_ruler`
        [approaching outer deadline]
            --> `settlement`
        [early wave (`settled_items < 3`) or under-driven hardware (`unit_utilization < 0.35`)]
            --> `velocity_and_screening`
        [>= 2 unmerged inner `mature` leaves or zero non-#0 inner `mature` breakthroughs]
            --> `ambition_and_synthesis`
        [inner breakthroughs landed; audit human-facing deliverables & settle `promote_candidate`]
            --> `deliverable_and_ux_polish`
    """
    from forersi.workflow_runtimes.session_monitor import SessionSnapshot

    snap = inner_snapshot if isinstance(inner_snapshot, SessionSnapshot) else None
    ctx = inner_context or {}
    pool_items = workflow.exploration_pool.list()

    anomalies: list[str] = []
    if snap is not None and snap.exists:
        if snap.active_workflow_status in ("rejected", "rolled_back"):
            anomalies.append(
                f"overlay_{snap.active_workflow_status}: {snap.active_workflow_error or 'fault'}"
            )
        if snap.experiment_blocker:
            anomalies.append(f"inner_experiment_blocker: {snap.experiment_blocker}")
        if snap.state == "stopped" and snap.stop_reason:
            anomalies.append(f"inner_session_stopped: {snap.stop_reason}")
    resets = ctx.get("stateful_role_resets")
    if isinstance(resets, dict) and resets:
        anomalies.append(f"stateful_role_resets={resets}")
    disk_gib = ctx.get("disk_free_gib")
    if isinstance(disk_gib, int | float) and float(disk_gib) < 8.0:
        anomalies.append(f"low_disk_free_gib={disk_gib}")

    raw_usage = ctx.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    util = usage.get("time_weighted_unit_utilization")
    raw_nodes = ctx.get("nodes_summary")
    nodes = raw_nodes if isinstance(raw_nodes, list) else []

    mature_ids: set[str] = set()
    referenced_parents: set[str] = set()
    for row in nodes:
        if not isinstance(row, dict):
            continue
        nid = str(row.get("id") or "")
        if row.get("status") == "mature" and nid:
            mature_ids.add(nid)
        for p in row.get("parents") or ():
            referenced_parents.add(str(p))
    unmerged_mature_leaves = sorted(
        mid for mid in mature_ids if mid != "0" and mid not in referenced_parents
    )
    unsettled_outer_ids = [
        it.exploration_id
        for it in pool_items
        if it.exploration_id is not None and it.status in ("exploring", "experimenting")
    ]
    obs_cid = workflow.checkpoint.observing_candidate_id
    milestone_ready = bool(
        obs_cid
        and obs_cid in unsettled_outer_ids
        and snap is not None
        and snap.exists
        and snap.settled_items >= 1
    )

    if anomalies:
        stage = "anomaly_repair"
        objective = "Resolve the detected blocking fault in one clean owning-module fix before advancing other goals."
    elif pre_deadline_woken:
        stage = "settlement"
        objective = "Settle verified workflow candidates to `mature` via `promote_candidate` and conclude cleanly before budget expiry."
    elif not pool_items or (snap is not None and snap.exists and not snap.baseline_settled):
        stage = "bootstrap_ruler"
        objective = "Initialize `#0`, verify honest full-workload inner `#0` baseline parity and minute-0 live harness bring-up."
    elif (snap is not None and snap.exists and snap.settled_items < 3) or (
        isinstance(util, int | float)
        and float(util) < 0.35
        and (snap is None or snap.total_items >= 2)
    ):
        stage = "velocity_and_screening"
        objective = "Compress evaluation turnaround via reusable `shared/` fast-screening funnels and align role quotas with physical hardware."
    elif len(unmerged_mature_leaves) >= 2 or len(mature_ids - {"0"}) == 0:
        stage = "ambition_and_synthesis"
        objective = "Drive high-ceiling architectural breakthroughs beyond community baselines and synthesize complementary `mature` leaves into one trunk."
    else:
        stage = "deliverable_and_ux_polish"
        objective = "Audit human-facing deliverables (`report.md`, kinetic `.svg`/`.png` charts, `knowledge_base/`, UX/recovery flows) firsthand and promote verified workflow candidates."

    if milestone_ready and stage not in ("anomaly_repair", "bootstrap_ruler", "settlement"):
        objective = (
            f"{objective} Bank active candidate `#{obs_cid}` into `mature` via `promote_candidate` "
            "(`continue_immediately=true` when branching the next stage) once its stage improvement is empirically verified."
        )

    return {
        "stage": stage,
        "prior_stage": workflow.checkpoint.current_stage,
        "focus_objective": objective,
        "anomalies": anomalies,
        "unmerged_mature_leaves": unmerged_mature_leaves,
        "unsettled_outer_candidates": unsettled_outer_ids,
        "ready_for_milestone_promotion": milestone_ready,
        "unit_utilization": util,
        "disk_free_gib": disk_gib,
    }


def resolve_supervision_wait_bounds(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    requested_seconds: int,
    pre_deadline_woken: bool = False,
) -> tuple[float, float]:
    """Compute `(timeout_seconds, min_routine_interval_seconds)` honoring Supervisor's schedule.

    Urgent lifecycle events (`overlay_rolled_back`, `overlay_rejected`, `inner_experiment_team_blocked`,
    inner session stop, or operator steering) bypass `min_routine_interval_seconds` and wake in `0s`.
    When an outer `time_budget` is active, caps sleep duration so `Supervisor` always wakes once upon
    entering `settlement_reserve_seconds(time_budget)` (`approaching_outer_time_budget`) to promote
    verified candidates through `Checker` before hard deadline expiry.
    """
    timeout_s = max(10.0, float(requested_seconds))
    min_routine_s = 15.0
    if workflow.checkpoint.active_inner_session and timeout_s > 900.0:
        inner_snap = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        if (
            inner_snap is not None
            and inner_snap.exists
            and inner_snap.state == "running"
            and inner_snap.settled_items < 2
        ):
            timeout_s = min(timeout_s, 900.0)
    time_budget = revision.task_submission.constraints.time_budget
    if time_budget is not None and time_budget > 0:
        remaining = max(0.0, float(time_budget) - workflow.task.elapsed_seconds)
        reserve = settlement_reserve_seconds(float(time_budget))
        if not pre_deadline_woken and remaining > reserve:
            timeout_s = min(timeout_s, max(10.0, remaining - reserve))
        elif 0.0 < remaining <= max(1200.0, reserve):
            timeout_s = min(timeout_s, max(20.0, remaining * 0.5))
            min_routine_s = min(min_routine_s, max(10.0, remaining * 0.1))

    return timeout_s, min(min_routine_s, timeout_s)
