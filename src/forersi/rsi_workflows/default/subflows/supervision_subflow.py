# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Supervisor` execution subflow for `DefaultRsiWorkflow`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.workflow_runtimes.base_agent import AgentQuotaExhaustedError
from forersi.workflow_runtimes.workspace_provisioning import reclaim_retired_workspaces

from ..agents.supervisor import SupervisionTurnDecision, SupervisorAgent
from ..archival import archive_candidate_snapshot

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import DefaultRsiWorkflow

__all__ = [
    "execute_supervision_decision",
    "resolve_supervision_wait_bounds",
    "run_supervision_subflow",
]


async def run_supervision_subflow(workflow: DefaultRsiWorkflow, workspace_id: str) -> None:
    """Drive reactive `Supervisor` turns, candidate reviews, settlements, and inner monitoring.

    Supervision loop:
        `ensure_supervisor_member` + snapshot inner session + drain queued wake reasons
            --> `supervisor.run_supervision_turn` (`bootstrap.j2` on turn 1, else `supervise.j2`)
            --> `execute_supervision_decision` (`observe` | `settle_candidate` | `finish`)
            --> [no live inner session & active design order] `wait_for_supervisor_interrupt` (0 tokens)
            --> [live inner session] `inner_monitor.wait_for_wakeup` (0 tokens until disk event/timeout)
    """
    wake_reasons: tuple[str, ...] = (
        ("session_resumed",) if workflow.resume else ("initial_bootstrap",)
    )
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break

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
                supervisor=supervisor,
            )
        except AgentQuotaExhaustedError as quota_error:
            workflow.checkpoint.pending_feedback = feedback
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(SupervisorAgent,)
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
        if (
            workflow.operator_interrupt.is_set()
            or workflow.checkpoint.pending_wake_reasons
            or workflow.has_pending_candidate_reviews()
        ):
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or (
                "designer_candidate_awaiting_review",
            )
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        post_snap = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        inner_running = post_snap is not None and post_snap.state == "running"
        if not inner_running and workflow.has_active_design_orders():
            await workflow.wait_for_supervisor_interrupt()
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or (
                "designer_order_event",
            )
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        timeout_s, min_routine_s = resolve_supervision_wait_bounds(
            workflow,
            latest_rev,
            requested_seconds=decision.next_check_after_seconds,
        )
        _, next_reasons = await workflow.inner_monitor.wait_for_wakeup(
            workflow.checkpoint.active_inner_session,
            extra_session_refs=tuple(workflow.checkpoint.managed_inner_sessions),
            timeout_seconds=timeout_s,
            wake_after_events=decision.wake_after_inner_events,
            min_routine_interval_seconds=min_routine_s,
            interrupt_event=workflow.operator_interrupt,
        )
        extra = tuple(workflow.checkpoint.pending_wake_reasons)
        workflow.checkpoint.pending_wake_reasons.clear()
        wake_reasons = tuple(dict.fromkeys((*extra, *next_reasons))) or (
            "scheduled_check_window",
        )


async def execute_supervision_decision(
    workflow: DefaultRsiWorkflow,
    revision: TaskRevision,
    decision: SupervisionTurnDecision,
    *,
    supervisor: SupervisorAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Execute `Supervisor` settlements (`mature` / `retired`) and `finish`."""
    if decision.action == "observe":
        return False, ()

    sup_name = supervisor.agent_name if supervisor is not None else "supervisor"
    sup_model = (
        supervisor.agent_runtime.agent_config.model if supervisor is not None else None
    )

    if decision.action == "settle_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        archive_candidate_snapshot(
            workflow,
            candidate,
            reason=f"settled_{decision.settlement or 'final'}",
        )
        settled_measurements = (
            list(decision.measurements)
            if decision.measurements
            else list(candidate.measurements)
        )
        if decision.settlement == "retired":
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
            for idx, order in enumerate(workflow.checkpoint.design_orders):
                if order.candidate_id == decision.candidate_id and order.status not in (
                    "approved",
                    "cancelled",
                ):
                    workflow.checkpoint.design_orders[idx] = order.model_copy(
                        update={"status": "cancelled"}
                    )
            if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
                workflow.checkpoint.observing_candidate_id = None
            reclaim_retired_workspaces(
                workflow.exploration_pool,
                workflow.workspaces_directory,
                shared_cache=workflow.shared_cache,
            )
            return False, ()

        adopted = list(
            dict.fromkeys(m.condition for m in settled_measurements if m.status == "valid")
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            experimenter_name=candidate.experimenter_name or sup_name,
            experimenter_model=candidate.experimenter_model or sup_model,
            checker_name=sup_name,
            checker_model=sup_model,
            experiment_result="succeeded",
            experiment_summary=(
                decision.experiment_summary
                or "Empirically verified mature workflow directory."
            ),
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            adopted_conditions=adopted,
            record_entry=(
                f"\n## Supervisor Empirical Settlement (MATURE)\n\n"
                f"{decision.analysis_summary}\n"
            ),
        )
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        if decision.confirmed_stop_condition:
            workflow.task.confirm_stop_condition(
                revision,
                decision.confirmed_stop_condition,
                decision.analysis_summary or "Stop condition empirically satisfied.",
            )
            return True, ()
        return False, ()

    if decision.confirmed_stop_condition:
        workflow.task.confirm_stop_condition(
            revision,
            decision.confirmed_stop_condition,
            "RSI workflow stop condition verified by Supervisor.",
        )
    return True, ()


def resolve_supervision_wait_bounds(
    workflow: DefaultRsiWorkflow,
    revision: TaskRevision,
    *,
    requested_seconds: int,
) -> tuple[float, float]:
    """Compute `(timeout_seconds, min_routine_interval_seconds)` balanced for cost and responsiveness.

    Urgent events (`designer_candidate_submitted`, `overlay_rolled_back`, `evolved_hook_error`,
    inner session stop, or operator steering) bypass `min_routine_interval_seconds` and wake in `0s`.
    Routine inner events are coalesced across `min_routine_interval_seconds` (`240s` on `<= 2h`
    budgets, `360s` on longer runs), and `timeout_seconds` scales down near `time_budget` expiry so
    final `mature` settlement is never skipped mid-sleep.
    """
    timeout_s = max(10.0, float(requested_seconds))
    team_interval = revision.task_submission.agent_team.watchdog_interval_seconds
    if team_interval is not None and team_interval >= 300:
        timeout_s = min(timeout_s, float(team_interval))

    time_budget = revision.task_submission.constraints.time_budget
    min_routine_s = (
        240.0 if (time_budget is not None and time_budget <= 7200) else 360.0
    )
    if time_budget is not None and time_budget > 0:
        remaining = max(0.0, float(time_budget) - workflow.task.elapsed_seconds)
        if 0.0 < remaining <= 1200.0:
            timeout_s = min(timeout_s, max(60.0, remaining * 0.5))
            min_routine_s = min(min_routine_s, max(60.0, remaining * 0.25))

    return timeout_s, min(min_routine_s, timeout_s)
