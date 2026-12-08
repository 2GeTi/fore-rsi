# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Concurrent `Supervisor` and `Designer` execution subflows for `DefaultMetaWorkflow`.

`run_supervision_subflow` and `run_designer_subflow` run side by side under `DefaultMetaWorkflow`:
- `Supervisor` monitors live or newly started inner sessions at zero idle LLM token cost, conducts
  pre-cut-in architectural reviews (`review_workflow_candidate`), operates inner workflow lifecycles
  (`manage_inner_session`), dispatches `DesignOrder`s (`D1..Dn`), and settles empirical outcomes.
- `Designer` processes queued and `rework_requested` `DesignOrder`s in dedicated per-order
  conversations (preserving warm context across pre-cut-in rework rounds) without ever blocking
  `Supervisor`'s live inner-session oversight.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.workflow_runtimes.base_agent import AgentQuotaExhaustedError
from forersi.workflow_runtimes.workspace_provisioning import reclaim_retired_workspaces

from .agents import DesignerAgent, SupervisorAgent
from .tools import SupervisionTurnDecision, archive_candidate_snapshot

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from .checkpoint import DesignOrder
    from .workflow import DefaultMetaWorkflow

__all__ = [
    "execute_design_order",
    "execute_supervision_decision",
    "next_actionable_design_order_index",
    "run_designer_subflow",
    "run_supervision_subflow",
]


async def run_supervision_subflow(workflow: DefaultMetaWorkflow, workspace_id: str) -> None:
    """Drive reactive `Supervisor` turns, candidate reviews, settlements, and inner monitoring.

    Supervision loop:
        `ensure_supervisor_member` + snapshot inner session + drain queued wake reasons
            --> `supervisor.run_supervision_turn` (`bootstrap.j2` on turn 1, else `supervise.j2`)
            --> `execute_supervision_decision` (`observe` | `settle_candidate` | `finish_evolution`)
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
                workflow.bind_active_inner_session(decision.active_inner_session)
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
            # Zero idle token spend while `Designer` authors `#0` v1 or refactors offline.
            await workflow.wait_for_supervisor_interrupt()
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or (
                "designer_order_event",
            )
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        team_interval = latest_rev.task_submission.agent_team.watchdog_interval_seconds
        timeout_s = float(decision.next_check_after_seconds)
        if team_interval is not None:
            timeout_s = min(timeout_s, float(team_interval))
        _, next_reasons = await workflow.inner_monitor.wait_for_wakeup(
            workflow.checkpoint.active_inner_session,
            extra_session_refs=tuple(workflow.checkpoint.managed_inner_sessions),
            timeout_seconds=timeout_s,
            wake_after_events=decision.wake_after_inner_events,
            interrupt_event=workflow.operator_interrupt,
        )
        extra = tuple(workflow.checkpoint.pending_wake_reasons)
        workflow.checkpoint.pending_wake_reasons.clear()
        wake_reasons = tuple(dict.fromkeys((*extra, *next_reasons))) or (
            "scheduled_check_window",
        )


async def execute_supervision_decision(
    workflow: DefaultMetaWorkflow,
    revision: TaskRevision,
    decision: SupervisionTurnDecision,
    *,
    supervisor: SupervisorAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Execute `Supervisor` settlements (`mature` / `retired`) and `finish_evolution`."""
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

    # `decision.action == "finish_evolution"`
    if decision.confirmed_stop_condition:
        workflow.task.confirm_stop_condition(
            revision,
            decision.confirmed_stop_condition,
            "Workflow evolution stop condition verified by Supervisor.",
        )
    return True, ()


async def run_designer_subflow(workflow: DefaultMetaWorkflow, workspace_id: str) -> None:
    """Process queued and rework `DesignOrder`s on `Designer` concurrently with `Supervisor`.

    Authoring loop:
        `next_actionable_design_order_index` (`rework_requested` prioritized over `pending`)
            --> [new `order_id`] `designer.reset_conversation()` for clean per-order context
            --> [same `order_id` rework] keep warm coding conversation intact
            --> `execute_design_order` --> archive `rev-<k>` & wake `Supervisor` for review
    """
    while not workflow.shutting_down and not workflow.task.should_stop:
        order_idx = next_actionable_design_order_index(workflow)
        if order_idx is None:
            workflow.designer_wake.clear()
            if next_actionable_design_order_index(workflow) is not None:
                continue
            await workflow.wait_for_designer_wake()
            continue

        revision = workflow.task.current_task
        if revision is None:
            break

        try:
            designer = await workflow.ensure_designer_member(workspace_id)
            order = workflow.checkpoint.design_orders[order_idx]
            was_rework = order.status == "rework_requested"
            if designer.conversation_order_id != order.order_id:
                if (
                    designer.conversation_order_id is not None
                    or designer.agent_runtime.has_saved_conversation()
                ):
                    await designer.reset_conversation()
                designer.conversation_order_id = order.order_id
                workflow.checkpoint.designer_conversation_order_id = order.order_id
                workflow.save_checkpoint()
            await execute_design_order(
                workflow,
                revision,
                order,
                designer=designer,
                was_rework=was_rework,
            )
        except AgentQuotaExhaustedError as quota_error:
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(DesignerAgent,)
            ):
                continue
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            workflow.save_checkpoint()
            workflow.notify_operator_interrupt()
            return


def next_actionable_design_order_index(workflow: DefaultMetaWorkflow) -> int | None:
    """Prioritize `rework_requested` (preserving `Designer`'s warm context) before new `pending` orders."""
    for idx, item in enumerate(workflow.checkpoint.design_orders):
        if item.status == "rework_requested":
            return idx
    for idx, item in enumerate(workflow.checkpoint.design_orders):
        if item.status == "pending":
            return idx
    return None


async def execute_design_order(
    workflow: DefaultMetaWorkflow,
    revision: TaskRevision,
    order: DesignOrder,
    *,
    designer: DesignerAgent,
    was_rework: bool,
) -> DesignOrder:
    """Run one `Designer` turn (initial design or `Supervisor`-requested rework) and wake `Supervisor`."""
    feedback = order.review_summary if was_rework else None
    current = workflow.update_design_order(
        order.order_id,
        status="in_progress",
        assigned_designer=designer.agent_name,
    )
    try:
        latest_rev = workflow.task.current_task or revision
        submission = await designer.run_design_turn(
            latest_rev,
            order=current,
            review_feedback=feedback,
        )
        candidate = workflow.exploration_pool.get(submission.candidate_id)
        rev_num = submission.archive.get("revision", 1)
        current = workflow.update_design_order(
            current.order_id,
            status="awaiting_review",
            candidate_id=submission.candidate_id,
            recommended_switch_tier=submission.recommended_switch_tier,
            rework_rounds=current.rework_rounds + (1 if was_rework else 0),
            designer_summary=submission.summary,
        )
        workflow.notify_supervisor_from_designer(
            reason="designer_candidate_submitted",
            notice=(
                f"Designer submitted candidate #{submission.candidate_id} "
                f"(`{candidate.name}`, rev-{rev_num}, recommended_switch_tier="
                f"`{submission.recommended_switch_tier}`) for order {current.order_id} "
                f"({current.title}). Review `{submission.archive.get('workspace_patch')}` and "
                f"full modified modules, then call `review_workflow_candidate`."
            ),
        )
        return current
    finally:
        designer.active_order_id = None
        designer.active_candidate_id = None
        workflow.publish_agent_states()
        workflow.save_checkpoint()
        workflow.request_report_refresh()
