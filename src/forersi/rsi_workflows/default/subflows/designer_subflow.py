# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-order `Designer` authoring and rework subflow for `DefaultRsiWorkflow`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.workflow_runtimes.base_agent import AgentQuotaExhaustedError

from ..agents.designer import DesignerAgent

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..checkpoint import DesignOrder
    from ..workflow import DefaultRsiWorkflow

__all__ = [
    "execute_design_order",
    "next_actionable_design_order_index",
    "run_designer_subflow",
]


async def run_designer_subflow(workflow: DefaultRsiWorkflow, workspace_id: str) -> None:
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


def next_actionable_design_order_index(workflow: DefaultRsiWorkflow) -> int | None:
    """Prioritize `rework_requested` (preserving `Designer`'s warm context) before new `pending` orders."""
    for idx, item in enumerate(workflow.checkpoint.design_orders):
        if item.status == "rework_requested":
            return idx
    for idx, item in enumerate(workflow.checkpoint.design_orders):
        if item.status == "pending":
            return idx
    return None


async def execute_design_order(
    workflow: DefaultRsiWorkflow,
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
