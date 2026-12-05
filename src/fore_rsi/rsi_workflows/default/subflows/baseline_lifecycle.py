# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` initialization, `--reference` adoption, settlement, and peer frontier notices."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from loguru import logger

from fore_rsi.agent_runtimes import canonical_harness_name
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import AgentState
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..agents.explorer import ExplorerAgent
from ..reference_adoption import (
    commit_reference_adoption,
    format_adoption_plan_for_review,
)

if TYPE_CHECKING:
    from .exploration_subflow import (
        ExplorationStepResult,
        ExplorationSubflow,
        NewExplorationRound,
        RoundDecision,
    )

__all__ = [
    "activate_initial_workgroup",
    "broadcast_baseline_notice",
    "broadcast_mature_node_notice",
    "conclude_baseline_item",
    "finalize_baseline_continuation",
    "initialize_empty_pool",
    "initialize_explorers",
    "review_baseline_setup",
    "settle_baseline",
]


async def initialize_explorers(subflow: ExplorationSubflow) -> None:
    """Prepare `#0` (or adopt `--reference` frontier) in `workgroup-1` and dispatch `#0`.

    Baseline initialization flow:
        create/resume `workgroup-1` (`Explorer` with zero-context conversation)
            +-- `pool.is_empty()` & `reference_sessions` --> `initialize_empty_pool`
            |                                                (adopt `#0..#K` & `shared/` docs,
            |                                                 or `ensure_target_profile` + `#0`)
            +-- otherwise                                --> `ensure_target_profile` + `#0`
            --> [if `#0` unreviewed] `review_baseline_setup`
                +-- `#0.experiment_spec` non-null --> head-queue `#0` (`waiting_for_experiment`,
                |                                     keep `workgroup-1` panes open in `SLEEPING`)
                |                                     & open slots `2..K` immediately
                +-- `#0.experiment_spec` null     --> mark `#0` `mature`, `baseline_settled=True`,
                                                      & transition `workgroup-1` to `select_direction`
    """
    workflow = subflow.workflow
    await subflow.wait_for_team_quota()
    while not workflow.task.should_stop:
        baseline_group: Workgroup | None = None
        try:
            if subflow.baseline_group is not None:
                baseline_group = subflow.baseline_group
                if not await subflow.ensure_group_members(baseline_group):
                    return
            elif (
                (saved_wg := workflow.checkpoint.baseline_workgroup)
                and saved_wg in workflow.workgroups.workgroups_by_name
            ):
                baseline_group = workflow.workgroups.workgroups_by_name[saved_wg]
                if not await subflow.ensure_group_members(baseline_group):
                    return
            else:
                baseline_group = await workflow.workgroups.create(
                    workspace_id=subflow.workspace_id,
                    agents=(ExplorerAgent,),
                )
                if not subflow.baseline_settled:
                    subflow.baseline_group = baseline_group
            if baseline_group not in subflow.managed_groups:
                subflow.managed_groups.append(baseline_group)
            slot = subflow.slot(baseline_group)
            slot.dormant = False
            if slot.round_started_at is None:
                slot.round_started_at = workflow.task.elapsed_seconds
            if slot.checkpoint is None and workflow.exploration_pool.is_empty():
                subflow.record_group_stage(baseline_group, "select_direction")

            explorer = baseline_group.member(ExplorerAgent)
            pool = workflow.exploration_pool
            if pool.is_empty() and workflow.reference_sessions:
                subflow.resumed_rounds.pop(baseline_group, None)
                await initialize_empty_pool(subflow, baseline_group)
                workflow.initial_reference_resolved.set()
                if workflow.task.should_stop:
                    return
                await subflow.ensure_target_profile(explorer)
                if workflow.task.should_stop:
                    return
            else:
                workflow.initial_reference_resolved.set()
                await subflow.ensure_target_profile(explorer)
                if workflow.task.should_stop:
                    return
                if pool.is_empty():
                    subflow.resumed_rounds.pop(baseline_group, None)
                    await initialize_empty_pool(subflow, baseline_group)
                    if workflow.task.should_stop:
                        return

            baseline_item = pool.get(BASELINE_ID)
            if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                saved_cp = subflow.resumed_rounds.pop(baseline_group, None)
                resume_explore = (
                    saved_cp is not None
                    and saved_cp.item_id == BASELINE_ID
                    and not saved_cp.awaiting_implementation_review
                )
                if not await review_baseline_setup(
                    subflow,
                    baseline_group,
                    resume_explore=resume_explore,
                    initial_feedback=(
                        saved_cp.direction_feedback if saved_cp is not None else None
                    ),
                ):
                    return
                baseline_item = pool.get(BASELINE_ID)
                if baseline_item.experiment_spec:
                    subflow.record_group_stage(
                        baseline_group, "await_experiment", item_id=BASELINE_ID
                    )
                    completion = workflow.experiments.queue_exploration_item_for_experiment(
                        BASELINE_ID
                    )
                    if completion is None:
                        return
                    subflow.waiting_for_experiment[completion] = baseline_group
                    if (
                        subflow.explorer_workgroup_quota() == 0
                        or not workflow.agent_scheduler.can_reuse_workgroup(baseline_group)
                    ):
                        await baseline_group.park_members()
                else:
                    pool.update(BASELINE_ID, status="mature")
                    subflow.mark_baseline_settled()
                    await activate_initial_workgroup(subflow, baseline_group)
                subflow.baseline_initialized = True
                workflow.save_checkpoint()
            else:
                if baseline_item.status in ("mature", "retired"):
                    subflow.mark_baseline_settled()
                group_is_tracked = (
                    baseline_group in subflow.waiting_for_experiment.values()
                    or baseline_group in subflow.exploration_items_ready_for_analysis
                    or baseline_group in subflow.resumed_rounds
                    or baseline_group in subflow.directions_to_select
                    or slot.idle_search_state is not None
                )
                if not group_is_tracked:
                    await activate_initial_workgroup(subflow, baseline_group)
                subflow.baseline_initialized = True
                workflow.save_checkpoint()
            break
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                quota_err = await subflow.try_recover_quota_fault(error)
                if quota_err is not None:
                    if baseline_group is not None:
                        await baseline_group.discard_failed_members()
                        scheduler = workflow.agent_scheduler
                        for member in tuple(baseline_group.agents.values()):
                            cfg = member.agent_runtime.agent_config
                            if (
                                canonical_harness_name(cfg.harness),
                                cfg.model,
                            ) in scheduler.exhausted_models:
                                await baseline_group.discard_member(member)
                    workflow.save_checkpoint()
                    logger.warning(
                        "Model quota exhausted during baseline setup; failing over to remaining healthy model slots: {}",
                        quota_err,
                    )
                    continue
            raise
    if workflow.task.should_stop:
        return
    await subflow.wait_for_team_quota()


async def initialize_empty_pool(subflow: ExplorationSubflow, group: Workgroup) -> None:
    """Populate an empty `ExplorationPool` via Checker-approved `--reference` adoption or fresh `#0`.

    Initialization flow:
        `explorer.prepare_baseline(allow_reference_adoption=bool(reference_sessions))`
            +-- `submit_exploration_item`      --> `#0` registered (`status="exploring"`) --> return
            +-- `submit_reference_adoption`    --> `checker.review_reference_adoption`
                    +-- approved & `nodes`     --> `commit_reference_adoption()` (`#0..#K` `mature`)
                    |                              --> `ensure_fresh_report()` --> return
                    +-- approved & `nodes==()` --> import `knowledge_sessions` --> prepare fresh `#0`
                    +-- rejected               --> retry with Checker feedback (up to `max_attempts`,
                                                   then fall back to fresh `#0`)
    """
    workflow = subflow.workflow
    explorer = group.member(ExplorerAgent)
    pool = workflow.exploration_pool
    if not workflow.reference_sessions:
        await explorer.prepare_baseline(allow_reference_adoption=False)
        return

    feedback: str | None = None
    limit = workflow.config.max_attempts
    for _ in range(limit):
        if workflow.task.should_stop:
            return
        await explorer.prepare_baseline(allow_reference_adoption=True, feedback=feedback)
        if not pool.is_empty() or workflow.task.should_stop:
            return
        plan = explorer.staged_reference_adoption
        assert plan is not None
        assert workflow.checker_pool is not None
        async with workflow.checker_pool.lease(explorer) as checker:
            verdict = await checker.review_reference_adoption(
                format_adoption_plan_for_review(plan)
            )
            if verdict is None:
                raise RuntimeError(
                    f"{checker.agent_name} did not review the reference adoption plan."
                )
            checker_name = checker.agent_name
        approved, reason = verdict
        if approved:
            created_ids = commit_reference_adoption(
                plan,
                workflow=workflow,
                workgroup_name=group.workgroup_name,
                explorer_name=explorer.agent_name,
                checker_name=checker_name,
                checker_reason=reason,
            )
            if created_ids:
                await workflow.ensure_fresh_report()
                return
            await subflow.ensure_target_profile(explorer)
            if workflow.task.should_stop:
                return
            await explorer.prepare_baseline(allow_reference_adoption=False)
            return
        feedback = reason

    logger.warning(
        "Reference adoption was not approved after {} attempt(s) ({}); falling back to fresh baseline #0.",
        limit,
        feedback,
    )
    if not workflow.task.should_stop and pool.is_empty():
        await subflow.ensure_target_profile(explorer)
        if not workflow.task.should_stop:
            await explorer.prepare_baseline(allow_reference_adoption=False, feedback=feedback)


async def review_baseline_setup(
    subflow: ExplorationSubflow,
    group: Workgroup,
    *,
    resume_explore: bool = False,
    initial_feedback: str | None = None,
) -> bool:
    """Run static Checker review on `#0`'s unedited checkout, commands, and `target_metrics`.

    Baseline review loop:
        [rework / `resume_explore`] `explorer.explore_item("#0")` --> `checker.review_exploration("#0")`
            +-- `approve`               --> return `True`
            +-- `continue_exploration`  --> loop up to `max_attempts` with Checker feedback
            +-- `retire_workgroup`      --> settle `#0` if `task_stop` confirmed, else raise
    """
    workflow = subflow.workflow
    explorer = group.member(ExplorerAgent)
    pool = workflow.exploration_pool
    feedback: str | None = initial_feedback
    limit = workflow.config.max_attempts
    for attempt_index in range(limit):
        if workflow.task.should_stop:
            return False
        if attempt_index > 0 or resume_explore:
            subflow.record_group_stage(
                group,
                "implement",
                item_id=BASELINE_ID,
                direction_feedback=feedback,
            )
            if not await explorer.explore_item(BASELINE_ID, feedback):
                raise RuntimeError(
                    f"{explorer.agent_name} did not submit revised baseline #0 setup."
                )
            if workflow.task.should_stop:
                return False
        subflow.record_group_stage(
            group,
            "implement",
            item_id=BASELINE_ID,
            awaiting_implementation_review=True,
        )
        assert workflow.checker_pool is not None
        async with workflow.checker_pool.lease(explorer, item_id=BASELINE_ID) as checker:
            review = await checker.review_exploration(BASELINE_ID)
            if review is None:
                raise RuntimeError(f"{checker.agent_name} did not review baseline #0 setup.")
            feedback = review["reason"]
            approved = review["result"] == "approve"
            pool.update(
                BASELINE_ID,
                record_entry=f"\n**Exploration review — {review['result']}:** {feedback}\n",
            )
            if approved:
                return True
            if review["result"] == "retire_workgroup":
                if checker.apply_task_stop():
                    pool.update(BASELINE_ID, status="mature", analysis_summary=feedback)
                    subflow.mark_baseline_settled()
                    return False
                raise RuntimeError(f"Baseline #0 setup was rejected: {feedback}")
        subflow.record_group_stage(
            group,
            "implement",
            item_id=BASELINE_ID,
            awaiting_implementation_review=False,
            direction_feedback=feedback,
        )
    raise RuntimeError(f"Baseline #0 setup still needs rework after {limit} reviews: {feedback}")


async def activate_initial_workgroup(subflow: ExplorationSubflow, group: Workgroup) -> None:
    """Transition settled `workgroup-1` directly into candidate direction selection or park dormant."""
    from .exploration_subflow import NewExplorationRound

    workflow = subflow.workflow
    if workflow.task.should_stop:
        return
    if (
        subflow.explorer_workgroup_quota() != 0
        and workflow.agent_scheduler.can_reuse_workgroup(group)
    ):
        suggestion = (
            subflow.requested_directions.popleft() if subflow.requested_directions else None
        )
        subflow.enqueue_direction_round(
            group,
            NewExplorationRound(suggested_direction=suggestion),
            continuing=True,
        )
        subflow.record_group_stage(
            group,
            "select_direction",
            suggested_direction=suggestion,
        )
    else:
        await group.park_members()
        subflow.slot(group).dormant = True
        subflow.record_group_stage(group, "select_direction")


async def conclude_baseline_item(
    subflow: ExplorationSubflow,
    group: Workgroup,
    *,
    initial_feedback: str | None = None,
    allow_in_node_loop: bool = True,
) -> ExplorationStepResult:
    """Conclude `#0`'s measurement, iterating broken setups or publishing `#0` as `mature`.

    Baseline conclusion flow:
        `explorer.conclude_exploration("#0")`
            +-- `retry_experiment`                        --> re-enter `implement_and_review_item("#0")`
            +-- `continue_exploration` | `start_new_round` --> `checker.review_progress("#0")` --> `settle_baseline`
            +-- `finish`                                  --> `checker.review_finish("#0")`   --> `settle_baseline`
    """
    from .exploration_subflow import NewExplorationRound, NoViableDirectionFound

    workflow = subflow.workflow
    if not await subflow.ensure_group_members(group):
        subflow.mark_baseline_settled()
        return "task_stopped"
    feedback: str | None = initial_feedback
    slot = subflow.slot(group)
    saved_cp = slot.checkpoint
    if (
        saved_cp is not None
        and saved_cp.stage == "review_continuation"
        and saved_cp.continuation_conclusion is not None
    ):
        next_round = NewExplorationRound(
            required_parent_exploration_id=saved_cp.required_parent_exploration_id,
        )
        outcome = await finalize_baseline_continuation(
            subflow, group, saved_cp.continuation_conclusion, next_round
        )
        if not (isinstance(outcome, tuple) and outcome[0] == "rejected"):
            slot.finish_review_attempts = 0
            return outcome
        slot.finish_review_attempts += 1
        feedback = outcome[1]

    subflow.record_group_stage(group, "conclude", item_id=BASELINE_ID)
    explorer = group.member(ExplorerAgent)
    pool = workflow.exploration_pool
    limit = workflow.config.max_attempts
    while slot.finish_review_attempts < limit:
        if workflow.task.should_stop:
            subflow.mark_baseline_settled()
            return "task_stopped"
        decision = await explorer.conclude_exploration(BASELINE_ID, feedback)
        if decision is None:
            subflow.finalize_aborted_item(
                group, BASELINE_ID, "Explorer did not submit a baseline conclusion."
            )
            return subflow.round_after_aborted_item(group)
        if workflow.task.should_stop:
            subflow.mark_baseline_settled()
            return "task_stopped"
        action, conclusion, _publish, _routine_retirement = decision
        if action == "retry_experiment":
            if not allow_in_node_loop:
                slot.finish_review_attempts += 1
                feedback = (
                    "Checker stopped further baseline retry loops; finalize baseline #0 "
                    "with start_new_round, continue_exploration, or finish."
                )
                continue
            slot.finish_review_attempts = 0
            subflow.baseline_attempts += 1
            subflow.record_group_stage(
                group,
                "implement",
                item_id=BASELINE_ID,
                direction_feedback=conclusion,
            )
            return await subflow.implement_and_review_item(
                group, BASELINE_ID, initial_feedback=conclusion
            )

        if action != "finish":
            required_parent = BASELINE_ID if action == "continue_exploration" else None
            subflow.record_group_stage(
                group,
                "review_continuation",
                item_id=BASELINE_ID,
                required_parent_exploration_id=required_parent,
                continuation_conclusion=conclusion,
                continuation_publish=True,
            )
            next_round = NewExplorationRound(required_parent_exploration_id=required_parent)
            outcome = await finalize_baseline_continuation(subflow, group, conclusion, next_round)
            if isinstance(outcome, tuple) and outcome[0] == "rejected":
                slot.finish_review_attempts += 1
                subflow.record_group_stage(group, "conclude", item_id=BASELINE_ID)
                feedback = outcome[1]
                continue
            slot.finish_review_attempts = 0
            return outcome

        remaining = limit - slot.finish_review_attempts
        assert workflow.checker_pool is not None
        stopped_by_checker = False
        async with workflow.checker_pool.lease(explorer, item_id=BASELINE_ID) as checker:
            review = await checker.review_finish(
                BASELINE_ID,
                conclusion,
                attempts_left=remaining,
                publish=True,
            )
            if review is not None:
                feedback = review["reason"]
                verdict = "approved" if review["approved"] else "rejected"
                pool.append_record(BASELINE_ID, f"\n**Finish {verdict}:** {feedback}\n")
                if review["approved"]:
                    pool.update(BASELINE_ID, status="mature")
                    settle_baseline(subflow, group)
                    stopped_by_checker = checker.apply_task_stop()
                elif checker.apply_task_stop():
                    pool.update(BASELINE_ID, status="mature")
                    subflow.mark_baseline_settled()
                    stopped_by_checker = True
        if review is None:
            subflow.finalize_aborted_item(
                group, BASELINE_ID, "Checker did not submit the baseline finish review."
            )
            return subflow.round_after_aborted_item(group)
        if review["approved"]:
            slot.finish_review_attempts = 0
            slot.consecutive_aborted_rounds = 0
            if stopped_by_checker or workflow.task.should_stop:
                return "task_stopped"
            return NoViableDirectionFound(subflow.current_search_state())
        if stopped_by_checker:
            slot.finish_review_attempts = 0
            return "task_stopped"
        slot.finish_review_attempts += review["attempts_used"]

    subflow.finalize_aborted_item(
        group,
        BASELINE_ID,
        f"Baseline conclusion review limit ({limit}) reached: {feedback}",
    )
    return subflow.round_after_aborted_item(group)


async def finalize_baseline_continuation(
    subflow: ExplorationSubflow,
    group: Workgroup,
    conclusion: str,
    next_round: NewExplorationRound,
) -> RoundDecision | tuple[Literal["rejected"], str]:
    """Verify `#0`'s baseline readiness with Checker, settle `#0`, and enter candidate rounds."""
    from .exploration_subflow import NewExplorationRound

    workflow = subflow.workflow
    explorer = group.member(ExplorerAgent)
    pool = workflow.exploration_pool
    assert workflow.checker_pool is not None
    stopped_by_checker = False
    async with workflow.checker_pool.lease(explorer, item_id=BASELINE_ID) as checker:
        progress = await checker.review_progress(BASELINE_ID, conclusion, publish=True)
        if progress is None:
            subflow.finalize_aborted_item(
                group, BASELINE_ID, "Checker did not submit the baseline progress review."
            )
            return subflow.round_after_aborted_item(group)
        reason = progress["reason"]
        if not progress["approved"]:
            pool.append_record(
                BASELINE_ID,
                f"\n**Baseline finalization rejected — continue #0:** {reason}\n",
            )
            return ("rejected", reason)
        subflow.slot(group).consecutive_aborted_rounds = 0
        made_progress = progress["made_progress"]
        label = "Progress" if made_progress else "No new progress"
        pool.append_record(BASELINE_ID, f"\n**{label}:** {reason}\n")
        pool.update(BASELINE_ID, status="mature")
        settle_baseline(subflow, group)
        stopped_by_checker = checker.apply_task_stop()
    if stopped_by_checker or workflow.task.should_stop:
        return "task_stopped"
    if subflow.requested_directions and next_round.suggested_direction is None:
        next_round = NewExplorationRound(
            suggested_direction=subflow.requested_directions.popleft(),
            required_parent_exploration_id=next_round.required_parent_exploration_id,
        )
    return next_round


def settle_baseline(subflow: ExplorationSubflow, group: Workgroup) -> None:
    """Mark `#0` settled, notify active peers, and release parked conclusions."""
    subflow.mark_baseline_settled()
    baseline_item = subflow.workflow.exploration_pool.get(BASELINE_ID)
    valid_metrics = [
        f"{m.condition} / {m.metric} = {m.value} {m.unit}"
        for m in baseline_item.measurements
        if m.status == "valid" and m.value is not None
    ]
    summary = (
        "; ".join(valid_metrics)
        or baseline_item.experiment_summary
        or baseline_item.analysis_summary
        or "completed"
    )
    broadcast_baseline_notice(
        subflow,
        f"[Baseline #{BASELINE_ID} settled] Baseline #{BASELINE_ID} is now mature ({summary}). "
        "Use `comparison_catalog` / exploration #0's record for baseline comparisons.",
        exclude_group=group,
        include_experimenters=False,
    )
    subflow.workflow.save_checkpoint()


def broadcast_baseline_notice(
    subflow: ExplorationSubflow,
    message: str,
    *,
    exclude_group: Workgroup | None = None,
    include_experimenters: bool = False,
) -> None:
    """Queue a baseline update in the inbox of active peer Explorers (and optionally Experimenters)."""
    for agent in tuple(subflow.workflow.agent_scheduler.active_agents):
        if agent.workgroup is exclude_group or agent.state in (AgentState.RETIRED, AgentState.FAILED):
            continue
        if isinstance(agent, ExplorerAgent) or (
            include_experimenters and isinstance(agent, ExperimenterAgent)
        ):
            agent.add_to_inbox(message)


def broadcast_mature_node_notice(
    subflow: ExplorationSubflow,
    exploration_item_id: str,
    *,
    exclude_group: Workgroup | None = None,
) -> None:
    """Queue a non-interrupting frontier update in active peer Explorers' inboxes when a `mature` node lands."""
    if exploration_item_id == BASELINE_ID:
        return
    item = subflow.workflow.exploration_pool.get(exploration_item_id)
    parents = ", ".join(f"#{pid}" for pid in item.parent_exploration_ids) or "root"
    adopted = f", adopted={item.adopted_conditions}" if item.adopted_conditions else ""
    headline = " ".join(
        (item.experiment_summary or item.analysis_summary or item.description).split()
    )[:200]
    broadcast_baseline_notice(
        subflow,
        f"[Mature node #{exploration_item_id}] {item.name} (parents: {parents}{adopted}): {headline}",
        exclude_group=exclude_group,
    )
