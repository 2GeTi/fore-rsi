# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` initialization, `--reference` adoption, settlement, and peer frontier notices."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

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
    from .exploration_subflow import ExplorationSubflow, WorkgroupSlot

__all__ = [
    "activate_initial_workgroup",
    "broadcast_baseline_notice",
    "broadcast_mature_node_notice",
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
                +-- `#0.experiment_spec` non-null --> head-queue `#0` (`slot.enter_experiment_wait`,
                |                                     keep `workgroup-1` pane open in `SLEEPING`)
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

            slot = subflow.slot(baseline_group)
            slot.dormant = False
            if slot.round_started_at is None:
                slot.round_started_at = workflow.task.elapsed_seconds
            if workflow.exploration_pool.is_empty():
                slot.stage = "select_direction"
                workflow.save_checkpoint()

            explorer = baseline_group.member(ExplorerAgent)
            pool = workflow.exploration_pool
            if pool.is_empty() and workflow.reference_sessions:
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
                    await initialize_empty_pool(subflow, baseline_group)
                    if workflow.task.should_stop:
                        return

            baseline_item = pool.get(BASELINE_ID)
            if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                resume_explore = (
                    slot.item_id == BASELINE_ID
                    and slot.stage == "implement"
                    and not slot.awaiting_implementation_review
                    and (subflow.baseline_attempts > 0 or bool(slot.direction_feedback))
                )
                if not await review_baseline_setup(
                    subflow,
                    slot,
                    resume_explore=resume_explore,
                    initial_feedback=slot.direction_feedback if slot.item_id == BASELINE_ID else None,
                ):
                    return
                baseline_item = pool.get(BASELINE_ID)
                if baseline_item.experiment_spec:
                    completion = workflow.experiments.queue_exploration_item_for_experiment(
                        BASELINE_ID
                    )
                    if completion is None:
                        return
                    slot.enter_experiment_wait(BASELINE_ID, completion)
                    if (
                        subflow.explorer_workgroup_quota() == 0
                        or not workflow.agent_scheduler.can_reuse_workgroup(baseline_group)
                    ):
                        await baseline_group.park_members()
                else:
                    pool.update(BASELINE_ID, status="mature")
                    subflow.mark_baseline_settled()
                    await activate_initial_workgroup(subflow, slot)
                subflow.baseline_initialized = True
                workflow.save_checkpoint()
            else:
                if baseline_item.status in ("mature", "retired"):
                    subflow.mark_baseline_settled()
                if slot.item_id is None and slot.idle_search_state is None and not slot.dormant:
                    await activate_initial_workgroup(subflow, slot)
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
    slot: WorkgroupSlot,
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
    group = slot.workgroup
    explorer = group.member(ExplorerAgent)
    pool = workflow.exploration_pool
    feedback: str | None = initial_feedback
    limit = workflow.config.max_attempts
    for attempt_index in range(limit):
        if workflow.task.should_stop:
            return False
        if attempt_index > 0 or resume_explore:
            slot.enter_implement(BASELINE_ID, feedback=feedback)
            workflow.save_checkpoint()
            if not await explorer.explore_item(BASELINE_ID, feedback):
                raise RuntimeError(
                    f"{explorer.agent_name} did not submit revised baseline #0 setup."
                )
            if workflow.task.should_stop:
                return False
        slot.enter_implement(BASELINE_ID, feedback=feedback, awaiting_review=True)
        workflow.save_checkpoint()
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
        slot.enter_implement(BASELINE_ID, feedback=feedback, awaiting_review=False)
        workflow.save_checkpoint()
    raise RuntimeError(f"Baseline #0 setup still needs rework after {limit} reviews: {feedback}")


async def activate_initial_workgroup(subflow: ExplorationSubflow, slot: WorkgroupSlot) -> None:
    """Transition settled `workgroup-1` directly into candidate direction selection or park dormant."""
    from .exploration_subflow import NewExplorationRound

    workflow = subflow.workflow
    if workflow.task.should_stop:
        return
    group = slot.workgroup
    if (
        subflow.explorer_workgroup_quota() != 0
        and workflow.agent_scheduler.can_reuse_workgroup(group)
    ):
        suggestion = (
            subflow.requested_directions.popleft() if subflow.requested_directions else None
        )
        slot.begin_round(NewExplorationRound(suggested_direction=suggestion))
    else:
        await group.park_members()
        slot.dormant = True
        slot.begin_round(NewExplorationRound())
    workflow.save_checkpoint()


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
    subflow.wake_dispatcher()
