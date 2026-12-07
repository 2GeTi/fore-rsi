# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` initialization, `--reference` adoption, settlement, and peer frontier notices."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState

from ..agents.experimenter import ExperimenterAgent
from ..agents.explorer import ExplorerAgent
from ..checkpoint import EXPLORERS_WORKGROUP_NAME
from ..reference_adoption import (
    commit_reference_adoption,
    format_adoption_plan_for_review,
)

if TYPE_CHECKING:
    from .exploration_subflow import ExplorationSubflow, ExplorerSlot

__all__ = [
    "activate_initial_slot",
    "broadcast_baseline_notice",
    "broadcast_mature_node_notice",
    "initialize_empty_pool",
    "initialize_explorers",
    "settle_baseline",
]


async def initialize_explorers(subflow: ExplorationSubflow) -> None:
    """Prepare `#0` (or adopt `--reference` frontier) on `explorer-1` in `explorers` and dispatch `#0`.

    Baseline initialization flow:
        acquire `explorer-1` inside shared `explorers` pool
            +-- `pool.is_empty()` & `reference_sessions` --> `initialize_empty_pool`
            |                                                (adopt `#0..#K` & `shared/` docs,
            |                                                 or `ensure_target_profile` + `#0`)
            +-- otherwise                                --> `ensure_target_profile` + `#0`
            --> `#0` registered:
                +-- `#0.experiment_spec` non-null --> head-queue `#0` (`register_in_flight_experiment`)
                |                                     & open scout `Explorer`s until `#0` settles to full quota
                +-- `#0.experiment_spec` null     --> audit `#0` via `CheckerPool.review_publication`
                                                      --> mark `#0` `mature`, `baseline_settled=True`
    """
    workflow = subflow.workflow
    await subflow.wait_for_team_quota()
    while not workflow.task.should_stop:
        slot: ExplorerSlot | None = None
        try:
            slot = await subflow.ensure_initial_slot()
            if slot is None:
                return
            slot.dormant = False
            if slot.round_started_at is None:
                slot.round_started_at = workflow.task.elapsed_seconds
            if workflow.exploration_pool.is_empty():
                slot.stage = "select_direction"
                workflow.save_checkpoint()

            explorer = slot.explorer
            assert explorer is not None
            pool = workflow.exploration_pool
            if pool.is_empty() and workflow.reference_sessions:
                await initialize_empty_pool(subflow, slot)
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
                    await initialize_empty_pool(subflow, slot)
                    if workflow.task.should_stop:
                        return

            baseline_item = pool.get(BASELINE_ID)
            if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                if baseline_item.experiment_spec:
                    completion = workflow.experiments.queue_exploration_item_for_experiment(
                        BASELINE_ID
                    )
                    if completion is None:
                        return
                    subflow.register_in_flight_experiment(BASELINE_ID, completion)
                    await activate_initial_slot(subflow, slot)
                else:
                    slot.enter_conclude(BASELINE_ID)
                subflow.baseline_initialized = True
                workflow.save_checkpoint()
            else:
                if baseline_item.status in ("mature", "retired"):
                    subflow.mark_baseline_settled()
                if slot.item_id is None and slot.idle_search_state is None and not slot.dormant:
                    await activate_initial_slot(subflow, slot)
                subflow.baseline_initialized = True
                workflow.save_checkpoint()
            break
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                quota_err = await subflow.try_recover_quota_fault(error)
                if quota_err is not None:
                    if slot is not None and slot.explorer is not None:
                        cfg = slot.explorer.agent_runtime.agent_config
                        if (
                            slot.explorer.state == AgentState.FAILED
                            or (canonical_harness_name(cfg.harness), cfg.model)
                            in workflow.agent_scheduler.exhausted_models
                        ):
                            await subflow.discard_slot_member(slot)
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


async def initialize_empty_pool(subflow: ExplorationSubflow, slot: ExplorerSlot) -> None:
    """Populate an empty `ExplorationPool` via Checker-approved `--reference` adoption or fresh `#0`."""
    workflow = subflow.workflow
    explorer = slot.explorer
    assert explorer is not None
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
            checker_model = checker.agent_runtime.agent_config.model
        approved, reason = verdict
        if approved:
            created_ids = commit_reference_adoption(
                plan,
                workflow=workflow,
                workgroup_name=EXPLORERS_WORKGROUP_NAME,
                explorer_name=explorer.agent_name,
                checker_name=checker_name,
                checker_model=checker_model,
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


async def activate_initial_slot(subflow: ExplorationSubflow, slot: ExplorerSlot) -> None:
    """Transition `slot` into candidate direction selection or park dormant if quota shrank."""
    from .exploration_subflow import NewExplorationRound

    workflow = subflow.workflow
    if workflow.task.should_stop:
        return
    if subflow.explorer_pool_quota() != 0 and subflow.can_reuse_slot(slot):
        suggestion = (
            subflow.requested_directions.popleft() if subflow.requested_directions else None
        )
        slot.begin_round(NewExplorationRound(suggested_direction=suggestion))
    else:
        await subflow.park_slot_dormant(slot)
    workflow.save_checkpoint()


def settle_baseline(subflow: ExplorationSubflow, *, exclude: ExplorerAgent | None = None) -> None:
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
        exclude_explorer=exclude,
        include_experimenters=False,
    )
    subflow.workflow.save_checkpoint()


def broadcast_baseline_notice(
    subflow: ExplorationSubflow,
    message: str,
    *,
    exclude_explorer: ExplorerAgent | None = None,
    include_experimenters: bool = False,
) -> None:
    """Queue a baseline or frontier update in the inbox of active peer Explorers (and optionally Experimenters)."""
    for agent in tuple(subflow.workflow.agent_scheduler.active_agents):
        if agent is exclude_explorer or agent.state in (AgentState.RETIRED, AgentState.FAILED):
            continue
        if isinstance(agent, ExplorerAgent) or (
            include_experimenters and isinstance(agent, ExperimenterAgent)
        ):
            agent.add_to_inbox(message)


def broadcast_mature_node_notice(
    subflow: ExplorationSubflow,
    exploration_item_id: str,
    *,
    exclude_explorer: ExplorerAgent | None = None,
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
        exclude_explorer=exclude_explorer,
    )
    subflow.wake_dispatcher()
