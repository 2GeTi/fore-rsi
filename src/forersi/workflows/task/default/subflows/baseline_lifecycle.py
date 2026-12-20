# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Baseline `#0` initialization, `--reference` adoption, settlement, and peer frontier notices."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState, AgentTransientTurnError

from ..agents.experimenter import ExperimenterAgent
from ..agents.explorer import ExplorerAgent
from ..checkpoint import EXPLORERS_WORKGROUP_NAME
from ..reference_adoption import (
    commit_reference_adoption,
    format_adoption_plan_for_review,
)
from .target_profile_lifecycle import start_cold_start_target_profile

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


async def initialize_explorers(
    subflow: ExplorationSubflow,
    tasks: asyncio.TaskGroup,
) -> None:
    """Prepare `#0` (or adopt `--reference` frontier) on `explorer-1` in `explorers` and dispatch `#0`.

    Baseline initialization flow:
        acquire `explorer-1` inside shared `explorers` pool
            +-- `pool.is_empty()` & `reference_sessions` --> `initialize_empty_pool`
            |                                                (adopt `#0..#K` & `shared/` docs,
            |                                                 or fresh `#0`)
            +-- `pool.is_empty()` (cold start)           --> release `initial_reference_resolved`
            |                                                (`ExperimentSubflow` starts `experiment_runbook.md`),
            |                                                launch `target_profile.md` under `tasks` on a peer
            |                                                Explorer when `Explorer` quota >= 2, and run
            |                                                `initialize_empty_pool` (`prepare_baseline` `#0`)
            --> `#0` registered:
                +-- `#0.experiment_spec` non-null --> head-queue `#0` (`register_in_flight_experiment`)
                |                                     & return immediately so peer Explorers (and any
                |                                     single-slot `target_profile.md`) run in parallel
                +-- `#0.experiment_spec` null     --> enter `conclude` `#0` directly without blocking
    """
    workflow = subflow.workflow
    await subflow.wait_for_team_quota()
    transient_failures = 0
    while not subflow.is_stopping():
        slot: ExplorerSlot | None = None
        try:
            slot = await subflow.ensure_initial_slot()
            if slot is None:
                if subflow.is_stopping():
                    return
                await subflow.wait_for_team_quota()
                continue
            slot.dormant = False
            if slot.round_started_at is None:
                slot.round_started_at = workflow.task.elapsed_seconds
            if workflow.exploration_pool.is_empty():
                slot.stage = "select_direction"
                workflow.save_checkpoint()

            pool = workflow.exploration_pool
            if pool.is_empty():
                async with subflow.llm_step_gate(slot, exempt_quota=True):
                    if subflow.is_stopping():
                        return
                    if not workflow.reference_sessions:
                        workflow.initial_reference_resolved.set()
                        start_cold_start_target_profile(subflow, exclude_slot=slot, tasks=tasks)
                    await initialize_empty_pool(subflow, slot, tasks)
                workflow.initial_reference_resolved.set()
                if subflow.is_stopping():
                    return
            else:
                workflow.initial_reference_resolved.set()

            baseline_item = pool.get(BASELINE_ID)
            if baseline_item.status == "exploring" and baseline_item.experiment_result is None:
                if baseline_item.experiment_spec:
                    completion = workflow.experiments.queue_exploration_item_for_experiment(
                        BASELINE_ID
                    )
                    if completion is None:
                        return
                    subflow.register_in_flight_experiment(BASELINE_ID, completion)
                    subflow.baseline_initialized = True
                    await activate_initial_slot(subflow, slot)
                elif slot.item_id == BASELINE_ID and slot.stage in (
                    "conclude",
                    "review_publication",
                ):
                    subflow.baseline_initialized = True
                else:
                    if (
                        baseline_item.reused_from is not None
                        and baseline_item.submitted_workspace_fingerprint is None
                        and baseline_item.analysis_summary is None
                    ):
                        slot.enter_implement(BASELINE_ID)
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
        except AgentTransientTurnError as error:
            transient_failures += 1
            await subflow.discard_failed_slot_member(slot) if slot is not None else None
            workflow.save_checkpoint()
            if subflow.is_stopping():
                return
            if transient_failures >= workflow.config.max_attempts:
                raise
            delay = min(30.0, subflow.PAUSED_SLOT_COOLDOWN_SECONDS)
            logger.warning(
                "Baseline initialization hit transient error (recovery {}/{}); retrying in {:.0f}s in place: {}",
                transient_failures,
                workflow.config.max_attempts,
                delay,
                error,
            )
            deadline = asyncio.get_running_loop().time() + delay
            while not subflow.is_stopping():
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                await subflow.wait_for_signal(
                    subflow.state_changed,
                    workflow.agent_scheduler.quota_changed,
                    workflow.stop_requested,
                    timeout=remaining,
                )
            continue
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError):
                quota_err = await subflow.try_recover_quota_fault(error)
                if quota_err is not None:
                    if slot is not None and slot.explorer is not None:
                        cfg = slot.explorer.agent_runtime.agent_config
                        if (
                            slot.explorer.state == AgentState.FAILED
                            or workflow.agent_scheduler.is_pair_exhausted(
                                canonical_harness_name(cfg.harness), cfg.model
                            )
                        ):
                            await subflow.discard_slot_member(slot)
                    workflow.save_checkpoint()
                    logger.warning(
                        "Model quota exhausted during baseline setup; failing over to remaining healthy model slots: {}",
                        quota_err,
                    )
                    continue
            raise
    if subflow.is_stopping():
        return
    await subflow.wait_for_team_quota()


async def initialize_empty_pool(
    subflow: ExplorationSubflow,
    slot: ExplorerSlot,
    tasks: asyncio.TaskGroup,
) -> None:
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
        if subflow.is_stopping():
            return
        await explorer.prepare_baseline(allow_reference_adoption=True, feedback=feedback)
        if not pool.is_empty() or subflow.is_stopping():
            return
        plan = explorer.staged_reference_adoption
        assert plan is not None
        assert workflow.checker_sidecar is not None
        (
            approved,
            reason,
            checker_name,
            checker_model,
        ) = await workflow.checker_sidecar.review_reference_adoption(
            explorer,
            format_adoption_plan_for_review(plan),
        )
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
            workflow.initial_reference_resolved.set()
            start_cold_start_target_profile(subflow, exclude_slot=slot, tasks=tasks)
            await explorer.prepare_baseline(allow_reference_adoption=False)
            return
        feedback = reason

    logger.warning(
        "Reference adoption was not approved after {} attempt(s) ({}); falling back to fresh baseline #0.",
        limit,
        feedback,
    )
    if not subflow.is_stopping() and pool.is_empty():
        workflow.initial_reference_resolved.set()
        start_cold_start_target_profile(subflow, exclude_slot=slot, tasks=tasks)
        await explorer.prepare_baseline(allow_reference_adoption=False, feedback=feedback)


async def activate_initial_slot(subflow: ExplorationSubflow, slot: ExplorerSlot) -> None:
    """Transition `slot` into candidate direction selection or park dormant if quota shrank."""
    workflow = subflow.workflow
    if subflow.is_stopping():
        return
    if subflow.explorer_pool_quota() != 0 and subflow.can_reuse_slot(slot):
        slot.begin_round(subflow.claim_next_round_assignment())
    else:
        await subflow.park_slot_dormant(slot)
    workflow.save_checkpoint()


def settle_baseline(subflow: ExplorationSubflow, *, exclude: ExplorerAgent | None = None) -> None:
    """Mark `#0` settled, arm single-owner post-`#0` calibration if still uncalibrated, and notify peers."""
    subflow.mark_baseline_settled()
    in_flight_study = any(s.studying_target_profile for s in subflow.slots.values())
    if (
        subflow.workflow.has_measured_baseline()
        and not subflow.workflow.target_profile_baseline_calibrated
        and (
            subflow.workflow.has_target_profile()
            or in_flight_study
            or not subflow.target_profile.attempted
        )
    ):
        subflow.workflow.baseline_profile_needs_calibration = True
        if not in_flight_study:
            subflow.target_profile.attempted = False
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
    calibrated_note = (
        f" Re-read `{subflow.workflow.target_profile_path}` for empirically calibrated "
        f"#{BASELINE_ID} hotspot shares and falsified pre-run assumptions."
        if subflow.workflow.target_profile_baseline_calibrated
        and subflow.workflow.has_target_profile()
        else ""
    )
    broadcast_baseline_notice(
        subflow,
        f"[Baseline #{BASELINE_ID} settled] Baseline #{BASELINE_ID} is now mature ({summary}). "
        f"Use `comparison_catalog` / exploration #0's record for baseline comparisons.{calibrated_note}",
        exclude_explorer=exclude,
        include_experimenters=True,
    )
    subflow.workflow.save_checkpoint()


def broadcast_baseline_notice(
    subflow: ExplorationSubflow,
    message: str,
    *,
    exclude_explorer: ExplorerAgent | None = None,
    include_experimenters: bool = False,
) -> None:
    """Queue a baseline or frontier update in the inbox of peer Explorers (and optionally Experimenters)."""
    scheduler = subflow.workflow.agent_scheduler
    candidates = (*scheduler.active_agents, *scheduler.dormant_agents)
    for agent in candidates:
        if (
            agent is exclude_explorer
            or agent.state == AgentState.FAILED
            or agent.agent_runtime.closed
        ):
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
    """Queue a non-interrupting frontier update in peer Explorers' and Experimenters' inboxes when a `mature` node lands."""
    if exploration_item_id == BASELINE_ID:
        return
    item = subflow.workflow.exploration_pool.get(exploration_item_id)
    parents = ", ".join(f"#{pid}" for pid in item.parent_exploration_ids) or "root"
    adopted = (
        f", adopted={item.adopted_conditions}"
        if item.adopted_conditions
        else ", foundation milestone (adopted_conditions=[])"
    )
    headline = " ".join(
        (item.experiment_summary or item.analysis_summary or item.description).split()
    )[:200]
    broadcast_baseline_notice(
        subflow,
        f"[Mature node #{exploration_item_id}] {item.name} (parents: {parents}{adopted}): {headline}",
        exclude_explorer=exclude_explorer,
        include_experimenters=True,
    )
    subflow.wake_dispatcher()
