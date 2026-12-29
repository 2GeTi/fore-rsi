# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Saved member allocation resolution, quota-exhaustion failover, and live quota recovery.

Owns seat-indexed `AgentConfig` reconstruction from persisted `TaskRevision` team allocations,
single-owner quota exhaustion decisions (in-place credential reload vs pause vs seat replacement),
and live quota recovery propagation across a root workflow and its active subworkflows.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import AgentConfig
from forersi.workflow_runtimes.handoffs.turn_recovery import rebind_member_credentials_in_place
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.operator_lifecycle import (
    reconcile_idle_entry_or_coordinator_account,
)
from forersi.workflow_runtimes.types import AgentState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
    from forersi.workflow_runtimes.runtime.agent_scheduler import AgentScheduler

__all__ = [
    "reconcile_workflow_quota_recovery",
    "resolve_saved_member_config",
    "resolve_saved_standby_role_configs",
    "resolve_workflow_quota_exhaustion",
]


def resolve_saved_standby_role_configs(workflow: BaseWorkflow) -> dict[str, AgentConfig]:
    """Resolve one default `AgentConfig` per team role from the saved `TaskRevision` for standby viewing."""
    configs: dict[str, AgentConfig] = {}
    task_store = getattr(workflow, "task", None)
    existing_revision = (
        getattr(task_store, "current_task", None) if task_store is not None else None
    )
    if existing_revision is None:
        return configs
    default_harness = workflow.config.harness_or_default
    saved_team = existing_revision.task_submission.agent_team
    eff_fn = getattr(workflow, "effective_team_roles", None)
    role_map = eff_fn(saved_team.roles) if callable(eff_fn) else saved_team.roles
    for role_name, allocations in role_map.items():
        if not allocations:
            continue
        chosen = next((a for a in allocations if a.quota != 0), allocations[0])
        configs[role_name] = AgentConfig(
            harness=chosen.harness or default_harness,
            model=chosen.model,
            effort=chosen.effort,
            max_subagents=chosen.max_subagents,
            auto_compact_tokens=saved_team.effective_auto_compact_tokens,
            specialty=chosen.specialty,
            skills=chosen.skills,
            knowledge=chosen.knowledge,
        )
    return configs


def resolve_saved_member_config(
    workflow: BaseWorkflow,
    role_name: str,
    agent_name: str,
    *,
    preferred_harness: str | None = None,
) -> AgentConfig | None:
    """Resolve slice-accurate `AgentConfig` (with atomic `(harness, model, effort)`, `specialty`, `skills`, and `knowledge`) for a saved member."""
    task_store = getattr(workflow, "task", None)
    existing_revision = (
        getattr(task_store, "current_task", None) if task_store is not None else None
    )
    if existing_revision is None:
        return None
    default_harness = workflow.config.harness_or_default
    canonical_default = canonical_harness_name(default_harness)
    target_canonical = (
        canonical_harness_name(preferred_harness)
        if preferred_harness and preferred_harness.strip()
        else None
    )
    saved_team = existing_revision.task_submission.agent_team
    eff_fn = getattr(workflow, "effective_team_roles", None)
    role_map = eff_fn(saved_team.roles) if callable(eff_fn) else saved_team.roles
    _, seat_num, _ = parse_member_seat_and_generation(agent_name)
    slot_number: int | None = seat_num if seat_num >= 1 else None
    raw_role_allocs = list(role_map.get(role_name, ()))
    allocations = [a for a in raw_role_allocs if a.quota != 0]

    def _pick_by_seat_number[AllocT: Any](pool: Sequence[AllocT]) -> AllocT:
        chosen_alloc = pool[0]
        if slot_number is not None and len(pool) > 1:
            running = 0
            for alloc in pool:
                if alloc.quota == "unlimited":
                    return alloc
                running += int(alloc.quota)
                if slot_number <= running:
                    return alloc
            return pool[-1]
        return chosen_alloc

    if target_canonical is not None:
        # First try exact global seat-index resolution so heterogeneous harness pools map
        # seat N to its original allocation shard rather than collapsing high seat numbers.
        global_pick = _pick_by_seat_number(allocations) if allocations else None
        if (
            global_pick is not None
            and canonical_harness_name(global_pick.harness or canonical_default) == target_canonical
        ):
            allocations = [global_pick]
        elif matching_nonzero := [
            a
            for a in allocations
            if canonical_harness_name(a.harness or canonical_default) == target_canonical
        ]:
            allocations = matching_nonzero
        elif matching_any_role := [
            a
            for a in raw_role_allocs
            if canonical_harness_name(a.harness or canonical_default) == target_canonical
        ]:
            allocations = matching_any_role
        else:
            donor_match = next(
                (
                    a
                    for donor_allocs in role_map.values()
                    for a in donor_allocs
                    if canonical_harness_name(a.harness or canonical_default) == target_canonical
                ),
                None,
            )
            if donor_match is not None:
                return AgentConfig(
                    harness=donor_match.harness or target_canonical,
                    model=donor_match.model,
                    effort=donor_match.effort,
                    max_subagents=donor_match.max_subagents,
                    auto_compact_tokens=saved_team.effective_auto_compact_tokens,
                )
            return None
    if not allocations:
        fallback_cfg = resolve_saved_standby_role_configs(workflow).get(role_name)
        if (
            fallback_cfg is not None
            and target_canonical is not None
            and canonical_harness_name(fallback_cfg.harness) != target_canonical
        ):
            return None
        return fallback_cfg
    chosen = _pick_by_seat_number(allocations)
    return AgentConfig(
        harness=chosen.harness or default_harness,
        model=chosen.model,
        effort=chosen.effort,
        max_subagents=chosen.max_subagents,
        auto_compact_tokens=saved_team.effective_auto_compact_tokens,
        specialty=chosen.specialty,
        skills=chosen.skills,
        knowledge=chosen.knowledge,
    )


async def resolve_workflow_quota_exhaustion(
    workflow: BaseWorkflow,
    agent: BaseAgent | None,
    error: AgentQuotaExhaustedError,
    *,
    required_roles: Sequence[type[BaseAgent]],
    required_family: str | None = None,
    sync_target_scheduler: AgentScheduler | None = None,
    on_pause: Callable[[], None] | None = None,
    before_replace: Callable[[], Awaitable[None] | None] | None = None,
) -> bool:
    """Single-owner quota-exhaustion decision: switch/replace onto healthy quota (`True`) or pause (`False`).

    Resolution flow:
        report_quota_exhausted(agent) (+ optional parent scheduler sync)
            +-- same `(harness, model)` still healthy in place (account failover succeeded)
            |     --> reload runtime credentials in place, keep original `agent_name`, return `True`
            +-- has_healthy_quota(required_roles, required_family=required_family)?
                +-- False --> run `on_pause()`, keep `agent` & saved member name in place,
                |             save checkpoint, publish states, return `False`
                +-- True  --> run `before_replace()`, `discard_member(..., forget_saved_name=True)`,
                              save checkpoint, publish states, return `True`
    """
    reported_agent = error.agent or agent
    if reported_agent is not None and not error.quota_reported:
        await workflow.agent_scheduler.report_quota_exhausted(reported_agent, reason=str(error))
        error.quota_reported = True
    if sync_target_scheduler is not None:
        await sync_target_scheduler.sync_exhaustion_from(workflow.agent_scheduler)
    if reported_agent is not None:
        rep_harness = canonical_harness_name(reported_agent.agent_runtime.harness_name)
        rep_model = reported_agent.agent_runtime.agent_config.model
        same_model_healthy = not workflow.agent_scheduler.is_pair_exhausted(rep_harness, rep_model)
        live_member_reusable = agent is None or (
            not agent.agent_runtime.closed
            and not workflow.agent_scheduler.is_agent_over_quota(agent)
        )
        if same_model_healthy and live_member_reusable:
            if agent is not None:
                await rebind_member_credentials_in_place(
                    agent,
                    fail_fast=False,
                    ready_if_idle=False,
                    publish_states=False,
                )
                if agent.state == AgentState.QUOTA_EXHAUSTED:
                    await agent.set_state(agent.idle_state)
            workflow.save_checkpoint()
            workflow.publish_agent_states()
            return True
    if not workflow.agent_scheduler.has_healthy_quota(
        required_roles,
        required_family=required_family,
    ):
        if on_pause is not None:
            on_pause()
        workflow.save_checkpoint()
        workflow.publish_agent_states()
        return False
    target_member = agent or reported_agent
    had_substantive_work = (
        await asyncio.to_thread(target_member.has_substantive_work_history)
        if target_member is not None
        else True
    )
    if target_member is not None and not had_substantive_work:
        await target_member.discard_unsettled_conversation(rebind_entry_pane=False)
    if before_replace is not None:
        maybe_coro = before_replace()
        if inspect.isawaitable(maybe_coro):
            await maybe_coro
    if agent is not None:
        await agent.workgroup.discard_member(
            agent,
            forget_saved_name=had_substantive_work,
            record_retired=had_substantive_work,
        )
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    return True


async def reconcile_workflow_quota_recovery(workflow: BaseWorkflow) -> bool:
    """Restore recovered primary model quotas, reload switched entry credentials, and clear `QUOTA_EXHAUSTED` badges."""
    if workflow.standby or workflow.shutting_down:
        return False
    workgroups_snapshot = tuple(workflow.workgroups.values())
    live_agents = tuple(
        agent
        for group in workgroups_snapshot
        for agent in tuple(group.agents.values())
        if not agent.agent_runtime.closed
    )
    has_exhausted_member = any(agent.state == AgentState.QUOTA_EXHAUSTED for agent in live_agents)
    has_pending_cred_reload = any(
        agent.agent_runtime.has_pending_credential_reload() for agent in live_agents
    )
    has_subworkflow_work = any(
        not child.shutting_down
        and not child.storage_abandoned
        and (
            child.agent_scheduler.has_depleted_quota_shift
            or any(
                not a.agent_runtime.closed
                and (
                    a.state == AgentState.QUOTA_EXHAUSTED
                    or a.agent_runtime.has_pending_credential_reload()
                )
                for g in tuple(child.workgroups.values())
                for a in tuple(g.agents.values())
            )
        )
        for child in tuple(workflow.active_subworkflows.values())
    )
    if (
        not workflow.agent_scheduler.has_depleted_quota_shift
        and not has_exhausted_member
        and not has_pending_cred_reload
        and not has_subworkflow_work
    ):
        return False

    scheduler_recovered = await workflow.agent_scheduler.reconcile_quota_recovery()
    badge_recovered = False
    reloaded_idle_pane = False
    for group in tuple(workflow.workgroups.values()):
        for agent in tuple(group.agents.values()):
            runtime = agent.agent_runtime
            if runtime.closed:
                continue
            cfg = runtime.agent_config
            pair_healthy = not workflow.agent_scheduler.is_pair_exhausted(
                canonical_harness_name(cfg.harness),
                cfg.model,
            )
            runtime.sync_profile_reload_if_needed()
            is_entry_or_coord = runtime.is_entry_pane or agent.role_name == "Coordinator"
            if agent.state == AgentState.QUOTA_EXHAUSTED and pair_healthy:
                await agent.set_state(AgentState.READY if is_entry_or_coord else agent.idle_state)
                badge_recovered = True
            if (
                pair_healthy
                and is_entry_or_coord
                and not runtime.dormant
                and not runtime.headless_active
            ):
                with suppress(OSError, RuntimeError, ValueError):
                    if await reconcile_idle_entry_or_coordinator_account(workflow, agent):
                        reloaded_idle_pane = True

    subworkflow_recovered = False
    for child in tuple(workflow.active_subworkflows.values()):
        if child.shutting_down or child.storage_abandoned:
            continue
        synced = await child.agent_scheduler.sync_exhaustion_from(workflow.agent_scheduler)
        child_rec = await child.reconcile_live_quota_recovery()
        if synced or child_rec:
            subworkflow_recovered = True

    if scheduler_recovered or badge_recovered or reloaded_idle_pane or subworkflow_recovered:
        workflow.publish_agent_states()
        await sync_workflow_sidebar_panes(workflow, include_live_panes=True)
        return True
    return False
