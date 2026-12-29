# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-family seat provisioning, over-quota retirement, quota failover, and resilient Checker turns.

Single owner of team-role diversification (enforcing cross-family blind `Checker` pairing and RSI
Opus avoidance), over-quota seat retirement and unspawned trimming, quota-exhaustion failover with
4D Turn-1 heritage handoffs, boundary/relay lead rotation, and `run_resilient_checker_turn`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import (
    CHECKPOINT_FILENAME,
    configured_role_quota_cap,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    Turn1Briefing,
    VerifiedFact,
    active_role_harnesses,
    archive_unspawned_member_retirement_async,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    retire_agent_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    AgentTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    is_wall_clock_turn_timeout,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import (
    AgentAllocation,
    AllocationProfileTuple,
    ModelSettings,
    infer_model_family,
)
from forersi.workflow_runtimes.runtime.quota_lifecycle import resolve_workflow_quota_exhaustion
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
        LeadCheckerPoolWorkflow,
    )

__all__ = [
    "build_quota_failover_briefing",
    "ensure_role_member",
    "failover_exhausted_agent",
    "infer_preferred_peer_family",
    "normalize_lead_checker_team_roles",
    "retire_member_if_over_quota",
    "retire_over_quota_workgroup_seats",
    "rotate_lead_if_needed",
    "run_resilient_checker_turn",
]


# ------------------------------------------------------------------
# Cross-family role normalization and seat provisioning
# ------------------------------------------------------------------


def normalize_lead_checker_team_roles(
    workflow: LeadCheckerPoolWorkflow[Any],
    roles: Mapping[str, list[AgentAllocation]],
) -> dict[str, list[AgentAllocation]]:
    """Normalize allocations so both `lead_role_cls` and `checker_role_cls` hold active quota.

    Called by `LeadCheckerPoolWorkflow.effective_team_roles`. Prefers cross-vendor family pairing
    between `Lead` and `Checker`, enforces RSI seat boundaries by excluding Opus donors on RSI
    workflows when other donors exist, and appends zero-quota standby entries for backup failover.
    """
    lead_role = workflow.lead_role_cls.role_name
    checker_role = workflow.checker_role_cls.role_name
    coordinator_role = workflow.coordinator_role_cls.role_name
    normalized = {
        name: list(allocations)
        for name, allocations in roles.items()
        if name != coordinator_role
        and (name in workflow.agent_roles or name in workflow.companion_role_names)
    }
    lead_allocations = [
        allocation for allocation in normalized.get(lead_role, ()) if allocation.quota != 0
    ]
    checker_allocations = [
        allocation for allocation in normalized.get(checker_role, ()) if allocation.quota != 0
    ]
    default_harness = canonical_harness_name(workflow.default_agent_config.harness)

    def alloc_family(alloc: AgentAllocation) -> str:
        return infer_model_family(
            canonical_harness_name(alloc.harness) if alloc.harness is not None else default_harness,
            alloc.model,
        )

    active_donors = [
        alloc for allocs in normalized.values() for alloc in allocs if alloc.quota != 0
    ]
    avoid_opus = "rsi" in (workflow.workflow_name or "").lower()
    eligible_donors = [
        a for a in active_donors if not (avoid_opus and "opus" in (a.model or "").lower())
    ] or active_donors
    if not checker_allocations and lead_allocations:
        lead_fam = alloc_family(lead_allocations[0])
        chosen = next(
            (a for a in eligible_donors if alloc_family(a) != lead_fam),
            lead_allocations[0],
        )
        normalized[checker_role] = [
            chosen.model_copy(update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()})
        ]
    elif (
        checker_role != lead_role
        and checker_allocations
        and lead_allocations
        and len({alloc_family(a) for a in lead_allocations}) == 1
        and {alloc_family(a) for a in checker_allocations} <= {alloc_family(lead_allocations[0])}
    ):
        lead_fam = alloc_family(lead_allocations[0])
        cross_donor = next(
            (a for a in eligible_donors if alloc_family(a) != lead_fam),
            None,
        )
        if cross_donor is not None:
            preserved_quota = (
                "unlimited"
                if any(a.quota == "unlimited" for a in checker_allocations)
                else max(1, sum(int(a.quota) for a in checker_allocations))
            )
            normalized[checker_role] = [
                cross_donor.model_copy(
                    update={
                        "quota": preserved_quota,
                        "specialty": "",
                        "skills": (),
                        "knowledge": (),
                    }
                ),
                *[a.model_copy(update={"quota": 0}) for a in checker_allocations],
            ]
    elif not lead_allocations and checker_allocations:
        checker_fam = alloc_family(checker_allocations[0])
        chosen = next(
            (a for a in eligible_donors if alloc_family(a) != checker_fam),
            checker_allocations[0],
        )
        normalized[lead_role] = [
            chosen.model_copy(update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()})
        ]
    elif not lead_allocations and not checker_allocations:
        donor = eligible_donors[0] if eligible_donors else None
        if donor is not None:
            fallback = donor.model_copy(
                update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
            )
            cross_donor = next(
                (a for a in eligible_donors if alloc_family(a) != alloc_family(fallback)),
                fallback,
            )
            checker_fb = cross_donor.model_copy(
                update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
            )
        else:
            fallback_model = workflow.config.entry_model or default_harness_allocation_model(
                workflow.config.harness_or_default,
                session_directory=workflow.session_directory,
            )
            allocation_kwargs: dict[str, object] = {
                "model": fallback_model,
                "effort": (
                    workflow.config.entry_effort
                    or default_effort_for_harness_model(
                        workflow.config.harness_or_default,
                        fallback_model,
                        session_directory=workflow.session_directory,
                    )
                ),
                "quota": 1,
            }
            if workflow.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
                allocation_kwargs["harness"] = workflow.config.harness
            fallback = AgentAllocation.model_validate(allocation_kwargs)
            checker_fb = fallback
        normalized[lead_role] = [fallback]
        normalized[checker_role] = [checker_fb]

    if checker_role != lead_role and checker_role in normalized:
        checker_list = list(normalized[checker_role])
        seen_checker_keys = {
            (
                canonical_harness_name(a.harness) if a.harness is not None else default_harness,
                a.model,
                a.effort,
            )
            for a in checker_list
        }
        for donor_role, donor_allocs in normalized.items():
            if donor_role == checker_role:
                continue
            for donor in donor_allocs:
                if donor.quota == 0:
                    continue
                if avoid_opus and "opus" in (donor.model or "").lower():
                    continue
                donor_key = (
                    canonical_harness_name(donor.harness)
                    if donor.harness is not None
                    else default_harness,
                    donor.model,
                    donor.effort,
                )
                if donor_key in seen_checker_keys:
                    continue
                seen_checker_keys.add(donor_key)
                checker_list.append(
                    donor.model_copy(
                        update={
                            "quota": 0,
                            "specialty": "",
                            "skills": (),
                            "knowledge": (),
                        }
                    )
                )
        normalized[checker_role] = checker_list
    return normalized


def infer_preferred_peer_family(
    workflow: LeadCheckerPoolWorkflow[Any],
    peer_group_name: str,
    peer_cls: type[BaseAgent],
) -> str | None:
    """Return the model family of `peer_cls` so `Lead` and `Checker` diversify across vendors."""
    if (
        peer_cls is workflow.lead_role_cls
        and peer_cls is workflow.checker_role_cls
        and peer_group_name == workflow.lead_workgroup_name == workflow.checker_workgroup_name
    ):
        return None
    peer_group = workflow.workgroups.workgroups_by_name.get(peer_group_name)
    if peer_group is not None:
        members = peer_group.members_of_role(peer_cls)
        if members:
            runtime_config = members[0].agent_runtime.agent_config
            return infer_model_family(
                canonical_harness_name(runtime_config.harness),
                runtime_config.model,
            )
    revision = workflow.task.current_task
    if revision is not None:
        effective = workflow.effective_team_roles(revision.task_submission.agent_team.roles)
        active_allocations = [
            allocation
            for allocation in effective.get(peer_cls.role_name, ())
            if allocation.quota != 0
        ]
        if active_allocations:
            peer_harness = active_allocations[0].harness or workflow.config.harness_or_default
            return infer_model_family(
                canonical_harness_name(peer_harness),
                active_allocations[0].model,
            )
    return None


async def ensure_role_member[RoleMemberT: BaseAgent](
    workflow: LeadCheckerPoolWorkflow[Any],
    workspace_id: str,
    *,
    workgroup_name: str,
    role_cls: type[RoleMemberT],
    peer_workgroup_name: str,
    peer_cls: type[BaseAgent],
    saved_name: str | None,
) -> RoleMemberT:
    """Ensure one live quota-eligible `role_cls` member in `workgroup_name` (preferring cross-family).

    Called by `LeadCheckerPoolWorkflow.ensure_lead_member` and `ensure_checker_member`. Reactivates
    dormant members, retires over-quota or same-family idle `Checker` seats when a cross-family
    slot is healthy, preserves assigned `(harness, model, effort)` tiers across rotations, and
    retries after quota failover.
    """
    group = workflow.workgroups.ensure(workgroup_name)
    prior_names = [m.agent_name for m in group.members_of_role(role_cls)]
    await group.reactivate_members(workflow)
    for existing_member in sorted(
        list(group.members_of_role(role_cls)),
        key=lambda m: _over_quota_retirement_order(workflow, m),
    ):
        if existing_member.agent_runtime.closed or existing_member.state.is_terminal:
            await group.discard_member(existing_member)
            continue
        await retire_member_if_over_quota(workflow, existing_member)
    if (
        group.agents
        and not workflow.agent_scheduler.can_reuse_workgroup(group)
        and workflow.agent_scheduler.has_healthy_role_quota(role_cls)
    ):
        await group.close_members()
    peer_family = workflow.preferred_peer_family(peer_workgroup_name, peer_cls)
    existing = [
        m
        for m in group.members_of_role(role_cls)
        if not m.agent_runtime.closed and not m.state.is_terminal
    ]
    if (
        existing
        and role_cls.role_name == "Checker"
        and peer_family is not None
        and existing[0].state != AgentState.RUNNING
        and infer_model_family(
            canonical_harness_name(existing[0].agent_runtime.agent_config.harness),
            existing[0].agent_runtime.agent_config.model,
        )
        == peer_family
        and workflow.agent_scheduler.has_healthy_cross_family_slot(role_cls, peer_family)
    ):
        await group.close_members()
        existing = []
    if existing:
        return existing[0]
    retired_short = {full_key.partition("/")[2] or full_key for full_key in group.retired_records}
    group_saved = group.saved_agent_names.get(role_cls.role_name)
    effective_saved_name = saved_name
    if (
        group_saved
        and group_saved not in group.agents
        and group_saved not in retired_short
        and (
            effective_saved_name is None
            or effective_saved_name in prior_names
            or effective_saved_name in retired_short
        )
    ):
        effective_saved_name = group_saved
    elif (prior_names or (effective_saved_name and effective_saved_name in retired_short)) and (
        effective_saved_name is None
        or effective_saved_name in prior_names
        or effective_saved_name in retired_short
    ):
        seed_name = effective_saved_name or prior_names[-1]
        effective_saved_name = group.allocate_successor_member_name(seed_name)
        group.saved_agent_names[role_cls.role_name] = effective_saved_name
    pref_entry = workflow.preferred_role_settings.get(role_cls.role_name)
    pref_settings: ModelSettings | None = pref_entry[0] if pref_entry is not None else None
    pref_profile: AllocationProfileTuple | None = pref_entry[1] if pref_entry is not None else None
    if (pref_settings is None or pref_profile is None) and effective_saved_name:
        saved_cfg = workflow.resolve_saved_member_agent_config(
            role_cls.role_name,
            effective_saved_name,
        )
        if saved_cfg is not None:
            if pref_settings is None:
                pref_settings = (
                    canonical_harness_name(saved_cfg.harness),
                    saved_cfg.model,
                    saved_cfg.effort,
                )
            if pref_profile is None and (
                saved_cfg.specialty or saved_cfg.skills or saved_cfg.knowledge
            ):
                pref_profile = (
                    saved_cfg.specialty,
                    saved_cfg.skills,
                    saved_cfg.knowledge,
                )
    while True:
        try:
            return await workflow.agent_scheduler.create_agent(
                agent_class=role_cls,
                workgroup=group,
                workflow=workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                saved_agent_name=effective_saved_name,
                preferred_settings=pref_settings,
                preferred_profile=pref_profile,
                preferred_exclude_family=peer_family,
            )
        except AgentQuotaExhaustedError as quota_error:
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(role_cls,),
            ):
                effective_saved_name = group.saved_agent_names.get(
                    role_cls.role_name,
                    effective_saved_name,
                )
                continue
            raise


# ------------------------------------------------------------------
# Over-quota retirement, quota failover, and boundary lead rotation
# ------------------------------------------------------------------


def build_quota_failover_briefing(
    workflow: LeadCheckerPoolWorkflow[Any],
    exhausted_agent: BaseAgent,
    *,
    reason: str,
) -> Turn1Briefing:
    """Build a 4D `kind='boundary'` Turn-1 handoff briefing before quota failover onto `-2/-3`."""
    base = build_default_boundary_briefing(exhausted_agent, kind="boundary")
    prior_full = exhausted_agent.get_full_name()
    ckpt_path = str((workflow.workflow_runtime_directory / CHECKPOINT_FILENAME).resolve())
    verified_facts: list[VerifiedFact] = [
        VerifiedFact(
            source=ckpt_path,
            fact=(
                f"`{prior_full}` hit model quota ({reason}); durable checkpoint, working "
                "register, and on-disk workspace state remain authoritative."
            ),
        ),
        *(
            VerifiedFact(source=ckpt_path, fact=line)
            for line in exhausted_agent.handoff_state_lines()[:6]
            if line.strip()
        ),
        *base.verified_code_and_env_facts,
    ]
    return base.model_copy(
        update={
            "verified_code_and_env_facts": tuple(verified_facts[:16]),
        }
    )


async def retire_member_if_over_quota(
    workflow: LeadCheckerPoolWorkflow[Any],
    member: BaseAgent,
    *,
    persist_checkpoint: bool = True,
) -> bool:
    """Retire an idle over-quota lead or checker member, preserving 4D handoff onto `-2/-3` when quota remains."""
    if not member.can_retire_if_over_quota():
        return False
    prior_name = member.agent_name
    prior_full = member.get_full_name()
    role_cls = type(member)
    workgroup = member.workgroup
    max_cap = workflow.agent_scheduler.max_concurrent_role(role_cls)
    live_count = sum(
        1
        for peer in workgroup.members_of_role(role_cls)
        if not peer.agent_runtime.closed and not peer.state.is_terminal
    )
    needs_replacement_seat = max_cap == "unlimited" or (
        int(max_cap) > 0 and (live_count - 1) < int(max_cap)
    )
    if (
        member.role_name != "Checker"
        and needs_replacement_seat
        and workflow.agent_scheduler.has_healthy_role_quota(role_cls)
    ):
        prior_harness = normalize_budget_harness_key(member.agent_runtime.harness_name)
        successor_name = await retire_agent_onto_successor_seat(
            member,
            reason=f"Live backend/model switch from {prior_full}",
            planned=False,
            release_oauth_lease=(prior_harness not in active_role_harnesses(workflow, role_cls)),
        )
        if workflow.saved_lead_agent_name == prior_name:
            workflow.set_saved_lead_agent_name(successor_name)
        workgroup.saved_agent_names[member.role_name] = successor_name
        if successor_name not in workgroup.saved_member_names:
            workgroup.saved_member_names.append(successor_name)
        if persist_checkpoint:
            workflow.save_checkpoint()
        return True
    retired = await member.retire_if_over_quota()
    if retired:
        if workgroup.saved_agent_names.get(member.role_name) == prior_name:
            workgroup.saved_agent_names.pop(member.role_name, None)
        if (
            member.role_name == "Checker"
            and needs_replacement_seat
            and workflow.agent_scheduler.has_healthy_role_quota(role_cls)
        ):
            successor_name = workgroup.allocate_successor_member_name(prior_name)
            if successor_name not in workgroup.saved_member_names:
                workgroup.saved_member_names.append(successor_name)
            if workflow.checkpoint.checker_name == prior_name:
                workflow.checkpoint.checker_name = successor_name
        if persist_checkpoint:
            workflow.save_checkpoint()
    return retired


async def retire_over_quota_workgroup_seats(
    workflow: LeadCheckerPoolWorkflow[Any],
    workgroup_name: str,
    role_cls: type[BaseAgent],
    *,
    exclude_members: Collection[BaseAgent] = (),
    sync_extra_tools: bool = False,
    persist_checkpoint: bool = True,
) -> bool:
    """Retire idle over-quota `role_cls` members and trim/archive excess unspawned `saved_member_names`."""
    group = workflow.workgroups.workgroups_by_name.get(workgroup_name)
    if group is None:
        return False
    excluded = set(exclude_members)
    idle_members = [
        member
        for member in list(group.members_of_role(role_cls))
        if member not in excluded
        and not member.is_starting
        and not member.agent_runtime.closed
        and not member.state.is_terminal
        and member.state != AgentState.RUNNING
    ]
    mutated = False
    for member in sorted(idle_members, key=lambda m: _over_quota_retirement_order(workflow, m)):
        if sync_extra_tools:
            member.sync_extra_role_tools(workflow.extra_role_tools(member))
        if await retire_member_if_over_quota(workflow, member, persist_checkpoint=False):
            mutated = True

    role_prefix = role_cls.role_name.lower()
    cap = configured_role_quota_cap(workflow, role_cls)
    if cap is not None:
        cap_int = max(0, int(cap))
        live_names = {
            member.agent_name
            for member in group.members_of_role(role_cls)
            if not member.agent_runtime.closed and not member.state.is_terminal
        }
        unspawned_candidates: list[str] = [
            name
            for name in list(group.saved_member_names)
            if name not in live_names
            and not group.is_member_retired(name)
            and parse_member_seat_and_generation(name)[0] == role_prefix
        ]
        role_saved = group.saved_agent_names.get(role_cls.role_name)
        if (
            role_saved
            and role_saved not in live_names
            and role_saved not in unspawned_candidates
            and not group.is_member_retired(role_saved)
            and parse_member_seat_and_generation(role_saved)[0] == role_prefix
        ):
            unspawned_candidates.append(role_saved)
        unspawned = sorted(
            unspawned_candidates,
            key=lambda name: parse_member_seat_and_generation(name)[1],
            reverse=True,
        )
        excess = max(0, len(live_names) + len(unspawned) - cap_int)
        for trimmed_name in unspawned[:excess]:
            if group.saved_agent_names.get(role_cls.role_name) == trimmed_name:
                group.saved_agent_names.pop(role_cls.role_name, None)
            await archive_unspawned_member_retirement_async(
                workflow,
                group,
                trimmed_name,
            )
            if (
                workflow.checkpoint.workgroup_members
                and group.workgroup_name in workflow.checkpoint.workgroup_members
            ):
                workflow.checkpoint.workgroup_members[group.workgroup_name] = [
                    m
                    for m in workflow.checkpoint.workgroup_members[group.workgroup_name]
                    if m != trimmed_name
                ]
            mutated = True

    if mutated:
        remaining = [
            name
            for name in group.active_member_names()
            if parse_member_seat_and_generation(name)[0] == role_prefix
        ]
        next_primary = remaining[0] if remaining else None
        if next_primary is not None:
            group.saved_agent_names[role_cls.role_name] = next_primary
        else:
            group.saved_agent_names.pop(role_cls.role_name, None)
        if workgroup_name == workflow.lead_workgroup_name and role_cls is workflow.lead_role_cls:
            setattr(workflow.checkpoint, workflow.lead_checkpoint_field, next_primary)
        if (
            workgroup_name == workflow.checker_workgroup_name
            and role_cls is workflow.checker_role_cls
        ):
            workflow.checkpoint.checker_name = next_primary
        if persist_checkpoint:
            workflow.save_checkpoint()
        else:
            workflow.snapshot_checkpoint_for_save()
    return mutated


async def failover_exhausted_agent(
    workflow: LeadCheckerPoolWorkflow[Any],
    error: AgentQuotaExhaustedError,
    *,
    required_roles: tuple[type[BaseAgent], ...],
    fallback_agent: BaseAgent | None = None,
    sync_target_scheduler: Any | None = None,
) -> bool:
    """Mark the exhausted agent's model depleted and rotate onto `-2/-3` with 4D heritage when backup quota exists.

    Failover flow:
        `prepare_quota_failover_successor`
          +-- unsettled Turn-1 (`not had_saved_history`) --> retain `prior_name` in `saved_member_names`
          +-- settled history --> build 4D briefing (for non-Checker) & advance checkpoint pointers
        --> `resolve_workflow_quota_exhaustion(workflow, ..., before_replace=...)`
          +-- [replaced & non-Checker & settled] --> `finalize_quota_failover_handoff`
    """
    exhausted_agent = error.agent or fallback_agent
    prior_name = exhausted_agent.agent_name if exhausted_agent is not None else ""
    prior_full = exhausted_agent.get_full_name() if exhausted_agent is not None else ""
    successor_name = ""
    failover_briefing: Turn1Briefing | None = None
    had_saved_history = False

    async def assign_successor_before_replace() -> None:
        nonlocal successor_name, failover_briefing, had_saved_history
        if exhausted_agent is None:
            return
        workgroup = exhausted_agent.workgroup
        had_saved_history, successor_name = await prepare_quota_failover_successor(
            workflow,
            exhausted_agent,
        )
        if not had_saved_history:
            if (
                prior_name
                and prior_name not in workgroup.saved_member_names
                and workflow.saved_lead_agent_name != prior_name
                and workflow.checkpoint.checker_name != prior_name
            ):
                workgroup.saved_member_names.append(prior_name)
            return
        if exhausted_agent.role_name != "Checker":
            failover_briefing = await asyncio.to_thread(
                workflow.build_quota_failover_briefing,
                exhausted_agent,
                reason=str(error),
            )
        if workflow.saved_lead_agent_name == prior_name:
            setattr(workflow.checkpoint, workflow.lead_checkpoint_field, successor_name)
            workgroup.saved_agent_names[exhausted_agent.role_name] = successor_name
        if workflow.checkpoint.checker_name in (None, prior_name) and (
            exhausted_agent.role_name == workflow.checker_role_cls.role_name
        ):
            workflow.checkpoint.checker_name = successor_name
            workgroup.saved_agent_names[exhausted_agent.role_name] = successor_name
        if successor_name not in workgroup.saved_member_names:
            workgroup.saved_member_names.append(successor_name)

    live_to_discard = (
        exhausted_agent
        if (
            exhausted_agent is not None
            and exhausted_agent.agent_name in exhausted_agent.workgroup.agents
        )
        else None
    )
    replaced = await resolve_workflow_quota_exhaustion(
        workflow,
        live_to_discard,
        error,
        required_roles=required_roles,
        sync_target_scheduler=sync_target_scheduler,
        before_replace=assign_successor_before_replace,
    )
    if replaced:
        if (
            exhausted_agent is not None
            and exhausted_agent.role_name != "Checker"
            and had_saved_history
        ):
            await finalize_quota_failover_handoff(
                workflow,
                exhausted_agent,
                prior_short=prior_name,
                prior_full=prior_full,
                successor_short=successor_name,
                error=error,
                briefing=failover_briefing,
            )
        logger.warning("Failing over after model quota exhaustion: {}", error)
    return replaced


async def rotate_lead_if_needed(
    workflow: LeadCheckerPoolWorkflow[Any],
    agent: BaseAgent | None,
    *,
    next_reasons: Sequence[str] = (),
    allow_active_worktree_relay: bool = False,
    force_relay: bool = False,
    relay_reason: str = "",
    relay_briefing: Turn1Briefing | None = None,
) -> bool:
    """Rotate `agent` at a settled cycle boundary or active-worktree slice relay.

    Locks the prior `(harness, model, effort)` tier and `(specialty, skills, knowledge)` profile in
    `workflow.preferred_role_settings`, retires onto the `-2/-3` successor seat, binds any pending
    account switch lease, and persists the updated checkpoint.
    """
    if (
        agent is None
        or workflow.shutting_down
        or bool(workflow.checkpoint.pending_feedback)
        or any(reason.startswith("checker_") for reason in next_reasons)
    ):
        return False
    if not allow_active_worktree_relay:
        if (
            workflow.checkpoint.pending_cycle_state
            or any(reason.startswith("continue_") for reason in next_reasons)
            or any(nid != BASELINE_ID for nid in agent.active_usage_node_ids() if nid)
        ):
            return False
        if workflow.has_owned_exploration_pool():
            with suppress(OSError, ValueError):
                if any(
                    item.exploration_id
                    and item.exploration_id != BASELINE_ID
                    and item.status in ACTIVE_EXPLORATION_STATUSES
                    for item in workflow.exploration_pool.list()
                ):
                    return False
    effective_reason = relay_reason
    if not force_relay:
        if not agent.agent_runtime.has_saved_conversation():
            await agent.apply_pending_seat_account_switch()
        detected_reason = check_boundary_rotation_due(agent)
        if detected_reason is None:
            return False
        effective_reason = effective_reason or detected_reason
    pending_acct_switch = agent.needs_boundary_seat_account_switch()

    prior_name = agent.agent_name
    role_name = agent.role_name
    cfg = agent.agent_runtime.agent_config
    prior_slot = workflow.agent_scheduler.active_agents.get(agent)
    prior_settings: ModelSettings = (
        prior_slot[1]
        if prior_slot is not None
        else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
    )
    workflow.preferred_role_settings[role_name] = (
        prior_settings,
        (agent.specialty, cfg.skills, cfg.knowledge),
    )
    workgroup = agent.workgroup
    successor_name = await retire_agent_onto_successor_seat(
        agent,
        reason=effective_reason or f"compactions={agent.observed_compaction_events}",
        briefing=relay_briefing,
    )
    if successor_name not in workgroup.saved_member_names:
        workgroup.saved_member_names.append(successor_name)
    if role_name == workflow.lead_role_cls.role_name and workflow.saved_lead_agent_name in (
        None,
        prior_name,
    ):
        workflow.set_saved_lead_agent_name(successor_name)
    if workgroup.saved_agent_names.get(role_name) in (None, prior_name):
        workgroup.saved_agent_names[role_name] = successor_name
    if pending_acct_switch:
        from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

        await asyncio.to_thread(
            bind_member_session_oauth_lease,
            cfg.harness,
            workflow.session_directory,
            workgroup.workgroup_name,
            successor_name,
            default_model=cfg.model,
            allow_idle_ignition=True,
        )
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    return True


# ------------------------------------------------------------------
# Resilient blind Checker turn loop and faulted-seat archival
# ------------------------------------------------------------------


async def run_resilient_checker_turn[CheckerT: BaseAgent, VerdictT](
    workflow: LeadCheckerPoolWorkflow[Any, Any, CheckerT],
    workspace_id: str,
    invoke: Callable[[CheckerT], Awaitable[VerdictT]],
    *,
    explicit_checker: CheckerT | None = None,
    acquire_checker: Callable[[], Awaitable[CheckerT]] | None = None,
    release_checker: Callable[[CheckerT], Awaitable[object]] | None = None,
    retire_faulted_checker: Callable[[CheckerT, str], Awaitable[None]] | None = None,
    on_acquired: Callable[[CheckerT], None] | None = None,
    on_attempt_end: Callable[[], None] | None = None,
    after_quota_failover: Callable[[], Awaitable[None]] | None = None,
    sync_target_scheduler: Any | None = None,
    is_stopping: Callable[[], bool] | None = None,
    retry_delay_seconds: float = 30.0,
) -> tuple[CheckerT, VerdictT]:
    """Execute `invoke(checker)` with bounded wall-clock/local respawns and quota failover.

    Retry & recovery invariants:
        acquire checker --> `invoke(checker)` --> return `(checker, verdict)`
          +-- [wall-clock timeout]       --> retire & archive -> at most 1 clean blank-slate respawn (never * max_attempts)
          +-- [transient error]          --> backoff up to `max_attempts`; if exhausted & local fault -> at most 1 respawn
          +-- [quota exhausted]          --> `failover_exhausted_agent` + `after_quota_failover` -> retry
          +-- [conversation-local fault] --> archive transcript/usage & retire -> at most 2 clean blank-slate respawns
        [finally] --> `on_attempt_end()` + `release_checker(active_checker)` when leased
    """
    transient_failures = 0
    local_respawns = 0
    timeout_respawns = 0
    lead_label = workflow.lead_role_cls.role_name

    def _workflow_stopping() -> bool:
        return (
            bool(is_stopping and is_stopping())
            or workflow.shutting_down
            or workflow.stop_requested.is_set()
            or workflow.task.should_stop
            or workflow.is_operator_host_stopping()
        )

    async def _retire_checker(target: CheckerT, reason: str) -> None:
        if retire_faulted_checker is not None:
            await retire_faulted_checker(target, reason)
        else:
            await _retire_faulted_checker_member(workflow, target, reason=reason)

    while True:
        active_checker: CheckerT | None = None
        try:
            active_checker = (
                explicit_checker
                if explicit_checker is not None
                else (
                    await acquire_checker()
                    if acquire_checker is not None
                    else await workflow.ensure_checker_member(workspace_id)
                )
            )
            if on_acquired is not None:
                on_acquired(active_checker)
            verdict = await invoke(active_checker)
            return active_checker, verdict
        except AgentTransientTurnError as transient_error:
            if (is_stopping is not None and is_stopping()) or workflow.is_operator_host_stopping():
                raise asyncio.CancelledError(
                    "Checker turn interrupted because session is stopping."
                ) from None
            is_timeout = is_wall_clock_turn_timeout(transient_error)
            workflow.save_checkpoint()
            if is_timeout:
                # A wall-clock turn timeout already consumed a full Checker window; never
                # multiply by `max_attempts` in place—respawn at most one clean window.
                if explicit_checker is None and active_checker is not None:
                    await _retire_checker(
                        active_checker,
                        f"Checker wall-clock turn timeout on {active_checker.get_full_name()}: {transient_error}",
                    )
                if explicit_checker is None and timeout_respawns < 1 and not _workflow_stopping():
                    timeout_respawns += 1
                    logger.warning(
                        "Checker turn hit wall-clock timeout ({}); retrying once (1/1) in a fresh blank-slate Checker window.",
                        transient_error,
                    )
                    continue
                raise
            transient_failures += 1
            if (
                explicit_checker is None
                and active_checker is not None
                and (active_checker.agent_runtime.closed or active_checker.state.is_terminal)
            ):
                await _retire_checker(
                    active_checker,
                    f"Closed/terminal Checker runtime on {active_checker.get_full_name()}: {transient_error}",
                )
            if transient_failures >= workflow.config.max_attempts:
                verified = (
                    active_checker.ensure_model_verified_from_history()
                    if active_checker is not None
                    else True
                )
                if (
                    explicit_checker is None
                    and local_respawns < 1
                    and not _workflow_stopping()
                    and is_conversation_local_turn_fault(
                        transient_error,
                        model_verified=verified,
                        include_exhausted_transient=True,
                    )
                ):
                    local_respawns += 1
                    transient_failures = 0
                    if active_checker is not None:
                        await _retire_checker(
                            active_checker,
                            f"Transient fault exhausted on {active_checker.get_full_name()}: {transient_error}",
                        )
                    continue
                raise
            logger.warning(
                "Checker audit interrupted by transient error (recovery {}/{}); retrying in {:.0f}s without rerunning {}: {}",
                transient_failures,
                workflow.config.max_attempts,
                retry_delay_seconds,
                lead_label,
                transient_error,
            )
            await asyncio.sleep(retry_delay_seconds)
        except AgentQuotaExhaustedError as quota_error:
            if explicit_checker is not None or not await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(workflow.checker_role_cls,),
                fallback_agent=active_checker,
                sync_target_scheduler=sync_target_scheduler,
            ):
                raise
            if after_quota_failover is not None:
                await after_quota_failover()
        except (AgentTurnError, RuntimeError) as turn_error:
            if isinstance(turn_error, RuntimeError) and (
                (is_stopping is not None and is_stopping()) or workflow.is_operator_host_stopping()
            ):
                raise asyncio.CancelledError(
                    "Checker turn interrupted because session is stopping."
                ) from None
            stopping = _workflow_stopping()
            if (
                isinstance(turn_error, RuntimeError)
                and explicit_checker is None
                and is_closed_runtime_turn_race(
                    turn_error, active_checker, workflow_stopping=stopping
                )
            ):
                if (
                    active_checker is not None
                    and active_checker.agent_name in active_checker.workgroup.agents
                ):
                    await active_checker.workgroup.discard_member(active_checker)
                continue
            verified = (
                active_checker.ensure_model_verified_from_history()
                if active_checker is not None
                else True
            )
            if (
                explicit_checker is None
                and not stopping
                and is_conversation_local_turn_fault(turn_error, model_verified=verified)
            ):
                if active_checker is not None:
                    await _retire_checker(
                        active_checker,
                        f"Conversation-local Checker fault: {turn_error}",
                    )
                if local_respawns < 2:
                    local_respawns += 1
                    logger.warning(
                        "Checker {} hit conversation-local turn fault ({}); archived usage and retrying ({}/2) in a fresh blank-slate Checker session.",
                        active_checker.get_full_name()
                        if active_checker is not None
                        else "sidecar-checker",
                        turn_error,
                        local_respawns,
                    )
                    continue
            raise
        finally:
            if on_attempt_end is not None:
                on_attempt_end()
            if (
                explicit_checker is None
                and release_checker is not None
                and active_checker is not None
            ):
                await release_checker(active_checker)


# ------------------------------------------------------------------
# Private seat ordering and faulted-checker archival helpers
# ------------------------------------------------------------------


def _over_quota_retirement_order(
    workflow: LeadCheckerPoolWorkflow[Any],
    member: BaseAgent,
) -> tuple[int, int]:
    """Sort zero-limit/depleted slots first and highest logical seat numbers first."""
    slot = workflow.agent_scheduler.active_agents.get(member)
    zero_or_exhausted = 0
    if slot is not None:
        role_cls, settings = slot
        limit = workflow.agent_scheduler.quotas.get(role_cls, {}).get(settings, 0)
        if limit == 0 or workflow.agent_scheduler.is_pair_exhausted(settings[0], settings[1]):
            zero_or_exhausted = -1
    _, seat_num, _ = parse_member_seat_and_generation(member.agent_name)
    return (zero_or_exhausted, -seat_num)


async def _retire_faulted_checker_member(
    workflow: LeadCheckerPoolWorkflow[Any],
    checker: BaseAgent,
    *,
    reason: str,
) -> None:
    """Archive `checker` transcript and token spend onto `retired_records` and advance `checker_name`."""
    prior_name = checker.agent_name
    workgroup = checker.workgroup
    if prior_name in workgroup.agents and not checker.state.is_terminal:
        successor_name = await retire_agent_onto_successor_seat(
            checker,
            reason=reason,
            planned=False,
        )
    else:
        if prior_name in workgroup.agents:
            workgroup.consume_saved_member_name(prior_name)
            await workgroup.discard_member(
                checker,
                forget_saved_name=True,
                release_oauth_lease=False,
            )
        else:
            await archive_unspawned_member_retirement_async(
                workflow,
                workgroup,
                prior_name,
                explicit_files=checker.agent_runtime.conversation_files() or None,
                release_oauth_lease=False,
            )
        discovered = await asyncio.to_thread(discover_saved_members, workflow.session_directory)
        historical_wg_names = tuple(
            ag_name for wg_name, ag_name in discovered if wg_name == workgroup.workgroup_name
        )
        successor_name = workgroup.allocate_successor_member_name(
            prior_name,
            historical_names=historical_wg_names,
        )
    if successor_name not in workgroup.saved_member_names:
        workgroup.saved_member_names.append(successor_name)
    if workflow.checkpoint.checker_name in (None, prior_name):
        workflow.checkpoint.checker_name = successor_name
    if workgroup.saved_agent_names.get(workflow.checker_role_cls.role_name) in (None, prior_name):
        workgroup.saved_agent_names[workflow.checker_role_cls.role_name] = successor_name
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    await sync_workflow_sidebar_panes(workflow)
