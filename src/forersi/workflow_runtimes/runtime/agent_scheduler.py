# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Async role-slot admission, seat naming, startup recovery, and live quota failover scheduler.

Owns the live scheduling state machine (`scheduler_condition`, `waiting_requests`, `active_agents`,
`_starting_agents`, `agent_name_counters`, and `quota_changed`) while delegating boundary
allocation parsing, immutable `QuotaPlan` projection, `ExhaustionLedger` tracking, and notice
formatting to sibling module `scheduler_quotas.py`.

Slot and lock lifecycle:
    create_agent() --> [off-loop] discover saved seat harness affinity
                   --> [Stage 1: under scheduler_condition]
                       wait for eligible (role, (harness, model, effort)) slot
                       --> allocate seat name --> construct agent --> register active_agents
                       +-- [callback/publish error] --> roll back registration atomically
                   --> [Stage 2: outside lock, holding slot]
                       agent_runtime.start(...)
                       +-- [quota 429]  --> bounded in-place account failover + backoff retry
                       +-- [transient]  --> bounded exponential retry
                       +-- [fail/cancel]--> stash inbox, mark FAILED/QUOTA_EXHAUSTED,
                                            cancellation-safe release(agent)
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import Counter, deque
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    clear_profile_quota_exhaustion,
    extract_quota_reset_timestamp,
    failover_member_oauth_profile,
    harness_model_matches_quota_key,
    has_healthy_session_oauth_profile,
    is_profile_model_exhausted,
    list_session_enabled_profiles,
    needs_post_ignition_quota_refresh,
    profile_exhausted_models,
    reconcile_seat_oauth_lease_after_turn,
    record_profile_quota_exhausted,
    resolve_effective_harness_model,
    resolve_quota_exhaustion_key,
)
from forersi.agent_runtimes.quota_monitor import (
    needs_active_quota_refresh,
    query_depleted_profile_reset_at,
    schedule_session_pool_quota_probe,
)
from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import AgentConfig, CanonicalHarness
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import enqueue_coordinator_event
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    AgentTurnError,
    classify_turn_error,
)
from forersi.workflow_runtimes.runtime.scheduler_quotas import (
    AgentAllocation,
    AllocationProfileTuple,
    ExhaustionLedger,
    HarnessModelPair,
    ModelSettings,
    Quota,
    QuotaPlan,
    Slot,
    SlotSpec,
    add_quota,
    build_quota_notices_snapshot,
    compile_quota_plan,
    infer_model_family,
    project_effective_quota_plan,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "AgentAllocation",
    "AgentScheduler",
    "AllocationProfileTuple",
    "ModelSettings",
    "Quota",
    "Slot",
    "infer_model_family",
]

_MAX_STARTUP_CREDENTIAL_FAILOVERS = 8
_STARTUP_FAILOVER_BACKOFF_BASE_SECONDS = 1.0
_STARTUP_FAILOVER_BACKOFF_MAX_SECONDS = 15.0


@dataclass(eq=False)
class AgentCreationRequest:
    """Pending request to launch an agent of `role`, optionally pinned or affine to saved/predecessor seats."""

    role: type[BaseAgent]
    settings: ModelSettings | None
    preferred_settings: ModelSettings | None = None
    preferred_harnesses: tuple[CanonicalHarness, ...] = ()
    preferred_exclude_family: str | None = None
    required_family: str | None = None
    allow_over_quota: bool = False
    workgroup: Workgroup | None = None
    explicit_saved_name: str | None = None
    allow_role_saved_fallback: bool = True
    harnesses_by_saved_name: Mapping[str, tuple[CanonicalHarness, ...]] = field(
        default_factory=dict
    )


class AgentScheduler:
    """Admit agent startups against configured role, harness, model, and effort quotas.

    Workflows query `max_concurrent_workgroups` / `max_role_slots` to plan concurrency, update
    quotas atomically via `role_quota_update`, and launch agents through `create_agent`.

    Lock ordering invariant:
        `scheduler_condition` -> `member.subagent_condition` (strictly acyclic).
        Never holds two `AgentScheduler.scheduler_condition` locks simultaneously; cross-scheduler
        sync (`sync_exhaustion_from`) reads immutable snapshots before acquiring `self`'s lock.
    """

    def __init__(
        self,
        role_classes: Mapping[str, type[BaseAgent]] | None = None,
        *,
        default_harness: str = AgentConfig.harness,
        companion_role_names: Collection[str] = (),
        default_elastic_slots: bool = False,
        session_directory: Path | None = None,
    ) -> None:
        """Initialize each registered role with a default quota of 1 native-model slot."""
        self.session_directory: Path | None = session_directory
        self.role_classes: dict[str, type[BaseAgent]] = dict(role_classes or {})
        self.companion_role_names: frozenset[str] = frozenset(companion_role_names)
        self.default_harness: CanonicalHarness = canonical_harness_name(default_harness)
        self.default_elastic_slots: bool = default_elastic_slots
        self.entry_roles: set[type[BaseAgent]] = {
            role for role in self.role_classes.values() if role.role_name == "Coordinator"
        }
        self.agent_name_counters: Counter[str] = Counter()
        self.auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS
        self.available_session_skill_names: frozenset[str] = frozenset()
        self.available_session_knowledge_names: frozenset[str] = frozenset()
        self.available_session_knowledge_categories: dict[str, frozenset[str]] = {}

        initial_plan = QuotaPlan.initial(
            self.role_classes,
            default_harness=self.default_harness,
            companion_role_names=self.companion_role_names,
            default_elastic_slots=self.default_elastic_slots,
        )
        self._declared_plan: QuotaPlan = initial_plan
        self._effective_plan: QuotaPlan = initial_plan
        self._exhaustion = ExhaustionLedger()

        self.quota_changed = asyncio.Event()
        self.waiting_requests: deque[AgentCreationRequest] = deque()
        self.active_agents: dict[BaseAgent, Slot] = {}
        self._starting_agents: set[BaseAgent] = set()
        self._background_wake_tasks: set[asyncio.Task[None]] = set()
        self.scheduler_condition = asyncio.Condition()

    # ------------------------------------------------------------------
    # Read-only projections and capacity / quota queries
    # ------------------------------------------------------------------

    @property
    def quotas(self) -> Mapping[type[BaseAgent], Mapping[ModelSettings, Quota]]:
        """Read-only view of effective per-role `(harness, model, effort) -> quota` mappings."""
        return self._effective_plan.quotas_view

    @property
    def companion_allocations(self) -> Mapping[str, tuple[AgentAllocation, ...]]:
        """Read-only view of declared companion-sidecar allocations."""
        return self._declared_plan.companion_allocations

    @property
    def exhausted_harnesses(self) -> Mapping[CanonicalHarness, str]:
        """Read-only snapshot of whole-harness budget-exhaustion reasons."""
        return self._exhaustion.harnesses_view

    @property
    def has_depleted_quota_shift(self) -> bool:
        """Return whether any model is exhausted or effective slots still differ from declared quotas."""
        return (
            self._exhaustion.has_exhausted_models
            or self._effective_plan.role_slots != self._declared_plan.role_slots
        )

    def is_agent_starting(self, agent: BaseAgent) -> bool:
        """Return `True` while `agent` is still completing Stage-2 `agent_runtime.start(...)`."""
        return agent in self._starting_agents

    def is_pair_exhausted(self, harness: CanonicalHarness, model: str | None) -> bool:
        """Return whether `harness` or `(harness, model)` is depleted, auto-clearing recovered accounts."""
        return self._exhaustion.is_pair_exhausted(
            harness,
            model,
            session_directory=self.session_directory,
        )

    def describe_role_exhaustion(
        self,
        role: type[BaseAgent],
        pinned_settings: ModelSettings | None = None,
        *,
        required_family: str | None = None,
    ) -> str:
        """Format recorded exhaustion causes for `role` (or `pinned_settings` / `required_family`)."""
        return self._exhaustion.describe_role_exhaustion(
            declared_plan=self._declared_plan,
            effective_plan=self._effective_plan,
            role=role,
            pinned_settings=pinned_settings,
            required_family=required_family,
        )

    def has_configured_role_family(self, role: type[BaseAgent], family: str) -> bool:
        """Return whether `role`'s declared quotas include any nonzero allocation in `family`."""
        return any(
            (spec.quota == "unlimited" or spec.quota > 0)
            and (
                (settings[0] == "pi" and settings[1] is None)
                or infer_model_family(settings[0], settings[1]) == family
            )
            for settings, spec in self._declared_plan.slots_for_role(role).items()
        )

    def has_healthy_role_quota(
        self,
        role: type[BaseAgent],
        *,
        required_family: str | None = None,
    ) -> bool:
        """Return whether `role` has at least one non-exhausted model slot with nonzero quota."""
        return any(
            not self.is_pair_exhausted(settings[0], settings[1])
            and (spec.quota == "unlimited" or spec.quota > 0)
            and (
                required_family is None
                or infer_model_family(settings[0], settings[1]) == required_family
            )
            for settings, spec in self._effective_plan.slots_for_role(role).items()
        )

    def has_healthy_quota(
        self,
        roles: Sequence[type[BaseAgent]],
        *,
        required_family: str | None = None,
    ) -> bool:
        """Return whether every role in `roles` retains non-exhausted nonzero quota."""
        return all(
            self.has_healthy_role_quota(role, required_family=required_family)
            for role in Counter(roles)
        )

    def has_healthy_cross_family_slot(self, role: type[BaseAgent], excluded_family: str) -> bool:
        """Return whether `role` has any non-exhausted cross-family slot (including borrowable `Checker` donors)."""
        if not self.has_healthy_role_quota(role):
            return False
        allow_zero_donor = role.role_name == "Checker"
        return any(
            not self.is_pair_exhausted(settings[0], settings[1])
            and (allow_zero_donor or spec.quota == "unlimited" or int(spec.quota) > 0)
            and infer_model_family(settings[0], settings[1]) != excluded_family
            for settings, spec in self._effective_plan.slots_for_role(role).items()
        )

    def has_free_cross_family_slot(self, role: type[BaseAgent], excluded_family: str) -> bool:
        """Return whether `role` can launch one more cross-family agent right now within role capacity."""
        if not self.has_healthy_role_quota(role):
            return False
        occupied = Counter(self.active_agents.values())
        role_cap = self.max_role_slots(role)
        if (
            role_cap is not None
            and sum(count for (r, _), count in occupied.items() if r is role) >= role_cap
        ):
            return False
        for settings, spec in self._effective_plan.slots_for_role(role).items():
            if self.is_pair_exhausted(settings[0], settings[1]):
                continue
            if infer_model_family(settings[0], settings[1]) == excluded_family:
                continue
            if spec.quota == 0:
                if self._can_borrow_zero_quota_checker_donor(
                    role, settings, occupied=occupied, excluded_family=excluded_family
                ):
                    return True
                continue
            slot_cap = self.max_role_slots(role, spec.quota, settings=settings)
            if slot_cap is None or occupied[role, settings] < slot_cap:
                return True
        return False

    def is_role_elastic(self, role: type[BaseAgent]) -> bool:
        """Return whether `role` has any healthy allocation expanding above its base `quota`."""
        role_slots = self._effective_plan.slots_for_role(role)
        if role_slots:
            for settings, spec in role_slots.items():
                if self.is_pair_exhausted(settings[0], settings[1]) or spec.quota == 0:
                    continue
                if (
                    spec.max_capacity != "unlimited"
                    and spec.quota != "unlimited"
                    and int(spec.max_capacity) > int(spec.quota)
                ):
                    return True
            return False
        if role in self._effective_plan.role_elastic_slots:
            return self._effective_plan.role_elastic_slots[role]
        if self._effective_plan.team_elastic_slots is not None:
            return self._effective_plan.team_elastic_slots
        return bool(self.default_elastic_slots)

    def max_role_slots(
        self,
        role: type[BaseAgent],
        base_quota: Quota | None = None,
        *,
        settings: ModelSettings | None = None,
    ) -> int | None:
        """Return total non-dormant slot ceiling for `role` (or a specific `(role, settings)` slot)."""
        if settings is not None:
            if self.is_pair_exhausted(settings[0], settings[1]):
                return 0
            spec = self._effective_plan.slot_spec(role, settings)
            if spec is not None:
                return None if spec.max_capacity == "unlimited" else max(0, int(spec.max_capacity))
            quota_val: Quota = 0 if base_quota is None else base_quota
            if quota_val == "unlimited":
                return None
            return (
                max(0, int(quota_val) * 2) if self.is_role_elastic(role) else max(0, int(quota_val))
            )
        if base_quota is None:
            role_slots = self._effective_plan.slots_for_role(role)
            if role_slots:
                total_cap = 0
                for slot_settings, spec in role_slots.items():
                    if self.is_pair_exhausted(slot_settings[0], slot_settings[1]):
                        continue
                    if spec.max_capacity == "unlimited":
                        return None
                    total_cap += max(0, int(spec.max_capacity))
                return total_cap
        quota = self.max_concurrent_workgroups((role,)) if base_quota is None else base_quota
        if quota == "unlimited":
            return None
        return max(0, int(quota) * 2) if self.is_role_elastic(role) else max(0, int(quota))

    def max_concurrent_role(self, role: type[BaseAgent]) -> Quota:
        """Return healthy concurrent member capacity for `role`."""
        return self.max_concurrent_workgroups((role,))

    def max_concurrent_workgroups(self, roles: Sequence[type[BaseAgent]]) -> Quota:
        """Return how many workgroups with member composition `roles` fit within healthy quotas."""
        limits: list[int] = []
        for member_role, count in Counter(roles).items():
            total = 0
            for settings, spec in self._effective_plan.slots_for_role(member_role).items():
                if self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                if spec.quota == "unlimited":
                    break
                total += spec.quota
            else:
                limits.append(total // count)
        return min(limits) if limits else "unlimited"

    def can_reuse_workgroup(self, workgroup: Workgroup) -> bool:
        """Return whether every member in `workgroup` is healthy, active, and within current quotas."""
        occupied = Counter(self.active_agents.values())
        for member in tuple(workgroup.agents.values()):
            if member.state == AgentState.FAILED:
                return False
            slot = self.active_agents.get(member)
            if slot is None or self.is_pair_exhausted(slot[1][0], slot[1][1]):
                return False
            _, over_quota = self._evaluate_slot_quota(
                slot[0], slot[1], occupied=occupied, agent_is_quota_exhausted=False
            )
            if over_quota:
                return False
        return True

    def is_agent_over_quota(self, agent: BaseAgent) -> bool:
        """Return whether `agent` occupies a zeroed, over-allocated, or replaceable depleted slot."""
        if agent.state == AgentState.PAUSED or agent.state.is_terminal:
            return False
        slot = self.active_agents.get(agent)
        if slot is None:
            return True
        _, over_quota = self._evaluate_slot_quota(
            slot[0],
            slot[1],
            occupied=Counter(self.active_agents.values()),
            agent_is_quota_exhausted=(agent.state == AgentState.QUOTA_EXHAUSTED),
        )
        return over_quota

    def is_agent_model_removed_or_exhausted(self, agent: BaseAgent) -> bool:
        """Return `True` only when `agent`'s bound `(harness, model, effort)` was removed or exhausted.

        Used by graceful-draining pool drivers (`ExplorerPoolDriver`, `ExperimentLeaseTable`) to
        distinguish a downward headcount shrink on the same healthy model from a backend/model
        swap or quota depletion requiring rotation onto a replacement model.
        """
        if agent.state == AgentState.PAUSED or agent.state.is_terminal:
            return False
        slot = self.active_agents.get(agent)
        if slot is None:
            return True
        removed_or_exhausted, _ = self._evaluate_slot_quota(
            slot[0],
            slot[1],
            occupied=Counter(self.active_agents.values()),
            agent_is_quota_exhausted=(agent.state == AgentState.QUOTA_EXHAUSTED),
        )
        return removed_or_exhausted

    def quota_notices_snapshot(self) -> list[dict[str, object]]:
        """Summarize partial or full harness/model quota depletion and active failover targets."""
        if not self._exhaustion.has_any_exhaustion:
            return []
        return build_quota_notices_snapshot(
            declared_plan=self._declared_plan,
            effective_plan=self._effective_plan,
            exhaustion=self._exhaustion.snapshot(session_directory=self.session_directory),
            entry_roles=self.entry_roles,
            default_harness=self.default_harness,
            is_exhausted=self.is_pair_exhausted,
        )

    # ------------------------------------------------------------------
    # Primary slot admission, release, and atomic quota update lifecycle
    # ------------------------------------------------------------------

    async def create_agent[AgentT: BaseAgent](
        self,
        *,
        agent_class: type[AgentT],
        workgroup: Workgroup,
        agent_config: AgentConfig | None = None,
        workflow: BaseWorkflow,
        workspace_id: str,
        is_entry_agent: bool,
        focus_pane: bool | None = None,
        dormant: bool = False,
        initial_state: AgentState | None = None,
        saved_agent_name: str | None = None,
        preferred_settings: ModelSettings | None = None,
        preferred_profile: AllocationProfileTuple | None = None,
        preferred_exclude_family: str | None = None,
        required_family: str | None = None,
        allow_over_quota: bool = False,
        on_constructed: Callable[[AgentT], None] | None = None,
    ) -> AgentT:
        """Reserve an eligible role slot, construct the agent, and start its native runtime.

        Called by `BaseWorkflow.start_entry_agent`, `Workgroup.start_members`, and pool drivers
        (`ExplorerSeats`, `ExperimenterSeats`, `SidecarCheckerWorkflow`, `lead_failover`).

        Failure and cancellation invariants:
            - Stage-1 errors (including `on_constructed` or `publish_agent_states`) roll back
              `workgroup.agents`, `saved_agent_names`, `active_agents`, and `_starting_agents`
              atomically inside `scheduler_condition` before re-raising.
            - Stage-2 failures or `CancelledError` stash unread inbox mail, mark the agent
              `QUOTA_EXHAUSTED` or `FAILED`, and release the reserved slot symmetrically even if
              cancellation arrives while reacquiring `scheduler_condition`.
        """
        requested_settings: ModelSettings | None = (
            (
                canonical_harness_name(agent_config.harness),
                agent_config.model,
                agent_config.effort,
            )
            if agent_config is not None
            else None
        )
        allow_role_saved_fallback = not workflow.owns_workgroup_member_names_externally(
            workgroup.workgroup_name
        )
        role_saved_hint = (
            workgroup.saved_agent_names.get(agent_class.role_name)
            if allow_role_saved_fallback
            else None
        )
        candidate_saved_names = (
            tuple(
                sorted(
                    {
                        cand
                        for cand in (
                            (saved_agent_name,)
                            if saved_agent_name is not None
                            else (*workgroup.saved_member_names, role_saved_hint)
                        )
                        if cand
                        and (cand == saved_agent_name or not workgroup.is_member_retired(cand))
                    }
                )
            )
            if requested_settings is None
            else ()
        )
        historical_workgroup_names, harnesses_by_saved_name = await asyncio.to_thread(
            _discover_saved_workgroup_affinity,
            workflow.session_directory,
            workgroup.workgroup_name,
            candidate_saved_names,
        )
        resolved_saved_name = self._resolve_request_saved_name(
            role=agent_class,
            workgroup=workgroup,
            explicit_saved_name=saved_agent_name,
            allow_role_saved_fallback=allow_role_saved_fallback,
        )
        request = AgentCreationRequest(
            role=agent_class,
            settings=requested_settings,
            preferred_settings=preferred_settings,
            preferred_harnesses=(
                harnesses_by_saved_name.get(resolved_saved_name, ())
                if resolved_saved_name is not None
                else ()
            ),
            preferred_exclude_family=preferred_exclude_family,
            required_family=required_family,
            allow_over_quota=allow_over_quota,
            workgroup=workgroup,
            explicit_saved_name=saved_agent_name,
            allow_role_saved_fallback=allow_role_saved_fallback,
            harnesses_by_saved_name=harnesses_by_saved_name,
        )

        # Stage 1: wait for an available quota slot and reserve it atomically under lock.
        pending_escalation: tuple[str, str] | None = None
        try:
            async with self.scheduler_condition:
                if agent_class not in self._effective_plan.role_slots:
                    raise ValueError(
                        f"Agent role {agent_class.role_name!r} is not registered in workflow agent_roles."
                    )
                self._bind_initial_role_slot_locked(
                    request=request,
                    agent_class=agent_class,
                    agent_config=agent_config,
                    is_entry_agent=is_entry_agent,
                )
                self.waiting_requests.append(request)
                try:
                    while (selected := self._select_next_request_locked()) is None or selected[
                        0
                    ] is not request:
                        if not is_entry_agent:
                            if (
                                self.has_depleted_quota_shift
                                or (
                                    request.settings is None
                                    and not self.has_healthy_role_quota(
                                        agent_class, required_family=request.required_family
                                    )
                                )
                            ) and self._project_effective_plan_locked():
                                self._pulse_quota_changed_locked(quota_mutated=True)
                                continue
                            pinned_depleted = (
                                request.settings is not None
                                and self.is_pair_exhausted(request.settings[0], request.settings[1])
                            )
                            role_depleted = (
                                request.settings is None
                                and not self.has_healthy_role_quota(
                                    agent_class, required_family=request.required_family
                                )
                            )
                            if pinned_depleted or role_depleted:
                                reason = self.describe_role_exhaustion(
                                    agent_class,
                                    request.settings,
                                    required_family=request.required_family,
                                )
                                any_other_healthy = (
                                    self.has_healthy_role_quota(agent_class)
                                    if request.required_family is not None
                                    else False
                                ) or any(
                                    self.has_healthy_role_quota(other_role)
                                    for other_role in self._effective_plan.role_slots
                                    if other_role is not agent_class
                                    and other_role not in self.entry_roles
                                )
                                if (
                                    any_other_healthy
                                    and request.required_family is None
                                    and not workflow.storage_abandoned
                                ):
                                    pending_escalation = (
                                        (
                                            f"Role `{agent_class.role_name}` exhausted all eligible "
                                            f"models ({reason}) while sibling roles remain active; "
                                            "reallocate healthy authorized models via `submit_task` "
                                            "or pause for quota recovery."
                                        ),
                                        f"role_quota_exhausted:{agent_class.role_name}",
                                    )
                                family_clause = (
                                    f" in locked family {request.required_family!r}"
                                    if request.required_family is not None
                                    else ""
                                )
                                raise AgentQuotaExhaustedError(
                                    f"Role {agent_class.role_name} has no healthy model quota remaining{family_clause}: {reason}"
                                )
                        await self.scheduler_condition.wait()

                    _, settings = selected
                    slot_harness, model, effort = settings
                    slot_key: Slot = (agent_class, settings)
                    spec = self._effective_plan.slot_spec(agent_class, settings)
                    if spec is not None and spec.max_subagents is not None:
                        slot_max_subagents = spec.max_subagents
                    elif agent_config is not None and agent_config.max_subagents is not None:
                        slot_max_subagents = agent_config.max_subagents
                    else:
                        slot_max_subagents = AgentConfig.DEFAULT_MAX_SUBAGENTS
                    chosen_specialty, chosen_skills, chosen_knowledge = (
                        self._select_allocation_profile_locked(
                            slot_key,
                            agent_config=agent_config,
                            preferred_profile=preferred_profile,
                        )
                    )
                    config = replace(
                        agent_config or workflow.default_agent_config,
                        harness=slot_harness,
                        model=model,
                        effort=effort,
                        max_subagents=slot_max_subagents,
                        auto_compact_tokens=self.auto_compact_tokens,
                        specialty=chosen_specialty,
                        skills=chosen_skills,
                        knowledge=chosen_knowledge,
                    )
                    agent_name, prior_role_saved, wrote_role_saved_name = (
                        self._allocate_seat_name_locked(
                            agent_class=agent_class,
                            workgroup=workgroup,
                            workflow=workflow,
                            is_entry_agent=is_entry_agent,
                            saved_agent_name=saved_agent_name,
                            allow_role_saved_fallback=allow_role_saved_fallback,
                            historical_workgroup_names=historical_workgroup_names,
                        )
                    )
                    agent = agent_class(agent_name, workgroup, config, workflow=workflow)
                    if initial_state is not None:
                        agent.state = initial_state
                    workgroup.agents[agent_name] = agent
                    self.active_agents[agent] = slot_key
                    self._starting_agents.add(agent)
                    try:
                        if on_constructed is not None:
                            on_constructed(agent)
                        workflow.publish_agent_states()
                    except BaseException:
                        self._starting_agents.discard(agent)
                        self.active_agents.pop(agent, None)
                        workgroup.agents.pop(agent_name, None)
                        self._restore_role_saved_name(
                            workgroup=workgroup,
                            role_name=agent_class.role_name,
                            agent_name=agent_name,
                            prior_role_saved=prior_role_saved,
                            wrote_role_saved_name=wrote_role_saved_name,
                            historical_workgroup_names=historical_workgroup_names,
                            agent=agent,
                        )
                        raise
                finally:
                    self.waiting_requests.remove(request)
                    self.scheduler_condition.notify_all()
        except AgentQuotaExhaustedError:
            if pending_escalation is not None:
                esc_summary, esc_key = pending_escalation
                try:
                    await asyncio.to_thread(
                        enqueue_coordinator_event,
                        workflow.session_directory,
                        kind="escalation_request",
                        source="scheduler",
                        summary=esc_summary,
                        coalesce_key=esc_key,
                        relay_to_team=False,
                    )
                except (OSError, TimeoutError) as esc_err:
                    logger.warning(
                        "Failed to enqueue role-exhaustion escalation for {}: {}",
                        agent_class.role_name,
                        esc_err,
                    )
            raise

        # Stage 2: launch the native runtime outside the lock while holding the slot reservation.
        startup_transient_failures = 0
        startup_failover_attempts = 0
        tried_startup_profiles: set[str] = set()
        startup_retry_limit = min(
            max(1, workflow.config.max_attempts),
            BaseAgent.TRANSIENT_TURN_RETRY_LIMIT,
        )
        harness = canonical_harness_name(agent.agent_runtime.agent_config.harness)

        started = False
        failure_is_quota_error = False
        try:
            while True:
                try:
                    await agent.agent_runtime.start(
                        workspace_id,
                        initial_state=workflow.effective_sidebar_state(agent),
                        is_entry=is_entry_agent,
                        focus_pane=focus_pane,
                        dormant=dormant,
                        system_prompt=agent.system_prompt,
                    )
                    started = True
                    workgroup.consume_saved_member_name(agent_name)
                    workflow.publish_agent_states()
                    return agent
                except BaseException as error:
                    classified_error: AgentTurnError | None = None
                    retry_delay = 0.0
                    if isinstance(error, AgentQuotaExhaustedError):
                        if error.agent is None:
                            error.agent = agent
                        is_quota_error = True
                    elif (
                        not workflow.shutting_down
                        and isinstance(error, TURN_RUNTIME_EXCEPTIONS)
                        and not isinstance(error, AgentTurnError)
                    ):
                        label = (
                            f"{agent.get_full_name()} ({agent.agent_runtime.agent_config.model})"
                            if agent.agent_runtime.agent_config.model
                            else agent.get_full_name()
                        )
                        classified_error, retry_delay = classify_turn_error(
                            label,
                            error,
                            model_verified=agent.ensure_model_verified_from_history(),
                            configured_model=agent.agent_runtime.agent_config.model,
                            harness=agent.agent_runtime.harness_name,
                        )
                        is_quota_error = isinstance(classified_error, AgentQuotaExhaustedError)
                        if isinstance(classified_error, AgentQuotaExhaustedError):
                            classified_error.agent = agent
                    else:
                        is_quota_error = False

                    if (
                        is_quota_error
                        and not workflow.shutting_down
                        and startup_failover_attempts < _MAX_STARTUP_CREDENTIAL_FAILOVERS
                    ):
                        failed_profile_id = _resolve_agent_profile_id(agent, harness)
                        if failed_profile_id and failed_profile_id != SIGNED_OUT_PROFILE_ID:
                            tried_startup_profiles.add(failed_profile_id)
                        switched_profile_id = await self.try_failover_member_account_in_place(
                            agent,
                            reason=str(classified_error or error),
                        )
                        if (
                            switched_profile_id is not None
                            and switched_profile_id not in tried_startup_profiles
                        ):
                            tried_startup_profiles.add(switched_profile_id)
                            startup_failover_attempts += 1
                            # Advance `launched_profile_stamp` immediately so any pre-start failure
                            # on the new profile attributes exhaustion to it instead of re-looping.
                            agent.agent_runtime.acknowledge_profile_reload()
                            failover_delay = min(
                                _STARTUP_FAILOVER_BACKOFF_MAX_SECONDS,
                                _STARTUP_FAILOVER_BACKOFF_BASE_SECONDS
                                * (2 ** (startup_failover_attempts - 1)),
                            ) * random.uniform(0.80, 1.25)
                            logger.warning(
                                "Retrying startup for {} on failover profile {} "
                                "(attempt {}/{}, backoff {:.1f}s): {}",
                                agent.get_full_name(),
                                switched_profile_id,
                                startup_failover_attempts,
                                _MAX_STARTUP_CREDENTIAL_FAILOVERS,
                                failover_delay,
                                error,
                            )
                            await asyncio.sleep(failover_delay)
                            continue

                    if (
                        isinstance(classified_error, AgentTransientTurnError)
                        and not workflow.shutting_down
                        and startup_transient_failures + 1 < startup_retry_limit
                    ):
                        startup_transient_failures += 1
                        delay = (
                            retry_delay
                            * (2 ** (startup_transient_failures - 1))
                            * random.uniform(0.80, 1.25)
                        )
                        logger.warning(
                            "Retrying transient startup error on {} (attempt {}/{}, backoff {:.1f}s): {}",
                            agent.get_full_name(),
                            startup_transient_failures,
                            startup_retry_limit - 1,
                            delay,
                            error,
                        )
                        await asyncio.sleep(delay)
                        continue

                    failure_is_quota_error = is_quota_error
                    if classified_error is not None:
                        raise classified_error from error
                    raise
        finally:
            self._starting_agents.discard(agent)
            if not started:
                workgroup.agents.pop(agent_name, None)
                self._restore_role_saved_name(
                    workgroup=workgroup,
                    role_name=agent_class.role_name,
                    agent_name=agent_name,
                    prior_role_saved=prior_role_saved,
                    wrote_role_saved_name=wrote_role_saved_name,
                    historical_workgroup_names=historical_workgroup_names,
                    agent=agent,
                )
                if unread := agent.take_inbox():
                    workgroup.stash_saved_inbox(agent_name, unread, prepend=True)
                try:
                    await agent.set_state(
                        AgentState.QUOTA_EXHAUSTED if failure_is_quota_error else AgentState.FAILED
                    )
                finally:
                    await self.release(agent)

    async def release(self, agent: BaseAgent) -> bool:
        """Release `agent`'s reserved slot and wake any queued `create_agent` waiters.

        Pops `agent` from `active_agents` and `_starting_agents` synchronously before acquiring
        `scheduler_condition` so cancellation while waiting on the condition lock can never leak
        a slot reservation; schedules a tracked wake task if cancelled before `notify_all()`.
        """
        self._starting_agents.discard(agent)
        if self.active_agents.pop(agent, None) is None:
            return False
        try:
            async with self.scheduler_condition:
                self.scheduler_condition.notify_all()
        except asyncio.CancelledError:
            wake_task = asyncio.get_running_loop().create_task(self._notify_condition_waiters())
            self._background_wake_tasks.add(wake_task)
            wake_task.add_done_callback(self._background_wake_tasks.discard)
            raise
        return True

    @asynccontextmanager
    async def role_quota_update(
        self,
        role_allocations: Mapping[str, Sequence[AgentAllocation]],
        *,
        auto_compact_tokens: int | None = None,
        elastic_slots: bool | None = None,
    ) -> AsyncGenerator[None]:
        """Validate `role_allocations` at entry, yield for task publication, then swap quotas atomically.

        Called around `Task.publish_task` in `task_submission`, `task_pool_workflow`, `overlay`,
        and `subworkflows`. Invalid roles, skills, or knowledge slices raise `ValueError` before
        acquiring `scheduler_condition`. Exceptions or cancellations inside the `with` body leave
        live quotas untouched. Once committed, notifies scheduler waiters before waking individual
        members' `subagent_condition` (preserving strict `scheduler_condition -> subagent_condition`
        lock order).
        """
        compiled_plan, refreshed_models = compile_quota_plan(
            role_allocations,
            role_classes=self.role_classes,
            companion_role_names=self.companion_role_names,
            entry_roles=self.entry_roles,
            prior_declared_plan=self._declared_plan,
            default_harness=self.default_harness,
            default_elastic_slots=self.default_elastic_slots,
            elastic_slots=elastic_slots,
            available_session_skill_names=self.available_session_skill_names,
            available_session_knowledge_names=self.available_session_knowledge_names,
            available_session_knowledge_categories=self.available_session_knowledge_categories,
            session_directory=self.session_directory,
        )
        configured_models: set[HarnessModelPair] = {
            (settings[0], settings[1])
            for role, slot_map in compiled_plan.role_slots.items()
            if role not in self.entry_roles
            for settings in slot_map
        }
        configured_harnesses: set[CanonicalHarness] = {harness for harness, _ in configured_models}

        async with self.scheduler_condition:
            yield
            exhaustion_cleared = self._exhaustion.clear_refreshed_and_removed(
                refreshed_models=refreshed_models,
                configured_models=configured_models,
                configured_harnesses=configured_harnesses,
            )
            next_compact_tokens = (
                auto_compact_tokens if auto_compact_tokens is not None else self.auto_compact_tokens
            )
            prior_declared = self._declared_plan
            prior_effective = self._effective_plan
            context_changed = next_compact_tokens != self.auto_compact_tokens

            self.auto_compact_tokens = next_compact_tokens
            self._declared_plan = compiled_plan
            self._project_effective_plan_locked()

            if (
                self._effective_plan != prior_effective
                or self._declared_plan != prior_declared
                or exhaustion_cleared
                or context_changed
            ):
                self._pulse_quota_changed_locked(quota_mutated=True)

            members_by_slot: dict[Slot, list[BaseAgent]] = {}
            for member, slot in tuple(self.active_agents.items()):
                if slot[0] not in self.entry_roles or slot[0].role_name in role_allocations:
                    members_by_slot.setdefault(slot, []).append(member)

            for slot, slot_members in members_by_slot.items():
                spec = self._effective_plan.slot_spec(slot[0], slot[1])
                profiles = spec.profiles if spec is not None else ()
                new_cap = (
                    spec.max_subagents
                    if (spec is not None and spec.max_subagents is not None)
                    else AgentConfig.DEFAULT_MAX_SUBAGENTS
                )
                profile_cursor = 0
                profile_used = 0
                for member in sorted(
                    slot_members,
                    key=lambda m: parse_member_seat_and_generation(m.agent_name)[1:],
                ):
                    new_specialty: str | None = None
                    new_skills: tuple[str, ...] | None = None
                    new_knowledge: tuple[str, ...] | None = None
                    if profiles:
                        while (
                            profile_cursor < len(profiles) - 1
                            and profiles[profile_cursor].quota != "unlimited"
                            and profile_used >= int(profiles[profile_cursor].quota)
                        ):
                            profile_cursor += 1
                            profile_used = 0
                        chosen = profiles[profile_cursor]
                        profile_used += 1
                        new_specialty = chosen.specialty.strip()
                        new_skills = tuple(chosen.skills)
                        new_knowledge = tuple(chosen.knowledge)
                    if member.apply_allocation_update(
                        specialty=new_specialty,
                        skills=new_skills,
                        knowledge=new_knowledge,
                        max_subagents=new_cap,
                        auto_compact_tokens=next_compact_tokens,
                    ):
                        async with member.subagent_condition:
                            member.subagent_condition.notify_all()

    # ------------------------------------------------------------------
    # Live turn health, in-place account failover, and exhaustion sync
    # ------------------------------------------------------------------

    async def record_turn_quota_healthy(
        self,
        agent: BaseAgent,
        *,
        turn_started_at: float | None = None,
        profile_id: str | None = None,
    ) -> None:
        """Clear pre-turn exhaustion off-loop, schedule post-ignition refresh, and reconcile seat yield.

        Called by `BaseAgent` after a successful turn completes. Clears any `quota_state.json`
        exhaustion older than `turn_started_at`, schedules non-blocking quota probes when a 7-day
        cycle ignites or needs refresh, and yields `SeatProfileLease` onto a tighter-window
        profile only at fresh-conversation boundaries.
        """
        runtime = agent.agent_runtime
        agent_config = runtime.agent_config
        harness = canonical_harness_name(agent_config.harness)
        resolved_profile = (
            profile_id
            if (harness in ISOLATED_PROFILE_HARNESSES and profile_id)
            else _resolve_agent_profile_id(agent, harness)
        )
        if resolved_profile == SIGNED_OUT_PROFILE_ID:
            return

        healthy_model = runtime.model_selection()[0] or agent_config.model
        clear_model = resolve_effective_harness_model(
            harness,
            healthy_model,
            profile_id=resolved_profile,
        )
        completed_at = time.time()
        await asyncio.to_thread(
            clear_profile_quota_exhaustion,
            harness,
            resolved_profile,
            model=clear_model,
            max_exhausted_at=turn_started_at,
            now=completed_at,
        )
        await asyncio.to_thread(
            clear_profile_quota_exhaustion,
            harness,
            resolved_profile,
            only_auth_expired=True,
            max_exhausted_at=completed_at,
            now=completed_at,
        )
        if harness not in ISOLATED_PROFILE_HARNESSES:
            return

        should_refresh = await asyncio.to_thread(
            needs_post_ignition_quota_refresh,
            harness,
            runtime.workflow_directory,
            agent.workgroup.workgroup_name,
            agent.agent_name,
            profile_id=resolved_profile,
            model=healthy_model,
            turn_completed_at=completed_at,
        )
        if should_refresh or await asyncio.to_thread(
            needs_active_quota_refresh,
            harness,
            resolved_profile,
            now=completed_at,
        ):
            enabled = await asyncio.to_thread(
                list_session_enabled_profiles,
                harness,
                runtime.workflow_directory,
            )
            schedule_session_pool_quota_probe(
                runtime.workflow_directory,
                harness,
                enabled,
                model=healthy_model,
                only_profile_ids=(resolved_profile,),
                active_profile_ids=(resolved_profile,),
                min_checked_at=completed_at if should_refresh else 0.0,
            )

        yielded_to = await asyncio.to_thread(
            reconcile_seat_oauth_lease_after_turn,
            harness,
            runtime.workflow_directory,
            agent.workgroup.workgroup_name,
            agent.agent_name,
            profile_id=resolved_profile,
            model=healthy_model,
            turn_completed_at=completed_at,
            allow_conversation_switch=not runtime.has_saved_conversation(),
        )
        if yielded_to is not None and yielded_to != resolved_profile:
            runtime.sync_profile_reload_if_needed()
            logger.info(
                "Yielded {} seat {} from {} to {} at fresh-conversation boundary to prioritize tighter quota window",
                harness,
                agent.get_full_name(),
                resolved_profile,
                yielded_to,
            )

    async def try_failover_member_account_in_place(
        self,
        agent: BaseAgent,
        *,
        reason: str | None = None,
    ) -> str | None:
        """Cool the exhausted account's bucket and rebind `agent` in place if another pool account is healthy.

        Called by `BaseAgent` / `turn_recovery` mid-turn recovery, `create_agent` startup failover,
        and `report_quota_exhausted`. Returns the newly bound healthy `profile_id` when the seat can
        continue seamlessly with intact conversation context, or `None` when every enabled account in
        the session pool is depleted for that model bucket.
        """
        raw_reason = (reason or "").strip()
        (
            exhausted_harness,
            exhausted_model,
            runtime_model,
            current_profile_id,
            exhausted_quota_key,
        ) = self._resolve_agent_exhaustion_target(agent, raw_reason=raw_reason)
        exhausted_pair: HarnessModelPair = (exhausted_harness, exhausted_model)
        target_model_check = (
            runtime_model
            or exhausted_model
            or (exhausted_quota_key if exhausted_quota_key != "*" else None)
        )
        now = time.time()
        deterministic_reset = extract_quota_reset_timestamp(raw_reason, now=now)
        if deterministic_reset is None and current_profile_id != SIGNED_OUT_PROFILE_ID:
            deterministic_reset = next(
                (
                    recorded_reset
                    for recorded_key, recorded_reset in profile_exhausted_models(
                        exhausted_harness, current_profile_id, now=now
                    )
                    if recorded_reset is not None
                    and harness_model_matches_quota_key(
                        exhausted_harness,
                        exhausted_quota_key,
                        recorded_key,
                        profile_id=current_profile_id,
                    )
                ),
                None,
            )
        if deterministic_reset is None and current_profile_id != SIGNED_OUT_PROFILE_ID:
            deterministic_reset = await query_depleted_profile_reset_at(
                agent.agent_runtime.workflow_directory,
                exhausted_harness,
                current_profile_id,
                model=target_model_check,
            )

        session_dir = self.session_directory or agent.agent_runtime.workflow_directory
        now = time.time()
        if current_profile_id != SIGNED_OUT_PROFILE_ID:
            await asyncio.to_thread(
                record_profile_quota_exhausted,
                exhausted_harness,
                current_profile_id,
                model=exhausted_model,
                runtime_model=runtime_model,
                reason=raw_reason,
                resets_at=deterministic_reset,
                now=now,
            )

        if (
            exhausted_harness not in ISOLATED_PROFILE_HARNESSES
            or current_profile_id == SIGNED_OUT_PROFILE_ID
            or agent.agent_runtime.session_auth_mode() == "api_key"
        ):
            return None

        backup = await asyncio.to_thread(
            failover_member_oauth_profile,
            exhausted_harness,
            session_dir,
            agent.workgroup.workgroup_name,
            agent.agent_name,
            exhausted_profile_id=current_profile_id,
            model=target_model_check,
            now=now,
        )
        if backup is None:
            return None

        async with self.scheduler_condition:
            self._exhaustion.clear_model(exhausted_pair)
            self._project_effective_plan_locked()
            for member in tuple(self.active_agents):
                if canonical_harness_name(member.agent_runtime.harness_name) == exhausted_harness:
                    member.agent_runtime.sync_profile_reload_if_needed()
            logger.info(
                "Switched {} seat {} in place from {} to {} after quota exhaustion on {}",
                exhausted_harness,
                agent.get_full_name(),
                current_profile_id,
                backup.profile_id,
                target_model_check or exhausted_harness,
            )
            self._pulse_quota_changed_locked(quota_mutated=True)
            return backup.profile_id

    async def report_quota_exhausted(
        self,
        agent: BaseAgent,
        *,
        reason: str | None = None,
    ) -> bool:
        """Fail over `agent` onto a healthy pool account in place, or project depleted role quotas.

        Called by `BaseWorkflow.resolve_quota_exhaustion` and `turn_recovery` on `429` limits.
        Attempts in-place account failover first; only when every enabled account in the session
        pool is exhausted for that model bucket does it mark the model (and co-depleted sibling
        buckets on the same harness) exhausted and shift quotas onto healthy sibling models.
        """
        raw_reason = (reason or "").strip()
        if await self.try_failover_member_account_in_place(agent, reason=raw_reason) is not None:
            return self.has_healthy_role_quota(type(agent))

        exhausted_harness, exhausted_model, _, current_profile_id, _ = (
            self._resolve_agent_exhaustion_target(agent, raw_reason=raw_reason)
        )
        exhausted_pair: HarnessModelPair = (exhausted_harness, exhausted_model)
        session_dir = self.session_directory or agent.agent_runtime.workflow_directory
        now = time.time()

        async with self.scheduler_condition:
            newly_exhausted = self._exhaustion.mark_model_exhausted(
                exhausted_pair,
                reason=raw_reason,
                quota_tracked=(current_profile_id != SIGNED_OUT_PROFILE_ID),
            )
            if current_profile_id != SIGNED_OUT_PROFILE_ID:
                for role_slots in self._effective_plan.role_slots.values():
                    for slot_harness, slot_model, _ in role_slots:
                        if (
                            slot_harness != exhausted_harness
                            or (
                                slot_model is None
                                and slot_harness not in ISOLATED_PROFILE_HARNESSES
                            )
                            or self.is_pair_exhausted(slot_harness, slot_model)
                        ):
                            continue
                        if (
                            is_profile_model_exhausted(
                                exhausted_harness, current_profile_id, slot_model, now=now
                            )
                            and not has_healthy_session_oauth_profile(
                                exhausted_harness,
                                session_dir,
                                model=slot_model,
                                now=now,
                            )
                            and self._exhaustion.mark_model_exhausted(
                                (slot_harness, slot_model),
                                reason=raw_reason,
                                quota_tracked=True,
                                preserve_existing_reason=True,
                            )
                        ):
                            newly_exhausted = True
            quotas_mutated = self._project_effective_plan_locked()
            self._pulse_quota_changed_locked(quota_mutated=(newly_exhausted or quotas_mutated))
            return self.has_healthy_role_quota(type(agent))

    async def report_harness_exhausted(self, harness_name: str, reason: str) -> bool:
        """Mark all slots on `harness_name` budget-depleted and shift quotas onto healthy harnesses."""
        norm_harness = canonical_harness_name(harness_name)
        async with self.scheduler_condition:
            newly_exhausted = self._exhaustion.mark_harness_exhausted(norm_harness, reason)
            quotas_mutated = self._project_effective_plan_locked()
            if newly_exhausted or quotas_mutated:
                self._pulse_quota_changed_locked(quota_mutated=True)
            return all(
                self.has_healthy_role_quota(role)
                for role, role_slots in self._effective_plan.role_slots.items()
                if role not in self.entry_roles
                and any(spec.quota != 0 for spec in role_slots.values())
            )

    async def reconcile_quota_recovery(self) -> bool:
        """Sweep tracked exhausted models and restore declared primary quotas once accounts recover."""
        if not self.has_depleted_quota_shift:
            return False
        async with self.scheduler_condition:
            exhaustion_cleared = self._exhaustion.sweep_recovered(
                session_directory=self.session_directory
            )
            quotas_mutated = self._project_effective_plan_locked()
            if exhaustion_cleared or quotas_mutated:
                self._pulse_quota_changed_locked(quota_mutated=True)
                return True
            return False

    async def sync_exhaustion_from(self, source: AgentScheduler) -> bool:
        """Reconcile depleted models, harnesses, and reasons with `source` and project quotas.

        Reads an immutable `ExhaustionSnapshot` from `source` before acquiring `self`'s
        `scheduler_condition` so bidirectional sync between parent and sidecar schedulers can
        never deadlock, and clears parent-synced exhaustion immediately when `source` recovers.
        """
        source_snapshot = source._exhaustion.snapshot(session_directory=source.session_directory)
        if (
            not source_snapshot.models
            and not source_snapshot.harnesses
            and not self.has_depleted_quota_shift
            and not self._exhaustion.has_any_exhaustion
            and not self._exhaustion.has_synced_parent_entries
        ):
            return False

        async with self.scheduler_condition:
            ledger_changed = self._exhaustion.reconcile_from_parent_snapshot(source_snapshot)
            quotas_mutated = self._project_effective_plan_locked()
            changed = ledger_changed or quotas_mutated
            if changed:
                self._pulse_quota_changed_locked(quota_mutated=True)
            else:
                self.scheduler_condition.notify_all()
            return changed

    # ------------------------------------------------------------------
    # Private reservation, seat-binding, evaluation, and selection helpers
    # ------------------------------------------------------------------

    def _can_borrow_zero_quota_checker_donor(
        self,
        role: type[BaseAgent],
        settings: ModelSettings,
        *,
        occupied: Counter[Slot],
        excluded_family: str | None = None,
        include_existing_occupancy: bool = False,
    ) -> bool:
        if role.role_name != "Checker" or self.is_pair_exhausted(settings[0], settings[1]):
            return False
        if not self.has_healthy_role_quota(role):
            return False
        slot_family = infer_model_family(settings[0], settings[1])
        if excluded_family is not None and slot_family == excluded_family:
            return False
        role_cap = self.max_role_slots(role)
        role_occupied = sum(count for (r, _), count in occupied.items() if r is role)
        if role_cap is not None and (
            role_occupied > role_cap if include_existing_occupancy else role_occupied >= role_cap
        ):
            return False
        return not any(
            not self.is_pair_exhausted(s[0], s[1])
            and (spec.quota == "unlimited" or int(spec.quota) > 0)
            and infer_model_family(s[0], s[1]) == slot_family
            for s, spec in self._effective_plan.slots_for_role(role).items()
        )

    def _evaluate_slot_quota(
        self,
        role: type[BaseAgent],
        settings: ModelSettings,
        *,
        occupied: Counter[Slot],
        agent_is_quota_exhausted: bool,
    ) -> tuple[bool, bool]:
        """Return `(model_removed_or_exhausted, over_quota)` for an active `(role, settings)` slot."""
        if role in self.entry_roles:
            return False, False
        spec = self._effective_plan.slot_spec(role, settings)
        limit: Quota = spec.quota if spec is not None else 0
        if self.is_pair_exhausted(settings[0], settings[1]):
            replaceable = limit == 0 or self.has_healthy_role_quota(role)
            return replaceable, replaceable
        if agent_is_quota_exhausted:
            return False, False
        slot_cap = self.max_role_slots(role, limit, settings=settings)
        if slot_cap is None:
            return False, False
        if limit == 0 and self._can_borrow_zero_quota_checker_donor(
            role, settings, occupied=occupied, include_existing_occupancy=True
        ):
            return False, False
        if slot_cap <= 0:
            return True, True
        role_cap = self.max_role_slots(role)
        role_over = (
            role_cap is not None
            and sum(count for (r, _), count in occupied.items() if r is role) > role_cap
        )
        return False, (role_over or occupied[role, settings] > slot_cap)

    def _bind_initial_role_slot_locked(
        self,
        *,
        request: AgentCreationRequest,
        agent_class: type[BaseAgent],
        agent_config: AgentConfig | None,
        is_entry_agent: bool,
    ) -> None:
        default_slot: ModelSettings = (self.default_harness, None, None)
        role_slots = self._effective_plan.slots_for_role(agent_class)
        requested_settings = request.settings
        if is_entry_agent:
            self.entry_roles.add(agent_class)
            first_item = next(iter(role_slots.items()), None)
            existing_settings = first_item[0] if first_item is not None else default_slot
            existing_spec = first_item[1] if first_item is not None else None
            existing_quota: Quota = existing_spec.quota if existing_spec is not None else 1
            entry_quota: Quota = (
                "unlimited" if existing_quota == "unlimited" else max(1, existing_quota)
            )
            effective_settings: ModelSettings = (
                existing_settings[0]
                if existing_settings != default_slot
                else (
                    requested_settings[0]
                    if requested_settings is not None
                    else self.default_harness
                ),
                requested_settings[1]
                if requested_settings is not None and requested_settings[1] is not None
                else existing_settings[1],
                requested_settings[2]
                if requested_settings is not None and requested_settings[2] is not None
                else existing_settings[2],
            )
            request.settings = effective_settings
            current_spec = role_slots.get(effective_settings)
            if current_spec is None or (
                current_spec.quota != "unlimited" and current_spec.quota < 1
            ):
                if existing_spec is not None and (
                    existing_spec.max_capacity == "unlimited"
                    or int(existing_spec.max_capacity) >= 1
                ):
                    entry_cap: Quota = existing_spec.max_capacity
                elif entry_quota == "unlimited":
                    entry_cap = "unlimited"
                else:
                    entry_cap = (
                        entry_quota * 2 if self.is_role_elastic(agent_class) else entry_quota
                    )
                replacement = {
                    effective_settings: SlotSpec(
                        quota=entry_quota,
                        max_capacity=entry_cap,
                        max_subagents=(
                            existing_spec.max_subagents if existing_spec is not None else None
                        ),
                        profiles=existing_spec.profiles if existing_spec is not None else (),
                    )
                }
                self._declared_plan = self._declared_plan.with_role_slots(agent_class, replacement)
                self._effective_plan = self._effective_plan.with_role_slots(
                    agent_class, replacement
                )
        elif (
            agent_config is not None
            and requested_settings is not None
            and requested_settings not in role_slots
            and default_slot in role_slots
        ):
            replacement = {requested_settings: role_slots[default_slot]}
            self._declared_plan = self._declared_plan.with_role_slots(agent_class, replacement)
            self._effective_plan = self._effective_plan.with_role_slots(agent_class, replacement)

    def _allocate_seat_name_locked(
        self,
        *,
        agent_class: type[BaseAgent],
        workgroup: Workgroup,
        workflow: BaseWorkflow,
        is_entry_agent: bool,
        saved_agent_name: str | None,
        allow_role_saved_fallback: bool,
        historical_workgroup_names: tuple[str, ...],
    ) -> tuple[str, str | None, bool]:
        role_prefix = agent_class.role_name.lower()
        prior_role_saved = workgroup.saved_agent_names.get(agent_class.role_name)
        wrote_role_saved_name = False
        role_saved = prior_role_saved if allow_role_saved_fallback else None
        if saved_agent_name is not None and saved_agent_name not in workgroup.agents:
            saved_name: str | None = (
                workgroup.allocate_successor_member_name(
                    saved_agent_name,
                    historical_names=historical_workgroup_names,
                )
                if workgroup.is_member_retired(saved_agent_name)
                else saved_agent_name
            )
        elif (pooled_saved := workgroup.peek_saved_member_name(role_prefix)) is not None:
            saved_name = pooled_saved
        elif (
            role_saved is not None
            and role_saved not in workgroup.agents
            and not workgroup.is_member_retired(role_saved)
        ):
            saved_name = role_saved
        else:
            saved_name = None

        active_peer_names: set[str] = set()
        for peer_wg_name, peer_group in tuple(workflow.workgroups.items()):
            for peer_ag_name, peer_member in tuple(peer_group.agents.items()):
                if peer_member.state != AgentState.FAILED and not peer_group.is_member_retired(
                    peer_ag_name
                ):
                    active_peer_names.add(peer_ag_name)
            for reserved_name in workflow.bound_unspawned_member_names(peer_wg_name):
                if not peer_group.is_member_retired(reserved_name):
                    active_peer_names.add(reserved_name)

        if saved_name is not None:
            agent_name = saved_name
        elif (
            is_entry_agent
            and self.agent_name_counters[role_prefix] == 0
            and not workgroup.is_member_retired(role_prefix)
            and role_prefix not in historical_workgroup_names
        ):
            agent_name = role_prefix
            workgroup.saved_agent_names[agent_class.role_name] = agent_name
            wrote_role_saved_name = True
        elif is_entry_agent:
            agent_name = workgroup.allocate_successor_member_name(
                role_prefix,
                historical_names=historical_workgroup_names,
            )
            workgroup.saved_agent_names[agent_class.role_name] = agent_name
            wrote_role_saved_name = True
        else:
            agent_name = workgroup.allocate_role_member_name(
                role_prefix,
                active_peer_names=active_peer_names,
                historical_names=historical_workgroup_names,
            )
            if allow_role_saved_fallback:
                cur_role_saved = workgroup.saved_agent_names.get(agent_class.role_name)
                if cur_role_saved is None or workgroup.is_member_retired(cur_role_saved):
                    workgroup.saved_agent_names[agent_class.role_name] = agent_name
                    wrote_role_saved_name = True

        parsed_prefix, seat_num, _ = parse_member_seat_and_generation(agent_name)
        active_role_seats = {
            s_num
            for candidate in (*active_peer_names, agent_name)
            if (parsed := parse_member_seat_and_generation(candidate))[0] == role_prefix
            and (s_num := parsed[1]) >= 1
        }
        if active_role_seats:
            self.agent_name_counters[role_prefix] = max(active_role_seats)
        elif agent_name == role_prefix or parsed_prefix == role_prefix:
            self.agent_name_counters[role_prefix] = max(
                self.agent_name_counters[role_prefix],
                seat_num if seat_num > 0 else 1,
            )
        return agent_name, prior_role_saved, wrote_role_saved_name

    def _select_allocation_profile_locked(
        self,
        slot_key: Slot,
        *,
        agent_config: AgentConfig | None,
        preferred_profile: AllocationProfileTuple | None,
    ) -> AllocationProfileTuple:
        if agent_config is not None and (
            agent_config.specialty or agent_config.skills or agent_config.knowledge
        ):
            return agent_config.specialty.strip(), agent_config.skills, agent_config.knowledge
        spec = self._effective_plan.slot_spec(slot_key[0], slot_key[1])
        profiles = spec.profiles if spec is not None else ()
        if not profiles:
            return "", (), ()
        active_counts: Counter[AllocationProfileTuple] = Counter()
        for member, occupied_slot in tuple(self.active_agents.items()):
            if occupied_slot == slot_key:
                cfg = member.agent_runtime.agent_config
                active_counts[member.specialty, cfg.skills, cfg.knowledge] += 1
        if preferred_profile is not None:
            pref_sig: AllocationProfileTuple = (
                preferred_profile[0].strip(),
                tuple(preferred_profile[1]),
                tuple(preferred_profile[2]),
            )
            total_for_pref: Quota = 0
            saw_pref = False
            for profile in profiles:
                if (profile.specialty, profile.skills, profile.knowledge) == pref_sig:
                    saw_pref = True
                    total_for_pref = add_quota(total_for_pref, profile.quota)
            if saw_pref and (
                total_for_pref == "unlimited"
                or active_counts.get(pref_sig, 0) < int(total_for_pref)
            ):
                return pref_sig
        remaining = dict(active_counts)
        for profile in profiles:
            sig: AllocationProfileTuple = (profile.specialty, profile.skills, profile.knowledge)
            used = remaining.get(sig, 0)
            if profile.quota == "unlimited" or used < profile.quota:
                return sig
            remaining[sig] = used - profile.quota
        fallback = profiles[-1]
        return fallback.specialty, fallback.skills, fallback.knowledge

    @staticmethod
    def _restore_role_saved_name(
        *,
        workgroup: Workgroup,
        role_name: str,
        agent_name: str,
        prior_role_saved: str | None,
        wrote_role_saved_name: bool,
        historical_workgroup_names: tuple[str, ...],
        agent: BaseAgent,
    ) -> None:
        if (
            wrote_role_saved_name
            and workgroup.saved_agent_names.get(role_name) == agent_name
            and not agent.agent_runtime.conversation_files()
            and agent_name not in historical_workgroup_names
        ):
            if prior_role_saved is not None and not workgroup.is_member_retired(prior_role_saved):
                workgroup.saved_agent_names[role_name] = prior_role_saved
            else:
                workgroup.saved_agent_names.pop(role_name, None)

    async def _notify_condition_waiters(self) -> None:
        async with self.scheduler_condition:
            self.scheduler_condition.notify_all()

    def _project_effective_plan_locked(self) -> bool:
        self._exhaustion.sweep_recovered(session_directory=self.session_directory)
        projected = project_effective_quota_plan(
            self._declared_plan,
            entry_roles=self.entry_roles,
            default_harness=self.default_harness,
            session_directory=self.session_directory,
            is_exhausted=self.is_pair_exhausted,
            prior_effective_plan=self._effective_plan,
        )
        changed = projected.role_slots != self._effective_plan.role_slots
        self._effective_plan = projected
        return changed

    def _pulse_quota_changed_locked(self, *, quota_mutated: bool) -> None:
        if quota_mutated:
            self.quota_changed.set()
            self.quota_changed = asyncio.Event()
        self.scheduler_condition.notify_all()

    def _resolve_agent_exhaustion_target(
        self,
        agent: BaseAgent,
        *,
        raw_reason: str,
    ) -> tuple[CanonicalHarness, str | None, str | None, str, str]:
        slot = self.active_agents.get(agent)
        if slot is not None:
            exhausted_harness, exhausted_model = slot[1][0], slot[1][1]
        else:
            cfg = agent.agent_runtime.agent_config
            exhausted_harness, exhausted_model = canonical_harness_name(cfg.harness), cfg.model
        runtime_model = agent.agent_runtime.model_selection()[0]
        current_profile_id = _resolve_agent_profile_id(agent, exhausted_harness)
        exhausted_quota_key = resolve_quota_exhaustion_key(
            exhausted_harness,
            exhausted_model,
            runtime_model=runtime_model,
            reason=raw_reason,
            profile_id=(
                current_profile_id if current_profile_id != SIGNED_OUT_PROFILE_ID else None
            ),
        )
        return (
            exhausted_harness,
            exhausted_model,
            runtime_model,
            current_profile_id,
            exhausted_quota_key,
        )

    @staticmethod
    def _resolve_request_saved_name(
        *,
        role: type[BaseAgent],
        workgroup: Workgroup,
        explicit_saved_name: str | None,
        allow_role_saved_fallback: bool,
    ) -> str | None:
        if explicit_saved_name is not None:
            return explicit_saved_name if explicit_saved_name not in workgroup.agents else None
        role_prefix = role.role_name.lower()
        if (pooled_saved := workgroup.peek_saved_member_name(role_prefix)) is not None:
            return pooled_saved
        if allow_role_saved_fallback:
            role_saved = workgroup.saved_agent_names.get(role.role_name)
            if (
                role_saved is not None
                and role_saved not in workgroup.agents
                and not workgroup.is_member_retired(role_saved)
            ):
                return role_saved
        return None

    def _effective_preferred_harnesses(
        self,
        request: AgentCreationRequest,
    ) -> tuple[CanonicalHarness, ...]:
        if request.settings is not None:
            return ()
        if request.workgroup is not None and request.harnesses_by_saved_name:
            target_saved = self._resolve_request_saved_name(
                role=request.role,
                workgroup=request.workgroup,
                explicit_saved_name=request.explicit_saved_name,
                allow_role_saved_fallback=request.allow_role_saved_fallback,
            )
            return (
                request.harnesses_by_saved_name.get(target_saved, ())
                if target_saved is not None
                else ()
            )
        return request.preferred_harnesses

    def _select_next_request_locked(self) -> tuple[AgentCreationRequest, ModelSettings] | None:
        """Return the earliest waiting request whose role/harness/model/effort slot has capacity."""
        occupied = Counter(self.active_agents.values())
        for request in self.waiting_requests:
            if request.allow_over_quota and not self.has_healthy_role_quota(
                request.role,
                required_family=request.required_family,
            ):
                continue
            role_slots = self._effective_plan.slots_for_role(request.role)
            role_cap = self.max_role_slots(request.role)
            role_occupied = sum(count for (r, _), count in occupied.items() if r is request.role)
            pref_harnesses = self._effective_preferred_harnesses(request)
            pref_rank = {harness: idx for idx, harness in enumerate(pref_harnesses)}
            pref_settings = request.preferred_settings
            pref_family = (
                infer_model_family(pref_settings[0], pref_settings[1])
                if pref_settings is not None
                else None
            )
            pref_spec = role_slots.get(pref_settings) if pref_settings is not None else None
            pin_to_healthy_preferred = (
                pref_settings is not None
                and request.preferred_exclude_family is None
                and pref_spec is not None
                and pref_spec.quota != 0
                and not self.is_pair_exhausted(pref_settings[0], pref_settings[1])
            )
            best_settings: ModelSettings | None = None
            best_key: tuple[int, int, int, int, float, int, int] | None = None
            for slot_idx, (settings, spec) in enumerate(role_slots.items()):
                if self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                if request.settings is not None and request.settings != settings:
                    continue
                if pin_to_healthy_preferred and settings != pref_settings:
                    continue
                slot_family = infer_model_family(settings[0], settings[1])
                if request.required_family is not None and slot_family != request.required_family:
                    continue
                cur = occupied[request.role, settings]
                limit = spec.quota
                slot_cap = self.max_role_slots(request.role, limit, settings=settings)
                can_borrow_cross_family = (
                    limit == 0
                    and request.preferred_exclude_family is not None
                    and self._can_borrow_zero_quota_checker_donor(
                        request.role,
                        settings,
                        occupied=occupied,
                        excluded_family=request.preferred_exclude_family,
                    )
                )
                if not request.allow_over_quota:
                    if role_cap is not None and role_occupied >= role_cap:
                        continue
                    if not can_borrow_cross_family and slot_cap is not None and cur >= slot_cap:
                        continue
                family_penalty = (
                    1
                    if request.preferred_exclude_family is not None
                    and slot_family == request.preferred_exclude_family
                    else 0
                )
                zero_limit_penalty = 1 if limit == 0 else 0
                if pref_settings is None or settings == pref_settings:
                    settings_penalty = 0
                elif settings[:2] == pref_settings[:2] or (
                    pref_settings[1] is not None and settings[1] == pref_settings[1]
                ):
                    settings_penalty = 1
                elif pref_family is not None and slot_family == pref_family:
                    settings_penalty = 2
                else:
                    settings_penalty = 3
                harness_penalty = pref_rank.get(settings[0], len(pref_rank) + 1)
                occ_ratio = float(cur) if limit == "unlimited" else (cur / max(1, int(limit)))
                candidate_key = (
                    family_penalty,
                    zero_limit_penalty,
                    settings_penalty,
                    harness_penalty,
                    occ_ratio,
                    cur,
                    slot_idx,
                )
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_settings = settings
            if best_settings is not None:
                return request, best_settings
        return None


# ------------------------------------------------------------------
# Module-private runtime profile and saved-member discovery helpers
# ------------------------------------------------------------------


def _resolve_agent_profile_id(agent: BaseAgent, harness: CanonicalHarness) -> str:
    """Resolve the active OAuth profile ID for `agent`, or `'default'` for non-isolated harnesses."""
    if harness not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    stamp = agent.agent_runtime.launched_profile_stamp
    if stamp is not None and stamp[0] and stamp[0] != SIGNED_OUT_PROFILE_ID:
        return stamp[0]
    return agent.agent_runtime.resolve_member_oauth_profile_id()


def _discover_saved_workgroup_affinity(
    session_directory: Path,
    workgroup_name: str,
    candidate_saved_names: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, tuple[CanonicalHarness, ...]]]:
    """Scan saved transcript directories off the event loop for historical names and harness affinity."""
    historical_workgroup_names = tuple(
        ag_name
        for wg_name, ag_name in discover_saved_members(session_directory)
        if wg_name == workgroup_name
    )
    harnesses_by_saved_name: dict[str, tuple[CanonicalHarness, ...]] = {}
    for cand_name in candidate_saved_names:
        harnesses_by_saved_name[cand_name] = find_saved_member_harnesses(
            session_directory,
            workgroup_name,
            cand_name,
            include_seat_lineage=True,
        )
    return historical_workgroup_names, harnesses_by_saved_name
