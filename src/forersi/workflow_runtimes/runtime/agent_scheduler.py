# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role, backend harness, model, and reasoning-effort slot scheduler for workflow agents."""

import asyncio
import random
import time
from collections import Counter, deque
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from loguru import logger
from pydantic import BaseModel, Field, NonNegativeInt

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    clear_profile_quota_exhaustion,
    extract_quota_reset_hint,
    extract_quota_reset_timestamp,
    failover_member_oauth_profile,
    harness_model_matches_quota_key,
    has_healthy_session_oauth_profile,
    inspect_local_harness_account,
    is_profile_model_exhausted,
    list_session_enabled_profiles,
    needs_post_ignition_quota_refresh,
    profile_exhausted_models,
    reconcile_seat_oauth_lease_after_turn,
    record_profile_quota_exhausted,
    resolve_effective_harness_model,
    resolve_quota_exhaustion_key,
)
from forersi.agent_runtimes.authentication import default_effort_for_harness_model
from forersi.agent_runtimes.quota_monitor import (
    needs_active_quota_refresh,
    query_depleted_profile_reset_at,
    schedule_session_pool_quota_probe,
)
from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import AgentConfig, AgentHarness, CanonicalHarness, ReasoningEffort
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import enqueue_coordinator_event
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    AgentTurnError,
    classify_turn_error,
)
from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec
from forersi.workflow_runtimes.types import RequiredText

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


type Quota = int | Literal["unlimited"]
type ModelSettings = tuple[CanonicalHarness, str | None, ReasoningEffort | None]
type Slot = tuple[type[BaseAgent], ModelSettings]
type AllocationProfileTuple = tuple[str, tuple[str, ...], tuple[str, ...]]

_MAX_STARTUP_CREDENTIAL_FAILOVERS = 8
_STARTUP_FAILOVER_BACKOFF_BASE_SECONDS = 1.0
_STARTUP_FAILOVER_BACKOFF_MAX_SECONDS = 15.0


class AgentAllocation(BaseModel):
    """Declared backend harness, model, reasoning effort, subagent cap, and concurrency quota for one role."""

    harness: AgentHarness | None = Field(
        default=None,
        description=(
            "Optional native agent CLI backend ('pi', 'codex', 'claude', or 'agy'). "
            "Omit or use null when no role-specific backend was requested so the role inherits "
            "the session's default --harness."
        ),
    )
    model: RequiredText
    effort: ReasoningEffort | None = Field(
        default=None,
        description=(
            "Optional reasoning effort level for this role allocation. Omit or use null to "
            "inherit the session's --effort or backend default ('high' for Antigravity, "
            "'medium' for other backends) unless the user explicitly requested a different tier."
        ),
    )
    quota: NonNegativeInt | Literal["unlimited"]
    max_subagents: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Optional maximum number of concurrent subagents each member of this allocation may run "
            "(defaults to 5 when omitted or null; 0 disables subagents)."
        ),
    )
    elastic_slots: Annotated[bool, Field(strict=True)] | None = Field(
        default=None,
        description=(
            "Optional per-role override enabling (`true`) or disabling (`false`) elastic `2 * quota` "
            "slot expansion while members of this role passively await downstream work."
        ),
    )
    specialty: str = Field(
        default="",
        description=(
            "Optional specialization focus for members of this slot allocation (for example a "
            "specific bottleneck or diagnostic subsystem); leave empty for general slots."
        ),
    )
    skills: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional subset of session skill slugs or names mounted specifically onto members "
            "of this allocation; leave empty to mount all session skills."
        ),
    )
    knowledge: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional subset of session or discoverable knowledge package names or "
            "`<package>/<category>` subtopic slices mounted onto members of this allocation "
            "(alongside `<session>/knowledge/`); leave empty to mount all session knowledge."
        ),
    )


@dataclass(frozen=True, slots=True)
class RoleAllocationProfile:
    """Per-allocation `(quota, specialty, skills, knowledge)` shard metadata within a `(role, settings)` slot."""

    quota: Quota
    specialty: str = ""
    skills: tuple[str, ...] = ()
    knowledge: tuple[str, ...] = ()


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
    workgroup: "Workgroup | None" = None
    explicit_saved_name: str | None = None
    allow_role_saved_fallback: bool = True
    harnesses_by_saved_name: Mapping[str, tuple[CanonicalHarness, ...]] = field(
        default_factory=dict
    )


class AgentScheduler:
    """Admit agent startups against configured role, harness, model, and effort quotas.

    Workflows query `max_concurrent_workgroups` to plan concurrency, update quotas
    atomically via `role_quota_update`, and launch agents through `create_agent`.

    Slot lifecycle:
        create_agent() --> enqueue AgentCreationRequest --> wait under scheduler_condition
                       --> reserve (role, (harness, model, effort)) slot --> release condition lock
                       --> start AgentRuntime
                           +-- startup succeeds --> slot held until close
                           +-- startup fails    --> mark FAILED & release slot immediately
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
        self.role_classes = dict(role_classes or {})
        self.companion_role_names: frozenset[str] = frozenset(companion_role_names)
        self.companion_allocations: dict[str, tuple[AgentAllocation, ...]] = {
            name: () for name in self.companion_role_names
        }
        self.default_harness: CanonicalHarness = canonical_harness_name(default_harness)
        self.entry_roles: set[type[BaseAgent]] = {
            role for role in self.role_classes.values() if role.role_name == "Coordinator"
        }
        self.agent_name_counters: Counter[str] = Counter()
        self.quotas: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {
            role: {(self.default_harness, None, None): 1} for role in self.role_classes.values()
        }
        self._declared_quotas: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {
            role: dict(rq) for role, rq in self.quotas.items()
        }
        self.subagent_limits: dict[Slot, int | None] = {}
        self._declared_subagent_limits: dict[Slot, int | None] = {}
        self.allocation_profiles: dict[Slot, tuple[RoleAllocationProfile, ...]] = {}
        self._declared_allocation_profiles: dict[Slot, tuple[RoleAllocationProfile, ...]] = {}
        self.available_session_skill_names: frozenset[str] = frozenset()
        self.available_session_knowledge_names: frozenset[str] = frozenset()
        self.available_session_knowledge_categories: dict[str, frozenset[str]] = {}
        self.default_elastic_slots: bool = default_elastic_slots
        self.team_elastic_slots: bool | None = None
        self.role_elastic_slots: dict[type[BaseAgent], bool] = {}
        self.slot_max_capacities: dict[Slot, Quota] = {}
        self._declared_slot_max_capacities: dict[Slot, Quota] = {}
        self.auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS
        self.exhausted_models: set[tuple[CanonicalHarness, str | None]] = set()
        self.quota_tracked_pairs: set[tuple[CanonicalHarness, str | None]] = set()
        self.exhausted_reasons: dict[tuple[CanonicalHarness, str | None], str] = {}
        self.exhausted_harnesses: dict[CanonicalHarness, str] = {}
        self._synced_parent_models: set[tuple[CanonicalHarness, str | None]] = set()
        self._synced_parent_harnesses: set[CanonicalHarness] = set()
        self.quota_changed = asyncio.Event()
        self.on_capacity_change: Callable[[], None] | None = None
        self.waiting_requests: deque[AgentCreationRequest] = deque()
        self.active_agents: dict[BaseAgent, Slot] = {}
        self.dormant_agents: dict[BaseAgent, Slot] = {}
        self._starting_agents: set[BaseAgent] = set()
        self.scheduler_condition = asyncio.Condition()

    def is_agent_starting(self, agent: BaseAgent) -> bool:
        """Return `True` while `agent` is still completing Stage-2 `agent_runtime.start(...)`."""
        return agent in self._starting_agents

    async def create_agent[AgentT: BaseAgent](
        self,
        *,
        agent_class: type[AgentT],
        workgroup: "Workgroup",
        agent_config: AgentConfig | None = None,
        workflow: "BaseWorkflow",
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

        Called by `BaseWorkflow.start_entry_agent`, `Workgroup.start_members`, and shared role
        pools (`ExperimentSubflow`). Reuses explicit `saved_agent_name` (or single-role
        `workgroup.saved_agent_names`) and prefers slots matching that member's saved harness.

        Slot reservation and startup flow:
            [Stage 1: under `scheduler_condition`]
                wait for eligible `(harness, model, effort)` quota slot --> bind `agent_name`
                --> construct `agent_class` --> register in `workgroup.agents` & `active_agents`
            [Stage 2: outside lock]
                `agent_runtime.start(...)`
                +-- [startup error] --> mark `FAILED`, release slot reservation, classify turn error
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
        role_prefix = agent_class.role_name.lower()
        allow_role_saved_fallback = not workflow.owns_workgroup_member_names_externally(
            workgroup.workgroup_name
        )
        role_saved_hint = (
            workgroup.saved_agent_names.get(agent_class.role_name)
            if allow_role_saved_fallback
            else None
        )
        historical_workgroup_names = tuple(
            ag_name
            for wg_name, ag_name in discover_saved_members(workflow.session_directory)
            if wg_name == workgroup.workgroup_name
        )
        harnesses_by_saved_name: dict[str, tuple[CanonicalHarness, ...]] = {}
        if requested_settings is None:
            candidate_saved_names = {
                cand
                for cand in (
                    (saved_agent_name,)
                    if saved_agent_name is not None
                    else (*workgroup.saved_member_names, role_saved_hint)
                )
                if cand and (cand == saved_agent_name or not workgroup.is_member_retired(cand))
            }
            for cand_name in candidate_saved_names:
                harnesses_by_saved_name[cand_name] = find_saved_member_harnesses(
                    workflow.session_directory,
                    workgroup.workgroup_name,
                    cand_name,
                    include_seat_lineage=True,
                )
        resolved_saved_name = self._resolve_request_saved_name(
            role=agent_class,
            workgroup=workgroup,
            explicit_saved_name=saved_agent_name,
            allow_role_saved_fallback=allow_role_saved_fallback,
        )
        preferred_harnesses = (
            harnesses_by_saved_name.get(resolved_saved_name, ())
            if resolved_saved_name is not None
            else ()
        )
        request = AgentCreationRequest(
            agent_class,
            requested_settings,
            preferred_settings=preferred_settings,
            preferred_harnesses=preferred_harnesses,
            preferred_exclude_family=preferred_exclude_family,
            required_family=required_family,
            allow_over_quota=allow_over_quota,
            workgroup=workgroup,
            explicit_saved_name=saved_agent_name,
            allow_role_saved_fallback=allow_role_saved_fallback,
            harnesses_by_saved_name=harnesses_by_saved_name,
        )

        # Stage 1: wait for an available quota slot and reserve it atomically under the condition lock.
        pending_escalation: tuple[str, str] | None = None
        try:
            async with self.scheduler_condition:
                if agent_class not in self.quotas:
                    raise ValueError(
                        f"Agent role {agent_class.role_name!r} is not registered in workflow agent_roles."
                    )
                default_slot: ModelSettings = (self.default_harness, None, None)
                if is_entry_agent:
                    self.entry_roles.add(agent_class)
                    existing_settings, existing_quota = next(
                        iter(self.quotas[agent_class].items()), (default_slot, 1)
                    )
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
                    current_limit = self.quotas[agent_class].get(effective_settings)
                    if current_limit is None or (current_limit != "unlimited" and current_limit < 1):
                        self.quotas[agent_class] = {effective_settings: entry_quota}
                        self._declared_quotas[agent_class] = {effective_settings: entry_quota}
                elif (
                    agent_config is not None
                    and requested_settings is not None
                    and requested_settings not in self.quotas[agent_class]
                    and default_slot in self.quotas[agent_class]
                ):
                    self.quotas[agent_class] = {
                        requested_settings: self.quotas[agent_class][default_slot]
                    }
                    self._declared_quotas[agent_class] = dict(self.quotas[agent_class])

                self.waiting_requests.append(request)
                try:
                    while (selected := self.select_next_agent_to_start()) is None or selected[
                        0
                    ] is not request:
                        if not is_entry_agent:
                            if (
                                request.settings is None
                                and not self.has_healthy_role_quota(
                                    agent_class,
                                    required_family=request.required_family,
                                )
                                and self.transfer_depleted_role_quotas()
                            ):
                                self.notify_quota_state_changed()
                                continue
                            pinned_depleted = request.settings is not None and self.is_pair_exhausted(
                                request.settings[0], request.settings[1]
                            )
                            role_depleted = (
                                request.settings is None
                                and not self.has_healthy_role_quota(
                                    agent_class,
                                    required_family=request.required_family,
                                )
                            )
                            if pinned_depleted or role_depleted:
                                reason = self._describe_role_exhaustion(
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
                                    for other_role in self.quotas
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
                    slot_key = (agent_class, settings)
                    if slot_key in self.subagent_limits:
                        slot_max_subagents = self.subagent_limits[slot_key]
                    elif agent_config is not None and agent_config.max_subagents is not None:
                        slot_max_subagents = agent_config.max_subagents
                    else:
                        slot_max_subagents = AgentConfig.DEFAULT_MAX_SUBAGENTS
                    chosen_specialty, chosen_skills, chosen_knowledge = self._select_allocation_profile(
                        slot_key,
                        agent_config=agent_config,
                        preferred_profile=preferred_profile,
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
                            if (
                                peer_member.state != AgentState.FAILED
                                and not peer_group.is_member_retired(peer_ag_name)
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
                    agent = agent_class(agent_name, workgroup, config, workflow=workflow)
                    if initial_state is not None:
                        agent.state = initial_state
                    workgroup.agents[agent_name] = agent
                    self.active_agents[agent] = (agent_class, settings)
                    self._starting_agents.add(agent)
                    if on_constructed is not None:
                        on_constructed(agent)
                    workflow.publish_agent_states()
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

        # Stage 2: launch the native pane outside the lock while holding the slot reservation.
        startup_transient_failures = 0
        startup_failover_attempts = 0
        tried_startup_profiles: set[str] = set()
        startup_retry_limit = min(
            max(1, workflow.config.max_attempts),
            BaseAgent.TRANSIENT_TURN_RETRY_LIMIT,
        )

        def _current_startup_profile_id() -> str:
            stamp = agent.agent_runtime.launched_profile_stamp
            if stamp is not None and stamp[0] and stamp[0] != SIGNED_OUT_PROFILE_ID:
                return stamp[0]
            return agent.agent_runtime.resolve_member_oauth_profile_id()

        try:
            while True:
                try:
                    if self.on_capacity_change is not None:
                        self.on_capacity_change()
                    await agent.agent_runtime.start(
                        workspace_id,
                        initial_state=workflow.effective_sidebar_state(agent),
                        is_entry=is_entry_agent,
                        focus_pane=focus_pane,
                        dormant=dormant,
                        system_prompt=agent.system_prompt,
                    )
                    workgroup.consume_saved_member_name(agent_name)
                    workflow.publish_agent_states()
                    break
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
                        failed_profile_id = _current_startup_profile_id()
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

                    self._starting_agents.discard(agent)
                    workgroup.agents.pop(agent_name, None)
                    if (
                        wrote_role_saved_name
                        and workgroup.saved_agent_names.get(agent_class.role_name) == agent_name
                        and not agent.agent_runtime.conversation_files()
                        and agent_name not in historical_workgroup_names
                    ):
                        if prior_role_saved is not None and not workgroup.is_member_retired(
                            prior_role_saved
                        ):
                            workgroup.saved_agent_names[agent_class.role_name] = prior_role_saved
                        else:
                            workgroup.saved_agent_names.pop(agent_class.role_name, None)
                    if unread := agent.take_inbox():
                        workgroup.stash_saved_inbox(agent_name, unread, prepend=True)
                    try:
                        await agent.set_state(
                            AgentState.QUOTA_EXHAUSTED if is_quota_error else AgentState.FAILED
                        )
                    finally:
                        await self.release(agent)
                    if classified_error is not None:
                        raise classified_error from error
                    raise
        finally:
            self._starting_agents.discard(agent)

        return agent

    async def reactivate_agent(
        self,
        agent: BaseAgent,
        *,
        allow_over_quota: bool = False,
    ) -> bool:
        """Re-admit a dormant `agent` into `active_agents` when healthy and within (or temporarily exempt from) quota."""
        if agent.state == AgentState.FAILED or agent.agent_runtime.closed:
            await self.release(agent)
            return False
        async with self.scheduler_condition:
            if agent in self.active_agents:
                return True
            slot = self.dormant_agents.get(agent)
            if slot is None:
                return False
            role, settings = slot
            if self.is_pair_exhausted(settings[0], settings[1]):
                return False
            if allow_over_quota:
                if not self.has_healthy_role_quota(role):
                    return False
            else:
                limit = self.quotas.get(role, {}).get(settings, 0)
                slot_cap = self.max_role_slots(role, limit, settings=settings)
                occupied = Counter(self.active_agents.values())
                if slot_cap is not None and occupied[role, settings] >= slot_cap:
                    return False
            self.active_agents[agent] = self.dormant_agents.pop(agent)
            self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()
        await agent.set_state(agent.idle_state)
        return True

    async def release(self, agent: BaseAgent) -> bool:
        """Release `agent`'s reserved or dormant slot and wake any queued `create_agent` requests."""
        async with self.scheduler_condition:
            was_active = self.active_agents.pop(agent, None) is not None
            was_dormant = self.dormant_agents.pop(agent, None) is not None
            if not was_active and not was_dormant:
                return False
            if was_active:
                self.scheduler_condition.notify_all()
                if self.on_capacity_change is not None:
                    self.on_capacity_change()
            return True

    @asynccontextmanager
    async def role_quota_update(
        self,
        role_allocations: Mapping[str, Sequence[AgentAllocation]],
        *,
        auto_compact_tokens: int | None = None,
        elastic_slots: bool | None = None,
    ) -> AsyncGenerator[None]:
        """Validate `role_allocations` before the caller commits, then publish new quotas.

        Used as an async context manager around `Task.publish_task` in `submit_task` so
        invalid role or harness names fail before writing a task revision, and quota updates
        only take effect once task validation succeeds. Running agents finish their turns on
        their existing reservations; idle over-quota groups are retired at turn boundaries.
        """
        for role_name in role_allocations:
            if role_name not in self.role_classes and role_name not in self.companion_role_names:
                available = ", ".join(sorted({*self.role_classes, *self.companion_role_names}))
                raise ValueError(f"Unknown agent role {role_name!r}. Available roles: {available}.")

        updated: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {}
        updated_companions: dict[str, tuple[AgentAllocation, ...]] = {}
        updated_subagents: dict[Slot, int | None] = {}
        updated_profiles: dict[Slot, list[RoleAllocationProfile]] = {}
        updated_role_elastic: dict[type[BaseAgent], bool] = {}
        updated_slot_caps: dict[Slot, Quota] = {}
        refreshed_models: set[tuple[CanonicalHarness, str | None]] = set()
        for comp_name in self.companion_role_names:
            comp_allocs = tuple(role_allocations.get(comp_name, ()))
            for allocation in comp_allocs:
                norm_harness = (
                    canonical_harness_name(allocation.harness)
                    if allocation.harness is not None
                    else self.default_harness
                )
                refreshed_models.add((norm_harness, allocation.model))
            updated_companions[comp_name] = comp_allocs
        for name, role in self.role_classes.items():
            if name not in role_allocations and role in self.entry_roles:
                base_entry_quotas = self._declared_quotas.get(role) or self.quotas[role]
                updated[role] = dict(base_entry_quotas)
                if role in self.role_elastic_slots:
                    updated_role_elastic[role] = self.role_elastic_slots[role]
                for slot_key, cap_val in self._declared_slot_max_capacities.items():
                    if slot_key[0] is role:
                        updated_slot_caps[slot_key] = cap_val
                for slot_key, sub_cap in self._declared_subagent_limits.items():
                    if slot_key[0] is role:
                        updated_subagents[slot_key] = sub_cap
                for slot_key, profs in self._declared_allocation_profiles.items():
                    if slot_key[0] is role:
                        updated_profiles[slot_key] = list(profs)
                continue
            merged_role: dict[ModelSettings, Quota] = {}
            merged_caps: dict[ModelSettings, Quota] = {}
            any_elastic_alloc = False
            saw_explicit_elastic = False
            for allocation in role_allocations.get(name, ()):
                clean_skills = tuple(
                    dict.fromkeys(s.strip() for s in allocation.skills if s and s.strip())
                )
                if clean_skills:
                    if any(s.lower() == "none" for s in clean_skills):
                        if len(clean_skills) > 1:
                            raise ValueError(
                                f"Role {name!r} allocation cannot combine 'none' with other "
                                f"skills: {list(clean_skills)}."
                            )
                        clean_skills = ("none",)
                    else:
                        if not self.available_session_skill_names:
                            raise ValueError(
                                f"Role {name!r} allocation requested skills {list(clean_skills)}, "
                                "but no session skills are mounted (pass --skill, use ['none'], "
                                "or leave skills empty)."
                            )
                        unknown_skills = [
                            s for s in clean_skills if s not in self.available_session_skill_names
                        ]
                        if unknown_skills:
                            raise ValueError(
                                f"Unknown skill(s) {unknown_skills} in role {name!r} allocation; "
                                f"available session skills: {sorted(self.available_session_skill_names)}."
                            )
                clean_kbs = tuple(
                    dict.fromkeys(kb.strip() for kb in allocation.knowledge if kb and kb.strip())
                )
                if clean_kbs:
                    if any(kb.lower() == "none" for kb in clean_kbs):
                        if len(clean_kbs) > 1:
                            raise ValueError(
                                f"Role {name!r} allocation cannot combine 'none' with other "
                                f"knowledge packages: {list(clean_kbs)}."
                            )
                        clean_kbs = ("none",)
                    else:
                        available_kbs_lower = {
                            item.lower() for item in self.available_session_knowledge_names
                        }
                        if not available_kbs_lower:
                            raise ValueError(
                                f"Role {name!r} allocation requested knowledge {list(clean_kbs)}, "
                                "but no session knowledge packages are mounted (pass --knowledge, "
                                "extra_knowledge, use ['none'], or leave knowledge empty)."
                            )
                        unknown_kbs: list[str] = []
                        for kb in clean_kbs:
                            pkg_tok, sub_tok = parse_knowledge_slice_spec(kb)
                            if (
                                pkg_tok not in self.available_session_knowledge_names
                                and pkg_tok.lower() not in available_kbs_lower
                            ):
                                unknown_kbs.append(kb)
                                continue
                            if sub_tok is not None:
                                avail_cats = self.available_session_knowledge_categories.get(
                                    pkg_tok.lower(), frozenset()
                                )
                                if sub_tok not in avail_cats:
                                    raise ValueError(
                                        f"Unknown knowledge subtopic {kb!r} in role {name!r} allocation; "
                                        f"available categories under {pkg_tok!r}: {sorted(avail_cats)}."
                                    )
                        if unknown_kbs:
                            raise ValueError(
                                f"Unknown knowledge package(s) {unknown_kbs} in role {name!r} allocation; "
                                "available session knowledge: "
                                f"{sorted(self.available_session_knowledge_names)}."
                            )
                if allocation.elastic_slots is not None:
                    saw_explicit_elastic = True
                    alloc_elastic = bool(allocation.elastic_slots)
                elif elastic_slots is not None:
                    alloc_elastic = bool(elastic_slots)
                else:
                    alloc_elastic = bool(self.default_elastic_slots)
                if alloc_elastic and (allocation.quota == "unlimited" or allocation.quota > 0):
                    any_elastic_alloc = True
                norm_harness = (
                    canonical_harness_name(allocation.harness)
                    if allocation.harness is not None
                    else self.default_harness
                )
                refreshed_models.add((norm_harness, allocation.model))
                eff = allocation.effort or default_effort_for_harness_model(
                    norm_harness,
                    allocation.model,
                    session_directory=self.session_directory,
                )
                key: ModelSettings = (norm_harness, allocation.model, eff)
                prior = merged_role.get(key, 0)
                if prior == "unlimited" or allocation.quota == "unlimited":
                    merged_role[key] = "unlimited"
                else:
                    merged_role[key] = prior + allocation.quota
                prior_cap = merged_caps.get(key, 0)
                if prior_cap == "unlimited" or allocation.quota == "unlimited":
                    merged_caps[key] = "unlimited"
                else:
                    alloc_cap = (
                        int(allocation.quota) * 2 if alloc_elastic else int(allocation.quota)
                    )
                    merged_caps[key] = int(prior_cap) + alloc_cap
                if allocation.quota == "unlimited" or allocation.quota > 0:
                    updated_profiles.setdefault((role, key), []).append(
                        RoleAllocationProfile(
                            quota=allocation.quota,
                            specialty=allocation.specialty.strip(),
                            skills=clean_skills,
                            knowledge=clean_kbs,
                        )
                    )
                if allocation.max_subagents is not None:
                    existing_cap = updated_subagents.get((role, key))
                    updated_subagents[role, key] = (
                        max(existing_cap, allocation.max_subagents)
                        if existing_cap is not None
                        else allocation.max_subagents
                    )
            if merged_role:
                for key, cap_val in merged_caps.items():
                    updated_slot_caps[role, key] = cap_val
                if saw_explicit_elastic:
                    updated_role_elastic[role] = any_elastic_alloc
                updated[role] = merged_role
            else:
                default_key: ModelSettings = (self.default_harness, None, None)
                fallback_elastic = (
                    bool(elastic_slots)
                    if elastic_slots is not None
                    else bool(self.default_elastic_slots)
                )
                updated[role] = {default_key: 1}
                updated_slot_caps[role, default_key] = 2 if fallback_elastic else 1

        configured_models: set[tuple[CanonicalHarness, str | None]] = {
            (settings[0], settings[1])
            for role, rq in updated.items()
            if role not in self.entry_roles
            for settings in rq
        }
        configured_harnesses: set[CanonicalHarness] = {h for h, _ in configured_models}

        async with self.scheduler_condition:
            yield
            prior_exhausted = set(self.exhausted_models)
            prior_harnesses = dict(self.exhausted_harnesses)
            stale_models = {
                pair
                for pair in tuple(self.exhausted_models)
                if pair in refreshed_models or pair not in configured_models
            }
            self.exhausted_models -= stale_models
            self.quota_tracked_pairs -= stale_models
            self._synced_parent_models -= stale_models
            for rh, rm in stale_models:
                self.exhausted_reasons.pop((rh, rm), None)
            for rh in tuple(self.exhausted_harnesses):
                if any(h == rh for h, _ in refreshed_models) or rh not in configured_harnesses:
                    self.exhausted_harnesses.pop(rh, None)
                    self._synced_parent_harnesses.discard(rh)
            normalized_profiles = {
                slot_key: tuple(profs) for slot_key, profs in updated_profiles.items()
            }
            self._declared_quotas = {role: dict(rq) for role, rq in updated.items()}
            self._declared_slot_max_capacities = dict(updated_slot_caps)
            self._declared_subagent_limits = dict(updated_subagents)
            self._declared_allocation_profiles = dict(normalized_profiles)
            next_compact_tokens = (
                auto_compact_tokens if auto_compact_tokens is not None else self.auto_compact_tokens
            )
            context_changed = next_compact_tokens != self.auto_compact_tokens
            self.auto_compact_tokens = next_compact_tokens
            companions_changed = self.companion_allocations != updated_companions
            self.companion_allocations = updated_companions
            role_elastic_changed = (
                self.team_elastic_slots != elastic_slots
                or self.role_elastic_slots != updated_role_elastic
            )
            self.team_elastic_slots = elastic_slots
            self.role_elastic_slots = updated_role_elastic
            prior_quotas = self.quotas
            prior_caps = self.slot_max_capacities
            prior_subagents = self.subagent_limits
            prior_profiles = self.allocation_profiles
            self.quotas = {role: dict(rq) for role, rq in updated.items()}
            self.slot_max_capacities = dict(updated_slot_caps)
            self.subagent_limits = dict(updated_subagents)
            self.allocation_profiles = dict(normalized_profiles)
            self.transfer_depleted_role_quotas()
            from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation

            members_by_slot: dict[Slot, list[BaseAgent]] = {}
            for member, slot in (
                *tuple(self.active_agents.items()),
                *tuple(self.dormant_agents.items()),
            ):
                if slot[0] not in self.entry_roles or slot[0].role_name in role_allocations:
                    members_by_slot.setdefault(slot, []).append(member)

            for slot, slot_members in members_by_slot.items():
                profiles = self.allocation_profiles.get(slot, ())
                ordered_members = sorted(
                    slot_members,
                    key=lambda m: parse_member_seat_and_generation(m.agent_name)[1:],
                )
                profile_cursor = 0
                profile_used = 0
                for member in ordered_members:
                    new_cap = self.subagent_limits.get(slot, AgentConfig.DEFAULT_MAX_SUBAGENTS)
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
                        chosen_profile = profiles[profile_cursor]
                        profile_used += 1
                        new_specialty = chosen_profile.specialty.strip()
                        new_skills = tuple(chosen_profile.skills)
                        new_knowledge = tuple(chosen_profile.knowledge)
                    cap_changed = member.apply_allocation_update(
                        specialty=new_specialty,
                        skills=new_skills,
                        knowledge=new_knowledge,
                        max_subagents=new_cap,
                        auto_compact_tokens=next_compact_tokens,
                    )
                    if cap_changed:
                        async with member.subagent_condition:
                            member.subagent_condition.notify_all()
            if (
                self.quotas != prior_quotas
                or companions_changed
                or role_elastic_changed
                or self.slot_max_capacities != prior_caps
                or self.exhausted_models != prior_exhausted
                or self.exhausted_harnesses != prior_harnesses
                or self.subagent_limits != prior_subagents
                or self.allocation_profiles != prior_profiles
                or context_changed
            ):
                self.quota_changed.set()
                self.quota_changed = asyncio.Event()
                self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()

    def notify_quota_state_changed(self, *, quota_mutated: bool = True) -> None:
        """Pulse `quota_changed`, wake `scheduler_condition` waiters, and fire `on_capacity_change`."""
        if quota_mutated:
            self.quota_changed.set()
            self.quota_changed = asyncio.Event()
        self.scheduler_condition.notify_all()
        if self.on_capacity_change is not None:
            self.on_capacity_change()

    async def record_turn_quota_healthy(
        self,
        agent: BaseAgent,
        *,
        turn_started_at: float | None = None,
        profile_id: str | None = None,
    ) -> None:
        """Clear pre-turn exhaustion off-loop, schedule post-ignition refresh, and reconcile yield.

        Called by `BaseAgent` after a successful turn completes. Clears any pre-turn
        `quota_state.json` exhaustion older than `turn_started_at`, schedules a non-blocking
        background quota refresh if this turn ignited a crossed 7-day cycle, and reconciles
        `SeatProfileLease` anchors (yielding immediately only when no active conversation is saved,
        and deferring yield until the seat's next fresh-conversation boundary otherwise).

        Post-turn health reconciliation flow:
            resolve `resolved_profile` (`profile_id` | `launched_profile_stamp[0]` | seat lookup)
              --> `asyncio.to_thread(clear_profile_quota_exhaustion, ..., max_exhausted_at=turn_started_at)`
              --> [isolated harness]:
                    `needs_post_ignition_quota_refresh`?
                      +-- True --> `schedule_session_pool_quota_probe(..., min_checked_at=completed_at)`
                    `reconcile_seat_oauth_lease_after_turn(..., allow_conversation_switch=not has_saved_conversation())`
                      +-- yielded to tighter profile --> `runtime.sync_profile_reload_if_needed()`
        """
        runtime = agent.agent_runtime
        agent_config = runtime.agent_config
        harness = canonical_harness_name(agent_config.harness)
        if harness not in ISOLATED_PROFILE_HARNESSES:
            resolved_profile = "default"
        elif profile_id:
            resolved_profile = profile_id
        elif runtime.launched_profile_stamp is not None:
            resolved_profile = runtime.launched_profile_stamp[0]
        else:
            resolved_profile = runtime.resolve_member_oauth_profile_id()
        if resolved_profile != SIGNED_OUT_PROFILE_ID:
            healthy_model = runtime.model_selection()[0] or agent_config.model
            clear_model = resolve_effective_harness_model(
                harness,
                healthy_model,
                profile_id=resolved_profile,
            )
            await asyncio.to_thread(
                clear_profile_quota_exhaustion,
                harness,
                resolved_profile,
                model=clear_model,
                max_exhausted_at=turn_started_at,
            )
            if harness in ISOLATED_PROFILE_HARNESSES:
                completed_at = time.time()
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
                if should_refresh:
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
                        min_checked_at=completed_at,
                    )
                elif await asyncio.to_thread(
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
                    )
                allow_switch = not runtime.has_saved_conversation()
                yielded_to = await asyncio.to_thread(
                    reconcile_seat_oauth_lease_after_turn,
                    harness,
                    runtime.workflow_directory,
                    agent.workgroup.workgroup_name,
                    agent.agent_name,
                    profile_id=resolved_profile,
                    model=healthy_model,
                    turn_completed_at=completed_at,
                    allow_conversation_switch=allow_switch,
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

    def is_pair_exhausted(self, harness: CanonicalHarness, model: str | None) -> bool:
        """Return whether `harness` as a whole or `(harness, model)` across session accounts is depleted."""
        if harness in self.exhausted_harnesses:
            return True
        pair = (harness, model)
        if pair not in self.exhausted_models:
            return False
        if pair in self.quota_tracked_pairs:
            if harness in ISOLATED_PROFILE_HARNESSES:
                recovered = has_healthy_session_oauth_profile(
                    harness,
                    self.session_directory,
                    model=model,
                )
            else:
                recovered = (
                    not is_profile_model_exhausted(harness, "default", model)
                    and inspect_local_harness_account(harness, profile_id="default").signed_in
                )
            if recovered:
                self.exhausted_models.discard(pair)
                self.quota_tracked_pairs.discard(pair)
                self.exhausted_reasons.pop(pair, None)
                return False
        return True

    def _healthy_session_donor_settings(
        self,
        source_quotas: Mapping[type[BaseAgent], Mapping[ModelSettings, Quota]] | None = None,
    ) -> list[ModelSettings]:
        """Collect healthy session-authorized `(harness, model, effort)` slots across sibling roles."""
        active_donors: list[ModelSettings] = []
        standby_donors: list[ModelSettings] = []
        seen: set[ModelSettings] = set()
        quotas_table = source_quotas if source_quotas is not None else self._declared_quotas
        for donor_role, donor_quotas in tuple(quotas_table.items()):
            if donor_role in self.entry_roles:
                continue
            for settings, limit in tuple(donor_quotas.items()):
                if (
                    settings[1] is None
                    or settings in seen
                    or self.is_pair_exhausted(settings[0], settings[1])
                ):
                    continue
                seen.add(settings)
                if limit != 0:
                    active_donors.append(settings)
                else:
                    standby_donors.append(settings)
        for allocs in tuple(self.companion_allocations.values()):
            for alloc in allocs:
                norm_harness = (
                    canonical_harness_name(alloc.harness)
                    if alloc.harness is not None
                    else self.default_harness
                )
                eff = alloc.effort or default_effort_for_harness_model(
                    norm_harness,
                    alloc.model,
                    session_directory=self.session_directory,
                )
                settings = (norm_harness, alloc.model, eff)
                if settings in seen or self.is_pair_exhausted(norm_harness, alloc.model):
                    continue
                seen.add(settings)
                if alloc.quota != 0:
                    active_donors.append(settings)
                else:
                    standby_donors.append(settings)
        return [*active_donors, *standby_donors]

    def _describe_role_exhaustion(
        self,
        role: type[BaseAgent],
        pinned_settings: ModelSettings | None = None,
        *,
        required_family: str | None = None,
    ) -> str:
        """Format recorded exhaustion causes for `role` (or `pinned_settings` / `required_family`)."""
        base_role_quotas = self._declared_quotas.get(role) or self.quotas.get(role, {})
        if pinned_settings is not None:
            pairs = [(pinned_settings[0], pinned_settings[1])]
        elif required_family is not None:
            pairs = [
                (s[0], s[1])
                for s in base_role_quotas
                if infer_model_family(s[0], s[1]) == required_family
            ]
        else:
            pairs = [(s[0], s[1]) for s in base_role_quotas]
        details: list[str] = []
        for hk, mk in pairs:
            badge = "agy" if hk == "antigravity" else hk
            label = f"{badge}/{mk}" if mk else badge
            reason = self.exhausted_reasons.get((hk, mk)) or self.exhausted_harnesses.get(hk) or ""
            details.append(f"{label} ({reason})" if reason else label)
        return "; ".join(dict.fromkeys(details)) or role.role_name

    def transfer_depleted_role_quotas(self) -> bool:
        """Project effective role quotas from `_declared_quotas`, auto-restoring recovered primary models."""
        for pair in list(self.exhausted_models):
            self.is_pair_exhausted(pair[0], pair[1])
        if not self._declared_quotas:
            self._declared_quotas = {role: dict(rq) for role, rq in self.quotas.items()}
        effective_quotas: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {
            role: dict(rq) for role, rq in self._declared_quotas.items()
        }
        effective_caps: dict[Slot, Quota] = dict(self._declared_slot_max_capacities)
        effective_subagents: dict[Slot, int | None] = dict(self._declared_subagent_limits)
        effective_profiles: dict[Slot, tuple[RoleAllocationProfile, ...]] = dict(
            self._declared_allocation_profiles
        )
        session_donors = self._healthy_session_donor_settings(effective_quotas)

        for role, role_quotas in effective_quotas.items():
            if role in self.entry_roles:
                continue
            has_depleted_nonzero = any(
                self.is_pair_exhausted(settings[0], settings[1]) and limit != 0
                for settings, limit in role_quotas.items()
            )
            if not has_depleted_nonzero:
                continue
            healthy_settings = [
                settings
                for settings in role_quotas
                if not self.is_pair_exhausted(settings[0], settings[1])
            ]
            if not healthy_settings and session_donors:
                for donor in session_donors:
                    role_quotas.setdefault(donor, 0)
                healthy_settings = list(session_donors)
                if healthy_settings[0] not in self.quotas.get(role, {}):
                    logger.info(
                        "Adopted session-authorized healthy fallback model {} for depleted role {}",
                        f"{healthy_settings[0][0]}/{healthy_settings[0][1]}",
                        role.role_name,
                    )
            if not healthy_settings:
                continue
            for settings, limit in list(role_quotas.items()):
                if self.is_pair_exhausted(settings[0], settings[1]) and limit != 0:
                    same_family_healthy = [
                        cand
                        for cand in healthy_settings
                        if infer_model_family(cand[0], cand[1])
                        == infer_model_family(settings[0], settings[1])
                    ]
                    candidates = same_family_healthy or healthy_settings
                    fallback = next(
                        (cand for cand in candidates if role_quotas[cand] != 0),
                        candidates[0],
                    )
                    role_quotas[settings] = 0
                    prior = role_quotas[fallback]
                    if prior == "unlimited" or limit == "unlimited":
                        role_quotas[fallback] = "unlimited"
                    else:
                        role_quotas[fallback] = prior + limit
                    if (role, settings) in effective_caps or (role, fallback) in effective_caps:
                        moved_cap = effective_caps.get((role, settings), limit)
                        prior_fb_cap = effective_caps.get((role, fallback), prior)
                        effective_caps[role, settings] = 0
                        if prior_fb_cap == "unlimited" or moved_cap == "unlimited":
                            effective_caps[role, fallback] = "unlimited"
                        else:
                            effective_caps[role, fallback] = int(prior_fb_cap) + int(moved_cap)
                    if (role, fallback) not in effective_subagents and (
                        role,
                        settings,
                    ) in effective_subagents:
                        effective_subagents[role, fallback] = effective_subagents[role, settings]
                    if (role, settings) in effective_profiles:
                        existing_profs = effective_profiles.get((role, fallback), ())
                        effective_profiles[role, fallback] = (
                            *existing_profs,
                            *effective_profiles[role, settings],
                        )

        quotas_mutated = (
            effective_quotas != self.quotas
            or effective_caps != self.slot_max_capacities
            or effective_subagents != self.subagent_limits
            or effective_profiles != self.allocation_profiles
        )
        self.quotas = effective_quotas
        self.slot_max_capacities = effective_caps
        self.subagent_limits = effective_subagents
        self.allocation_profiles = effective_profiles
        return quotas_mutated

    @property
    def has_depleted_quota_shift(self) -> bool:
        """Return whether any model is tracked exhausted or `quotas` still differs from `_declared_quotas`."""
        return bool(
            self.exhausted_models
            or (self._declared_quotas and self.quotas != self._declared_quotas)
        )

    async def reconcile_quota_recovery(self) -> bool:
        """Sweep tracked exhausted models and restore primary baseline quotas once accounts/resets recover."""
        if not self.has_depleted_quota_shift:
            return False
        async with self.scheduler_condition:
            prior_exhausted = set(self.exhausted_models)
            quotas_mutated = self.transfer_depleted_role_quotas()
            exhaustion_cleared = self.exhausted_models != prior_exhausted
            if exhaustion_cleared or quotas_mutated:
                self.notify_quota_state_changed(quota_mutated=quotas_mutated or exhaustion_cleared)
                return True
            return False

    def _select_allocation_profile(
        self,
        slot_key: Slot,
        *,
        agent_config: AgentConfig | None,
        preferred_profile: AllocationProfileTuple | None = None,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        """Choose `(specialty, skills, knowledge)` for the next member launched on `slot_key`."""
        if agent_config is not None and (
            agent_config.specialty or agent_config.skills or agent_config.knowledge
        ):
            return (
                agent_config.specialty.strip(),
                agent_config.skills,
                agent_config.knowledge,
            )
        profiles = self.allocation_profiles.get(slot_key, ())
        if not profiles:
            return "", (), ()
        active_counts: Counter[tuple[str, tuple[str, ...], tuple[str, ...]]] = Counter()
        for member, occupied_slot in tuple(self.active_agents.items()):
            if occupied_slot == slot_key:
                cfg = member.agent_runtime.agent_config
                active_counts[member.specialty, cfg.skills, cfg.knowledge] += 1
        if preferred_profile is not None:
            pref_sig = (
                preferred_profile[0].strip(),
                tuple(preferred_profile[1]),
                tuple(preferred_profile[2]),
            )
            total_for_pref: Quota = 0
            saw_pref = False
            for profile in profiles:
                if (profile.specialty, profile.skills, profile.knowledge) == pref_sig:
                    saw_pref = True
                    if profile.quota == "unlimited" or total_for_pref == "unlimited":
                        total_for_pref = "unlimited"
                    else:
                        total_for_pref = int(total_for_pref) + int(profile.quota)
            if saw_pref and (
                total_for_pref == "unlimited"
                or active_counts.get(pref_sig, 0) < int(total_for_pref)
            ):
                return pref_sig
        remaining = dict(active_counts)
        for profile in profiles:
            sig = (profile.specialty, profile.skills, profile.knowledge)
            used = remaining.get(sig, 0)
            if profile.quota == "unlimited" or used < profile.quota:
                return profile.specialty, profile.skills, profile.knowledge
            remaining[sig] = used - profile.quota
        fallback = profiles[-1]
        return fallback.specialty, fallback.skills, fallback.knowledge

    async def report_harness_exhausted(self, harness_name: str, reason: str) -> bool:
        """Mark all slots on `harness_name` budget-depleted and fail over quotas to healthy harnesses."""
        norm_harness = canonical_harness_name(harness_name)
        async with self.scheduler_condition:
            newly_exhausted = norm_harness not in self.exhausted_harnesses
            self.exhausted_harnesses[norm_harness] = reason
            quotas_mutated = self.transfer_depleted_role_quotas()
            if newly_exhausted or quotas_mutated:
                self.notify_quota_state_changed()
            return all(
                self.has_healthy_role_quota(role)
                for role, rq in self.quotas.items()
                if role not in self.entry_roles and any(lim != 0 for lim in rq.values())
            )

    def _resolve_agent_exhaustion_target(
        self,
        agent: BaseAgent,
        *,
        raw_reason: str,
    ) -> tuple[CanonicalHarness, str | None, str | None, str]:
        """Resolve `(exhausted_harness, exhausted_model, runtime_model, quota_key)` for `agent`."""
        slot = self.active_agents.get(agent)
        if slot is not None:
            exhausted_harness, exhausted_model = slot[1][0], slot[1][1]
        else:
            cfg = agent.agent_runtime.agent_config
            exhausted_harness, exhausted_model = canonical_harness_name(cfg.harness), cfg.model
        runtime_model = agent.agent_runtime.model_selection()[0]
        launched_stamp = agent.agent_runtime.launched_profile_stamp
        if exhausted_harness in ISOLATED_PROFILE_HARNESSES:
            current_profile_id = (
                launched_stamp[0]
                if (
                    launched_stamp is not None
                    and launched_stamp[0]
                    and launched_stamp[0] != SIGNED_OUT_PROFILE_ID
                )
                else agent.agent_runtime.resolve_member_oauth_profile_id()
            )
        else:
            current_profile_id = "default"
        exhausted_quota_key = resolve_quota_exhaustion_key(
            exhausted_harness,
            exhausted_model,
            runtime_model=runtime_model,
            reason=raw_reason,
            profile_id=(
                current_profile_id if current_profile_id != SIGNED_OUT_PROFILE_ID else None
            ),
        )
        return (exhausted_harness, exhausted_model, runtime_model, exhausted_quota_key)

    async def try_failover_member_account_in_place(
        self,
        agent: BaseAgent,
        *,
        reason: str | None = None,
    ) -> str | None:
        """Cool the exhausted account's model-family bucket and rebind `agent` in place if another pool account is healthy.

        Called by `BaseAgent` mid-turn / turn-start quota recovery, `create_agent` startup recovery,
        and `report_quota_exhausted`. Returns the newly bound healthy `profile_id` when the same
        `(harness, model)` can continue seamlessly in place without retiring `agent` or changing its
        conversation ID, or `None` when every enabled account in the session pool is depleted for
        that model bucket.
        """
        raw_reason = (reason or "").strip()
        (
            exhausted_harness,
            exhausted_model,
            runtime_model,
            exhausted_quota_key,
        ) = self._resolve_agent_exhaustion_target(agent, raw_reason=raw_reason)
        exhausted_pair = (exhausted_harness, exhausted_model)
        target_model_check = (
            runtime_model
            or exhausted_model
            or (exhausted_quota_key if exhausted_quota_key != "*" else None)
        )
        now = time.time()
        deterministic_reset = extract_quota_reset_timestamp(raw_reason, now=now)
        launched_stamp = agent.agent_runtime.launched_profile_stamp
        if exhausted_harness in ISOLATED_PROFILE_HARNESSES:
            current_profile_id = (
                launched_stamp[0]
                if (
                    launched_stamp is not None
                    and launched_stamp[0]
                    and launched_stamp[0] != SIGNED_OUT_PROFILE_ID
                )
                else agent.agent_runtime.resolve_member_oauth_profile_id()
            )
        else:
            current_profile_id = "default"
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
        target_profile_id = backup.profile_id

        async with self.scheduler_condition:
            self.exhausted_models.discard(exhausted_pair)
            self.quota_tracked_pairs.discard(exhausted_pair)
            self.transfer_depleted_role_quotas()
            if raw_reason:
                self.exhausted_reasons[exhausted_pair] = raw_reason
            for member in (*self.active_agents, *self.dormant_agents):
                if canonical_harness_name(member.agent_runtime.harness_name) == exhausted_harness:
                    member.agent_runtime.sync_profile_reload_if_needed()
            logger.info(
                "Switched {} seat {} in place from {} to {} after quota exhaustion on {}",
                exhausted_harness,
                agent.get_full_name(),
                current_profile_id,
                target_profile_id,
                target_model_check or exhausted_harness,
            )
            self.notify_quota_state_changed()
            return target_profile_id

    async def report_quota_exhausted(
        self,
        agent: BaseAgent,
        *,
        reason: str | None = None,
    ) -> bool:
        """Fail over affected session seats onto a healthy enabled profile, or shift role slots.

        Called by `BaseWorkflow.resolve_quota_exhaustion` when `agent` hits a `429` or provider
        allowance limit. Records per-profile exhaustion in `quota_state.json`, attempts session-pool
        seat failover first (`try_failover_member_account_in_place`) without mutating global
        `active.json`, and falls back to shifting `self.quotas` onto healthy sibling model slots
        only when every enabled account in the session pool is exhausted for that model bucket.
        """
        raw_reason = (reason or "").strip()
        switched_pid = await self.try_failover_member_account_in_place(agent, reason=raw_reason)
        if switched_pid is not None:
            return self.has_healthy_role_quota(type(agent))

        (
            exhausted_harness,
            exhausted_model,
            _,
            _,
        ) = self._resolve_agent_exhaustion_target(agent, raw_reason=raw_reason)
        exhausted_pair = (exhausted_harness, exhausted_model)
        launched_stamp = agent.agent_runtime.launched_profile_stamp
        if exhausted_harness in ISOLATED_PROFILE_HARNESSES:
            current_profile_id = (
                launched_stamp[0]
                if (
                    launched_stamp is not None
                    and launched_stamp[0]
                    and launched_stamp[0] != SIGNED_OUT_PROFILE_ID
                )
                else agent.agent_runtime.resolve_member_oauth_profile_id()
            )
        else:
            current_profile_id = "default"
        session_dir = self.session_directory or agent.agent_runtime.workflow_directory
        now = time.time()

        async with self.scheduler_condition:
            newly_exhausted = exhausted_pair not in self.exhausted_models
            self.exhausted_models.add(exhausted_pair)
            if current_profile_id != SIGNED_OUT_PROFILE_ID:
                self.quota_tracked_pairs.add(exhausted_pair)
                for role_quotas in tuple(self.quotas.values()):
                    for slot_harness, slot_model, _ in tuple(role_quotas):
                        sibling_pair = (slot_harness, slot_model)
                        if (
                            slot_harness != exhausted_harness
                            or (
                                slot_model is None
                                and slot_harness not in ISOLATED_PROFILE_HARNESSES
                            )
                            or sibling_pair in self.exhausted_models
                        ):
                            continue
                        if is_profile_model_exhausted(
                            exhausted_harness, current_profile_id, slot_model, now=now
                        ) and not has_healthy_session_oauth_profile(
                            exhausted_harness,
                            session_dir,
                            model=slot_model,
                            now=now,
                        ):
                            self.exhausted_models.add(sibling_pair)
                            self.quota_tracked_pairs.add(sibling_pair)
                            if raw_reason:
                                self.exhausted_reasons.setdefault(sibling_pair, raw_reason)
                            newly_exhausted = True
            if raw_reason:
                self.exhausted_reasons[exhausted_pair] = raw_reason
            quotas_mutated = self.transfer_depleted_role_quotas()
            self.notify_quota_state_changed(quota_mutated=(newly_exhausted or quotas_mutated))
            return self.has_healthy_role_quota(type(agent))

    async def sync_exhaustion_from(
        self,
        source: "AgentScheduler",
        *,
        extra_agent: BaseAgent | None = None,
        extra_reason: str | None = None,
    ) -> bool:
        """Reconcile depleted models, harnesses, and reasons with `source` and project quotas.

        Reads immutable snapshots from `source` before acquiring `self.scheduler_condition` so
        bidirectional sync between parent and attached sidecar schedulers never deadlocks or
        mutates a set while iterating it, and clears previously-synced parent exhaustion flags
        immediately when `source` recovers after an account switch or budget update.
        """
        source_exhausted_snapshot = tuple(source.exhausted_models)
        src_models = {
            pair for pair in source_exhausted_snapshot if source.is_pair_exhausted(pair[0], pair[1])
        }
        src_tracked = set(source.quota_tracked_pairs) & src_models
        src_harnesses = dict(source.exhausted_harnesses)
        src_reasons = {
            pair: r for pair, r in tuple(source.exhausted_reasons.items()) if pair in src_models
        }
        if extra_agent is not None:
            cfg = extra_agent.agent_runtime.agent_config
            extra_pair = (canonical_harness_name(cfg.harness), cfg.model)
            if source.is_pair_exhausted(extra_pair[0], extra_pair[1]):
                src_models.add(extra_pair)
                if extra_pair in source.quota_tracked_pairs:
                    src_tracked.add(extra_pair)
            if extra_reason and extra_reason.strip():
                src_reasons[extra_pair] = extra_reason.strip()
        if (
            not src_models
            and not src_harnesses
            and not src_reasons
            and not self.has_depleted_quota_shift
            and not self.exhausted_harnesses
            and not self._synced_parent_models
            and not self._synced_parent_harnesses
        ):
            return False

        async with self.scheduler_condition:
            prior_models = set(self.exhausted_models)
            prior_harnesses = dict(self.exhausted_harnesses)
            prior_reasons = dict(self.exhausted_reasons)

            cleared_parent_models = self._synced_parent_models - src_models
            if cleared_parent_models:
                self.exhausted_models -= cleared_parent_models
                self.quota_tracked_pairs -= cleared_parent_models
                for cleared_pair in cleared_parent_models:
                    self.exhausted_reasons.pop(cleared_pair, None)
            cleared_parent_harnesses = self._synced_parent_harnesses - set(src_harnesses)
            for cleared_harness in cleared_parent_harnesses:
                self.exhausted_harnesses.pop(cleared_harness, None)

            self._synced_parent_models = set(src_models)
            self._synced_parent_harnesses = set(src_harnesses)
            self.quota_tracked_pairs.update(src_tracked)
            self.exhausted_models.update(src_models)
            self.exhausted_harnesses.update(src_harnesses)
            self.exhausted_reasons.update(src_reasons)
            quotas_mutated = self.transfer_depleted_role_quotas()
            changed = (
                self.exhausted_models != prior_models
                or self.exhausted_harnesses != prior_harnesses
                or self.exhausted_reasons != prior_reasons
                or quotas_mutated
            )
            if changed:
                self.notify_quota_state_changed()
            else:
                self.scheduler_condition.notify_all()
            return changed

    def quota_notices_snapshot(self) -> list[dict[str, object]]:
        """Summarize partial or full harness/model quota depletion and active failover targets."""
        if not self.exhausted_harnesses and not self.exhausted_models:
            return []
        exhausted_models_snap = tuple(self.exhausted_models)
        exhausted_set = set(exhausted_models_snap)
        exhausted_harnesses_snap = dict(self.exhausted_harnesses)
        exhausted_reasons_snap = dict(self.exhausted_reasons)
        if not exhausted_harnesses_snap and not exhausted_models_snap:
            return []

        def _format_fallback_slot(slot_harness: str, slot_model: str | None) -> str:
            badge = "agy" if slot_harness == "antigravity" else slot_harness
            return f"{badge}/{slot_model}" if slot_model else badge

        affected_harnesses = list(
            dict.fromkeys(
                [
                    *exhausted_harnesses_snap.keys(),
                    *(
                        h
                        for h, _ in sorted(
                            exhausted_models_snap,
                            key=lambda p: (p[0], p[1] or ""),
                        )
                    ),
                ]
            )
        )
        quotas_snap = tuple(self.quotas.items())
        declared_snap = dict(self._declared_quotas)
        companions_snap = tuple(self.companion_allocations.values())
        notices: list[dict[str, object]] = []
        for hk in affected_harnesses:
            hk_whole = hk in exhausted_harnesses_snap
            affected_role_count = 0
            any_affected_role_starved = False
            role_fallbacks: list[str] = []
            seen_fallbacks: set[str] = set()

            for role, rq in quotas_snap:
                if role in self.entry_roles:
                    continue
                declared_rq = declared_snap.get(role) or rq
                uses_exhausted_hk = any(
                    lim != 0 and s[0] == hk and (hk_whole or (s[0], s[1]) in exhausted_set)
                    for s, lim in tuple(declared_rq.items())
                )
                if not uses_exhausted_hk:
                    continue
                affected_role_count += 1
                healthy_for_role = [
                    _format_fallback_slot(s[0], s[1])
                    for s, lim in tuple(rq.items())
                    if lim != 0 and not self.is_pair_exhausted(s[0], s[1])
                ]
                if not healthy_for_role:
                    any_affected_role_starved = True
                else:
                    for lbl in healthy_for_role:
                        if lbl not in seen_fallbacks:
                            seen_fallbacks.add(lbl)
                            role_fallbacks.append(lbl)

            for comp_allocs in companions_snap:
                normalized_comp = [
                    (
                        alloc,
                        canonical_harness_name(alloc.harness)
                        if alloc.harness is not None
                        else self.default_harness,
                    )
                    for alloc in comp_allocs
                ]
                comp_uses_exhausted_hk = any(
                    alloc.quota != 0
                    and norm_h == hk
                    and (hk_whole or (norm_h, alloc.model) in exhausted_set)
                    for alloc, norm_h in normalized_comp
                )
                if not comp_uses_exhausted_hk:
                    continue
                affected_role_count += 1
                healthy_for_comp = [
                    _format_fallback_slot(norm_h, alloc.model)
                    for alloc, norm_h in normalized_comp
                    if not self.is_pair_exhausted(norm_h, alloc.model)
                ]
                if not healthy_for_comp:
                    any_affected_role_starved = True
                else:
                    for lbl in healthy_for_comp:
                        if lbl not in seen_fallbacks:
                            seen_fallbacks.add(lbl)
                            role_fallbacks.append(lbl)

            active_fallbacks = (
                role_fallbacks
                if (affected_role_count > 0 and not any_affected_role_starved)
                else []
            )
            models = sorted({m for h, m in exhausted_models_snap if h == hk and m})
            reasons = [
                *([exhausted_harnesses_snap[hk]] if hk_whole else []),
                *(r for (h, _), r in exhausted_reasons_snap.items() if h == hk and r),
            ]
            reset_hint: str | None = None
            for r_txt in reasons:
                if (parsed_hint := extract_quota_reset_hint(r_txt)) is not None:
                    reset_hint = parsed_hint
                    break
            notices.append(
                {
                    "harness": hk,
                    "whole_harness": hk_whole,
                    "models": models,
                    "reset_hint": reset_hint,
                    "active_fallbacks": active_fallbacks,
                    "reason": reasons[0] if reasons else "",
                }
            )
        return notices

    # ------------------------------------------------------------------
    # Capacity planning and idle workgroup retirement selection
    # ------------------------------------------------------------------

    def has_configured_role_family(self, role: type[BaseAgent], family: str) -> bool:
        """Return whether `role`'s declared quotas include any nonzero allocation in `family`."""
        base_role_quotas = (
            self._declared_quotas[role]
            if role in self._declared_quotas
            else self.quotas.get(role, {})
        )
        return any(
            (limit == "unlimited" or limit > 0)
            and (
                (settings[0] == "pi" and settings[1] is None)
                or infer_model_family(settings[0], settings[1]) == family
            )
            for settings, limit in tuple(base_role_quotas.items())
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
            and (limit == "unlimited" or limit > 0)
            and (
                required_family is None
                or infer_model_family(settings[0], settings[1]) == required_family
            )
            for settings, limit in tuple(self.quotas.get(role, {}).items())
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

    def has_healthy_cross_family_slot(
        self,
        role: type[BaseAgent],
        excluded_family: str,
    ) -> bool:
        """Return whether `role` has any non-exhausted cross-family slot (including borrowable `Checker` donors)."""
        if not self.has_healthy_role_quota(role):
            return False
        allow_zero_donor = role.role_name == "Checker"
        return any(
            not self.is_pair_exhausted(settings[0], settings[1])
            and (allow_zero_donor or limit == "unlimited" or int(limit) > 0)
            and infer_model_family(settings[0], settings[1]) != excluded_family
            for settings, limit in tuple(self.quotas.get(role, {}).items())
        )

    def can_borrow_zero_quota_checker_donor(
        self,
        role: type[BaseAgent],
        settings: ModelSettings,
        *,
        occupied: Counter[Slot],
        excluded_family: str | None = None,
        include_existing_occupancy: bool = False,
    ) -> bool:
        """Return whether a `limit == 0` `Checker` donor belongs to an unallocated cross-family model."""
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
            and (lim == "unlimited" or int(lim) > 0)
            and infer_model_family(s[0], s[1]) == slot_family
            for s, lim in tuple(self.quotas.get(role, {}).items())
        )

    def has_free_cross_family_slot(
        self,
        role: type[BaseAgent],
        excluded_family: str,
    ) -> bool:
        """Return whether `role` can launch one more cross-family agent right now within role capacity."""
        if not self.has_healthy_role_quota(role):
            return False
        occupied = Counter(self.active_agents.values())
        role_cap = self.max_role_slots(role)
        role_occupied = sum(count for (r, _), count in occupied.items() if r is role)
        if role_cap is not None and role_occupied >= role_cap:
            return False
        for settings, limit in tuple(self.quotas.get(role, {}).items()):
            if self.is_pair_exhausted(settings[0], settings[1]):
                continue
            if infer_model_family(settings[0], settings[1]) == excluded_family:
                continue
            if limit == 0:
                if self.can_borrow_zero_quota_checker_donor(
                    role,
                    settings,
                    occupied=occupied,
                    excluded_family=excluded_family,
                ):
                    return True
                continue
            slot_cap = self.max_role_slots(role, limit, settings=settings)
            if slot_cap is None or occupied[role, settings] < slot_cap:
                return True
        return False

    def _is_valid_borrowed_checker_slot(
        self,
        role: type[BaseAgent],
        settings: ModelSettings,
        *,
        occupied: Counter[Slot],
    ) -> bool:
        """Return whether an active `limit == 0` `Checker` seat fits cleanly inside `max_role_slots(role)`."""
        return self.can_borrow_zero_quota_checker_donor(
            role,
            settings,
            occupied=occupied,
            include_existing_occupancy=True,
        )

    def is_role_elastic(self, role: type[BaseAgent]) -> bool:
        """Return whether `role` has any healthy allocation expanding above its base `quota`."""
        role_quotas = tuple(self.quotas.get(role, {}).items())
        has_slot_caps = any((role, s) in self.slot_max_capacities for s, _ in role_quotas)
        if has_slot_caps:
            for settings, limit in role_quotas:
                if self.is_pair_exhausted(settings[0], settings[1]) or limit == 0:
                    continue
                cap = self.slot_max_capacities.get((role, settings), limit)
                if cap != "unlimited" and limit != "unlimited" and int(cap) > int(limit):
                    return True
            return False
        if role in self.role_elastic_slots:
            return self.role_elastic_slots[role]
        if self.team_elastic_slots is not None:
            return self.team_elastic_slots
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
            if (role, settings) in self.slot_max_capacities:
                cap_val = self.slot_max_capacities[role, settings]
                return None if cap_val == "unlimited" else max(0, int(cap_val))
            quota_val = (
                self.quotas.get(role, {}).get(settings, 0) if base_quota is None else base_quota
            )
            if quota_val == "unlimited":
                return None
            return (
                max(0, int(quota_val) * 2) if self.is_role_elastic(role) else max(0, int(quota_val))
            )
        if base_quota is None:
            role_quotas = tuple(self.quotas.get(role, {}).items())
            if any((role, s) in self.slot_max_capacities for s, _ in role_quotas):
                total_cap = 0
                for slot_settings, limit in role_quotas:
                    if self.is_pair_exhausted(slot_settings[0], slot_settings[1]):
                        continue
                    slot_cap = self.slot_max_capacities.get((role, slot_settings), limit)
                    if slot_cap == "unlimited":
                        return None
                    total_cap += max(0, int(slot_cap))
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
            for settings, limit in tuple(self.quotas[member_role].items()):
                if self.is_pair_exhausted(settings[0], settings[1]):
                    continue
                if limit == "unlimited":
                    break
                total += limit
            else:
                limits.append(total // count)
        return min(limits) if limits else "unlimited"

    def can_reuse_workgroup(self, workgroup: "Workgroup") -> bool:
        """Return whether every member in `workgroup` still fits within current model quotas."""
        return self.select_workgroup_to_retire([workgroup]) is None

    def is_agent_over_quota(self, agent: BaseAgent) -> bool:
        """Return whether `agent` occupies a zeroed, over-allocated, or replaceable depleted slot."""
        if agent.state == AgentState.PAUSED or agent.state.is_terminal:
            return False
        slot = self.active_agents.get(agent) or self.dormant_agents.get(agent)
        if slot is None:
            return True
        role, settings = slot
        if role in self.entry_roles:
            return False
        limit = self.quotas.get(role, {}).get(settings, 0)
        if self.is_pair_exhausted(settings[0], settings[1]):
            return limit == 0 or self.has_healthy_role_quota(role)
        if agent.state == AgentState.QUOTA_EXHAUSTED:
            return False
        slot_cap = self.max_role_slots(role, limit, settings=settings)
        if slot_cap is None:
            return False
        occupied = Counter(self.active_agents.values())
        if limit == 0 and self._is_valid_borrowed_checker_slot(role, settings, occupied=occupied):
            return False
        role_cap = self.max_role_slots(role)
        if (
            role_cap is not None
            and sum(c for (r, _), c in occupied.items() if r is role) > role_cap
        ):
            return True
        if slot_cap <= 0:
            return True
        return occupied[slot] > slot_cap

    def is_agent_model_removed_or_exhausted(self, agent: BaseAgent) -> bool:
        """Return `True` only when `agent`'s bound `(harness, model, effort)` was removed or exhausted.

        Used by graceful-draining pool drivers (`ExplorerPoolDriver`, `ExperimentLeaseTable`) to
        distinguish a downward headcount shrink on the same healthy model (where bound in-flight
        nodes and active leases must finish with intact KV context) from an actual backend/model
        swap or quota depletion that requires rotation onto a replacement model.
        """
        if agent.state == AgentState.PAUSED or agent.state.is_terminal:
            return False
        slot = self.active_agents.get(agent) or self.dormant_agents.get(agent)
        if slot is None:
            return True
        role, settings = slot
        if role in self.entry_roles:
            return False
        limit = self.quotas.get(role, {}).get(settings, 0)
        if self.is_pair_exhausted(settings[0], settings[1]):
            return limit == 0 or self.has_healthy_role_quota(role)
        if agent.state == AgentState.QUOTA_EXHAUSTED:
            return False
        slot_cap = self.max_role_slots(role, limit, settings=settings)
        if slot_cap is None:
            return False
        occupied = Counter(self.active_agents.values())
        if limit == 0 and self._is_valid_borrowed_checker_slot(role, settings, occupied=occupied):
            return False
        return slot_cap <= 0

    def select_workgroup_to_retire(
        self,
        idle_groups: Sequence["Workgroup"],
        *,
        capacity: int | None = None,
    ) -> "Workgroup | None":
        """Choose one idle workgroup to retire when failed, over model quota, or above `capacity`.

        Scores groups by how many over-quota slots they free so retiring a single
        `Explorer` + `Checker` pair can satisfy simultaneous cuts to both roles.
        """
        occupied = Counter(self.active_agents.values())
        over_quota: set[Slot] = set()
        for slot, count in occupied.items():
            role, settings = slot
            limit: Quota = (
                0
                if self.is_pair_exhausted(settings[0], settings[1])
                else self.quotas.get(role, {}).get(settings, 0)
            )
            if limit == 0 and self._is_valid_borrowed_checker_slot(
                role, settings, occupied=occupied
            ):
                continue
            slot_cap = self.max_role_slots(role, limit, settings=settings)
            role_cap = self.max_role_slots(role)
            role_occupied = sum(c for (r, _), c in occupied.items() if r is role)
            if (slot_cap is not None and count > slot_cap) or (
                role_cap is not None and role_occupied > role_cap
            ):
                over_quota.add(slot)

        retiring = idle_groups[-1] if capacity is not None and len(idle_groups) > capacity else None
        most_released = 0
        for group in reversed(idle_groups):
            excess = 0
            for member in tuple(group.agents.values()):
                if member.state == AgentState.FAILED:
                    return group
                slot = self.active_agents.get(member)
                if slot is None or slot in over_quota:
                    excess += 1
            if excess > most_released:
                retiring, most_released = group, excess
        return retiring

    @staticmethod
    def _resolve_request_saved_name(
        *,
        role: type[BaseAgent],
        workgroup: "Workgroup",
        explicit_saved_name: str | None,
        allow_role_saved_fallback: bool,
    ) -> str | None:
        """Resolve the saved seat name `request` would bind under current `workgroup` occupancy."""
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
        """Resolve saved-harness affinity for the actual seat `request` will claim under the lock."""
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

    def select_next_agent_to_start(self) -> tuple[AgentCreationRequest, ModelSettings] | None:
        """Return the earliest waiting request whose role/harness/model/effort slot has capacity.

        Ranks eligible free slots by cross-family diversity (`request.preferred_exclude_family`)
        first so deliberate cross-family `Checker` rotation wins over same-family saved-harness
        affinity, then saved-harness affinity (`preferred_harnesses`), then lowest occupancy ratio
        (`occupied / limit`) so multi-model role allocations actively interleave across parallel
        Explorers and Checkers instead of piling onto the first configured slot.
        """
        occupied = Counter(self.active_agents.values())
        for request in self.waiting_requests:
            if request.allow_over_quota and not self.has_healthy_role_quota(
                request.role,
                required_family=request.required_family,
            ):
                continue
            role_quotas = self.quotas.get(request.role, {})
            role_cap = self.max_role_slots(request.role)
            role_occupied = sum(count for (r, _), count in occupied.items() if r is request.role)
            pref_harnesses = self._effective_preferred_harnesses(request)
            pref_rank = {h: idx for idx, h in enumerate(pref_harnesses)}
            pref_settings = request.preferred_settings
            pref_family = (
                infer_model_family(pref_settings[0], pref_settings[1])
                if pref_settings is not None
                else None
            )
            pin_to_healthy_preferred = (
                pref_settings is not None
                and request.preferred_exclude_family is None
                and role_quotas.get(pref_settings, 0) != 0
                and not self.is_pair_exhausted(pref_settings[0], pref_settings[1])
            )
            best_settings: ModelSettings | None = None
            best_key: tuple[int, int, int, int, float, int, int] | None = None
            for slot_idx, (settings, limit) in enumerate(tuple(role_quotas.items())):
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
                slot_cap = self.max_role_slots(request.role, limit, settings=settings)
                can_borrow_cross_family = (
                    limit == 0
                    and request.preferred_exclude_family is not None
                    and self.can_borrow_zero_quota_checker_donor(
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


def infer_model_family(harness: str, model: str | None) -> str:
    """Classify `(harness, model)` into a coarse provider/architecture family for cross-model review."""
    slug = (model or "").strip().lower()
    if "/" in slug:
        slug = slug.rpartition("/")[2]
    if slug.startswith(("gpt-", "o1", "o3", "o4", "codex")):
        return "openai"
    if slug.startswith("claude"):
        return "anthropic"
    if slug.startswith(("gemini", "gemma")):
        return "google"
    if slug.startswith("qwen"):
        return "qwen"
    if slug.startswith("deepseek"):
        return "deepseek"
    if slug.startswith(("kimi", "moonshot")):
        return "moonshot"
    if slug.startswith(("glm", "chatglm")):
        return "zhipu"
    if slug.startswith("llama"):
        return "meta"
    norm = "antigravity" if harness == "agy" else harness.strip().lower()
    return {
        "codex": "openai",
        "claude": "anthropic",
        "antigravity": "google",
    }.get(norm, norm or "unknown")
