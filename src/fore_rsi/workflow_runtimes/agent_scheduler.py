# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role, model, and reasoning-effort slot scheduler for workflow agents."""

import asyncio
from collections import Counter, deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, NonNegativeInt

from fore_rsi.config import AgentConfig, ReasoningEffort
from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent
from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from fore_rsi.agent_runtimes.base_runtime import AgentRuntime, RuntimeForkSource
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
    from fore_rsi.workflow_runtimes.workgroup import Workgroup


type Quota = int | Literal["unlimited"]
type ModelSettings = tuple[str | None, ReasoningEffort | None]
type Slot = tuple[type[BaseAgent], ModelSettings]


class AgentAllocation(BaseModel):
    """Declared model, reasoning effort, and concurrency quota for one agent role."""

    model: RequiredText
    effort: ReasoningEffort
    quota: NonNegativeInt | Literal["unlimited"]


@dataclass(eq=False)
class AgentCreationRequest:
    """Pending request to launch an agent of `role`, optionally pinned to `settings`."""

    role: type[BaseAgent]
    settings: ModelSettings | None


class AgentScheduler:
    """Admit agent startups against configured role, model, and effort quotas.

    Workflows query `max_concurrent_workgroups` to plan concurrency, update quotas
    atomically via `role_quota_update`, and launch agents through `create_agent`.

    Slot lifecycle:
        create_agent() --> enqueue AgentCreationRequest --> wait under scheduler_condition
                       --> reserve (role, (model, effort)) slot --> release condition lock
                       --> start native AgentRuntime
                           +-- startup succeeds --> slot held until close
                           +-- startup fails    --> mark FAILED & release slot immediately
    """

    def __init__(
        self,
        role_classes: Mapping[str, type[BaseAgent]] | None = None,
    ) -> None:
        """Initialize each registered role with a default quota of 1 native-model slot."""
        self.role_classes = dict(role_classes or {})
        self.agent_name_counters: Counter[str] = Counter()
        self.quotas: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {
            role: {(None, None): 1} for role in self.role_classes.values()
        }
        self.quota_changed = asyncio.Event()
        self.on_capacity_change: Callable[[], None] | None = None
        self.waiting_requests: deque[AgentCreationRequest] = deque()
        self.active_agents: dict[BaseAgent, Slot] = {}
        self.scheduler_condition = asyncio.Condition()

    async def create_agent[AgentT: BaseAgent](
        self,
        *,
        agent_class: type[AgentT],
        workgroup: "Workgroup",
        agent_config: AgentConfig | None = None,
        fork_source: "AgentRuntime | RuntimeForkSource | None" = None,
        workflow: "BaseWorkflow",
        workspace_id: str,
        is_entry_agent: bool,
        focus_pane: bool | None = None,
        initial_state: AgentState | None = None,
    ) -> AgentT:
        """Reserve an eligible role slot, construct the agent, and start its native runtime.

        Called by `BaseWorkflow.start_entry_agent` and `Workgroup.start_members`. Reuses any
        `saved_agent_names` recorded on `workgroup` so resumed sessions attach to their exact
        prior conversations rather than allocating duplicate member names.
        """
        requested_settings = (
            (agent_config.model, agent_config.effort) if agent_config is not None else None
        )
        request = AgentCreationRequest(agent_class, requested_settings)

        # Stage 1: wait for an available quota slot and reserve it atomically under the condition lock.
        async with self.scheduler_condition:
            if agent_class not in self.quotas:
                raise ValueError(
                    f"Agent role {agent_class.role_name!r} is not registered in workflow agent_roles."
                )
            if is_entry_agent:
                existing_settings, existing_quota = next(
                    iter(self.quotas[agent_class].items()), ((None, None), 1)
                )
                entry_quota: Quota = (
                    "unlimited" if existing_quota == "unlimited" else max(1, existing_quota)
                )
                effective_settings: ModelSettings = (
                    requested_settings[0]
                    if requested_settings is not None and requested_settings[0] is not None
                    else existing_settings[0],
                    requested_settings[1]
                    if requested_settings is not None and requested_settings[1] is not None
                    else existing_settings[1],
                )
                request.settings = effective_settings
                current_limit = self.quotas[agent_class].get(effective_settings)
                if current_limit is None or (current_limit != "unlimited" and current_limit < 1):
                    self.quotas[agent_class] = {effective_settings: entry_quota}
            elif (
                agent_config is not None
                and requested_settings is not None
                and requested_settings not in self.quotas[agent_class]
                and (None, None) in self.quotas[agent_class]
            ):
                self.quotas[agent_class] = {requested_settings: self.quotas[agent_class][None, None]}

            self.waiting_requests.append(request)
            try:
                while (
                    (selected := self.select_next_agent_to_start()) is None
                    or selected[0] is not request
                ):
                    await self.scheduler_condition.wait()
                _, settings = selected
                model, effort = settings
                config = replace(
                    agent_config or workflow.default_agent_config,
                    model=model,
                    effort=effort,
                )
                role_prefix = agent_class.role_name.lower()
                saved_name = workgroup.saved_agent_names.get(agent_class.role_name)
                if saved_name is not None:
                    agent_name = saved_name
                    suffix = saved_name.removeprefix(f"{role_prefix}-")
                    if suffix.isdecimal():
                        self.agent_name_counters[role_prefix] = max(
                            self.agent_name_counters[role_prefix], int(suffix)
                        )
                else:
                    self.agent_name_counters[role_prefix] += 1
                    agent_name = f"{role_prefix}-{self.agent_name_counters[role_prefix]}"
                    workgroup.saved_agent_names[agent_class.role_name] = agent_name
                agent = agent_class(agent_name, workgroup, config, workflow=workflow)
                if initial_state is not None:
                    agent.state = initial_state
                workgroup.agents[agent_name] = agent
                self.active_agents[agent] = (agent_class, settings)
            finally:
                self.waiting_requests.remove(request)
                self.scheduler_condition.notify_all()

        # Stage 2: launch the native pane outside the lock while holding the slot reservation.
        try:
            if self.on_capacity_change is not None:
                self.on_capacity_change()
            effective_fork = (
                None if agent.agent_runtime.has_saved_conversation() else fork_source
            )
            await agent.agent_runtime.start(
                workspace_id,
                initial_state=agent.state.value,
                is_entry=is_entry_agent,
                focus_pane=focus_pane,
                system_prompt=agent.system_prompt,
                fork_source=effective_fork,
            )
        except BaseException:
            workgroup.agents.pop(agent_name, None)
            try:
                await agent.set_state(AgentState.FAILED)
            finally:
                await self.release(agent)
            raise

        return agent

    async def release(self, agent: BaseAgent) -> bool:
        """Release `agent`'s reserved slot and wake any queued `create_agent` requests."""
        async with self.scheduler_condition:
            if agent not in self.active_agents:
                return False
            del self.active_agents[agent]
            self.scheduler_condition.notify_all()
            if self.on_capacity_change is not None:
                self.on_capacity_change()
            return True

    @asynccontextmanager
    async def role_quota_update(
        self,
        role_allocations: Mapping[str, Sequence[AgentAllocation]],
    ) -> AsyncIterator[None]:
        """Validate `role_allocations` before the caller commits, then publish new quotas.

        Used as an async context manager around `Task.publish_task` in `submit_task` so
        invalid role names fail before writing a task revision, and quota updates only
        take effect once task validation succeeds. Running agents finish their turns on
        their existing reservations; idle over-quota groups are retired at turn boundaries.
        """
        for role_name in role_allocations:
            if role_name not in self.role_classes:
                available = ", ".join(sorted(self.role_classes))
                raise ValueError(
                    f"Unknown agent role {role_name!r}. Available roles: {available}."
                )

        updated: dict[type[BaseAgent], dict[ModelSettings, Quota]] = {}
        for name, role in self.role_classes.items():
            updated[role] = {
                (allocation.model, allocation.effort): allocation.quota
                for allocation in role_allocations.get(name, ())
            } or {(None, None): 1}

        async with self.scheduler_condition:
            yield
            if self.quotas != updated:
                self.quota_changed.set()
                self.quota_changed = asyncio.Event()
                self.scheduler_condition.notify_all()
            self.quotas = updated
            if self.on_capacity_change is not None:
                self.on_capacity_change()

    # ------------------------------------------------------------------
    # Capacity planning and idle workgroup retirement selection
    # ------------------------------------------------------------------

    def max_concurrent_workgroups(self, roles: Sequence[type[BaseAgent]]) -> Quota:
        """Return how many workgroups with member composition `roles` fit within current quotas."""
        limits: list[int] = []
        for member_role, count in Counter(roles).items():
            total = 0
            for limit in self.quotas[member_role].values():
                if limit == "unlimited":
                    break
                total += limit
            else:
                limits.append(total // count)
        return min(limits) if limits else "unlimited"

    def can_reuse_workgroup(self, workgroup: "Workgroup") -> bool:
        """Return whether every member in `workgroup` still fits within current model quotas."""
        return self.select_workgroup_to_retire([workgroup]) is None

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
            limit = self.quotas[role].get(settings, 0)
            if limit != "unlimited" and count > limit:
                over_quota.add(slot)

        retiring = idle_groups[-1] if capacity is not None and len(idle_groups) > capacity else None
        most_released = 0
        for group in reversed(idle_groups):
            excess = 0
            for member in group.agents.values():
                if member.state == AgentState.FAILED:
                    return group
                slot = self.active_agents.get(member)
                if slot is None or slot in over_quota:
                    excess += 1
            if excess > most_released:
                retiring, most_released = group, excess
        return retiring

    def select_next_agent_to_start(self) -> tuple[AgentCreationRequest, ModelSettings] | None:
        """Return the earliest waiting request whose role/model/effort slot has free capacity."""
        occupied = Counter(self.active_agents.values())
        for request in self.waiting_requests:
            for settings, limit in self.quotas[request.role].items():
                if request.settings is not None and request.settings != settings:
                    continue
                if limit == "unlimited" or occupied[request.role, settings] < limit:
                    return request, settings
        return None
