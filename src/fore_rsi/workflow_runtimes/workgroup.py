# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workgroup containers that manage collaborating agent sessions within a workflow."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack
from typing import TYPE_CHECKING

from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent, ForkSnapshot

if TYPE_CHECKING:
    from pathlib import Path

    from fore_rsi.workflow_runtimes.agent_scheduler import SchedulerForkSource
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow


type PerRoleForkSources = Mapping[type[BaseAgent], Mapping[str, ForkSnapshot]]
type WorkgroupForkSource = (
    BaseAgent | ForkSnapshot | Mapping[str, ForkSnapshot] | PerRoleForkSources | None
)


class Workgroup:
    """Own the collaborating agent instances belonging to one logical workgroup.

    When `fork_source` is set (to a `ForkSnapshot`, a per-harness `Mapping[str, ForkSnapshot]`,
    a per-role `Mapping[type[BaseAgent], Mapping[str, ForkSnapshot]]`, or a closed `BaseAgent`),
    starting a member of the matching role and harness forks its native conversation from that
    snapshot; other roles or harnesses open fresh conversations.
    """

    def __init__(
        self,
        workgroup_name: str,
        *,
        fork_source: WorkgroupForkSource = None,
        saved_agent_names: Mapping[str, str] | None = None,
    ) -> None:
        """Bind `workgroup_name`, optional `fork_source`, and saved resume member names."""
        self.workgroup_name = workgroup_name
        self.fork_source = fork_source
        self.saved_agent_names: dict[str, str] = dict(saved_agent_names or {})
        self.agents: dict[str, BaseAgent] = {}
        self.retired_records: dict[str, tuple[Path, ...]] = {}

    def member[AgentT: BaseAgent](self, role: type[AgentT]) -> AgentT:
        """Return the active member of `role` in a workgroup with one instance per role."""
        (member,) = (agent for agent in self.agents.values() if isinstance(agent, role))
        return member

    async def start_members(
        self,
        workflow: BaseWorkflow,
        agents: Sequence[type[BaseAgent]],
        *,
        workspace_id: str,
    ) -> None:
        """Launch `agents` concurrently via `AgentScheduler`, rolling back this batch on failure.

        Startup flow:
            spawn create_agent task per role --> all ready: keep members in self.agents
                                             +-> error/cancel: discard_member on started batch --> raise
        """
        starts: list[asyncio.Task[BaseAgent]] = []
        try:
            async with asyncio.TaskGroup() as startup:
                for role in agents:
                    fork_runtime = self.resolve_role_fork_source(role)
                    task = startup.create_task(
                        workflow.agent_scheduler.create_agent(
                            agent_class=role,
                            workgroup=self,
                            fork_source=fork_runtime,
                            workflow=workflow,
                            workspace_id=workspace_id,
                            is_entry_agent=False,
                        )
                    )
                    starts.append(task)
            for task in starts:
                task.result()
        except BaseException:
            async with AsyncExitStack() as cleanup:
                for task in starts:
                    if not task.cancelled() and task.exception() is None:
                        cleanup.push_async_callback(self.discard_member, task.result())
            raise

    def has_active_members(self, roles: Sequence[type[BaseAgent]] = ()) -> bool:
        """Return whether every required role (or existing member) is live and non-dormant."""
        if roles:
            return all(
                any(
                    isinstance(agent, role)
                    and agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                    for agent in self.agents.values()
                )
                for role in roles
            )
        return bool(self.agents) and all(
            agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            for agent in self.agents.values()
        )

    async def park_members(self) -> None:
        """Park all live members into `RETIRED` dormancy without closing their terminal panes."""
        live = [
            agent
            for agent in self.agents.values()
            if agent.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if not live:
            return
        await asyncio.gather(*(agent.park_in_place() for agent in live))

    async def reactivate_members(self, workflow: BaseWorkflow) -> bool:
        """Reactivate dormant `RETIRED` members in place, discarding only failed or quota-ineligible ones."""
        await self.discard_failed_members()
        for agent in tuple(self.agents.values()):
            if (
                agent.state == AgentState.RETIRED
                and not await workflow.agent_scheduler.reactivate_agent(agent)
            ):
                await self.discard_member(agent)
        return self.has_active_members()

    async def close_members(self) -> None:
        """Close all active members concurrently and retain their transcript paths."""
        members = tuple(self.agents.values())
        if not members:
            return
        results = await asyncio.gather(
            *(self.discard_member(agent) for agent in members),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def discard_member(self, agent: BaseAgent) -> None:
        """Close `agent`, archive its conversation transcript paths, and remove it from `self.agents`."""
        prior_files = agent.agent_runtime.conversation_files()
        try:
            await agent.close()
        finally:
            key = agent.get_full_name()
            current_files = agent.agent_runtime.conversation_files() or prior_files
            self.retired_records[key] = tuple(
                dict.fromkeys((*self.retired_records.get(key, ()), *current_files))
            )
            self.agents.pop(agent.agent_name, None)

    async def discard_failed_members(self) -> list[BaseAgent]:
        """Close and remove any `FAILED` members, clearing their `saved_agent_names` for fresh replacement."""
        failed = [
            agent for agent in self.agents.values() if agent.state == AgentState.FAILED
        ]
        if not failed:
            return []
        for agent in failed:
            if self.saved_agent_names.get(agent.role_name) == agent.agent_name:
                self.saved_agent_names.pop(agent.role_name, None)
        results = await asyncio.gather(
            *(self.discard_member(agent) for agent in failed),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return failed

    def resolve_role_fork_source(self, role: type[BaseAgent]) -> SchedulerForkSource:
        """Select the fork source matching `role` from `self.fork_source`."""
        source = self.fork_source
        if isinstance(source, Mapping):
            if any(isinstance(key, type) and issubclass(key, BaseAgent) for key in source):
                if role in source:
                    return source[role]  # type: ignore[index, return-value]
                for role_key, role_sources in source.items():
                    if isinstance(role_key, type) and issubclass(role, role_key):
                        return role_sources  # type: ignore[return-value]
                return None
            return source  # type: ignore[return-value]
        if isinstance(source, ForkSnapshot):
            return source.runtime_source if issubclass(role, source.role) else None
        if isinstance(source, role):
            return source.agent_runtime
        return None


class Workgroups(Mapping[str, Workgroup]):
    """Registry of named workgroups owned by a `BaseWorkflow` instance."""

    def __init__(self, workflow: BaseWorkflow) -> None:
        """Create the workflow's `global` workgroup before any agents launch."""
        self.workflow = workflow
        self.workgroup_sequence = 0
        self.global_workgroup = Workgroup(workflow.config.GLOBAL_WORKGROUP_NAME)
        self.workgroups_by_name = {self.global_workgroup.workgroup_name: self.global_workgroup}

    def __getitem__(self, workgroup_name: str) -> Workgroup:
        return self.workgroups_by_name[workgroup_name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.workgroups_by_name)

    def __len__(self) -> int:
        return len(self.workgroups_by_name)

    async def create(
        self,
        *,
        workspace_id: str,
        workgroup_name: str | None = None,
        agents: Sequence[type[BaseAgent]] = (),
        fork_source: WorkgroupForkSource = None,
        saved_agent_names: Mapping[str, str] | None = None,
    ) -> Workgroup:
        """Register a new `Workgroup` (`workgroup-N` by default) and start any requested `agents`."""
        if workgroup_name is None:
            while True:
                self.workgroup_sequence += 1
                workgroup_name = f"workgroup-{self.workgroup_sequence}"
                if workgroup_name not in self.workgroups_by_name:
                    break
        elif workgroup_name in self.workgroups_by_name:
            raise ValueError(f"Workgroup {workgroup_name!r} already exists in this workflow.")

        workgroup = Workgroup(
            workgroup_name,
            fork_source=fork_source,
            saved_agent_names=saved_agent_names,
        )
        self.workgroups_by_name[workgroup_name] = workgroup
        if agents:
            try:
                await workgroup.start_members(self.workflow, agents, workspace_id=workspace_id)
            except BaseException:
                # Keep the group registered if any member failed to close so workflow teardown retries it.
                if not workgroup.agents:
                    del self.workgroups_by_name[workgroup_name]
                raise
        return workgroup
