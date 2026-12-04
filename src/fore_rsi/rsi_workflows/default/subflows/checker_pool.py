# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared elastic Checker pool decoupling Explorer concurrency from on-demand cross-model reviews.

`CheckerPool` manages resident `CheckerAgent` instances inside the `checkers` workgroup:
  - Spawns Checkers lazily on demand up to `AgentScheduler`'s configured `Checker` quota rather
    than pinning one idle Checker to every `workgroup-1..N`.
  - Prefers Checkers from a different model family (`infer_model_family`) than the submitting
    Explorer whenever heterogeneous Checker allocations are configured, reducing correlated
    same-model blind spots.
  - Resets each Checker's conversation to a clean zero-context state between reviews once archived
    multi-transcript usage accounting is active (`SUPPORTS_ARCHIVED_MEMBER_USAGE`), preventing
    cross-branch context accumulation while preserving strictly monotonic token/cost totals.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

import fore_rsi.agent_runtimes.usage as usage_module
from fore_rsi.agent_runtimes import canonical_harness_name
from fore_rsi.workflow_runtimes.agent_scheduler import Quota, infer_model_family
from fore_rsi.workflow_runtimes.base_agent import AgentState
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.checker import CheckerAgent
from ..agents.explorer import ExplorerAgent

if TYPE_CHECKING:
    from ..checkpoint import DefaultWorkflowCheckpoint
    from ..workflow import DefaultWorkflow

__all__ = ["CHECKERS_WORKGROUP_NAME", "CheckerPool"]

CHECKERS_WORKGROUP_NAME = "checkers"


class CheckerPool:
    """Manage on-demand `CheckerAgent` leases, cross-family pairing, and post-review resets.

    Lease lifecycle:
        `async with checker_pool.lease(explorer, item_id=...) as checker:`
            --> `reconcile_idle_members()` (discard failed / over-quota idle Checkers)
            --> prefer idle Checker with `family != explorer_family`
                +-- none & spare Checker quota --> spawn new `CheckerAgent(preferred_exclude_family=...)`
                +-- any idle Checker free      --> reuse immediately
                +-- pool at quota & all busy   --> wait on `condition` until a peer finishes
            --> stamp `checker_name` on `item_id` (when registered) --> yield `checker`
            --> `finally`: discard on `FAILED`, else reset conversation (when supported) & wake waiters
    """

    def __init__(self, workflow: DefaultWorkflow, workspace_id: str) -> None:
        """Initialize an empty shared Checker pool bound to `workflow` and `workspace_id`."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.workgroup: Workgroup | None = None
        self.members: list[CheckerAgent] = []
        self.busy: set[CheckerAgent] = set()
        self.saved_checker_names: list[str] = []
        self.starting_count = 0
        self.condition = asyncio.Condition()

    @asynccontextmanager
    async def lease(
        self,
        explorer: ExplorerAgent,
        *,
        item_id: str | None = None,
    ) -> AsyncIterator[CheckerAgent]:
        """Acquire a healthy `CheckerAgent` for one review step and release/reset it on exit."""
        paired = next(
            (
                agent
                for agent in explorer.workgroup.agents.values()
                if isinstance(agent, CheckerAgent)
                and agent.state not in (AgentState.RETIRED, AgentState.FAILED)
            ),
            None,
        )
        if paired is not None:
            if item_id is not None:
                self.bind_item_checker(item_id, paired.agent_name)
            yield paired
            return

        exp_cfg = explorer.agent_runtime.agent_config
        exp_model = explorer.agent_runtime.model_selection()[0] or exp_cfg.model
        explorer_family = infer_model_family(exp_cfg.harness, exp_model)
        checker = await self.acquire_checker(explorer_family)
        if item_id is not None:
            self.bind_item_checker(item_id, checker.agent_name)
        try:
            yield checker
        finally:
            await self.release_checker(checker)

    async def acquire_checker(self, explorer_family: str) -> CheckerAgent:
        """Select a free cross-family Checker, spawn one within quota, or wait for the next release."""
        scheduler = self.workflow.agent_scheduler
        while True:
            await self.reconcile_idle_members()
            async with self.condition:
                idle = [
                    member
                    for member in self.members
                    if member not in self.busy
                    and member.state not in (AgentState.RETIRED, AgentState.FAILED)
                ]
                cross_family_idle = [
                    member
                    for member in idle
                    if infer_model_family(
                        member.agent_runtime.agent_config.harness,
                        member.agent_runtime.model_selection()[0]
                        or member.agent_runtime.agent_config.model,
                    )
                    != explorer_family
                ]
                if cross_family_idle:
                    chosen = cross_family_idle[0]
                    self.busy.add(chosen)
                    return chosen

                quota = self.checker_quota()
                total_committed = len(self.members) + self.starting_count
                can_grow = quota == "unlimited" or total_committed < quota
                if can_grow and (not idle or self.has_cross_family_slot(explorer_family)):
                    self.starting_count += 1
                    saved_name = self.pop_saved_checker_name()
                    should_spawn = True
                elif idle:
                    chosen = idle[0]
                    self.busy.add(chosen)
                    return chosen
                elif can_grow:
                    self.starting_count += 1
                    saved_name = self.pop_saved_checker_name()
                    should_spawn = True
                else:
                    should_spawn = False
                    saved_name = None

                if not should_spawn:
                    if self.workflow.task.should_stop or self.workflow.shutting_down:
                        raise asyncio.CancelledError
                    quota_event = scheduler.quota_changed
                    wait_task = asyncio.create_task(self.condition.wait())
                    quota_task = asyncio.create_task(quota_event.wait())
                    try:
                        await asyncio.wait(
                            (wait_task, quota_task),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for pending in (wait_task, quota_task):
                            if not pending.done():
                                pending.cancel()
                        await asyncio.gather(wait_task, quota_task, return_exceptions=True)
                    continue

            # Spawn the new Checker outside `self.condition` so concurrent reviews do not serialize on startup.
            try:
                group = self.ensure_workgroup()
                spawned = await scheduler.create_agent(
                    agent_class=CheckerAgent,
                    workgroup=group,
                    workflow=self.workflow,
                    workspace_id=self.workspace_id,
                    is_entry_agent=False,
                    saved_agent_name=saved_name,
                    preferred_exclude_family=explorer_family,
                )
            except BaseException:
                async with self.condition:
                    self.starting_count = max(0, self.starting_count - 1)
                    if saved_name is not None and saved_name not in self.saved_checker_names:
                        self.saved_checker_names.insert(0, saved_name)
                    self.condition.notify_all()
                raise

            async with self.condition:
                group.saved_agent_names.pop(CheckerAgent.role_name, None)
                self.starting_count = max(0, self.starting_count - 1)
                self.members.append(spawned)
                self.busy.add(spawned)
                self.workflow.save_checkpoint()
                return spawned

    async def release_checker(self, checker: CheckerAgent) -> None:
        """Reset or discard `checker` after a review step and wake waiting Explorer branches."""
        scheduler = self.workflow.agent_scheduler
        cfg = checker.agent_runtime.agent_config
        slot = scheduler.active_agents.get(checker)
        over_or_failed = (
            checker.state in (AgentState.FAILED, AgentState.RETIRED)
            or slot is None
            or (canonical_harness_name(cfg.harness), cfg.model) in scheduler.exhausted_models
            or scheduler.quotas.get(CheckerAgent, {}).get(slot[1], 0) == 0
        )

        if over_or_failed:
            async with self.condition:
                self.busy.discard(checker)
                if checker in self.members:
                    self.members.remove(checker)
            if self.workgroup is not None:
                await self.workgroup.discard_member(checker)
            self.workflow.save_checkpoint()
            async with self.condition:
                self.condition.notify_all()
            return

        if (
            not self.workflow.shutting_down
            and getattr(usage_module, "SUPPORTS_ARCHIVED_MEMBER_USAGE", False)
            and getattr(checker.agent_runtime, "supports_conversation_reset", False)
        ):
            with suppress(OSError, RuntimeError):
                await checker.reset_conversation()

        async with self.condition:
            self.busy.discard(checker)
            self.condition.notify_all()
        await self.reconcile_idle_members()

    async def reconcile_idle_members(self) -> None:
        """Discard failed or over-quota idle Checkers when `Checker` allocations shrink."""
        scheduler = self.workflow.agent_scheduler
        quota = self.checker_quota()
        cap = None if quota == "unlimited" else quota
        changed = False
        while True:
            async with self.condition:
                idle = [m for m in self.members if m not in self.busy]
                if not idle:
                    break
                effective_cap = (
                    max(0, cap - len(self.busy)) if cap is not None else None
                )
                victim = scheduler.select_agent_to_retire(idle, capacity=effective_cap)
                if victim is None:
                    break
                self.members.remove(victim)
            if self.workgroup is not None:
                await self.workgroup.discard_member(victim)
            changed = True
        if changed:
            self.workflow.save_checkpoint()

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore saved `checkers` member names so resumed Checkers keep stable numbering."""
        names = list(dict.fromkeys(checkpoint.checker_pool_agents))
        if names:
            self.saved_checker_names = names
            self.ensure_workgroup()

    def snapshot_agent_names(self) -> list[str]:
        """Return active and pending saved Checker names for `checkpoint.json`."""
        seen: list[str] = [member.agent_name for member in self.members]
        for pending in self.saved_checker_names:
            if pending not in seen:
                seen.append(pending)
        return seen

    # ------------------------------------------------------------------
    # Internal workgroup, quota, and item-attribution helpers
    # ------------------------------------------------------------------

    def ensure_workgroup(self) -> Workgroup:
        """Return or register the shared `checkers` workgroup on `self.workflow.workgroups`."""
        if self.workgroup is not None:
            return self.workgroup
        existing = self.workflow.workgroups.workgroups_by_name.get(CHECKERS_WORKGROUP_NAME)
        if existing is None:
            existing = Workgroup(CHECKERS_WORKGROUP_NAME)
            self.workflow.workgroups.workgroups_by_name[CHECKERS_WORKGROUP_NAME] = existing
        self.workgroup = existing
        return existing

    def checker_quota(self) -> Quota:
        """Return current healthy `Checker` concurrency quota from `AgentScheduler`."""
        return self.workflow.agent_scheduler.max_concurrent_workgroups((CheckerAgent,))

    def has_cross_family_slot(self, explorer_family: str) -> bool:
        """Return whether `AgentScheduler` has free capacity on a Checker model outside `explorer_family`."""
        scheduler = self.workflow.agent_scheduler
        from collections import Counter

        occupied = Counter(scheduler.active_agents.values())
        for settings, limit in scheduler.quotas.get(CheckerAgent, {}).items():
            if (settings[0], settings[1]) in scheduler.exhausted_models:
                continue
            if limit != "unlimited" and occupied[CheckerAgent, settings] >= limit:
                continue
            if infer_model_family(settings[0], settings[1]) != explorer_family:
                return True
        return False

    def pop_saved_checker_name(self) -> str | None:
        """Pop the next unused saved Checker name (`checker-k`) from `saved_checker_names`."""
        existing = set(self.workgroup.agents) if self.workgroup is not None else set()
        while self.saved_checker_names:
            candidate = self.saved_checker_names.pop(0)
            if candidate not in existing:
                return candidate
        return None

    def bind_item_checker(self, item_id: str, checker_name: str) -> None:
        """Record `checker_name` on `item_id` when registered in `ExplorationPool`."""
        pool = self.workflow.exploration_pool
        with suppress(FileNotFoundError, PermissionError, ValueError):
            item = pool.get(item_id)
            if item.checker_name != checker_name:
                pool.update(item_id, checker_name=checker_name)
