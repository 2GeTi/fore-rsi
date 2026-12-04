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
from collections import Counter, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from loguru import logger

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

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "DIRECTION_COALESCE_WINDOW_SECONDS",
    "MAX_DIRECTION_BATCH_SIZE",
    "CheckerPool",
]

CHECKERS_WORKGROUP_NAME = "checkers"
MAX_DIRECTION_BATCH_SIZE = 6
DIRECTION_COALESCE_WINDOW_SECONDS = 6.0


class CheckerPool:
    """Manage on-demand `CheckerAgent` leases, dynamic direction batching, and post-review resets.

    Lease and batch-review lifecycle:
        `review_direction(explorer, item_id)`
            +-- paired workgroup Checker present --> single-item `paired.review_direction(item_id)`
            +-- shared `CheckerPool`             --> enqueue `PendingDirectionReview` & wake dispatcher
                    --> `acquire_checker(preferred_family)` (accumulates arrivals while busy)
                    --> coalesce up to `DIRECTION_COALESCE_WINDOW_SECONDS` ONLY while
                        `len < MAX_DIRECTION_BATCH_SIZE` and sibling proposers are still in flight
                    --> `execute_direction_batch` (`checker.review_directions`, resolving each
                        caller's Future immediately upon `submit_direction_check`) --> `release_checker`
        `async with checker_pool.lease(explorer, item_id=...) as checker:`
            --> `acquire_checker(explorer_family)` --> stamp `checker_name` --> yield `checker`
            --> `finally`: discard on `FAILED`, else reset conversation (when supported) & wake waiters
    """

    def __init__(
        self,
        workflow: DefaultWorkflow,
        workspace_id: str,
        *,
        max_direction_batch_size: int = MAX_DIRECTION_BATCH_SIZE,
        direction_coalesce_window_seconds: float = DIRECTION_COALESCE_WINDOW_SECONDS,
    ) -> None:
        """Initialize an empty shared Checker pool bound to `workflow` and `workspace_id`."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.max_direction_batch_size = max(1, max_direction_batch_size)
        self.direction_coalesce_window_seconds = max(0.0, direction_coalesce_window_seconds)
        self.workgroup: Workgroup | None = None
        self.members: list[CheckerAgent] = []
        self.busy: set[CheckerAgent] = set()
        self.saved_checker_names: list[str] = []
        self.starting_count = 0
        self.condition = asyncio.Condition()
        self.pending_direction_reviews: deque[PendingDirectionReview] = deque()
        self.direction_wakeup = asyncio.Event()
        self.direction_dispatcher_task: asyncio.Task[None] | None = None
        self.batch_tasks: set[asyncio.Task[None]] = set()

    async def review_direction(
        self,
        explorer: ExplorerAgent,
        item_id: str,
    ) -> tuple[bool, str] | None:
        """Coalesce concurrent direction proposals into bounded batches and return `item_id`'s verdict."""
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
            self.bind_item_checker(item_id, paired.agent_name)
            return await paired.review_direction(item_id)

        exp_cfg = explorer.agent_runtime.agent_config
        exp_model = explorer.agent_runtime.model_selection()[0] or exp_cfg.model
        explorer_family = infer_model_family(exp_cfg.harness, exp_model)
        future: asyncio.Future[tuple[bool, str] | None] = asyncio.get_running_loop().create_future()
        entry = PendingDirectionReview(
            item_id=item_id,
            explorer_family=explorer_family,
            future=future,
            enqueued_at=monotonic(),
        )
        self.pending_direction_reviews.append(entry)
        self.ensure_direction_dispatcher()
        self.direction_wakeup.set()
        try:
            return await future
        except asyncio.CancelledError:
            with suppress(ValueError):
                self.pending_direction_reviews.remove(entry)
            self.direction_wakeup.set()
            raise

    def notify_direction_progress(self) -> None:
        """Wake the direction batch coalescer when an in-flight proposer submits or exits."""
        self.direction_wakeup.set()

    async def close(self) -> None:
        """Cancel any active direction batch dispatcher and in-flight batch review tasks."""
        tasks: list[asyncio.Task[None]] = []
        if self.direction_dispatcher_task is not None and not self.direction_dispatcher_task.done():
            self.direction_dispatcher_task.cancel()
            tasks.append(self.direction_dispatcher_task)
        for task in tuple(self.batch_tasks):
            if not task.done():
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.direction_dispatcher_task = None
        self.batch_tasks.clear()
        while self.pending_direction_reviews:
            entry = self.pending_direction_reviews.popleft()
            if not entry.future.done():
                entry.future.cancel()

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
        occupied = Counter(scheduler.active_agents.values())
        for settings, limit in scheduler.quotas.get(CheckerAgent, {}).items():
            if (settings[0], settings[1]) in scheduler.exhausted_models:
                continue
            if limit != "unlimited" and occupied[CheckerAgent, settings] >= limit:
                continue
            if infer_model_family(settings[0], settings[1]) != explorer_family:
                return True
        return False

    def ensure_direction_dispatcher(self) -> None:
        """Start `run_direction_dispatcher` if no dispatcher task is currently active."""
        if self.direction_dispatcher_task is None or self.direction_dispatcher_task.done():
            self.direction_dispatcher_task = asyncio.create_task(self.run_direction_dispatcher())

    async def run_direction_dispatcher(self) -> None:
        """Coalesce queued direction reviews onto Checkers with zero idle wait when alone.

        Dispatch flow:
            prune cancelled head entries --> `acquire_checker(dominant_family)`
                --> [if `< max_batch` & sibling proposers in flight] wait up to remaining window
                --> pop up to `max_direction_batch_size` live entries
                --> spawn `execute_direction_batch(checker, batch)` & loop for next wave
        """
        while True:
            self.prune_cancelled_direction_reviews()
            if not self.pending_direction_reviews:
                return
            if self.workflow.task.should_stop or self.workflow.shutting_down:
                while self.pending_direction_reviews:
                    entry = self.pending_direction_reviews.popleft()
                    if not entry.future.done():
                        entry.future.cancel()
                return

            head_slice = list(self.pending_direction_reviews)[: self.max_direction_batch_size]
            preferred_family = Counter(e.explorer_family for e in head_slice).most_common(1)[0][0]
            try:
                checker = await self.acquire_checker(preferred_family)
            except BaseException as error:
                failing = self.pop_live_direction_batch()
                for entry in failing:
                    if not entry.future.done():
                        if isinstance(error, asyncio.CancelledError):
                            entry.future.cancel()
                        else:
                            entry.future.set_exception(error)
                if isinstance(error, asyncio.CancelledError):
                    raise
                continue

            await self.wait_for_direction_coalesce_window()
            batch = self.pop_live_direction_batch()
            if not batch:
                await self.release_checker(checker)
                continue
            for entry in batch:
                self.bind_item_checker(entry.item_id, checker.agent_name)
            task = asyncio.create_task(self.execute_direction_batch(checker, batch))
            self.batch_tasks.add(task)
            task.add_done_callback(self.batch_tasks.discard)

    async def wait_for_direction_coalesce_window(self) -> None:
        """Wait briefly for in-flight sibling proposers, returning immediately when alone or full."""
        if self.max_direction_batch_size <= 1 or self.direction_coalesce_window_seconds <= 0:
            return
        window = self.direction_coalesce_window_seconds
        while not self.workflow.task.should_stop and not self.workflow.shutting_down:
            live = [item for item in self.pending_direction_reviews if not item.future.done()]
            if not live or len(live) >= self.max_direction_batch_size:
                return
            active_proposers = self.active_proposers_count()
            if active_proposers <= 0:
                return
            if len(live) == 1:
                solo_wait = (
                    min(window * 2.5, window + active_proposers * 1.0)
                    if window >= 1.0 and active_proposers >= 2
                    else window
                )
                deadline = live[0].enqueued_at + solo_wait
            else:
                max_wait = max(window * 1.5, min(window * 3.0, window + active_proposers * 1.0)) if window >= 1.0 else window * 1.5
                deadline = min(
                    live[0].enqueued_at + max_wait,
                    live[-1].enqueued_at + window * 0.8,
                )
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            self.direction_wakeup.clear()
            live_after = sum(1 for item in self.pending_direction_reviews if not item.future.done())
            if live_after >= self.max_direction_batch_size or self.active_proposers_count() <= 0:
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(self.direction_wakeup.wait(), timeout=remaining)

    async def execute_direction_batch(
        self,
        checker: CheckerAgent,
        batch: tuple[PendingDirectionReview, ...],
    ) -> None:
        """Run `checker.review_directions` for `batch`, resolve caller Futures, and release `checker`."""
        entries_by_id = {entry.item_id: entry for entry in batch}
        logger.info(
            "Dispatching direction review batch ({} item(s): {}) to {}",
            len(entries_by_id),
            ", ".join(f"#{cid}" for cid in entries_by_id),
            checker.get_full_name(),
        )

        def resolve_item(item_id: str, verdict: tuple[bool, str]) -> None:
            target = entries_by_id.get(item_id)
            if target is not None and not target.future.done():
                target.future.set_result(verdict)

        try:
            decisions = await checker.review_directions(
                tuple(entries_by_id),
                on_decided=resolve_item,
            )
            for entry in batch:
                if not entry.future.done():
                    entry.future.set_result(decisions.get(entry.item_id))
        except BaseException as error:
            for entry in batch:
                if not entry.future.done():
                    if isinstance(error, asyncio.CancelledError):
                        entry.future.cancel()
                    else:
                        entry.future.set_exception(error)
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            await self.release_checker(checker)

    def active_proposers_count(self) -> int:
        """Return the number of sibling workgroups currently drafting a direction proposal."""
        if hasattr(self.workflow, "exploration"):
            return self.workflow.exploration.active_direction_proposers_count()
        return 0

    def prune_cancelled_direction_reviews(self) -> None:
        """Drop any cancelled entries from the head of `pending_direction_reviews`."""
        while self.pending_direction_reviews and self.pending_direction_reviews[0].future.done():
            self.pending_direction_reviews.popleft()

    def pop_live_direction_batch(self) -> tuple[PendingDirectionReview, ...]:
        """Pop up to `max_direction_batch_size` non-cancelled entries with distinct `item_id`s."""
        batch: list[PendingDirectionReview] = []
        seen_ids: set[str] = set()
        deferred: list[PendingDirectionReview] = []
        while self.pending_direction_reviews and len(batch) < self.max_direction_batch_size:
            entry = self.pending_direction_reviews.popleft()
            if entry.future.done():
                continue
            if entry.item_id in seen_ids:
                deferred.append(entry)
                continue
            seen_ids.add(entry.item_id)
            batch.append(entry)
        for entry in reversed(deferred):
            self.pending_direction_reviews.appendleft(entry)
        return tuple(batch)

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


@dataclass
class PendingDirectionReview:
    """Queued direction review awaiting dynamic batch coalescing and Checker assignment."""

    item_id: str
    explorer_family: str
    future: asyncio.Future[tuple[bool, str] | None]
    enqueued_at: float
