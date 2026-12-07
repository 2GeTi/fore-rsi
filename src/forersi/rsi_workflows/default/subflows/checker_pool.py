# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared elastic `CheckerPool` (`checkers`) for low-frequency batch publication & finish reviews.

Routine direction selection, pre-experiment preflight, screening, and retirements are self-checked
by `Explorer`s directly. `CheckerPool` wakes heterogeneous `CheckerAgent` reviewers inside the
shared `checkers` pool only when candidates request `mature` publication (`publish=True`), task
finish (`action == "finish"`), or `--reference` adoption—coalescing concurrent ready candidates
into side-by-side batches and resetting conversations cleanly after every batch.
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

from forersi.agent_runtimes import canonical_harness_name
from forersi.workflow_runtimes.agent_scheduler import Quota, infer_model_family
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.checker import CheckerAgent
from ..agents.checker.agent import PublicationCandidateSpec
from ..agents.checker.tools import PublicationCheck
from ..agents.explorer import ExplorerAgent
from ..checkpoint import CHECKERS_WORKGROUP_NAME, DefaultWorkflowCheckpoint

if TYPE_CHECKING:
    from ..workflow import DefaultWorkflow

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "DEFAULT_PUBLICATION_BATCH_SIZE",
    "DEFAULT_PUBLICATION_COALESCE_WINDOW_SECONDS",
    "CheckerPool",
]

DEFAULT_PUBLICATION_BATCH_SIZE = 4
DEFAULT_PUBLICATION_COALESCE_WINDOW_SECONDS = 5.0


@dataclass
class PendingPublicationReview:
    """Queued `mature` publication or `finish` review awaiting batch coalescing and Checker lease."""

    spec: PublicationCandidateSpec
    explorer_family: str
    future: asyncio.Future[tuple[PublicationCheck | None, bool]]
    enqueued_at: float


class CheckerPool:
    """Manage elastic `CheckerAgent` members in `checkers` for batch publication and reference reviews.

    Lifecycle & batch coalescing:
        `review_publication` --> append `PendingPublicationReview` --> `run_publication_dispatcher`
            --> `acquire_checker(dominant_family)` (cross-family preferred)
            --> [if `< max_batch` & sibling concluders active] coalesce up to `coalesce_window_seconds`
            --> `checker.review_publications(batch)` (resolves each caller's Future immediately,
                applying any confirmed `task_stop`) --> `release_checker` (`reset_conversation()`)
    """

    def __init__(
        self,
        workflow: DefaultWorkflow,
        workspace_id: str,
        *,
        max_publication_batch_size: int = DEFAULT_PUBLICATION_BATCH_SIZE,
        publication_coalesce_window_seconds: float = DEFAULT_PUBLICATION_COALESCE_WINDOW_SECONDS,
    ) -> None:
        """Bind `workflow` and initialize the shared `checkers` pool state."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.max_publication_batch_size = max(1, max_publication_batch_size)
        self.publication_coalesce_window_seconds = max(0.0, publication_coalesce_window_seconds)

        self.workgroup: Workgroup | None = None
        self.members: list[CheckerAgent] = []
        self.busy: set[CheckerAgent] = set()
        self.saved_checker_names: list[str] = []
        self.condition = asyncio.Condition()

        self.pending_publications: deque[PendingPublicationReview] = deque()
        self.publication_wakeup = asyncio.Event()
        self.publication_dispatcher_task: asyncio.Task[None] | None = None
        self.batch_tasks: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lease(
        self,
        explorer: ExplorerAgent,
        *,
        item_id: str | None = None,
    ) -> AsyncIterator[CheckerAgent]:
        """Lease one cross-family-preferred `CheckerAgent` (used for `--reference` adoption at `t=0`)."""
        cfg = explorer.agent_runtime.agent_config
        explorer_family = infer_model_family(canonical_harness_name(cfg.harness), cfg.model)
        checker = await self.acquire_checker(explorer_family)
        if item_id is not None:
            self.bind_item_checker(
                item_id, checker.agent_name, checker.agent_runtime.agent_config.model
            )
        try:
            yield checker
        finally:
            await self.release_checker(checker)

    async def review_publication(
        self,
        explorer: ExplorerAgent,
        item_id: str,
        conclusion: str,
        *,
        publish: bool,
        is_finish: bool = False,
    ) -> tuple[PublicationCheck | None, bool]:
        """Enqueue `item_id` for batch publication/finish review, returning `(verdict, task_stopped)`."""
        cfg = explorer.agent_runtime.agent_config
        explorer_family = infer_model_family(canonical_harness_name(cfg.harness), cfg.model)
        future: asyncio.Future[tuple[PublicationCheck | None, bool]] = (
            asyncio.get_running_loop().create_future()
        )
        entry = PendingPublicationReview(
            spec=PublicationCandidateSpec(
                exploration_id=item_id,
                conclusion=conclusion,
                publish=publish,
                is_finish=is_finish,
            ),
            explorer_family=explorer_family,
            future=future,
            enqueued_at=monotonic(),
        )
        self.pending_publications.append(entry)
        self.publication_wakeup.set()
        self.ensure_publication_dispatcher()
        try:
            return await future
        finally:
            if not future.done():
                future.cancel()
                self.publication_wakeup.set()

    def notify_concluder_progress(self) -> None:
        """Wake `wait_for_coalesce_window` when a sibling Explorer enters or exits `conclude_exploration`."""
        self.publication_wakeup.set()

    async def close(self) -> None:
        """Cancel dispatchers and close idle/live Checkers when `ExplorationSubflow` exits."""
        if self.publication_dispatcher_task is not None and not self.publication_dispatcher_task.done():
            self.publication_dispatcher_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.publication_dispatcher_task
        for task in tuple(self.batch_tasks):
            if not task.done():
                task.cancel()
        if self.batch_tasks:
            await asyncio.gather(*self.batch_tasks, return_exceptions=True)
        while self.pending_publications:
            entry = self.pending_publications.popleft()
            if not entry.future.done():
                entry.future.cancel()
        if self.workgroup is not None:
            await self.workgroup.close_members()
        self.members.clear()
        self.busy.clear()

    async def acquire_checker(self, explorer_family: str) -> CheckerAgent:
        """Return an idle cross-family-preferred `CheckerAgent` or spawn a new one within quota."""
        scheduler = self.workflow.agent_scheduler
        while True:
            await self.reconcile_idle_members()
            async with self.condition:
                idle = [
                    member
                    for member in self.members
                    if member not in self.busy
                    and member.state not in (AgentState.FAILED, AgentState.RETIRED)
                ]
                if idle:
                    cross_idle = [
                        member
                        for member in idle
                        if infer_model_family(
                            canonical_harness_name(member.agent_runtime.agent_config.harness),
                            member.agent_runtime.agent_config.model,
                        )
                        != explorer_family
                    ]
                    if cross_idle:
                        chosen = cross_idle[0]
                        self.busy.add(chosen)
                        return chosen
                    quota = self.checker_quota()
                    can_spawn_more = quota == "unlimited" or len(self.members) < quota
                    if not (can_spawn_more and self.has_cross_family_slot(explorer_family)):
                        chosen = idle[0]
                        self.busy.add(chosen)
                        return chosen

                quota = self.checker_quota()
                if quota != "unlimited" and len(self.members) >= quota:
                    if quota == 0:
                        wait_quota = asyncio.create_task(scheduler.quota_changed.wait())
                        wait_cond = asyncio.create_task(self.condition.wait())
                        try:
                            await asyncio.wait(
                                (wait_quota, wait_cond), return_when=asyncio.FIRST_COMPLETED
                            )
                        finally:
                            for waiter in (wait_quota, wait_cond):
                                waiter.cancel()
                            await asyncio.gather(wait_quota, wait_cond, return_exceptions=True)
                    else:
                        await self.condition.wait()
                    continue

                saved_name = self.pop_saved_checker_name()
                group = self.ensure_workgroup()

            try:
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
                if saved_name is not None and saved_name not in self.saved_checker_names:
                    self.saved_checker_names.insert(0, saved_name)
                async with self.condition:
                    self.condition.notify_all()
                raise

            async with self.condition:
                self.members.append(spawned)
                self.busy.add(spawned)
                self.workflow.save_checkpoint()
                return spawned

    async def release_checker(self, checker: CheckerAgent) -> None:
        """Reset or discard `checker` after a review batch and wake waiting callers."""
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

        if not self.workflow.shutting_down:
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
                effective_cap = max(0, cap - len(self.busy)) if cap is not None else None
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
    # Internal pool, quota, and batch coalescing helpers
    # ------------------------------------------------------------------

    def ensure_workgroup(self) -> Workgroup:
        """Return or register the shared `checkers` pool on `self.workflow.workgroups`."""
        if self.workgroup is not None:
            return self.workgroup
        self.workgroup = self.workflow.workgroups.ensure(CHECKERS_WORKGROUP_NAME)
        return self.workgroup

    def checker_quota(self) -> Quota:
        """Return current healthy `Checker` concurrency quota from `AgentScheduler`."""
        return self.workflow.agent_scheduler.max_concurrent_role(CheckerAgent)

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

    def ensure_publication_dispatcher(self) -> None:
        """Start `run_publication_dispatcher` if no dispatcher task is currently active."""
        if self.publication_dispatcher_task is None or self.publication_dispatcher_task.done():
            self.publication_dispatcher_task = asyncio.create_task(
                self.run_publication_dispatcher()
            )

    async def run_publication_dispatcher(self) -> None:
        """Coalesce ready `publish=True` / `finish` candidates onto Checkers with zero wait when alone."""
        while True:
            self.prune_cancelled_publications()
            if not self.pending_publications:
                return
            if self.workflow.task.should_stop or self.workflow.shutting_down:
                while self.pending_publications:
                    entry = self.pending_publications.popleft()
                    if not entry.future.done():
                        entry.future.cancel()
                return

            head_slice = list(self.pending_publications)[: self.max_publication_batch_size]
            preferred_family = Counter(e.explorer_family for e in head_slice).most_common(1)[0][0]
            try:
                checker = await self.acquire_checker(preferred_family)
            except BaseException as error:
                failing = self.pop_live_publication_batch()
                for entry in failing:
                    if not entry.future.done():
                        if isinstance(error, asyncio.CancelledError):
                            entry.future.cancel()
                        else:
                            entry.future.set_exception(error)
                if isinstance(error, asyncio.CancelledError):
                    raise
                continue

            await self.wait_for_coalesce_window()
            batch = self.pop_live_publication_batch()
            if not batch:
                await self.release_checker(checker)
                continue
            for entry in batch:
                self.bind_item_checker(
                    entry.spec.exploration_id,
                    checker.agent_name,
                    checker.agent_runtime.agent_config.model,
                )
            task = asyncio.create_task(self.execute_publication_batch(checker, batch))
            self.batch_tasks.add(task)
            task.add_done_callback(self.batch_tasks.discard)

    async def wait_for_coalesce_window(self) -> None:
        """Wait up to `publication_coalesce_window_seconds` only while sibling Explorers are concluding."""
        if (
            self.max_publication_batch_size <= 1
            or self.publication_coalesce_window_seconds <= 0
        ):
            return
        while not self.workflow.task.should_stop and not self.workflow.shutting_down:
            live = [item for item in self.pending_publications if not item.future.done()]
            if (
                not live
                or len(live) >= self.max_publication_batch_size
                or self.active_concluders_count() <= 0
            ):
                return
            remaining = (
                live[0].enqueued_at + self.publication_coalesce_window_seconds
            ) - monotonic()
            if remaining <= 0:
                return
            self.publication_wakeup.clear()
            if (
                sum(1 for item in self.pending_publications if not item.future.done())
                >= self.max_publication_batch_size
                or self.active_concluders_count() <= 0
            ):
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(self.publication_wakeup.wait(), timeout=remaining)

    async def execute_publication_batch(
        self,
        checker: CheckerAgent,
        batch: tuple[PendingPublicationReview, ...],
    ) -> None:
        """Run `checker.review_publications` for `batch`, resolve caller Futures, and release `checker`."""
        entries_by_id = {entry.spec.exploration_id: entry for entry in batch}
        logger.info(
            "Dispatching publication review batch ({} item(s): {}) to {}",
            len(entries_by_id),
            ", ".join(f"#{cid}" for cid in entries_by_id),
            checker.get_full_name(),
        )

        def resolve_item(item_id: str, verdict: PublicationCheck) -> None:
            target = entries_by_id.get(item_id)
            if target is not None and not target.future.done():
                task_stopped = checker.apply_task_stop(item_id) if verdict["approved"] else False
                target.future.set_result((verdict, task_stopped))

        try:
            if (
                not checker.agent_runtime.has_active_foreground_work()
                and not checker.agent_runtime.awaiting_background_tasks
            ):
                with suppress(OSError, RuntimeError):
                    await checker.reset_conversation()
            decisions = await checker.review_publications(
                tuple(entry.spec for entry in batch),
                on_decided=resolve_item,
            )
            for entry in batch:
                if not entry.future.done():
                    eid = entry.spec.exploration_id
                    verdict = decisions.get(eid)
                    task_stopped = (
                        checker.apply_task_stop(eid)
                        if verdict is not None and verdict["approved"]
                        else False
                    )
                    entry.future.set_result((verdict, task_stopped))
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

    def active_concluders_count(self) -> int:
        """Return the number of sibling Explorers currently inside `conclude_exploration`."""
        if hasattr(self.workflow, "exploration"):
            return self.workflow.exploration.active_concluders_count()
        return 0

    def prune_cancelled_publications(self) -> None:
        """Drop any cancelled entries from the head of `pending_publications`."""
        while self.pending_publications and self.pending_publications[0].future.done():
            self.pending_publications.popleft()

    def pop_live_publication_batch(self) -> tuple[PendingPublicationReview, ...]:
        """Pop up to `max_publication_batch_size` non-cancelled entries with distinct `exploration_id`s."""
        batch: list[PendingPublicationReview] = []
        seen_ids: set[str] = set()
        deferred: list[PendingPublicationReview] = []
        while self.pending_publications and len(batch) < self.max_publication_batch_size:
            entry = self.pending_publications.popleft()
            if entry.future.done():
                continue
            eid = entry.spec.exploration_id
            if eid in seen_ids:
                deferred.append(entry)
                continue
            seen_ids.add(eid)
            batch.append(entry)
        for entry in reversed(deferred):
            self.pending_publications.appendleft(entry)
        return tuple(batch)

    def pop_saved_checker_name(self) -> str | None:
        """Pop the next unused saved Checker name (`checker-k`) from `saved_checker_names`."""
        existing = set(self.workgroup.agents) if self.workgroup is not None else set()
        while self.saved_checker_names:
            candidate = self.saved_checker_names.pop(0)
            if candidate not in existing:
                return candidate
        return None

    def bind_item_checker(
        self,
        item_id: str,
        checker_name: str,
        checker_model: str | None = None,
    ) -> None:
        """Record `checker_name` and `checker_model` on `item_id` when registered in `ExplorationPool`."""
        pool = self.workflow.exploration_pool
        with suppress(FileNotFoundError, PermissionError, ValueError):
            item = pool.get(item_id)
            updates: dict[str, str | None] = {}
            if item.checker_name != checker_name:
                updates["checker_name"] = checker_name
            if checker_model and item.checker_model != checker_model:
                updates["checker_model"] = checker_model
            if updates:
                pool.update(item_id, **updates)
