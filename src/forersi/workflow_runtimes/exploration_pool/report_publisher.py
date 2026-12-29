# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-flight report publisher and retired-workspace reclamation controller for `TaskPoolWorkflow`.

Owns all coalesced background publishing and reclamation locks/events so `TaskPoolWorkflow` stays
focused on session lifecycle:

    pool / knowledge mutation (any thread)
        --> request_report_refresh() (loop-thread `_mark_report_dirty_on_loop` via call_soon_threadsafe)
        --> run_report_publisher_loop()
            --> publish_task_report() [holds `_report_lock`, `asyncio.shield(to_thread)`]
                --> merge monotonic usage + persist `runtime/usage.json`
                --> refresh_frontier_brief() [holds `_frontier_brief_lock`, `asyncio.shield(to_thread)`]
                --> notify usage listeners

    candidate settled (any thread)
        --> request_workspace_reclamation() (loop-thread `_schedule_workspace_reclamation_on_loop` via call_soon_threadsafe)
        --> single-flight `_drain_workspace_reclamation()` [`asyncio.shield(to_thread)`]
    shutdown / cancellation:
        --> `drain_tasks_uncancelled((in_flight_task,), cancel=False)` shields against secondary cancellations

Physical invariants:
    - `_frontier_brief_lock` (`<20ms`) is physically isolated from heavyweight `_report_lock`
      (Matplotlib charts & portable harness snapshots); lock order is strictly
      `_report_lock -> _frontier_brief_lock`, never reversed.
    - All mutable dirty flags, sequence counters, and `asyncio.Event` / task handles are mutated
      exclusively on the bound event loop thread via `loop.call_soon_threadsafe`.
    - All disk/SQLite/Git/Matplotlib work executes in `asyncio.to_thread` wrapped in
      `asyncio.shield` and drained via `drain_tasks_uncancelled` on cancellation so staged file
      replacements and reclamation never tear under secondary cancellation and SQLite WAL
      transactions never span `await`.
"""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage.summary import (
    MemberUsage,
    SessionUsageSummary,
    build_session_usage_summary,
    collect_session_usage,
    save_session_usage,
)
from forersi.sessions.snapshots import (
    snapshot_external_baseline_workspace,
    snapshot_portable_harness_storage,
)
from forersi.workflow_runtimes.base_workflow import monotonic_max_token_usage
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "TaskReportPublisher",
]


class TaskReportPublisher:
    """Single-owner controller for coalesced `report.md`, `frontier_brief.md`, and workspace reclamation."""

    def __init__(self, workflow: TaskPoolWorkflow) -> None:
        """Bind report/brief locks, dirty sequence counters, and single-flight reclamation state."""
        self._workflow = workflow
        self._report_requested = asyncio.Event()
        self._report_lock = asyncio.Lock()
        self._frontier_brief_lock = asyncio.Lock()
        self._publisher_active = False
        self._dirty_seq = 0
        self._flushed_seq = 0
        self._last_published_kb_sig: tuple[tuple[str, int, int], ...] = ()
        self._workspace_reclaim_dirty = False
        self._workspace_reclaim_task: asyncio.Task[None] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            self._event_loop = asyncio.get_running_loop()

    def request_report_refresh(self) -> None:
        """Mark `<session>/report.md` dirty and wake the background report publisher (thread-safe)."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            self._mark_report_dirty_on_loop()
            return
        loop = self._event_loop
        if loop is not None:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._mark_report_dirty_on_loop)
            return
        # Pre-loop synchronous initialization before any event loop exists.
        self._mark_report_dirty_on_loop()

    def wake_for_shutdown(self) -> None:
        """Unblock any waiting background report loop during stop or cancellation."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            self._report_requested.set()
            return
        loop = self._event_loop
        if loop is not None:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._report_requested.set)
            return
        self._report_requested.set()

    async def ensure_fresh_report(self, *, wait_for_full_report: bool | None = None) -> Path:
        """Refresh `frontier_brief.md` immediately and flush or wake `report.md` publication.

        When the background `run_report_publisher_loop` is active (and `wait_for_full_report` is
        not `True`), updates `explorations/frontier_brief.md` under its lightweight
        `_frontier_brief_lock` (`<20ms`) and wakes the background loop asynchronously so agent
        turns and MCP tools never block behind Matplotlib chart rendering. When no background
        publisher is active or during shutdown/finalization, flushes `publish_task_report`
        synchronously.
        """
        self._event_loop = asyncio.get_running_loop()
        wf = self._workflow
        kb_dirty = wf.knowledge_store.combined_signature() != self._last_published_kb_sig
        report_missing = not wf.overview_report_path.is_file()
        is_dirty = wf.task.current_task is not None and (
            self._report_requested.is_set()
            or self._flushed_seq < self._dirty_seq
            or kb_dirty
            or report_missing
            or not wf.frontier_brief_path.is_file()
        )
        if is_dirty:
            use_fast_brief = wait_for_full_report is False or (
                wait_for_full_report is None and self._publisher_active and not wf.shutting_down
            )
            if use_fast_brief:
                await self.refresh_frontier_brief()
                if kb_dirty or report_missing or self._flushed_seq >= self._dirty_seq:
                    wf.request_report_refresh()
                else:
                    self._report_requested.set()
            else:
                needed_seq = max(self._dirty_seq, self._flushed_seq) + 1
                self._dirty_seq = needed_seq
                self._report_requested.clear()
                await self.publish_task_report(min_seq=needed_seq)
        return wf.overview_report_path

    async def refresh_frontier_brief(self, *, outcome: str | None = None) -> None:
        """Refresh `explorations/frontier_brief.md` under `_frontier_brief_lock` (decoupled from charts)."""
        self._event_loop = asyncio.get_running_loop()
        wf = self._workflow
        if wf.storage_abandoned:
            return
        revision = wf.task.current_task
        if revision is None:
            return
        effective_outcome = outcome if outcome is not None else wf.report_outcome
        async with self._frontier_brief_lock:
            brief_task = asyncio.create_task(
                asyncio.to_thread(
                    wf.render_session_frontier_brief,
                    wf.exploration_pool,
                    revision.task_submission.goal,
                    outcome=effective_outcome,
                    usage=wf.cached_usage_summary,
                    knowledge_store=wf.knowledge_store,
                )
            )
            # Invariant: Wait uncancelled for any in-flight brief write before releasing `_frontier_brief_lock`.
            try:
                await asyncio.shield(brief_task)
            except asyncio.CancelledError:
                await drain_tasks_uncancelled((brief_task,), cancel=False)
                raise
            except (OSError, sqlite3.Error, ValueError) as error:
                logger.warning("Could not refresh {}: {}", wf.frontier_brief_path, error)

    async def run_report_publisher_loop(self) -> None:
        """Coalesce `ExplorationPool` update signals and refresh `report.md` in the background."""
        self._event_loop = asyncio.get_running_loop()
        wf = self._workflow
        self._publisher_active = True
        try:
            while not wf.shutting_down:
                self._report_requested.clear()
                if wf.storage_abandoned or wf.task.current_task is None:
                    await self._report_requested.wait()
                    continue
                ok = await self.publish_task_report(min_seq=max(1, self._dirty_seq))
                if wf.shutting_down:
                    return
                if (not ok and not self._report_requested.is_set()) or (
                    self._flushed_seq >= self._dirty_seq
                ):
                    await self._report_requested.wait()
        finally:
            self._publisher_active = False

    async def publish_task_report(
        self,
        *,
        outcome: str | None = None,
        min_seq: int | None = None,
    ) -> bool:
        """Render `<session>/report.md`, `explorations/frontier_brief.md`, `runtime/usage.json`, and charts."""
        self._event_loop = asyncio.get_running_loop()
        wf = self._workflow
        if wf.storage_abandoned:
            return False
        revision = wf.task.current_task
        if revision is None:
            return False
        effective_outcome = outcome if outcome is not None else wf.report_outcome

        async with self._report_lock:
            if (
                outcome is None
                and min_seq is not None
                and self._flushed_seq >= min_seq
                and wf.overview_report_path.is_file()
                and wf.frontier_brief_path.is_file()
            ):
                return True
            if wf.pending_usage_handle is not None:
                wf.pending_usage_handle.cancel()
                wf.pending_usage_handle = None
            wf.pending_usage_summary = None
            wf.ensure_node_usage_loaded()

            active_secs = wf.task.elapsed_seconds
            snap_by_node = dict(wf.by_node_usage)
            snap_watermarks = dict(wf.member_usage_watermarks)
            snap_ephemeral = tuple(
                m for key, m in wf.cached_member_usages.items() if key[2].startswith("ephemeral:")
            )
            role_names = tuple(wf.agent_roles.keys())

            now_mono = time.monotonic()
            recently_snapshotted = (
                not wf.shutting_down
                and wf.last_portable_snapshot_at is not None
                and (now_mono - wf.last_portable_snapshot_at) < 5.0
            )
            should_snapshot_harnesses = not recently_snapshotted and (
                effective_outcome is not None
                or wf.shutting_down
                or wf.last_portable_snapshot_at is None
                or (now_mono - wf.last_portable_snapshot_at)
                >= wf.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
            )
            skip_baseline_copy = wf.is_operator_host_stopping()

            def render_snapshot() -> SessionUsageSummary:
                if should_snapshot_harnesses:
                    snapshot_portable_harness_storage(wf.session_directory)
                items = wf.exploration_pool.list()
                usage = collect_session_usage(
                    wf.session_directory,
                    role_names=role_names,
                    active_seconds=active_secs,
                    items=items,
                    by_node=snap_by_node,
                    member_watermarks=snap_watermarks,
                )
                if snap_ephemeral:
                    usage = build_session_usage_summary(
                        (*usage.members, *snap_ephemeral),
                        by_node=usage.by_node,
                        member_watermarks=usage.member_watermarks,
                        active_seconds=usage.active_seconds,
                        experiment_seconds=usage.experiment_seconds,
                        experiment_unit_seconds=usage.experiment_unit_seconds,
                    )
                wf.render_session_report(
                    wf.exploration_pool,
                    revision.task_submission.goal,
                    outcome=effective_outcome,
                    usage=usage,
                    knowledge_store=wf.knowledge_store,
                    write_brief=False,
                )
                if not skip_baseline_copy:
                    snapshot_external_baseline_workspace(wf.session_directory)
                return usage

            captured_seq = max(1, self._dirty_seq)
            publication = asyncio.create_task(asyncio.to_thread(render_snapshot))
            # Invariant: Wait uncancelled for any in-flight staged replacement before propagating cancellation.
            try:
                usage_snapshot = await asyncio.shield(publication)
            except asyncio.CancelledError:
                await drain_tasks_uncancelled((publication,), cancel=False)
                raise
            except (OSError, sqlite3.Error, RuntimeError, ValueError, ArithmeticError):
                logger.exception("Could not refresh {}", wf.overview_report_path)
                return False
            else:
                merged_members: dict[tuple[str, str, str], MemberUsage] = dict(
                    wf.cached_member_usages
                )
                for member in usage_snapshot.members:
                    mkey = (member.workgroup, member.agent, member.harness)
                    existing_m = merged_members.get(mkey)
                    if existing_m is None or (
                        member.usage.total_tokens,
                        member.usage.turns,
                        member.usage.cost_usd,
                    ) >= (
                        existing_m.usage.total_tokens,
                        existing_m.usage.turns,
                        existing_m.usage.cost_usd,
                    ):
                        merged_members[mkey] = member
                wf.cached_member_usages = merged_members

                for nid, nusage in usage_snapshot.by_node.items():
                    prev_n = wf.by_node_usage.get(nid)
                    wf.by_node_usage[nid] = (
                        nusage if prev_n is None else monotonic_max_token_usage(prev_n, nusage)
                    )
                for wkey, wusage in usage_snapshot.member_watermarks.items():
                    prev_w = wf.member_usage_watermarks.get(wkey)
                    wf.member_usage_watermarks[wkey] = (
                        wusage if prev_w is None else monotonic_max_token_usage(prev_w, wusage)
                    )
                merged_summary = build_session_usage_summary(
                    tuple(wf.cached_member_usages.values()),
                    by_node=wf.by_node_usage,
                    member_watermarks=wf.member_usage_watermarks,
                    active_seconds=max(
                        int(wf.task.elapsed_seconds),
                        usage_snapshot.active_seconds or 0,
                    )
                    or usage_snapshot.active_seconds,
                    experiment_seconds=usage_snapshot.experiment_seconds,
                    experiment_unit_seconds=usage_snapshot.experiment_unit_seconds,
                )
                wf.cached_usage_summary = merged_summary
                if should_snapshot_harnesses:
                    wf.last_portable_snapshot_at = time.monotonic()
                if not wf.storage_abandoned and not merged_summary.is_empty:
                    try:
                        save_session_usage(wf.session_directory, merged_summary)
                    except OSError as error:
                        logger.warning(
                            "Could not persist session usage summary for {}: {}",
                            wf.session_directory,
                            error,
                        )
                await self.refresh_frontier_brief(outcome=effective_outcome)
                self._flushed_seq = max(self._flushed_seq, captured_seq)
                self._last_published_kb_sig = wf.knowledge_store.combined_signature()
                wf.notify_usage_listeners(merged_summary)
                return True

    def request_workspace_reclamation(self) -> None:
        """Schedule single-flight coalesced background reclamation of settled workspaces (thread-safe)."""
        wf = self._workflow
        if not wf.owns_exploration_pool or wf.exploration_pool.read_only:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            self._schedule_workspace_reclamation_on_loop(running_loop)
            return
        loop = self._event_loop
        if loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._schedule_workspace_reclamation_on_loop, loop)

    async def drain_workspace_reclamation(self) -> None:
        """Stop scheduling new passes and wait uncancelled for any in-flight reclamation pass."""
        self._workspace_reclaim_dirty = False
        if self._workspace_reclaim_task is not None and not self._workspace_reclaim_task.done():
            await drain_tasks_uncancelled((self._workspace_reclaim_task,), cancel=False)
        self._workspace_reclaim_task = None

    def _mark_report_dirty_on_loop(self) -> None:
        """Advance `_dirty_seq` and wake `_report_requested` serialized on the event loop thread."""
        self._dirty_seq = max(self._dirty_seq, self._flushed_seq) + 1
        self._report_requested.set()

    def _schedule_workspace_reclamation_on_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Mark reclamation dirty and spawn at most one drain coroutine serialized on `loop`."""
        self._workspace_reclaim_dirty = True
        self._ensure_workspace_reclaim_task(loop)

    def _ensure_workspace_reclaim_task(self, loop: asyncio.AbstractEventLoop) -> None:
        """Spawn at most one background `_drain_workspace_reclamation` coroutine while active."""
        wf = self._workflow
        if wf.shutting_down or wf.standby or wf.storage_abandoned:
            return
        if self._workspace_reclaim_task is None or self._workspace_reclaim_task.done():
            self._workspace_reclaim_task = loop.create_task(
                self._drain_workspace_reclamation(),
                name="reclaim-retired-workspaces",
            )

    async def _drain_workspace_reclamation(self) -> None:
        """Archive `workspace.patch` and reclaim eligible retired/historical checkouts off the event loop."""
        wf = self._workflow
        while (
            self._workspace_reclaim_dirty
            and not wf.shutting_down
            and not wf.standby
            and not wf.storage_abandoned
        ):
            self._workspace_reclaim_dirty = False
            protected = frozenset(wf.live_protected_workspace_ids())
            reclaim_call = asyncio.create_task(
                asyncio.to_thread(
                    reclaim_retired_workspaces,
                    wf.exploration_pool,
                    wf.workspaces_directory,
                    protected_parent_ids=protected,
                    shared_cache=wf.shared_cache,
                )
            )
            try:
                await asyncio.shield(reclaim_call)
            except asyncio.CancelledError:
                await drain_tasks_uncancelled((reclaim_call,), cancel=False)
                raise
            except (OSError, sqlite3.Error, ValueError, subprocess.SubprocessError) as error:
                logger.warning("Background retired-workspace reclamation skipped: {}", error)
