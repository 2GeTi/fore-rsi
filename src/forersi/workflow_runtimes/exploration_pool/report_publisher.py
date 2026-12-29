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
import threading
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    build_session_usage_summary,
    collect_session_usage,
)
from forersi.sessions.snapshots import (
    snapshot_external_baseline_workspace,
    snapshot_portable_harness_storage,
)
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "TaskReportPublisher",
]

_BACKGROUND_PUBLISH_COALESCE_SECONDS = 2.0
_BACKGROUND_PUBLISH_RETRY_BACKOFF_SECONDS = 5.0


class TaskReportPublisher:
    """Single-owner controller for coalesced `report.md`, `frontier_brief.md`, and workspace reclamation."""

    def __init__(self, workflow: TaskPoolWorkflow) -> None:
        """Bind report/brief locks, dirty sequence counters, and single-flight reclamation state."""
        self._workflow = workflow
        self._report_requested = asyncio.Event()
        self._shutdown_event = asyncio.Event()
        self._background_chart_abort_event = threading.Event()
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
        """Unblock any waiting background report loop and abort stale mid-run chart renders."""
        self._background_chart_abort_event.set()

        def _signal_shutdown() -> None:
            self._shutdown_event.set()
            self._report_requested.set()

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            _signal_shutdown()
            return
        loop = self._event_loop
        if loop is not None:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(_signal_shutdown)
            return
        _signal_shutdown()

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
        if not wf.shutting_down:
            self._shutdown_event.clear()
            self._background_chart_abort_event.clear()
        self._publisher_active = True
        try:
            while not wf.shutting_down:
                self._report_requested.clear()
                if wf.storage_abandoned or wf.task.current_task is None:
                    await self._report_requested.wait()
                    continue
                if wf.overview_report_path.is_file() and not self._shutdown_event.is_set():
                    # Stage: briefly coalesce bursty pool/knowledge mutations into one off-process
                    # chart pass; shutdown wakes this wait immediately.
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self._shutdown_event.wait(),
                            timeout=_BACKGROUND_PUBLISH_COALESCE_SECONDS,
                        )
                    if wf.shutting_down:
                        return
                    if self._flushed_seq >= self._dirty_seq and not self._report_requested.is_set():
                        await self._report_requested.wait()
                        continue
                    self._report_requested.clear()
                ok = await self.publish_task_report(min_seq=max(1, self._dirty_seq))
                if wf.shutting_down:
                    return
                if not ok and self._report_requested.is_set() and not self._shutdown_event.is_set():
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self._shutdown_event.wait(),
                            timeout=_BACKGROUND_PUBLISH_RETRY_BACKOFF_SECONDS,
                        )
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
            report_inputs = wf.usage_ledger.prepare_report_usage_inputs(
                has_final_outcome=effective_outcome is not None,
            )
            active_secs = wf.task.elapsed_seconds
            role_names = tuple(wf.agent_roles.keys())
            host_stopping = wf.is_operator_host_stopping()
            skip_baseline_copy = host_stopping or wf.pausing_on_shutdown
            render_charts = not (wf.pausing_on_shutdown or host_stopping)
            chart_abort_event = (
                None if wf.shutting_down else self._background_chart_abort_event
            )

            def render_snapshot() -> tuple[SessionUsageSummary, bool]:
                snapshotted_harnesses = False
                if report_inputs.should_snapshot_harnesses:
                    snapshotted_harnesses = snapshot_portable_harness_storage(wf.session_directory)
                items = wf.exploration_pool.list()
                usage = collect_session_usage(
                    wf.session_directory,
                    role_names=role_names,
                    active_seconds=active_secs,
                    items=items,
                    by_node=report_inputs.by_node,
                    member_watermarks=report_inputs.member_watermarks,
                )
                if report_inputs.ephemeral_members:
                    usage = build_session_usage_summary(
                        (*usage.members, *report_inputs.ephemeral_members),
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
                    render_charts=render_charts,
                    chart_abort_event=chart_abort_event,
                )
                if not skip_baseline_copy:
                    snapshot_external_baseline_workspace(wf.session_directory)
                return usage, snapshotted_harnesses

            captured_seq = max(1, self._dirty_seq)
            publication = asyncio.create_task(asyncio.to_thread(render_snapshot))
            # Invariant: Wait uncancelled for any in-flight staged replacement before propagating cancellation.
            try:
                usage_snapshot, snapshotted_harnesses = await asyncio.shield(publication)
            except asyncio.CancelledError:
                await drain_tasks_uncancelled((publication,), cancel=False)
                raise
            except (OSError, sqlite3.Error, RuntimeError, ValueError, ArithmeticError):
                logger.exception("Could not refresh {}", wf.overview_report_path)
                return False
            else:
                merged_summary = wf.usage_ledger.merge_report_usage_snapshot(
                    usage_snapshot,
                    active_seconds=int(wf.task.elapsed_seconds),
                    snapshotted_harnesses=snapshotted_harnesses,
                    post_close_shutdown=report_inputs.post_close_shutdown,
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
