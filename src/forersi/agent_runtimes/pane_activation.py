# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped dormant-pane hibernation, focus-driven CLI activation, and LRU viewport eviction."""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import suppress
from typing import TYPE_CHECKING

from loguru import logger

from forersi.utils.terminal import (
    can_subscribe_terminal_events,
    subscribe_terminal_events,
    terminal_session_snapshot,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import AgentRuntime

__all__ = [
    "MAX_CONCURRENT_HEADLESS_TURNS",
    "MAX_CONCURRENT_RUNTIME_PROCESSES",
    "MAX_VIEWED_INTERACTIVE_PANES",
    "PaneActivationManager",
    "get_pane_activation_manager",
]


MAX_VIEWED_INTERACTIVE_PANES = 8
MAX_CONCURRENT_RUNTIME_PROCESSES = 64
MAX_CONCURRENT_HEADLESS_TURNS = 128


class PaneActivationManager:
    """Coordinate dormant sidebar panes, operator focus wakeups, and LRU interactive CLI eviction.

    Keeps non-entry idle members in zero-PTY dormant mode (`0` child processes, `0` FDs) while
    preserving their sidebar entries and formatted transcripts. Unviewed background turns run via
    PTY-less headless channels (`headless_turn_semaphore`) whenever supported by the harness,
    reserving `turn_process_semaphore` exclusively for interactive PTY-backed runtimes. Subscribes
    to `forersi-terminal` `pane.focused` events so clicking any dormant member in the left sidebar
    immediately activates its native `--resume` CLI in place and evicts unfocused idle panes beyond
    `MAX_VIEWED_INTERACTIVE_PANES`.

    Viewport lifecycle:
        member starts (`not is_entry`) --> mount zero-PTY dormant pane in sidebar
            +-- workflow turn (`!viewed`, headless) --> acquire `headless_turn_semaphore` (0 PTYs)
            +-- workflow turn (`viewed` or PTY-only) --> acquire `turn_process_semaphore` (PTY)
            |                                       --> turn settles (`sleeping`/`retired`) & unviewed
            |                                       --> suspend back to zero-PTY dormant transcript
            +-- operator clicks sidebar row (`pane.focused`, `attached_clients > 0`)
                --> instant dormant transcript render (<10 ms)
                --> `activate_for_viewer()` attaches interactive CLI on existing `pane_id`
                --> `evict_lru_interactive_panes()` suspends oldest unviewed idle CLI panes
    """

    def __init__(self, terminal_session_name: str) -> None:
        self.terminal_session_name = terminal_session_name
        self.runtimes_by_pane: dict[str, AgentRuntime] = {}
        self.viewed_pane_ids: set[str] = set()
        self.attached_clients: int = 0
        self.last_viewed_at: dict[str, float] = {}
        self.turn_process_semaphore = asyncio.Semaphore(
            self.resolve_concurrency_limit(
                "FORERSI_MAX_CONCURRENT_PTY_PANES", MAX_CONCURRENT_RUNTIME_PROCESSES
            )
        )
        self.headless_turn_semaphore = asyncio.Semaphore(
            self.resolve_concurrency_limit(
                "FORERSI_MAX_CONCURRENT_HEADLESS_TURNS", MAX_CONCURRENT_HEADLESS_TURNS
            )
        )
        self.turn_permit_holders: set[AgentRuntime] = set()
        self.headless_permit_holders: set[AgentRuntime] = set()
        self.listener_task: asyncio.Task[None] | None = None
        self.background_tasks: set[asyncio.Task[None]] = set()
        self.closed = False

    @staticmethod
    def resolve_concurrency_limit(var_name: str, default: int) -> int:
        """Return a positive integer override from `os.environ[var_name]`, or `default`."""
        raw = os.environ.get(var_name, "").strip()
        if raw:
            with suppress(ValueError):
                parsed = int(raw)
                if parsed >= 1:
                    return parsed
        return default

    def register(self, runtime: AgentRuntime) -> None:
        """Register `runtime`'s `pane_id` and start the session focus-event listener if needed."""
        if self.closed or runtime.pane_id is None:
            return
        for stale_pane_id, owner in list(self.runtimes_by_pane.items()):
            if owner is runtime and stale_pane_id != runtime.pane_id:
                self.runtimes_by_pane.pop(stale_pane_id, None)
                self.last_viewed_at.pop(stale_pane_id, None)
                self.viewed_pane_ids.discard(stale_pane_id)
        self.runtimes_by_pane[runtime.pane_id] = runtime
        if self.listener_task is None or self.listener_task.done():
            self.listener_task = asyncio.create_task(self.watch_focus_events())

    def unregister(self, runtime: AgentRuntime) -> None:
        """Remove `runtime` from focus tracking, release any turn permit, and stop idle listeners."""
        self.release_turn_permit(runtime)
        for pane_id, owner in list(self.runtimes_by_pane.items()):
            if owner is runtime:
                self.runtimes_by_pane.pop(pane_id, None)
                self.last_viewed_at.pop(pane_id, None)
                self.viewed_pane_ids.discard(pane_id)
        if runtime.pane_id is not None:
            self.last_viewed_at.pop(runtime.pane_id, None)
            self.viewed_pane_ids.discard(runtime.pane_id)
        if not self.runtimes_by_pane and self.listener_task is not None:
            self.listener_task.cancel()
            self.listener_task = None

    async def acquire_turn_permit(self, runtime: AgentRuntime) -> None:
        """Acquire one interactive PTY `turn_process_semaphore` slot held until the turn settles."""
        if runtime in self.turn_permit_holders:
            return
        if runtime in self.headless_permit_holders:
            self.headless_permit_holders.discard(runtime)
            self.headless_turn_semaphore.release()
        await self.turn_process_semaphore.acquire()
        self.turn_permit_holders.add(runtime)

    async def acquire_headless_turn_permit(self, runtime: AgentRuntime) -> None:
        """Acquire one PTY-less `headless_turn_semaphore` slot held until the headless turn settles."""
        if runtime in self.headless_permit_holders or runtime in self.turn_permit_holders:
            return
        await self.headless_turn_semaphore.acquire()
        self.headless_permit_holders.add(runtime)

    def release_turn_permit(self, runtime: AgentRuntime) -> None:
        """Release `runtime`'s held PTY or headless turn permit slot if present."""
        if runtime in self.turn_permit_holders:
            self.turn_permit_holders.discard(runtime)
            self.turn_process_semaphore.release()
        if runtime in self.headless_permit_holders:
            self.headless_permit_holders.discard(runtime)
            self.headless_turn_semaphore.release()

    def is_pane_viewed(self, pane_id: str | None) -> bool:
        """Return whether an attached interactive terminal client is currently viewing `pane_id`."""
        if pane_id is None or self.attached_clients <= 0:
            return False
        return pane_id in self.viewed_pane_ids

    def notify_member_idle(self, runtime: AgentRuntime) -> None:
        """Schedule post-turn hibernation or LRU eviction once `runtime` enters an idle state."""
        if self.closed or runtime.is_entry_pane or runtime.closed:
            self.release_turn_permit(runtime)
            return
        self.schedule_task(self.settle_idle_member(runtime))

    async def settle_idle_member(self, runtime: AgentRuntime) -> None:
        """Release or hand off turn permits and hibernate unviewed idle runtimes."""
        await self.refresh_snapshot_views()
        if self.is_pane_viewed(runtime.pane_id):
            self.release_turn_permit(runtime)
            if runtime.headless_active:
                await runtime.activate_for_viewer()
            await self.evict_lru_interactive_panes()
            return
        await runtime.suspend_if_idle()

    async def handle_pane_focused(self, pane_id: str) -> None:
        """Refresh client view state on `pane.focused` and wake a dormant member on operator focus."""
        await self.refresh_snapshot_views()
        if not self.is_pane_viewed(pane_id):
            # If the focus change came from a detached API call (`attached_clients == 0`), suspend idle panes.
            if self.attached_clients == 0:
                await self.evict_lru_interactive_panes()
            return
        self.last_viewed_at[pane_id] = time.monotonic()
        runtime = self.runtimes_by_pane.get(pane_id)
        if runtime is not None and not runtime.closed:
            self.schedule_task(runtime.activate_for_viewer())
        await self.evict_lru_interactive_panes()

    async def refresh_snapshot_views(self) -> None:
        """Sync `attached_clients` and `viewed_pane_ids` from `session.snapshot` across platforms."""
        with suppress(Exception):
            snapshot = await terminal_session_snapshot(self.terminal_session_name)
            if snapshot is None:
                return
            self.attached_clients = int(snapshot.get("attached_clients") or 0)
            raw_viewed = snapshot.get("viewed_pane_ids")
            if isinstance(raw_viewed, list):
                self.viewed_pane_ids = {str(item) for item in raw_viewed if item}
            else:
                self.viewed_pane_ids = set()
            now = time.monotonic()
            for pid in self.viewed_pane_ids:
                self.last_viewed_at.setdefault(pid, now)

    async def evict_lru_interactive_panes(self) -> None:
        """Suspend unviewed idle interactive panes when detached or above `MAX_VIEWED_INTERACTIVE_PANES`."""
        candidates: list[tuple[float, AgentRuntime]] = []
        live_non_entry = 0
        for pane_id, runtime in list(self.runtimes_by_pane.items()):
            if runtime.closed or runtime.is_entry_pane or not runtime.has_live_pane_process():
                continue
            live_non_entry += 1
            if self.is_pane_viewed(pane_id) or runtime.turn_in_progress:
                continue
            candidates.append((self.last_viewed_at.get(pane_id, 0.0), runtime))

        if self.attached_clients <= 0:
            for _, runtime in candidates:
                self.schedule_task(runtime.suspend_if_idle())
            return

        excess = live_non_entry - MAX_VIEWED_INTERACTIVE_PANES
        if excess <= 0:
            return
        candidates.sort(key=lambda pair: pair[0])
        for _, runtime in candidates[:excess]:
            self.schedule_task(runtime.suspend_if_idle())

    async def watch_focus_events(self) -> None:
        """Watch `pane.focused` events via `herdr.sock` or cross-platform snapshot polling."""
        await self.refresh_snapshot_views()
        while not self.closed and self.runtimes_by_pane:
            try:
                if can_subscribe_terminal_events(self.terminal_session_name):
                    async for envelope in subscribe_terminal_events(
                        self.terminal_session_name,
                        [{"type": "pane.focused"}, {"type": "pane.closed"}],
                    ):
                        if self.closed or not self.runtimes_by_pane:
                            return
                        event_type = envelope.get("event")
                        data = envelope.get("data")
                        pane_id = str(data.get("pane_id") or "") if isinstance(data, dict) else ""
                        if event_type == "pane_focused" and pane_id:
                            await self.handle_pane_focused(pane_id)
                        elif event_type == "pane_closed" and pane_id:
                            self.viewed_pane_ids.discard(pane_id)
                            self.last_viewed_at.pop(pane_id, None)
                else:
                    prior_viewed = set(self.viewed_pane_ids)
                    prior_clients = self.attached_clients
                    await self.refresh_snapshot_views()
                    if self.attached_clients > 0:
                        now = time.monotonic()
                        for pane_id in self.viewed_pane_ids - prior_viewed:
                            self.last_viewed_at[pane_id] = now
                            runtime = self.runtimes_by_pane.get(pane_id)
                            if runtime is not None and not runtime.closed:
                                self.schedule_task(runtime.activate_for_viewer())
                    if (
                        prior_clients > 0 and self.attached_clients == 0
                    ) or self.viewed_pane_ids != prior_viewed:
                        await self.evict_lru_interactive_panes()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 -- transient IPC drop before terminal shutdown.
                logger.debug(
                    "Pane focus listener for {} disconnected: {}",
                    self.terminal_session_name,
                    error,
                )
            if not self.closed and self.runtimes_by_pane:
                await asyncio.sleep(1.0)

    def schedule_task(self, coro: object) -> None:
        """Schedule a background hibernation/activation coroutine with strong task retention."""
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self.background_tasks.add(task)
        task.add_done_callback(self.consume_task_result)

    def consume_task_result(self, task: asyncio.Task[None]) -> None:
        """Discard finished background task and log unexpected errors without crashing the loop."""
        self.background_tasks.discard(task)
        if task.cancelled():
            return
        if (error := task.exception()) is not None:
            logger.debug("Background pane lifecycle transition skipped: {}", error)


MANAGERS: dict[tuple[int, str], PaneActivationManager] = {}


def get_pane_activation_manager(terminal_session_name: str) -> PaneActivationManager:
    """Return the event-loop-scoped `PaneActivationManager` for `terminal_session_name`."""
    key = (id(asyncio.get_running_loop()), terminal_session_name)
    manager = MANAGERS.get(key)
    if manager is None or manager.closed:
        manager = MANAGERS[key] = PaneActivationManager(terminal_session_name)
    return manager
