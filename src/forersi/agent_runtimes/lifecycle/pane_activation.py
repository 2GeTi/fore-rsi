# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped dormant-pane hibernation, focus-driven CLI activation, and LRU viewport eviction."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections.abc import Coroutine
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.utils.terminal import (
    PANE_FOCUS_SUBSCRIPTIONS,
    can_subscribe_terminal_events,
    subscribe_terminal_events,
    terminal_session_snapshot,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import AgentRuntime

__all__ = [
    "PaneActivationManager",
    "get_pane_activation_manager",
]


MAX_CONCURRENT_RUNTIME_PROCESSES = 64
MAX_CONCURRENT_HEADLESS_TURNS = 128


class PaneActivationManager:
    """Coordinate background dormant transcript panes and entry Coordinator focus wakeups.

    Keeps only the entry `Coordinator` (`is_entry_pane=True`) as an interactive foreground CLI,
    while all non-entry roles run permanently in the background (`headless_turn_semaphore`,
    rendering zero-PTY read-only transcript views in the left sidebar and streaming live updates
    when viewed). Subscribes to `forersi-terminal` `pane.focused` events so focusing a standby
    `Coordinator` wakes its interactive CLI and focusing any background member refreshes its
    formatted transcript in `<10 ms`.

    Viewport lifecycle:
        member starts (`not is_entry`) --> mount zero-PTY dormant pane in sidebar
            +-- workflow turn (background) --> acquire `headless_turn_semaphore` (0 PTYs)
            |                              --> turn settles (`sleeping`/`retired`)
            |                              --> render final zero-PTY dormant transcript
            +-- operator clicks sidebar row (`pane.focused`, `attached_clients > 0`)
                --> entry `Coordinator` (`dormant`) --> attach interactive CLI in place
                --> background member               --> refresh zero-PTY transcript view
    """

    def __init__(self, terminal_session_name: str) -> None:
        """Initialize pane registries and concurrency semaphores for `terminal_session_name`."""
        self.terminal_session_name = terminal_session_name
        self.runtimes_by_pane: dict[str, AgentRuntime] = {}
        self.viewed_pane_ids: set[str] = set()
        self.dormant_text_loaded_by_pane: dict[str, bool] = {}
        self.attached_clients: int = 0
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
        self._snapshot_refresh_lock = asyncio.Lock()
        self._last_snapshot_refresh_at = 0.0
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
                self.viewed_pane_ids.discard(stale_pane_id)
                self.dormant_text_loaded_by_pane.pop(stale_pane_id, None)
        self.runtimes_by_pane[runtime.pane_id] = runtime
        if self.listener_task is None or self.listener_task.done():
            self.listener_task = asyncio.create_task(self.watch_focus_events())

    def unregister(self, runtime: AgentRuntime) -> None:
        """Remove `runtime` from focus tracking, release any turn permit, and stop idle listeners."""
        self.release_turn_permit(runtime)
        for pane_id, owner in list(self.runtimes_by_pane.items()):
            if owner is runtime:
                self.runtimes_by_pane.pop(pane_id, None)
                self.viewed_pane_ids.discard(pane_id)
                self.dormant_text_loaded_by_pane.pop(pane_id, None)
        if runtime.pane_id is not None:
            self.viewed_pane_ids.discard(runtime.pane_id)
            self.dormant_text_loaded_by_pane.pop(runtime.pane_id, None)
        if (
            not self.runtimes_by_pane
            and not self.turn_permit_holders
            and not self.headless_permit_holders
        ):
            self.close()

    def close(self) -> None:
        """Mark this manager closed and cancel its focus listener and pending background tasks."""
        self.closed = True
        listener, self.listener_task = self.listener_task, None
        if listener is not None and not listener.done():
            listener.cancel()
        for task in list(self.background_tasks):
            if not task.done():
                task.cancel()
        self.background_tasks.clear()
        self.runtimes_by_pane.clear()
        self.viewed_pane_ids.clear()
        self.dormant_text_loaded_by_pane.clear()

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

    def is_dormant_text_loaded(self, pane_id: str | None) -> bool:
        """Return whether the terminal server still holds this dormant pane's text in its LRU cache."""
        if pane_id is None:
            return False
        return self.dormant_text_loaded_by_pane.get(pane_id, True)

    def mark_dormant_text_loaded(self, pane_id: str | None) -> None:
        """Record that a dormant pane's text was just pushed into the terminal server's LRU cache."""
        if pane_id is not None:
            self.dormant_text_loaded_by_pane[pane_id] = True

    def notify_member_idle(self, runtime: AgentRuntime) -> None:
        """Schedule post-turn hibernation or LRU eviction once `runtime` enters an idle state."""
        if self.closed or runtime.is_entry_pane or runtime.closed:
            self.release_turn_permit(runtime)
            return
        self.schedule_task(self.settle_idle_member(runtime))

    async def settle_idle_member(self, runtime: AgentRuntime) -> None:
        """Release turn permits and render idle background runtimes as zero-PTY transcript views."""
        await self.refresh_snapshot_views(min_interval=0.2)
        await runtime.suspend_if_idle()

    async def handle_focus_change(self, focused_pane_id: str = "") -> None:
        """Refresh client view state on focus change and hydrate all newly visible member panes."""
        prior_viewed = set(self.viewed_pane_ids)
        await self.refresh_snapshot_views(min_interval=0.0)
        if self.attached_clients <= 0:
            return
        targets = set(self.viewed_pane_ids - prior_viewed)
        for pane_id in self.viewed_pane_ids:
            if not self.is_dormant_text_loaded(pane_id):
                targets.add(pane_id)
        if focused_pane_id and focused_pane_id in self.viewed_pane_ids:
            targets.add(focused_pane_id)
        for target_id in targets:
            runtime = self.runtimes_by_pane.get(target_id)
            if runtime is not None and not runtime.closed:
                self.schedule_task(runtime.activate_for_viewer())

    async def refresh_snapshot_views(self, *, min_interval: float = 0.0) -> None:
        """Sync `attached_clients` and `viewed_pane_ids` from `session.snapshot` across platforms."""
        if (
            min_interval > 0.0
            and (time.monotonic() - self._last_snapshot_refresh_at) < min_interval
        ):
            return
        async with self._snapshot_refresh_lock:
            if (
                min_interval > 0.0
                and (time.monotonic() - self._last_snapshot_refresh_at) < min_interval
            ):
                return
            with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                snapshot = await terminal_session_snapshot(self.terminal_session_name)
                if snapshot is None:
                    return
                raw_attached = snapshot.get("attached_clients")
                self.attached_clients = (
                    int(raw_attached)
                    if isinstance(raw_attached, int | float | str) and raw_attached != ""
                    else 0
                )
                raw_viewed = snapshot.get("viewed_pane_ids")
                if isinstance(raw_viewed, list):
                    self.viewed_pane_ids = {str(item) for item in raw_viewed if item}
                else:
                    self.viewed_pane_ids = set()
                raw_panes = snapshot.get("panes")
                if isinstance(raw_panes, list):
                    next_loaded: dict[str, bool] = {}
                    for entry in raw_panes:
                        if not isinstance(entry, dict):
                            continue
                        pane_id = str(entry.get("pane_id") or "")
                        if pane_id and entry.get("dormant"):
                            next_loaded[pane_id] = bool(entry.get("dormant_text_loaded", False))
                    self.dormant_text_loaded_by_pane = next_loaded
                self._last_snapshot_refresh_at = time.monotonic()

    async def watch_focus_events(self) -> None:
        """Watch focus events via `herdr.sock` or cross-platform snapshot polling."""
        await self.refresh_snapshot_views()
        while not self.closed and self.runtimes_by_pane:
            try:
                if can_subscribe_terminal_events(self.terminal_session_name):
                    async for envelope in subscribe_terminal_events(
                        self.terminal_session_name,
                        PANE_FOCUS_SUBSCRIPTIONS,
                    ):
                        if self.closed or not self.runtimes_by_pane:
                            return
                        event_type = envelope.get("event")
                        data = envelope.get("data")
                        pane_id = str(data.get("pane_id") or "") if isinstance(data, dict) else ""
                        if event_type in ("pane_focused", "tab_focused", "workspace_focused"):
                            await self.handle_focus_change(pane_id)
                        elif event_type == "pane_closed" and pane_id:
                            self.viewed_pane_ids.discard(pane_id)
                else:
                    await self.handle_focus_change()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.debug(
                    "Pane focus listener for {} disconnected: {}",
                    self.terminal_session_name,
                    error,
                )
            if not self.closed and self.runtimes_by_pane:
                await asyncio.sleep(1.0)

    def schedule_task(self, coro: Coroutine[Any, Any, None]) -> None:
        """Schedule a background hibernation/activation coroutine with strong task retention."""
        task = asyncio.create_task(coro)
        self.background_tasks.add(task)
        task.add_done_callback(self.consume_task_result)

    def consume_task_result(self, task: asyncio.Task[None]) -> None:
        """Discard finished background task and log unexpected errors without crashing the loop."""
        self.background_tasks.discard(task)
        if task.cancelled():
            return
        if (error := task.exception()) is not None:
            logger.debug("Background pane lifecycle transition skipped: {}", error)


_MANAGERS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, PaneActivationManager]] = (
    WeakKeyDictionary()
)


def get_pane_activation_manager(terminal_session_name: str) -> PaneActivationManager:
    """Return the event-loop-scoped `PaneActivationManager` for `terminal_session_name`."""
    loop = asyncio.get_running_loop()
    loop_managers = _MANAGERS.setdefault(loop, {})
    manager = loop_managers.get(terminal_session_name)
    if manager is None or manager.closed:
        manager = loop_managers[terminal_session_name] = PaneActivationManager(
            terminal_session_name
        )
    return manager
