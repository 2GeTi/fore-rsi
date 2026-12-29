# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coalesced off-loop background disk persistence and stopping-mode record updates.

Owns the single-flight leading-edge writer (`CoalescedDiskWriter`) backing `BaseWorkflow`'s
off-loop `runtime/agent_states.json` and `checkpoint.json` writes plus monotonic
`stopping_mode` transitions in `runtime/workflow.json`:

    event-loop caller -> schedule(write_fn, force_sync=...)
        +-- force_sync or no loop --> synchronous guarded write under `_write_lock`
        +-- active loop           --> leading-edge `asyncio.to_thread` + 150ms burst coalesce
    shutdown / teardown -> drain()
        --> wake coalesce sleep -> wait uncancelled for in-flight thread -> flush latest pending
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "CoalescedDiskWriter",
    "mark_workflow_stopping_mode",
]


class CoalescedDiskWriter:
    """Single-flight leading-edge + coalesced off-loop disk writer with monotonic sequence guard."""

    def __init__(self, name: str, *, coalesce_seconds: float) -> None:
        """Initialize sequence/write locks and background coalescing state for `name`."""
        self._name = name
        self._coalesce_seconds = coalesce_seconds
        self._seq_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._latest_seq = 0
        self._written_seq = 0
        self._pending: tuple[int, Callable[[], None]] | None = None
        self._task: asyncio.Task[None] | None = None
        self._inflight_writes: set[asyncio.Task[None]] = set()
        self._wake: asyncio.Event | None = None

    def schedule(
        self,
        write_fn: Callable[[], None],
        *,
        force_sync: bool,
        can_coalesce: Callable[[], bool],
    ) -> None:
        """Enqueue `write_fn` off-loop during active runs, or execute synchronously when forced."""
        seq = self._next_seq()
        if not force_sync:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                self._pending = (seq, write_fn)
                if self._task is None or self._task.done():
                    self._task = loop.create_task(self._drain_loop(can_coalesce), name=self._name)
                return
        self._pending = None
        if self._wake is not None:
            self._wake.set()
        self._run_guarded(seq, write_fn, force_sync=True)

    async def flush_now(self, write_fn: Callable[[], None]) -> None:
        """Await an off-loop write serialized under the single monotonic write guard."""
        seq = self._next_seq()
        self._pending = None
        if self._wake is not None:
            self._wake.set()
        await self._run_off_loop(seq, write_fn, force_sync=True)

    async def drain(self) -> None:
        """Wake coalesced waits, drain in-flight writes uncancelled, and flush any final pending write."""
        if self._wake is not None:
            self._wake.set()
        while True:
            inflight = tuple(
                task
                for task in (self._task, *self._inflight_writes)
                if task is not None and not task.done()
            )
            if not inflight:
                break
            await drain_tasks_uncancelled(inflight, cancel=False)
        self._task = None
        if (pending := self._pending) is not None:
            self._pending = None
            seq, write_fn = pending
            await self._run_off_loop(seq, write_fn, force_sync=True)

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._latest_seq += 1
            return self._latest_seq

    def _run_guarded(self, seq: int, write_fn: Callable[[], None], *, force_sync: bool) -> None:
        with self._write_lock:
            if seq < self._written_seq:
                return
            if not force_sync:
                with self._seq_lock:
                    if seq < self._latest_seq:
                        return
            try:
                write_fn()
                self._written_seq = max(self._written_seq, seq)
            except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
                logger.warning("Failed to persist {} snapshot: {}", self._name, error)

    async def _run_off_loop(
        self,
        seq: int,
        write_fn: Callable[[], None],
        *,
        force_sync: bool,
    ) -> None:
        write_task = asyncio.create_task(
            asyncio.to_thread(self._run_guarded, seq, write_fn, force_sync=force_sync)
        )
        self._inflight_writes.add(write_task)
        write_task.add_done_callback(self._inflight_writes.discard)
        try:
            await asyncio.shield(write_task)
        except asyncio.CancelledError:
            await drain_tasks_uncancelled((write_task,), cancel=False)
            raise

    async def _drain_loop(self, can_coalesce: Callable[[], bool]) -> None:
        while self._pending is not None:
            seq, write_fn = self._pending
            self._pending = None
            await self._run_off_loop(seq, write_fn, force_sync=False)
            if self._pending is not None and can_coalesce():
                wake = asyncio.Event()
                self._wake = wake
                try:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(wake.wait(), timeout=self._coalesce_seconds)
                finally:
                    if self._wake is wake:
                        self._wake = None


def mark_workflow_stopping_mode(
    workflow: BaseWorkflow,
    mode: Literal["pause", "finish"],
) -> None:
    """Mark an active `RUNNING` `runtime/workflow.json` as shutting down (`pause` or `finish`).

    Called by `TaskPoolWorkflow` and `runtime.run_settlement` to bridge the cleanup/snapshot window
    between `publish_agent_states(paused_all=True)` and `WorkflowRunner`'s terminal `STOPPED`
    record write so UI sidebars show `Pausing…` / `Stopping…` monotonically (`finish` never
    downgrades back to `pause`).
    """
    if workflow.standby or workflow.storage_abandoned:
        return
    record_path = (
        workflow.session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.SESSION_RECORD_NAME
    )
    try:
        record = read_json_object(record_path)
        if (
            record is not None
            and record.get("state") == WorkflowState.RUNNING.value
            and record.get("stopping_mode") != mode
        ):
            if mode == "pause" and record.get("stopping_mode") == "finish":
                return
            record["stopping_mode"] = mode
            write_private_text(record_path, json.dumps(record, indent=2) + "\n")
    except OSError as error:
        logger.warning("Failed to update stopping mode at {}: {}", record_path, error)
