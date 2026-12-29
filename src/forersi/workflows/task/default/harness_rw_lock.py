# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cancellation-safe owner-reentrant RW lock and `shared/` edit-scope contract sealing.

Owns the synchronization and read-only integrity sealing plane shared between authorized
`Experimenter` maintenance turns (`STUDY_ENVIRONMENT`, fault repair, contract registration,
oversight `host_maintenance`, and opportunistic idle maintenance) and concurrent 0-token
deterministic wave/inline evaluations:

    authorized_shared_edit_scope(scheduler, owner_id=..., wait=True|False)
        --> [wait=True]  SharedHarnessRWLock.acquire_write(owner_id) [mandatory/oversight gentle drain]
            +-- [cancelled before acquire] --> wake wave supervisor + queue if no writers remain
        --> [wait=False] SharedHarnessRWLock.try_acquire_write(owner_id) [opportunistic idle, 0-wait]
            +-- [busy] --> yield False immediately (never increments waiting_writers / never blocks reads)
        --> [outermost entry & manifest present] unlock_shared_readonly_paths(...)
        --> yield True (caller edits `shared/` or registers/clears contract)
        --> [finally, outermost writer & contract active] seal_readonly_integrity_manifest(...)
            +-- [seal error] --> scheduler.trip_eval_fault(...)
        --> SharedHarnessRWLock.release_write()
            +-- [outermost 1 -> 0 exit] --> ensure_wave_supervisor() + notify_queue()

Lock-ordering invariant:
    Callers MUST NEVER acquire `SharedHarnessRWLock` write access while holding
    `scheduler.wave_dispatch_lock`. Wave dispatch only inspects `has_writer_or_waiting`
    non-blockingly under `wave_dispatch_lock`, and subprocess runs acquire `read_lock()` only
    after releasing `wave_dispatch_lock`.
"""

from __future__ import annotations

import asyncio
import os
from collections import deque
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.evaluation.ladder import (
    DeterministicEvalContract,
    validate_contract_env_references,
)
from forersi.workflow_runtimes.evaluation.readonly_integrity import (
    ReadonlyIntegrityManifest,
    relock_shared_readonly_paths,
    seal_readonly_integrity_manifest,
    unlock_shared_readonly_paths,
)

from .lease_teardown import find_units_requiring_cleanup_command

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler

__all__ = [
    "SharedHarnessRWLock",
    "authorized_shared_edit_scope",
    "seal_contract_for_active_writer",
    "validate_contract_registration",
]


class SharedHarnessRWLock:
    """Cancellation-safe, urgent-writer-preferring, owner-reentrant async RW lock for `shared/`.

    Multiple concurrent 0-token evaluations hold read locks (`acquire_read` / `read_lock`) while
    mandatory or oversight `shared/` edits (`STUDY_ENVIRONMENT`, fault repair, contract updates,
    and `Coordinator`/`Watchdog`/`Supervisor` maintenance directives) acquire writer-preferring
    exclusive access (`acquire_write`), letting active reads finish naturally while pausing new
    waves so oversight fixes never starve under continuous queueing. Opportunistic idle maintenance
    (`proactive_frontier_infra` and routine peer mail) uses non-blocking `try_acquire_write` so it
    never queues behind long-running reads and never head-of-line blocks free hardware slots.
    Same-owner nested writes re-enter without deadlocking, and cancelling any waiting reader or
    writer cleans up its waiter queue entry and wakes eligible peers without leaking lock state.
    """

    def __init__(self) -> None:
        self._readers: int = 0
        self._active_writers: int = 0
        self._waiting_writers: int = 0
        self._write_owner: str | None = None
        self._anon_seq: int = 0
        self._read_waiters: deque[asyncio.Future[None]] = deque()
        self._write_waiters: deque[asyncio.Future[None]] = deque()

    @property
    def active_readers(self) -> int:
        """Return the number of active concurrent read-lock holders."""
        return self._readers

    @property
    def has_writer_or_waiting(self) -> bool:
        """Return `True` while any writer holds or is queued for urgent exclusive `shared/` access."""
        return self._active_writers > 0 or self._waiting_writers > 0

    @property
    def active_writers(self) -> int:
        """Return the current reentrant nesting depth of the active writer (`0` when unlocked)."""
        return self._active_writers

    @property
    def waiting_writers(self) -> int:
        """Return the number of urgent writers currently waiting for readers/writers to drain."""
        return self._waiting_writers

    def _normalize_owner(self, owner_id: str | None) -> str:
        clean_owner = (owner_id or "").strip()
        if clean_owner:
            return clean_owner
        self._anon_seq += 1
        return f"_anon_writer_{self._anon_seq}"

    async def acquire_read(self) -> None:
        """Acquire shared read access, yielding to any active or queued urgent writer."""
        loop = asyncio.get_running_loop()
        while self._active_writers > 0 or self._waiting_writers > 0:
            fut: asyncio.Future[None] = loop.create_future()
            self._read_waiters.append(fut)
            try:
                await fut
            finally:
                with suppress(ValueError):
                    self._read_waiters.remove(fut)
        self._readers += 1

    def release_read(self) -> None:
        """Release one shared read lock and wake a queued writer when the last reader exits."""
        self._readers = max(0, self._readers - 1)
        self._wake()

    @asynccontextmanager
    async def read_lock(self) -> AsyncGenerator[None]:
        """Hold shared read access for the lexical scope, releasing symmetrically on exit/cancel."""
        await self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    def try_acquire_write(self, owner_id: str | None = None) -> bool | None:
        """Attempt non-blocking exclusive write access without queueing behind or blocking readers.

        Purpose: let opportunistic idle maintenance (`proactive_frontier_infra`, `host_maintenance`)
            claim `shared/` only when the lock is genuinely idle, without incrementing
            `_waiting_writers` or stalling free evaluation slots while long reads are active.
        Caller: `authorized_shared_edit_scope(..., wait=False)`.
        Output and side effects: returns `True` on outermost acquisition, `False` on same-owner
            reentry, or `None` with zero state mutation when any reader, other writer, or queued
            urgent writer is active.
        Failure invariants: synchronous and zero-`await`; never mutates waiter queues.
        """
        clean_owner = self._normalize_owner(owner_id)
        if self._active_writers > 0 and self._write_owner == clean_owner:
            self._active_writers += 1
            return False
        if self._active_writers > 0 or self._readers > 0 or self._waiting_writers > 0:
            return None
        self._write_owner = clean_owner
        self._active_writers = 1
        return True

    async def acquire_write(self, owner_id: str | None = None) -> bool:
        """Acquire urgent exclusive write access for `owner_id`; returns `True` on outermost entry.

        Purpose: serialize mandatory `shared/` mutations against 0-token read-locked runs while
            permitting reentrant calls (for example `register_contract` inside `STUDY_ENVIRONMENT`)
            by the same `owner_id`.
        Caller: `authorized_shared_edit_scope(..., wait=True)`.
        Output and side effects: increments `_active_writers` and binds `_write_owner`; returns
            `False` on same-owner reentry and `True` on outermost acquisition.
        Failure invariants: if cancelled while waiting, removes the waiter future, decrements
            `_waiting_writers`, and wakes the next eligible writer or queued readers.
        """
        clean_owner = self._normalize_owner(owner_id)
        if self._active_writers > 0 and self._write_owner == clean_owner:
            self._active_writers += 1
            return False
        loop = asyncio.get_running_loop()
        self._waiting_writers += 1
        acquired = False
        try:
            while self._active_writers > 0 or self._readers > 0:
                fut: asyncio.Future[None] = loop.create_future()
                self._write_waiters.append(fut)
                try:
                    await fut
                finally:
                    with suppress(ValueError):
                        self._write_waiters.remove(fut)
            self._write_owner = clean_owner
            self._active_writers = 1
            acquired = True
            return True
        finally:
            self._waiting_writers = max(0, self._waiting_writers - 1)
            if not acquired:
                self._wake()

    def release_write(self) -> bool:
        """Release one write-lock level; returns `True` when the outermost `1 -> 0` writer exits."""
        self._active_writers = max(0, self._active_writers - 1)
        is_outermost = self._active_writers == 0
        if is_outermost:
            self._write_owner = None
            self._wake()
        return is_outermost

    def _wake(self) -> None:
        if self._active_writers > 0:
            return
        if self._waiting_writers > 0:
            if self._readers == 0:
                while self._write_waiters:
                    writer_fut = self._write_waiters.popleft()
                    if not writer_fut.done():
                        writer_fut.set_result(None)
                        return
            return
        while self._read_waiters:
            reader_fut = self._read_waiters.popleft()
            if not reader_fut.done():
                reader_fut.set_result(None)


def validate_contract_registration(
    contract: DeterministicEvalContract,
    resource_units: Mapping[str, str],
) -> None:
    """Validate contract env references and remote cleanup rules before arming 0-token waves.

    Purpose: enforce upfront that every shell env variable referenced by `contract` is either a
        runtime-provided `FRSI_*` variable or present in `os.environ`, and that remote or cloud
        units always carry a non-empty `cleanup_command` so timeouts, kicks, or early stops
        reclaim remote compute cleanly.
    Caller: `DeterministicEvalScheduler.register_contract`.
    Output and side effects: returns `None` when valid; raises a single combined `ValueError`
        listing all registration errors otherwise, with zero state mutation.
    Failure invariants: pure validation; leaves scheduler contract and read-only seals untouched.
    """
    commands = [cmd for cmd in contract.all_commands() if cmd and cmd != contract.precheck_command]
    remote_units = find_units_requiring_cleanup_command(
        resource_units.keys(),
        resource_units,
        experiment_commands=commands,
    )
    registration_errors = validate_contract_env_references(
        contract,
        allowed_env_vars=os.environ,
    )
    if remote_units and not contract.cleanup_command:
        registration_errors.append(
            f"Remote or off-box evaluation unit(s) {remote_units} require a non-empty "
            "`cleanup_command` in `evaluation_contract` so timeouts, kicks, or early stops "
            "reclaim remote compute cleanly."
        )
    if registration_errors:
        raise ValueError(
            registration_errors[0]
            if len(registration_errors) == 1
            else "Multiple `evaluation_contract` validation errors:\n- "
            + "\n- ".join(registration_errors)
        )


async def seal_contract_for_active_writer(
    scheduler: DeterministicEvalScheduler,
    contract: DeterministicEvalContract,
) -> ReadonlyIntegrityManifest:
    """Seal `contract`'s read-only manifest while preserving outer-scope writeability if nested.

    Purpose: compute and verify SHA-256 digests and OS read-only bits for `contract` during
        `register_contract`. When invoked nested inside an outer `STUDY_ENVIRONMENT` edit turn
        (`active_writers > 1`), immediately re-unlocks read-only bits so the outer turn can finish
        cleanly before its outermost exit performs the final re-seal.
    Caller: `DeterministicEvalScheduler.register_contract` (inside `authorized_shared_edit_scope`).
    Output and side effects: seals files on disk via `asyncio.to_thread` and returns the validated
        `ReadonlyIntegrityManifest`.
    Failure invariants: raises `ValueError` if required files are missing or invalid without
        mutating `scheduler.contract` or `scheduler.readonly_manifest`.
    """
    manifest = await asyncio.to_thread(
        seal_readonly_integrity_manifest,
        scheduler.workflow.session_directory,
        contract,
    )
    # Preserve outer writeability when nested inside an in-progress `STUDY_ENVIRONMENT` turn;
    # the outermost `authorized_shared_edit_scope` exit re-seals all paths symmetrically.
    if scheduler.shared_rw_lock.active_writers > 1:
        await asyncio.to_thread(
            unlock_shared_readonly_paths,
            scheduler.workflow.session_directory,
            manifest,
        )
    return manifest


@asynccontextmanager
async def authorized_shared_edit_scope(
    scheduler: DeterministicEvalScheduler,
    *,
    owner_id: str | None = None,
    wait: bool = True,
) -> AsyncGenerator[bool]:
    """Acquire exclusive `shared/` write access, unlock read-only bits, and re-seal on exit.

    Purpose: serialize authorized `Experimenter` maintenance and contract registration against
        concurrent 0-token read-locked runs while keeping `shared/` sealed whenever no writer is
        active. Pass `wait=False` for opportunistic idle maintenance so it yields `False`
        immediately without queueing behind long-running reads or blocking free evaluation slots.
    Caller: `DeterministicEvalScheduler.authorized_shared_edit_scope`,
        `ExperimenterMaintenanceController._run_authorized_shared_turn`, `register_contract`, `clear_contract`.
    Output and side effects: yields `True` when exclusive access is held (unlocking existing
        read-only paths on outermost entry, re-sealing and checkpointing `scheduler.readonly_manifest`
        on outermost exit when a contract is active, and restarting the wave supervisor plus queue
        waiters on release), or yields `False` with zero state mutation when `wait=False` and the
        lock is busy.
    Failure invariants: never called while holding `scheduler.wave_dispatch_lock`; cancelling a
        blocking writer before acquisition wakes the wave supervisor and queue when no writers
        remain; `finally` always releases an acquired write lock even on exception or cancellation,
        tripping `fault_reason` if post-edit re-sealing fails so waves do not run unsealed.
    """
    if wait:
        try:
            outermost_entry = await scheduler.shared_rw_lock.acquire_write(owner_id)
        except BaseException:
            if not scheduler.shared_rw_lock.has_writer_or_waiting:
                scheduler.ensure_wave_supervisor()
                scheduler.table.notify_queue()
            raise
    else:
        acquired = scheduler.shared_rw_lock.try_acquire_write(owner_id)
        if acquired is None:
            yield False
            return
        outermost_entry = acquired
    unlock_interrupted = False
    try:
        if outermost_entry and scheduler.readonly_manifest is not None:
            try:
                await asyncio.to_thread(
                    unlock_shared_readonly_paths,
                    scheduler.workflow.session_directory,
                    scheduler.readonly_manifest,
                )
            except BaseException:
                unlock_interrupted = True
                raise
        yield True
    finally:
        try:
            if scheduler.shared_rw_lock.active_writers == 1 and scheduler.contract is not None:
                if unlock_interrupted:
                    if scheduler.readonly_manifest is not None:
                        with suppress(OSError):
                            relock_shared_readonly_paths(
                                scheduler.workflow.session_directory,
                                scheduler.readonly_manifest,
                            )
                    scheduler.trip_eval_fault(
                        "Interrupted while unlocking read-only evaluation paths before "
                        "shared/ maintenance; verify `shared/` integrity before resuming waves."
                    )
                else:
                    try:
                        manifest = await asyncio.to_thread(
                            seal_readonly_integrity_manifest,
                            scheduler.workflow.session_directory,
                            scheduler.contract,
                        )
                        scheduler.readonly_manifest = manifest
                        scheduler.workflow.save_checkpoint()
                    except (ValueError, OSError) as seal_err:
                        scheduler.trip_eval_fault(
                            f"Failed to re-seal read-only evaluation paths after maintenance: {seal_err}"
                        )
                    except BaseException:
                        if scheduler.readonly_manifest is not None:
                            with suppress(OSError):
                                relock_shared_readonly_paths(
                                    scheduler.workflow.session_directory,
                                    scheduler.readonly_manifest,
                                )
                        scheduler.trip_eval_fault(
                            "Interrupted while re-sealing read-only evaluation paths after "
                            "shared/ maintenance; verify `shared/` integrity before resuming waves."
                        )
                        raise
        finally:
            is_outermost_exit = scheduler.shared_rw_lock.release_write()
            if is_outermost_exit:
                scheduler.ensure_wave_supervisor()
                scheduler.table.notify_queue()
