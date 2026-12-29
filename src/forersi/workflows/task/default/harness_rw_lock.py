# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cancellation-safe owner-reentrant RW lock, atomic `shared/` file replacement, and contract sealing.

Owns the synchronization and read-only integrity sealing plane shared between exclusive
`Experimenter` `shared/` mutations (`STUDY_ENVIRONMENT`, fault repair, contract/file updates, and
oversight `host_maintenance`) and concurrent 0-token deterministic wave/inline evaluations:

    authorized_shared_edit_scope(scheduler, owner_id=...)
        --> SharedHarnessRWLock.acquire_write(owner_id) [writer-preferring gentle drain]
            +-- [cancelled before acquire] --> wake wave supervisor + queue if no writers remain
        --> [outermost entry & manifest present] unlock_shared_readonly_paths(...)
        --> yield (caller edits `shared/`, replaces staged files, or updates contract)
        --> [finally, outermost writer & contract active & not yet sealed]
            seal_readonly_integrity_manifest(...)
            +-- [seal error] --> relock prior paths + scheduler.trip_eval_fault(...)
        --> SharedHarnessRWLock.release_write()
            +-- [outermost 1 -> 0 exit] --> ensure_wave_supervisor() + notify_queue()

Lock-ordering invariant:
    Callers MUST NEVER acquire `SharedHarnessRWLock` write access while holding
    `scheduler.wave_dispatch_lock`. Wave dispatch only inspects `has_writer_or_waiting` or uses
    non-blocking `try_read_lock()` under `wave_dispatch_lock`, and subprocess runs acquire
    `read_lock()` only after releasing `wave_dispatch_lock`.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from collections import deque
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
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
    "StagedSharedFileUpdate",
    "apply_staged_shared_file_updates",
    "authorized_shared_edit_scope",
    "prepare_shared_file_updates",
    "restore_shared_files",
    "seal_contract_for_active_writer",
    "validate_contract_registration",
]


_DISALLOWED_SHARED_DST_CHARS: frozenset[str] = frozenset({'"', "'", "`", "\n", "\r", "\0"})
_DISALLOWED_SHARED_SRC_CHARS: frozenset[str] = frozenset({"\n", "\r", "\0"})


@dataclass(frozen=True, slots=True)
class StagedSharedFileUpdate:
    """Immutable validated replacement payload ready for atomic swap under `shared_rw_lock`."""

    dst: Path
    rel_path: str
    data: bytes
    exec_bit: bool


def _strip_outer_quotes(raw: str) -> str:
    """Strip surrounding whitespace and balanced outer quote/backtick pairs."""
    cleaned = raw.strip()
    while len(cleaned) >= 2 and cleaned[0] in "'\"`" and cleaned[-1] == cleaned[0]:
        cleaned = cleaned[1:-1].strip()
    return cleaned


class SharedHarnessRWLock:
    """Cancellation-safe, urgent-writer-preferring, owner-reentrant async RW lock for `shared/`.

    Multiple concurrent 0-token evaluations hold read locks (`acquire_read` / `read_lock` /
    `try_read_lock`) while exclusive `shared/` mutations (`STUDY_ENVIRONMENT`, fault repair,
    contract or staged file updates, and oversight `host_maintenance`) acquire writer-preferring
    exclusive access (`acquire_write`), letting active reads finish naturally while pausing new
    waves. Concurrent host diagnostics, off-lease profiling, and isolated staging run outside this
    lock and never block evaluation slots. Same-owner nested writes re-enter without deadlocking,
    and cancelling any waiting reader or writer cleans up its waiter queue entry cleanly.
    """

    def __init__(self) -> None:
        self._readers: int = 0
        self._active_writers: int = 0
        self._waiting_writers: int = 0
        self._write_owner: str | None = None
        self._write_task: asyncio.Task[object] | None = None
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

    def is_write_owner(self, owner_id: str | None) -> bool:
        """Return `True` when `owner_id` currently holds the exclusive write lock."""
        clean_owner = (owner_id or "").strip()
        return self._active_writers > 0 and bool(clean_owner) and self._write_owner == clean_owner

    def is_write_task(self, task: asyncio.Task[object] | None) -> bool:
        """Return `True` when `task` currently holds the outermost exclusive write lock."""
        return self._active_writers > 0 and task is not None and self._write_task is task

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
        """Release one shared read lock and wake queued writers or readers."""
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

    @asynccontextmanager
    async def try_read_lock(self) -> AsyncGenerator[bool]:
        """Attempt non-blocking read access without stalling behind active or queued writers."""
        if self._active_writers > 0 or self._waiting_writers > 0:
            yield False
            return
        self._readers += 1
        try:
            yield True
        finally:
            self.release_read()

    async def acquire_write(self, owner_id: str | None = None) -> bool:
        """Acquire urgent exclusive write access for `owner_id`; returns `True` on outermost entry."""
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
            self._write_task = asyncio.current_task()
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
            self._write_task = None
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
    """Validate contract env references and remote cleanup rules before arming 0-token waves."""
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


def prepare_shared_file_updates(
    file_updates: Mapping[str, str],
    *,
    session_directory: Path,
    shared_cache_root: Path | None = None,
) -> tuple[StagedSharedFileUpdate, ...]:
    """Validate and snapshot staged `shared/` replacements into immutable in-memory payloads.

    Strips balanced outer quotes/backticks on destination keys and source paths, rejects any
    embedded quotes or control characters in destination paths (preventing dirty directories such
    as `shared/"shared/`), enforces session/shared-cache root containment and symlink checks, and
    reads source bytes upfront so callers fail fast before acquiring `shared_rw_lock` or deferring.
    """
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    unres_shared_root = session_directory.expanduser() / "shared"
    allowed_roots = [session_root] + (
        [shared_cache_root.resolve()] if shared_cache_root is not None else []
    )
    staged: list[StagedSharedFileUpdate] = []
    seen_targets: set[Path] = set()

    for raw_dst, raw_src in file_updates.items():
        clean_src = _strip_outer_quotes(raw_src)
        if not clean_src or any(ch in _DISALLOWED_SHARED_SRC_CHARS for ch in clean_src):
            raise ValueError(f"Staged source path is empty or invalid: `{raw_src}`.")
        src_cand = Path(clean_src)
        if not src_cand.is_absolute():
            src_cand = session_root / clean_src
        if src_cand.is_symlink() or not src_cand.is_file():
            raise ValueError(f"Staged source must be a regular non-symlink file: `{raw_src}`.")
        src = src_cand.resolve()
        if not any(src.is_relative_to(root) for root in allowed_roots):
            raise ValueError(f"Staged source escapes session/shared-cache root: `{raw_src}`.")

        clean_dst = _strip_outer_quotes(raw_dst).replace("\\", "/")
        if not clean_dst or any(ch in _DISALLOWED_SHARED_DST_CHARS for ch in clean_dst):
            raise ValueError(
                f"Target path under `shared/` contains invalid quotes or control characters: "
                f"`{raw_dst}`."
            )
        dst_path = Path(clean_dst)
        rel_dst = ""
        if dst_path.is_absolute():
            for prefix in (shared_root, unres_shared_root):
                with suppress(ValueError):
                    rel_dst = dst_path.relative_to(prefix).as_posix()
                    break
        else:
            normalized = PurePosixPath(clean_dst).as_posix() if clean_dst else ""
            trimmed = normalized.lstrip("/").removeprefix("shared/")
            rel_dst = PurePosixPath(trimmed).as_posix() if trimmed else ""
        if (
            not rel_dst
            or rel_dst in (".", "shared")
            or ".." in PurePosixPath(rel_dst).parts
            or any(ch in _DISALLOWED_SHARED_DST_CHARS for ch in rel_dst)
        ):
            raise ValueError(f"Target path must stay cleanly inside `shared/`: `{raw_dst}`.")

        dst_cand = shared_root / rel_dst
        cur = dst_cand
        while cur != shared_root and cur != cur.parent:
            if cur.is_symlink():
                raise ValueError(f"Target path traverses or targets a symlink: `{raw_dst}`.")
            cur = cur.parent
        dst = dst_cand.resolve(strict=False)
        if dst == shared_root or not dst.is_relative_to(shared_root) or dst.is_dir():
            raise ValueError(f"Invalid target file inside `shared/`: `{raw_dst}`.")
        if src == dst or dst in seen_targets:
            raise ValueError(f"Self-replacing or duplicate `shared/` target: `{raw_dst}`.")
        seen_targets.add(dst)
        staged.append(
            StagedSharedFileUpdate(
                dst=dst,
                rel_path=dst.relative_to(session_root).as_posix(),
                data=src.read_bytes(),
                exec_bit=bool(os.lstat(src).st_mode & 0o111),
            )
        )
    return tuple(staged)


def apply_staged_shared_file_updates(
    updates: Sequence[StagedSharedFileUpdate],
    *,
    shared_root: Path,
) -> tuple[list[str], dict[Path, tuple[bytes, int] | None]]:
    """Atomically write validated `StagedSharedFileUpdate` entries under an active write lock."""
    resolved_shared = shared_root.resolve()
    snapshots: dict[Path, tuple[bytes, int] | None] = {}
    staged_tmps: list[tuple[Path, Path]] = []
    try:
        for entry in updates:
            dst = entry.dst
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            dst_existed = dst.is_file()
            orig_mode = (os.lstat(dst).st_mode & 0o777) if dst_existed else None
            snapshots[dst] = (
                (dst.read_bytes(), orig_mode) if (dst_existed and orig_mode is not None) else None
            )
            exec_bit = entry.exec_bit or bool((orig_mode or 0) & 0o111)
            tmp = dst.parent / f".{dst.name}.tmp-{secrets.token_hex(6)}"
            staged_tmps.append((tmp, dst))
            tmp.write_bytes(entry.data)
            os.chmod(tmp, 0o700 if exec_bit else 0o600)
        for tmp, dst in staged_tmps:
            os.replace(tmp, dst)
    except BaseException:
        for tmp, _ in staged_tmps:
            with suppress(OSError):
                tmp.unlink(missing_ok=True)
        restore_shared_files(snapshots, shared_root=resolved_shared)
        raise
    return [entry.rel_path for entry in updates], snapshots


def restore_shared_files(
    snapshots: Mapping[Path, tuple[bytes, int] | None],
    *,
    shared_root: Path | None = None,
) -> None:
    """Restore prior `shared/` file bytes and modes after a failed post-replacement seal."""
    resolved_shared = shared_root.resolve() if shared_root is not None else None
    for dst, snap in reversed(list(snapshots.items())):
        with suppress(OSError):
            if (
                resolved_shared is not None
                and dst.parent.is_dir()
                and dst.parent.resolve().is_relative_to(resolved_shared)
                and (os.lstat(dst.parent).st_mode & 0o200) == 0
            ):
                os.chmod(dst.parent, 0o700)
            if snap is None:
                dst.unlink(missing_ok=True)
                if resolved_shared is not None:
                    cur_dir = dst.parent
                    while cur_dir != resolved_shared and cur_dir.is_relative_to(resolved_shared):
                        if (
                            cur_dir.parent != resolved_shared
                            and cur_dir.parent.is_relative_to(resolved_shared)
                            and (os.lstat(cur_dir.parent).st_mode & 0o200) == 0
                        ):
                            with suppress(OSError):
                                os.chmod(cur_dir.parent, 0o700)
                        try:
                            cur_dir.rmdir()
                        except OSError:
                            break
                        cur_dir = cur_dir.parent
            else:
                data, mode = snap
                tmp = dst.parent / f".{dst.name}.restore-{secrets.token_hex(6)}"
                try:
                    tmp.write_bytes(data)
                    os.chmod(tmp, mode)
                    os.replace(tmp, dst)
                except BaseException:
                    with suppress(OSError):
                        tmp.unlink(missing_ok=True)
                    raise


async def seal_contract_for_active_writer(
    scheduler: DeterministicEvalScheduler,
    contract: DeterministicEvalContract,
) -> ReadonlyIntegrityManifest:
    """Seal `contract`'s read-only manifest while preserving outer-scope writeability if nested."""
    manifest = await asyncio.to_thread(
        seal_readonly_integrity_manifest,
        scheduler.workflow.session_directory,
        contract,
    )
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
) -> AsyncGenerator[None]:
    """Acquire exclusive `shared/` write access, unlock read-only bits, and re-seal on exit."""
    try:
        outermost_entry = await scheduler.shared_rw_lock.acquire_write(owner_id)
    except BaseException:
        if not scheduler.shared_rw_lock.has_writer_or_waiting:
            scheduler.ensure_wave_supervisor()
            scheduler.table.notify_queue()
        raise
    entry_epoch = scheduler.shared_write_epoch
    if outermost_entry:
        scheduler.outer_write_sealed = False
    unlock_interrupted = False
    yielded_cleanly = False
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
        yield
        yielded_cleanly = True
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
                elif not scheduler.outer_write_sealed:
                    try:
                        manifest = await asyncio.to_thread(
                            seal_readonly_integrity_manifest,
                            scheduler.workflow.session_directory,
                            scheduler.contract,
                        )
                        scheduler.readonly_manifest = manifest
                        scheduler.workflow.save_checkpoint()
                    except (ValueError, OSError) as seal_err:
                        if scheduler.readonly_manifest is not None:
                            with suppress(OSError):
                                relock_shared_readonly_paths(
                                    scheduler.workflow.session_directory,
                                    scheduler.readonly_manifest,
                                )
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
                if yielded_cleanly and scheduler.shared_write_epoch == entry_epoch:
                    scheduler.shared_write_epoch += 1
                scheduler.outer_write_sealed = False
                scheduler.ensure_wave_supervisor()
                scheduler.table.notify_queue()
