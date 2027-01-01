# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-platform background process flags, tree termination, PID timestamps, and line reads."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Protocol

import psutil

__all__ = [
    "BACKGROUND_PROCESS_FLAGS",
    "CloseableProcessJob",
    "is_pid_alive",
    "iter_stream_lines",
    "process_create_time",
    "read_stream_line",
    "terminate_local_pid_tree_sync",
    "terminate_process_tree",
]

BACKGROUND_PROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class CloseableProcessJob(Protocol):
    """Protocol for Win32 kill-on-close process job handles (`WindowsProcessJob`)."""

    def close(self) -> None:
        """Close the job handle and terminate all contained processes."""


def is_pid_alive(pid: int | None) -> bool:
    """Return `True` when local `pid` exists and has not exited (treats POSIX zombies as dead)."""
    if pid is None or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except (psutil.AccessDenied, PermissionError):
        return True
    except (psutil.Error, OSError, ValueError, OverflowError):
        return False


async def _run_windows_taskkill_tree(pid: int, *, timeout: float = 2.5) -> None:
    killer: asyncio.subprocess.Process | None = None
    try:
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/T",
            "/F",
            "/PID",
            str(pid),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        async with asyncio.timeout(timeout):
            await killer.wait()
    except (TimeoutError, OSError):
        pass
    finally:
        if killer is not None and killer.returncode is None:
            with suppress(ProcessLookupError, OSError):
                killer.kill()
            await _reap_process_shielded(killer, timeout=1.0)


def _reap_direct_posix_child(
    pid: int,
    *,
    proc: psutil.Process | None = None,
) -> None:
    """Non-blockingly reap a direct POSIX child `pid` so zero `<defunct>` zombies linger."""
    if sys.platform == "win32" or pid <= 0:
        return
    host_pid = os.getpid()
    try:
        target = proc if proc is not None else psutil.Process(pid)
        if proc is not None and not target.is_running():
            return
        if target.ppid() != host_pid:
            return
    except (psutil.Error, OSError):
        return
    with suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)


def _signal_posix_groups(
    pids: list[int],
    sig: signal.Signals,
    *,
    host_pgid: int | None,
) -> None:
    """Send `sig` to each safe non-host process group containing `pids`."""
    if sys.platform == "win32":
        return
    signalled_pgids: set[int] = set()
    for target_pid in pids:
        if target_pid <= 0:
            continue
        pgid: int | None = None
        with suppress(ProcessLookupError, PermissionError, OSError):
            pgid = os.getpgid(target_pid)
        if pgid is not None and pgid > 0 and pgid != host_pgid and pgid not in signalled_pgids:
            signalled_pgids.add(pgid)
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, sig)


def _run_windows_taskkill_tree_sync(pid: int, *, timeout: float = 2.5) -> None:
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def terminate_local_pid_tree_sync(
    pid: int | None,
    *,
    grace_seconds: float = 1.5,
) -> bool:
    """Synchronously terminate a detached local `pid` and its recursive children with zero zombies."""
    host_pid = os.getpid()
    if pid is None or pid <= 0 or pid == host_pid:
        return True

    host_pgid: int | None = None
    is_safe_pgrp_leader = False
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            host_pgid = os.getpgid(host_pid)
        if pid != host_pgid:
            try:
                is_safe_pgrp_leader = os.getpgid(pid) == pid
            except ProcessLookupError:
                # Leader already exited/reaped; still signal `pgid == pid` in case
                # `start_new_session=True` left reparented grandchildren in its process group.
                is_safe_pgrp_leader = True
            except (PermissionError, OSError):
                is_safe_pgrp_leader = False

    if not is_pid_alive(pid):
        if sys.platform != "win32":
            if is_safe_pgrp_leader:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGKILL)
            _reap_direct_posix_child(pid)
        return True

    seen_children: dict[int, psutil.Process] = {}
    root_proc: psutil.Process | None = None
    with suppress(psutil.Error, OSError):
        root_proc = psutil.Process(pid)
        for child in root_proc.children(recursive=True):
            if child.pid != host_pid:
                seen_children.setdefault(child.pid, child)

    if grace_seconds > 0:
        if sys.platform != "win32":
            with suppress(ProcessLookupError, PermissionError, OSError):
                (os.killpg if is_safe_pgrp_leader else os.kill)(pid, signal.SIGTERM)
            _signal_posix_groups(list(seen_children), signal.SIGTERM, host_pgid=host_pgid)
        elif root_proc is not None:
            with suppress(psutil.Error, OSError):
                root_proc.terminate()
        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.terminate()
        if wait_targets := [
            *seen_children.values(),
            *([root_proc] if root_proc is not None else []),
        ]:
            with suppress(psutil.Error, OSError):
                psutil.wait_procs(wait_targets, timeout=grace_seconds)

    if is_pid_alive(pid) or any(is_pid_alive(cid) for cid in seen_children):
        for _ in range(2):
            if root_proc is not None:
                with suppress(psutil.Error, OSError):
                    for child in root_proc.children(recursive=True):
                        if child.pid != host_pid:
                            seen_children.setdefault(child.pid, child)
            for existing_child in list(seen_children.values()):
                with suppress(psutil.Error, OSError):
                    for grandchild in existing_child.children(recursive=True):
                        if grandchild.pid != host_pid:
                            seen_children.setdefault(grandchild.pid, grandchild)
            if sys.platform == "win32":
                _run_windows_taskkill_tree_sync(pid, timeout=2.5)
            else:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    (os.killpg if is_safe_pgrp_leader else os.kill)(pid, signal.SIGKILL)
                _signal_posix_groups(list(seen_children), signal.SIGKILL, host_pgid=host_pgid)
            for child in seen_children.values():
                with suppress(psutil.Error, OSError):
                    child.kill()
            if wait_targets := [
                *seen_children.values(),
                *([root_proc] if root_proc is not None else []),
            ]:
                with suppress(psutil.Error, OSError):
                    psutil.wait_procs(wait_targets, timeout=1.0)
            if not is_pid_alive(pid) and not any(is_pid_alive(cid) for cid in seen_children):
                break
    elif sys.platform != "win32" and is_safe_pgrp_leader:
        # Leader and tracked children exited during `SIGTERM`; still `SIGKILL` `pgid == pid`
        # so reparented grandchildren spawned before exit cannot survive.
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)

    _reap_direct_posix_child(pid, proc=root_proc)
    for cid, child_proc in seen_children.items():
        _reap_direct_posix_child(cid, proc=child_proc)
    return not is_pid_alive(pid)


async def _reap_process_shielded(
    process: asyncio.subprocess.Process,
    *,
    timeout: float = 5.0,
) -> None:
    """Reap `process` with a bounded shielded wait while preserving external `CancelledError`."""
    if process.returncode is not None:
        return
    wait_task = asyncio.create_task(process.wait())
    cancelled = False
    try:
        async with asyncio.timeout(timeout):
            await asyncio.shield(wait_task)
    except asyncio.CancelledError:
        cancelled = True
        with suppress(TimeoutError, OSError, asyncio.CancelledError):
            async with asyncio.timeout(min(timeout, 2.0)):
                await asyncio.shield(wait_task)
    except (TimeoutError, OSError):
        pass
    finally:
        if not wait_task.done():
            wait_task.cancel()
        with suppress(asyncio.CancelledError, OSError):
            await wait_task
    if cancelled:
        raise asyncio.CancelledError


async def terminate_process_tree(
    process: asyncio.subprocess.Process,
    *,
    timeout: float = 0.8,
    job: CloseableProcessJob | None = None,
) -> None:
    """Terminate `process` and all descendant tool/subagent processes with zero `<defunct>` zombies.

    Called by `CodexAppServer.close`, `terminate_ephemeral_tree`, and `AgentRuntime` mid-turn
    preemption / kick handlers. Captures recursive descendants (including children that started
    their own session/process group) before signalling `process`, kills every group and leaf, and
    always reaps the leader via a shielded bounded `process.wait()`.

    Termination flow:
        snapshot `psutil` descendants --> `timeout > 0`? graceful `SIGTERM` (pgrp + sub-pgrps)
            --> await `process.wait()` up to `timeout`
            --> `finally`: close Win32 `job` / `taskkill /T /F` on Windows or `SIGKILL` pgrps on POSIX
            --> kill all captured & newly spawned descendants --> shielded bounded `process.wait()`
    """
    pid = process.pid
    host_pid = os.getpid()
    host_pgid: int | None = None
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            host_pgid = os.getpgid(host_pid)

    seen_children: dict[int, psutil.Process] = {}

    def snapshot_descendants() -> None:
        with suppress(psutil.Error, OSError):
            for child in psutil.Process(pid).children(recursive=True):
                if child.pid != host_pid:
                    seen_children.setdefault(child.pid, child)
        for existing_child in list(seen_children.values()):
            with suppress(psutil.Error, OSError):
                for grandchild in existing_child.children(recursive=True):
                    if grandchild.pid != host_pid:
                        seen_children.setdefault(grandchild.pid, grandchild)

    snapshot_descendants()
    is_pgrp_leader = False
    if sys.platform != "win32" and pid > 0 and pid != host_pgid:
        try:
            leader_pgid = os.getpgid(pid)
            is_pgrp_leader = leader_pgid == pid
        except ProcessLookupError:
            # Leader already exited/reaped; still signal `pgid == pid` in case
            # `start_new_session=True` left reparented grandchildren in its process group.
            is_pgrp_leader = True
        except (PermissionError, OSError):
            is_pgrp_leader = False

    try:
        if process.returncode is None and timeout > 0:
            if sys.platform != "win32":
                if is_pgrp_leader:
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(pid, signal.SIGTERM)
                _signal_posix_groups(list(seen_children), signal.SIGTERM, host_pgid=host_pgid)
            with suppress(ProcessLookupError, OSError):
                process.terminate()
            with suppress(TimeoutError, ProcessLookupError, OSError):
                async with asyncio.timeout(timeout):
                    await process.wait()
    finally:
        snapshot_descendants()
        if job is not None:
            with suppress(OSError):
                job.close()
        cleanup_cancelled = False
        if sys.platform == "win32":
            if process.returncode is None or seen_children:
                try:
                    await _run_windows_taskkill_tree(pid, timeout=2.0)
                except asyncio.CancelledError:
                    cleanup_cancelled = True
        else:
            if is_pgrp_leader:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGKILL)
            _signal_posix_groups([pid, *seen_children], signal.SIGKILL, host_pgid=host_pgid)

        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.kill()
        if process.returncode is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
        try:
            await _reap_process_shielded(process, timeout=5.0)
        except asyncio.CancelledError:
            cleanup_cancelled = True
        if seen_children:
            if not cleanup_cancelled:
                with suppress(psutil.Error, OSError):
                    try:
                        await asyncio.to_thread(
                            psutil.wait_procs,
                            list(seen_children.values()),
                            timeout=1.0,
                        )
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
            for cid, child_proc in seen_children.items():
                _reap_direct_posix_child(cid, proc=child_proc)
        if cleanup_cancelled:
            raise asyncio.CancelledError


def process_create_time(process: psutil.Process) -> float:
    """Return an NTP- and sleep-invariant creation timestamp for `process`.

    On macOS, Darwin's `kinfo_proc` creation timestamp (`p_starttime`) is fixed at fork time,
    whereas `sysctl kern.boottime` shifts across background NTP clock adjustments (`timed`) and
    sleep/wake cycles. `psutil` captures `INIT_BOOT_TIME` once at import time and adds
    `boot_time() - INIT_BOOT_TIME` inside `Process.create_time()` whenever `abs(diff) >= 1`,
    causing long-lived viewers or hosts started before a `kern.boottime` shift to compute an
    offset timestamp that mismatches `runtime/workflow.json`. Reading
    `_proc.create_time(monotonic=True)` on Darwin returns the unadjusted kernel `p_starttime`
    directly.
    """
    if sys.platform == "darwin":
        raw_proc = getattr(process, "_proc", None)
        raw_create_time = getattr(raw_proc, "create_time", None)
        if callable(raw_create_time):
            try:
                return float(raw_create_time(monotonic=True))
            except TypeError:
                pass
    return float(process.create_time())


async def read_stream_line(
    stream: asyncio.StreamReader,
    *,
    max_line_bytes: int | None = None,
) -> bytes:
    """Read one newline-terminated line from `stream` without `StreamReader.readline`'s 64 KiB cap.

    Drains `LimitOverrunError.consumed` prefix slices directly from `stream`'s internal buffer so
    arbitrarily large JSON-RPC / SSH sync lines succeed without discarding pipelined follow-up
    lines already buffered in `stream`.

    Read flow:
        loop `stream.readuntil(b"\\n")`
            +-- delimiter matched    --> enforce optional `max_line_bytes` --> return complete line
            +-- `LimitOverrunError`  --> `stream.read(consumed)` prefix --> accumulate & continue
            +-- `IncompleteReadError`--> return `b""` on clean EOF or final unterminated tail
    """
    chunks: list[bytes] = []
    accumulated_bytes = 0
    while True:
        try:
            tail_chunk = await stream.readuntil(b"\n")
            accumulated_bytes += len(tail_chunk)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes without newline terminator."
                )
            if not chunks:
                return tail_chunk
            chunks.append(tail_chunk)
            return b"".join(chunks)
        except asyncio.IncompleteReadError as incomplete_error:
            if not chunks and not incomplete_error.partial:
                return b""
            chunks.append(incomplete_error.partial)
            accumulated_bytes += len(incomplete_error.partial)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes before stream EOF."
                ) from None
            return b"".join(chunks)
        except asyncio.LimitOverrunError as overrun_error:
            prefix_chunk = await stream.read(overrun_error.consumed)
            if not prefix_chunk:
                return b"".join(chunks)
            chunks.append(prefix_chunk)
            accumulated_bytes += len(prefix_chunk)
            if max_line_bytes is not None and accumulated_bytes > max_line_bytes:
                raise RuntimeError(
                    f"Stream line exceeded {max_line_bytes} bytes without newline terminator."
                ) from None


async def iter_stream_lines(
    stream: asyncio.StreamReader,
    *,
    read_timeout: float | None = None,
    chunk_size: int = 65_536,
    max_line_bytes: int | None = 64 * 1024 * 1024,
) -> AsyncIterator[bytes]:
    """Yield newline-delimited byte lines from `stream`, enforcing optional idle timeout and max line cap.

    Called by headless CLI adapters (`claude`, `agy`) to consume large NDJSON stdout frames while
    aborting promptly if a subprocess stalls without emitting output for `read_timeout` seconds or
    emits a runaway newline-free burst past `max_line_bytes`. Yields any non-empty trailing partial
    line before EOF.
    """
    buffer = bytearray()
    while True:
        read_coro = stream.read(chunk_size)
        try:
            chunk = (
                await asyncio.wait_for(read_coro, timeout=read_timeout)
                if read_timeout is not None
                else await read_coro
            )
        except TimeoutError as error:
            if buffer:
                tail = bytes(buffer)
                buffer.clear()
                yield tail
            raise error
        if not chunk:
            break
        buffer.extend(chunk)
        while (newline_index := buffer.find(b"\n")) != -1:
            line = bytes(buffer[:newline_index])
            del buffer[: newline_index + 1]
            yield line
        if max_line_bytes is not None and len(buffer) > max_line_bytes:
            raise RuntimeError(
                f"Stream line exceeded {max_line_bytes} bytes without newline terminator."
            )
    if buffer:
        yield bytes(buffer)
