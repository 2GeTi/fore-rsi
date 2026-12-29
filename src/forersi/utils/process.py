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
    "terminate_local_pid_tree",
    "terminate_process_tree",
]

BACKGROUND_PROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


class CloseableProcessJob(Protocol):
    """Protocol for Win32 kill-on-close process job handles (`WindowsProcessJob`)."""

    def close(self) -> None:
        """Close the job handle and terminate all contained processes."""


def is_pid_alive(pid: int | None) -> bool:
    """Return `True` when local `pid` exists and has not exited."""
    if pid is None or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        return psutil.pid_exists(pid)
    except PermissionError:
        return True
    except (OSError, ValueError, OverflowError):
        return False


async def _run_windows_taskkill_tree(pid: int, *, timeout: float = 2.5) -> None:
    with suppress(OSError):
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
        with suppress(TimeoutError, OSError):
            async with asyncio.timeout(timeout):
                await killer.wait()


async def terminate_local_pid_tree(
    pid: int | None,
    *,
    grace_seconds: float = 1.5,
) -> bool:
    """Terminate a detached local `pid` and its recursive children across macOS, Linux, and Windows."""
    host_pid = os.getpid()
    if pid is None or pid <= 0 or pid == host_pid or not is_pid_alive(pid):
        return True

    seen_children: dict[int, psutil.Process] = {}
    root_proc: psutil.Process | None = None
    with suppress(psutil.Error, OSError):
        root_proc = psutil.Process(pid)
        for child in root_proc.children(recursive=True):
            if child.pid != host_pid:
                seen_children.setdefault(child.pid, child)

    is_safe_pgrp_leader = False
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            is_safe_pgrp_leader = os.getpgid(pid) == pid and os.getpgid(pid) != os.getpgid(host_pid)

    if grace_seconds > 0:
        if sys.platform != "win32":
            with suppress(ProcessLookupError, PermissionError, OSError):
                (os.killpg if is_safe_pgrp_leader else os.kill)(pid, signal.SIGTERM)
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
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=grace_seconds)

    if is_pid_alive(pid) or any(is_pid_alive(cid) for cid in seen_children):
        if root_proc is not None:
            with suppress(psutil.Error, OSError):
                for child in root_proc.children(recursive=True):
                    if child.pid != host_pid:
                        seen_children.setdefault(child.pid, child)
        if sys.platform == "win32":
            await _run_windows_taskkill_tree(pid, timeout=2.5)
        else:
            with suppress(ProcessLookupError, PermissionError, OSError):
                (os.killpg if is_safe_pgrp_leader else os.kill)(pid, signal.SIGKILL)
        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.kill()
        if wait_targets := [
            *seen_children.values(),
            *([root_proc] if root_proc is not None else []),
        ]:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(psutil.wait_procs, wait_targets, timeout=1.0)
    return not is_pid_alive(pid)


async def terminate_process_tree(
    process: asyncio.subprocess.Process,
    *,
    timeout: float = 0.8,
    job: CloseableProcessJob | None = None,
    assume_pgrp_leader: bool = False,
) -> None:
    """Terminate `process` and all descendant tool/subagent processes across macOS, Linux, and Windows.

    Called by `CodexAppServer.close`, `terminate_ephemeral_tree`, and `AgentRuntime` mid-turn
    preemption / kick handlers. Captures recursive descendants before signalling `process` so child
    tools re-parented on leader exit are still reaped.

    Termination flow:
        snapshot `psutil` descendants --> `timeout > 0`? graceful `SIGTERM` (process group if leader)
            --> await `process.wait()` up to `timeout`
            --> `finally`: close Win32 `job` / `taskkill /T /F` on Windows or `SIGKILL` pgrp on POSIX
            --> kill all captured & newly spawned `psutil` descendants --> reap leader & children
    """
    if job is not None and timeout <= 0:
        with suppress(OSError):
            job.close()
        if process.returncode is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
        with suppress(BaseException):
            await process.wait()
        return

    pid = process.pid
    seen_children: dict[int, psutil.Process] = {}

    def snapshot_descendants() -> None:
        with suppress(psutil.Error, OSError):
            for child in psutil.Process(pid).children(recursive=True):
                seen_children.setdefault(child.pid, child)

    snapshot_descendants()
    is_pgrp_leader = False
    if sys.platform != "win32":
        host_pgid = -1
        with suppress(ProcessLookupError, PermissionError, OSError):
            host_pgid = os.getpgid(os.getpid())
        try:
            is_pgrp_leader = os.getpgid(pid) == pid and pid != host_pgid
        except ProcessLookupError:
            # POSIX retains a process group ID until its last surviving member exits, so a
            # leader launched with `start_new_session=True` can safely reap orphaned descendants
            # via `os.killpg(pid, SIGKILL)` even after the leader itself was already reaped.
            is_pgrp_leader = assume_pgrp_leader and pid > 0 and pid != host_pgid
        except (PermissionError, OSError):
            is_pgrp_leader = False

    try:
        if process.returncode is None and timeout > 0:
            if sys.platform != "win32" and is_pgrp_leader:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pid, signal.SIGTERM)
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
        if sys.platform == "win32":
            if process.returncode is None or seen_children:
                await _run_windows_taskkill_tree(pid, timeout=2.0)
        elif is_pgrp_leader:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pid, signal.SIGKILL)

        for child in seen_children.values():
            with suppress(psutil.Error, OSError):
                child.kill()
        if process.returncode is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
        with suppress(BaseException):
            await process.wait()
        if seen_children:
            with suppress(psutil.Error, OSError):
                await asyncio.to_thread(
                    psutil.wait_procs,
                    list(seen_children.values()),
                    timeout=1.0,
                )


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
) -> AsyncIterator[bytes]:
    """Yield newline-delimited byte lines from `stream` without buffer caps, enforcing optional idle timeout.

    Called by headless CLI adapters (`claude`, `agy`) to consume arbitrarily large NDJSON stdout
    frames while aborting promptly if a subprocess stalls without emitting output for `read_timeout`
    seconds. Yields any non-empty trailing partial line before EOF.
    """
    buffer = bytearray()
    while True:
        read_coro = stream.read(chunk_size)
        chunk = (
            await asyncio.wait_for(read_coro, timeout=read_timeout)
            if read_timeout is not None
            else await read_coro
        )
        if not chunk:
            break
        buffer.extend(chunk)
        while (newline_index := buffer.find(b"\n")) != -1:
            line = bytes(buffer[:newline_index])
            del buffer[: newline_index + 1]
            yield line
    if buffer:
        yield bytes(buffer)
