# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared result model, NDJSON stream readers, and process-tree runner for headless CLI turns."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    iter_stream_lines,
    terminate_process_tree,
)

if TYPE_CHECKING:
    from .windows_job import WindowsProcessJob

__all__ = [
    "DEFAULT_EPHEMERAL_TIMEOUT_SECONDS",
    "EphemeralSubagentResult",
    "iter_jsonl_dicts",
    "iter_ndjson_objects",
    "run_headless_cli",
    "spawn_headless_tree",
    "stop_headless_runner",
    "terminate_ephemeral_tree",
    "wait_for_leader_exit",
    "write_headless_stdin",
]

DEFAULT_EPHEMERAL_TIMEOUT_SECONDS = 900


@dataclass(frozen=True)
class EphemeralSubagentResult:
    """Normalized output text and token/cost telemetry returned by one ephemeral CLI run."""

    harness: str
    model: str | None
    output: str
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    provider_cost_usd: float | None = None
    timed_out: bool = False


async def run_headless_cli(
    command: Sequence[str],
    *,
    cwd: Path,
    stdin_text: str | None,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
) -> tuple[str, str, int, bool]:
    """Run a headless CLI and return `(stdout, stderr, returncode, timed_out)`.

    Execution flow:
        spawn_headless_tree --> write_headless_stdin (if given) --> wait_for_leader_exit (bounded)
            +-- TimeoutError --> terminate_ephemeral_tree --> drain partial stdout/stderr --> timed_out=True
            +-- normal exit  --> terminate_ephemeral_tree --> drain stdout/stderr         --> timed_out=False
            +-- CancelledError / error --> terminate_ephemeral_tree & cancel pipe readers --> re-raise
    """
    with ExitStack() as resources:
        process, job = await spawn_headless_tree(
            command,
            cwd=cwd,
            env=env,
            stdin_mode=(
                asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL
            ),
            stdout_mode=asyncio.subprocess.PIPE,
            stderr_mode=asyncio.subprocess.PIPE,
        )
        if job is not None:
            resources.callback(job.close)
        assert process.stdout is not None and process.stderr is not None
        out_task = asyncio.create_task(process.stdout.read())
        err_task = asyncio.create_task(process.stderr.read())
        timed_out = False
        try:

            async def feed_and_wait() -> None:
                if stdin_text is not None:
                    await write_headless_stdin(process, stdin_text, append_newline=True)
                await wait_for_leader_exit(process)

            try:
                if timeout_seconds is not None and timeout_seconds > 0:
                    async with asyncio.timeout(timeout_seconds):
                        await feed_and_wait()
                else:
                    await feed_and_wait()
            except TimeoutError:
                timed_out = True
            await terminate_ephemeral_tree(process, job)
            out_bytes, err_bytes = await asyncio.gather(out_task, err_task)
            await process.wait()
        except BaseException:
            await terminate_ephemeral_tree(process, job)
            for reader in (out_task, err_task):
                if not reader.done():
                    reader.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            with suppress(BaseException):
                await process.wait()
            raise
    return (
        out_bytes.decode("utf-8", errors="replace"),
        err_bytes.decode("utf-8", errors="replace"),
        process.returncode if process.returncode is not None else (-9 if timed_out else 0),
        timed_out,
    )


async def spawn_headless_tree(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    stdin_mode: int | None = asyncio.subprocess.DEVNULL,
    stdout_mode: int | None = asyncio.subprocess.PIPE,
    stderr_mode: int | None = asyncio.subprocess.PIPE,
) -> tuple[asyncio.subprocess.Process, WindowsProcessJob | None]:
    """Start an isolated POSIX process-group or Windows Job Object CLI process without a PTY."""
    job = None
    creationflags = BACKGROUND_PROCESS_FLAGS
    if os.name == "nt":
        from . import windows_job

        job = windows_job.WindowsProcessJob()
        creationflags |= windows_job.CREATE_SUSPENDED
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
            stdin=stdin_mode,
            stdout=stdout_mode,
            stderr=stderr_mode,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )
        if job is not None:
            job.assign_and_resume(process.pid)
        return process, job
    except BaseException:
        if job is not None:
            job.close()
        raise


async def write_headless_stdin(
    process: asyncio.subprocess.Process,
    text: str,
    *,
    append_newline: bool = False,
) -> None:
    """Write UTF-8 `text` to `process.stdin`, drain, and close cleanly without pipe errors."""
    if process.stdin is None:
        return
    payload = text.encode("utf-8") + (b"\n" if append_newline else b"")
    with suppress(BrokenPipeError, ConnectionResetError, OSError):
        process.stdin.write(payload)
        await process.stdin.drain()
    with suppress(OSError):
        process.stdin.close()
    with suppress(BrokenPipeError, ConnectionResetError, OSError):
        await process.stdin.wait_closed()


async def iter_ndjson_objects(
    stream: asyncio.StreamReader,
    *,
    idle_timeout: float | None = None,
    stall_message: str = "Headless CLI stream stalled without output.",
) -> AsyncIterator[dict[str, object]]:
    """Yield decoded JSON dictionary events from an NDJSON `stream` with optional idle stall check."""
    try:
        async for raw_line in iter_stream_lines(stream, read_timeout=idle_timeout):
            stripped = raw_line.decode("utf-8", errors="replace").strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                yield parsed
    except TimeoutError as error:
        raise RuntimeError(stall_message) from error


def iter_jsonl_dicts(raw_text: str) -> Iterator[dict[str, object]]:
    """Yield JSON dictionary rows from multi-line JSONL `raw_text`, skipping non-JSON noise lines."""
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            yield parsed


async def stop_headless_runner(
    runner_task: asyncio.Task[None] | None,
    process: asyncio.subprocess.Process | None,
    job: WindowsProcessJob | None = None,
) -> None:
    """Cancel an in-flight headless turn runner task and reap its subprocess tree deterministically."""
    if (
        runner_task is not None
        and runner_task is not asyncio.current_task()
        and not runner_task.done()
    ):
        runner_task.cancel()
    if process is not None and process.returncode is None:
        await terminate_ephemeral_tree(process, job)
    if runner_task is not None and runner_task is not asyncio.current_task():
        await asyncio.gather(runner_task, return_exceptions=True)


async def wait_for_leader_exit(process: asyncio.subprocess.Process) -> None:
    """Return once the top-level CLI PID exits even if an orphaned child holds pipe FDs open."""
    while process.returncode is None:
        try:
            proc = psutil.Process(process.pid)
            if not proc.is_running() or proc.status() in (
                psutil.STATUS_ZOMBIE,
                psutil.STATUS_DEAD,
            ):
                return
        except psutil.NoSuchProcess:
            return
        except psutil.Error:
            await process.wait()
            return
        await asyncio.sleep(0.05)


async def terminate_ephemeral_tree(
    process: asyncio.subprocess.Process,
    job: WindowsProcessJob | None,
) -> None:
    """Release the headless invocation's Windows job or POSIX process group immediately."""
    await terminate_process_tree(process, timeout=0.0, job=job)
