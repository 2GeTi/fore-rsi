# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared result model and process-tree runner for headless CLI turns and ephemeral subagents."""

import asyncio
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

if TYPE_CHECKING:
    from .windows_job import WindowsProcessJob

__all__ = [
    "DEFAULT_EPHEMERAL_TIMEOUT_SECONDS",
    "EphemeralSubagentResult",
    "run_headless_cli",
    "spawn_headless_tree",
    "terminate_ephemeral_tree",
    "wait_for_leader_exit",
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
        spawn_headless_tree --> write stdin_text (if given) --> wait_for_leader_exit (bounded)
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
                asyncio.subprocess.PIPE
                if stdin_text is not None
                else asyncio.subprocess.DEVNULL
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
                if stdin_text is not None and process.stdin is not None:
                    with suppress(BrokenPipeError, ConnectionResetError):
                        process.stdin.write(stdin_text.encode("utf-8") + b"\n")
                        await process.stdin.drain()
                    process.stdin.close()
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
) -> tuple[asyncio.subprocess.Process, "WindowsProcessJob | None"]:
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
    process: asyncio.subprocess.Process, job: "WindowsProcessJob | None",
) -> None:
    """Release the headless invocation's Windows job or POSIX process group before draining output."""
    if job is not None:
        job.close()
        if process.returncode is None:
            # The process may still be suspended if job assignment failed during startup.
            with suppress(ProcessLookupError, OSError):
                process.kill()
        return

    children: list[psutil.Process] = []
    with suppress(psutil.Error, OSError):
        children = psutil.Process(process.pid).children(recursive=True)
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
    if sys.platform != "win32":
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(process.pid, signal.SIGKILL)
    for child in children:
        with suppress(psutil.Error, OSError):
            child.kill()
    if children:
        with suppress(psutil.Error, OSError):
            await asyncio.to_thread(psutil.wait_procs, children, timeout=0.5)
