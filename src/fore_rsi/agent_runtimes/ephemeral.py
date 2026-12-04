# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared result model and process-tree runner for headless ephemeral CLI subagents."""

import asyncio
import os
import signal
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import psutil

from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "EphemeralSubagentResult",
    "run_headless_cli",
]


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


async def run_headless_cli(
    command: Sequence[str],
    *,
    cwd: Path,
    stdin_text: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, int]:
    """Run a non-interactive CLI in an isolated process group and reap all descendants on exit."""
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name != "nt"),
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    assert process.stdout is not None and process.stderr is not None
    out_task = asyncio.create_task(process.stdout.read())
    err_task = asyncio.create_task(process.stderr.read())
    try:
        if stdin_text is not None and process.stdin is not None:
            with suppress(BrokenPipeError, ConnectionResetError):
                process.stdin.write(stdin_text.encode("utf-8") + b"\n")
                await process.stdin.drain()
            process.stdin.close()
        await wait_for_leader_exit(process)
        await terminate_ephemeral_tree(process)
        out_bytes, err_bytes = await asyncio.gather(out_task, err_task)
        await process.wait()
    except BaseException:
        await terminate_ephemeral_tree(process)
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
        process.returncode or 0,
    )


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


async def terminate_ephemeral_tree(process: asyncio.subprocess.Process) -> None:
    """Kill `process` and any surviving child processes in its session/tree."""
    children: list[psutil.Process] = []
    with suppress(psutil.Error, OSError):
        children = psutil.Process(process.pid).children(recursive=True)
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
    if os.name != "nt":
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(process.pid, signal.SIGKILL)
    for child in children:
        with suppress(psutil.Error, OSError):
            child.kill()
    if children:
        with suppress(psutil.Error, OSError):
            await asyncio.to_thread(psutil.wait_procs, children, timeout=0.5)
