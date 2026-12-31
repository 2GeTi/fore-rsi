# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared result model, NDJSON stream readers, and process-tree runner for headless CLI turns."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil
from mcp.server.mcpserver.exceptions import ToolError

from forersi.config import user_pricing_path
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    iter_stream_lines,
    terminate_process_tree,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.lifecycle.windows_job import WindowsProcessJob

__all__ = [
    "DEFAULT_EPHEMERAL_TIMEOUT_SECONDS",
    "EphemeralSubagentError",
    "EphemeralSubagentResult",
    "iter_jsonl_dicts",
    "iter_ndjson_objects",
    "merge_ephemeral_results",
    "run_headless_cli",
    "spawn_headless_tree",
    "stop_headless_runner",
    "terminate_ephemeral_tree",
    "unpriced_budget_model_error",
    "wait_for_leader_exit",
    "write_headless_stdin",
]

DEFAULT_EPHEMERAL_TIMEOUT_SECONDS = 900
HEADLESS_DRAIN_TIMEOUT_SECONDS = 2.5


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
    completed_rounds: int = 0
    budget_exceeded: bool = False
    accumulated_cost_usd: float | None = None
    is_priced: bool = True


class EphemeralSubagentError(ToolError):
    """`ToolError` carrying partial token/cost usage consumed before a mid-run CLI failure."""

    def __init__(
        self,
        message: str,
        *,
        partial_result: EphemeralSubagentResult | None = None,
    ) -> None:
        """Attach `partial_result` so multi-account failover preserves spent budget and tokens."""
        super().__init__(message)
        self.partial_result = partial_result


def _has_token_usage(result: EphemeralSubagentResult) -> bool:
    return (
        max(0, result.input_tokens)
        + max(0, result.cache_read_tokens)
        + max(0, result.cache_write_tokens)
        + max(0, result.output_tokens)
    ) > 0


def merge_ephemeral_results(
    prior: EphemeralSubagentResult | None,
    current: EphemeralSubagentResult,
) -> EphemeralSubagentResult:
    """Combine partial token/cost usage from earlier failed-over profile attempts into `current`."""
    if prior is None:
        return current
    prior_has_tokens = _has_token_usage(prior)
    current_has_tokens = _has_token_usage(current)
    prior_has_provider = prior.provider_cost_usd is not None and prior.provider_cost_usd > 0.0
    current_has_provider = current.provider_cost_usd is not None and current.provider_cost_usd > 0.0
    missing_provider = (prior_has_tokens and not prior_has_provider) or (
        current_has_tokens and not current_has_provider
    )
    combined_provider = (prior.provider_cost_usd or 0.0) + (current.provider_cost_usd or 0.0)
    merged_provider_cost = (
        combined_provider if (combined_provider > 0.0 and not missing_provider) else None
    )

    missing_acc = (prior_has_tokens and prior.accumulated_cost_usd is None) or (
        current_has_tokens and current.accumulated_cost_usd is None
    )
    if (
        prior.accumulated_cost_usd is not None or current.accumulated_cost_usd is not None
    ) and not missing_acc:
        combined_acc: float | None = (prior.accumulated_cost_usd or 0.0) + (
            current.accumulated_cost_usd or 0.0
        )
    else:
        combined_acc = None
    return EphemeralSubagentResult(
        harness=current.harness,
        model=current.model or prior.model,
        output=current.output,
        input_tokens=prior.input_tokens + current.input_tokens,
        cache_read_tokens=prior.cache_read_tokens + current.cache_read_tokens,
        cache_write_tokens=prior.cache_write_tokens + current.cache_write_tokens,
        output_tokens=prior.output_tokens + current.output_tokens,
        provider_cost_usd=merged_provider_cost,
        timed_out=current.timed_out,
        completed_rounds=prior.completed_rounds + current.completed_rounds,
        budget_exceeded=prior.budget_exceeded or current.budget_exceeded,
        accumulated_cost_usd=combined_acc,
        is_priced=prior.is_priced and current.is_priced,
    )


def unpriced_budget_model_error(model_label: str) -> RuntimeError:
    """Build the single-source error raised when a USD budget cap meets an unpriced model."""
    return RuntimeError(
        f"Model {model_label} has no known USD token pricing in {user_pricing_path()}; "
        "cannot enforce a USD budget cap."
    )


async def run_headless_cli(
    command: Sequence[str],
    *,
    cwd: Path,
    stdin_text: str | None,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    stop_on_stdout_line: Callable[[str], bool] | None = None,
) -> tuple[str, str, int, bool]:
    """Run a headless CLI and return `(stdout, stderr, returncode, timed_out)`.

    Execution flow:
        spawn_headless_tree --> write_headless_stdin (if given) & stream/read stdout
            +-- `stop_on_stdout_line` returns True --> terminate_ephemeral_tree immediately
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
        stdout_stream = process.stdout
        stderr_stream = process.stderr
        stopped_early = False
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []

        async def consume_stdout() -> bytes:
            nonlocal stopped_early
            if stop_on_stdout_line is None:
                while chunk := await stdout_stream.read(65_536):
                    stdout_chunks.append(chunk)
                return b"".join(stdout_chunks)
            async for raw_line in iter_stream_lines(stdout_stream):
                stdout_chunks.append(raw_line + b"\n")
                if stop_on_stdout_line(raw_line.decode("utf-8", errors="replace")):
                    stopped_early = True
                    break
            return b"".join(stdout_chunks)

        async def consume_stderr() -> bytes:
            while chunk := await stderr_stream.read(65_536):
                stderr_chunks.append(chunk)
            return b"".join(stderr_chunks)

        async def discard_stream(stream: asyncio.StreamReader) -> None:
            with suppress(OSError, asyncio.CancelledError):
                while await stream.read(65_536):
                    pass

        async def terminate_and_unblock(*, discard_stdout: bool, discard_stderr: bool) -> None:
            drain_tasks: list[asyncio.Task[None]] = []
            if discard_stdout:
                drain_tasks.append(asyncio.create_task(discard_stream(stdout_stream)))
            if discard_stderr:
                drain_tasks.append(asyncio.create_task(discard_stream(stderr_stream)))
            try:
                await terminate_ephemeral_tree(process, job)
            finally:
                for task in drain_tasks:
                    if not task.done():
                        task.cancel()
                if drain_tasks:
                    await asyncio.gather(*drain_tasks, return_exceptions=True)

        out_task = asyncio.create_task(consume_stdout())
        err_task = asyncio.create_task(consume_stderr())
        feed_task: asyncio.Task[None] | None = None
        timed_out = False
        out_bytes = b""
        err_bytes = b""
        try:

            async def feed_and_wait() -> None:
                if stdin_text is not None:
                    await write_headless_stdin(process, stdin_text, append_newline=True)
                await wait_for_leader_exit(process)

            async def await_completion() -> None:
                nonlocal feed_task
                feed_task = asyncio.create_task(feed_and_wait())
                done, _ = await asyncio.wait(
                    (feed_task, out_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if out_task in done:
                    if out_task.cancelled():
                        raise asyncio.CancelledError
                    if (out_exc := out_task.exception()) is not None:
                        raise out_exc
                    if stopped_early:
                        return
                await feed_task

            try:
                if timeout_seconds is not None:
                    if timeout_seconds <= 0:
                        raise TimeoutError
                    async with asyncio.timeout(timeout_seconds):
                        await await_completion()
                else:
                    await await_completion()
            except TimeoutError:
                if not stopped_early:
                    timed_out = True
            finally:
                if feed_task is not None and not feed_task.done():
                    feed_task.cancel()
                    with suppress(BaseException):
                        await feed_task

            await terminate_and_unblock(
                discard_stdout=out_task.done(),
                discard_stderr=err_task.done(),
            )
            try:
                async with asyncio.timeout(HEADLESS_DRAIN_TIMEOUT_SECONDS):
                    out_bytes, err_bytes = await asyncio.gather(out_task, err_task)
            except TimeoutError:
                for reader in (out_task, err_task):
                    if not reader.done():
                        reader.cancel()
                out_res, err_res = await asyncio.gather(out_task, err_task, return_exceptions=True)
                if isinstance(out_res, BaseException) and not isinstance(
                    out_res, asyncio.CancelledError
                ):
                    raise out_res from None
                if isinstance(err_res, BaseException) and not isinstance(
                    err_res, asyncio.CancelledError
                ):
                    raise err_res from None
                out_bytes = out_res if isinstance(out_res, bytes) else b"".join(stdout_chunks)
                err_bytes = err_res if isinstance(err_res, bytes) else b"".join(stderr_chunks)
            if process.returncode is None:
                with suppress(TimeoutError, OSError):
                    async with asyncio.timeout(HEADLESS_DRAIN_TIMEOUT_SECONDS):
                        await process.wait()
        except BaseException:
            for reader in (out_task, err_task):
                if not reader.done():
                    reader.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            await terminate_and_unblock(discard_stdout=True, discard_stderr=True)
            raise
        finally:
            pending_tasks = [
                task
                for task in (feed_task, out_task, err_task)
                if task is not None and not task.done()
            ]
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            for task in (feed_task, out_task, err_task):
                if task is not None and task.done() and not task.cancelled():
                    with suppress(BaseException):
                        task.exception()
    return (
        out_bytes.decode("utf-8", errors="replace"),
        err_bytes.decode("utf-8", errors="replace"),
        process.returncode if process.returncode is not None else (-9 if timed_out else -1),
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
    process: asyncio.subprocess.Process | None = None
    creationflags = BACKGROUND_PROCESS_FLAGS
    if os.name == "nt":
        from forersi.agent_runtimes.lifecycle import windows_job

        job = windows_job.WindowsProcessJob()
        creationflags |= windows_job.CREATE_SUSPENDED
    child_env = dict(os.environ if env is None else env)
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            env=child_env,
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
        if process is not None:
            await terminate_process_tree(process, timeout=0.0, job=job)
        elif job is not None:
            with suppress(OSError):
                job.close()
        raise


async def write_headless_stdin(
    process: asyncio.subprocess.Process,
    text: str,
    *,
    append_newline: bool = False,
) -> None:
    """Write UTF-8 `text` to `process.stdin`, drain, and close cleanly without pipe errors."""
    stdin = process.stdin
    if stdin is None:
        return
    payload = text.encode("utf-8") + (b"\n" if append_newline else b"")
    try:
        with suppress(BrokenPipeError, ConnectionResetError, OSError):
            stdin.write(payload)
            await stdin.drain()
    finally:
        with suppress(OSError):
            if not stdin.is_closing():
                stdin.close()
    with suppress(BrokenPipeError, ConnectionResetError, OSError):
        await stdin.wait_closed()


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
    current_task = asyncio.current_task()
    should_await_runner = runner_task is not None and runner_task is not current_task
    if should_await_runner and runner_task is not None and not runner_task.done():
        runner_task.cancel()
    try:
        if process is not None:
            await terminate_ephemeral_tree(process, job)
        elif job is not None:
            with suppress(OSError):
                job.close()
    finally:
        if should_await_runner and runner_task is not None:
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
