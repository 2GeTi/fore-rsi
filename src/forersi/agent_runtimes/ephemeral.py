# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared result model, stateless failover runner, NDJSON stream readers, and process-tree control for headless CLI turns."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import psutil
from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SessionApiKeyEntry,
    active_account_profile_id,
    classify_profile_quota_or_auth_fault,
    clear_profile_quota_exhaustion,
    describe_session_auth,
    extract_quota_reset_timestamp,
    infer_enclosing_session_dir,
    is_burst_rate_limit_fault,
    parse_burst_retry_delay_seconds,
    probe_session_api_key_pool,
    record_profile_quota_exhausted,
    resolve_quota_exhaustion_key,
    select_ephemeral_session_api_key,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.usage.pricing import resolve_model_pricing
from forersi.config import AgentConfig, ReasoningEffort, user_pricing_path
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    close_asyncio_subprocess_transport,
    iter_stream_lines,
    terminate_process_tree,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

if TYPE_CHECKING:
    from forersi.agent_runtimes.lifecycle.windows_job import WindowsProcessJob

__all__ = [
    "DEFAULT_EPHEMERAL_TIMEOUT_SECONDS",
    "HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS",
    "EphemeralSubagentError",
    "EphemeralSubagentResult",
    "EphemeralSubagentRuntime",
    "close_headless_stdin",
    "finish_headless_turn_process",
    "iter_jsonl_dicts",
    "iter_ndjson_objects",
    "resolve_ephemeral_subagent_auth",
    "run_ephemeral_subagent_with_failover",
    "run_headless_cli",
    "spawn_headless_tree",
    "stop_headless_runner",
    "terminate_ephemeral_tree",
    "unpriced_budget_model_error",
    "wait_for_leader_exit",
    "write_headless_stdin",
]

DEFAULT_EPHEMERAL_TIMEOUT_SECONDS = 900
HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS = 2.0


class EphemeralSubagentRuntime(Protocol):
    """Structural contract for runtime classes exposing headless one-shot `run_ephemeral_subagent`."""

    @property
    def harness_name(self) -> str:
        """Canonical short harness identifier for this runtime class."""
        ...

    @property
    def supports_ephemeral_budget(self) -> bool:
        """Whether this runtime reports mid-run token usage to enforce `max_cost_usd`."""
        ...

    async def run_ephemeral_subagent(
        self,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
        extra_directories: Sequence[Path] = (),
        skill_directories: Sequence[Path] = (),
        read_only: bool = False,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
        profile_id: str | None = None,
    ) -> EphemeralSubagentResult:
        """Execute a headless one-shot ephemeral subagent turn without persisting sessions."""
        ...


class _BudgetCapableEphemeralRuntime(Protocol):
    """Structural contract for runtimes (`supports_ephemeral_budget = True`) enforcing mid-run USD caps."""

    async def resolve_ephemeral_model(
        self,
        executable: Path,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
        context_scope_root: Path | None = None,
    ) -> str | None:
        """Resolve the effective model identifier used by `run_ephemeral_subagent`."""
        ...

    async def run_ephemeral_subagent(
        self,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
        extra_directories: Sequence[Path] = (),
        skill_directories: Sequence[Path] = (),
        read_only: bool = False,
        max_cost_usd: float | None = None,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
        profile_id: str | None = None,
    ) -> EphemeralSubagentResult:
        """Execute a headless ephemeral subagent enforcing `max_cost_usd` mid-run."""
        ...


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


def _merge_ephemeral_results(
    prior: EphemeralSubagentResult | None,
    current: EphemeralSubagentResult,
) -> EphemeralSubagentResult:
    """Combine partial token/cost usage from earlier failed-over profile attempts into `current`."""
    if prior is None:
        return current
    combined_provider = (prior.provider_cost_usd or 0.0) + (current.provider_cost_usd or 0.0)
    if prior.accumulated_cost_usd is not None or current.accumulated_cost_usd is not None:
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
        provider_cost_usd=combined_provider if combined_provider > 0.0 else None,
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


async def run_ephemeral_subagent_with_failover(
    runtime_cls: EphemeralSubagentRuntime,
    executable: Path,
    *,
    prompt: str,
    cwd: Path,
    model: str | None = None,
    effort: ReasoningEffort | None = None,
    timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    extra_directories: Sequence[Path] = (),
    skill_directories: Sequence[Path] = (),
    read_only: bool = False,
    max_cost_usd: float | None = None,
    auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
    context_scope_root: Path | None = None,
) -> EphemeralSubagentResult:
    """Execute `runtime_cls.run_ephemeral_subagent`, preserving remaining time and USD budget across profile failover.

    Called by `workflow_runtimes.runtime.subworkflows.delegate_subagent` and
    `workflow_runtimes.workflow_check.cognitive_runner` for stateless one-shot subagent turns.
    Forwards caller-supplied `skill_directories` unchanged across all four backends so blind
    `read_only=True` checks (`skill_directories=()`) mount zero skills and isolate host personal
    skills while callers passing explicit read-only `skill_directories` get symmetric mounting.

    Failover flow:
        validate budget capability & schedule background OAuth pool probe
            --> loop: select profile/key --> check remaining timeout & USD budget
            --> runtime_cls.run_ephemeral_subagent(...)
                +-- success         --> _merge_ephemeral_results(prior_usage, attempt) --> return
                +-- burst 429 (<4)  --> sleep jittered backoff --> retry same profile
                +-- api_key fault   --> re-probe & quarantine unhealthy key --> retry healthy key
                +-- OAuth fault     --> record exhausted/auth_expired --> select next healthy profile
                                        +-- no healthy backup --> rollback temporary `*` auth_expired --> raise
    """
    from forersi.agent_runtimes.account_profiles import (
        list_session_enabled_profiles,
        select_ephemeral_session_oauth_profile,
    )
    from forersi.agent_runtimes.quota_monitor import schedule_session_pool_quota_probe

    effective_skill_dirs: tuple[Path, ...] = tuple(skill_directories)
    if max_cost_usd is not None and not runtime_cls.supports_ephemeral_budget:
        raise RuntimeError(
            f"Harness {runtime_cls.harness_name!r} does not report token usage mid-run and cannot "
            "enforce a USD budget cap."
        )
    started_at = time.monotonic()
    tried_profiles: set[str] = set()
    auth_expired_records: list[tuple[str, float]] = []
    burst_retries = 0
    key_failover_retries = 0
    harness_name = runtime_cls.harness_name
    harness_key = normalize_budget_harness_key(harness_name)
    supports_profiles = harness_key in ISOLATED_PROFILE_HARNESSES
    inferred_session = infer_enclosing_session_dir((context_scope_root, cwd, *extra_directories))
    shard_seed = f"{cwd}:{prompt[:256]}"
    prior_usage: EphemeralSubagentResult | None = None
    if supports_profiles and (
        describe_session_auth(harness_key, inferred_session, default_model=model).mode != "api_key"
    ):
        enabled_ephemeral = await asyncio.to_thread(
            list_session_enabled_profiles,
            harness_key,
            inferred_session,
        )
        if len(enabled_ephemeral) >= 2:
            schedule_session_pool_quota_probe(
                inferred_session,
                harness_key,
                enabled_ephemeral,
                model=model,
            )

    while True:
        if supports_profiles and (
            describe_session_auth(harness_key, inferred_session, default_model=model).mode
            != "api_key"
        ):
            current_profile = (
                await asyncio.to_thread(
                    select_ephemeral_session_oauth_profile,
                    harness_key,
                    (context_scope_root, cwd, *extra_directories),
                    shard_seed=shard_seed,
                    default_model=model,
                    exclude_profile_ids=tried_profiles,
                )
            )[0]
        else:
            current_profile = (
                active_account_profile_id(harness_key) if supports_profiles else "default"
            )
        tried_profiles.add(current_profile)
        if timeout_seconds is not None:
            remaining_timeout = timeout_seconds - (time.monotonic() - started_at)
            if remaining_timeout <= 0.0:
                return _merge_ephemeral_results(
                    prior_usage,
                    EphemeralSubagentResult(
                        harness=harness_name,
                        model=model,
                        output="",
                        timed_out=True,
                    ),
                )
        else:
            remaining_timeout = None

        resolved_model: str | None = None
        if max_cost_usd is not None:
            budget_runtime = cast(_BudgetCapableEphemeralRuntime, runtime_cls)
            try:
                resolved_model = await budget_runtime.resolve_ephemeral_model(
                    executable,
                    model=model,
                    timeout_seconds=remaining_timeout,
                    context_scope_root=inferred_session or context_scope_root or cwd,
                )
            except TimeoutError as exc:
                if (
                    timeout_seconds is not None
                    and (time.monotonic() - started_at) >= timeout_seconds
                ):
                    return _merge_ephemeral_results(
                        prior_usage,
                        EphemeralSubagentResult(
                            harness=harness_name,
                            model=model,
                            output="",
                            timed_out=True,
                        ),
                    )
                raise RuntimeError(
                    f"Timed out resolving effective {harness_name} model before USD budget check."
                ) from exc
            if resolved_model is None or resolve_model_pricing(resolved_model) is None:
                clean_requested = model.strip() if model and model.strip() else None
                model_label = (
                    repr(resolved_model)
                    if resolved_model
                    else (
                        repr(clean_requested)
                        if clean_requested
                        else f"default {harness_name} model"
                    )
                )
                raise unpriced_budget_model_error(model_label)
            spent_so_far = (
                prior_usage.accumulated_cost_usd
                if prior_usage is not None and prior_usage.accumulated_cost_usd is not None
                else 0.0
            )
            remaining_budget = max_cost_usd - spent_so_far
            if remaining_budget <= 0.0:
                assert prior_usage is not None
                return replace(prior_usage, output="", budget_exceeded=True)
            if timeout_seconds is not None:
                remaining_timeout = timeout_seconds - (time.monotonic() - started_at)
                if remaining_timeout <= 0.0:
                    return _merge_ephemeral_results(
                        prior_usage,
                        EphemeralSubagentResult(
                            harness=harness_name,
                            model=resolved_model or model,
                            output="",
                            timed_out=True,
                        ),
                    )
        else:
            remaining_budget = None

        try:
            if remaining_budget is not None:
                attempt_result = await cast(
                    _BudgetCapableEphemeralRuntime, runtime_cls
                ).run_ephemeral_subagent(
                    executable,
                    prompt=prompt,
                    cwd=cwd,
                    model=model,
                    effort=effort,
                    timeout_seconds=remaining_timeout,
                    extra_directories=extra_directories,
                    skill_directories=effective_skill_dirs,
                    read_only=read_only,
                    max_cost_usd=remaining_budget,
                    auto_compact_tokens=auto_compact_tokens,
                    context_scope_root=context_scope_root,
                    profile_id=current_profile if supports_profiles else None,
                )
            else:
                attempt_result = await runtime_cls.run_ephemeral_subagent(
                    executable,
                    prompt=prompt,
                    cwd=cwd,
                    model=model,
                    effort=effort,
                    timeout_seconds=remaining_timeout,
                    extra_directories=extra_directories,
                    skill_directories=effective_skill_dirs,
                    read_only=read_only,
                    auto_compact_tokens=auto_compact_tokens,
                    context_scope_root=context_scope_root,
                    profile_id=current_profile if supports_profiles else None,
                )
            merged = _merge_ephemeral_results(prior_usage, attempt_result)
            if (
                not attempt_result.timed_out
                and supports_profiles
                and current_profile != SIGNED_OUT_PROFILE_ID
                and describe_session_auth(harness_key, inferred_session, default_model=model).mode
                != "api_key"
            ):
                completed_now = time.time()
                await asyncio.to_thread(
                    clear_profile_quota_exhaustion,
                    harness_key,
                    current_profile,
                    only_auth_expired=True,
                    max_exhausted_at=completed_now,
                    now=completed_now,
                )
            return merged
        except ToolError as error:
            if isinstance(error, EphemeralSubagentError) and error.partial_result is not None:
                prior_usage = _merge_ephemeral_results(prior_usage, error.partial_result)
            if (
                max_cost_usd is not None
                and prior_usage is not None
                and (prior_usage.accumulated_cost_usd or 0.0) > max_cost_usd
            ):
                return replace(prior_usage, output="", budget_exceeded=True)
            if timeout_seconds is not None and (time.monotonic() - started_at) >= timeout_seconds:
                return _merge_ephemeral_results(
                    prior_usage,
                    EphemeralSubagentResult(
                        harness=harness_name,
                        model=model,
                        output="",
                        timed_out=True,
                    ),
                )
            detail = str(error)
            if is_burst_rate_limit_fault(detail) and burst_retries < 4:
                burst_retries += 1
                base_retry_delay = parse_burst_retry_delay_seconds(detail) or min(
                    45.0, 10.0 * (2 ** (burst_retries - 1))
                )
                retry_delay = base_retry_delay * random.uniform(0.85, 1.30)
                if (
                    timeout_seconds is None
                    or (time.monotonic() - started_at) + retry_delay < timeout_seconds
                ):
                    logger.warning(
                        "Ephemeral {} subagent hit per-minute burst rate limit on profile '{}' "
                        "(retry {}/4 in {:.1f}s): {}",
                        harness_name,
                        current_profile,
                        burst_retries,
                        retry_delay,
                        detail[:240],
                    )
                    await asyncio.sleep(retry_delay)
                    tried_profiles.discard(current_profile)
                    continue
            is_quota_fault, is_auth_fault = classify_profile_quota_or_auth_fault(detail)
            if is_quota_fault or is_auth_fault:
                session_snap = describe_session_auth(
                    harness_key, inferred_session, default_model=model
                )
                if (
                    session_snap.mode == "api_key"
                    and len(session_snap.all_keys) > 1
                    and key_failover_retries < len(session_snap.all_keys) - 1
                ):
                    report = await probe_session_api_key_pool(
                        harness_key,
                        inferred_session,
                        default_model=model,
                        use_cache=False,
                        persist_quarantine=True,
                    )
                    if report.healthy_entries:
                        key_failover_retries += 1
                        tried_profiles.discard(current_profile)
                        continue
                if (
                    supports_profiles
                    and session_snap.mode != "api_key"
                    and current_profile != SIGNED_OUT_PROFILE_ID
                ):
                    now = time.time()
                    live_model = (
                        prior_usage.model
                        if prior_usage is not None and prior_usage.model
                        else (resolved_model or model)
                    )
                    await asyncio.to_thread(
                        record_profile_quota_exhausted,
                        harness_key,
                        current_profile,
                        model=None if is_auth_fault else model,
                        runtime_model=None if is_auth_fault else live_model,
                        reason=detail,
                        resets_at=(
                            None
                            if is_auth_fault
                            else extract_quota_reset_timestamp(detail, now=now)
                        ),
                        auth_expired=is_auth_fault,
                        now=now,
                    )
                    if is_auth_fault:
                        auth_expired_records.append((current_profile, now))
                        target_model = live_model or model
                    else:
                        exhausted_key = resolve_quota_exhaustion_key(
                            harness_key,
                            model,
                            runtime_model=live_model,
                            reason=detail,
                        )
                        target_model = (
                            live_model
                            or model
                            or (exhausted_key if exhausted_key != "*" else None)
                        )
                    next_profile = (
                        await asyncio.to_thread(
                            select_ephemeral_session_oauth_profile,
                            harness_key,
                            (context_scope_root, cwd, *extra_directories),
                            shard_seed=shard_seed,
                            default_model=target_model,
                            exclude_profile_ids=tried_profiles,
                            allow_unassessed_fallback=False,
                            now=now,
                        )
                    )[0]
                    if (
                        next_profile
                        and next_profile != SIGNED_OUT_PROFILE_ID
                        and next_profile not in tried_profiles
                    ):
                        continue
                    for expired_pid, recorded_now in auth_expired_records:
                        await asyncio.to_thread(
                            clear_profile_quota_exhaustion,
                            harness_key,
                            expired_pid,
                            exact_key="*",
                            max_exhausted_at=recorded_now,
                            now=recorded_now,
                        )
            raise


def resolve_ephemeral_subagent_auth(
    harness_key: str,
    *,
    cwd: Path,
    context_scope_root: Path | None,
    extra_directories: Sequence[Path],
    prompt: str,
    model: str | None,
    profile_id: str | None,
) -> tuple[SessionApiKeyEntry | None, Path | None, str | None, dict[str, str | None]]:
    """Resolve `(key_entry, session_dir, effective_profile_id, key_overrides)` for ephemeral turns."""
    from forersi.agent_runtimes.account_profiles import select_ephemeral_session_oauth_profile

    shard_seed = f"{cwd}:{prompt[:256]}"
    scope_paths = (context_scope_root, cwd, *extra_directories)
    auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
        harness_key,
        scope_paths,
        shard_seed=shard_seed,
        default_model=model,
    )
    effective_profile = (
        profile_id
        if profile_id is not None
        else (
            select_ephemeral_session_oauth_profile(
                harness_key,
                scope_paths,
                shard_seed=shard_seed,
                default_model=model,
            )[0]
            if key_entry is None
            else None
        )
    )
    key_overrides = session_key_launch_overrides(
        harness_key,
        session_dir,
        entry=key_entry,
        auth_mode=auth_mode,
    )
    return key_entry, session_dir, effective_profile, key_overrides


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

        async def consume_stdout() -> bytes:
            nonlocal stopped_early
            if stop_on_stdout_line is None:
                return await stdout_stream.read()
            chunks: list[bytes] = []
            async for raw_line in iter_stream_lines(stdout_stream):
                chunks.append(raw_line + b"\n")
                if stop_on_stdout_line(raw_line.decode("utf-8", errors="replace")):
                    stopped_early = True
                    await terminate_ephemeral_tree(process, job)
                    break
            return b"".join(chunks)

        out_task = asyncio.create_task(consume_stdout())
        err_task = asyncio.create_task(stderr_stream.read())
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
                if not stopped_early:
                    timed_out = True
            await terminate_ephemeral_tree(process, job, close_transport=False)
            _, pending = await asyncio.wait(
                {out_task, err_task},
                timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
            )
            if pending:
                close_asyncio_subprocess_transport(process)
                _, pending = await asyncio.wait(pending, timeout=0.25)
            if pending:
                for reader in pending:
                    reader.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            out_bytes = (
                out_task.result()
                if out_task.done() and not out_task.cancelled() and out_task.exception() is None
                else b""
            )
            err_bytes = (
                err_task.result()
                if err_task.done() and not err_task.cancelled() and err_task.exception() is None
                else b""
            )
            close_asyncio_subprocess_transport(process)
            with suppress(TimeoutError, OSError, ProcessLookupError):
                await asyncio.wait_for(
                    process.wait(),
                    timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                )
        except BaseException:
            try:
                await terminate_ephemeral_tree(process, job, close_transport=True)
            finally:
                close_asyncio_subprocess_transport(process)
                for reader in (out_task, err_task):
                    if not reader.done():
                        reader.cancel()
                with suppress(TimeoutError, OSError):
                    await asyncio.wait_for(
                        asyncio.gather(out_task, err_task, return_exceptions=True),
                        timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                    )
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
    limit: int = 65_536,
) -> tuple[asyncio.subprocess.Process, WindowsProcessJob | None]:
    """Start an isolated POSIX process-group or Windows Job Object CLI process without a PTY."""
    job = None
    creationflags = BACKGROUND_PROCESS_FLAGS
    if os.name == "nt":
        from forersi.agent_runtimes.lifecycle import windows_job

        job = windows_job.WindowsProcessJob()
        creationflags |= windows_job.CREATE_SUSPENDED
    child_env = dict(os.environ if env is None else env)
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd),
            env=child_env,
            stdin=stdin_mode,
            stdout=stdout_mode,
            stderr=stderr_mode,
            limit=limit,
            start_new_session=(os.name != "nt"),
            creationflags=creationflags,
        )
        if job is not None:
            job.assign_and_resume(process.pid)
        return process, job
    except BaseException:
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError, OSError):
                process.kill()
            with suppress(BaseException):
                await asyncio.wait_for(process.wait(), timeout=2.0)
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


async def close_headless_stdin(
    process: asyncio.subprocess.Process,
    *,
    flush_timeout: float = 0.2,
) -> None:
    """Close `process.stdin` and briefly await transport close so EOF reaches the child promptly."""
    if process.stdin is None:
        return
    with suppress(OSError):
        if not process.stdin.is_closing():
            process.stdin.close()
    if flush_timeout > 0:
        with suppress(BrokenPipeError, ConnectionResetError, OSError, TimeoutError):
            async with asyncio.timeout(flush_timeout):
                await process.stdin.wait_closed()


async def finish_headless_turn_process(
    process: asyncio.subprocess.Process,
    job: WindowsProcessJob | None,
    *,
    stderr_task: asyncio.Task[bytes],
    harness_label: str,
    clean_result_received: bool,
    cancelled: bool,
    post_stop_settled: bool = False,
) -> tuple[bytes, bool]:
    """Close `stdin`, wait briefly for natural exit, escalate gracefully, drain stderr, and reap.

    Shared by headless `agy` and `claude` turn loops so both backends follow identical, bounded,
    zombie-free and FD-leak-free process-tree teardown. Returns `(err_bytes, leader_timed_out)`.

    Teardown sequence:
        close & flush `stdin`
            --> `wait_for_leader_exit(leader_grace)` (0.25s cancelled | 0.4s post-Stop | 0.6s clean result | 1.5s other)
            +-- exited cleanly --> `terminate_process_tree(timeout=0.0, close_transport=False)` to reap descendants
            +-- still alive    --> `terminate_process_tree(timeout=graceful_term, close_transport=False)` (`SIGTERM` -> `SIGKILL`)
            --> drain `stderr_task` (closing transport on timeout so buffered stderr flushes)
            --> `finally`: close subprocess transport (preventing Python 3.13 FD leaks) & close `job`
    """
    err_bytes = b""
    leader_timed_out = False
    try:
        await close_headless_stdin(process)
        if cancelled:
            leader_grace = 0.25
            graceful_term = 0.0
        elif post_stop_settled:
            leader_grace = 0.4
            graceful_term = 1.5
        elif clean_result_received:
            leader_grace = 0.6
            graceful_term = 1.0
        else:
            leader_grace = 1.5
            graceful_term = 1.5

        exited_cleanly = await wait_for_leader_exit(process, timeout=leader_grace)
        if not exited_cleanly:
            leader_timed_out = True
            if not cancelled:
                if clean_result_received or post_stop_settled:
                    logger.debug(
                        "{} headless leader PID {} still running {:.1f}s after completion; "
                        "sending graceful SIGTERM to process tree.",
                        harness_label,
                        process.pid,
                        leader_grace,
                    )
                else:
                    logger.warning(
                        "{} headless leader PID {} did not exit within {:.1f}s after stream EOF; "
                        "terminating process tree.",
                        harness_label,
                        process.pid,
                        leader_grace,
                    )
        await terminate_process_tree(
            process,
            timeout=0.0 if exited_cleanly else graceful_term,
            job=job,
            assume_pgrp_leader=(os.name != "nt"),
            close_transport=False,
        )
        done, _ = await asyncio.wait(
            {stderr_task},
            timeout=min(0.4, HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS),
        )
        if stderr_task not in done:
            close_asyncio_subprocess_transport(process)
            done, _ = await asyncio.wait({stderr_task}, timeout=0.2)
            if stderr_task not in done:
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
        err_bytes = (
            stderr_task.result()
            if stderr_task.done()
            and not stderr_task.cancelled()
            and stderr_task.exception() is None
            else b""
        )
    finally:
        try:
            if not stderr_task.done():
                stderr_task.cancel()
                with suppress(TimeoutError, OSError):
                    await asyncio.wait_for(
                        asyncio.gather(stderr_task, return_exceptions=True),
                        timeout=HEADLESS_STDERR_DRAIN_TIMEOUT_SECONDS,
                    )
        finally:
            close_asyncio_subprocess_transport(process)
            if job is not None:
                with suppress(OSError):
                    job.close()
    return err_bytes, leader_timed_out


async def wait_for_leader_exit(
    process: asyncio.subprocess.Process,
    *,
    timeout: float | None = None,
) -> bool:
    """Wait until the top-level CLI PID exits even if an orphaned child holds pipe FDs open.

    Returns `True` when the leader exited cleanly (or is already zombie/dead) before `timeout`, or
    `False` when a finite `timeout` elapsed while the leader was still alive so callers can
    immediately escalate to `terminate_process_tree`.
    """

    async def _poll_until_exit() -> None:
        poll_interval = 0.025
        while process.returncode is None:
            try:
                proc = psutil.Process(process.pid)
                if not proc.is_running() or proc.status() in (
                    psutil.STATUS_ZOMBIE,
                    psutil.STATUS_DEAD,
                ):
                    # Yield once so the event loop's child watcher (`PidfdChildWatcher`) can reap
                    # the exited leader and populate `process.returncode`.
                    await asyncio.sleep(0)
                    return
            except psutil.NoSuchProcess:
                await asyncio.sleep(0)
                return
            except psutil.Error:
                await process.wait()
                return
            await asyncio.sleep(poll_interval)
            poll_interval = min(0.05, poll_interval + 0.01)

    if timeout is None:
        await _poll_until_exit()
        return True
    try:
        async with asyncio.timeout(max(0.0, float(timeout))):
            await _poll_until_exit()
        return True
    except TimeoutError:
        return False


async def terminate_ephemeral_tree(
    process: asyncio.subprocess.Process,
    job: WindowsProcessJob | None,
    *,
    close_transport: bool = True,
) -> None:
    """Release the headless invocation's Windows job or POSIX process group immediately."""
    await terminate_process_tree(
        process,
        timeout=0.0,
        job=job,
        assume_pgrp_leader=(os.name != "nt"),
        close_transport=close_transport,
    )
