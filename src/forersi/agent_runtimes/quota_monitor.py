# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live CLI quota probing with per-account sharded locks and `#47` active-burn jitter refresh.

Delegates all window math, caching, exhaustion overlays, Desktop 20% 5h buffer, and waterfall
deadline ranking to public APIs in `account_profiles.quota_ledger`; owns strictly the async CLI
subprocess queries and single-flight background probe scheduling.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Any, BinaryIO
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.agent_runtimes.account_profiles.profile_store import (
    SavedAccountProfile,
    account_key,
    account_profile_lock_path,
    apply_harness_profile_environment,
    default_agy_installed_path,
    find_claude_cli,
    find_pi_cli,
    provision_profile_directory,
)
from forersi.agent_runtimes.account_profiles.quota_ledger import (
    CACHE_SECONDS,
    CODEX_SPARK_TIER_TOKENS,
    HEAVY_ACTIVE_BURN_REFRESH_SECONDS,
    HEAVY_ACTIVE_BURN_SEAT_THRESHOLD,
    AccountQuota,
    ProfileRunwayAssessment,
    QuotaReading,
    QuotaWindowPolicy,
    active_profile_weighted_loads,
    currency_pool_matches_model,
    depleted_quota_reset_timestamp,
    evaluate_profile_runway_slack,
    harness_model_matches_quota_key,
    has_depleted_model_bucket,
    is_profile_quota_healthy,
    peek_cached_account_quota,
    persist_quota_snapshot,
    quota_pool_matches_model,
    quota_window_policy_for_harness,
    read_fresh_quota_snapshot,
    should_probe_profile_quota,
)
from forersi.agent_runtimes.account_profiles.session_keys import is_offline_verification_sandbox
from forersi.agent_runtimes.ephemeral import run_headless_cli
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.isolation import (
    build_isolated_harness_env,
    isolated_harness_cli_flags,
)
from forersi.agent_runtimes.pi.quota import pi_balance_keys, query_pi_balances
from forersi.config import WorkflowConfig, user_state_dir
from forersi.sessions.location import owns_native_harness_storage
from forersi.utils.paths import (
    open_lock_file_handle,
    read_json_object,
    try_lock_file_nonblocking,
    unlock_file,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.subworkflows import resolve_root_owning_session_dir

__all__ = [
    "AccountQuota",
    "ProfileRunwayAssessment",
    "QuotaReading",
    "QuotaWindowPolicy",
    "currency_pool_matches_model",
    "ensure_session_pool_quotas_fresh",
    "evaluate_profile_runway_slack",
    "has_depleted_model_bucket",
    "is_profile_quota_healthy",
    "peek_cached_account_quota",
    "query_depleted_profile_reset_at",
    "quota_pool_matches_model",
    "quota_window_policy_for_harness",
    "refresh_account",
    "schedule_session_pool_quota_probe",
]

QUERY_TIMEOUT = 25
DEPLETED_REUSE_SECONDS = 15.0
DEPLETED_REUSE_JITTER_RANGE: tuple[float, float] = (0.80, 1.30)
_FAILED_PROBE_BACKOFF_SECONDS = 30.0
_MAX_PROFILE_LOCK_ENTRIES = 256

_PROBE_COOLDOWN_LOCK = threading.Lock()
_ON_DEMAND_PROBE_COOLDOWNS: OrderedDict[tuple[str, str], float] = OrderedDict()
_ON_DEMAND_PROFILE_LOCKS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, OrderedDict[tuple[str, str], asyncio.Lock]
] = WeakKeyDictionary()
_BACKGROUND_PROBE_TASKS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str, str, tuple[str, ...]], asyncio.Task[None]]
] = WeakKeyDictionary()
_RUNNING_PROBE_TASKS: set[asyncio.Task[None]] = set()


def _discard_running_probe_task(task: asyncio.Task[None]) -> None:
    with _PROBE_COOLDOWN_LOCK:
        _RUNNING_PROBE_TASKS.discard(task)


def _record_probe_cooldown(lock_key: tuple[str, str], next_allowed_at: float) -> None:
    with _PROBE_COOLDOWN_LOCK:
        _ON_DEMAND_PROBE_COOLDOWNS[lock_key] = next_allowed_at
        _ON_DEMAND_PROBE_COOLDOWNS.move_to_end(lock_key)
        while len(_ON_DEMAND_PROBE_COOLDOWNS) > _MAX_PROFILE_LOCK_ENTRIES:
            _ON_DEMAND_PROBE_COOLDOWNS.popitem(last=False)


def _get_on_demand_profile_lock(lock_key: tuple[str, str]) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    with _PROBE_COOLDOWN_LOCK:
        loop_locks = _ON_DEMAND_PROFILE_LOCKS.get(loop)
        if loop_locks is None:
            loop_locks = OrderedDict()
            _ON_DEMAND_PROFILE_LOCKS[loop] = loop_locks
    lock = loop_locks.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        loop_locks[lock_key] = lock
    else:
        loop_locks.move_to_end(lock_key)
    if len(loop_locks) > _MAX_PROFILE_LOCK_ENTRIES:
        for candidate_key in list(loop_locks):
            if len(loop_locks) <= _MAX_PROFILE_LOCK_ENTRIES:
                break
            if candidate_key != lock_key and not loop_locks[candidate_key].locked():
                loop_locks.pop(candidate_key, None)
    return lock


async def refresh_account(
    directory: Path,
    harness: str,
    *,
    profile_id: str | None = None,
    root_session_directory: Path | None = None,
    requested: float = 0,
    on_checking: Callable[[], None] | None = None,
) -> AccountQuota | None:
    """Check one signed-in account on demand under a per-account sharded lock."""
    normalized = normalize_budget_harness_key(harness)
    if not await asyncio.to_thread(_local_session, directory, root_session_directory):
        return None
    login_key, credentials = await asyncio.to_thread(_quota_login, normalized, profile_id)
    if not login_key:
        return None
    if cached := await asyncio.to_thread(
        read_fresh_quota_snapshot,
        normalized,
        profile_id=profile_id,
        expected_key=login_key,
        requested_at=requested,
    ):
        return cached
    if on_checking:
        on_checking()

    pre_wait_snapshot = await asyncio.to_thread(
        peek_cached_account_quota,
        normalized,
        profile_id=profile_id,
    )
    pre_wait_checked = pre_wait_snapshot.checked if pre_wait_snapshot is not None else 0.0
    lock_path = account_profile_lock_path(normalized, profile_id, scope="quota_probe")
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = await asyncio.to_thread(open_lock_file_handle, lock_path)
    locked = False
    try:
        waited = False
        async with asyncio.timeout(QUERY_TIMEOUT + 10):
            while not (locked := await asyncio.to_thread(try_lock_file_nonblocking, handle)):
                waited = True
                await asyncio.sleep(random.uniform(0.08, 0.18))
        if (
            waited
            and login_key != (await asyncio.to_thread(_quota_login, normalized, profile_id))[0]
        ):
            return None
        if cached := await asyncio.to_thread(
            read_fresh_quota_snapshot,
            normalized,
            profile_id=profile_id,
            expected_key=login_key,
            requested_at=requested,
        ):
            return cached
        # Coalesce cross-process waiters when the previous lock holder just completed a fresh
        # probe whose `checked_at=probe_started_at` slightly predates this waiter's `requested`.
        if waited:
            post_wait = await asyncio.to_thread(
                read_fresh_quota_snapshot,
                normalized,
                profile_id=profile_id,
                expected_key=login_key,
                requested_at=0.0,
            )
            if (
                post_wait is not None
                and post_wait.checked > pre_wait_checked
                and post_wait.checked >= max(0.0, requested - QUERY_TIMEOUT)
            ):
                return post_wait
        query_failed = False
        probe_started_at = time()
        try:
            if normalized == "pi":
                readings = [
                    QuotaReading(pool=label, remaining=amount, unit=unit)
                    for label, amount, unit in await query_pi_balances(credentials)
                ]
            else:
                readings = await _query_account_windows(normalized, profile_id=profile_id)
        except Exception as error:
            logger.debug(
                "Quota query for {} failed ({}: {})",
                normalized,
                type(error).__name__,
                error,
            )
            query_failed = True
            readings = []
        if login_key != (await asyncio.to_thread(_quota_login, normalized, profile_id))[0]:
            return None
        has_valid_readings = any(
            row.resets_at is None or row.resets_at > probe_started_at for row in readings
        )
        if query_failed or not has_valid_readings:
            existing_cached = await asyncio.to_thread(
                peek_cached_account_quota,
                normalized,
                profile_id=profile_id,
            )
            if query_failed or (existing_cached is not None and existing_cached.readings):
                # Never overwrite a valid cached 5h/weekly snapshot with a failed or empty probe.
                _record_probe_cooldown(
                    (normalized, profile_id or "default"),
                    time() + _FAILED_PROBE_BACKOFF_SECONDS,
                )
                return existing_cached
        return await asyncio.to_thread(
            persist_quota_snapshot,
            normalized,
            profile_id=profile_id,
            account_id_key=login_key,
            readings=readings,
            checked_at=probe_started_at,
        )
    finally:
        await asyncio.shield(asyncio.to_thread(_close_lock, handle, locked))


async def ensure_session_pool_quotas_fresh(
    session_directory: Path | None,
    harness_key: str,
    profiles: Sequence[SavedAccountProfile],
    *,
    model: str | None = None,
    only_profile_ids: Sequence[str] | None = None,
    min_checked_at: float = 0.0,
) -> None:
    """Refresh missing, newly-reset, or actively-burning quota snapshots with light jitter (#47)."""
    normalized = normalize_budget_harness_key(harness_key)
    if (
        session_directory is None
        or normalized not in ("antigravity", "codex", "claude")
        or is_offline_verification_sandbox()
        or not profiles
    ):
        return
    target_filter = set(only_profile_ids) if only_profile_ids is not None else None
    active_profile_loads = await asyncio.to_thread(active_profile_weighted_loads, normalized)
    active_profile_ids = frozenset(active_profile_loads)

    async def _probe_single(profile: SavedAccountProfile, delay_index: int) -> None:
        if target_filter is not None and profile.profile_id not in target_filter:
            return
        now_initial = time()
        matching_exhausted = [
            reset_at
            for exhausted_key, reset_at in profile.exhausted_models
            if harness_model_matches_quota_key(
                normalized,
                model,
                exhausted_key,
                profile_id=profile.profile_id,
                profile_dir=profile.config_directory,
                is_default_profile=(profile.profile_id == "default"),
            )
        ]
        # Skip routine background probes only while every matching exhaustion has a known future
        # reset deadline; always probe on manual/explicit refreshes or once a reset has elapsed.
        if (
            min_checked_at <= 0.0
            and matching_exhausted
            and all(
                reset_at is not None and reset_at > now_initial for reset_at in matching_exhausted
            )
        ):
            return
        elapsed_resets = [
            reset_at
            for reset_at in matching_exhausted
            if reset_at is not None and reset_at <= now_initial
        ]
        effective_min_checked_at = max(min_checked_at, max(elapsed_resets, default=0.0))
        lock_key = (normalized, profile.profile_id)
        profile_lock = _get_on_demand_profile_lock(lock_key)
        async with profile_lock:
            now = time()
            needs_probe = await asyncio.to_thread(
                should_probe_profile_quota,
                normalized,
                profile,
                active_profile_ids=active_profile_ids,
                active_profile_loads=active_profile_loads,
                now=now,
                min_checked_at=effective_min_checked_at,
            )
            if not needs_probe:
                return
            with _PROBE_COOLDOWN_LOCK:
                next_allowed = _ON_DEMAND_PROBE_COOLDOWNS.get(lock_key, 0.0)
            if effective_min_checked_at <= 0.0 and now < next_allowed:
                return
            if delay_index > 0 or effective_min_checked_at > 0.0:
                await asyncio.sleep(random.uniform(0.35, 1.05))
            weighted_load = active_profile_loads.get(profile.profile_id, 0.0)
            cooldown_seconds = (
                HEAVY_ACTIVE_BURN_REFRESH_SECONDS * random.uniform(0.86, 1.14)
                if weighted_load >= HEAVY_ACTIVE_BURN_SEAT_THRESHOLD
                else CACHE_SECONDS * random.uniform(0.85, 1.25)
            )
            _record_probe_cooldown(lock_key, time() + cooldown_seconds)
            if effective_min_checked_at > 0.0:
                requested_at = effective_min_checked_at
            elif weighted_load >= HEAVY_ACTIVE_BURN_SEAT_THRESHOLD:
                requested_at = max(0.0, now - HEAVY_ACTIVE_BURN_REFRESH_SECONDS * 0.5)
            else:
                requested_at = 0.0
            await refresh_account(
                session_directory,
                normalized,
                profile_id=profile.profile_id,
                requested=requested_at,
            )

    await asyncio.gather(*(_probe_single(profile, index) for index, profile in enumerate(profiles)))


def schedule_session_pool_quota_probe(
    session_directory: Path | None,
    harness_key: str,
    profiles: Sequence[SavedAccountProfile],
    *,
    model: str | None = None,
    only_profile_ids: Sequence[str] | None = None,
    min_checked_at: float = 0.0,
) -> asyncio.Task[None] | None:
    """Schedule a non-blocking single-flight background quota refresh off the turn critical path."""
    normalized = normalize_budget_harness_key(harness_key)
    if (
        session_directory is None
        or normalized not in ("antigravity", "codex", "claude")
        or is_offline_verification_sandbox()
        or not profiles
    ):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    filter_tuple = tuple(sorted(set(only_profile_ids))) if only_profile_ids is not None else ()
    task_key = (normalized, str(session_directory), filter_tuple)
    with _PROBE_COOLDOWN_LOCK:
        loop_tasks = _BACKGROUND_PROBE_TASKS.get(loop)
        if loop_tasks is None:
            loop_tasks = {}
            _BACKGROUND_PROBE_TASKS[loop] = loop_tasks
    if (
        (existing := loop_tasks.get(task_key)) is not None
        and not existing.done()
        and min_checked_at <= 0.0
    ):
        return existing
    profile_snapshot = tuple(profiles)

    async def _runner() -> None:
        try:
            await ensure_session_pool_quotas_fresh(
                session_directory,
                normalized,
                profile_snapshot,
                model=model,
                only_profile_ids=filter_tuple if only_profile_ids is not None else None,
                min_checked_at=min_checked_at,
            )
        except Exception as error:
            logger.debug(
                "Background quota probe for {} skipped ({}: {})",
                normalized,
                type(error).__name__,
                error,
            )
        finally:
            if loop_tasks.get(task_key) is task:
                loop_tasks.pop(task_key, None)

    task = loop.create_task(_runner())
    with _PROBE_COOLDOWN_LOCK:
        _RUNNING_PROBE_TASKS.add(task)
    task.add_done_callback(_discard_running_probe_task)
    loop_tasks[task_key] = task
    return task


async def query_depleted_profile_reset_at(
    directory: Path, harness: str, profile_id: str, *, model: str | None = None
) -> float | None:
    """Query `quota_monitor` live for `(harness, profile_id)`, coalescing concurrent exhaustion probes."""
    normalized = normalize_budget_harness_key(harness)
    now = time()
    reuse = DEPLETED_REUSE_SECONDS * random.uniform(*DEPLETED_REUSE_JITTER_RANGE)
    quota = await refresh_account(
        directory, normalized, profile_id=profile_id, requested=max(0.0, now - reuse)
    )
    reset_at = depleted_quota_reset_timestamp(quota, model=model, now=now, harness=normalized)
    if reset_at is None and quota is not None and quota.checked < now:
        quota = await refresh_account(directory, normalized, profile_id=profile_id, requested=now)
        reset_at = depleted_quota_reset_timestamp(quota, model=model, now=now, harness=normalized)
    return reset_at


def parse_account_windows(harness: str, payload: dict[str, Any]) -> list[QuotaReading]:
    """Normalize native CLI quota JSON into `QuotaReading` rows without guessing missing windows."""
    windows: list[QuotaReading] = []

    def rows(value: object) -> Iterator[dict[str, Any]]:
        if isinstance(value, list):
            yield from (row for row in value if isinstance(row, dict))

    def record(pool: object, minutes: object, value: object, reset: object) -> None:
        is_fraction = harness == "antigravity"
        if (
            not isinstance(pool, str)
            or type(minutes) is not int
            or minutes <= 0
            or isinstance(value, bool)
            or not isinstance(value, float | int)
            or not math.isfinite(value)
            or value < 0
            or (is_fraction and value > 1)
        ):
            return
        with suppress(ValueError):
            windows.append(
                QuotaReading(
                    pool=pool,
                    minutes=minutes,
                    remaining=value * 100 if is_fraction else max(0, 100 - value),
                    resets_at=_reset_timestamp(reset),
                )
            )

    if harness == "codex":
        pools = payload.get("rateLimitsByLimitId")
        pools = pools if isinstance(pools, dict) and pools else {"codex": payload.get("rateLimits")}
        for limit_key, pool in pools.items():
            if isinstance(pool, dict):
                raw_id = str(pool.get("limitId") or limit_key or "codex").strip()
                raw_name = str(pool.get("limitName") or "").strip()
                is_spark = bool(
                    set(re.findall(r"[a-z0-9]+", f"{raw_id} {raw_name}".lower()))
                    & CODEX_SPARK_TIER_TOKENS
                )
                pool_id = "codex-spark" if is_spark else raw_id
                for window_name in ("primary", "secondary"):
                    if isinstance(window := pool.get(window_name), dict):
                        record(
                            pool_id,
                            window.get("windowDurationMins"),
                            window.get("usedPercent"),
                            window.get("resetsAt"),
                        )
    elif harness == "antigravity" and payload.get("status") == "SUCCESS":
        command = payload.get("command")
        data = command.get("data") if isinstance(command, dict) else None
        for group in rows(data.get("groups") if isinstance(data, dict) else None):
            for bucket in rows(group.get("buckets")):
                record(
                    bucket.get("id"),
                    {"weekly": 10080, "5h": 300, "daily": 1440}.get(str(bucket.get("window"))),
                    bucket.get("remaining_fraction"),
                    bucket.get("reset_time"),
                )
    elif harness == "claude":
        report = payload.get("usage_report")
        rates = report.get("rate_limits") if isinstance(report, dict) else None
        for row in rows(rates.get("limits") if isinstance(rates, dict) else None):
            kind = str(row.get("kind"))
            minutes = {"session": 300, "weekly_all": 10080, "weekly_scoped": 10080}.get(kind)
            pool_id = "claude"
            if kind == "weekly_scoped":
                if not isinstance(scope := row.get("scope"), dict):
                    continue
                labels = [
                    str(part["display_name"])
                    for part in (scope.get("model"), scope.get("surface"))
                    if isinstance(part, dict) and part.get("display_name")
                ]
                pool_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", "-".join(labels)).strip("-")
            record(pool_id, minutes, row.get("percent"), row.get("resets_at"))
    return windows


# -------------------------------------------------------------------------
# Internal CLI subprocess execution & locking helpers
# -------------------------------------------------------------------------


def _close_lock(handle: BinaryIO, locked: bool) -> None:
    try:
        if locked:
            unlock_file(handle)
    finally:
        handle.close()


def _quota_login(harness: str, profile_id: str | None = None) -> tuple[str, dict[str, str]]:
    if harness != "pi":
        return account_key(harness, profile_id=profile_id), {}
    if find_pi_cli() is None:
        return "", {}
    keys = pi_balance_keys(profile_id=profile_id)
    return (sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() if keys else ""), keys


def _local_session(directory: Path, root_session_directory: Path | None = None) -> bool:
    directory = directory.resolve()
    root = resolve_root_owning_session_dir(root_session_directory or directory)
    record = (
        read_json_object(
            root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    if record.get("state") not in ("running", "stopped", "completed", "failed", "interrupted"):
        return False
    mirrors = (user_state_dir() / "remote_sessions").resolve()
    return all(
        not candidate.is_relative_to(mirrors) and owns_native_harness_storage(candidate)
        for candidate in {root, directory}
    )


async def _query_account_windows(
    harness: str, *, profile_id: str | None = None
) -> list[QuotaReading]:
    if harness == "codex":
        from forersi.agent_runtimes.codex.app_server import CodexAppServer
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        if (executable := await asyncio.to_thread(CodexAgentRuntime.find_executable)) is None:
            raise RuntimeError("Codex CLI executable not found for quota probe.")
        codex_home = await asyncio.to_thread(provision_profile_directory, "codex", profile_id)
        server = CodexAppServer()
        try:
            async with asyncio.timeout(QUERY_TIMEOUT):
                await server.start(
                    executable,
                    [],
                    codex_home=str(codex_home),
                    isolation_mode="quota_probe",
                )
                payload = await server.request("account/rateLimits/read", {})
                if not isinstance(payload, dict):
                    raise RuntimeError("Codex quota query returned invalid payload.")
                windows = parse_account_windows(harness, payload)
                if not windows:
                    raise RuntimeError("Codex quota query returned empty rate-limit payload.")
                return windows
        finally:
            await server.close()
    if harness == "antigravity":
        executable = await asyncio.to_thread(
            find_installed_cli, "agy", default_agy_installed_path()
        )
        args: tuple[str, ...] = ("usage", "--json")
    elif harness == "claude":
        if not await asyncio.to_thread(account_key, "claude", profile_id=profile_id):
            return []
        executable = await asyncio.to_thread(find_claude_cli)
        args = (
            "-p",
            "/usage",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--tools",
            "",
            *isolated_harness_cli_flags("claude"),
        )
    else:
        return []
    if executable is None:
        raise RuntimeError(f"{harness} CLI executable not found for quota probe.")
    env = build_isolated_harness_env(
        harness,
        mode="quota_probe",
        base_env=apply_harness_profile_environment(harness, os.environ, profile_id=profile_id),
    )
    home = Path.home()
    if harness == "claude":
        version_text, _, exit_code, timed_out = await run_headless_cli(
            [str(executable), "--version"],
            cwd=home,
            stdin_text=None,
            env=env,
            timeout_seconds=10,
        )
        if timed_out:
            raise TimeoutError("Timed out checking Claude CLI version for quota probe.")
        if exit_code:
            raise RuntimeError(f"Claude CLI --version exited with code {exit_code}.")
        version_match = re.match(r"v?(\d+)\.(\d+)\.(\d+)\b", version_text.strip())
        if not version_match or tuple(map(int, version_match.groups())) < (2, 1, 273):
            return []
    stdout, _, exit_code, timed_out = await run_headless_cli(
        [str(executable), *args],
        cwd=home,
        stdin_text=None,
        env=env,
        timeout_seconds=QUERY_TIMEOUT,
    )
    if timed_out:
        raise TimeoutError(f"Timed out querying {harness} quota windows.")
    if exit_code:
        raise RuntimeError(f"{harness} quota query exited with code {exit_code}.")
    saw_valid_envelope = False
    for line in stdout.splitlines() if harness == "claude" else [stdout]:
        with suppress(ValueError, RecursionError):
            if isinstance(payload := json.loads(line), dict):
                if (harness == "antigravity" and payload.get("status") == "SUCCESS") or (
                    harness == "claude" and isinstance(payload.get("usage_report"), dict)
                ):
                    saw_valid_envelope = True
                if windows := parse_account_windows(harness, payload):
                    return windows
    if not saw_valid_envelope:
        raise RuntimeError(f"{harness} quota query returned unparseable or unsuccessful output.")
    return []


def _reset_timestamp(value: object) -> int | None:
    with suppress(ValueError, OSError, OverflowError):
        if type(value) is int and value > 0:
            datetime.fromtimestamp(value)
            return value
        if isinstance(value, str) and (stamp := datetime.fromisoformat(value)).tzinfo is not None:
            return int(stamp.timestamp())
    return None
