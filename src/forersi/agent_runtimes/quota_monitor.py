# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""On-demand account quota for the local budget panel, isolated from session usage."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import time
from typing import Any, BinaryIO, Literal, cast

from loguru import logger
from pydantic import BaseModel, Field

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    account_key,
    apply_harness_profile_environment,
    clear_profile_quota_exhaustion,
    default_harness_config_dir,
    find_claude_cli,
    find_pi_cli,
    isolated_profiles_directory,
    profile_exhausted_models,
    read_json_dict,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.account_profiles.inspection import inspect_profile_directory
from forersi.agent_runtimes.account_profiles.provisioning import (
    is_promoted_profile_dir,
    resolve_effective_profile_id,
)
from forersi.agent_runtimes.antigravity.auth_gate import agy_probe_environment
from forersi.agent_runtimes.ephemeral import run_headless_cli
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.pi.quota import pi_balance_keys, query_pi_balances
from forersi.config import WorkflowConfig, user_state_dir
from forersi.utils.paths import try_lock_file_nonblocking, unlock_file, write_private_text
from forersi.workflow_runtimes.session_location import owns_native_harness_storage
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

__all__ = [
    "AccountQuota",
    "QuotaReading",
    "parse_account_windows",
    "peek_cached_account_quota",
    "query_depleted_profile_reset_at",
    "quota_pool_matches_model",
    "refresh_account",
]

CACHE_SECONDS = 300
DEPLETED_REUSE_SECONDS = 15.0
QUERY_TIMEOUT = 25
GENERIC_POOL_TOKENS: frozenset[str] = frozenset(
    {"weekly", "5h", "daily", "session", "all", "claude", "code", "codex", "3p", "gemini"}
)
GEMINI_FLASH_TIER_TOKENS: frozenset[str] = frozenset({"flash", "lite", "helium", "hydrogen"})


class QuotaReading(BaseModel, frozen=True, allow_inf_nan=False):
    """One native plan window or Pi balance, in the provider's units."""

    pool: str = Field(pattern=r"^[A-Za-z0-9_./-]+$")
    remaining: float
    unit: Literal["%", "USD", "CNY"] = "%"
    minutes: int | None = Field(default=None, gt=0)
    resets_at: int | None = None


class AccountQuota(BaseModel, frozen=True, allow_inf_nan=False):
    """The private cache stores only a login digest, time and numeric readings."""

    account: str
    checked: float
    readings: list[QuotaReading]


async def refresh_account(
    directory: Path,
    harness: str,
    *,
    profile_id: str | None = None,
    root_session_directory: Path | None = None,
    requested: float = 0,
    on_checking: Callable[[], None] | None = None,
) -> AccountQuota | None:
    """Check a signed-in account on demand, sharing results across local budget panels."""
    normalized = normalize_budget_harness_key(harness)
    if not await asyncio.to_thread(local_session, directory, root_session_directory):
        return None
    key, credentials = await asyncio.to_thread(quota_login, normalized, profile_id)
    if not key:
        return None
    stem = _quota_snapshot_stem(normalized, profile_id)
    path = user_state_dir() / "subscription_quota" / f"{stem}.json"
    if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
        await asyncio.to_thread(
            _reconcile_quota_state_from_readings, normalized, profile_id, cached
        )
        return cached
    if on_checking:
        on_checking()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = cast(BinaryIO, await asyncio.to_thread(path.with_suffix(".lock").open, "a+b"))
    locked = False
    try:
        waited = False
        async with asyncio.timeout(QUERY_TIMEOUT + 10):
            while not (locked := await asyncio.to_thread(try_lock_file_nonblocking, handle)):
                waited = True
                await asyncio.sleep(0.1)
        if waited and key != (await asyncio.to_thread(quota_login, normalized, profile_id))[0]:
            return None
        if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
            await asyncio.to_thread(
                _reconcile_quota_state_from_readings, normalized, profile_id, cached
            )
            return cached
        try:
            if normalized == "pi":
                readings = [
                    QuotaReading(pool=label, remaining=amount, unit=unit)
                    for label, amount, unit in await query_pi_balances(credentials)
                ]
            else:
                readings = await query_account_windows(normalized, profile_id=profile_id)
        except Exception as error:
            logger.debug("Quota query for {} failed ({})", normalized, type(error).__name__)
            readings = []
        if key != (await asyncio.to_thread(quota_login, normalized, profile_id))[0]:
            return None
        now = time()
        valid = [row for row in readings if row.resets_at is None or row.resets_at > now]
        result = AccountQuota(account=key, checked=now, readings=valid)
        await asyncio.to_thread(write_private_text, path, result.model_dump_json())
        await asyncio.to_thread(
            _reconcile_quota_state_from_readings, normalized, profile_id, result
        )
        return result
    finally:
        await asyncio.shield(asyncio.to_thread(close_account_lock, handle, locked))


def peek_cached_account_quota(
    harness: str,
    *,
    profile_id: str | None = None,
) -> AccountQuota | None:
    """Read `<user_state_dir>/subscription_quota/<stem>.json` in `<0.3ms` without subprocesses.

    Returns any on-disk `AccountQuota` matching `(harness, profile_id)`'s current login digest
    whose windows have not yet passed `resets_at` (even when older than the 5-minute TTL) so the
    Accounts & Budgets modal renders last-known readings on frame 1 while background workers refresh.
    """
    normalized = normalize_budget_harness_key(harness)
    key, _ = quota_login(normalized, profile_id)
    if not key:
        return None
    path = (
        user_state_dir()
        / "subscription_quota"
        / f"{_quota_snapshot_stem(normalized, profile_id)}.json"
    )
    with suppress(OSError, ValueError):
        snapshot = AccountQuota.model_validate_json(path.read_bytes())
        now = time()
        if snapshot.account != key or not (0.0 < snapshot.checked <= now + 5.0):
            return None
        valid = [row for row in snapshot.readings if row.resets_at is None or row.resets_at > now]
        if valid:
            return (
                snapshot
                if len(valid) == len(snapshot.readings)
                else snapshot.model_copy(update={"readings": valid})
            )
        if not snapshot.readings and now - snapshot.checked < CACHE_SECONDS:
            return snapshot
    return None


def quota_pool_matches_model(pool: str, model: str | None) -> bool:
    """Return whether a depleted native quota `pool` blocks `model` without cross-tier false positives."""
    pool_lower = pool.lower()
    if pool_lower in ("codex", "claude") or not model:
        return True
    model_clean = model.lower().removesuffix("[1m]").strip()
    model_tokens = set(re.findall(r"[a-z0-9]+", model_clean))
    if not model_tokens:
        return True
    pool_tokens = set(re.findall(r"[a-z0-9]+", pool_lower))
    if pool_lower.startswith("gemini-"):
        if "gemini" not in model_tokens:
            return False
        extra_tiers = pool_tokens - GENERIC_POOL_TOKENS
        if not extra_tiers:
            return True
        if "flash" in extra_tiers:
            return bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
        if "pro" in extra_tiers:
            return not bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
        return bool(extra_tiers & model_tokens)
    if pool_lower.startswith("3p-"):
        if "gemini" in model_tokens:
            return False
        extra_tiers = pool_tokens - {"3p", "weekly", "5h", "daily", "session", "all"}
        return not extra_tiers or bool(extra_tiers & model_tokens)
    extra_tiers = pool_tokens - GENERIC_POOL_TOKENS
    if extra_tiers:
        return bool(extra_tiers & model_tokens)
    pool_compact = "".join(re.findall(r"[a-z0-9]+", pool_lower))
    model_compact = "".join(re.findall(r"[a-z0-9]+", model_clean))
    return bool(pool_compact and (pool_compact in model_compact or model_compact in pool_compact))


async def query_depleted_profile_reset_at(
    directory: Path, harness: str, profile_id: str, *, model: str | None = None
) -> float | None:
    """Query `quota_monitor` live for `(harness, profile_id)`, coalescing concurrent exhaustion probes."""
    now = time()
    quota = await refresh_account(
        directory, harness, profile_id=profile_id, requested=max(0.0, now - DEPLETED_REUSE_SECONDS)
    )
    matched = depleted_matching_resets(quota, model=model, now=now)
    if not matched and quota is not None and quota.checked < now:
        quota = await refresh_account(directory, harness, profile_id=profile_id, requested=now)
        matched = depleted_matching_resets(quota, model=model, now=now)
    return float(max(matched)) if matched else None


def parse_account_windows(harness: str, payload: dict[str, Any]) -> list[QuotaReading]:
    """Normalize native percentages without guessing missing windows or reset times."""
    windows: list[QuotaReading] = []

    def rows(value: object) -> Iterator[dict[str, Any]]:
        if isinstance(value, list):
            yield from (row for row in value if isinstance(row, dict))

    def record(pool: object, minutes: object, value: object, reset: object) -> None:
        fraction = harness == "antigravity"
        if (
            not isinstance(pool, str)
            or type(minutes) is not int
            or minutes <= 0
            or isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
            or (fraction and value > 1)
        ):
            return
        with suppress(ValueError):
            remaining = value * 100 if fraction else max(0, 100 - value)
            windows.append(
                QuotaReading(
                    pool=pool,
                    minutes=minutes,
                    remaining=remaining,
                    resets_at=reset_timestamp(reset),
                )
            )

    if harness == "codex":
        pools = payload.get("rateLimitsByLimitId")
        pools = pools if isinstance(pools, dict) and pools else {"codex": payload.get("rateLimits")}
        for key, pool in pools.items():
            if isinstance(pool, dict):
                for name in ("primary", "secondary"):
                    if isinstance(window := pool.get(name), dict):
                        record(
                            pool.get("limitId") or key,
                            window.get("windowDurationMins"),
                            window.get("usedPercent"),
                            window.get("resetsAt"),
                        )
    elif harness == "antigravity" and payload.get("status") == "SUCCESS":
        command = payload.get("command")
        data = command.get("data") if isinstance(command, dict) else None
        for group in rows(data.get("groups") if isinstance(data, dict) else None):
            for bucket in rows(group.get("buckets")):
                minutes = {"weekly": 10080, "5h": 300, "daily": 1440}.get(str(bucket.get("window")))
                record(
                    bucket.get("id"),
                    minutes,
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


def close_account_lock(handle: BinaryIO, locked: bool) -> None:
    """Release the OS byte-range lock if held and unconditionally close `handle`."""
    try:
        if locked:
            unlock_file(handle)
    finally:
        handle.close()


def depleted_matching_resets(
    quota: AccountQuota | None, *, model: str | None, now: float
) -> list[int]:
    """Extract future `resets_at` timestamps from depleted (`<= 0.5%`) percentage windows matching `model`."""
    if quota is None or not quota.readings:
        return []
    return [
        row.resets_at
        for row in quota.readings
        if row.unit == "%"
        and row.remaining <= 0.5
        and row.resets_at is not None
        and row.resets_at > now
        and quota_pool_matches_model(row.pool, model)
    ]


def quota_login(harness: str, profile_id: str | None = None) -> tuple[str, dict[str, str]]:
    """Only Pi needs API keys. Native CLIs handle their own authentication."""
    if harness != "pi":
        return account_key(harness, profile_id=profile_id), {}
    if find_pi_cli(Path.home()) is None:
        return "", {}
    keys = pi_balance_keys(profile_id=profile_id)
    return (sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() if keys else ""), keys


def read_snapshot(path: Path, key: str, requested: float) -> AccountQuota | None:
    """Reuse a fresh result, including a recent empty response from an unsupported CLI."""
    with suppress(OSError, ValueError):
        snapshot = AccountQuota.model_validate_json(path.read_bytes())
        now = time()
        if (
            snapshot.account == key
            and requested <= snapshot.checked <= now
            and now - snapshot.checked < CACHE_SECONDS
            and all(row.resets_at is None or row.resets_at > now for row in snapshot.readings)
        ):
            return snapshot
    return None


def local_session(directory: Path, root_session_directory: Path | None = None) -> bool:
    """Use the enclosing run's state while keeping both views local to this host."""
    directory = directory.resolve()
    root = root_session_directory.resolve() if root_session_directory else directory
    if root == directory and directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        root = directory.parent.parent
    record = read_json_dict(
        root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if record.get("state") not in ("running", "stopped", "failed", "interrupted"):
        return False
    mirrors = (user_state_dir() / "remote_sessions").resolve()
    return all(
        not candidate.is_relative_to(mirrors) and owns_native_harness_storage(candidate)
        for candidate in {root, directory}
    )


async def query_account_windows(
    harness: str, *, profile_id: str | None = None
) -> list[QuotaReading]:
    """Query native CLI rate-limit windows inside `profile_id`'s isolated config directory."""
    if harness == "codex":
        from forersi.agent_runtimes.codex.app_server import CodexAppServer
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        if (executable := await asyncio.to_thread(CodexAgentRuntime.find_executable)) is None:
            return []
        codex_home = await asyncio.to_thread(resolve_profile_config_dir, "codex", profile_id)
        server = CodexAppServer()
        try:
            async with asyncio.timeout(QUERY_TIMEOUT):
                await server.start(executable, [], codex_home=str(codex_home))
                return parse_account_windows(
                    harness, await server.request("account/rateLimits/read", {})
                )
        finally:
            await server.close()
    if harness == "antigravity":
        from forersi.agent_runtimes.antigravity.auth_gate import default_agy_installed_path

        executable = await asyncio.to_thread(
            find_installed_cli, "agy", default_agy_installed_path()
        )
        arguments: tuple[str, ...] = ("usage", "--json")
    elif harness == "claude":
        if not await asyncio.to_thread(account_key, "claude", profile_id=profile_id):
            return []
        executable = await asyncio.to_thread(find_claude_cli)
        base_flags = "-p /usage --output-format stream-json --verbose --no-session-persistence --strict-mcp-config"
        arguments = (*base_flags.split(), "--tools", "", "--setting-sources", "")
    else:
        return []
    if executable is None:
        return []
    claude_env = (
        apply_harness_profile_environment("claude", os.environ, profile_id=profile_id)
        if harness == "claude"
        else None
    )
    home = Path.home()
    if harness == "claude":
        version, _, code, timed_out = await run_headless_cli(
            [str(executable), "--version"],
            cwd=home,
            stdin_text=None,
            env=claude_env,
            timeout_seconds=10,
        )
        match = re.match(r"v?(\d+)\.(\d+)\.(\d+)\b", version.strip())
        if timed_out or code or not match or tuple(map(int, match.groups())) < (2, 1, 273):
            return []
    environment = (
        apply_harness_profile_environment(
            "antigravity",
            {
                key: val
                for key, val in agy_probe_environment(os.environ).items()
                if key not in ("GEMINI_API_KEY", "GEMINI_API_KEYS")
            },
            profile_id=profile_id,
        )
        if harness == "antigravity"
        else claude_env
    )
    stdout, _, code, timed_out = await run_headless_cli(
        [str(executable), *arguments],
        cwd=home,
        stdin_text=None,
        env=environment,
        timeout_seconds=QUERY_TIMEOUT,
    )
    if timed_out or code:
        return []
    for message in stdout.splitlines() if harness == "claude" else [stdout]:
        with suppress(ValueError, RecursionError):
            if isinstance(payload := json.loads(message), dict) and (
                windows := parse_account_windows(harness, payload)
            ):
                return windows
    return []


def reset_timestamp(value: object) -> int | None:
    """An unrecognized reset does not invalidate a reported balance."""
    with suppress(ValueError, OSError, OverflowError):
        if type(value) is int and value > 0:
            datetime.fromtimestamp(value)
            return value
        if isinstance(value, str) and (stamp := datetime.fromisoformat(value)).tzinfo is not None:
            return int(stamp.timestamp())
    return None


def _quota_snapshot_stem(normalized: str, profile_id: str | None) -> str:
    """Return the `subscription_quota/<stem>.json` filename stem for `(normalized, profile_id)`."""
    return (
        normalized if not profile_id or profile_id == "default" else f"{normalized}--{profile_id}"
    )


def _currency_pool_matches_key(pool: str, recorded_key: str) -> bool:
    """Return whether a currency balance `pool` (`deepseek`, `openrouter/key`) covers `recorded_key`."""
    provider = pool.split("/", 1)[0].strip().lower()
    key_lower = recorded_key.strip().lower()
    if not provider or not key_lower:
        return False
    if provider in ("moonshotai", "moonshotai-cn"):
        return key_lower in ("moonshot", "moonshotai", "moonshotai-cn") or key_lower.startswith(
            ("moonshot/", "moonshotai/", "moonshotai-cn/")
        )
    return key_lower == provider or key_lower.startswith(f"{provider}/")


def _readings_prove_key_recovered(readings: list[QuotaReading], recorded_key: str) -> bool:
    """Return `True` when every matching window in `readings` is non-depleted (`> 0.5%` or `> 0`)."""
    pct_matches = [
        row
        for row in readings
        if row.unit == "%"
        and (recorded_key == "*" or quota_pool_matches_model(row.pool, recorded_key))
    ]
    if pct_matches:
        return all(row.remaining > 0.5 for row in pct_matches)
    bal_matches = [
        row
        for row in readings
        if row.unit != "%"
        and (recorded_key == "*" or _currency_pool_matches_key(row.pool, recorded_key))
    ]
    if bal_matches:
        return all(row.remaining > 0.0 for row in bal_matches)
    return False


def _reconcile_quota_state_from_readings(
    normalized: str,
    profile_id: str | None,
    quota: AccountQuota,
) -> None:
    """Clear stale `quota_state.json` exhaustion keys proven recovered (`> 0.5%`) by `quota`."""
    if not quota.readings:
        return
    effective_id = resolve_effective_profile_id(normalized, profile_id, None)
    if effective_id == SIGNED_OUT_PROFILE_ID:
        return
    target_ids = [effective_id]
    if normalized in ISOLATED_PROFILE_HARNESSES:
        profile_dir = resolve_profile_config_dir(normalized, effective_id)
        fingerprint = inspect_profile_directory(
            normalized,
            profile_dir,
            is_default=(effective_id == "default"),
        ).fingerprint
        if fingerprint:
            if (
                effective_id != "default"
                and inspect_profile_directory(
                    normalized,
                    default_harness_config_dir(normalized),
                    is_default=True,
                ).fingerprint
                == fingerprint
            ):
                target_ids.append("default")
            if (profiles_dir := isolated_profiles_directory(normalized)).is_dir():
                for entry_dir in sorted(profiles_dir.iterdir()):
                    if (
                        entry_dir.is_dir()
                        and entry_dir.name not in target_ids
                        and is_promoted_profile_dir(entry_dir)
                        and inspect_profile_directory(
                            normalized,
                            entry_dir.resolve(),
                            is_default=False,
                        ).fingerprint
                        == fingerprint
                    ):
                        target_ids.append(entry_dir.name)

    for target_pid in target_ids:
        for recorded_key, _ in profile_exhausted_models(normalized, target_pid, now=quota.checked):
            if _readings_prove_key_recovered(quota.readings, recorded_key):
                clear_profile_quota_exhaustion(
                    normalized,
                    target_pid,
                    exact_key=recorded_key,
                    max_exhausted_at=quota.checked,
                    now=quota.checked,
                )
