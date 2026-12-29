# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity authentication probes, isolated profile checks, and headless singleflight gate.

Coordinates interactive sign-in (`agy login`), session API-key 1-token verification, per-profile
file-backed OAuth probes, and cross-process singleflight `agy models` checks so concurrent
`agy --print` workers never spawn duplicate browser tabs while staying decoupled from Desktop
`Antigravity.app` Keychain sessions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from weakref import WeakKeyDictionary

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    HARNESS_AMBIENT_API_KEYS,
    HARNESS_AMBIENT_OAUTH_GATEWAY_VARS,
    SIGNED_OUT_PROFILE_ID,
    active_account_profile_id,
    agy_profile_credential_paths,
    apply_harness_profile_environment,
    clear_profile_quota_exhaustion,
    default_harness_config_dir,
    describe_session_auth,
    is_session_auth_expired_error,
    probe_and_configure_session_api_keys,
    probe_session_api_key_pool,
    probe_session_oauth_pool_login,
    resolve_host_home,
    resolve_profile_config_dir,
    state_root_for_home,
)
from forersi.agent_runtimes.authentication import (
    AUTH_PROBE_CACHE_FILENAME,
    CANCELLED_SIGN_IN,
    cached_account_auth_probe,
    prompt_login_choice,
    prompt_secret,
    run_auth_probe,
    run_interactive_login,
    run_isolated_or_default_sign_in,
)
from forersi.agent_runtimes.installation import find_installed_cli, resolve_cli_executable
from forersi.config import user_state_dir
from forersi.utils.paths import (
    exclusive_file_lock,
    safe_expanduser,
    try_lock_file_nonblocking,
    unlock_file,
    write_private_text,
)

from .acp import check_auth_method

__all__ = [
    "AGY_AUTH_POLL_INTERVAL_SECONDS",
    "AGY_AUTH_PROBE_TIMEOUT_SECONDS",
    "AGY_AUTH_STAMP_TTL_SECONDS",
    "AGY_AUTH_WAIT_TIMEOUT_SECONDS",
    "AGY_HEADLESS_AUTH_LOCKS_DIR_NAME",
    "AGY_HEADLESS_AUTH_STATE_FILENAME",
    "AgyAuthGateTimeoutError",
    "agy_probe_environment",
    "can_open_agy_standby",
    "configured_agy_model_provider",
    "default_agy_installed_path",
    "ensure_agy_cli_authenticated",
    "ensure_agy_headless_auth",
    "has_agy_account_login",
    "has_fresh_agy_auth_stamp",
    "has_unauthenticated_agy_auth_stamp",
    "invalidate_agy_headless_auth",
    "is_agy_models_table_output",
    "is_agy_non_oauth_environment",
    "is_agy_session_auth_error",
    "parse_agy_models_table",
    "read_cached_agy_models",
    "run_agy_interactive_sign_in",
    "write_agy_auth_stamp",
]

AGY_HEADLESS_AUTH_STATE_FILENAME = "agy_headless_auth.json"
AGY_HEADLESS_AUTH_LOCKS_DIR_NAME = "agy_auth_locks"
AGY_AUTH_STAMP_TTL_SECONDS = 240.0
AGY_AUTH_STAMP_JITTER_RANGE: tuple[float, float] = (0.80, 1.25)
AGY_AUTH_POLL_INTERVAL_SECONDS = 4.0
AGY_AUTH_POLL_JITTER_RANGE: tuple[float, float] = (0.80, 1.30)
AGY_AUTH_PROBE_TIMEOUT_SECONDS = 30.0
AGY_AUTH_WAIT_TIMEOUT_SECONDS = 180.0

AGY_MODELS_TABLE_ROW_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._/-]*)(?:\t|\s{2,})(.+?)\s*$")
AGY_MODELS_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
AGY_MODELS_HEADER_TOKENS: frozenset[str] = frozenset({"id", "model", "models", "name", "display"})
_AGY_AUTH_STATE_CACHE: dict[Path, tuple[int, int, dict[str, object]]] = {}

LOOP_AUTH_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    WeakKeyDictionary()
)


class AgyAuthGateTimeoutError(TimeoutError):
    """Raised when waiting for a profile's local Antigravity singleflight auth lock times out.

    Kept distinct from remote 401 or revoked OAuth sign-in failures so local lock contention
    never marks a healthy account `auth_expired: true` in `quota_state.json`.
    """


def is_agy_non_oauth_environment(environment: Mapping[str, str] | None) -> bool:
    """Return whether `environment` authenticates `agy` via `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `AGY_ADC_AUTH`."""
    if environment is None:
        return False
    return (
        environment.get("AGY_ADC_AUTH", "").strip().lower() == "true"
        or bool(environment.get("GEMINI_API_KEY", "").strip())
        or bool(environment.get("GOOGLE_API_KEY", "").strip())
    )


async def ensure_agy_headless_auth(
    executable: Path,
    environment: Mapping[str, str],
    *,
    cancel_check: Callable[[], bool] | None = None,
    wait_timeout_seconds: float | None = None,
    poll_interval_seconds: float | None = None,
    on_auth_state_change: Callable[[bool], None] | None = None,
) -> None:
    """Coordinate non-browser `agy models` verification across processes before spawning `agy --print`.

    Called by `run_agy_headless_turn_loop` and `run_agy_ephemeral_subagent` before launching
    `agy --print`. Bypasses immediately for `AGY_ADC_AUTH=true` and `GEMINI_API_KEY` modes or when
    a recent verified stamp exists for the active profile; otherwise serializes `agy models` under
    a cross-process lock and waits quietly for fresh credentials when logged out.
    """
    notified_state: bool | None = None

    def notify(authenticated: bool) -> None:
        nonlocal notified_state
        if on_auth_state_change is not None and notified_state is not authenticated:
            notified_state = authenticated
            on_auth_state_change(authenticated)

    if is_agy_non_oauth_environment(environment):
        notify(True)
        return
    if has_fresh_agy_auth_stamp(executable, environment=environment):
        notify(True)
        return

    effective_wait = (
        AGY_AUTH_WAIT_TIMEOUT_SECONDS if wait_timeout_seconds is None else wait_timeout_seconds
    )
    effective_poll = (
        AGY_AUTH_POLL_INTERVAL_SECONDS if poll_interval_seconds is None else poll_interval_seconds
    )
    bounded_wait = max(1.0, float(effective_wait))
    bounded_poll = max(0.1, float(effective_poll))
    deadline = time.monotonic() + bounded_wait

    async with acquire_agy_auth_singleflight(
        executable=executable,
        environment=environment,
        cancel_check=cancel_check,
        deadline=deadline,
        on_unauthenticated_peer=lambda: notify(False),
    ) as already_verified:
        if already_verified or has_fresh_agy_auth_stamp(executable, environment=environment):
            notify(True)
            return
        probe_status, probed_models = await _probe_agy_account_status_with_models(
            executable, environment
        )
        if probe_status == "timeout" and time.monotonic() < deadline:
            probe_status, probed_models = await _probe_agy_account_status_with_models(
                executable, environment
            )
        if probe_status == "ok":
            write_agy_auth_stamp(
                executable,
                status="ok",
                environment=environment,
                models=probed_models,
            )
            notify(True)
            return
        if probe_status == "timeout":
            logger.warning(
                "Antigravity 'agy models' probe timed out twice ({:.0f}s each); proceeding without "
                "marking session unauthenticated so transient backend latency does not stall turns.",
                AGY_AUTH_PROBE_TIMEOUT_SECONDS,
            )
            return

        write_agy_auth_stamp(executable, status="unauthenticated", environment=environment)
        clear_stale_agy_auth_probe_cache()
        notify(False)
        remaining = max(1.0, deadline - time.monotonic())
        logger.warning(
            "Antigravity is not signed in; holding headless turns under singleflight auth gate "
            "for up to {:.0f}s until a fresh account login is detected "
            "(sign in via Accounts & Budgets or 'agy login')...",
            remaining,
        )
        while time.monotonic() < deadline:
            jittered_poll = bounded_poll * random.uniform(*AGY_AUTH_POLL_JITTER_RANGE)
            await sleep_until_next_poll(
                min(jittered_poll, max(0.05, deadline - time.monotonic())),
                cancel_check=cancel_check,
            )
            target_profile = _infer_agy_profile_id_from_environment(environment)
            refreshed_env = apply_harness_profile_environment(
                "antigravity",
                agy_probe_environment(os.environ),
                profile_id=target_profile,
                extra_overrides=dict.fromkeys(
                    (
                        *HARNESS_AMBIENT_API_KEYS["antigravity"],
                        *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["antigravity"],
                    )
                ),
            )
            poll_status, poll_models = await _probe_agy_account_status_with_models(
                executable, refreshed_env
            )
            if poll_status == "ok":
                write_agy_auth_stamp(
                    executable,
                    status="ok",
                    environment=refreshed_env,
                    models=poll_models,
                )
                notify(True)
                logger.info("Antigravity fresh account login detected; resuming headless turns.")
                return

        raise RuntimeError(
            "Antigravity authentication unavailable: not signed in after waiting for fresh login "
            "(sign in via Accounts & Budgets or 'agy login')."
        )


def invalidate_agy_headless_auth(
    executable: Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> None:
    """Mark `executable`'s active profile stamp unauthenticated after a mid-turn auth failure."""
    if is_agy_non_oauth_environment(environment):
        return
    write_agy_auth_stamp(executable, status="unauthenticated", environment=environment)
    clear_stale_agy_auth_probe_cache()


def is_agy_session_auth_error(detail: str | None) -> bool:
    """Return whether `detail` indicates an expired or missing interactive Antigravity sign-in."""
    return bool(detail and is_session_auth_expired_error(detail))


def parse_agy_models_table(stdout: str) -> tuple[tuple[str, str], ...]:
    """Parse `(model_id, display_name)` rows from `agy models` stdout, ignoring spinner frames and headers."""
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_line in stdout.split("\n"):
        # Strip carriage-return spinner frames (e.g. `Fetching available models...\rgemini-4-neon-high ...`).
        segment = raw_line.rstrip("\r").rsplit("\r", 1)[-1]
        cleaned = AGY_MODELS_ANSI_ESCAPE_RE.sub("", segment).strip()
        if not cleaned:
            continue
        row_match = AGY_MODELS_TABLE_ROW_RE.match(cleaned)
        if row_match is None:
            continue
        model_id = row_match.group(1).strip()
        display_name = " ".join(row_match.group(2).split())
        if model_id.lower() in AGY_MODELS_HEADER_TOKENS:
            continue
        if not any(ch in model_id for ch in "-./0123456789"):
            continue
        lowered_id = model_id.lower()
        if lowered_id in seen:
            continue
        seen.add(lowered_id)
        rows.append((model_id, display_name))
    return tuple(rows)


def is_agy_models_table_output(returncode: int, stdout: str, stderr: str) -> bool:
    """Return whether `agy models` exited cleanly with at least one model ID + display-name row."""
    if returncode != 0 or "Error:" in stdout or "Error:" in stderr:
        return False
    return bool(parse_agy_models_table(stdout))


def read_cached_agy_models(
    *,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> tuple[tuple[str, str], ...]:
    """Read the freshest cached `(model_id, display_name)` list from `agy_headless_auth.json`."""
    state = read_agy_auth_state(home=home)
    if not state:
        return ()
    preferred_cli_dir: str | None = None
    if environment is not None:
        preferred_cli_dir = os.path.normcase(
            str(_resolve_agy_cli_dir_from_environment(environment))
        )
    else:
        with suppress(OSError):
            preferred_cli_dir = os.path.normcase(
                str(resolve_profile_config_dir("antigravity", home=home).resolve())
            )
    candidates: list[tuple[int, float, tuple[tuple[str, str], ...]]] = []
    for key, entry in state.items():
        if not isinstance(entry, dict) or entry.get("status") != "ok":
            continue
        raw_models = entry.get("models")
        if not isinstance(raw_models, list) or not raw_models:
            continue
        parsed: list[tuple[str, str]] = []
        for item in raw_models:
            if (
                isinstance(item, list | tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], str)
                and item[0].strip()
            ):
                parsed.append((item[0].strip(), " ".join(item[1].split())))
        if not parsed:
            continue
        verified_at = entry.get("verified_at")
        ts = float(verified_at) if isinstance(verified_at, int | float) else 0.0
        matches_profile = (
            1 if (preferred_cli_dir is not None and key.endswith(f"::{preferred_cli_dir}")) else 0
        )
        candidates.append((matches_profile, ts, tuple(parsed)))
    if not candidates:
        return ()
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def agy_probe_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Keep inherited IDE servers and workflow hooks out of standalone account queries."""
    return {
        key: value
        for key, value in environment.items()
        if not key.startswith(("ANTIGRAVITY_", "FORERSI_AGY_"))
    }


def has_fresh_agy_auth_stamp(
    executable: Path,
    *,
    environment: Mapping[str, str] | None = None,
    ttl_seconds: float | None = None,
) -> bool:
    """Return whether `agy_headless_auth.json` has an unexpired `'ok'` stamp with matching credential mtime."""
    state = read_agy_auth_state()
    entry = state.get(agy_auth_key(executable, environment))
    if not isinstance(entry, dict) or entry.get("status") != "ok":
        return False
    verified_at = entry.get("verified_at")
    if not isinstance(verified_at, int | float) or isinstance(verified_at, bool):
        return False
    recorded_sig = entry.get("cred_sig")
    if isinstance(recorded_sig, list):
        live_sig = _agy_credential_files_signature(
            _resolve_agy_cli_dir_from_environment(environment)
        )
        if live_sig != recorded_sig:
            return False
    now = time.time()
    age = now - float(verified_at)
    if age < 0.0:
        return False
    if ttl_seconds is not None:
        return age <= ttl_seconds
    expires_at = entry.get("expires_at")
    if isinstance(expires_at, int | float) and not isinstance(expires_at, bool):
        return now <= float(expires_at)
    return age <= AGY_AUTH_STAMP_TTL_SECONDS


def has_unauthenticated_agy_auth_stamp(
    executable: Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `agy_headless_auth.json` currently records this profile as unauthenticated."""
    entry = read_agy_auth_state().get(agy_auth_key(executable, environment))
    return isinstance(entry, dict) and entry.get("status") == "unauthenticated"


def write_agy_auth_stamp(
    executable: Path,
    *,
    status: str,
    environment: Mapping[str, str] | None = None,
    models: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Persist jittered `status` (`'ok'` or `'unauthenticated'`), credential mtime, and model table."""
    if is_agy_non_oauth_environment(environment):
        return
    state_file = user_state_dir() / AGY_HEADLESS_AUTH_STATE_FILENAME
    lock_file = state_file.with_suffix(".state.lock")
    key = agy_auth_key(executable, environment)
    with suppress(OSError):
        state_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with exclusive_file_lock(lock_file):
            state = read_agy_auth_state(bypass_cache=True)
            now = time.time()
            if status == "ok":
                cli_dir = _resolve_agy_cli_dir_from_environment(environment)
                jittered_ttl = AGY_AUTH_STAMP_TTL_SECONDS * random.uniform(
                    *AGY_AUTH_STAMP_JITTER_RANGE
                )
                prior_entry = state.get(key)
                entry_payload: dict[str, object] = {
                    "status": "ok",
                    "verified_at": now,
                    "expires_at": now + jittered_ttl,
                    "cred_sig": _agy_credential_files_signature(cli_dir),
                }
                if models:
                    entry_payload["models"] = [[mid, label] for mid, label in models]
                elif isinstance(prior_entry, dict) and isinstance(prior_entry.get("models"), list):
                    entry_payload["models"] = prior_entry["models"]
                state[key] = entry_payload
            else:
                state[key] = {"status": status, "checked_at": now}
            write_private_text(state_file, json.dumps(state, separators=(",", ":")) + "\n")
            with suppress(OSError):
                st = state_file.stat()
                _AGY_AUTH_STATE_CACHE[state_file] = (st.st_mtime_ns, st.st_size, dict(state))
    if status == "ok":
        profile_id = _infer_agy_profile_id_from_environment(environment)
        if profile_id and profile_id != SIGNED_OUT_PROFILE_ID:
            now_clear = time.time()
            with suppress(OSError):
                clear_profile_quota_exhaustion(
                    "antigravity",
                    profile_id,
                    only_auth_expired=True,
                    max_exhausted_at=now_clear,
                    now=now_clear,
                )


async def _probe_agy_account_status_with_models(
    executable: Path,
    environment: Mapping[str, str],
) -> tuple[Literal["ok", "unauthenticated", "timeout"], tuple[tuple[str, str], ...]]:
    """Run `agy models` non-interactively and return `(status, parsed_model_rows)`."""
    try:
        returncode, stdout, stderr = await run_auth_probe(
            [str(executable), "models"],
            environment=agy_probe_environment(environment),
            timeout_seconds=AGY_AUTH_PROBE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        return "timeout", ()
    except OSError:
        return "unauthenticated", ()
    if returncode != 0 or "Error:" in stdout or "Error:" in stderr:
        return "unauthenticated", ()
    parsed = parse_agy_models_table(stdout)
    return ("ok", parsed) if parsed else ("unauthenticated", ())


async def probe_agy_account_status(
    executable: Path,
    environment: Mapping[str, str],
) -> Literal["ok", "unauthenticated", "timeout"]:
    """Run `agy models` non-interactively and distinguish sign-in status from RPC timeouts."""
    status, _ = await _probe_agy_account_status_with_models(executable, environment)
    return status


def _agy_auth_lock_path(executable: Path, environment: Mapping[str, str] | None) -> Path:
    """Return the profile-sharded OS lockfile path for `(executable, environment)`."""
    shard_key = agy_auth_key(executable, environment)
    profile_id = _infer_agy_profile_id_from_environment(environment) or "default"
    safe_profile = re.sub(r"[^A-Za-z0-9._-]+", "-", profile_id).strip("-")[:32] or "default"
    digest = hashlib.sha256(shard_key.encode("utf-8")).hexdigest()[:16]
    return user_state_dir() / AGY_HEADLESS_AUTH_LOCKS_DIR_NAME / f"{safe_profile}-{digest}.lock"


@asynccontextmanager
async def acquire_agy_auth_singleflight(
    *,
    executable: Path,
    environment: Mapping[str, str],
    cancel_check: Callable[[], bool] | None,
    deadline: float,
    on_unauthenticated_peer: Callable[[], None] | None = None,
) -> AsyncGenerator[bool]:
    """Acquire profile-sharded in-process and OS file locks, yielding `True` if already verified."""
    shard_key = agy_auth_key(executable, environment)
    loop = asyncio.get_running_loop()
    loop_locks = LOOP_AUTH_LOCKS.get(loop)
    if loop_locks is None:
        loop_locks = {}
        LOOP_AUTH_LOCKS[loop] = loop_locks
    async_lock = loop_locks.get(shard_key)
    if async_lock is None:
        async_lock = asyncio.Lock()
        loop_locks[shard_key] = async_lock

    if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(
        executable, environment=environment
    ):
        on_unauthenticated_peer()

    acquired_async_lock = False
    try:
        while True:
            if cancel_check is not None and cancel_check():
                raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
            if has_fresh_agy_auth_stamp(executable, environment=environment):
                yield True
                return
            if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(
                executable, environment=environment
            ):
                on_unauthenticated_peer()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise AgyAuthGateTimeoutError(
                    "Timed out waiting for local Antigravity singleflight auth lock."
                )
            try:
                async with asyncio.timeout(min(0.25, remaining)):
                    await async_lock.acquire()
                acquired_async_lock = True
                break
            except TimeoutError:
                continue

        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        if has_fresh_agy_auth_stamp(executable, environment=environment):
            yield True
            return

        lock_path = _agy_auth_lock_path(executable, environment)
        lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        handle = lock_path.open("a+b")
        locked = False
        try:
            while True:
                if cancel_check is not None and cancel_check():
                    raise RuntimeError(
                        "Antigravity headless turn cancelled while waiting for sign-in."
                    )
                if has_fresh_agy_auth_stamp(executable, environment=environment):
                    yield True
                    return
                if try_lock_file_nonblocking(handle):
                    locked = True
                    break
                if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(
                    executable, environment=environment
                ):
                    on_unauthenticated_peer()
                if time.monotonic() >= deadline:
                    raise AgyAuthGateTimeoutError(
                        "Timed out waiting for local Antigravity singleflight auth lock."
                    )
                retry_wait = 0.25 * random.uniform(*AGY_AUTH_POLL_JITTER_RANGE)
                await asyncio.sleep(min(retry_wait, max(0.05, deadline - time.monotonic())))
            yield has_fresh_agy_auth_stamp(executable, environment=environment)
        finally:
            if locked:
                unlock_file(handle)
            with suppress(OSError):
                handle.close()
    finally:
        if acquired_async_lock:
            async_lock.release()


async def sleep_until_next_poll(
    seconds: float,
    *,
    cancel_check: Callable[[], bool] | None,
) -> None:
    """Sleep for `seconds` in short slices so stop/cancel signals abort immediately."""
    end = time.monotonic() + max(0.05, seconds)
    while True:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.25, remaining))


def read_agy_auth_state(
    *,
    home: Path | None = None,
    bypass_cache: bool = False,
) -> dict[str, object]:
    """Read `agy_headless_auth.json` from state dir (stat-cached), returning `{}` when absent."""
    base_dir = state_root_for_home(home) if home is not None else user_state_dir()
    state_file = base_dir / AGY_HEADLESS_AUTH_STATE_FILENAME
    try:
        st = state_file.stat()
    except OSError:
        _AGY_AUTH_STATE_CACHE.pop(state_file, None)
        return {}
    if not bypass_cache:
        cached = _AGY_AUTH_STATE_CACHE.get(state_file)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return dict(cached[2])
    try:
        parsed = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    result = parsed if isinstance(parsed, dict) else {}
    _AGY_AUTH_STATE_CACHE[state_file] = (st.st_mtime_ns, st.st_size, result)
    return dict(result)


def _resolve_agy_cli_dir_from_environment(environment: Mapping[str, str] | None) -> Path:
    """Resolve the real source `antigravity-cli` profile directory targeted by `environment`."""
    from forersi.agent_runtimes.isolation import (
        AGY_SOURCE_CLI_DIR_ENV,
        read_isolated_agy_source_cli_dir,
    )

    if environment is not None:
        if (
            (raw_source := str(environment.get(AGY_SOURCE_CLI_DIR_ENV) or "").strip())
            and (candidate_src := safe_expanduser(raw_source)) is not None
        ):
            with suppress(OSError):
                return candidate_src.resolve()
            return candidate_src
        if (
            (raw_home := str(environment.get("HOME") or environment.get("USERPROFILE") or "").strip())
            and (expanded_home := safe_expanduser(raw_home)) is not None
        ):
            candidate = expanded_home / ".gemini" / "antigravity-cli"
            if (pointed := read_isolated_agy_source_cli_dir(candidate)) is not None:
                return pointed
            with suppress(OSError):
                return candidate.resolve()
            return candidate
    resolved = resolve_profile_config_dir("antigravity")
    with suppress(OSError):
        return resolved.resolve()
    return resolved


def _infer_agy_profile_id_from_environment(environment: Mapping[str, str] | None) -> str | None:
    """Infer the target isolated `profile_id` (`'default'` or `'acct-*'`) from `environment`."""
    cli_dir = _resolve_agy_cli_dir_from_environment(environment)
    default_dir = default_harness_config_dir("antigravity")
    with suppress(OSError):
        if cli_dir.resolve() == default_dir.resolve():
            return "default"
    return cli_dir.name if cli_dir.name else None


def _agy_credential_files_signature(cli_dir: Path) -> list[list[object]]:
    """Capture `(path, st_mtime_ns, st_size)` for `cli_dir`'s OAuth token and settings files."""
    default_dir = default_harness_config_dir("antigravity")
    is_default = True
    with suppress(OSError):
        is_default = cli_dir.resolve() == default_dir.resolve()
    watched = (
        *agy_profile_credential_paths(cli_dir, is_default=is_default),
        cli_dir / "settings.json",
    )
    signature: list[list[object]] = []
    for path in watched:
        with suppress(OSError):
            st = path.stat()
            signature.append([os.path.normcase(str(path)), st.st_mtime_ns, st.st_size])
    return signature


def agy_auth_key(executable: Path, environment: Mapping[str, str] | None = None) -> str:
    """Return the profile-scoped cross-process cache key for `(executable, environment)`."""
    try:
        exec_norm = os.path.normcase(str(executable.resolve()))
    except OSError:
        exec_norm = os.path.normcase(str(executable))
    cli_dir = _resolve_agy_cli_dir_from_environment(environment)
    return f"{exec_norm}::{os.path.normcase(str(cli_dir))}"


def clear_stale_agy_auth_probe_cache() -> None:
    """Evict `auth_probe_cache.json` when an expired or logged-out `agy` session is detected."""
    with suppress(OSError):
        (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)


def default_agy_installed_path(*, home: Path | None = None) -> Path:
    """Return the default user installation path for the `agy` launcher."""
    host_home = resolve_host_home(home)
    if os.name == "nt":
        local_appdata = (
            host_home / "AppData/Local"
            if home is not None
            else Path(os.environ.get("LOCALAPPDATA", host_home / "AppData/Local"))
        )
        return local_appdata / "agy/bin/agy.exe"
    return host_home / ".local/bin/agy"


def configured_agy_model_provider(home: Path | None = None) -> str | None:
    """Read `modelProvider` from the active Antigravity profile's `settings.json` if configured."""
    settings_path = resolve_profile_config_dir("antigravity", home=home) / "settings.json"
    if not settings_path.is_file():
        return None
    try:
        provider = json.loads(settings_path.read_bytes()).get("modelProvider")
    except (OSError, json.JSONDecodeError):
        return None
    return provider if isinstance(provider, str) else None


async def has_agy_account_login(
    executable: Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `agy models` succeeds for the active or supplied Antigravity profile."""
    if environment is None and active_account_profile_id("antigravity") == SIGNED_OUT_PROFILE_ID:
        return False
    base_env = (
        agy_probe_environment(environment)
        if environment is not None
        else apply_harness_profile_environment("antigravity", agy_probe_environment(os.environ))
    )
    stripped_keys = frozenset(
        (
            *HARNESS_AMBIENT_API_KEYS["antigravity"],
            *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["antigravity"],
        )
    )
    clean_env = {key: value for key, value in base_env.items() if key not in stripped_keys}
    cli_dir = _resolve_agy_cli_dir_from_environment(clean_env)
    default_dir = default_harness_config_dir("antigravity")
    is_default = True
    with suppress(OSError):
        is_default = cli_dir.resolve() == default_dir.resolve()
    watched = (
        *agy_profile_credential_paths(cli_dir, is_default=is_default),
        cli_dir / "settings.json",
    )
    cache_namespace = "agy:default" if is_default else f"agy:{cli_dir.name}"

    async def probe() -> bool:
        returncode, stdout, stderr = await run_auth_probe(
            [str(executable), "models"],
            environment=clean_env,
        )
        parsed = (
            parse_agy_models_table(stdout)
            if returncode == 0 and "Error:" not in stdout and "Error:" not in stderr
            else ()
        )
        if parsed:
            write_agy_auth_stamp(executable, status="ok", environment=clean_env, models=parsed)
            return True
        return False

    return await cached_account_auth_probe(cache_namespace, executable, watched, probe)


async def _has_session_agy_account_login(
    executable: Path,
    *,
    session_dir: Path | None,
    model: str | None,
) -> bool:
    """Return whether at least one session-enabled Antigravity OAuth profile passes `agy models`."""

    async def _probe_one(profile_id: str | None) -> bool:
        if profile_id is None:
            return await has_agy_account_login(executable)
        candidate_env = apply_harness_profile_environment(
            "antigravity",
            agy_probe_environment(os.environ),
            profile_id=profile_id,
        )
        return await has_agy_account_login(executable, environment=candidate_env)

    return await probe_session_oauth_pool_login(
        "antigravity",
        session_dir,
        model=model,
        probe_profile=_probe_one,
    )


async def can_open_agy_standby(
    *,
    model: str | None = None,
    session_dir: Path | None = None,
) -> bool:
    """Return non-interactively whether `agy` is installed and authenticated for standby."""
    executable = find_installed_cli("agy", default_agy_installed_path())
    if executable is None:
        return False
    try:
        if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
            return await check_auth_method(executable, os.environ, method_id="agent-platform")
        snapshot = describe_session_auth("antigravity", session_dir, default_model=model)
        if snapshot.mode == "api_key":
            report = await probe_session_api_key_pool(
                "antigravity",
                session_dir,
                default_model=model,
                use_cache=True,
                persist_quarantine=True,
            )
            if report.quarantined_verdicts and report.healthy_entries:
                logger.warning("{}", report.format_quarantine_notice(is_zh=False))
            return bool(report.healthy_entries)
        return await _has_session_agy_account_login(
            executable, session_dir=session_dir, model=model
        )
    except (OSError, TimeoutError, RuntimeError, SystemExit):
        return False


async def ensure_agy_cli_authenticated(
    executable: Path,
    *,
    model: str | None = None,
    session_dir: Path | None = None,
) -> None:
    """Verify Antigravity credentials on the foreground TTY before starting or resuming a session."""
    if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
        if not await check_auth_method(executable, os.environ, method_id="agent-platform"):
            gcloud = resolve_cli_executable("gcloud")
            if gcloud is None:
                raise SystemExit(
                    "forersi: AGY_ADC_AUTH=true requires Google Cloud Application Default Credentials. "
                    "Install gcloud and run 'gcloud auth application-default login', or unset AGY_ADC_AUTH."
                )
            await prompt_login_choice(
                "Antigravity ADC authentication (AGY_ADC_AUTH=true) is not configured:",
                ("Sign in with gcloud auth application-default login",),
            )
            if (
                await run_interactive_login([str(gcloud), "auth", "application-default", "login"])
                != 0
            ):
                raise SystemExit(CANCELLED_SIGN_IN)
            if not await check_auth_method(executable, os.environ, method_id="agent-platform"):
                raise SystemExit(CANCELLED_SIGN_IN)
        return

    snapshot = describe_session_auth("antigravity", session_dir, default_model=model)
    if snapshot.mode == "api_key":
        report = await probe_session_api_key_pool(
            "antigravity",
            session_dir,
            default_model=model,
            use_cache=True,
            persist_quarantine=True,
        )
        if not report.healthy_entries:
            raise SystemExit(f"forersi: {report.format_failure_summary(is_zh=False)}")
        if report.quarantined_verdicts:
            logger.warning("{}", report.format_quarantine_notice(is_zh=False))
        return

    if await _has_session_agy_account_login(executable, session_dir=session_dir, model=model):
        return

    if configured_agy_model_provider() == "gemini" and snapshot.mode != "oauth":
        entered = await prompt_secret(
            "Antigravity settings.json selects modelProvider='gemini'. Enter GEMINI_API_KEY: "
        )
        await _verify_and_bind_interactive_agy_key(entered, session_dir=session_dir, model=model)
        return

    choice = await prompt_login_choice(
        "Antigravity is not signed in. Choose how to authenticate:",
        (
            "Sign in with Google / Gemini Enterprise account",
            "Enter GEMINI_API_KEY(s) for this session",
        ),
    )
    if choice == 0:
        if not await run_isolated_or_default_sign_in(
            "antigravity",
            lambda env: run_agy_interactive_sign_in(executable, environment=env),
        ):
            raise SystemExit(CANCELLED_SIGN_IN)
    else:
        entered = await prompt_secret("GEMINI_API_KEY (comma/space-separated for multiple): ")
        await _verify_and_bind_interactive_agy_key(entered, session_dir=session_dir, model=model)


async def run_agy_interactive_sign_in(
    executable: Path,
    *,
    environment: dict[str, str],
) -> bool:
    """Run interactive `agy login` scoped to `environment` and verify file-backed credentials."""
    probe_env = agy_probe_environment(environment)
    login_args = ["login"]
    with suppress(OSError, TimeoutError):
        rc, _, _ = await run_auth_probe(
            [str(executable), "login", "--help"],
            environment=probe_env,
            timeout_seconds=5.0,
        )
        if rc != 0:
            login_args = ["acp", "--login"]
    if await run_interactive_login([str(executable), *login_args], environment=probe_env) != 0:
        return False
    return await has_agy_account_login(executable, environment=probe_env)


async def _verify_and_bind_interactive_agy_key(
    raw_keys: str,
    *,
    session_dir: Path | None,
    model: str | None,
) -> None:
    """Validate interactive `GEMINI_API_KEY` input via 1-token generation probe and bind to session."""
    if session_dir is not None:
        try:
            report = await probe_and_configure_session_api_keys(
                "antigravity",
                session_dir,
                raw_keys,
                default_model=model,
            )
        except ValueError as err:
            raise SystemExit(f"forersi: {err}") from None
        if report.quarantined_verdicts:
            logger.warning("{}", report.format_quarantine_notice(is_zh=False))
        return

    os.environ["GEMINI_API_KEYS"] = raw_keys
    report = await probe_session_api_key_pool(
        "antigravity",
        None,
        default_model=model,
        use_cache=False,
        persist_quarantine=False,
    )
    if not report.healthy_entries:
        os.environ.pop("GEMINI_API_KEYS", None)
        raise SystemExit(f"forersi: {report.format_failure_summary(is_zh=False)}")
    healthy_tokens = [entry.raw_token for entry in report.healthy_entries]
    if len(healthy_tokens) == 1:
        os.environ.pop("GEMINI_API_KEYS", None)
        os.environ["GEMINI_API_KEY"] = healthy_tokens[0]
    else:
        os.environ["GEMINI_API_KEYS"] = ",".join(healthy_tokens)
