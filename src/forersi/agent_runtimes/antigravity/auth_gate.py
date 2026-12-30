# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity authentication probes and per-account sharded headless singleflight gate.

Fixes `#86`:
  - Shards both in-process `asyncio.Lock` and cross-process OS locks per account profile directory
    (`account_profile_lock_path("antigravity", profile_key, scope="auth_gate")`) so contention on
    one account never stalls sibling accounts.
  - Strictly separates lock acquisition timeout (`AccountLockTimeoutError`, a `TimeoutError`
    subclass whose message never matches `AGY_SESSION_AUTH_ERROR_RE` / `SESSION_AUTH_EXPIRED_RE`)
    and `agy models` RPC timeouts from genuine `401`/unauthenticated responses so healthy accounts
    are never blacklisted under concurrency.
"""

from __future__ import annotations

import asyncio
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
    SIGNED_OUT_PROFILE_ID,
    AccountLockTimeoutError,
    account_profile_lock_path,
    active_account_profile_id,
    agy_profile_credential_paths,
    apply_harness_profile_environment,
    default_agy_installed_path,
    default_harness_config_dir,
    describe_session_auth,
    invalidate_stat_cached_json,
    is_lock_timeout_detail,
    probe_and_configure_session_api_keys,
    probe_session_api_key_pool,
    probe_session_oauth_pool_login,
    read_stat_cached_json,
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
from forersi.agent_runtimes.isolation import build_isolated_harness_env
from forersi.config import user_state_dir
from forersi.utils.paths import (
    exclusive_file_lock,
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
    "AGY_HEADLESS_AUTH_STATE_FILENAME",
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
    "is_agy_session_auth_error",
    "parse_agy_models_table",
    "read_cached_agy_models",
    "run_agy_interactive_sign_in",
    "write_agy_auth_stamp",
]

AGY_HEADLESS_AUTH_STATE_FILENAME = "agy_headless_auth.json"
AGY_AUTH_STAMP_TTL_SECONDS = 240.0
AGY_AUTH_STAMP_JITTER_RANGE: tuple[float, float] = (0.80, 1.25)
AGY_AUTH_POLL_INTERVAL_SECONDS = 4.0
AGY_AUTH_POLL_JITTER_RANGE: tuple[float, float] = (0.80, 1.30)
AGY_AUTH_PROBE_TIMEOUT_SECONDS = 30.0
AGY_AUTH_WAIT_TIMEOUT_SECONDS = 180.0

_AGY_SESSION_AUTH_ERROR_RE = re.compile(
    r"authentication[_ ](?:error|failed(?:\s+or\s+timed\s+out)?|required|unavailable)"
    r"|\bauth\s+timed\s+out\b|token[_ ]expired|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b|re-authenticate|please sign in|sign in again",
    re.IGNORECASE,
)
_MODELS_ROW_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._/-]*)(?:\t|\s{2,})(.+?)\s*$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_HEADER_TOKENS: frozenset[str] = frozenset({"id", "model", "models", "name", "display"})

# Per-(event_loop, account_key) sharded in-process singleflight locks (#86).
_LOOP_ACCOUNT_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    WeakKeyDictionary()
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
    """Coordinate non-browser `agy models` verification under a per-account sharded singleflight lock."""
    notified: bool | None = None

    def notify(authenticated: bool) -> None:
        nonlocal notified
        if on_auth_state_change is not None and notified is not authenticated:
            notified = authenticated
            on_auth_state_change(authenticated)

    if environment.get("AGY_ADC_AUTH", "").lower() == "true" or environment.get("GEMINI_API_KEY"):
        notify(True)
        return
    if has_fresh_agy_auth_stamp(executable, environment=environment):
        notify(True)
        return

    bounded_wait = max(
        1.0,
        float(
            AGY_AUTH_WAIT_TIMEOUT_SECONDS if wait_timeout_seconds is None else wait_timeout_seconds
        ),
    )
    bounded_poll = max(
        0.1,
        float(
            AGY_AUTH_POLL_INTERVAL_SECONDS
            if poll_interval_seconds is None
            else poll_interval_seconds
        ),
    )
    deadline = time.monotonic() + bounded_wait

    async with _acquire_account_auth_singleflight(
        executable=executable,
        environment=environment,
        cancel_check=cancel_check,
        deadline=deadline,
        on_unauthenticated_peer=lambda: notify(False),
    ) as already_verified:
        if already_verified or has_fresh_agy_auth_stamp(executable, environment=environment):
            notify(True)
            return
        status, models = await _probe_agy_models(executable, environment)
        if status == "timeout" and time.monotonic() < deadline:
            status, models = await _probe_agy_models(executable, environment)
        if status == "ok":
            write_agy_auth_stamp(executable, status="ok", environment=environment, models=models)
            notify(True)
            return
        if status == "timeout":
            logger.warning(
                "Antigravity 'agy models' probe timed out twice ({:.0f}s each); treating as transient latency rather than 401.",
                AGY_AUTH_PROBE_TIMEOUT_SECONDS,
            )
            return

        write_agy_auth_stamp(executable, status="unauthenticated", environment=environment)
        _clear_auth_probe_cache()
        notify(False)
        logger.warning(
            "Antigravity is not signed in; waiting up to {:.0f}s for fresh login...",
            max(1.0, deadline - time.monotonic()),
        )
        while time.monotonic() < deadline:
            await _sleep_cancellable(
                min(
                    bounded_poll * random.uniform(*AGY_AUTH_POLL_JITTER_RANGE),
                    max(0.05, deadline - time.monotonic()),
                ),
                cancel_check=cancel_check,
            )
            refreshed_env = build_isolated_harness_env(
                "antigravity",
                mode="quota_probe",
                base_env=apply_harness_profile_environment(
                    "antigravity",
                    os.environ,
                    profile_id=_infer_profile_id(environment),
                ),
            )
            pstatus, pmodels = await _probe_agy_models(executable, refreshed_env)
            if pstatus == "ok":
                write_agy_auth_stamp(
                    executable, status="ok", environment=refreshed_env, models=pmodels
                )
                notify(True)
                logger.info("Antigravity fresh account login detected; resuming headless turns.")
                return
        raise RuntimeError(
            "Antigravity authentication unavailable: not signed in after waiting for fresh login "
            "(sign in via Accounts & Budgets or 'agy login')."
        )


def invalidate_agy_headless_auth(
    executable: Path, *, environment: Mapping[str, str] | None = None
) -> None:
    """Mark `executable`'s target profile stamp unauthenticated after a genuine mid-turn auth failure."""
    write_agy_auth_stamp(executable, status="unauthenticated", environment=environment)
    _clear_auth_probe_cache()


def is_agy_session_auth_error(detail: str | None) -> bool:
    """Return whether `detail` indicates a genuine expired/missing sign-in (never a lock timeout #86)."""
    if not detail or is_lock_timeout_detail(detail):
        return False
    return bool(_AGY_SESSION_AUTH_ERROR_RE.search(detail))


def parse_agy_models_table(stdout: str) -> tuple[tuple[str, str], ...]:
    """Parse `(model_id, display_name)` rows from `agy models` stdout."""
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in stdout.split("\n"):
        cleaned = _ANSI_RE.sub("", raw.rstrip("\r").rsplit("\r", 1)[-1]).strip()
        if not cleaned or (m := _MODELS_ROW_RE.match(cleaned)) is None:
            continue
        mid, disp = m.group(1).strip(), " ".join(m.group(2).split())
        if mid.lower() in _HEADER_TOKENS or not any(ch in mid for ch in "-./0123456789"):
            continue
        if (low := mid.lower()) not in seen:
            seen.add(low)
            rows.append((mid, disp))
    return tuple(rows)


def is_agy_models_table_output(returncode: int, stdout: str, stderr: str) -> bool:
    """Return whether `agy models` exited cleanly with at least one model row."""
    return (
        returncode == 0
        and "Error:" not in stdout
        and "Error:" not in stderr
        and bool(parse_agy_models_table(stdout))
    )


def read_cached_agy_models(
    *, environment: Mapping[str, str] | None = None, home: Path | None = None
) -> tuple[tuple[str, str], ...]:
    """Read the freshest cached `(model_id, display_name)` list from `agy_headless_auth.json`."""
    state = _read_auth_state(home=home)
    if not state:
        return ()
    pref_dir = (
        os.path.normcase(str(_resolve_cli_dir(environment)))
        if environment is not None
        else os.path.normcase(str(resolve_profile_config_dir("antigravity", home=home)))
    )
    cands: list[tuple[int, float, tuple[tuple[str, str], ...]]] = []
    for key, entry in state.items():
        if not isinstance(entry, Mapping) or entry.get("status") != "ok":
            continue
        raw_m = entry.get("models")
        if not isinstance(raw_m, list) or not raw_m:
            continue
        parsed = tuple(
            (it[0].strip(), " ".join(it[1].split()))
            for it in raw_m
            if isinstance(it, list | tuple)
            and len(it) == 2
            and isinstance(it[0], str)
            and isinstance(it[1], str)
            and it[0].strip()
        )
        if parsed:
            va = entry.get("verified_at")
            cands.append(
                (
                    1 if key.endswith(f"::{pref_dir}") else 0,
                    float(va) if isinstance(va, int | float) else 0.0,
                    parsed,
                )
            )
    if not cands:
        return ()
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return cands[0][2]


def has_fresh_agy_auth_stamp(
    executable: Path,
    *,
    environment: Mapping[str, str] | None = None,
    ttl_seconds: float | None = None,
) -> bool:
    """Return whether `agy_headless_auth.json` holds an unexpired `'ok'` stamp matching credential mtime."""
    entry = _read_auth_state().get(_auth_key(executable, environment))
    if not isinstance(entry, Mapping) or entry.get("status") != "ok":
        return False
    va = entry.get("verified_at")
    if not isinstance(va, int | float) or isinstance(va, bool):
        return False
    if (
        isinstance(rsig := entry.get("cred_sig"), list)
        and _cred_sig(_resolve_cli_dir(environment)) != rsig
    ):
        return False
    now = time.time()
    age = now - float(va)
    if age < 0.0:
        return False
    if ttl_seconds is not None:
        return age <= ttl_seconds
    exp = entry.get("expires_at")
    return (
        now <= float(exp)
        if isinstance(exp, int | float) and not isinstance(exp, bool)
        else age <= AGY_AUTH_STAMP_TTL_SECONDS
    )


def has_unauthenticated_agy_auth_stamp(
    executable: Path, *, environment: Mapping[str, str] | None = None
) -> bool:
    """Return whether `agy_headless_auth.json` currently records this profile as unauthenticated."""
    entry = _read_auth_state().get(_auth_key(executable, environment))
    return isinstance(entry, Mapping) and entry.get("status") == "unauthenticated"


def write_agy_auth_stamp(
    executable: Path,
    *,
    status: str,
    environment: Mapping[str, str] | None = None,
    models: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Persist jittered `status` (`'ok'` or `'unauthenticated'`), credential mtime, and model table."""
    sfile = user_state_dir() / AGY_HEADLESS_AUTH_STATE_FILENAME
    key = _auth_key(executable, environment)
    with suppress(OSError):
        sfile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with exclusive_file_lock(sfile.with_suffix(".state.lock")):
            raw = json.loads(sfile.read_text(encoding="utf-8")) if sfile.is_file() else {}
            state = raw if isinstance(raw, dict) else {}
            now = time.time()
            if status == "ok":
                prior = state.get(key)
                payload: dict[str, object] = {
                    "status": "ok",
                    "verified_at": now,
                    "expires_at": now
                    + AGY_AUTH_STAMP_TTL_SECONDS * random.uniform(*AGY_AUTH_STAMP_JITTER_RANGE),
                    "cred_sig": _cred_sig(_resolve_cli_dir(environment)),
                }
                if models:
                    payload["models"] = [[mid, lbl] for mid, lbl in models]
                elif isinstance(prior, dict) and isinstance(prior.get("models"), list):
                    payload["models"] = prior["models"]
                state[key] = payload
            else:
                state[key] = {"status": status, "checked_at": now}
            write_private_text(sfile, json.dumps(state, separators=(",", ":")) + "\n")
            invalidate_stat_cached_json(sfile)


def configured_agy_model_provider(home: Path | None = None) -> str | None:
    """Read `modelProvider` from the active Antigravity profile's `settings.json` if configured."""
    raw = read_stat_cached_json(
        resolve_profile_config_dir("antigravity", home=home) / "settings.json"
    )
    prov = raw.get("modelProvider") if isinstance(raw, Mapping) else None
    return prov if isinstance(prov, str) else None


async def has_agy_account_login(
    executable: Path, *, environment: Mapping[str, str] | None = None
) -> bool:
    """Return whether `agy models` succeeds for the active or supplied Antigravity profile."""
    if environment is None and active_account_profile_id("antigravity") == SIGNED_OUT_PROFILE_ID:
        return False
    base = (
        environment
        if environment is not None
        else apply_harness_profile_environment("antigravity", os.environ)
    )
    clean = build_isolated_harness_env("antigravity", mode="quota_probe", base_env=base)
    cli_dir = _resolve_cli_dir(clean)
    is_def = True
    with suppress(OSError):
        is_def = cli_dir.resolve() == default_harness_config_dir("antigravity").resolve()
    watched = (*agy_profile_credential_paths(cli_dir, is_default=is_def), cli_dir / "settings.json")

    async def probe() -> bool:
        rc, out, err = await run_auth_probe([str(executable), "models"], environment=clean)
        parsed = (
            parse_agy_models_table(out)
            if (rc == 0 and "Error:" not in out and "Error:" not in err)
            else ()
        )
        if parsed:
            write_agy_auth_stamp(executable, status="ok", environment=clean, models=parsed)
            return True
        return False

    return await cached_account_auth_probe(
        "agy:default" if is_def else f"agy:{cli_dir.name}", executable, watched, probe
    )


async def can_open_agy_standby(
    *, model: str | None = None, session_dir: Path | None = None
) -> bool:
    """Return non-interactively whether `agy` is installed and authenticated for standby."""
    if (exe := find_installed_cli("agy", default_agy_installed_path())) is None:
        return False
    try:
        if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
            return await check_auth_method(exe, os.environ, method_id="agent-platform")
        if describe_session_auth("antigravity", session_dir, default_model=model).mode == "api_key":
            rep = await probe_session_api_key_pool(
                "antigravity",
                session_dir,
                default_model=model,
                use_cache=True,
                persist_quarantine=True,
            )
            if rep.quarantined_verdicts and rep.healthy_entries:
                logger.warning("{}", rep.format_quarantine_notice(is_zh=False))
            return bool(rep.healthy_entries)
        return await _has_session_agy_login(exe, session_dir=session_dir, model=model)
    except (OSError, TimeoutError, RuntimeError, SystemExit):
        return False


async def ensure_agy_cli_authenticated(
    executable: Path, *, model: str | None = None, session_dir: Path | None = None
) -> None:
    """Verify Antigravity credentials on the foreground TTY before starting or resuming a session."""
    if os.environ.get("AGY_ADC_AUTH", "").lower() == "true":
        if not await check_auth_method(executable, os.environ, method_id="agent-platform"):
            if (gcloud := resolve_cli_executable("gcloud")) is None:
                raise SystemExit("forersi: AGY_ADC_AUTH=true requires gcloud ADC login.")
            await prompt_login_choice(
                "Antigravity ADC authentication (AGY_ADC_AUTH=true) is not configured:",
                ("Sign in with gcloud auth application-default login",),
            )
            if await run_interactive_login(
                [str(gcloud), "auth", "application-default", "login"]
            ) != 0 or not await check_auth_method(
                executable, os.environ, method_id="agent-platform"
            ):
                raise SystemExit(CANCELLED_SIGN_IN)
        return
    snap = describe_session_auth("antigravity", session_dir, default_model=model)
    if snap.mode == "api_key":
        rep = await probe_session_api_key_pool(
            "antigravity", session_dir, default_model=model, use_cache=True, persist_quarantine=True
        )
        if not rep.healthy_entries:
            raise SystemExit(f"forersi: {rep.format_failure_summary(is_zh=False)}")
        if rep.quarantined_verdicts:
            logger.warning("{}", rep.format_quarantine_notice(is_zh=False))
        return
    if await _has_session_agy_login(executable, session_dir=session_dir, model=model):
        return
    if configured_agy_model_provider() == "gemini" and snap.mode != "oauth":
        entered = await prompt_secret(
            "Antigravity settings.json selects modelProvider='gemini'. Enter GEMINI_API_KEY: "
        )
        await _verify_and_bind_interactive_key(entered, session_dir=session_dir, model=model)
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
            "antigravity", lambda env: run_agy_interactive_sign_in(executable, environment=env)
        ):
            raise SystemExit(CANCELLED_SIGN_IN)
    else:
        entered = await prompt_secret("GEMINI_API_KEY (comma/space-separated for multiple): ")
        await _verify_and_bind_interactive_key(entered, session_dir=session_dir, model=model)


async def run_agy_interactive_sign_in(executable: Path, *, environment: dict[str, str]) -> bool:
    """Run interactive `agy login` scoped to `environment` and verify file-backed credentials."""
    penv = build_isolated_harness_env("antigravity", mode="quota_probe", base_env=environment)
    login_args = ["login"]
    with suppress(OSError, TimeoutError):
        if (
            await run_auth_probe(
                [str(executable), "login", "--help"], environment=penv, timeout_seconds=5.0
            )
        )[0] != 0:
            login_args = ["acp", "--login"]
    if await run_interactive_login([str(executable), *login_args], environment=penv) != 0:
        return False
    return await has_agy_account_login(executable, environment=penv)


# -------------------------------------------------------------------------
# Internal sharded singleflight lock & probe helpers
# -------------------------------------------------------------------------


async def _probe_agy_models(
    executable: Path, environment: Mapping[str, str]
) -> tuple[Literal["ok", "unauthenticated", "timeout"], tuple[tuple[str, str], ...]]:
    try:
        rc, out, err = await run_auth_probe(
            [str(executable), "models"],
            environment=build_isolated_harness_env(
                "antigravity", mode="quota_probe", base_env=environment
            ),
            timeout_seconds=AGY_AUTH_PROBE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        return "timeout", ()
    except OSError:
        return "unauthenticated", ()
    if rc != 0 or "Error:" in out or "Error:" in err:
        return "unauthenticated", ()
    parsed = parse_agy_models_table(out)
    return ("ok", parsed) if parsed else ("unauthenticated", ())


@asynccontextmanager
async def _acquire_account_auth_singleflight(
    *,
    executable: Path,
    environment: Mapping[str, str],
    cancel_check: Callable[[], bool] | None,
    deadline: float,
    on_unauthenticated_peer: Callable[[], None] | None = None,
) -> AsyncGenerator[bool]:
    """Acquire per-account sharded in-process + OS locks; raise `AccountLockTimeoutError` on contention (#86)."""
    loop = asyncio.get_running_loop()
    profile_shard = _infer_profile_id(environment) or "default"
    shard_map = _LOOP_ACCOUNT_LOCKS.setdefault(loop, {})
    async_lock = shard_map.setdefault(profile_shard, asyncio.Lock())
    if on_unauthenticated_peer is not None and has_unauthenticated_agy_auth_stamp(
        executable, environment=environment
    ):
        on_unauthenticated_peer()

    async with async_lock:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        if has_fresh_agy_auth_stamp(executable, environment=environment):
            yield True
            return
        lock_path = account_profile_lock_path("antigravity", profile_shard, scope="auth_gate")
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
                    raise AccountLockTimeoutError(
                        f"Account lock timeout waiting on Antigravity singleflight lock for profile {profile_shard!r}."
                    )
                await asyncio.sleep(
                    min(
                        0.25 * random.uniform(*AGY_AUTH_POLL_JITTER_RANGE),
                        max(0.05, deadline - time.monotonic()),
                    )
                )
            yield has_fresh_agy_auth_stamp(executable, environment=environment)
        finally:
            if locked:
                unlock_file(handle)
            with suppress(OSError):
                handle.close()


async def _sleep_cancellable(seconds: float, *, cancel_check: Callable[[], bool] | None) -> None:
    end = time.monotonic() + max(0.05, seconds)
    while True:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Antigravity headless turn cancelled while waiting for sign-in.")
        if (rem := end - time.monotonic()) <= 0:
            return
        await asyncio.sleep(min(0.25, rem))


async def _has_session_agy_login(
    executable: Path, *, session_dir: Path | None, model: str | None
) -> bool:
    async def _probe_one(profile_id: str | None) -> bool:
        if profile_id is None:
            return await has_agy_account_login(executable)
        env = build_isolated_harness_env(
            "antigravity",
            mode="quota_probe",
            base_env=apply_harness_profile_environment(
                "antigravity", os.environ, profile_id=profile_id
            ),
        )
        return await has_agy_account_login(executable, environment=env)

    return await probe_session_oauth_pool_login(
        "antigravity", session_dir, model=model, probe_profile=_probe_one
    )


async def _verify_and_bind_interactive_key(
    raw_keys: str, *, session_dir: Path | None, model: str | None
) -> None:
    if session_dir is not None:
        try:
            rep = await probe_and_configure_session_api_keys(
                "antigravity", session_dir, raw_keys, default_model=model
            )
        except ValueError as err:
            raise SystemExit(f"forersi: {err}") from None
        if rep.quarantined_verdicts:
            logger.warning("{}", rep.format_quarantine_notice(is_zh=False))
        return
    os.environ["GEMINI_API_KEYS"] = raw_keys
    rep = await probe_session_api_key_pool(
        "antigravity", None, default_model=model, use_cache=False, persist_quarantine=False
    )
    if not rep.healthy_entries:
        os.environ.pop("GEMINI_API_KEYS", None)
        raise SystemExit(f"forersi: {rep.format_failure_summary(is_zh=False)}")
    toks = [e.raw_token for e in rep.healthy_entries]
    if len(toks) == 1:
        os.environ.pop("GEMINI_API_KEYS", None)
        os.environ["GEMINI_API_KEY"] = toks[0]
    else:
        os.environ["GEMINI_API_KEYS"] = ",".join(toks)


def _read_auth_state(*, home: Path | None = None) -> dict[str, object]:
    base = state_root_for_home(home) if home is not None else user_state_dir()
    raw = read_stat_cached_json(base / AGY_HEADLESS_AUTH_STATE_FILENAME)
    return dict(raw) if isinstance(raw, Mapping) else {}


def _resolve_cli_dir(environment: Mapping[str, str] | None) -> Path:
    if environment is not None and (
        rh := str(environment.get("HOME") or environment.get("USERPROFILE") or "").strip()
    ):
        cand = Path(rh).expanduser() / ".gemini" / "antigravity-cli"
        with suppress(OSError):
            return cand.resolve()
        return cand
    res = resolve_profile_config_dir("antigravity")
    with suppress(OSError):
        return res.resolve()
    return res


def _infer_profile_id(environment: Mapping[str, str] | None) -> str | None:
    cli_dir = _resolve_cli_dir(environment)
    with suppress(OSError):
        if cli_dir.resolve() == default_harness_config_dir("antigravity").resolve():
            return "default"
    return cli_dir.name or None


def _cred_sig(cli_dir: Path) -> list[list[object]]:
    is_def = True
    with suppress(OSError):
        is_def = cli_dir.resolve() == default_harness_config_dir("antigravity").resolve()
    sig: list[list[object]] = []
    for p in (*agy_profile_credential_paths(cli_dir, is_default=is_def), cli_dir / "settings.json"):
        with suppress(OSError):
            st = p.stat()
            sig.append([os.path.normcase(str(p)), st.st_mtime_ns, st.st_size])
    return sig


def _auth_key(executable: Path, environment: Mapping[str, str] | None = None) -> str:
    try:
        enorm = os.path.normcase(str(executable.resolve()))
    except OSError:
        enorm = os.path.normcase(str(executable))
    return f"{enorm}::{os.path.normcase(str(_resolve_cli_dir(environment)))}"


def _clear_auth_probe_cache() -> None:
    with suppress(OSError):
        (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)
