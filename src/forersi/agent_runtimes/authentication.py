# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pre-session credential probes and foreground interactive sign-in helpers for agent CLIs."""

import asyncio
import getpass
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    AUTH_PROBE_CACHE_FILENAME,
    HARNESS_AMBIENT_API_KEYS,
    HARNESS_AMBIENT_OAUTH_GATEWAY_VARS,
    ISOLATED_PROFILE_HARNESSES,
    PROFILE_METADATA_FILENAME,
    SIGNED_OUT_PROFILE_ID,
    active_account_profile_id,
    apply_harness_profile_environment,
    clear_profile_quota_exhaustion,
    default_harness_config_dir,
    describe_session_auth,
    finalize_staged_account_profile,
    inspect_local_harness_account,
    prepare_staged_login_directory,
    probe_session_api_key_pool,
    remove_isolated_profile_storage,
)
from forersi.agent_runtimes.account_profiles.provisioning import write_active_profile_marker
from forersi.config import CanonicalHarness, ReasoningEffort, user_state_dir
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "AUTH_PROBE_CACHE_FILENAME",
    "CANCELLED_SIGN_IN",
    "HARNESS_SUPPORTED_EFFORTS",
    "STANDBY_HARNESS_MODELS",
    "cached_account_auth_probe",
    "can_open_session_standby",
    "check_session_api_keys_ready",
    "default_effort_for_harness_model",
    "default_harness_allocation_model",
    "default_harness_effort",
    "default_harness_model",
    "ensure_session_or_interactive_auth",
    "has_fast_local_harness_credentials",
    "normalize_and_validate_harness_model_effort",
    "pi_default_model_for_provider",
    "prompt_login_choice",
    "prompt_secret",
    "run_auth_probe",
    "run_interactive_login",
    "run_isolated_or_default_sign_in",
    "verify_session_api_keys_or_exit",
]

CANCELLED_SIGN_IN = "forersi: Sign-in was not completed; session was not started."
AUTH_PROBE_CACHE_TTL_SECONDS = 1800.0
STANDBY_HARNESS_MODELS: tuple[tuple[CanonicalHarness, str, str], ...] = (
    ("codex", "gpt-5.4", "gpt-5.4"),
    ("claude", "claude-opus-4-6", "claude-sonnet-4-6"),
    ("antigravity", "gemini-2.5-pro", "gemini-2.5-pro"),
    ("pi", "gpt-5.4", "gpt-5.4"),
)
HARNESS_SUPPORTED_EFFORTS: dict[CanonicalHarness, frozenset[ReasoningEffort]] = {
    "antigravity": frozenset({"low", "medium", "high", "xhigh"}),
    "claude": frozenset({"low", "medium", "high", "xhigh", "max"}),
    "codex": frozenset({"minimal", "low", "medium", "high", "xhigh"}),
    "pi": frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"}),
}


def default_harness_effort(harness: str) -> ReasoningEffort:
    """Return default reasoning effort (`high` for `antigravity`/`agy`, `medium` elsewhere; never `xhigh`)."""
    return "high" if normalize_budget_harness_key(harness) == "antigravity" else "medium"


def default_effort_for_harness_model(
    harness: str,
    model: str | None,
    *,
    session_directory: Path | None = None,
) -> ReasoningEffort | None:
    """Return default reasoning effort for `(harness, model)`, or `None` when effort is unsupported."""
    norm = normalize_budget_harness_key(harness)
    if norm == "antigravity":
        if _is_agy_api_key_mode(session_directory):
            return None
        if model:
            from forersi.agent_runtimes.antigravity.customizations import (
                agy_model_supported_efforts,
                canonicalize_agy_model_slug,
            )

            supported = agy_model_supported_efforts(model)
            if not supported:
                return None
            _, embedded = canonicalize_agy_model_slug(model)
            if (
                embedded is not None
                and embedded in supported
                and embedded in HARNESS_SUPPORTED_EFFORTS["antigravity"]
            ):
                return embedded
            return "high" if "high" in supported else "medium"
    return default_harness_effort(norm)


def _is_agy_api_key_mode(session_directory: Path | None = None) -> bool:
    """Return whether Antigravity is running in `GEMINI_API_KEY` mode for `session_directory`."""
    if os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true":
        return False
    return describe_session_auth("antigravity", session_directory).mode == "api_key"


def default_harness_model(
    harness: str,
    *,
    session_directory: Path | None = None,
) -> str | None:
    """Return ForeRSI's default entry model when `--model` is omitted (`None` = use CLI's own default)."""
    _ = harness, session_directory
    return None


_PI_PROVIDER_PUBLIC_DEFAULT_MODELS: dict[str, str] = {
    "openai": "openai/gpt-5.4",
    "openai-codex": "openai-codex/gpt-5.4",
    "anthropic": "anthropic/claude-sonnet-4-6",
    "google": "google/gemini-2.5-pro",
    "google-ai-ultra": "google-ai-ultra/gemini-2.5-pro",
    "google-gemini-cli": "google-gemini-cli/gemini-2.5-pro",
    "deepseek": "deepseek/deepseek-reasoner",
    "openrouter": "openrouter/openai/gpt-5.4",
    "xai": "xai/grok-3",
    "groq": "groq/llama-3.3-70b-versatile",
    "mistral": "mistral/mistral-large-latest",
    "moonshot": "moonshotai/kimi-k2",
    "moonshotai": "moonshotai/kimi-k2",
    "moonshotai-cn": "moonshotai-cn/kimi-k2",
    "github-copilot": "github-copilot/gpt-5.4",
}


def pi_default_model_for_provider(
    provider: str,
    *,
    config_dir: Path | None = None,
) -> str | None:
    """Return a concrete non-Opus `provider/model` slug for Pi `provider` using cached catalogs first."""
    clean_provider = provider.strip().lower()
    if not clean_provider:
        return None
    if config_dir is not None:
        for catalog_name in ("models-store.json", "models.json"):
            catalog = read_json_object(config_dir / catalog_name)
            if not isinstance(catalog, Mapping):
                continue
            providers_map = catalog.get("providers")
            if isinstance(providers_map, Mapping):
                prov_entry = providers_map.get(clean_provider)
                raw_models = prov_entry.get("models") if isinstance(prov_entry, Mapping) else None
                if isinstance(raw_models, list):
                    for item in raw_models:
                        raw_id = (
                            item.get("id")
                            if isinstance(item, Mapping)
                            else (item if isinstance(item, str) else None)
                        )
                        if (
                            isinstance(raw_id, str)
                            and (cleaned := raw_id.strip())
                            and "opus" not in cleaned.lower()
                        ):
                            return (
                                cleaned
                                if cleaned.startswith(f"{clean_provider}/")
                                else f"{clean_provider}/{cleaned}"
                            )
    return _PI_PROVIDER_PUBLIC_DEFAULT_MODELS.get(clean_provider)


def default_harness_allocation_model(
    harness: str,
    *,
    session_directory: Path | None = None,
) -> str:
    """Return a concrete non-Opus fallback model slug derived from probed models or public defaults."""
    norm = normalize_budget_harness_key(harness)
    if norm == "antigravity":
        if _is_agy_api_key_mode(session_directory):
            return "gemini-2.5-pro"
        from forersi.agent_runtimes.antigravity.customizations import agy_healthy_family_model_slugs

        probed_slugs = agy_healthy_family_model_slugs("Gemini", is_api_key=False)
        return probed_slugs[0] if probed_slugs else "gemini-2.5-pro"
    if norm == "pi":
        from forersi.agent_runtimes.account_profiles import (
            configured_pi_providers,
            healthy_family_canonical_slugs,
            resolve_effective_harness_model,
            resolve_profile_config_dir,
            summarize_session_model_family_readiness,
        )

        pi_dir = resolve_profile_config_dir("pi")
        auth_snap = describe_session_auth("pi", session_directory)
        if auth_snap.mode == "api_key" and auth_snap.healthy_keys:
            first_provider = auth_snap.healthy_keys[0].provider
            if mapped := pi_default_model_for_provider(first_provider, config_dir=pi_dir):
                return mapped
        effective_pi = resolve_effective_harness_model("pi", None)
        if effective_pi and "*" not in effective_pi and "/" in effective_pi:
            return effective_pi
        rows = summarize_session_model_family_readiness(
            session_directory,
            default_harness="pi",
        )
        for short_harness, family, healthy_n, _, _, is_api_key in rows:
            if short_harness != "pi" or healthy_n <= 0:
                continue
            slugs = healthy_family_canonical_slugs(
                "pi",
                family,
                is_api_key=is_api_key,
                session_directory=session_directory,
                default_harness="pi",
            )
            if slugs:
                return slugs[0]
        providers = sorted(configured_pi_providers(pi_dir, include_ambient=True))
        for prov in providers:
            if mapped := pi_default_model_for_provider(prov, config_dir=pi_dir):
                return mapped
    for candidate_harness, _, pool_model in STANDBY_HARNESS_MODELS:
        if candidate_harness == norm:
            return pool_model
    return "gpt-5.4"


def normalize_and_validate_harness_model_effort(
    harness: str,
    model: str,
    effort: ReasoningEffort | None,
    *,
    default_effort: ReasoningEffort | None = None,
    allowed_models: Sequence[str] = (),
    session_directory: Path | None = None,
    home: Path | None = None,
) -> tuple[str, ReasoningEffort | None]:
    """Canonicalize and validate `(harness, model, effort)` before admitting a team allocation.

    Called at `submit_task` intake (both Layer-1 and Layer-2 inner role validation) so display names
    normalize into executable slugs, standalone models never inherit unsupported `--effort`, and
    invalid `(harness, model, effort)` combinations fail immediately in-turn regardless of whether
    `cost_budget` is set.
    """
    norm_harness = normalize_budget_harness_key(harness)
    clean_model = " ".join((model or "").strip().split())
    if not clean_model:
        raise ValueError(f"Model name for harness {norm_harness!r} cannot be empty.")

    if norm_harness == "antigravity":
        from forersi.agent_runtimes.antigravity.customizations import (
            normalize_and_validate_agy_model_effort,
        )

        return normalize_and_validate_agy_model_effort(
            clean_model,
            effort,
            default_effort=default_effort or default_harness_effort("antigravity"),
            api_key_mode=_is_agy_api_key_mode(session_directory),
            allowed_models=allowed_models,
            home=home,
        )

    if any(ch.isspace() for ch in clean_model):
        raise ValueError(
            f"Model {clean_model!r} for harness {norm_harness!r} looks like a display label "
            "rather than an executable model slug; pass a canonical model ID with no spaces."
        )

    lower_model = clean_model.lower()
    if norm_harness == "codex" and lower_model.startswith(
        (
            "gemini-",
            "claude-",
            "google/",
            "google-ai-ultra/",
            "google-gemini-cli/",
            "anthropic/",
            "openai-codex/",
        )
    ):
        raise ValueError(
            f"Model {clean_model!r} belongs to another vendor/harness and cannot run on `codex`; "
            "pass a Codex-compatible model slug (such as `gpt-5.4` or `gpt-5.3-codex-spark`)."
        )
    if norm_harness == "claude" and (
        lower_model.startswith(
            (
                "gemini-",
                "gpt-",
                "o1-",
                "o3-",
                "o4-",
                "codex-",
                "openai/",
                "openai-codex/",
                "google/",
                "google-ai-ultra/",
                "google-gemini-cli/",
            )
        )
        or lower_model in {"o1", "o3", "o4"}
    ):
        raise ValueError(
            f"Model {clean_model!r} belongs to another vendor/harness and cannot run on `claude`; "
            "pass a Claude model slug (such as `claude-sonnet-4-6` or `claude-haiku-4-5`)."
        )

    supported_efforts = HARNESS_SUPPORTED_EFFORTS.get(
        norm_harness,  # type: ignore[arg-type]
        HARNESS_SUPPORTED_EFFORTS["pi"],
    )
    if norm_harness == "pi" and ":" in clean_model:
        base_candidate, _, suffix = clean_model.rpartition(":")
        norm_suffix = suffix.strip().lower()
        if base_candidate and norm_suffix in supported_efforts:
            if effort is not None and effort != norm_suffix:
                raise ValueError(
                    f"Pi model {clean_model!r} already embeds thinking level {norm_suffix!r}, "
                    f"which conflicts with explicit effort {effort!r}."
                )
            clean_model = base_candidate
            effort = norm_suffix  # type: ignore[assignment]

    if effort is not None:
        if effort not in supported_efforts:
            supported_text = ", ".join(sorted(supported_efforts))
            raise ValueError(
                f"Harness {norm_harness!r} does not support effort {effort!r} "
                f"(supported: {supported_text})."
            )
        return clean_model, effort

    inherited = default_effort if default_effort in supported_efforts else None
    resolved_effort = inherited or default_harness_effort(norm_harness)
    return clean_model, resolved_effort


async def cached_account_auth_probe(
    harness: str,
    executable: Path,
    watched_paths: Sequence[Path],
    probe: Callable[[], Awaitable[bool]],
) -> bool:
    """Reuse a recent verified account-auth result when binary and config file mtimes are unchanged.

    Avoids multi-second remote network checks (such as `agy models` ~2.1s or Node CLI cold starts)
    on repeat `standby` / `resume` / `run` opens while immediately re-probing whenever the CLI
    binary or local credential/settings files change on disk or the 30-minute TTL expires.
    """
    resolved_exec = executable.resolve()
    exec_mtime_ns = stat_mtime_ns(resolved_exec)
    if exec_mtime_ns < 0:
        return await probe()
    resolved_watched = tuple(path.expanduser() for path in watched_paths)
    watched_mtimes = {str(path): stat_mtime_ns(path) for path in resolved_watched}
    cache_key = f"{harness}:{resolved_exec}"
    cache_file = user_state_dir() / AUTH_PROBE_CACHE_FILENAME
    entries = read_json_object(cache_file) or {}
    now = time.time()
    cached = entries.get(cache_key)
    if (
        isinstance(cached, dict)
        and isinstance(verified_at := cached.get("verified_at"), (int, float))
        and 0.0 <= now - float(verified_at) <= AUTH_PROBE_CACHE_TTL_SECONDS
        and cached.get("executable_mtime_ns") == exec_mtime_ns
        and cached.get("watched_mtimes") == watched_mtimes
    ):
        return True

    ok = await probe()
    if ok:
        entries[cache_key] = {
            "verified_at": time.time(),
            "executable_mtime_ns": exec_mtime_ns,
            "watched_mtimes": watched_mtimes,
        }
        write_auth_probe_cache(cache_file, entries)
    elif cache_key in entries:
        entries.pop(cache_key, None)
        write_auth_probe_cache(cache_file, entries)
    return ok


async def run_auth_probe(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    timeout_seconds: float = 15.0,
) -> tuple[int, str, str]:
    """Execute a non-interactive CLI status probe and return `(returncode, stdout, stderr)`.

    Called by `AgentRuntime.ensure_authenticated` implementations before opening a workflow
    session. Detaches `stdin` (`DEVNULL`) so an unauthenticated CLI cannot hang waiting for input,
    and terminates and reaps the child process if `timeout_seconds` expires or the task is cancelled.
    """
    merged_environment = (
        None
        if environment is None
        else (dict(environment) if "PATH" in environment else {**os.environ, **environment})
    )
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name != "nt"),
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            stdout, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            await terminate_process_tree(
                process,
                timeout=1.0,
                assume_pgrp_leader=(os.name != "nt"),
            )
        raise
    assert process.returncode is not None
    return (
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def run_interactive_login(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> int:
    """Run a backend's native login or trust command attached to the operator's terminal.

    Called by `AgentRuntime.ensure_authenticated` implementations when `run_auth_probe` reports
    missing credentials. Inherits the foreground TTY unless `stdin_text` supplies a one-shot secret
    over a pipe (e.g., `codex login --with-api-key`), and terminates the subprocess on cancellation.
    """
    merged_environment = (
        None
        if environment is None
        else (dict(environment) if "PATH" in environment else {**os.environ, **environment})
    )
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else None,
    )
    try:
        if stdin_text is not None:
            assert process.stdin is not None
            process.stdin.write(stdin_text.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        return await process.wait()
    except BaseException:
        if process.returncode is None:
            await terminate_process_tree(process, timeout=1.0)
        raise
    finally:
        with suppress(OSError):
            (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)


async def prompt_login_choice(
    heading: str,
    options: Sequence[str],
    *,
    default_index: int = 0,
) -> int:
    """Display a numbered authentication menu on `stderr` and return the zero-based selection."""
    if not options:
        raise ValueError("At least one login option is required.")
    default_choice = max(0, min(default_index, len(options) - 1))
    print(heading, file=sys.stderr)
    for index, label in enumerate(options, start=1):
        print(f"  {index}. {label}", file=sys.stderr)

    def read_selection() -> int:
        while True:
            sys.stderr.write(f"Select 1-{len(options)} [{default_choice + 1}]: ")
            sys.stderr.flush()
            answer = sys.stdin.readline()
            if not answer:
                raise EOFError
            stripped = answer.strip()
            if not stripped:
                return default_choice
            if stripped.isdigit() and 1 <= (choice := int(stripped)) <= len(options):
                return choice - 1
            print(f"Enter a number from 1 to {len(options)}.", file=sys.stderr)

    try:
        return await asyncio.to_thread(read_selection)
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None


async def prompt_secret(prompt: str) -> str:
    """Read a non-empty API key from the operator's terminal without echoing or writing to disk.

    Called by `ensure_authenticated` in Codex and Antigravity runtimes. Empty input, `EOF`, or
    `Ctrl+C` raises `SystemExit(CANCELLED_SIGN_IN)` before any session state is created.
    """
    try:
        value = (await asyncio.to_thread(getpass.getpass, prompt, sys.stderr)).strip()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None
    if not value:
        raise SystemExit(CANCELLED_SIGN_IN)
    return value


async def check_session_api_keys_ready(
    harness_name: str,
    *,
    model: str | None = None,
    session_dir: Path | None = None,
) -> bool | None:
    """Return `True`/`False` via 1-token probe when session API keys are active, else `None`.

    Called by `can_open_session_standby` and `antigravity.auth_gate.can_open_agy_standby` to
    short-circuit non-interactive standby checks when the session uses explicit API keys.
    """
    snapshot = describe_session_auth(harness_name, session_dir, default_model=model)
    if snapshot.mode != "api_key":
        return None
    report = await probe_session_api_key_pool(
        harness_name,
        session_dir,
        default_model=model,
        use_cache=True,
        persist_quarantine=True,
    )
    if report.quarantined_verdicts and report.healthy_entries:
        logger.warning("{}", report.format_quarantine_notice(is_zh=False))
    return bool(report.healthy_entries)


async def verify_session_api_keys_or_exit(
    harness_name: str,
    *,
    model: str | None = None,
    session_dir: Path | None = None,
) -> bool:
    """Verify active session API keys with 1-token probes; return `False` outside key mode.

    Called by `ensure_session_or_interactive_auth` and `antigravity.auth_gate` before starting
    a workflow session. Raises `SystemExit` with a formatted failure summary when key mode is
    active but zero healthy keys remain.
    """
    snapshot = describe_session_auth(harness_name, session_dir, default_model=model)
    if snapshot.mode != "api_key":
        return False
    report = await probe_session_api_key_pool(
        harness_name,
        session_dir,
        default_model=model,
        use_cache=True,
        persist_quarantine=True,
    )
    if not report.healthy_entries:
        raise SystemExit(f"forersi: {report.format_failure_summary(is_zh=False)}")
    if report.quarantined_verdicts:
        logger.warning("{}", report.format_quarantine_notice(is_zh=False))
    return True


async def can_open_session_standby(
    harness_name: str,
    executable: Path | None,
    oauth_probe: Callable[[Path], Awaitable[bool]],
    *,
    model: str | None = None,
    session_dir: Path | None = None,
    extra_exceptions: tuple[type[BaseException], ...] = (),
) -> bool:
    """Shared non-interactive standby check probing session API keys first, then `oauth_probe`."""
    if executable is None:
        return False
    try:
        if (
            keys_ok := await check_session_api_keys_ready(
                harness_name,
                model=model,
                session_dir=session_dir,
            )
        ) is not None:
            return keys_ok
        return await oauth_probe(executable)
    except (OSError, SystemExit, *extra_exceptions):
        return False


async def ensure_session_or_interactive_auth(
    harness_name: str,
    executable: Path,
    oauth_probe: Callable[[Path], Awaitable[bool]],
    *,
    sign_in_fn: Callable[[dict[str, str]], Awaitable[bool]],
    model: str | None = None,
    session_dir: Path | None = None,
) -> None:
    """Shared session-key -> session-OAuth-pool -> isolated/default interactive sign-in guard."""
    if await verify_session_api_keys_or_exit(
        harness_name,
        model=model,
        session_dir=session_dir,
    ):
        return
    if await oauth_probe(executable):
        return
    if not await run_isolated_or_default_sign_in(harness_name, sign_in_fn):
        raise SystemExit(CANCELLED_SIGN_IN)


def has_fast_local_harness_credentials(harness_key: str) -> tuple[bool, bool]:
    """Return `(cli_installed, has_local_credentials)` in `<3ms` without spawning subprocesses."""
    snapshot = inspect_local_harness_account(harness_key)
    return (snapshot.cli_installed, snapshot.signed_in)


async def run_isolated_or_default_sign_in(
    harness_key: str,
    sign_in_fn: Callable[[dict[str, str]], Awaitable[bool]],
    *,
    force_staged: bool = False,
    custom_label: str | None = None,
) -> bool:
    """Run `sign_in_fn(child_env)` inside a staged isolated dir or `default`, promoting on success."""
    harness_name = normalize_budget_harness_key(harness_key)
    use_staged = harness_name in ISOLATED_PROFILE_HARNESSES and (
        force_staged
        or active_account_profile_id(harness_name) == SIGNED_OUT_PROFILE_ID
        or inspect_local_harness_account(harness_name, profile_id="default").signed_in
    )
    staging_dir: Path | None = None
    try:
        if use_staged:
            staging_dir = prepare_staged_login_directory(harness_name)
            child_env = apply_harness_profile_environment(harness_name, staging_dir=staging_dir)
        else:
            default_sign_in_unsets: dict[str, str | None] = dict.fromkeys(
                (
                    *HARNESS_AMBIENT_API_KEYS.get(harness_name, ()),
                    *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS.get(harness_name, ()),
                    *(("AGY_ADC_AUTH",) if harness_name == "antigravity" else ()),
                )
            )
            child_env = apply_harness_profile_environment(
                harness_name,
                profile_id="default",
                extra_overrides=default_sign_in_unsets,
            )
            if harness_name != "claude":
                default_harness_config_dir(harness_name).mkdir(
                    mode=0o700, parents=True, exist_ok=True
                )
        if not await sign_in_fn(child_env):
            return False
        if staging_dir is not None:
            return (
                finalize_staged_account_profile(
                    harness_name,
                    staging_dir,
                    custom_label=custom_label,
                )
                is not None
            )
        clear_profile_quota_exhaustion(harness_name, "default")
        write_active_profile_marker(harness_name, "default")
        return True
    finally:
        state_dir = user_state_dir()
        for name in (AUTH_PROBE_CACHE_FILENAME, "agy_headless_auth.json"):
            with suppress(OSError):
                (state_dir / name).unlink(missing_ok=True)
        if (
            staging_dir is not None
            and staging_dir.exists()
            and not (staging_dir / PROFILE_METADATA_FILENAME).is_file()
        ):
            remove_isolated_profile_storage(harness_name, staging_dir)


def stat_mtime_ns(path: Path) -> int:
    """Return `path.stat().st_mtime_ns`, or `-1` when `path` is absent or unreadable."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def write_auth_probe_cache(cache_file: Path, entries: Mapping[str, object]) -> None:
    """Persist `entries` privately (`0o600`) to `auth_probe_cache.json`."""
    try:
        write_private_text(cache_file, json.dumps(dict(entries), separators=(",", ":")))
    except OSError as error:
        logger.debug("Failed to persist auth probe cache {}: {}", cache_file, error)
