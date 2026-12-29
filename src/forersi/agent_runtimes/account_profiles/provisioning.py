# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated profile directory layout, `active.json` marker ownership, asset linking, and env binding."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import time
import tomllib
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from loguru import logger

from forersi.utils.paths import (
    exclusive_file_lock,
    is_link_or_junction,
    link_directory,
    link_or_copy_shared_file,
    merge_and_link_shared_subdir,
    read_json_object,
    remove_directory_tree,
    safe_expanduser,
    unlink_link_or_junction,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    AGY_FILE_TOKEN_FILENAME,
    AGY_FORCE_FILE_TOKEN_ENV,
    AGY_UNIFIED_TOKEN_FILENAME,
    AUTH_PROBE_CACHE_FILENAME,
    CLAUDE_SECRET_ENV_KEYS,
    HARNESS_DIR_ENV_VAR,
    ISOLATED_PROFILE_HARNESSES,
    PI_AMBIENT_KEY_ENV_VARS,
    SIGNED_OUT_PROFILE_ID,
    agy_profile_credential_paths,
    claude_account_file_for_dir,
    default_harness_config_dir,
    find_claude_cli,
    inspect_profile_directory,
    parse_agy_oauth_token_dict,
    read_desktop_agy_oauth_payload,
    resolve_host_home,
    state_root_for_home,
)

__all__ = [
    "HARNESS_AMBIENT_API_KEYS",
    "HARNESS_AMBIENT_OAUTH_GATEWAY_VARS",
    "PROFILE_METADATA_FILENAME",
    "active_account_profile_id",
    "active_account_profile_stamp",
    "apply_harness_profile_environment",
    "ensure_agy_onboarding_complete",
    "ensure_agy_wrapper_home",
    "harness_launch_environment_overrides",
    "harness_profiles_root",
    "is_known_local_claude_profile",
    "is_promoted_profile_dir",
    "isolated_profiles_directory",
    "prepare_staged_login_directory",
    "remove_isolated_profile_storage",
    "resolve_effective_profile_id",
    "resolve_profile_config_dir",
    "run_claude_isolated_logout",
    "seed_default_agy_file_token",
    "sync_isolated_profile_links",
    "write_active_profile_marker",
]

ACTIVE_MARKER_FILENAME = "active.json"
PROFILE_METADATA_FILENAME = ".forersi-profile.json"
CLAUDE_SECRET_SETTINGS_KEYS: frozenset[str] = frozenset(
    {"apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh"}
)
HARNESS_AMBIENT_API_KEYS: dict[str, tuple[str, ...]] = {
    "antigravity": ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY"),
    "codex": ("OPENAI_API_KEY", "OPENAI_API_KEYS"),
    "claude": (*CLAUDE_SECRET_ENV_KEYS, "ANTHROPIC_API_KEYS"),
    "pi": (*PI_AMBIENT_KEY_ENV_VARS, "PI_API_KEYS"),
}
HARNESS_AMBIENT_OAUTH_GATEWAY_VARS: dict[str, tuple[str, ...]] = {
    "antigravity": ("GOOGLE_GEMINI_BASE_URL", "GEMINI_API_BASE_URL"),
    "codex": ("OPENAI_BASE_URL",),
    "claude": ("ANTHROPIC_BASE_URL",),
    "pi": (
        "GOOGLE_GEMINI_BASE_URL",
        "GEMINI_API_BASE_URL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
    ),
}
PROFILE_STAMP_CACHE: dict[Path, tuple[int, int, tuple[str, int, int]]] = {}
_CREDENTIAL_DIGEST_CACHE: dict[
    tuple[str, str],
    tuple[tuple[tuple[str, int, int], ...], str],
] = {}
_ACTIVE_FINGERPRINT_STAMP: dict[tuple[str, str], tuple[str, int]] = {}


PRIMARY_HOME_MARKER_FILENAME = ".primary-home"


def isolated_profiles_directory(harness_key: str, *, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/<harness>/profiles` holding isolated profile dirs."""
    return harness_profiles_root(harness_key, home=home) / "profiles"


def _infer_existing_primary_home(profiles_root: Path, *, harness: str) -> Path | None:
    """Infer the owning host `$HOME` from existing live profile symlinks when upgrading external state dirs."""
    profiles_dir = profiles_root / "profiles"
    if not profiles_dir.is_dir():
        return None
    if harness == "antigravity":
        subdirs: tuple[str, ...] = ("conversations", "brain")
    elif harness == "codex":
        subdirs = ("sessions", "archived_sessions")
    else:
        return None
    with suppress(OSError):
        for profile_dir in sorted(profiles_dir.iterdir()):
            if not profile_dir.is_dir() or is_link_or_junction(profile_dir):
                continue
            for subdir in subdirs:
                link_path = profile_dir / subdir
                if not is_link_or_junction(link_path) or not link_path.is_dir():
                    continue
                with suppress(OSError):
                    resolved_target = link_path.resolve()
                    if (
                        harness == "antigravity"
                        and resolved_target.parent.name == "antigravity-cli"
                        and resolved_target.parent.parent.name == ".gemini"
                        and resolved_target.parent.parent.parent.is_dir()
                    ):
                        return resolved_target.parent.parent.parent.resolve()
                    if (
                        harness == "codex"
                        and resolved_target.parent.name == ".codex"
                        and resolved_target.parent.parent.is_dir()
                    ):
                        return resolved_target.parent.parent.resolve()
    return None


def _resolve_primary_home_for_profiles_root(
    real_home: Path,
    profiles_root: Path,
    *,
    harness: str,
    persist: bool = False,
) -> Path:
    """Resolve the canonical host `$HOME` owning `profiles_root` even when `XDG_STATE_HOME` is external."""
    resolved_home = real_home.expanduser().resolve()
    with suppress(OSError):
        resolved_root = profiles_root.expanduser().resolve()
        if resolved_root.is_relative_to(resolved_home):
            return resolved_home
    marker = profiles_root / PRIMARY_HOME_MARKER_FILENAME
    with suppress(OSError):
        if marker.is_file():
            raw_recorded = marker.read_text(encoding="utf-8", errors="replace").strip()
            if (
                raw_recorded
                and (recorded_path := safe_expanduser(raw_recorded)) is not None
                and recorded_path.is_dir()
            ):
                return recorded_path.resolve()
    inferred = _infer_existing_primary_home(profiles_root, harness=harness)
    owner = inferred if inferred is not None else resolved_home
    if persist:
        with suppress(OSError):
            profiles_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(marker, f"{owner}\n")
    return owner


def _find_sibling_live_shared_subdir(profiles_dir: Path, subdir: str) -> Path | None:
    """Return an existing live shared `subdir` target already linked by a sibling pool profile."""
    if not profiles_dir.is_dir():
        return None
    with suppress(OSError):
        for sibling in sorted(profiles_dir.iterdir()):
            if not sibling.is_dir() or is_link_or_junction(sibling):
                continue
            candidate = sibling / subdir
            if is_link_or_junction(candidate) and candidate.is_dir():
                return candidate.resolve()
    return None


def _agy_wrapper_home_path(
    profile_id: str,
    *,
    real_home: Path,
    persist_primary_home: bool = False,
) -> Path:
    """Return the per-profile wrapper `$HOME`, isolating alternate `$HOME` callers from primary `homes/`."""
    profiles_root = harness_profiles_root("antigravity", home=real_home)
    resolved_home = real_home.expanduser().resolve()
    primary_home = _resolve_primary_home_for_profiles_root(
        resolved_home,
        profiles_root,
        harness="antigravity",
        persist=persist_primary_home,
    )
    if primary_home == resolved_home:
        return (profiles_root / "homes" / profile_id).resolve()
    home_digest = hashlib.sha256(str(resolved_home).encode("utf-8")).hexdigest()[:12]
    return (profiles_root / "homes" / f"alt-{home_digest}" / profile_id).resolve()


def is_promoted_profile_dir(profile_dir: Path) -> bool:
    """Return whether `profile_dir` has been promoted with `.forersi-profile.json`."""
    return (profile_dir / PROFILE_METADATA_FILENAME).is_file()


def is_known_local_claude_profile(profile_path: str | Path, *, home: Path | None = None) -> bool:
    """Return whether `profile_path` is the local default `~/.claude` or an isolated Claude profile."""
    expanded = safe_expanduser(profile_path)
    if expanded is None:
        return False
    try:
        candidate = expanded.resolve()
    except OSError:
        return False
    if candidate == default_harness_config_dir("claude", home=home).resolve():
        return True
    profiles_dir = isolated_profiles_directory("claude", home=home)
    with suppress(OSError):
        return profiles_dir.is_dir() and candidate.parent == profiles_dir.resolve()
    return False


def active_account_profile_stamp(
    harness_key: str,
    *,
    profile_id: str | None = None,
    home: Path | None = None,
) -> tuple[str, int, int]:
    """Return `(profile_id, generation, stamp_ns)` in `<0.1ms` without raw non-auth mtime noise.

    When `profile_id` is explicitly pinned by a session seat lease, tracks only that isolated
    profile's refresh-invariant credential `fingerprint` so sibling seat switches or global
    `active.json` updates never trigger false CLI reconnects on unaffected seats.
    """
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    if profile_id is not None and normalized in ISOLATED_PROFILE_HARNESSES:
        clean_pinned = profile_id.strip() or "default"
        if clean_pinned == SIGNED_OUT_PROFILE_ID:
            return (SIGNED_OUT_PROFILE_ID, 1, 0)
        if clean_pinned == "default" or is_promoted_profile_dir(
            isolated_profiles_directory(normalized, home=home) / clean_pinned
        ):
            stamp_ns = _observed_profile_fingerprint_ns(
                normalized,
                clean_pinned,
                0,
                home=resolved_home,
            )
            return (clean_pinned, 1 if stamp_ns > 0 else 0, stamp_ns)

    marker = harness_profiles_root(normalized, home=home) / ACTIVE_MARKER_FILENAME
    try:
        file_stat = marker.stat()
    except OSError:
        PROFILE_STAMP_CACHE.pop(marker, None)
        stamp_ns = _observed_profile_fingerprint_ns(normalized, "default", 0, home=resolved_home)
        return ("default", 1 if stamp_ns > 0 else 0, stamp_ns)

    signature = (file_stat.st_mtime_ns, file_stat.st_size)
    if (cached := PROFILE_STAMP_CACHE.get(marker)) and cached[:2] == signature:
        raw_id, generation, marker_ns = cached[2]
    else:
        data = read_json_object(marker) or {}
        raw_id = (
            "default"
            if normalized not in ISOLATED_PROFILE_HARNESSES
            else (str(data.get("profile_id") or "default").strip() or "default")
        )
        raw_gen = data.get("generation")
        generation = (
            int(raw_gen) if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
        )
        raw_updated = data.get("updated_at")
        marker_ns = (
            int(float(raw_updated) * 1_000_000_000)
            if isinstance(raw_updated, int | float) and not isinstance(raw_updated, bool)
            else file_stat.st_mtime_ns
        )
        PROFILE_STAMP_CACHE[marker] = (*signature, (raw_id, generation, marker_ns))

    if raw_id not in ("default", SIGNED_OUT_PROFILE_ID) and not is_promoted_profile_dir(
        isolated_profiles_directory(normalized, home=home) / raw_id
    ):
        raw_id = "default"
    stamp_ns = _observed_profile_fingerprint_ns(normalized, raw_id, marker_ns, home=resolved_home)
    return (raw_id, generation, stamp_ns)


def active_account_profile_id(harness_key: str, *, home: Path | None = None) -> str:
    """Return the active `profile_id` (`'default'`, isolated slug, or `'none'` when signed out)."""
    return active_account_profile_stamp(harness_key, home=home)[0]


def resolve_effective_profile_id(normalized: str, profile_id: str | None, home: Path | None) -> str:
    """Resolve explicit `profile_id` or fall back to the active profile id."""
    return (
        (profile_id.strip() or "default")
        if profile_id is not None
        else active_account_profile_id(normalized, home=home)
    )


def _provisioning_lock_path(normalized_harness: str, *, home: Path | None = None) -> Path:
    """Return the cross-process lock file serializing profile links and wrapper-home mutations."""
    return harness_profiles_root(normalized_harness, home=home) / ".provisioning.lock"


def write_active_profile_marker(
    normalized_harness: str,
    profile_id: str,
    *,
    home: Path | None = None,
) -> None:
    """Atomically bump `generation` in `active.json` and evict cached auth probes."""
    with exclusive_file_lock(_provisioning_lock_path(normalized_harness, home=home)):
        marker = harness_profiles_root(normalized_harness, home=home) / ACTIVE_MARKER_FILENAME
        raw_gen = (read_json_object(marker) or {}).get("generation")
        next_gen = (
            int(raw_gen) + 1 if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
        )
        payload = {"profile_id": profile_id, "generation": next_gen, "updated_at": time.time()}
        write_private_text(marker, json.dumps(payload, separators=(",", ":")) + "\n")
        PROFILE_STAMP_CACHE.pop(marker, None)
        state_dir = state_root_for_home(home)
        for cache_name in (AUTH_PROBE_CACHE_FILENAME, "agy_headless_auth.json"):
            with suppress(OSError):
                (state_dir / cache_name).unlink(missing_ok=True)


def resolve_profile_config_dir(
    harness_key: str,
    profile_id: str | None = None,
    *,
    home: Path | None = None,
    ensure_links: bool = False,
) -> Path:
    """Return the concrete configuration directory for `profile_id` (or active profile when `None`).

    Pure read-only by default (`ensure_links=False`) with zero cross-process locks, directory
    creation, or symlink writes so telemetry, cache-profile, and window-lifecycle queries never
    contend on provisioning locks. Subprocess launch and provisioning paths pass
    `ensure_links=True` to materialize `.signed-out`, sync isolated profile links, and ensure
    default session subdirectories on demand.
    """
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    default_dir = default_harness_config_dir(normalized, home=resolved_home)
    if normalized in ISOLATED_PROFILE_HARNESSES:
        effective_id = resolve_effective_profile_id(normalized, profile_id, home)
        if effective_id == SIGNED_OUT_PROFILE_ID:
            if ensure_links:
                return _ensure_signed_out_directory(normalized, home=home)
            return (harness_profiles_root(normalized, home=home) / ".signed-out").resolve()
        isolated_dir = isolated_profiles_directory(normalized, home=home) / effective_id
        if effective_id != "default" and is_promoted_profile_dir(isolated_dir):
            resolved_isolated = isolated_dir.resolve()
            if ensure_links:
                sync_isolated_profile_links(normalized, resolved_isolated, default_dir)
            return resolved_isolated
    if ensure_links:
        if normalized == "antigravity":
            for conv_subdir in ("conversations", "brain"):
                target_subdir = default_dir / conv_subdir
                try:
                    target_subdir.mkdir(mode=0o700, parents=True, exist_ok=True)
                except OSError as error:
                    logger.warning(
                        "Could not create antigravity directory {}: {}", target_subdir, error
                    )
        elif normalized == "codex":
            for session_subdir in ("sessions", "archived_sessions"):
                target_subdir = default_dir / session_subdir
                try:
                    target_subdir.mkdir(mode=0o700, parents=True, exist_ok=True)
                except OSError as error:
                    logger.warning(
                        "Could not create codex directory {}: {}", target_subdir, error
                    )
    return default_dir


def harness_launch_environment_overrides(
    harness_key: str,
    *,
    profile_id: str | None = None,
    staging_dir: Path | None = None,
    home: Path | None = None,
) -> dict[str, str | None]:
    """Return per-process directory overrides (`str`) and ambient key removals (`None`) for panes and CLIs."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    if normalized == "antigravity":
        return _agy_launch_environment_overrides(
            profile_id=profile_id,
            staging_dir=staging_dir,
            resolved_home=resolved_home,
        )
    if (env_var := HARNESS_DIR_ENV_VAR.get(normalized)) is None:
        return {}
    if staging_dir is not None:
        unsets: dict[str, str | None] = dict.fromkeys(
            (
                *HARNESS_AMBIENT_API_KEYS.get(normalized, ()),
                *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS.get(normalized, ()),
            )
        )
        return {**unsets, env_var: str(staging_dir.resolve())}
    effective_id = resolve_effective_profile_id(normalized, profile_id, home)
    if effective_id == "default":
        default_dir = default_harness_config_dir(normalized, home=resolved_home)
        default_unsets: dict[str, str | None] = (
            dict.fromkeys(HARNESS_AMBIENT_API_KEYS.get(normalized, ()))
            if inspect_profile_directory(normalized, default_dir, is_default=True).has_oauth
            else {}
        )
        ambient = os.environ.get(env_var, "").strip()
        if (
            ambient
            and (expanded_ambient := safe_expanduser(ambient)) is not None
            and default_dir == expanded_ambient
        ):
            return {**default_unsets, env_var: ambient}
        return {
            **default_unsets,
            env_var: None if normalized == "claude" else str(default_dir),
        }
    target_dir = (
        _ensure_signed_out_directory(normalized, home=resolved_home)
        if effective_id == SIGNED_OUT_PROFILE_ID
        else resolve_profile_config_dir(
            normalized,
            effective_id,
            home=resolved_home,
            ensure_links=True,
        )
    )
    unsets = dict.fromkeys(HARNESS_AMBIENT_API_KEYS.get(normalized, ()))
    return {**unsets, env_var: str(target_dir)}


def apply_harness_profile_environment(
    harness_key: str,
    base_environment: Mapping[str, str] | None = None,
    *,
    profile_id: str | None = None,
    staging_dir: Path | None = None,
    home: Path | None = None,
    extra_overrides: Mapping[str, str | None] | None = None,
) -> dict[str, str]:
    """Return a full subprocess environment bound to `profile_id` or `staging_dir`."""
    environment = dict(os.environ if base_environment is None else base_environment)
    combined = harness_launch_environment_overrides(
        harness_key,
        profile_id=profile_id,
        staging_dir=staging_dir,
        home=home,
    )
    if extra_overrides:
        combined.update(extra_overrides)
    for key, value in combined.items():
        if value is None:
            environment.pop(key, None)
        else:
            environment[key] = value
    return environment


def prepare_staged_login_directory(harness_key: str, *, home: Path | None = None) -> Path:
    """Allocate a permanent `.resolve()`d `0o700` profile directory without `.forersi-profile.json`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated profile directories.")
    resolved_home = resolve_host_home(home)
    profiles_dir = isolated_profiles_directory(normalized, home=resolved_home)
    profiles_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_profiles = profiles_dir.resolve()
    while (candidate := resolved_profiles / f"acct-{secrets.token_hex(4)}").exists():
        pass
    candidate.mkdir(mode=0o700, parents=True, exist_ok=False)
    sync_isolated_profile_links(
        normalized, candidate, default_harness_config_dir(normalized, home=resolved_home)
    )
    if normalized == "antigravity":
        ensure_agy_wrapper_home(candidate.name, candidate, home=resolved_home)
    return candidate


def remove_isolated_profile_storage(
    harness_key: str,
    profile_dir: Path,
    *,
    home: Path | None = None,
) -> None:
    """Safely unlink shared directory symlinks/junctions, wrapper homes, and remove `profile_dir`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "claude" and profile_dir.is_dir():
        run_claude_isolated_logout(profile_dir, home=home)
    with exclusive_file_lock(_provisioning_lock_path(normalized, home=home)):
        if normalized == "antigravity":
            _remove_agy_wrapper_home(profile_dir.name, home=home)
        _unlink_direct_links(profile_dir)
        remove_directory_tree(profile_dir, ignore_errors=True)


def run_claude_isolated_logout(profile_dir: Path, *, home: Path | None = None) -> None:
    """Invoke `claude auth logout` scoped to isolated `profile_dir` to clean its Keychain entry."""
    if (executable := find_claude_cli(home)) is None:
        return
    environment = apply_harness_profile_environment(
        "claude",
        profile_id=SIGNED_OUT_PROFILE_ID,
        home=home,
        extra_overrides={"CLAUDE_CONFIG_DIR": str(profile_dir.resolve())},
    )
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [str(executable), "auth", "logout"],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def seed_default_agy_file_token(default_dir: Path, *, home: Path | None = None) -> None:
    """Seed `antigravity-oauth-token` once from Desktop `Antigravity.app` OAuth without mutating it.

    Enables `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=true` on the `default` profile out of the box so
    existing host sign-ins remain active while staying completely decoupled from subsequent Desktop
    `Antigravity.app` Keychain switches.
    """
    with exclusive_file_lock(_provisioning_lock_path("antigravity", home=home)):
        file_token = default_dir / AGY_FILE_TOKEN_FILENAME
        if file_token.is_file():
            return
        try:
            if (
                default_dir.resolve()
                == default_harness_config_dir("antigravity", home=home).resolve()
                and (payload := read_desktop_agy_oauth_payload(home=home)) is not None
            ):
                write_private_bytes(file_token, payload[0])
                return
            unified_token = default_dir / AGY_UNIFIED_TOKEN_FILENAME
            if (
                unified_token.is_file()
                and parse_agy_oauth_token_dict(read_json_object(unified_token) or {})[0]
            ):
                write_private_bytes(file_token, unified_token.read_bytes())
        except OSError as error:
            logger.warning("Could not seed antigravity OAuth file token {}: {}", file_token, error)


def ensure_agy_onboarding_complete(profile_dir: Path) -> None:
    """Idempotently ensure `<profile_dir>/cache/onboarding.json` marks onboarding complete.

    Prevents interactive `agy` TUI panes launched inside a newly created or imported isolated
    profile directory from blocking on the first-run welcome wizard, while leaving any existing
    `onboarding.json` untouched.
    """
    onboarding_path = profile_dir / "cache" / "onboarding.json"
    if onboarding_path.is_file() and not onboarding_path.is_symlink():
        return
    try:
        write_private_text(
            onboarding_path,
            json.dumps({"onboardingComplete": True}, indent=2) + "\n",
        )
    except OSError as error:
        logger.warning("Could not write antigravity onboarding marker {}: {}", onboarding_path, error)


def ensure_agy_wrapper_home(
    profile_id: str,
    profile_dir: Path,
    *,
    home: Path | None = None,
) -> Path:
    """Materialize a `0o700` wrapper `$HOME` sharing host dotfiles/SSH/config and binding `profile_dir`.

    `agy` resolves `$HOME/.gemini/antigravity-cli` (`%USERPROFILE%` on Windows) without an app-dir
    environment variable on top-level commands. Linking all host top-level entries (`~/.ssh`,
    `~/.config`, `~/.local`, `~/.cache`, `~/.gitconfig`, `~/.zshrc`, `~/.agents`, etc.) and
    `~/.gemini/config` while pointing `.gemini/antigravity-cli -> profile_dir` keeps SSH tunnels,
    Git identity, global skills/rules, and shared conversations 100% intact while isolating OAuth
    tokens and GCP project caches per profile.
    """
    real_home = resolve_host_home(home).resolve()
    with exclusive_file_lock(_provisioning_lock_path("antigravity", home=real_home)):
        wrapper_home = _agy_wrapper_home_path(
            profile_id,
            real_home=real_home,
            persist_primary_home=True,
        )
        wrapper_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        is_signed_out = profile_id == SIGNED_OUT_PROFILE_ID

        if not is_signed_out and real_home.is_dir():
            for base_dot in (".config", ".local", ".cache"):
                try:
                    (real_home / base_dot).mkdir(mode=0o700, parents=True, exist_ok=True)
                except OSError as error:
                    logger.debug("Skipped creating host dir {}: {}", real_home / base_dot, error)
            expected_names: set[str] = {".gemini"}
            try:
                home_entries = list(real_home.iterdir())
            except OSError as error:
                logger.warning("Failed to list host home {} for agy wrapper: {}", real_home, error)
                home_entries = []
            for entry in home_entries:
                if entry.name == ".gemini":
                    continue
                expected_names.add(entry.name)
                target = wrapper_home / entry.name
                try:
                    if entry.is_dir():
                        link_directory(target, entry, replace_stale=True)
                    elif entry.is_file() or entry.is_symlink():
                        link_or_copy_shared_file(target, entry)
                except OSError as error:
                    logger.debug("Skipped linking host home entry {} -> {}: {}", entry, target, error)
            for existing in list(wrapper_home.iterdir()):
                if existing.name not in expected_names and is_link_or_junction(existing):
                    unlink_link_or_junction(existing)

        gem_wrap = wrapper_home / ".gemini"
        if is_link_or_junction(gem_wrap):
            unlink_link_or_junction(gem_wrap)
        gem_wrap.mkdir(mode=0o700, parents=True, exist_ok=True)
        for existing_gem in list(gem_wrap.iterdir()):
            if existing_gem.name != "antigravity-cli" and is_link_or_junction(existing_gem):
                unlink_link_or_junction(existing_gem)

        profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not is_signed_out:
            default_dir = default_harness_config_dir("antigravity", home=real_home)
            sync_isolated_profile_links("antigravity", profile_dir, default_dir)
        link_directory(gem_wrap / "antigravity-cli", profile_dir.resolve(), replace_stale=True)
        return wrapper_home


def sync_isolated_profile_links(harness_key: str, profile_dir: Path, default_dir: Path) -> None:
    """Share non-auth settings, skills, and session directories while keeping `0o600` credentials isolated.

    Preserves the single-owner shared storage invariant (`default_dir/{conversations,brain}` for
    Antigravity and `default_dir/{sessions,archived_sessions}` for Codex) across `default` and
    isolated `acct-*` profiles while locking under the shared profiles root and preventing
    concurrent alternate-`$HOME` callers sharing `XDG_STATE_HOME` from overwriting live primary
    symlinks or host settings.
    """
    with suppress(OSError):
        if profile_dir.resolve() == default_dir.resolve():
            return
    normalized = normalize_budget_harness_key(harness_key)
    resolved_profile = profile_dir.expanduser().resolve()
    is_pool_profile = resolved_profile.parent.name == "profiles"
    storage_owner_root = (
        resolved_profile.parent.parent if is_pool_profile else resolved_profile.parent
    )
    lock_file = storage_owner_root / f".forersi-{normalized}-profile-links.lock"
    default_home_candidate = (
        default_dir.parent.parent
        if normalized in ("antigravity", "pi")
        else default_dir.parent
    )
    with exclusive_file_lock(lock_file):
        primary_home = (
            _resolve_primary_home_for_profiles_root(
                default_home_candidate,
                storage_owner_root,
                harness=normalized,
                persist=True,
            )
            if is_pool_profile
            else default_home_candidate.expanduser().resolve()
        )
        alternate_home_caller = is_pool_profile and (
            primary_home != default_home_candidate.expanduser().resolve()
        )
        profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        def _sync_shared_session_subdir(subdir: str) -> None:
            profile_subdir = profile_dir / subdir
            if alternate_home_caller and is_link_or_junction(profile_subdir) and profile_subdir.is_dir():
                return
            canonical_target = default_dir / subdir
            if alternate_home_caller:
                sibling_target = _find_sibling_live_shared_subdir(resolved_profile.parent, subdir)
                if sibling_target is not None:
                    canonical_target = sibling_target
                elif primary_home.is_dir():
                    canonical_target = (
                        default_harness_config_dir(normalized, home=primary_home) / subdir
                    )
            try:
                merge_and_link_shared_subdir(profile_subdir, canonical_target)
            except OSError as error:
                logger.warning(
                    "Failed to link shared {} subdir {} -> {}: {}",
                    normalized,
                    profile_subdir,
                    canonical_target,
                    error,
                )

        shared_dirs: tuple[str, ...] = ()
        shared_files: tuple[str, ...] = ()
        if normalized == "antigravity":
            for conv_subdir in ("conversations", "brain"):
                _sync_shared_session_subdir(conv_subdir)
            shared_dirs = ("builtin", "plugin_bin", "plugin_cli_shims", "plugin_data")
            if not alternate_home_caller or (
                not (profile_dir / "settings.json").is_file()
                and (default_dir / "settings.json").is_file()
            ):
                _sync_sanitized_agy_settings(
                    profile_dir / "settings.json", default_dir / "settings.json"
                )
            ensure_agy_onboarding_complete(profile_dir)
        elif normalized == "codex":
            for session_subdir in ("sessions", "archived_sessions"):
                _sync_shared_session_subdir(session_subdir)
            shared_files = ("herdr-agent-state.sh",)
            if not alternate_home_caller or (
                not (profile_dir / "config.toml").is_file()
                and (default_dir / "config.toml").is_file()
            ):
                _sync_codex_config_toml(profile_dir / "config.toml", default_dir / "config.toml")
        elif normalized == "pi":
            shared_dirs = ("bin",)
            shared_files = ("settings.json", "models.json", "models-store.json")
        elif normalized == "claude" and (
            not alternate_home_caller
            or (
                not (profile_dir / "settings.json").is_file()
                and (default_dir / "settings.json").is_file()
            )
        ):
            _sync_sanitized_claude_settings(
                profile_dir / "settings.json", default_dir / "settings.json"
            )
        for name in shared_dirs:
            target_link = profile_dir / name
            if alternate_home_caller and target_link.exists():
                continue
            if (default_dir / name).is_dir():
                try:
                    link_directory(target_link, default_dir / name, replace_stale=True)
                except OSError as error:
                    logger.warning(
                        "Failed to link shared {} dir {} -> {}: {}",
                        normalized,
                        target_link,
                        default_dir / name,
                        error,
                    )
        for name in shared_files:
            target_file = profile_dir / name
            if alternate_home_caller and target_file.exists():
                continue
            if (default_dir / name).is_file():
                try:
                    link_or_copy_shared_file(target_file, default_dir / name)
                except OSError as error:
                    logger.warning(
                        "Failed to link shared {} file {} -> {}: {}",
                        normalized,
                        target_file,
                        default_dir / name,
                        error,
                    )


def _sync_sanitized_agy_settings(target_path: Path, source_path: Path) -> None:
    """Mirror non-API-key Antigravity `settings.json` keys so isolated OAuth profiles stay active."""
    if not (parsed := read_json_object(source_path)):
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        return
    sanitized = {
        key: val
        for key, val in parsed.items()
        if not (key == "modelProvider" and str(val).strip().lower() == "gemini")
    }
    formatted = json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n"
    try:
        if (
            not target_path.is_file()
            or target_path.is_symlink()
            or target_path.read_text(encoding="utf-8") != formatted
        ):
            write_private_text(target_path, formatted)
    except OSError as error:
        logger.warning("Failed to sync sanitized agy settings to {}: {}", target_path, error)


def _sync_codex_config_toml(target_path: Path, source_path: Path) -> None:
    """Link `config.toml`, or keep a fresh file-store override when `source_path` uses `keyring`/`auto`."""
    if not source_path.is_file():
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        return
    with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
        raw_toml = source_path.read_text(encoding="utf-8")
        if tomllib.loads(raw_toml).get("cli_auth_credentials_store") in ("keyring", "auto"):
            rewritten = re.sub(
                r'(?m)^(\s*cli_auth_credentials_store\s*=\s*)["\'](?:keyring|auto)["\']',
                r'\1"file"',
                raw_toml,
            )
            if (
                not target_path.is_file()
                or target_path.is_symlink()
                or target_path.read_text(encoding="utf-8") != rewritten
            ):
                write_private_text(target_path, rewritten)
            return
    try:
        link_or_copy_shared_file(target_path, source_path)
    except OSError as error:
        logger.warning("Failed to link codex config {} -> {}: {}", source_path, target_path, error)


def _sync_sanitized_claude_settings(target_path: Path, source_path: Path) -> None:
    """Mirror non-secret Claude `settings.json` keys so isolated OAuth profiles are not shadowed."""
    if not (parsed := read_json_object(source_path)):
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        return
    sanitized = {key: val for key, val in parsed.items() if key not in CLAUDE_SECRET_SETTINGS_KEYS}
    if isinstance(raw_env := sanitized.get("env"), Mapping):
        cleaned = {
            str(key): val for key, val in raw_env.items() if str(key) not in CLAUDE_SECRET_ENV_KEYS
        }
        if cleaned:
            sanitized["env"] = cleaned
        else:
            sanitized.pop("env", None)
    formatted = json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n"
    try:
        if (
            not target_path.is_file()
            or target_path.is_symlink()
            or target_path.read_text(encoding="utf-8") != formatted
        ):
            write_private_text(target_path, formatted)
    except OSError as error:
        logger.warning("Failed to sync sanitized claude settings to {}: {}", target_path, error)


def harness_profiles_root(harness_key: str, *, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/<harness>` (`0o700`)."""
    return (
        state_root_for_home(home) / "account_profiles" / normalize_budget_harness_key(harness_key)
    )


def _ensure_signed_out_directory(
    normalized_harness: str,
    *,
    home: Path | None = None,
) -> Path:
    """Return an empty `.resolve()`d `0o700` directory used only when `active.json` is `'none'`."""
    empty_dir = harness_profiles_root(normalized_harness, home=home) / ".signed-out"
    empty_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return empty_dir.resolve()


# -------------------------------------------------------------------------
# Internal rotation-invariant fingerprint caching & wrapper-home cleanup
# -------------------------------------------------------------------------


def _agy_launch_environment_overrides(
    *,
    profile_id: str | None,
    staging_dir: Path | None,
    resolved_home: Path,
) -> dict[str, str | None]:
    """Build file-backed `agy` environment overrides (`AGY_CLI_FORCE_FILE_TOKEN_STORAGE` + wrapper `HOME`)."""
    host_home = resolved_home.resolve()
    default_dir = default_harness_config_dir("antigravity", home=host_home)
    if staging_dir is not None:
        resolved_staging = staging_dir.resolve()
        wrapper_home = ensure_agy_wrapper_home(
            resolved_staging.name, resolved_staging, home=host_home
        )
        unsets: dict[str, str | None] = dict.fromkeys(
            (
                *HARNESS_AMBIENT_API_KEYS["antigravity"],
                *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["antigravity"],
                "AGY_ADC_AUTH",
            )
        )
        return {
            **unsets,
            AGY_FORCE_FILE_TOKEN_ENV: "true",
            "FORERSI_HOST_HOME": str(host_home),
            "HOME": str(wrapper_home),
            **({"USERPROFILE": str(wrapper_home)} if os.name == "nt" else {}),
        }

    effective_id = resolve_effective_profile_id("antigravity", profile_id, host_home)
    if effective_id == "default":
        seed_default_agy_file_token(default_dir, home=host_home)
        ensure_agy_onboarding_complete(default_dir)
        overrides: dict[str, str | None] = {}
        if (default_dir / AGY_FILE_TOKEN_FILENAME).is_file():
            overrides[AGY_FORCE_FILE_TOKEN_ENV] = "true"
        if inspect_profile_directory("antigravity", default_dir, is_default=True).has_oauth:
            overrides.update(dict.fromkeys(HARNESS_AMBIENT_API_KEYS["antigravity"]))
        with suppress(OSError):
            if Path.home().expanduser().resolve() != host_home:
                overrides["HOME"] = str(host_home)
                if os.name == "nt":
                    overrides["USERPROFILE"] = str(host_home)
        return overrides

    target_dir = (
        _ensure_signed_out_directory("antigravity", home=host_home)
        if effective_id == SIGNED_OUT_PROFILE_ID
        else resolve_profile_config_dir("antigravity", effective_id, home=host_home)
    )
    wrapper_home = ensure_agy_wrapper_home(effective_id, target_dir, home=host_home)
    unsets = dict.fromkeys((*HARNESS_AMBIENT_API_KEYS["antigravity"], "AGY_ADC_AUTH"))
    return {
        **unsets,
        AGY_FORCE_FILE_TOKEN_ENV: "true",
        "FORERSI_HOST_HOME": str(host_home),
        "HOME": str(wrapper_home),
        **({"USERPROFILE": str(wrapper_home)} if os.name == "nt" else {}),
    }


def _credential_watch_files(
    normalized: str,
    config_dir: Path,
    *,
    is_default: bool,
    home: Path,
) -> tuple[Path, ...]:
    """Return only the CLI's own primary credential file(s) for `config_dir`."""
    if normalized == "antigravity":
        return agy_profile_credential_paths(config_dir, is_default=is_default)
    if normalized == "claude":
        return (claude_account_file_for_dir(home, profile_dir=config_dir, is_default=is_default),)
    return (config_dir / "auth.json",)


def _observed_profile_fingerprint_ns(
    normalized: str,
    profile_id: str,
    marker_ns: int,
    *,
    home: Path,
) -> int:
    """Return a monotonic stamp advancing only when `active.json` or durable CLI account digest changes."""
    if profile_id == SIGNED_OUT_PROFILE_ID:
        return marker_ns
    is_default = profile_id == "default"
    config_dir = (
        default_harness_config_dir(normalized, home=home)
        if is_default
        else (isolated_profiles_directory(normalized, home=home) / profile_id)
    )
    watch_files = _credential_watch_files(normalized, config_dir, is_default=is_default, home=home)
    files_sig_items: list[tuple[str, int, int]] = []
    for path in watch_files:
        with suppress(OSError):
            st = path.stat()
            files_sig_items.append((str(path), st.st_mtime_ns, st.st_size))
    files_sig = tuple(files_sig_items)

    cache_key = (normalized, os.path.normcase(str(config_dir)))
    if (cached := _CREDENTIAL_DIGEST_CACHE.get(cache_key)) is not None and cached[0] == files_sig:
        fingerprint = cached[1]
    else:
        fingerprint = inspect_profile_directory(
            normalized,
            config_dir,
            is_default=is_default,
            home=home,
        ).fingerprint
        _CREDENTIAL_DIGEST_CACHE[cache_key] = (files_sig, fingerprint)

    latest_file_ns = max((item[1] for item in files_sig), default=0)
    prior = _ACTIVE_FINGERPRINT_STAMP.get(cache_key)
    if prior is None:
        initial_ns = marker_ns if marker_ns > 0 else (latest_file_ns if fingerprint else 0)
        _ACTIVE_FINGERPRINT_STAMP[cache_key] = (fingerprint, initial_ns)
        return initial_ns
    prior_fingerprint, prior_change_ns = prior
    if fingerprint == prior_fingerprint:
        return max(marker_ns, prior_change_ns)
    changed_ns = max(marker_ns, latest_file_ns, time.time_ns())
    _ACTIVE_FINGERPRINT_STAMP[cache_key] = (fingerprint, changed_ns)
    return changed_ns


def _unlink_direct_links(directory: Path) -> None:
    """Unlink any direct child symlinks or Windows junctions in `directory` without traversal."""
    if not directory.exists() and not is_link_or_junction(directory):
        return
    if is_link_or_junction(directory):
        unlink_link_or_junction(directory)
        return
    with suppress(OSError):
        for child in list(directory.iterdir()):
            if is_link_or_junction(child):
                unlink_link_or_junction(child)


def _remove_single_agy_wrapper_dir(wrapper_home: Path) -> None:
    """Unlink host links inside `wrapper_home` and remove it without recursive link traversal."""
    if not wrapper_home.exists() and not is_link_or_junction(wrapper_home):
        return
    gem_wrap = wrapper_home / ".gemini"
    _unlink_direct_links(gem_wrap)
    if gem_wrap.is_dir() and not is_link_or_junction(gem_wrap):
        remove_directory_tree(gem_wrap, ignore_errors=True)
    _unlink_direct_links(wrapper_home)
    with suppress(OSError):
        for leftover in list(wrapper_home.iterdir()):
            if leftover.is_file() or leftover.is_symlink():
                leftover.unlink(missing_ok=True)
        wrapper_home.rmdir()


def _remove_agy_wrapper_home(profile_id: str, *, home: Path | None = None) -> None:
    """Remove primary and any alternate-`$HOME` wrapper directories for `profile_id`."""
    homes_root = harness_profiles_root("antigravity", home=home) / "homes"
    _remove_single_agy_wrapper_dir(homes_root / profile_id)
    if homes_root.is_dir():
        with suppress(OSError):
            for alt_root in sorted(homes_root.glob("alt-*")):
                if alt_root.is_dir() and not is_link_or_junction(alt_root):
                    _remove_single_agy_wrapper_dir(alt_root / profile_id)
                    with suppress(OSError):
                        if not any(alt_root.iterdir()):
                            alt_root.rmdir()
