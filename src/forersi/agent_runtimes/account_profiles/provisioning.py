# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated profile directory layout, `active.json` marker ownership, asset linking, and env binding."""

from __future__ import annotations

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

from forersi.config import user_state_dir
from forersi.utils.paths import (
    link_directory,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

from .inspection import (
    AUTH_PROBE_CACHE_FILENAME,
    CLAUDE_SECRET_ENV_KEYS,
    HARNESS_DIR_ENV_VAR,
    ISOLATED_PROFILE_HARNESSES,
    PI_AMBIENT_KEY_ENV_VARS,
    SIGNED_OUT_PROFILE_ID,
    agy_oauth_state_paths,
    default_harness_config_dir,
    find_claude_cli,
    read_json_dict,
)

__all__ = [
    "PROFILE_METADATA_FILENAME",
    "active_account_profile_id",
    "active_account_profile_stamp",
    "apply_harness_profile_environment",
    "harness_launch_environment_overrides",
    "is_known_local_claude_profile",
    "is_promoted_profile_dir",
    "isolated_profiles_directory",
    "prepare_staged_login_directory",
    "resolve_effective_profile_id",
    "resolve_profile_config_dir",
    "run_claude_isolated_logout",
    "sync_isolated_profile_links",
    "write_active_profile_marker",
]

ACTIVE_MARKER_FILENAME = "active.json"
PROFILE_METADATA_FILENAME = ".forersi-profile.json"
CLAUDE_SECRET_SETTINGS_KEYS: frozenset[str] = frozenset(
    {"apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh"}
)
HARNESS_AMBIENT_API_KEYS: dict[str, tuple[str, ...]] = {
    "antigravity": ("GEMINI_API_KEY", "GEMINI_API_KEYS"),
    "codex": ("OPENAI_API_KEY", "OPENAI_API_KEYS"),
    "claude": (*CLAUDE_SECRET_ENV_KEYS, "ANTHROPIC_API_KEYS"),
    "pi": (*PI_AMBIENT_KEY_ENV_VARS, "PI_API_KEYS"),
}
PROFILE_STAMP_CACHE: dict[Path, tuple[int, int, tuple[str, int, int]]] = {}


def isolated_profiles_directory(harness_key: str) -> Path:
    """Return `<user_state_dir>/account_profiles/<harness>/profiles` holding isolated profile dirs."""
    return harness_profiles_root(harness_key) / "profiles"


def is_promoted_profile_dir(profile_dir: Path) -> bool:
    """Return whether `profile_dir` has been promoted with `.forersi-profile.json`."""
    return (profile_dir / PROFILE_METADATA_FILENAME).is_file()


def is_known_local_claude_profile(profile_path: str | Path, *, home: Path | None = None) -> bool:
    """Return whether `profile_path` is the local default `~/.claude` or an isolated Claude profile."""
    try:
        candidate = Path(profile_path).expanduser().resolve()
    except OSError:
        return False
    if candidate == default_harness_config_dir("claude", home=home).resolve():
        return True
    profiles_dir = isolated_profiles_directory("claude")
    with suppress(OSError):
        return profiles_dir.is_dir() and candidate.parent == profiles_dir.resolve()
    return False


def active_account_profile_stamp(
    harness_key: str, *, home: Path | None = None
) -> tuple[str, int, int]:
    """Return `(profile_id, generation, mtime_ns)` in `<0.1ms` via cached `stat()` checks."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "antigravity" and home is not None:
        latest_ns = 0
        for path in agy_oauth_state_paths(home):
            with suppress(OSError):
                if path.exists():
                    latest_ns = max(latest_ns, path.stat().st_mtime_ns)
        return ("default", 1 if latest_ns > 0 else 0, latest_ns)
    marker = harness_profiles_root(normalized) / ACTIVE_MARKER_FILENAME
    try:
        file_stat = marker.stat()
    except OSError:
        PROFILE_STAMP_CACHE.pop(marker, None)
        if normalized == "antigravity":
            latest_ns = 0
            for path in agy_oauth_state_paths(home):
                with suppress(OSError):
                    if path.exists():
                        latest_ns = max(latest_ns, path.stat().st_mtime_ns)
            return ("default", 1 if latest_ns > 0 else 0, latest_ns)
        return ("default", 0, 0)
    signature = (file_stat.st_mtime_ns, file_stat.st_size)
    if (cached := PROFILE_STAMP_CACHE.get(marker)) and cached[:2] == signature:
        return cached[2]
    data = read_json_dict(marker)
    raw_id = (
        "default"
        if normalized not in ISOLATED_PROFILE_HARNESSES
        else (str(data.get("profile_id") or "default").strip() or "default")
    )
    raw_gen = data.get("generation")
    generation = int(raw_gen) if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
    raw_updated = data.get("updated_at")
    stamp_ns = (
        int(float(raw_updated) * 1_000_000_000)
        if isinstance(raw_updated, int | float) and not isinstance(raw_updated, bool)
        else file_stat.st_mtime_ns
    )
    if normalized == "antigravity":
        for path in agy_oauth_state_paths(home):
            with suppress(OSError):
                if path.exists():
                    stamp_ns = max(stamp_ns, path.stat().st_mtime_ns)
    if raw_id not in ("default", SIGNED_OUT_PROFILE_ID) and not is_promoted_profile_dir(
        isolated_profiles_directory(normalized) / raw_id
    ):
        raw_id = "default"
    stamp = (raw_id, generation, stamp_ns)
    if normalized != "antigravity":
        PROFILE_STAMP_CACHE[marker] = (*signature, stamp)
    return stamp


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


def write_active_profile_marker(normalized_harness: str, profile_id: str) -> None:
    """Atomically bump `generation` in `active.json` and evict `auth_probe_cache.json`."""
    marker = harness_profiles_root(normalized_harness) / ACTIVE_MARKER_FILENAME
    raw_gen = read_json_dict(marker).get("generation")
    next_gen = int(raw_gen) + 1 if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
    payload = {"profile_id": profile_id, "generation": next_gen, "updated_at": time.time()}
    write_private_text(marker, json.dumps(payload, separators=(",", ":")) + "\n")
    PROFILE_STAMP_CACHE.pop(marker, None)
    with suppress(OSError):
        (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)


def resolve_profile_config_dir(
    harness_key: str, profile_id: str | None = None, *, home: Path | None = None
) -> Path:
    """Return the concrete configuration directory for `profile_id` (or active profile when `None`)."""
    normalized = normalize_budget_harness_key(harness_key)
    default_dir = default_harness_config_dir(normalized, home=home)
    if normalized in ISOLATED_PROFILE_HARNESSES:
        effective_id = resolve_effective_profile_id(normalized, profile_id, home)
        if effective_id == SIGNED_OUT_PROFILE_ID:
            return ensure_signed_out_directory(normalized)
        isolated_dir = isolated_profiles_directory(normalized) / effective_id
        if effective_id != "default" and is_promoted_profile_dir(isolated_dir):
            resolved_isolated = isolated_dir.resolve()
            sync_isolated_profile_links(normalized, resolved_isolated, default_dir)
            return resolved_isolated
    return default_dir


def harness_launch_environment_overrides(
    harness_key: str, *, profile_id: str | None = None, home: Path | None = None
) -> dict[str, str | None]:
    """Return per-process directory overrides (`str`) and ambient key removals (`None`) for panes and CLIs."""
    normalized = normalize_budget_harness_key(harness_key)
    if (env_var := HARNESS_DIR_ENV_VAR.get(normalized)) is None:
        return {}
    effective_id = resolve_effective_profile_id(normalized, profile_id, home)
    if effective_id == "default":
        default_dir = default_harness_config_dir(normalized, home=home)
        ambient = os.environ.get(env_var, "").strip()
        if ambient and default_dir == Path(ambient).expanduser():
            return {env_var: ambient}
        return {env_var: None} if normalized == "claude" else {env_var: str(default_dir)}
    target_dir = (
        ensure_signed_out_directory(normalized)
        if effective_id == SIGNED_OUT_PROFILE_ID
        else resolve_profile_config_dir(normalized, effective_id, home=home)
    )
    unsets: dict[str, str | None] = dict.fromkeys(HARNESS_AMBIENT_API_KEYS.get(normalized, ()))
    return {**unsets, env_var: str(target_dir)}


def apply_harness_profile_environment(
    harness_key: str,
    base_environment: Mapping[str, str] | None = None,
    *,
    profile_id: str | None = None,
    home: Path | None = None,
    extra_overrides: Mapping[str, str | None] | None = None,
) -> dict[str, str]:
    """Return a full subprocess environment bound to `profile_id`, removing `None`-valued keys."""
    environment = dict(os.environ if base_environment is None else base_environment)
    combined = harness_launch_environment_overrides(harness_key, profile_id=profile_id, home=home)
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
    profiles_dir = isolated_profiles_directory(normalized)
    profiles_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_profiles = profiles_dir.resolve()
    while (candidate := resolved_profiles / f"acct-{secrets.token_hex(4)}").exists():
        pass
    candidate.mkdir(mode=0o700, parents=True, exist_ok=False)
    sync_isolated_profile_links(
        normalized, candidate, default_harness_config_dir(normalized, home=home)
    )
    return candidate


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


def sync_isolated_profile_links(harness_key: str, profile_dir: Path, default_dir: Path) -> None:
    """Share non-auth settings, skills, and session directories while keeping `0o600` credentials isolated."""
    with suppress(OSError):
        if profile_dir.resolve() == default_dir.resolve():
            return
    profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    shared_dirs: tuple[str, ...] = ()
    shared_files: tuple[str, ...] = ()
    if harness_key == "codex":
        for session_subdir in ("sessions", "archived_sessions"):
            with suppress(OSError):
                (default_dir / session_subdir).mkdir(mode=0o700, parents=True, exist_ok=True)
                link_directory(
                    profile_dir / session_subdir,
                    default_dir / session_subdir,
                    replace_stale=True,
                )
        shared_dirs = ("skills", "rules", "memories", "memories_v2", "plugins", "packages")
        shared_files = ("AGENTS.md", "hooks.json", "herdr-agent-state.sh")
        sync_codex_config_toml(profile_dir / "config.toml", default_dir / "config.toml")
    elif harness_key == "pi":
        shared_dirs = ("bin", "skills", "extensions", "prompts")
        shared_files = ("settings.json", "models.json", "models-store.json", "trust.json")
    elif harness_key == "claude":
        shared_dirs = ("skills", "hooks", "plugins", "agents", "commands")
        shared_files = ("CLAUDE.md",)
        sync_sanitized_claude_settings(profile_dir / "settings.json", default_dir / "settings.json")
    for name in shared_dirs:
        if (default_dir / name).is_dir():
            with suppress(OSError):
                link_directory(profile_dir / name, default_dir / name, replace_stale=True)
    for name in shared_files:
        if (default_dir / name).is_file():
            with suppress(OSError):
                link_or_copy_shared_file(profile_dir / name, default_dir / name)


def sync_codex_config_toml(target_path: Path, source_path: Path) -> None:
    """Link `config.toml`, or keep a fresh file-store override when `source_path` uses `keyring`/`auto`."""
    if not source_path.is_file():
        with suppress(OSError):
            target_path.unlink(missing_ok=True)
        return
    with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
        raw_toml = source_path.read_text(encoding="utf-8")
        if tomllib.loads(raw_toml).get("cli_auth_credentials_store") in ("keyring", "auto"):
            if target_path.is_symlink():
                target_path.unlink(missing_ok=True)
            rewritten = re.sub(
                r'(?m)^(\s*cli_auth_credentials_store\s*=\s*)["\'](?:keyring|auto)["\']',
                r'\1"file"',
                raw_toml,
            )
            if not target_path.is_file() or target_path.read_text(encoding="utf-8") != rewritten:
                write_private_text(target_path, rewritten)
            return
    with suppress(OSError):
        link_or_copy_shared_file(target_path, source_path)


def sync_sanitized_claude_settings(target_path: Path, source_path: Path) -> None:
    """Mirror non-secret Claude `settings.json` keys so isolated OAuth profiles are not shadowed."""
    if not (parsed := read_json_dict(source_path)):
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
    with suppress(OSError):
        if target_path.is_symlink():
            target_path.unlink(missing_ok=True)
        if not target_path.is_file() or target_path.read_text(encoding="utf-8") != formatted:
            write_private_text(target_path, formatted)


def link_or_copy_shared_file(link_path: Path, source_file: Path) -> None:
    """Symlink `link_path -> source_file` (replacing stale copies), falling back to a refreshed copy on Windows `1314`."""
    resolved_source = source_file.resolve()
    if link_path.is_symlink():
        with suppress(OSError):
            if link_path.resolve() == resolved_source:
                return
        link_path.unlink(missing_ok=True)
    try:
        if link_path.is_file():
            link_path.unlink()
        link_path.symlink_to(resolved_source)
    except OSError as error:
        if os.name != "nt" or getattr(error, "winerror", None) != 1314:
            raise
        source_bytes = resolved_source.read_bytes()
        if not link_path.is_file() or link_path.read_bytes() != source_bytes:
            write_private_bytes(link_path, source_bytes)


def harness_profiles_root(harness_key: str) -> Path:
    """Return `<user_state_dir>/account_profiles/<harness>` (`0o700`)."""
    return user_state_dir() / "account_profiles" / normalize_budget_harness_key(harness_key)


def ensure_signed_out_directory(normalized_harness: str) -> Path:
    """Return an empty `.resolve()`d `0o700` directory used only when `active.json` is `'none'`."""
    empty_dir = harness_profiles_root(normalized_harness) / ".signed-out"
    empty_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return empty_dir.resolve()
