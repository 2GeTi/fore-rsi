# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lock-free profile discovery, explicit provisioning, and single-cache storage across 4 harnesses.

Single state owner for `<state_root>/account_profiles/<harness>/` (`active.json`, `profiles/*`,
`homes/*`, `locks/*`) and read-only credential/endpoint inspection across Antigravity, Codex,
Claude Code, and Pi. All read-only queries are 100% lock-free and side-effect-free; creation,
symlink provisioning, activation, Desktop import, and deletion live strictly in explicit mutators.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.installation import find_installed_cli, resolve_cli_executable
from forersi.agent_runtimes.isolation import (
    CLAUDE_SECRET_ENV_KEYS,
    PI_AMBIENT_KEY_ENV_VARS,
    isolated_harness_env_unsets,
    remove_isolated_agy_home,
    stage_isolated_agy_home,
)
from forersi.config import user_state_dir
from forersi.utils.paths import (
    exclusive_file_lock,
    is_link_or_junction,
    link_directory,
    link_or_copy_shared_file,
    merge_and_link_shared_subdir,
    read_json_object,
    remove_directory_tree,
    unlink_link_or_junction,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "AUTH_PROBE_CACHE_FILENAME",
    "CLAUDE_SECRET_ENV_KEYS",
    "ISOLATED_PROFILE_HARNESSES",
    "PI_AMBIENT_KEY_ENV_VARS",
    "PROFILE_METADATA_FILENAME",
    "SIGNED_OUT_PROFILE_ID",
    "DesktopAgyAccountStatus",
    "SavedAccountProfile",
    "account_key",
    "account_profile_lock_path",
    "activate_account_profile",
    "active_account_profile_id",
    "active_account_profile_stamp",
    "adapt_pi_google_model_provider",
    "agy_profile_credential_paths",
    "apply_harness_profile_environment",
    "configured_pi_providers",
    "default_agy_installed_path",
    "default_harness_config_dir",
    "delete_account_profile",
    "finalize_staged_account_profile",
    "find_claude_cli",
    "find_pi_cli",
    "harness_launch_environment_overrides",
    "harness_profiles_root",
    "has_local_pi_credentials",
    "import_desktop_agy_account",
    "infer_harnesses_from_quota_text",
    "inspect_desktop_agy_account",
    "inspect_local_harness_account",
    "inspect_profile_directory",
    "invalidate_stat_cached_json",
    "is_known_local_claude_profile",
    "isolated_profiles_directory",
    "list_account_profiles",
    "normalize_member_base_seat",
    "parse_member_seat_and_generation",
    "prepare_staged_login_directory",
    "profile_config",
    "provision_profile_directory",
    "read_stat_cached_json",
    "remove_isolated_profile_storage",
    "resolve_host_home",
    "resolve_profile_config_dir",
    "resolve_runtime_endpoint_hints",
    "set_profile_membership_expiry",
    "sign_out_active_profile",
    "split_member_reference",
    "state_root_for_home",
    "write_active_profile_marker",
]

AUTH_PROBE_CACHE_FILENAME = "auth_probe_cache.json"
PROFILE_METADATA_FILENAME = ".forersi-profile.json"
SIGNED_OUT_PROFILE_ID = "none"
ISOLATED_PROFILE_HARNESSES: frozenset[str] = frozenset({"antigravity", "codex", "claude", "pi"})
_AGY_FORCE_FILE_TOKEN_ENV = "AGY_CLI_FORCE_FILE_TOKEN_STORAGE"
_AGY_FILE_TOKEN_FILENAME = "antigravity-oauth-token"
_AGY_UNIFIED_TOKEN_FILENAME = "antigravity-oauth-token-unified"
_HARNESS_DIR_ENV_VAR = {
    "codex": "CODEX_HOME",
    "claude": "CLAUDE_CONFIG_DIR",
    "pi": "PI_CODING_AGENT_DIR",
}
_HARNESS_SUBPATHS = {
    "antigravity": (".gemini", "antigravity-cli"),
    "codex": (".codex",),
    "claude": (".claude",),
    "pi": (".pi", "agent"),
}
_PI_ENV_TO_PROVIDER = {
    "OPENAI_API_KEY": "openai",
    "ANTHROPIC_API_KEY": "anthropic",
    "GEMINI_API_KEY": "google",
    "GOOGLE_API_KEY": "google",
    "OPENROUTER_API_KEY": "openrouter",
    "XAI_API_KEY": "xai",
    "MISTRAL_API_KEY": "mistral",
    "GROQ_API_KEY": "groq",
    "DEEPSEEK_API_KEY": "deepseek",
    "MOONSHOT_API_KEY": "moonshot",
}
_SINGLETON_PREFIXES = frozenset({"coordinator", "lead"})
_VOLATILE_PI_KEYS = frozenset(
    {"access", "expires", "dpopNonce", "availableModelIds", "availableClassifierModelIds"}
)
_CLAUDE_GATEWAY_VARS = ("FORERSI_CLAUDE_EXECUTABLE", "ANTHROPIC_BASE_URL", *CLAUDE_SECRET_ENV_KEYS)
_CLAUDE_CLOUD_FLAGS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
_CLAUDE_SECRET_SETTINGS = frozenset({"apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh"})
_SHARED_LAYOUT: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "antigravity": (
        ("conversations", "brain"),
        ("builtin", "plugin_bin", "plugin_cli_shims", "plugin_data"),
        (),
    ),
    "codex": (
        ("sessions", "archived_sessions"),
        ("skills", "rules", "memories", "memories_v2", "plugins", "packages"),
        ("AGENTS.md", "hooks.json", "herdr-agent-state.sh"),
    ),
    "pi": (
        (),
        ("bin", "skills", "extensions", "prompts"),
        ("settings.json", "models.json", "models-store.json", "trust.json"),
    ),
    "claude": ((), ("skills", "hooks", "plugins", "agents", "commands"), ("CLAUDE.md",)),
}
_ENDPOINT_FALLBACK_ENV = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "google": "GEMINI_API_BASE_URL",
    "google-gemini-cli": "GEMINI_API_BASE_URL",
    "google-antigravity": "GEMINI_API_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "openai-codex": "OPENAI_BASE_URL",
}
_QUOTA_TEXT_HINTS = (
    ("antigravity", "antigravity"),
    ("agy/", "antigravity"),
    (" agy ", "antigravity"),
    ("openai-codex", "pi"),
    ("openrouter/", "pi"),
    ("kimi-coding/", "pi"),
    ("codex", "codex"),
    ("chatgpt", "codex"),
    ("claude code", "claude"),
    ("claude_code", "claude"),
    ("anthropic", "claude"),
    ("claude/", "claude"),
    ("pi/", "pi"),
    ("pi agent", "pi"),
    (" in pi.", "pi"),
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_AGY_LOG_EMAIL_RE = re.compile(
    r"(?:applyAuthResult:\s*email=|authenticated successfully as\s+)"
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)

# Single bounded (inode, mtime_ns, ctime_ns, size) JSON cache shared across all 4 modules.
_STAT_LOCK = threading.Lock()
_STAT_CACHE: OrderedDict[
    Path, tuple[int, int, int, int, dict[str, object] | list[object] | None]
] = OrderedDict()
_FINGERPRINT_STAMP: dict[tuple[str, str], tuple[str, int]] = {}
_KEYCHAIN_CACHE: tuple[float, tuple[bytes, dict[str, object]] | None] | None = None


@dataclass(frozen=True, slots=True)
class LocalHarnessAccountSnapshot:
    harness: str
    cli_installed: bool
    signed_in: bool
    has_oauth: bool
    has_api_key: bool
    identity: str
    active_profile_id: str = "default"


@dataclass(frozen=True, slots=True)
class ProfileDirectoryInspection:
    signed_in: bool
    has_oauth: bool
    has_api_key: bool
    identity: str
    fingerprint: str
    quota_account_seed: str
    organization_id: str = ""


@dataclass(frozen=True, slots=True)
class SavedAccountProfile:
    harness: str
    profile_id: str
    label: str
    saved_at: float
    is_active: bool = False
    config_directory: Path | None = None
    exhausted_models: tuple[tuple[str, float | None], ...] = ()
    fingerprint: str = ""
    quota_account_key: str = ""
    membership_expires_at: float | None = None
    organization_id: str = ""


@dataclass(frozen=True, slots=True)
class DesktopAgyAccountStatus:
    signed_in: bool
    identity: str
    fingerprint: str
    matched_profile_id: str | None = None
    matched_label: str = ""
    is_active_in_cli: bool = False


# -------------------------------------------------------------------------
# Single stat-keyed JSON cache & lock-free path resolvers
# -------------------------------------------------------------------------


def read_stat_cached_json(path: Path) -> dict[str, object] | list[object] | None:
    """Read a JSON object or list via the single bounded `(ino, mtime_ns, ctime_ns, size)` cache."""
    try:
        stat = path.stat()
    except OSError:
        invalidate_stat_cached_json(path)
        return None
    signature = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    with _STAT_LOCK:
        if (cached := _STAT_CACHE.get(path)) and cached[:4] == signature:
            _STAT_CACHE.move_to_end(path)
            return cached[4]
    parsed: dict[str, object] | list[object] | None = None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict | list):
            parsed = loaded
    with _STAT_LOCK:
        _STAT_CACHE[path] = (*signature, parsed)
        _STAT_CACHE.move_to_end(path)
        while len(_STAT_CACHE) > 256:
            _STAT_CACHE.popitem(last=False)
    return parsed


def invalidate_stat_cached_json(path: Path) -> None:
    with _STAT_LOCK:
        _STAT_CACHE.pop(path, None)


def _read_cached_mapping(path: Path) -> Mapping[str, object]:
    raw = read_stat_cached_json(path)
    return raw if isinstance(raw, Mapping) else {}


def _parse_positive_epoch(value: object) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def resolve_host_home(home: Path | None = None) -> Path:
    """Resolve the baseline host home directory, unwrapping isolated `FORERSI_HOST_HOME` panes."""
    if home is not None:
        return home.expanduser()
    candidate = Path.home().expanduser()
    if host_env := os.environ.get("FORERSI_HOST_HOME", "").strip():
        host_path = Path(host_env).expanduser()
        roots = [
            user_state_dir() / "account_profiles",
            host_path / ".local/state/forersi/account_profiles",
        ]
        if os.name == "nt":
            roots.append(host_path / "AppData/Local/forersi/account_profiles")
        with suppress(OSError):
            resolved_candidate = candidate.resolve()
            for root in roots:
                with suppress(OSError):
                    if resolved_candidate.is_relative_to(root.resolve()):
                        return host_path
    return candidate


def state_root_for_home(home: Path | None = None) -> Path:
    """Return `<user_state_dir>` for the active host home, or `home`'s isolated state directory."""
    if home is None:
        return user_state_dir()
    resolved_home, host_home = resolve_host_home(home), resolve_host_home(None)
    same_home = resolved_home == host_home
    if not same_home:
        with suppress(OSError):
            same_home = resolved_home.resolve() == host_home.resolve()
    if same_home:
        return user_state_dir()
    return resolved_home / ("AppData/Local/forersi" if os.name == "nt" else ".local/state/forersi")


def harness_profiles_root(harness_key: str, *, home: Path | None = None) -> Path:
    return (
        state_root_for_home(home) / "account_profiles" / normalize_budget_harness_key(harness_key)
    )


def isolated_profiles_directory(harness_key: str, *, home: Path | None = None) -> Path:
    return harness_profiles_root(harness_key, home=home) / "profiles"


def _quota_state_path(harness_key: str, *, home: Path | None = None) -> Path:
    return harness_profiles_root(harness_key, home=home) / "quota_state.json"


def account_profile_lock_path(
    harness_key: str,
    profile_id: str | None = None,
    *,
    scope: str = "account",
    home: Path | None = None,
) -> Path:
    """Return a per-account sharded lock path so contention on one profile never blocks siblings."""
    normalized = normalize_budget_harness_key(harness_key)
    clean_id = (profile_id or "default").strip() or "default"
    shard = sha256(f"{normalized}:{scope}:{clean_id}".encode()).hexdigest()[:16]
    return harness_profiles_root(normalized, home=home) / "locks" / f"{scope}-{shard}.lock"


def default_harness_config_dir(
    harness_key: str,
    *,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Return the baseline host configuration directory for `harness_key` without profile overrides."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    environ = os.environ if env is None else env
    if (env_var := _HARNESS_DIR_ENV_VAR.get(normalized)) and (
        env_value := environ.get(env_var, "").strip()
    ):
        env_path = Path(env_value).expanduser()
        with suppress(OSError):
            resolved_env = env_path.resolve()
            profiles_root = (state_root_for_home(home) / "account_profiles").resolve()
            inside_home = (
                home is None
                or resolved_home == resolve_host_home()
                or resolved_env.is_relative_to(resolved_home.resolve())
            )
            if not resolved_env.is_relative_to(profiles_root) and inside_home:
                return env_path
    return resolved_home.joinpath(*_HARNESS_SUBPATHS[normalized])


def default_agy_installed_path(home: Path | None = None) -> Path:
    host_home = resolve_host_home(home)
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA", host_home / "AppData/Local")) / "agy/bin/agy.exe"
    return host_home / ".local/bin/agy"


def _find_cli_in_env(
    binary_name: str, fallback: Path, *, env: Mapping[str, str] | None
) -> Path | None:
    if env is None:
        return find_installed_cli(binary_name, fallback)
    if (
        (path_value := env.get("PATH")) is not None
        and (located := shutil.which(binary_name, path=path_value))
        and (resolved := resolve_cli_executable(located)) is not None
    ):
        return resolved
    return resolve_cli_executable(str(fallback))


def find_claude_cli(
    home: Path | None = None, *, env: Mapping[str, str] | None = None
) -> Path | None:
    environ = os.environ if env is None else env
    if launcher := environ.get("FORERSI_CLAUDE_EXECUTABLE", "").strip():
        return resolve_cli_executable(os.path.expanduser(launcher))
    exe_name = "claude.exe" if os.name == "nt" else "claude"
    return _find_cli_in_env("claude", resolve_host_home(home) / ".local/bin" / exe_name, env=env)


def find_pi_cli(home: Path | None = None, *, env: Mapping[str, str] | None = None) -> Path | None:
    exe_name = "pi.cmd" if os.name == "nt" else "pi"
    return _find_cli_in_env(
        "pi", default_harness_config_dir("pi", home=home, env=env) / "bin" / exe_name, env=env
    )


def _is_harness_cli_installed(
    normalized: str, *, home: Path | None = None, env: Mapping[str, str] | None = None
) -> bool:
    resolved_home = resolve_host_home(home)
    if normalized == "antigravity":
        fallback = resolved_home / ".local/bin" / ("agy.cmd" if os.name == "nt" else "agy")
        target = (
            default_agy_installed_path(home=home) if (home is None and env is None) else fallback
        )
        return _find_cli_in_env("agy", target, env=env) is not None
    if normalized == "codex":
        exe_name = "codex.exe" if os.name == "nt" else "codex"
        fallback = resolved_home / ".local/bin" / exe_name
        if env is not None:
            install_dir = env.get("CODEX_INSTALL_DIR", "").strip()
            codex_fallback = Path(install_dir).expanduser() / exe_name if install_dir else fallback
            return _find_cli_in_env("codex", codex_fallback, env=env) is not None
        if home is None or os.environ.get("CODEX_INSTALL_DIR"):
            from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

            return CodexAgentRuntime.find_executable() is not None
        return find_installed_cli("codex", fallback) is not None
    if normalized == "claude":
        return find_claude_cli(home, env=env) is not None
    return find_pi_cli(home, env=env) is not None


def split_member_reference(raw_name: str | None) -> tuple[str, str]:
    cleaned = (raw_name or "").strip()
    if not cleaned or "/" not in cleaned:
        return ("", cleaned)
    parts = [part.strip() for part in cleaned.split("/") if part.strip()]
    if len(parts) <= 1:
        return ("", parts[0] if parts else "")
    return (parts[-2], parts[-1])


def parse_member_seat_and_generation(agent_name: str) -> tuple[str, int, int]:
    _, bare = split_member_reference(agent_name)
    cleaned = bare or agent_name.strip()
    parts = cleaned.split("-")
    if len(parts) >= 3 and parts[-2].isdecimal() and parts[-1].isdecimal():
        prefix = "-".join(parts[:-2])
        if prefix:
            return (prefix, int(parts[-2]), int(parts[-1]))
    if len(parts) >= 2 and parts[-1].isdecimal():
        prefix = "-".join(parts[:-1])
        if prefix:
            return (prefix, int(parts[-1]), 1)
    return (cleaned, 0, 1)


def normalize_member_base_seat(workgroup_name: str, agent_name: str) -> tuple[str, str, str, str]:
    ref_group, bare = split_member_reference(agent_name)
    clean_group = (workgroup_name.strip() or ref_group).lower()
    clean_agent = (bare or agent_name.strip()).lower()
    prefix, seat_num, _ = parse_member_seat_and_generation(clean_agent)
    if prefix in _SINGLETON_PREFIXES or (clean_group == "global" and "-" not in prefix):
        base_agent = prefix
    elif seat_num > 0:
        base_agent = f"{prefix}-{seat_num}"
    else:
        base_agent = clean_agent
    base_full = f"{clean_group}/{base_agent}" if clean_group else base_agent
    return (clean_group, clean_agent, base_agent, base_full)


def _is_promoted_profile_dir(profile_dir: Path) -> bool:
    return (profile_dir / PROFILE_METADATA_FILENAME).is_file()


def is_known_local_claude_profile(profile_path: str | Path, *, home: Path | None = None) -> bool:
    try:
        candidate = Path(profile_path).expanduser().resolve()
    except OSError:
        return False
    if candidate == default_harness_config_dir("claude", home=home).resolve():
        return True
    profiles_dir = isolated_profiles_directory("claude", home=home)
    with suppress(OSError):
        return profiles_dir.is_dir() and candidate.parent == profiles_dir.resolve()
    return False


# -------------------------------------------------------------------------
# Lock-free credential inspection, profile listing & single pruned quota reader
# -------------------------------------------------------------------------


def agy_profile_credential_paths(config_dir: Path, *, is_default: bool) -> tuple[Path, ...]:
    file_token = config_dir / _AGY_FILE_TOKEN_FILENAME
    if is_default and not file_token.is_file():
        return (file_token, config_dir / _AGY_UNIFIED_TOKEN_FILENAME)
    return (file_token,)


def _claude_account_file(home: Path, config_dir: Path, *, is_default: bool) -> Path:
    expanded = config_dir.expanduser()
    candidate = expanded / ".claude.json"
    if not is_default or candidate.is_file():
        return candidate
    with suppress(OSError):
        if expanded.resolve() != (home / ".claude").resolve():
            return candidate
    return home / ".claude.json"


def profile_config(path: Path) -> dict[str, Any] | None:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None if path.is_symlink() else {}
    except (OSError, ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _claude_uses_gateway(
    profile_dir: Path,
    *,
    include_ambient: bool,
    ambient_env: Mapping[str, str] | None = None,
) -> bool:
    settings = profile_config(profile_dir / "settings.json")
    if settings is None or any(settings.get(key) for key in _CLAUDE_SECRET_SETTINGS):
        return True
    config_env = settings.get("env", {})
    if not isinstance(config_env, dict):
        return True
    ambient = os.environ if ambient_env is None else ambient_env
    for env_map in (ambient, config_env) if include_ambient else (config_env,):
        if any(str(env_map.get(key) or "").strip() for key in _CLAUDE_GATEWAY_VARS):
            return True
        if any(
            str(env_map.get(flag) or "").strip().lower() not in ("", "0", "false", "no", "off")
            for flag in _CLAUDE_CLOUD_FLAGS
        ):
            return True
    return False


def _read_jwt_email(raw_token: object) -> str:
    parts = str(raw_token or "").strip().split(".")
    if len(parts) < 2:
        return ""
    with suppress(ValueError, UnicodeError):
        claims = json.loads(
            base64.urlsafe_b64decode(parts[1] + ("=" * (-len(parts[1]) % 4))).decode()
        )
        if isinstance(claims, Mapping):
            if "@" in (email := str(claims.get("email") or "").strip()):
                return email
            if isinstance(profile := claims.get("https://api.openai.com/profile"), Mapping) and (
                "@" in (nested_email := str(profile.get("email") or "").strip())
            ):
                return nested_email
    return ""


def _parse_agy_oauth_token(token_data: Mapping[str, object]) -> tuple[bool, str, str, str]:
    nested_raw = token_data.get("token")
    nested: Mapping[str, object] = nested_raw if isinstance(nested_raw, Mapping) else {}
    access_token = str(nested.get("access_token") or token_data.get("access_token") or "").strip()
    refresh_token = str(
        nested.get("refresh_token") or token_data.get("refresh_token") or ""
    ).strip()
    if not access_token and not refresh_token:
        return (False, "", "", "")
    email = next(
        (
            cand
            for source in (token_data, nested)
            for field in ("id_token_email", "email", "user_email")
            if "@" in (cand := str(source.get(field) or "").strip())
        ),
        "",
    )
    if "@" not in email:
        email = _read_jwt_email(nested.get("id_token") or token_data.get("id_token"))
    return (True, email, access_token, refresh_token)


def _compute_agy_oauth_digest(email: str, refresh_token: str, access_token: str) -> tuple[str, str]:
    if "@" in email:
        seed = f"agy-oauth:{email.lower()}"
    elif refresh_token:
        seed = f"agy-oauth-rt:{refresh_token}"
    elif access_token:
        seed = f"agy-oauth-at:{access_token}"
    else:
        seed = "agy-oauth:verified"
    digest = sha256(seed.encode()).hexdigest()
    return (digest, email.lower() if "@" in email else digest)


def _read_desktop_agy_oauth_payload(
    *, home: Path | None = None, use_cache: bool = True
) -> tuple[bytes, dict[str, object]] | None:
    resolved_home = resolve_host_home(home)
    if (real_host := _macos_host_home(resolved_home)) is not None and (
        keychain := _read_macos_keychain(real_host, use_cache=use_cache)
    ) is not None:
        return keychain
    unified = (
        default_harness_config_dir("antigravity", home=resolved_home) / _AGY_UNIFIED_TOKEN_FILENAME
    )
    if unified.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_bytes = unified.read_bytes()
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(parsed, dict) and _parse_agy_oauth_token(parsed)[0]:
                return (raw_bytes if raw_bytes.endswith(b"\n") else raw_bytes + b"\n", parsed)
    return None


def _desktop_agy_identity_fingerprint(*, home: Path | None = None) -> tuple[str, str]:
    """Return `(fingerprint, lower_email)` for local Desktop `Antigravity.app` in O(1)."""
    payload = _read_desktop_agy_oauth_payload(home=home, use_cache=True)
    if payload is None:
        return ("", "")
    valid, email, access_token, refresh_token = _parse_agy_oauth_token(payload[1])
    if not valid:
        return ("", "")
    fingerprint, _ = _compute_agy_oauth_digest(email, refresh_token, access_token)
    return (fingerprint, email.strip().lower() if "@" in email else "")


def inspect_profile_directory(
    harness_key: str,
    config_dir: Path,
    *,
    is_default: bool,
    home: Path | None = None,
    ambient_env: Mapping[str, str] | None = None,
) -> ProfileDirectoryInspection:
    """Inspect one profile directory lock-free without subprocesses."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    ambient = os.environ if ambient_env is None else ambient_env

    if normalized == "antigravity":
        return _inspect_agy_directory(
            config_dir,
            is_default=is_default,
            resolved_home=resolved_home,
            explicit_home=home is not None,
            ambient=ambient,
        )
    if normalized == "codex":
        auth = _read_cached_mapping(config_dir / "auth.json")
        raw_tokens = auth.get("tokens")
        tokens: Mapping[str, object] = raw_tokens if isinstance(raw_tokens, Mapping) else {}
        has_oauth = str(auth.get("auth_mode") or "").lower() == "chatgpt" or any(
            str(tokens.get(k) or "").strip() for k in ("access_token", "refresh_token", "id_token")
        )
        file_key = str(auth.get("OPENAI_API_KEY") or "").strip()
        has_api_key = bool(
            file_key
            or (
                is_default
                and (
                    ambient.get("OPENAI_API_KEY", "").strip()
                    or ambient.get("OPENAI_API_KEYS", "").strip()
                )
            )
        )
        email = _read_jwt_email(tokens.get("id_token")) if has_oauth else ""
        account_id = str(tokens.get("account_id") or "").strip()
        access_token = str(tokens.get("access_token") or "").strip()
        oauth_seed = (
            f"codex-oauth:{account_id}:{email.lower()}"
            if (account_id or email)
            else f"codex-oauth:{json.dumps(dict(tokens), sort_keys=True)}"
        )
        seed = oauth_seed if has_oauth else (f"codex-key:{file_key}" if file_key else "")
        return ProfileDirectoryInspection(
            has_oauth or has_api_key,
            has_oauth,
            has_api_key,
            email if has_oauth else ("api-key" if file_key and not is_default else ""),
            sha256(seed.encode()).hexdigest() if seed else "",
            json.dumps([account_id or None, access_token]) if access_token else "",
            account_id or (email.lower() if "@" in email else ""),
        )
    if normalized == "claude":
        doc = _read_cached_mapping(
            _claude_account_file(resolved_home, config_dir, is_default=is_default)
        )
        raw_oauth = doc.get("oauthAccount")
        oauth: Mapping[str, object] = raw_oauth if isinstance(raw_oauth, Mapping) else {}
        account_uuid, email, org_uuid = (
            str(oauth.get("accountUuid") or "").strip(),
            str(oauth.get("emailAddress") or "").strip(),
            str(oauth.get("organizationUuid") or "").strip(),
        )
        has_oauth = bool(
            account_uuid
            or email
            or (
                is_default
                and (
                    ambient.get("ANTHROPIC_OAUTH_TOKEN", "").strip()
                    or ambient.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip()
                )
            )
        )
        has_api_key = bool(
            is_default
            and (
                ambient.get("ANTHROPIC_API_KEY", "").strip()
                or ambient.get("ANTHROPIC_API_KEYS", "").strip()
                or ambient.get("ANTHROPIC_AUTH_TOKEN", "").strip()
                or any(
                    str(ambient.get(flag) or "").strip().lower()
                    not in ("", "0", "false", "no", "off")
                    for flag in _CLAUDE_CLOUD_FLAGS
                )
            )
        )
        seed = f"claude-oauth:{org_uuid}:{account_uuid or email.lower()}" if has_oauth else ""
        quota_seed = (
            ""
            if (
                not has_oauth
                or _claude_uses_gateway(config_dir, include_ambient=is_default, ambient_env=ambient)
            )
            else json.dumps([oauth.get("organizationUuid"), account_uuid or email])
        )
        return ProfileDirectoryInspection(
            has_oauth or has_api_key,
            has_oauth,
            has_api_key,
            email,
            sha256(seed.encode()).hexdigest() if seed else "",
            quota_seed,
            org_uuid or account_uuid or email.lower(),
        )
    has_ambient = bool(
        is_default
        and (
            any(ambient.get(k, "").strip() for k in PI_AMBIENT_KEY_ENV_VARS)
            or ambient.get("PI_API_KEYS", "").strip()
        )
    )
    return _inspect_pi_auth(_read_cached_mapping(config_dir / "auth.json"), has_ambient=has_ambient)


def active_account_profile_stamp(
    harness_key: str, *, profile_id: str | None = None, home: Path | None = None
) -> tuple[str, int, int]:
    """Return `(profile_id, generation, stamp_ns)` lock-free without non-auth mtime noise."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    if profile_id is not None and normalized in ISOLATED_PROFILE_HARNESSES:
        clean_id = profile_id.strip() or "default"
        if clean_id == SIGNED_OUT_PROFILE_ID:
            return (SIGNED_OUT_PROFILE_ID, 1, 0)
        if clean_id == "default" or _is_promoted_profile_dir(
            isolated_profiles_directory(normalized, home=home) / clean_id
        ):
            stamp_ns = _observed_fingerprint_ns(normalized, clean_id, 0, home=resolved_home)
            return (clean_id, 1 if stamp_ns > 0 else 0, stamp_ns)

    marker = harness_profiles_root(normalized, home=home) / "active.json"
    try:
        marker_stat = marker.stat()
    except OSError:
        stamp_ns = _observed_fingerprint_ns(normalized, "default", 0, home=resolved_home)
        return ("default", 1 if stamp_ns > 0 else 0, stamp_ns)

    data = _read_cached_mapping(marker)
    raw_id = (
        str(data.get("profile_id") or "default").strip() or "default"
        if normalized in ISOLATED_PROFILE_HARNESSES
        else "default"
    )
    raw_gen = data.get("generation")
    generation = raw_gen if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
    updated = _parse_positive_epoch(data.get("updated_at"))
    marker_ns = int(updated * 1_000_000_000) if updated else marker_stat.st_mtime_ns
    if raw_id not in ("default", SIGNED_OUT_PROFILE_ID) and not _is_promoted_profile_dir(
        isolated_profiles_directory(normalized, home=home) / raw_id
    ):
        raw_id = "default"
    return (
        raw_id,
        generation,
        _observed_fingerprint_ns(normalized, raw_id, marker_ns, home=resolved_home),
    )


def active_account_profile_id(harness_key: str, *, home: Path | None = None) -> str:
    return active_account_profile_stamp(harness_key, home=home)[0]


def _resolve_effective_profile_id(
    normalized: str, profile_id: str | None, home: Path | None
) -> str:
    return (
        (profile_id.strip() or "default")
        if profile_id is not None
        else active_account_profile_id(normalized, home=home)
    )


def resolve_profile_config_dir(
    harness_key: str, profile_id: str | None = None, *, home: Path | None = None
) -> Path:
    """Return concrete config directory for `profile_id` (100% lock-free, zero writes)."""
    normalized = normalize_budget_harness_key(harness_key)
    default_dir = default_harness_config_dir(normalized, home=resolve_host_home(home))
    if normalized in ISOLATED_PROFILE_HARNESSES:
        effective = _resolve_effective_profile_id(normalized, profile_id, home)
        if effective == SIGNED_OUT_PROFILE_ID:
            return (harness_profiles_root(normalized, home=home) / ".signed-out").resolve()
        isolated_dir = isolated_profiles_directory(normalized, home=home) / effective
        if effective != "default" and _is_promoted_profile_dir(isolated_dir):
            return isolated_dir.resolve()
    return default_dir


def inspect_local_harness_account(
    harness_key: str,
    *,
    profile_id: str | None = None,
    home: Path | None = None,
    ambient_env: Mapping[str, str] | None = None,
) -> LocalHarnessAccountSnapshot:
    normalized = normalize_budget_harness_key(harness_key)
    installed = _is_harness_cli_installed(normalized, home=home, env=ambient_env)
    effective = _resolve_effective_profile_id(normalized, profile_id, home)
    if effective == SIGNED_OUT_PROFILE_ID:
        return LocalHarnessAccountSnapshot(
            normalized, installed, False, False, False, "", effective
        )
    config_dir = (
        default_harness_config_dir(normalized, home=home, env=ambient_env)
        if effective == "default"
        else resolve_profile_config_dir(normalized, effective, home=home)
    )
    info = inspect_profile_directory(
        normalized,
        config_dir,
        is_default=(effective == "default"),
        home=home,
        ambient_env=ambient_env,
    )
    signed_in = (
        (installed and info.signed_in) if normalized in ("antigravity", "pi") else info.signed_in
    )
    explicit_label = str(
        _read_cached_mapping(config_dir / PROFILE_METADATA_FILENAME).get("label") or ""
    ).strip()
    label = (
        info.identity
        if "@" in info.identity
        else (
            (explicit_label or info.identity or effective)
            if (effective != "default" and signed_in)
            else info.identity
        )
    )
    return LocalHarnessAccountSnapshot(
        normalized,
        installed,
        signed_in,
        info.has_oauth,
        info.has_api_key,
        label if signed_in else "",
        effective,
    )


def account_key(harness: str, *, profile_id: str | None = None, home: Path | None = None) -> str:
    normalized = normalize_budget_harness_key(harness)
    if normalized not in ("antigravity", "codex", "claude") or not _is_harness_cli_installed(
        normalized, home=home
    ):
        return ""
    effective = _resolve_effective_profile_id(normalized, profile_id, home)
    if effective == SIGNED_OUT_PROFILE_ID:
        return ""
    seed = inspect_profile_directory(
        normalized,
        resolve_profile_config_dir(normalized, effective, home=home),
        is_default=(effective == "default"),
        home=home,
    ).quota_account_seed
    return sha256(seed.encode()).hexdigest() if seed else ""


def _profile_credential_mtime_ns(
    normalized: str, profile_id: str, *, home: Path | None = None
) -> int:
    resolved_home = resolve_host_home(home)
    is_default = profile_id == "default"
    config_dir = (
        default_harness_config_dir(normalized, home=resolved_home)
        if is_default
        else isolated_profiles_directory(normalized, home=home) / profile_id
    )
    latest = 0
    for cred_path in _credential_files(
        normalized, config_dir, is_default=is_default, home=resolved_home
    ):
        with suppress(OSError):
            latest = max(latest, cred_path.stat().st_mtime_ns)
    return latest


def _current_default_profile_identity(normalized: str, *, home: Path | None = None) -> str:
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ""
    resolved_home = resolve_host_home(home)
    info = inspect_profile_directory(
        normalized,
        default_harness_config_dir(normalized, home=resolved_home),
        is_default=True,
        home=resolved_home,
    )
    return (info.fingerprint or info.identity).strip().lower() if info.signed_in else ""


def _load_pruned_quota_ledger(
    normalized: str, *, now: float, grace_seconds: float = 0.0, home: Path | None = None
) -> tuple[dict[str, dict[str, dict[str, object]]], bool]:
    """Single shared `quota_state.json` pruner for both `profile_store` and `quota_ledger`."""
    profiles_map = _read_cached_mapping(_quota_state_path(normalized, home=home)).get("profiles")
    if not isinstance(profiles_map, Mapping):
        return {}, False
    cleaned: dict[str, dict[str, dict[str, object]]] = {}
    mutated = False
    live_default: str | None = None
    for profile_id, bucket in profiles_map.items():
        if not isinstance(profile_id, str) or not isinstance(bucket, Mapping):
            mutated = True
            continue
        kept: dict[str, dict[str, object]] = {}
        for model_key, entry in bucket.items():
            if not isinstance(model_key, str) or not isinstance(entry, Mapping):
                mutated = True
                continue
            reset_at = _parse_positive_epoch(entry.get("resets_at"))
            if reset_at is not None:
                if reset_at + grace_seconds <= now:
                    mutated = True
                    continue
            else:
                exhausted_at = _parse_positive_epoch(entry.get("exhausted_at"))
                if exhausted_at is None or exhausted_at + 86400.0 <= now:
                    mutated = True
                    continue
            rec_mtime = entry.get("cred_mtime_ns")
            if (
                entry.get("auth_expired") is True
                and isinstance(rec_mtime, int)
                and not isinstance(rec_mtime, bool)
                and _profile_credential_mtime_ns(normalized, profile_id, home=home) > rec_mtime
            ):
                mutated = True
                continue
            if profile_id == "default" and (
                recorded_id := str(entry.get("identity") or "").strip().lower()
            ):
                if live_default is None:
                    live_default = _current_default_profile_identity(normalized, home=home)
                if live_default and live_default != recorded_id:
                    mutated = True
                    continue
            kept[model_key] = dict(entry)
        if kept:
            cleaned[profile_id] = kept
    return cleaned, mutated


def _read_profile_exhausted_tuples(
    harness_key: str,
    profile_id: str,
    *,
    include_auth_expired: bool = True,
    now: float | None = None,
    home: Path | None = None,
) -> tuple[tuple[str, float | None], ...]:
    normalized = normalize_budget_harness_key(harness_key)
    ledger, _ = _load_pruned_quota_ledger(
        normalized, now=time.time() if now is None else now, home=home
    )
    bucket = ledger.get(profile_id.strip() or "default")
    if not bucket:
        return ()
    return tuple(
        (model_key, _parse_positive_epoch(bucket[model_key].get("resets_at")))
        for model_key in sorted(bucket)
        if include_auth_expired or bucket[model_key].get("auth_expired") is not True
    )


def _merge_exhausted_models(
    *groups: tuple[tuple[str, float | None], ...],
) -> tuple[tuple[str, float | None], ...]:
    merged: dict[str, float | None] = {}
    for group in groups:
        for model_key, reset_at in group:
            prev = merged.get(model_key)
            merged[model_key] = (
                reset_at
                if model_key not in merged
                else (None if (prev is None or reset_at is None) else max(prev, reset_at))
            )
    return tuple((key, merged[key]) for key in sorted(merged))


def list_account_profiles(
    harness_key: str, *, home: Path | None = None, now: float | None = None
) -> tuple[SavedAccountProfile, ...]:
    """List deduplicated promoted profiles (`default` + isolated) lock-free for `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ()
    base_now = time.time() if now is None else now
    active_id = active_account_profile_id(normalized, home=home)
    default_dir = default_harness_config_dir(normalized, home=home)
    default_info = inspect_profile_directory(normalized, default_dir, is_default=True, home=home)

    isolated: list[tuple[SavedAccountProfile, str]] = []
    if (profiles_dir := isolated_profiles_directory(normalized, home=home)).is_dir():
        entries: list[Path] = []
        with suppress(OSError):
            entries = sorted(profiles_dir.iterdir())
        for entry_dir in entries:
            if (
                not entry_dir.is_dir()
                or entry_dir.name.startswith(".")
                or not _is_promoted_profile_dir(entry_dir)
            ):
                continue
            resolved_dir = entry_dir.resolve()
            info = inspect_profile_directory(normalized, resolved_dir, is_default=False, home=home)
            if not info.signed_in:
                continue
            metadata = _read_cached_mapping(resolved_dir / PROFILE_METADATA_FILENAME)
            profile = SavedAccountProfile(
                normalized,
                entry_dir.name,
                str(metadata.get("label") or info.identity or entry_dir.name).strip(),
                _parse_positive_epoch(metadata.get("saved_at")) or 0.0,
                active_id == entry_dir.name,
                resolved_dir,
                _read_profile_exhausted_tuples(normalized, entry_dir.name, now=base_now, home=home),
                info.fingerprint,
                _quota_key_from_seed(normalized, info.quota_account_seed),
                _parse_positive_epoch(metadata.get("membership_expires_at")),
                info.organization_id,
            )
            isolated.append((profile, info.fingerprint))

    if normalized == "pi":
        isolated.sort(
            key=lambda pair: (
                0
                if pair[0].config_directory
                and "google-ai-ultra" in configured_pi_providers(pair[0].config_directory)
                else 1,
                pair[0].profile_id,
            )
        )

    matches = [
        p for p, fp in isolated if default_info.fingerprint and fp == default_info.fingerprint
    ]
    shared_exhausted = _merge_exhausted_models(
        _read_profile_exhausted_tuples(normalized, "default", now=base_now, home=home),
        *(p.exhausted_models for p in matches),
    )
    duplicate = matches[0] if matches else None
    default_qkey = _quota_key_from_seed(normalized, default_info.quota_account_seed) or (
        duplicate.quota_account_key if duplicate else ""
    )
    default_expiry = _parse_positive_epoch(
        _read_cached_mapping(default_dir / PROFILE_METADATA_FILENAME).get("membership_expires_at")
    ) or (duplicate.membership_expires_at if duplicate else None)
    results: list[SavedAccountProfile] = []
    if default_info.signed_in and (duplicate is None or active_id == "default"):
        label = (
            duplicate.label
            if (duplicate and duplicate.label)
            else (default_info.identity or "default")
        )
        results.append(
            SavedAccountProfile(
                normalized,
                "default",
                label,
                0.0,
                active_id == "default",
                default_dir,
                shared_exhausted,
                default_info.fingerprint,
                default_qkey,
                default_expiry,
                default_info.organization_id or (duplicate.organization_id if duplicate else ""),
            )
        )
    for profile, fingerprint in isolated:
        same_as_default = bool(default_info.fingerprint and fingerprint == default_info.fingerprint)
        if active_id == "default" and default_info.signed_in and same_as_default:
            continue
        if same_as_default:
            profile = replace(
                profile,
                exhausted_models=shared_exhausted,
                quota_account_key=profile.quota_account_key or default_qkey,
                membership_expires_at=profile.membership_expires_at or default_expiry,
            )
        results.append(profile)
    return tuple(results)


def inspect_desktop_agy_account(
    *, home: Path | None = None, now: float | None = None
) -> DesktopAgyAccountStatus:
    fingerprint, email_lower = _desktop_agy_identity_fingerprint(home=home)
    if not fingerprint:
        return DesktopAgyAccountStatus(False, "", "")
    matched = next(
        (
            prof
            for prof in list_account_profiles("antigravity", home=home, now=now)
            if (fingerprint and prof.fingerprint == fingerprint)
            or (email_lower and prof.label.strip().lower() == email_lower)
        ),
        None,
    )
    return DesktopAgyAccountStatus(
        True,
        email_lower or (matched.label if matched else "Desktop OAuth"),
        fingerprint,
        matched.profile_id if matched else None,
        matched.label if matched else "",
        bool(matched and matched.is_active),
    )


def configured_pi_providers(
    config_dir: Path, *, environment: Mapping[str, str] | None = None, include_ambient: bool = False
) -> frozenset[str]:
    found: set[str] = set()
    for raw_provider, raw_config in _read_cached_mapping(config_dir / "auth.json").items():
        if not (provider := str(raw_provider).strip().lower()) or not raw_config:
            continue
        if isinstance(raw_config, str):
            if raw_config.strip():
                found.add(provider)
        elif isinstance(raw_config, Mapping):
            cred_type = str(raw_config.get("type") or "").strip().lower()
            has_cred = (
                (
                    cred_type == "oauth"
                    and bool(
                        str(raw_config.get("access") or "").strip()
                        or str(raw_config.get("refresh") or "").strip()
                    )
                )
                or (cred_type == "api_key" and bool(str(raw_config.get("key") or "").strip()))
                or (
                    cred_type not in ("oauth", "api_key")
                    and any(bool(v) for k, v in raw_config.items() if str(k) != "type")
                )
            )
            if has_cred:
                found.add(provider)
    env_source = environment if environment is not None else (os.environ if include_ambient else {})
    found.update(
        prov
        for env_key, prov in _PI_ENV_TO_PROVIDER.items()
        if str(env_source.get(env_key) or "").strip()
    )
    return frozenset(found)


def has_local_pi_credentials(environment: Mapping[str, str], *, home: Path | None = None) -> bool:
    default_dir = default_harness_config_dir("pi", home=home)
    effective_env = dict(environment) if "PATH" in environment else (os.environ | dict(environment))
    override_dir = effective_env.get("PI_CODING_AGENT_DIR")
    profile_dir = Path(override_dir).expanduser().absolute() if override_dir else default_dir
    is_default = True
    with suppress(OSError):
        is_default = profile_dir.resolve() == default_dir.resolve()
    return inspect_profile_directory(
        "pi", profile_dir, is_default=is_default, home=home, ambient_env=effective_env
    ).signed_in


def adapt_pi_google_model_provider(
    model: str | None,
    *,
    config_dir: Path | None = None,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> str | None:
    cleaned = model.strip() if model and model.strip() else None
    if cleaned is None or "/" not in cleaned:
        return cleaned
    provider, slug = (part.strip() for part in cleaned.split("/", 1))
    prov_lower = provider.lower()
    if not slug or prov_lower not in ("google-gemini-cli", "google"):
        return cleaned
    if config_dir is not None:
        effective_dir = config_dir.expanduser()
    elif environment is not None and (
        raw_dir := str(environment.get("PI_CODING_AGENT_DIR") or "").strip()
    ):
        effective_dir = Path(raw_dir).expanduser()
    else:
        effective_dir = default_harness_config_dir("pi", home=home, env=environment)
    providers = configured_pi_providers(
        effective_dir, environment=environment, include_ambient=(environment is None)
    )
    alternate = "google" if prov_lower == "google-gemini-cli" else "google-gemini-cli"
    if prov_lower not in providers and alternate in providers:
        return f"{alternate}/{slug}"
    return cleaned


def _pi_profile_model_tier(profile: SavedAccountProfile, target_model: str | None) -> int | None:
    if profile.config_directory is None:
        return 0
    providers = configured_pi_providers(
        profile.config_directory, include_ambient=(profile.profile_id == "default")
    )
    if not providers:
        return 0
    raw = (target_model or "").strip()
    if "/" in raw:
        requested = raw.split("/", 1)[0].strip().lower()
    elif not raw:
        requested = (
            str(
                _read_cached_mapping(profile.config_directory / "settings.json").get(
                    "defaultProvider"
                )
                or ""
            )
            .strip()
            .lower()
        )
    else:
        requested = ""
    if not requested:
        return 0
    if requested in providers:
        return 0
    if requested == "google-gemini-cli" and "google" in providers:
        return 1
    if requested == "google" and "google-gemini-cli" in providers:
        return 1
    return None


def infer_harnesses_from_quota_text(
    text: str,
    *,
    fallback_harness: str,
    matched_harnesses: Sequence[str] = (),
    unhinted_active_harnesses: Sequence[str] = (),
) -> tuple[str, ...]:
    ordered = list(matched_harnesses)
    lowered, without_pi_codex = text.lower(), text.lower().replace("openai-codex", "")
    for token, canonical in _QUOTA_TEXT_HINTS:
        if (
            token in (without_pi_codex if token == "codex" else lowered)
            and canonical not in ordered
        ):
            ordered.append(canonical)
    ordered.extend(h for h in unhinted_active_harnesses if h not in ordered)
    if not ordered:
        if any(p in lowered for p in ("gemini", "gemma")):
            ordered.append(
                fallback_harness if fallback_harness in ("antigravity", "pi") else "antigravity"
            )
        elif any(p in lowered for p in ("gpt-", "o3", "o4")):
            ordered.append(fallback_harness if fallback_harness in ("codex", "pi") else "codex")
        elif "claude-" in lowered:
            ordered.append(
                fallback_harness
                if fallback_harness in ("claude", "pi", "antigravity")
                else "claude"
            )
    return tuple(ordered or [fallback_harness])


def resolve_runtime_endpoint_hints(
    harness: str,
    model: str | None = None,
    *,
    session_directory: Path | None = None,
    profile_dir: Path | None = None,
    member_key_entry: object | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Resolve `(provider_name, base_url, cache_tier_hint)` lock-free across all 4 CLI harnesses."""
    environ = os.environ if env is None else env
    raw_harness = harness.strip().lower()
    alias = (
        "antigravity"
        if raw_harness in ("agy", "antigravity")
        else ("claude" if raw_harness in ("claude", "claude_code") else raw_harness)
    )
    normalized = normalize_budget_harness_key(alias)
    clean_model = (model or "").strip()
    explicit_provider = (
        clean_model.split("/", 1)[0].strip().lower() or None if "/" in clean_model else None
    )
    bare_model = (
        clean_model.split("/", 1)[1].strip().lower() if "/" in clean_model else clean_model.lower()
    )

    key_provider: str | None = None
    if member_key_entry is not None and (
        raw_prov := str(getattr(member_key_entry, "provider", "") or "").strip()
    ):
        key_provider = raw_prov.lower()
    elif session_directory is not None:
        subdir = {"antigravity": "agy", "codex": "codex", "claude": "claude", "pi": "pi"}[
            normalized
        ]
        pool_doc = _read_cached_mapping(
            session_directory / "runtime/harnesses" / subdir / "api_keys.json"
        )
        if str(pool_doc.get("mode") or "") != "oauth" and isinstance(
            raw_keys := pool_doc.get("keys"), list
        ):
            providers = {
                t.split(":", 1)[0].strip().lower()
                for t in raw_keys
                if isinstance(t, str) and ":" in t
            }
            if len(providers) == 1:
                key_provider = next(iter(providers))

    if normalized == "antigravity":
        url = (
            environ.get("GEMINI_API_BASE_URL", "").strip()
            or environ.get("GOOGLE_GEMINI_BASE_URL", "").strip()
            or None
        )
        return (explicit_provider or key_provider or "antigravity"), url, None

    dirs = _candidate_config_dirs(
        normalized, environ.get(_HARNESS_DIR_ENV_VAR.get(normalized, ""), ""), profile_dir, home
    )
    if normalized == "claude":
        settings = next(
            (
                _read_cached_mapping(d / "settings.json")
                for d in dirs
                if (d / "settings.json").is_file()
            ),
            {},
        )
        cfg_env: Mapping[str, object] = (
            raw_env if isinstance(raw_env := settings.get("env"), Mapping) else {}
        )
        url = (
            environ.get("ANTHROPIC_BASE_URL", "").strip()
            or str(
                cfg_env.get("ANTHROPIC_BASE_URL")
                or settings.get("apiBaseUrl")
                or settings.get("baseUrl")
                or ""
            ).strip()
            or None
        )
        ttl_keys = ("ANTHROPIC_CACHE_TTL", "CLAUDE_CODE_CACHE_TTL", "FORERSI_ANTHROPIC_CACHE_TTL")
        ttl = next(
            (
                v.strip().lower()
                for src in (environ, cfg_env)
                for k in ttl_keys
                if isinstance(v := src.get(k), str) and v.strip()
            ),
            None,
        )
        return (explicit_provider or key_provider or "anthropic"), url, ttl

    if normalized == "codex":
        toml_provider = toml_url = toml_retention = None
        if cfg_file := next(
            (d / "config.toml" for d in dirs if (d / "config.toml").is_file()), None
        ):
            with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
                parsed = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
                toml_url = (
                    str(parsed.get("openai_base_url") or parsed.get("base_url") or "").strip()
                    or None
                )
                toml_retention = (
                    str(parsed.get("prompt_cache_retention") or "").strip().lower() or None
                )
                if raw_mp := str(parsed.get("model_provider") or "").strip():
                    toml_provider = raw_mp.lower()
                    providers_map = parsed.get("model_providers")
                    if isinstance(providers_map, Mapping) and isinstance(
                        prov_cfg := (providers_map.get(raw_mp) or providers_map.get(toml_provider)),
                        Mapping,
                    ):
                        toml_url = (
                            str(prov_cfg.get("base_url") or prov_cfg.get("baseUrl") or "").strip()
                            or toml_url
                        )
                        toml_retention = toml_retention or (
                            str(prov_cfg.get("prompt_cache_retention") or "").strip().lower()
                            or None
                        )
        url = environ.get("OPENAI_BASE_URL", "").strip() or toml_url or None
        retention = (
            environ.get("OPENAI_PROMPT_CACHE_RETENTION")
            or environ.get("CODEX_PROMPT_CACHE_RETENTION")
            or toml_retention
            or ""
        ).strip().lower() or None
        return (explicit_provider or toml_provider or key_provider or "openai"), url, retention

    settings = next(
        (
            _read_cached_mapping(d / "settings.json")
            for d in dirs
            if (d / "settings.json").is_file()
        ),
        {},
    )
    def_prov = str(settings.get("defaultProvider") or "").strip().lower() or None
    def_model = str(settings.get("defaultModel") or "").strip().lower()
    models_doc = next(
        (_read_cached_mapping(d / "models.json") for d in dirs if (d / "models.json").is_file()), {}
    )
    catalog: dict[str, tuple[str, frozenset[str]]] = {}
    if isinstance(providers_map := models_doc.get("providers"), Mapping):
        for prov_name, prov_cfg in providers_map.items():
            if isinstance(prov_name, str) and isinstance(prov_cfg, Mapping):
                base_url = str(prov_cfg.get("baseUrl") or prov_cfg.get("base_url") or "").strip()
                raw_models = prov_cfg.get("models")
                model_ids = frozenset(
                    mid
                    for item in (raw_models if isinstance(raw_models, list) else ())
                    if isinstance(item, Mapping)
                    and (mid := str(item.get("id") or "").strip().lower())
                )
                if base_url or model_ids:
                    catalog[prov_name.strip().lower()] = (base_url, model_ids)
    resolved_prov = explicit_provider or key_provider
    if not resolved_prov and not bare_model:
        resolved_prov = def_prov or (
            def_model.split("/", 1)[0].strip() if "/" in def_model else None
        )
        bare_model = def_model.rsplit("/", 1)[-1] if def_model else bare_model
    lookup = (
        "moonshotai-cn"
        if (resolved_prov == "moonshot" and def_prov == "moonshotai-cn")
        else ("moonshotai" if resolved_prov == "moonshot" else resolved_prov)
    )
    url = catalog[lookup][0] or None if (lookup and lookup in catalog) else None
    if not lookup and bare_model:
        hits = [(pn, pu) for pn, (pu, mids) in catalog.items() if bare_model in mids]
        if len(hits) == 1:
            lookup, url = hits[0][0], hits[0][1] or None
    if not url and lookup:
        url = environ.get(f"{lookup.upper().replace('-', '_')}_BASE_URL", "").strip() or None
    if not url and lookup and (env_key := _ENDPOINT_FALLBACK_ENV.get(lookup)):
        url = environ.get(env_key, "").strip() or None
    return lookup, url, None


# -------------------------------------------------------------------------
# Explicit mutators: provisioning, lifecycle, Desktop import
# -------------------------------------------------------------------------


def provision_profile_directory(
    harness_key: str, profile_id: str | None = None, *, home: Path | None = None
) -> Path:
    normalized = normalize_budget_harness_key(harness_key)
    default_dir = default_harness_config_dir(normalized, home=resolve_host_home(home))
    if normalized in ISOLATED_PROFILE_HARNESSES:
        effective = _resolve_effective_profile_id(normalized, profile_id, home)
        if effective == SIGNED_OUT_PROFILE_ID:
            return _ensure_signed_out_dir(normalized, home=home)
        isolated_dir = isolated_profiles_directory(normalized, home=home) / effective
        if effective != "default" and _is_promoted_profile_dir(isolated_dir):
            resolved_dir = isolated_dir.resolve()
            _sync_isolated_profile_links(normalized, resolved_dir, default_dir)
            return resolved_dir
    for subdir in _SHARED_LAYOUT.get(normalized, ((), (), ()))[0]:
        with suppress(OSError):
            (default_dir / subdir).mkdir(mode=0o700, parents=True, exist_ok=True)
    return default_dir


def harness_launch_environment_overrides(
    harness_key: str,
    *,
    profile_id: str | None = None,
    staging_dir: Path | None = None,
    home: Path | None = None,
) -> dict[str, str | None]:
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    if normalized == "antigravity":
        return _agy_launch_overrides(
            profile_id=profile_id, staging_dir=staging_dir, resolved_home=resolved_home
        )
    if (env_var := _HARNESS_DIR_ENV_VAR.get(normalized)) is None:
        return {}
    if staging_dir is not None:
        unsets = isolated_harness_env_unsets(normalized, mode="oauth", include_oauth_tokens=True)
        return {**unsets, env_var: str(staging_dir.resolve())}
    effective = _resolve_effective_profile_id(normalized, profile_id, home)
    if effective == "default":
        unsets = isolated_harness_env_unsets(normalized, mode="default")
        default_dir = provision_profile_directory(normalized, "default", home=resolved_home)
        ambient = os.environ.get(env_var, "").strip()
        if ambient and default_dir == Path(ambient).expanduser():
            return {**unsets, env_var: ambient}
        return (
            {**unsets, env_var: None}
            if normalized == "claude"
            else {**unsets, env_var: str(default_dir)}
        )
    target_dir = (
        _ensure_signed_out_dir(normalized, home=resolved_home)
        if effective == SIGNED_OUT_PROFILE_ID
        else provision_profile_directory(normalized, effective, home=resolved_home)
    )
    unsets = isolated_harness_env_unsets(normalized, mode="oauth", include_oauth_tokens=True)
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
    env = dict(os.environ if base_environment is None else base_environment)
    combined = harness_launch_environment_overrides(
        harness_key, profile_id=profile_id, staging_dir=staging_dir, home=home
    )
    if extra_overrides:
        combined.update(extra_overrides)
    for key, value in combined.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def write_active_profile_marker(
    normalized_harness: str, profile_id: str, *, home: Path | None = None
) -> None:
    with exclusive_file_lock(
        harness_profiles_root(normalized_harness, home=home) / ".provisioning.lock"
    ):
        marker = harness_profiles_root(normalized_harness, home=home) / "active.json"
        raw_gen = (read_json_object(marker) or {}).get("generation")
        generation = (
            int(raw_gen) + 1 if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else 1
        )
        write_private_text(
            marker,
            json.dumps(
                {"profile_id": profile_id, "generation": generation, "updated_at": time.time()},
                separators=(",", ":"),
            )
            + "\n",
        )
        invalidate_stat_cached_json(marker)
        state_dir = state_root_for_home(home)
        for filename in (AUTH_PROBE_CACHE_FILENAME, "agy_headless_auth.json"):
            with suppress(OSError):
                (state_dir / filename).unlink(missing_ok=True)


def set_profile_membership_expiry(
    harness_key: str, profile_id: str, expires_at: float | None, *, home: Path | None = None
) -> bool:
    normalized, clean_id = normalize_budget_harness_key(harness_key), profile_id.strip()
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or not clean_id
        or clean_id == SIGNED_OUT_PROFILE_ID
    ):
        return False
    target_dir = (
        default_harness_config_dir(normalized, home=home)
        if clean_id == "default"
        else isolated_profiles_directory(normalized, home=home) / clean_id
    )
    if not target_dir.is_dir():
        return False
    meta_path = target_dir / PROFILE_METADATA_FILENAME
    with exclusive_file_lock(
        account_profile_lock_path(normalized, clean_id, scope="meta", home=home)
    ):
        metadata = dict(read_json_object(meta_path) or {})
        if expires_at is None or expires_at <= 0.0:
            metadata.pop("membership_expires_at", None)
        else:
            metadata["membership_expires_at"] = float(expires_at)
        write_private_text(meta_path, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        invalidate_stat_cached_json(meta_path)
    return True


def prepare_staged_login_directory(harness_key: str, *, home: Path | None = None) -> Path:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated profile directories.")
    resolved_home = resolve_host_home(home)
    profiles_dir = isolated_profiles_directory(normalized, home=resolved_home)
    profiles_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_root = profiles_dir.resolve()
    while (candidate := resolved_root / f"acct-{secrets.token_hex(4)}").exists():
        pass
    candidate.mkdir(mode=0o700, parents=True, exist_ok=False)
    _sync_isolated_profile_links(
        normalized, candidate, default_harness_config_dir(normalized, home=resolved_home)
    )
    if normalized == "antigravity":
        _ensure_agy_wrapper_home(candidate.name, candidate, home=resolved_home)
    return candidate


def finalize_staged_account_profile(
    harness_key: str,
    staging_dir: Path,
    *,
    custom_label: str | None = None,
    activate: bool = True,
    home: Path | None = None,
) -> SavedAccountProfile | None:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or not staging_dir.is_dir():
        remove_isolated_profile_storage(normalized, staging_dir, home=home)
        return None
    final_dir = staging_dir.resolve()
    staged_info = inspect_profile_directory(normalized, final_dir, is_default=False, home=home)
    if not staged_info.signed_in:
        remove_isolated_profile_storage(normalized, final_dir, home=home)
        return None
    default_dir = default_harness_config_dir(normalized, home=home)
    default_info = inspect_profile_directory(normalized, default_dir, is_default=True, home=home)
    same_as_default = bool(
        default_info.signed_in
        and staged_info.fingerprint
        and staged_info.fingerprint == default_info.fingerprint
    )
    if same_as_default:
        _clear_raw_quota_entry(normalized, "default", home=home)

    profiles_dir = isolated_profiles_directory(normalized, home=home)
    profiles_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    others = [
        d.resolve()
        for d in sorted(profiles_dir.iterdir())
        if d.is_dir() and d.resolve() != final_dir and _is_promoted_profile_dir(d)
    ]
    explicit_label = (custom_label or "").strip()
    matched = next(
        (
            d
            for d in others
            if staged_info.fingerprint
            and inspect_profile_directory(normalized, d, is_default=False, home=home).fingerprint
            == staged_info.fingerprint
        ),
        None,
    )
    if matched is None and explicit_label:
        matched = next(
            (
                d
                for d in others
                if str(_read_cached_mapping(d / PROFILE_METADATA_FILENAME).get("label") or "")
                .strip()
                .lower()
                == explicit_label.lower()
            ),
            None,
        )

    prior_meta = _read_cached_mapping(matched / PROFILE_METADATA_FILENAME) if matched else {}
    prior_label, prior_expiry = (
        str(prior_meta.get("label") or "").strip(),
        _parse_positive_epoch(prior_meta.get("membership_expires_at")),
    )
    was_active = (
        matched is not None and active_account_profile_id(normalized, home=home) == matched.name
    )
    if matched is not None:
        _clear_raw_quota_entry(normalized, matched.name, home=home)
        remove_isolated_profile_storage(normalized, matched, home=home)
        others = [d for d in others if d != matched]

    now = time.time()
    label = explicit_label or prior_label or staged_info.identity or f"acct-{len(others) + 1}"
    if label in ("account", "chatgpt"):
        label = f"acct-{len(others) + 1}"
    if not explicit_label and not prior_label and "@" not in label:
        used_labels = {
            str(_read_cached_mapping(d / PROFILE_METADATA_FILENAME).get("label") or "").strip()
            for d in others
        }
        if default_info.signed_in and not same_as_default and default_info.identity:
            used_labels.add(default_info.identity)
        if label in used_labels:
            suffix = 2
            while f"{label}-{suffix}" in used_labels:
                suffix += 1
            label = f"{label}-{suffix}"

    profile_id = final_dir.name
    metadata: dict[str, object] = {"profile_id": profile_id, "label": label, "saved_at": now}
    if prior_expiry is not None:
        metadata["membership_expires_at"] = prior_expiry
    meta_path = final_dir / PROFILE_METADATA_FILENAME
    write_private_text(meta_path, json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    invalidate_stat_cached_json(meta_path)
    _sync_isolated_profile_links(normalized, final_dir, default_dir)
    _clear_raw_quota_entry(normalized, profile_id, home=home)
    if activate or was_active:
        write_active_profile_marker(normalized, profile_id, home=home)
    return SavedAccountProfile(
        normalized,
        profile_id,
        label,
        now,
        activate or was_active,
        final_dir,
        (),
        staged_info.fingerprint,
        _quota_key_from_seed(normalized, staged_info.quota_account_seed),
        prior_expiry,
        staged_info.organization_id,
    )


def import_desktop_agy_account(
    *, activate: bool = True, custom_label: str | None = None, home: Path | None = None
) -> SavedAccountProfile | None:
    payload = _read_desktop_agy_oauth_payload(home=home, use_cache=False)
    if payload is None:
        return None
    raw_bytes, token_data = payload
    valid, email, access_token, refresh_token = _parse_agy_oauth_token(token_data)
    if not valid:
        return None
    fingerprint, _ = _compute_agy_oauth_digest(email, refresh_token, access_token)
    email_lower = email.strip().lower() if "@" in email else ""
    matched = next(
        (
            p
            for p in list_account_profiles("antigravity", home=home)
            if (fingerprint and p.fingerprint == fingerprint)
            or (email_lower and p.label.strip().lower() == email_lower)
        ),
        None,
    )
    if matched is not None:
        target_dir = (
            default_harness_config_dir("antigravity", home=home)
            if matched.profile_id == "default"
            else matched.config_directory
        )
        if target_dir is not None:
            try:
                token_file = target_dir / _AGY_FILE_TOKEN_FILENAME
                write_private_bytes(token_file, raw_bytes)
                invalidate_stat_cached_json(token_file)
            except OSError:
                return None
        _clear_raw_quota_entry("antigravity", matched.profile_id, exact_key="*", home=home)
        if activate and not activate_account_profile("antigravity", matched.profile_id, home=home):
            return None
        return next(
            (
                p
                for p in list_account_profiles("antigravity", home=home)
                if p.profile_id == matched.profile_id
            ),
            matched,
        )

    staging_dir = prepare_staged_login_directory("antigravity", home=home)
    try:
        write_private_bytes(staging_dir / _AGY_FILE_TOKEN_FILENAME, raw_bytes)
    except OSError:
        remove_isolated_profile_storage("antigravity", staging_dir, home=home)
        return None
    label = (custom_label or "").strip() or (email if "@" in email else None)
    return finalize_staged_account_profile(
        "antigravity", staging_dir, custom_label=label, activate=activate, home=home
    )


def activate_account_profile(
    harness_key: str, profile_id: str, *, home: Path | None = None
) -> bool:
    normalized, clean_id = normalize_budget_harness_key(harness_key), profile_id.strip()
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or not clean_id
        or clean_id == SIGNED_OUT_PROFILE_ID
    ):
        return False
    default_dir = default_harness_config_dir(normalized, home=home)
    if clean_id == "default":
        if not inspect_profile_directory(
            normalized, default_dir, is_default=True, home=home
        ).signed_in:
            return False
    else:
        target_dir = isolated_profiles_directory(normalized, home=home) / clean_id
        if not _is_promoted_profile_dir(target_dir):
            return False
        resolved_dir = target_dir.resolve()
        _sync_isolated_profile_links(normalized, resolved_dir, default_dir)
        if not inspect_profile_directory(
            normalized, resolved_dir, is_default=False, home=home
        ).signed_in:
            return False
    write_active_profile_marker(normalized, clean_id, home=home)
    return True


def delete_account_profile(harness_key: str, profile_id: str, *, home: Path | None = None) -> bool:
    normalized, clean_id = normalize_budget_harness_key(harness_key), profile_id.strip()
    if normalized not in ISOLATED_PROFILE_HARNESSES or clean_id in (
        "",
        "default",
        SIGNED_OUT_PROFILE_ID,
    ):
        return False
    if not (target_dir := isolated_profiles_directory(normalized, home=home) / clean_id).is_dir():
        return False
    was_active = active_account_profile_id(normalized, home=home) == clean_id
    remove_isolated_profile_storage(normalized, target_dir, home=home)
    _clear_raw_quota_entry(normalized, clean_id, home=home)
    if was_active:
        remaining = list_account_profiles(normalized, home=home)
        write_active_profile_marker(
            normalized, remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID, home=home
        )
    return True


def sign_out_active_profile(harness_key: str, *, home: Path | None = None) -> bool:
    normalized = normalize_budget_harness_key(harness_key)
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or (active_id := active_account_profile_id(normalized, home=home)) == SIGNED_OUT_PROFILE_ID
    ):
        return False
    if active_id != "default":
        return delete_account_profile(normalized, active_id, home=home)
    _clear_raw_quota_entry(normalized, "default", home=home)
    remaining = [
        p for p in list_account_profiles(normalized, home=home) if p.profile_id != "default"
    ]
    write_active_profile_marker(
        normalized, remaining[0].profile_id if remaining else SIGNED_OUT_PROFILE_ID, home=home
    )
    return True


def remove_isolated_profile_storage(
    harness_key: str, profile_dir: Path, *, home: Path | None = None
) -> None:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "claude" and profile_dir.is_dir() and (executable := find_claude_cli(home)):
        env = apply_harness_profile_environment(
            "claude",
            profile_id=SIGNED_OUT_PROFILE_ID,
            home=home,
            extra_overrides={"CLAUDE_CONFIG_DIR": str(profile_dir.resolve())},
        )
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [str(executable), "auth", "logout"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
    with exclusive_file_lock(harness_profiles_root(normalized, home=home) / ".provisioning.lock"):
        if normalized == "antigravity":
            _remove_agy_wrapper_home(profile_dir.name, home=home)
        _unlink_direct_links(profile_dir)
        remove_directory_tree(profile_dir, ignore_errors=True)


# -------------------------------------------------------------------------
# Internal storage, wrapper home, and keychain helpers
# -------------------------------------------------------------------------


def _seed_default_agy_file_token(default_dir: Path, *, home: Path | None = None) -> None:
    with exclusive_file_lock(
        harness_profiles_root("antigravity", home=home) / ".provisioning.lock"
    ):
        file_token = default_dir / _AGY_FILE_TOKEN_FILENAME
        if file_token.is_file():
            return
        with suppress(OSError):
            if default_dir.resolve() == default_harness_config_dir(
                "antigravity", home=home
            ).resolve() and (payload := _read_desktop_agy_oauth_payload(home=home)):
                write_private_bytes(file_token, payload[0])
                invalidate_stat_cached_json(file_token)
                return
            unified = default_dir / _AGY_UNIFIED_TOKEN_FILENAME
            if unified.is_file() and _parse_agy_oauth_token(read_json_object(unified) or {})[0]:
                write_private_bytes(file_token, unified.read_bytes())
                invalidate_stat_cached_json(file_token)


def _ensure_agy_onboarding_complete(profile_dir: Path) -> None:
    onboarding = profile_dir / "cache/onboarding.json"
    if not (onboarding.is_file() and not onboarding.is_symlink()):
        with suppress(OSError):
            write_private_text(
                onboarding, json.dumps({"onboardingComplete": True}, indent=2) + "\n"
            )


def _ensure_agy_wrapper_home(
    profile_id: str, profile_dir: Path, *, home: Path | None = None
) -> Path:
    resolved_home = resolve_host_home(home).resolve()
    signed_out = profile_id == SIGNED_OUT_PROFILE_ID
    with exclusive_file_lock(
        harness_profiles_root("antigravity", home=resolved_home) / ".provisioning.lock"
    ):
        wrapper_home = _agy_wrapper_path(profile_id, resolved_home=resolved_home, persist=True)
        profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not signed_out:
            _sync_isolated_profile_links(
                "antigravity",
                profile_dir,
                default_harness_config_dir("antigravity", home=resolved_home),
            )
        return stage_isolated_agy_home(
            resolved_home,
            wrapper_home.parent,
            cli_dir=profile_dir,
            wrapper_home=wrapper_home,
            isolate_host_config=False,
            signed_out=signed_out,
        )


def _sync_isolated_profile_links(harness_key: str, profile_dir: Path, default_dir: Path) -> None:
    """Share non-auth settings, skills, and conversation dirs while preserving `.primary-home` (#414)."""
    with suppress(OSError):
        if profile_dir.resolve() == default_dir.resolve():
            return
    normalized = normalize_budget_harness_key(harness_key)
    resolved_profile = profile_dir.expanduser().resolve()
    is_pool_profile = resolved_profile.parent.name == "profiles"
    owner_root = resolved_profile.parent.parent if is_pool_profile else resolved_profile.parent
    default_home = (
        default_dir.parent.parent if normalized in ("antigravity", "pi") else default_dir.parent
    )
    with exclusive_file_lock(owner_root / f".forersi-{normalized}-profile-links.lock"):
        primary_home = (
            _resolve_primary_home(default_home, owner_root, harness=normalized, persist=True)
            if is_pool_profile
            else default_home.expanduser().resolve()
        )
        is_alt_home = is_pool_profile and primary_home != default_home.expanduser().resolve()
        profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        shared_subs, shared_dirs, shared_files = _SHARED_LAYOUT.get(normalized, ((), (), ()))

        for subdir in shared_subs:
            profile_sub = profile_dir / subdir
            if is_alt_home and is_link_or_junction(profile_sub) and profile_sub.is_dir():
                continue
            target = default_dir / subdir
            if is_alt_home:
                target = _find_sibling_shared_subdir(resolved_profile.parent, subdir) or (
                    default_harness_config_dir(normalized, home=primary_home) / subdir
                    if primary_home.is_dir()
                    else target
                )
            with suppress(OSError):
                merge_and_link_shared_subdir(profile_sub, target)

        def should_sync(filename: str) -> bool:
            return not is_alt_home or (
                not (profile_dir / filename).is_file() and (default_dir / filename).is_file()
            )

        if normalized == "antigravity":
            if should_sync("settings.json"):
                _sync_sanitized_json(
                    profile_dir / "settings.json",
                    default_dir / "settings.json",
                    drop_agy_gemini=True,
                )
            _ensure_agy_onboarding_complete(profile_dir)
        elif normalized == "codex" and should_sync("config.toml"):
            _sync_codex_toml(profile_dir / "config.toml", default_dir / "config.toml")
        elif normalized == "claude" and should_sync("settings.json"):
            _sync_sanitized_json(
                profile_dir / "settings.json",
                default_dir / "settings.json",
                drop_claude_secrets=True,
            )

        for name in shared_dirs:
            if (
                not (is_alt_home and (profile_dir / name).exists())
                and (default_dir / name).is_dir()
            ):
                with suppress(OSError):
                    link_directory(profile_dir / name, default_dir / name, replace_stale=True)
        for name in shared_files:
            if (
                not (is_alt_home and (profile_dir / name).exists())
                and (default_dir / name).is_file()
            ):
                with suppress(OSError):
                    link_or_copy_shared_file(profile_dir / name, default_dir / name)


def _quota_key_from_seed(normalized: str, seed: str) -> str:
    return (
        sha256(seed.encode()).hexdigest()
        if (normalized in ("antigravity", "codex", "claude") and seed)
        else ""
    )


def _ensure_signed_out_dir(normalized: str, *, home: Path | None = None) -> Path:
    directory = harness_profiles_root(normalized, home=home) / ".signed-out"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory.resolve()


def _candidate_config_dirs(
    harness: str, env_override: str, profile_dir: Path | None, home: Path | None
) -> list[Path]:
    dirs = [Path(env_override.strip()).expanduser()] if env_override.strip() else []
    if profile_dir is not None:
        dirs.append(profile_dir)
    with suppress(OSError):
        dirs.extend(
            (
                resolve_profile_config_dir(harness, home=home),
                default_harness_config_dir(harness, home=home),
            )
        )
    return dirs


def _credential_files(
    normalized: str, config_dir: Path, *, is_default: bool, home: Path
) -> tuple[Path, ...]:
    if normalized == "antigravity":
        return agy_profile_credential_paths(config_dir, is_default=is_default)
    if normalized == "claude":
        return (_claude_account_file(home, config_dir, is_default=is_default),)
    return (config_dir / "auth.json",)


def _observed_fingerprint_ns(
    normalized: str, profile_id: str, marker_ns: int, *, home: Path
) -> int:
    if profile_id == SIGNED_OUT_PROFILE_ID:
        return marker_ns
    is_default = profile_id == "default"
    config_dir = (
        default_harness_config_dir(normalized, home=home)
        if is_default
        else isolated_profiles_directory(normalized, home=home) / profile_id
    )
    latest_mtime = 0
    for cred_path in _credential_files(normalized, config_dir, is_default=is_default, home=home):
        with suppress(OSError):
            latest_mtime = max(latest_mtime, cred_path.stat().st_mtime_ns)
    fingerprint = inspect_profile_directory(
        normalized, config_dir, is_default=is_default, home=home
    ).fingerprint
    cache_key = (normalized, os.path.normcase(str(config_dir)))
    if (prior := _FINGERPRINT_STAMP.get(cache_key)) is None:
        initial = marker_ns if marker_ns > 0 else (latest_mtime if fingerprint else 0)
        _FINGERPRINT_STAMP[cache_key] = (fingerprint, initial)
        return initial
    if fingerprint == prior[0]:
        return max(marker_ns, prior[1])
    changed = max(marker_ns, latest_mtime, time.time_ns())
    _FINGERPRINT_STAMP[cache_key] = (fingerprint, changed)
    return changed


def _clear_raw_quota_entry(
    normalized: str, profile_id: str, *, exact_key: str | None = None, home: Path | None = None
) -> None:
    path = _quota_state_path(normalized, home=home)
    if not path.is_file():
        return
    with exclusive_file_lock(
        account_profile_lock_path(normalized, "quota_state", scope="ledger", home=home)
    ):
        raw = read_json_object(path)
        if (
            not isinstance(raw, dict)
            or not isinstance(profiles_map := raw.get("profiles"), dict)
            or not isinstance(bucket := profiles_map.get(profile_id), dict)
        ):
            return
        if exact_key is None:
            profiles_map.pop(profile_id, None)
        else:
            bucket.pop(exact_key, None)
            if not bucket:
                profiles_map.pop(profile_id, None)
        invalidate_stat_cached_json(path)
        with suppress(OSError):
            if not profiles_map:
                path.unlink(missing_ok=True)
            else:
                write_private_text(
                    path,
                    json.dumps({"profiles": profiles_map}, indent=2, ensure_ascii=False) + "\n",
                )


def _agy_launch_overrides(
    *, profile_id: str | None, staging_dir: Path | None, resolved_home: Path
) -> dict[str, str | None]:
    host_home = resolved_home.resolve()
    default_dir = default_harness_config_dir("antigravity", home=host_home)
    unsets = isolated_harness_env_unsets("antigravity", mode="oauth")

    def wrapped_env(wrapper_home: Path) -> dict[str, str | None]:
        overrides: dict[str, str | None] = {
            **unsets,
            _AGY_FORCE_FILE_TOKEN_ENV: "true",
            "FORERSI_HOST_HOME": str(host_home),
            "HOME": str(wrapper_home),
        }
        if os.name == "nt":
            overrides["USERPROFILE"] = str(wrapper_home)
        return overrides

    if staging_dir is not None:
        resolved_staging = staging_dir.resolve()
        _sync_isolated_profile_links("antigravity", resolved_staging, default_dir)
        return wrapped_env(
            _ensure_agy_wrapper_home(resolved_staging.name, resolved_staging, home=host_home)
        )
    effective = _resolve_effective_profile_id("antigravity", profile_id, host_home)
    if effective == "default":
        overrides = isolated_harness_env_unsets("antigravity", mode="default")
        if (default_dir / _AGY_FILE_TOKEN_FILENAME).is_file():
            overrides[_AGY_FORCE_FILE_TOKEN_ENV] = "true"
        with suppress(OSError):
            if Path.home().expanduser().resolve() != host_home:
                overrides["HOME"] = str(host_home)
                if os.name == "nt":
                    overrides["USERPROFILE"] = str(host_home)
        return overrides
    target_dir = (
        _ensure_signed_out_dir("antigravity", home=host_home)
        if effective == SIGNED_OUT_PROFILE_ID
        else provision_profile_directory("antigravity", effective, home=host_home)
    )
    return wrapped_env(_ensure_agy_wrapper_home(effective, target_dir, home=host_home))


def _macos_host_home(resolved_home: Path) -> Path | None:
    if (
        sys.platform != "darwin"
        or os.environ.get("FORERSI_SANDBOX_ID")
        or os.environ.get("FORERSI_TEST_SANDBOX_ID")
        or os.environ.get("FORERSI_VERIFY_LOCAL_ONLY") == "1"
    ):
        return None
    import pwd

    with suppress(KeyError, OSError):
        real_home = Path(pwd.getpwuid(os.getuid()).pw_dir).expanduser().resolve()
        if resolved_home.expanduser().resolve() == real_home:
            return real_home
    return None


def _read_macos_keychain(
    real_host: Path, *, use_cache: bool
) -> tuple[bytes, dict[str, object]] | None:
    global _KEYCHAIN_CACHE
    now_monotonic = time.monotonic()
    if use_cache and _KEYCHAIN_CACHE is not None and (now_monotonic - _KEYCHAIN_CACHE[0]) < 1.5:
        return _KEYCHAIN_CACHE[1]
    security = "/usr/bin/security" if Path("/usr/bin/security").is_file() else "security"
    base_cmd = [
        security,
        "find-generic-password",
        "-s",
        "gemini",
        "-a",
        "antigravity-unified",
        "-w",
    ]
    keychain_cmds = [
        [*base_cmd, str(kc)]
        for name in ("login.keychain-db", "login.keychain")
        if (kc := real_host / "Library/Keychains" / name).is_file()
    ]
    payload: tuple[bytes, dict[str, object]] | None = None
    for cmd in [*keychain_cmds[:1], base_cmd]:
        with suppress(OSError, subprocess.SubprocessError):
            result = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env={**os.environ, "HOME": str(real_host)},
                timeout=1.5,
                check=False,
            )
            if result.returncode == 0 and (secret_text := result.stdout.strip()):
                cleaned = secret_text.strip()
                if (
                    not cleaned.startswith(("{", "go-keyring-base64:"))
                    and len(cleaned) % 2 == 0
                    and all(ch in "0123456789abcdefABCDEF" for ch in cleaned)
                ):
                    with suppress(ValueError, UnicodeError):
                        cleaned = bytes.fromhex(cleaned).decode("utf-8").strip()
                with suppress(ValueError, UnicodeError, json.JSONDecodeError):
                    if cleaned.startswith("go-keyring-base64:"):
                        encoded = cleaned.removeprefix("go-keyring-base64:").strip()
                        raw_bytes = base64.b64decode(encoded + ("=" * (-len(encoded) % 4)))
                    else:
                        raw_bytes = cleaned.encode("utf-8")
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if isinstance(parsed, dict) and _parse_agy_oauth_token(parsed)[0]:
                        payload = (
                            raw_bytes if raw_bytes.endswith(b"\n") else raw_bytes + b"\n",
                            parsed,
                        )
                        break
    _KEYCHAIN_CACHE = (now_monotonic, payload)
    return payload


def _inspect_agy_directory(
    config_dir: Path,
    *,
    is_default: bool,
    resolved_home: Path,
    explicit_home: bool,
    ambient: Mapping[str, str],
) -> ProfileDirectoryInspection:
    has_oauth = False
    email = access_token = refresh_token = ""
    for token_path in agy_profile_credential_paths(config_dir, is_default=is_default):
        if token_path.is_file():
            valid, cur_email, cur_access, cur_refresh = _parse_agy_oauth_token(
                _read_cached_mapping(token_path)
            )
            if valid:
                has_oauth, email, access_token, refresh_token = (
                    True,
                    cur_email,
                    cur_access,
                    cur_refresh,
                )
                break
    if has_oauth and "@" not in email:
        email = _read_agy_log_email(config_dir)
    if is_default and not has_oauth:
        state_dir = state_root_for_home(resolved_home if explicit_home else None)
        stamp_doc, probe_doc = (
            _read_cached_mapping(state_dir / "agy_headless_auth.json"),
            _read_cached_mapping(state_dir / AUTH_PROBE_CACHE_FILENAME),
        )
        resolved_cfg = config_dir.expanduser()
        with suppress(OSError):
            resolved_cfg = resolved_cfg.resolve()
        norm_cfg = os.path.normcase(str(resolved_cfg))
        statuses = {
            entry.get("status")
            for key, entry in stamp_doc.items()
            if isinstance(entry, Mapping)
            and ("::" not in str(key) or str(key).endswith(f"::{norm_cfg}"))
        }
        if "unauthenticated" not in statuses and (
            "ok" in statuses
            or any(str(k).startswith(("agy:default:", "agy:/", "agy:\\")) for k in probe_doc)
        ):
            has_oauth = True
            email = email if "@" in email else _read_agy_log_email(config_dir)
    has_api_key = bool(
        is_default
        and (
            str(ambient.get("AGY_ADC_AUTH") or "").lower() == "true"
            or str(ambient.get("GEMINI_API_KEY") or "").strip()
            or str(ambient.get("GEMINI_API_KEYS") or "").strip()
        )
    )
    digest, quota_seed = (
        _compute_agy_oauth_digest(email, refresh_token, access_token) if has_oauth else ("", "")
    )
    return ProfileDirectoryInspection(
        has_oauth or has_api_key,
        has_oauth,
        has_api_key,
        email if has_oauth else "",
        digest,
        quota_seed,
        email.lower() if "@" in email else digest,
    )


def _read_agy_log_email(config_dir: Path) -> str:
    candidates: list[tuple[int, Path]] = []
    with suppress(OSError):
        rotated = (
            sorted(
                (config_dir / "log").glob("cli-*.log"),
                key=lambda p: p.stat().st_mtime_ns,
                reverse=True,
            )[:3]
            if (config_dir / "log").is_dir()
            else []
        )
        candidates = [
            (path.stat().st_mtime_ns, path)
            for path in (config_dir / "cli.log", *rotated)
            if path.is_file()
        ]
    for _, log_path in sorted(candidates, reverse=True):
        with suppress(OSError), log_path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(0)
            if size <= 98304:
                text = handle.read().decode("utf-8", errors="ignore")
            else:
                head = handle.read(32768).decode("utf-8", errors="ignore")
                handle.seek(max(32768, size - 65536))
                text = head + "\n" + handle.read().decode("utf-8", errors="ignore")
            matches, logged_out = (
                list(_AGY_LOG_EMAIL_RE.finditer(text)),
                text.rfind("You are not logged into Antigravity"),
            )
            if matches:
                return "" if logged_out > matches[-1].end() else matches[-1].group(1)
            if logged_out >= 0:
                return ""
    if (pbtxt := config_dir / "antigravity_state.pbtxt").is_file():
        with suppress(OSError):
            if match := _EMAIL_RE.search(
                pbtxt.read_text(encoding="utf-8", errors="ignore")[:16384]
            ):
                return match.group(0)
    return ""


def _inspect_pi_auth(
    parsed: Mapping[str, object], *, has_ambient: bool
) -> ProfileDirectoryInspection:
    has_oauth = has_file_key = False
    providers, emails, orgs, canonical = [], [], [], {}
    for raw_provider, raw_config in sorted(parsed.items(), key=lambda pair: str(pair[0])):
        if not (provider := str(raw_provider).strip()) or not raw_config:
            continue
        if isinstance(raw_config, str) and (clean_key := raw_config.strip()):
            has_file_key = True
            providers.append(provider)
            canonical[provider] = {"type": "api_key", "key": clean_key}
        elif isinstance(raw_config, Mapping):
            cred_type = str(raw_config.get("type") or "").strip().lower()
            if cred_type == "oauth" and (
                str(raw_config.get("access") or "").strip()
                or str(raw_config.get("refresh") or "").strip()
            ):
                has_oauth = True
                providers.append(provider)
                email = str(raw_config.get("email") or "").strip()
                if "@" not in email:
                    email = _read_jwt_email(raw_config.get("id_token")) or _read_jwt_email(
                        raw_config.get("access")
                    )
                if "@" in email and email not in emails:
                    emails.append(email)
                if account_id := str(raw_config.get("accountId") or "").strip():
                    canonical[provider] = {"type": "oauth", "accountId": account_id}
                    orgs.append(f"{provider}:{account_id}")
                elif "@" in email:
                    canonical[provider] = {"type": "oauth", "email": email.lower()}
                    orgs.append(f"{provider}:{email.lower()}")
                else:
                    durable = {
                        str(k): v
                        for k, v in raw_config.items()
                        if str(k) not in _VOLATILE_PI_KEYS and v not in ("", None)
                    }
                    canonical[provider] = (
                        durable
                        if any(k != "type" for k in durable)
                        else {
                            "type": "oauth",
                            "access": str(raw_config.get("access") or "").strip(),
                        }
                    )
            elif cred_type == "api_key" and (clean_key := str(raw_config.get("key") or "").strip()):
                has_file_key = True
                providers.append(provider)
                canonical[provider] = {"type": "api_key", "key": clean_key}
            elif cred_type not in ("oauth", "api_key") and any(
                bool(v) for k, v in raw_config.items() if str(k) != "type"
            ):
                has_file_key = True
                providers.append(provider)
                canonical[provider] = {str(k): v for k, v in raw_config.items()}
    has_api_key = has_file_key or has_ambient
    signed_in = has_oauth or has_api_key
    summary = emails[0] if len(emails) == 1 and len(providers) == 1 else ", ".join(providers[:3])
    digest = sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest() if canonical else ""
    return ProfileDirectoryInspection(
        signed_in,
        has_oauth,
        has_api_key,
        summary if signed_in else "",
        digest,
        "",
        ",".join(orgs) or digest,
    )


def _resolve_primary_home(
    real_home: Path, profiles_root: Path, *, harness: str, persist: bool = False
) -> Path:
    resolved_home = real_home.expanduser().resolve()
    with suppress(OSError):
        if profiles_root.expanduser().resolve().is_relative_to(resolved_home):
            return resolved_home
    marker = profiles_root / ".primary-home"
    with suppress(OSError):
        if (
            marker.is_file()
            and (recorded := marker.read_text(encoding="utf-8", errors="replace").strip())
            and (recorded_path := Path(recorded).expanduser()).is_dir()
        ):
            return recorded_path.resolve()
    inferred: Path | None = None
    if (profiles_dir := profiles_root / "profiles").is_dir() and harness in (
        "antigravity",
        "codex",
    ):
        with suppress(OSError):
            for entry_dir in sorted(profiles_dir.iterdir()):
                if not entry_dir.is_dir() or is_link_or_junction(entry_dir):
                    continue
                for sub in _SHARED_LAYOUT[harness][0]:
                    link_path = entry_dir / sub
                    if is_link_or_junction(link_path) and link_path.is_dir():
                        target = link_path.resolve()
                        if (
                            harness == "antigravity"
                            and target.parent.name == "antigravity-cli"
                            and target.parent.parent.name == ".gemini"
                        ):
                            inferred = target.parent.parent.parent.resolve()
                            break
                        if harness == "codex" and target.parent.name == ".codex":
                            inferred = target.parent.parent.resolve()
                            break
                if inferred:
                    break
    owner = inferred or resolved_home
    if persist:
        with suppress(OSError):
            profiles_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(marker, f"{owner}\n")
    return owner


def _find_sibling_shared_subdir(profiles_dir: Path, subdir: str) -> Path | None:
    if profiles_dir.is_dir():
        with suppress(OSError):
            for sibling in sorted(profiles_dir.iterdir()):
                if (
                    sibling.is_dir()
                    and not is_link_or_junction(sibling)
                    and is_link_or_junction(cand := sibling / subdir)
                    and cand.is_dir()
                ):
                    return cand.resolve()
    return None


def _agy_wrapper_path(profile_id: str, *, resolved_home: Path, persist: bool = False) -> Path:
    profiles_root = harness_profiles_root("antigravity", home=resolved_home)
    if (
        _resolve_primary_home(resolved_home, profiles_root, harness="antigravity", persist=persist)
        == resolved_home
    ):
        return (profiles_root / "homes" / profile_id).resolve()
    tag = hashlib.sha256(str(resolved_home).encode()).hexdigest()[:12]
    return (profiles_root / "homes" / f"alt-{tag}" / profile_id).resolve()


def _link_entry(target: Path, source: Path) -> None:
    with suppress(OSError):
        if source.is_dir():
            link_directory(target, source, replace_stale=True)
        elif source.is_file() or source.is_symlink():
            link_or_copy_shared_file(target, source)


def _sync_sanitized_json(
    target: Path, source: Path, *, drop_agy_gemini: bool = False, drop_claude_secrets: bool = False
) -> None:
    if not (parsed := read_json_object(source)):
        with suppress(OSError):
            target.unlink(missing_ok=True)
        return
    if drop_agy_gemini:
        sanitized = {
            k: v
            for k, v in parsed.items()
            if not (k == "modelProvider" and str(v).strip().lower() == "gemini")
        }
    elif drop_claude_secrets:
        sanitized = {k: v for k, v in parsed.items() if k not in _CLAUDE_SECRET_SETTINGS}
        if isinstance(raw_env := sanitized.get("env"), Mapping):
            cleaned_env = {
                str(k): v for k, v in raw_env.items() if str(k) not in CLAUDE_SECRET_ENV_KEYS
            }
            if cleaned_env:
                sanitized["env"] = cleaned_env
            else:
                sanitized.pop("env", None)
    else:
        sanitized = dict(parsed)
    formatted = json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n"
    with suppress(OSError):
        if (
            not target.is_file()
            or target.is_symlink()
            or target.read_text(encoding="utf-8") != formatted
        ):
            write_private_text(target, formatted)


def _sync_codex_toml(target: Path, source: Path) -> None:
    if not source.is_file():
        with suppress(OSError):
            target.unlink(missing_ok=True)
        return
    with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
        raw = source.read_text(encoding="utf-8")
        if tomllib.loads(raw).get("cli_auth_credentials_store") in ("keyring", "auto"):
            rewritten = re.sub(
                r'(?m)^(\s*cli_auth_credentials_store\s*=\s*)["\'](?:keyring|auto)["\']',
                r'\1"file"',
                raw,
            )
            if (
                not target.is_file()
                or target.is_symlink()
                or target.read_text(encoding="utf-8") != rewritten
            ):
                write_private_text(target, rewritten)
            return
    with suppress(OSError):
        link_or_copy_shared_file(target, source)


def _unlink_direct_links(directory: Path) -> None:
    if is_link_or_junction(directory):
        unlink_link_or_junction(directory)
    elif directory.exists():
        with suppress(OSError):
            for child in list(directory.iterdir()):
                if is_link_or_junction(child):
                    unlink_link_or_junction(child)


def _remove_agy_wrapper_home(profile_id: str, *, home: Path | None = None) -> None:
    homes_root = harness_profiles_root("antigravity", home=home) / "homes"
    remove_isolated_agy_home(homes_root / profile_id)
    if homes_root.is_dir():
        with suppress(OSError):
            for alt_root in sorted(homes_root.glob("alt-*")):
                if alt_root.is_dir() and not is_link_or_junction(alt_root):
                    remove_isolated_agy_home(alt_root / profile_id)
                    with suppress(OSError):
                        if not any(alt_root.iterdir()):
                            alt_root.rmdir()
