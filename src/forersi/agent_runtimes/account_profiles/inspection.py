# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fast (`<3ms`) local CLI binary and credential inspection across Antigravity, Codex, Claude, and Pi."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.installation import find_installed_cli, resolve_cli_executable
from forersi.agent_runtimes.isolation import (
    CLAUDE_SECRET_ENV_KEYS,
    PI_AMBIENT_KEY_ENV_VARS,
)
from forersi.config import user_state_dir
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "AGY_FILE_TOKEN_FILENAME",
    "AGY_FORCE_FILE_TOKEN_ENV",
    "AGY_UNIFIED_TOKEN_FILENAME",
    "AUTH_PROBE_CACHE_FILENAME",
    "CLAUDE_CLOUD_FLAGS",
    "CLAUDE_GATEWAY_VARS",
    "CLAUDE_SECRET_ENV_KEYS",
    "HARNESS_DIR_ENV_VAR",
    "ISOLATED_PROFILE_HARNESSES",
    "PI_AMBIENT_KEY_ENV_VARS",
    "SIGNED_OUT_PROFILE_ID",
    "LocalHarnessAccountSnapshot",
    "adapt_pi_google_model_provider",
    "agy_profile_credential_paths",
    "claude_account_file_for_dir",
    "compute_agy_oauth_digest",
    "configured_pi_providers",
    "default_harness_config_dir",
    "find_claude_cli",
    "find_pi_cli",
    "has_local_pi_credentials",
    "infer_harnesses_from_quota_text",
    "inspect_profile_directory",
    "parse_agy_oauth_token_dict",
    "parse_agy_oauth_token_file",
    "profile_config",
    "read_desktop_agy_oauth_payload",
    "resolve_harness_cli_installed",
    "resolve_host_home",
    "state_root_for_home",
]

AUTH_PROBE_CACHE_FILENAME = "auth_probe_cache.json"
AGY_FORCE_FILE_TOKEN_ENV = "AGY_CLI_FORCE_FILE_TOKEN_STORAGE"
AGY_FILE_TOKEN_FILENAME = "antigravity-oauth-token"
AGY_UNIFIED_TOKEN_FILENAME = "antigravity-oauth-token-unified"
AGY_KEYCHAIN_SERVICE = "gemini"
AGY_KEYCHAIN_UNIFIED_ACCOUNT = "antigravity-unified"
GO_KEYRING_BASE64_PREFIX = "go-keyring-base64:"
_DESKTOP_AGY_KEYCHAIN_TTL_SECONDS = 1.5
_DESKTOP_AGY_KEYCHAIN_CACHE: tuple[float, tuple[bytes, dict[str, object]] | None] | None = None
SIGNED_OUT_PROFILE_ID = "none"
ISOLATED_PROFILE_HARNESSES: frozenset[str] = frozenset({"antigravity", "codex", "claude", "pi"})
HARNESS_DIR_ENV_VAR: dict[str, str] = {
    "codex": "CODEX_HOME",
    "claude": "CLAUDE_CONFIG_DIR",
    "pi": "PI_CODING_AGENT_DIR",
}
HARNESS_SUBPATHS: dict[str, tuple[str, ...]] = {
    "antigravity": (".gemini", "antigravity-cli"),
    "codex": (".codex",),
    "claude": (".claude",),
    "pi": (".pi", "agent"),
}
PI_ENV_KEY_TO_PROVIDER: dict[str, str] = {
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
VOLATILE_PI_OAUTH_KEYS: frozenset[str] = frozenset(
    {
        "access",
        "expires",
        "dpopNonce",
        "availableModelIds",
        "availableClassifierModelIds",
    }
)
CLAUDE_GATEWAY_VARS = ("FORERSI_CLAUDE_EXECUTABLE", "ANTHROPIC_BASE_URL", *CLAUDE_SECRET_ENV_KEYS)
CLAUDE_CLOUD_FLAGS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
EMAIL_TOKEN_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AGY_CLI_OAUTH_EMAIL_RE = re.compile(
    r"(?:applyAuthResult:\s*email=|authenticated successfully as\s+)"
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


@dataclass(frozen=True, slots=True)
class LocalHarnessAccountSnapshot:
    """Fast local CLI installation and active-profile credential state for one agent backend."""

    harness: str
    cli_installed: bool
    signed_in: bool
    has_oauth: bool
    has_api_key: bool
    identity: str
    active_profile_id: str = "default"


@dataclass(frozen=True, slots=True)
class ProfileDirectoryInspection:
    """Credential presence, human label, and rotation-invariant account digest for one directory."""

    signed_in: bool
    has_oauth: bool
    has_api_key: bool
    identity: str
    fingerprint: str
    quota_account_seed: str


def resolve_host_home(home: Path | None = None) -> Path:
    """Resolve the baseline host home directory, unwrapping isolated `FORERSI_HOST_HOME` panes."""
    if home is not None:
        return home.expanduser()
    candidate = Path.home().expanduser()
    if host_home := os.environ.get("FORERSI_HOST_HOME", "").strip():
        host_path = Path(host_home).expanduser()
        profile_roots = [
            user_state_dir() / "account_profiles",
            host_path / ".local" / "state" / "forersi" / "account_profiles",
        ]
        if os.name == "nt":
            profile_roots.append(host_path / "AppData" / "Local" / "forersi" / "account_profiles")
        with suppress(OSError):
            resolved_candidate = candidate.resolve()
            for root in profile_roots:
                with suppress(OSError):
                    if resolved_candidate.is_relative_to(root.resolve()):
                        return host_path
    return candidate


def state_root_for_home(home: Path | None = None) -> Path:
    """Return `<user_state_dir>` for the active host home, or `home`'s isolated state directory."""
    if home is None:
        return user_state_dir()
    resolved_home = resolve_host_home(home)
    host_home = resolve_host_home(None)
    same_as_host = resolved_home == host_home
    if not same_as_host:
        with suppress(OSError):
            same_as_host = resolved_home.resolve() == host_home.resolve()
    if same_as_host:
        return user_state_dir()
    if os.name == "nt":
        return resolved_home / "AppData" / "Local" / "forersi"
    return resolved_home / ".local" / "state" / "forersi"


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
    if (env_var := HARNESS_DIR_ENV_VAR.get(normalized)) is not None and (
        env_value := environ.get(env_var, "").strip()
    ):
        env_path = Path(env_value).expanduser()
        with suppress(OSError):
            resolved_env = env_path.resolve()
            profiles_root = (state_root_for_home(home) / "account_profiles").resolve()
            # Launch and credential checks may already have resolved the host home.
            # Only an alternate home confines the caller to paths beneath that home.
            if not resolved_env.is_relative_to(profiles_root) and (
                home is None
                or resolved_home == resolve_host_home()
                or resolved_env.is_relative_to(resolved_home.resolve())
            ):
                return env_path
    return resolved_home.joinpath(*HARNESS_SUBPATHS[normalized])


def _find_cli_in_env(
    binary_name: str,
    fallback: Path,
    *,
    env: Mapping[str, str] | None,
) -> Path | None:
    """Locate `binary_name` honoring explicit `env['PATH']` when provided, else `find_installed_cli`."""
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
    home: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Locate the `claude` executable, honoring `$FORERSI_CLAUDE_EXECUTABLE` when configured."""
    environ = os.environ if env is None else env
    if launcher := environ.get("FORERSI_CLAUDE_EXECUTABLE", "").strip():
        return resolve_cli_executable(os.path.expanduser(launcher))
    resolved_home = resolve_host_home(home)
    return _find_cli_in_env(
        "claude",
        resolved_home / ".local/bin" / ("claude.exe" if os.name == "nt" else "claude"),
        env=env,
    )


def find_pi_cli(
    home: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Locate the `pi` executable without reading credential files."""
    return _find_cli_in_env(
        "pi",
        default_harness_config_dir("pi", home=home, env=env)
        / "bin"
        / ("pi.cmd" if os.name == "nt" else "pi"),
        env=env,
    )


def resolve_harness_cli_installed(
    harness_key: str,
    *,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether the native CLI executable for `harness_key` is installed locally."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    if normalized == "antigravity":
        from forersi.agent_runtimes.antigravity.auth_gate import default_agy_installed_path

        fallback = resolved_home / ".local/bin" / ("agy.cmd" if os.name == "nt" else "agy")
        target = default_agy_installed_path() if home is None and env is None else fallback
        return _find_cli_in_env("agy", target, env=env) is not None
    if normalized == "codex":
        fallback = resolved_home / ".local/bin" / ("codex.exe" if os.name == "nt" else "codex")
        if env is not None:
            install_dir = env.get("CODEX_INSTALL_DIR", "").strip()
            codex_fallback = (
                Path(install_dir).expanduser() / ("codex.exe" if os.name == "nt" else "codex")
                if install_dir
                else fallback
            )
            return _find_cli_in_env("codex", codex_fallback, env=env) is not None
        if home is None or os.environ.get("CODEX_INSTALL_DIR"):
            from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

            return CodexAgentRuntime.find_executable() is not None
        return find_installed_cli("codex", fallback) is not None
    if normalized == "claude":
        return find_claude_cli(home, env=env) is not None
    return find_pi_cli(home, env=env) is not None


def agy_profile_credential_paths(config_dir: Path, *, is_default: bool) -> tuple[Path, ...]:
    """Return CLI-only OAuth token file candidates for an Antigravity `config_dir`.

    Once `antigravity-oauth-token` exists on `default`, `agy` with
    `AGY_CLI_FORCE_FILE_TOKEN_STORAGE=true` reads only `antigravity-oauth-token`, so excluding
    `antigravity-oauth-token-unified` prevents Desktop `Antigravity.app` refreshes from busting
    CLI auth caches.
    """
    file_token = config_dir / AGY_FILE_TOKEN_FILENAME
    if is_default and not file_token.is_file():
        return (file_token, config_dir / AGY_UNIFIED_TOKEN_FILENAME)
    return (file_token,)


def parse_agy_oauth_token_dict(token_data: Mapping[str, object]) -> tuple[bool, str, str, str]:
    """Parse `(has_oauth, email, access_token, refresh_token)` from an Antigravity OAuth JSON mapping."""
    raw_nested = token_data.get("token")
    nested = raw_nested if isinstance(raw_nested, Mapping) else {}
    access_token = str(nested.get("access_token") or token_data.get("access_token") or "").strip()
    refresh_token = str(
        nested.get("refresh_token") or token_data.get("refresh_token") or ""
    ).strip()
    if not access_token and not refresh_token:
        return (False, "", "", "")
    email = ""
    for source in (token_data, nested):
        for key in ("id_token_email", "email", "user_email"):
            candidate = str(source.get(key) or "").strip()
            if "@" in candidate:
                email = candidate
                break
        if "@" in email:
            break
    if "@" not in email:
        email = read_jwt_email_claim(nested.get("id_token") or token_data.get("id_token"))
    return (True, email, access_token, refresh_token)


def parse_agy_oauth_token_file(token_path: Path) -> tuple[bool, str, str, str]:
    """Parse `(has_oauth, email, access_token, refresh_token)` from one Antigravity token JSON file."""
    if not token_path.is_file():
        return (False, "", "", "")
    return parse_agy_oauth_token_dict(read_json_object(token_path) or {})


def read_desktop_agy_oauth_payload(
    *,
    home: Path | None = None,
    use_cache: bool = True,
) -> tuple[bytes, dict[str, object]] | None:
    """Read Desktop `Antigravity.app`'s live unified OAuth JSON (`(raw_bytes, parsed_dict)`).

    On macOS host runs (`home` resolving to the OS user's real home outside test sandboxes),
    `Antigravity.app` writes account switches directly to the macOS Keychain item
    `(-s gemini, -a antigravity-unified)` with a `go-keyring-base64:` prefix while leaving on-disk
    `antigravity-oauth-token-unified` untouched. Queries Keychain first with a `1.5s` timeout and
    short in-memory TTL cache (`use_cache=False` forces a fresh read on explicit import/switch),
    falling back to `<default_dir>/antigravity-oauth-token-unified` when absent or on non-macOS /
    explicit sandbox `home` paths.
    """
    resolved_home = resolve_host_home(home)
    if (real_host_home := _resolve_live_macos_host_home(resolved_home)) is not None:
        keychain_payload = _read_macos_desktop_agy_keychain(
            real_host_home=real_host_home,
            use_cache=use_cache,
        )
        if keychain_payload is not None:
            return keychain_payload

    unified_path = (
        default_harness_config_dir("antigravity", home=resolved_home) / AGY_UNIFIED_TOKEN_FILENAME
    )
    if not unified_path.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        raw_bytes = unified_path.read_bytes()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict) and parse_agy_oauth_token_dict(parsed)[0]:
            normalized = raw_bytes if raw_bytes.endswith(b"\n") else (raw_bytes + b"\n")
            return (normalized, parsed)
    return None


def _resolve_live_macos_host_home(resolved_home: Path) -> Path | None:
    """Return the real macOS login user's home when `resolved_home` targets it outside sandboxes."""
    if sys.platform != "darwin":
        return None
    if (
        os.environ.get("FORERSI_SANDBOX_ID", "").strip()
        or os.environ.get("FORERSI_TEST_SANDBOX_ID", "").strip()
        or os.environ.get("FORERSI_VERIFY_LOCAL_ONLY", "").strip() == "1"
    ):
        return None
    import pwd

    with suppress(KeyError, OSError):
        real_user_home = Path(pwd.getpwuid(os.getuid()).pw_dir).expanduser().resolve()
        if resolved_home.expanduser().resolve() == real_user_home:
            return real_user_home
    return None


def _read_macos_desktop_agy_keychain(
    *,
    real_host_home: Path,
    use_cache: bool,
) -> tuple[bytes, dict[str, object]] | None:
    """Query macOS `login.keychain-db` (`-s gemini -a antigravity-unified`) under `real_host_home`."""
    global _DESKTOP_AGY_KEYCHAIN_CACHE
    now_mono = time.monotonic()
    if (
        use_cache
        and _DESKTOP_AGY_KEYCHAIN_CACHE is not None
        and (now_mono - _DESKTOP_AGY_KEYCHAIN_CACHE[0]) < _DESKTOP_AGY_KEYCHAIN_TTL_SECONDS
    ):
        return _DESKTOP_AGY_KEYCHAIN_CACHE[1]

    security_bin = "/usr/bin/security" if Path("/usr/bin/security").is_file() else "security"
    base_cmd = [
        security_bin,
        "find-generic-password",
        "-s",
        AGY_KEYCHAIN_SERVICE,
        "-a",
        AGY_KEYCHAIN_UNIFIED_ACCOUNT,
        "-w",
    ]
    commands: list[list[str]] = []
    for kc_name in ("login.keychain-db", "login.keychain"):
        kc_path = real_host_home / "Library" / "Keychains" / kc_name
        if kc_path.is_file():
            commands.append([*base_cmd, str(kc_path)])
            break
    commands.append(base_cmd)
    security_env = {**os.environ, "HOME": str(real_host_home)}

    payload: tuple[bytes, dict[str, object]] | None = None
    for cmd in commands:
        with suppress(OSError, subprocess.SubprocessError):
            result = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=security_env,
                timeout=1.5,
                check=False,
            )
            if result.returncode == 0 and (raw_secret := result.stdout.strip()):
                payload = _decode_agy_keychain_secret(raw_secret)
                if payload is not None:
                    break
    _DESKTOP_AGY_KEYCHAIN_CACHE = (now_mono, payload)
    return payload


def _decode_agy_keychain_secret(raw_secret: str) -> tuple[bytes, dict[str, object]] | None:
    """Decode `go-keyring-base64:<b64>`, plain JSON, or hex-encoded Keychain output into OAuth JSON."""
    candidate = raw_secret.strip()
    if (
        not candidate.startswith(("{", GO_KEYRING_BASE64_PREFIX))
        and len(candidate) % 2 == 0
        and all(ch in "0123456789abcdefABCDEF" for ch in candidate)
    ):
        with suppress(ValueError, UnicodeError):
            candidate = bytes.fromhex(candidate).decode("utf-8").strip()
    with suppress(ValueError, UnicodeError, json.JSONDecodeError):
        if candidate.startswith(GO_KEYRING_BASE64_PREFIX):
            encoded = candidate.removeprefix(GO_KEYRING_BASE64_PREFIX).strip()
            decoded_bytes = base64.b64decode(encoded + ("=" * (-len(encoded) % 4)))
        else:
            decoded_bytes = candidate.encode("utf-8")
        parsed = json.loads(decoded_bytes.decode("utf-8"))
        if isinstance(parsed, dict) and parse_agy_oauth_token_dict(parsed)[0]:
            normalized = decoded_bytes if decoded_bytes.endswith(b"\n") else (decoded_bytes + b"\n")
            return (normalized, parsed)
    return None


def compute_agy_oauth_digest(
    email: str,
    refresh_token: str,
    access_token: str,
) -> tuple[str, str]:
    """Compute `(fingerprint, quota_account_seed)` for a signed-in Antigravity OAuth account."""
    if "@" in email:
        seed = f"agy-oauth:{email.lower()}"
    elif refresh_token:
        seed = f"agy-oauth-rt:{refresh_token}"
    elif access_token:
        seed = f"agy-oauth-at:{access_token}"
    else:
        seed = "agy-oauth:verified"
    digest = sha256(seed.encode()).hexdigest()
    quota_seed = email.lower() if "@" in email else digest
    return (digest, quota_seed)


def inspect_profile_directory(
    harness_key: str,
    config_dir: Path,
    *,
    is_default: bool,
    home: Path | None = None,
    ambient_env: Mapping[str, str] | None = None,
) -> ProfileDirectoryInspection:
    """Inspect one profile directory (`default` or isolated) in `<2ms` without subprocesses."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = resolve_host_home(home)
    ambient = os.environ if ambient_env is None else ambient_env
    explicit_home = home is not None
    if normalized == "antigravity":
        return _inspect_agy_profile_directory(
            config_dir,
            is_default=is_default,
            resolved_home=resolved_home,
            explicit_home=explicit_home,
            ambient=ambient,
        )

    if normalized == "codex":
        auth_data = read_json_object(config_dir / "auth.json") or {}
        raw_tokens = auth_data.get("tokens")
        token_map = raw_tokens if isinstance(raw_tokens, Mapping) else {}
        has_oauth = str(auth_data.get("auth_mode") or "").strip().lower() == "chatgpt" or any(
            str(token_map.get(key) or "").strip()
            for key in ("access_token", "refresh_token", "id_token")
        )
        file_key = str(auth_data.get("OPENAI_API_KEY") or "").strip()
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
        email = read_jwt_email_claim(token_map.get("id_token")) if has_oauth else ""
        account_id = str(token_map.get("account_id") or "").strip()
        access_token = str(token_map.get("access_token") or "").strip()
        oauth_seed = (
            f"codex-oauth:{account_id}:{email.lower()}"
            if (account_id or email)
            else f"codex-oauth:{json.dumps(dict(token_map), sort_keys=True)}"
        )
        seed = oauth_seed if has_oauth else (f"codex-key:{file_key}" if file_key else "")
        identity = email if has_oauth else ("api-key" if file_key and not is_default else "")
        quota_seed = json.dumps([account_id or None, access_token]) if access_token else ""
        digest = sha256(seed.encode()).hexdigest() if seed else ""
        return ProfileDirectoryInspection(
            has_oauth or has_api_key, has_oauth, has_api_key, identity, digest, quota_seed
        )

    if normalized == "claude":
        account_file = claude_account_file_for_dir(
            resolved_home, profile_dir=config_dir, is_default=is_default
        )
        raw_account = (read_json_object(account_file) or {}).get("oauthAccount")
        oauth = raw_account if isinstance(raw_account, dict) else {}
        account_uuid = str(oauth.get("accountUuid") or "").strip()
        email = str(oauth.get("emailAddress") or "").strip()
        organization_uuid = oauth.get("organizationUuid")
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
                    for flag in CLAUDE_CLOUD_FLAGS
                )
            )
        )
        seed = (
            f"claude-oauth:{organization_uuid or ''}:{account_uuid or email.lower()}"
            if has_oauth
            else ""
        )
        uses_gateway = claude_dir_uses_gateway(
            config_dir,
            include_ambient=is_default,
            ambient_env=ambient,
        )
        quota_seed = (
            ""
            if not has_oauth or uses_gateway
            else json.dumps([organization_uuid, account_uuid or email])
        )
        digest = sha256(seed.encode()).hexdigest() if seed else ""
        return ProfileDirectoryInspection(
            has_oauth or has_api_key, has_oauth, has_api_key, email, digest, quota_seed
        )

    parsed = read_json_object(config_dir / "auth.json") or {}
    has_ambient_key = bool(
        is_default
        and (
            any(ambient.get(key, "").strip() for key in PI_AMBIENT_KEY_ENV_VARS)
            or ambient.get("PI_API_KEYS", "").strip()
        )
    )
    return inspect_pi_auth_credentials(parsed, has_ambient_api_key=has_ambient_key)


def _inspect_agy_profile_directory(
    config_dir: Path,
    *,
    is_default: bool,
    resolved_home: Path,
    explicit_home: bool,
    ambient: Mapping[str, str],
) -> ProfileDirectoryInspection:
    """Inspect CLI-only Antigravity (`agy`) credentials in `config_dir` without touching Desktop app state."""
    has_oauth = False
    email = ""
    access_token = ""
    refresh_token = ""
    for token_path in agy_profile_credential_paths(config_dir, is_default=is_default):
        cand_oauth, cand_email, cand_access, cand_refresh = parse_agy_oauth_token_file(token_path)
        if not cand_oauth:
            continue
        has_oauth = True
        email = cand_email
        access_token = cand_access
        refresh_token = cand_refresh
        break

    if has_oauth and "@" not in email:
        email = _read_agy_cli_dir_log_email(config_dir)

    if is_default and not has_oauth:
        state_dir = state_root_for_home(resolved_home if explicit_home else None)
        agy_stamp = read_json_object(state_dir / "agy_headless_auth.json") or {}
        probe_cache = read_json_object(state_dir / AUTH_PROBE_CACHE_FILENAME) or {}
        resolved_cfg = config_dir.expanduser()
        with suppress(OSError):
            resolved_cfg = resolved_cfg.resolve()
        norm_cfg = os.path.normcase(str(resolved_cfg))
        default_statuses = {
            entry.get("status")
            for key, entry in agy_stamp.items()
            if isinstance(entry, Mapping)
            and ("::" not in str(key) or str(key).endswith(f"::{norm_cfg}"))
        }
        has_probe_hit = any(_is_default_agy_probe_cache_key(str(key)) for key in probe_cache)
        if "unauthenticated" not in default_statuses and (
            "ok" in default_statuses or has_probe_hit
        ):
            has_oauth = True
            if "@" not in email:
                email = _read_agy_cli_dir_log_email(config_dir)

    has_api_key = bool(
        is_default
        and (
            str(ambient.get("AGY_ADC_AUTH") or "").strip().lower() == "true"
            or str(ambient.get("GEMINI_API_KEY") or "").strip()
            or str(ambient.get("GEMINI_API_KEYS") or "").strip()
        )
    )
    digest, quota_seed = (
        compute_agy_oauth_digest(email, refresh_token, access_token) if has_oauth else ("", "")
    )
    return ProfileDirectoryInspection(
        has_oauth or has_api_key,
        has_oauth,
        has_api_key,
        email if has_oauth else "",
        digest,
        quota_seed,
    )


def _is_default_agy_probe_cache_key(raw_key: str) -> bool:
    """Return `True` only for `agy:default:<exe>` or legacy un-namespaced `agy:<exe_path>` keys."""
    if not raw_key.startswith("agy:"):
        return False
    if raw_key.startswith("agy:default:"):
        return True
    rest = raw_key.removeprefix("agy:")
    if rest.startswith(("/", "\\")):
        return True
    return len(rest) >= 3 and rest[0].isalpha() and rest[1] == ":" and rest[2] in ("/", "\\")


def _read_agy_cli_dir_log_email(config_dir: Path) -> str:
    """Extract the most recent authenticated email from `config_dir`'s `agy` CLI log, if any."""
    candidates: list[tuple[int, Path]] = []
    with suppress(OSError):
        log_dir = config_dir / "log"
        rotated = (
            sorted(
                log_dir.glob("cli-*.log"),
                key=lambda item: item.stat().st_mtime_ns,
                reverse=True,
            )[:3]
            if log_dir.is_dir()
            else []
        )
        for entry in (config_dir / "cli.log", *rotated):
            if entry.is_file():
                candidates.append((entry.stat().st_mtime_ns, entry))
    for _, log_path in sorted(candidates, key=lambda pair: pair[0], reverse=True):
        try:
            excerpt = read_log_head_and_tail(log_path)
        except OSError:
            continue
        matches = list(AGY_CLI_OAUTH_EMAIL_RE.finditer(excerpt))
        logged_out = excerpt.rfind("You are not logged into Antigravity")
        if not matches:
            if logged_out >= 0:
                return ""
            continue
        return "" if logged_out > matches[-1].end() else matches[-1].group(1)
    pbtxt = config_dir / "antigravity_state.pbtxt"
    if pbtxt.is_file():
        with suppress(OSError):
            if match := EMAIL_TOKEN_RE.search(
                pbtxt.read_text(encoding="utf-8", errors="ignore")[:16384]
            ):
                return match.group(0)
    return ""


def has_local_pi_credentials(environment: Mapping[str, str], *, home: Path | None = None) -> bool:
    """Return `True` when `environment`'s `PI_CODING_AGENT_DIR/auth.json` or `default` key vars hold credentials."""
    default_dir = default_harness_config_dir("pi", home=home)
    effective_env = dict(environment) if "PATH" in environment else (os.environ | dict(environment))
    override = effective_env.get("PI_CODING_AGENT_DIR")
    profile_dir = Path(override).expanduser().absolute() if override else default_dir
    is_default = True
    with suppress(OSError):
        is_default = profile_dir.resolve() == default_dir.resolve()
    return inspect_profile_directory(
        "pi", profile_dir, is_default=is_default, home=home, ambient_env=effective_env
    ).signed_in


def profile_config(path: Path) -> dict[str, Any] | None:
    """Return `{}` only when `path` is genuinely absent (not a broken symlink); `None` on parse error."""
    try:
        profile = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None if path.is_symlink() else {}
    except (OSError, ValueError, RecursionError):
        return None
    return profile if isinstance(profile, dict) else None


def infer_harnesses_from_quota_text(
    text: str,
    *,
    fallback_harness: str,
    matched_harnesses: Sequence[str] = (),
    unhinted_active_harnesses: Sequence[str] = (),
) -> tuple[str, ...]:
    """Resolve canonical backend harness keys from provider CLI tokens and model-family prefixes."""
    ordered: list[str] = list(matched_harnesses)
    lowered = text.lower()
    lowered_without_pi_codex = lowered.replace("openai-codex", "")
    for token, canonical in (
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
    ):
        haystack = lowered_without_pi_codex if token == "codex" else lowered
        if token in haystack and canonical not in ordered:
            ordered.append(canonical)
    for harness_name in unhinted_active_harnesses:
        if harness_name not in ordered:
            ordered.append(harness_name)
    if not ordered:
        if any(prefix in lowered for prefix in ("gemini", "gemma")):
            ordered.append(
                fallback_harness if fallback_harness in ("antigravity", "pi") else "antigravity"
            )
        elif any(prefix in lowered for prefix in ("gpt-", "o3", "o4")):
            ordered.append(fallback_harness if fallback_harness in ("codex", "pi") else "codex")
        elif "claude-" in lowered:
            ordered.append(
                fallback_harness
                if fallback_harness in ("claude", "pi", "antigravity")
                else "claude"
            )
    if not ordered:
        ordered.append(fallback_harness)
    return tuple(ordered)


def read_log_head_and_tail(
    log_path: Path, *, head_bytes: int = 32768, tail_bytes: int = 65536
) -> str:
    """Read both startup header and recent tail slices so startup auth lines survive large logs."""
    with log_path.open("rb") as handle:
        if (size := handle.seek(0, os.SEEK_END)) <= head_bytes + tail_bytes:
            handle.seek(0, os.SEEK_SET)
            return handle.read().decode("utf-8", errors="ignore")
        handle.seek(0, os.SEEK_SET)
        header = handle.read(head_bytes).decode("utf-8", errors="ignore")
        handle.seek(max(head_bytes, size - tail_bytes), os.SEEK_SET)
        return f"{header}\n{handle.read().decode('utf-8', errors='ignore')}"


def claude_account_file_for_dir(home: Path, *, profile_dir: Path, is_default: bool) -> Path:
    """Resolve `.claude.json` for `profile_dir`, respecting Claude's `~/.claude.json` home file."""
    expanded = profile_dir.expanduser()
    candidate = expanded / ".claude.json"
    if not is_default or candidate.is_file():
        return candidate
    with suppress(OSError):
        if expanded.resolve() != (home / ".claude").resolve():
            return candidate
    return home / ".claude.json"


def claude_dir_uses_gateway(
    profile_dir: Path,
    *,
    include_ambient: bool = True,
    ambient_env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `profile_dir` routes Claude Code through an API helper or cloud gateway."""
    settings = profile_config(profile_dir / "settings.json")
    if settings is None or any(
        settings.get(key) for key in ("apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh")
    ):
        return True
    if not isinstance(configured := settings.get("env", {}), dict):
        return True
    ambient = os.environ if ambient_env is None else ambient_env
    environments = (ambient, configured) if include_ambient else (configured,)
    return any(
        any(str(env.get(key) or "").strip() for key in CLAUDE_GATEWAY_VARS)
        or any(
            str(env.get(key) or "").strip().lower() not in ("", "0", "false", "no", "off")
            for key in CLAUDE_CLOUD_FLAGS
        )
        for env in environments
    )


def inspect_pi_auth_credentials(
    parsed: Mapping[str, object],
    *,
    has_ambient_api_key: bool,
) -> ProfileDirectoryInspection:
    """Summarize Pi `auth.json` providers and compute an OAuth-refresh-invariant account digest.

    Pi OAuth providers (such as `google-gemini-cli`, `openai-codex`, and `github-copilot`) rewrite
    short-lived `access`, `expires`, and `dpopNonce` fields inside `auth.json` on routine token
    refreshes. Projecting each provider entry onto its durable account identifiers (`accountId`,
    decoded JWT email, or stable `refresh`/`dpopKey`/`clientId` fields) keeps `fingerprint` stable
    across hourly refreshes so `default` versus isolated `profiles/` deduplication never drifts.
    """
    has_oauth = False
    has_file_api_key = False
    providers: list[str] = []
    emails: list[str] = []
    canonical_entries: dict[str, object] = {}
    for raw_provider, raw_cred in sorted(parsed.items(), key=lambda item: str(item[0])):
        provider = str(raw_provider).strip()
        if not provider or not raw_cred:
            continue
        if isinstance(raw_cred, str):
            if clean_key := raw_cred.strip():
                has_file_api_key = True
                providers.append(provider)
                canonical_entries[provider] = {"type": "api_key", "key": clean_key}
            continue
        if not isinstance(raw_cred, Mapping):
            continue
        cred_type = str(raw_cred.get("type") or "").strip().lower()
        if cred_type == "oauth":
            access = str(raw_cred.get("access") or "").strip()
            refresh = str(raw_cred.get("refresh") or "").strip()
            if not access and not refresh:
                continue
            has_oauth = True
            providers.append(provider)
            email = str(raw_cred.get("email") or "").strip()
            if "@" not in email:
                email = read_jwt_email_claim(raw_cred.get("id_token")) or read_jwt_email_claim(
                    access
                )
            if "@" in email and email not in emails:
                emails.append(email)
            account_id = str(raw_cred.get("accountId") or "").strip()
            if account_id:
                canonical_entries[provider] = {"type": "oauth", "accountId": account_id}
            elif "@" in email:
                canonical_entries[provider] = {"type": "oauth", "email": email.lower()}
            else:
                durable = {
                    str(key): value
                    for key, value in raw_cred.items()
                    if str(key) not in VOLATILE_PI_OAUTH_KEYS and value not in ("", None)
                }
                if any(key != "type" for key in durable):
                    canonical_entries[provider] = durable
                else:
                    canonical_entries[provider] = {"type": "oauth", "access": access}
        elif cred_type == "api_key":
            if clean_key := str(raw_cred.get("key") or "").strip():
                has_file_api_key = True
                providers.append(provider)
                canonical_entries[provider] = {"type": "api_key", "key": clean_key}
        elif any(bool(value) for key, value in raw_cred.items() if str(key) != "type"):
            has_file_api_key = True
            providers.append(provider)
            canonical_entries[provider] = {str(key): value for key, value in raw_cred.items()}

    has_api_key = has_file_api_key or has_ambient_api_key
    signed_in = has_oauth or has_api_key
    summary = emails[0] if len(emails) == 1 and len(providers) == 1 else ", ".join(providers[:3])
    digest = (
        sha256(json.dumps(canonical_entries, sort_keys=True).encode()).hexdigest()
        if canonical_entries
        else ""
    )
    return ProfileDirectoryInspection(
        signed_in,
        has_oauth,
        has_api_key,
        summary if signed_in else "",
        digest,
        "",
    )


def configured_pi_providers(
    config_dir: Path,
    *,
    environment: Mapping[str, str] | None = None,
    include_ambient: bool = False,
) -> frozenset[str]:
    """Return lowercase Pi provider IDs with configured credentials in `config_dir` / `environment`."""
    found: set[str] = set()
    parsed = read_json_object(config_dir / "auth.json") or {}
    for raw_provider, raw_cred in parsed.items():
        provider = str(raw_provider).strip().lower()
        if not provider or not raw_cred:
            continue
        if isinstance(raw_cred, str):
            if raw_cred.strip():
                found.add(provider)
            continue
        if not isinstance(raw_cred, Mapping):
            continue
        cred_type = str(raw_cred.get("type") or "").strip().lower()
        if cred_type == "oauth":
            if (
                str(raw_cred.get("access") or "").strip()
                or str(raw_cred.get("refresh") or "").strip()
            ):
                found.add(provider)
        elif cred_type == "api_key":
            if str(raw_cred.get("key") or "").strip():
                found.add(provider)
        elif any(bool(value) for key, value in raw_cred.items() if str(key) != "type"):
            found.add(provider)

    env_source = environment if environment is not None else (os.environ if include_ambient else {})
    for env_key, provider_name in PI_ENV_KEY_TO_PROVIDER.items():
        if str(env_source.get(env_key) or "").strip():
            found.add(provider_name)
    return frozenset(found)


def adapt_pi_google_model_provider(
    model: str | None,
    *,
    config_dir: Path | None = None,
    environment: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> str | None:
    """Adapt explicit Pi Google provider prefixes between `google-gemini-cli/<slug>` and `google/<slug>`.

    Returns `None` unchanged when `model` is omitted so Pi uses its own native default model.
    When an explicit `google-gemini-cli/<slug>` or `google/<slug>` model is supplied and its
    provider lacks credentials while the sibling Google provider is configured, rewrites the
    provider prefix while preserving the exact model slug.
    """
    cleaned = model.strip() if model and model.strip() else None
    if cleaned is None or "/" not in cleaned:
        return cleaned
    provider_prefix, slug = cleaned.split("/", 1)
    provider_lower = provider_prefix.strip().lower()
    clean_slug = slug.strip()
    if not clean_slug or provider_lower not in ("google-gemini-cli", "google"):
        return cleaned

    if config_dir is not None:
        effective_dir = config_dir.expanduser()
    elif environment is not None and (
        raw_env_dir := str(environment.get("PI_CODING_AGENT_DIR") or "").strip()
    ):
        effective_dir = Path(raw_env_dir).expanduser()
    else:
        effective_dir = default_harness_config_dir("pi", home=home, env=environment)

    providers = configured_pi_providers(
        effective_dir,
        environment=environment,
        include_ambient=(environment is None),
    )
    if (
        provider_lower == "google-gemini-cli"
        and "google-gemini-cli" not in providers
        and "google" in providers
    ):
        return f"google/{clean_slug}"
    if (
        provider_lower == "google"
        and "google" not in providers
        and "google-gemini-cli" in providers
    ):
        return f"google-gemini-cli/{clean_slug}"
    return cleaned


def read_jwt_email_claim(raw_token: object) -> str:
    """Decode an `email` claim from an unencrypted JWT payload (`id_token` or `access`), if present."""
    parts = str(raw_token or "").strip().split(".")
    if len(parts) >= 2:
        with suppress(ValueError, UnicodeError):
            raw = base64.urlsafe_b64decode(parts[1] + ("=" * (-len(parts[1]) % 4))).decode()
            if isinstance(claims := json.loads(raw), Mapping):
                if "@" in (email := str(claims.get("email") or "").strip()):
                    return email
                profile_claim = claims.get("https://api.openai.com/profile")
                if isinstance(profile_claim, Mapping) and "@" in (
                    nested_email := str(profile_claim.get("email") or "").strip()
                ):
                    return nested_email
    return ""
