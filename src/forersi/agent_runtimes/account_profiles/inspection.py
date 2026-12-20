# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Fast (`<3ms`) local CLI binary and credential inspection across Antigravity, Codex, Claude, and Pi."""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.installation import find_installed_cli, resolve_cli_executable
from forersi.config import user_state_dir
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

__all__ = [
    "AUTH_PROBE_CACHE_FILENAME",
    "CLAUDE_SECRET_ENV_KEYS",
    "HARNESS_DIR_ENV_VAR",
    "ISOLATED_PROFILE_HARNESSES",
    "PI_AMBIENT_KEY_ENV_VARS",
    "SIGNED_OUT_PROFILE_ID",
    "LocalHarnessAccountSnapshot",
    "default_harness_config_dir",
    "find_claude_cli",
    "find_pi_cli",
    "has_local_pi_credentials",
    "infer_harnesses_from_quota_text",
    "inspect_antigravity_account",
    "inspect_profile_directory",
    "profile_config",
    "read_agy_account_email",
    "read_json_dict",
    "resolve_harness_cli_installed",
]

AUTH_PROBE_CACHE_FILENAME = "auth_probe_cache.json"
SIGNED_OUT_PROFILE_ID = "none"
ISOLATED_PROFILE_HARNESSES: frozenset[str] = frozenset({"codex", "claude", "pi"})
HARNESS_DIR_ENV_VAR: dict[str, str] = {
    "codex": "CODEX_HOME",
    "claude": "CLAUDE_CONFIG_DIR",
    "pi": "PI_CODING_AGENT_DIR",
}
HARNESS_SUBPATHS: dict[str, tuple[str, ...]] = {
    "codex": (".codex",),
    "claude": (".claude",),
    "pi": (".pi", "agent"),
}
PI_PROVIDER_PREFIXES = (
    "OPENAI",
    "ANTHROPIC",
    "GEMINI",
    "GOOGLE",
    "OPENROUTER",
    "XAI",
    "MISTRAL",
    "GROQ",
    "DEEPSEEK",
    "MOONSHOT",
)
PI_AMBIENT_KEY_ENV_VARS: tuple[str, ...] = tuple(f"{name}_API_KEY" for name in PI_PROVIDER_PREFIXES)
CLAUDE_SECRET_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_OAUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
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


def default_harness_config_dir(harness_key: str, *, home: Path | None = None) -> Path:
    """Return the baseline host configuration directory for `harness_key` without profile overrides."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = (home or Path.home()).expanduser()
    if (env_var := HARNESS_DIR_ENV_VAR.get(normalized)) is None:
        return resolved_home / ".gemini"
    if env_value := os.environ.get(env_var, "").strip():
        env_path = Path(env_value).expanduser()
        with suppress(OSError):
            resolved_env = env_path.resolve()
            profiles_root = (user_state_dir() / "account_profiles").resolve()
            if not resolved_env.is_relative_to(profiles_root) and (
                home is None or resolved_env.is_relative_to(resolved_home.resolve())
            ):
                return env_path
    return resolved_home.joinpath(*HARNESS_SUBPATHS[normalized])


def find_claude_cli(home: Path | None = None) -> Path | None:
    """Locate the `claude` executable, honoring `$FORERSI_CLAUDE_EXECUTABLE` when configured."""
    if launcher := os.environ.get("FORERSI_CLAUDE_EXECUTABLE", "").strip():
        return resolve_cli_executable(os.path.expanduser(launcher))
    resolved_home = (home or Path.home()).expanduser()
    return find_installed_cli(
        "claude", resolved_home / ".local/bin" / ("claude.exe" if os.name == "nt" else "claude")
    )


def find_pi_cli(home: Path | None = None) -> Path | None:
    """Locate the `pi` executable without reading credential files."""
    return find_installed_cli(
        "pi",
        default_harness_config_dir("pi", home=home)
        / "bin"
        / ("pi.cmd" if os.name == "nt" else "pi"),
    )


def resolve_harness_cli_installed(harness_key: str, *, home: Path | None = None) -> bool:
    """Return whether the native CLI executable for `harness_key` is installed locally."""
    normalized = normalize_budget_harness_key(harness_key)
    resolved_home = (home or Path.home()).expanduser()
    if normalized == "antigravity":
        from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

        fallback = resolved_home / ".local/bin" / ("agy.cmd" if os.name == "nt" else "agy")
        target = AntigravityAgentRuntime.default_installed_path() if home is None else fallback
        return find_installed_cli("agy", target) is not None
    if normalized == "codex":
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        if home is None or os.environ.get("CODEX_INSTALL_DIR"):
            return CodexAgentRuntime.find_executable() is not None
        return (
            find_installed_cli(
                "codex",
                resolved_home / ".local/bin" / ("codex.exe" if os.name == "nt" else "codex"),
            )
            is not None
        )
    return (find_claude_cli(home) if normalized == "claude" else find_pi_cli(home)) is not None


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
    resolved_home = (home or Path.home()).expanduser()
    ambient = os.environ if ambient_env is None else ambient_env

    if normalized == "codex":
        auth_data = read_json_dict(config_dir / "auth.json")
        raw_tokens = auth_data.get("tokens")
        token_map = raw_tokens if isinstance(raw_tokens, Mapping) else {}
        has_oauth = str(auth_data.get("auth_mode") or "").strip().lower() == "chatgpt" or any(
            str(token_map.get(key) or "").strip()
            for key in ("access_token", "refresh_token", "id_token")
        )
        file_key = str(auth_data.get("OPENAI_API_KEY") or "").strip()
        has_api_key = bool(file_key or (is_default and ambient.get("OPENAI_API_KEY", "").strip()))
        email = read_codex_account_email(token_map) if has_oauth else ""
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
        raw_account = read_json_dict(account_file).get("oauthAccount")
        oauth = raw_account if isinstance(raw_account, dict) else {}
        account_uuid = str(oauth.get("accountUuid") or "").strip()
        email = str(oauth.get("emailAddress") or "").strip()
        organization_uuid = oauth.get("organizationUuid")
        has_oauth = bool(account_uuid or email)
        has_api_key = bool(is_default and ambient.get("ANTHROPIC_API_KEY"))
        seed = (
            f"claude-oauth:{organization_uuid or ''}:{account_uuid or email.lower()}"
            if has_oauth
            else ""
        )
        uses_gateway = claude_dir_uses_gateway(config_dir, include_ambient=is_default)
        quota_seed = (
            ""
            if not has_oauth or uses_gateway
            else json.dumps([organization_uuid, account_uuid or email])
        )
        digest = sha256(seed.encode()).hexdigest() if seed else ""
        return ProfileDirectoryInspection(
            has_oauth or has_api_key, has_oauth, has_api_key, email, digest, quota_seed
        )

    parsed = read_json_dict(config_dir / "auth.json")
    has_file = any(
        (isinstance(val, str) and bool(val.strip()))
        or (isinstance(val, Mapping) and any(val.values()))
        for val in parsed.values()
    )
    has_api_key = bool(
        is_default and any(ambient.get(key, "").strip() for key in PI_AMBIENT_KEY_ENV_VARS)
    )
    summary = ", ".join(
        [str(key).strip() for key, val in parsed.items() if str(key).strip() and bool(val)][:3]
    )
    signed_in = has_file or has_api_key
    digest = sha256(json.dumps(parsed, sort_keys=True).encode()).hexdigest() if has_file else ""
    return ProfileDirectoryInspection(
        signed_in, bool(summary), has_api_key, summary if signed_in else "", digest, ""
    )


def inspect_antigravity_account(
    *, home: Path | None = None, state_directory: Path
) -> tuple[LocalHarnessAccountSnapshot, str]:
    """Inspect single-instance native Antigravity (`agy`) login and return `(snapshot, quota_seed)`."""
    resolved_home = (home or Path.home()).expanduser()
    cli_installed = resolve_harness_cli_installed("antigravity", home=home)
    agy_email = read_agy_account_email(resolved_home)
    agy_stamp = read_json_dict(state_directory / "agy_headless_auth.json")
    probe_cache = read_json_dict(state_directory / AUTH_PROBE_CACHE_FILENAME)
    statuses = {entry.get("status") for entry in agy_stamp.values() if isinstance(entry, Mapping)}
    state_files = (
        resolved_home / ".gemini/jetski-standalone-oauth-token-unified",
        resolved_home / ".gemini/antigravity-cli/antigravity_state.pbtxt",
        resolved_home / ".gemini/antigravity/antigravity_state.pbtxt",
    )
    has_oauth = "unauthenticated" not in statuses and (
        "ok" in statuses
        or any(str(key).startswith("agy:") for key in probe_cache)
        or bool(agy_email)
        or any(path.is_file() for path in state_files)
    )
    has_api_key = bool(
        os.environ.get("AGY_ADC_AUTH", "").lower() == "true" or os.environ.get("GEMINI_API_KEY")
    )
    quota_seed = agy_email.strip() if (cli_installed and has_oauth) else ""
    if cli_installed and has_oauth and not quota_seed:
        for path in state_files:
            if path.is_file():
                with suppress(OSError):
                    quota_seed = sha256(path.read_bytes()).hexdigest()
                break
    signed_in = cli_installed and (has_oauth or has_api_key)
    identity = agy_email if has_oauth else ""
    return LocalHarnessAccountSnapshot(
        "antigravity", cli_installed, signed_in, has_oauth, has_api_key, identity
    ), quota_seed


def read_agy_account_email(home: Path) -> str:
    """Extract the active Google Antigravity (`agy`) signed-in email in `<1ms` without subprocesses."""
    jetski_path = home / ".gemini/jetski-standalone-oauth-token-unified"
    jetski_mtime, jetski_email = -1, ""
    if jetski_path.is_file():
        with suppress(OSError):
            jetski_mtime = jetski_path.stat().st_mtime_ns
        jetski_data = read_json_dict(jetski_path)
        for key in ("id_token_email", "email", "user_email"):
            if "@" in (candidate := str(jetski_data.get(key) or "").strip()):
                jetski_email = candidate
                break
    for log_path in collect_agy_cli_logs(home):
        try:
            if jetski_email and jetski_mtime > log_path.stat().st_mtime_ns:
                return jetski_email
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
    if jetski_email:
        return jetski_email
    for subdir in ("antigravity-cli", "antigravity"):
        pbtxt = home / ".gemini" / subdir / "antigravity_state.pbtxt"
        if pbtxt.is_file():
            with suppress(OSError):
                if match := EMAIL_TOKEN_RE.search(
                    pbtxt.read_text(encoding="utf-8", errors="ignore")[:16384]
                ):
                    return match.group(0)
    return ""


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


def collect_agy_cli_logs(home: Path) -> list[Path]:
    """Return the most recent Antigravity CLI log files across `antigravity-cli` and `antigravity`."""
    found: dict[Path, tuple[int, Path]] = {}
    for store_name in ("antigravity-cli", "antigravity"):
        store_dir = home / ".gemini" / store_name
        with suppress(OSError):
            log_dir = store_dir / "log"
            rotated = (
                sorted(
                    log_dir.glob("cli-*.log"),
                    key=lambda item: item.stat().st_mtime_ns,
                    reverse=True,
                )[:3]
                if log_dir.is_dir()
                else []
            )
            for entry in (store_dir / "cli.log", *rotated):
                if entry.is_file():
                    found.setdefault(entry.resolve(), (entry.stat().st_mtime_ns, entry))
    return [path for _, path in sorted(found.values(), key=lambda pair: pair[0], reverse=True)[:5]]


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


def claude_dir_uses_gateway(profile_dir: Path, *, include_ambient: bool = True) -> bool:
    """Return whether `profile_dir` routes Claude Code through an API helper or cloud gateway."""
    settings = profile_config(profile_dir / "settings.json")
    if settings is None or any(
        settings.get(key) for key in ("apiKeyHelper", "awsAuthRefresh", "gcpAuthRefresh")
    ):
        return True
    if not isinstance(configured := settings.get("env", {}), dict):
        return True
    environments = (os.environ, configured) if include_ambient else (configured,)
    return any(
        any(str(env.get(key) or "").strip() for key in CLAUDE_GATEWAY_VARS)
        or any(
            str(env.get(key) or "").strip().lower() not in ("", "0", "false", "no", "off")
            for key in CLAUDE_CLOUD_FLAGS
        )
        for env in environments
    )


def read_codex_account_email(token_map: Mapping[str, object]) -> str:
    """Decode optional `email` claim from Codex `auth.json` OAuth `id_token` JWT payload."""
    parts = str(token_map.get("id_token") or "").strip().split(".")
    if len(parts) >= 2:
        with suppress(ValueError, UnicodeError):
            raw = base64.urlsafe_b64decode(parts[1] + ("=" * (-len(parts[1]) % 4))).decode()
            if isinstance(claims := json.loads(raw), Mapping) and "@" in (
                email := str(claims.get("email") or "").strip()
            ):
                return email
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
    for token, canonical in (
        ("antigravity", "antigravity"),
        ("agy/", "antigravity"),
        (" agy ", "antigravity"),
        ("codex", "codex"),
        ("chatgpt", "codex"),
        ("claude code", "claude"),
        ("claude_code", "claude"),
        ("anthropic", "claude"),
        ("claude/", "claude"),
        ("pi/", "pi"),
        ("pi agent", "pi"),
    ):
        if token in lowered and canonical not in ordered:
            ordered.append(canonical)
    for harness_name in unhinted_active_harnesses:
        if harness_name not in ordered:
            ordered.append(harness_name)
    if not ordered:
        if any(prefix in lowered for prefix in ("gemini", "claude-sonnet-5", "claude-opus-5")):
            ordered.append("antigravity")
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


def read_json_dict(path: Path) -> dict[str, object]:
    """Read `path` as a JSON dictionary, returning `{}` when absent or malformed."""
    if path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if isinstance(parsed := json.loads(path.read_text(encoding="utf-8")), dict):
                return parsed
    return {}
