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
    "adapt_pi_google_model_provider",
    "agy_desktop_state_dirs",
    "agy_oauth_state_paths",
    "configured_pi_providers",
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
        from forersi.agent_runtimes.antigravity.auth_gate import default_agy_installed_path

        fallback = resolved_home / ".local/bin" / ("agy.cmd" if os.name == "nt" else "agy")
        target = default_agy_installed_path() if home is None else fallback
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
    has_ambient_key = bool(
        is_default and any(ambient.get(key, "").strip() for key in PI_AMBIENT_KEY_ENV_VARS)
    )
    return inspect_pi_auth_credentials(parsed, has_ambient_api_key=has_ambient_key)


def agy_desktop_state_dirs(home: Path | None = None) -> tuple[Path, ...]:
    """Return Antigravity Desktop `userData` directories across macOS, Linux, and Windows.

    When an explicit `home` directory is supplied (such as isolated test sandboxes), restricts
    resolution strictly beneath `home` so ambient host `XDG_CONFIG_HOME` / `APPDATA` paths never
    leak into synthetic homes.
    """
    resolved_home = (home or Path.home()).expanduser()
    candidates: list[Path] = []
    if home is None:
        if xdg_cfg := os.environ.get("XDG_CONFIG_HOME", "").strip():
            candidates.append(Path(xdg_cfg).expanduser() / "Antigravity")
        if appdata := os.environ.get("APPDATA", "").strip():
            candidates.append(Path(appdata).expanduser() / "Antigravity")
    candidates.extend(
        (
            resolved_home / "Library/Application Support/Antigravity",
            resolved_home / ".config/Antigravity",
            resolved_home / "AppData/Roaming/Antigravity",
        )
    )
    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            deduped.append(candidate)
    return tuple(deduped)


def agy_oauth_state_paths(home: Path | None = None) -> tuple[Path, ...]:
    """Return watched local Antigravity CLI and Desktop OAuth state files."""
    resolved_home = (home or Path.home()).expanduser()
    gemini_dir = resolved_home / ".gemini"
    agy_cli_dir = gemini_dir / "antigravity-cli"
    agy_dir = gemini_dir / "antigravity"
    desktop_files = [
        path
        for desktop_dir in agy_desktop_state_dirs(home)
        for path in (desktop_dir / "app_storage.json", desktop_dir / "credential-user-scope")
    ]
    return (
        agy_cli_dir / "settings.json",
        agy_cli_dir / "antigravity-oauth-token-unified",
        agy_cli_dir / "antigravity_state.pbtxt",
        agy_cli_dir / "jetski_state.pbtxt",
        agy_dir / "antigravity-oauth-token-unified",
        agy_dir / "antigravity_state.pbtxt",
        agy_dir / "agy_accounts_ledger.json",
        gemini_dir / "jetski-standalone-oauth-token-unified",
        *desktop_files,
    )


def inspect_antigravity_account(
    *, home: Path | None = None, state_directory: Path
) -> tuple[LocalHarnessAccountSnapshot, str]:
    """Inspect single-instance native Antigravity (`agy`) login and return `(snapshot, quota_seed)`."""
    resolved_home = (home or Path.home()).expanduser()
    cli_installed = resolve_harness_cli_installed("antigravity", home=home)
    agy_email = read_agy_account_email(resolved_home, explicit_home=(home is not None))
    agy_stamp = read_json_dict(state_directory / "agy_headless_auth.json")
    probe_cache = read_json_dict(state_directory / AUTH_PROBE_CACHE_FILENAME)
    statuses = {entry.get("status") for entry in agy_stamp.values() if isinstance(entry, Mapping)}
    desktop_cred_files = tuple(
        desktop_dir / "credential-user-scope" for desktop_dir in agy_desktop_state_dirs(home)
    )
    state_files = (
        resolved_home / ".gemini/jetski-standalone-oauth-token-unified",
        resolved_home / ".gemini/antigravity-cli/antigravity-oauth-token-unified",
        resolved_home / ".gemini/antigravity/antigravity-oauth-token-unified",
        resolved_home / ".gemini/antigravity-cli/antigravity_state.pbtxt",
        resolved_home / ".gemini/antigravity/antigravity_state.pbtxt",
        *desktop_cred_files,
    )
    has_oauth = "unauthenticated" not in statuses and (
        "ok" in statuses
        or any(str(key).startswith("agy:") for key in probe_cache)
        or bool(agy_email)
        or any(path.is_file() for path in state_files)
    )
    has_api_key = bool(
        os.environ.get("AGY_ADC_AUTH", "").lower() == "true"
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEYS", "").strip()
    )
    quota_seed = agy_email.strip().lower() if (cli_installed and has_oauth and agy_email) else ""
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


def read_agy_account_email(home: Path, *, explicit_home: bool = True) -> str:
    """Extract the active Google Antigravity (`agy`) signed-in email in `<1ms` without subprocesses.

    Compares modification timestamps across unified OAuth token JSONs, Antigravity Desktop
    `app_storage.json` (`agy.onboarding.lastLoginUsername` paired with `credential-user-scope`),
    `agy_accounts_ledger.json` (`activeEmail`), and `agy` CLI logs so switching accounts in the
    Desktop app is detected immediately even while CLI worker subprocesses are paused.
    """
    candidates: list[tuple[int, int, str]] = []

    token_paths = (
        home / ".gemini/jetski-standalone-oauth-token-unified",
        home / ".gemini/antigravity-cli/antigravity-oauth-token-unified",
        home / ".gemini/antigravity/antigravity-oauth-token-unified",
    )
    for token_path in token_paths:
        if not token_path.is_file():
            continue
        with suppress(OSError):
            mtime_ns = token_path.stat().st_mtime_ns
            token_data = read_json_dict(token_path)
            for key in ("id_token_email", "email", "user_email"):
                if "@" in (candidate := str(token_data.get(key) or "").strip()):
                    candidates.append((mtime_ns, 3, candidate))
                    break

    desktop_home: Path | None = home if explicit_home else None
    for desktop_dir in agy_desktop_state_dirs(desktop_home):
        app_storage = desktop_dir / "app_storage.json"
        if not app_storage.is_file():
            continue
        with suppress(OSError):
            mtime_ns = app_storage.stat().st_mtime_ns
            cred_scope = desktop_dir / "credential-user-scope"
            if cred_scope.is_file() and cred_scope.stat().st_size > 0:
                mtime_ns = max(mtime_ns, cred_scope.stat().st_mtime_ns)
            storage_data = read_json_dict(app_storage)
            login_email = str(storage_data.get("agy.onboarding.lastLoginUsername") or "").strip()
            if "@" in login_email:
                candidates.append((mtime_ns, 4, login_email))

    ledger_path = home / ".gemini/antigravity/agy_accounts_ledger.json"
    if ledger_path.is_file():
        with suppress(OSError):
            mtime_ns = ledger_path.stat().st_mtime_ns
            active_email = str(read_json_dict(ledger_path).get("activeEmail") or "").strip()
            if "@" in active_email:
                candidates.append((mtime_ns, 2, active_email))

    for log_path in collect_agy_cli_logs(home):
        try:
            log_mtime_ns = log_path.stat().st_mtime_ns
            excerpt = read_log_head_and_tail(log_path)
        except OSError:
            continue
        matches = list(AGY_CLI_OAUTH_EMAIL_RE.finditer(excerpt))
        logged_out = excerpt.rfind("You are not logged into Antigravity")
        if not matches:
            if logged_out >= 0:
                candidates.append((log_mtime_ns, 1, ""))
                break
            continue
        log_email = "" if logged_out > matches[-1].end() else matches[-1].group(1)
        candidates.append((log_mtime_ns, 1, log_email))
        break

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    for subdir in ("antigravity-cli", "antigravity"):
        pbtxt = home / ".gemini" / subdir / "antigravity_state.pbtxt"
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
        ("google-ai-ultra", "pi"),
        ("google ai ultra", "pi"),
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
        if any(prefix in lowered for prefix in ("claude-sonnet-5", "claude-opus-5")):
            ordered.append("antigravity")
        elif any(prefix in lowered for prefix in ("gemini", "gemma")):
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


def read_json_dict(path: Path) -> dict[str, object]:
    """Read `path` as a JSON dictionary, returning `{}` when absent or malformed."""
    if path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if isinstance(parsed := json.loads(path.read_text(encoding="utf-8")), dict):
                return parsed
    return {}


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


def inspect_pi_auth_credentials(
    parsed: Mapping[str, object],
    *,
    has_ambient_api_key: bool,
) -> ProfileDirectoryInspection:
    """Summarize Pi `auth.json` providers and compute an OAuth-refresh-invariant account digest.

    Pi OAuth providers (such as `google-ai-ultra`, `openai-codex`, and `github-copilot`) rewrite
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
    parsed = read_json_dict(config_dir / "auth.json")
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
    """Adapt Pi Google Gemini provider prefix strictly between `google-ai-ultra/<slug>` and `google/<slug>`.

    Preserves the exact same Gemini model slug (never switching model families or model tiers):
    - When `google-ai-ultra` OAuth is configured in the effective Pi directory, `google-ai-ultra/<slug>`
      is preserved (and `google/<slug>` adapts to `google-ai-ultra/<slug>` if `google` API key is absent).
    - When falling back to an isolated `google` Gemini API Key profile lacking `google-ai-ultra` OAuth,
      `google-ai-ultra/<slug>` (or `model=None` whose `settings.json` defaults to
      `google-ai-ultra` + `<defaultModel>`) adapts to `google/<slug>` so Pi runs the exact same Gemini
      model instead of failing `credentials_not_configured` or degrading to Pi's fallback model.
    """
    if config_dir is not None:
        effective_dir = config_dir.expanduser()
    elif environment is not None and (
        raw_env_dir := str(environment.get("PI_CODING_AGENT_DIR") or "").strip()
    ):
        effective_dir = Path(raw_env_dir).expanduser()
    else:
        effective_dir = default_harness_config_dir("pi", home=home)

    providers = configured_pi_providers(
        effective_dir,
        environment=environment,
        include_ambient=(environment is None),
    )
    cleaned = model.strip() if model and model.strip() else None
    if cleaned is None:
        settings = read_json_dict(effective_dir / "settings.json")
        default_provider = str(settings.get("defaultProvider") or "").strip().lower()
        default_model = str(settings.get("defaultModel") or "").strip()
        if default_model:
            if (
                default_provider == "google-ai-ultra"
                and "google-ai-ultra" not in providers
                and "google" in providers
            ):
                return f"google/{default_model}"
            if (
                default_provider == "google"
                and "google" not in providers
                and "google-ai-ultra" in providers
            ):
                return f"google-ai-ultra/{default_model}"
        return None

    if "/" not in cleaned:
        return cleaned
    provider_prefix, slug = cleaned.split("/", 1)
    provider_lower = provider_prefix.strip().lower()
    clean_slug = slug.strip()
    if not clean_slug:
        return cleaned
    if (
        provider_lower == "google-ai-ultra"
        and "google-ai-ultra" not in providers
        and "google" in providers
    ):
        return f"google/{clean_slug}"
    if provider_lower == "google" and "google" not in providers and "google-ai-ultra" in providers:
        return f"google-ai-ultra/{clean_slug}"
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
