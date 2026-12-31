# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-model extended-context (`[1m]`) and auto-compaction resolution for Claude Code."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.account_profiles import (
    CLAUDE_SECRET_ENV_KEYS,
    default_harness_config_dir,
)
from forersi.agent_runtimes.lifecycle.context_window import (
    infer_model_context_capacity,
    normalize_model_slug,
)
from forersi.config import AgentConfig

__all__ = [
    "CLAUDE_1M_OPT_IN_SLUGS",
    "CLAUDE_ALIASES",
    "CLAUDE_AUTOCOMPACT_RESERVE_TOKENS",
    "SUBSCRIPTION_OPUS_1M_ORGS",
    "TRUTHY_VALUES",
    "build_claude_ancestor_exclude_patterns",
    "build_claude_isolated_settings_payload",
    "has_configured_autocompact_window",
    "is_recognized_claude_model",
    "load_claude_context_settings",
    "resolve_claude_context_capacity",
    "resolve_claude_effective_compact_tokens",
    "resolve_claude_launch_context",
    "same_claude_model_family",
    "upgrade_claude_1m_variant",
]

# Claude Code subtracts `min(maxOutputTokens, 20_000)` plus a `13_000`-token summary buffer from
# `--autocompact` (`autoCompactWindow`) to obtain the native auto-compaction trigger threshold.
CLAUDE_OUTPUT_RESERVE_TOKENS = 20_000
CLAUDE_COMPACT_BUFFER_TOKENS = 13_000
CLAUDE_AUTOCOMPACT_RESERVE_TOKENS = CLAUDE_OUTPUT_RESERVE_TOKENS + CLAUDE_COMPACT_BUFFER_TOKENS

CLAUDE_META_ALIASES = frozenset({"default", "best", "opusplan"})
CLAUDE_SUBSCRIPTION_1M_OPT_IN_ALIASES = frozenset({"opus"})
CLAUDE_EXTRA_USAGE_1M_OPT_IN_ALIASES = frozenset({"sonnet"})
CLAUDE_SUBSCRIPTION_1M_OPT_IN_SLUGS = frozenset({"claude-opus-4-6"})
CLAUDE_EXTRA_USAGE_1M_OPT_IN_SLUGS = frozenset({"claude-sonnet-4-6", "claude-sonnet-4-5"})
CLAUDE_1M_OPT_IN_SLUGS = CLAUDE_SUBSCRIPTION_1M_OPT_IN_SLUGS | CLAUDE_EXTRA_USAGE_1M_OPT_IN_SLUGS
CLAUDE_1M_CAPABLE_ALIASES = (
    CLAUDE_META_ALIASES
    | CLAUDE_SUBSCRIPTION_1M_OPT_IN_ALIASES
    | CLAUDE_EXTRA_USAGE_1M_OPT_IN_ALIASES
)
CLAUDE_ALIASES = CLAUDE_1M_CAPABLE_ALIASES | frozenset({"haiku"})
TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
SUBSCRIPTION_OPUS_1M_ORGS = frozenset(
    {"claude_max", "claude_ultra", "claude_team", "claude_enterprise"}
)


def resolve_claude_launch_context(
    profile: Path,
    working_directory: Path,
    *,
    requested_model: str | None,
    resuming_in_place: bool,
    auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
    session_env_overrides: Mapping[str, str | None] | None = None,
) -> tuple[str | None, int | None, dict[str, str]]:
    """Resolve `(--model, --autocompact, env_overrides)` for one Claude Code launch.

    Called by `ClaudeCodeAgentRuntime.prepare_claude_command_options()` and
    `run_ephemeral_subagent()` without mutating user settings files.

    Resolution flow:
        load profile `settings.json` + `os.environ` + `.claude.json` `oauthAccount`
            --> compute desired `--autocompact` window `auto_compact_tokens + 33_000` (clamped to
                `200_000` when `CLAUDE_CODE_DISABLE_1M_CONTEXT` is truthy)
            --> upgrade eligible 200K-default models (`opus-4-6`, `sonnet-4-6`/`4-5`, `opus`, `sonnet`)
                to `[1m]` when `desired_window > 200K` and active credentials allow 1M
            --> recognized non-Claude gateway model?
                +-- Yes --> set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` = `min(desired_window, capacity)`
                +-- No  --> rely on Claude Code's native model window
            --> set `--autocompact` = `min(desired_window, autocompact_ceiling)` (`>= 100K`, clamped
                further by Claude Code to `cT(model)`) unless already configured by the operator
    """
    settings, effective_env, oauth_account = load_claude_context_settings(
        profile,
        working_directory,
        session_env_overrides=session_env_overrides,
    )
    disable_1m = (
        effective_env.get("CLAUDE_CODE_DISABLE_1M_CONTEXT", "").strip().lower() in TRUTHY_VALUES
    )
    desired_window = max(1, auto_compact_tokens) + CLAUDE_AUTOCOMPACT_RESERVE_TOKENS
    if disable_1m:
        desired_window = min(desired_window, 200_000)

    configured_model = requested_model
    if configured_model is None and not resuming_in_place:
        raw_default = (
            effective_env.get("ANTHROPIC_MODEL")
            or settings.get("model")
            or effective_env.get("ANTHROPIC_DEFAULT_MODEL")
        )
        if isinstance(raw_default, str) and raw_default.strip():
            configured_model = raw_default.strip()

    upgraded_model = upgrade_claude_1m_variant(
        configured_model,
        target_window=desired_window,
        effective_env=effective_env,
        oauth_account=oauth_account,
    )
    selected_model = (
        upgraded_model
        if requested_model is not None or upgraded_model != configured_model
        else None
    )

    active_model = upgraded_model or configured_model
    capacity = resolve_claude_context_capacity(active_model)
    clamped_window = min(desired_window, capacity) if capacity is not None else None
    env_overrides: dict[str, str] = {}
    if (
        active_model is not None
        and "[1m]" not in active_model.lower()
        and not is_recognized_claude_model(active_model)
        and clamped_window is not None
        and "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in effective_env
    ):
        env_overrides["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(clamped_window)

    autocompact_ceiling = resolve_claude_autocompact_ceiling(active_model, capacity)
    clamped_autocompact = (
        min(desired_window, autocompact_ceiling) if autocompact_ceiling is not None else None
    )
    auto_compact_window: int | None = None
    if (
        clamped_autocompact is not None
        and clamped_autocompact >= 100_000
        and not has_configured_autocompact_window(active_model, settings, effective_env)
    ):
        auto_compact_window = clamped_autocompact

    return selected_model, auto_compact_window, env_overrides


def load_claude_context_settings(
    profile: Path,
    working_directory: Path | None = None,
    *,
    session_env_overrides: Mapping[str, str | None] | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Read profile `settings.json` keys, effective `env` map, and `oauthAccount` metadata.

    Reads only `profile / "settings.json"` (never repo-local `.claude/settings*.json`) so
    context resolution matches `--setting-sources ""` cleanly.
    """
    _ = working_directory
    merged_settings: dict[str, Any] = {}
    effective_env: dict[str, str] = {}
    settings_file = profile / "settings.json"
    if settings_file.is_file():
        try:
            data = json.loads(settings_file.read_bytes())
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            env_block = data.get("env")
            if isinstance(env_block, dict):
                for key, value in env_block.items():
                    if isinstance(key, str) and value is not None:
                        effective_env[key] = str(value)
            merged_settings.update(data)
    is_default = profile.expanduser().resolve() == default_harness_config_dir("claude").resolve()
    for key, value in os.environ.items():
        if is_default or key not in CLAUDE_SECRET_ENV_KEYS:
            effective_env[key] = value
    if session_env_overrides:
        for key, override_val in session_env_overrides.items():
            if override_val is None:
                effective_env.pop(key, None)
            else:
                effective_env[key] = override_val

    oauth_account: dict[str, Any] = {}
    state_candidates: tuple[Path, ...] = (profile / ".claude.json",)
    if is_default:
        state_candidates = (profile / ".claude.json", Path.home() / ".claude.json")
    for state_file in state_candidates:
        if not state_file.is_file():
            continue
        try:
            account = json.loads(state_file.read_bytes()).get("oauthAccount")
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        if isinstance(account, dict):
            oauth_account = account
            break
    return merged_settings, effective_env, oauth_account


def upgrade_claude_1m_variant(
    model: str | None,
    *,
    target_window: int,
    effective_env: dict[str, str],
    oauth_account: dict[str, Any],
) -> str | None:
    """Append `[1m]` when `target_window > 200K` requires extended context and credentials allow it."""
    if model is None or target_window <= 200_000:
        return model
    stripped = model.strip()
    lowered = stripped.lower()
    if not stripped or "[1m]" in lowered or lowered.startswith("arn:"):
        return stripped or None
    if effective_env.get("CLAUDE_CODE_DISABLE_1M_CONTEXT", "").strip().lower() in TRUTHY_VALUES:
        return stripped

    full_1m_access, opus_4_6_included = claude_1m_entitlements(effective_env, oauth_account)
    if lowered in CLAUDE_SUBSCRIPTION_1M_OPT_IN_ALIASES:
        return f"{stripped}[1m]" if opus_4_6_included else stripped
    if lowered in CLAUDE_EXTRA_USAGE_1M_OPT_IN_ALIASES:
        return f"{stripped}[1m]" if full_1m_access else stripped
    slug = normalize_model_slug(stripped)
    if slug in CLAUDE_SUBSCRIPTION_1M_OPT_IN_SLUGS and opus_4_6_included:
        return f"{stripped}[1m]"
    if slug in CLAUDE_EXTRA_USAGE_1M_OPT_IN_SLUGS and full_1m_access:
        return f"{stripped}[1m]"
    return stripped


def resolve_claude_autocompact_ceiling(
    model: str | None,
    capacity: int | None,
) -> int | None:
    """Return the ceiling used to compute `--autocompact` (which Claude Code clamps to `cT(model)`)."""
    if model is None:
        return 1_000_000
    base = model.strip().lower().removesuffix("[1m]").strip()
    if base in CLAUDE_1M_CAPABLE_ALIASES or normalize_model_slug(base) in CLAUDE_1M_OPT_IN_SLUGS:
        return 1_000_000
    return capacity


def resolve_claude_context_capacity(model: str | None) -> int | None:
    """Return the effective Claude Code context capacity for `model`, or `None` if unknown."""
    if not model:
        return None
    lowered = model.strip().lower()
    if "[1m]" in lowered:
        return 1_000_000
    if (
        lowered
        in (
            CLAUDE_SUBSCRIPTION_1M_OPT_IN_ALIASES | CLAUDE_EXTRA_USAGE_1M_OPT_IN_ALIASES | {"haiku"}
        )
        or normalize_model_slug(lowered) in CLAUDE_1M_OPT_IN_SLUGS
    ):
        return 200_000
    return infer_model_context_capacity(model)


def is_recognized_claude_model(model: str) -> bool:
    """Return whether `model` is a built-in Claude Code alias or Anthropic `claude-*` model ID."""
    lowered = model.strip().lower().removesuffix("[1m]").strip()
    if lowered in CLAUDE_ALIASES:
        return True
    return normalize_model_slug(lowered).startswith("claude-")


def same_claude_model_family(model_a: str, model_b: str) -> bool:
    """Return whether two Claude model identifiers or aliases refer to the same model family."""
    base_a = model_a.strip().lower().removesuffix("[1m]").strip()
    base_b = model_b.strip().lower().removesuffix("[1m]").strip()
    if not base_a or not base_b:
        return False
    slug_a, slug_b = normalize_model_slug(base_a), normalize_model_slug(base_b)
    if slug_a == slug_b:
        return True
    return any(
        (base_a == alias and f"-{alias}-" in f"-{slug_b}-")
        or (base_b == alias and f"-{alias}-" in f"-{slug_a}-")
        for alias in ("opus", "sonnet", "haiku")
    )


def resolve_claude_effective_compact_tokens(
    profile: Path,
    working_directory: Path,
    *,
    requested_model: str | None,
    live_model: str | None = None,
    auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
    session_env_overrides: Mapping[str, str | None] | None = None,
) -> int:
    """Resolve Claude Code's effective auto-compaction trigger threshold matching `resolve_claude_launch_context`."""
    settings, effective_env, oauth_account = load_claude_context_settings(
        profile,
        working_directory,
        session_env_overrides=session_env_overrides,
    )
    clean_req = requested_model.strip() if requested_model and requested_model.strip() else None
    clean_live = live_model.strip() if live_model and live_model.strip() else None
    selected_model, launch_autocompact_window, context_env = resolve_claude_launch_context(
        profile,
        working_directory,
        requested_model=clean_req,
        resuming_in_place=False,
        auto_compact_tokens=auto_compact_tokens,
        session_env_overrides=session_env_overrides,
    )
    raw_default = (
        effective_env.get("ANTHROPIC_MODEL")
        or settings.get("model")
        or effective_env.get("ANTHROPIC_DEFAULT_MODEL")
    )
    fallback_default = (
        raw_default.strip() if isinstance(raw_default, str) and raw_default.strip() else None
    )
    launch_model = selected_model or clean_req or fallback_default
    disable_1m = (
        effective_env.get("CLAUDE_CODE_DISABLE_1M_CONTEXT", "").strip().lower() in TRUTHY_VALUES
    )
    is_sub_1m_default = (
        not disable_1m and oauth_account.get("organizationType") in SUBSCRIPTION_OPUS_1M_ORGS
    )
    if clean_live:
        inherits_launch_1m = (
            "[1m]" not in clean_live.lower()
            and bool(launch_model and "[1m]" in launch_model.lower())
            and same_claude_model_family(clean_live, launch_model or "")
        )
        inherits_sub_default_1m = (
            "[1m]" not in clean_live.lower()
            and is_sub_1m_default
            and (launch_model is None or launch_model.lower() in CLAUDE_META_ALIASES)
            and normalize_model_slug(clean_live) in CLAUDE_SUBSCRIPTION_1M_OPT_IN_SLUGS
        )
        active_model: str | None = (
            f"{clean_live}[1m]" if inherits_launch_1m or inherits_sub_default_1m else clean_live
        )
    else:
        active_model = launch_model

    capacity = resolve_claude_context_capacity(active_model)
    if capacity is None:
        capacity = 1_000_000 if is_sub_1m_default else 200_000
    explicit_window = configured_autocompact_window(active_model, settings, effective_env)
    if explicit_window is not None:
        window = min(explicit_window, capacity)
    elif launch_autocompact_window is not None:
        window = min(launch_autocompact_window, capacity)
    elif (
        max_ctx := parse_positive_int(
            effective_env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS")
            or context_env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS")
        )
    ) is not None:
        window = min(max_ctx, capacity)
    else:
        window = capacity
    effective_window = max(1, window - CLAUDE_OUTPUT_RESERVE_TOKENS)
    default_threshold = max(1, effective_window - CLAUDE_COMPACT_BUFFER_TOKENS)
    pct = parse_positive_int(effective_env.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"))
    if pct is not None and 1 <= pct <= 100:
        return max(1, min(effective_window * pct // 100, default_threshold))
    return default_threshold


def has_configured_autocompact_window(
    active_model: str | None,
    settings: dict[str, Any],
    effective_env: dict[str, str],
) -> bool:
    """Return whether the operator already set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` or `autoCompactWindow`."""
    return (
        bool(effective_env.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW"))
        or settings.get("autoCompactWindow") is not None
        or configured_autocompact_window(active_model, settings, effective_env) is not None
    )


def claude_1m_entitlements(
    effective_env: dict[str, str],
    oauth_account: dict[str, Any],
) -> tuple[bool, bool]:
    """Return `(full_1m_access, opus_4_6_included)` for active Claude Code credentials."""
    full_1m_access = bool(
        effective_env.get("ANTHROPIC_API_KEY")
        or effective_env.get("ANTHROPIC_AUTH_TOKEN")
        or effective_env.get("ANTHROPIC_BASE_URL")
        or effective_env.get("CLAUDE_CODE_USE_BEDROCK", "").strip().lower() in TRUTHY_VALUES
        or effective_env.get("CLAUDE_CODE_USE_VERTEX", "").strip().lower() in TRUTHY_VALUES
        or effective_env.get("CLAUDE_CODE_USE_FOUNDRY", "").strip().lower() in TRUTHY_VALUES
        or oauth_account.get("hasExtraUsageEnabled") is True
        or oauth_account.get("organizationType") == "anthropic_api"
    )
    opus_4_6_included = full_1m_access or (
        oauth_account.get("organizationType") in SUBSCRIPTION_OPUS_1M_ORGS
    )
    return full_1m_access, opus_4_6_included


def parse_positive_int(raw: object) -> int | None:
    """Parse a positive integer from JSON `int` or decimal string `raw`, ignoring booleans."""
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    if isinstance(raw, str) and raw.strip().isdigit() and int(raw.strip()) > 0:
        return int(raw.strip())
    return None


def configured_autocompact_window(
    active_model: str | None,
    settings: dict[str, Any],
    effective_env: dict[str, str],
) -> int | None:
    """Return an explicit operator `CLAUDE_CODE_AUTO_COMPACT_WINDOW` or `autoCompactWindow` value."""
    if (
        env_win := parse_positive_int(effective_env.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW"))
    ) is not None:
        return env_win
    model_settings = settings.get("modelSettings")
    if isinstance(model_settings, dict) and active_model is not None:
        slug = normalize_model_slug(active_model)
        for key, entry in model_settings.items():
            if (
                isinstance(entry, dict)
                and (key == active_model or normalize_model_slug(str(key)) == slug)
                and (model_win := parse_positive_int(entry.get("autoCompactWindow"))) is not None
            ):
                return model_win
    return parse_positive_int(settings.get("autoCompactWindow"))


_CLAUDE_ISOLATED_SETTINGS_STRIP_KEYS = frozenset(
    {
        "hooks",
        "enabledPlugins",
        "extraKnownMarketplaces",
        "statusLine",
        "enableAllProjectMcpServers",
        "enabledMcpjsonServers",
        "outputStyle",
        "strictKnownMarketplaces",
    }
)


def build_claude_isolated_settings_payload(
    profile: Path,
    context_scope_root: Path,
    *,
    writable: bool | None = None,
) -> dict[str, object]:
    """Merge user runtime settings from `profile/settings.json` with `claudeMdExcludes` for `--setting-sources ""`.

    Preserves user API/proxy/auth/model settings (`env`, `apiKeyHelper`, `awsAuthRefresh`,
    `model`, `modelSettings`, `permissions`, etc.) while stripping host customization and
    auto-enabled MCP keys (`hooks`, `enabledPlugins`, `extraKnownMarketplaces`, `statusLine`,
    `enableAllProjectMcpServers`, `enabledMcpjsonServers`, `outputStyle`,
    `strictKnownMarketplaces`) so `--setting-sources ""` blocks host `~/.claude/skills` and repo
    `.claude/skills` without breaking user credentials. When `writable=False`, drops host
    `permissions.allow` and `permissions.defaultMode` so personal allowlists cannot weaken
    read-only isolation while keeping any explicit `deny`/`ask` guards intact.
    """
    payload: dict[str, object] = {}
    settings_path = profile.expanduser() / "settings.json"
    if settings_path.is_file():
        try:
            raw = json.loads(settings_path.read_bytes())
        except (OSError, json.JSONDecodeError):
            raw = None
        if isinstance(raw, dict):
            for key, value in raw.items():
                if isinstance(key, str) and key not in _CLAUDE_ISOLATED_SETTINGS_STRIP_KEYS:
                    payload[key] = value

    if writable is False and isinstance(raw_perms := payload.get("permissions"), dict):
        sanitized_perms = {
            key: value for key, value in raw_perms.items() if key not in ("allow", "defaultMode")
        }
        if sanitized_perms:
            payload["permissions"] = sanitized_perms
        else:
            payload.pop("permissions", None)

    excludes = build_claude_ancestor_exclude_patterns(context_scope_root, profile=profile)
    if excludes:
        existing_raw = payload.get("claudeMdExcludes")
        existing = (
            [str(item) for item in existing_raw if isinstance(item, str)]
            if isinstance(existing_raw, list)
            else []
        )
        payload["claudeMdExcludes"] = list(dict.fromkeys((*existing, *excludes)))
    return payload


def build_claude_ancestor_exclude_patterns(
    context_scope_root: Path,
    *,
    profile: Path | None = None,
) -> list[str]:
    """Build `claudeMdExcludes` patterns blocking ancestor project files above `context_scope_root`."""
    resolved_scope = context_scope_root.expanduser().resolve()
    protected_user_dirs = {
        default_harness_config_dir("claude").expanduser().resolve(),
    }
    if profile is not None:
        protected_user_dirs.add(profile.expanduser().resolve())
    patterns: list[str] = []
    for ancestor in resolved_scope.parents:
        patterns.append((ancestor / "CLAUDE.md").as_posix())
        patterns.append((ancestor / "CLAUDE.local.md").as_posix())
        patterns.append((ancestor / "AGENTS.md").as_posix())
        dot_claude = (ancestor / ".claude").resolve()
        if dot_claude not in protected_user_dirs:
            patterns.append((ancestor / ".claude" / "CLAUDE.md").as_posix())
            patterns.append((ancestor / ".claude" / "rules" / "**").as_posix())
    return list(dict.fromkeys(patterns))
