# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-model extended-context (`[1m]`) and auto-compaction resolution for Claude Code."""

import json
import os
from pathlib import Path
from typing import Any

from forersi.agent_runtimes.account_profiles import (
    CLAUDE_SECRET_ENV_KEYS,
    default_harness_config_dir,
)
from forersi.agent_runtimes.context_window import (
    infer_model_context_capacity,
    normalize_model_slug,
)
from forersi.config import AgentConfig

__all__ = [
    "CLAUDE_ALIASES",
    "SUBSCRIPTION_OPUS_1M_ORGS",
    "TRUTHY_VALUES",
    "has_configured_autocompact_window",
    "is_recognized_claude_model",
    "load_claude_context_settings",
    "resolve_claude_context_capacity",
    "resolve_claude_effective_compact_tokens",
    "resolve_claude_launch_context",
    "same_claude_model_family",
    "upgrade_claude_1m_variant",
]

CLAUDE_ALIASES = frozenset({"default", "best", "fable", "sonnet", "opus", "haiku", "opusplan"})
CLAUDE_META_ALIASES = frozenset({"default", "best", "opusplan"})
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
    context_window_tokens: int = AgentConfig.CONTEXT_WINDOW_TOKENS,
    auto_compact_percent: int = AgentConfig.AUTO_COMPACT_PERCENT,
) -> tuple[str | None, int | None, dict[str, str]]:
    """Resolve `(--model, --autocompact, env_overrides)` for one Claude Code member launch.

    Called by `ClaudeCodeAgentRuntime.build_launch_command()` without mutating user settings files.

    Resolution flow:
        load settings.json (user -> project -> local) + os.environ + .claude.json oauthAccount
            --> determine configured model (CLI/role `requested_model`, or env/settings on fresh/fork)
            --> upgrade eligible 200K-default models (`opus-4-6`, `sonnet-4-6`/`4-5`, `opus`, `sonnet`)
                to `[1m]` when `target > 200K` and active credentials allow 1M without billing errors
            --> recognized non-Claude gateway model?
                +-- Yes --> set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` = `min(target, model_capacity)`
                +-- No  --> rely on Claude Code's native model window
            --> set `--autocompact` = `min(target, capacity)` when `capacity` is known (`>= 100K`)
                and `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80` unless already configured by the operator
    """
    settings, effective_env, oauth_account = load_claude_context_settings(
        profile, working_directory
    )
    disable_1m = (
        effective_env.get("CLAUDE_CODE_DISABLE_1M_CONTEXT", "").strip().lower() in TRUTHY_VALUES
    )
    target = min(context_window_tokens, 200_000) if disable_1m else context_window_tokens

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
        target=target,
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
    clamped_window = min(target, capacity) if capacity is not None else None
    env_overrides: dict[str, str] = {}
    if (
        active_model is not None
        and "[1m]" not in active_model.lower()
        and not is_recognized_claude_model(active_model)
        and clamped_window is not None
        and "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in effective_env
    ):
        env_overrides["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(clamped_window)

    if "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in effective_env:
        env_overrides["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(auto_compact_percent)

    auto_compact_window: int | None = None
    if (
        clamped_window is not None
        and clamped_window >= 100_000
        and not has_configured_autocompact_window(active_model, settings, effective_env)
    ):
        auto_compact_window = clamped_window

    return selected_model, auto_compact_window, env_overrides


def load_claude_context_settings(
    profile: Path,
    working_directory: Path,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Read merged Claude `settings.json` keys, effective `env` map, and `oauthAccount` metadata."""
    merged_settings: dict[str, Any] = {}
    effective_env: dict[str, str] = {}
    for settings_file in (
        profile / "settings.json",
        working_directory / ".claude" / "settings.json",
        working_directory / ".claude" / "settings.local.json",
    ):
        if not settings_file.is_file():
            continue
        try:
            data = json.loads(settings_file.read_bytes())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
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


def upgrade_claude_1m_variant(
    model: str | None,
    *,
    target: int,
    effective_env: dict[str, str],
    oauth_account: dict[str, Any],
) -> str | None:
    """Append `[1m]` when `target > 200K` requires extended context and active credentials allow it."""
    if model is None or target <= 200_000:
        return model
    stripped = model.strip()
    lowered = stripped.lower()
    if not stripped or "[1m]" in lowered or lowered.startswith("arn:"):
        return stripped or None
    if effective_env.get("CLAUDE_CODE_DISABLE_1M_CONTEXT", "").strip().lower() in TRUTHY_VALUES:
        return stripped

    full_1m_access, opus_4_6_included = claude_1m_entitlements(effective_env, oauth_account)
    if lowered == "opus":
        return f"{stripped}[1m]" if opus_4_6_included else stripped
    if lowered == "sonnet":
        return f"{stripped}[1m]" if full_1m_access else stripped
    slug = normalize_model_slug(stripped)
    if slug == "claude-opus-4-6" and opus_4_6_included:
        return f"{stripped}[1m]"
    if slug in {"claude-sonnet-4-6", "claude-sonnet-4-5"} and full_1m_access:
        return f"{stripped}[1m]"
    return stripped


def resolve_claude_context_capacity(model: str | None) -> int | None:
    """Return the effective Claude Code context capacity for `model`, or `None` if unknown."""
    if not model:
        return None
    lowered = model.strip().lower()
    if "[1m]" in lowered:
        return 1_000_000
    if lowered in {"opus", "sonnet", "haiku"}:
        return 200_000
    if normalize_model_slug(lowered) in {
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5",
    }:
        return 200_000
    return infer_model_context_capacity(model)


def is_recognized_claude_model(model: str) -> bool:
    """Return whether `model` is a built-in Claude Code alias or Anthropic `claude-*` model ID."""
    lowered = model.strip().lower().removesuffix("[1m]").strip()
    if lowered in CLAUDE_ALIASES:
        return True
    return normalize_model_slug(lowered).startswith("claude-")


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
    context_window_tokens: int = AgentConfig.CONTEXT_WINDOW_TOKENS,
    auto_compact_percent: int = AgentConfig.AUTO_COMPACT_PERCENT,
) -> int:
    """Resolve Claude Code's effective auto-compaction token budget matching `resolve_claude_launch_context`."""
    settings, effective_env, oauth_account = load_claude_context_settings(
        profile, working_directory
    )
    clean_req = requested_model.strip() if requested_model and requested_model.strip() else None
    clean_live = live_model.strip() if live_model and live_model.strip() else None
    selected_model, launch_autocompact_window, context_env = resolve_claude_launch_context(
        profile,
        working_directory,
        requested_model=clean_req,
        resuming_in_place=False,
        context_window_tokens=context_window_tokens,
        auto_compact_percent=auto_compact_percent,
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
            and normalize_model_slug(clean_live) == "claude-opus-4-6"
        )
        active_model: str | None = (
            f"{clean_live}[1m]" if inherits_launch_1m or inherits_sub_default_1m else clean_live
        )
    else:
        active_model = launch_model

    explicit_window = configured_autocompact_window(active_model, settings, effective_env)
    if explicit_window is not None:
        window = explicit_window
    else:
        capacity = resolve_claude_context_capacity(active_model)
        if capacity is None:
            capacity = 1_000_000 if is_sub_1m_default else 200_000
        if launch_autocompact_window is not None:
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
    pct = parse_positive_int(effective_env.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"))
    effective_pct = pct if pct is not None and 1 <= pct <= 100 else auto_compact_percent
    return max(1, window * effective_pct // 100)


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
