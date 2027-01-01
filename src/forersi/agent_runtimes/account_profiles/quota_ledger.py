# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Quota ledger, waterfall deadline drain, control weights, and fault classification.

Single state owner for:
  - Deterministic `quota_state.json` exhaustion ledger and 4-harness quota-family matching;
  - Strict separation of local lock timeouts vs genuine `401` / expired OAuth (`#86`);
  - High-level cached snapshot read/persist/reconcile API for `quota_monitor.py` (zero cross-package
    private imports) plus `#47` active-burn jittered refresh policy;
  - Waterfall drain ranking by `min(weekly_reset_at, membership_expires_at)`, draining accounts to
    natural exhaustion (`<= 0.5%`) or live `429` while deprioritizing the local active Desktop
    account within the same wave and applying lightweight control-seat weights (`0.25`).
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import time
import tomllib
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol

from loguru import logger
from pydantic import BaseModel, Field

from forersi.config import WorkflowConfig
from forersi.utils.paths import exclusive_file_lock, read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .profile_store import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SavedAccountProfile,
    _current_default_profile_identity,
    _desktop_agy_identity_fingerprint,
    _is_promoted_profile_dir,
    _pi_profile_model_tier,
    _profile_credential_mtime_ns,
    _quota_state_path,
    _read_profile_exhausted_tuples,
    _resolve_effective_profile_id,
    account_key,
    account_profile_lock_path,
    active_account_profile_id,
    adapt_pi_google_model_provider,
    configured_pi_providers,
    default_harness_config_dir,
    harness_profiles_root,
    inspect_profile_directory,
    invalidate_stat_cached_json,
    isolated_profiles_directory,
    list_account_profiles,
    normalize_member_base_seat,
    read_stat_cached_json,
    resolve_profile_config_dir,
    state_root_for_home,
)

__all__ = [
    "BURST_RATE_LIMIT_RE",
    "CACHE_SECONDS",
    "CODEX_SPARK_TIER_TOKENS",
    "GEMINI_FLASH_TIER_TOKENS",
    "GENERIC_QUOTA_EXCEEDED_RE",
    "HEAVY_ACTIVE_BURN_REFRESH_SECONDS",
    "HEAVY_ACTIVE_BURN_SEAT_THRESHOLD",
    "INVALID_API_KEY_RE",
    "QUOTA_EXHAUSTED_RE",
    "QUOTA_RESET_ETA_RE",
    "SESSION_AUTH_EXPIRED_RE",
    "AccountLockTimeoutError",
    "AccountQuota",
    "ProfileRunwayAssessment",
    "QuotaReading",
    "QuotaWindowPolicy",
    "active_profile_weighted_loads",
    "classify_harness_model_quota_family",
    "classify_profile_quota_or_auth_fault",
    "clear_profile_quota_exhaustion",
    "compact_reset_eta",
    "currency_pool_matches_model",
    "depleted_quota_reset_timestamp",
    "earliest_profile_quota_reset",
    "evaluate_profile_runway_slack",
    "extract_quota_reset_hint",
    "extract_quota_reset_timestamp",
    "format_compact_eta_seconds",
    "harness_model_matches_quota_key",
    "has_depleted_model_bucket",
    "is_burst_rate_limit_fault",
    "is_lock_timeout_detail",
    "is_profile_model_exhausted",
    "is_profile_quota_healthy",
    "models_match_quota_key",
    "parse_burst_retry_delay_seconds",
    "peek_cached_account_quota",
    "persist_quota_snapshot",
    "profile_exhausted_models",
    "quota_pool_matches_model",
    "quota_window_policy_for_harness",
    "read_fresh_quota_snapshot",
    "record_profile_quota_exhausted",
    "resolve_effective_harness_model",
    "resolve_quota_exhaustion_key",
    "seat_load_weight",
    "should_probe_profile_quota",
    "should_refresh_active_burn_snapshot",
]

_WILD_MODEL_KEY = "*"
_AGY_GEMINI_POOL_KEY = "antigravity-gemini/*"
_AGY_3P_POOL_KEY = "antigravity-3p/*"
_CODEX_STANDARD_POOL_KEY = "codex-standard/*"
_CODEX_SPARK_POOL_KEY = "codex-spark/*"
_CLAUDE_DEFAULT_POOL_KEY = "claude-default/*"
_PI_DEFAULT_POOL_KEY = "pi-default/*"
_GOOGLE_AI_ULTRA_POOL_KEY = "google-ai-ultra/*"
_GOOGLE_AI_ULTRA_MODELS = frozenset(
    {"gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-3.5-flash-lite"}
)
CODEX_SPARK_TIER_TOKENS: frozenset[str] = frozenset({"spark", "bengalfox"})
GEMINI_FLASH_TIER_TOKENS: frozenset[str] = frozenset({"flash", "lite", "helium", "hydrogen"})

CACHE_SECONDS = 300.0
_CACHE_JITTER_RANGE: tuple[float, float] = (0.85, 1.20)
_ACTIVE_BURN_REFRESH_SECONDS = 480.0
_ACTIVE_BURN_REFRESH_JITTER_RANGE: tuple[float, float] = (0.80, 1.25)
HEAVY_ACTIVE_BURN_SEAT_THRESHOLD = 10.0
HEAVY_ACTIVE_BURN_REFRESH_SECONDS = 210.0
_HEAVY_ACTIVE_BURN_JITTER_RANGE: tuple[float, float] = (0.86, 1.14)
_URGENT_SHORT_IGNITION_SLACK_SECONDS = 21_600.0
_DEPLETED_PCT = 0.5
_ACTIVE_OCCUPANCY_FILENAME = "active_occupancy.json"
_OCCUPANCY_TTL_SECONDS = 1800.0
_STOPPED_SESSION_STATES = frozenset({"stopped", "completed", "failed", "cancelled", "canceled"})

_CONTROL_SEAT_LOAD_WEIGHT = 0.25
_WORKER_SEAT_LOAD_WEIGHT = 1.0
_CONTROL_ROLES = frozenset(
    {"coordinator", "lead", "watchdog", "auditor", "supervisor", "knowledge", "checker"}
)
_CONTROL_GROUPS = frozenset(
    {"global", "watchdogs", "auditors", "supervisors", "knowledge", "checkers"}
)

_THINKING_SUFFIX_RE = re.compile(r":(?:minimal|low|medium|high|xhigh|max|off)$")
_ETA_NUM, _ETA_UNIT = (
    r"\d+(?:\.\d+)?",
    r"(?:days?|hrs?|hours?|mins?|minutes?|secs?|seconds?|[dhms])",
)
QUOTA_RESET_ETA_RE = re.compile(
    rf"(?:(?:resets?\s+in|try\s+again\s+in|retry\s+(?:after|in)|available(?:\s+again)?\s+in)\s+"
    rf"({_ETA_NUM}\s*{_ETA_UNIT}(?:[\s,]*{_ETA_NUM}\s*{_ETA_UNIT})*)"
    rf"|\"retryDelay\"\s*:\s*\"({_ETA_NUM}\s*s)\")",
    re.IGNORECASE,
)
_ETA_CHUNK_RE = re.compile(rf"({_ETA_NUM})\s*({_ETA_UNIT})", re.IGNORECASE)
_ISO_RESET_RE = re.compile(
    r"resets?\s+(?:(?:at|on)\s+)?(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE,
)
_CLOCK_RESET_RE = re.compile(
    r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?(?:\s*(am|pm)\b)?(?:\s*\(?(utc|gmt)\)?)?",
    re.IGNORECASE,
)
_ISO_CLOCK_SKEW_SECONDS = 300.0
_ISO_CLOCK_SKEW_COOLDOWN_SECONDS = 60.0
_UNIT_SECONDS: dict[str, float] = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}

# Strict separation: local lock timeouts NEVER classify as 401 (#86).
_LOCK_TIMEOUT_RE = re.compile(
    r"(?:singleflight|account|file|writer)\s+lock\s+timeout"
    r"|timed\s+out\s+(?:waiting\s+for|acquiring)\s+(?:[^\n]{0,60}\b)?lock\b"
    r"|timed\s+out\s+waiting\s+for\s+singleflight\s+sign-in\s+check",
    re.IGNORECASE,
)
QUOTA_EXHAUSTED_RE = re.compile(
    r"insufficient_quota|exceeded your current quota|billing_hard_limit|credit balance is too low"
    r"|insufficient credits|out of credits|out of extra usage|usage[_ ]limit[_ ]reached"
    r"|(?:individual|team|account|plan|subscription|billing) quota(?:[_ ]limit)?[_ ](?:reached|exhausted|exceeded)"
    r"|upgrade your (?:subscription|plan)|does not have an eligible [^\n]{1,60} plan\b"
    r"|(?:you(?:'ve|\u2019ve| have) )?hit your (?:usage )?limit"
    r"|(?:you(?:'ve|\u2019ve| have) )?reached "
    r"(?:(?:your |today(?:'s|\u2019s) )"
    r"(?:(?:daily|weekly|monthly|hourly|5[\s-]?h(?:our)?|session|usage|quota|plan|subscription|"
    r"account|billing|spend(?:ing)?|credit|message|prompt|request|model|claude|codex|gemini|"
    r"opus|sonnet|haiku|pro|max|plus|ultra|team|enterprise)\s+){0,3}(?:allowance|limit)"
    r"|(?:the\s+)?(?:(?:daily|weekly|monthly|hourly|5[\s-]?h(?:our)?|usage|quota|plan|subscription|"
    r"billing|spend(?:ing)?|credit)\s+){1,3}(?:allowance|limit)"
    r"|(?:your |today(?:'s|\u2019s) )?(?:daily |weekly |monthly )?allowance)\b"
    r"|\ballowance[_ ](?:reached|exhausted|exceeded)\b"
    r"|\b(?:tokens|requests|usage|allowance) per (?:month|week|day)\b|exhausted your capacity"
    r"|(?:daily|weekly|monthly|project)\s+(?:spend(?:ing)?\s+|usage\s+)?(?:cap|limit|quota)\b"
    r"|\bspend(?:ing)?\s+cap\b|payment required|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)
GENERIC_QUOTA_EXCEEDED_RE = re.compile(
    r"(?<!rate )(?<!concurrency )(?<!capacity )(?<!connection )(?<!context )"
    r"\bquota(?:[_ ]limit)?[_ ](?:exceeded|reached|exhausted)\b"
    r"|resource[_ ]exhausted[^\n]{0,120}\b(?:quota|spend(?:ing)?\s+cap)\b",
    re.IGNORECASE,
)
BURST_RATE_LIMIT_RE = re.compile(
    r"per[\s_-]*(?:min(?:ute)?|sec(?:ond)?)\b|(?:permodel|tokens|requests)per(?:model)?per(?:minute|second)\b"
    r"|(?:requests?|reqs?|tokens?)\s*(?:per|/)\s*(?:min(?:ute)?|sec(?:ond)?|m|s)\b"
    r"|\bspend(?:ing)?[- ]based\s+rate\s+limit\b|\bspending\s+rate\s+has\s+exceeded\b"
    r"|(?<![.\w/-])(?:rpm|tpm|rps|tps)\b",
    re.IGNORECASE,
)
_HARD_QUOTA_RE = re.compile(
    r"per[\s_-]*(?:day|week|month)\b|per(?:model)?perday\b"
    r"|(?:daily|weekly|monthly|project)\s+(?:spend(?:ing)?\s+|usage\s+)?(?:cap|quota|limit|allowance)\b"
    r"|\bspend(?:ing)?\s+cap\b|billing_hard_limit|credit balance is too low"
    r"|insufficient credits|out of credits|out of extra usage|payment required|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)
INVALID_API_KEY_RE = re.compile(
    r"invalid[_ -]?(?:x-)?api[_ -]?key|incorrect\s+api\s+key"
    r"|api[_ ]key[_ ](?:not[_ ]valid|invalid|expired)|no\s+api\s+key\s+found\s+for\b",
    re.IGNORECASE,
)
SESSION_AUTH_EXPIRED_RE = re.compile(
    r"authentication[_ ](?:error|failed(?!\s+or\s+timed\s+out\b)|required|unavailable)"
    r"|token[_ ]expired|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b|\b(?:http|status)[_ =:]*401\b"
    r"|re-authenticate|please sign in|sign in again",
    re.IGNORECASE,
)
_PI_FAMILY_LABELS = {
    "deepseek": "DeepSeek",
    "openrouter": "OpenRouter",
    "moonshot": "Moonshot",
    "moonshotai": "Moonshot",
    "moonshotai-cn": "Moonshot",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "xai": "xAI",
    "groq": "Groq",
    "mistral": "Mistral",
    "kimi-coding": "Kimi",
    "github-copilot": "Copilot",
}
_SHARED_FAMILIES = {
    "antigravity": frozenset({"Gemini", "Claude"}),
    "codex": frozenset({"Codex", "Codex Spark"}),
    "claude": frozenset({"Claude Sonnet", "Claude Opus", "Claude Haiku"}),
    "pi": frozenset({"Google Ultra", "Codex", "Codex Spark", "DeepSeek", "Moonshot"}),
}
_GENERIC_POOL_TOKENS = frozenset(
    {"weekly", "5h", "daily", "session", "all", "claude", "code", "codex", "3p", "gemini"}
)
_BUCKET_PROBES = {
    "antigravity": ("gemini-pro", "claude-opus-4-6", "gpt-oss-120b"),
    "codex": ("gpt-5.4", "gpt-5.3-codex-spark"),
    "claude": ("claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5"),
}


class AccountLockTimeoutError(TimeoutError):
    """Raised on local account/singleflight lock contention — strictly distinct from genuine 401."""


class _LeaseAnchor(Protocol):
    @property
    def profile_id(self) -> str: ...
    @property
    def anchor_long_reset_at(self) -> int | None: ...
    @property
    def post_long_reset_turn_at(self) -> float | None: ...


class QuotaReading(BaseModel, frozen=True, allow_inf_nan=False):
    pool: str = Field(pattern=r"^[A-Za-z0-9_./-]+$")
    remaining: float
    unit: Literal["%", "USD", "CNY"] = "%"
    minutes: int | None = Field(default=None, gt=0)
    resets_at: int | None = None


class AccountQuota(BaseModel, frozen=True, allow_inf_nan=False):
    account: str
    checked: float
    readings: list[QuotaReading]
    next_probe_after: float = 0.0


@dataclass(frozen=True, slots=True)
class QuotaWindowPolicy:
    harness: str
    short_to_long_capacity_ratio: float | None
    lazy_countdown_ignition: bool
    default_short_window_seconds: float = 18_000.0
    default_long_window_seconds: float = 604_800.0
    burn_duration_per_short_window_seconds: float = 2_400.0


@dataclass(frozen=True, slots=True)
class ProfileRunwayAssessment:
    profile: SavedAccountProfile
    pi_tier: int
    has_quota_windows: bool
    snapshot_checked_at: float | None
    long_remaining_fraction: float | None
    short_remaining_fraction: float | None
    long_resets_at: int | None
    short_resets_at: int | None
    crossed_long_reset_at: int | None
    required_short_resets: int
    min_runway_seconds: float | None
    slack_seconds: float | None
    needs_long_ignition: bool
    needs_urgent_short_ignition: bool
    active_seat_count: float
    effective_deadline_at: float | None = None
    is_desktop_active: bool = False


_POLICIES: dict[str, QuotaWindowPolicy] = {
    "antigravity": QuotaWindowPolicy("antigravity", 0.225, True, 18_000.0, 604_800.0, 2_400.0),
    "claude": QuotaWindowPolicy("claude", None, False, 18_000.0, 604_800.0, 2_400.0),
    "codex": QuotaWindowPolicy("codex", None, False, 18_000.0, 604_800.0, 2_400.0),
    "pi": QuotaWindowPolicy("pi", None, False, 18_000.0, 2_592_000.0, 3_600.0),
}


def quota_window_policy_for_harness(harness_key: str) -> QuotaWindowPolicy:
    normalized = normalize_budget_harness_key(harness_key)
    return _POLICIES.get(normalized, QuotaWindowPolicy(normalized, None, False))


def seat_load_weight(workgroup_name: str, agent_name: str) -> float:
    """Return quota load weight (`0.25` for lightweight control seats, `1.0` for worker seats)."""
    group = workgroup_name.strip().lower()
    role = agent_name.strip().lower().rsplit("/", 1)[-1].split("-", 1)[0]
    return (
        _CONTROL_SEAT_LOAD_WEIGHT
        if (group in _CONTROL_GROUPS or role in _CONTROL_ROLES)
        else _WORKER_SEAT_LOAD_WEIGHT
    )


# -------------------------------------------------------------------------
# Fault classification & reset ETA parsing
# -------------------------------------------------------------------------


def is_lock_timeout_detail(detail: str) -> bool:
    return bool(detail and _LOCK_TIMEOUT_RE.search(detail))


def is_burst_rate_limit_fault(detail: str) -> bool:
    return bool(BURST_RATE_LIMIT_RE.search(detail)) and not bool(_HARD_QUOTA_RE.search(detail))


def parse_burst_retry_delay_seconds(detail: str) -> float | None:
    if (
        detail
        and (match := QUOTA_RESET_ETA_RE.search(detail))
        and (delay := _parse_reset_eta_seconds(match.group(1) or match.group(2) or "")) is not None
    ):
        return min(90.0, max(1.0, delay + 1.0))
    return None


def classify_profile_quota_or_auth_fault(detail: str) -> tuple[bool, bool]:
    """Return `(is_quota_fault, is_auth_fault)`, strictly excluding lock timeouts from 401 (#86)."""
    if is_lock_timeout_detail(detail):
        return False, False
    is_auth = bool(SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail))
    is_quota = not is_burst_rate_limit_fault(detail) and bool(
        QUOTA_EXHAUSTED_RE.search(detail) or GENERIC_QUOTA_EXCEEDED_RE.search(detail)
    )
    return is_quota, is_auth


def _parse_reset_eta_seconds(raw_eta: str) -> float | None:
    matches = _ETA_CHUNK_RE.findall(raw_eta.lower())
    total = sum(float(amount) * _UNIT_SECONDS[unit[0]] for amount, unit in matches)
    return float(math.ceil(total)) if matches and total > 0.0 else None


def compact_reset_eta(raw_eta: str) -> str:
    seconds = _parse_reset_eta_seconds(raw_eta)
    return format_compact_eta_seconds(seconds) if seconds is not None else "".join(raw_eta.split())


def format_compact_eta_seconds(seconds: float) -> str:
    total = max(1, round(seconds))
    if total >= 86400:
        days, rem = divmod(total, 86400)
        return f"{days}d{rem // 3600}h" if rem >= 3600 else f"{days}d"
    if total >= 3600:
        hours, rem = divmod(total, 3600)
        return f"{hours}h{rem // 60}m" if rem >= 60 else f"{hours}h"
    return f"{total // 60}m" if total >= 60 else f"{total}s"


def extract_quota_reset_timestamp(reason: str, *, now: float | None = None) -> float | None:
    if not reason:
        return None
    base_now = time.time() if now is None else now
    if (match := QUOTA_RESET_ETA_RE.search(reason)) and (
        delay := _parse_reset_eta_seconds(match.group(1) or match.group(2) or "")
    ) is not None:
        return base_now + delay
    if iso_match := _ISO_RESET_RE.search(reason):
        raw = iso_match.group(1).strip()
        raw = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
        with suppress(ValueError, OSError, OverflowError):
            parsed_dt = datetime.fromisoformat(raw)
            epoch = (parsed_dt if parsed_dt.tzinfo else parsed_dt.astimezone()).timestamp()
            if epoch > base_now:
                return epoch
            if base_now - epoch <= _ISO_CLOCK_SKEW_SECONDS:
                return base_now + _ISO_CLOCK_SKEW_COOLDOWN_SECONDS
    if clock_match := _CLOCK_RESET_RE.search(reason):
        hour_str, minute_str, meridiem_str, tz_str = clock_match.groups()
        if minute_str is not None or meridiem_str is not None:
            hour, minute, meridiem = (
                int(hour_str),
                int(minute_str or "0"),
                (meridiem_str or "").lower(),
            )
            if meridiem in ("am", "pm"):
                if not (1 <= hour <= 12 and 0 <= minute < 60):
                    return None
                hour = (0 if hour == 12 else hour) + (12 if meridiem == "pm" else 0)
            elif not (0 <= hour < 24 and 0 <= minute < 60):
                return None
            tz = (
                UTC
                if (tz_str or "").lower() in ("utc", "gmt")
                else datetime.now().astimezone().tzinfo
            )
            scheduled = datetime.fromtimestamp(base_now, tz=tz).replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
            return (
                scheduled + timedelta(days=1) if scheduled.timestamp() <= base_now else scheduled
            ).timestamp()
    return None


def extract_quota_reset_hint(reason: str, *, now: float | None = None) -> str | None:
    base_now = time.time() if now is None else now
    epoch = extract_quota_reset_timestamp(reason, now=base_now)
    return format_compact_eta_seconds(epoch - base_now) if epoch and epoch > base_now else None


# -------------------------------------------------------------------------
# 4-harness model-family classification & bucket matching
# -------------------------------------------------------------------------


def _normalize_quota_model_key(model: str | None) -> str:
    cleaned = (model or "").strip().lower().removesuffix("[1m]").strip()
    return _THINKING_SUFFIX_RE.sub("", cleaned).strip() or _WILD_MODEL_KEY


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _is_agy_third_party(key: str) -> bool:
    low = key.lower()
    return (
        low == _AGY_3P_POOL_KEY
        or "claude" in low
        or low.startswith(("3p/", "3p-", "3p_", "anthropic/", "openai/"))
        or bool(_word_tokens(low) & {"gpt", "o3", "o4", "3p"})
    )


def _is_codex_spark(key: str) -> bool:
    return key != _CODEX_STANDARD_POOL_KEY and (
        key == _CODEX_SPARK_POOL_KEY or bool(_word_tokens(key) & CODEX_SPARK_TIER_TOKENS)
    )


def _readonly_profile_dir(
    normalized: str,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> tuple[Path | None, bool]:
    default_dir = default_harness_config_dir(normalized, home=home)
    if profile_dir is not None:
        expanded = profile_dir.expanduser()
        if is_default_profile is not None:
            return expanded, is_default_profile
        is_def = expanded == default_dir
        if not is_def:
            with suppress(OSError):
                is_def = expanded.resolve() == default_dir.resolve()
        return expanded, is_def
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return None, bool(is_default_profile)
    effective = _resolve_effective_profile_id(normalized, profile_id, home)
    if effective == SIGNED_OUT_PROFILE_ID:
        return None, False
    iso_dir = isolated_profiles_directory(normalized, home=home) / effective
    if effective != "default" and _is_promoted_profile_dir(iso_dir):
        return iso_dir, (False if is_default_profile is None else is_default_profile)
    return default_dir, (
        effective == "default" if is_default_profile is None else is_default_profile
    )


def resolve_effective_harness_model(
    harness_key: str,
    model: str | None,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> str:
    normalized = normalize_budget_harness_key(harness_key)
    cleaned = _normalize_quota_model_key(model)
    config_dir, is_default = _readonly_profile_dir(
        normalized,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    if cleaned != _WILD_MODEL_KEY:
        if (
            normalized == "pi"
            and config_dir is not None
            and (
                adapted := adapt_pi_google_model_provider(cleaned, config_dir=config_dir, home=home)
            )
        ):
            return _normalize_quota_model_key(adapted)
        return cleaned
    if normalized == "antigravity":
        return "gemini-pro"
    if config_dir is None:
        return {
            "codex": "codex-main",
            "claude": "claude-sonnet",
            "pi": _GOOGLE_AI_ULTRA_POOL_KEY,
        }.get(normalized, normalized)
    default_dir = default_harness_config_dir(normalized, home=home)
    if normalized == "codex":
        cfg_file = (
            config_dir / "config.toml"
            if ((config_dir / "config.toml").is_file() or is_default)
            else default_dir / "config.toml"
        )
        if cfg_file.is_file():
            with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
                if (
                    isinstance(
                        raw_model := tomllib.loads(cfg_file.read_text(encoding="utf-8")).get(
                            "model"
                        ),
                        str,
                    )
                    and raw_model.strip()
                    and (norm_model := _normalize_quota_model_key(raw_model)) != _WILD_MODEL_KEY
                ):
                    return norm_model
        return "codex-main"
    settings_path = (
        config_dir / "settings.json"
        if ((config_dir / "settings.json").is_file() or is_default)
        else default_dir / "settings.json"
    )
    raw_settings = read_stat_cached_json(settings_path)
    settings: Mapping[str, object] = raw_settings if isinstance(raw_settings, Mapping) else {}
    if normalized == "claude":
        cfg_env: Mapping[str, object] = (
            raw_env if isinstance(raw_env := settings.get("env"), Mapping) else {}
        )
        candidates = (
            cfg_env.get("ANTHROPIC_MODEL"),
            os.environ.get("ANTHROPIC_MODEL") if is_default else None,
            settings.get("model"),
            cfg_env.get("ANTHROPIC_DEFAULT_MODEL"),
            os.environ.get("ANTHROPIC_DEFAULT_MODEL") if is_default else None,
        )
        for cand in candidates:
            if (
                isinstance(cand, str)
                and cand.strip()
                and (norm_model := _normalize_quota_model_key(cand)) != _WILD_MODEL_KEY
            ):
                return norm_model
        return "claude-sonnet"
    if normalized == "pi":
        def_prov, def_model = (
            str(settings.get("defaultProvider") or "").strip().lower(),
            str(settings.get("defaultModel") or "").strip(),
        )
        providers = configured_pi_providers(config_dir, include_ambient=is_default)
        if def_prov and def_model:
            combined = f"{def_prov}/{def_model}"
            return _normalize_quota_model_key(
                adapt_pi_google_model_provider(combined, config_dir=config_dir, home=home)
                or combined
            )
        if def_prov:
            if def_prov in ("google-ai-ultra", "google") and def_prov not in providers:
                alternate = "google" if def_prov == "google-ai-ultra" else "google-ai-ultra"
                if alternate in providers:
                    return f"{alternate}/*"
            return f"{def_prov}/*"
        return (
            _GOOGLE_AI_ULTRA_POOL_KEY
            if ("google-ai-ultra" in providers or len(providers) != 1)
            else f"{next(iter(providers))}/*"
        )
    return normalized


def resolve_quota_exhaustion_key(
    harness_key: str,
    model: str | None,
    *,
    runtime_model: str | None = None,
    reason: str = "",
    auth_expired: bool = False,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> str:
    if auth_expired or (bool(reason.strip()) and classify_profile_quota_or_auth_fault(reason)[1]):
        return _WILD_MODEL_KEY
    normalized = normalize_budget_harness_key(harness_key)
    configured = _normalize_quota_model_key(model)
    live = _normalize_quota_model_key(runtime_model) if runtime_model else ""
    if (
        configured == _WILD_MODEL_KEY
        and not reason.strip()
        and not live
        and normalized not in ISOLATED_PROFILE_HARNESSES
    ):
        return _WILD_MODEL_KEY
    effective = (
        live if (configured == _WILD_MODEL_KEY and live and live != _WILD_MODEL_KEY) else configured
    )
    reason_lower, reason_tokens = reason.lower(), _word_tokens(reason)
    if normalized == "antigravity":
        if effective == _WILD_MODEL_KEY:
            if any(w in reason_lower for w in ("claude", "anthropic", "openai")) or bool(
                reason_tokens & {"3p", "gpt", "o3", "o4"}
            ):
                return _AGY_3P_POOL_KEY
            return _AGY_GEMINI_POOL_KEY
        if _is_agy_third_party(effective):
            return _AGY_3P_POOL_KEY
        if "gemini" in effective or "gemma" in effective:
            return _AGY_GEMINI_POOL_KEY
        return effective
    if normalized == "pi":
        if live.startswith("google/"):
            return live
        if (
            configured == _GOOGLE_AI_ULTRA_POOL_KEY
            or configured.startswith("google-ai-ultra/")
            or live.startswith("google-ai-ultra/")
            or "google ai ultra" in reason_lower
            or "google-ai-ultra" in reason_lower
        ):
            return _GOOGLE_AI_ULTRA_POOL_KEY
        if configured == _WILD_MODEL_KEY:
            resolved = (
                live
                if (live and live != _WILD_MODEL_KEY)
                else resolve_effective_harness_model(
                    normalized,
                    None,
                    profile_id=profile_id,
                    profile_dir=profile_dir,
                    is_default_profile=is_default_profile,
                    home=home,
                )
            )
            return (
                _GOOGLE_AI_ULTRA_POOL_KEY if resolved.startswith("google-ai-ultra/") else resolved
            )
        return configured
    if configured == _WILD_MODEL_KEY:
        return (
            live
            if (live and live != _WILD_MODEL_KEY)
            else resolve_effective_harness_model(
                normalized,
                None,
                profile_id=profile_id,
                profile_dir=profile_dir,
                is_default_profile=is_default_profile,
                home=home,
            )
        )
    return configured


def classify_harness_model_quota_family(
    harness_key: str,
    model: str | None,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> str:
    normalized = normalize_budget_harness_key(harness_key)
    effective = resolve_effective_harness_model(
        normalized,
        model,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    tokens = _word_tokens(effective)
    if normalized == "codex":
        return "Codex Spark" if _is_codex_spark(effective) else "Codex"
    if normalized == "claude":
        if effective == "claude-opus/*" or ("opus" in tokens and effective != "opusplan"):
            return "Claude Opus"
        if effective == "claude-haiku/*" or "haiku" in tokens:
            return "Claude Haiku"
        if (
            effective in (_CLAUDE_DEFAULT_POOL_KEY, "claude-sonnet/*")
            or "claude" in tokens
            or effective in {"sonnet", "default", "best", "opusplan", "fable"}
        ):
            return "Claude Sonnet"
    if normalized == "pi":
        if effective in (_GOOGLE_AI_ULTRA_POOL_KEY, _PI_DEFAULT_POOL_KEY) or effective.startswith(
            "google-ai-ultra/"
        ):
            return "Google Ultra"
        if effective.startswith("google/"):
            return "Google Flash" if (tokens & GEMINI_FLASH_TIER_TOKENS) else "Google Pro"
        if effective.startswith("openai-codex/"):
            return "Codex Spark" if (tokens & CODEX_SPARK_TIER_TOKENS) else "Codex"
        if "/" in effective:
            prefix = effective.split("/", 1)[0].strip().lower()
            return _PI_FAMILY_LABELS.get(prefix) or (prefix.capitalize() if prefix else "Default")
        if mapped := _PI_FAMILY_LABELS.get(effective):
            return mapped
        if "gemini" in tokens:
            return "Google Ultra"
    if normalized == "antigravity" and _is_agy_third_party(effective):
        return "Claude"
    if effective == _AGY_GEMINI_POOL_KEY:
        return "Gemini"
    if normalized == "antigravity" and ("gemini" in tokens or "gemma" in tokens or not tokens):
        return "Gemini"
    if "gemini" in tokens or "gemma" in tokens:
        return "Gemini"
    if "claude" in tokens:
        return "Claude"
    if "gpt" in tokens or any(tok.startswith(("o1", "o3", "o4")) for tok in tokens):
        return "GPT"
    return (
        (effective.split("-", 1)[0].split("/", 1)[-1].capitalize() or "Default")
        if (effective and effective != _WILD_MODEL_KEY)
        else "Default"
    )


def _google_model_slug(key: str) -> str | None:
    for prefix in ("google-ai-ultra/", "google/"):
        if key.startswith(prefix) and (slug := key[len(prefix) :].strip()) and slug != "*":
            return slug
    return None


def _pool_key_matches(pool_key: str, model_key: str) -> bool:
    if not pool_key.endswith("/*"):
        return False
    is_gemini = (
        "gemini" in model_key
        or "gemma" in model_key
        or model_key.startswith(("google/", "google-ai-ultra/"))
    )
    if pool_key == _AGY_GEMINI_POOL_KEY:
        return is_gemini and not _is_agy_third_party(model_key)
    if pool_key == _AGY_3P_POOL_KEY:
        return _is_agy_third_party(model_key)
    if pool_key == _CODEX_SPARK_POOL_KEY:
        return _is_codex_spark(model_key)
    if pool_key == _CODEX_STANDARD_POOL_KEY:
        return not _is_codex_spark(model_key)
    if pool_key == _CLAUDE_DEFAULT_POOL_KEY:
        return "claude" in model_key or bool(_word_tokens(model_key) & {"opus", "sonnet", "haiku"})
    if pool_key in ("claude-opus/*", "claude-sonnet/*", "claude-haiku/*"):
        return pool_key.removeprefix("claude-").removesuffix("/*") in _word_tokens(model_key)
    if pool_key == _PI_DEFAULT_POOL_KEY:
        return model_key == _WILD_MODEL_KEY
    return model_key.startswith(pool_key[:-1]) or (
        pool_key == _GOOGLE_AI_ULTRA_POOL_KEY
        and "/" not in model_key
        and model_key in _GOOGLE_AI_ULTRA_MODELS
    )


def models_match_quota_key(configured_model: str | None, recorded_key: str) -> bool:
    recorded, configured = (
        _normalize_quota_model_key(recorded_key),
        _normalize_quota_model_key(configured_model),
    )
    if recorded == _WILD_MODEL_KEY or configured == recorded:
        return True
    if configured == _WILD_MODEL_KEY:
        return not (
            recorded in (_AGY_3P_POOL_KEY, _CODEX_SPARK_POOL_KEY)
            or _is_codex_spark(recorded)
            or (
                recorded.startswith("claude-")
                and recorded != _CLAUDE_DEFAULT_POOL_KEY
                and recorded.endswith("/*")
            )
        )
    if _pool_key_matches(recorded, configured) or _pool_key_matches(configured, recorded):
        return True
    if (
        (cfg_slug := _google_model_slug(configured))
        and (rec_slug := _google_model_slug(recorded))
        and cfg_slug == rec_slug
    ):
        return True
    return configured.endswith(f"/{recorded}") or recorded.endswith(f"/{configured}")


def harness_model_matches_quota_key(
    harness_key: str,
    configured_model: str | None,
    recorded_key: str,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> bool:
    normalized, recorded = (
        normalize_budget_harness_key(harness_key),
        _normalize_quota_model_key(recorded_key),
    )
    if recorded == _WILD_MODEL_KEY:
        return True
    effective = resolve_effective_harness_model(
        normalized,
        configured_model,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    if (
        normalized == "pi"
        and (cfg_slug := _google_model_slug(effective))
        and (rec_slug := _google_model_slug(recorded))
        and cfg_slug == rec_slug
    ):
        return True
    if shared := _SHARED_FAMILIES.get(normalized):
        cfg_fam = classify_harness_model_quota_family(
            normalized,
            effective,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default_profile,
            home=home,
        )
        rec_fam = classify_harness_model_quota_family(
            normalized,
            recorded,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default_profile,
            home=home,
        )
        if cfg_fam in shared or rec_fam in shared:
            return cfg_fam == rec_fam
    return models_match_quota_key(effective, recorded)


def quota_pool_matches_model(pool: str, model: str | None, *, harness: str | None = None) -> bool:
    pool_lower = pool.lower().strip()
    norm_harness = normalize_budget_harness_key(harness) if harness else ""
    model_clean = (
        (
            (model or "").strip()
            or (resolve_effective_harness_model(norm_harness, None) if norm_harness else "")
        )
        .lower()
        .removesuffix("[1m]")
        .strip()
    )
    model_tokens, pool_tokens = _word_tokens(model_clean), _word_tokens(pool_lower)
    if "bengalfox" in model_tokens:
        model_tokens = (model_tokens - {"bengalfox"}) | {"spark"}
    if "bengalfox" in pool_tokens:
        pool_tokens = (pool_tokens - {"bengalfox"}) | {"spark"}
    if "spark" in pool_tokens:
        return "spark" in model_tokens
    if pool_lower == "codex":
        return "spark" not in model_tokens and (
            not model_tokens
            or not norm_harness
            or norm_harness in ("codex", "pi")
            or bool(model_tokens & {"codex", "gpt", "o1", "o3", "o4"})
        )
    if pool_lower == "claude":
        return (
            not model_tokens
            or not norm_harness
            or norm_harness == "claude"
            or "claude" in model_tokens
            or model_clean == _AGY_3P_POOL_KEY
        )
    if not model_tokens:
        if (
            pool_lower == "3p"
            or pool_lower.startswith(("3p-", "3p_", "claude-", "claude_"))
            or bool(pool_tokens & {"opus", "haiku"})
        ):
            return False
        extra = pool_tokens - _GENERIC_POOL_TOKENS
        return (
            (norm_harness == "antigravity" or not extra or "pro" in extra)
            if (pool_lower == "gemini" or pool_lower.startswith(("gemini-", "gemini_")))
            else not extra
        )
    if claude_tiers := (pool_tokens & {"opus", "sonnet", "haiku"}):
        return (
            False
            if (model_tokens & {"gemini", "gemma"})
            else (model_clean == _AGY_3P_POOL_KEY or bool(claude_tiers & model_tokens))
        )
    if pool_lower == "gemini" or pool_lower.startswith(("gemini-", "gemini_")):
        if not (model_tokens & {"gemini", "gemma"}):
            return False
        if norm_harness == "antigravity":
            return True
        extra = pool_tokens - _GENERIC_POOL_TOKENS
        if not extra:
            return True
        return (
            bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
            if "flash" in extra
            else (
                not bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
                if "pro" in extra
                else bool(extra & model_tokens)
            )
        )
    if pool_lower == "3p" or pool_lower.startswith(("3p-", "3p_", "claude-", "claude_")):
        if model_tokens & {"gemini", "gemma"}:
            return False
        extra = pool_tokens - {"3p", "claude", "code", "weekly", "5h", "daily", "session", "all"}
        return model_clean == _AGY_3P_POOL_KEY or not extra or bool(extra & model_tokens)
    if extra := (pool_tokens - _GENERIC_POOL_TOKENS):
        return bool(extra & model_tokens)
    pool_compact, model_compact = (
        "".join(re.findall(r"[a-z0-9]+", pool_lower)),
        "".join(re.findall(r"[a-z0-9]+", model_clean)),
    )
    return bool(pool_compact and (pool_compact in model_compact or model_compact in pool_compact))


def currency_pool_matches_model(
    pool: str, model: str | None, *, profile_dir: Path | None = None
) -> bool:
    effective = (model or "").strip()
    if (
        not effective
        and profile_dir is not None
        and isinstance(settings := read_stat_cached_json(profile_dir / "settings.json"), Mapping)
    ):
        effective = str(settings.get("defaultProvider") or "").strip()
    provider, key_lower = pool.split("/", 1)[0].strip().lower(), effective.lower()
    if not provider or not key_lower:
        return False
    if provider in ("moonshotai", "moonshotai-cn"):
        return key_lower in ("moonshot", "moonshotai", "moonshotai-cn") or key_lower.startswith(
            ("moonshot/", "moonshotai/", "moonshotai-cn/")
        )
    return key_lower == provider or key_lower.startswith(f"{provider}/")


# -------------------------------------------------------------------------
# Exhaustion ledger (`quota_state.json`)
# -------------------------------------------------------------------------


def _valid_epoch(value: object, *, after: float = 0.0) -> float | None:
    if (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > after
    ):
        return float(value)
    return None


def _load_locked_quota_ledger(
    normalized: str, *, now: float, grace_seconds: float = 0.0, home: Path | None = None
) -> tuple[dict[str, dict[str, dict[str, object]]], bool]:
    """Read and prune `quota_state.json` directly from disk (uncached) while holding the ledger lock."""
    raw = read_json_object(_quota_state_path(normalized, home=home))
    profiles_map = raw.get("profiles") if isinstance(raw, Mapping) else None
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
            reset_at = _valid_epoch(entry.get("resets_at"))
            if reset_at is not None:
                if reset_at + grace_seconds <= now:
                    mutated = True
                    continue
            else:
                exhausted_at = _valid_epoch(entry.get("exhausted_at"))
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


def _persist_quota_state(
    normalized: str,
    profiles_map: Mapping[str, Mapping[str, Mapping[str, object]]],
    *,
    home: Path | None = None,
) -> None:
    path = _quota_state_path(normalized, home=home)
    try:
        if not profiles_map:
            path.unlink(missing_ok=True)
        else:
            write_private_text(
                path,
                json.dumps(
                    {"profiles": {p: dict(b) for p, b in profiles_map.items()}},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
            )
    except OSError as error:
        logger.warning("Failed to persist quota state at {}: {}", path, error)
    finally:
        invalidate_stat_cached_json(path)


def record_profile_quota_exhausted(
    harness_key: str,
    profile_id: str,
    *,
    model: str | None,
    reason: str,
    resets_at: float | None,
    runtime_model: str | None = None,
    auth_expired: bool = False,
    identity: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> float | None:
    if is_lock_timeout_detail(reason) and not auth_expired:
        return None
    normalized, clean_id, base_now = (
        normalize_budget_harness_key(harness_key),
        profile_id.strip() or "default",
        time.time() if now is None else now,
    )
    with exclusive_file_lock(
        account_profile_lock_path(normalized, "quota_state", scope="ledger", home=home)
    ):
        state, _ = _load_locked_quota_ledger(
            normalized, now=base_now, grace_seconds=86400.0, home=home
        )
        bucket = state.setdefault(clean_id, {})
        recorded_id = (
            identity.strip().lower()
            if identity is not None
            else (
                _current_default_profile_identity(normalized, home=home)
                if clean_id == "default"
                else ""
            )
        )
        if clean_id == "default" and recorded_id:
            for key in [
                k
                for k, v in bucket.items()
                if (prev_id := str(v.get("identity") or "").strip().lower())
                and prev_id != recorded_id
            ]:
                bucket.pop(key, None)
        model_key = resolve_quota_exhaustion_key(
            normalized,
            model,
            runtime_model=runtime_model,
            reason=reason,
            auth_expired=auth_expired,
            profile_id=clean_id,
            home=home,
        )
        valid_reset = _valid_epoch(resets_at, after=base_now) or _valid_epoch(
            (bucket.get(model_key) or {}).get("resets_at"), after=base_now
        )
        entry: dict[str, object] = {
            "exhausted_at": base_now,
            "resets_at": valid_reset,
            "reason": reason.strip()[:500],
        }
        if auth_expired:
            entry["auth_expired"] = True
            entry["cred_mtime_ns"] = _profile_credential_mtime_ns(normalized, clean_id, home=home)
        if recorded_id:
            entry["identity"] = recorded_id
        bucket[model_key] = entry
        if (
            not auth_expired
            and model is not None
            and not harness_model_matches_quota_key(
                normalized, model, model_key, profile_id=clean_id, home=home
            )
        ):
            bucket[_normalize_quota_model_key(model)] = dict(entry)
        _persist_quota_state(normalized, state, home=home)
    return valid_reset


def clear_profile_quota_exhaustion(
    harness_key: str,
    profile_id: str,
    *,
    model: str | None = None,
    exact_key: str | None = None,
    only_unknown_reset: bool = False,
    only_expired_reset: bool = False,
    preserve_auth_expired: bool = False,
    max_exhausted_at: float | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> None:
    normalized, clean_id, base_now = (
        normalize_budget_harness_key(harness_key),
        profile_id.strip() or "default",
        time.time() if now is None else now,
    )
    with exclusive_file_lock(
        account_profile_lock_path(normalized, "quota_state", scope="ledger", home=home)
    ):
        state, mutated = _load_locked_quota_ledger(
            normalized, now=base_now, grace_seconds=86400.0, home=home
        )
        target_ids = [clean_id]
        if normalized in ISOLATED_PROFILE_HARNESSES:
            fingerprint = inspect_profile_directory(
                normalized,
                resolve_profile_config_dir(normalized, clean_id, home=home),
                is_default=(clean_id == "default"),
                home=home,
            ).fingerprint
            if fingerprint:
                for other_id in list(state):
                    if other_id in target_ids:
                        continue
                    other_dir = (
                        default_harness_config_dir(normalized, home=home)
                        if other_id == "default"
                        else isolated_profiles_directory(normalized, home=home) / other_id
                    )
                    if other_id != "default" and not _is_promoted_profile_dir(other_dir):
                        continue
                    other_fp = inspect_profile_directory(
                        normalized,
                        other_dir,
                        is_default=(other_id == "default"),
                        home=home,
                    ).fingerprint
                    if other_fp == fingerprint:
                        target_ids.append(other_id)
        for target_id in target_ids:
            if bucket := state.get(target_id):
                for key in list(bucket):
                    row = bucket[key]
                    raw_reset, exhausted_at = (
                        row.get("resets_at"),
                        _valid_epoch(row.get("exhausted_at")),
                    )
                    if preserve_auth_expired and row.get("auth_expired") is True:
                        continue
                    if exact_key is not None and key != exact_key:
                        continue
                    if model is not None and not harness_model_matches_quota_key(
                        normalized, model, key, profile_id=target_id, home=home
                    ):
                        continue
                    if only_unknown_reset and raw_reset is not None:
                        continue
                    if only_expired_reset and (
                        raw_reset is None or _valid_epoch(raw_reset, after=base_now) is not None
                    ):
                        continue
                    if (
                        max_exhausted_at is not None
                        and exhausted_at is not None
                        and exhausted_at > max_exhausted_at
                    ):
                        continue
                    bucket.pop(key, None)
                    mutated = True
                if not bucket:
                    state.pop(target_id, None)
                    mutated = True
        if mutated:
            _persist_quota_state(normalized, state, home=home)


def profile_exhausted_models(
    harness_key: str,
    profile_id: str,
    *,
    include_auth_expired: bool = True,
    now: float | None = None,
    home: Path | None = None,
) -> tuple[tuple[str, float | None], ...]:
    return _read_profile_exhausted_tuples(
        harness_key, profile_id, include_auth_expired=include_auth_expired, now=now, home=home
    )


def is_profile_model_exhausted(
    harness_key: str,
    profile_id: str,
    model: str | None,
    *,
    now: float | None = None,
    home: Path | None = None,
) -> bool:
    clean_id = profile_id.strip() or "default"
    return any(
        harness_model_matches_quota_key(harness_key, model, key, profile_id=clean_id, home=home)
        for key, _ in profile_exhausted_models(harness_key, clean_id, now=now, home=home)
    )


def earliest_profile_quota_reset(
    harness_key: str,
    *,
    model: str | None = None,
    candidate_models: Sequence[str | None] | None = None,
    max_exhausted_at: float | None = None,
    profile_ids: Collection[str] | None = None,
    home: Path | None = None,
) -> tuple[str, float] | None:
    normalized, cutoff = (
        normalize_budget_harness_key(harness_key),
        max_exhausted_at if max_exhausted_at is not None else time.time(),
    )
    allowed = (
        {pid.strip() for pid in profile_ids if pid and pid.strip()}
        if profile_ids is not None
        else None
    )
    entries = (
        [
            (prof.profile_id, prof.exhausted_models)
            for prof in list_account_profiles(normalized, home=home, now=cutoff)
            if allowed is None or prof.profile_id in allowed
        ]
        if normalized in ISOLATED_PROFILE_HARNESSES
        else [("default", profile_exhausted_models(normalized, "default", now=cutoff, home=home))]
    )
    target_models = tuple(candidate_models) if candidate_models else (model,)
    best: tuple[str, float] | None = None
    for profile_id, exhausted in entries:
        for target_model in target_models:
            hits = [
                reset_at
                for key, reset_at in exhausted
                if harness_model_matches_quota_key(
                    normalized, target_model, key, profile_id=profile_id, home=home
                )
            ]
            if hits and all(reset_at is not None for reset_at in hits):
                unlock_at = max(reset_at for reset_at in hits if reset_at is not None)
                if best is None or unlock_at < best[1]:
                    best = (profile_id, unlock_at)
    return best


# -------------------------------------------------------------------------
# High-level snapshot API for `quota_monitor` & waterfall
# -------------------------------------------------------------------------


def _quota_snapshot_path(
    normalized: str, profile_id: str | None = None, *, home: Path | None = None
) -> Path:
    effective_id = (
        (profile_id.strip() or "default")
        if profile_id is not None
        else (
            active_account_profile_id(normalized, home=home)
            if normalized in ISOLATED_PROFILE_HARNESSES
            else "default"
        )
    )
    stem = (
        normalized
        if effective_id in ("default", SIGNED_OUT_PROFILE_ID)
        else f"{normalized}--{effective_id}"
    )
    return state_root_for_home(home) / "subscription_quota" / f"{stem}.json"


def _compute_jittered_ttl_seconds(
    account: str,
    checked: float,
    *,
    base_seconds: float = CACHE_SECONDS,
    jitter_range: tuple[float, float] = _CACHE_JITTER_RANGE,
) -> float:
    unit = (
        int.from_bytes(sha256(f"{account}:{checked:.3f}".encode()).digest()[:4], "big") / 0xFFFFFFFF
    )
    return base_seconds * (jitter_range[0] + (jitter_range[1] - jitter_range[0]) * unit)


def _effective_next_probe_after(snapshot: AccountQuota) -> float:
    return (
        snapshot.next_probe_after
        if snapshot.next_probe_after > snapshot.checked
        else snapshot.checked + _compute_jittered_ttl_seconds(snapshot.account, snapshot.checked)
    )


def should_refresh_active_burn_snapshot(
    snapshot: AccountQuota | None,
    *,
    is_actively_occupied: bool,
    now: float,
    min_checked_at: float = 0.0,
    active_weighted_load: float = 0.0,
) -> bool:
    """Decide whether a quota snapshot needs a jittered refresh (#47 active-burn guard)."""
    if snapshot is None:
        return True
    if min_checked_at > 0.0:
        return snapshot.checked < min_checked_at
    if any(
        r.resets_at is not None and snapshot.checked < r.resets_at <= now for r in snapshot.readings
    ):
        return True
    if active_weighted_load >= HEAVY_ACTIVE_BURN_SEAT_THRESHOLD:
        heavy_ttl = _compute_jittered_ttl_seconds(
            snapshot.account,
            snapshot.checked,
            base_seconds=HEAVY_ACTIVE_BURN_REFRESH_SECONDS,
            jitter_range=_HEAVY_ACTIVE_BURN_JITTER_RANGE,
        )
        return (now - snapshot.checked) >= heavy_ttl
    if now < _effective_next_probe_after(snapshot):
        return False
    if is_actively_occupied or active_weighted_load > 0.0:
        ttl = _compute_jittered_ttl_seconds(
            snapshot.account,
            snapshot.checked,
            base_seconds=_ACTIVE_BURN_REFRESH_SECONDS,
            jitter_range=_ACTIVE_BURN_REFRESH_JITTER_RANGE,
        )
        return (now - snapshot.checked) >= ttl
    return False


def should_probe_profile_quota(
    harness_key: str,
    profile: SavedAccountProfile,
    *,
    active_profile_ids: Collection[str],
    now: float,
    min_checked_at: float = 0.0,
    active_profile_loads: Mapping[str, float] | None = None,
    home: Path | None = None,
) -> bool:
    """Public high-level helper for `quota_monitor.py`: decide whether `profile` needs a live probe."""
    normalized = normalize_budget_harness_key(harness_key)
    raw_snap = _read_raw_cached_account_quota(
        normalized,
        profile_id=profile.profile_id,
        expected_key=profile.quota_account_key or None,
        home=home,
    )
    weighted_load = (
        float(active_profile_loads.get(profile.profile_id, 0.0))
        if active_profile_loads is not None
        else 0.0
    )
    return should_refresh_active_burn_snapshot(
        raw_snap,
        is_actively_occupied=(profile.profile_id in active_profile_ids or weighted_load > 0.0),
        now=now,
        min_checked_at=min_checked_at,
        active_weighted_load=weighted_load,
    )


def read_fresh_quota_snapshot(
    harness_key: str,
    *,
    profile_id: str | None = None,
    expected_key: str,
    requested_at: float = 0.0,
    home: Path | None = None,
) -> AccountQuota | None:
    """Public high-level helper for `quota_monitor.py`: return fresh reconciled & overlaid snapshot."""
    normalized = normalize_budget_harness_key(harness_key)
    snap = _read_raw_cached_account_quota(
        normalized, profile_id=profile_id, expected_key=expected_key, home=home
    )
    now = time.time()
    if (
        snap is None
        or not (requested_at <= snap.checked <= now)
        or now >= _effective_next_probe_after(snap)
        or any(r.resets_at is not None and r.resets_at <= now for r in snap.readings)
    ):
        return None
    _reconcile_quota_state_from_readings(normalized, profile_id, snap, home=home)
    return _overlay_recorded_exhaustion(normalized, profile_id, snap, home=home, now=now)


def persist_quota_snapshot(
    harness_key: str,
    *,
    profile_id: str | None = None,
    account_id_key: str,
    readings: Sequence[QuotaReading],
    checked_at: float | None = None,
    home: Path | None = None,
) -> AccountQuota:
    """Public high-level helper for `quota_monitor.py`: write, reconcile, and overlay one snapshot."""
    normalized = normalize_budget_harness_key(harness_key)
    now = time.time() if checked_at is None else checked_at
    valid = [row for row in readings if row.resets_at is None or row.resets_at > now]
    result = AccountQuota(
        account=account_id_key,
        checked=now,
        readings=valid,
        next_probe_after=now + _compute_jittered_ttl_seconds(account_id_key, now),
    )
    path = _quota_snapshot_path(normalized, profile_id, home=home)
    write_private_text(path, result.model_dump_json())
    invalidate_stat_cached_json(path)
    _reconcile_quota_state_from_readings(normalized, profile_id, result, home=home)
    return _overlay_recorded_exhaustion(normalized, profile_id, result, home=home, now=now)


def depleted_quota_reset_timestamp(
    quota: AccountQuota | None, *, model: str | None, now: float, harness: str | None = None
) -> float | None:
    """Public high-level helper for `quota_monitor.py`: latest reset epoch among depleted matching buckets."""
    if quota is None:
        return None
    matched = [
        r.resets_at
        for r in quota.readings
        if r.unit == "%"
        and r.remaining <= _DEPLETED_PCT
        and r.resets_at is not None
        and r.resets_at > now
        and quota_pool_matches_model(r.pool, model, harness=harness)
    ]
    return float(max(matched)) if matched else None


def _read_raw_cached_account_quota(
    normalized: str,
    *,
    profile_id: str | None = None,
    expected_key: str | None = None,
    home: Path | None = None,
) -> AccountQuota | None:
    key = (
        expected_key
        if expected_key is not None
        else _quota_login_key(normalized, profile_id, home=home)
    )
    if not key or not isinstance(
        raw := read_stat_cached_json(_quota_snapshot_path(normalized, profile_id, home=home)),
        Mapping,
    ):
        return None
    with suppress(ValueError):
        snap = AccountQuota.model_validate(raw)
        return snap if snap.account == key else None
    return None


def _overlay_recorded_exhaustion(
    normalized: str,
    profile_id: str | None,
    snapshot: AccountQuota,
    *,
    home: Path | None = None,
    now: float,
) -> AccountQuota:
    effective_id = _resolve_effective_profile_id(normalized, profile_id, home)
    if not snapshot.readings or effective_id == SIGNED_OUT_PROFILE_ID:
        return snapshot
    exhausted = profile_exhausted_models(normalized, effective_id, now=now, home=home)
    if not exhausted:
        return snapshot
    wildcard_resets = [r for k, r in exhausted if k == "*"]
    probes = _BUCKET_PROBES.get(normalized, ())

    def _is_active_depleted(row: QuotaReading) -> bool:
        return row.remaining <= _DEPLETED_PCT and (row.resets_at is None or row.resets_at > now)

    def _is_long_bucket(row: QuotaReading) -> bool:
        if row.minutes is not None:
            return row.minutes >= 1440 or (
                row.resets_at is not None and (row.resets_at - now) > 86400.0
            )
        return row.resets_at is None or (row.resets_at - now) > 86400.0

    # First pass: classify each reading's match against ledger exhaustions and its model-scope key.
    evaluations: list[tuple[QuotaReading, bool, list[int], frozenset[str]]] = []
    for row in snapshot.readings:
        resets: list[int] = []
        matched = False
        scope_keys: frozenset[str] = frozenset()
        if row.unit == "%":
            governed = [
                rep for rep in probes if quota_pool_matches_model(row.pool, rep, harness=normalized)
            ]
            if governed:
                scope_keys = frozenset(governed)
            else:
                non_generic = _word_tokens(row.pool) - _GENERIC_POOL_TOKENS
                scope_keys = frozenset(non_generic) or frozenset({row.pool.lower()})
        else:
            governed = []

        if wildcard_resets:
            matched, resets = True, [int(t) for t in wildcard_resets if t is not None and t > now]
        elif row.unit != "%":
            if hits := [r for k, r in exhausted if currency_pool_matches_model(row.pool, k)]:
                matched, resets = True, [int(t) for t in hits if t is not None and t > now]
        elif governed:
            per_probe = [
                [
                    r
                    for k, r in exhausted
                    if harness_model_matches_quota_key(
                        normalized, rep, k, profile_id=effective_id, home=home
                    )
                ]
                for rep in governed
            ]
            if all(per_probe):
                matched = True
                unlocks = [
                    max(int(t) for t in matches if t is not None and t > now)
                    for matches in per_probe
                    if any(t is not None and t > now for t in matches)
                ]
                resets = [min(unlocks)] if unlocks else []
        elif _word_tokens(row.pool) - _GENERIC_POOL_TOKENS and (
            hits := [
                r for k, r in exhausted if quota_pool_matches_model(row.pool, k, harness=normalized)
            ]
        ):
            matched, resets = True, [int(t) for t in hits if t is not None and t > now]
        evaluations.append((row, matched, resets, scope_keys))

    updated: list[QuotaReading] = []
    changed = False
    for row, matched, resets, scope_keys in evaluations:
        if not matched:
            updated.append(row)
            continue
        if row.unit != "%":
            override_reset = max(
                [*([row.resets_at] if row.resets_at and row.resets_at > now else []), *resets],
                default=row.resets_at,
            )
            if row.remaining > 0.0 or override_reset != row.resets_at:
                updated.append(
                    row.model_copy(update={"remaining": 0.0, "resets_at": override_reset})
                )
                changed = True
            else:
                updated.append(row)
            continue

        if _is_active_depleted(row):
            override_reset = max(
                [*([row.resets_at] if row.resets_at and row.resets_at > now else []), *resets],
                default=row.resets_at,
            )
        else:
            overlapping = [
                other_row
                for other_row, other_matched, _, other_scope in evaluations
                if other_matched and other_row.unit == "%" and bool(scope_keys & other_scope)
            ]
            # Never zero out a healthy bucket when an overlapping bucket is already depleted.
            if any(_is_active_depleted(other) for other in overlapping):
                updated.append(row)
                continue
            if _is_long_bucket(row):
                # Prefer overlaying an overlapping short bucket; never fabricate a multi-day reset
                # from a healthy weekly bucket.
                if any(not _is_long_bucket(other) for other in overlapping):
                    updated.append(row)
                    continue
                override_reset = max(resets) if resets else None
            else:
                override_reset = max(
                    [*([row.resets_at] if row.resets_at and row.resets_at > now else []), *resets],
                    default=row.resets_at,
                )

        if row.remaining > 0.0 or override_reset != row.resets_at:
            updated.append(row.model_copy(update={"remaining": 0.0, "resets_at": override_reset}))
            changed = True
        else:
            updated.append(row)
    return snapshot.model_copy(update={"readings": updated}) if changed else snapshot


def peek_cached_account_quota(
    harness: str,
    *,
    profile_id: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> AccountQuota | None:
    normalized, base_now = (
        normalize_budget_harness_key(harness),
        time.time() if now is None else now,
    )
    snap = _read_raw_cached_account_quota(normalized, profile_id=profile_id, home=home)
    if snap is None or not (0.0 < snap.checked <= base_now + 5.0):
        return None
    overlaid = _overlay_recorded_exhaustion(normalized, profile_id, snap, home=home, now=base_now)
    valid = [r for r in overlaid.readings if r.resets_at is None or r.resets_at > base_now]
    if valid:
        return (
            overlaid
            if len(valid) == len(overlaid.readings)
            else overlaid.model_copy(update={"readings": valid})
        )
    return (
        overlaid
        if (not overlaid.readings and base_now < _effective_next_probe_after(overlaid))
        else None
    )


def _is_desktop_active_profile(
    normalized: str,
    profile: SavedAccountProfile,
    *,
    desktop_identity: tuple[str, str] | None = None,
    home: Path | None = None,
) -> bool:
    if normalized != "antigravity":
        return False
    desktop_fp, desktop_email = (
        desktop_identity
        if desktop_identity is not None
        else _desktop_agy_identity_fingerprint(home=home)
    )
    if not desktop_fp:
        return False
    return bool(
        (profile.fingerprint and profile.fingerprint == desktop_fp)
        or (desktop_email and profile.label.strip().lower() == desktop_email)
    )


def has_depleted_model_bucket(
    harness_key: str,
    profile: SavedAccountProfile | None,
    *,
    target_models: Sequence[str | None] = (None,),
    quota_override: AccountQuota | None = None,
    home: Path | None = None,
    now: float | None = None,
    future_resets_out: list[float] | None = None,
) -> bool:
    normalized, base_now = (
        normalize_budget_harness_key(harness_key),
        time.time() if now is None else now,
    )
    profile_id = profile.profile_id if profile else None
    profile_dir = profile.config_directory if profile else None
    is_default = (profile.profile_id == "default") if profile else None
    effective_models = tuple(
        resolve_effective_harness_model(
            normalized,
            m,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default,
            home=home,
        )
        for m in target_models
    )
    depleted = False
    if profile is not None:
        combined = dict(profile.exhausted_models)
        for key, reset_at in profile_exhausted_models(
            normalized, profile.profile_id, now=base_now, home=home
        ):
            prev = combined.get(key)
            if key not in combined or (reset_at is not None and (prev is None or reset_at > prev)):
                combined[key] = reset_at
        for key, reset_at in combined.items():
            if (reset_at is None or reset_at > base_now) and any(
                harness_model_matches_quota_key(
                    normalized,
                    em,
                    key,
                    profile_id=profile.profile_id,
                    profile_dir=profile_dir,
                    is_default_profile=is_default,
                    home=home,
                )
                for em in effective_models
            ):
                depleted = True
                if future_resets_out is not None and reset_at is not None and reset_at > base_now:
                    future_resets_out.append(reset_at)
    cached = (
        quota_override
        if quota_override is not None
        else (
            peek_cached_account_quota(
                normalized, profile_id=profile.profile_id, home=home, now=base_now
            )
            if profile
            else None
        )
    )
    if cached is not None:
        for row in cached.readings:
            if row.resets_at is not None and row.resets_at <= base_now:
                continue
            matched = (
                any(
                    quota_pool_matches_model(row.pool, m, harness=normalized)
                    for m in effective_models
                )
                if row.unit == "%"
                else any(
                    currency_pool_matches_model(row.pool, m, profile_dir=profile_dir)
                    for m in effective_models
                )
            )
            if matched and (
                (row.unit == "%" and row.remaining <= _DEPLETED_PCT)
                or (row.unit != "%" and row.remaining <= 0.0)
            ):
                depleted = True
                if (
                    future_resets_out is not None
                    and row.resets_at is not None
                    and row.resets_at > base_now
                ):
                    future_resets_out.append(float(row.resets_at))
    return depleted


def is_profile_quota_healthy(
    harness_key: str,
    profile: SavedAccountProfile,
    *,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    return (
        evaluate_profile_runway_slack(
            harness_key,
            profile,
            model=model,
            home=home,
            now=now,
        )
        is not None
    )


def evaluate_profile_runway_slack(
    harness_key: str,
    profile: SavedAccountProfile,
    *,
    model: str | None = None,
    lease: _LeaseAnchor | None = None,
    active_seat_count: float = 0.0,
    desktop_identity: tuple[str, str] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> ProfileRunwayAssessment | None:
    """Evaluate waterfall `min(weekly_reset, membership_expires_at)` runway slack for an account profile."""
    normalized, base_now, is_default = (
        normalize_budget_harness_key(harness_key),
        time.time() if now is None else now,
        profile.profile_id == "default",
    )
    effective_model = resolve_effective_harness_model(
        normalized,
        model,
        profile_id=profile.profile_id,
        profile_dir=profile.config_directory,
        is_default_profile=is_default,
        home=home,
    )
    if profile.membership_expires_at is not None and profile.membership_expires_at <= base_now:
        return None
    if any(
        (reset_at is None or reset_at > base_now)
        and harness_model_matches_quota_key(
            normalized,
            effective_model,
            k,
            profile_id=profile.profile_id,
            profile_dir=profile.config_directory,
            is_default_profile=is_default,
            home=home,
        )
        for k, reset_at in profile.exhausted_models
    ) or is_profile_model_exhausted(
        normalized, profile.profile_id, effective_model, now=base_now, home=home
    ):
        return None
    if (pi_tier := _pi_profile_model_tier(profile, model) if normalized == "pi" else 0) is None:
        return None

    desktop_active = _is_desktop_active_profile(
        normalized, profile, desktop_identity=desktop_identity, home=home
    )
    policy = quota_window_policy_for_harness(normalized)
    raw_snap = _read_raw_cached_account_quota(
        normalized,
        profile_id=profile.profile_id,
        expected_key=profile.quota_account_key or None,
        home=home,
    )
    checked_at = (
        raw_snap.checked
        if (raw_snap is not None and 0.0 < raw_snap.checked <= base_now + 5.0)
        else None
    )
    overlaid = (
        _overlay_recorded_exhaustion(
            normalized, profile.profile_id, raw_snap, home=home, now=base_now
        )
        if (raw_snap and checked_at)
        else None
    )

    active_pct: list[QuotaReading] = []
    expired_long: list[int] = []
    if overlaid is not None:
        for row in overlaid.readings:
            if row.unit != "%":
                if row.remaining <= 0.0 and currency_pool_matches_model(
                    row.pool, effective_model, profile_dir=profile.config_directory
                ):
                    return None
                continue
            if not quota_pool_matches_model(row.pool, effective_model, harness=normalized):
                continue
            if row.resets_at is None or row.resets_at > base_now:
                active_pct.append(row)
            elif row.minutes is None or row.minutes >= 1440:
                expired_long.append(row.resets_at)

    for window in active_pct:
        if window.remaining <= _DEPLETED_PCT:
            return None

    lease_matches = lease is not None and lease.profile_id == profile.profile_id
    crossed_long = max(
        (
            c
            for c in (
                lease.anchor_long_reset_at if lease_matches and lease else None,
                max(expired_long, default=None),
            )
            if c is not None and base_now >= c
        ),
        default=None,
    )
    post_turn = lease.post_long_reset_turn_at if lease_matches and lease else None
    locked_post_reset = bool(
        crossed_long is not None and post_turn is not None and post_turn >= crossed_long
    )

    short_windows = [w for w in active_pct if w.minutes is not None and w.minutes < 1440]
    long_windows = [w for w in active_pct if w.minutes is None or w.minutes >= 1440]
    short_remaining = (
        min(max(0.0, min(1.0, w.remaining / 100.0)) for w in short_windows)
        if short_windows
        else None
    )
    long_remaining = (
        min(max(0.0, min(1.0, w.remaining / 100.0)) for w in long_windows) if long_windows else None
    )
    short_reset = min(
        (w.resets_at for w in short_windows if w.resets_at and w.resets_at > base_now), default=None
    )
    long_reset = min(
        (w.resets_at for w in long_windows if w.resets_at and w.resets_at > base_now), default=None
    )
    if (
        long_reset is None
        and policy.lazy_countdown_ignition
        and locked_post_reset
        and post_turn is not None
    ):
        long_reset = int(post_turn + policy.default_long_window_seconds)
        long_remaining = long_remaining if long_remaining is not None else 1.0

    effective_deadline = _min_deadline(long_reset, profile.membership_expires_at)
    needs_long_ignition = bool(
        policy.lazy_countdown_ignition
        and (
            (crossed_long is not None and not locked_post_reset and long_reset is None)
            or any(
                w.remaining >= 99.5 and not (w.resets_at and w.resets_at > base_now)
                for w in long_windows
            )
        )
    )

    required_resets = 0
    min_runway: float | None = None
    slack: float | None = None
    if effective_deadline is not None:
        eff_long = (
            long_remaining
            if long_remaining is not None
            else (short_remaining if short_remaining is not None else 1.0)
        )
        eff_short = max(0.0, short_remaining if short_remaining is not None else 1.0)
        if policy.short_to_long_capacity_ratio is not None and (
            long_windows or long_reset is not None
        ):
            ratio = policy.short_to_long_capacity_ratio
            rem_after = max(0.0, eff_long - min(eff_long, eff_short * ratio))
            required_resets = math.ceil(round(rem_after / ratio, 9)) if rem_after > 1e-9 else 0
            if required_resets == 0:
                min_runway = (
                    min(1.0, eff_long / ratio) * policy.burn_duration_per_short_window_seconds
                )
            else:
                first_wait = (
                    max(0.0, float(short_reset) - base_now)
                    if short_reset
                    else policy.default_short_window_seconds
                )
                min_runway = (
                    first_wait
                    + (required_resets - 1) * policy.default_short_window_seconds
                    + policy.burn_duration_per_short_window_seconds
                )
        else:
            dynamic_burn = max(
                policy.default_short_window_seconds,
                min(
                    policy.default_long_window_seconds * 0.20,
                    4.0 * policy.default_short_window_seconds,
                ),
            )
            min_runway = eff_long * (
                dynamic_burn
                if (long_windows or long_reset)
                else policy.burn_duration_per_short_window_seconds
            )
        slack = (effective_deadline - base_now) - min_runway

    short_unignited = bool(
        policy.lazy_countdown_ignition
        and (
            not short_windows
            or any(
                w.resets_at is None
                or (
                    w.remaining >= 99.9
                    and (w.resets_at - base_now) >= policy.default_short_window_seconds - 5.0
                )
                for w in short_windows
            )
        )
    )
    urgent_short = bool(
        policy.lazy_countdown_ignition
        and required_resets >= 1
        and short_unignited
        and slack is not None
        and slack <= _URGENT_SHORT_IGNITION_SLACK_SECONDS
    )
    return ProfileRunwayAssessment(
        profile,
        pi_tier,
        slack is not None or needs_long_ignition,
        checked_at,
        long_remaining,
        short_remaining,
        long_reset,
        short_reset,
        crossed_long,
        required_resets,
        min_runway,
        slack,
        needs_long_ignition,
        urgent_short,
        active_seat_count,
        effective_deadline,
        desktop_active,
    )


def _reconcile_quota_state_from_readings(
    normalized: str, profile_id: str | None, quota: AccountQuota, *, home: Path | None = None
) -> None:
    effective_id = _resolve_effective_profile_id(normalized, profile_id, home)
    if not quota.readings or effective_id == SIGNED_OUT_PROFILE_ID:
        return
    target_ids = [effective_id]
    if normalized in ISOLATED_PROFILE_HARNESSES:
        fingerprint = inspect_profile_directory(
            normalized,
            resolve_profile_config_dir(normalized, effective_id, home=home),
            is_default=(effective_id == "default"),
            home=home,
        ).fingerprint
        if fingerprint:
            target_ids.extend(
                p.profile_id
                for p in list_account_profiles(normalized, home=home)
                if p.profile_id not in target_ids and p.fingerprint == fingerprint
            )
    for pid in target_ids:
        for recorded_key, _ in profile_exhausted_models(
            normalized, pid, include_auth_expired=False, now=quota.checked, home=home
        ):
            pct_rows = [
                r
                for r in quota.readings
                if r.unit == "%"
                and (
                    recorded_key == "*"
                    or quota_pool_matches_model(r.pool, recorded_key, harness=normalized)
                )
            ]
            bal_rows = [
                r
                for r in quota.readings
                if r.unit != "%"
                and recorded_key != "*"
                and currency_pool_matches_model(r.pool, recorded_key)
            ]
            if (pct_rows and all(r.remaining > _DEPLETED_PCT for r in pct_rows)) or (
                not pct_rows and bal_rows and all(r.remaining > 0.0 for r in bal_rows)
            ):
                clear_profile_quota_exhaustion(
                    normalized,
                    pid,
                    exact_key=recorded_key,
                    preserve_auth_expired=True,
                    max_exhausted_at=quota.checked,
                    now=quota.checked,
                    home=home,
                )


_NON_OCCUPYING_MEMBER_STATES = frozenset(
    {"retired", "completed", "stopped", "removed", "failed", "quota_exhausted"}
)


def _active_occupancy_path(harness_key: str, *, home: Path | None = None) -> Path:
    return harness_profiles_root(harness_key, home=home) / _ACTIVE_OCCUPANCY_FILENAME


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    return True


def _occupancy_entry_is_live(entry: Mapping[str, object], *, now: float) -> bool:
    """Validate occupancy against PID liveness, real `workflow.json` (`state`), and `agent_states.json`."""
    updated_at = _valid_epoch(entry.get("updated_at"), after=-1.0)
    if updated_at is None or now - updated_at > _OCCUPANCY_TTL_SECONDS:
        return False
    raw_pid = entry.get("pid")
    entry_host = str(entry.get("host") or "").strip()
    current_host = socket.gethostname()
    if (
        isinstance(raw_pid, int)
        and not isinstance(raw_pid, bool)
        and (not entry_host or entry_host == current_host)
        and not _is_pid_alive(raw_pid)
    ):
        return False
    session_dir_raw = str(entry.get("session_dir") or "").strip()
    if session_dir_raw and (session_dir := Path(session_dir_raw)).is_dir():
        runtime_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
        workflow_doc = read_stat_cached_json(runtime_dir / WorkflowConfig.SESSION_RECORD_NAME)
        if (
            isinstance(workflow_doc, Mapping)
            and str(workflow_doc.get("state") or "").strip().lower() in _STOPPED_SESSION_STATES
        ):
            return False
        seat_key = str(entry.get("seat") or "").strip().lower()
        states_doc = read_stat_cached_json(runtime_dir / "agent_states.json")
        if (
            seat_key
            and isinstance(states_doc, Mapping)
            and isinstance(members := states_doc.get("members"), list)
        ):
            seen_matching = False
            seen_live = False
            for member in members:
                if not isinstance(member, Mapping):
                    continue
                workgroup = str(member.get("workgroup") or "").strip()
                agent = str(member.get("agent") or "").strip()
                if not agent:
                    continue
                _, _, _, base_full = normalize_member_base_seat(workgroup, agent)
                if base_full == seat_key:
                    seen_matching = True
                    member_state = str(member.get("state") or "ready").strip().lower()
                    if member_state not in _NON_OCCUPYING_MEMBER_STATES:
                        seen_live = True
            if seen_matching and not seen_live:
                return False
    return True


def _read_live_occupancy_entries(
    harness_key: str, *, home: Path | None = None, now: float | None = None
) -> dict[str, Mapping[str, object]]:
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    raw = read_stat_cached_json(_active_occupancy_path(normalized, home=home))
    entries = raw.get("entries") if isinstance(raw, Mapping) else None
    if not isinstance(entries, Mapping):
        return {}
    return {
        key: entry
        for key, entry in entries.items()
        if isinstance(key, str)
        and isinstance(entry, Mapping)
        and _occupancy_entry_is_live(entry, now=base_now)
    }


def active_profile_weighted_loads(
    harness_key: str, *, home: Path | None = None
) -> dict[str, float]:
    """Return `{profile_id: weighted_seat_load}` from live `active_occupancy.json` entries."""
    loads: dict[str, float] = {}
    for entry in _read_live_occupancy_entries(harness_key, home=home).values():
        if not (profile_id := str(entry.get("profile_id") or "").strip()):
            continue
        raw_weight = entry.get("weight")
        weight = (
            float(raw_weight)
            if isinstance(raw_weight, int | float)
            and not isinstance(raw_weight, bool)
            and float(raw_weight) > 0.0
            else 1.0
        )
        loads[profile_id] = loads.get(profile_id, 0.0) + weight
    return loads


def _min_deadline(first: int | float | None, second: float | None) -> float | None:
    candidates = [float(val) for val in (first, second) if val is not None and val > 0]
    return min(candidates) if candidates else None


def _quota_login_key(normalized: str, profile_id: str | None, *, home: Path | None) -> str:
    if normalized != "pi":
        return account_key(normalized, profile_id=profile_id, home=home)
    from forersi.agent_runtimes.pi.quota import pi_balance_keys

    keys = pi_balance_keys(profile_id=profile_id, home=home)
    return sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() if keys else ""
