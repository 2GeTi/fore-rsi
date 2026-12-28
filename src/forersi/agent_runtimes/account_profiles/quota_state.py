# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic quota-reset parsing and mtime-cached per-profile exhaustion ledger (`0o600`).

Stores only primary deterministic `resets_at` timestamps parsed from provider error text or queried
from `quota_monitor`; never invents heuristic cooldown timers when a provider reports no reset time.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    ISOLATED_PROFILE_HARNESSES,
    agy_profile_credential_paths,
    claude_account_file_for_dir,
    default_harness_config_dir,
    inspect_profile_directory,
    resolve_host_home,
    state_root_for_home,
)

__all__ = [
    "AGY_3P_POOL_KEY",
    "AGY_GEMINI_FLASH_POOL_KEY",
    "AGY_GEMINI_PRO_POOL_KEY",
    "BURST_RATE_LIMIT_RE",
    "CLAUDE_DEFAULT_POOL_KEY",
    "CODEX_SPARK_POOL_KEY",
    "CODEX_SPARK_TIER_TOKENS",
    "CODEX_STANDARD_POOL_KEY",
    "GEMINI_FLASH_TIER_TOKENS",
    "GENERIC_QUOTA_EXCEEDED_RE",
    "GOOGLE_AI_ULTRA_MODELS",
    "GOOGLE_AI_ULTRA_POOL_KEY",
    "INVALID_API_KEY_RE",
    "PI_DEFAULT_POOL_KEY",
    "QUOTA_EXHAUSTED_RE",
    "QUOTA_RESET_ETA_RE",
    "SESSION_AUTH_EXPIRED_RE",
    "classify_profile_quota_or_auth_fault",
    "clear_profile_quota_exhaustion",
    "compact_reset_eta",
    "extract_quota_reset_hint",
    "extract_quota_reset_timestamp",
    "format_compact_eta_seconds",
    "is_burst_rate_limit_fault",
    "is_profile_model_exhausted",
    "merge_exhausted_models",
    "models_match_quota_key",
    "parse_burst_retry_delay_seconds",
    "parse_reset_eta_seconds",
    "profile_exhausted_models",
    "quota_state_path",
    "record_profile_quota_exhausted",
    "resolve_quota_exhaustion_key",
]

PROFILE_QUOTA_STATE_FILENAME = "quota_state.json"
WILD_MODEL_KEY = "*"
AGY_GEMINI_PRO_POOL_KEY = "antigravity-gemini-pro/*"
AGY_GEMINI_FLASH_POOL_KEY = "antigravity-gemini-flash/*"
AGY_3P_POOL_KEY = "antigravity-3p/*"
CODEX_STANDARD_POOL_KEY = "codex-standard/*"
CODEX_SPARK_POOL_KEY = "codex-spark/*"
CODEX_SPARK_TIER_TOKENS: frozenset[str] = frozenset({"spark", "bengalfox"})
CLAUDE_DEFAULT_POOL_KEY = "claude-default/*"
PI_DEFAULT_POOL_KEY = "pi-default/*"
GEMINI_FLASH_TIER_TOKENS: frozenset[str] = frozenset({"flash", "lite", "helium", "hydrogen"})
GOOGLE_AI_ULTRA_POOL_KEY = "google-ai-ultra/*"
GOOGLE_AI_ULTRA_MODELS: frozenset[str] = frozenset(
    {
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-3.5-flash-lite",
    }
)
PROVIDER_SHARED_POOL_MODELS: dict[str, frozenset[str]] = {
    GOOGLE_AI_ULTRA_POOL_KEY: GOOGLE_AI_ULTRA_MODELS,
}
THINKING_LEVEL_SUFFIX_RE = re.compile(r":(?:minimal|low|medium|high|xhigh|max|off)$")
ETA_NUMBER = r"\d+(?:\.\d+)?"
ETA_UNIT = r"(?:days?|hrs?|hours?|mins?|minutes?|secs?|seconds?|[dhms])"
QUOTA_RESET_ETA_RE = re.compile(
    rf"(?:(?:resets?\s+in|try\s+again\s+in|retry\s+(?:after|in)|available(?:\s+again)?\s+in)\s+"
    rf"({ETA_NUMBER}\s*{ETA_UNIT}(?:[\s,]*{ETA_NUMBER}\s*{ETA_UNIT})*)"
    rf'|"retryDelay"\s*:\s*"({ETA_NUMBER}\s*s)")',
    flags=re.IGNORECASE,
)
ETA_CHUNK_RE = re.compile(rf"({ETA_NUMBER})\s*({ETA_UNIT})", flags=re.IGNORECASE)
QUOTA_RESET_ISO_RE = re.compile(
    r"resets?\s+(?:at|on)\s+(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
    flags=re.IGNORECASE,
)
QUOTA_RESET_CLOCK_RE = re.compile(
    r"resets?\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?(?:\s*\(?(utc|gmt)\)?)?",
    flags=re.IGNORECASE,
)
UNIT_SECONDS: dict[str, float] = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}
_MAX_QUOTA_STATE_CACHE_ENTRIES = 128
_QUOTA_STATE_CACHE_LOCK = threading.RLock()
QUOTA_STATE_CACHE: OrderedDict[Path, tuple[int, int, dict[str, object]]] = OrderedDict()
QUOTA_EXHAUSTED_RE = re.compile(
    r"insufficient_quota"
    r"|exceeded your current quota"
    r"|billing_hard_limit"
    r"|credit balance is too low"
    r"|insufficient credits"
    r"|out of credits"
    r"|out of extra usage"
    r"|usage[_ ]limit[_ ]reached"
    r"|(?:individual|team|account|plan|subscription|billing) quota(?:[_ ]limit)?[_ ](?:reached|exhausted|exceeded)"
    r"|upgrade your (?:subscription|plan)"
    r"|does not have an eligible [^\n]{1,60} plan\b"
    r"|(?:you(?:'ve|\u2019ve| have) )?hit your (?:usage )?limit"
    r"|(?:you(?:'ve|\u2019ve| have) )?reached (?:your |today(?:'s|\u2019s) )?(?:daily |weekly |monthly )?[^\n]{0,60}\b(?:allowance|limit)\b"
    r"|\ballowance[_ ](?:reached|exhausted|exceeded)\b"
    r"|\b(?:tokens|requests|usage|allowance) per (?:month|week|day)\b"
    r"|exhausted your capacity"
    r"|(?:daily|weekly|monthly|project)\s+(?:spend(?:ing)?\s+|usage\s+)?(?:cap|limit|quota)\b"
    r"|\bspend(?:ing)?\s+cap\b"
    r"|payment required"
    r"|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)
GENERIC_QUOTA_EXCEEDED_RE = re.compile(
    r"\bquota(?:[_ ]limit)?[_ ](?:exceeded|reached|exhausted)\b"
    r"|resource[_ ]exhausted[^\n]{0,120}\b(?:quota|spend(?:ing)?\s+cap)\b",
    re.IGNORECASE,
)
BURST_RATE_LIMIT_RE = re.compile(
    r"per[\s_-]*(?:min(?:ute)?|sec(?:ond)?)\b"
    r"|(?:permodel|tokens|requests)per(?:model)?per(?:minute|second)\b"
    r"|(?:requests?|reqs?|tokens?)\s*(?:per|/)\s*(?:min(?:ute)?|sec(?:ond)?|m|s)\b"
    r"|\bspend(?:ing)?[- ]based\s+rate\s+limit\b"
    r"|\bspending\s+rate\s+has\s+exceeded\b"
    r"|(?<![.\w/-])(?:rpm|tpm|rps|tps)\b",
    re.IGNORECASE,
)
HARD_QUOTA_OR_BILLING_RE = re.compile(
    r"per[\s_-]*(?:day|week|month)\b"
    r"|per(?:model)?perday\b"
    r"|(?:daily|weekly|monthly|project)\s+(?:spend(?:ing)?\s+|usage\s+)?(?:cap|quota|limit|allowance)\b"
    r"|\bspend(?:ing)?\s+cap\b"
    r"|billing_hard_limit"
    r"|credit balance is too low"
    r"|insufficient credits"
    r"|out of credits"
    r"|out of extra usage"
    r"|payment required"
    r"|\b(?:http|status)[_ =:]*402\b",
    re.IGNORECASE,
)
INVALID_API_KEY_RE = re.compile(
    r"invalid[_ -]?(?:x-)?api[_ -]?key"
    r"|incorrect\s+api\s+key"
    r"|api[_ ]key[_ ](?:not[_ ]valid|invalid|expired)"
    r"|no\s+api\s+key\s+found\s+for\b",
    re.IGNORECASE,
)
SESSION_AUTH_EXPIRED_RE = re.compile(
    r"authentication[_ ](?:error|failed(?:\s+or\s+timed\s+out)?|required|unavailable)"
    r"|\bauth\s+timed\s+out\b"
    r"|token[_ ]expired"
    r"|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b"
    r"|\b(?:http|status)[_ =:]*401\b"
    r"|re-authenticate"
    r"|please sign in"
    r"|sign in again",
    re.IGNORECASE,
)


def is_burst_rate_limit_fault(detail: str) -> bool:
    """Return whether `detail` reflects a per-minute/per-second burst window rather than account quota."""
    return bool(BURST_RATE_LIMIT_RE.search(detail)) and not bool(
        HARD_QUOTA_OR_BILLING_RE.search(detail)
    )


def parse_burst_retry_delay_seconds(detail: str) -> float | None:
    """Extract a bounded retry backoff (`[1.0, 90.0]` seconds) from a burst 429 error string."""
    if not detail:
        return None
    if eta_match := QUOTA_RESET_ETA_RE.search(detail):
        eta_text = eta_match.group(1) or eta_match.group(2) or ""
        if (delta := parse_reset_eta_seconds(eta_text)) is not None:
            return min(90.0, max(1.0, delta + 1.0))
    return None


def classify_profile_quota_or_auth_fault(detail: str) -> tuple[bool, bool]:
    """Return `(is_quota_fault, is_auth_fault)` for a raw CLI/provider failure string."""
    is_auth_fault = bool(
        SESSION_AUTH_EXPIRED_RE.search(detail) or INVALID_API_KEY_RE.search(detail)
    )
    is_burst = is_burst_rate_limit_fault(detail)
    is_quota_fault = not is_burst and bool(
        QUOTA_EXHAUSTED_RE.search(detail) or GENERIC_QUOTA_EXCEEDED_RE.search(detail)
    )
    return is_quota_fault, is_auth_fault


def parse_reset_eta_seconds(raw_eta: str) -> float | None:
    """Parse multi-day, sub-day, or fractional duration strings (`2d 4h`, `39.15s`) into seconds."""
    matches = ETA_CHUNK_RE.findall(raw_eta.lower())
    total = sum(float(amount) * UNIT_SECONDS[unit[0]] for amount, unit in matches)
    return float(math.ceil(total)) if matches and total > 0.0 else None


def compact_reset_eta(raw_eta: str) -> str:
    """Normalize and trim trailing fine units from long countdowns (`2 days 4 hours 15m` -> `2d4h`)."""
    seconds = parse_reset_eta_seconds(raw_eta)
    return format_compact_eta_seconds(seconds) if seconds is not None else "".join(raw_eta.split())


def format_compact_eta_seconds(seconds: float) -> str:
    """Format remaining positive countdown seconds into compact labels (`6d3h`, `1h47m`, `12m`, `30s`)."""
    total = max(1, round(seconds))
    if total >= 86400:
        days, remainder = divmod(total, 86400)
        return f"{days}d{remainder // 3600}h" if remainder >= 3600 else f"{days}d"
    if total >= 3600:
        hours, remainder = divmod(total, 3600)
        return f"{hours}h{remainder // 60}m" if remainder >= 60 else f"{hours}h"
    return f"{total // 60}m" if total >= 60 else f"{total}s"


def extract_quota_reset_timestamp(reason: str, *, now: float | None = None) -> float | None:
    """Extract a deterministic future Unix epoch timestamp from `reason`, or `None` when absent."""
    if not reason:
        return None
    base_now = time.time() if now is None else now
    if (eta_match := QUOTA_RESET_ETA_RE.search(reason)) and (
        delta := parse_reset_eta_seconds(eta_match.group(1) or eta_match.group(2) or "")
    ) is not None:
        return base_now + delta
    if iso_match := QUOTA_RESET_ISO_RE.search(reason):
        raw_iso = iso_match.group(1).strip()
        raw_iso = f"{raw_iso[:-1]}+00:00" if raw_iso.endswith(("Z", "z")) else raw_iso
        with suppress(ValueError, OSError, OverflowError):
            parsed = datetime.fromisoformat(raw_iso)
            if (epoch := (parsed if parsed.tzinfo else parsed.astimezone()).timestamp()) > base_now:
                return epoch
    if clock_match := QUOTA_RESET_CLOCK_RE.search(reason):
        hour_raw, minute_raw, meridiem_raw, zone_raw = clock_match.groups()
        if minute_raw is not None or meridiem_raw is not None:
            hour, minute = int(hour_raw), int(minute_raw or "0")
            meridiem = (meridiem_raw or "").lower()
            if meridiem in ("am", "pm"):
                if not (1 <= hour <= 12 and 0 <= minute < 60):
                    return None
                hour = (0 if hour == 12 else hour) + (12 if meridiem == "pm" else 0)
            elif not (0 <= hour < 24 and 0 <= minute < 60):
                return None
            timezone_info = (
                UTC
                if (zone_raw or "").lower() in ("utc", "gmt")
                else datetime.now().astimezone().tzinfo
            )
            scheduled = datetime.fromtimestamp(base_now, tz=timezone_info).replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
            if scheduled.timestamp() <= base_now:
                scheduled += timedelta(days=1)
            return scheduled.timestamp()
    return None


def extract_quota_reset_hint(reason: str, *, now: float | None = None) -> str | None:
    """Return a concise human reset hint (`1h47m`) when `reason` carries an explicit reset time."""
    base_now = time.time() if now is None else now
    epoch = extract_quota_reset_timestamp(reason, now=base_now)
    return format_compact_eta_seconds(epoch - base_now) if epoch and epoch > base_now else None


def _is_agy_3p_model_key(model_key: str) -> bool:
    """Return whether `model_key` belongs to Antigravity's third-party Claude (`3p-*`) pool."""
    return (
        model_key == AGY_3P_POOL_KEY
        or "claude" in model_key
        or model_key.startswith(("3p/", "3p-", "3p_", "anthropic/"))
    )


def _is_agy_gemini_flash_model_key(model_key: str) -> bool:
    """Return whether `model_key` belongs to Antigravity's Gemini Flash/Lite/Helium/Hydrogen tier."""
    tokens = set(re.findall(r"[a-z0-9]+", model_key))
    return bool(tokens & GEMINI_FLASH_TIER_TOKENS)


def _is_codex_spark_model_key(model_key: str) -> bool:
    """Return whether `model_key` belongs to OpenAI Codex's independent `Codex Spark` bucket."""
    if model_key == CODEX_SPARK_POOL_KEY:
        return True
    if model_key == CODEX_STANDARD_POOL_KEY:
        return False
    tokens = set(re.findall(r"[a-z0-9]+", model_key.lower()))
    return bool(tokens & CODEX_SPARK_TIER_TOKENS)


def resolve_quota_exhaustion_key(
    harness_key: str,
    model: str | None,
    *,
    runtime_model: str | None = None,
    reason: str = "",
    auth_expired: bool = False,
) -> str:
    """Resolve the persisted per-profile exhaustion key from configured/live model and error text.

    Separates independent model-family quota pools on multi-family subscriptions (`antigravity`
    Gemini Pro vs Gemini Flash vs third-party Claude `3p-*`, `codex` standard `codex-standard/*` vs
    `codex-spark/*`, `claude` tier/default pools, and `pi` provider pools) so hitting one bucket
    cools only that account's matching bucket without cross-blocking sibling buckets. Reserves
    `WILD_MODEL_KEY` (`'*'`) strictly for `auth_expired=True` whole-account credential expiry.
    """
    if auth_expired:
        return WILD_MODEL_KEY
    normalized = normalize_budget_harness_key(harness_key)
    configured_key = normalize_quota_model_key(model)
    live_key = normalize_quota_model_key(runtime_model) if runtime_model else ""
    effective_key = (
        live_key
        if (configured_key == WILD_MODEL_KEY and live_key and live_key != WILD_MODEL_KEY)
        else configured_key
    )
    lowered_reason = reason.lower()
    reason_tokens = set(re.findall(r"[a-z0-9]+", lowered_reason))
    if normalized == "antigravity":
        if effective_key == WILD_MODEL_KEY:
            if "claude" in lowered_reason or "anthropic" in lowered_reason or "3p" in reason_tokens:
                return AGY_3P_POOL_KEY
            if reason_tokens & GEMINI_FLASH_TIER_TOKENS:
                return AGY_GEMINI_FLASH_POOL_KEY
            return AGY_GEMINI_PRO_POOL_KEY
        if _is_agy_3p_model_key(effective_key):
            return AGY_3P_POOL_KEY
        if "gemini" in effective_key or "gemma" in effective_key:
            return (
                AGY_GEMINI_FLASH_POOL_KEY
                if _is_agy_gemini_flash_model_key(effective_key)
                else AGY_GEMINI_PRO_POOL_KEY
            )
        return effective_key
    if normalized == "codex":
        if effective_key == WILD_MODEL_KEY:
            return (
                CODEX_SPARK_POOL_KEY
                if _is_codex_spark_model_key(lowered_reason)
                else CODEX_STANDARD_POOL_KEY
            )
        return CODEX_SPARK_POOL_KEY if _is_codex_spark_model_key(effective_key) else effective_key
    if normalized == "claude":
        if effective_key == WILD_MODEL_KEY:
            matched_tiers = [t for t in ("opus", "sonnet", "haiku") if t in reason_tokens]
            if len(matched_tiers) == 1:
                return f"claude-{matched_tiers[0]}/*"
            return CLAUDE_DEFAULT_POOL_KEY
        return effective_key
    if normalized == "pi":
        if live_key.startswith("google/"):
            return live_key
        if (
            configured_key == GOOGLE_AI_ULTRA_POOL_KEY
            or configured_key.startswith("google-ai-ultra/")
            or live_key.startswith("google-ai-ultra/")
            or "google ai ultra" in lowered_reason
            or "google-ai-ultra" in lowered_reason
        ):
            return GOOGLE_AI_ULTRA_POOL_KEY
        if effective_key == WILD_MODEL_KEY:
            for provider_prefix in (
                "openai-codex",
                "openrouter",
                "deepseek",
                "kimi-coding",
                "anthropic",
                "openai",
                "google",
                "moonshotai",
            ):
                if provider_prefix in lowered_reason:
                    return f"{provider_prefix}/*"
            return PI_DEFAULT_POOL_KEY
        return effective_key
    if effective_key == WILD_MODEL_KEY:
        return f"{normalized}-default/*"
    return effective_key


def _strip_google_provider_slug(normalized_key: str) -> str | None:
    """Return bare Gemini model slug when `normalized_key` uses `google/` or `google-ai-ultra/`."""
    for prefix in ("google-ai-ultra/", "google/"):
        if normalized_key.startswith(prefix):
            slug = normalized_key[len(prefix) :].strip()
            return slug if slug and slug != "*" else None
    return None


def models_match_quota_key(configured_model: str | None, recorded_key: str) -> bool:
    """Return whether `recorded_key` blocks `configured_model` across wildcard, provider, and bare slugs."""
    recorded_normalized = normalize_quota_model_key(recorded_key)
    configured_normalized = normalize_quota_model_key(configured_model)
    if recorded_normalized == WILD_MODEL_KEY or configured_normalized == recorded_normalized:
        return True
    if configured_normalized == WILD_MODEL_KEY:
        if recorded_normalized in (
            AGY_3P_POOL_KEY,
            AGY_GEMINI_FLASH_POOL_KEY,
            CODEX_SPARK_POOL_KEY,
        ) or _is_codex_spark_model_key(recorded_normalized):
            return False
        return not (
            recorded_normalized.startswith(("claude-",))
            and recorded_normalized not in (CLAUDE_DEFAULT_POOL_KEY,)
            and recorded_normalized.endswith("/*")
        )
    if provider_pool_matches_model(recorded_normalized, configured_normalized) or (
        provider_pool_matches_model(configured_normalized, recorded_normalized)
    ):
        return True
    cfg_google_slug = _strip_google_provider_slug(configured_normalized)
    rec_google_slug = _strip_google_provider_slug(recorded_normalized)
    if cfg_google_slug and rec_google_slug and cfg_google_slug == rec_google_slug:
        return True
    return configured_normalized.endswith(
        f"/{recorded_normalized}"
    ) or recorded_normalized.endswith(f"/{configured_normalized}")


def _current_default_profile_identity(
    normalized_harness: str,
    *,
    home: Path | None = None,
) -> str:
    """Return a normalized non-empty identity/fingerprint for the live `default` login, or `''`."""
    resolved_home = resolve_host_home(home)
    if normalized_harness in ISOLATED_PROFILE_HARNESSES:
        default_dir = default_harness_config_dir(normalized_harness, home=resolved_home)
        info = inspect_profile_directory(
            normalized_harness,
            default_dir,
            is_default=True,
            home=resolved_home,
        )
        if not info.signed_in:
            return ""
        return (info.fingerprint or info.identity).strip().lower()
    return ""


def _profile_credential_mtime_ns(
    normalized_harness: str,
    profile_id: str,
    *,
    home: Path | None = None,
) -> int:
    """Return the latest `st_mtime_ns` across `profile_id`'s primary credential file(s), or `0`."""
    resolved_home = resolve_host_home(home)
    is_default = profile_id == "default"
    config_dir = (
        default_harness_config_dir(normalized_harness, home=resolved_home)
        if is_default
        else (
            state_root_for_home(home)
            / "account_profiles"
            / normalized_harness
            / "profiles"
            / profile_id
        )
    )
    if normalized_harness == "antigravity":
        candidates = agy_profile_credential_paths(config_dir, is_default=is_default)
    elif normalized_harness == "claude":
        candidates = (
            claude_account_file_for_dir(
                resolved_home,
                profile_dir=config_dir,
                is_default=is_default,
            ),
        )
    else:
        candidates = (config_dir / "auth.json",)
    latest = 0
    for candidate in candidates:
        with suppress(OSError):
            latest = max(latest, candidate.stat().st_mtime_ns)
    return latest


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
    """Record exhaustion for `(harness_key, profile_id, model)` with deterministic `resets_at` or `None`."""
    normalized = normalize_budget_harness_key(harness_key)
    clean_profile = profile_id.strip() or "default"
    base_now = time.time() if now is None else now
    state, _ = load_pruned_quota_state(normalized, now=base_now, home=home)
    bucket = state.setdefault(clean_profile, {})
    resolved_identity = (
        identity.strip().lower()
        if identity is not None
        else (
            _current_default_profile_identity(normalized, home=home)
            if clean_profile == "default"
            else ""
        )
    )
    if clean_profile == "default" and resolved_identity:
        for existing_key in list(bucket):
            prior_id = str(bucket[existing_key].get("identity") or "").strip().lower()
            if prior_id and prior_id != resolved_identity:
                bucket.pop(existing_key, None)
    model_key = resolve_quota_exhaustion_key(
        normalized,
        model,
        runtime_model=runtime_model,
        reason=reason,
        auth_expired=auth_expired,
    )
    prior_reset = (bucket.get(model_key) or {}).get("resets_at")
    valid_reset = valid_epoch(resets_at, after=base_now) or valid_epoch(prior_reset, after=base_now)
    entry: dict[str, object] = {
        "exhausted_at": base_now,
        "resets_at": valid_reset,
        "reason": reason.strip()[:500],
    }
    if auth_expired:
        entry["auth_expired"] = True
        entry["cred_mtime_ns"] = _profile_credential_mtime_ns(
            normalized,
            clean_profile,
            home=home,
        )
    if resolved_identity:
        entry["identity"] = resolved_identity
    bucket[model_key] = entry
    if not auth_expired and model is not None and not models_match_quota_key(model, model_key):
        bucket[normalize_quota_model_key(model)] = dict(entry)
    persist_quota_state(normalized, state, home=home)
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
    """Clear recorded exhaustion on `(harness_key, profile_id)` (all models, `exact_key`, or matching `model`)."""
    normalized = normalize_budget_harness_key(harness_key)
    clean_profile = profile_id.strip() or "default"
    base_now = time.time() if now is None else now
    state, mutated = load_pruned_quota_state(normalized, now=base_now, home=home)
    if bucket := state.get(clean_profile):
        for key in list(bucket):
            raw_reset = bucket[key].get("resets_at")
            exhausted_epoch = valid_epoch(bucket[key].get("exhausted_at"))
            if (
                (preserve_auth_expired and bucket[key].get("auth_expired") is True)
                or (exact_key is not None and key != exact_key)
                or (model is not None and not models_match_quota_key(model, key))
                or (only_unknown_reset and raw_reset is not None)
                or (
                    only_expired_reset
                    and (raw_reset is None or valid_epoch(raw_reset, after=base_now) is not None)
                )
                or (
                    max_exhausted_at is not None
                    and (
                        (exhausted_epoch is not None and exhausted_epoch > max_exhausted_at)
                        or (
                            raw_reset is not None and valid_epoch(raw_reset, after=base_now) is None
                        )
                    )
                )
            ):
                continue
            bucket.pop(key, None)
            mutated = True
        if not bucket:
            state.pop(clean_profile, None)
            mutated = True
    if mutated:
        persist_quota_state(normalized, state, home=home)


def profile_exhausted_models(
    harness_key: str,
    profile_id: str,
    *,
    include_auth_expired: bool = True,
    now: float | None = None,
    home: Path | None = None,
) -> tuple[tuple[str, float | None], ...]:
    """Return active `(model_key, resets_at)` entries (`resets_at is None` or `> now`) for `profile_id`."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    state, mutated = load_pruned_quota_state(normalized, now=base_now, home=home)
    if mutated:
        persist_quota_state(normalized, state, home=home)
    bucket = state.get(profile_id.strip() or "default", {})
    return tuple(
        (key, None if raw_reset is None else reset_epoch)
        for key in sorted(bucket)
        if (include_auth_expired or bucket[key].get("auth_expired") is not True)
        and (
            (raw_reset := bucket[key].get("resets_at")) is None
            or (reset_epoch := valid_epoch(raw_reset, after=base_now)) is not None
        )
    )


def merge_exhausted_models(
    *groups: tuple[tuple[str, float | None], ...],
) -> tuple[tuple[str, float | None], ...]:
    """Merge active `(model_key, resets_at)` tuples across same-fingerprint profiles."""
    merged: dict[str, float | None] = {}
    for group in groups:
        for key, reset in group:
            if key in merged:
                prior = merged[key]
                merged[key] = None if prior is None or reset is None else max(prior, reset)
            else:
                merged[key] = reset
    return tuple((key, merged[key]) for key in sorted(merged))


def is_profile_model_exhausted(
    harness_key: str,
    profile_id: str,
    model: str | None,
    *,
    now: float | None = None,
    home: Path | None = None,
) -> bool:
    """Return whether `(harness_key, profile_id)` currently has an unexpired exhaustion blocking `model`."""
    return any(
        models_match_quota_key(model, key)
        for key, _ in profile_exhausted_models(harness_key, profile_id, now=now, home=home)
    )


def read_raw_quota_file(
    normalized_harness: str,
    *,
    home: Path | None = None,
) -> dict[str, object]:
    """Read `quota_state.json` in `<0.05ms` via bounded `(st_mtime_ns, st_size)` LRU cache."""
    path = quota_state_path(normalized_harness, home=home)
    try:
        file_stat = path.stat()
    except OSError:
        with _QUOTA_STATE_CACHE_LOCK:
            QUOTA_STATE_CACHE.pop(path, None)
        return {}
    signature = (file_stat.st_mtime_ns, file_stat.st_size)
    with _QUOTA_STATE_CACHE_LOCK:
        if (cached := QUOTA_STATE_CACHE.get(path)) and cached[:2] == signature:
            QUOTA_STATE_CACHE.move_to_end(path)
            return cached[2]
    parsed = read_json_object(path)
    if parsed is not None:
        with _QUOTA_STATE_CACHE_LOCK:
            QUOTA_STATE_CACHE[path] = (*signature, parsed)
            QUOTA_STATE_CACHE.move_to_end(path)
            while len(QUOTA_STATE_CACHE) > _MAX_QUOTA_STATE_CACHE_ENTRIES:
                QUOTA_STATE_CACHE.popitem(last=False)
        return parsed
    return {}


def load_pruned_quota_state(
    normalized_harness: str,
    *,
    now: float,
    home: Path | None = None,
) -> tuple[dict[str, dict[str, dict[str, object]]], bool]:
    """Load `quota_state.json`, dropping entries expired >24h or left by a switched `default` login."""
    profiles = read_raw_quota_file(normalized_harness, home=home).get("profiles")
    if not isinstance(profiles, Mapping):
        return {}, False
    cleaned: dict[str, dict[str, dict[str, object]]] = {}
    mutated = False
    live_default_identity: str | None = None
    for profile_id, bucket in profiles.items():
        if not isinstance(profile_id, str) or not isinstance(bucket, Mapping):
            mutated = True
            continue
        kept: dict[str, dict[str, object]] = {}
        for model_key, entry in bucket.items():
            if not isinstance(model_key, str) or not isinstance(entry, Mapping):
                mutated = True
                continue
            reset_epoch = valid_epoch(entry.get("resets_at"), after=-1.0)
            if reset_epoch is not None:
                if reset_epoch + 86400.0 <= now:
                    mutated = True
                    continue
            else:
                exhausted_epoch = valid_epoch(entry.get("exhausted_at"), after=-1.0)
                if exhausted_epoch is None or exhausted_epoch + 86400.0 <= now:
                    mutated = True
                    continue
            if (
                entry.get("auth_expired") is True
                and isinstance(recorded_mtime := entry.get("cred_mtime_ns"), int)
                and not isinstance(recorded_mtime, bool)
                and _profile_credential_mtime_ns(normalized_harness, profile_id, home=home)
                > recorded_mtime
            ):
                mutated = True
                continue
            if profile_id == "default":
                recorded_identity = str(entry.get("identity") or "").strip().lower()
                if recorded_identity:
                    if live_default_identity is None:
                        live_default_identity = _current_default_profile_identity(
                            normalized_harness,
                            home=home,
                        )
                    if live_default_identity and live_default_identity != recorded_identity:
                        mutated = True
                        continue
            kept[model_key] = dict(entry)
        if kept:
            cleaned[profile_id] = kept
    return cleaned, mutated


def persist_quota_state(
    normalized_harness: str,
    profiles_map: Mapping[str, Mapping[str, Mapping[str, object]]],
    *,
    home: Path | None = None,
) -> None:
    """Persist `profiles_map` atomically (`0o600`) or unlink `quota_state.json` when empty."""
    path = quota_state_path(normalized_harness, home=home)
    with _QUOTA_STATE_CACHE_LOCK:
        QUOTA_STATE_CACHE.pop(path, None)
    try:
        if not profiles_map:
            path.unlink(missing_ok=True)
            return
        payload: dict[str, object] = {
            "profiles": {pid: dict(bucket) for pid, bucket in profiles_map.items()}
        }
        write_private_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        file_stat = path.stat()
        with _QUOTA_STATE_CACHE_LOCK:
            QUOTA_STATE_CACHE[path] = (file_stat.st_mtime_ns, file_stat.st_size, payload)
            QUOTA_STATE_CACHE.move_to_end(path)
            while len(QUOTA_STATE_CACHE) > _MAX_QUOTA_STATE_CACHE_ENTRIES:
                QUOTA_STATE_CACHE.popitem(last=False)
    except OSError as error:
        logger.warning("Failed to persist quota cooldown state at {}: {}", path, error)


def valid_epoch(value: object, *, after: float = 0.0) -> float | None:
    """Return finite `float(value)` when strictly greater than `after`, else `None`."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric) and numeric > after:
            return numeric
    return None


def provider_pool_matches_model(pool_key: str, model_key: str) -> bool:
    """Return whether a `<provider>/*` pool key matches `model_key` (qualified or bare plan slug)."""
    if not pool_key.endswith("/*"):
        return False
    if pool_key in (AGY_GEMINI_PRO_POOL_KEY, "antigravity-gemini/*"):
        return (
            (
                "gemini" in model_key
                or "gemma" in model_key
                or model_key.startswith(("google/", "google-ai-ultra/"))
            )
            and not _is_agy_gemini_flash_model_key(model_key)
            and not _is_agy_3p_model_key(model_key)
        )
    if pool_key == AGY_GEMINI_FLASH_POOL_KEY:
        return (
            "gemini" in model_key
            or "gemma" in model_key
            or model_key.startswith(("google/", "google-ai-ultra/"))
        ) and _is_agy_gemini_flash_model_key(model_key)
    if pool_key == AGY_3P_POOL_KEY:
        return _is_agy_3p_model_key(model_key)
    if pool_key == CODEX_SPARK_POOL_KEY:
        return _is_codex_spark_model_key(model_key)
    if pool_key == CODEX_STANDARD_POOL_KEY:
        return not _is_codex_spark_model_key(model_key)
    if pool_key == CLAUDE_DEFAULT_POOL_KEY:
        tokens = set(re.findall(r"[a-z0-9]+", model_key))
        return "claude" in model_key or bool(tokens & {"opus", "sonnet", "haiku"})
    if pool_key in ("claude-opus/*", "claude-sonnet/*", "claude-haiku/*"):
        tier = pool_key.removeprefix("claude-").removesuffix("/*")
        return tier in set(re.findall(r"[a-z0-9]+", model_key))
    if pool_key == PI_DEFAULT_POOL_KEY:
        return model_key == WILD_MODEL_KEY
    if model_key.startswith(pool_key[:-1]):
        return True
    if "/" not in model_key and (shared_models := PROVIDER_SHARED_POOL_MODELS.get(pool_key)):
        return model_key in shared_models
    return False


def normalize_quota_model_key(model: str | None) -> str:
    """Normalize a model name into a comparable key, stripping `[1m]` and `:thinking` suffixes."""
    cleaned = (model or "").strip().lower().removesuffix("[1m]").strip()
    cleaned = THINKING_LEVEL_SUFFIX_RE.sub("", cleaned).strip()
    return cleaned or WILD_MODEL_KEY


def quota_state_path(harness_key: str, *, home: Path | None = None) -> Path:
    """Return `<state_root>/account_profiles/<harness>/quota_state.json`."""
    return (
        state_root_for_home(home)
        / "account_profiles"
        / normalize_budget_harness_key(harness_key)
        / PROFILE_QUOTA_STATE_FILENAME
    )
