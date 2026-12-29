# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic quota-reset parsing and mtime-cached per-profile exhaustion ledger (`0o600`).

Stores only primary deterministic `resets_at` timestamps parsed from provider error text or queried
from `quota_monitor`; never invents heuristic cooldown timers when a provider reports no reset time.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import tomllib
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    CLAUDE_SECRET_ENV_KEYS,
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    adapt_pi_google_model_provider,
    agy_profile_credential_paths,
    claude_account_file_for_dir,
    configured_pi_providers,
    default_harness_config_dir,
    inspect_profile_directory,
    resolve_host_home,
    state_root_for_home,
)
from .provisioning import (
    is_promoted_profile_dir,
    isolated_profiles_directory,
    resolve_effective_profile_id,
)

__all__ = [
    "AGY_3P_POOL_KEY",
    "AGY_GEMINI_FLASH_POOL_KEY",
    "AGY_GEMINI_PRO_POOL_KEY",
    "ANTIGRAVITY_DEFAULT_GEMINI_PRO_KEY",
    "BURST_RATE_LIMIT_RE",
    "CLAUDE_DEFAULT_POOL_KEY",
    "CLAUDE_DEFAULT_SONNET_KEY",
    "CODEX_DEFAULT_MAIN_KEY",
    "CODEX_SPARK_POOL_KEY",
    "CODEX_SPARK_TIER_TOKENS",
    "CODEX_STANDARD_POOL_KEY",
    "GEMINI_FLASH_TIER_TOKENS",
    "GENERIC_QUOTA_EXCEEDED_RE",
    "GOOGLE_AI_ULTRA_MODELS",
    "GOOGLE_AI_ULTRA_POOL_KEY",
    "INVALID_API_KEY_RE",
    "LOCAL_AUTH_TIMEOUT_RE",
    "PI_DEFAULT_POOL_KEY",
    "QUOTA_EXHAUSTED_RE",
    "QUOTA_RESET_ETA_RE",
    "SESSION_AUTH_EXPIRED_RE",
    "classify_harness_model_quota_family",
    "classify_profile_quota_or_auth_fault",
    "clear_profile_quota_exhaustion",
    "compact_reset_eta",
    "extract_quota_reset_hint",
    "extract_quota_reset_timestamp",
    "format_compact_eta_seconds",
    "harness_model_matches_quota_key",
    "is_burst_rate_limit_fault",
    "is_local_auth_gate_timeout",
    "is_profile_model_exhausted",
    "is_session_auth_expired_error",
    "merge_exhausted_models",
    "models_match_quota_key",
    "parse_burst_retry_delay_seconds",
    "parse_reset_eta_seconds",
    "profile_exhausted_models",
    "quota_state_path",
    "record_profile_quota_exhausted",
    "resolve_effective_harness_model",
    "resolve_quota_exhaustion_key",
]

PROFILE_QUOTA_STATE_FILENAME = "quota_state.json"
WILD_MODEL_KEY = "*"
AGY_GEMINI_PRO_POOL_KEY = "antigravity-gemini-pro/*"
AGY_GEMINI_FLASH_POOL_KEY = "antigravity-gemini-flash/*"
AGY_3P_POOL_KEY = "antigravity-3p/*"
ANTIGRAVITY_DEFAULT_GEMINI_PRO_KEY = "gemini-pro"
CODEX_DEFAULT_MAIN_KEY = "codex-main"
CLAUDE_DEFAULT_SONNET_KEY = "claude-sonnet"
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
LOCAL_AUTH_TIMEOUT_RE = re.compile(
    r"timed out waiting for (?:local antigravity )?singleflight (?:auth lock|sign-in check)"
    r"|singleflight auth lock"
    r"|auth probe timed out"
    r"|['\"]?agy models['\"]?\s+probe timed out",
    re.IGNORECASE,
)
SESSION_AUTH_EXPIRED_RE = re.compile(
    r"authentication[_ ](?:error|failed|required|unavailable)"
    r"|token[_ ]expired"
    r"|not logged in(?:to)?"
    r"|\b(?:unauthorized|unauthenticated)\b"
    r"|\b(?:http|status)[_ =:]*401\b"
    r"|re-authenticate"
    r"|please sign in"
    r"|sign in again",
    re.IGNORECASE,
)


def is_local_auth_gate_timeout(detail: str) -> bool:
    """Return whether `detail` is a local auth lock or local probe timeout, never remote 401."""
    return bool(detail and LOCAL_AUTH_TIMEOUT_RE.search(detail))


def is_session_auth_expired_error(detail: str) -> bool:
    """Return whether `detail` reflects an actual expired or missing sign-in, excluding local timeouts."""
    return bool(
        detail and not is_local_auth_gate_timeout(detail) and SESSION_AUTH_EXPIRED_RE.search(detail)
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
    is_auth_fault = is_session_auth_expired_error(detail) or bool(
        INVALID_API_KEY_RE.search(detail)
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
    """Return whether `model_key` belongs to Antigravity's third-party Claude/GPT (`3p-*`) pool."""
    lowered = model_key.lower()
    if (
        lowered == AGY_3P_POOL_KEY
        or "claude" in lowered
        or lowered.startswith(("3p/", "3p-", "3p_", "anthropic/", "openai/"))
    ):
        return True
    tokens = set(re.findall(r"[a-z0-9]+", lowered))
    return bool(tokens & {"gpt", "o3", "o4", "3p"})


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


_DEFAULT_MODEL_CACHE_LOCK = threading.RLock()
_DEFAULT_MODEL_CACHE: OrderedDict[
    tuple[str, str, bool, tuple[tuple[int, int], ...]],
    str,
] = OrderedDict()


def _fast_stat_sig(path: Path) -> tuple[int, int]:
    """Return `(st_mtime_ns, st_size)` for `path`, or `(0, 0)` when missing."""
    try:
        st = path.stat()
    except OSError:
        return (0, 0)
    return (st.st_mtime_ns, st.st_size)


def _resolve_profile_dir_and_default_flag(
    normalized_harness: str,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> tuple[Path | None, bool]:
    """Pure read-only resolution of `(config_dir, is_default)` without mutating profile links."""
    default_dir = default_harness_config_dir(normalized_harness, home=home)
    if profile_dir is not None:
        resolved = profile_dir.expanduser()
        if is_default_profile is not None:
            return resolved, is_default_profile
        is_def = resolved == default_dir
        if not is_def:
            with suppress(OSError):
                is_def = resolved.resolve() == default_dir.resolve()
        return resolved, is_def
    if normalized_harness not in ISOLATED_PROFILE_HARNESSES:
        return None, bool(is_default_profile)
    eff_id = resolve_effective_profile_id(normalized_harness, profile_id, home)
    if eff_id == SIGNED_OUT_PROFILE_ID:
        return None, False
    if eff_id != "default":
        isolated_dir = isolated_profiles_directory(normalized_harness, home=home) / eff_id
        if is_promoted_profile_dir(isolated_dir):
            return isolated_dir, (False if is_default_profile is None else is_default_profile)
    return default_dir, (eff_id == "default" if is_default_profile is None else is_default_profile)


def resolve_effective_harness_model(
    harness_key: str,
    model: str | None,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> str:
    """Resolve `(harness_key, model)` into a non-wildcard effective quota model slug.

    Seats launched without an explicit `--model` (`model=None`) run each backend's configured or
    built-in default quota bucket rather than a cross-bucket wildcard `*`:
    - `antigravity`: `gemini-pro` (Gemini Pro shared pool)
    - `codex`: `<CODEX_HOME>/config.toml` `model` when configured, else `codex-main`
    - `claude`: `<CLAUDE_CONFIG_DIR>/settings.json` `model` / `ANTHROPIC_MODEL`, else `claude-sonnet`
    - `pi`: `<PI_CODING_AGENT_DIR>/settings.json` `defaultProvider`/`defaultModel` adapted to the
      profile's configured credentials, single configured provider, or neutral `pi-default/*`
    """
    normalized = normalize_budget_harness_key(harness_key)
    cleaned = normalize_quota_model_key(model)
    if cleaned != WILD_MODEL_KEY:
        if normalized == "pi":
            cfg_dir, _ = _resolve_profile_dir_and_default_flag(
                normalized,
                profile_id=profile_id,
                profile_dir=profile_dir,
                is_default_profile=is_default_profile,
                home=home,
            )
            if cfg_dir is not None:
                adapted = adapt_pi_google_model_provider(cleaned, config_dir=cfg_dir, home=home)
                if adapted:
                    return normalize_quota_model_key(adapted)
        return cleaned

    if normalized == "antigravity":
        return ANTIGRAVITY_DEFAULT_GEMINI_PRO_KEY

    cfg_dir, is_def = _resolve_profile_dir_and_default_flag(
        normalized,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    if cfg_dir is None:
        if normalized == "codex":
            return CODEX_DEFAULT_MAIN_KEY
        if normalized == "claude":
            return CLAUDE_DEFAULT_SONNET_KEY
        if normalized == "pi":
            return PI_DEFAULT_POOL_KEY
        return normalized

    default_cfg_dir = default_harness_config_dir(normalized, home=home)
    watched: tuple[Path, ...]
    if normalized == "codex":
        watched = (cfg_dir / "config.toml", default_cfg_dir / "config.toml")
    elif normalized == "claude":
        watched = (cfg_dir / "settings.json", default_cfg_dir / "settings.json")
    else:
        watched = (
            cfg_dir / "settings.json",
            cfg_dir / "auth.json",
            default_cfg_dir / "settings.json",
        )
    stat_tuple = tuple(_fast_stat_sig(p) for p in watched)
    ambient_hint = ""
    if is_def and normalized == "claude":
        ambient_hint = (
            os.environ.get("ANTHROPIC_MODEL", "").strip()
            or os.environ.get("ANTHROPIC_DEFAULT_MODEL", "").strip()
        )
    cache_key = (normalized, f"{cfg_dir}:{ambient_hint}", is_def, stat_tuple)
    with _DEFAULT_MODEL_CACHE_LOCK:
        if (cached := _DEFAULT_MODEL_CACHE.get(cache_key)) is not None:
            _DEFAULT_MODEL_CACHE.move_to_end(cache_key)
            return cached

    resolved_key: str
    if normalized == "codex":
        resolved_key = CODEX_DEFAULT_MAIN_KEY
        cfg_toml = cfg_dir / "config.toml"
        if not cfg_toml.is_file() and not is_def:
            cfg_toml = default_cfg_dir / "config.toml"
        if cfg_toml.is_file():
            with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
                parsed_toml = tomllib.loads(cfg_toml.read_text(encoding="utf-8"))
                raw_m = parsed_toml.get("model")
                if isinstance(raw_m, str) and raw_m.strip():
                    norm_m = normalize_quota_model_key(raw_m)
                    if norm_m != WILD_MODEL_KEY:
                        resolved_key = norm_m
    elif normalized == "claude":
        resolved_key = CLAUDE_DEFAULT_SONNET_KEY
        settings_path = cfg_dir / "settings.json"
        if not settings_path.is_file() and not is_def:
            settings_path = default_cfg_dir / "settings.json"
        settings = read_json_object(settings_path) or {}
        env_block = settings.get("env")
        env_map = env_block if isinstance(env_block, Mapping) else {}
        candidates = [
            env_map.get("ANTHROPIC_MODEL"),
            *(
                [os.environ.get("ANTHROPIC_MODEL")]
                if is_def and "ANTHROPIC_MODEL" not in CLAUDE_SECRET_ENV_KEYS
                else []
            ),
            settings.get("model"),
            env_map.get("ANTHROPIC_DEFAULT_MODEL"),
            *(
                [os.environ.get("ANTHROPIC_DEFAULT_MODEL")]
                if is_def and "ANTHROPIC_DEFAULT_MODEL" not in CLAUDE_SECRET_ENV_KEYS
                else []
            ),
        ]
        for cand in candidates:
            if isinstance(cand, str) and cand.strip():
                norm_m = normalize_quota_model_key(cand)
                if norm_m != WILD_MODEL_KEY:
                    resolved_key = norm_m
                    break
    elif normalized == "pi":
        settings_path = cfg_dir / "settings.json"
        if not settings_path.is_file() and not is_def:
            settings_path = default_cfg_dir / "settings.json"
        settings = read_json_object(settings_path) or {}
        def_prov = str(settings.get("defaultProvider") or "").strip().lower()
        def_mod = str(settings.get("defaultModel") or "").strip()
        providers = configured_pi_providers(cfg_dir, include_ambient=is_def)
        if def_prov and def_mod:
            adapted = adapt_pi_google_model_provider(
                f"{def_prov}/{def_mod}",
                config_dir=cfg_dir,
                home=home,
            )
            resolved_key = normalize_quota_model_key(adapted or f"{def_prov}/{def_mod}")
        elif def_prov:
            if (
                def_prov == "google-ai-ultra"
                and "google-ai-ultra" not in providers
                and "google" in providers
            ):
                resolved_key = "google/*"
            elif (
                def_prov == "google"
                and "google" not in providers
                and "google-ai-ultra" in providers
            ):
                resolved_key = GOOGLE_AI_ULTRA_POOL_KEY
            else:
                resolved_key = f"{def_prov}/*"
        elif len(providers) == 1:
            only_prov = next(iter(providers))
            resolved_key = f"{only_prov}/*"
        else:
            resolved_key = PI_DEFAULT_POOL_KEY
    else:
        resolved_key = normalized

    with _DEFAULT_MODEL_CACHE_LOCK:
        _DEFAULT_MODEL_CACHE[cache_key] = resolved_key
        _DEFAULT_MODEL_CACHE.move_to_end(cache_key)
        while len(_DEFAULT_MODEL_CACHE) > _MAX_QUOTA_STATE_CACHE_ENTRIES:
            _DEFAULT_MODEL_CACHE.popitem(last=False)
    return resolved_key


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
    """Resolve the persisted per-profile exhaustion key from configured/live model and error text.

    Maps `auth_expired=True` (`401` / expired OAuth grant) unconditionally to `WILD_MODEL_KEY`
    (`'*'`) so expired credentials rotate all seats sharing that account. For `429` quota limits,
    resolves `model=None` default seats to their concrete live or profile-default physical quota
    bucket across all four harnesses (`antigravity`, `codex`, `claude`, `pi`) so a sub-bucket `429`
    never degenerates into an account-wide wildcard `'*'`.
    """
    if auth_expired or (bool(reason.strip()) and classify_profile_quota_or_auth_fault(reason)[1]):
        return WILD_MODEL_KEY
    normalized = normalize_budget_harness_key(harness_key)
    configured_key = normalize_quota_model_key(model)
    live_key = normalize_quota_model_key(runtime_model) if runtime_model else ""
    if (
        configured_key == WILD_MODEL_KEY
        and not reason.strip()
        and not live_key
        and normalized not in ISOLATED_PROFILE_HARNESSES
    ):
        return WILD_MODEL_KEY

    effective_key = (
        live_key
        if (configured_key == WILD_MODEL_KEY and live_key and live_key != WILD_MODEL_KEY)
        else configured_key
    )
    lowered_reason = reason.lower()
    reason_tokens = set(re.findall(r"[a-z0-9]+", lowered_reason))
    if normalized == "antigravity":
        if effective_key == WILD_MODEL_KEY:
            if (
                "claude" in lowered_reason
                or "anthropic" in lowered_reason
                or "openai" in lowered_reason
                or bool(reason_tokens & {"3p", "gpt", "o3", "o4"})
            ):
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
        if configured_key == WILD_MODEL_KEY:
            if live_key and live_key != WILD_MODEL_KEY:
                return live_key
            eff_pi = resolve_effective_harness_model(
                normalized,
                None,
                profile_id=profile_id,
                profile_dir=profile_dir,
                is_default_profile=is_default_profile,
                home=home,
            )
            return GOOGLE_AI_ULTRA_POOL_KEY if eff_pi.startswith("google-ai-ultra/") else eff_pi
        return configured_key

    if configured_key == WILD_MODEL_KEY:
        if live_key and live_key != WILD_MODEL_KEY:
            return live_key
        return resolve_effective_harness_model(
            normalized,
            None,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default_profile,
            home=home,
        )
    return configured_key


_PI_PROVIDER_FAMILY_LABELS: dict[str, str] = {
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

_HARNESS_SHARED_BUCKET_FAMILIES: dict[str, frozenset[str]] = {
    "antigravity": frozenset({"Gemini", "Gemini Flash", "Claude"}),
    "codex": frozenset({"Codex", "Codex Spark"}),
    "claude": frozenset({"Claude Sonnet", "Claude Opus", "Claude Haiku"}),
    "pi": frozenset({"Google Ultra", "Codex", "Codex Spark", "DeepSeek", "Moonshot"}),
}


def classify_harness_model_quota_family(
    harness_key: str,
    model: str | None,
    *,
    profile_id: str | None = None,
    profile_dir: Path | None = None,
    is_default_profile: bool | None = None,
    home: Path | None = None,
) -> str:
    """Classify `(harness_key, model)` into its physical shared quota bucket family label."""
    normalized = normalize_budget_harness_key(harness_key)
    effective = resolve_effective_harness_model(
        normalized,
        model,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    model_tokens = set(re.findall(r"[a-z0-9]+", effective))

    if normalized == "codex":
        if effective == CODEX_SPARK_POOL_KEY or _is_codex_spark_model_key(effective):
            return "Codex Spark"
        return "Codex"

    if normalized == "claude":
        if effective == "claude-opus/*" or ("opus" in model_tokens and effective != "opusplan"):
            return "Claude Opus"
        if effective == "claude-haiku/*" or "haiku" in model_tokens:
            return "Claude Haiku"
        if (
            effective in (CLAUDE_DEFAULT_POOL_KEY, "claude-sonnet/*")
            or "claude" in model_tokens
            or effective
            in {
                "sonnet",
                "default",
                "best",
                "opusplan",
                "fable",
            }
        ):
            return "Claude Sonnet"

    if normalized == "pi":
        if effective == PI_DEFAULT_POOL_KEY:
            return "Default"
        if effective == GOOGLE_AI_ULTRA_POOL_KEY or effective.startswith("google-ai-ultra/"):
            return "Google Ultra"
        if effective.startswith("google/"):
            return "Google Flash" if bool(model_tokens & GEMINI_FLASH_TIER_TOKENS) else "Google Pro"
        if effective.startswith("openai-codex/"):
            return (
                "Codex Spark"
                if ("spark" in model_tokens or "bengalfox" in model_tokens)
                else "Codex"
            )
        if "/" in effective:
            provider_prefix = effective.split("/", 1)[0].strip().lower()
            if mapped := _PI_PROVIDER_FAMILY_LABELS.get(provider_prefix):
                return mapped
            return provider_prefix.capitalize() if provider_prefix else "Default"
        if mapped := _PI_PROVIDER_FAMILY_LABELS.get(effective):
            return mapped
        if "gemini" in model_tokens:
            return "Google Flash" if bool(model_tokens & GEMINI_FLASH_TIER_TOKENS) else "Google Pro"

    if normalized == "antigravity" and _is_agy_3p_model_key(effective):
        return "Claude"
    if effective == AGY_GEMINI_FLASH_POOL_KEY:
        return "Gemini Flash"
    if effective in (AGY_GEMINI_PRO_POOL_KEY, "antigravity-gemini/*"):
        return "Gemini"
    if (
        "gemini" in model_tokens
        or "gemma" in model_tokens
        or (not model_tokens and normalized == "antigravity")
    ):
        return "Gemini Flash" if bool(model_tokens & GEMINI_FLASH_TIER_TOKENS) else "Gemini"
    if "claude" in model_tokens:
        return "Claude"
    if "gpt" in model_tokens or any(tok.startswith(("o1", "o3", "o4")) for tok in model_tokens):
        return "GPT"
    if effective and effective != WILD_MODEL_KEY:
        head = effective.split("-", 1)[0].split("/", 1)[-1]
        return head.capitalize() if head else "Default"
    return "Default"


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
    """Return whether `recorded_key` in `harness_key`'s `quota_state.json` blocks `configured_model`.

    Resolves `configured_model=None` to `harness_key`'s effective default model on the target
    profile rather than wildcard `*`, and matches shared physical quota buckets symmetrically across
    Antigravity (`Gemini` vs `Gemini Flash` vs `Claude`), Codex (`Codex` vs `Codex Spark`),
    Claude Code (`Claude Sonnet` vs `Claude Opus` vs `Claude Haiku`), and Pi (`Google Ultra`,
    `OpenAI Codex`, and provider balance buckets).
    """
    normalized_harness = normalize_budget_harness_key(harness_key)
    recorded_normalized = normalize_quota_model_key(recorded_key)
    if recorded_normalized == WILD_MODEL_KEY:
        return True
    effective_configured = resolve_effective_harness_model(
        normalized_harness,
        configured_model,
        profile_id=profile_id,
        profile_dir=profile_dir,
        is_default_profile=is_default_profile,
        home=home,
    )
    if normalized_harness == "pi" and (
        (
            effective_configured.startswith("google/")
            and recorded_normalized.startswith("google-ai-ultra/")
            and recorded_normalized != GOOGLE_AI_ULTRA_POOL_KEY
        )
        or (
            effective_configured.startswith("google-ai-ultra/")
            and effective_configured != GOOGLE_AI_ULTRA_POOL_KEY
            and recorded_normalized.startswith("google/")
        )
    ):
        cfg_slug = _strip_google_provider_slug(effective_configured)
        rec_slug = _strip_google_provider_slug(recorded_normalized)
        if cfg_slug and rec_slug and cfg_slug == rec_slug:
            return True
    shared_buckets = _HARNESS_SHARED_BUCKET_FAMILIES.get(normalized_harness, frozenset())
    if shared_buckets:
        configured_family = classify_harness_model_quota_family(
            normalized_harness,
            effective_configured,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default_profile,
            home=home,
        )
        recorded_family = classify_harness_model_quota_family(
            normalized_harness,
            recorded_normalized,
            profile_id=profile_id,
            profile_dir=profile_dir,
            is_default_profile=is_default_profile,
            home=home,
        )
        if configured_family in shared_buckets or recorded_family in shared_buckets:
            return configured_family == recorded_family
    return models_match_quota_key(effective_configured, recorded_normalized)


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
        profile_id=clean_profile,
        home=home,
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
    if (
        not auth_expired
        and model is not None
        and not harness_model_matches_quota_key(
            normalized,
            model,
            model_key,
            profile_id=clean_profile,
            home=home,
        )
    ):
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
    only_auth_expired: bool = False,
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
                (only_auth_expired and bucket[key].get("auth_expired") is not True)
                or (preserve_auth_expired and bucket[key].get("auth_expired") is True)
                or (exact_key is not None and key != exact_key)
                or (
                    model is not None
                    and not harness_model_matches_quota_key(
                        normalized,
                        model,
                        key,
                        profile_id=clean_profile,
                        home=home,
                    )
                )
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
    clean_profile = profile_id.strip() or "default"
    return any(
        harness_model_matches_quota_key(
            harness_key,
            model,
            key,
            profile_id=clean_profile,
            home=home,
        )
        for key, _ in profile_exhausted_models(harness_key, clean_profile, now=now, home=home)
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
            if entry.get("auth_expired") is True:
                if is_local_auth_gate_timeout(str(entry.get("reason") or "")):
                    mutated = True
                    continue
                if (
                    isinstance(recorded_mtime := entry.get("cred_mtime_ns"), int)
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
