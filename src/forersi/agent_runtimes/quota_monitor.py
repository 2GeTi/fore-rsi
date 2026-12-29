# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner subscription quota snapshots, polymorphic runway-slack physics, and on-demand probing.

Owns `<user_state_dir>/subscription_quota/<stem>.json` (`0o600`), model-to-window matching
(`quota_pool_matches_model`), backend-polymorphic `QuotaWindowPolicy` runway slack evaluation
(`evaluate_profile_runway_slack`), and staggered anti-risk on-demand refreshes (`refresh_account`,
`ensure_session_pool_quotas_fresh`) across Antigravity, Codex, Claude Code, and Pi.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from typing import Any, BinaryIO, Literal, Protocol, cast

from loguru import logger
from pydantic import BaseModel, Field

from forersi.agent_runtimes.account_profiles import (
    AGY_3P_POOL_KEY,
    GEMINI_FLASH_TIER_TOKENS,
    HARNESS_AMBIENT_API_KEYS,
    HARNESS_AMBIENT_OAUTH_GATEWAY_VARS,
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SavedAccountProfile,
    account_key,
    apply_harness_profile_environment,
    clear_profile_quota_exhaustion,
    default_harness_config_dir,
    find_claude_cli,
    find_pi_cli,
    harness_model_matches_quota_key,
    inspect_profile_directory,
    is_offline_verification_sandbox,
    is_profile_model_exhausted,
    isolated_profiles_directory,
    pi_profile_model_tier,
    profile_exhausted_models,
    resolve_effective_harness_model,
    resolve_profile_config_dir,
    state_root_for_home,
)
from forersi.agent_runtimes.account_profiles.provisioning import (
    is_promoted_profile_dir,
    resolve_effective_profile_id,
)
from forersi.agent_runtimes.account_profiles.quota_state import CODEX_SPARK_TIER_TOKENS
from forersi.agent_runtimes.account_profiles.session_keys import (
    HOST_OCCUPANCY_STALE_SECONDS,
    read_cached_private_json,
    session_harness_dir,
)
from forersi.agent_runtimes.ephemeral import run_headless_cli
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.pi.quota import pi_balance_keys, query_pi_balances
from forersi.config import WorkflowConfig, user_state_dir
from forersi.sessions.location import owns_native_harness_storage
from forersi.utils.paths import (
    read_json_object,
    try_lock_file_nonblocking,
    unlock_file,
    write_private_text,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.runtime.subworkflows import resolve_root_owning_session_dir

__all__ = [
    "AccountQuota",
    "ProfileRunwayAssessment",
    "QuotaReading",
    "QuotaWindowPolicy",
    "currency_pool_matches_model",
    "ensure_session_pool_quotas_fresh",
    "evaluate_profile_runway_slack",
    "has_depleted_model_bucket",
    "is_profile_quota_healthy",
    "needs_active_quota_refresh",
    "parse_account_windows",
    "peek_cached_account_quota",
    "query_depleted_profile_reset_at",
    "quota_pool_matches_model",
    "quota_window_policy_for_harness",
    "refresh_account",
    "schedule_session_pool_quota_probe",
]

CACHE_SECONDS = 300
CACHE_JITTER_RANGE: tuple[float, float] = (0.85, 1.20)
ACTIVE_PROBE_INTERVAL_SECONDS = 900.0
ACTIVE_PROBE_JITTER_RANGE: tuple[float, float] = (1.0, 1.333)
DEPLETED_REUSE_SECONDS = 15.0
DEPLETED_REUSE_JITTER_RANGE: tuple[float, float] = (0.80, 1.30)
QUERY_TIMEOUT = 25
URGENT_SHORT_IGNITION_SLACK_SECONDS = 21_600.0
SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS = 604_800.0
SUBSCRIPTION_EXPIRY_FINAL_GRACE_SECONDS = 172_800.0
SUBSCRIPTION_EXPIRY_HIGH_QUOTA_FRACTION = 0.20
SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS = 86_400.0
_DEPLETED_PERCENT_THRESHOLD = 0.5
_MAX_SNAPSHOT_CACHE_ENTRIES = 256

_GENERIC_POOL_TOKENS: frozenset[str] = frozenset(
    {"weekly", "5h", "daily", "session", "all", "claude", "code", "codex", "3p", "gemini"}
)
_POOL_GOVERNED_BUCKET_PROBES: dict[str, tuple[str, ...]] = {
    "antigravity": ("gemini-pro", "gemini-2.5-flash", "claude-opus-4-6", "gpt-oss-120b"),
    "codex": ("gpt-5.4", "gpt-5.3-codex-spark"),
    "claude": ("claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5"),
}

_SNAPSHOT_CACHE_LOCK = threading.RLock()
_SNAPSHOT_FILE_CACHE: OrderedDict[Path, tuple[int, int, AccountQuota]] = OrderedDict()
_ON_DEMAND_PROBE_COOLDOWNS: OrderedDict[tuple[str, str], float] = OrderedDict()
_ON_DEMAND_HARNESS_LOCKS: dict[str, asyncio.Lock] = {}
_BACKGROUND_PROBE_TASKS: dict[tuple[str, str, tuple[str, ...]], asyncio.Task[None]] = {}


class _LeaseResetAnchor(Protocol):
    """Structural anchor contract satisfied by `SeatProfileLease` without circular imports."""

    @property
    def profile_id(self) -> str: ...

    @property
    def anchor_long_reset_at(self) -> int | None: ...

    @property
    def post_long_reset_turn_at(self) -> float | None: ...


class QuotaReading(BaseModel, frozen=True, allow_inf_nan=False):
    """One native plan window or Pi balance, in the provider's units."""

    pool: str = Field(pattern=r"^[A-Za-z0-9_./-]+$")
    remaining: float
    unit: Literal["%", "USD", "CNY"] = "%"
    minutes: int | None = Field(default=None, gt=0)
    resets_at: int | None = None


class AccountQuota(BaseModel, frozen=True, allow_inf_nan=False):
    """The private cache stores only a login digest, timestamps, and numeric readings."""

    account: str
    checked: float
    readings: list[QuotaReading]
    next_probe_after: float = 0.0


@dataclass(frozen=True, slots=True)
class QuotaWindowPolicy:
    """Backend-specific subscription window coupling and reset-countdown semantics."""

    harness: str
    short_to_long_capacity_ratio: float | None
    lazy_countdown_ignition: bool
    default_short_window_seconds: float = 18_000.0
    default_long_window_seconds: float = 604_800.0
    burn_duration_per_short_window_seconds: float = 2_400.0


@dataclass(frozen=True, slots=True)
class ProfileRunwayAssessment:
    """Computed quota runway slack, countdown-ignition state, and permanent-expiry drain priority."""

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
    active_seat_count: int
    active_seat_load: float = 0.0
    subscription_expires_at: float | None = None
    subscription_expiry_priority: bool = False


def _active_subscription_expiry(
    profile: SavedAccountProfile,
    *,
    now: float,
) -> float | None:
    """Return `profile.subscription_expires_at` when active or within 24h same-day grace."""
    raw_exp = profile.subscription_expires_at
    if raw_exp is None or not math.isfinite(raw_exp):
        return None
    if raw_exp + SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS <= now:
        return None
    return raw_exp


def _unprobed_expiry_runway_seconds(policy: QuotaWindowPolicy) -> float:
    """Return conservative burn runway estimate when a permanently expiring account lacks long-window readings."""
    if policy.short_to_long_capacity_ratio is not None:
        return (
            3.0 * policy.default_short_window_seconds
            + policy.burn_duration_per_short_window_seconds
        )
    return max(
        policy.default_short_window_seconds,
        min(
            policy.default_long_window_seconds * 0.20,
            4.0 * policy.default_short_window_seconds,
        ),
    )


def _is_subscription_expiry_priority(
    subscription_expires_at: float | None,
    *,
    long_resets_at: int | None,
    long_remaining_fraction: float | None,
    now: float,
) -> bool:
    """Return `True` when an account is in its final cycle before permanent cutoff with quota to drain."""
    if subscription_expires_at is None:
        return False
    remaining_s = max(0.0, subscription_expires_at - now)
    in_final_cycle = remaining_s <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS or (
        long_resets_at is not None and subscription_expires_at <= float(long_resets_at)
    )
    if not in_final_cycle:
        return False
    if long_remaining_fraction is None:
        return True
    if remaining_s <= SUBSCRIPTION_EXPIRY_FINAL_GRACE_SECONDS:
        return long_remaining_fraction > 0.05
    return long_remaining_fraction >= SUBSCRIPTION_EXPIRY_HIGH_QUOTA_FRACTION


# Empirical window parameters:
# - `short_to_long_capacity_ratio = 0.225` on Antigravity: one full 5h short window consumes ~22.5%
#   of the 7-day weekly allowance (~4.4 short-window cycles per weekly bucket).
# - `burn_duration_per_short_window_seconds = 2_400.0` (40 min): sustained active multi-turn burn
#   required to drain one 5h short window (`3_600.0` = 60 min on monthly/currency Pi pools).
_BACKEND_WINDOW_POLICIES: dict[str, QuotaWindowPolicy] = {
    "antigravity": QuotaWindowPolicy(
        harness="antigravity",
        short_to_long_capacity_ratio=0.225,
        lazy_countdown_ignition=True,
        default_short_window_seconds=18_000.0,
        default_long_window_seconds=604_800.0,
        burn_duration_per_short_window_seconds=2_400.0,
    ),
    "claude": QuotaWindowPolicy(
        harness="claude",
        short_to_long_capacity_ratio=None,
        lazy_countdown_ignition=False,
        default_short_window_seconds=18_000.0,
        default_long_window_seconds=604_800.0,
        burn_duration_per_short_window_seconds=2_400.0,
    ),
    "codex": QuotaWindowPolicy(
        harness="codex",
        short_to_long_capacity_ratio=None,
        lazy_countdown_ignition=False,
        default_short_window_seconds=18_000.0,
        default_long_window_seconds=604_800.0,
        burn_duration_per_short_window_seconds=2_400.0,
    ),
    "pi": QuotaWindowPolicy(
        harness="pi",
        short_to_long_capacity_ratio=None,
        lazy_countdown_ignition=False,
        default_short_window_seconds=18_000.0,
        default_long_window_seconds=2_592_000.0,
        burn_duration_per_short_window_seconds=3_600.0,
    ),
}


def quota_window_policy_for_harness(harness_key: str) -> QuotaWindowPolicy:
    """Return the polymorphic `QuotaWindowPolicy` governing `harness_key`."""
    normalized = normalize_budget_harness_key(harness_key)
    return _BACKEND_WINDOW_POLICIES.get(
        normalized,
        QuotaWindowPolicy(
            harness=normalized,
            short_to_long_capacity_ratio=None,
            lazy_countdown_ignition=False,
        ),
    )


def _is_codex_spark_label(raw_label: str) -> bool:
    """Return whether `raw_label` names Codex's independent `Codex Spark` (`bengalfox`) bucket."""
    tokens = set(re.findall(r"[a-z0-9]+", raw_label.lower()))
    return bool(tokens & CODEX_SPARK_TIER_TOKENS)


def quota_pool_matches_model(
    pool: str,
    model: str | None,
    *,
    harness: str | None = None,
) -> bool:
    """Return whether a native quota window `pool` governs `model` without cross-tier false positives."""
    pool_lower = pool.lower().strip()
    normalized_harness = normalize_budget_harness_key(harness) if harness else ""
    effective_raw = (model or "").strip()
    if not effective_raw and normalized_harness:
        effective_raw = resolve_effective_harness_model(normalized_harness, None)
    model_clean = effective_raw.lower().removesuffix("[1m]").strip()
    model_tokens = set(re.findall(r"[a-z0-9]+", model_clean))
    if "bengalfox" in model_tokens:
        model_tokens = (model_tokens - {"bengalfox"}) | {"spark"}

    pool_tokens = set(re.findall(r"[a-z0-9]+", pool_lower))
    if "bengalfox" in pool_tokens:
        pool_tokens = (pool_tokens - {"bengalfox"}) | {"spark"}

    if "spark" in pool_tokens:
        return "spark" in model_tokens
    if pool_lower == "codex":
        return "spark" not in model_tokens and (
            not model_tokens
            or not normalized_harness
            or normalized_harness in ("codex", "pi")
            or bool(model_tokens & {"codex", "gpt", "o1", "o3", "o4"})
        )
    if pool_lower == "claude":
        return (
            not model_tokens
            or not normalized_harness
            or normalized_harness == "claude"
            or "claude" in model_tokens
            or model_clean == AGY_3P_POOL_KEY
        )

    if not model_tokens:
        if pool_lower == "3p" or pool_lower.startswith(("3p-", "3p_")):
            return False
        if "spark" in pool_tokens or bool(pool_tokens & {"opus", "haiku"}):
            return False
        if pool_lower.startswith(("claude-", "claude_")):
            return False
        if pool_lower == "gemini" or pool_lower.startswith(("gemini-", "gemini_")):
            extra_tiers = pool_tokens - _GENERIC_POOL_TOKENS
            return not extra_tiers or "pro" in extra_tiers
        return not bool(pool_tokens - _GENERIC_POOL_TOKENS)

    if claude_tiers := (pool_tokens & {"opus", "sonnet", "haiku"}):
        if "gemini" in model_tokens or "gemma" in model_tokens:
            return False
        return model_clean == AGY_3P_POOL_KEY or bool(claude_tiers & model_tokens)

    if pool_lower == "gemini" or pool_lower.startswith(("gemini-", "gemini_")):
        if "gemini" not in model_tokens and "gemma" not in model_tokens:
            return False
        extra_tiers = pool_tokens - _GENERIC_POOL_TOKENS
        if not extra_tiers:
            return True
        if "flash" in extra_tiers:
            return bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
        if "pro" in extra_tiers:
            return not bool(model_tokens & GEMINI_FLASH_TIER_TOKENS)
        return bool(extra_tiers & model_tokens)
    if pool_lower == "3p" or pool_lower.startswith(("3p-", "3p_", "claude-", "claude_")):
        if "gemini" in model_tokens or "gemma" in model_tokens:
            return False
        if model_clean == AGY_3P_POOL_KEY:
            return True
        extra_tiers = pool_tokens - {
            "3p",
            "claude",
            "code",
            "weekly",
            "5h",
            "daily",
            "session",
            "all",
        }
        return not extra_tiers or bool(extra_tiers & model_tokens)
    extra_tiers = pool_tokens - _GENERIC_POOL_TOKENS
    if extra_tiers:
        return bool(extra_tiers & model_tokens)
    pool_compact = "".join(re.findall(r"[a-z0-9]+", pool_lower))
    model_compact = "".join(re.findall(r"[a-z0-9]+", model_clean))
    return bool(pool_compact and (pool_compact in model_compact or model_compact in pool_compact))


async def refresh_account(
    directory: Path,
    harness: str,
    *,
    profile_id: str | None = None,
    root_session_directory: Path | None = None,
    requested: float = 0,
    on_checking: Callable[[], None] | None = None,
) -> AccountQuota | None:
    """Check a signed-in account on demand, sharing results across local budget panels and schedulers."""
    normalized = normalize_budget_harness_key(harness)
    if not await asyncio.to_thread(local_session, directory, root_session_directory):
        return None
    key, credentials = await asyncio.to_thread(quota_login, normalized, profile_id)
    if not key:
        return None
    stem = _quota_snapshot_stem(normalized, profile_id)
    path = state_root_for_home() / "subscription_quota" / f"{stem}.json"
    if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
        await asyncio.to_thread(
            _reconcile_quota_state_from_readings, normalized, profile_id, cached
        )
        return _overlay_recorded_exhaustion(normalized, profile_id, cached, now=time())
    if on_checking:
        on_checking()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = cast(BinaryIO, await asyncio.to_thread(path.with_suffix(".lock").open, "a+b"))
    locked = False
    try:
        waited = False
        async with asyncio.timeout(QUERY_TIMEOUT + 10):
            while not (locked := await asyncio.to_thread(try_lock_file_nonblocking, handle)):
                waited = True
                await asyncio.sleep(random.uniform(0.08, 0.18))
        if waited and key != (await asyncio.to_thread(quota_login, normalized, profile_id))[0]:
            return None
        if cached := await asyncio.to_thread(read_snapshot, path, key, requested):
            await asyncio.to_thread(
                _reconcile_quota_state_from_readings, normalized, profile_id, cached
            )
            return _overlay_recorded_exhaustion(normalized, profile_id, cached, now=time())
        prior_snapshot: AccountQuota | None = None
        with suppress(OSError, ValueError):
            if path.is_file():
                candidate_prior = AccountQuota.model_validate_json(path.read_bytes())
                if candidate_prior.account == key:
                    prior_snapshot = candidate_prior
        try:
            if normalized == "pi":
                readings = [
                    QuotaReading(pool=label, remaining=amount, unit=unit)
                    for label, amount, unit in await query_pi_balances(credentials)
                ]
            else:
                readings = await query_account_windows(normalized, profile_id=profile_id)
        except Exception as error:
            logger.debug("Quota query for {} failed ({})", normalized, type(error).__name__)
            readings = []
        if key != (await asyncio.to_thread(quota_login, normalized, profile_id))[0]:
            return None
        now = time()
        valid = [row for row in readings if row.resets_at is None or row.resets_at > now]
        next_probe_after = now + _compute_jittered_ttl_seconds(key, now)
        if not valid and prior_snapshot is not None:
            prior_valid = [
                row
                for row in prior_snapshot.readings
                if row.resets_at is None or row.resets_at > now
            ]
            if prior_valid:
                result = AccountQuota(
                    account=key,
                    checked=prior_snapshot.checked,
                    readings=prior_valid,
                    next_probe_after=next_probe_after,
                )
                await asyncio.to_thread(write_private_text, path, result.model_dump_json())
                _evict_snapshot_cache(path)
                return _overlay_recorded_exhaustion(normalized, profile_id, result, now=now)
        result = AccountQuota(
            account=key,
            checked=now,
            readings=valid,
            next_probe_after=next_probe_after,
        )
        await asyncio.to_thread(write_private_text, path, result.model_dump_json())
        _evict_snapshot_cache(path)
        await asyncio.to_thread(
            _reconcile_quota_state_from_readings, normalized, profile_id, result
        )
        return _overlay_recorded_exhaustion(normalized, profile_id, result, now=now)
    finally:
        await asyncio.shield(asyncio.to_thread(close_account_lock, handle, locked))


def peek_cached_account_quota(
    harness: str,
    *,
    profile_id: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> AccountQuota | None:
    """Read `<user_state_dir>/subscription_quota/<stem>.json` in `<0.05ms` without subprocesses.

    Returns any on-disk `AccountQuota` matching `(harness, profile_id)`'s current login digest
    whose windows have not yet passed `resets_at`, overlaying any active `quota_state.json`
    exhaustion records so both the budget modal and runway scheduler observe mid-turn `429` hits.
    """
    normalized = normalize_budget_harness_key(harness)
    base_now = time() if now is None else now
    snapshot = _read_raw_cached_account_quota(normalized, profile_id=profile_id, home=home)
    if snapshot is None or not (0.0 < snapshot.checked <= base_now + 5.0):
        return None
    overlaid = _overlay_recorded_exhaustion(
        normalized, profile_id, snapshot, home=home, now=base_now
    )
    valid = [row for row in overlaid.readings if row.resets_at is None or row.resets_at > base_now]
    if valid:
        return (
            overlaid
            if len(valid) == len(overlaid.readings)
            else overlaid.model_copy(update={"readings": valid})
        )
    if not overlaid.readings and base_now < _effective_next_probe_after(overlaid):
        return overlaid
    return None


def is_profile_quota_healthy(
    harness_key: str,
    profile: SavedAccountProfile,
    *,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    """Return whether `profile` is compatible with `model` and non-depleted across `quota_state.json` and cached windows."""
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
    """Return whether `profile` (or `quota_override`) has any depleted bucket matching `target_models`."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time() if now is None else now
    prof_id = profile.profile_id if profile is not None else None
    prof_dir = profile.config_directory if profile is not None else None
    is_def_prof = (profile.profile_id == "default") if profile is not None else None
    effective_models = tuple(
        resolve_effective_harness_model(
            normalized,
            tm,
            profile_id=prof_id,
            profile_dir=prof_dir,
            is_default_profile=is_def_prof,
            home=home,
        )
        for tm in target_models
    )
    depleted = False
    if profile is not None:
        if any(
            is_profile_model_exhausted(
                normalized,
                profile.profile_id,
                eff_m,
                now=base_now,
                home=home,
            )
            for eff_m in effective_models
        ):
            depleted = True
        combined_exhausted = dict(profile.exhausted_models)
        for rec_k, rec_ts in profile_exhausted_models(
            normalized,
            profile.profile_id,
            now=base_now,
            home=home,
        ):
            prior_ts = combined_exhausted.get(rec_k)
            if rec_k not in combined_exhausted or (
                rec_ts is not None and (prior_ts is None or rec_ts > prior_ts)
            ):
                combined_exhausted[rec_k] = rec_ts
        for recorded_key, reset_ts in combined_exhausted.items():
            if (reset_ts is None or reset_ts > base_now) and any(
                harness_model_matches_quota_key(
                    normalized,
                    eff_m,
                    recorded_key,
                    profile_id=profile.profile_id,
                    profile_dir=prof_dir,
                    is_default_profile=is_def_prof,
                    home=home,
                )
                for eff_m in effective_models
            ):
                depleted = True
                if future_resets_out is not None and reset_ts is not None and reset_ts > base_now:
                    future_resets_out.append(reset_ts)
    cached = (
        quota_override
        if quota_override is not None
        else (
            peek_cached_account_quota(
                normalized,
                profile_id=profile.profile_id,
                home=home,
                now=base_now,
            )
            if profile is not None
            else None
        )
    )
    if cached is not None:
        for row in cached.readings:
            if row.resets_at is not None and row.resets_at <= base_now:
                continue
            matched = (
                any(
                    quota_pool_matches_model(row.pool, eff_m, harness=normalized)
                    for eff_m in effective_models
                )
                if row.unit == "%"
                else any(
                    currency_pool_matches_model(row.pool, eff_m, profile_dir=prof_dir)
                    for eff_m in effective_models
                )
            )
            if not matched:
                continue
            if (row.unit == "%" and row.remaining <= _DEPLETED_PERCENT_THRESHOLD) or (
                row.unit != "%" and row.remaining <= 0.0
            ):
                depleted = True
                if (
                    future_resets_out is not None
                    and row.resets_at is not None
                    and row.resets_at > base_now
                ):
                    future_resets_out.append(float(row.resets_at))
    return depleted


def evaluate_profile_runway_slack(
    harness_key: str,
    profile: SavedAccountProfile,
    *,
    model: str | None = None,
    lease: _LeaseResetAnchor | None = None,
    active_seat_count: int = 0,
    active_seat_load: float | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> ProfileRunwayAssessment | None:
    """Evaluate `profile`'s compatibility, runway `slack_seconds`, and lazy-countdown ignition state."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time() if now is None else now
    effective_seat_load = float(active_seat_count) if active_seat_load is None else active_seat_load
    is_def_prof = profile.profile_id == "default"
    effective_model = resolve_effective_harness_model(
        normalized,
        model,
        profile_id=profile.profile_id,
        profile_dir=profile.config_directory,
        is_default_profile=is_def_prof,
        home=home,
    )
    if any(
        harness_model_matches_quota_key(
            normalized,
            effective_model,
            key,
            profile_id=profile.profile_id,
            profile_dir=profile.config_directory,
            is_default_profile=is_def_prof,
            home=home,
        )
        for key, _ in profile.exhausted_models
    ) or is_profile_model_exhausted(
        normalized,
        profile.profile_id,
        effective_model,
        now=base_now,
        home=home,
    ):
        return None
    pi_tier = pi_profile_model_tier(profile, model) if normalized == "pi" else 0
    if pi_tier is None:
        return None

    policy = quota_window_policy_for_harness(normalized)
    sub_expires_at = _active_subscription_expiry(profile, now=base_now)
    raw_snapshot = _read_raw_cached_account_quota(
        normalized,
        profile_id=profile.profile_id,
        expected_key=profile.quota_account_key or None,
        home=home,
    )
    checked_at = (
        raw_snapshot.checked
        if (raw_snapshot is not None and 0.0 < raw_snapshot.checked <= base_now + 5.0)
        else None
    )
    overlaid = (
        _overlay_recorded_exhaustion(
            normalized,
            profile.profile_id,
            raw_snapshot,
            home=home,
            now=base_now,
        )
        if (raw_snapshot is not None and checked_at is not None)
        else None
    )

    active_pct_windows: list[QuotaReading] = []
    expired_long_resets: list[int] = []
    if overlaid is not None:
        for row in overlaid.readings:
            if row.unit != "%":
                if row.remaining <= 0.0 and currency_pool_matches_model(
                    row.pool,
                    effective_model,
                    profile_dir=profile.config_directory,
                ):
                    return None
                continue
            if not quota_pool_matches_model(row.pool, effective_model, harness=normalized):
                continue
            if row.resets_at is None or row.resets_at > base_now:
                active_pct_windows.append(row)
            elif row.minutes is None or row.minutes >= 1440:
                expired_long_resets.append(row.resets_at)

    if any(w.remaining <= _DEPLETED_PERCENT_THRESHOLD for w in active_pct_windows):
        return None

    lease_matches = lease is not None and lease.profile_id == profile.profile_id
    lease_anchor_long = lease.anchor_long_reset_at if lease_matches and lease is not None else None
    disk_expired_long = max(expired_long_resets) if expired_long_resets else None
    crossed_long_reset_at: int | None = None
    for candidate_reset in (lease_anchor_long, disk_expired_long):
        if (
            candidate_reset is not None
            and base_now >= candidate_reset
            and (crossed_long_reset_at is None or candidate_reset > crossed_long_reset_at)
        ):
            crossed_long_reset_at = candidate_reset

    post_reset_turn = lease.post_long_reset_turn_at if lease_matches and lease is not None else None
    locked_post_reset_turn = bool(
        crossed_long_reset_at is not None
        and post_reset_turn is not None
        and post_reset_turn >= crossed_long_reset_at
    )

    if not active_pct_windows:
        needs_long_ign = bool(
            policy.lazy_countdown_ignition
            and crossed_long_reset_at is not None
            and not locked_post_reset_turn
        )
        post_ignited_slack: float | None = None
        synth_long_reset: int | None = None
        unprobed_runway: float | None = None
        if (
            policy.lazy_countdown_ignition
            and locked_post_reset_turn
            and post_reset_turn is not None
        ):
            synth_long_reset = int(post_reset_turn + policy.default_long_window_seconds)
            unprobed_runway = (
                3.0 * policy.default_short_window_seconds
                + policy.burn_duration_per_short_window_seconds
            )
            eff_deadline = (
                min(float(synth_long_reset), sub_expires_at)
                if sub_expires_at is not None
                else float(synth_long_reset)
            )
            post_ignited_slack = max(0.0, eff_deadline - base_now) - unprobed_runway
        elif sub_expires_at is not None and (
            max(0.0, sub_expires_at - base_now) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
        ):
            unprobed_runway = _unprobed_expiry_runway_seconds(policy)
            post_ignited_slack = max(0.0, sub_expires_at - base_now) - unprobed_runway
        sub_priority = _is_subscription_expiry_priority(
            sub_expires_at,
            long_resets_at=synth_long_reset,
            long_remaining_fraction=1.0 if synth_long_reset is not None else None,
            now=base_now,
        )
        return ProfileRunwayAssessment(
            profile=profile,
            pi_tier=pi_tier,
            has_quota_windows=post_ignited_slack is not None,
            snapshot_checked_at=checked_at,
            long_remaining_fraction=1.0 if synth_long_reset is not None else None,
            short_remaining_fraction=None,
            long_resets_at=synth_long_reset,
            short_resets_at=None,
            crossed_long_reset_at=crossed_long_reset_at,
            required_short_resets=0,
            min_runway_seconds=unprobed_runway,
            slack_seconds=post_ignited_slack,
            needs_long_ignition=needs_long_ign,
            needs_urgent_short_ignition=False,
            active_seat_count=active_seat_count,
            active_seat_load=effective_seat_load,
            subscription_expires_at=sub_expires_at,
            subscription_expiry_priority=sub_priority,
        )

    short_candidates, long_candidates = _partition_short_and_long_windows(active_pct_windows)
    long_rem = (
        min(max(0.0, min(1.0, w.remaining / 100.0)) for w in long_candidates)
        if long_candidates
        else None
    )
    short_rem = (
        min(max(0.0, min(1.0, w.remaining / 100.0)) for w in short_candidates)
        if short_candidates
        else None
    )

    short_specs: list[tuple[QuotaReading, float, int | None, float, bool]] = []
    for sw in short_candidates:
        sw_rem = max(0.0, min(1.0, sw.remaining / 100.0))
        sw_reset = sw.resets_at if (sw.resets_at and sw.resets_at > base_now) else None
        sw_period = float(sw.minutes * 60) if sw.minutes else policy.default_short_window_seconds
        sw_unignited = bool(
            policy.lazy_countdown_ignition
            and (
                sw_reset is None
                or (sw.remaining >= 99.9 and (sw_reset - base_now) >= (sw_period - 5.0))
            )
        )
        short_specs.append((sw, sw_rem, sw_reset, sw_period, sw_unignited))

    short_reset: int | None = None
    short_period_s = policy.default_short_window_seconds
    short_unignited = bool(policy.lazy_countdown_ignition and not short_specs)
    if short_specs:
        binding_short = min(
            short_specs,
            key=lambda item: (
                (float(item[2]) - base_now)
                - item[1] * policy.burn_duration_per_short_window_seconds
                if item[2] is not None
                else float("inf"),
                item[1],
            ),
        )
        short_reset = binding_short[2]
        short_period_s = binding_short[3]
        short_unignited = any(item[4] for item in short_specs)

    long_reset: int | None = None
    needs_long_ignition = bool(
        policy.lazy_countdown_ignition
        and (
            (
                crossed_long_reset_at is not None
                and not locked_post_reset_turn
                and all(not (w.resets_at and w.resets_at > base_now) for w in long_candidates)
            )
            or any(
                w.remaining >= 99.5 and not (w.resets_at and w.resets_at > base_now)
                for w in long_candidates
            )
        )
    )

    k_resets = 0
    min_runway_s: float | None = None
    slack_s: float | None = None

    # Evaluate joint concurrent long-window constraints (`min` usable ceiling before each window's
    # `resets_at`, selecting the minimum/tightest `slack_seconds` so expiring pools are never masked
    # by a slightly lower-percentage sub-pool that resets days later).
    long_evals: list[tuple[float | None, int | None, int, float]] = []
    for lw in long_candidates:
        lw_reset = lw.resets_at if (lw.resets_at and lw.resets_at > base_now) else None
        lw_period = float(lw.minutes * 60) if lw.minutes else policy.default_long_window_seconds
        if (
            lw_reset is None
            and crossed_long_reset_at is not None
            and locked_post_reset_turn
            and post_reset_turn is not None
        ):
            lw_reset = int(post_reset_turn + lw_period)
            eff_lw_rem = 1.0
        elif lw_reset is not None:
            eff_lw_rem = min(
                max(0.0, min(1.0, u.remaining / 100.0))
                for u in long_candidates
                if not (u.resets_at and u.resets_at > base_now) or u.resets_at >= lw_reset
            )
        else:
            eff_lw_rem = (
                long_rem if long_rem is not None else max(0.0, min(1.0, lw.remaining / 100.0))
            )

        if policy.short_to_long_capacity_ratio is not None:
            c_short = policy.short_to_long_capacity_ratio
            eff_short_rem = short_rem if short_rem is not None else 1.0
            cur_absorb = min(eff_lw_rem, eff_short_rem * c_short)
            rem_after_cur = max(0.0, eff_lw_rem - cur_absorb)
            lw_k = math.ceil(round(rem_after_cur / c_short, 9)) if rem_after_cur > 1e-9 else 0
            if lw_k == 0:
                burn_frac = min(1.0, eff_lw_rem / c_short) if c_short > 0 else eff_lw_rem
                lw_runway = burn_frac * policy.burn_duration_per_short_window_seconds
            else:
                blocking_waits = [
                    sp_period
                    if (sp_unig or sp_reset is None)
                    else max(0.0, float(sp_reset) - base_now)
                    for _, sp_rem, sp_reset, sp_period, sp_unig in short_specs
                    if sp_rem * c_short < eff_lw_rem - 1e-9
                ]
                first_wait_s = (
                    max(blocking_waits)
                    if blocking_waits
                    else (
                        short_period_s
                        if (short_unignited or short_reset is None)
                        else max(0.0, float(short_reset) - base_now)
                    )
                )
                tail_rem = max(0.0, rem_after_cur - (lw_k - 1) * c_short)
                tail_frac = max(0.05, min(1.0, tail_rem / c_short))
                lw_runway = (
                    first_wait_s
                    + (lw_k - 1) * short_period_s
                    + tail_frac * policy.burn_duration_per_short_window_seconds
                )
            eff_deadline: float | None = None
            if lw_reset is not None and sub_expires_at is not None:
                eff_deadline = min(float(lw_reset), sub_expires_at)
            elif lw_reset is not None:
                eff_deadline = float(lw_reset)
            elif sub_expires_at is not None and (
                max(0.0, sub_expires_at - base_now) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
            ):
                eff_deadline = sub_expires_at
            lw_slack = (
                max(0.0, eff_deadline - base_now) - lw_runway
                if eff_deadline is not None
                else None
            )
            long_evals.append((lw_slack, lw_reset, lw_k, lw_runway))
        elif lw_reset is not None or (
            sub_expires_at is not None
            and max(0.0, sub_expires_at - base_now) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
        ):
            dynamic_full_burn_s = max(
                short_period_s,
                min(lw_period * 0.20, 4.0 * short_period_s),
            )
            choke_waits = [
                max(0.0, float(sp_reset) - base_now) * (1.0 - sp_rem)
                for _, sp_rem, sp_reset, _, _ in short_specs
                if sp_reset is not None and sp_rem < 0.25 and eff_lw_rem > 0.25
            ]
            short_choke_wait_s = max(choke_waits, default=0.0)
            lw_runway = eff_lw_rem * dynamic_full_burn_s + short_choke_wait_s
            eff_deadline = (
                min(float(lw_reset), sub_expires_at)
                if (lw_reset is not None and sub_expires_at is not None)
                else (float(lw_reset) if lw_reset is not None else cast(float, sub_expires_at))
            )
            lw_slack = max(0.0, eff_deadline - base_now) - lw_runway
            long_evals.append((lw_slack, lw_reset, 0, lw_runway))

    if (
        not long_candidates
        and crossed_long_reset_at is not None
        and locked_post_reset_turn
        and post_reset_turn is not None
    ):
        synth_reset = int(post_reset_turn + policy.default_long_window_seconds)
        long_rem = 1.0
        if policy.short_to_long_capacity_ratio is not None:
            c_short = policy.short_to_long_capacity_ratio
            eff_short_rem = short_rem if short_rem is not None else 1.0
            rem_after_cur = max(0.0, 1.0 - min(1.0, eff_short_rem * c_short))
            lw_k = math.ceil(round(rem_after_cur / c_short, 9)) if rem_after_cur > 1e-9 else 0
            first_wait_s = (
                short_period_s
                if (short_unignited or short_reset is None)
                else max(0.0, float(short_reset) - base_now)
            )
            tail_rem = max(0.0, rem_after_cur - max(0, lw_k - 1) * c_short)
            tail_frac = max(0.05, min(1.0, tail_rem / c_short)) if lw_k > 0 else 1.0
            lw_runway = (
                (
                    first_wait_s
                    + (lw_k - 1) * short_period_s
                    + tail_frac * policy.burn_duration_per_short_window_seconds
                )
                if lw_k > 0
                else policy.burn_duration_per_short_window_seconds
            )
        else:
            dynamic_full_burn_s = max(
                short_period_s,
                min(policy.default_long_window_seconds * 0.20, 4.0 * short_period_s),
            )
            lw_k = 0
            lw_runway = dynamic_full_burn_s
        eff_synth_deadline = (
            min(float(synth_reset), sub_expires_at)
            if sub_expires_at is not None
            else float(synth_reset)
        )
        long_evals.append(
            (max(0.0, eff_synth_deadline - base_now) - lw_runway, synth_reset, lw_k, lw_runway)
        )

    with_known_long_slack = [item for item in long_evals if item[0] is not None]
    if with_known_long_slack:
        slack_s, long_reset, k_resets, min_runway_s = min(
            with_known_long_slack,
            key=lambda item: (cast(float, item[0]), -item[2], item[1] or 0),
        )
    elif long_evals:
        slack_s, long_reset, k_resets, min_runway_s = max(
            long_evals,
            key=lambda item: (item[2], item[3]),
        )
    elif short_specs:
        short_evals: list[tuple[float, int, float]] = []
        for _, _, sw_reset, _, _ in short_specs:
            if sw_reset is None:
                continue
            eff_sw_rem = min(
                sp_rem
                for _, sp_rem, sp_reset, _, _ in short_specs
                if sp_reset is None or sp_reset >= sw_reset
            )
            sw_runway = eff_sw_rem * policy.burn_duration_per_short_window_seconds
            eff_sw_deadline = (
                min(float(sw_reset), sub_expires_at)
                if sub_expires_at is not None
                else float(sw_reset)
            )
            short_evals.append(
                (max(0.0, eff_sw_deadline - base_now) - sw_runway, sw_reset, sw_runway)
            )
        if short_evals:
            slack_s, short_reset, min_runway_s = min(
                short_evals,
                key=lambda item: (item[0], item[1]),
            )
        elif sub_expires_at is not None and (
            max(0.0, sub_expires_at - base_now) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
        ):
            min_runway_s = _unprobed_expiry_runway_seconds(policy)
            slack_s = max(0.0, sub_expires_at - base_now) - min_runway_s

    needs_urgent_short_ignition = bool(
        policy.lazy_countdown_ignition
        and k_resets >= 1
        and short_unignited
        and slack_s is not None
        and slack_s <= URGENT_SHORT_IGNITION_SLACK_SECONDS
    )

    sub_priority = _is_subscription_expiry_priority(
        sub_expires_at,
        long_resets_at=long_reset,
        long_remaining_fraction=long_rem,
        now=base_now,
    )

    return ProfileRunwayAssessment(
        profile=profile,
        pi_tier=pi_tier,
        has_quota_windows=(slack_s is not None or needs_long_ignition),
        snapshot_checked_at=checked_at,
        long_remaining_fraction=long_rem,
        short_remaining_fraction=short_rem,
        long_resets_at=long_reset,
        short_resets_at=short_reset,
        crossed_long_reset_at=crossed_long_reset_at,
        required_short_resets=k_resets,
        min_runway_seconds=min_runway_s,
        slack_seconds=slack_s,
        needs_long_ignition=needs_long_ignition,
        needs_urgent_short_ignition=needs_urgent_short_ignition,
        active_seat_count=active_seat_count,
        active_seat_load=effective_seat_load,
        subscription_expires_at=sub_expires_at,
        subscription_expiry_priority=sub_priority,
    )


def _active_leased_profile_ids_for_session(
    normalized: str,
    session_directory: Path,
    *,
    now: float | None = None,
) -> set[str]:
    """Read non-stale actively leased `profile_id`s from `oauth_profiles.json` without importing `oauth_pool`."""
    pool_path = session_harness_dir(normalized, session_directory) / "oauth_profiles.json"
    payload = read_cached_private_json(pool_path) if pool_path.is_file() else None
    if not isinstance(payload, dict) or not isinstance(raw_leases := payload.get("seat_leases"), dict):
        return set()
    base_now = time() if now is None else now
    active_ids: set[str] = set()
    for entry in raw_leases.values():
        if not isinstance(entry, dict) or not (pid := str(entry.get("profile_id") or "").strip()):
            continue
        ts_candidates = [
            float(raw_ts)
            for key in ("last_turn_at", "pinned_at")
            if isinstance(raw_ts := entry.get(key), int | float)
            and not isinstance(raw_ts, bool)
            and math.isfinite(float(raw_ts))
            and float(raw_ts) > 0.0
        ]
        if not ts_candidates or (base_now - max(ts_candidates)) > HOST_OCCUPANCY_STALE_SECONDS:
            continue
        active_ids.add(pid)
    return active_ids


def _compute_active_refresh_interval_seconds(account: str, checked: float) -> float:
    """Return deterministic jittered active-consumption refresh interval in `[15m, 20m]`."""
    digest = sha256(f"active:{account}:{checked:.3f}".encode()).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    lo, hi = ACTIVE_PROBE_JITTER_RANGE
    return ACTIVE_PROBE_INTERVAL_SECONDS * (lo + (hi - lo) * unit)


def needs_active_quota_refresh(
    harness_key: str,
    profile_id: str,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    """Return `True` in `<0.05ms` when an actively consuming account's cached snapshot is 15–20m stale."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ("antigravity", "codex", "claude"):
        return False
    base_now = time() if now is None else now
    snapshot = _read_raw_cached_account_quota(normalized, profile_id=profile_id, home=home)
    if snapshot is None or not snapshot.readings:
        return False
    if base_now < _effective_next_probe_after(snapshot):
        return False
    return (base_now - snapshot.checked) >= _compute_active_refresh_interval_seconds(
        snapshot.account, snapshot.checked
    )


async def ensure_session_pool_quotas_fresh(
    session_directory: Path | None,
    harness_key: str,
    profiles: Sequence[SavedAccountProfile],
    *,
    model: str | None = None,
    only_profile_ids: Sequence[str] | None = None,
    active_profile_ids: Sequence[str] | None = None,
    min_checked_at: float = 0.0,
) -> None:
    """Refresh missing, newly-reset, or actively-consuming stale quota snapshots one profile at a time.

    Called via `schedule_session_pool_quota_probe` from `AgentRuntime` and `AgentScheduler` (or
    awaited directly by diagnostic probes). Idle backup accounts and empty-reading CLIs are never
    periodically polled; actively consuming accounts (leased in `oauth_profiles.json` or listed in
    `active_profile_ids`) refresh every 15–20 minutes (jittered) while preserving prior valid
    readings across transient timeouts.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if (
        session_directory is None
        or normalized not in ("antigravity", "codex", "claude")
        or is_offline_verification_sandbox()
    ):
        return
    if not profiles and not only_profile_ids:
        return
    target_filter = set(only_profile_ids) if only_profile_ids is not None else None
    active_ids = (
        set(active_profile_ids)
        if active_profile_ids is not None
        else await asyncio.to_thread(
            _active_leased_profile_ids_for_session,
            normalized,
            session_directory,
        )
    )

    harness_lock = _ON_DEMAND_HARNESS_LOCKS.setdefault(normalized, asyncio.Lock())
    async with harness_lock:
        probed_count = 0
        for profile in profiles:
            if target_filter is not None and profile.profile_id not in target_filter:
                continue
            if any(
                harness_model_matches_quota_key(
                    normalized,
                    model,
                    key,
                    profile_id=profile.profile_id,
                    profile_dir=profile.config_directory,
                    is_default_profile=(profile.profile_id == "default"),
                )
                for key, _ in profile.exhausted_models
            ):
                continue
            now = time()
            raw_snapshot = await asyncio.to_thread(
                _read_raw_cached_account_quota,
                normalized,
                profile_id=profile.profile_id,
                expected_key=profile.quota_account_key or None,
            )
            requested_ts = min_checked_at if min_checked_at > 0.0 else 0.0
            active_refresh = False
            if min_checked_at > 0.0:
                if raw_snapshot is not None and raw_snapshot.checked >= min_checked_at:
                    continue
            elif raw_snapshot is not None:
                if now < _effective_next_probe_after(raw_snapshot):
                    continue
                has_crossed_window = any(
                    row.resets_at is not None and raw_snapshot.checked < row.resets_at <= now
                    for row in raw_snapshot.readings
                )
                active_stale = (
                    profile.profile_id in active_ids
                    and bool(raw_snapshot.readings)
                    and (now - raw_snapshot.checked)
                    >= _compute_active_refresh_interval_seconds(
                        raw_snapshot.account, raw_snapshot.checked
                    )
                )
                if not has_crossed_window and not active_stale:
                    continue
                if active_stale:
                    active_refresh = True
                    requested_ts = now

            cooldown_key = (normalized, profile.profile_id)
            with _SNAPSHOT_CACHE_LOCK:
                next_allowed = _ON_DEMAND_PROBE_COOLDOWNS.get(cooldown_key, 0.0)
            if min_checked_at <= 0.0 and now < next_allowed:
                continue

            if probed_count > 0 or min_checked_at > 0.0:
                await asyncio.sleep(random.uniform(0.55, 1.45))
            cooldown_seconds = (
                ACTIVE_PROBE_INTERVAL_SECONDS * random.uniform(*ACTIVE_PROBE_JITTER_RANGE)
                if active_refresh
                else CACHE_SECONDS * random.uniform(0.85, 1.25)
            )
            with _SNAPSHOT_CACHE_LOCK:
                _ON_DEMAND_PROBE_COOLDOWNS[cooldown_key] = time() + cooldown_seconds
                _ON_DEMAND_PROBE_COOLDOWNS.move_to_end(cooldown_key)
                while len(_ON_DEMAND_PROBE_COOLDOWNS) > _MAX_SNAPSHOT_CACHE_ENTRIES:
                    _ON_DEMAND_PROBE_COOLDOWNS.popitem(last=False)
            await refresh_account(
                session_directory,
                normalized,
                profile_id=profile.profile_id,
                requested=requested_ts,
            )
            probed_count += 1


def schedule_session_pool_quota_probe(
    session_directory: Path | None,
    harness_key: str,
    profiles: Sequence[SavedAccountProfile],
    *,
    model: str | None = None,
    only_profile_ids: Sequence[str] | None = None,
    active_profile_ids: Sequence[str] | None = None,
    min_checked_at: float = 0.0,
) -> asyncio.Task[None] | None:
    """Schedule a non-blocking single-flight background quota refresh off the turn critical path."""
    normalized = normalize_budget_harness_key(harness_key)
    if (
        session_directory is None
        or normalized not in ("antigravity", "codex", "claude")
        or is_offline_verification_sandbox()
        or (not profiles and not only_profile_ids)
    ):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    filter_tuple = tuple(sorted(set(only_profile_ids))) if only_profile_ids is not None else ()
    active_tuple = tuple(sorted(set(active_profile_ids))) if active_profile_ids is not None else None
    flight_key = (normalized, str(session_directory), filter_tuple)
    existing = _BACKGROUND_PROBE_TASKS.get(flight_key)
    if existing is not None and not existing.done() and min_checked_at <= 0.0:
        return existing
    profiles_snapshot = tuple(profiles)

    async def _runner() -> None:
        try:
            await ensure_session_pool_quotas_fresh(
                session_directory,
                normalized,
                profiles_snapshot,
                model=model,
                only_profile_ids=filter_tuple if only_profile_ids is not None else None,
                active_profile_ids=active_tuple,
                min_checked_at=min_checked_at,
            )
        except Exception as error:
            logger.debug(
                "Background quota probe for {} skipped ({})",
                normalized,
                type(error).__name__,
            )
        finally:
            if _BACKGROUND_PROBE_TASKS.get(flight_key) is task:
                _BACKGROUND_PROBE_TASKS.pop(flight_key, None)

    task = loop.create_task(_runner())
    _BACKGROUND_PROBE_TASKS[flight_key] = task
    return task


async def query_depleted_profile_reset_at(
    directory: Path, harness: str, profile_id: str, *, model: str | None = None
) -> float | None:
    """Query `quota_monitor` live for `(harness, profile_id)`, coalescing concurrent exhaustion probes."""
    normalized = normalize_budget_harness_key(harness)
    now = time()
    jittered_reuse = DEPLETED_REUSE_SECONDS * random.uniform(*DEPLETED_REUSE_JITTER_RANGE)
    quota = await refresh_account(
        directory, normalized, profile_id=profile_id, requested=max(0.0, now - jittered_reuse)
    )
    matched = depleted_matching_resets(quota, model=model, now=now, harness=normalized)
    if not matched and quota is not None and quota.checked < now:
        quota = await refresh_account(directory, normalized, profile_id=profile_id, requested=now)
        matched = depleted_matching_resets(quota, model=model, now=now, harness=normalized)
    return float(max(matched)) if matched else None


def parse_account_windows(harness: str, payload: dict[str, Any]) -> list[QuotaReading]:
    """Normalize native percentages without guessing missing windows or reset times."""
    windows: list[QuotaReading] = []

    def rows(value: object) -> Iterator[dict[str, Any]]:
        if isinstance(value, list):
            yield from (row for row in value if isinstance(row, dict))

    def record(pool: object, minutes: object, value: object, reset: object) -> None:
        fraction = harness == "antigravity"
        if (
            not isinstance(pool, str)
            or type(minutes) is not int
            or minutes <= 0
            or isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            or value < 0
            or (fraction and value > 1)
        ):
            return
        with suppress(ValueError):
            remaining = value * 100 if fraction else max(0, 100 - value)
            windows.append(
                QuotaReading(
                    pool=pool,
                    minutes=minutes,
                    remaining=remaining,
                    resets_at=reset_timestamp(reset),
                )
            )

    if harness == "codex":
        pools = payload.get("rateLimitsByLimitId")
        pools = pools if isinstance(pools, dict) and pools else {"codex": payload.get("rateLimits")}
        for key, pool in pools.items():
            if isinstance(pool, dict):
                raw_pool_id = str(pool.get("limitId") or key or "codex").strip()
                raw_limit_name = str(pool.get("limitName") or "").strip()
                pool_id = (
                    "codex-spark"
                    if _is_codex_spark_label(raw_pool_id) or _is_codex_spark_label(raw_limit_name)
                    else raw_pool_id
                )
                for name in ("primary", "secondary"):
                    if isinstance(window := pool.get(name), dict):
                        record(
                            pool_id,
                            window.get("windowDurationMins"),
                            window.get("usedPercent"),
                            window.get("resetsAt"),
                        )
    elif harness == "antigravity" and payload.get("status") == "SUCCESS":
        command = payload.get("command")
        data = command.get("data") if isinstance(command, dict) else None
        for group in rows(data.get("groups") if isinstance(data, dict) else None):
            for bucket in rows(group.get("buckets")):
                minutes = {"weekly": 10080, "5h": 300, "daily": 1440}.get(str(bucket.get("window")))
                record(
                    bucket.get("id"),
                    minutes,
                    bucket.get("remaining_fraction"),
                    bucket.get("reset_time"),
                )
    elif harness == "claude":
        report = payload.get("usage_report")
        rates = report.get("rate_limits") if isinstance(report, dict) else None
        for row in rows(rates.get("limits") if isinstance(rates, dict) else None):
            kind = str(row.get("kind"))
            minutes = {"session": 300, "weekly_all": 10080, "weekly_scoped": 10080}.get(kind)
            pool_id = "claude"
            if kind == "weekly_scoped":
                if not isinstance(scope := row.get("scope"), dict):
                    continue
                labels = [
                    str(part["display_name"])
                    for part in (scope.get("model"), scope.get("surface"))
                    if isinstance(part, dict) and part.get("display_name")
                ]
                pool_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", "-".join(labels)).strip("-")
            record(pool_id, minutes, row.get("percent"), row.get("resets_at"))
    return windows


def close_account_lock(handle: BinaryIO, locked: bool) -> None:
    """Release the OS byte-range lock if held and unconditionally close `handle`."""
    try:
        if locked:
            unlock_file(handle)
    finally:
        handle.close()


def depleted_matching_resets(
    quota: AccountQuota | None,
    *,
    model: str | None,
    now: float,
    harness: str | None = None,
) -> list[int]:
    """Extract future `resets_at` timestamps from depleted (`<= 0.5%`) percentage windows matching `model`."""
    if quota is None or not quota.readings:
        return []
    return [
        row.resets_at
        for row in quota.readings
        if row.unit == "%"
        and row.remaining <= _DEPLETED_PERCENT_THRESHOLD
        and row.resets_at is not None
        and row.resets_at > now
        and quota_pool_matches_model(row.pool, model, harness=harness)
    ]


def quota_login(
    harness: str,
    profile_id: str | None = None,
    *,
    home: Path | None = None,
) -> tuple[str, dict[str, str]]:
    """Only Pi needs API keys. Native CLIs handle their own authentication."""
    if harness != "pi":
        return account_key(harness, profile_id=profile_id, home=home), {}
    if find_pi_cli(home) is None:
        return "", {}
    keys = pi_balance_keys(profile_id=profile_id, home=home)
    return (sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() if keys else ""), keys


def _partition_short_and_long_windows(
    windows: Sequence[QuotaReading],
) -> tuple[list[QuotaReading], list[QuotaReading]]:
    """Partition `windows` dynamically into `(short_candidates, long_candidates)` by duration."""
    durations = sorted({w.minutes for w in windows if w.minutes is not None})
    if len(durations) >= 2:
        if durations[0] < 1440 and durations[-1] >= 1440:
            short_list = [w for w in windows if w.minutes is not None and w.minutes < 1440]
            long_list = [w for w in windows if w.minutes is None or w.minutes >= 1440]
            return (short_list, long_list)
        max_min = durations[-1]
        short_list = [w for w in windows if w.minutes is not None and w.minutes < max_min]
        long_list = [w for w in windows if w.minutes is None or w.minutes == max_min]
        return (short_list, long_list)
    if len(durations) == 1:
        if durations[0] < 1440:
            return (list(windows), [])
        return ([], list(windows))
    return ([], list(windows))


def _read_raw_cached_account_quota(
    normalized: str,
    *,
    profile_id: str | None = None,
    expected_key: str | None = None,
    home: Path | None = None,
) -> AccountQuota | None:
    """Read `<state_root>/subscription_quota/<stem>.json` via bounded stat-keyed LRU cache."""
    key = (
        expected_key
        if expected_key is not None
        else quota_login(normalized, profile_id, home=home)[0]
    )
    if not key:
        return None
    state_root = state_root_for_home(home)
    path = (
        state_root / "subscription_quota" / f"{_quota_snapshot_stem(normalized, profile_id)}.json"
    )
    try:
        st = path.stat()
    except OSError:
        _evict_snapshot_cache(path)
        return None
    sig = (st.st_mtime_ns, st.st_size)
    with _SNAPSHOT_CACHE_LOCK:
        cached = _SNAPSHOT_FILE_CACHE.get(path)
        if cached is not None and cached[:2] == sig:
            _SNAPSHOT_FILE_CACHE.move_to_end(path)
            snapshot = cached[2]
            return snapshot if snapshot.account == key else None
    with suppress(OSError, ValueError):
        snapshot = AccountQuota.model_validate_json(path.read_bytes())
        with _SNAPSHOT_CACHE_LOCK:
            _SNAPSHOT_FILE_CACHE[path] = (*sig, snapshot)
            _SNAPSHOT_FILE_CACHE.move_to_end(path)
            while len(_SNAPSHOT_FILE_CACHE) > _MAX_SNAPSHOT_CACHE_ENTRIES:
                _SNAPSHOT_FILE_CACHE.popitem(last=False)
        return snapshot if snapshot.account == key else None
    return None


def _evict_snapshot_cache(path: Path) -> None:
    with _SNAPSHOT_CACHE_LOCK:
        _SNAPSHOT_FILE_CACHE.pop(path, None)


def _overlay_recorded_exhaustion(
    normalized: str,
    profile_id: str | None,
    snapshot: AccountQuota,
    *,
    home: Path | None = None,
    now: float,
) -> AccountQuota:
    """Overlay active `quota_state.json` `429` exhaustion timestamps onto cached `QuotaReading`s.

    Umbrella subscription windows (`gemini-5h`, `claude`, `codex`, `3p-5h`) govern multiple
    sub-model quota buckets one-way. Only zeroes an umbrella `QuotaReading` when an account-wide
    `*` exhaustion is recorded or every sub-bucket governed by `row.pool` is exhausted, so a
    sub-bucket `429` never bleeds backward into sibling model families on the same account.
    """
    if not snapshot.readings:
        return snapshot
    effective_id = resolve_effective_profile_id(normalized, profile_id, home)
    if effective_id == SIGNED_OUT_PROFILE_ID:
        return snapshot
    exhausted = profile_exhausted_models(normalized, effective_id, now=now, home=home)
    if not exhausted:
        return snapshot

    wildcard_resets = [reset_ts for rec_key, reset_ts in exhausted if rec_key == "*"]
    probe_models = _POOL_GOVERNED_BUCKET_PROBES.get(normalized, ())
    updated_readings: list[QuotaReading] = []
    changed = False
    for row in snapshot.readings:
        overlaid_reset = row.resets_at
        row_depleted = False
        if wildcard_resets:
            row_depleted = True
            known_wild = [int(ts) for ts in wildcard_resets if ts is not None and ts > now]
            if known_wild or (row.resets_at and row.resets_at > now):
                overlaid_reset = max(
                    [
                        *([row.resets_at] if row.resets_at and row.resets_at > now else []),
                        *known_wild,
                    ]
                )
        elif row.unit != "%":
            matching_resets = [
                reset_ts
                for rec_key, reset_ts in exhausted
                if currency_pool_matches_model(row.pool, rec_key)
            ]
            if matching_resets:
                row_depleted = True
                known_resets = [int(ts) for ts in matching_resets if ts is not None and ts > now]
                if known_resets or (row.resets_at and row.resets_at > now):
                    overlaid_reset = max(
                        [
                            *([row.resets_at] if row.resets_at and row.resets_at > now else []),
                            *known_resets,
                        ]
                    )
        else:
            governed_probes = [
                rep
                for rep in probe_models
                if quota_pool_matches_model(row.pool, rep, harness=normalized)
            ]
            if governed_probes:
                per_probe_unlock: list[int] = []
                all_governed_exhausted = True
                for rep in governed_probes:
                    rep_matches = [
                        reset_ts
                        for rec_key, reset_ts in exhausted
                        if harness_model_matches_quota_key(
                            normalized,
                            rep,
                            rec_key,
                            profile_id=effective_id,
                            home=home,
                        )
                    ]
                    if not rep_matches:
                        all_governed_exhausted = False
                        break
                    known_rep = [int(ts) for ts in rep_matches if ts is not None and ts > now]
                    if known_rep:
                        per_probe_unlock.append(max(known_rep))
                if all_governed_exhausted:
                    row_depleted = True
                    unlock_ts = min(per_probe_unlock) if per_probe_unlock else None
                    if unlock_ts is not None or (row.resets_at and row.resets_at > now):
                        overlaid_reset = max(
                            [
                                *([row.resets_at] if row.resets_at and row.resets_at > now else []),
                                *([unlock_ts] if unlock_ts is not None else []),
                            ]
                        )
            else:
                pool_tokens = set(re.findall(r"[a-z0-9]+", row.pool.lower()))
                is_specific_pool = bool(pool_tokens - _GENERIC_POOL_TOKENS)
                if is_specific_pool:
                    matching_resets = [
                        reset_ts
                        for rec_key, reset_ts in exhausted
                        if quota_pool_matches_model(row.pool, rec_key, harness=normalized)
                    ]
                    if matching_resets:
                        row_depleted = True
                        known_resets = [
                            int(ts) for ts in matching_resets if ts is not None and ts > now
                        ]
                        if known_resets or (row.resets_at and row.resets_at > now):
                            overlaid_reset = max(
                                [
                                    *(
                                        [row.resets_at]
                                        if row.resets_at and row.resets_at > now
                                        else []
                                    ),
                                    *known_resets,
                                ]
                            )

        if not row_depleted:
            updated_readings.append(row)
            continue
        if row.remaining > 0.0 or overlaid_reset != row.resets_at:
            updated_readings.append(
                row.model_copy(update={"remaining": 0.0, "resets_at": overlaid_reset})
            )
            changed = True
        else:
            updated_readings.append(row)
    return snapshot.model_copy(update={"readings": updated_readings}) if changed else snapshot


def _compute_jittered_ttl_seconds(account: str, checked: float) -> float:
    """Compute a deterministic jittered cache TTL in `[255s, 360s]` per `(account, checked)`."""
    digest = sha256(f"{account}:{checked:.3f}".encode()).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    lo, hi = CACHE_JITTER_RANGE
    return CACHE_SECONDS * (lo + (hi - lo) * unit)


def _jittered_cache_ttl(snapshot: AccountQuota) -> float:
    """Return deterministic jittered TTL seconds for `snapshot`."""
    return _compute_jittered_ttl_seconds(snapshot.account, snapshot.checked)


def _effective_next_probe_after(snapshot: AccountQuota) -> float:
    """Return the persisted `next_probe_after` deadline (falling back to `checked + ttl`)."""
    if snapshot.next_probe_after > snapshot.checked:
        return snapshot.next_probe_after
    return snapshot.checked + _jittered_cache_ttl(snapshot)


def read_snapshot(path: Path, key: str, requested: float) -> AccountQuota | None:
    """Reuse a fresh result, including a recent empty response from an unsupported CLI."""
    with suppress(OSError, ValueError):
        snapshot = AccountQuota.model_validate_json(path.read_bytes())
        now = time()
        if (
            snapshot.account == key
            and requested <= snapshot.checked <= now
            and now < _effective_next_probe_after(snapshot)
            and all(row.resets_at is None or row.resets_at > now for row in snapshot.readings)
        ):
            return snapshot
    return None


def local_session(directory: Path, root_session_directory: Path | None = None) -> bool:
    """Use the enclosing run's state while keeping both views local to this host."""
    directory = directory.resolve()
    root = resolve_root_owning_session_dir(root_session_directory or directory)
    record = (
        read_json_object(
            root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    if record.get("state") not in ("running", "stopped", "failed", "interrupted"):
        return False
    mirrors = (user_state_dir() / "remote_sessions").resolve()
    return all(
        not candidate.is_relative_to(mirrors) and owns_native_harness_storage(candidate)
        for candidate in {root, directory}
    )


async def query_account_windows(
    harness: str, *, profile_id: str | None = None
) -> list[QuotaReading]:
    """Query native CLI rate-limit windows inside `profile_id`'s isolated config directory."""
    if harness == "codex":
        from forersi.agent_runtimes.codex.app_server import CodexAppServer
        from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime

        if (executable := await asyncio.to_thread(CodexAgentRuntime.find_executable)) is None:
            return []
        codex_home = await asyncio.to_thread(
            resolve_profile_config_dir, "codex", profile_id, ensure_links=True
        )
        server = CodexAppServer()
        try:
            with TemporaryDirectory(prefix="forersi-codex-quota-") as isolated_cwd:
                async with asyncio.timeout(QUERY_TIMEOUT):
                    await server.start(
                        executable,
                        [],
                        codex_home=str(codex_home),
                        cwd=Path(isolated_cwd),
                        env_overrides=dict.fromkeys(
                            (
                                *HARNESS_AMBIENT_API_KEYS["codex"],
                                *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["codex"],
                            )
                        ),
                    )
                    return parse_account_windows(
                        harness, await server.request("account/rateLimits/read", {})
                    )
        finally:
            await server.close()
    if harness == "antigravity":
        from forersi.agent_runtimes.antigravity.auth_gate import (
            agy_probe_environment,
            default_agy_installed_path,
        )

        executable = await asyncio.to_thread(
            find_installed_cli, "agy", default_agy_installed_path()
        )
        arguments: tuple[str, ...] = ("usage", "--json")
    elif harness == "claude":
        agy_probe_environment = None
        if not await asyncio.to_thread(account_key, "claude", profile_id=profile_id):
            return []
        executable = await asyncio.to_thread(find_claude_cli)
        base_flags = "-p /usage --output-format stream-json --verbose --no-session-persistence --strict-mcp-config"
        arguments = (*base_flags.split(), "--tools", "", "--setting-sources", "")
    else:
        return []
    if executable is None:
        return []
    claude_env = (
        apply_harness_profile_environment(
            "claude",
            os.environ,
            profile_id=profile_id,
            extra_overrides=dict.fromkeys(
                (
                    *HARNESS_AMBIENT_API_KEYS["claude"],
                    *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["claude"],
                )
            ),
        )
        if harness == "claude"
        else None
    )
    home = Path.home()
    if harness == "claude":
        version, _, code, timed_out = await run_headless_cli(
            [str(executable), "--version"],
            cwd=home,
            stdin_text=None,
            env=claude_env,
            timeout_seconds=10,
        )
        match = re.match(r"v?(\d+)\.(\d+)\.(\d+)\b", version.strip())
        if timed_out or code or not match or tuple(map(int, match.groups())) < (2, 1, 273):
            return []
    agy_oauth_strip = frozenset(
        (
            *HARNESS_AMBIENT_API_KEYS["antigravity"],
            *HARNESS_AMBIENT_OAUTH_GATEWAY_VARS["antigravity"],
        )
    )
    environment = (
        apply_harness_profile_environment(
            "antigravity",
            {
                key: val
                for key, val in agy_probe_environment(os.environ).items()
                if key not in agy_oauth_strip
            },
            profile_id=profile_id,
            extra_overrides=dict.fromkeys(agy_oauth_strip),
        )
        if harness == "antigravity" and agy_probe_environment is not None
        else claude_env
    )
    stdout, _, code, timed_out = await run_headless_cli(
        [str(executable), *arguments],
        cwd=home,
        stdin_text=None,
        env=environment,
        timeout_seconds=QUERY_TIMEOUT,
    )
    if timed_out or code:
        return []
    for message in stdout.splitlines() if harness == "claude" else [stdout]:
        with suppress(ValueError, RecursionError):
            if isinstance(payload := json.loads(message), dict) and (
                windows := parse_account_windows(harness, payload)
            ):
                return windows
    return []


def reset_timestamp(value: object) -> int | None:
    """An unrecognized reset does not invalidate a reported balance."""
    with suppress(ValueError, OSError, OverflowError):
        if type(value) is int and value > 0:
            datetime.fromtimestamp(value)
            return value
        if isinstance(value, str) and (stamp := datetime.fromisoformat(value)).tzinfo is not None:
            return int(stamp.timestamp())
    return None


def _quota_snapshot_stem(normalized: str, profile_id: str | None) -> str:
    """Return the `subscription_quota/<stem>.json` filename stem for `(normalized, profile_id)`."""
    return (
        normalized if not profile_id or profile_id == "default" else f"{normalized}--{profile_id}"
    )


def currency_pool_matches_model(
    pool: str,
    model: str | None,
    *,
    profile_dir: Path | None = None,
) -> bool:
    """Return whether a currency balance `pool` (`deepseek`, `openrouter/key`) governs `model`.

    When `model` is omitted on a Pi profile, inspects `settings.json`'s `defaultProvider` so unused
    `$0` third-party API balances never mark an OAuth subscription profile (`google-ai-ultra`,
    `openai-codex`, etc.) depleted or cooling.
    """
    effective_key = (model or "").strip()
    if not effective_key and profile_dir is not None:
        effective_key = str(
            (read_json_object(profile_dir / "settings.json") or {}).get("defaultProvider") or ""
        ).strip()
    provider = pool.split("/", 1)[0].strip().lower()
    key_lower = effective_key.lower()
    if not provider or not key_lower:
        return False
    if provider in ("moonshotai", "moonshotai-cn"):
        return key_lower in ("moonshot", "moonshotai", "moonshotai-cn") or key_lower.startswith(
            ("moonshot/", "moonshotai/", "moonshotai-cn/")
        )
    return key_lower == provider or key_lower.startswith(f"{provider}/")


def _readings_prove_key_recovered(
    readings: list[QuotaReading],
    recorded_key: str,
    *,
    harness: str | None = None,
) -> bool:
    """Return `True` when every matching window in `readings` is non-depleted (`> 0.5%` or `> 0`)."""
    pct_matches = [
        row
        for row in readings
        if row.unit == "%"
        and (
            recorded_key == "*" or quota_pool_matches_model(row.pool, recorded_key, harness=harness)
        )
    ]
    if pct_matches:
        return all(row.remaining > _DEPLETED_PERCENT_THRESHOLD for row in pct_matches)
    bal_matches = [
        row
        for row in readings
        if row.unit != "%"
        and recorded_key != "*"
        and currency_pool_matches_model(row.pool, recorded_key)
    ]
    if bal_matches:
        return all(row.remaining > 0.0 for row in bal_matches)
    return False


def _reconcile_quota_state_from_readings(
    normalized: str,
    profile_id: str | None,
    quota: AccountQuota,
) -> None:
    """Clear stale `quota_state.json` exhaustion keys proven recovered (`> 0.5%`) by `quota`."""
    if not quota.readings:
        return
    effective_id = resolve_effective_profile_id(normalized, profile_id, None)
    if effective_id == SIGNED_OUT_PROFILE_ID:
        return
    target_ids = [effective_id]
    if normalized in ISOLATED_PROFILE_HARNESSES:
        profile_dir = resolve_profile_config_dir(normalized, effective_id)
        fingerprint = inspect_profile_directory(
            normalized,
            profile_dir,
            is_default=(effective_id == "default"),
        ).fingerprint
        if fingerprint:
            if (
                effective_id != "default"
                and inspect_profile_directory(
                    normalized,
                    default_harness_config_dir(normalized),
                    is_default=True,
                ).fingerprint
                == fingerprint
            ):
                target_ids.append("default")
            if (profiles_dir := isolated_profiles_directory(normalized)).is_dir():
                for entry_dir in sorted(profiles_dir.iterdir()):
                    if (
                        entry_dir.is_dir()
                        and entry_dir.name not in target_ids
                        and is_promoted_profile_dir(entry_dir)
                        and inspect_profile_directory(
                            normalized,
                            entry_dir.resolve(),
                            is_default=False,
                        ).fingerprint
                        == fingerprint
                    ):
                        target_ids.append(entry_dir.name)

    for target_pid in target_ids:
        clear_profile_quota_exhaustion(
            normalized,
            target_pid,
            only_auth_expired=True,
            max_exhausted_at=quota.checked,
            now=quota.checked,
        )
        exhausted = profile_exhausted_models(
            normalized,
            target_pid,
            include_auth_expired=False,
            now=quota.checked,
        )
        for recorded_key, _ in exhausted:
            if _readings_prove_key_recovered(quota.readings, recorded_key, harness=normalized):
                clear_profile_quota_exhaustion(
                    normalized,
                    target_pid,
                    exact_key=recorded_key,
                    preserve_auth_expired=True,
                    max_exhausted_at=quota.checked,
                    now=quota.checked,
                )
