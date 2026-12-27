# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Polymorphic vendor KV/prefix-cache retention profiles, empirical calibration, and window lifecycle.

Models distinct prefix-cache physics across cloud providers and self-hosted inference engines
without hardcoded universal wall-clock timers, calibrates each live session's effective cache
horizon from `(idle_gap_seconds, cache_read_ratio)` observations recorded in `UsageStore`, and
compares expected wake-up input cost against opening a lean hot-index context at clean node or
long-wait boundaries:

    (harness, model, provider/base_url)
        --> `resolve_vendor_cache_profile()`
            +-- `anthropic`              (`ephemeral_ttl`: ~5m default, 1h extended tier)
            +-- `openai`                 (`auto_prefix_ttl`: ~15m nominal, 5m..24h adaptive)
            +-- `google`                 (`server_implicit`: dynamic implicit / explicit TTL)
            +-- `deepseek_disk_prefix`   (`distributed_disk_prefix`: multi-hour..multi-day disk cache)
            +-- `self_hosted_radix_apc`  (`vram_eviction_pool`: SGLang RadixCache / vLLM APC capacity pool)
        + `UsageStore` `CacheGapSample(idle_gap_seconds, cache_read_ratio, prompt_tokens)`
        --> `calibrate_effective_cache_horizon()`
        --> `evaluate_window_lifecycle()`
            +-- lean window & warm expected cache --> retain active conversation (reuse warm KV cache)
            +-- multi-node historical bloat OR (wait >> calibrated horizon & lean wake << expired wake)
                --> archive lossless 4D disk heritage and switch to a lightweight hot-index window
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from forersi.agent_runtimes.account_profiles.key_probes import resolve_runtime_endpoint_hints
from forersi.agent_runtimes.pricing import resolve_model_pricing

if TYPE_CHECKING:
    from forersi.agent_runtimes.account_profiles.session_keys import SessionApiKeyEntry

type CacheRetentionMechanism = Literal[
    "ephemeral_ttl",
    "auto_prefix_ttl",
    "server_implicit",
    "distributed_disk_prefix",
    "vram_eviction_pool",
]

__all__ = [
    "CacheGapSample",
    "CacheRetentionMechanism",
    "EndpointCacheSamplePool",
    "VendorCacheProfile",
    "WindowLifecycleDecision",
    "calibrate_effective_cache_horizon",
    "evaluate_window_lifecycle",
    "normalize_cache_endpoint_key",
    "resolve_vendor_cache_profile",
]

_MAX_ENDPOINT_CACHE_SAMPLES = 64

_DEFAULT_LEAN_WAKE_PROMPT_TOKENS = 16_000
_MIN_CALIBRATED_PROMPT_TOKENS = 2_048
_MIN_COLD_CONTRACTION_GAP_SECONDS = 5.0
_TIMESCALE_EVIDENCE_RATIO = 0.85
_MIN_UNLOAD_WINDOW_TOKENS = 48_000
_WARM_HIT_RATIO_FLOOR = 0.45
_COLD_MISS_RATIO_CEILING = 0.20
_WAIT_HORIZON_CLEAR_MARGIN = 1.15
_LEAN_WAKE_COST_SAVINGS_RATIO = 0.55
_NODE_BOUNDARY_REUSE_BUDGET_RATIO = 0.42
_NODE_BOUNDARY_COMPACTED_BUDGET_RATIO = 0.30
_NODE_BOUNDARY_MIN_BLOAT_TOKENS = 140_000
_EVICTION_PRESSURE_BLOAT_TOKENS = 96_000
_ROTATION_PROMPT_BUDGET_RATIO = 0.85
_UNCOMPACTED_ROTATION_RATIO = 1.15

_LOCAL_HOST_SUFFIXES = (
    ".local",
    ".localhost",
    ".internal",
    ".lan",
    ".home",
    ".corp",
    ".cluster.local",
    ".svc",
)
_SELF_HOSTED_TOKENS = (
    "sglang",
    "vllm",
    "radix",
    "ollama",
    "lmstudio",
    "llamacpp",
    "llama.cpp",
    "llama-server",
    "trtllm",
    "tensorrt",
    "tgi",
    "localai",
    "xinference",
)
_DISTRIBUTED_DISK_PREFIX_TOKENS = (
    "deepseek",
    "dashscope",
    "aliyuncs",
    "qwen",
    "moonshot",
    "kimi",
    "zhipu",
    "bigmodel",
    "glm",
    "minimax",
    "siliconflow",
    "volces",
    "volcengine",
    "doubao",
    "baichuan",
    "yi-",
    "stepfun",
)
_ANTHROPIC_TOKENS = ("anthropic", "claude")
_GOOGLE_TOKENS = ("google", "gemini", "vertex", "antigravity")


@dataclass(frozen=True, slots=True)
class CacheGapSample:
    """Empirical `(idle_gap_seconds, cache_read_ratio, prompt_tokens)` observation from one API call."""

    idle_gap_seconds: float
    cache_read_ratio: float
    prompt_tokens: int
    sample_seq: int = 0
    observed_at_epoch: float = 0.0


def normalize_cache_endpoint_key(
    harness: str,
    vendor_family: str,
    model: str | None,
) -> tuple[str, str, str]:
    """Build a canonical `(harness, vendor_family, model_slug)` key shared across seats on one endpoint."""
    raw_h = harness.strip().lower().removeprefix("ephemeral:")
    if raw_h == "antigravity":
        norm_h = "agy"
    elif raw_h == "claude_code":
        norm_h = "claude"
    else:
        norm_h = raw_h or "default"
    norm_vendor = vendor_family.strip().lower() or "default"
    raw_m = (model or "").strip().lower()
    if raw_m.startswith("<") and raw_m.endswith(">"):
        raw_m = ""
    bare_m = raw_m.rsplit("/", 1)[-1] if "/" in raw_m else raw_m
    return (norm_h, norm_vendor, bare_m)


class EndpointCacheSamplePool:
    """Session-wide ring buffer sharing empirical `CacheGapSample` curves across seats and rotations.

    Keyed by `(canonical_harness, vendor_family, normalized_model)` so generational seat handoffs
    (`explorer-1 -> explorer-1-2`), concurrent sibling seats hitting the same cluster or API tier,
    attached sidecars, and `forersi resume` share chronological `(idle_gap_seconds, cache_read_ratio)`
    evidence instead of resetting to nominal cache horizons on every rotation.
    """

    def __init__(self, *, max_samples_per_endpoint: int = _MAX_ENDPOINT_CACHE_SAMPLES) -> None:
        """Initialize an empty per-endpoint sample store."""
        self._max_samples = max(8, int(max_samples_per_endpoint))
        self._by_endpoint: dict[tuple[str, str, str], dict[tuple[str, int], CacheGapSample]] = {}
        self._unsequenced_counter = 0

    def record_samples(
        self,
        *,
        harness: str,
        vendor_family: str,
        model: str | None,
        conversation_key: str,
        samples: Sequence[CacheGapSample],
    ) -> None:
        """Merge `samples` into the endpoint's chronological ring buffer with `(conversation, seq)` dedup."""
        if not samples:
            return
        ep_key = normalize_cache_endpoint_key(harness, vendor_family, model)
        bucket = self._by_endpoint.setdefault(ep_key, {})
        conv = conversation_key.strip() or "default"
        for sample in samples:
            if sample.sample_seq > 0:
                seq_key = sample.sample_seq
            else:
                self._unsequenced_counter -= 1
                seq_key = self._unsequenced_counter
            bucket[(conv, seq_key)] = sample
        if len(bucket) > 1:
            ordered_items = sorted(
                bucket.items(),
                key=lambda pair: (
                    pair[1].observed_at_epoch > 0.0,
                    pair[1].observed_at_epoch,
                    pair[0][0],
                    pair[1].sample_seq,
                ),
            )
            if len(ordered_items) > self._max_samples:
                ordered_items = ordered_items[-self._max_samples :]
            self._by_endpoint[ep_key] = dict(ordered_items)

    def get_samples(
        self,
        *,
        harness: str,
        vendor_family: str,
        model: str | None,
    ) -> tuple[CacheGapSample, ...]:
        """Return chronological `CacheGapSample` observations recorded for `(harness, vendor_family, model)`."""
        ep_key = normalize_cache_endpoint_key(harness, vendor_family, model)
        bucket = self._by_endpoint.get(ep_key)
        if bucket:
            return tuple(bucket.values())
        if ep_key[2]:
            wildcard = self._by_endpoint.get((ep_key[0], ep_key[1], ""))
            if wildcard:
                return tuple(wildcard.values())
        else:
            merged: list[tuple[tuple[str, int], CacheGapSample]] = []
            for (h_key, v_key, _), cand_bucket in self._by_endpoint.items():
                if h_key == ep_key[0] and v_key == ep_key[1]:
                    merged.extend(cand_bucket.items())
            if merged:
                merged.sort(
                    key=lambda pair: (
                        pair[1].observed_at_epoch > 0.0,
                        pair[1].observed_at_epoch,
                        pair[0][0],
                        pair[1].sample_seq,
                    )
                )
                return tuple(item[1] for item in merged[-self._max_samples :])
        return ()


@dataclass(frozen=True, slots=True)
class VendorCacheProfile:
    """Declarative KV/prefix-cache physics and bounds for one vendor or self-hosted backend."""

    vendor_family: str
    mechanism: CacheRetentionMechanism
    nominal_horizon_seconds: float
    min_horizon_seconds: float
    max_horizon_seconds: float
    pressure_sensitive: bool
    default_cached_read_discount: float
    write_surcharge_ratio: float = 0.0


@dataclass(frozen=True, slots=True)
class _CalibratedCacheHorizon:
    """Effective cache retention horizon combining `VendorCacheProfile` with live `UsageStore` samples."""

    profile: VendorCacheProfile
    effective_horizon_seconds: float
    observed_sample_count: int = 0
    max_observed_warm_gap_seconds: float = 0.0
    min_recent_cold_gap_seconds: float | None = None
    recent_warm_hit_ratio: float = 0.85
    eviction_pressure_detected: bool = False


@dataclass(frozen=True, slots=True)
class WindowLifecycleDecision:
    """Outcome of evaluating whether an agent conversation should retain warm cache or recycle cleanly."""

    should_recycle: bool
    reason: str | None
    effective_horizon_seconds: float
    predicted_hit_ratio: float
    keep_wake_cost_units: float
    lean_wake_cost_units: float


# ------------------------------------------------------------------
# Vendor & deployment profile resolution
# ------------------------------------------------------------------


_DEFAULT_NEUTRAL_PROFILE = VendorCacheProfile(
    vendor_family="openai",
    mechanism="auto_prefix_ttl",
    nominal_horizon_seconds=900.0,
    min_horizon_seconds=300.0,
    max_horizon_seconds=86_400.0,
    pressure_sensitive=True,
    default_cached_read_discount=0.10,
    write_surcharge_ratio=0.0,
)


def resolve_vendor_cache_profile(
    harness: str,
    model: str | None,
    *,
    base_url: str | None = None,
    provider: str | None = None,
    session_directory: Path | None = None,
    profile_dir: Path | None = None,
    member_key_entry: SessionApiKeyEntry | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> VendorCacheProfile:
    """Resolve polymorphic KV/prefix-cache physics for `(harness, model, provider, base_url)`.

    Delegates endpoint discovery across all four harnesses (`codex` `config.toml`, `claude`
    `settings.json`, `pi` `settings.json` + `models.json`, `agy` gateway, isolated account
    profiles, and session API key pools) to `resolve_runtime_endpoint_hints`, checking local or
    cluster self-hosted inference gateways first.
    """
    environ = os.environ if env is None else env
    inferred_provider, inferred_url, tier_hint = resolve_runtime_endpoint_hints(
        harness,
        model,
        session_directory=session_directory,
        profile_dir=profile_dir,
        member_key_entry=member_key_entry,
        home=home,
        env=environ,
    )
    eff_provider = (provider or inferred_provider or "").strip().lower()
    eff_url = (base_url or inferred_url or "").strip()
    eff_url_low = eff_url.lower()
    clean_harness = harness.strip().lower()
    raw_model = (model or "").strip().lower()
    bare_model = raw_model.rsplit("/", 1)[-1] if "/" in raw_model else raw_model

    # 1. Local or self-hosted inference clusters (SGLang RadixCache, vLLM APC, Ollama, llama.cpp).
    if _is_self_hosted_endpoint(eff_url, eff_provider, raw_model):
        return VendorCacheProfile(
            vendor_family="self_hosted_radix_apc",
            mechanism="vram_eviction_pool",
            nominal_horizon_seconds=7_200.0,
            min_horizon_seconds=15.0,
            max_horizon_seconds=86_400.0,
            pressure_sensitive=True,
            default_cached_read_discount=0.05,
            write_surcharge_ratio=0.0,
        )

    # 2. DeepSeek and domestic LLM APIs with multi-hour/multi-day distributed disk prefix cache.
    combined_hint = f"{eff_provider} {eff_url_low} {raw_model}"
    if any(tok in combined_hint for tok in _DISTRIBUTED_DISK_PREFIX_TOKENS):
        return VendorCacheProfile(
            vendor_family="deepseek_disk_prefix",
            mechanism="distributed_disk_prefix",
            nominal_horizon_seconds=14_400.0,
            min_horizon_seconds=600.0,
            max_horizon_seconds=172_800.0,
            pressure_sensitive=False,
            default_cached_read_discount=0.10,
            write_surcharge_ratio=0.0,
        )

    # 3. Google Gemini / Antigravity unified gateway (handles both Gemini and Antigravity-hosted
    # Claude models unless an explicit direct Anthropic endpoint/provider was configured).
    is_direct_anthropic_override = "anthropic" in eff_url_low or (
        eff_provider == "anthropic" and clean_harness not in ("agy", "antigravity")
    )
    if not is_direct_anthropic_override and (
        clean_harness in ("agy", "antigravity")
        or any(tok in eff_provider or tok in eff_url_low for tok in _GOOGLE_TOKENS)
        or "gemini" in bare_model
    ):
        return VendorCacheProfile(
            vendor_family="google",
            mechanism="server_implicit",
            nominal_horizon_seconds=1_800.0,
            min_horizon_seconds=180.0,
            max_horizon_seconds=86_400.0,
            pressure_sensitive=True,
            default_cached_read_discount=0.25,
            write_surcharge_ratio=0.0,
        )

    # 4. Anthropic Claude direct API / Claude Code (`5m` default ephemeral TTL; `1h` extended tier).
    if (
        any(tok in eff_provider or tok in eff_url_low for tok in _ANTHROPIC_TOKENS)
        or "claude" in bare_model
        or clean_harness in ("claude", "claude_code")
    ):
        ttl_hint = (
            (
                tier_hint
                or environ.get("ANTHROPIC_CACHE_TTL")
                or environ.get("CLAUDE_CODE_CACHE_TTL")
                or environ.get("FORERSI_ANTHROPIC_CACHE_TTL")
                or ""
            )
            .strip()
            .lower()
        )
        extended_1h = ttl_hint in ("1h", "3600", "3600s", "extended")
        return VendorCacheProfile(
            vendor_family="anthropic_extended" if extended_1h else "anthropic",
            mechanism="ephemeral_ttl",
            nominal_horizon_seconds=3_600.0 if extended_1h else 300.0,
            min_horizon_seconds=180.0,
            max_horizon_seconds=3_600.0,
            pressure_sensitive=False,
            default_cached_read_discount=0.10,
            write_surcharge_ratio=0.25 if not extended_1h else 1.0,
        )

    # 5. OpenAI Codex / GPT automatic prefix cache (~15m nominal, 5-60m dynamic, up to 24h extended).
    retention_hint = (
        (
            tier_hint
            or environ.get("OPENAI_PROMPT_CACHE_RETENTION")
            or environ.get("CODEX_PROMPT_CACHE_RETENTION")
            or ""
        )
        .strip()
        .lower()
    )
    extended_24h = retention_hint in ("24h", "86400", "86400s", "extended")
    return VendorCacheProfile(
        vendor_family="openai_extended" if extended_24h else "openai",
        mechanism="auto_prefix_ttl",
        nominal_horizon_seconds=86_400.0 if extended_24h else 900.0,
        min_horizon_seconds=300.0,
        max_horizon_seconds=86_400.0,
        pressure_sensitive=True,
        default_cached_read_discount=0.10,
        write_surcharge_ratio=0.0,
    )


# ------------------------------------------------------------------
# Empirical `(idle_gap_seconds -> cache_read_ratio)` calibration
# ------------------------------------------------------------------


def calibrate_effective_cache_horizon(
    profile: VendorCacheProfile,
    samples: Sequence[CacheGapSample],
) -> _CalibratedCacheHorizon:
    """Calibrate `profile.nominal_horizon_seconds` against observed `(idle_gap, cache_read_ratio)` data.

    Calibration dynamics:
        - Filters to nontrivial prompt calls (`prompt_tokens >= 2048`, `idle_gap_seconds >= 1.0`).
        - Matches recovery vs. eviction observations by idle-wait timescale (`_TIMESCALE_EVIDENCE_RATIO`):
          short 2-8s intra-turn tool-call warm hits inform `recent_warm_hit_ratio` without refuting
          longer (for example 60s) inter-turn VRAM eviction cold misses; a prior cold miss is cleared
          only when a subsequent warm hit survives at least 85% of that cold-miss idle duration, and
          a new cold miss on pressure-sensitive pools invalidates older low-load long-wait warm hits.
        - Warm prefix hits (`cache_read_ratio >= 0.45`) observed beyond `nominal_horizon_seconds`
          expand the effective horizon, while unrefuted idle-wait cold misses (`cache_read_ratio < 0.20`
          at `idle_gap_seconds >= 5.0`) contract the effective horizon and flag
          `eviction_pressure_detected=True` when `<= 90s` waits repeatedly miss cache.
    """
    usable = [
        sample
        for sample in samples
        if sample.prompt_tokens >= _MIN_CALIBRATED_PROMPT_TOKENS and sample.idle_gap_seconds >= 1.0
    ]
    if not usable:
        return _CalibratedCacheHorizon(
            profile=profile,
            effective_horizon_seconds=profile.nominal_horizon_seconds,
        )

    recent_usable = usable[-64:]
    warm_samples = [s for s in recent_usable[-32:] if s.cache_read_ratio >= _WARM_HIT_RATIO_FLOOR]
    recent_warm_ratio = (
        sum(s.cache_read_ratio for s in warm_samples[-8:]) / len(warm_samples[-8:])
        if warm_samples
        else 0.80
    )
    max_warm_gap = max(
        (s.idle_gap_seconds for s in recent_usable if s.cache_read_ratio >= _WARM_HIT_RATIO_FLOOR),
        default=0.0,
    )

    unrefuted_cold: list[CacheGapSample] = []
    unrefuted_warm: list[CacheGapSample] = []
    is_capacity_pool = profile.pressure_sensitive or profile.mechanism == "vram_eviction_pool"
    for sample in recent_usable:
        is_cold_miss = (
            sample.cache_read_ratio < _COLD_MISS_RATIO_CEILING
            and sample.idle_gap_seconds >= _MIN_COLD_CONTRACTION_GAP_SECONDS
        )
        is_warm_hit = sample.cache_read_ratio >= _WARM_HIT_RATIO_FLOOR
        if is_cold_miss:
            if is_capacity_pool:
                unrefuted_warm = [
                    warm
                    for warm in unrefuted_warm
                    if warm.idle_gap_seconds < sample.idle_gap_seconds * _TIMESCALE_EVIDENCE_RATIO
                ]
            unrefuted_cold.append(sample)
        elif is_warm_hit:
            unrefuted_cold = [
                cold
                for cold in unrefuted_cold
                if sample.idle_gap_seconds < cold.idle_gap_seconds * _TIMESCALE_EVIDENCE_RATIO
            ]
            unrefuted_warm.append(sample)

    active_cold = unrefuted_cold[-8:]
    min_recent_cold_gap = min((s.idle_gap_seconds for s in active_cold), default=None)
    max_active_warm_gap = max((s.idle_gap_seconds for s in unrefuted_warm), default=0.0)

    horizon = profile.nominal_horizon_seconds
    eviction_pressure = False

    if profile.mechanism == "vram_eviction_pool":
        if active_cold and min_recent_cold_gap is not None:
            lower_warm = max(
                (
                    w.idle_gap_seconds
                    for w in unrefuted_warm
                    if w.idle_gap_seconds >= _MIN_COLD_CONTRACTION_GAP_SECONDS
                    and w.idle_gap_seconds < min_recent_cold_gap
                ),
                default=0.0,
            )
            contracted = (
                0.5 * (lower_warm + min_recent_cold_gap)
                if lower_warm > 0.0
                else min_recent_cold_gap * 0.8
            )
            if len(active_cold) >= 2 or min_recent_cold_gap < horizon:
                horizon = max(profile.min_horizon_seconds, min(contracted, horizon))
            if min_recent_cold_gap <= 90.0 and len(active_cold) >= 2:
                eviction_pressure = True
        elif max_active_warm_gap > horizon:
            horizon = min(profile.max_horizon_seconds, max_active_warm_gap * 1.2)
    else:
        if max_active_warm_gap > horizon * 0.9:
            horizon = min(profile.max_horizon_seconds, max(horizon, max_active_warm_gap * 1.15))
        if (
            min_recent_cold_gap is not None
            and len(active_cold) >= 2
            and min_recent_cold_gap < horizon
        ):
            lower_warm = max(
                (
                    w.idle_gap_seconds
                    for w in unrefuted_warm
                    if w.idle_gap_seconds >= _MIN_COLD_CONTRACTION_GAP_SECONDS
                    and w.idle_gap_seconds < min_recent_cold_gap
                ),
                default=profile.min_horizon_seconds,
            )
            calibrated_mid = 0.5 * (min(lower_warm, min_recent_cold_gap) + min_recent_cold_gap)
            if profile.pressure_sensitive or min_recent_cold_gap >= profile.min_horizon_seconds:
                horizon = max(profile.min_horizon_seconds, min(horizon, calibrated_mid))
            if profile.pressure_sensitive and min_recent_cold_gap <= 90.0:
                eviction_pressure = True

    clamped_horizon = max(
        profile.min_horizon_seconds,
        min(profile.max_horizon_seconds, round(horizon, 1)),
    )
    return _CalibratedCacheHorizon(
        profile=profile,
        effective_horizon_seconds=clamped_horizon,
        observed_sample_count=len(usable),
        max_observed_warm_gap_seconds=round(max_warm_gap, 1),
        min_recent_cold_gap_seconds=(
            round(min_recent_cold_gap, 1) if min_recent_cold_gap is not None else None
        ),
        recent_warm_hit_ratio=round(max(0.45, min(0.98, recent_warm_ratio)), 3),
        eviction_pressure_detected=eviction_pressure,
    )


def _predict_cache_hit_ratio_after_wait(
    expected_wait_seconds: float,
    calibration: _CalibratedCacheHorizon,
) -> float:
    """Predict expected `cache_read_ratio` in `[0.0, 1.0]` when waking after `expected_wait_seconds`."""
    wait = max(0.0, float(expected_wait_seconds))
    horizon = max(1.0, calibration.effective_horizon_seconds)
    warm_ceiling = (
        0.15 if calibration.eviction_pressure_detected else calibration.recent_warm_hit_ratio
    )
    if wait <= 0.0:
        return warm_ceiling
    safe_band = 0.75 * horizon
    if wait <= safe_band:
        return warm_ceiling
    cliff_band = 1.25 * horizon
    floor_ratio = 0.0 if calibration.profile.mechanism == "ephemeral_ttl" else 0.05
    if wait >= cliff_band:
        return floor_ratio
    progress = (wait - safe_band) / max(1.0, cliff_band - safe_band)
    return round(max(floor_ratio, warm_ceiling * (1.0 - progress) + floor_ratio * progress), 4)


# ------------------------------------------------------------------
# Cost-and-footprint window lifecycle decision engine
# ------------------------------------------------------------------


def evaluate_window_lifecycle(
    *,
    latest_prompt_tokens: int,
    compaction_events: int,
    auto_compact_tokens: int,
    profile: VendorCacheProfile | None = None,
    samples: Sequence[CacheGapSample] = (),
    model: str | None = None,
    expected_wait_seconds: float = 0.0,
    at_node_boundary: bool = False,
    completed_nodes_in_window: int = 0,
    lean_wake_prompt_tokens: int = _DEFAULT_LEAN_WAKE_PROMPT_TOKENS,
) -> WindowLifecycleDecision:
    """Decide whether to keep a warm conversation window or archive and open a lean hot-index window.

    Single repository-wide owner for conversation window lifecycle across all roles (`Coordinator`,
    `Explorer`, `Experimenter`, `Supervisor`, `Watchdog`, `Knowledge`, `Maintainer`, and host CLI
    pulses). Evaluates three strictly separated conditions:
      1. Hard context degradation ceiling (`compactions >= 3` at `85%` budget or `0` compactions
         above `115%` budget): always recycle to prevent attention collapse.
      2. Clean unit/node-settlement boundary (`at_node_boundary=True`, `completed_nodes_in_window >= 1`):
         keeps lean warm conversations alive across consecutive fast units, recycling only when
         accumulated multi-unit build/probe history exceeds the healthy reuse ceiling (or when
         active VRAM eviction pressure already forfeits cache hits on a heavy window).
      3. Pre-wait evaluation or monitoring boundary (`expected_wait_seconds > 0`): recycles before
         sleeping strictly when `expected_wait_seconds` clearly exceeds the backend's calibrated
         cache lifetime AND opening a lean Turn-1 context costs at least 45% less in rate-weighted
         input spend than waking the expired window.
    """
    eff_profile = profile or _DEFAULT_NEUTRAL_PROFILE
    calibration = calibrate_effective_cache_horizon(eff_profile, samples)
    horizon = calibration.effective_horizon_seconds
    hit_ratio = _predict_cache_hit_ratio_after_wait(expected_wait_seconds, calibration)

    cur_tokens = max(0, int(latest_prompt_tokens))
    lean_tokens = max(4_096, int(lean_wake_prompt_tokens))
    keep_in_rate, keep_read_rate, keep_write_rate = _resolve_relative_token_rates(
        model,
        eff_profile,
        prompt_tokens=cur_tokens,
    )
    lean_in_rate, lean_read_rate, lean_write_rate = _resolve_relative_token_rates(
        model,
        eff_profile,
        prompt_tokens=lean_tokens,
    )
    keep_cost = _estimate_post_wait_input_cost(
        prompt_tokens=cur_tokens,
        first_call_hit_ratio=hit_ratio,
        followup_hit_ratio=(
            0.15 if calibration.eviction_pressure_detected else calibration.recent_warm_hit_ratio
        ),
        input_rate=keep_in_rate,
        cache_read_rate=keep_read_rate,
        cache_write_rate=keep_write_rate,
        re_writes_ephemeral=(eff_profile.mechanism == "ephemeral_ttl" and hit_ratio < 0.25),
    )
    lean_cost = _estimate_post_wait_input_cost(
        prompt_tokens=lean_tokens,
        first_call_hit_ratio=0.0,
        followup_hit_ratio=(0.15 if calibration.eviction_pressure_detected else 0.80),
        input_rate=lean_in_rate,
        cache_read_rate=lean_read_rate,
        cache_write_rate=lean_write_rate,
        re_writes_ephemeral=(eff_profile.mechanism == "ephemeral_ttl"),
    )

    # 1. Hard context degradation watermark.
    if auto_compact_tokens > 0:
        refill_ceiling = max(1, int(auto_compact_tokens * _ROTATION_PROMPT_BUDGET_RATIO))
        if compaction_events >= 3 and cur_tokens >= refill_ceiling:
            return WindowLifecycleDecision(
                should_recycle=True,
                reason=f"compactions={compaction_events},prompt_tokens={cur_tokens}/{auto_compact_tokens}",
                effective_horizon_seconds=horizon,
                predicted_hit_ratio=hit_ratio,
                keep_wake_cost_units=keep_cost,
                lean_wake_cost_units=lean_cost,
            )
        uncompacted_ceiling = max(
            auto_compact_tokens + 1,
            int(auto_compact_tokens * _UNCOMPACTED_ROTATION_RATIO),
        )
        if compaction_events == 0 and cur_tokens >= uncompacted_ceiling:
            return WindowLifecycleDecision(
                should_recycle=True,
                reason=f"prompt_tokens={cur_tokens}/{auto_compact_tokens}",
                effective_horizon_seconds=horizon,
                predicted_hit_ratio=hit_ratio,
                keep_wake_cost_units=keep_cost,
                lean_wake_cost_units=lean_cost,
            )

    # 2. Clean inter-unit boundary (`at_node_boundary=True` after settling >= 1 unit in this window).
    if at_node_boundary and completed_nodes_in_window >= 1 and auto_compact_tokens > 0:
        node_bloat_ceiling = max(
            _NODE_BOUNDARY_MIN_BLOAT_TOKENS,
            int(auto_compact_tokens * _NODE_BOUNDARY_REUSE_BUDGET_RATIO),
        )
        compacted_node_ceiling = max(
            _EVICTION_PRESSURE_BLOAT_TOKENS,
            int(auto_compact_tokens * _NODE_BOUNDARY_COMPACTED_BUDGET_RATIO),
        )
        if cur_tokens >= node_bloat_ceiling or (
            compaction_events >= 1 and cur_tokens >= compacted_node_ceiling
        ):
            return WindowLifecycleDecision(
                should_recycle=True,
                reason=(
                    f"node_boundary_bloat(prompt_tokens={cur_tokens},settled_nodes="
                    f"{completed_nodes_in_window},compactions={compaction_events})"
                ),
                effective_horizon_seconds=horizon,
                predicted_hit_ratio=hit_ratio,
                keep_wake_cost_units=keep_cost,
                lean_wake_cost_units=lean_cost,
            )
        if calibration.eviction_pressure_detected and cur_tokens >= _EVICTION_PRESSURE_BLOAT_TOKENS:
            return WindowLifecycleDecision(
                should_recycle=True,
                reason=(
                    f"node_boundary_eviction_pressure(vendor={eff_profile.vendor_family},"
                    f"horizon={int(horizon)}s,prompt_tokens={cur_tokens})"
                ),
                effective_horizon_seconds=horizon,
                predicted_hit_ratio=hit_ratio,
                keep_wake_cost_units=keep_cost,
                lean_wake_cost_units=lean_cost,
            )

    # 3. Pre-wait unload check (`AWAIT_EXPERIMENT`, `CHECK_EXPERIMENTS` wait, or outer sleep).
    if (
        profile is not None
        and expected_wait_seconds > horizon * _WAIT_HORIZON_CLEAR_MARGIN
        and cur_tokens >= _MIN_UNLOAD_WINDOW_TOKENS
        and keep_cost > 0.0
        and lean_cost <= keep_cost * _LEAN_WAKE_COST_SAVINGS_RATIO
    ):
        return WindowLifecycleDecision(
            should_recycle=True,
            reason=(
                f"pre_wait_cache_expiry(vendor={eff_profile.vendor_family},"
                f"expected_wait={int(expected_wait_seconds)}s>horizon={int(horizon)}s,"
                f"prompt_tokens={cur_tokens},hit_pred={hit_ratio:.2f})"
            ),
            effective_horizon_seconds=horizon,
            predicted_hit_ratio=hit_ratio,
            keep_wake_cost_units=keep_cost,
            lean_wake_cost_units=lean_cost,
        )

    return WindowLifecycleDecision(
        should_recycle=False,
        reason=None,
        effective_horizon_seconds=horizon,
        predicted_hit_ratio=hit_ratio,
        keep_wake_cost_units=keep_cost,
        lean_wake_cost_units=lean_cost,
    )


# ------------------------------------------------------------------
# Module-private endpoint & cost helpers
# ------------------------------------------------------------------


def _is_self_hosted_endpoint(base_url: str, provider: str, raw_model: str) -> bool:
    """Return `True` when `(base_url, provider, raw_model)` points to local/LAN/cluster inference.

    Classifies loopback/private/link-local IPs, single-label intranet/container hostnames,
    `.local`/`.internal`/`.lan`/`.cluster.local` domains, and explicit inference-engine identifiers
    (`vllm`, `sglang`, `ollama`, `lmstudio`, `llamacpp`, `trtllm`, `tgi`) as self-hosted while
    keeping public multi-label enterprise HTTPS gateways on ports like `8080` or `8000` on their
    upstream cloud vendor profile.
    """
    prov_and_model = f"{provider} {raw_model}"
    if any(tok in prov_and_model for tok in _SELF_HOSTED_TOKENS):
        return True
    if not base_url:
        return False
    url_low = base_url.lower()
    if any(tok in url_low for tok in _SELF_HOSTED_TOKENS):
        return True
    parsed = urlsplit(base_url if "://" in base_url else f"http://{base_url}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in ("localhost", "0.0.0.0") or host.endswith(_LOCAL_HOST_SUFFIXES):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def _resolve_relative_token_rates(
    model: str | None,
    profile: VendorCacheProfile,
    *,
    prompt_tokens: int,
) -> tuple[float, float, float]:
    """Return `(uncached_input_rate, cache_read_rate, cache_write_rate)` per MTok for `prompt_tokens`."""
    pricing = resolve_model_pricing(model) if model else None
    if pricing is not None:
        in_rate, _, raw_read_rate, raw_write_rate = pricing.rate_for_input(max(0, prompt_tokens))
        if in_rate > 0.0:
            read_rate = (
                raw_read_rate
                if raw_read_rate > 0.0
                else in_rate * profile.default_cached_read_discount
            )
            write_rate = (
                raw_write_rate
                if raw_write_rate > 0.0
                else in_rate * (1.0 + profile.write_surcharge_ratio)
            )
            return (in_rate, read_rate, write_rate)
    in_rate = 1.0
    read_rate = profile.default_cached_read_discount
    write_rate = 1.0 + profile.write_surcharge_ratio
    return (in_rate, read_rate, write_rate)


def _estimate_post_wait_input_cost(
    *,
    prompt_tokens: int,
    first_call_hit_ratio: float,
    followup_hit_ratio: float,
    input_rate: float,
    cache_read_rate: float,
    cache_write_rate: float,
    re_writes_ephemeral: bool,
) -> float:
    """Estimate rate-weighted prompt cost across a 2-call post-wait settlement turn (`read` + `submit`)."""
    if prompt_tokens <= 0:
        return 0.0
    mtok = prompt_tokens / 1_000_000.0
    hit1 = max(0.0, min(1.0, first_call_hit_ratio))
    miss_rate_first = cache_write_rate if re_writes_ephemeral else input_rate
    call1 = mtok * (hit1 * cache_read_rate + (1.0 - hit1) * miss_rate_first)
    mtok2 = (prompt_tokens + 3_500) / 1_000_000.0
    hit2 = max(0.0, min(1.0, followup_hit_ratio))
    call2 = mtok2 * (hit2 * cache_read_rate + (1.0 - hit2) * input_rate)
    return round(call1 + call2, 6)
