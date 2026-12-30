# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified single-rule conversation window lifecycle (`2` compactions + `55%` refill watermark).

Single repository-wide owner for conversation window rotation across all roles (`Coordinator`,
`Explorer`, `Experimenter`, `Supervisor`, `Watchdog`, `Knowledge`, `Maintainer`) and layers:

    `evaluate_window_lifecycle(latest_prompt_tokens, compaction_events, auto_compact_tokens)`
        +-- `compaction_events < 2`                 --> retain active conversation (never cut on TTL)
        +-- `compaction_events == 2` & `< 55%`      --> retain active conversation
        +-- `compaction_events == 2` & `>= 55%`     --> recycle at clean boundary (lossless raw handoff)
        +-- `compaction_events >= 3`                --> recycle immediately at clean boundary (no deadlock)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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
    "CacheRetentionMechanism",
    "VendorCacheProfile",
    "WindowLifecycleDecision",
    "evaluate_window_lifecycle",
    "resolve_vendor_cache_profile",
]

_MIN_COMPACTIONS_FOR_ROTATION = 2
_FORCE_ROTATION_COMPACTIONS = 3
_POST_COMPACTION_ROTATION_RATIO = 0.55


@dataclass(frozen=True, slots=True)
class VendorCacheProfile:
    """Minimal vendor metadata kept for backward-compatible telemetry signatures."""

    vendor_family: str
    mechanism: CacheRetentionMechanism
    nominal_horizon_seconds: float
    min_horizon_seconds: float
    max_horizon_seconds: float
    pressure_sensitive: bool
    default_cached_read_discount: float
    write_surcharge_ratio: float = 0.0


@dataclass(frozen=True, slots=True)
class WindowLifecycleDecision:
    """Outcome of evaluating whether an agent conversation should continue or rotate cleanly."""

    should_recycle: bool
    reason: str | None
    effective_horizon_seconds: float


_DEFAULT_PROFILE = VendorCacheProfile(
    vendor_family="default",
    mechanism="server_implicit",
    nominal_horizon_seconds=900.0,
    min_horizon_seconds=300.0,
    max_horizon_seconds=86_400.0,
    pressure_sensitive=False,
    default_cached_read_discount=0.10,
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
    """Return a neutral vendor profile (TTL mid-window switching is permanently retired)."""
    _ = base_url, provider, session_directory, profile_dir, member_key_entry, home, env
    clean_harness = harness.strip().lower()
    raw_model = (model or "").strip().lower()
    if clean_harness in ("agy", "antigravity") or "gemini" in raw_model:
        return VendorCacheProfile(
            "google", "server_implicit", 1_800.0, 300.0, 86_400.0, False, 0.25
        )
    if clean_harness in ("claude", "claude_code") or "claude" in raw_model:
        return VendorCacheProfile(
            "anthropic", "ephemeral_ttl", 300.0, 300.0, 3_600.0, False, 0.10, 0.25
        )
    return _DEFAULT_PROFILE


def evaluate_window_lifecycle(
    *,
    latest_prompt_tokens: int,
    compaction_events: int,
    auto_compact_tokens: int,
    profile: VendorCacheProfile | None = None,
) -> WindowLifecycleDecision:
    """Decide window rotation strictly on the single 2-compaction `55%` watermark (zero TTL cuts).

    Rules across all roles (`Coordinator`, `Explorer`, `Experimenter`, `Watchdog`, `Supervisor`,
    `Knowledge`, `Maintainer`):
      - `compaction_events < 2`: never rotate mid-window; keep warm KV cache intact.
      - `compaction_events == 2`: rotate once `latest_prompt_tokens >= 55%` of `auto_compact_tokens`.
      - `compaction_events >= 3`: rotate immediately at the current step boundary so a mid-turn
        3rd compaction dropping prompt tokens below `55%` can never deadlock rotation.
    """
    eff_profile = profile or _DEFAULT_PROFILE
    horizon = eff_profile.nominal_horizon_seconds
    cur_tokens = max(0, int(latest_prompt_tokens))
    compactions = max(0, int(compaction_events))

    if compactions >= _FORCE_ROTATION_COMPACTIONS:
        return WindowLifecycleDecision(
            should_recycle=True,
            reason=(
                f"post_compaction_ceiling_exceeded(compactions={compactions},"
                f"prompt_tokens={cur_tokens}/{max(0, int(auto_compact_tokens))})"
            ),
            effective_horizon_seconds=horizon,
        )

    if auto_compact_tokens > 0 and compactions >= _MIN_COMPACTIONS_FOR_ROTATION:
        post_compaction_ceiling = max(
            1,
            int(auto_compact_tokens * _POST_COMPACTION_ROTATION_RATIO),
        )
        if cur_tokens >= post_compaction_ceiling:
            return WindowLifecycleDecision(
                should_recycle=True,
                reason=(
                    f"post_compaction_55pct_watermark(compactions={compactions},"
                    f"prompt_tokens={cur_tokens}/{auto_compact_tokens})"
                ),
                effective_horizon_seconds=horizon,
            )

    return WindowLifecycleDecision(
        should_recycle=False,
        reason=None,
        effective_horizon_seconds=horizon,
    )
