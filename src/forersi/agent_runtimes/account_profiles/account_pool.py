# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic multi-account waterfall quota pool, cross-session occupancy, and lease lifecycle.

Single state owner for:
  - Cross-session `<state_root>/account_profiles/<harness>/active_occupancy.json` with locked
    per-seat sync, dead-PID / real `workflow.json` (`state`) & `agent_states.json` pruning, and
    immediate slot release on member retirement (`#71/#94`).
  - Waterfall drain scheduling by `min(weekly_reset_at, membership_expires_at)`, O(1) Desktop 20%
    5h buffer check, control-seat weight (`0.25`), fresh-conversation waterfall yielding, and
    unified `quota_exhausted` lease state preserving conversation context.
  - Session OAuth pool configuration (`account_profiles.json`), CLI spec parsing, and dual-layer
    RSI coupled session discovery (`outer` <-> managed `inner` sessions).
"""

from __future__ import annotations

import math
import os
import re
import socket
import time
import zlib
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from forersi.agent_runtimes.isolation import PAYG_API_KEY_ENV_VARS
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .profile_store import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SavedAccountProfile,
    _desktop_agy_identity_fingerprint,
    active_account_profile_id,
    active_account_profile_stamp,
    list_account_profiles,
    read_stat_cached_json,
)
from .quota_ledger import (
    ProfileRunwayAssessment,
    _active_occupancy_path,
    _normalize_quota_model_key,
    _occupancy_entry_is_live,
    _quota_snapshot_path,
    _read_live_occupancy_entries,
    evaluate_profile_runway_slack,
    is_profile_quota_healthy,
    quota_window_policy_for_harness,
    seat_load_weight,
)
from .session_keys import (
    SESSION_API_KEYS_FILENAME,
    SESSION_OAUTH_PROFILES_FILENAME,
    SESSION_SINGLE_API_KEY_FILENAME,
    _candidate_session_harness_dirs,
    _deterministic_member_slot_index,
    _resolve_owning_pool_session_dir,
    _session_harness_dir,
    configure_session_oauth_mode,
    infer_enclosing_session_dir,
    match_seat_assignment,
    mutate_locked_private_json,
    normalize_member_base_seat,
)
from .thinking_scrubber import sanitize_cross_org_thinking_signatures

__all__ = [
    "apply_cli_session_account_profiles",
    "bind_member_session_oauth_lease",
    "describe_session_oauth_pool",
    "export_session_account_profile_specs",
    "failover_member_oauth_profile",
    "has_healthy_session_oauth_profile",
    "has_pending_seat_assignment_switch",
    "list_session_enabled_profiles",
    "needs_post_ignition_quota_refresh",
    "ordered_session_oauth_profiles_for_auth",
    "parse_cli_account_profile_specs",
    "probe_session_oauth_pool_login",
    "reconcile_seat_oauth_lease_after_turn",
    "release_member_session_oauth_lease",
    "resolve_member_session_oauth_profile_id",
    "seed_child_session_oauth_profiles",
    "select_ephemeral_session_oauth_profile",
    "session_oauth_state_signature",
    "validate_cli_account_profile_specs",
]

_SESSION_OAUTH_PROFILES_FILENAME = SESSION_OAUTH_PROFILES_FILENAME
_HARNESS_ORDER = ("antigravity", "codex", "claude", "pi")
_SHORT_HARNESS = {"antigravity": "agy", "codex": "codex", "claude": "claude", "pi": "pi"}
_MAX_SIBLING_COUPLED_SCAN = 128
_SPEC_HARNESS_ALIASES = {
    "agy": "antigravity",
    "antigravity": "antigravity",
    "codex": "codex",
    "claude": "claude",
    "claude_code": "claude",
    "pi": "pi",
}
_POST_IGNITION_GRACE_SECONDS = 30.0
_EDF_DEADLINE_WAVE_SECONDS = 6 * 3600.0
_EDF_SOFT_CONCURRENCY_CAP = 20.0
_SHORT_PRESSURE_THRESHOLD = 0.35
_PREEMPT_SHORT_HYSTERESIS_FLOOR = 0.45
_PREEMPT_SHORT_RELIEF_DELTA = 0.30


_FALLBACK_SHORT_TO_LONG_CAPACITY_RATIO = 0.25


def _is_weekly_capped(item: ProfileRunwayAssessment) -> bool:
    """Return True when remaining 5h headroom covers 100% of remaining weekly quota or outlives it."""
    if item.short_remaining_fraction is None or item.long_remaining_fraction is None:
        return False
    if (
        item.short_resets_at is not None
        and item.long_resets_at is not None
        and item.short_resets_at >= item.long_resets_at
    ):
        return True
    policy = quota_window_policy_for_harness(item.profile.harness)
    if policy.short_to_long_capacity_ratio is not None:
        return item.required_short_resets == 0
    return (
        item.short_remaining_fraction * _FALLBACK_SHORT_TO_LONG_CAPACITY_RATIO
        >= item.long_remaining_fraction
    )


def _is_short_window_pressured(item: ProfileRunwayAssessment) -> bool:
    """Return True only when a low 5h window (<35%) risks lockout before weekly quota finishes."""
    return (
        item.short_remaining_fraction is not None
        and item.short_remaining_fraction < _SHORT_PRESSURE_THRESHOLD
        and not _is_weekly_capped(item)
    )


@dataclass(frozen=True, slots=True)
class _ActiveSeatOccupancy:
    occupancy_key: str
    session_dir: str
    seat: str
    profile_id: str
    fingerprint: str
    organization_id: str
    model_key: str
    weight: float
    pid: int
    updated_at: float


class _SeatProfileLease(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile_id: str
    model_key: str = "*"
    pinned_at: float = 0.0
    fingerprint: str = ""
    organization_id: str = ""
    lease_state: Literal["active", "quota_exhausted"] = "active"
    anchor_long_reset_at: int | None = None
    anchor_short_reset_at: int | None = None
    post_long_reset_turn_at: float | None = None
    last_turn_at: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_fields(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        raw_state = str(data.get("lease_state") or data.get("standby_state") or "active")
        data["lease_state"] = (
            "quota_exhausted" if raw_state in ("quota_exhausted", "quota_standby") else "active"
        )
        data.setdefault("model_key", "*")
        return data


@dataclass(frozen=True, slots=True)
class _SessionOAuthPoolSnapshot:
    harness: str
    restrict_profiles: bool
    configured_profile_ids: tuple[str, ...]
    enabled_profiles: tuple[SavedAccountProfile, ...]
    assignments: dict[str, str]
    seat_leases: dict[str, _SeatProfileLease]
    updated_at: float = 0.0
    pool_configured_at: float = 0.0


# -------------------------------------------------------------------------
# Cross-session `active_occupancy.json` & immediate retirement release (#71/#94)
# -------------------------------------------------------------------------


def _read_active_occupancy(
    harness_key: str, *, home: Path | None = None
) -> dict[str, _ActiveSeatOccupancy]:
    now = time.time()
    result: dict[str, _ActiveSeatOccupancy] = {}
    for occupancy_key, entry in _read_live_occupancy_entries(
        harness_key, home=home, now=now
    ).items():
        if not (profile_id := str(entry.get("profile_id") or "").strip()):
            continue
        result[occupancy_key] = _ActiveSeatOccupancy(
            occupancy_key=occupancy_key,
            session_dir=str(entry.get("session_dir") or ""),
            seat=str(entry.get("seat") or ""),
            profile_id=profile_id,
            fingerprint=str(entry.get("fingerprint") or ""),
            organization_id=str(entry.get("organization_id") or ""),
            model_key=str(entry.get("model_key") or "*"),
            weight=_opt_float(entry.get("weight")) or 1.0,
            pid=_opt_int(entry.get("pid")) or 0,
            updated_at=_opt_float(entry.get("updated_at")) or now,
        )
    return result


def _sync_seat_occupancy(
    normalized: str,
    *,
    session_dir: Path,
    base_full_seat: str,
    workgroup_name: str,
    agent_name: str,
    profile: SavedAccountProfile | None,
    model_key: str = "*",
    home: Path | None = None,
    now: float | None = None,
) -> None:
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return
    timestamp = time.time() if now is None else now
    resolved_session = str(session_dir.expanduser().resolve())
    occupancy_key = f"{resolved_session}::{base_full_seat}"
    occupancy_path = _active_occupancy_path(normalized, home=home)
    with suppress(OSError, TimeoutError), mutate_locked_private_json(occupancy_path) as payload:
        raw_entries = payload.get("entries")
        cleaned: dict[str, dict[str, object]] = (
            {
                key: dict(entry)
                for key, entry in raw_entries.items()
                if isinstance(key, str)
                and isinstance(entry, Mapping)
                and key != occupancy_key
                and _occupancy_entry_is_live(entry, now=timestamp)
            }
            if isinstance(raw_entries, Mapping)
            else {}
        )
        if profile is not None:
            cleaned[occupancy_key] = {
                "session_dir": resolved_session,
                "seat": base_full_seat,
                "profile_id": profile.profile_id,
                "fingerprint": profile.fingerprint,
                "organization_id": profile.organization_id,
                "model_key": model_key or "*",
                "weight": seat_load_weight(workgroup_name, agent_name),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "updated_at": timestamp,
            }
        payload["entries"] = cleaned
        payload["updated_at"] = timestamp


def release_member_session_oauth_lease(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    keep_exhausted_lease: bool = False,
    home: Path | None = None,
) -> None:
    """Immediately drop active occupancy (and seat lease unless `keep_exhausted_lease=True`) (#71/#94)."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return
    lease_dir = workflow_directory.expanduser().resolve()
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    _sync_seat_occupancy(
        normalized,
        session_dir=lease_dir,
        base_full_seat=base_full,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        profile=None,
        home=home,
    )
    pool_file = _session_harness_dir(normalized, lease_dir) / _SESSION_OAUTH_PROFILES_FILENAME
    if not pool_file.is_file():
        return
    with suppress(OSError, TimeoutError), mutate_locked_private_json(pool_file) as payload:
        leases = _parse_leases(payload.get("seat_leases"))
        existing = leases.get(base_full)
        if existing is None:
            return
        if keep_exhausted_lease:
            leases[base_full] = existing.model_copy(update={"lease_state": "quota_exhausted"})
        else:
            leases.pop(base_full, None)
        _write_leases(payload, leases)


# -------------------------------------------------------------------------
# Pool discovery, read-only queries, waterfall ranking & lease lifecycle
# -------------------------------------------------------------------------


def describe_session_oauth_pool(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> _SessionOAuthPoolSnapshot:
    normalized = normalize_budget_harness_key(harness_key)
    saved = (
        list_account_profiles(normalized, home=home, now=now)
        if normalized in ISOLATED_PROFILE_HARNESSES
        else ()
    )
    if normalized not in ISOLATED_PROFILE_HARNESSES or session_directory is None:
        return _SessionOAuthPoolSnapshot(
            normalized, False, tuple(profile.profile_id for profile in saved), saved, {}, {}
        )
    raw_policy, raw_assignments, raw_leases = _locate_pool_payloads(normalized, session_directory)
    if raw_policy is None and raw_assignments is None and raw_leases is None:
        return _SessionOAuthPoolSnapshot(
            normalized, False, tuple(profile.profile_id for profile in saved), saved, {}, {}
        )
    enabled_ids = _parse_str_list((raw_policy or {}).get("enabled_profiles"))
    by_id = {profile.profile_id: profile for profile in saved}
    enabled = (
        tuple(by_id[profile_id] for profile_id in enabled_ids if profile_id in by_id)
        if enabled_ids is not None
        else saved
    )
    return _SessionOAuthPoolSnapshot(
        harness=normalized,
        restrict_profiles=enabled_ids is not None,
        configured_profile_ids=(
            tuple(enabled_ids)
            if enabled_ids is not None
            else tuple(profile.profile_id for profile in saved)
        ),
        enabled_profiles=enabled,
        assignments=_parse_str_map((raw_assignments or {}).get("assignments")),
        seat_leases=_parse_leases((raw_leases or {}).get("seat_leases")),
        updated_at=_opt_float((raw_policy or raw_assignments or {}).get("updated_at")) or 0.0,
        pool_configured_at=_opt_float((raw_policy or {}).get("pool_configured_at")) or 0.0,
    )


def list_session_enabled_profiles(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[SavedAccountProfile, ...]:
    return describe_session_oauth_pool(
        harness_key, session_directory, home=home, now=now
    ).enabled_profiles


def has_healthy_session_oauth_profile(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    normalized = normalize_budget_harness_key(harness_key)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=now)
    return any(
        is_profile_quota_healthy(normalized, profile, model=model, home=home, now=now)
        for profile in pool.enabled_profiles
    )


def ordered_session_oauth_profiles_for_auth(
    harness_key: str,
    session_directory: Path | None,
    *,
    model: str | None = None,
    home: Path | None = None,
) -> tuple[tuple[SavedAccountProfile, ...], bool]:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ((), False)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home)
    if not pool.enabled_profiles:
        return ((), pool.restrict_profiles)
    healthy = [
        profile
        for profile in pool.enabled_profiles
        if is_profile_quota_healthy(normalized, profile, model=model, home=home)
    ]
    cooling = [profile for profile in pool.enabled_profiles if profile not in healthy]
    ordered = sorted(
        healthy, key=lambda profile: (0 if profile.is_active else 1, profile.profile_id)
    ) + sorted(cooling, key=lambda profile: (0 if profile.is_active else 1, profile.profile_id))
    return (tuple(ordered), pool.restrict_profiles)


async def probe_session_oauth_pool_login(
    harness_key: str,
    session_directory: Path | None,
    *,
    model: str | None,
    probe_profile: Callable[[str | None], Awaitable[bool]],
) -> bool:
    profiles, restricted = ordered_session_oauth_profiles_for_auth(
        harness_key, session_directory, model=model
    )
    if not profiles:
        return False if restricted else await probe_profile(None)
    for profile in profiles:
        if await probe_profile(profile.profile_id):
            return True
    return False


def _weighted_profile_loads(
    normalized: str,
    pool: _SessionOAuthPoolSnapshot,
    *,
    exclude_seat: str = "",
    exclude_session_dir: Path | None = None,
    home: Path | None = None,
) -> dict[str, float]:
    loads: dict[str, float] = {}
    occupancy = _read_active_occupancy(normalized, home=home)
    exclude_occupancy_key = (
        f"{exclude_session_dir.expanduser().resolve()}::{exclude_seat}"
        if (exclude_seat and exclude_session_dir is not None)
        else ""
    )
    for entry in occupancy.values():
        if exclude_occupancy_key and entry.occupancy_key == exclude_occupancy_key:
            continue
        loads[entry.profile_id] = loads.get(entry.profile_id, 0.0) + entry.weight
    if not occupancy:
        healthy_ids = {
            p.profile_id
            for p in pool.enabled_profiles
            if is_profile_quota_healthy(normalized, p, home=home)
        }
        for seat, lease in pool.seat_leases.items():
            if (
                seat != exclude_seat
                and lease.lease_state != "quota_exhausted"
                and lease.profile_id in healthy_ids
            ):
                loads[lease.profile_id] = loads.get(lease.profile_id, 0.0) + seat_load_weight(
                    "", seat
                )
    return loads


def _rank_candidates(
    normalized: str,
    candidates: Sequence[SavedAccountProfile],
    *,
    model: str | None,
    loads: Mapping[str, float],
    lease: _SeatProfileLease | None,
    slot_hash: int,
    home: Path | None,
    now: float,
) -> list[ProfileRunwayAssessment]:
    """Waterfall drain: healthy 5h headroom first, then earliest `min(weekly_reset_at, membership_expires_at)` 6h wave, balancing same-wave weighted load, non-desktop first."""
    desktop_identity = (
        _desktop_agy_identity_fingerprint(home=home) if normalized == "antigravity" else ("", "")
    )
    assessed = [
        assessment
        for profile in candidates
        if (
            assessment := evaluate_profile_runway_slack(
                normalized,
                profile,
                model=model,
                lease=lease,
                active_seat_count=loads.get(profile.profile_id, 0.0),
                desktop_identity=desktop_identity,
                home=home,
                now=now,
            )
        )
        is not None
    ]
    if not assessed:
        return []
    count = max(1, len(assessed))
    order_index = {item.profile.profile_id: index for index, item in enumerate(assessed)}

    def low_short_bucket(item: ProfileRunwayAssessment) -> int:
        return 1 if _is_short_window_pressured(item) else 0

    def concurrency_tier(item: ProfileRunwayAssessment) -> int:
        return int(max(0.0, item.active_seat_count) // _EDF_SOFT_CONCURRENCY_CAP)

    # Anchor 6h wave 0 per (desktop, 5h-pressure, concurrency-tier) bucket so pressured or saturated
    # earlier-deadline accounts never shift wave boundaries for healthy spillover accounts.
    earliest_by_bucket: dict[tuple[bool, int, int], float] = {}
    for item in assessed:
        if item.effective_deadline_at is not None:
            bucket = (item.is_desktop_active, low_short_bucket(item), concurrency_tier(item))
            previous = earliest_by_bucket.get(bucket)
            if previous is None or item.effective_deadline_at < previous:
                earliest_by_bucket[bucket] = item.effective_deadline_at

    def sort_key(item: ProfileRunwayAssessment) -> tuple[object, ...]:
        low_short_pressure = low_short_bucket(item)
        tier = concurrency_tier(item)
        deadline = (
            item.effective_deadline_at if item.effective_deadline_at is not None else float("inf")
        )
        earliest_deadline = earliest_by_bucket.get(
            (item.is_desktop_active, low_short_pressure, tier)
        )
        deadline_wave: float = (
            float(int(max(0.0, deadline - earliest_deadline) // _EDF_DEADLINE_WAVE_SECONDS))
            if (math.isfinite(deadline) and earliest_deadline is not None)
            else float("inf")
        )
        return (
            item.pi_tier,
            0 if (item.needs_long_ignition or item.needs_urgent_short_ignition) else 1,
            1 if item.is_desktop_active else 0,
            low_short_pressure,
            tier,
            deadline_wave,
            round(item.active_seat_count, 4),
            deadline,
            -(item.long_remaining_fraction or item.short_remaining_fraction or 0.0),
            (order_index[item.profile.profile_id] - (slot_hash % count)) % count,
        )

    assessed.sort(key=sort_key)
    return assessed


def _should_preempt_warm_lease(
    current: ProfileRunwayAssessment,
    best: ProfileRunwayAssessment,
) -> bool:
    """Yield a warm lease at turn end for 5h pressure spillover, per-account concurrency overload, a >=6h earlier unsaturated wave, or >=2-seat skew inside the same 6h wave."""
    if best.profile.profile_id == current.profile.profile_id:
        return False
    if best.pi_tier > current.pi_tier:
        return False
    if best.is_desktop_active and not current.is_desktop_active:
        return False
    current_short = current.short_remaining_fraction
    best_short = best.short_remaining_fraction
    current_low_short = _is_short_window_pressured(current)
    best_low_short = _is_short_window_pressured(best)
    best_healthy_for_preempt = (
        best_short is None
        or best_short >= _PREEMPT_SHORT_HYSTERESIS_FLOOR
        or _is_weekly_capped(best)
    )
    if best_low_short and not current_low_short:
        return False
    # Spill warm seats off a 5h-pressured account (<35% and weekly > 5h) onto a healthy account
    # (>=45% with >=30% headroom) even across later deadline waves to avoid 5h cooldown lockout.
    if (
        current_low_short
        and current_short is not None
        and best_short is not None
        and best_short >= _PREEMPT_SHORT_HYSTERESIS_FLOOR
        and (best_short - current_short) >= _PREEMPT_SHORT_RELIEF_DELTA
    ):
        return True
    # Spill warm seats off a concurrency-saturated account (>=20 other weighted seats, i.e. >=21
    # including self) onto a healthy under-cap account (<20 weighted seats); moving yields >=2-seat
    # skew relief and lands the target at <=20 so it advances to tier 1 with zero ping-pong.
    if (
        current.active_seat_count >= _EDF_SOFT_CONCURRENCY_CAP
        and best.active_seat_count < _EDF_SOFT_CONCURRENCY_CAP
        and not best_low_short
        and best_healthy_for_preempt
    ):
        return True
    if current.effective_deadline_at is None or best.effective_deadline_at is None:
        return False
    delta_deadline = current.effective_deadline_at - best.effective_deadline_at
    if delta_deadline >= _EDF_DEADLINE_WAVE_SECONDS:
        return best.active_seat_count < _EDF_SOFT_CONCURRENCY_CAP and best_healthy_for_preempt
    if delta_deadline <= -_EDF_DEADLINE_WAVE_SECONDS:
        return False
    if not (current_low_short and best_low_short) and not best_healthy_for_preempt:
        return False
    # Both counts are computed with `exclude_seat=base_full`, so `>= 1.0` equals a real >=2-seat skew.
    return (current.active_seat_count - best.active_seat_count) >= 1.0


def _desired_seat_profile(
    normalized: str,
    pool: _SessionOAuthPoolSnapshot,
    *,
    workgroup_name: str,
    agent_name: str,
    default_model: str | None,
    session_dir: Path | None,
    home: Path | None,
    now: float,
    exclude_ids: Collection[str] = (),
    allow_switch: bool = False,
    allow_edf_preempt: bool = True,
) -> tuple[SavedAccountProfile | None, ProfileRunwayAssessment | None, bool]:
    if not pool.enabled_profiles:
        return (None, None, False)
    clean_group, clean_agent, base_agent, base_full = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    explicit = match_seat_assignment(
        pool.assignments,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full,
        session_scope=session_dir.name if session_dir is not None else "",
        node_label=_default_node_label(),
    )
    by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
    lease = pool.seat_leases.get(base_full)
    excluded = set(exclude_ids)

    if explicit and explicit in by_id and explicit not in excluded:
        pinned = by_id[explicit]
        pinned_assessment = evaluate_profile_runway_slack(
            normalized, pinned, model=default_model, lease=lease, home=home, now=now
        )
        if pinned_assessment is not None:
            return (pinned, pinned_assessment, True)

    if (
        not allow_edf_preempt
        and not allow_switch
        and lease is not None
        and lease.lease_state != "quota_exhausted"
        and lease.profile_id in by_id
        and lease.profile_id not in excluded
    ):
        return (by_id[lease.profile_id], None, False)

    candidates = [
        profile for profile in pool.enabled_profiles if profile.profile_id not in excluded
    ]
    if not candidates:
        return (None, None, False)
    loads = _weighted_profile_loads(
        normalized,
        pool,
        exclude_seat=base_full,
        exclude_session_dir=session_dir,
        home=home,
    )
    ranked = _rank_candidates(
        normalized,
        candidates,
        model=default_model,
        loads=loads,
        lease=lease,
        slot_hash=_deterministic_member_slot_index(clean_group, base_agent),
        home=home,
        now=now,
    )
    if not ranked:
        return (None, None, False)

    # Preserve prompt cache on an active healthy lease unless a clean conversation boundary,
    # 5h pressure spillover, a >=6h earlier healthy deadline wave, or same-wave load skew
    # warrants yielding.
    if (
        not allow_switch
        and lease is not None
        and lease.lease_state != "quota_exhausted"
        and lease.profile_id in by_id
        and lease.profile_id not in excluded
    ):
        current_assessment = next(
            (item for item in ranked if item.profile.profile_id == lease.profile_id),
            None,
        )
        if current_assessment is not None and not _should_preempt_warm_lease(
            current_assessment, ranked[0]
        ):
            return (current_assessment.profile, current_assessment, False)

    return (ranked[0].profile, ranked[0], False)


def resolve_member_session_oauth_profile_id(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
    allow_edf_preempt: bool = True,
) -> str:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    base_now = time.time() if now is None else now
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    if not pool.enabled_profiles:
        return (
            SIGNED_OUT_PROFILE_ID
            if pool.restrict_profiles
            else active_account_profile_id(normalized, home=home)
        )
    chosen, _, _ = _desired_seat_profile(
        normalized,
        pool,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        default_model=default_model,
        session_dir=workflow_directory,
        home=home,
        now=base_now,
        allow_edf_preempt=allow_edf_preempt,
    )
    return chosen.profile_id if chosen is not None else pool.enabled_profiles[0].profile_id


def has_pending_seat_assignment_switch(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return False
    base_now = time.time() if now is None else now
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    lease = pool.seat_leases.get(base_full)
    if lease is None:
        return False
    chosen, _, is_explicit = _desired_seat_profile(
        normalized,
        pool,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        default_model=default_model,
        session_dir=workflow_directory,
        home=home,
        now=base_now,
    )
    return bool(is_explicit and chosen is not None and chosen.profile_id != lease.profile_id)


def session_oauth_state_signature(
    session_directory: Path, *, include_host_profiles: bool = True, home: Path | None = None
) -> tuple[object, ...]:
    signature: list[object] = [os.environ.get(var) for var in PAYG_API_KEY_ENV_VARS]
    for harness in _HARNESS_ORDER:
        harness_dir = _session_harness_dir(harness, session_directory)
        for filename in (
            _SESSION_OAUTH_PROFILES_FILENAME,
            SESSION_API_KEYS_FILENAME,
            SESSION_SINGLE_API_KEY_FILENAME,
        ):
            signature.append(_fast_stat(harness_dir / filename))
        if include_host_profiles:
            signature.append(active_account_profile_stamp(harness, home=home))
            signature.append(_fast_stat(_active_occupancy_path(harness, home=home)))
            signature.append(_fast_stat(_quota_snapshot_path(harness, home=home)))
    return tuple(signature)


def _mark_seat_quota_exhausted(
    payload: dict[str, object],
    leases: dict[str, _SeatProfileLease],
    *,
    normalized: str,
    session_dir: Path,
    base_full_seat: str,
    workgroup_name: str,
    agent_name: str,
    model_key: str,
    lease_to_persist: _SeatProfileLease | None,
    home: Path | None,
    now: float,
) -> None:
    """Drop active occupancy and mark seat lease `quota_exhausted` while preserving conversation."""
    _sync_seat_occupancy(
        normalized,
        session_dir=session_dir,
        base_full_seat=base_full_seat,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        profile=None,
        home=home,
        now=now,
    )
    if lease_to_persist is not None:
        leases[base_full_seat] = lease_to_persist.model_copy(
            update={"model_key": model_key, "lease_state": "quota_exhausted"}
        )
        _write_leases(payload, leases)


def _commit_seat_profile_lease(
    payload: dict[str, object],
    leases: dict[str, _SeatProfileLease],
    *,
    normalized: str,
    workflow_directory: Path,
    base_full_seat: str,
    workgroup_name: str,
    agent_name: str,
    model_key: str,
    chosen: SavedAccountProfile,
    assessment: ProfileRunwayAssessment | None,
    old_profile: SavedAccountProfile | None,
    home: Path | None = None,
    now: float,
) -> None:
    """Single-owner commit for seat lease transitions: cross-org scrub + lease write + occupancy."""
    if old_profile is not None and old_profile.profile_id != chosen.profile_id:
        sanitize_cross_org_thinking_signatures(
            normalized,
            workflow_directory,
            workgroup_name,
            agent_name,
            old_profile=old_profile,
            new_profile=chosen,
        )
    leases[base_full_seat] = _SeatProfileLease(
        profile_id=chosen.profile_id,
        model_key=model_key,
        pinned_at=now,
        fingerprint=chosen.fingerprint,
        organization_id=chosen.organization_id,
        lease_state="active",
        anchor_long_reset_at=assessment.long_resets_at if assessment else None,
        anchor_short_reset_at=assessment.short_resets_at if assessment else None,
    )
    _write_leases(payload, leases)
    _sync_seat_occupancy(
        normalized,
        session_dir=workflow_directory,
        base_full_seat=base_full_seat,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        profile=chosen,
        model_key=model_key,
        home=home,
        now=now,
    )


def bind_member_session_oauth_lease(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str:
    """Atomically bind/refresh a seat lease and cross-session `active_occupancy.json`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    base_now = time.time() if now is None else now
    if workflow_directory is None:
        return resolve_member_session_oauth_profile_id(
            normalized,
            None,
            workgroup_name,
            agent_name,
            default_model=default_model,
            home=home,
            now=base_now,
        )
    lease_dir = workflow_directory.expanduser().resolve()
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(default_model)
    pool_file = _session_harness_dir(normalized, lease_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, lease_dir, home=home, now=base_now)
        if not pool.enabled_profiles:
            return (
                SIGNED_OUT_PROFILE_ID
                if pool.restrict_profiles
                else active_account_profile_id(normalized, home=home)
            )
        chosen, assessment, _ = _desired_seat_profile(
            normalized,
            pool,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            default_model=default_model,
            session_dir=lease_dir,
            home=home,
            now=base_now,
        )
        leases = _parse_leases(payload.get("seat_leases"))
        old_lease = leases.get(base_full)
        by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
        if chosen is None:
            _mark_seat_quota_exhausted(
                payload,
                leases,
                normalized=normalized,
                session_dir=lease_dir,
                base_full_seat=base_full,
                workgroup_name=workgroup_name,
                agent_name=agent_name,
                model_key=model_key,
                lease_to_persist=old_lease,
                home=home,
                now=base_now,
            )
            return (
                old_lease.profile_id
                if (old_lease and old_lease.profile_id in by_id)
                else pool.enabled_profiles[0].profile_id
            )
        _commit_seat_profile_lease(
            payload,
            leases,
            normalized=normalized,
            workflow_directory=lease_dir,
            base_full_seat=base_full,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            model_key=model_key,
            chosen=chosen,
            assessment=assessment,
            old_profile=by_id.get(old_lease.profile_id) if old_lease else None,
            home=home,
            now=base_now,
        )
        return chosen.profile_id


def reconcile_seat_oauth_lease_after_turn(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    profile_id: str,
    model: str | None = None,
    turn_completed_at: float | None = None,
    allow_conversation_switch: bool = False,
    home: Path | None = None,
) -> str | None:
    """Refresh turn timestamp and yield at fresh boundaries (`allow_conversation_switch=True`)."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return None
    now = time.time() if turn_completed_at is None else turn_completed_at
    lease_dir = workflow_directory.expanduser().resolve()
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(model)
    pool_file = _session_harness_dir(normalized, lease_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, lease_dir, home=home, now=now)
        if not pool.enabled_profiles:
            return None
        by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
        leases = _parse_leases(payload.get("seat_leases"))
        existing = leases.get(base_full)
        current_profile = by_id.get(profile_id)
        desired, assessment, is_explicit = _desired_seat_profile(
            normalized,
            pool,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            default_model=model,
            session_dir=lease_dir,
            home=home,
            now=now,
            allow_switch=allow_conversation_switch,
        )
        loads = _weighted_profile_loads(
            normalized,
            pool,
            exclude_seat=base_full,
            exclude_session_dir=lease_dir,
            home=home,
        )
        current_assessment = (
            evaluate_profile_runway_slack(
                normalized,
                current_profile,
                model=model,
                lease=existing,
                active_seat_count=loads.get(current_profile.profile_id, 0.0),
                desktop_identity=(
                    _desktop_agy_identity_fingerprint(home=home)
                    if normalized == "antigravity"
                    else ("", "")
                ),
                home=home,
                now=now,
            )
            if current_profile is not None
            else None
        )
        preempt_warm = bool(
            current_assessment is not None
            and assessment is not None
            and _should_preempt_warm_lease(current_assessment, assessment)
        )
        should_switch = (
            desired is not None
            and desired.profile_id != profile_id
            and (
                is_explicit
                or allow_conversation_switch
                or preempt_warm
                or current_profile is None
                or current_assessment is None
                or not is_profile_quota_healthy(
                    normalized, current_profile, model=model, home=home, now=now
                )
            )
        )
        if should_switch and desired is not None:
            _commit_seat_profile_lease(
                payload,
                leases,
                normalized=normalized,
                workflow_directory=lease_dir,
                base_full_seat=base_full,
                workgroup_name=workgroup_name,
                agent_name=agent_name,
                model_key=model_key,
                chosen=desired,
                assessment=assessment,
                old_profile=current_profile,
                home=home,
                now=now,
            )
            return desired.profile_id

        if current_profile is not None:
            post_turn = (
                now
                if (current_assessment and current_assessment.crossed_long_reset_at is not None)
                else (existing.post_long_reset_turn_at if existing else None)
            )
            leases[base_full] = _SeatProfileLease(
                profile_id=current_profile.profile_id,
                model_key=model_key,
                pinned_at=existing.pinned_at if existing else now,
                fingerprint=current_profile.fingerprint,
                organization_id=current_profile.organization_id,
                lease_state="active" if current_assessment is not None else "quota_exhausted",
                anchor_long_reset_at=(
                    current_assessment.long_resets_at
                    if current_assessment
                    else (existing.anchor_long_reset_at if existing else None)
                ),
                anchor_short_reset_at=(
                    current_assessment.short_resets_at
                    if current_assessment
                    else (existing.anchor_short_reset_at if existing else None)
                ),
                post_long_reset_turn_at=post_turn,
                last_turn_at=now,
            )
            _write_leases(payload, leases)
            _sync_seat_occupancy(
                normalized,
                session_dir=lease_dir,
                base_full_seat=base_full,
                workgroup_name=workgroup_name,
                agent_name=agent_name,
                profile=current_profile if current_assessment is not None else None,
                model_key=model_key,
                home=home,
                now=now,
            )
        return None


def failover_member_oauth_profile(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    exhausted_profile_id: str,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> SavedAccountProfile | None:
    """Failover to next healthy account (scrubbing cross-org signatures) or mark `quota_exhausted`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return None
    base_now = time.time() if now is None else now
    lease_dir = workflow_directory.expanduser().resolve()
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(model)
    pool_file = _session_harness_dir(normalized, lease_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, lease_dir, home=home, now=base_now)
        by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
        old_profile = by_id.get(exhausted_profile_id)
        chosen, assessment, _ = _desired_seat_profile(
            normalized,
            pool,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            default_model=model,
            session_dir=lease_dir,
            home=home,
            now=base_now,
            exclude_ids={exhausted_profile_id},
            allow_switch=True,
        )
        leases = _parse_leases(payload.get("seat_leases"))
        if chosen is None:
            previous = leases.get(base_full)
            _mark_seat_quota_exhausted(
                payload,
                leases,
                normalized=normalized,
                session_dir=lease_dir,
                base_full_seat=base_full,
                workgroup_name=workgroup_name,
                agent_name=agent_name,
                model_key=model_key,
                lease_to_persist=_SeatProfileLease(
                    profile_id=exhausted_profile_id,
                    model_key=model_key,
                    pinned_at=previous.pinned_at if previous else base_now,
                    fingerprint=old_profile.fingerprint if old_profile else "",
                    organization_id=old_profile.organization_id if old_profile else "",
                    lease_state="quota_exhausted",
                ),
                home=home,
                now=base_now,
            )
            return None

        _commit_seat_profile_lease(
            payload,
            leases,
            normalized=normalized,
            workflow_directory=lease_dir,
            base_full_seat=base_full,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            model_key=model_key,
            chosen=chosen,
            assessment=assessment,
            old_profile=old_profile,
            home=home,
            now=base_now,
        )
        return chosen


def needs_post_ignition_quota_refresh(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    profile_id: str,
    model: str | None = None,
    turn_completed_at: float | None = None,
    home: Path | None = None,
) -> bool:
    normalized = normalize_budget_harness_key(harness_key)
    if (
        normalized not in ISOLATED_PROFILE_HARNESSES
        or not quota_window_policy_for_harness(normalized).lazy_countdown_ignition
    ):
        return False
    now = time.time() if turn_completed_at is None else turn_completed_at
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=now)
    profile = next((item for item in pool.enabled_profiles if item.profile_id == profile_id), None)
    if profile is None:
        return False
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    assessment = evaluate_profile_runway_slack(
        normalized, profile, model=model, lease=pool.seat_leases.get(base_full), home=home, now=now
    )
    if assessment is None:
        return False
    return bool(
        assessment.needs_long_ignition
        or (
            assessment.snapshot_checked_at is not None
            and now - assessment.snapshot_checked_at > _POST_IGNITION_GRACE_SECONDS
            and assessment.needs_urgent_short_ignition
        )
    )


def select_ephemeral_session_oauth_profile(
    harness_key: str,
    candidate_paths: Iterable[Path | None],
    *,
    shard_seed: str,
    default_model: str | None = None,
    exclude_profile_ids: Collection[str] = (),
    allow_unassessed_fallback: bool = True,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[str, Path | None]:
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    session_dir = infer_enclosing_session_dir(candidate_paths)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ("default", session_dir)
    pool = describe_session_oauth_pool(normalized, session_dir, home=home, now=base_now)
    excluded = set(exclude_profile_ids)
    candidates = [
        profile for profile in pool.enabled_profiles if profile.profile_id not in excluded
    ]
    if not candidates:
        fallback = (
            SIGNED_OUT_PROFILE_ID
            if pool.restrict_profiles
            else active_account_profile_id(normalized, home=home)
        )
        return (fallback, session_dir)
    ranked = _rank_candidates(
        normalized,
        candidates,
        model=default_model,
        loads=_weighted_profile_loads(normalized, pool, home=home),
        lease=None,
        slot_hash=zlib.crc32(shard_seed.encode()),
        home=home,
        now=base_now,
    )
    if ranked:
        return (ranked[0].profile.profile_id, session_dir)
    if allow_unassessed_fallback:
        return (
            candidates[zlib.crc32(shard_seed.encode()) % len(candidates)].profile_id,
            session_dir,
        )
    return ("", session_dir)


# -------------------------------------------------------------------------
# Session OAuth pool mutation & CLI spec parsing
# -------------------------------------------------------------------------


def _configure_session_oauth_profiles(
    harness_key: str,
    session_directory: Path,
    *,
    enabled_profile_ids: Sequence[str] | None = None,
    assignments: Mapping[str, str] | None = None,
    preserve_healthy_leases: bool = True,
    defer_lease_rebind_seats: Collection[str] = (),
    sync_coupled_sessions: bool = True,
    home: Path | None = None,
) -> _SessionOAuthPoolSnapshot:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return describe_session_oauth_pool(normalized, session_directory, home=home)
    enclosing_dir = _enclosing_session_dir(session_directory)
    owning_dir = (
        _owning_session_dir(normalized, session_directory)
        if (enabled_profile_ids is not None and sync_coupled_sessions)
        else enclosing_dir
    )
    saved = list_account_profiles(normalized, home=home)
    by_id = {profile.profile_id: profile for profile in saved}
    now = time.time()
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    def _clean_assignments(raw_assignments: Mapping[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for raw_key, raw_value in raw_assignments.items():
            if (clean_key := raw_key.strip().lower()) and (
                matched := _match_profile(saved, raw_value)
            ):
                cleaned[clean_key] = matched.profile_id
        return cleaned

    with mutate_locked_private_json(pool_file) as payload:
        if enabled_profile_ids is not None:
            resolved = [
                matched.profile_id
                for token in enabled_profile_ids
                if (matched := _match_profile(saved, token))
            ]
            payload["enabled_profiles"] = list(dict.fromkeys(resolved))
            payload["pool_configured_at"] = now
        if assignments is not None and enclosing_dir == owning_dir:
            cleaned_assignments = _clean_assignments(assignments)
            if cleaned_assignments:
                payload["assignments"] = cleaned_assignments
            else:
                payload.pop("assignments", None)
        allowed = set(_parse_str_list(payload.get("enabled_profiles")) or list(by_id))
        leases = _parse_leases(payload.get("seat_leases"))
        deferred = set(defer_lease_rebind_seats)
        for seat, lease in list(leases.items()):
            if seat in deferred:
                continue
            if lease.profile_id not in allowed or (
                not preserve_healthy_leases and lease.profile_id not in by_id
            ):
                leases.pop(seat, None)
        _write_leases(payload, leases)
        payload["updated_at"] = now

    if assignments is not None and enclosing_dir != owning_dir:
        local_pool_file = (
            _session_harness_dir(normalized, enclosing_dir) / _SESSION_OAUTH_PROFILES_FILENAME
        )
        with mutate_locked_private_json(local_pool_file) as local_payload:
            cleaned_assignments = _clean_assignments(assignments)
            if cleaned_assignments:
                local_payload["assignments"] = cleaned_assignments
            else:
                local_payload.pop("assignments", None)
            local_payload["updated_at"] = now

    if sync_coupled_sessions and enabled_profile_ids is not None:
        final_ids = _parse_str_list((read_json_object(pool_file) or {}).get("enabled_profiles"))
        for sibling_dir in _coupled_session_dirs(owning_dir):
            if sibling_dir != owning_dir and final_ids is not None:
                sibling_file = (
                    _session_harness_dir(normalized, sibling_dir) / _SESSION_OAUTH_PROFILES_FILENAME
                )
                with (
                    suppress(OSError, TimeoutError),
                    mutate_locked_private_json(sibling_file) as sibling_payload,
                ):
                    sibling_payload["enabled_profiles"] = list(final_ids)
                    sibling_payload["pool_configured_at"] = now
                    sibling_allowed = set(final_ids)
                    sibling_leases = _parse_leases(sibling_payload.get("seat_leases"))
                    for seat, lease in list(sibling_leases.items()):
                        if lease.profile_id not in sibling_allowed:
                            sibling_leases.pop(seat, None)
                    _write_leases(sibling_payload, sibling_leases)
                    sibling_payload["updated_at"] = now
    return describe_session_oauth_pool(normalized, enclosing_dir, home=home)


def _set_session_profile_enabled(
    harness_key: str,
    session_directory: Path,
    profile_id: str,
    *,
    enabled: bool,
    home: Path | None = None,
) -> _SessionOAuthPoolSnapshot:
    normalized = normalize_budget_harness_key(harness_key)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home)
    current = list(pool.configured_profile_ids)
    if enabled and profile_id not in current:
        current.append(profile_id)
    elif not enabled:
        current = [existing_id for existing_id in current if existing_id != profile_id]
        if not current:
            raise ValueError("Keep at least one account profile enabled in the session pool.")
    return _configure_session_oauth_profiles(
        normalized, session_directory, enabled_profile_ids=current, home=home
    )


def _set_session_seat_assignment(
    harness_key: str,
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    profile_id: str | None,
    default_model: str | None = None,
    defer_if_mid_conversation: bool = False,
    node_label: str | None = None,
    home: Path | None = None,
) -> tuple[_SessionOAuthPoolSnapshot, bool]:
    normalized = normalize_budget_harness_key(harness_key)
    enclosing_dir = _enclosing_session_dir(session_directory)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home)
    clean_group, clean_agent, base_agent, base_full = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    selector = (
        f"{node_label.strip().lower()}:{base_full}"
        if (node_label and node_label.strip())
        else base_full
    )
    assignments = dict(pool.assignments)
    if profile_id is None:
        scope_prefix = f"{enclosing_dir.name.lower()}:"
        exact_full = f"{clean_group}/{clean_agent}" if clean_group else clean_agent
        for candidate_key in (
            selector,
            base_full,
            exact_full,
            base_agent,
            clean_agent,
            f"{scope_prefix}{base_full}",
            f"{scope_prefix}{exact_full}",
            f"{scope_prefix}{selector}",
        ):
            assignments.pop(candidate_key, None)
    else:
        assignments[selector] = profile_id
    deferred = bool(defer_if_mid_conversation and base_full in pool.seat_leases)
    snapshot = _configure_session_oauth_profiles(
        normalized,
        enclosing_dir,
        assignments=assignments,
        defer_lease_rebind_seats=(base_full,) if deferred else (),
        sync_coupled_sessions=False,
        home=home,
    )
    if not deferred and profile_id is not None:
        bind_member_session_oauth_lease(
            normalized,
            session_directory,
            workgroup_name,
            agent_name,
            default_model=default_model,
            home=home,
        )
        snapshot = describe_session_oauth_pool(normalized, session_directory, home=home)
    return (snapshot, deferred)


def parse_cli_account_profile_specs(
    specs: Sequence[str], *, default_harness: str = "pi"
) -> dict[str, tuple[list[str], dict[str, str]]]:
    parsed: dict[str, tuple[list[str], dict[str, str]]] = {}
    default_normalized = _SPEC_HARNESS_ALIASES.get(
        default_harness.strip().lower(), normalize_budget_harness_key(default_harness)
    )
    for raw in specs:
        for chunk in re.split(r"[\s,]+", raw.strip()):
            if not chunk:
                continue
            harness, body = default_normalized, chunk
            if ":" in chunk:
                prefix, remainder = chunk.split(":", 1)
                if prefix.strip().lower() in _SPEC_HARNESS_ALIASES:
                    harness, body = _SPEC_HARNESS_ALIASES[prefix.strip().lower()], remainder.strip()
            profile_ids, assignments = parsed.setdefault(harness, ([], {}))
            if "=" in body:
                seat, profile_token = (part.strip() for part in body.split("=", 1))
                if not seat or not profile_token:
                    raise ValueError(f"Invalid --account-profile spec: {chunk!r}")
                assignments[seat.lower()] = profile_token
                if profile_token not in profile_ids:
                    profile_ids.append(profile_token)
            elif body not in profile_ids:
                profile_ids.append(body)
    return parsed


def validate_cli_account_profile_specs(
    specs: Sequence[str], *, default_harness: str = "pi", home: Path | None = None
) -> dict[str, tuple[list[str], dict[str, str]]]:
    parsed = parse_cli_account_profile_specs(specs, default_harness=default_harness)
    resolved: dict[str, tuple[list[str], dict[str, str]]] = {}
    for harness, (profile_ids, assignments) in parsed.items():
        saved = list_account_profiles(harness, home=home)
        if not saved:
            raise ValueError(f"No saved account profiles found for harness {harness!r}.")
        resolved_ids: list[str] = []
        for token in profile_ids:
            matched = _match_profile(saved, token)
            if matched is None:
                raise ValueError(f"Unknown {harness} account profile {token!r}.")
            if matched.profile_id not in resolved_ids:
                resolved_ids.append(matched.profile_id)
        resolved_assignments: dict[str, str] = {}
        for seat, token in assignments.items():
            matched = _match_profile(saved, token)
            if matched is None:
                raise ValueError(f"Unknown {harness} account profile {token!r} for seat {seat!r}.")
            resolved_assignments[seat] = matched.profile_id
        resolved[harness] = (resolved_ids, resolved_assignments)
    return resolved


def apply_cli_session_account_profiles(
    session_directory: Path,
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
    home: Path | None = None,
) -> None:
    for harness, (profile_ids, assignments) in validate_cli_account_profile_specs(
        specs, default_harness=default_harness, home=home
    ).items():
        _configure_session_oauth_profiles(
            harness,
            session_directory,
            enabled_profile_ids=profile_ids,
            assignments=assignments,
            home=home,
        )
        configure_session_oauth_mode(harness, session_directory)


def export_session_account_profile_specs(
    session_directory: Path,
    *,
    fallback_specs: Sequence[str] = (),
    include_assignments: bool = True,
    home: Path | None = None,
) -> tuple[str, ...]:
    output: list[str] = []
    for harness in _HARNESS_ORDER:
        pool = describe_session_oauth_pool(harness, session_directory, home=home)
        if not pool.restrict_profiles and (not include_assignments or not pool.assignments):
            continue
        short_name = _SHORT_HARNESS[harness]
        for profile_id in pool.configured_profile_ids:
            output.append(f"{short_name}:{profile_id}")
        if include_assignments:
            for seat, profile_id in sorted(pool.assignments.items()):
                output.append(f"{short_name}:{seat}={profile_id}")
    return tuple(output) if output else tuple(fallback_specs)


def seed_child_session_oauth_profiles(
    parent_session_directory: Path,
    child_session_directory: Path,
    *,
    fallback_specs: Sequence[str] = (),
    default_harness: str = "pi",
    home: Path | None = None,
) -> dict[str, tuple[str, ...]]:
    seeded: dict[str, tuple[str, ...]] = {}
    child_prefix = f"{child_session_directory.expanduser().resolve().name.lower()}:"
    for harness in _HARNESS_ORDER:
        parent_pool = describe_session_oauth_pool(harness, parent_session_directory, home=home)
        scoped_child_assignments = {
            stripped: profile_id
            for key, profile_id in parent_pool.assignments.items()
            if key.startswith(child_prefix) and (stripped := key.removeprefix(child_prefix).strip())
        }
        if parent_pool.restrict_profiles or scoped_child_assignments:
            _configure_session_oauth_profiles(
                harness,
                child_session_directory,
                enabled_profile_ids=(
                    parent_pool.configured_profile_ids if parent_pool.restrict_profiles else None
                ),
                assignments=scoped_child_assignments or None,
                sync_coupled_sessions=False,
                home=home,
            )
            seeded[harness] = parent_pool.configured_profile_ids
    if not seeded and fallback_specs:
        apply_cli_session_account_profiles(
            child_session_directory, fallback_specs, default_harness=default_harness, home=home
        )
        for harness in _HARNESS_ORDER:
            child_pool = describe_session_oauth_pool(harness, child_session_directory, home=home)
            if child_pool.restrict_profiles:
                seeded[harness] = child_pool.configured_profile_ids
    return seeded


# -------------------------------------------------------------------------
# Dual-layer RSI coupled session discovery & compact internal helpers
# -------------------------------------------------------------------------


def _enclosing_session_dir(session_directory: Path) -> Path:
    """Return the enclosing session root walking up `subworkflows/` without crossing outer RSI links."""
    current = session_directory.expanduser().resolve()
    for _ in range(4):
        if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            break
        current = current.parent.parent
    return current


def _owning_session_dir(normalized: str, session_directory: Path) -> Path:
    return _resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        filenames=(_SESSION_OAUTH_PROFILES_FILENAME,),
        prefer_enclosing_root=True,
    )


def _coupled_session_dirs(session_directory: Path) -> tuple[Path, ...]:
    """Return coupled outer + all managed inner RSI session dirs whether queried from outer or inner."""
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        PARENT_OUTER_SESSION_FILENAME,
        find_managed_inner_directories,
        read_parent_outer_session_dir,
    )

    root = session_directory.expanduser().resolve()
    ordered: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        resolved = path.expanduser().resolve()
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            ordered.append(resolved)

    add(root)
    for harness_dir in _candidate_session_harness_dirs("antigravity", root):
        add(harness_dir.parent.parent.parent)
    if (parent_outer := read_parent_outer_session_dir(root)) is not None:
        add(parent_outer)

    for candidate_outer in list(ordered):
        for managed_inner in find_managed_inner_directories(candidate_outer):
            add(managed_inner)
        parent_container = candidate_outer.parent
        if parent_container.is_dir():
            with suppress(OSError):
                scanned = 0
                for sibling in sorted(parent_container.iterdir()):
                    if scanned >= _MAX_SIBLING_COUPLED_SCAN:
                        break
                    if not sibling.is_dir():
                        continue
                    scanned += 1
                    pointer = (
                        sibling / WorkflowConfig.RUNTIME_DIR_NAME / PARENT_OUTER_SESSION_FILENAME
                    )
                    if (
                        pointer.is_file()
                        and read_parent_outer_session_dir(sibling) == candidate_outer
                    ):
                        add(sibling)
    return tuple(ordered)


def _locate_pool_payloads(
    normalized: str, session_directory: Path
) -> tuple[Mapping[str, object] | None, Mapping[str, object] | None, Mapping[str, object] | None]:
    candidates = _candidate_session_harness_dirs(normalized, session_directory)
    # Seat leases are strictly local to `session_directory` (`candidates[0]`) so coupled
    # outer/inner RSI sessions and subworkflows never inherit or overwrite each other's leases.
    raw_leases = (
        doc
        if candidates
        and isinstance(
            doc := read_stat_cached_json(candidates[0] / _SESSION_OAUTH_PROFILES_FILENAME),
            Mapping,
        )
        else None
    )
    # Seat assignments are strictly isolated to the enclosing session (subworkflows inherit their
    # enclosing session's pins, while coupled outer/inner RSI sessions never leak or resurrect pins).
    enclosing_harness_dir = _session_harness_dir(
        normalized, _enclosing_session_dir(session_directory)
    )
    raw_assignments = (
        enclosing_doc
        if isinstance(
            enclosing_doc := read_stat_cached_json(
                enclosing_harness_dir / _SESSION_OAUTH_PROFILES_FILENAME
            ),
            Mapping,
        )
        else None
    )
    if (
        (raw_assignments is None or "assignments" not in raw_assignments)
        and candidates
        and candidates[0] != enclosing_harness_dir
        and raw_leases is not None
        and "assignments" in raw_leases
    ):
        raw_assignments = raw_leases
    docs = [
        doc
        for harness_dir in candidates
        if isinstance(
            doc := read_stat_cached_json(harness_dir / _SESSION_OAUTH_PROFILES_FILENAME),
            Mapping,
        )
    ]
    enabled_docs = [
        (idx, doc)
        for idx, doc in enumerate(docs)
        if "enabled_profiles" in doc
    ]
    if enabled_docs:
        raw_policy = max(
            enabled_docs,
            key=lambda item: (_opt_float(item[1].get("pool_configured_at")) or 0.0, item[0]),
        )[1]
    else:
        raw_policy = docs[-1] if docs else None
    return (raw_policy, raw_assignments, raw_leases)


def _match_profile(saved: Sequence[SavedAccountProfile], token: str) -> SavedAccountProfile | None:
    needle = token.strip().lower()
    if not needle:
        return None
    for profile in saved:
        if profile.profile_id.lower() == needle or profile.label.strip().lower() == needle:
            return profile
    return next((profile for profile in saved if needle in profile.label.strip().lower()), None)


def _normalize_node_host(raw: str | None) -> str:
    token = (raw or "").strip().rsplit("@", 1)[-1].split(":", 1)[0].strip()
    return token.split(".", 1)[0] if token else ""


def _default_node_label() -> str:
    return (
        _normalize_node_host(os.environ.get("FORERSI_NODE_LABEL") or socket.gethostname())
        or "local"
    )


def _fast_stat(path: Path) -> tuple[int, int, int] | None:
    try:
        stat_result = path.stat()
        return (stat_result.st_ino, stat_result.st_mtime_ns, stat_result.st_size)
    except OSError:
        return None


def _parse_str_list(raw: object) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    return [cleaned for item in raw if isinstance(item, str) and (cleaned := item.strip())]


def _parse_str_map(raw: object) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        clean_key: clean_value
        for key, value in raw.items()
        if isinstance(key, str)
        and isinstance(value, str)
        and (clean_key := key.strip().lower())
        and (clean_value := value.strip())
    }


def _parse_leases(raw: object) -> dict[str, _SeatProfileLease]:
    leases: dict[str, _SeatProfileLease] = {}
    if not isinstance(raw, Mapping):
        return leases
    for seat, value in raw.items():
        if isinstance(seat, str) and isinstance(value, Mapping):
            with suppress(ValueError):
                lease = _SeatProfileLease.model_validate(value)
                if lease.profile_id.strip():
                    leases[seat.strip().lower()] = lease
    return leases


def _write_leases(payload: dict[str, object], leases: Mapping[str, _SeatProfileLease]) -> None:
    if not leases:
        payload.pop("seat_leases", None)
        return
    payload["seat_leases"] = {
        seat: lease.model_dump(mode="json") for seat, lease in sorted(leases.items())
    }


def _opt_float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _opt_int(value: object) -> int | None:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None
