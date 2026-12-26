# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped multi-OAuth profile pool and sticky seat-lease state machine (`0o600`).

Owns `<session>/runtime/harnesses/<agy|codex|claude|pi>/oauth_profiles.json` across all four
isolated-profile backends (`antigravity`, `codex`, `claude`, `pi`) as a strict one-way consumer
above `account_profiles` and `quota_monitor`:
- Separates `<0.05ms` stat-signature-cached read-only seat lookup
  (`resolve_member_session_oauth_profile_id`) from off-event-loop lease mutations
  (`bind_member_session_oauth_lease`, `reconcile_seat_oauth_lease_after_turn`,
  `failover_member_oauth_profile`).
- Anchors each base seat (`explorers/explorer-1` across `-2`/`-3` context rotations) to a durable
  account `fingerprint` so Desktop account changes on `default` or `active.json` deduplication
  flips never hijack or drop a leased seat.
- Preserves unbroken mid-node conversation continuity: never switches a healthy seat while an
  active conversation is persisted (`has_saved_conversation() == True`), yielding to tighter
  expiring windows only at fresh-conversation boundaries after a reset 7-day cycle starts its new
  countdown, and failing over immediately only on `429` exhaustion or expired OAuth grants.
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from forersi.agent_runtimes.account_profiles import (
    AGY_FILE_TOKEN_FILENAME,
    AGY_UNIFIED_TOKEN_FILENAME,
    ISOLATED_PROFILE_HARNESSES,
    SESSION_API_KEYS_FILENAME,
    SESSION_SINGLE_API_KEY_FILENAME,
    SIGNED_OUT_PROFILE_ID,
    SavedAccountProfile,
    active_account_profile_id,
    candidate_session_harness_dirs,
    default_harness_config_dir,
    describe_session_auth,
    deterministic_member_slot_index,
    infer_enclosing_session_dir,
    isolated_profiles_directory,
    list_account_profiles,
    match_seat_assignment,
    models_match_quota_key,
    mutate_locked_private_json,
    normalize_member_base_seat,
    pi_profile_model_tier,
    read_cached_private_json,
    resolve_host_home,
    resolve_owning_pool_session_dir,
    session_harness_dir,
    state_root_for_home,
)
from forersi.agent_runtimes.account_profiles.quota_state import normalize_quota_model_key
from forersi.agent_runtimes.quota_monitor import (
    ProfileRunwayAssessment,
    evaluate_profile_runway_slack,
    is_profile_quota_healthy,
)
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

__all__ = [
    "SeatProfileLease",
    "SessionOAuthPoolSnapshot",
    "apply_cli_session_account_profiles",
    "bind_member_session_oauth_lease",
    "describe_session_oauth_pool",
    "export_session_account_profile_specs",
    "failover_member_oauth_profile",
    "has_healthy_session_oauth_profile",
    "list_session_enabled_profiles",
    "needs_post_ignition_quota_refresh",
    "ordered_session_oauth_profiles_for_auth",
    "parse_cli_account_profile_specs",
    "probe_session_oauth_pool_login",
    "reconcile_seat_oauth_lease_after_turn",
    "resolve_member_session_oauth_profile_id",
    "seed_child_session_oauth_profiles",
    "select_ephemeral_session_oauth_profile",
    "set_session_profile_enabled",
    "validate_cli_account_profile_specs",
]

_SESSION_OAUTH_PROFILES_FILENAME = "oauth_profiles.json"
_POST_RESET_YIELD_SLACK_GAP_SECONDS = 21_600.0
_TIGHTENING_MULTI_BUCKET_SLACK_SECONDS = 86_400.0
_CONCURRENT_SLACK_BAND_SECONDS = 18_000.0
# Expand beyond the 5h concurrent frontier to profiles within 48h slack only when every frontier
# profile already carries `>= _MAX_PREFERRED_SEATS_PER_PROFILE` active seats.
_OVERFLOW_SLACK_WINDOW_SECONDS = 172_800.0
_MAX_PREFERRED_SEATS_PER_PROFILE = 3
_SEAT_RESOLUTION_CACHE_TTL_SECONDS = 5.0
_MAX_SEAT_RESOLUTION_CACHE_ENTRIES = 512
_UNPIN_ASSIGNMENT_TOKENS: frozenset[str] = frozenset({"all", "*", "-", "none"})
_HARNESS_SPEC_ALIASES: frozenset[str] = frozenset(
    {"agy", "antigravity", "codex", "claude", "claude_code", "pi"}
)

_SEAT_RESOLUTION_CACHE_LOCK = threading.Lock()
_SEAT_RESOLUTION_CACHE: OrderedDict[
    tuple[str, Path, str, str, Path | None],
    tuple[tuple[object, ...], float, str],
] = OrderedDict()
_SEAT_WATCH_PATHS_CACHE: OrderedDict[
    tuple[str, Path, Path | None],
    tuple[str, ...],
] = OrderedDict()


@dataclass(frozen=True, slots=True)
class SeatProfileLease:
    """Persisted sticky binding from a base member seat (`explorers/explorer-1`) to an account."""

    profile_id: str
    model_key: str
    pinned_at: float
    fingerprint: str = ""
    anchor_long_reset_at: int | None = None
    anchor_short_reset_at: int | None = None
    post_long_reset_turn_at: float | None = None
    last_turn_at: float | None = None


@dataclass(frozen=True, slots=True)
class SessionOAuthPoolSnapshot:
    """Resolved per-session enabled OAuth profile pool, explicit assignments, and seat leases."""

    harness: str
    restrict_profiles: bool
    configured_profile_ids: tuple[str, ...]
    enabled_profiles: tuple[SavedAccountProfile, ...]
    assignments: dict[str, str]
    seat_leases: dict[str, SeatProfileLease]
    updated_at: float
    pool_configured_at: float = 0.0


# -------------------------------------------------------------------------
# Pure read-only pool inspection, login ordering, and O(1) seat resolution
# -------------------------------------------------------------------------


def describe_session_oauth_pool(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> SessionOAuthPoolSnapshot:
    """Return the stat-cached `SessionOAuthPoolSnapshot` for `(harness_key, session_directory)`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return SessionOAuthPoolSnapshot(normalized, False, (), (), {}, {}, 0.0, 0.0)
    all_profiles = list_account_profiles(normalized, home=home, now=now)
    policy_data, lease_data = _locate_policy_and_lease_pool_payloads(normalized, session_directory)
    if not policy_data and not lease_data:
        return SessionOAuthPoolSnapshot(normalized, False, (), all_profiles, {}, {}, 0.0, 0.0)

    restrict, configured_ids = _parse_enabled_profiles_field(policy_data.get("enabled_profiles"))
    assignments = _parse_assignments_field(policy_data.get("assignments"))
    seat_leases = _parse_seat_leases_field(lease_data.get("seat_leases"))
    updated_at = max(
        _opt_float(policy_data.get("updated_at")) or 0.0,
        _opt_float(lease_data.get("updated_at")) or 0.0,
    )
    pool_configured_at = _opt_float(policy_data.get("pool_configured_at")) or 0.0

    if restrict:
        enabled_list: list[SavedAccountProfile] = []
        seen_ids: set[str] = set()
        for token in configured_ids:
            matched = _match_saved_profile(all_profiles, token)
            if matched is not None and matched.profile_id not in seen_ids:
                seen_ids.add(matched.profile_id)
                enabled_list.append(matched)
        enabled_profiles = tuple(enabled_list)
    else:
        enabled_profiles = all_profiles

    return SessionOAuthPoolSnapshot(
        harness=normalized,
        restrict_profiles=restrict,
        configured_profile_ids=configured_ids,
        enabled_profiles=enabled_profiles,
        assignments=assignments,
        seat_leases=seat_leases,
        updated_at=updated_at,
        pool_configured_at=pool_configured_at,
    )


def list_session_enabled_profiles(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[SavedAccountProfile, ...]:
    """Return all signed-in `SavedAccountProfile`s enabled for `(harness_key, session_directory)`."""
    return describe_session_oauth_pool(
        harness_key,
        session_directory,
        home=home,
        now=now,
    ).enabled_profiles


def has_healthy_session_oauth_profile(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    """Return whether at least one enabled profile in `session_directory`'s pool is healthy for `model`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return False
    base_now = time.time() if now is None else now
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=base_now)
    return any(
        is_profile_quota_healthy(
            normalized,
            candidate,
            model=model,
            home=home,
            now=base_now,
        )
        for candidate in pool.enabled_profiles
    )


def ordered_session_oauth_profiles_for_auth(
    harness_key: str,
    session_directory: Path | None,
    *,
    model: str | None = None,
    home: Path | None = None,
) -> tuple[tuple[SavedAccountProfile, ...], bool]:
    """Return `(ordered_enabled_profiles, restrict_profiles)` ranked for startup auth probing."""
    normalized = normalize_budget_harness_key(harness_key)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home)
    if not pool.enabled_profiles:
        return ((), pool.restrict_profiles)
    ordered = tuple(
        sorted(
            pool.enabled_profiles,
            key=lambda prof: (
                any(models_match_quota_key(model, k) for k, _ in prof.exhausted_models),
                (tier := pi_profile_model_tier(prof, model) if normalized == "pi" else 0) is None,
                tier if tier is not None else 99,
                not prof.is_active,
                prof.profile_id,
            ),
        )
    )
    return (ordered, pool.restrict_profiles)


async def probe_session_oauth_pool_login(
    harness_key: str,
    session_directory: Path | None,
    *,
    model: str | None,
    probe_profile: Callable[[str | None], Awaitable[bool]],
) -> bool:
    """Probe session-enabled OAuth profiles in priority order without mutating global `active.json`."""
    ordered, restricted = await asyncio.to_thread(
        ordered_session_oauth_profiles_for_auth,
        harness_key,
        session_directory,
        model=model,
    )
    if ordered:
        for candidate in ordered:
            if await probe_profile(candidate.profile_id):
                return True
        return False
    if restricted:
        return False
    return await probe_profile(None)


def resolve_member_session_oauth_profile_id(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str:
    """Pure read-only `<0.05ms` `O(1)` stat-signature-cached lookup of one member seat's `profile_id`.

    Called on the `asyncio` event loop (`AgentRuntime.is_healthy`, `current_credential_stamp`,
    `member_state_snapshot`) and by scheduler health checks. Never acquires file locks, spawns
    subprocesses, scans `PATH`, or writes files; invalidates automatically on any `stat` change to
    `oauth_profiles.json`, `api_keys.json`, `active.json`, `quota_state.json`, `profiles/`, or
    `subscription_quota/`.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    if workflow_directory is None:
        return active_account_profile_id(normalized, home=home)

    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = normalize_quota_model_key(default_model)
    cache_key = (
        normalized,
        workflow_directory,
        base_full_seat,
        model_key,
        home,
    )
    base_now = time.time() if now is None else now
    signature = (
        _build_seat_resolution_signature(normalized, workflow_directory, home=home)
        if now is None
        else ()
    )
    if now is None:
        with _SEAT_RESOLUTION_CACHE_LOCK:
            cached = _SEAT_RESOLUTION_CACHE.get(cache_key)
            if (
                cached is not None
                and cached[0] == signature
                and 0.0 <= (base_now - cached[1]) < _SEAT_RESOLUTION_CACHE_TTL_SECONDS
            ):
                _SEAT_RESOLUTION_CACHE.move_to_end(cache_key)
                return cached[2]

    if (
        describe_session_auth(normalized, workflow_directory, default_model=default_model).mode
        == "api_key"
    ):
        resolved_id = active_account_profile_id(normalized, home=home)
    else:
        pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
        if not pool.enabled_profiles:
            resolved_id = (
                SIGNED_OUT_PROFILE_ID
                if pool.restrict_profiles
                else active_account_profile_id(normalized, home=home)
            )
        else:
            assessed, fallback_id = _evaluate_desired_seat_profile(
                normalized,
                pool=pool,
                workgroup_name=workgroup_name,
                agent_name=agent_name,
                model=default_model,
                allow_idle_ignition=False,
                home=home,
                now=base_now,
            )
            resolved_id = assessed.profile.profile_id if assessed is not None else fallback_id

    if now is None:
        with _SEAT_RESOLUTION_CACHE_LOCK:
            _SEAT_RESOLUTION_CACHE[cache_key] = (signature, base_now, resolved_id)
            _SEAT_RESOLUTION_CACHE.move_to_end(cache_key)
            while len(_SEAT_RESOLUTION_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
                _SEAT_RESOLUTION_CACHE.popitem(last=False)
    return resolved_id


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
    """Return `True` when `profile_id` just completed its first turn after crossing a weekly reset."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return False
    base_now = time.time() if turn_completed_at is None else turn_completed_at
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    if len(pool.enabled_profiles) < 2:
        return False
    current_profile = next((p for p in pool.enabled_profiles if p.profile_id == profile_id), None)
    if current_profile is None:
        return False
    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    prior_lease = pool.seat_leases.get(base_full_seat)
    lease_for_current = (
        replace(prior_lease, profile_id=current_profile.profile_id)
        if (
            prior_lease is not None
            and _resolve_leased_profile(pool.enabled_profiles, prior_lease) == current_profile
        )
        else None
    )
    assessed = evaluate_profile_runway_slack(
        normalized,
        current_profile,
        model=model,
        lease=lease_for_current,
        home=home,
        now=base_now,
    )
    if assessed is None or assessed.crossed_long_reset_at is None:
        return False
    prior_post = (
        lease_for_current.post_long_reset_turn_at if lease_for_current is not None else None
    )
    if prior_post is not None and prior_post >= assessed.crossed_long_reset_at:
        return False
    return assessed.snapshot_checked_at is None or assessed.snapshot_checked_at < base_now


def select_ephemeral_session_oauth_profile(
    harness_key: str,
    candidate_paths: Iterable[Path | None],
    *,
    shard_seed: str,
    default_model: str | None = None,
    exclude_profile_ids: Collection[str] = (),
    home: Path | None = None,
    now: float | None = None,
) -> tuple[str, Path | None]:
    """Select a healthy session-enabled `profile_id` for a stateless ephemeral subagent call."""
    normalized = normalize_budget_harness_key(harness_key)
    session_dir = infer_enclosing_session_dir(candidate_paths)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ("default", session_dir)
    base_now = time.time() if now is None else now
    excluded = {pid.strip() for pid in exclude_profile_ids if pid and pid.strip()}
    pool = describe_session_oauth_pool(normalized, session_dir, home=home, now=base_now)
    candidates = (
        pool.enabled_profiles
        if session_dir is not None
        else list_account_profiles(normalized, home=home, now=base_now)
    )
    seat_counts = _count_leased_seats_by_profile(pool.seat_leases, candidates)
    assessments = [
        assessed
        for profile in candidates
        if profile.profile_id not in excluded
        and (
            assessed := evaluate_profile_runway_slack(
                normalized,
                profile,
                model=default_model,
                active_seat_count=seat_counts.get(profile.profile_id, 0),
                home=home,
                now=base_now,
            )
        )
        is not None
    ]
    if not assessments:
        fallback = (
            SIGNED_OUT_PROFILE_ID
            if (session_dir is not None and pool.restrict_profiles)
            else active_account_profile_id(normalized, home=home)
        )
        return (fallback, session_dir)
    frontier = _select_concurrent_frontier(assessments, allow_idle_ignition=True)
    idx = zlib.crc32(shard_seed.encode()) % len(frontier)
    return (frontier[idx].profile.profile_id, session_dir)


# -------------------------------------------------------------------------
# Off-event-loop seat lease binding, turn reconciliation, failover, and CLI config
# -------------------------------------------------------------------------


def bind_member_session_oauth_lease(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    allow_idle_ignition: bool = False,
    home: Path | None = None,
    now: float | None = None,
) -> str:
    """Resolve and persist a member seat's `SeatProfileLease` off the event loop (`asyncio.to_thread`).

    Called by `AgentRuntime._prepare_member_oauth_lease_and_quotas` during member startup or dormant
    turn wakeup (`allow_idle_ignition = not runtime.has_saved_conversation()`). Writes
    `<owning_session>/runtime/harnesses/<harness>/oauth_profiles.json` (`seat_leases`) anchored by
    durable account `fingerprint` without touching global `active.json`.

    Lease binding flow:
        check isolated harness & non-`api_key` mode
          --> load `SessionOAuthPoolSnapshot`
          --> evaluate seat target (`_evaluate_desired_seat_profile`):
                +-- explicit `assignments` match & healthy --> keep explicit profile
                +-- existing `fingerprint` lease healthy:
                |     +-- `allow_idle_ignition` & unmanned idle profile needs ignition --> claim ignition
                |     +-- `allow_idle_ignition` & another profile has `>= 6h` tighter slack --> yield cleanly
                |     +-> keep sticky leased profile (updating `profile_id` if deduplicated ID flipped)
                +-> rank concurrent frontier by tightest slack & deterministic slot hash
          --> persist `SeatProfileLease` under `mutate_locked_private_json`
          [lock timeout / I/O error] --> raises without corrupting `oauth_profiles.json`
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    if (
        workflow_directory is None
        or describe_session_auth(normalized, workflow_directory, default_model=default_model).mode
        == "api_key"
    ):
        return active_account_profile_id(normalized, home=home)

    base_now = time.time() if now is None else now
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    if not pool.enabled_profiles:
        return (
            SIGNED_OUT_PROFILE_ID
            if pool.restrict_profiles
            else active_account_profile_id(normalized, home=home)
        )

    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    existing_lease = pool.seat_leases.get(base_full_seat)
    existing_matched = (
        _resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    assessed, fallback_id = _evaluate_desired_seat_profile(
        normalized,
        pool=pool,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        model=default_model,
        allow_idle_ignition=allow_idle_ignition,
        home=home,
        now=base_now,
    )
    if assessed is None:
        return fallback_id

    chosen_profile = assessed.profile
    chosen_id = chosen_profile.profile_id
    if (
        len(pool.enabled_profiles) == 1
        and not pool.restrict_profiles
        and not pool.assignments
        and not pool.seat_leases
    ):
        return chosen_id

    if (
        existing_lease is None
        or existing_matched is None
        or existing_matched.profile_id != chosen_id
    ):
        _persist_seat_lease(
            normalized,
            workflow_directory,
            base_full_seat,
            _build_new_seat_lease(assessed, model=default_model, now=base_now),
        )
    else:
        desired_anchor_long = existing_lease.anchor_long_reset_at or (
            assessed.long_resets_at or assessed.crossed_long_reset_at
        )
        desired_anchor_short = assessed.short_resets_at or existing_lease.anchor_short_reset_at
        desired_fp = chosen_profile.fingerprint or existing_lease.fingerprint
        updated_existing = replace(
            existing_lease,
            profile_id=chosen_id,
            fingerprint=desired_fp,
            anchor_long_reset_at=desired_anchor_long,
            anchor_short_reset_at=desired_anchor_short,
        )
        if updated_existing != existing_lease:
            _persist_seat_lease(
                normalized,
                workflow_directory,
                base_full_seat,
                updated_existing,
            )
    return chosen_id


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
    """Record post-turn reset anchors off-loop and yield only when no active conversation is open.

    Called by `AgentScheduler.record_turn_quota_healthy` after a turn completes (`asyncio.to_thread`)
    with `allow_conversation_switch = not runtime.has_saved_conversation()`. Updates
    `anchor_long_reset_at` and `post_long_reset_turn_at` on `SeatProfileLease`; yields immediately
    only when `allow_conversation_switch=True`, and otherwise defers yielding until the seat's next
    fresh-conversation boundary (`bind_member_session_oauth_lease(..., allow_idle_ignition=True)`)
    so mid-node `agy` local conversation DBs and cloud prompt KV caches are never broken mid-stream.

    Post-turn reconciliation flow:
        locate `current_profile` & prior `SeatProfileLease` (matched by `fingerprint`)
          --> detect crossed weekly reset (`base_now >= anchor_long` or `live_long_reset` jumped)
          --> build `updated_current_lease` with `post_long_reset_turn_at` & `fingerprint`
          +-- explicit `pool.assignments` pin OR `!crossed_long_reset` OR `!allow_conversation_switch`
          |     --> persist `updated_current_lease` (defers yield to next fresh conversation) --> `None`
          +-> `crossed_long_reset` & `allow_conversation_switch`:
                +-- candidate with `>= 6h` tighter slack exists --> persist candidate lease --> `target_id`
                +-> no tighter candidate --> persist `updated_current_lease` --> `None`
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or workflow_directory is None:
        return None
    if describe_session_auth(normalized, workflow_directory, default_model=model).mode == "api_key":
        return None

    base_now = time.time() if turn_completed_at is None else turn_completed_at
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    if len(pool.enabled_profiles) < 2:
        return None

    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    enabled_by_id = {p.profile_id: p for p in pool.enabled_profiles}
    current_profile = enabled_by_id.get(profile_id)
    if current_profile is None:
        return None

    prior_lease = pool.seat_leases.get(base_full_seat)
    same_account_prior = (
        prior_lease is not None
        and _resolve_leased_profile(pool.enabled_profiles, prior_lease) == current_profile
    )
    effective_prior = (
        replace(prior_lease, profile_id=profile_id)
        if (same_account_prior and prior_lease is not None)
        else None
    )
    pre_assessed = evaluate_profile_runway_slack(
        normalized,
        current_profile,
        model=model,
        lease=effective_prior,
        home=home,
        now=base_now,
    )
    live_long_reset = pre_assessed.long_resets_at if pre_assessed is not None else None
    live_short_reset = pre_assessed.short_resets_at if pre_assessed is not None else None

    anchor_long = effective_prior.anchor_long_reset_at if effective_prior is not None else None
    if (
        anchor_long is None
        and pre_assessed is not None
        and pre_assessed.crossed_long_reset_at is not None
    ):
        anchor_long = pre_assessed.crossed_long_reset_at

    anchor_short = effective_prior.anchor_short_reset_at if effective_prior is not None else None
    post_reset_turn = (
        effective_prior.post_long_reset_turn_at if effective_prior is not None else None
    )

    crossed_long_reset = False
    if anchor_long is not None and base_now >= anchor_long:
        crossed_long_reset = True
        if post_reset_turn is None or post_reset_turn < anchor_long:
            post_reset_turn = base_now
        if live_long_reset is not None and live_long_reset > base_now:
            anchor_long = live_long_reset
    elif (
        anchor_long is not None
        and live_long_reset is not None
        and live_long_reset > anchor_long + 86_400
    ):
        crossed_long_reset = True
        post_reset_turn = base_now
        anchor_long = live_long_reset
    elif anchor_long is None and live_long_reset is not None and live_long_reset > base_now:
        anchor_long = live_long_reset

    if live_short_reset is not None and (
        (anchor_short is None and live_short_reset > base_now)
        or (anchor_short is not None and live_short_reset > anchor_short)
    ):
        anchor_short = live_short_reset

    updated_current_lease = SeatProfileLease(
        profile_id=profile_id,
        model_key=normalize_quota_model_key(model),
        pinned_at=effective_prior.pinned_at if effective_prior is not None else base_now,
        fingerprint=current_profile.fingerprint
        or (effective_prior.fingerprint if effective_prior is not None else ""),
        anchor_long_reset_at=anchor_long,
        anchor_short_reset_at=anchor_short,
        post_long_reset_turn_at=post_reset_turn,
        last_turn_at=base_now,
    )

    explicit_target = _resolve_explicit_seat_profile(
        pool,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    if (
        not allow_conversation_switch
        or not crossed_long_reset
        or (explicit_target is not None and explicit_target.profile_id == profile_id)
    ):
        _persist_seat_lease(normalized, workflow_directory, base_full_seat, updated_current_lease)
        return None

    current_assessed = evaluate_profile_runway_slack(
        normalized,
        current_profile,
        model=model,
        lease=updated_current_lease,
        home=home,
        now=base_now,
    )
    if current_assessed is not None and current_assessed.slack_seconds is not None:
        yield_target = _find_tighter_yield_candidate(
            normalized,
            pool=pool,
            current_profile_id=profile_id,
            current_slack_seconds=current_assessed.slack_seconds,
            base_full_seat=base_full_seat,
            model=model,
            home=home,
            now=base_now,
        )
        if yield_target is not None:
            _persist_seat_lease(
                normalized,
                workflow_directory,
                base_full_seat,
                _build_new_seat_lease(yield_target, model=model, now=base_now),
            )
            return yield_target.profile.profile_id

    _persist_seat_lease(normalized, workflow_directory, base_full_seat, updated_current_lease)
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
    """Fail over only seats affected by `exhausted_profile_id` onto the next best session profile.

    Called off-loop (`asyncio.to_thread`) by `AgentScheduler.report_quota_exhausted` and
    `BaseAgent` auth-fault recovery. Leaves global `active.json` and healthy sibling seats on other
    accounts (or unaffected model buckets on the same account) untouched.

    Seat failover flow:
        select healthy replacement profile for `base_full_seat` excluding `exhausted_profile_id`
          +-- none available --> return `None` (caller shifts role models or pauses on quota)
          +-> lock `oauth_profiles.json` (`mutate_locked_private_json`):
                rebind `base_full_seat` --> inspect sibling leases sharing exhausted account
                  +-- sibling's `model_key` still healthy on `exhausted_obj` --> leave sibling in place
                  +-> sibling's `model_key` also depleted --> migrate sibling to least-loaded healthy profile
                write `seat_leases` & `updated_at` (leaving `pool_configured_at` unchanged)
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return None
    base_now = time.time() if now is None else now

    if workflow_directory is None:
        for candidate in list_account_profiles(normalized, home=home, now=base_now):
            if candidate.profile_id == exhausted_profile_id:
                continue
            if is_profile_quota_healthy(
                normalized, candidate, model=model, home=home, now=base_now
            ):
                return candidate
        return None

    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    exhausted_obj = next(
        (p for p in pool.enabled_profiles if p.profile_id == exhausted_profile_id),
        None,
    )
    exhausted_fp = exhausted_obj.fingerprint if exhausted_obj is not None else ""
    clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    primary_chosen = _select_best_profile_for_seat(
        normalized,
        pool=pool,
        clean_group=clean_group,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
        model=model,
        exclude_profile_ids={exhausted_profile_id},
        allow_idle_ignition=True,
        home=home,
        now=base_now,
    )
    if primary_chosen is None:
        return None

    target_session = _enclosing_subworkflow_root_dir(workflow_directory)
    pool_file = session_harness_dir(normalized, target_session) / _SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        raw_leases = _parse_seat_leases_field(payload.get("seat_leases"))
        raw_leases[base_full_seat] = _build_new_seat_lease(
            primary_chosen,
            model=model,
            now=base_now,
        )
        refreshed_pool = replace(pool, seat_leases=dict(raw_leases), updated_at=base_now)
        for sibling_seat, sibling_lease in list(raw_leases.items()):
            if sibling_seat == base_full_seat:
                continue
            same_exhausted = sibling_lease.profile_id == exhausted_profile_id or (
                bool(exhausted_fp) and sibling_lease.fingerprint == exhausted_fp
            )
            if not same_exhausted:
                continue
            sibling_model = None if sibling_lease.model_key == "*" else sibling_lease.model_key
            if exhausted_obj is not None and is_profile_quota_healthy(
                normalized,
                exhausted_obj,
                model=sibling_model,
                home=home,
                now=base_now,
            ):
                continue
            sib_wg, _, sib_ag = sibling_seat.partition("/")
            if not sib_ag:
                sib_wg, sib_ag = "", sibling_seat
            sib_chosen = _select_best_profile_for_seat(
                normalized,
                pool=refreshed_pool,
                clean_group=sib_wg,
                base_agent=sib_ag,
                base_full_seat=sibling_seat,
                model=sibling_model,
                exclude_profile_ids={exhausted_profile_id},
                allow_idle_ignition=True,
                home=home,
                now=base_now,
            )
            if sib_chosen is not None:
                raw_leases[sibling_seat] = _build_new_seat_lease(
                    sib_chosen,
                    model=sibling_model,
                    now=base_now,
                )
                refreshed_pool = replace(refreshed_pool, seat_leases=dict(raw_leases))
        payload["seat_leases"] = _serialize_seat_leases(raw_leases)
        payload["updated_at"] = base_now
    _invalidate_seat_resolution_cache()
    return primary_chosen.profile


def _configure_session_oauth_profiles(
    harness_key: str,
    session_directory: Path,
    *,
    enabled_profile_ids: Sequence[str] | None = None,
    assignments: Mapping[str, str] | None = None,
    preserve_healthy_leases: bool = True,
    home: Path | None = None,
) -> SessionOAuthPoolSnapshot:
    """Configure enabled OAuth `profile_id` subset and/or seat `assignments` for `session_directory`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated OAuth account profiles.")
    target_session = _enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    pool_file = session_harness_dir(normalized, target_session) / _SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        if enabled_profile_ids is not None:
            cleaned_ids: list[str] = []
            for raw_tok in enabled_profile_ids:
                if not isinstance(raw_tok, str) or not raw_tok.strip():
                    continue
                tok = raw_tok.strip()
                if tok.lower() in ("all", "*"):
                    cleaned_ids = ["all"]
                    break
                matched = _match_saved_profile(all_saved, tok)
                canonical = matched.profile_id if matched is not None else tok
                if canonical not in cleaned_ids:
                    cleaned_ids.append(canonical)
            if cleaned_ids == ["all"]:
                payload.pop("enabled_profiles", None)
            else:
                payload["enabled_profiles"] = cleaned_ids

        if assignments is not None:
            cleaned_assign: dict[str, str] = {}
            for raw_seat, raw_target in assignments.items():
                seat_key = str(raw_seat).strip().lower()
                target_tok = str(raw_target).strip()
                if not seat_key or not target_tok or target_tok.lower() in _UNPIN_ASSIGNMENT_TOKENS:
                    continue
                matched = _match_saved_profile(all_saved, target_tok)
                cleaned_assign[seat_key] = matched.profile_id if matched is not None else target_tok
            if cleaned_assign:
                payload["assignments"] = cleaned_assign
            else:
                payload.pop("assignments", None)

        raw_leases = _parse_seat_leases_field(payload.get("seat_leases"))
        if not preserve_healthy_leases:
            raw_leases.clear()
        elif isinstance(payload.get("enabled_profiles"), list):
            allowed_tokens = {
                str(x).strip().lower() for x in cast(list[object], payload["enabled_profiles"])
            }
            allowed_profiles = [
                p
                for p in all_saved
                if p.profile_id.lower() in allowed_tokens
                or p.label.strip().lower() in allowed_tokens
            ]
            for seat_key, lease in list(raw_leases.items()):
                if _resolve_leased_profile(allowed_profiles, lease) is None:
                    raw_leases.pop(seat_key, None)
        if raw_leases:
            payload["seat_leases"] = _serialize_seat_leases(raw_leases)
        else:
            payload.pop("seat_leases", None)
        payload["pool_configured_at"] = base_now
        payload["updated_at"] = base_now
    _invalidate_seat_resolution_cache()
    return describe_session_oauth_pool(normalized, target_session, home=home, now=base_now)


def set_session_profile_enabled(
    harness_key: str,
    session_directory: Path,
    profile_id: str,
    *,
    enabled: bool,
    home: Path | None = None,
) -> SessionOAuthPoolSnapshot:
    """Toggle one saved `profile_id` in or out of `session_directory`'s concurrent OAuth pool."""
    normalized = normalize_budget_harness_key(harness_key)
    owning_session = resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        filenames=(_SESSION_OAUTH_PROFILES_FILENAME,),
        prefer_enclosing_root=True,
    )
    clean_target = profile_id.strip()
    all_ids = [p.profile_id for p in list_account_profiles(normalized, home=home)]
    current = describe_session_oauth_pool(normalized, owning_session, home=home)
    active_ids = [p.profile_id for p in current.enabled_profiles]

    if enabled:
        if clean_target not in active_ids:
            active_ids.append(clean_target)
    else:
        active_ids = [pid for pid in active_ids if pid != clean_target]
        if not active_ids:
            raise ValueError("Keep at least one account profile enabled in the session pool.")

    return _configure_session_oauth_profiles(
        normalized,
        owning_session,
        enabled_profile_ids=("all",)
        if (all_ids and set(active_ids) >= set(all_ids))
        else active_ids,
        preserve_healthy_leases=True,
        home=home,
    )


def parse_cli_account_profile_specs(
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
) -> dict[str, tuple[list[str], dict[str, str]]]:
    """Parse `--account-profile` tokens into `{normalized_harness: (explicit_pool_ids, assignments)}`.

    Explicit `seat=profile` bindings populate `assignments` without restricting the remaining
    session pool unless non-assignment profile IDs (such as `agy:default,acct-1`) are also listed.
    Passing `<seat>=all` or `<seat>=-` records `""` in `assignments` to clear a prior seat pin.
    """
    fallback_harness = normalize_budget_harness_key(default_harness)
    parsed: dict[str, tuple[list[str], dict[str, str]]] = {}

    for raw_entry in specs:
        for raw_spec in raw_entry.split(";"):
            token = raw_spec.strip()
            if not token:
                continue
            target_harness = fallback_harness
            body = token
            if ":" in token:
                prefix, remainder = token.split(":", 1)
                if prefix.strip().lower() in _HARNESS_SPEC_ALIASES:
                    target_harness = normalize_budget_harness_key(prefix.strip())
                    body = remainder.strip()
                else:
                    raise ValueError(
                        f"Unknown harness prefix {prefix!r} in --account-profile {raw_spec.strip()!r} "
                        "(expected agy, codex, claude, or pi)."
                    )
            if target_harness not in ISOLATED_PROFILE_HARNESSES:
                raise ValueError(
                    f"Harness {target_harness!r} does not support --account-profile isolation."
                )
            if not body:
                raise ValueError(
                    f"--account-profile {raw_spec.strip()!r} is missing a profile identifier."
                )

            enabled_ids, assignments = parsed.setdefault(target_harness, ([], {}))
            for item in (part.strip() for part in body.split(",") if part.strip()):
                if "=" in item:
                    seat_raw, prof_raw = item.split("=", 1)
                    seat_clean = seat_raw.strip().lower()
                    prof_clean = prof_raw.strip()
                    if not seat_clean or not prof_clean:
                        raise ValueError(
                            f"Invalid seat assignment {item!r} in --account-profile "
                            "(expected <seat>=<profile_id> or <seat>=all to unpin)."
                        )
                    if prof_clean.lower() in _UNPIN_ASSIGNMENT_TOKENS:
                        assignments[seat_clean] = ""
                    else:
                        assignments[seat_clean] = prof_clean
                elif item not in enabled_ids:
                    enabled_ids.append(item)

    if not parsed and any(s.strip() for s in specs):
        raise ValueError("--account-profile requires at least one valid profile identifier.")
    return parsed


def validate_cli_account_profile_specs(
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
    home: Path | None = None,
) -> dict[str, tuple[list[str], dict[str, str]]]:
    """Parse `--account-profile` specs and verify every referenced profile exists and is signed in."""
    parsed = parse_cli_account_profile_specs(specs, default_harness=default_harness)
    resolved: dict[str, tuple[list[str], dict[str, str]]] = {}
    for harness_name, (enabled_ids, assignments) in parsed.items():
        saved = list_account_profiles(harness_name, home=home)
        available_hint = (
            ", ".join(
                f"{p.profile_id} ({p.label})"
                if p.label and p.label != p.profile_id
                else p.profile_id
                for p in saved
            )
            if saved
            else "no signed-in profiles saved"
        )
        canonical_enabled: list[str] = []
        for tok in enabled_ids:
            if tok.lower() in ("all", "*"):
                if not saved:
                    raise ValueError(
                        f"No signed-in {harness_name} account profiles are available for --account-profile {tok!r}."
                    )
                canonical_enabled = ["all"]
                break
            matched = _match_saved_profile(saved, tok)
            if matched is None:
                raise ValueError(
                    f"Account profile {tok!r} was not found among signed-in {harness_name} profiles "
                    f"({available_hint})."
                )
            if matched.profile_id not in canonical_enabled:
                canonical_enabled.append(matched.profile_id)

        canonical_assignments: dict[str, str] = {}
        for seat_key, target_tok in assignments.items():
            if not target_tok:
                canonical_assignments[seat_key] = ""
                continue
            matched = _match_saved_profile(saved, target_tok)
            if matched is None:
                raise ValueError(
                    f"Account profile {target_tok!r} for seat {seat_key!r} was not found among "
                    f"signed-in {harness_name} profiles ({available_hint})."
                )
            canonical_assignments[seat_key] = matched.profile_id
            if (
                canonical_enabled
                and canonical_enabled != ["all"]
                and matched.profile_id not in canonical_enabled
            ):
                canonical_enabled.append(matched.profile_id)
        resolved[harness_name] = (canonical_enabled, canonical_assignments)
    return resolved


def apply_cli_session_account_profiles(
    session_directory: Path,
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
    home: Path | None = None,
) -> None:
    """Single CLI persistence entry applying `--account-profile` overrides into `session_directory`.

    Called solely by `sessions.host` (`run_new_workflow` and `resume_existing_workflow`) prior to
    standby/auth checks and detached host spawn. Supports unpinning individual seats (`<seat>=all`
    or `<seat>=-`) as well as resetting a harness pool and unmentioned seat pins via `<harness>:all`.
    """
    if not specs:
        return
    validated = validate_cli_account_profile_specs(
        specs,
        default_harness=default_harness,
        home=home,
    )
    for harness_name, (enabled_ids, assignments) in validated.items():
        existing = describe_session_oauth_pool(harness_name, session_directory, home=home)
        base_assignments = {} if enabled_ids == ["all"] else dict(existing.assignments)
        for seat_key, target_id in assignments.items():
            if not target_id:
                base_assignments.pop(seat_key, None)
            else:
                base_assignments[seat_key] = target_id
        _configure_session_oauth_profiles(
            harness_name,
            session_directory,
            enabled_profile_ids=enabled_ids if enabled_ids else None,
            assignments=base_assignments,
            preserve_healthy_leases=True,
            home=home,
        )


def export_session_account_profile_specs(
    session_directory: Path,
    *,
    fallback_specs: Sequence[str] = (),
    home: Path | None = None,
) -> tuple[str, ...]:
    """Export active `oauth_profiles.json` restrictions and seat pins as `--account-profile` specs."""
    exported: list[str] = []
    for harness_name in ("antigravity", "codex", "claude", "pi"):
        pool = describe_session_oauth_pool(harness_name, session_directory, home=home)
        if not pool.restrict_profiles and not pool.assignments:
            continue
        tokens: list[str] = []
        if pool.restrict_profiles:
            pool_ids = [p.profile_id for p in pool.enabled_profiles] or list(
                pool.configured_profile_ids
            )
            tokens.extend(pid for pid in pool_ids if pid and pid not in tokens)
        for seat_key, target_id in sorted(pool.assignments.items()):
            if seat_key and target_id:
                tokens.append(f"{seat_key}={target_id}")
        if tokens:
            prefix = "agy" if harness_name == "antigravity" else harness_name
            exported.append(f"{prefix}:{','.join(tokens)}")
    if exported:
        return tuple(exported)
    return tuple(spec.strip() for spec in fallback_specs if spec and spec.strip())


def seed_child_session_oauth_profiles(
    parent_session_directory: Path,
    child_session_directory: Path,
    *,
    fallback_specs: Sequence[str] = (),
    default_harness: str = "pi",
    home: Path | None = None,
) -> dict[str, tuple[str, ...]]:
    """Propagate outer `oauth_profiles.json` policy (`enabled_profiles`, `assignments`) into a managed inner session."""
    resolved_parent = _enclosing_subworkflow_root_dir(parent_session_directory)
    resolved_child = _enclosing_subworkflow_root_dir(child_session_directory)
    if resolved_parent == resolved_child:
        return {}
    seeded: dict[str, tuple[str, ...]] = {}
    any_parent_policy = False
    for harness_name in ("antigravity", "codex", "claude", "pi"):
        policy_data, _ = _locate_policy_and_lease_pool_payloads(harness_name, resolved_parent)
        if not _has_explicit_oauth_policy(policy_data):
            continue
        any_parent_policy = True
        restrict, configured_ids = _parse_enabled_profiles_field(
            policy_data.get("enabled_profiles")
        )
        assignments = _parse_assignments_field(policy_data.get("assignments"))
        configured_ts = (
            _opt_float(policy_data.get("pool_configured_at"))
            or _opt_float(policy_data.get("updated_at"))
            or time.time()
        )
        child_pool_file = (
            session_harness_dir(harness_name, resolved_child) / _SESSION_OAUTH_PROFILES_FILENAME
        )
        with mutate_locked_private_json(child_pool_file) as payload:
            existing_ts = _opt_float(payload.get("pool_configured_at")) or 0.0
            if existing_ts > configured_ts:
                continue
            if restrict:
                payload["enabled_profiles"] = list(configured_ids)
            else:
                payload.pop("enabled_profiles", None)
            if assignments:
                payload["assignments"] = dict(assignments)
            else:
                payload.pop("assignments", None)
            payload["pool_configured_at"] = configured_ts
            payload["updated_at"] = configured_ts
        seeded[harness_name] = configured_ids
    if not any_parent_policy and fallback_specs:
        apply_cli_session_account_profiles(
            resolved_child,
            fallback_specs,
            default_harness=default_harness,
            home=home,
        )
        for harness_name in ("antigravity", "codex", "claude", "pi"):
            snap = describe_session_oauth_pool(harness_name, resolved_child, home=home)
            if snap.restrict_profiles or snap.assignments:
                seeded[harness_name] = tuple(p.profile_id for p in snap.enabled_profiles)
    if seeded:
        _invalidate_seat_resolution_cache()
    return seeded


# -------------------------------------------------------------------------
# Internal stat-signature caching, ranking, and lease persistence helpers
# -------------------------------------------------------------------------


def _fast_stat_pair(raw_path: str) -> tuple[int, int]:
    try:
        st = os.stat(raw_path)
    except OSError:
        return (0, 0)
    return (st.st_mtime_ns, st.st_size)


def _watched_paths_for_seat_resolution(
    normalized: str,
    workflow_directory: Path,
    home: Path | None,
) -> tuple[str, ...]:
    """Precompute and cache resolved watch paths once per `(normalized, workflow_directory, home)`."""
    watch_key = (normalized, workflow_directory, home)
    with _SEAT_RESOLUTION_CACHE_LOCK:
        cached_paths = _SEAT_WATCH_PATHS_CACHE.get(watch_key)
        if cached_paths is not None:
            _SEAT_WATCH_PATHS_CACHE.move_to_end(watch_key)
            return cached_paths

    resolved_home = resolve_host_home(home)
    state_root = state_root_for_home(home)
    acct_root = state_root / "account_profiles" / normalized
    default_dir = default_harness_config_dir(normalized, home=home)
    default_cred = (
        (default_dir / AGY_FILE_TOKEN_FILENAME, default_dir / AGY_UNIFIED_TOKEN_FILENAME)
        if normalized == "antigravity"
        else (
            (default_dir / ".claude.json", resolved_home / ".claude.json")
            if normalized == "claude"
            else (default_dir / "auth.json",)
        )
    )
    paths: list[str] = [
        str(acct_root / "active.json"),
        str(acct_root / "quota_state.json"),
        str(isolated_profiles_directory(normalized, home=home)),
        str(state_root / "subscription_quota"),
        *(str(p) for p in default_cred),
    ]
    for h_dir in candidate_session_harness_dirs(normalized, workflow_directory):
        paths.append(str(h_dir / _SESSION_OAUTH_PROFILES_FILENAME))
        paths.append(str(h_dir / SESSION_API_KEYS_FILENAME))
        paths.append(str(h_dir / SESSION_SINGLE_API_KEY_FILENAME))
    result = tuple(paths)
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_WATCH_PATHS_CACHE[watch_key] = result
        while len(_SEAT_WATCH_PATHS_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
            _SEAT_WATCH_PATHS_CACHE.popitem(last=False)
    return result


def _build_seat_resolution_signature(
    normalized: str,
    workflow_directory: Path,
    *,
    home: Path | None,
) -> tuple[object, ...]:
    """Capture `O(1)` file/dir `stat` signature governing seat profile resolution in `<0.02ms`."""
    watched = _watched_paths_for_seat_resolution(normalized, workflow_directory, home)
    env = os.environ
    return (
        env.get("AGY_ADC_AUTH"),
        env.get("GEMINI_API_KEYS"),
        env.get("GEMINI_API_KEY"),
        env.get("OPENAI_API_KEYS"),
        env.get("ANTHROPIC_API_KEYS"),
        env.get("PI_API_KEYS"),
        tuple(_fast_stat_pair(p) for p in watched),
    )


def _invalidate_seat_resolution_cache() -> None:
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_RESOLUTION_CACHE.clear()


def _resolve_leased_profile(
    profiles: Sequence[SavedAccountProfile],
    lease: SeatProfileLease,
) -> SavedAccountProfile | None:
    """Resolve `lease` strictly by durable `fingerprint` when recorded, falling back to `profile_id`."""
    if lease.fingerprint:
        return next((p for p in profiles if p.fingerprint == lease.fingerprint), None)
    return next((p for p in profiles if p.profile_id == lease.profile_id), None)


def _find_tighter_yield_candidate(
    normalized: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    current_profile_id: str,
    current_slack_seconds: float,
    base_full_seat: str,
    model: str | None,
    home: Path | None,
    now: float,
) -> ProfileRunwayAssessment | None:
    """Return the tightest healthy sibling profile with `>= 6h` tighter slack than `current_slack_seconds`."""
    seat_counts = _count_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
    )
    tighter_candidates: list[ProfileRunwayAssessment] = []
    for candidate in pool.enabled_profiles:
        if candidate.profile_id == current_profile_id:
            continue
        assessed = evaluate_profile_runway_slack(
            normalized,
            candidate,
            model=model,
            lease=None,
            active_seat_count=seat_counts.get(candidate.profile_id, 0),
            home=home,
            now=now,
        )
        if (
            assessed is not None
            and assessed.slack_seconds is not None
            and assessed.slack_seconds + _POST_RESET_YIELD_SLACK_GAP_SECONDS
            <= current_slack_seconds
        ):
            tighter_candidates.append(assessed)
    if not tighter_candidates:
        return None
    tighter_candidates.sort(
        key=lambda item: (
            item.pi_tier,
            cast(float, item.slack_seconds),
            item.active_seat_count,
            item.profile.profile_id,
        )
    )
    return tighter_candidates[0]


def _evaluate_desired_seat_profile(
    normalized: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    workgroup_name: str,
    agent_name: str,
    model: str | None,
    allow_idle_ignition: bool,
    home: Path | None,
    now: float,
) -> tuple[ProfileRunwayAssessment | None, str]:
    """Evaluate the target `ProfileRunwayAssessment` (or exhausted fallback ID) for one member seat."""
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    existing_lease = pool.seat_leases.get(base_full_seat)
    leased_profile = (
        _resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    effective_existing_lease = (
        replace(existing_lease, profile_id=leased_profile.profile_id)
        if (existing_lease is not None and leased_profile is not None)
        else None
    )

    explicit_target = _resolve_explicit_seat_profile(
        pool,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    if explicit_target is not None:
        assessed_explicit = evaluate_profile_runway_slack(
            normalized,
            explicit_target,
            model=model,
            lease=effective_existing_lease,
            home=home,
            now=now,
        )
        if assessed_explicit is not None:
            return (assessed_explicit, explicit_target.profile_id)

    if leased_profile is not None and effective_existing_lease is not None:
        assessed_existing = evaluate_profile_runway_slack(
            normalized,
            leased_profile,
            model=model,
            lease=effective_existing_lease,
            home=home,
            now=now,
        )
        if assessed_existing is not None:
            if allow_idle_ignition and len(pool.enabled_profiles) >= 2:
                seat_counts = _count_leased_seats_by_profile(
                    pool.seat_leases,
                    pool.enabled_profiles,
                    exclude_seat=base_full_seat,
                )
                idle_ignitions = [
                    assessed
                    for cand in pool.enabled_profiles
                    if cand.profile_id != leased_profile.profile_id
                    and seat_counts.get(cand.profile_id, 0) == 0
                    and (
                        assessed := evaluate_profile_runway_slack(
                            normalized,
                            cand,
                            model=model,
                            active_seat_count=0,
                            home=home,
                            now=now,
                        )
                    )
                    is not None
                    and (assessed.needs_long_ignition or assessed.needs_urgent_short_ignition)
                ]
                if idle_ignitions:
                    idle_ignitions.sort(
                        key=lambda item: (
                            0 if item.needs_long_ignition else 1,
                            item.slack_seconds if item.slack_seconds is not None else float("inf"),
                            item.profile.profile_id,
                        )
                    )
                    return (idle_ignitions[0], idle_ignitions[0].profile.profile_id)

                if (
                    effective_existing_lease.post_long_reset_turn_at is not None
                    and assessed_existing.slack_seconds is not None
                ):
                    deferred_yield = _find_tighter_yield_candidate(
                        normalized,
                        pool=pool,
                        current_profile_id=leased_profile.profile_id,
                        current_slack_seconds=assessed_existing.slack_seconds,
                        base_full_seat=base_full_seat,
                        model=model,
                        home=home,
                        now=now,
                    )
                    if deferred_yield is not None:
                        return (deferred_yield, deferred_yield.profile.profile_id)
            return (assessed_existing, leased_profile.profile_id)

    chosen = _select_best_profile_for_seat(
        normalized,
        pool=pool,
        clean_group=clean_group,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
        model=model,
        allow_idle_ignition=allow_idle_ignition,
        home=home,
        now=now,
    )
    if chosen is not None:
        return (chosen, chosen.profile.profile_id)
    if leased_profile is not None:
        return (None, leased_profile.profile_id)
    return (None, pool.enabled_profiles[0].profile_id)


def _select_concurrent_frontier(
    assessments: Sequence[ProfileRunwayAssessment],
    *,
    allow_idle_ignition: bool,
) -> list[ProfileRunwayAssessment]:
    """Select the active concurrent burning frontier from healthy `ProfileRunwayAssessment`s."""
    if len(assessments) <= 1:
        return list(assessments)

    best_pi_tier = min(item.pi_tier for item in assessments)
    tier_matched = [item for item in assessments if item.pi_tier == best_pi_tier]

    if allow_idle_ignition:
        unmanned_long_ignition = [
            item
            for item in tier_matched
            if item.needs_long_ignition and item.active_seat_count == 0
        ]
        if unmanned_long_ignition:
            unmanned_long_ignition.sort(
                key=lambda item: (not item.profile.is_active, item.profile.profile_id)
            )
            return [unmanned_long_ignition[0]]

        unmanned_urgent_short = [
            item
            for item in tier_matched
            if item.needs_urgent_short_ignition and item.active_seat_count == 0
        ]
        if unmanned_urgent_short:
            unmanned_urgent_short.sort(
                key=lambda item: (
                    item.slack_seconds if item.slack_seconds is not None else float("inf"),
                    item.profile.profile_id,
                )
            )
            return unmanned_urgent_short

    with_slack = [item for item in tier_matched if item.slack_seconds is not None]
    without_slack = [item for item in tier_matched if item.slack_seconds is None]
    if not with_slack:
        return sorted(
            tier_matched,
            key=lambda item: (
                item.active_seat_count,
                not item.profile.is_active,
                item.profile.profile_id,
            ),
        )

    with_slack.sort(
        key=lambda item: (
            cast(float, item.slack_seconds),
            -item.required_short_resets,
            item.active_seat_count,
            item.profile.profile_id,
        )
    )
    tightest = cast(float, with_slack[0].slack_seconds)
    frontier = [
        item
        for item in with_slack
        if (cast(float, item.slack_seconds) - tightest) <= _CONCURRENT_SLACK_BAND_SECONDS
        or (
            item.required_short_resets >= 1
            and cast(float, item.slack_seconds) <= _TIGHTENING_MULTI_BUCKET_SLACK_SECONDS
        )
    ]
    if all(item.active_seat_count >= _MAX_PREFERRED_SEATS_PER_PROFILE for item in frontier):
        overflow = [
            item
            for item in with_slack
            if item not in frontier
            and (cast(float, item.slack_seconds) - tightest) < _OVERFLOW_SLACK_WINDOW_SECONDS
        ]
        if overflow:
            frontier.append(overflow[0])
        elif without_slack:
            frontier.append(without_slack[0])
    return frontier


def _select_best_profile_for_seat(
    normalized_harness: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    clean_group: str,
    base_agent: str,
    base_full_seat: str,
    model: str | None,
    exclude_profile_ids: Collection[str] = (),
    allow_idle_ignition: bool = True,
    home: Path | None = None,
    now: float | None = None,
) -> ProfileRunwayAssessment | None:
    """Rank healthy enabled profiles and deterministically choose the least-loaded frontier member."""
    base_now = time.time() if now is None else now
    excluded = set(exclude_profile_ids)
    seat_counts = _count_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
    )
    assessments = [
        assessed
        for candidate in pool.enabled_profiles
        if candidate.profile_id not in excluded
        and (
            assessed := evaluate_profile_runway_slack(
                normalized_harness,
                candidate,
                model=model,
                active_seat_count=seat_counts.get(candidate.profile_id, 0),
                home=home,
                now=base_now,
            )
        )
        is not None
    ]
    if not assessments:
        return None

    frontier = _select_concurrent_frontier(assessments, allow_idle_ignition=allow_idle_ignition)
    if len(frontier) == 1:
        return frontier[0]
    min_load = min(item.active_seat_count for item in frontier)
    least_loaded = [item for item in frontier if item.active_seat_count == min_load]
    if len(least_loaded) == 1:
        return least_loaded[0]
    slot_hash = deterministic_member_slot_index(clean_group, base_agent)
    return least_loaded[slot_hash % len(least_loaded)]


def _build_new_seat_lease(
    assessed: ProfileRunwayAssessment,
    *,
    model: str | None,
    now: float,
) -> SeatProfileLease:
    """Construct a fresh `SeatProfileLease` anchored by `fingerprint` and crossed reset timestamps."""
    anchor_long = (
        assessed.long_resets_at
        if assessed.long_resets_at is not None
        else assessed.crossed_long_reset_at
    )
    return SeatProfileLease(
        profile_id=assessed.profile.profile_id,
        model_key=normalize_quota_model_key(model),
        pinned_at=now,
        fingerprint=assessed.profile.fingerprint,
        anchor_long_reset_at=anchor_long,
        anchor_short_reset_at=assessed.short_resets_at,
        post_long_reset_turn_at=None,
        last_turn_at=None,
    )


def _count_leased_seats_by_profile(
    seat_leases: Mapping[str, SeatProfileLease],
    enabled_profiles: Sequence[SavedAccountProfile],
    *,
    exclude_seat: str = "",
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for seat_key, lease in seat_leases.items():
        if seat_key == exclude_seat:
            continue
        matched = _resolve_leased_profile(enabled_profiles, lease)
        if matched is not None:
            counts[matched.profile_id] = counts.get(matched.profile_id, 0) + 1
    return counts


def _match_saved_profile(
    profiles: Sequence[SavedAccountProfile],
    token: str,
) -> SavedAccountProfile | None:
    clean = token.strip()
    if not clean:
        return None
    lowered = clean.lower()
    return next(
        (p for p in profiles if p.profile_id == clean or p.label.strip().lower() == lowered),
        None,
    )


def _resolve_explicit_seat_profile(
    pool: SessionOAuthPoolSnapshot,
    *,
    clean_group: str,
    clean_agent: str,
    base_agent: str,
    base_full_seat: str,
) -> SavedAccountProfile | None:
    target_token = match_seat_assignment(
        pool.assignments,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    return _match_saved_profile(pool.enabled_profiles, target_token) if target_token else None


def _enclosing_subworkflow_root_dir(session_directory: Path) -> Path:
    """Unwrap `<parent>/subworkflows/<name>` to `<parent>` while keeping outer/inner sessions distinct."""
    current = session_directory.expanduser().resolve()
    for _ in range(4):
        if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            break
        current = current.parent.parent
    return current


def _has_explicit_oauth_policy(raw_data: Mapping[str, object]) -> bool:
    return (
        ("pool_configured_at" in raw_data)
        or ("enabled_profiles" in raw_data)
        or ("assignments" in raw_data)
    )


def _locate_policy_and_lease_pool_payloads(
    normalized_harness: str,
    workflow_directory: Path | None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Resolve authoritative policy (`enabled_profiles`, `assignments`) and local `seat_leases`."""
    if workflow_directory is None:
        return ({}, {})
    candidate_dirs = candidate_session_harness_dirs(normalized_harness, workflow_directory)
    if not candidate_dirs:
        return ({}, {})

    local_root = _enclosing_subworkflow_root_dir(workflow_directory)
    local_lease_path = (
        session_harness_dir(normalized_harness, local_root) / _SESSION_OAUTH_PROFILES_FILENAME
    )
    loaded_local = (
        read_cached_private_json(local_lease_path) if local_lease_path.is_file() else None
    )
    lease_data = loaded_local if isinstance(loaded_local, dict) else {}

    policy_candidates: list[tuple[float, int, dict[str, object]]] = []
    for idx, harness_dir in enumerate(candidate_dirs):
        candidate = harness_dir / _SESSION_OAUTH_PROFILES_FILENAME
        if not candidate.is_file():
            continue
        loaded = (
            lease_data if candidate == local_lease_path else read_cached_private_json(candidate)
        )
        if isinstance(loaded, dict) and _has_explicit_oauth_policy(loaded):
            cfg_ts = _opt_float(loaded.get("pool_configured_at")) or 0.0
            policy_candidates.append((cfg_ts, idx, loaded))

    policy_data = (
        max(policy_candidates, key=lambda item: (item[0], item[1]))[2] if policy_candidates else {}
    )
    return (policy_data, lease_data)


def _persist_seat_lease(
    normalized_harness: str,
    workflow_directory: Path,
    base_full_seat: str,
    lease: SeatProfileLease,
) -> None:
    target_session = _enclosing_subworkflow_root_dir(workflow_directory)
    pool_file = (
        session_harness_dir(normalized_harness, target_session) / _SESSION_OAUTH_PROFILES_FILENAME
    )
    with mutate_locked_private_json(pool_file) as payload:
        leases = _parse_seat_leases_field(payload.get("seat_leases"))
        if leases.get(base_full_seat) == lease:
            return
        leases[base_full_seat] = lease
        payload["seat_leases"] = _serialize_seat_leases(leases)
        payload["updated_at"] = time.time()
    _invalidate_seat_resolution_cache()


def _parse_enabled_profiles_field(raw_value: object) -> tuple[bool, tuple[str, ...]]:
    if raw_value is None:
        return (False, ())
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned or cleaned.lower() in ("all", "*"):
            return (False, ())
        return (True, (cleaned,))
    if isinstance(raw_value, list):
        items = list(
            dict.fromkeys(
                item.strip() for item in raw_value if isinstance(item, str) and item.strip()
            )
        )
        if any(tok.lower() in ("all", "*") for tok in items):
            return (False, ())
        return (True, tuple(items))
    return (False, ())


def _parse_assignments_field(raw_value: object) -> dict[str, str]:
    if not isinstance(raw_value, Mapping):
        return {}
    return {
        k.strip().lower(): v.strip()
        for k, v in raw_value.items()
        if isinstance(k, str)
        and isinstance(v, str)
        and k.strip()
        and v.strip()
        and v.strip().lower() not in _UNPIN_ASSIGNMENT_TOKENS
    }


def _parse_seat_leases_field(raw_value: object) -> dict[str, SeatProfileLease]:
    if not isinstance(raw_value, Mapping):
        return {}
    leases: dict[str, SeatProfileLease] = {}
    for seat_key, entry in raw_value.items():
        if not isinstance(seat_key, str) or not seat_key.strip() or not isinstance(entry, Mapping):
            continue
        pid = str(entry.get("profile_id") or "").strip()
        if not pid:
            continue
        leases[seat_key.strip().lower()] = SeatProfileLease(
            profile_id=pid,
            model_key=str(entry.get("model_key") or "*").strip() or "*",
            pinned_at=_opt_float(entry.get("pinned_at")) or 0.0,
            fingerprint=str(entry.get("fingerprint") or "").strip(),
            anchor_long_reset_at=_opt_int(entry.get("anchor_long_reset_at")),
            anchor_short_reset_at=_opt_int(entry.get("anchor_short_reset_at")),
            post_long_reset_turn_at=_opt_float(entry.get("post_long_reset_turn_at")),
            last_turn_at=_opt_float(entry.get("last_turn_at")),
        )
    return leases


def _serialize_seat_leases(leases: Mapping[str, SeatProfileLease]) -> dict[str, dict[str, object]]:
    serialized: dict[str, dict[str, object]] = {}
    for seat_key in sorted(leases):
        item = leases[seat_key]
        row: dict[str, object] = {
            "profile_id": item.profile_id,
            "model_key": item.model_key,
            "pinned_at": round(item.pinned_at, 3),
        }
        if item.fingerprint:
            row["fingerprint"] = item.fingerprint
        if item.anchor_long_reset_at is not None:
            row["anchor_long_reset_at"] = item.anchor_long_reset_at
        if item.anchor_short_reset_at is not None:
            row["anchor_short_reset_at"] = item.anchor_short_reset_at
        if item.post_long_reset_turn_at is not None:
            row["post_long_reset_turn_at"] = round(item.post_long_reset_turn_at, 3)
        if item.last_turn_at is not None:
            row["last_turn_at"] = round(item.last_turn_at, 3)
        serialized[seat_key] = row
    return serialized


def _opt_float(val: object) -> float | None:
    if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _opt_int(val: object) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None
