# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sticky per-seat OAuth lease routing, waterfall concentration draining, and failover.

Sits directly above `oauth_pool` and `quota_monitor`:
  - `<0.05ms` stat-signature-cached seat-to-profile lookup (`resolve_member_session_oauth_profile_id`)
  - Physical effective-deadline waterfall concentration: ranks enabled accounts strictly by
    `min(long_resets_at, subscription_expires_at)` runway slack (permanent expiry breaks ties only
    within the same urgency hour), concentrating seats onto the #1 urgent healthy account up to a
    model-aware anti-risk soft concurrency cap (`25.0` default / `15.0` heavy reasoning; control
    seats weighted `0.15`). Only the active local desktop interactive account reserves a `20%` 5h
    buffer; all non-desktop background accounts (including remote servers) drain to natural
    depletion or `429` cooldown before cascading smoothly to #2, #3+
  - Off-loop lease binding (`bind_member_session_oauth_lease`), post-turn reconciliation & clean
    boundary yielding (`reconcile_seat_oauth_lease_after_turn`), single-family failover
    (`failover_member_oauth_profile`), and explicit per-seat pinning (`set_session_seat_assignment`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from forersi.agent_runtimes.quota_monitor import (
    ProfileRunwayAssessment,
    evaluate_profile_runway_slack,
    is_profile_quota_healthy,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir

from .inspection import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    compute_agy_oauth_digest,
    compute_agy_oauth_match_digests,
    is_local_desktop_host,
    matches_agy_desktop_identity,
    parse_agy_oauth_token_dict,
    read_desktop_agy_oauth_payload,
)
from .oauth_pool import (
    INNER_TASK_ONLY_WORKGROUPS,
    SESSION_OAUTH_PROFILES_FILENAME,
    UNPIN_ASSIGNMENT_TOKENS,
    SeatProfileLease,
    SessionOAuthPoolSnapshot,
    build_seat_resolution_signature,
    claim_host_occupancy,
    describe_session_oauth_pool,
    enclosing_subworkflow_root_dir,
    get_cached_seat_resolution,
    host_active_occupancy_path,
    invalidate_seat_resolution_cache,
    is_seat_lease_stale,
    match_saved_profile,
    normalize_node_host_token,
    parse_assignments_field,
    parse_seat_leases_field,
    persist_seat_lease,
    read_host_sibling_seat_occupancy,
    resolve_leased_profile,
    resolve_pool_or_fallback_id,
    seat_lease_activity_timestamp,
    seat_load_weight,
    seat_occupancy_row,
    serialize_seat_leases,
    set_session_profile_enabled,
    store_cached_seat_resolution,
    sum_host_occupancy_seats,
    sync_session_host_occupancy,
    write_or_clear_leases,
)
from .profiles import SavedAccountProfile, list_account_profiles
from .provisioning import active_account_profile_id
from .quota_state import normalize_quota_model_key
from .session_keys import (
    infer_enclosing_session_dir,
    match_seat_assignment,
    mutate_locked_private_json,
    normalize_member_base_seat,
    session_harness_dir,
)

__all__ = [
    "bind_member_session_oauth_lease",
    "failover_member_oauth_profile",
    "has_pending_seat_assignment_switch",
    "is_member_mid_conversation",
    "needs_post_ignition_quota_refresh",
    "reconcile_seat_oauth_lease_after_turn",
    "resolve_member_session_oauth_profile_id",
    "select_ephemeral_session_oauth_profile",
    "set_session_seat_assignment",
]

_SAME_URGENCY_HOUR_SECONDS = 3_600.0
_TIGHTENING_MULTI_BUCKET_SLACK_SECONDS = 86_400.0
_DESKTOP_INTERACTIVE_SHORT_WINDOW_BUFFER = 0.20
_DEFAULT_SOFT_CONCURRENCY_CAP = 25.0
_HEAVY_REASONING_SOFT_CONCURRENCY_CAP = 15.0
_SEAT_CAP_EPSILON = 1e-6
_SEAT_BIND_HEARTBEAT_REFRESH_SECONDS = 120.0
_HEAVY_EXECUTION_SEAT_WEIGHT = 1.0
_HEAVY_REASONING_MODEL_TOKENS: frozenset[str] = frozenset({"carbon", "opus", "reasoner"})
_HEAVY_REASONING_O_SERIES_TOKENS: frozenset[str] = frozenset({"o1", "o3"})


# -------------------------------------------------------------------------
# Pure read-only seat resolution, continuity checks, and ephemeral selection
# -------------------------------------------------------------------------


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
    """Pure read-only `<0.05ms` `O(1)` stat-signature-cached lookup of one member seat's `profile_id`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return "default"
    if workflow_directory is None:
        return active_account_profile_id(normalized, home=home)

    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    cache_key = (
        normalized,
        workflow_directory,
        base_full_seat,
        normalize_quota_model_key(default_model),
        home,
    )
    base_now = time.time() if now is None else now
    signature = (
        build_seat_resolution_signature(normalized, workflow_directory, home=home)
        if now is None
        else ()
    )
    if (
        now is None
        and (cached_id := get_cached_seat_resolution(cache_key, signature=signature, now=base_now))
        is not None
    ):
        return cached_id

    pool, fallback_id = resolve_pool_or_fallback_id(
        normalized,
        workflow_directory,
        default_model=default_model,
        home=home,
        now=base_now,
    )
    if pool is None:
        resolved_id = fallback_id
    else:
        assessed, assessed_fallback = _evaluate_desired_seat_profile(
            normalized,
            pool=pool,
            workflow_directory=workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            model=default_model,
            allow_idle_ignition=False,
            allow_desktop_subprocess=False,
            home=home,
            now=base_now,
        )
        resolved_id = assessed.profile.profile_id if assessed is not None else assessed_fallback

    if now is None:
        store_cached_seat_resolution(
            cache_key,
            signature=signature,
            now=base_now,
            profile_id=resolved_id,
        )
    return resolved_id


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
    """Return `True` when an explicit seat assignment differs from the active healthy lease."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    pool, _ = resolve_pool_or_fallback_id(
        normalized,
        workflow_directory,
        default_model=default_model,
        home=home,
        now=base_now,
    )
    if pool is None or not pool.assignments or len(pool.enabled_profiles) < 2:
        return False
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    explicit_target = _resolve_explicit_seat_profile(
        pool,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    if explicit_target is None:
        return False
    existing_lease = pool.seat_leases.get(base_full_seat)
    leased_profile = (
        resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    if leased_profile is None or leased_profile.profile_id == explicit_target.profile_id:
        return False
    return is_profile_quota_healthy(
        normalized,
        explicit_target,
        model=default_model,
        home=home,
        now=base_now,
    )


def is_member_mid_conversation(
    *,
    member_state: str,
    active_item_ids: Sequence[str] = (),
    has_saved_conversation: bool = False,
    turn_active: bool = False,
    inactive_all: bool = False,
) -> bool:
    """Return `True` strictly when `seat` is mid-turn or holding an active mid-node conversation."""
    if inactive_all:
        return False
    cleaned = member_state.strip().lower()
    if cleaned in (
        "paused",
        "retired",
        "failed",
        "completed",
        "unspawned",
        "quota_exhausted",
        "auth_required",
    ):
        return False
    if turn_active or cleaned in ("running", "queued", "waiting"):
        return True
    return has_saved_conversation and any(bool(str(nid).strip()) for nid in active_item_ids)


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
            and resolve_leased_profile(pool.enabled_profiles, prior_lease) == current_profile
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
    allow_unassessed_fallback: bool = True,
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
    seat_counts, seat_loads = _measure_leased_seats_by_profile(
        pool.seat_leases,
        candidates,
        normalized_harness=normalized,
        workflow_directory=session_dir,
        home=home,
        now=base_now,
    )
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
                active_seat_load=seat_loads.get(profile.profile_id, 0.0),
                home=home,
                now=base_now,
            )
        )
        is not None
    ]
    if not assessments:
        fallback = (
            SIGNED_OUT_PROFILE_ID
            if (
                not allow_unassessed_fallback
                or (session_dir is not None and pool.restrict_profiles)
            )
            else active_account_profile_id(normalized, home=home)
        )
        return (fallback, session_dir)
    _ = shard_seed
    chosen = _select_waterfall_profile(
        normalized,
        assessments,
        model=default_model,
        incoming_weight=_HEAVY_EXECUTION_SEAT_WEIGHT,
        allow_idle_ignition=True,
        home=home,
    )
    return (chosen.profile.profile_id, session_dir)


# -------------------------------------------------------------------------
# Off-event-loop seat lease binding, turn reconciliation, failover, and pinning
# -------------------------------------------------------------------------


def _uses_single_profile_ephemeral_occupancy(pool: SessionOAuthPoolSnapshot) -> bool:
    """Return `True` when a 1-profile session tracks seat occupancy solely in `active_occupancy.json`."""
    return (
        len(pool.enabled_profiles) == 1
        and not pool.restrict_profiles
        and not pool.assignments
        and not pool.seat_leases
    )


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
    """Resolve and persist a member seat's `SeatProfileLease` off the event loop."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    pool, fallback_id = resolve_pool_or_fallback_id(
        normalized,
        workflow_directory,
        default_model=default_model,
        home=home,
        now=base_now,
    )
    if pool is None or workflow_directory is None:
        return fallback_id

    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    existing_lease = pool.seat_leases.get(base_full_seat)
    existing_matched = (
        resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    single_profile = _uses_single_profile_ephemeral_occupancy(pool)
    needs_host_claim = not single_profile and (
        allow_idle_ignition
        or existing_lease is None
        or existing_matched is None
        or is_seat_lease_stale(existing_lease, now=base_now)
        or not is_profile_quota_healthy(
            normalized, existing_matched, model=default_model, home=home, now=base_now
        )
    )
    claim_ctx = (
        claim_host_occupancy(
            normalized,
            enclosing_subworkflow_root_dir(workflow_directory),
            seed_self_leases=pool.seat_leases,
            home=home,
            now=base_now,
        )
        if needs_host_claim
        else nullcontext((None, None, False))
    )
    claimed_in_host = False
    with claim_ctx as (host_sessions, self_seats, locked):
        assessed, assessed_fallback = _evaluate_desired_seat_profile(
            normalized,
            pool=pool,
            workflow_directory=workflow_directory,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            model=default_model,
            allow_idle_ignition=allow_idle_ignition,
            allow_desktop_subprocess=not locked,
            host_sessions=host_sessions,
            home=home,
            now=base_now,
        )
        if assessed is not None and self_seats is not None:
            p = assessed.profile
            self_seats[base_full_seat] = seat_occupancy_row(
                base_full_seat, p.profile_id, p.fingerprint, base_now
            )
            claimed_in_host = locked

    if assessed is None:
        return assessed_fallback

    chosen_profile = assessed.profile
    chosen_id = chosen_profile.profile_id
    if single_profile:
        host_lease: SeatProfileLease | None = _build_new_seat_lease(
            assessed, model=default_model, now=base_now
        )
        lease_to_write: SeatProfileLease | None = None
    elif (
        existing_lease is None
        or existing_matched is None
        or existing_matched.profile_id != chosen_id
    ):
        lease_to_write = _build_new_seat_lease(assessed, model=default_model, now=base_now)
        host_lease = None
    else:
        prior_ts = seat_lease_activity_timestamp(existing_lease)
        refreshed_turn_at = (
            base_now
            if (prior_ts <= 0.0 or (base_now - prior_ts) >= _SEAT_BIND_HEARTBEAT_REFRESH_SECONDS)
            else existing_lease.last_turn_at
        )
        updated_existing = replace(
            existing_lease,
            profile_id=chosen_id,
            fingerprint=chosen_profile.fingerprint or existing_lease.fingerprint,
            anchor_long_reset_at=existing_lease.anchor_long_reset_at
            or (assessed.long_resets_at or assessed.crossed_long_reset_at),
            anchor_short_reset_at=assessed.short_resets_at or existing_lease.anchor_short_reset_at,
            last_turn_at=refreshed_turn_at,
        )
        lease_to_write = updated_existing if updated_existing != existing_lease else None
        host_lease = None if (lease_to_write is not None or claimed_in_host) else existing_lease

    if lease_to_write is not None:
        persist_seat_lease(
            normalized,
            workflow_directory,
            base_full_seat,
            lease_to_write,
            sync_host=not claimed_in_host,
            home=home,
            now=base_now,
        )
    elif host_lease is not None:
        sync_session_host_occupancy(
            normalized,
            workflow_directory,
            {base_full_seat: host_lease},
            merge_existing_seats=True,
            home=home,
            now=base_now,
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
    """Record post-turn reset anchors off-loop and yield only when no active conversation is open."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if turn_completed_at is None else turn_completed_at
    pool, _ = resolve_pool_or_fallback_id(
        normalized,
        workflow_directory,
        default_model=model,
        home=home,
        now=base_now,
    )
    if pool is None or workflow_directory is None or not pool.enabled_profiles:
        return None
    if _uses_single_profile_ephemeral_occupancy(pool):
        only_profile = pool.enabled_profiles[0]
        if only_profile.profile_id == profile_id:
            _, _, _, single_seat = normalize_member_base_seat(workgroup_name, agent_name)
            sync_session_host_occupancy(
                normalized,
                workflow_directory,
                {
                    single_seat: SeatProfileLease(
                        profile_id=profile_id,
                        model_key=normalize_quota_model_key(model),
                        pinned_at=base_now,
                        fingerprint=only_profile.fingerprint,
                        last_turn_at=base_now,
                    )
                },
                merge_existing_seats=True,
                home=home,
                now=base_now,
            )
        return None

    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    current_profile = next((p for p in pool.enabled_profiles if p.profile_id == profile_id), None)
    if current_profile is None:
        return None

    prior_lease = pool.seat_leases.get(base_full_seat)
    same_account_prior = (
        prior_lease is not None
        and resolve_leased_profile(pool.enabled_profiles, prior_lease) == current_profile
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

    if anchor_long is not None and base_now >= anchor_long:
        if post_reset_turn is None or post_reset_turn < anchor_long:
            post_reset_turn = base_now
        if live_long_reset is not None and live_long_reset > base_now:
            anchor_long = live_long_reset
    elif (
        anchor_long is not None
        and live_long_reset is not None
        and live_long_reset > anchor_long + 86_400
    ):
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
        len(pool.enabled_profiles) < 2
        or not allow_conversation_switch
        or (explicit_target is not None and explicit_target.profile_id == profile_id)
    ):
        persist_seat_lease(
            normalized,
            workflow_directory,
            base_full_seat,
            updated_current_lease,
            home=home,
            now=base_now,
        )
        return None

    current_assessed = evaluate_profile_runway_slack(
        normalized,
        current_profile,
        model=model,
        lease=updated_current_lease,
        home=home,
        now=base_now,
    )
    yield_target: ProfileRunwayAssessment | None = None
    claimed_yield = False
    if current_assessed is not None:
        with claim_host_occupancy(
            normalized,
            enclosing_subworkflow_root_dir(workflow_directory),
            seed_self_leases=pool.seat_leases,
            home=home,
            now=base_now,
        ) as (host_sessions, self_seats, locked):
            yield_target = _find_tighter_yield_candidate(
                normalized,
                pool=pool,
                workflow_directory=workflow_directory,
                current_assessed=current_assessed,
                base_full_seat=base_full_seat,
                model=model,
                allow_desktop_subprocess=not locked,
                host_sessions=host_sessions,
                home=home,
                now=base_now,
            )
            if yield_target is not None:
                p = yield_target.profile
                self_seats[base_full_seat] = seat_occupancy_row(
                    base_full_seat, p.profile_id, p.fingerprint, base_now
                )
                claimed_yield = locked
    persist_seat_lease(
        normalized,
        workflow_directory,
        base_full_seat,
        _build_new_seat_lease(yield_target, model=model, now=base_now)
        if yield_target is not None
        else updated_current_lease,
        sync_host=not claimed_yield,
        home=home,
        now=base_now,
    )
    return yield_target.profile.profile_id if yield_target is not None else None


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
    """Fail over only seats affected by `exhausted_profile_id` onto the next best session profile."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return None
    base_now = time.time() if now is None else now
    if workflow_directory is None:
        return next(
            (
                cand
                for cand in list_account_profiles(normalized, home=home, now=base_now)
                if cand.profile_id != exhausted_profile_id
                and is_profile_quota_healthy(normalized, cand, model=model, home=home, now=base_now)
            ),
            None,
        )

    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=base_now)
    exhausted_obj = next(
        (p for p in pool.enabled_profiles if p.profile_id == exhausted_profile_id),
        None,
    )
    exhausted_fp = exhausted_obj.fingerprint if exhausted_obj is not None else ""
    clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    target_session = enclosing_subworkflow_root_dir(workflow_directory)
    claimed_leases: dict[str, SeatProfileLease] = {}
    primary_profile: SavedAccountProfile | None = None
    claimed_locked = False

    def _is_exhausted(pid: str, fp: str) -> bool:
        return pid == exhausted_profile_id or bool(exhausted_fp and fp == exhausted_fp)

    def _row_profile(row: object) -> SavedAccountProfile | None:
        if not isinstance(row, Mapping):
            return None
        fp, pid = (
            str(row.get("fingerprint") or "").strip(),
            str(row.get("profile_id") or "").strip(),
        )
        return next(
            (
                p
                for p in pool.enabled_profiles
                if (fp and p.fingerprint == fp) or p.profile_id == pid
            ),
            None,
        )

    with claim_host_occupancy(
        normalized, target_session, seed_self_leases=pool.seat_leases, home=home, now=base_now
    ) as (host_sessions, self_seats, locked):
        claimed_locked = locked

        def _claim_seat(
            seat: str, wg: str, ag: str, seat_model: str | None
        ) -> SavedAccountProfile | None:
            chosen = _select_best_profile_for_seat(
                normalized,
                pool=pool,
                workflow_directory=workflow_directory,
                clean_group=wg,
                base_agent=ag,
                base_full_seat=seat,
                model=seat_model,
                exclude_profile_ids={exhausted_profile_id},
                allow_idle_ignition=True,
                allow_desktop_subprocess=not locked,
                host_sessions=host_sessions,
                home=home,
                now=base_now,
            )
            if chosen is None:
                return None
            claimed_leases[seat] = _build_new_seat_lease(chosen, model=seat_model, now=base_now)
            p = chosen.profile
            self_seats[seat] = seat_occupancy_row(seat, p.profile_id, p.fingerprint, base_now)
            return p

        cur_primary = _row_profile(self_seats.get(base_full_seat))
        if (
            cur_primary is not None
            and not _is_exhausted(cur_primary.profile_id, cur_primary.fingerprint)
            and is_profile_quota_healthy(
                normalized, cur_primary, model=model, home=home, now=base_now
            )
        ):
            primary_profile = cur_primary
        elif (
            primary_profile := _claim_seat(base_full_seat, clean_group, base_agent, model)
        ) is None:
            return None

        for sibling_seat, sibling_lease in pool.seat_leases.items():
            sib_model = None if sibling_lease.model_key == "*" else sibling_lease.model_key
            if (
                sibling_seat == base_full_seat
                or sibling_seat not in self_seats
                or is_seat_lease_stale(sibling_lease, now=base_now)
                or not _is_exhausted(sibling_lease.profile_id, sibling_lease.fingerprint)
                or (
                    (cur_sib := _row_profile(self_seats[sibling_seat])) is not None
                    and not _is_exhausted(cur_sib.profile_id, cur_sib.fingerprint)
                )
                or (
                    exhausted_obj is not None
                    and is_profile_quota_healthy(
                        normalized, exhausted_obj, model=sib_model, home=home, now=base_now
                    )
                )
            ):
                continue
            sib_wg, _, sib_ag = sibling_seat.partition("/")
            _claim_seat(sibling_seat, sib_wg if sib_ag else "", sib_ag or sibling_seat, sib_model)

    pool_file = session_harness_dir(normalized, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
        updates = {
            sk: nl for sk, nl in claimed_leases.items() if sk == base_full_seat or sk in raw_leases
        }
        if (
            base_full_seat not in claimed_leases
            and (cur := raw_leases.get(base_full_seat)) is not None
            and _is_exhausted(cur.profile_id, cur.fingerprint)
        ):
            updates[base_full_seat] = SeatProfileLease(
                profile_id=primary_profile.profile_id,
                model_key=normalize_quota_model_key(model),
                pinned_at=base_now,
                fingerprint=primary_profile.fingerprint,
            )
        if updates:
            raw_leases.update(updates)
            payload["seat_leases"] = serialize_seat_leases(raw_leases)
            payload["updated_at"] = base_now
    if claimed_leases and not claimed_locked:
        sync_session_host_occupancy(
            normalized,
            target_session,
            claimed_leases,
            merge_existing_seats=True,
            home=home,
            now=base_now,
        )
    invalidate_seat_resolution_cache()
    return primary_profile


def set_session_seat_assignment(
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
) -> tuple[SessionOAuthPoolSnapshot, bool]:
    """Assign `(workgroup_name, agent_name)` to `profile_id` (or `None` for Auto) in `oauth_profiles.json`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated OAuth account profiles.")
    target_session = enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    target_profile: SavedAccountProfile | None = None
    if (
        profile_id is not None
        and (clean_tok := profile_id.strip())
        and clean_tok.lower() not in UNPIN_ASSIGNMENT_TOKENS
    ):
        target_profile = match_saved_profile(all_saved, clean_tok)
        if target_profile is None:
            raise ValueError(
                f"Account profile {clean_tok!r} was not found among signed-in {normalized} profiles."
            )

    current_pool = describe_session_oauth_pool(normalized, target_session, home=home, now=base_now)
    if (
        target_profile is not None
        and current_pool.restrict_profiles
        and all(p.profile_id != target_profile.profile_id for p in current_pool.enabled_profiles)
    ):
        set_session_profile_enabled(
            normalized,
            target_session,
            target_profile.profile_id,
            enabled=True,
            home=home,
        )
        current_pool = describe_session_oauth_pool(
            normalized, target_session, home=home, now=base_now
        )

    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name,
        agent_name,
    )
    scoped_prefix = f"{target_session.name.lower()}:"
    alias_keys = {
        k
        for k in (
            clean_agent,
            base_agent,
            base_full_seat,
            f"{clean_group}/{clean_agent}" if clean_group else clean_agent,
        )
        if k
    }
    alias_keys.update(f"{scoped_prefix}{k}" for k in tuple(alias_keys))
    clean_node = normalize_node_host_token(node_label).lower() if node_label else ""
    node_alias_keys = (
        {f"{clean_node}:{k}" for k in alias_keys if ":" not in k} if clean_node else set()
    )

    deferred = False
    pool_file = session_harness_dir(normalized, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        if "enabled_profiles" not in payload and current_pool.restrict_profiles:
            payload["enabled_profiles"] = list(current_pool.configured_profile_ids)
        raw_assign = {
            **dict(current_pool.assignments),
            **parse_assignments_field(payload.get("assignments")),
        }
        if clean_node and target_profile is not None:
            for alias in node_alias_keys:
                raw_assign.pop(alias, None)
            raw_assign[f"{clean_node}:{base_full_seat}"] = target_profile.profile_id
        else:
            for alias in (*alias_keys, *node_alias_keys):
                raw_assign.pop(alias, None)
            if target_profile is not None:
                raw_assign[base_full_seat] = target_profile.profile_id
        if raw_assign:
            payload["assignments"] = raw_assign
        else:
            payload.pop("assignments", None)

        raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
        existing_lease = raw_leases.get(base_full_seat)
        leased_profile = (
            resolve_leased_profile(current_pool.enabled_profiles, existing_lease)
            if existing_lease is not None
            else None
        )
        current_healthy = leased_profile is not None and is_profile_quota_healthy(
            normalized,
            leased_profile,
            model=default_model,
            home=home,
            now=base_now,
        )
        if defer_if_mid_conversation and current_healthy and leased_profile is not None:
            deferred = (
                target_profile is not None
                and leased_profile.profile_id != target_profile.profile_id
            )
        elif target_profile is not None:
            assessed_target = evaluate_profile_runway_slack(
                normalized,
                target_profile,
                model=default_model,
                home=home,
                now=base_now,
            )
            raw_leases[base_full_seat] = (
                _build_new_seat_lease(assessed_target, model=default_model, now=base_now)
                if assessed_target is not None
                else SeatProfileLease(
                    profile_id=target_profile.profile_id,
                    model_key=normalize_quota_model_key(default_model),
                    pinned_at=base_now,
                    fingerprint=target_profile.fingerprint,
                )
            )
        else:
            rebind_seat_lease_auto(
                normalized,
                replace(current_pool, assignments=dict(raw_assign), seat_leases=dict(raw_leases)),
                raw_leases,
                workflow_directory=target_session,
                clean_group=clean_group,
                base_agent=base_agent,
                base_full_seat=base_full_seat,
                model=default_model,
                drop_when_none=True,
                home=home,
                now=base_now,
            )
        write_or_clear_leases(payload, raw_leases)
        payload["updated_at"] = base_now
        mirrored_leases = dict(raw_leases)

    if (assigned_lease := mirrored_leases.get(base_full_seat)) is not None:
        sync_session_host_occupancy(
            normalized,
            target_session,
            {base_full_seat: assigned_lease},
            merge_existing_seats=True,
            home=home,
            now=base_now,
        )
    elif host_active_occupancy_path(normalized, home=home).is_file():
        with claim_host_occupancy(
            normalized, target_session, home=home, now=base_now, timeout_seconds=1.5
        ) as (_, self_seats, _):
            self_seats.pop(base_full_seat, None)

    outer_dir = read_parent_outer_session_dir(target_session)
    if outer_dir is not None and outer_dir != target_session:
        outer_file = session_harness_dir(normalized, outer_dir) / SESSION_OAUTH_PROFILES_FILENAME
        if outer_file.is_file():
            outer_prune_keys = {
                f"{scoped_prefix}{k}" for k in alias_keys if not k.startswith(scoped_prefix)
            }
            if clean_group in INNER_TASK_ONLY_WORKGROUPS:
                outer_prune_keys.update(k for k in alias_keys if not k.startswith(scoped_prefix))
            with mutate_locked_private_json(outer_file) as o_payload:
                o_assign = parse_assignments_field(o_payload.get("assignments"))
                if any(o_assign.pop(p_key, None) is not None for p_key in outer_prune_keys):
                    if o_assign:
                        o_payload["assignments"] = o_assign
                    else:
                        o_payload.pop("assignments", None)
                    o_payload["updated_at"] = base_now

    invalidate_seat_resolution_cache()
    return (
        describe_session_oauth_pool(normalized, target_session, home=home, now=base_now),
        deferred,
    )


def rebind_seat_lease_auto(
    normalized: str,
    working_pool: SessionOAuthPoolSnapshot,
    raw_leases: dict[str, SeatProfileLease],
    *,
    workflow_directory: Path | None = None,
    clean_group: str,
    base_agent: str,
    base_full_seat: str,
    model: str | None,
    drop_when_none: bool,
    home: Path | None,
    now: float,
) -> bool:
    """Re-select and update one seat's automatic OAuth lease inside `raw_leases`."""
    auto_chosen = _select_best_profile_for_seat(
        normalized,
        pool=working_pool,
        workflow_directory=workflow_directory,
        clean_group=clean_group,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
        model=model,
        allow_idle_ignition=True,
        home=home,
        now=now,
    )
    if auto_chosen is not None:
        raw_leases[base_full_seat] = _build_new_seat_lease(auto_chosen, model=model, now=now)
        return True
    if drop_when_none and base_full_seat in raw_leases:
        raw_leases.pop(base_full_seat, None)
        return True
    return False


# -------------------------------------------------------------------------
# Module-private waterfall concentration ranking & lease helpers
# -------------------------------------------------------------------------


def _effective_deadline_seconds(item: ProfileRunwayAssessment) -> float:
    """Return effective cutoff `min(long_resets_at, subscription_expires_at)` or `+inf`."""
    candidates = [
        float(ts) for ts in (item.long_resets_at, item.subscription_expires_at) if ts is not None
    ]
    return min(candidates) if candidates else float("inf")


def _soft_concurrency_cap_for_model(
    normalized_harness: str,
    model: str | None,
) -> float:
    """Return per-account anti-risk soft concurrency cap (`15.0` heavy reasoning, `25.0` default)."""
    raw = (model or "").strip().lower()
    if not raw:
        return _DEFAULT_SOFT_CONCURRENCY_CAP
    tokens = set(re.findall(r"[a-z0-9]+", raw))
    if tokens & _HEAVY_REASONING_MODEL_TOKENS:
        return _HEAVY_REASONING_SOFT_CONCURRENCY_CAP
    if (tokens & _HEAVY_REASONING_O_SERIES_TOKENS) and "mini" not in tokens:
        return _HEAVY_REASONING_SOFT_CONCURRENCY_CAP
    if normalized_harness == "antigravity" and "orchestrator" in tokens and "neon" not in tokens:
        return _HEAVY_REASONING_SOFT_CONCURRENCY_CAP
    return _DEFAULT_SOFT_CONCURRENCY_CAP


def _desktop_interactive_identity_for_low_short_windows(
    normalized_harness: str,
    assessments: Sequence[ProfileRunwayAssessment],
    *,
    home: Path | None,
    allow_subprocess: bool = True,
) -> tuple[str, str, frozenset[str]] | None:
    """Resolve the active local Desktop login `(fingerprint, email, match_digests)` when a 5h < 20%."""
    if normalized_harness != "antigravity":
        return None
    if not any(
        item.short_remaining_fraction is not None
        and item.short_remaining_fraction < _DESKTOP_INTERACTIVE_SHORT_WINDOW_BUFFER
        for item in assessments
    ):
        return None
    if not is_local_desktop_host():
        return None
    payload = read_desktop_agy_oauth_payload(
        home=home,
        use_cache=True,
        allow_subprocess=allow_subprocess,
    )
    if payload is None:
        return None
    has_oauth, email, access_token, refresh_token = parse_agy_oauth_token_dict(payload[1])
    if not has_oauth:
        return None
    fingerprint, _ = compute_agy_oauth_digest(email, refresh_token, access_token)
    match_digests = compute_agy_oauth_match_digests(email, refresh_token, access_token)
    email_lower = email.strip().lower() if "@" in email else ""
    if not fingerprint and not email_lower and not match_digests:
        return None
    return (fingerprint, email_lower, match_digests)


def _needs_desktop_interactive_headroom(
    item: ProfileRunwayAssessment,
    desktop_identity: tuple[str, str, frozenset[str]] | None,
) -> bool:
    """Return `True` only when `item` is the active local Desktop account with 5h < 20%."""
    if (
        desktop_identity is None
        or item.short_remaining_fraction is None
        or item.short_remaining_fraction >= _DESKTOP_INTERACTIVE_SHORT_WINDOW_BUFFER
    ):
        return False
    desktop_fp, desktop_email_lower, desktop_match_digests = desktop_identity
    return matches_agy_desktop_identity(
        profile_fingerprint=item.profile.fingerprint,
        profile_label=item.profile.label,
        profile_credential_digests=item.profile.credential_digests,
        desktop_fingerprint=desktop_fp,
        desktop_email_lower=desktop_email_lower,
        desktop_match_digests=desktop_match_digests,
    )


def _physical_waterfall_sort_key(
    item: ProfileRunwayAssessment,
) -> tuple[int, int, float, int, int, float, float, bool, str]:
    """Pure physical effective-deadline urgency rank (`min(long_resets_at, subscription_expires_at)`)."""
    slack = item.slack_seconds
    return (
        item.pi_tier,
        0 if slack is not None else 1,
        slack if slack is not None else float("inf"),
        0 if item.subscription_expiry_priority else 1,
        -item.required_short_resets,
        -(item.long_remaining_fraction if item.long_remaining_fraction is not None else 1.0),
        _effective_deadline_seconds(item),
        not item.profile.is_active,
        item.profile.profile_id,
    )


def _wins_same_hour_expiry_tiebreak(
    candidate: ProfileRunwayAssessment,
    other: ProfileRunwayAssessment,
) -> bool:
    """Return `True` when permanent subscription expiry breaks a same-urgency-hour tie over `other`.

    Weekly quota expiring tonight carries the same value as a subscription lapsing tomorrow, so
    permanent expiry never jumps across days ahead of a tighter weekly reset and only decides ties
    when both accounts sit within `_SAME_URGENCY_HOUR_SECONDS` (1 hour) of runway slack.
    """
    if (
        candidate.pi_tier != other.pi_tier
        or not candidate.subscription_expiry_priority
        or other.subscription_expiry_priority
    ):
        return False
    if candidate.slack_seconds is None or other.slack_seconds is None:
        return False
    return (candidate.slack_seconds - other.slack_seconds) <= _SAME_URGENCY_HOUR_SECONDS


def _rank_waterfall_profiles(
    assessments: Sequence[ProfileRunwayAssessment],
) -> list[ProfileRunwayAssessment]:
    """Rank healthy profiles by physical runway slack, using permanent expiry only within 1 hour."""
    ordered = sorted(assessments, key=_physical_waterfall_sort_key)
    for idx in range(1, len(ordered)):
        pos = idx
        while pos > 0 and _wins_same_hour_expiry_tiebreak(ordered[pos], ordered[pos - 1]):
            ordered[pos - 1], ordered[pos] = ordered[pos], ordered[pos - 1]
            pos -= 1
    return ordered


def _strictly_outranks_for_yield(
    candidate: ProfileRunwayAssessment,
    current: ProfileRunwayAssessment,
    *,
    soft_cap: float,
    incoming_weight: float,
    desktop_identity: tuple[str, str, frozenset[str]] | None = None,
) -> bool:
    """Return `True` when `candidate` strictly outranks `current` at a clean handoff without ping-pong."""
    if candidate.pi_tier > current.pi_tier:
        return False
    if _needs_desktop_interactive_headroom(candidate, desktop_identity):
        return False
    if candidate.active_seat_load + incoming_weight > soft_cap + _SEAT_CAP_EPSILON:
        return False
    if _needs_desktop_interactive_headroom(current, desktop_identity):
        return True
    cand_slack = candidate.slack_seconds
    curr_slack = current.slack_seconds
    if cand_slack is None:
        return False
    if curr_slack is None:
        return True
    if cand_slack + _SAME_URGENCY_HOUR_SECONDS < curr_slack:
        return True
    return (
        candidate.subscription_expiry_priority
        and not current.subscription_expiry_priority
        and cand_slack <= curr_slack + _SAME_URGENCY_HOUR_SECONDS
    )


def _find_tighter_yield_candidate(
    normalized: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    workflow_directory: Path | None = None,
    current_assessed: ProfileRunwayAssessment,
    base_full_seat: str,
    model: str | None,
    host_sessions: Mapping[str, Mapping[str, object]] | None = None,
    home: Path | None,
    now: float,
    allow_desktop_subprocess: bool = True,
) -> ProfileRunwayAssessment | None:
    current_profile_id = current_assessed.profile.profile_id
    soft_cap = _soft_concurrency_cap_for_model(normalized, model)
    incoming_weight = seat_load_weight(base_full_seat)
    seat_counts, seat_loads = _measure_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
        normalized_harness=normalized,
        workflow_directory=workflow_directory,
        host_sessions=host_sessions,
        home=home,
        now=now,
    )
    candidate_assessments = [
        assessed
        for cand in pool.enabled_profiles
        if cand.profile_id != current_profile_id
        and (
            assessed := evaluate_profile_runway_slack(
                normalized,
                cand,
                model=model,
                lease=None,
                active_seat_count=seat_counts.get(cand.profile_id, 0),
                active_seat_load=seat_loads.get(cand.profile_id, 0.0),
                home=home,
                now=now,
            )
        )
        is not None
    ]
    if not candidate_assessments:
        return None
    desktop_identity = _desktop_interactive_identity_for_low_short_windows(
        normalized,
        (current_assessed, *candidate_assessments),
        home=home,
        allow_subprocess=allow_desktop_subprocess,
    )
    tighter = [
        assessed
        for assessed in candidate_assessments
        if _strictly_outranks_for_yield(
            assessed,
            current_assessed,
            soft_cap=soft_cap,
            incoming_weight=incoming_weight,
            desktop_identity=desktop_identity,
        )
    ]
    if not tighter:
        return None
    return _rank_waterfall_profiles(tighter)[0]


def _evaluate_desired_seat_profile(
    normalized: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    workflow_directory: Path | None = None,
    workgroup_name: str,
    agent_name: str,
    model: str | None,
    allow_idle_ignition: bool,
    host_sessions: Mapping[str, Mapping[str, object]] | None = None,
    home: Path | None,
    now: float,
    allow_desktop_subprocess: bool = True,
) -> tuple[ProfileRunwayAssessment | None, str]:
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    existing_lease = pool.seat_leases.get(base_full_seat)
    leased_profile = (
        resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    effective_existing = (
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
    assessed_existing = (
        evaluate_profile_runway_slack(
            normalized,
            leased_profile,
            model=model,
            lease=effective_existing,
            home=home,
            now=now,
        )
        if (leased_profile is not None and effective_existing is not None)
        else None
    )
    if (
        not allow_idle_ignition
        and leased_profile is not None
        and assessed_existing is not None
        and explicit_target is not None
        and explicit_target.profile_id != leased_profile.profile_id
    ):
        return (assessed_existing, leased_profile.profile_id)

    if explicit_target is not None:
        assessed_explicit = evaluate_profile_runway_slack(
            normalized,
            explicit_target,
            model=model,
            lease=(
                effective_existing
                if (
                    leased_profile is not None
                    and leased_profile.profile_id == explicit_target.profile_id
                )
                else None
            ),
            home=home,
            now=now,
        )
        if assessed_explicit is not None:
            return (assessed_explicit, explicit_target.profile_id)

    if (
        leased_profile is not None
        and effective_existing is not None
        and assessed_existing is not None
    ):
        if allow_idle_ignition and len(pool.enabled_profiles) >= 2:
            seat_counts, _ = _measure_leased_seats_by_profile(
                pool.seat_leases,
                pool.enabled_profiles,
                exclude_seat=base_full_seat,
                normalized_harness=normalized,
                workflow_directory=workflow_directory,
                host_sessions=host_sessions,
                home=home,
                now=now,
            )
            if (
                waterfall_yield := _find_tighter_yield_candidate(
                    normalized,
                    pool=pool,
                    workflow_directory=workflow_directory,
                    current_assessed=assessed_existing,
                    base_full_seat=base_full_seat,
                    model=model,
                    host_sessions=host_sessions,
                    home=home,
                    now=now,
                    allow_desktop_subprocess=allow_desktop_subprocess,
                )
            ) is not None:
                return (waterfall_yield, waterfall_yield.profile.profile_id)

            current_slack = assessed_existing.slack_seconds
            current_is_urgent = (
                current_slack is not None
                and current_slack <= _TIGHTENING_MULTI_BUCKET_SLACK_SECONDS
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
                and (
                    not current_is_urgent
                    or _rank_waterfall_profiles((assessed, assessed_existing))[0].profile.profile_id
                    == assessed.profile.profile_id
                )
            ]
            if idle_ignitions:
                ranked_ignitions = sorted(
                    _rank_waterfall_profiles(idle_ignitions),
                    key=lambda item: 0 if item.needs_long_ignition else 1,
                )
                return (ranked_ignitions[0], ranked_ignitions[0].profile.profile_id)
        return (assessed_existing, leased_profile.profile_id)

    chosen = _select_best_profile_for_seat(
        normalized,
        pool=pool,
        workflow_directory=workflow_directory,
        clean_group=clean_group,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
        model=model,
        allow_idle_ignition=allow_idle_ignition,
        allow_desktop_subprocess=allow_desktop_subprocess,
        host_sessions=host_sessions,
        home=home,
        now=now,
    )
    if chosen is not None:
        return (chosen, chosen.profile.profile_id)
    return (
        None,
        leased_profile.profile_id
        if leased_profile is not None
        else pool.enabled_profiles[0].profile_id,
    )


def _select_waterfall_profile(
    normalized_harness: str,
    assessments: Sequence[ProfileRunwayAssessment],
    *,
    model: str | None,
    incoming_weight: float,
    allow_idle_ignition: bool,
    home: Path | None = None,
    allow_desktop_subprocess: bool = True,
) -> ProfileRunwayAssessment:
    """Select the single highest-priority waterfall account within its anti-risk soft cap.

    Concentrates new seats onto the #1 most urgent healthy account within its model's soft cap
    (`25.0` default / `15.0` heavy reasoning) before cascading smoothly to #2, #3, etc. Only the
    active local desktop interactive account reserves a `20%` 5h buffer; all non-desktop
    background accounts (including remote servers) drain right down to natural depletion or `429`
    cooldown without early throttling.
    """
    if len(assessments) == 1:
        return assessments[0]
    best_pi_tier = min(item.pi_tier for item in assessments)
    tier_matched = [item for item in assessments if item.pi_tier == best_pi_tier]
    if len(tier_matched) == 1:
        return tier_matched[0]

    ordered = _rank_waterfall_profiles(tier_matched)
    soft_cap = _soft_concurrency_cap_for_model(normalized_harness, model)
    desktop_identity = _desktop_interactive_identity_for_low_short_windows(
        normalized_harness,
        ordered,
        home=home,
        allow_subprocess=allow_desktop_subprocess,
    )

    primary_healthy = [
        item
        for item in ordered
        if not _needs_desktop_interactive_headroom(item, desktop_identity)
        and item.active_seat_load + incoming_weight <= soft_cap + _SEAT_CAP_EPSILON
    ]
    lead_primary = primary_healthy[0] if primary_healthy else None
    lead_is_urgent = (
        lead_primary is not None
        and lead_primary.slack_seconds is not None
        and lead_primary.slack_seconds <= _TIGHTENING_MULTI_BUCKET_SLACK_SECONDS
    )

    if allow_idle_ignition and not lead_is_urgent:
        unmanned_long = [
            item for item in ordered if item.needs_long_ignition and item.active_seat_count == 0
        ]
        if unmanned_long:
            return unmanned_long[0]
        unmanned_short = [
            item
            for item in ordered
            if item.needs_urgent_short_ignition and item.active_seat_count == 0
        ]
        if unmanned_short:
            return unmanned_short[0]

    if lead_primary is not None:
        return lead_primary

    under_cap_low = [
        item
        for item in ordered
        if item.active_seat_load + incoming_weight <= soft_cap + _SEAT_CAP_EPSILON
    ]
    if under_cap_low:
        return under_cap_low[0]

    healthy_wave_pool = [
        item for item in ordered if not _needs_desktop_interactive_headroom(item, desktop_identity)
    ] or ordered
    min_wave = min(
        int((item.active_seat_load + _SEAT_CAP_EPSILON) // soft_cap) for item in healthy_wave_pool
    )
    wave_cap = (min_wave + 1) * soft_cap
    for item in healthy_wave_pool:
        if item.active_seat_load + incoming_weight <= wave_cap + _SEAT_CAP_EPSILON:
            return item
    return min(healthy_wave_pool, key=lambda item: item.active_seat_load)


def _select_best_profile_for_seat(
    normalized_harness: str,
    *,
    pool: SessionOAuthPoolSnapshot,
    workflow_directory: Path | None = None,
    clean_group: str,
    base_agent: str,
    base_full_seat: str,
    model: str | None,
    exclude_profile_ids: Collection[str] = (),
    allow_idle_ignition: bool = True,
    allow_desktop_subprocess: bool = True,
    host_sessions: Mapping[str, Mapping[str, object]] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> ProfileRunwayAssessment | None:
    base_now = time.time() if now is None else now
    excluded = set(exclude_profile_ids)
    explicit_target = _resolve_explicit_seat_profile(
        pool,
        clean_group=clean_group,
        clean_agent=base_agent,
        base_agent=base_agent,
        base_full_seat=base_full_seat,
    )
    if explicit_target is not None and explicit_target.profile_id not in excluded:
        assessed_explicit = evaluate_profile_runway_slack(
            normalized_harness,
            explicit_target,
            model=model,
            home=home,
            now=base_now,
        )
        if assessed_explicit is not None:
            return assessed_explicit

    seat_counts, seat_loads = _measure_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
        normalized_harness=normalized_harness,
        workflow_directory=workflow_directory,
        host_sessions=host_sessions,
        home=home,
        now=base_now,
    )
    assessments = [
        assessed
        for cand in pool.enabled_profiles
        if cand.profile_id not in excluded
        and (
            assessed := evaluate_profile_runway_slack(
                normalized_harness,
                cand,
                model=model,
                active_seat_count=seat_counts.get(cand.profile_id, 0),
                active_seat_load=seat_loads.get(cand.profile_id, 0.0),
                home=home,
                now=base_now,
            )
        )
        is not None
    ]
    if not assessments:
        return None
    return _select_waterfall_profile(
        normalized_harness,
        assessments,
        model=model,
        incoming_weight=seat_load_weight(base_full_seat),
        allow_idle_ignition=allow_idle_ignition,
        home=home,
        allow_desktop_subprocess=allow_desktop_subprocess,
    )


def _build_new_seat_lease(
    assessed: ProfileRunwayAssessment,
    *,
    model: str | None,
    now: float,
) -> SeatProfileLease:
    return SeatProfileLease(
        profile_id=assessed.profile.profile_id,
        model_key=normalize_quota_model_key(model),
        pinned_at=now,
        fingerprint=assessed.profile.fingerprint,
        anchor_long_reset_at=assessed.long_resets_at or assessed.crossed_long_reset_at,
        anchor_short_reset_at=assessed.short_resets_at,
    )


def _measure_leased_seats_by_profile(
    seat_leases: Mapping[str, SeatProfileLease],
    enabled_profiles: Sequence[SavedAccountProfile],
    *,
    exclude_seat: str = "",
    normalized_harness: str | None = None,
    workflow_directory: Path | None = None,
    host_sessions: Mapping[str, Mapping[str, object]] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Return `(integer_headcount_by_profile, weighted_load_by_profile)` across live local and host sessions."""
    base_now = time.time() if now is None else now
    if host_sessions is not None and workflow_directory is not None:
        return sum_host_occupancy_seats(
            host_sessions,
            enabled_profiles,
            exclude_self_seat=(
                str(enclosing_subworkflow_root_dir(workflow_directory)),
                exclude_seat,
            ),
            now=base_now,
        )
    counts, loads = (
        read_host_sibling_seat_occupancy(
            normalized_harness,
            exclude_session_directory=workflow_directory,
            enabled_profiles=enabled_profiles,
            home=home,
            now=base_now,
        )
        if normalized_harness is not None
        else ({}, {})
    )
    for seat_key, lease in seat_leases.items():
        if (
            seat_key != exclude_seat
            and not is_seat_lease_stale(lease, now=base_now)
            and (matched := resolve_leased_profile(enabled_profiles, lease)) is not None
        ):
            pid = matched.profile_id
            counts[pid] = counts.get(pid, 0) + 1
            loads[pid] = round(loads.get(pid, 0.0) + seat_load_weight(seat_key), 4)
    return counts, loads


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
    return match_saved_profile(pool.enabled_profiles, target_token) if target_token else None
