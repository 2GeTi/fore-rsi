# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped OAuth profile pool persistence, stat-signature caching, and CLI `--account-profile` specs.

Owns `<session>/runtime/harnesses/<agy|codex|claude|pi>/oauth_profiles.json` (`0o600`), cross-scope
policy inheritance across outer `rsi-default` and managed inner runs, CLI `--account-profile`
validation/application (including `@expires=<YYYY-MM-DD|ISO|none>` subscription cutoffs), and
package-internal lease storage helpers consumed by `seat_routing`, `pool_health`, and `pool_snapshot`.
"""

from __future__ import annotations

import asyncio
import math
import os
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from forersi.agent_runtimes.quota_monitor import is_profile_quota_healthy
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object
from forersi.utils.process import is_pid_alive, process_create_time
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    find_managed_inner_directories,
    read_parent_outer_session_dir,
)
from forersi.workflow_runtimes.types import WorkflowState

from .inspection import (
    AGY_FILE_TOKEN_FILENAME,
    AGY_UNIFIED_TOKEN_FILENAME,
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    default_harness_config_dir,
    desktop_agy_keychain_cache_generation,
    desktop_agy_watch_paths,
    is_local_desktop_host,
    resolve_host_home,
    state_root_for_home,
)
from .profiles import (
    AGY_MEMBERSHIP_LEDGER_ENV_VAR,
    DEFAULT_PROFILE_METADATA_FILENAME,
    SavedAccountProfile,
    list_account_profiles,
    parse_subscription_expiry_timestamp,
    pi_profile_model_tier,
    resolve_agy_membership_ledger_path,
    set_account_profile_subscription_expiry,
)
from .provisioning import (
    PROFILE_METADATA_FILENAME,
    active_account_profile_id,
    isolated_profiles_directory,
)
from .quota_state import harness_model_matches_quota_key
from .session_keys import (
    HOST_OCCUPANCY_STALE_SECONDS,
    SESSION_API_KEYS_FILENAME,
    SESSION_SINGLE_API_KEY_FILENAME,
    candidate_session_harness_dirs,
    describe_session_auth,
    match_seat_assignment,
    mutate_locked_private_json,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
    read_cached_private_json,
    resolve_owning_pool_session_dir,
    session_harness_dir,
)

__all__ = [
    "HOST_ACTIVE_OCCUPANCY_FILENAME",
    "HOST_OCCUPANCY_STALE_SECONDS",
    "SESSION_OAUTH_PROFILES_FILENAME",
    "CliAccountProfileSpec",
    "SeatProfileLease",
    "SessionOAuthPoolSnapshot",
    "apply_cli_session_account_profiles",
    "clear_session_host_occupancy",
    "configure_session_oauth_profiles",
    "describe_session_oauth_pool",
    "export_session_account_profile_specs",
    "has_healthy_session_oauth_profile",
    "host_active_occupancy_path",
    "is_seat_lease_stale",
    "list_session_enabled_profiles",
    "ordered_session_oauth_profiles_for_auth",
    "parse_cli_account_profile_specs",
    "probe_session_oauth_pool_login",
    "read_host_sibling_seat_occupancy",
    "release_session_seat_lease",
    "seat_lease_activity_timestamp",
    "seat_load_weight",
    "seed_child_session_oauth_profiles",
    "session_oauth_state_signature",
    "set_session_profile_enabled",
    "sync_session_host_occupancy",
    "touch_session_seat_lease",
    "validate_cli_account_profile_specs",
]

SESSION_OAUTH_PROFILES_FILENAME = "oauth_profiles.json"
HOST_ACTIVE_OCCUPANCY_FILENAME = "active_occupancy.json"
_HOST_OCCUPANCY_HEARTBEAT_INTERVAL_SECONDS = 120.0
_HOST_OCCUPANCY_FRESHNESS_BUCKET_SECONDS = 600.0
_LIGHT_CONTROL_SEAT_WEIGHT = 0.15
_HEAVY_EXECUTION_SEAT_WEIGHT = 1.0
_LIGHT_CONTROL_SEAT_ROLES: frozenset[str] = frozenset(
    {
        "coordinator",
        "coordinators",
        "watchdog",
        "watchdogs",
        "supervisor",
        "supervisors",
        "knowledge",
        "checker",
        "checkers",
        "auditor",
        "auditors",
        "reviewer",
        "reviewers",
        "monitor",
        "monitors",
    }
)
INNER_TASK_ONLY_WORKGROUPS: frozenset[str] = frozenset(
    {"explorers", "explorer", "experimenters", "experimenter"}
)
UNPIN_ASSIGNMENT_TOKENS: frozenset[str] = frozenset({"all", "*", "-", "none"})
_ALL_OAUTH_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
_EXPIRY_CLEAR_TOKENS: frozenset[str] = frozenset({"", "none", "null", "clear", "-"})
_EXPIRY_DIRECTIVE_MARKER = "@expires="
_HARNESS_SPEC_ALIASES: frozenset[str] = frozenset(
    {"agy", "antigravity", "codex", "claude", "claude_code", "pi"}
)
_MAX_SEAT_RESOLUTION_CACHE_ENTRIES = 512
_SEAT_RESOLUTION_CACHE_TTL_SECONDS = 5.0

_SEAT_RESOLUTION_CACHE_LOCK = threading.Lock()
_SEAT_RESOLUTION_CACHE: OrderedDict[
    tuple[str, Path, str, str, Path | None],
    tuple[tuple[object, ...], float, str],
] = OrderedDict()
_SEAT_WATCH_PATHS_CACHE: OrderedDict[
    tuple[str, Path, Path | None],
    tuple[str, ...],
] = OrderedDict()
_HOST_OCCUPANCY_WRITE_LOCK = threading.Lock()
_HOST_OCCUPANCY_WRITE_CACHE: OrderedDict[
    tuple[str, str, Path | None],
    tuple[float, tuple[tuple[str, str, str, float, int], ...]],
] = OrderedDict()
_PROCESS_IDENTITY_CACHE: tuple[int, float | None] | None = None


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


@dataclass(frozen=True, slots=True)
class CliAccountProfileSpec:
    """Parsed `--account-profile` pool subset, seat pins, and subscription-expiry declarations."""

    enabled_profile_ids: tuple[str, ...]
    assignments: dict[str, str]
    subscription_expiries: dict[str, str | None] = field(default_factory=dict)


# -------------------------------------------------------------------------
# Pure read-only pool inspection, login ordering, and stat-signature tracking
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
    policy_data, local_data = _locate_policy_and_lease_pool_payloads(normalized, session_directory)
    if not policy_data and not local_data:
        return SessionOAuthPoolSnapshot(normalized, False, (), all_profiles, {}, {}, 0.0, 0.0)

    restrict, configured_ids = _parse_enabled_profiles_field(policy_data.get("enabled_profiles"))
    assignments = _resolve_scoped_assignments_for_session(
        normalized,
        session_directory,
        local_data=local_data,
    )
    seat_leases = parse_seat_leases_field(local_data.get("seat_leases"))
    updated_at = max(
        parse_optional_float(policy_data.get("updated_at")) or 0.0,
        parse_optional_float(local_data.get("updated_at")) or 0.0,
    )
    pool_configured_at = parse_optional_float(policy_data.get("pool_configured_at")) or 0.0
    if restrict:
        enabled_list: list[SavedAccountProfile] = []
        seen_ids: set[str] = set()
        for token in configured_ids:
            matched = match_saved_profile(all_profiles, token)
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
    """Return whether at least one enabled profile in `session_directory`'s pool is healthy for `model`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return False
    base_now = time.time() if now is None else now
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=base_now)
    return any(
        is_profile_quota_healthy(normalized, cand, model=model, home=home, now=base_now)
        for cand in pool.enabled_profiles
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
                any(
                    harness_model_matches_quota_key(
                        normalized,
                        model,
                        k,
                        profile_id=prof.profile_id,
                        profile_dir=prof.config_directory,
                        is_default_profile=(prof.profile_id == "default"),
                        home=home,
                    )
                    for k, _ in prof.exhausted_models
                ),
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
    return False if restricted else await probe_profile(None)


def session_oauth_state_signature(
    session_directory: Path,
    *,
    include_host_profiles: bool = True,
    home: Path | None = None,
) -> tuple[object, ...]:
    """Capture an `O(1)` stat-signature over session OAuth pool files and optional local quota state."""
    local_root = enclosing_subworkflow_root_dir(session_directory)
    coupled_dirs = resolve_coupled_oauth_session_dirs(local_root)
    if local_root not in coupled_dirs:
        coupled_dirs = (local_root, *coupled_dirs)
    session_files = [
        str(session_harness_dir(harness, sdir) / fname)
        for sdir in coupled_dirs
        for harness in _ALL_OAUTH_HARNESS_KEYS
        for fname in (
            SESSION_OAUTH_PROFILES_FILENAME,
            SESSION_API_KEYS_FILENAME,
            SESSION_SINGLE_API_KEY_FILENAME,
        )
    ]
    file_sigs = tuple(_fast_stat_pair(p) for p in session_files)
    if not include_host_profiles:
        return file_sigs
    host_sigs = tuple(
        build_seat_resolution_signature(harness, local_root, home=home)
        for harness in _ALL_OAUTH_HARNESS_KEYS
    )
    return (file_sigs, host_sigs)


# -------------------------------------------------------------------------
# Pool membership mutations, child seeding, and CLI `--account-profile` specs
# -------------------------------------------------------------------------


def configure_session_oauth_profiles(
    harness_key: str,
    session_directory: Path,
    *,
    enabled_profile_ids: Sequence[str] | None = None,
    assignments: Mapping[str, str] | None = None,
    preserve_healthy_leases: bool = True,
    defer_lease_rebind_seats: Collection[str] = (),
    sync_coupled_sessions: bool = True,
    home: Path | None = None,
) -> SessionOAuthPoolSnapshot:
    """Configure enabled OAuth `profile_id` subset and/or seat `assignments` for `session_directory`."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated OAuth account profiles.")
    target_session = enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    deferred_seats = {s.strip().lower() for s in defer_lease_rebind_seats if s and s.strip()}
    synced_enabled_payload: list[str] | None = None
    clear_enabled_restriction = False

    pool_file = session_harness_dir(normalized, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        if enabled_profile_ids is not None:
            cleaned_ids: list[str] = []
            for raw_tok in enabled_profile_ids:
                if not isinstance(raw_tok, str) or not (tok := raw_tok.strip()):
                    continue
                if tok.lower() in ("all", "*"):
                    cleaned_ids = ["all"]
                    break
                matched = match_saved_profile(all_saved, tok)
                canonical = matched.profile_id if matched is not None else tok
                if canonical not in cleaned_ids:
                    cleaned_ids.append(canonical)
            if cleaned_ids == ["all"]:
                payload.pop("enabled_profiles", None)
                clear_enabled_restriction = True
            else:
                payload["enabled_profiles"] = cleaned_ids
                synced_enabled_payload = list(cleaned_ids)

        cleaned_assign: dict[str, str] | None = None
        if assignments is not None:
            cleaned_assign = {}
            for raw_seat, raw_target in assignments.items():
                seat_key = str(raw_seat).strip().lower()
                target_tok = str(raw_target).strip()
                if not seat_key or not target_tok or target_tok.lower() in UNPIN_ASSIGNMENT_TOKENS:
                    continue
                matched = match_saved_profile(all_saved, target_tok)
                cleaned_assign[seat_key] = matched.profile_id if matched is not None else target_tok
            if cleaned_assign:
                payload["assignments"] = cleaned_assign
            else:
                payload.pop("assignments", None)

        raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
        if not preserve_healthy_leases:
            raw_leases.clear()
        else:
            if isinstance(enabled_list := payload.get("enabled_profiles"), list):
                _prune_disallowed_leases(raw_leases, all_saved, enabled_list)
            if cleaned_assign is not None:
                for seat_key, lease in list(raw_leases.items()):
                    if seat_key in deferred_seats:
                        continue
                    wg_part, _, ag_part = seat_key.partition("/")
                    if not ag_part:
                        wg_part, ag_part = "", seat_key
                    _, clean_ag, base_ag, base_full = normalize_member_base_seat(wg_part, ag_part)
                    assigned_tok = match_seat_assignment(
                        cleaned_assign,
                        clean_group=wg_part,
                        clean_agent=clean_ag,
                        base_agent=base_ag,
                        base_full_seat=base_full,
                    )
                    if (
                        assigned_tok
                        and (target_prof := match_saved_profile(all_saved, assigned_tok))
                        is not None
                    ):
                        leased_prof = resolve_leased_profile(all_saved, lease)
                        if leased_prof is None or leased_prof.profile_id != target_prof.profile_id:
                            raw_leases[seat_key] = SeatProfileLease(
                                profile_id=target_prof.profile_id,
                                model_key=lease.model_key,
                                pinned_at=base_now,
                                fingerprint=target_prof.fingerprint,
                            )
        write_or_clear_leases(payload, raw_leases)
        if enabled_profile_ids is not None:
            payload["pool_configured_at"] = base_now
        payload["updated_at"] = base_now
        mirrored_leases = dict(raw_leases)

    sync_session_host_occupancy(
        normalized,
        target_session,
        mirrored_leases,
        home=home,
        now=base_now,
    )

    if sync_coupled_sessions and enabled_profile_ids is not None:
        for coupled_dir in resolve_coupled_oauth_session_dirs(target_session):
            if coupled_dir != target_session and coupled_dir.is_dir():
                _mirror_enabled_profiles_to_session(
                    normalized,
                    coupled_dir,
                    all_saved=all_saved,
                    enabled_ids=None if clear_enabled_restriction else synced_enabled_payload,
                    now=base_now,
                )
    invalidate_seat_resolution_cache()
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
        filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
        prefer_enclosing_root=True,
    )
    clean_target = profile_id.strip()
    all_ids = [p.profile_id for p in list_account_profiles(normalized, home=home)]
    active_ids = [
        p.profile_id
        for p in describe_session_oauth_pool(normalized, owning_session, home=home).enabled_profiles
    ]
    if enabled:
        if clean_target not in active_ids:
            active_ids.append(clean_target)
    else:
        active_ids = [pid for pid in active_ids if pid != clean_target]
        if not active_ids:
            raise ValueError("Keep at least one account profile enabled in the session pool.")

    return configure_session_oauth_profiles(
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
) -> dict[str, CliAccountProfileSpec]:
    """Parse `--account-profile` tokens into `{normalized_harness: CliAccountProfileSpec}`.

    Supports three composable forms per harness prefix (`agy:`, `codex:`, `claude:`, `pi:`):
      - `<profile_id>[,...]` or `all` to restrict or reset the session's enabled OAuth pool;
      - `<seat>=<profile_id>` (`<seat>=all` to unpin) to pin one logical seat;
      - `<profile_id>@expires=<YYYY-MM-DD|ISO|none>` to set or clear permanent subscription cutoff.
    """
    fallback_harness = normalize_budget_harness_key(default_harness)
    parsed: dict[str, tuple[list[str], dict[str, str], dict[str, str | None]]] = {}

    for raw_entry in specs:
        for raw_spec in raw_entry.split(";"):
            if not (token := raw_spec.strip()):
                continue
            target_harness, body = fallback_harness, token
            colon_idx = token.find(":")
            if colon_idx != -1 and not any(ch in token[:colon_idx] for ch in (",", "=", "@", "/")):
                prefix, remainder = token[:colon_idx], token[colon_idx + 1 :]
                if prefix.strip().lower() not in _HARNESS_SPEC_ALIASES:
                    raise ValueError(
                        f"Unknown harness prefix {prefix!r} in --account-profile {token!r} "
                        "(expected agy, codex, claude, or pi)."
                    )
                target_harness = normalize_budget_harness_key(prefix.strip())
                body = remainder.strip()
            if target_harness not in ISOLATED_PROFILE_HARNESSES:
                raise ValueError(
                    f"Harness {target_harness!r} does not support --account-profile isolation."
                )
            if not body:
                raise ValueError(f"--account-profile {token!r} is missing a profile identifier.")

            enabled_ids, assignments, expiries = parsed.setdefault(target_harness, ([], {}, {}))
            for item in (part.strip() for part in body.split(",") if part.strip()):
                lowered_item = item.lower()
                if (exp_idx := lowered_item.rfind(_EXPIRY_DIRECTIVE_MARKER)) != -1:
                    prof_tok = item[:exp_idx].strip()
                    raw_exp = item[exp_idx + len(_EXPIRY_DIRECTIVE_MARKER) :].strip()
                    if not prof_tok or not raw_exp:
                        raise ValueError(
                            f"Invalid expiry declaration {item!r} in --account-profile "
                            "(expected <profile>@expires=<YYYY-MM-DD|ISO|none>)."
                        )
                    if raw_exp.lower() in _EXPIRY_CLEAR_TOKENS:
                        expiries[prof_tok] = None
                    else:
                        parse_subscription_expiry_timestamp(raw_exp, strict=True)
                        expiries[prof_tok] = raw_exp
                elif "=" in item:
                    seat_raw, prof_raw = item.split("=", 1)
                    seat_clean, prof_clean = seat_raw.strip().lower(), prof_raw.strip()
                    if not seat_clean or not prof_clean:
                        raise ValueError(
                            f"Invalid seat assignment {item!r} in --account-profile "
                            "(expected <seat>=<profile_id> or <seat>=all to unpin)."
                        )
                    assignments[seat_clean] = (
                        "" if prof_clean.lower() in UNPIN_ASSIGNMENT_TOKENS else prof_clean
                    )
                elif item not in enabled_ids:
                    enabled_ids.append(item)

    if not parsed and any(s.strip() for s in specs):
        raise ValueError("--account-profile requires at least one valid profile identifier.")
    return {
        harness_name: CliAccountProfileSpec(
            enabled_profile_ids=tuple(enabled_ids),
            assignments=assignments,
            subscription_expiries=expiries,
        )
        for harness_name, (enabled_ids, assignments, expiries) in parsed.items()
    }


def validate_cli_account_profile_specs(
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
    home: Path | None = None,
) -> dict[str, CliAccountProfileSpec]:
    """Parse `--account-profile` specs and verify every referenced profile exists and is signed in."""
    parsed = parse_cli_account_profile_specs(specs, default_harness=default_harness)
    resolved: dict[str, CliAccountProfileSpec] = {}
    for harness_name, raw_spec in parsed.items():
        saved = list_account_profiles(harness_name, home=home)
        available_hint = (
            ", ".join(
                f"{p.profile_id} ({p.label})"
                if p.label and p.label != p.profile_id
                else p.profile_id
                for p in saved
            )
            or "no signed-in profiles saved"
        )
        canonical_enabled: list[str] = []
        for tok in raw_spec.enabled_profile_ids:
            if tok.lower() in ("all", "*"):
                if not saved:
                    raise ValueError(
                        f"No signed-in {harness_name} account profiles are available for --account-profile {tok!r}."
                    )
                canonical_enabled = ["all"]
                break
            matched = match_saved_profile(saved, tok)
            if matched is None:
                raise ValueError(
                    f"Account profile {tok!r} was not found among signed-in {harness_name} profiles ({available_hint})."
                )
            if matched.profile_id not in canonical_enabled:
                canonical_enabled.append(matched.profile_id)

        canonical_assignments: dict[str, str] = {}
        for seat_key, target_tok in raw_spec.assignments.items():
            if not target_tok:
                canonical_assignments[seat_key] = ""
                continue
            matched = match_saved_profile(saved, target_tok)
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

        canonical_expiries: dict[str, str | None] = {}
        for target_tok, raw_exp in raw_spec.subscription_expiries.items():
            matched = match_saved_profile(saved, target_tok)
            if matched is None:
                raise ValueError(
                    f"Account profile {target_tok!r} for @expires was not found among "
                    f"signed-in {harness_name} profiles ({available_hint})."
                )
            canonical_expiries[matched.profile_id] = raw_exp
            if (
                canonical_enabled
                and canonical_enabled != ["all"]
                and matched.profile_id not in canonical_enabled
            ):
                canonical_enabled.append(matched.profile_id)

        resolved[harness_name] = CliAccountProfileSpec(
            enabled_profile_ids=tuple(canonical_enabled),
            assignments=canonical_assignments,
            subscription_expiries=canonical_expiries,
        )
    return resolved


def apply_cli_session_account_profiles(
    session_directory: Path,
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
    home: Path | None = None,
) -> None:
    """Apply `--account-profile` overrides and subscription-expiry metadata prior to host spawn."""
    if not specs:
        return
    for harness_name, resolved_spec in validate_cli_account_profile_specs(
        specs,
        default_harness=default_harness,
        home=home,
    ).items():
        for target_pid, raw_exp in resolved_spec.subscription_expiries.items():
            set_account_profile_subscription_expiry(
                harness_name,
                target_pid,
                raw_exp,
                home=home,
            )
        if not resolved_spec.enabled_profile_ids and not resolved_spec.assignments:
            invalidate_seat_resolution_cache()
            continue
        existing = describe_session_oauth_pool(harness_name, session_directory, home=home)
        base_assignments = (
            {} if resolved_spec.enabled_profile_ids == ("all",) else dict(existing.assignments)
        )
        for seat_key, target_id in resolved_spec.assignments.items():
            if not target_id:
                base_assignments.pop(seat_key, None)
            else:
                base_assignments[seat_key] = target_id
        configure_session_oauth_profiles(
            harness_name,
            session_directory,
            enabled_profile_ids=resolved_spec.enabled_profile_ids or None,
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
    for harness_name in _ALL_OAUTH_HARNESS_KEYS:
        pool = describe_session_oauth_pool(harness_name, session_directory, home=home)
        if not pool.restrict_profiles and not pool.assignments:
            continue
        tokens: list[str] = []
        if pool.restrict_profiles:
            pool_ids = [p.profile_id for p in pool.enabled_profiles] or list(
                pool.configured_profile_ids
            )
            tokens.extend(pid for pid in pool_ids if pid and pid not in tokens)
        tokens.extend(
            f"{seat_key}={target_id}"
            for seat_key, target_id in sorted(pool.assignments.items())
            if seat_key and target_id
        )
        if tokens:
            prefix = "agy" if harness_name == "antigravity" else harness_name
            exported.append(f"{prefix}:{','.join(tokens)}")
    return (
        tuple(exported)
        if exported
        else tuple(spec.strip() for spec in fallback_specs if spec and spec.strip())
    )


def seed_child_session_oauth_profiles(
    parent_session_directory: Path,
    child_session_directory: Path,
    *,
    fallback_specs: Sequence[str] = (),
    default_harness: str = "pi",
    home: Path | None = None,
) -> dict[str, tuple[str, ...]]:
    """Propagate outer `enabled_profiles` pool membership and child-targeted CLI pins into an inner run."""
    resolved_parent = enclosing_subworkflow_root_dir(parent_session_directory)
    resolved_child = enclosing_subworkflow_root_dir(child_session_directory)
    if resolved_parent == resolved_child:
        return {}
    child_scope = resolved_child.name.lower()
    seeded: dict[str, tuple[str, ...]] = {}
    any_parent_policy = False
    for harness_name in _ALL_OAUTH_HARNESS_KEYS:
        policy_data, parent_local = _locate_policy_and_lease_pool_payloads(
            harness_name, resolved_parent
        )
        if not _has_explicit_oauth_policy(policy_data) and not _has_explicit_oauth_policy(
            parent_local
        ):
            continue
        any_parent_policy = True
        restrict, configured_ids = _parse_enabled_profiles_field(
            policy_data.get("enabled_profiles")
        )
        child_seeded_assignments = _extract_child_inherited_assignments(
            parse_assignments_field(parent_local.get("assignments")),
            child_scope=child_scope,
        )
        configured_ts = (
            parse_optional_float(policy_data.get("pool_configured_at"))
            or parse_optional_float(policy_data.get("updated_at"))
            or parse_optional_float(parent_local.get("updated_at"))
            or time.time()
        )
        child_pool_file = (
            session_harness_dir(harness_name, resolved_child) / SESSION_OAUTH_PROFILES_FILENAME
        )
        with mutate_locked_private_json(child_pool_file) as payload:
            if (parse_optional_float(payload.get("pool_configured_at")) or 0.0) <= configured_ts:
                if restrict:
                    payload["enabled_profiles"] = list(configured_ids)
                else:
                    payload.pop("enabled_profiles", None)
                payload["pool_configured_at"] = configured_ts
            if child_seeded_assignments and "assignments" not in payload:
                payload["assignments"] = dict(child_seeded_assignments)
            payload["updated_at"] = max(
                parse_optional_float(payload.get("updated_at")) or 0.0, configured_ts
            )
        seeded[harness_name] = configured_ids

    if not any_parent_policy and fallback_specs:
        apply_cli_session_account_profiles(
            resolved_child,
            fallback_specs,
            default_harness=default_harness,
            home=home,
        )
        for harness_name in _ALL_OAUTH_HARNESS_KEYS:
            snap = describe_session_oauth_pool(harness_name, resolved_child, home=home)
            if snap.restrict_profiles or snap.assignments:
                seeded[harness_name] = tuple(p.profile_id for p in snap.enabled_profiles)
    if seeded:
        invalidate_seat_resolution_cache()
    return seeded


# -------------------------------------------------------------------------
# Package-internal helpers shared with `seat_routing`, `pool_health`, and `pool_snapshot`
# -------------------------------------------------------------------------


def normalize_node_host_token(raw_host: str) -> str:
    """Normalize an SSH target or hostname into a short cluster node label."""
    cleaned = raw_host.strip().removeprefix("ssh://")
    if "@" in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1]
    cleaned = cleaned.split("/", 1)[0].split(":", 1)[0].strip()
    if "." in cleaned and not cleaned.replace(".", "").isdigit():
        cleaned = cleaned.split(".", 1)[0]
    return cleaned or "local"


def resolve_default_session_node_label(
    session_directory: Path | None,
    *,
    explicit_host: str | None = None,
) -> str:
    """Resolve the display host label for `session_directory` from explicit SSH host, record, or socket."""
    if explicit_host and explicit_host.strip():
        return normalize_node_host_token(explicit_host)
    if session_directory is not None:
        wf_rec = (
            read_json_object(
                session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        for key in ("remote_ssh_target", "host_name", "node_name"):
            if raw := str(wf_rec.get(key) or "").strip():
                return normalize_node_host_token(raw)
    with suppress(OSError):
        if host := socket.gethostname().strip():
            return normalize_node_host_token(host)
    return "local"


def resolve_pool_or_fallback_id(
    normalized: str,
    workflow_directory: Path | None,
    *,
    default_model: str | None,
    home: Path | None,
    now: float,
) -> tuple[SessionOAuthPoolSnapshot | None, str]:
    """Return `(pool_snapshot, "")` when OAuth pool has profiles, else `(None, fallback_profile_id)`."""
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return None, "default"
    if (
        workflow_directory is None
        or describe_session_auth(normalized, workflow_directory, default_model=default_model).mode
        == "api_key"
    ):
        return None, active_account_profile_id(normalized, home=home)
    pool = describe_session_oauth_pool(normalized, workflow_directory, home=home, now=now)
    if not pool.enabled_profiles:
        fallback = (
            SIGNED_OUT_PROFILE_ID
            if pool.restrict_profiles
            else active_account_profile_id(normalized, home=home)
        )
        return None, fallback
    return pool, ""


def build_seat_resolution_signature(
    normalized: str,
    workflow_directory: Path,
    *,
    home: Path | None,
) -> tuple[object, ...]:
    """Build a fast `os.stat` + env signature governing cached seat-to-profile resolution."""
    watched = _watched_paths_for_seat_resolution(normalized, workflow_directory, home)
    outer_dir = read_parent_outer_session_dir(workflow_directory)
    outer_watched = (
        (str(session_harness_dir(normalized, outer_dir) / SESSION_OAUTH_PROFILES_FILENAME),)
        if outer_dir is not None
        else ()
    )
    profiles_dir = isolated_profiles_directory(normalized, home=home)
    meta_stats: list[tuple[str, int, int]] = []
    if profiles_dir.is_dir():
        with suppress(OSError):
            for entry_dir in sorted(profiles_dir.iterdir()):
                if entry_dir.is_dir() and not entry_dir.name.startswith("."):
                    pair = _fast_stat_pair(str(entry_dir / PROFILE_METADATA_FILENAME))
                    if pair != (0, 0):
                        meta_stats.append((entry_dir.name, pair[0], pair[1]))
    env = os.environ
    ledger_stat = (
        _fast_stat_pair(str(resolve_agy_membership_ledger_path(home=home)))
        if normalized == "antigravity"
        else (0, 0)
    )
    return (
        env.get("AGY_ADC_AUTH"),
        env.get("GEMINI_API_KEYS"),
        env.get("GEMINI_API_KEY"),
        env.get("GOOGLE_API_KEY"),
        env.get("OPENAI_API_KEYS"),
        env.get("ANTHROPIC_API_KEYS"),
        env.get("PI_API_KEYS"),
        env.get(AGY_MEMBERSHIP_LEDGER_ENV_VAR) if normalized == "antigravity" else None,
        is_local_desktop_host() if normalized == "antigravity" else False,
        desktop_agy_keychain_cache_generation() if normalized == "antigravity" else 0,
        ledger_stat,
        tuple(_fast_stat_pair(p) for p in (*watched, *outer_watched)),
        tuple(meta_stats),
    )


def get_cached_seat_resolution(
    cache_key: tuple[str, Path, str, str, Path | None],
    *,
    signature: tuple[object, ...],
    now: float,
) -> str | None:
    """Return a cached seat `profile_id` when `signature` matches and TTL has not expired."""
    with _SEAT_RESOLUTION_CACHE_LOCK:
        cached = _SEAT_RESOLUTION_CACHE.get(cache_key)
        if (
            cached is not None
            and cached[0] == signature
            and 0.0 <= (now - cached[1]) < _SEAT_RESOLUTION_CACHE_TTL_SECONDS
        ):
            _SEAT_RESOLUTION_CACHE.move_to_end(cache_key)
            return cached[2]
    return None


def store_cached_seat_resolution(
    cache_key: tuple[str, Path, str, str, Path | None],
    *,
    signature: tuple[object, ...],
    now: float,
    profile_id: str,
) -> None:
    """Store one bounded stat-signature-keyed seat resolution entry under the module lock."""
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_RESOLUTION_CACHE[cache_key] = (signature, now, profile_id)
        _SEAT_RESOLUTION_CACHE.move_to_end(cache_key)
        while len(_SEAT_RESOLUTION_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
            _SEAT_RESOLUTION_CACHE.popitem(last=False)


def invalidate_seat_resolution_cache() -> None:
    """Clear the process-local seat resolution LRU cache after any pool or expiry mutation."""
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_RESOLUTION_CACHE.clear()


def resolve_leased_profile(
    profiles: Sequence[SavedAccountProfile],
    lease: SeatProfileLease,
) -> SavedAccountProfile | None:
    """Resolve `lease` against `profiles`, preferring durable account `fingerprint` over `profile_id`."""
    if lease.fingerprint:
        return next((p for p in profiles if p.fingerprint == lease.fingerprint), None)
    return next((p for p in profiles if p.profile_id == lease.profile_id), None)


def match_saved_profile(
    profiles: Sequence[SavedAccountProfile],
    token: str,
) -> SavedAccountProfile | None:
    """Match a profile ID or case-insensitive email/label against `profiles`."""
    if not (clean := token.strip()):
        return None
    lowered = clean.lower()
    return next(
        (p for p in profiles if p.profile_id == clean or p.label.strip().lower() == lowered),
        None,
    )


def enclosing_subworkflow_root_dir(session_directory: Path) -> Path:
    """Walk out of nested `subworkflows/` directories to the enclosing session root."""
    current = session_directory.expanduser().resolve()
    for _ in range(4):
        if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            break
        current = current.parent.parent
    return current


def resolve_coupled_oauth_session_dirs(session_directory: Path) -> tuple[Path, ...]:
    """Return the outer session and all managed inner directories sharing pool membership."""
    resolved = enclosing_subworkflow_root_dir(session_directory)
    outer_dir = read_parent_outer_session_dir(resolved) or resolved
    ordered: list[Path] = []
    for candidate in (outer_dir, *find_managed_inner_directories(outer_dir)):
        if candidate not in ordered and candidate.is_dir():
            ordered.append(candidate)
    return tuple(ordered)


def parse_assignments_field(raw_value: object) -> dict[str, str]:
    """Parse sanitized `assignments` mapping from `oauth_profiles.json`."""
    if not isinstance(raw_value, Mapping):
        return {}
    return {
        k.strip().lower(): v.strip()
        for k, v in raw_value.items()
        if isinstance(k, str)
        and isinstance(v, str)
        and k.strip()
        and v.strip()
        and v.strip().lower() not in UNPIN_ASSIGNMENT_TOKENS
    }


def parse_seat_leases_field(raw_value: object) -> dict[str, SeatProfileLease]:
    """Parse `seat_leases` mapping from `oauth_profiles.json` into typed `SeatProfileLease` objects."""
    if not isinstance(raw_value, Mapping):
        return {}
    return {
        seat_key.strip().lower(): SeatProfileLease(
            profile_id=pid,
            model_key=str(entry.get("model_key") or "*").strip() or "*",
            pinned_at=parse_optional_float(entry.get("pinned_at")) or 0.0,
            fingerprint=str(entry.get("fingerprint") or "").strip(),
            anchor_long_reset_at=_opt_int(entry.get("anchor_long_reset_at")),
            anchor_short_reset_at=_opt_int(entry.get("anchor_short_reset_at")),
            post_long_reset_turn_at=parse_optional_float(entry.get("post_long_reset_turn_at")),
            last_turn_at=parse_optional_float(entry.get("last_turn_at")),
        )
        for seat_key, entry in raw_value.items()
        if isinstance(seat_key, str)
        and seat_key.strip()
        and isinstance(entry, Mapping)
        and (pid := str(entry.get("profile_id") or "").strip())
    }


def serialize_seat_leases(leases: Mapping[str, SeatProfileLease]) -> dict[str, dict[str, object]]:
    """Serialize `SeatProfileLease` records into compact deterministic JSON dicts."""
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


def write_or_clear_leases(
    payload: dict[str, object],
    raw_leases: Mapping[str, SeatProfileLease],
) -> None:
    """Persist non-empty `seat_leases` into `payload` or remove the key when empty."""
    if raw_leases:
        payload["seat_leases"] = serialize_seat_leases(raw_leases)
    else:
        payload.pop("seat_leases", None)


def persist_seat_lease(
    normalized_harness: str,
    workflow_directory: Path,
    base_full_seat: str,
    lease: SeatProfileLease,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> None:
    """Atomically write one updated `SeatProfileLease` into `oauth_profiles.json` and mirror host occupancy."""
    target_session = enclosing_subworkflow_root_dir(workflow_directory)
    pool_file = (
        session_harness_dir(normalized_harness, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    )
    now_ts = time.time() if now is None else now
    mirrored_leases: dict[str, SeatProfileLease] | None = None
    with mutate_locked_private_json(pool_file) as payload:
        leases = parse_seat_leases_field(payload.get("seat_leases"))
        if leases.get(base_full_seat) != lease:
            leases[base_full_seat] = lease
            payload["seat_leases"] = serialize_seat_leases(leases)
            payload["updated_at"] = now_ts
        mirrored_leases = dict(leases)
    if mirrored_leases is not None:
        sync_session_host_occupancy(
            normalized_harness,
            target_session,
            mirrored_leases,
            home=home,
            now=now_ts,
        )
    invalidate_seat_resolution_cache()


def seat_load_weight(seat_key: str) -> float:
    """Assign light concurrency weight (`0.15`) to low-burn control seats vs `1.0` for heavy workers."""
    cleaned = seat_key.strip().lower()
    if ":" in cleaned:
        cleaned = cleaned.rsplit(":", 1)[-1]
    wg_part, _, ag_part = cleaned.partition("/")
    candidates = [wg_part] if ag_part else [cleaned]
    if ag_part:
        candidates.append(ag_part)
    for part in candidates:
        stem = parse_member_seat_and_generation(part)[0].strip().lower()
        base_token = stem.split("-", 1)[0].split("_", 1)[0]
        if (
            part in _LIGHT_CONTROL_SEAT_ROLES
            or stem in _LIGHT_CONTROL_SEAT_ROLES
            or base_token in _LIGHT_CONTROL_SEAT_ROLES
        ):
            return _LIGHT_CONTROL_SEAT_WEIGHT
    return _HEAVY_EXECUTION_SEAT_WEIGHT


def host_active_occupancy_path(
    normalized_harness: str,
    *,
    home: Path | None = None,
) -> Path:
    """Return `<state_root>/account_profiles/<harness>/active_occupancy.json`."""
    return (
        state_root_for_home(home)
        / "account_profiles"
        / normalized_harness
        / HOST_ACTIVE_OCCUPANCY_FILENAME
    )


def _current_process_identity() -> tuple[int, float | None]:
    """Return cached `(pid, create_time)` for the current process so dead/recycled PIDs prune cleanly."""
    global _PROCESS_IDENTITY_CACHE
    pid = os.getpid()
    if _PROCESS_IDENTITY_CACHE is not None and _PROCESS_IDENTITY_CACHE[0] == pid:
        return _PROCESS_IDENTITY_CACHE
    create_time: float | None = None
    with suppress(ImportError, OSError):
        import psutil

        create_time = round(process_create_time(psutil.Process(pid)), 3)
    _PROCESS_IDENTITY_CACHE = (pid, create_time)
    return _PROCESS_IDENTITY_CACHE


def _pid_is_live_non_zombie(
    raw_pid: int,
    *,
    expected_create_time: float | None = None,
) -> tuple[bool, float | None]:
    """Return `(is_live, live_create_time)` while rejecting dead, recycled, or Linux zombie PIDs."""
    if raw_pid <= 0:
        return (False, None)
    if raw_pid == os.getpid():
        _, self_ct = _current_process_identity()
        return (True, self_ct)
    if not is_pid_alive(raw_pid):
        return (False, None)
    try:
        import psutil

        proc = psutil.Process(raw_pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return (False, None)
        live_ct = round(process_create_time(proc), 3)
        if expected_create_time is not None and abs(live_ct - expected_create_time) > 5.0:
            return (False, None)
        return (True, live_ct)
    except ImportError:
        return (True, expected_create_time)
    except Exception as exc:
        if type(exc).__name__ in ("NoSuchProcess", "ZombieProcess"):
            return (False, None)
        return (True, expected_create_time)


def _resolve_session_host_process_identity(
    session_directory: Path,
    existing_entry: Mapping[str, object] | None,
    *,
    now: float,
) -> tuple[int, float | None]:
    """Resolve the authoritative live workflow host `(pid, create_time)` instead of short-lived CLI PIDs."""
    wf_rec = (
        read_json_object(
            session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    raw_host_pid = wf_rec.get("pid")
    if (
        wf_rec.get("state") == WorkflowState.RUNNING.value
        and isinstance(raw_host_pid, int)
        and not isinstance(raw_host_pid, bool)
        and raw_host_pid > 0
    ):
        host_ct_hint = parse_optional_float(wf_rec.get("process_created_at"))
        live, live_ct = _pid_is_live_non_zombie(raw_host_pid, expected_create_time=host_ct_hint)
        if live:
            return (raw_host_pid, live_ct)
    if existing_entry is not None and _is_host_occupancy_session_live(existing_entry, now=now):
        existing_pid = existing_entry.get("pid")
        if isinstance(existing_pid, int) and not isinstance(existing_pid, bool) and existing_pid > 0:
            return (existing_pid, parse_optional_float(existing_entry.get("pid_create_time")))
    return _current_process_identity()


def _is_host_occupancy_session_live(entry: Mapping[str, object], *, now: float) -> bool:
    """Return `True` when a host occupancy session entry belongs to a live, non-stale process."""
    updated_at = parse_optional_float(entry.get("updated_at"))
    if updated_at is None or (now - updated_at) > HOST_OCCUPANCY_STALE_SECONDS:
        return False
    raw_pid = entry.get("pid")
    if not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 0:
        return False
    recorded_ct = parse_optional_float(entry.get("pid_create_time"))
    live, _ = _pid_is_live_non_zombie(raw_pid, expected_create_time=recorded_ct)
    return live


def seat_lease_activity_timestamp(lease: SeatProfileLease) -> float:
    """Return the latest positive finite activity epoch recorded on `lease`, or `0.0` when unset."""
    candidates = [
        float(ts)
        for ts in (lease.last_turn_at, lease.pinned_at)
        if ts is not None and math.isfinite(ts) and ts > 0.0
    ]
    return max(candidates) if candidates else 0.0


def is_seat_lease_stale(
    lease: SeatProfileLease,
    *,
    now: float,
    stale_seconds: float = HOST_OCCUPANCY_STALE_SECONDS,
) -> bool:
    """Return `True` when `lease` has no positive activity timestamp within `stale_seconds` of `now`."""
    activity_ts = seat_lease_activity_timestamp(lease)
    return activity_ts <= 0.0 or (now - activity_ts) > stale_seconds


def _evict_host_occupancy_write_cache(
    normalized_harness: str,
    session_key: str,
    *,
    home: Path | None,
) -> None:
    """Evict cached host-occupancy write signatures for `(normalized_harness, session_key, home)`."""
    with _HOST_OCCUPANCY_WRITE_LOCK:
        for cached_key in [
            k
            for k in _HOST_OCCUPANCY_WRITE_CACHE
            if k[0] == normalized_harness
            and k[2] == home
            and (k[1] == session_key or k[1].startswith(f"{session_key}|"))
        ]:
            _HOST_OCCUPANCY_WRITE_CACHE.pop(cached_key, None)


def release_session_seat_lease(
    harness_key: str,
    session_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    """Remove a retired/closed member seat from both `oauth_profiles.json` and host `active_occupancy.json`.

    Called off the event loop when a member closes with `retire=True` (and no live same-seat peer
    remains on the same harness) or when an unspawned over-quota seat is archived as retired.
    Handles both multi-profile sessions (`oauth_profiles.json["seat_leases"]`) and single-profile
    sessions whose seat occupancy lives solely inside host `active_occupancy.json`.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or session_directory is None:
        return False
    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    if not base_full_seat:
        return False

    base_now = time.time() if now is None else now
    target_session = enclosing_subworkflow_root_dir(session_directory)
    session_key = str(target_session)
    pool_file = session_harness_dir(normalized, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    occ_path = host_active_occupancy_path(normalized, home=home)

    removed_from_pool = False
    remaining_leases: dict[str, SeatProfileLease] | None = None
    if pool_file.is_file():
        cached_pool = read_cached_private_json(pool_file)
        cached_leases = (
            cached_pool.get("seat_leases") if isinstance(cached_pool, Mapping) else None
        )
        if isinstance(cached_leases, Mapping) and base_full_seat in cached_leases:
            with (
                suppress(OSError, TimeoutError),
                mutate_locked_private_json(pool_file, timeout_seconds=1.5) as payload,
            ):
                raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
                if raw_leases.pop(base_full_seat, None) is not None:
                    write_or_clear_leases(payload, raw_leases)
                    payload["updated_at"] = base_now
                    removed_from_pool = True
                remaining_leases = dict(raw_leases)

    removed_from_host = False
    if removed_from_pool and remaining_leases is not None:
        _evict_host_occupancy_write_cache(normalized, session_key, home=home)
        sync_session_host_occupancy(
            normalized,
            target_session,
            remaining_leases,
            home=home,
            now=base_now,
        )
        removed_from_host = True
    elif occ_path.is_file():
        cached_occ = read_cached_private_json(occ_path)
        cached_sessions = (
            cached_occ.get("sessions") if isinstance(cached_occ, Mapping) else None
        )
        cached_self = (
            cached_sessions.get(session_key) if isinstance(cached_sessions, Mapping) else None
        )
        cached_seats = cached_self.get("seats") if isinstance(cached_self, Mapping) else None
        if isinstance(cached_seats, Mapping) and base_full_seat in cached_seats:
            _evict_host_occupancy_write_cache(normalized, session_key, home=home)
            with (
                suppress(OSError, TimeoutError),
                mutate_locked_private_json(occ_path, timeout_seconds=1.0) as payload,
            ):
                raw_sessions = payload.get("sessions")
                if isinstance(raw_sessions, Mapping):
                    sessions: dict[str, dict[str, object]] = {}
                    for raw_key, raw_entry in raw_sessions.items():
                        if not isinstance(raw_key, str) or not isinstance(raw_entry, Mapping):
                            continue
                        if raw_key != session_key:
                            if _is_host_occupancy_session_live(raw_entry, now=base_now):
                                sessions[raw_key] = dict(raw_entry)
                            continue
                        raw_seats = raw_entry.get("seats")
                        if not isinstance(raw_seats, Mapping):
                            continue
                        kept_seats: dict[str, dict[str, object]] = {}
                        for raw_sk, raw_sv in raw_seats.items():
                            if not isinstance(raw_sk, str) or not isinstance(raw_sv, Mapping):
                                continue
                            if raw_sk == base_full_seat:
                                removed_from_host = True
                                continue
                            sv_ts = parse_optional_float(raw_sv.get("updated_at"))
                            if sv_ts is None or (base_now - sv_ts) > HOST_OCCUPANCY_STALE_SECONDS:
                                continue
                            kept_seats[raw_sk] = dict(raw_sv)
                        if kept_seats:
                            updated_entry = dict(raw_entry)
                            updated_entry["updated_at"] = round(base_now, 3)
                            updated_entry["seats"] = kept_seats
                            sessions[session_key] = updated_entry
                    if removed_from_host:
                        payload["version"] = 1
                        payload["sessions"] = sessions

    if removed_from_pool or removed_from_host:
        invalidate_seat_resolution_cache()
        return True
    return False


def touch_session_seat_lease(
    harness_key: str,
    session_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    profile_id: str | None = None,
    model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> bool:
    """Refresh only this active seat's heartbeat timestamp during long-running turns.

    Called off the event loop by `BaseAgent.stream_inflight_turn_usage` so genuinely active turns
    running longer than `HOST_OCCUPANCY_STALE_SECONDS` stay counted in `active_occupancy.json`
    without resurrecting any stale sibling or retired seats.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or session_directory is None:
        return False
    if describe_session_auth(normalized, session_directory, default_model=model).mode == "api_key":
        return False
    _, _, _, base_full_seat = normalize_member_base_seat(workgroup_name, agent_name)
    if not base_full_seat:
        return False

    base_now = time.time() if now is None else now
    target_session = enclosing_subworkflow_root_dir(session_directory)
    pool_file = session_harness_dir(normalized, target_session) / SESSION_OAUTH_PROFILES_FILENAME
    if pool_file.is_file():
        cached_pool = read_cached_private_json(pool_file)
        cached_leases = parse_seat_leases_field(
            cached_pool.get("seat_leases") if isinstance(cached_pool, Mapping) else None
        )
        if (existing := cached_leases.get(base_full_seat)) is not None:
            existing_ts = seat_lease_activity_timestamp(existing)
            if existing_ts > 0.0 and (base_now - existing_ts) < _HOST_OCCUPANCY_HEARTBEAT_INTERVAL_SECONDS:
                return False
            mirrored_leases: dict[str, SeatProfileLease] | None = None
            with (
                suppress(OSError, TimeoutError),
                mutate_locked_private_json(pool_file, timeout_seconds=1.5) as payload,
            ):
                leases = parse_seat_leases_field(payload.get("seat_leases"))
                if (live_lease := leases.get(base_full_seat)) is None:
                    return False
                live_ts = seat_lease_activity_timestamp(live_lease)
                if (
                    live_ts > 0.0
                    and (base_now - live_ts) < _HOST_OCCUPANCY_HEARTBEAT_INTERVAL_SECONDS
                ):
                    return False
                leases[base_full_seat] = SeatProfileLease(
                    profile_id=live_lease.profile_id,
                    model_key=live_lease.model_key,
                    pinned_at=live_lease.pinned_at or base_now,
                    fingerprint=live_lease.fingerprint,
                    anchor_long_reset_at=live_lease.anchor_long_reset_at,
                    anchor_short_reset_at=live_lease.anchor_short_reset_at,
                    post_long_reset_turn_at=live_lease.post_long_reset_turn_at,
                    last_turn_at=base_now,
                )
                payload["seat_leases"] = serialize_seat_leases(leases)
                payload["updated_at"] = base_now
                mirrored_leases = dict(leases)
            if mirrored_leases is not None:
                sync_session_host_occupancy(
                    normalized,
                    target_session,
                    mirrored_leases,
                    home=home,
                    now=base_now,
                )
                invalidate_seat_resolution_cache()
                return True
            return False

    pool = describe_session_oauth_pool(normalized, target_session, home=home, now=base_now)
    if len(pool.enabled_profiles) == 1:
        only_profile = pool.enabled_profiles[0]
        if profile_id and profile_id != only_profile.profile_id:
            return False
        sync_session_host_occupancy(
            normalized,
            target_session,
            {
                base_full_seat: SeatProfileLease(
                    profile_id=only_profile.profile_id,
                    model_key="*",
                    pinned_at=base_now,
                    fingerprint=only_profile.fingerprint,
                    last_turn_at=base_now,
                )
            },
            merge_existing_seats=True,
            home=home,
            now=base_now,
        )
        return True
    return False


def sync_session_host_occupancy(
    normalized_harness: str,
    session_directory: Path,
    leases: Mapping[str, SeatProfileLease],
    *,
    merge_existing_seats: bool = False,
    home: Path | None = None,
    now: float | None = None,
) -> None:
    """Mirror this session's active, non-stale `seat_leases` into host `active_occupancy.json`."""
    if normalized_harness not in ISOLATED_PROFILE_HARNESSES:
        return
    base_now = time.time() if now is None else now
    target_session = enclosing_subworkflow_root_dir(session_directory)
    session_key = str(target_session)
    occ_path = host_active_occupancy_path(normalized_harness, home=home)

    seats_payload: dict[str, dict[str, object]] = {}
    sig_rows: list[tuple[str, str, str, float, int]] = []
    for seat_key in sorted(leases):
        lease = leases[seat_key]
        seat_ts = seat_lease_activity_timestamp(lease)
        if seat_ts <= 0.0 or (base_now - seat_ts) > HOST_OCCUPANCY_STALE_SECONDS:
            continue
        weight = round(seat_load_weight(seat_key), 4)
        row: dict[str, object] = {
            "profile_id": lease.profile_id,
            "weight": weight,
            "updated_at": round(seat_ts, 3),
        }
        if lease.fingerprint:
            row["fingerprint"] = lease.fingerprint
        seats_payload[seat_key] = row
        freshness_bucket = int(seat_ts // _HOST_OCCUPANCY_FRESHNESS_BUCKET_SECONDS)
        sig_rows.append((seat_key, lease.profile_id, lease.fingerprint, weight, freshness_bucket))
    sig_tuple = tuple(sig_rows)
    scope_tag = f"merge:{','.join(sorted(seats_payload))}" if merge_existing_seats else "replace"
    cache_key = (normalized_harness, f"{session_key}|{scope_tag}", home)
    with _HOST_OCCUPANCY_WRITE_LOCK:
        cached_write = _HOST_OCCUPANCY_WRITE_CACHE.get(cache_key)
        if (
            cached_write is not None
            and cached_write[1] == sig_tuple
            and (base_now - cached_write[0]) < _HOST_OCCUPANCY_HEARTBEAT_INTERVAL_SECONDS
            and (occ_path.is_file() or not sig_tuple)
        ):
            return

    if not seats_payload and not occ_path.is_file():
        with _HOST_OCCUPANCY_WRITE_LOCK:
            _HOST_OCCUPANCY_WRITE_CACHE[cache_key] = (base_now, sig_tuple)
        return

    wrote = False
    with (
        suppress(OSError, TimeoutError),
        mutate_locked_private_json(occ_path, timeout_seconds=1.0) as payload,
    ):
        raw_sessions = payload.get("sessions")
        sessions: dict[str, dict[str, object]] = {}
        existing_self_entry: Mapping[str, object] | None = None
        if isinstance(raw_sessions, Mapping):
            for raw_key, raw_entry in raw_sessions.items():
                if not isinstance(raw_key, str) or not isinstance(raw_entry, Mapping):
                    continue
                if raw_key == session_key:
                    existing_self_entry = raw_entry
                    continue
                if _is_host_occupancy_session_live(raw_entry, now=base_now):
                    sessions[raw_key] = dict(raw_entry)
        merged_seats: dict[str, dict[str, object]] = {}
        if merge_existing_seats and isinstance(existing_self_entry, Mapping):
            raw_existing_seats = existing_self_entry.get("seats")
            if isinstance(raw_existing_seats, Mapping):
                for raw_sk, raw_sv in raw_existing_seats.items():
                    if not isinstance(raw_sk, str) or not isinstance(raw_sv, Mapping):
                        continue
                    sv_ts = parse_optional_float(raw_sv.get("updated_at"))
                    if sv_ts is None or (base_now - sv_ts) > HOST_OCCUPANCY_STALE_SECONDS:
                        continue
                    merged_seats[raw_sk] = dict(raw_sv)
        merged_seats.update(seats_payload)
        if merged_seats:
            pid, create_time = _resolve_session_host_process_identity(
                target_session,
                existing_self_entry,
                now=base_now,
            )
            entry: dict[str, object] = {
                "pid": pid,
                "updated_at": round(base_now, 3),
                "seats": merged_seats,
            }
            if create_time is not None:
                entry["pid_create_time"] = create_time
            sessions[session_key] = entry
        payload["version"] = 1
        payload["sessions"] = sessions
        wrote = True
    if wrote:
        with _HOST_OCCUPANCY_WRITE_LOCK:
            _HOST_OCCUPANCY_WRITE_CACHE[cache_key] = (base_now, sig_tuple)
            _HOST_OCCUPANCY_WRITE_CACHE.move_to_end(cache_key)
            while len(_HOST_OCCUPANCY_WRITE_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
                _HOST_OCCUPANCY_WRITE_CACHE.popitem(last=False)


def clear_session_host_occupancy(
    session_directory: Path,
    *,
    harnesses: Sequence[str] = _ALL_OAUTH_HARNESS_KEYS,
    home: Path | None = None,
) -> None:
    """Remove `session_directory` from host-level `active_occupancy.json` on clean session shutdown."""
    target_session = enclosing_subworkflow_root_dir(session_directory)
    session_key = str(target_session)
    base_now = time.time()
    for raw_harness in harnesses:
        normalized = normalize_budget_harness_key(raw_harness)
        if normalized not in ISOLATED_PROFILE_HARNESSES:
            continue
        _evict_host_occupancy_write_cache(normalized, session_key, home=home)
        occ_path = host_active_occupancy_path(normalized, home=home)
        if not occ_path.is_file():
            continue
        with (
            suppress(OSError, TimeoutError),
            mutate_locked_private_json(occ_path, timeout_seconds=1.0) as payload,
        ):
            raw_sessions = payload.get("sessions")
            if not isinstance(raw_sessions, Mapping):
                continue
            sessions = {
                k: dict(v)
                for k, v in raw_sessions.items()
                if isinstance(k, str)
                and k != session_key
                and isinstance(v, Mapping)
                and _is_host_occupancy_session_live(v, now=base_now)
            }
            if len(sessions) != len(raw_sessions) or session_key in raw_sessions:
                payload["version"] = 1
                payload["sessions"] = sessions
    invalidate_seat_resolution_cache()


def read_host_sibling_seat_occupancy(
    normalized_harness: str,
    *,
    exclude_session_directory: Path | None = None,
    enabled_profiles: Sequence[SavedAccountProfile],
    home: Path | None = None,
    now: float | None = None,
) -> tuple[dict[str, int], dict[str, float]]:
    """Read live, non-stale sibling/coupled session occupancy from host `active_occupancy.json`."""
    counts: dict[str, int] = {}
    loads: dict[str, float] = {}
    if normalized_harness not in ISOLATED_PROFILE_HARNESSES or not enabled_profiles:
        return counts, loads
    occ_path = host_active_occupancy_path(normalized_harness, home=home)
    if not occ_path.is_file():
        return counts, loads
    payload = read_cached_private_json(occ_path)
    if not isinstance(payload, Mapping) or not isinstance(
        raw_sessions := payload.get("sessions"), Mapping
    ):
        return counts, loads
    base_now = time.time() if now is None else now
    exclude_key = (
        str(enclosing_subworkflow_root_dir(exclude_session_directory))
        if exclude_session_directory is not None
        else None
    )
    by_fp = {p.fingerprint: p.profile_id for p in enabled_profiles if p.fingerprint}
    by_pid = {p.profile_id for p in enabled_profiles}

    for raw_key, raw_entry in raw_sessions.items():
        if not isinstance(raw_key, str) or raw_key == exclude_key:
            continue
        if not isinstance(raw_entry, Mapping) or not _is_host_occupancy_session_live(
            raw_entry, now=base_now
        ):
            continue
        raw_seats = raw_entry.get("seats")
        if not isinstance(raw_seats, Mapping):
            continue
        for seat_key, seat_val in raw_seats.items():
            if not isinstance(seat_key, str) or not isinstance(seat_val, Mapping):
                continue
            seat_ts = parse_optional_float(seat_val.get("updated_at"))
            if seat_ts is None or (base_now - seat_ts) > HOST_OCCUPANCY_STALE_SECONDS:
                continue
            fp = str(seat_val.get("fingerprint") or "").strip()
            raw_pid = str(seat_val.get("profile_id") or "").strip()
            matched_pid = by_fp.get(fp) if fp else None
            if matched_pid is None and raw_pid in by_pid:
                matched_pid = raw_pid
            if matched_pid is None:
                continue
            raw_weight = parse_optional_float(seat_val.get("weight"))
            weight = (
                raw_weight
                if (raw_weight is not None and raw_weight > 0.0)
                else seat_load_weight(seat_key)
            )
            counts[matched_pid] = counts.get(matched_pid, 0) + 1
            loads[matched_pid] = round(loads.get(matched_pid, 0.0) + weight, 4)
    return counts, loads


def parse_optional_float(val: object) -> float | None:
    """Return finite `float(val)` for numeric JSON values (excluding booleans), else `None`."""
    return (
        float(val)
        if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val))
        else None
    )


# -------------------------------------------------------------------------
# Module-private helpers
# -------------------------------------------------------------------------


def _fast_stat_pair(raw_path: str) -> tuple[int, int]:
    try:
        st = os.stat(raw_path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _watched_paths_for_seat_resolution(
    normalized: str,
    workflow_directory: Path,
    home: Path | None,
) -> tuple[str, ...]:
    watch_key = (normalized, workflow_directory, home)
    with _SEAT_RESOLUTION_CACHE_LOCK:
        if (cached_paths := _SEAT_WATCH_PATHS_CACHE.get(watch_key)) is not None:
            _SEAT_WATCH_PATHS_CACHE.move_to_end(watch_key)
            return cached_paths

    resolved_home = resolve_host_home(home)
    state_root = state_root_for_home(home)
    acct_root = state_root / "account_profiles" / normalized
    default_dir = default_harness_config_dir(normalized, home=home)
    default_cred = (
        (
            default_dir / AGY_FILE_TOKEN_FILENAME,
            default_dir / AGY_UNIFIED_TOKEN_FILENAME,
            *desktop_agy_watch_paths(home=home),
        )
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
        str(acct_root / DEFAULT_PROFILE_METADATA_FILENAME),
        str(acct_root / HOST_ACTIVE_OCCUPANCY_FILENAME),
        str(isolated_profiles_directory(normalized, home=home)),
        str(state_root / "subscription_quota"),
        *(str(p) for p in default_cred),
        *(
            str(h_dir / fname)
            for h_dir in candidate_session_harness_dirs(normalized, workflow_directory)
            for fname in (
                SESSION_OAUTH_PROFILES_FILENAME,
                SESSION_API_KEYS_FILENAME,
                SESSION_SINGLE_API_KEY_FILENAME,
            )
        ),
    ]
    result = tuple(paths)
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_WATCH_PATHS_CACHE[watch_key] = result
        while len(_SEAT_WATCH_PATHS_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
            _SEAT_WATCH_PATHS_CACHE.popitem(last=False)
    return result


def _has_explicit_oauth_policy(raw_data: Mapping[str, object]) -> bool:
    return any(k in raw_data for k in ("pool_configured_at", "enabled_profiles", "assignments"))


def _has_pool_membership_policy(raw_data: Mapping[str, object]) -> bool:
    return "pool_configured_at" in raw_data or "enabled_profiles" in raw_data


def _extract_child_inherited_assignments(
    parent_assignments: Mapping[str, str],
    *,
    child_scope: str,
) -> dict[str, str]:
    inherited: dict[str, str] = {}
    prefix = f"{child_scope}:" if child_scope else ""
    for raw_key, target_val in parent_assignments.items():
        clean_key = raw_key.strip().lower()
        if not clean_key or not target_val:
            continue
        if prefix and clean_key.startswith(prefix):
            if stripped := clean_key.removeprefix(prefix).strip():
                inherited[stripped] = target_val
            continue
        if ":" in clean_key:
            continue
        head = clean_key.split("/", 1)[0]
        stem = parse_member_seat_and_generation(head)[0]
        if head in INNER_TASK_ONLY_WORKGROUPS or stem in INNER_TASK_ONLY_WORKGROUPS:
            inherited[clean_key] = target_val
    return inherited


def _resolve_scoped_assignments_for_session(
    normalized_harness: str,
    workflow_directory: Path | None,
    *,
    local_data: Mapping[str, object],
) -> dict[str, str]:
    if workflow_directory is None:
        return {}
    local_root = enclosing_subworkflow_root_dir(workflow_directory)
    local_scope = local_root.name.lower()
    scoped: dict[str, str] = {}

    outer_dir = read_parent_outer_session_dir(local_root)
    if outer_dir is not None and outer_dir != local_root:
        outer_path = (
            session_harness_dir(normalized_harness, outer_dir) / SESSION_OAUTH_PROFILES_FILENAME
        )
        outer_loaded = read_cached_private_json(outer_path) if outer_path.is_file() else None
        if isinstance(outer_loaded, Mapping):
            scoped.update(
                _extract_child_inherited_assignments(
                    parse_assignments_field(outer_loaded.get("assignments")),
                    child_scope=local_scope,
                )
            )

    prefix = f"{local_scope}:"
    for key, val in parse_assignments_field(local_data.get("assignments")).items():
        if key.startswith(prefix):
            if stripped := key.removeprefix(prefix).strip():
                scoped[stripped] = val
        else:
            scoped[key] = val
    return scoped


def _locate_policy_and_lease_pool_payloads(
    normalized_harness: str,
    workflow_directory: Path | None,
) -> tuple[dict[str, object], dict[str, object]]:
    if workflow_directory is None:
        return ({}, {})
    candidate_dirs = candidate_session_harness_dirs(normalized_harness, workflow_directory)
    if not candidate_dirs:
        return ({}, {})

    local_root = enclosing_subworkflow_root_dir(workflow_directory)
    local_lease_path = (
        session_harness_dir(normalized_harness, local_root) / SESSION_OAUTH_PROFILES_FILENAME
    )
    loaded_local = (
        read_cached_private_json(local_lease_path) if local_lease_path.is_file() else None
    )
    lease_data = loaded_local if isinstance(loaded_local, dict) else {}

    policy_candidates: list[tuple[float, int, dict[str, object]]] = []
    for idx, harness_dir in enumerate(candidate_dirs):
        candidate = harness_dir / SESSION_OAUTH_PROFILES_FILENAME
        if not candidate.is_file():
            continue
        loaded = (
            lease_data if candidate == local_lease_path else read_cached_private_json(candidate)
        )
        if isinstance(loaded, dict) and _has_pool_membership_policy(loaded):
            policy_candidates.append(
                (parse_optional_float(loaded.get("pool_configured_at")) or 0.0, idx, loaded)
            )

    policy_data = (
        max(policy_candidates, key=lambda item: (item[0], item[1]))[2]
        if policy_candidates
        else lease_data
    )
    return (policy_data, lease_data)


def _mirror_enabled_profiles_to_session(
    normalized_harness: str,
    target_dir: Path,
    *,
    all_saved: Sequence[SavedAccountProfile],
    enabled_ids: Sequence[str] | None,
    now: float,
) -> None:
    pool_file = (
        session_harness_dir(normalized_harness, target_dir) / SESSION_OAUTH_PROFILES_FILENAME
    )
    if enabled_ids is None and not pool_file.is_file():
        return
    with mutate_locked_private_json(pool_file) as payload:
        if enabled_ids is None:
            payload.pop("enabled_profiles", None)
        else:
            payload["enabled_profiles"] = list(enabled_ids)
            raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
            if _prune_disallowed_leases(raw_leases, all_saved, enabled_ids):
                write_or_clear_leases(payload, raw_leases)
        payload["pool_configured_at"] = now
        payload["updated_at"] = now


def _prune_disallowed_leases(
    raw_leases: dict[str, SeatProfileLease],
    all_saved: Sequence[SavedAccountProfile],
    enabled_ids: Sequence[object],
) -> bool:
    allowed_tokens = {str(x).strip().lower() for x in enabled_ids if str(x).strip()}
    allowed_profiles = [
        p
        for p in all_saved
        if p.profile_id.lower() in allowed_tokens or p.label.strip().lower() in allowed_tokens
    ]
    mutated = False
    for seat_key, lease in list(raw_leases.items()):
        if resolve_leased_profile(allowed_profiles, lease) is None:
            raw_leases.pop(seat_key, None)
            mutated = True
    return mutated


def _parse_enabled_profiles_field(raw_value: object) -> tuple[bool, tuple[str, ...]]:
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        return (
            (False, ()) if (not cleaned or cleaned.lower() in ("all", "*")) else (True, (cleaned,))
        )
    if isinstance(raw_value, list):
        items = list(
            dict.fromkeys(x.strip() for x in raw_value if isinstance(x, str) and x.strip())
        )
        return (
            (False, ()) if any(t.lower() in ("all", "*") for t in items) else (True, tuple(items))
        )
    return (False, ())


def _opt_int(val: object) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None
