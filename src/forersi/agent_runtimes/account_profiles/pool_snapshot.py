# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified local, `--ssh`, and offline `AccountPoolSnapshot` and non-secret remote control bridge.

Owns `runtime/remote_account_pools.json` (`0o600`), `runtime/.account-control.jsonl`, live
account-pool mutation dispatch (`apply_account_pool_action`, `clear_session_seat_assignments`),
and the remote host CLI entry point (`python -m forersi.agent_runtimes.account_profiles.pool_snapshot`).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, cast

from loguru import logger

from forersi.agent_runtimes.quota_monitor import (
    AccountQuota,
    peek_cached_account_quota,
    refresh_account,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir

from .inspection import ISOLATED_PROFILE_HARNESSES
from .oauth_pool import (
    SESSION_OAUTH_PROFILES_FILENAME,
    SessionOAuthPoolSnapshot,
    describe_session_oauth_pool,
    enclosing_subworkflow_root_dir,
    invalidate_seat_resolution_cache,
    normalize_node_host_token,
    parse_optional_float,
    parse_seat_leases_field,
    resolve_coupled_oauth_session_dirs,
    resolve_default_session_node_label,
    set_session_profile_enabled,
    sync_session_host_occupancy,
    write_or_clear_leases,
)
from .pool_health import (
    OAuthPoolFamilyHealth,
    SeatAccountBinding,
    SessionOAuthPoolHealth,
    discover_session_seat_bindings,
    summarize_matched_model_bucket_quota,
    summarize_session_oauth_pool_health,
)
from .profiles import (
    SavedAccountProfile,
    activate_account_profile,
    inspect_local_harness_account,
    list_account_profiles,
)
from .seat_routing import (
    rebind_seat_lease_auto,
    set_session_seat_assignment,
)
from .session_keys import (
    clear_session_auth_override,
    configure_session_oauth_mode,
    describe_session_auth,
    has_explicit_env_credentials,
    mutate_locked_private_json,
    resolve_owning_pool_session_dir,
    session_harness_dir,
)

__all__ = [
    "REMOTE_ACCOUNT_CONTROL_FILENAME",
    "REMOTE_ACCOUNT_POOLS_FILENAME",
    "AccountPoolSnapshot",
    "HarnessAccountPoolView",
    "apply_account_pool_action",
    "apply_remote_account_control",
    "clear_session_seat_assignments",
    "enqueue_remote_account_control",
    "load_account_pool_snapshot",
    "snapshot_remote_account_pools",
]

REMOTE_ACCOUNT_POOLS_FILENAME = "remote_account_pools.json"
REMOTE_ACCOUNT_CONTROL_FILENAME = ".account-control.jsonl"
_ALL_REMOTE_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")


@dataclass(frozen=True, slots=True)
class HarnessAccountPoolView:
    """Unified local, `--ssh`, or offline account-pool and per-seat view for one backend."""

    harness: str
    node_label: str
    source_mode: Literal["local", "remote_ssh", "offline_snapshot"]
    has_synced_data: bool = False
    cli_installed: bool = False
    signed_in: bool = False
    has_oauth: bool = False
    has_api_key: bool = False
    identity: str = ""
    active_profile_id: str | None = None
    auth_mode: str = "oauth"
    healthy_key_count: int = 0
    total_key_count: int = 0
    active_quota: AccountQuota | None = None
    profiles: tuple[SavedAccountProfile, ...] = ()
    enabled_profile_ids: frozenset[str] = frozenset()
    quotas_by_profile: dict[str, AccountQuota | None] = field(default_factory=dict)
    pool_health: SessionOAuthPoolHealth | None = None
    seat_bindings: tuple[SeatAccountBinding, ...] = ()
    node_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AccountPoolSnapshot:
    """Unified multi-node, per-seat multi-account snapshot shared by local and `--ssh` TUI."""

    node_label: str
    source_mode: Literal["local", "remote_ssh", "offline_snapshot"]
    updated_at: float
    harnesses: dict[str, HarnessAccountPoolView]


def clear_session_seat_assignments(
    harness_key: str,
    session_directory: Path,
    *,
    home: Path | None = None,
) -> SessionOAuthPoolSnapshot:
    """Clear all explicit per-seat pins on `session_directory` (and coupled managed inner runs)."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        raise ValueError(f"Harness {harness_key!r} does not use isolated OAuth account profiles.")
    local_root = enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    existing_bindings = discover_session_seat_bindings(
        normalized, local_root, home=home, now=base_now
    )
    mid_conv_by_dir: dict[Path, set[str]] = {}
    seats_by_dir: dict[Path, list[SeatAccountBinding]] = {}
    for binding in existing_bindings:
        sdir = enclosing_subworkflow_root_dir(binding.session_directory)
        seats_by_dir.setdefault(sdir, []).append(binding)
        if binding.is_mid_conversation:
            mid_conv_by_dir.setdefault(sdir, set()).add(binding.base_full_seat)

    for sdir in resolve_coupled_oauth_session_dirs(local_root):
        pool_file = session_harness_dir(normalized, sdir) / SESSION_OAUTH_PROFILES_FILENAME
        if not pool_file.is_file():
            continue
        current_pool = describe_session_oauth_pool(normalized, sdir, home=home, now=base_now)
        mid_seats = mid_conv_by_dir.get(sdir, set())
        with mutate_locked_private_json(pool_file) as payload:
            had_assignments = payload.pop("assignments", None) is not None
            raw_leases = parse_seat_leases_field(payload.get("seat_leases"))
            leases_changed = False
            for seat in seats_by_dir.get(sdir, ()):
                if seat.base_full_seat in mid_seats:
                    continue
                if seat.assignment_mode != "pinned" and seat.base_full_seat in raw_leases:
                    continue
                if rebind_seat_lease_auto(
                    normalized,
                    replace(current_pool, assignments={}, seat_leases=dict(raw_leases)),
                    raw_leases,
                    workflow_directory=sdir,
                    clean_group=seat.workgroup,
                    base_agent=seat.base_agent,
                    base_full_seat=seat.base_full_seat,
                    model=seat.model,
                    drop_when_none=False,
                    home=home,
                    now=base_now,
                ):
                    leases_changed = True
            if leases_changed:
                write_or_clear_leases(payload, raw_leases)
            if had_assignments or leases_changed:
                payload["updated_at"] = base_now
            mirrored_leases = dict(raw_leases)
        if leases_changed:
            sync_session_host_occupancy(
                normalized,
                sdir,
                mirrored_leases,
                home=home,
                now=base_now,
            )
    invalidate_seat_resolution_cache()
    return describe_session_oauth_pool(normalized, local_root, home=home, now=base_now)


def load_account_pool_snapshot(
    session_directory: Path | None,
    *,
    remote_ssh: bool = False,
    remote_ssh_target: str | None = None,
    owns_local_storage: bool = True,
    target_harness: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> AccountPoolSnapshot:
    """Build a unified `AccountPoolSnapshot` across local, `--ssh`, and offline session views."""
    base_now = time.time() if now is None else now
    owning_dir = (
        _resolve_owning_account_session_dir(session_directory, target_harness=target_harness)
        if session_directory is not None
        else None
    )
    default_node = resolve_default_session_node_label(
        owning_dir,
        explicit_host=remote_ssh_target if remote_ssh else None,
    )
    harness_keys = (
        (normalize_budget_harness_key(target_harness),)
        if target_harness
        else _ALL_REMOTE_HARNESS_KEYS
    )

    if remote_ssh:
        raw_doc: Mapping[str, object] = {}
        if session_directory is not None:
            for cand_dir in (owning_dir, session_directory):
                if cand_dir is not None and isinstance(
                    (
                        loaded := read_json_object(
                            cand_dir
                            / WorkflowConfig.RUNTIME_DIR_NAME
                            / REMOTE_ACCOUNT_POOLS_FILENAME
                        )
                        or {}
                    ).get("harnesses"),
                    Mapping,
                ):
                    raw_doc = loaded
                    break
        doc_node = normalize_node_host_token(str(raw_doc.get("node_label") or default_node))
        raw_harnesses = cast("Mapping[str, object]", raw_doc.get("harnesses") or {})
        return AccountPoolSnapshot(
            node_label=doc_node,
            source_mode="remote_ssh",
            updated_at=parse_optional_float(raw_doc.get("updated_at")) or 0.0,
            harnesses={
                h_key: _hydrate_remote_harness_pool_view(
                    h_key,
                    cast("Mapping[str, object] | None", raw_harnesses.get(h_key)),
                    owning_dir=owning_dir,
                    default_node=doc_node,
                )
                for h_key in harness_keys
            },
        )

    if not owns_local_storage:
        return AccountPoolSnapshot(
            node_label=default_node,
            source_mode="offline_snapshot",
            updated_at=base_now,
            harnesses={
                h_key: HarnessAccountPoolView(
                    harness=h_key,
                    node_label=default_node,
                    source_mode="offline_snapshot",
                    node_labels=(default_node,),
                )
                for h_key in harness_keys
            },
        )

    views: dict[str, HarnessAccountPoolView] = {}
    for h_key in harness_keys:
        local_snap = inspect_local_harness_account(h_key, home=home)
        auth_snap = describe_session_auth(h_key, owning_dir)
        active_quota: AccountQuota | None = None
        profiles: tuple[SavedAccountProfile, ...] = ()
        enabled_ids: frozenset[str] = frozenset()
        quotas_by_pid: dict[str, AccountQuota | None] = {}
        pool_health: SessionOAuthPoolHealth | None = None
        bindings: tuple[SeatAccountBinding, ...] = ()

        if h_key in ISOLATED_PROFILE_HARNESSES:
            profiles = list_account_profiles(h_key, home=home, now=base_now)
            pool = describe_session_oauth_pool(h_key, owning_dir, home=home, now=base_now)
            enabled_ids = frozenset(p.profile_id for p in pool.enabled_profiles)
            for prof in profiles:
                q_obj = peek_cached_account_quota(h_key, profile_id=prof.profile_id, home=home)
                quotas_by_pid[prof.profile_id] = q_obj
                if prof.is_active and q_obj is not None:
                    active_quota = q_obj
            if len(pool.enabled_profiles) > 1 and auth_snap.mode != "api_key":
                pool_health = summarize_session_oauth_pool_health(
                    h_key, owning_dir, home=home, now=base_now
                )
            if auth_snap.mode != "api_key" and owning_dir is not None:
                bindings = discover_session_seat_bindings(
                    h_key, owning_dir, home=home, now=base_now
                )
        else:
            active_quota = peek_cached_account_quota(h_key, profile_id=None, home=home)

        views[h_key] = HarnessAccountPoolView(
            harness=h_key,
            node_label=default_node,
            source_mode="local",
            has_synced_data=True,
            cli_installed=local_snap.cli_installed,
            signed_in=local_snap.signed_in,
            has_oauth=local_snap.has_oauth,
            has_api_key=local_snap.has_api_key,
            identity=local_snap.identity,
            active_profile_id=local_snap.active_profile_id,
            auth_mode=auth_snap.mode,
            healthy_key_count=len(auth_snap.healthy_keys),
            total_key_count=len(auth_snap.all_keys),
            active_quota=active_quota,
            profiles=profiles,
            enabled_profile_ids=enabled_ids,
            quotas_by_profile=quotas_by_pid,
            pool_health=pool_health,
            seat_bindings=bindings,
            node_labels=tuple(
                dict.fromkeys([*(s.node_label for s in bindings if s.node_label), default_node])
            ),
        )
    return AccountPoolSnapshot(
        node_label=default_node,
        source_mode="local",
        updated_at=base_now,
        harnesses=views,
    )


def snapshot_remote_account_pools(
    session_directory: Path,
    *,
    refresh_quotas: bool = False,
    target_harness: str | None = None,
) -> Path:
    """Serialize `load_account_pool_snapshot` to `runtime/remote_account_pools.json` (`0o600`)."""
    resolved_session = session_directory.resolve()
    owning_dir = _resolve_owning_account_session_dir(
        resolved_session, target_harness=target_harness
    )
    norm_filter = normalize_budget_harness_key(target_harness) if target_harness else None

    if refresh_quotas:

        async def _refresh_all() -> None:
            for h_key in _ALL_REMOTE_HARNESS_KEYS:
                if norm_filter and h_key != norm_filter:
                    continue
                local_snap = inspect_local_harness_account(h_key)
                if not local_snap.cli_installed:
                    continue
                targets = (
                    (
                        [p.profile_id for p in profs]
                        if (profs := list_account_profiles(h_key))
                        else [None]
                    )
                    if h_key in ISOLATED_PROFILE_HARNESSES
                    else ([None] if local_snap.signed_in else [])
                )
                for pid in targets:
                    with suppress(OSError, ValueError, OverflowError, RuntimeError):
                        await refresh_account(
                            owning_dir,
                            h_key,
                            profile_id=pid,
                            root_session_directory=owning_dir,
                            requested=time.time(),
                        )

        with suppress(RuntimeError, OSError, ValueError):
            asyncio.run(_refresh_all())

    snap = load_account_pool_snapshot(owning_dir, owns_local_storage=True)
    harnesses_payload = {
        h_key: {
            "node_label": view.node_label,
            "cli_installed": view.cli_installed,
            "signed_in": view.signed_in,
            "has_oauth": view.has_oauth,
            "has_api_key": view.has_api_key,
            "identity": view.identity,
            "active_profile_id": view.active_profile_id,
            "auth_mode": view.auth_mode,
            "healthy_key_count": view.healthy_key_count,
            "total_key_count": view.total_key_count,
            "active_quota": view.active_quota.model_dump(mode="json")
            if view.active_quota is not None
            else None,
            "enabled_profile_ids": sorted(view.enabled_profile_ids),
            "pool_health": asdict(view.pool_health) if view.pool_health is not None else None,
            "profiles": [
                {
                    "profile_id": prof.profile_id,
                    "label": prof.label,
                    "saved_at": prof.saved_at,
                    "is_active": prof.is_active,
                    "exhausted_models": [[m_key, r_at] for m_key, r_at in prof.exhausted_models],
                    "subscription_expires_at": prof.subscription_expires_at,
                    "quota": (
                        q_obj.model_dump(mode="json")
                        if (q_obj := view.quotas_by_profile.get(prof.profile_id)) is not None
                        else None
                    ),
                }
                for prof in view.profiles
            ],
            "seat_bindings": [seat.to_remote_dict(owning_dir) for seat in view.seat_bindings],
        }
        for h_key, view in snap.harnesses.items()
    }
    serialized = (
        json.dumps(
            {
                "node_label": snap.node_label,
                "updated_at": round(snap.updated_at, 3),
                "harnesses": harnesses_payload,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    out_path = owning_dir / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
    write_private_text(out_path, serialized)
    if (
        resolved_session != owning_dir
        and (resolved_session / WorkflowConfig.RUNTIME_DIR_NAME).is_dir()
    ):
        mirror_out_path = (
            resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
        )
        try:
            write_private_text(mirror_out_path, serialized)
        except OSError as error:
            logger.warning(
                "Failed to mirror remote account pools to {}: {}", mirror_out_path, error
            )
    return out_path


def apply_account_pool_action(
    session_directory: Path,
    action_payload: Mapping[str, object],
    *,
    remote_ssh: bool = False,
) -> tuple[bool, bool, int]:
    """Execute one account-pool or per-node/per-seat mutation locally or queue over `--ssh`."""
    resolved_session = session_directory.resolve()
    action = str(action_payload.get("action") or "").strip()
    raw_harness = str(action_payload.get("harness") or "").strip()
    harness = normalize_budget_harness_key(raw_harness) if raw_harness else ""
    owning_dir = _resolve_owning_account_session_dir(
        resolved_session, target_harness=harness or None
    )

    if remote_ssh:
        if action == "set_profile_enabled" and not bool(action_payload.get("enabled", True)):
            view = load_account_pool_snapshot(
                owning_dir, remote_ssh=True, target_harness=harness or None
            ).harnesses.get(harness)
            pid = str(action_payload.get("profile_id") or "").strip()
            if view is not None and len(set(view.enabled_profile_ids) - {pid}) < 1:
                raise ValueError("Keep at least one account profile enabled in the session pool.")
        enqueue_remote_account_control(owning_dir, action_payload)
        return (True, bool(action_payload.get("is_mid_conversation", False)), 0)

    if action == "set_profile_enabled" and harness in ISOLATED_PROFILE_HARNESSES:
        if not (pid := str(action_payload.get("profile_id") or "").strip()):
            return (False, False, 0)
        pool = set_session_profile_enabled(
            harness, owning_dir, pid, enabled=bool(action_payload.get("enabled", True))
        )
        return (True, False, len(pool.enabled_profiles))
    if action == "activate_profile" and harness in ISOLATED_PROFILE_HARNESSES:
        pid = str(action_payload.get("profile_id") or "").strip()
        if not pid or not activate_account_profile(harness, pid):
            return (False, False, 0)
        if describe_session_auth(harness, owning_dir).mode == "api_key":
            (
                configure_session_oauth_mode
                if has_explicit_env_credentials(harness)
                else clear_session_auth_override
            )(harness, owning_dir)
        pool = describe_session_oauth_pool(harness, owning_dir)
        if pool.restrict_profiles and all(p.profile_id != pid for p in pool.enabled_profiles):
            pool = set_session_profile_enabled(harness, owning_dir, pid, enabled=True)
        return (True, False, len(pool.enabled_profiles))
    if action == "set_seat_assignment" and harness in ISOLATED_PROFILE_HARNESSES:
        wg = str(action_payload.get("workgroup") or "").strip()
        if not (active_ag := str(action_payload.get("active_agent") or "").strip()):
            return (False, False, 0)

        def _opt_field(key: str) -> str | None:
            val = action_payload.get(key)
            return str(val).strip() if isinstance(val, str) and val.strip() else None

        seat_session_name = str(action_payload.get("seat_session_name") or "").strip()
        target_seat_dir = owning_dir
        if seat_session_name:
            for cand in (
                owning_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / seat_session_name,
                owning_dir.parent / seat_session_name,
            ):
                if cand.is_dir():
                    target_seat_dir = cand
                    break
        pool, deferred = set_session_seat_assignment(
            harness,
            target_seat_dir,
            wg,
            active_ag,
            profile_id=_opt_field("profile_id"),
            default_model=_opt_field("model"),
            defer_if_mid_conversation=bool(action_payload.get("is_mid_conversation", False)),
            node_label=_opt_field("node_label"),
        )
        return (True, deferred, len(pool.enabled_profiles))
    if action == "clear_seat_assignments" and harness in ISOLATED_PROFILE_HARNESSES:
        return (
            True,
            False,
            len(clear_session_seat_assignments(harness, owning_dir).enabled_profiles),
        )
    if action == "refresh_quotas":
        snapshot_remote_account_pools(
            resolved_session, refresh_quotas=True, target_harness=harness or None
        )
        return (True, False, 0)
    return (False, False, 0)


def apply_remote_account_control(
    session_directory: Path,
    action_payload: Mapping[str, object],
) -> Path:
    """Execute one non-secret account pool or seat-binding mutation on a remote host and refresh snapshot."""
    if str(action_payload.get("action") or "").strip() == "refresh_quotas":
        raw_h = str(action_payload.get("harness") or "").strip()
        return snapshot_remote_account_pools(
            session_directory, refresh_quotas=True, target_harness=raw_h or None
        )
    with suppress(ValueError, OSError):
        apply_account_pool_action(session_directory, action_payload, remote_ssh=False)
    return snapshot_remote_account_pools(session_directory, refresh_quotas=False)


def enqueue_remote_account_control(
    session_directory: Path,
    action_payload: Mapping[str, object],
) -> None:
    """Append one non-secret account action to `<owning_dir>/runtime/.account-control.jsonl`."""
    raw_h = str(action_payload.get("harness") or "").strip()
    owning_dir = _resolve_owning_account_session_dir(
        session_directory, target_harness=raw_h or None
    )
    outbox = owning_dir / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
    outbox.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with outbox.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(action_payload), ensure_ascii=False, separators=(",", ":")) + "\n"
        )


# -------------------------------------------------------------------------
# Internal remote hydration & remote host CLI entry point
# -------------------------------------------------------------------------


def _parse_quota_or_none(raw_q: object) -> AccountQuota | None:
    if isinstance(raw_q, Mapping):
        with suppress(ValueError):
            return AccountQuota.model_validate(dict(raw_q))
    return None


def _hydrate_remote_harness_pool_view(
    harness_key: str,
    entry: Mapping[str, object] | None,
    *,
    owning_dir: Path | None,
    default_node: str,
) -> HarnessAccountPoolView:
    if not isinstance(entry, Mapping):
        return HarnessAccountPoolView(
            harness=harness_key,
            node_label=default_node,
            source_mode="remote_ssh",
            node_labels=(default_node,),
        )
    node_lbl = normalize_node_host_token(str(entry.get("node_label") or default_node))
    api_mode = str(entry.get("auth_mode") or "oauth")
    enabled_ids = {
        str(pid).strip()
        for pid in cast("Sequence[object]", entry.get("enabled_profile_ids") or ())
        if isinstance(pid, str) and str(pid).strip()
    }
    profiles: list[SavedAccountProfile] = []
    quotas: dict[str, AccountQuota | None] = {}
    for raw_prof in cast("Sequence[object]", entry.get("profiles") or ()):
        if not isinstance(raw_prof, Mapping) or not (
            pid := str(raw_prof.get("profile_id") or "").strip()
        ):
            continue
        ex_models = tuple(
            (pair[0], parse_optional_float(pair[1]))
            for pair in cast("Sequence[object]", raw_prof.get("exhausted_models") or ())
            if isinstance(pair, list | tuple) and len(pair) == 2 and isinstance(pair[0], str)
        )
        profiles.append(
            SavedAccountProfile(
                harness=harness_key,
                profile_id=pid,
                label=str(raw_prof.get("label") or pid),
                saved_at=float(cast("float | int", raw_prof.get("saved_at") or 0.0)),
                is_active=bool(raw_prof.get("is_active", False)),
                exhausted_models=ex_models,
                subscription_expires_at=parse_optional_float(
                    raw_prof.get("subscription_expires_at")
                ),
            )
        )
        quotas[pid] = _parse_quota_or_none(raw_prof.get("quota"))
    if not enabled_ids and profiles:
        enabled_ids = {p.profile_id for p in profiles}
    prof_by_id = {p.profile_id: p for p in profiles}

    bindings: list[SeatAccountBinding] = []
    if api_mode != "api_key" and owning_dir is not None:
        for raw_b in cast("Sequence[object]", entry.get("seat_bindings") or ()):
            if not isinstance(raw_b, Mapping):
                continue
            seat = SeatAccountBinding.from_remote_dict(
                raw_b, owning_dir, harness_key, default_node_label=node_lbl
            )
            if not seat.matched_quota_summary and seat.active_profile_id:
                seat = replace(
                    seat,
                    matched_quota_summary=summarize_matched_model_bucket_quota(
                        harness_key,
                        prof_by_id.get(seat.active_profile_id),
                        quotas.get(seat.active_profile_id),
                        seat.model,
                    ),
                )
            bindings.append(seat)

    raw_ph = entry.get("pool_health")
    raw_family_pools = raw_ph.get("family_pools") if isinstance(raw_ph, Mapping) else None
    family_pools = tuple(
        OAuthPoolFamilyHealth(
            family=str(fp.get("family") or "").strip(),
            enabled_count=int(cast("int", fp.get("enabled_count") or 0)),
            healthy_count=int(cast("int", fp.get("healthy_count") or 0)),
            cooling_count=int(cast("int", fp.get("cooling_count") or 0)),
            earliest_reset_eta=(
                str(fp["earliest_reset_eta"])
                if isinstance(fp.get("earliest_reset_eta"), str)
                else None
            ),
        )
        for fp in (
            raw_family_pools
            if isinstance(raw_family_pools, Sequence)
            and not isinstance(raw_family_pools, str | bytes)
            else ()
        )
        if isinstance(fp, Mapping) and str(fp.get("family") or "").strip()
    )
    pool_health = (
        SessionOAuthPoolHealth(
            harness=harness_key,
            enabled_count=int(cast("int", raw_ph.get("enabled_count") or len(enabled_ids))),
            total_saved_count=int(cast("int", raw_ph.get("total_saved_count") or len(profiles))),
            healthy_count=int(cast("int", raw_ph.get("healthy_count") or 0)),
            cooling_count=int(cast("int", raw_ph.get("cooling_count") or 0)),
            earliest_reset_eta=(
                str(raw_ph["earliest_reset_eta"])
                if isinstance(raw_ph.get("earliest_reset_eta"), str)
                else None
            ),
            enabled_labels=tuple(
                str(x)
                for x in cast("Sequence[object]", raw_ph.get("enabled_labels") or ())
                if isinstance(x, str)
            ),
            family_pools=family_pools,
        )
        if isinstance(raw_ph, Mapping)
        else None
    )
    active_pid_raw = entry.get("active_profile_id")
    return HarnessAccountPoolView(
        harness=harness_key,
        node_label=node_lbl,
        source_mode="remote_ssh",
        has_synced_data=True,
        cli_installed=bool(entry.get("cli_installed", False)),
        signed_in=bool(entry.get("signed_in", False)),
        has_oauth=bool(entry.get("has_oauth", False)),
        has_api_key=bool(entry.get("has_api_key", False)),
        identity=str(entry.get("identity") or "").strip(),
        active_profile_id=str(active_pid_raw)
        if isinstance(active_pid_raw, str) and active_pid_raw
        else None,
        auth_mode=api_mode,
        healthy_key_count=int(cast("int", entry.get("healthy_key_count") or 0)),
        total_key_count=int(cast("int", entry.get("total_key_count") or 0)),
        active_quota=_parse_quota_or_none(entry.get("active_quota")),
        profiles=tuple(profiles),
        enabled_profile_ids=frozenset(enabled_ids),
        quotas_by_profile=quotas,
        pool_health=pool_health,
        seat_bindings=tuple(bindings),
        node_labels=tuple(
            dict.fromkeys([*(s.node_label for s in bindings if s.node_label), node_lbl])
        ),
    )


def _resolve_owning_account_session_dir(
    session_directory: Path,
    *,
    target_harness: str | None = None,
) -> Path:
    resolved = enclosing_subworkflow_root_dir(session_directory)
    if target_harness:
        norm = normalize_budget_harness_key(target_harness)
        if norm in ISOLATED_PROFILE_HARNESSES:
            return resolve_owning_pool_session_dir(
                norm,
                resolved,
                filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
                prefer_enclosing_root=True,
            )
    return read_parent_outer_session_dir(resolved) or resolved


def _cli_main() -> int:
    parser = argparse.ArgumentParser(prog="forersi-account-pool-snapshot")
    parser.add_argument("--snapshot-remote-accounts", default=None)
    parser.add_argument("--apply-account-control", nargs=2, metavar=("SESSION_DIR", "PAYLOAD_B64"))
    args = parser.parse_args()
    if args.snapshot_remote_accounts:
        snapshot_remote_account_pools(Path(args.snapshot_remote_accounts))
        return 0
    if args.apply_account_control:
        sess_dir_raw, payload_b64 = args.apply_account_control
        decoded = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
        if isinstance(decoded, Mapping):
            apply_remote_account_control(Path(sess_dir_raw), decoded)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli_main())
