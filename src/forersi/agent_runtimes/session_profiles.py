# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-scoped multi-OAuth profile pool, sticky seat-lease state machine, and `AccountPoolSnapshot`.

Owns `<session>/runtime/harnesses/<agy|codex|claude|pi>/oauth_profiles.json` (`0o600`) across all
four isolated-profile backends (`antigravity`, `codex`, `claude`, `pi`) above `account_profiles`
and `quota_monitor`:
  - `<0.05ms` stat-cached read-only lookup (`resolve_member_session_oauth_profile_id`) vs off-loop
    lease mutations (`bind_member_session_oauth_lease`, `reconcile_seat_oauth_lease_after_turn`,
    `failover_member_oauth_profile`).
  - Durable account `fingerprint` anchoring across `-2`/`-3` context rotations, mid-conversation
    continuity guards (`is_member_mid_conversation`), and unified multi-node `AccountPoolSnapshot`
    shared across local, `--ssh`, and offline TUI views.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import re
import socket
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal, cast

from loguru import logger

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
    classify_harness_model_quota_family,
    default_harness_config_dir,
    describe_session_auth,
    deterministic_member_slot_index,
    earliest_profile_quota_reset,
    format_compact_eta_seconds,
    harness_model_matches_quota_key,
    infer_enclosing_session_dir,
    isolated_profiles_directory,
    list_account_profiles,
    match_seat_assignment,
    mutate_locked_private_json,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
    pi_profile_model_tier,
    read_cached_private_json,
    resolve_host_home,
    resolve_owning_pool_session_dir,
    session_harness_dir,
    state_root_for_home,
)
from forersi.agent_runtimes.account_profiles.quota_state import (
    CODEX_SPARK_TIER_TOKENS,
    normalize_quota_model_key,
)
from forersi.agent_runtimes.quota_monitor import (
    AccountQuota,
    ProfileRunwayAssessment,
    currency_pool_matches_model,
    evaluate_profile_runway_slack,
    has_depleted_model_bucket,
    is_profile_quota_healthy,
    peek_cached_account_quota,
    quota_pool_matches_model,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    normalize_budget_harness_key,
    read_latest_task_revision,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    find_managed_inner_directories,
    read_parent_outer_session_dir,
)

__all__ = [
    "REMOTE_ACCOUNT_CONTROL_FILENAME",
    "REMOTE_ACCOUNT_POOLS_FILENAME",
    "SESSION_OAUTH_PROFILES_FILENAME",
    "AccountPoolSnapshot",
    "HarnessAccountPoolView",
    "OAuthPoolFamilyHealth",
    "SeatAccountBinding",
    "SeatProfileLease",
    "SessionOAuthPoolHealth",
    "SessionOAuthPoolSnapshot",
    "apply_account_pool_action",
    "apply_cli_session_account_profiles",
    "apply_remote_account_control",
    "bind_member_session_oauth_lease",
    "clear_session_seat_assignments",
    "collect_session_active_harness_models",
    "configure_session_oauth_profiles",
    "describe_session_oauth_pool",
    "discover_session_seat_bindings",
    "enqueue_remote_account_control",
    "export_session_account_profile_specs",
    "failover_member_oauth_profile",
    "format_seat_model_family",
    "format_session_model_family_readiness_line",
    "has_healthy_session_oauth_profile",
    "has_pending_seat_assignment_switch",
    "healthy_family_canonical_slugs",
    "is_member_mid_conversation",
    "list_session_enabled_profiles",
    "load_account_pool_snapshot",
    "needs_post_ignition_quota_refresh",
    "ordered_session_oauth_profiles_for_auth",
    "parse_cli_account_profile_specs",
    "probe_session_oauth_pool_login",
    "reconcile_seat_oauth_lease_after_turn",
    "resolve_member_session_oauth_profile_id",
    "seed_child_session_oauth_profiles",
    "select_ephemeral_session_oauth_profile",
    "session_oauth_state_signature",
    "set_session_profile_enabled",
    "set_session_seat_assignment",
    "snapshot_remote_account_pools",
    "summarize_matched_model_bucket_quota",
    "summarize_session_model_family_readiness",
    "summarize_session_oauth_pool_health",
    "validate_cli_account_profile_specs",
]

SESSION_OAUTH_PROFILES_FILENAME = "oauth_profiles.json"
REMOTE_ACCOUNT_POOLS_FILENAME = "remote_account_pools.json"
REMOTE_ACCOUNT_CONTROL_FILENAME = ".account-control.jsonl"
_SESSION_OAUTH_PROFILES_FILENAME = SESSION_OAUTH_PROFILES_FILENAME
_POST_RESET_YIELD_SLACK_GAP_SECONDS = 21_600.0
_TIGHTENING_MULTI_BUCKET_SLACK_SECONDS = 86_400.0
_CONCURRENT_SLACK_BAND_SECONDS = 18_000.0
_OVERFLOW_SLACK_WINDOW_SECONDS = 172_800.0
_MAX_PREFERRED_SEATS_PER_PROFILE = 3
_SEAT_RESOLUTION_CACHE_TTL_SECONDS = 5.0
_MAX_SEAT_RESOLUTION_CACHE_ENTRIES = 512
_UNPIN_ASSIGNMENT_TOKENS: frozenset[str] = frozenset({"all", "*", "-", "none"})
_HARNESS_SPEC_ALIASES: frozenset[str] = frozenset(
    {"agy", "antigravity", "codex", "claude", "claude_code", "pi"}
)
_ALL_REMOTE_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
_INNER_TASK_ONLY_WORKGROUPS: frozenset[str] = frozenset(
    {"explorers", "explorer", "experimenters", "experimenter"}
)
_CANONICAL_ROLE_WORKGROUP: dict[str, tuple[str, str]] = {
    "coordinator": ("global", "coordinator"),
    "supervisor": ("supervisors", "supervisor"),
    "maintainer": ("maintainers", "maintainer"),
    "explorer": ("explorers", "explorer"),
    "experimenter": ("experimenters", "experimenter"),
    "checker": ("checkers", "checker"),
    "watchdog": ("watchdogs", "watchdog"),
    "auditor": ("watchdogs", "watchdog"),
    "knowledge": ("knowledge", "knowledge"),
}
_WORKGROUP_DISPLAY_ORDER: dict[str, int] = {
    "global": 0,
    "supervisors": 1,
    "maintainers": 2,
    "explorers": 3,
    "experimenters": 4,
    "checkers": 5,
    "watchdogs": 6,
    "knowledge": 7,
}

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


@dataclass(frozen=True, slots=True)
class OAuthPoolFamilyHealth:
    """Per-quota-family availability inside a session OAuth pool when multiple families are active."""

    family: str
    enabled_count: int
    healthy_count: int
    cooling_count: int
    earliest_reset_eta: str | None = None


@dataclass(frozen=True, slots=True)
class SessionOAuthPoolHealth:
    """Non-secret pool concurrency and per-account cooldown/relay health for one backend."""

    harness: str
    enabled_count: int
    total_saved_count: int
    healthy_count: int
    cooling_count: int
    earliest_reset_eta: str | None = None
    enabled_labels: tuple[str, ...] = ()
    family_pools: tuple[OAuthPoolFamilyHealth, ...] = ()

    @property
    def has_starved_family(self) -> bool:
        """Return `True` when any active model family in an enabled pool has `0` healthy accounts."""
        return self.enabled_count > 0 and (
            self.healthy_count <= 0 or any(fp.healthy_count <= 0 for fp in self.family_pools)
        )


@dataclass(frozen=True, slots=True)
class SeatAccountBinding:
    """Logical team seat, live runtime activity, and active vs pinned OAuth account binding."""

    session_directory: Path
    session_scope_label: str
    workgroup: str
    base_agent: str
    base_full_seat: str
    active_agent: str
    role_name: str
    harness: str
    model: str | None
    member_state: str
    active_item_ids: tuple[str, ...]
    is_mid_conversation: bool
    assignment_mode: Literal["auto", "pinned"]
    assigned_profile_id: str | None
    assigned_profile_label: str | None
    active_profile_id: str | None
    active_profile_label: str | None
    pending_boundary_switch: bool
    node_label: str = "local"
    model_family: str = ""
    matched_quota_summary: str = ""

    def to_remote_dict(self, owning_dir: Path) -> dict[str, object]:
        """Serialize non-secret seat binding metadata for `remote_account_pools.json`."""
        data = asdict(self)
        data.pop("session_directory", None)
        rel_scope = ""
        with suppress(OSError, ValueError):
            if self.session_directory.resolve() != owning_dir:
                rel_scope = self.session_directory.resolve().name
        data["seat_session_name"] = rel_scope
        data["active_item_ids"] = list(self.active_item_ids)
        return data

    @classmethod
    def from_remote_dict(
        cls,
        raw: Mapping[str, object],
        base_dir: Path,
        harness: str,
        *,
        default_node_label: str = "remote",
    ) -> SeatAccountBinding:
        """Hydrate a `SeatAccountBinding` from a non-secret `remote_account_pools.json` entry."""
        seat_sess = str(raw.get("seat_session_name") or "").strip()
        mode: Literal["auto", "pinned"] = (
            "pinned" if str(raw.get("assignment_mode") or "") == "pinned" else "auto"
        )
        opt = lambda k: str(v) if isinstance(v := raw.get(k), str) and v else None  # noqa: E731
        model_val = opt("model")
        return cls(
            session_directory=(base_dir / seat_sess) if seat_sess else base_dir,
            session_scope_label=str(raw.get("session_scope_label") or ""),
            workgroup=str(raw.get("workgroup") or ""),
            base_agent=str(raw.get("base_agent") or ""),
            base_full_seat=str(raw.get("base_full_seat") or ""),
            active_agent=str(raw.get("active_agent") or ""),
            role_name=str(raw.get("role_name") or ""),
            harness=harness,
            model=model_val,
            member_state=str(raw.get("member_state") or "sleeping"),
            active_item_ids=tuple(
                str(x)
                for x in cast("Sequence[object]", raw.get("active_item_ids") or ())
                if isinstance(x, str) and x
            ),
            is_mid_conversation=bool(raw.get("is_mid_conversation", False)),
            assignment_mode=mode,
            assigned_profile_id=opt("assigned_profile_id"),
            assigned_profile_label=opt("assigned_profile_label"),
            active_profile_id=opt("active_profile_id"),
            active_profile_label=opt("active_profile_label"),
            pending_boundary_switch=bool(raw.get("pending_boundary_switch", False)),
            node_label=str(raw.get("node_label") or default_node_label),
            model_family=str(
                raw.get("model_family") or format_seat_model_family(harness, model_val)
            ),
            matched_quota_summary=str(raw.get("matched_quota_summary") or ""),
        )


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


def _normalize_node_host_token(raw_host: str) -> str:
    cleaned = raw_host.strip().removeprefix("ssh://")
    if "@" in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1]
    cleaned = cleaned.split("/", 1)[0].split(":", 1)[0].strip()
    if "." in cleaned and not cleaned.replace(".", "").isdigit():
        cleaned = cleaned.split(".", 1)[0]
    return cleaned or "local"


def _resolve_default_session_node_label(
    session_directory: Path | None,
    *,
    explicit_host: str | None = None,
) -> str:
    if explicit_host and explicit_host.strip():
        return _normalize_node_host_token(explicit_host)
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
                return _normalize_node_host_token(raw)
    with suppress(OSError):
        if host := socket.gethostname().strip():
            return _normalize_node_host_token(host)
    return "local"


def format_seat_model_family(harness_key: str, model: str | None) -> str:
    """Return the human-readable quota bucket family governing `(harness_key, model)`."""
    normalized = normalize_budget_harness_key(harness_key)
    raw_model = (model or "").strip()
    lower = raw_model.lower()
    tokens = set(re.findall(r"[a-z0-9]+", lower))
    if normalized == "antigravity":
        if tokens & {"claude", "sonnet", "opus", "haiku", "gpt", "o3", "o4", "3p"}:
            return "Claude/GPT"
        return "Gemini Flash" if (tokens & {"flash", "helium", "lite"}) else "Gemini"
    if normalized == "codex":
        return "Codex Spark" if (tokens & CODEX_SPARK_TIER_TOKENS) else "Codex"
    if normalized == "claude":
        for tier_tok, label in (
            ("opus", "Claude Opus"),
            ("sonnet", "Claude Sonnet"),
            ("haiku", "Claude Haiku"),
        ):
            if tier_tok in tokens:
                return label
        return "Claude"
    if "/" in raw_model and (prov := raw_model.split("/", 1)[0].strip()):
        return prov.capitalize()
    for prefix, label in (
        ("deepseek", "DeepSeek"),
        ("kimi", "Kimi"),
        ("moonshot", "Moonshot"),
        ("grok", "Grok"),
        ("gemini", "Gemini"),
        ("claude", "Claude"),
        ("gpt", "OpenAI"),
    ):
        if lower.startswith(prefix):
            return label
    return "Pi" if normalized == "pi" else normalized.capitalize()


def summarize_matched_model_bucket_quota(
    harness_key: str,
    profile: SavedAccountProfile | None,
    quota: AccountQuota | None,
    model: str | None,
    *,
    now: float | None = None,
) -> str:
    """Format real-time remaining `%` or balance (and reset ETA) for `seat`'s matched model bucket."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    matched_percent: list[tuple[float, float | None]] = []
    matched_currency: list[tuple[str, float]] = []
    if quota is not None and quota.readings:
        for row in quota.readings:
            if row.resets_at is not None and row.resets_at <= base_now:
                continue
            if row.unit == "%":
                if quota_pool_matches_model(row.pool, model, harness=normalized):
                    matched_percent.append(
                        (
                            max(0.0, min(100.0, float(row.remaining))),
                            float(row.resets_at) if row.resets_at is not None else None,
                        )
                    )
            elif currency_pool_matches_model(
                row.pool,
                model,
                profile_dir=profile.config_directory if profile is not None else None,
            ):
                matched_currency.append((row.unit or "USD", float(row.remaining)))

    exhausted_reset: float | None = None
    if profile is not None:
        for recorded_key, reset_ts in profile.exhausted_models:
            if harness_model_matches_quota_key(
                normalized,
                model,
                recorded_key,
                profile_id=profile.profile_id,
                profile_dir=profile.config_directory,
                is_default_profile=(profile.profile_id == "default"),
            ) and (reset_ts is None or reset_ts > base_now):
                if reset_ts is not None and (exhausted_reset is None or reset_ts < exhausted_reset):
                    exhausted_reset = float(reset_ts)
                elif exhausted_reset is None:
                    exhausted_reset = 0.0

    if matched_percent:
        matched_percent.sort(
            key=lambda item: (item[0], item[1] if item[1] is not None else float("inf"))
        )
        rem_pct, reset_at = matched_percent[0]
        if exhausted_reset is not None and rem_pct > 0.5:
            rem_pct = 0.0
            reset_at = exhausted_reset if exhausted_reset > base_now else reset_at
        pct_str = f"{round(rem_pct)}%"
        if reset_at is not None and reset_at > base_now and rem_pct < 99.5:
            return f"{pct_str} · {format_compact_eta_seconds(reset_at - base_now)}"
        return pct_str
    if matched_currency:
        unit, balance = matched_currency[0]
        sym = (
            "$"
            if unit.upper() in ("USD", "$")
            else ("¥" if unit.upper() in ("CNY", "RMB", "¥") else f"{unit} ")
        )
        return f"{sym}{balance:.2f}"
    if exhausted_reset is not None:
        return (
            f"0% · {format_compact_eta_seconds(exhausted_reset - base_now)}"
            if exhausted_reset > base_now
            else "0%"
        )
    return ""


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
    policy_data, local_data = _locate_policy_and_lease_pool_payloads(normalized, session_directory)
    if not policy_data and not local_data:
        return SessionOAuthPoolSnapshot(normalized, False, (), all_profiles, {}, {}, 0.0, 0.0)

    restrict, configured_ids = _parse_enabled_profiles_field(policy_data.get("enabled_profiles"))
    assignments = _resolve_scoped_assignments_for_session(
        normalized,
        session_directory,
        local_data=local_data,
    )
    seat_leases = _parse_seat_leases_field(local_data.get("seat_leases"))
    updated_at = max(
        _opt_float(policy_data.get("updated_at")) or 0.0,
        _opt_float(local_data.get("updated_at")) or 0.0,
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


def _resolve_pool_or_fallback_id(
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

    pool, fallback_id = _resolve_pool_or_fallback_id(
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
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            model=default_model,
            allow_idle_ignition=False,
            home=home,
            now=base_now,
        )
        resolved_id = assessed.profile.profile_id if assessed is not None else assessed_fallback

    if now is None:
        with _SEAT_RESOLUTION_CACHE_LOCK:
            _SEAT_RESOLUTION_CACHE[cache_key] = (signature, base_now, resolved_id)
            _SEAT_RESOLUTION_CACHE.move_to_end(cache_key)
            while len(_SEAT_RESOLUTION_CACHE) > _MAX_SEAT_RESOLUTION_CACHE_ENTRIES:
                _SEAT_RESOLUTION_CACHE.popitem(last=False)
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
    pool, _ = _resolve_pool_or_fallback_id(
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
        _resolve_leased_profile(pool.enabled_profiles, existing_lease)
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


def session_oauth_state_signature(
    session_directory: Path,
    *,
    include_host_profiles: bool = True,
    home: Path | None = None,
) -> tuple[object, ...]:
    """Capture an `O(1)` stat-signature over session OAuth pool files and optional local quota state."""
    local_root = _enclosing_subworkflow_root_dir(session_directory)
    coupled_dirs = _resolve_coupled_oauth_session_dirs(local_root)
    if local_root not in coupled_dirs:
        coupled_dirs = (local_root, *coupled_dirs)
    session_files = [
        str(session_harness_dir(harness, sdir) / fname)
        for sdir in coupled_dirs
        for harness in _ALL_REMOTE_HARNESS_KEYS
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
        _build_seat_resolution_signature(harness, local_root, home=home)
        for harness in _ALL_REMOTE_HARNESS_KEYS
    )
    return (file_sigs, host_sigs)


def summarize_session_oauth_pool_health(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    model: str | None = None,
    active_models: Sequence[str | None] | None = None,
    members: Sequence[Mapping[str, object]] = (),
    live_members: Sequence[Mapping[str, object]] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> SessionOAuthPoolHealth:
    """Summarize enabled pool concurrency, healthy relay capacity, and cooling accounts.

    Evaluates quota windows and recorded model exhaustions strictly against the physical quota
    buckets active in `session_directory` (and coupled inner/companion runs) so unrelated depleted
    buckets (such as `3p-weekly == 0%` during a pure Gemini session) never pollute healthy counts.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return SessionOAuthPoolHealth(normalized, 0, 0, 0, 0, None, ())
    if (
        session_directory is not None
        and describe_session_auth(normalized, session_directory, default_model=model).mode
        == "api_key"
    ):
        return SessionOAuthPoolHealth(normalized, 0, 0, 0, 0, None, ())
    base_now = time.time() if now is None else now
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=base_now)
    if not pool.enabled_profiles:
        return SessionOAuthPoolHealth(normalized, 0, len(all_saved), 0, 0, None, ())

    effective_members = tuple(live_members) if live_members is not None else members
    if model is not None:
        resolved_models: tuple[str | None, ...] = (model,)
    elif active_models is not None:
        resolved_models = tuple(active_models) or (None,)
    else:
        discovered_models = collect_session_active_harness_models(
            normalized,
            session_directory,
            members=effective_members,
        )
        resolved_models = discovered_models if discovered_models else (None,)

    primary_prof = next(
        (p for p in pool.enabled_profiles if p.is_active),
        pool.enabled_profiles[0],
    )
    models_by_family: OrderedDict[str, list[str | None]] = OrderedDict()
    for candidate_model in resolved_models:
        family_name = classify_harness_model_quota_family(
            normalized,
            candidate_model,
            profile_id=primary_prof.profile_id,
            profile_dir=primary_prof.config_directory,
            is_default_profile=(primary_prof.profile_id == "default"),
            home=home,
        )
        bucket = models_by_family.setdefault(family_name, [])
        if candidate_model not in bucket:
            bucket.append(candidate_model)

    enabled_total = len(pool.enabled_profiles)
    profile_ids = [p.profile_id for p in pool.enabled_profiles]
    family_summaries: list[OAuthPoolFamilyHealth] = []
    all_future_resets: list[float] = []
    starved_family_resets: list[float] = []
    any_cooling_profiles: set[str] = set()

    for family_name, family_models in models_by_family.items():
        healthy_counts_by_model: list[int] = []
        fam_cooling_profiles: set[str] = set()
        fam_resets: list[float] = []
        for fam_model in family_models:
            model_healthy = 0
            for prof in pool.enabled_profiles:
                usable = is_profile_quota_healthy(
                    normalized,
                    prof,
                    model=fam_model,
                    home=home,
                    now=base_now,
                )
                has_bucket_cooldown = has_depleted_model_bucket(
                    normalized,
                    prof,
                    target_models=(fam_model,),
                    home=home,
                    now=base_now,
                    future_resets_out=fam_resets,
                )
                if usable and not has_bucket_cooldown:
                    model_healthy += 1
                else:
                    fam_cooling_profiles.add(prof.profile_id)
            healthy_counts_by_model.append(model_healthy)
        fam_healthy = min(healthy_counts_by_model) if healthy_counts_by_model else 0
        fam_cooling = len(fam_cooling_profiles)
        any_cooling_profiles.update(fam_cooling_profiles)

        fam_eta: str | None = None
        if fam_resets:
            all_future_resets.extend(fam_resets)
            if fam_healthy == 0:
                starved_family_resets.extend(fam_resets)
            earliest_fam_ts = min(fam_resets)
            if earliest_fam_ts > base_now:
                fam_eta = format_compact_eta_seconds(earliest_fam_ts - base_now)
        elif fam_cooling > 0:
            fam_fallback_ts: list[float] = []
            for fam_model in family_models:
                pair = earliest_profile_quota_reset(
                    normalized,
                    model=fam_model,
                    max_exhausted_at=base_now,
                    profile_ids=profile_ids,
                    home=home,
                )
                if pair is not None and pair[1] > base_now:
                    fam_fallback_ts.append(pair[1])
            if fam_fallback_ts:
                all_future_resets.extend(fam_fallback_ts)
                if fam_healthy == 0:
                    starved_family_resets.extend(fam_fallback_ts)
                fam_eta = format_compact_eta_seconds(min(fam_fallback_ts) - base_now)

        family_summaries.append(
            OAuthPoolFamilyHealth(
                family=family_name,
                enabled_count=enabled_total,
                healthy_count=fam_healthy,
                cooling_count=fam_cooling,
                earliest_reset_eta=fam_eta,
            )
        )

    if len(family_summaries) == 1:
        only = family_summaries[0]
        healthy_count = only.healthy_count
        cooling_count = only.cooling_count
        reset_eta = only.earliest_reset_eta
        exposed_families: tuple[OAuthPoolFamilyHealth, ...] = ()
    else:
        cooling_count = len(any_cooling_profiles)
        healthy_count = min(fp.healthy_count for fp in family_summaries)
        reset_eta = None
        priority_resets = starved_family_resets if starved_family_resets else all_future_resets
        if priority_resets:
            earliest_ts = min(priority_resets)
            if earliest_ts > base_now:
                reset_eta = format_compact_eta_seconds(earliest_ts - base_now)
        exposed_families = tuple(family_summaries)

    return SessionOAuthPoolHealth(
        harness=normalized,
        enabled_count=enabled_total,
        total_saved_count=len(all_saved),
        healthy_count=healthy_count,
        cooling_count=cooling_count,
        earliest_reset_eta=reset_eta,
        enabled_labels=tuple(p.label or p.profile_id for p in pool.enabled_profiles),
        family_pools=exposed_families,
    )


def summarize_session_model_family_readiness(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[tuple[str, str, int, int, str | None, bool], ...]:
    """Summarize `(harness, family, healthy_count, enabled_count, reset_eta, is_api_key)` across signed-in harnesses.

    Pure read-only inspection over cached OAuth pool / API-key state used by `Coordinator`
    intake (`build_session_overview`) so model allocation sees which physical quota buckets
    (such as Antigravity Gemini vs 3P Claude) are healthy or exhausted before calling `submit_task`.
    """
    base_now = time.time() if now is None else now
    norm_default = normalize_budget_harness_key(default_harness) if default_harness else ""
    ordered_harnesses = tuple(
        dict.fromkeys(
            (
                *((norm_default,) if norm_default in _ALL_REMOTE_HARNESS_KEYS else ()),
                *_ALL_REMOTE_HARNESS_KEYS,
            )
        )
    )
    rows: list[tuple[str, str, int, int, str | None, bool]] = []
    for harness_key in ordered_harnesses:
        auth = describe_session_auth(harness_key, session_directory)
        if auth.mode == "api_key":
            healthy_keys = len(auth.healthy_keys)
            total_keys = len(auth.all_keys)
            if harness_key == "antigravity":
                rows.append(("agy", "Gemini", healthy_keys, total_keys, None, True))
                rows.append(("agy", "Claude 3P", 0, 0, None, True))
            elif harness_key == "codex":
                rows.append(("codex", "Codex", healthy_keys, total_keys, None, True))
            elif harness_key == "claude":
                rows.append(("claude", "Claude", healthy_keys, total_keys, None, True))
            elif harness_key == "pi":
                rows.append(("pi", "API", healthy_keys, total_keys, None, True))
            continue

        pool = describe_session_oauth_pool(
            harness_key,
            session_directory,
            home=home,
            now=base_now,
        )
        if not pool.enabled_profiles:
            continue
        short_harness = "agy" if harness_key == "antigravity" else harness_key
        if harness_key == "antigravity":
            entry_agy_model = (
                entry_model if (norm_default == "antigravity" and entry_model) else None
            )
            entry_agy_family = (
                classify_harness_model_quota_family("antigravity", entry_agy_model, home=home)
                if entry_agy_model
                else "Gemini"
            )
            gemini_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Gemini"
                else "gemini-4-neon-high"
            )
            gemini_flash_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Gemini Flash"
                else "gemini-4-hydrogen-high"
            )
            claude_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Claude"
                else "claude-sonnet-5-5-high"
            )
            probe_models: tuple[str | None, ...] = (
                gemini_probe,
                gemini_flash_probe,
                claude_probe,
            )
        elif harness_key == "codex":
            probe_models = (
                entry_model if (norm_default == "codex" and entry_model) else "gpt-5.4",
            )
        elif harness_key == "claude":
            probe_models = (
                entry_model if (norm_default == "claude" and entry_model) else "claude-sonnet-4-6",
            )
        else:
            probe_models = (entry_model if (norm_default == "pi" and entry_model) else None,)

        health = summarize_session_oauth_pool_health(
            harness_key,
            session_directory,
            active_models=probe_models,
            home=home,
            now=base_now,
        )
        if health.enabled_count <= 0:
            continue
        if health.family_pools:
            for fam in health.family_pools:
                fam_label = (
                    "Claude 3P"
                    if (harness_key == "antigravity" and fam.family == "Claude")
                    else fam.family
                )
                rows.append(
                    (
                        short_harness,
                        fam_label,
                        fam.healthy_count,
                        fam.enabled_count,
                        fam.earliest_reset_eta,
                        False,
                    )
                )
        else:
            primary_fam = classify_harness_model_quota_family(
                harness_key,
                probe_models[0],
                home=home,
            )
            fam_label = (
                "Claude 3P"
                if (harness_key == "antigravity" and primary_fam == "Claude")
                else primary_fam
            )
            rows.append(
                (
                    short_harness,
                    fam_label,
                    health.healthy_count,
                    health.enabled_count,
                    health.earliest_reset_eta,
                    False,
                )
            )
    return tuple(rows)


def healthy_family_canonical_slugs(
    short_harness: str,
    family: str,
    *,
    is_api_key: bool,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
) -> tuple[str, ...]:
    """Return canonical executable non-Opus model slugs for one healthy `(harness, family)` row."""
    from forersi.agent_runtimes.account_profiles import (
        CLAUDE_DEFAULT_SONNET_KEY,
        CODEX_DEFAULT_MAIN_KEY,
        GOOGLE_AI_ULTRA_POOL_KEY,
        resolve_effective_harness_model,
    )

    clean_family = family.strip().lower()
    if "opus" in clean_family:
        return ()

    norm_default = normalize_budget_harness_key(default_harness) if default_harness else ""
    clean_entry = (entry_model or "").strip()
    if short_harness == "agy":
        from forersi.agent_runtimes.antigravity.customizations import agy_healthy_family_model_slugs

        return agy_healthy_family_model_slugs(family, is_api_key=is_api_key, home=home)

    if short_harness == "codex":
        if "spark" in clean_family:
            return ("gpt-5.3-codex-spark",)
        configured = resolve_effective_harness_model("codex", None, home=home)
        slugs: list[str] = []
        if norm_default == "codex" and clean_entry and "spark" not in clean_entry.lower():
            slugs.append(clean_entry)
        if (
            configured
            and configured != CODEX_DEFAULT_MAIN_KEY
            and "*" not in configured
            and classify_harness_model_quota_family("codex", configured, home=home).lower()
            == clean_family
        ):
            slugs.append(configured)
        if not slugs:
            slugs.append("gpt-5.4")
        return tuple(dict.fromkeys(slugs))

    if short_harness == "claude":
        if "haiku" in clean_family:
            return ("claude-haiku-4-5",)
        configured = resolve_effective_harness_model("claude", None, home=home)
        slugs = []
        if (
            norm_default == "claude"
            and clean_entry
            and "opus" not in clean_entry.lower()
            and "haiku" not in clean_entry.lower()
        ):
            slugs.append(clean_entry)
        if (
            configured
            and configured != CLAUDE_DEFAULT_SONNET_KEY
            and "*" not in configured
            and "opus" not in configured.lower()
            and "haiku" not in configured.lower()
        ):
            slugs.append(configured)
        if not slugs:
            slugs.append("claude-sonnet-4-6")
        return tuple(dict.fromkeys(slugs))

    if short_harness == "pi":
        configured = resolve_effective_harness_model("pi", None, home=home)
        slugs = []
        if norm_default == "pi" and clean_entry and "opus" not in clean_entry.lower():
            slugs.append(clean_entry)
        if (
            configured
            and configured != GOOGLE_AI_ULTRA_POOL_KEY
            and "*" not in configured
            and "opus" not in configured.lower()
            and classify_harness_model_quota_family("pi", configured, home=home).lower()
            == clean_family
        ):
            slugs.append(configured)
        if "google ultra" in clean_family:
            slugs.extend(("google-ai-ultra/gemini-4-neon", "google-ai-ultra/gemini-4-hydrogen"))
        elif "google flash" in clean_family:
            slugs.append("google/gemini-2.5-flash")
        elif "google pro" in clean_family:
            slugs.append("google/gemini-2.5-pro")
        elif "spark" in clean_family:
            slugs.append("openai-codex/gpt-5.3-codex-spark")
        elif "codex" in clean_family:
            slugs.append("openai-codex/gpt-5.4")
        elif "haiku" in clean_family:
            slugs.append("anthropic/claude-haiku-4-5")
        elif "anthropic" in clean_family or "claude" in clean_family:
            slugs.append("anthropic/claude-sonnet-4-6")
        elif "openai" in clean_family:
            slugs.append("openai/gpt-5.4")
        elif "deepseek" in clean_family:
            slugs.append("deepseek/deepseek-reasoner")
        return tuple(dict.fromkeys(slugs))

    return ()


def format_session_model_family_readiness_line(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str | None:
    """Format a compact one-line model-family pool readiness summary with canonical executable slugs."""
    rows = summarize_session_model_family_readiness(
        session_directory,
        default_harness=default_harness,
        entry_model=entry_model,
        home=home,
        now=now,
    )
    if not rows:
        return None
    healthy_bits: list[str] = []
    unavailable_bits: list[str] = []
    for short_harness, family, healthy_n, enabled_n, reset_eta, is_api_key in rows:
        if healthy_n > 0:
            count_part = (
                f"{healthy_n} key{'s' if healthy_n != 1 else ''}"
                if is_api_key
                else f"{healthy_n}/{enabled_n} healthy"
            )
            slugs = healthy_family_canonical_slugs(
                short_harness,
                family,
                is_api_key=is_api_key,
                default_harness=default_harness,
                entry_model=entry_model,
                home=home,
            )
            if slugs:
                slug_text = ", ".join(f"`{slug}`" for slug in slugs)
                detail = f"{count_part}; slugs: {slug_text}"
            elif "opus" in family.lower():
                detail = f"{count_part}; opt-in only"
            else:
                detail = count_part
            healthy_bits.append(f"{short_harness} {family} ({detail})")
        else:
            if is_api_key and enabled_n == 0:
                unavailable_bits.append(f"{short_harness} {family} (unavailable on API key)")
            else:
                eta_part = f", resets in {reset_eta}" if reset_eta else ""
                unavailable_bits.append(
                    f"{short_harness} {family} (0/{enabled_n} healthy{eta_part})"
                )
    parts: list[str] = []
    if healthy_bits:
        parts.append("healthy: " + ", ".join(healthy_bits))
    if unavailable_bits:
        parts.append("exhausted/unavailable: " + ", ".join(unavailable_bits))
    if not parts:
        return None
    return (
        "- Signed-in model-family pool health: "
        + "; ".join(parts)
        + " (use exact canonical slugs from healthy families above in `AgentAllocation.model`; "
        "do not select Opus models unless explicitly requested by the user)."
    )


def discover_session_seat_bindings(
    harness_key: str,
    session_directory: Path | None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[SeatAccountBinding, ...]:
    """Discover logical team seats across parent, companion sidecars, and managed inner RSI runs."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or session_directory is None:
        return ()
    owning_dir = resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
        prefer_enclosing_root=True,
    )
    if describe_session_auth(normalized, owning_dir).mode == "api_key":
        return ()

    base_now = time.time() if now is None else now
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    saved_by_id = {p.profile_id: p for p in all_saved}
    scopes: list[tuple[Path, str]] = [(owning_dir, "")]
    for inner_dir in find_managed_inner_directories(owning_dir):
        if inner_dir != owning_dir and inner_dir.is_dir():
            scopes.append((inner_dir, inner_dir.name))

    bindings: list[SeatAccountBinding] = []
    for scope_dir, scope_label in scopes:
        if describe_session_auth(normalized, scope_dir).mode == "api_key":
            continue
        pool = describe_session_oauth_pool(normalized, scope_dir, home=home, now=base_now)
        bindings.extend(
            _discover_single_scope_seat_bindings(
                normalized,
                scope_dir=scope_dir,
                scope_label=scope_label,
                pool=pool,
                all_saved=all_saved,
                saved_by_id=saved_by_id,
                home=home,
                now=base_now,
            )
        )
    return tuple(bindings)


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
            if (
                not allow_unassessed_fallback
                or (session_dir is not None and pool.restrict_profiles)
            )
            else active_account_profile_id(normalized, home=home)
        )
        return (fallback, session_dir)
    frontier = _select_concurrent_frontier(assessments, allow_idle_ignition=True)
    return (
        frontier[zlib.crc32(shard_seed.encode()) % len(frontier)].profile.profile_id,
        session_dir,
    )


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
    """Resolve and persist a member seat's `SeatProfileLease` off the event loop."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    pool, fallback_id = _resolve_pool_or_fallback_id(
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
        _resolve_leased_profile(pool.enabled_profiles, existing_lease)
        if existing_lease is not None
        else None
    )
    assessed, assessed_fallback = _evaluate_desired_seat_profile(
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
        return assessed_fallback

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
        updated_existing = replace(
            existing_lease,
            profile_id=chosen_id,
            fingerprint=chosen_profile.fingerprint or existing_lease.fingerprint,
            anchor_long_reset_at=existing_lease.anchor_long_reset_at
            or (assessed.long_resets_at or assessed.crossed_long_reset_at),
            anchor_short_reset_at=assessed.short_resets_at or existing_lease.anchor_short_reset_at,
        )
        if updated_existing != existing_lease:
            _persist_seat_lease(normalized, workflow_directory, base_full_seat, updated_existing)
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
    pool, _ = _resolve_pool_or_fallback_id(
        normalized,
        workflow_directory,
        default_model=model,
        home=home,
        now=base_now,
    )
    if pool is None or workflow_directory is None or len(pool.enabled_profiles) < 2:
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
            primary_chosen, model=model, now=base_now
        )
        refreshed_pool = replace(pool, seat_leases=dict(raw_leases), updated_at=base_now)
        for sibling_seat, sibling_lease in list(raw_leases.items()):
            if sibling_seat == base_full_seat:
                continue
            if sibling_lease.profile_id != exhausted_profile_id and not (
                exhausted_fp and sibling_lease.fingerprint == exhausted_fp
            ):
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
        if _resolve_leased_profile(allowed_profiles, lease) is None:
            raw_leases.pop(seat_key, None)
            mutated = True
    return mutated


def _write_or_clear_leases(
    payload: dict[str, object],
    raw_leases: Mapping[str, SeatProfileLease],
) -> None:
    if raw_leases:
        payload["seat_leases"] = _serialize_seat_leases(raw_leases)
    else:
        payload.pop("seat_leases", None)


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
    target_session = _enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    deferred_seats = {s.strip().lower() for s in defer_lease_rebind_seats if s and s.strip()}
    synced_enabled_payload: list[str] | None = None
    clear_enabled_restriction = False

    pool_file = session_harness_dir(normalized, target_session) / _SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        if enabled_profile_ids is not None:
            cleaned_ids: list[str] = []
            for raw_tok in enabled_profile_ids:
                if not isinstance(raw_tok, str) or not (tok := raw_tok.strip()):
                    continue
                if tok.lower() in ("all", "*"):
                    cleaned_ids = ["all"]
                    break
                matched = _match_saved_profile(all_saved, tok)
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
                        and (target_prof := _match_saved_profile(all_saved, assigned_tok))
                        is not None
                    ):
                        leased_prof = _resolve_leased_profile(all_saved, lease)
                        if leased_prof is None or leased_prof.profile_id != target_prof.profile_id:
                            raw_leases[seat_key] = SeatProfileLease(
                                profile_id=target_prof.profile_id,
                                model_key=lease.model_key,
                                pinned_at=base_now,
                                fingerprint=target_prof.fingerprint,
                            )
        _write_or_clear_leases(payload, raw_leases)
        if enabled_profile_ids is not None:
            payload["pool_configured_at"] = base_now
        payload["updated_at"] = base_now

    if sync_coupled_sessions and enabled_profile_ids is not None:
        for coupled_dir in _resolve_coupled_oauth_session_dirs(target_session):
            if coupled_dir != target_session and coupled_dir.is_dir():
                _mirror_enabled_profiles_to_session(
                    normalized,
                    coupled_dir,
                    all_saved=all_saved,
                    enabled_ids=None if clear_enabled_restriction else synced_enabled_payload,
                    now=base_now,
                )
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
    target_session = _enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    target_profile: SavedAccountProfile | None = None
    if (
        profile_id is not None
        and (clean_tok := profile_id.strip())
        and clean_tok.lower() not in _UNPIN_ASSIGNMENT_TOKENS
    ):
        target_profile = _match_saved_profile(all_saved, clean_tok)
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
    clean_node = _normalize_node_host_token(node_label).lower() if node_label else ""
    node_alias_keys = (
        {f"{clean_node}:{k}" for k in alias_keys if ":" not in k} if clean_node else set()
    )

    deferred = False
    pool_file = session_harness_dir(normalized, target_session) / _SESSION_OAUTH_PROFILES_FILENAME
    with mutate_locked_private_json(pool_file) as payload:
        if "enabled_profiles" not in payload and current_pool.restrict_profiles:
            payload["enabled_profiles"] = list(current_pool.configured_profile_ids)
        raw_assign = {
            **dict(current_pool.assignments),
            **_parse_assignments_field(payload.get("assignments")),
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

        raw_leases = _parse_seat_leases_field(payload.get("seat_leases"))
        existing_lease = raw_leases.get(base_full_seat)
        leased_profile = (
            _resolve_leased_profile(current_pool.enabled_profiles, existing_lease)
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
            _rebind_seat_lease_auto(
                normalized,
                replace(current_pool, assignments=dict(raw_assign), seat_leases=dict(raw_leases)),
                raw_leases,
                clean_group=clean_group,
                base_agent=base_agent,
                base_full_seat=base_full_seat,
                model=default_model,
                drop_when_none=True,
                home=home,
                now=base_now,
            )
        _write_or_clear_leases(payload, raw_leases)
        payload["updated_at"] = base_now

    outer_dir = read_parent_outer_session_dir(target_session)
    if outer_dir is not None and outer_dir != target_session:
        outer_file = session_harness_dir(normalized, outer_dir) / _SESSION_OAUTH_PROFILES_FILENAME
        if outer_file.is_file():
            outer_prune_keys = {
                f"{scoped_prefix}{k}" for k in alias_keys if not k.startswith(scoped_prefix)
            }
            if clean_group in _INNER_TASK_ONLY_WORKGROUPS:
                outer_prune_keys.update(k for k in alias_keys if not k.startswith(scoped_prefix))
            with mutate_locked_private_json(outer_file) as o_payload:
                o_assign = _parse_assignments_field(o_payload.get("assignments"))
                if any(o_assign.pop(p_key, None) is not None for p_key in outer_prune_keys):
                    if o_assign:
                        o_payload["assignments"] = o_assign
                    else:
                        o_payload.pop("assignments", None)
                    o_payload["updated_at"] = base_now

    _invalidate_seat_resolution_cache()
    return (
        describe_session_oauth_pool(normalized, target_session, home=home, now=base_now),
        deferred,
    )


def _rebind_seat_lease_auto(
    normalized: str,
    working_pool: SessionOAuthPoolSnapshot,
    raw_leases: dict[str, SeatProfileLease],
    *,
    clean_group: str,
    base_agent: str,
    base_full_seat: str,
    model: str | None,
    drop_when_none: bool,
    home: Path | None,
    now: float,
) -> bool:
    auto_chosen = _select_best_profile_for_seat(
        normalized,
        pool=working_pool,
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
    local_root = _enclosing_subworkflow_root_dir(session_directory)
    base_now = time.time()
    existing_bindings = discover_session_seat_bindings(
        normalized, local_root, home=home, now=base_now
    )
    mid_conv_by_dir: dict[Path, set[str]] = {}
    seats_by_dir: dict[Path, list[SeatAccountBinding]] = {}
    for binding in existing_bindings:
        sdir = _enclosing_subworkflow_root_dir(binding.session_directory)
        seats_by_dir.setdefault(sdir, []).append(binding)
        if binding.is_mid_conversation:
            mid_conv_by_dir.setdefault(sdir, set()).add(binding.base_full_seat)

    for sdir in _resolve_coupled_oauth_session_dirs(local_root):
        pool_file = session_harness_dir(normalized, sdir) / _SESSION_OAUTH_PROFILES_FILENAME
        if not pool_file.is_file():
            continue
        current_pool = describe_session_oauth_pool(normalized, sdir, home=home, now=base_now)
        mid_seats = mid_conv_by_dir.get(sdir, set())
        with mutate_locked_private_json(pool_file) as payload:
            had_assignments = payload.pop("assignments", None) is not None
            raw_leases = _parse_seat_leases_field(payload.get("seat_leases"))
            leases_changed = False
            for seat in seats_by_dir.get(sdir, ()):
                if seat.base_full_seat in mid_seats:
                    continue
                if seat.assignment_mode != "pinned" and seat.base_full_seat in raw_leases:
                    continue
                if _rebind_seat_lease_auto(
                    normalized,
                    replace(current_pool, assignments={}, seat_leases=dict(raw_leases)),
                    raw_leases,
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
                _write_or_clear_leases(payload, raw_leases)
            if had_assignments or leases_changed:
                payload["updated_at"] = base_now
    _invalidate_seat_resolution_cache()
    return describe_session_oauth_pool(normalized, local_root, home=home, now=base_now)


def parse_cli_account_profile_specs(
    specs: Sequence[str],
    *,
    default_harness: str = "pi",
) -> dict[str, tuple[list[str], dict[str, str]]]:
    """Parse `--account-profile` tokens into `{normalized_harness: (explicit_pool_ids, assignments)}`."""
    fallback_harness = normalize_budget_harness_key(default_harness)
    parsed: dict[str, tuple[list[str], dict[str, str]]] = {}

    for raw_entry in specs:
        for raw_spec in raw_entry.split(";"):
            if not (token := raw_spec.strip()):
                continue
            target_harness, body = fallback_harness, token
            if ":" in token:
                prefix, remainder = token.split(":", 1)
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

            enabled_ids, assignments = parsed.setdefault(target_harness, ([], {}))
            for item in (part.strip() for part in body.split(",") if part.strip()):
                if "=" in item:
                    seat_raw, prof_raw = item.split("=", 1)
                    seat_clean, prof_clean = seat_raw.strip().lower(), prof_raw.strip()
                    if not seat_clean or not prof_clean:
                        raise ValueError(
                            f"Invalid seat assignment {item!r} in --account-profile "
                            "(expected <seat>=<profile_id> or <seat>=all to unpin)."
                        )
                    assignments[seat_clean] = (
                        "" if prof_clean.lower() in _UNPIN_ASSIGNMENT_TOKENS else prof_clean
                    )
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
            or "no signed-in profiles saved"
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
                    f"Account profile {tok!r} was not found among signed-in {harness_name} profiles ({available_hint})."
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
    """Apply `--account-profile` overrides into `session_directory` prior to host spawn."""
    if not specs:
        return
    for harness_name, (enabled_ids, assignments) in validate_cli_account_profile_specs(
        specs,
        default_harness=default_harness,
        home=home,
    ).items():
        existing = describe_session_oauth_pool(harness_name, session_directory, home=home)
        base_assignments = {} if enabled_ids == ["all"] else dict(existing.assignments)
        for seat_key, target_id in assignments.items():
            if not target_id:
                base_assignments.pop(seat_key, None)
            else:
                base_assignments[seat_key] = target_id
        configure_session_oauth_profiles(
            harness_name,
            session_directory,
            enabled_profile_ids=enabled_ids or None,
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
    for harness_name in _ALL_REMOTE_HARNESS_KEYS:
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
    resolved_parent = _enclosing_subworkflow_root_dir(parent_session_directory)
    resolved_child = _enclosing_subworkflow_root_dir(child_session_directory)
    if resolved_parent == resolved_child:
        return {}
    child_scope = resolved_child.name.lower()
    seeded: dict[str, tuple[str, ...]] = {}
    any_parent_policy = False
    for harness_name in _ALL_REMOTE_HARNESS_KEYS:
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
            _parse_assignments_field(parent_local.get("assignments")),
            child_scope=child_scope,
        )
        configured_ts = (
            _opt_float(policy_data.get("pool_configured_at"))
            or _opt_float(policy_data.get("updated_at"))
            or _opt_float(parent_local.get("updated_at"))
            or time.time()
        )
        child_pool_file = (
            session_harness_dir(harness_name, resolved_child) / _SESSION_OAUTH_PROFILES_FILENAME
        )
        with mutate_locked_private_json(child_pool_file) as payload:
            if (_opt_float(payload.get("pool_configured_at")) or 0.0) <= configured_ts:
                if restrict:
                    payload["enabled_profiles"] = list(configured_ids)
                else:
                    payload.pop("enabled_profiles", None)
                payload["pool_configured_at"] = configured_ts
            if child_seeded_assignments and "assignments" not in payload:
                payload["assignments"] = dict(child_seeded_assignments)
            payload["updated_at"] = max(_opt_float(payload.get("updated_at")) or 0.0, configured_ts)
        seeded[harness_name] = configured_ids

    if not any_parent_policy and fallback_specs:
        apply_cli_session_account_profiles(
            resolved_child,
            fallback_specs,
            default_harness=default_harness,
            home=home,
        )
        for harness_name in _ALL_REMOTE_HARNESS_KEYS:
            snap = describe_session_oauth_pool(harness_name, resolved_child, home=home)
            if snap.restrict_profiles or snap.assignments:
                seeded[harness_name] = tuple(p.profile_id for p in snap.enabled_profiles)
    if seeded:
        _invalidate_seat_resolution_cache()
    return seeded


# -------------------------------------------------------------------------
# Internal stat-signature caching, ranking, and single-pass scope seat/model discovery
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
        *(
            str(h_dir / fname)
            for h_dir in candidate_session_harness_dirs(normalized, workflow_directory)
            for fname in (
                _SESSION_OAUTH_PROFILES_FILENAME,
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


def _build_seat_resolution_signature(
    normalized: str,
    workflow_directory: Path,
    *,
    home: Path | None,
) -> tuple[object, ...]:
    watched = _watched_paths_for_seat_resolution(normalized, workflow_directory, home)
    outer_dir = read_parent_outer_session_dir(workflow_directory)
    outer_watched = (
        (str(session_harness_dir(normalized, outer_dir) / SESSION_OAUTH_PROFILES_FILENAME),)
        if outer_dir is not None
        else ()
    )
    env = os.environ
    return (
        env.get("AGY_ADC_AUTH"),
        env.get("GEMINI_API_KEYS"),
        env.get("GEMINI_API_KEY"),
        env.get("OPENAI_API_KEYS"),
        env.get("ANTHROPIC_API_KEYS"),
        env.get("PI_API_KEYS"),
        tuple(_fast_stat_pair(p) for p in (*watched, *outer_watched)),
    )


def _invalidate_seat_resolution_cache() -> None:
    with _SEAT_RESOLUTION_CACHE_LOCK:
        _SEAT_RESOLUTION_CACHE.clear()


def _resolve_leased_profile(
    profiles: Sequence[SavedAccountProfile],
    lease: SeatProfileLease,
) -> SavedAccountProfile | None:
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
    seat_counts = _count_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
    )
    tighter = [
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
                home=home,
                now=now,
            )
        )
        is not None
        and assessed.slack_seconds is not None
        and assessed.slack_seconds + _POST_RESET_YIELD_SLACK_GAP_SECONDS <= current_slack_seconds
    ]
    if not tighter:
        return None
    tighter.sort(
        key=lambda item: (
            item.pi_tier,
            cast(float, item.slack_seconds),
            item.active_seat_count,
            item.profile.profile_id,
        )
    )
    return tighter[0]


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
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    existing_lease = pool.seat_leases.get(base_full_seat)
    leased_profile = (
        _resolve_leased_profile(pool.enabled_profiles, existing_lease)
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
                effective_existing.post_long_reset_turn_at is not None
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
    return (
        None,
        leased_profile.profile_id
        if leased_profile is not None
        else pool.enabled_profiles[0].profile_id,
    )


def _select_concurrent_frontier(
    assessments: Sequence[ProfileRunwayAssessment],
    *,
    allow_idle_ignition: bool,
) -> list[ProfileRunwayAssessment]:
    if len(assessments) <= 1:
        return list(assessments)
    best_pi_tier = min(item.pi_tier for item in assessments)
    tier_matched = [item for item in assessments if item.pi_tier == best_pi_tier]

    if allow_idle_ignition:
        unmanned_long = [
            item
            for item in tier_matched
            if item.needs_long_ignition and item.active_seat_count == 0
        ]
        if unmanned_long:
            unmanned_long.sort(
                key=lambda item: (not item.profile.is_active, item.profile.profile_id)
            )
            return [unmanned_long[0]]
        unmanned_short = [
            item
            for item in tier_matched
            if item.needs_urgent_short_ignition and item.active_seat_count == 0
        ]
        if unmanned_short:
            unmanned_short.sort(
                key=lambda item: (
                    item.slack_seconds if item.slack_seconds is not None else float("inf"),
                    item.profile.profile_id,
                )
            )
            return unmanned_short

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

    seat_counts = _count_leased_seats_by_profile(
        pool.seat_leases,
        pool.enabled_profiles,
        exclude_seat=base_full_seat,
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
    return least_loaded[
        deterministic_member_slot_index(clean_group, base_agent) % len(least_loaded)
    ]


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


def _count_leased_seats_by_profile(
    seat_leases: Mapping[str, SeatProfileLease],
    enabled_profiles: Sequence[SavedAccountProfile],
    *,
    exclude_seat: str = "",
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for seat_key, lease in seat_leases.items():
        if (
            seat_key != exclude_seat
            and (matched := _resolve_leased_profile(enabled_profiles, lease)) is not None
        ):
            counts[matched.profile_id] = counts.get(matched.profile_id, 0) + 1
    return counts


def _match_saved_profile(
    profiles: Sequence[SavedAccountProfile],
    token: str,
) -> SavedAccountProfile | None:
    if not (clean := token.strip()):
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
    current = session_directory.expanduser().resolve()
    for _ in range(4):
        if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            break
        current = current.parent.parent
    return current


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
        if head in _INNER_TASK_ONLY_WORKGROUPS or stem in _INNER_TASK_ONLY_WORKGROUPS:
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
    local_root = _enclosing_subworkflow_root_dir(workflow_directory)
    local_scope = local_root.name.lower()
    scoped: dict[str, str] = {}

    outer_dir = read_parent_outer_session_dir(local_root)
    if outer_dir is not None and outer_dir != local_root:
        outer_path = (
            session_harness_dir(normalized_harness, outer_dir) / _SESSION_OAUTH_PROFILES_FILENAME
        )
        outer_loaded = read_cached_private_json(outer_path) if outer_path.is_file() else None
        if isinstance(outer_loaded, Mapping):
            scoped.update(
                _extract_child_inherited_assignments(
                    _parse_assignments_field(outer_loaded.get("assignments")),
                    child_scope=local_scope,
                )
            )

    prefix = f"{local_scope}:"
    for key, val in _parse_assignments_field(local_data.get("assignments")).items():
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
        if isinstance(loaded, dict) and _has_pool_membership_policy(loaded):
            policy_candidates.append(
                (_opt_float(loaded.get("pool_configured_at")) or 0.0, idx, loaded)
            )

    policy_data = (
        max(policy_candidates, key=lambda item: (item[0], item[1]))[2]
        if policy_candidates
        else lease_data
    )
    return (policy_data, lease_data)


def _resolve_coupled_oauth_session_dirs(session_directory: Path) -> tuple[Path, ...]:
    resolved = _enclosing_subworkflow_root_dir(session_directory)
    outer_dir = read_parent_outer_session_dir(resolved) or resolved
    ordered: list[Path] = []
    for candidate in (outer_dir, *find_managed_inner_directories(outer_dir)):
        if candidate not in ordered and candidate.is_dir():
            ordered.append(candidate)
    return tuple(ordered)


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
            raw_leases = _parse_seat_leases_field(payload.get("seat_leases"))
            if _prune_disallowed_leases(raw_leases, all_saved, enabled_ids):
                _write_or_clear_leases(payload, raw_leases)
        payload["pool_configured_at"] = now
        payload["updated_at"] = now


def _iter_active_companion_state_dirs(scope_dir: Path, normalized_harness: str) -> list[Path]:
    parent_record = (
        read_json_object(
            scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    parent_state = str(parent_record.get("state") or "").strip().lower()
    dirs: list[Path] = [scope_dir]
    sub_root = scope_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if not sub_root.is_dir():
        return dirs
    with suppress(OSError):
        for child_dir in sorted(sub_root.iterdir()):
            if not child_dir.is_dir():
                continue
            resolved_child = child_dir.resolve()
            if (
                resolve_owning_pool_session_dir(
                    normalized_harness,
                    resolved_child,
                    filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
                    prefer_enclosing_root=True,
                )
                != scope_dir
            ):
                continue
            child_record = (
                read_json_object(
                    resolved_child
                    / WorkflowConfig.RUNTIME_DIR_NAME
                    / WorkflowConfig.SESSION_RECORD_NAME
                )
                or {}
            )
            child_state = str(child_record.get("state") or "").strip().lower()
            if child_state in ("completed", "failed"):
                continue
            if parent_state == "running" and child_state not in ("running", ""):
                child_stop = str(child_record.get("stop_reason") or "").strip().lower()
                if "quota" not in child_stop and "parent session" not in child_stop:
                    continue
            dirs.append(resolved_child)
    return dirs


def _extract_leased_unit_host(raw_unit: object) -> str | None:
    if not (text := str(raw_unit or "").strip()):
        return None
    if text.startswith("ssh://"):
        return _normalize_node_host_token(text)
    if "@" in text:
        return _normalize_node_host_token(text.split(":", 1)[0])
    if ":" in text:
        head, _ = text.split(":", 1)
        if head and not head.lower().startswith(
            ("gpu", "cuda", "cpu", "npu", "tpu", "slot", "unit")
        ):
            return _normalize_node_host_token(head)
    return None


def _resolve_scope_member_node_map(scope_dir: Path) -> dict[str, str]:
    loaded_states = read_cached_private_json(
        scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    )
    if not isinstance(loaded_states, Mapping) or not isinstance(
        leases := loaded_states.get("hardware_leases"), list
    ):
        return {}
    node_by_seat: dict[str, str] = {}
    for row in leases:
        if isinstance(row, Mapping):
            holder = str(row.get("holder") or row.get("member") or "").strip().lower()
            host = _extract_leased_unit_host(
                row.get("host") or row.get("node") or row.get("unit_id")
            )
            if holder and host:
                node_by_seat[holder] = host
    return node_by_seat


def _has_persisted_member_conversation(
    normalized_harness: str,
    member_dir: Path,
    workgroup: str,
    agent_name: str,
    *,
    native_session_id: str | None,
) -> bool:
    if native_session_id and native_session_id.strip():
        return True
    h_dir = session_harness_dir(normalized_harness, member_dir)
    if not h_dir.is_dir():
        return False
    stem = f"member-{workgroup.encode().hex()}-{agent_name.encode().hex()}"
    if normalized_harness in ("antigravity", "codex"):
        return (h_dir / f"{stem}.id").is_file()
    if normalized_harness == "claude":
        return (h_dir / f"{stem}.session").is_file()
    return (h_dir / stem / "session.jsonl").is_file()


def _collect_scope_raw_seat_records(
    normalized: str,
    *,
    scope_dir: Path,
    pool: SessionOAuthPoolSnapshot | None = None,
    live_members_override: tuple[Path, Sequence[Mapping[str, object]]] | None = None,
) -> tuple[dict[str, dict[str, object]], list[str], bool, str, str]:
    """Single-owner scan of `workflow.json`, `agent_states.json`, `revision_<N>.json`, and `pool`.

    Shared by `_discover_single_scope_seat_bindings` and `_resolve_session_active_models_for_harness`
    so active models and logical seat bindings never run parallel JSON/revision traversals.
    """
    wf_record = (
        read_json_object(
            scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    default_harness = normalize_budget_harness_key(str(wf_record.get("harness") or normalized))
    default_model = (
        str(wf_record.get("model") or wf_record.get("entry_model") or "").strip() or None
    )
    session_state = str(wf_record.get("state") or "").strip().lower()
    default_node = _resolve_default_session_node_label(scope_dir)
    leased_node_by_seat = _resolve_scope_member_node_map(scope_dir)

    seat_records: dict[str, dict[str, object]] = {}
    foreign_harness_seats: set[str] = set()
    active_models: list[str] = []
    saw_untyped_slot = False

    def note_model(m_str: str | None) -> None:
        nonlocal saw_untyped_slot
        if m_str:
            if m_str not in active_models:
                active_models.append(m_str)
        else:
            saw_untyped_slot = True

    state_dirs = _iter_active_companion_state_dirs(scope_dir, normalized)
    for target_dir in state_dirs:
        is_sidecar = target_dir != scope_dir
        if live_members_override is not None and target_dir.resolve() == live_members_override[0]:
            raw_members: Sequence[object] | None = live_members_override[1]
        else:
            loaded_states = read_cached_private_json(
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            )
            disk_members = (
                loaded_states.get("members") if isinstance(loaded_states, Mapping) else None
            )
            raw_members = disk_members if isinstance(disk_members, list) else None
        if isinstance(raw_members, Sequence):
            for entry in raw_members:
                if not isinstance(entry, Mapping):
                    continue
                wg_raw = str(entry.get("workgroup") or "").strip()
                ag_raw = str(entry.get("agent") or "").strip()
                role_raw = str(entry.get("role") or "").strip()
                st_val = str(entry.get("state") or "ready").strip().lower()
                raw_h = str(entry.get("harness") or "").strip()
                member_h = normalize_budget_harness_key(raw_h) if raw_h else default_harness
                m_val = str(entry["model"]).strip() if entry.get("model") else default_model
                if member_h == normalized and st_val not in ("retired", "failed"):
                    note_model(m_val)
                if (
                    not wg_raw
                    or not ag_raw
                    or (is_sidecar and (ag_raw == "coordinator" or role_raw == "Coordinator"))
                ):
                    continue
                clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
                    wg_raw, ag_raw
                )
                if member_h != normalized:
                    if st_val != "retired":
                        foreign_harness_seats.add(base_full_seat)
                    continue
                rank = (
                    0 if st_val not in ("retired", "failed") else 1,
                    -parse_member_seat_and_generation(ag_raw)[2],
                )
                prior = seat_records.get(base_full_seat)
                if prior is not None and cast(tuple[int, int], prior["rank"]) <= rank:
                    continue
                raw_items = entry.get("item_ids")
                item_ids = (
                    tuple(str(x).strip() for x in raw_items if x is not None and str(x).strip())
                    if isinstance(raw_items, list)
                    else ()
                )
                native_sid = (
                    str(entry["native_session_id"]).strip()
                    if isinstance(entry.get("native_session_id"), str)
                    else None
                )
                live_acct_pid = (
                    str(entry["account_profile"]).strip()
                    if isinstance(entry.get("account_profile"), str)
                    and not str(entry["account_profile"]).startswith("api_key:")
                    else None
                )
                seat_node = (
                    _extract_leased_unit_host(entry.get("node") or entry.get("host"))
                    or leased_node_by_seat.get(base_full_seat)
                    or leased_node_by_seat.get(f"{wg_raw}/{ag_raw}".lower())
                    or _resolve_default_session_node_label(target_dir, explicit_host=default_node)
                )
                seat_records[base_full_seat] = {
                    "rank": rank,
                    "workgroup": clean_group,
                    "base_agent": base_agent,
                    "active_agent": ag_raw,
                    "role_name": role_raw or base_agent.split("-", 1)[0].capitalize(),
                    "model": m_val,
                    "state": "sleeping" if st_val == "retired" else st_val,
                    "item_ids": item_ids,
                    "has_conv": _has_persisted_member_conversation(
                        normalized, target_dir, wg_raw, ag_raw, native_session_id=native_sid
                    ),
                    "live_profile_id": live_acct_pid or None,
                    "node_label": seat_node,
                }

        rev_dict = read_latest_task_revision(target_dir) or {}
        sub_dict = (
            rev_dict.get("task_submission")
            if isinstance(rev_dict, Mapping)
            and isinstance(rev_dict.get("task_submission"), Mapping)
            else rev_dict
        )
        team_dict = sub_dict.get("agent_team") if isinstance(sub_dict, Mapping) else None
        roles_dict = team_dict.get("roles") if isinstance(team_dict, Mapping) else None
        constraints_dict = sub_dict.get("constraints") if isinstance(sub_dict, Mapping) else None
        if not isinstance(roles_dict, Mapping):
            continue
        donor_model: str | None = None
        for role_key, raw_allocs in roles_dict.items():
            if not isinstance(role_key, str) or not isinstance(raw_allocs, list):
                continue
            role_lower = role_key.strip().lower()
            if is_sidecar and role_lower == "coordinator":
                continue
            wg_name, stem = _CANONICAL_ROLE_WORKGROUP.get(
                role_lower, (f"{role_lower}s", role_lower)
            )
            total_slots_for_role = 0
            matching_models: list[str | None] = []
            for alloc in raw_allocs:
                if not isinstance(alloc, Mapping) or (q_raw := alloc.get("quota", 1)) == 0:
                    continue
                q_count = (
                    1 if q_raw == "unlimited" else (int(q_raw) if isinstance(q_raw, int) else 1)
                )
                if q_count <= 0:
                    continue
                alloc_h = normalize_budget_harness_key(str(alloc.get("harness") or default_harness))
                alloc_m = str(alloc["model"]).strip() if alloc.get("model") else None
                total_slots_for_role += q_count
                if alloc_h == normalized:
                    note_model(alloc_m or default_model)
                    if donor_model is None and alloc_m:
                        donor_model = alloc_m
                    matching_models.extend([alloc_m] * min(q_count, 16))
            if not matching_models:
                continue
            slot_indices = (
                range(1, len(matching_models) + 1)
                if len(matching_models) == total_slots_for_role
                else range(1, min(total_slots_for_role, 16) + 1)
            )
            assigned_matching = 0
            for idx in slot_indices:
                base_ag = stem if stem in ("coordinator", "lead") else f"{stem}-{idx}"
                _, _, canonical_base, base_full = normalize_member_base_seat(wg_name, base_ag)
                if base_full in foreign_harness_seats:
                    continue
                if base_full in seat_records:
                    assigned_matching += 1
                    continue
                if assigned_matching >= len(matching_models):
                    break
                m_val = matching_models[assigned_matching]
                assigned_matching += 1
                seat_records[base_full] = {
                    "rank": (2, idx),
                    "workgroup": wg_name,
                    "base_agent": canonical_base,
                    "active_agent": canonical_base,
                    "role_name": role_key.strip(),
                    "model": m_val or default_model,
                    "state": "paused" if session_state == "stopped" else "unspawned",
                    "item_ids": (),
                    "has_conv": False,
                    "live_profile_id": None,
                    "node_label": leased_node_by_seat.get(base_full, default_node),
                }

        explicit_kb_allocs = next(
            (
                raw_allocs
                for role_key, raw_allocs in roles_dict.items()
                if isinstance(role_key, str)
                and role_key.strip().lower() == "knowledge"
                and isinstance(raw_allocs, list)
            ),
            None,
        )
        kb_role_disabled = explicit_kb_allocs is not None and not any(
            isinstance(alloc, Mapping)
            and (
                (q_val := alloc.get("quota", 1)) == "unlimited"
                or (isinstance(q_val, int) and not isinstance(q_val, bool) and q_val > 0)
            )
            for alloc in explicit_kb_allocs
        )
        if (
            not is_sidecar
            and not kb_role_disabled
            and isinstance(constraints_dict, Mapping)
            and resolve_exploration_cadence_policy(
                target_dir,
                revision_payload=rev_dict,
            ).knowledge_curation_interval
            > 0
            and "knowledge/knowledge-1" not in seat_records
            and "knowledge/knowledge-1" not in foreign_harness_seats
            and (donor_model is not None or default_harness == normalized)
        ):
            seat_records["knowledge/knowledge-1"] = {
                "rank": (2, 1),
                "workgroup": "knowledge",
                "base_agent": "knowledge-1",
                "active_agent": "knowledge-1",
                "role_name": "Knowledge",
                "model": donor_model or default_model,
                "state": "paused" if session_state == "stopped" else "unspawned",
                "item_ids": (),
                "has_conv": False,
                "live_profile_id": None,
                "node_label": leased_node_by_seat.get("knowledge/knowledge-1", default_node),
            }

    if (
        not active_models
        and not saw_untyped_slot
        and default_harness == normalized
        and default_model
    ):
        active_models.append(default_model)

    if pool is not None:
        for raw_seat_key in (*pool.seat_leases.keys(), *pool.assignments.keys()):
            explicit_node, seat_part = (
                (
                    _normalize_node_host_token(raw_seat_key.split(":", 1)[0]),
                    raw_seat_key.split(":", 1)[1],
                )
                if ":" in raw_seat_key
                else ("", raw_seat_key)
            )
            if seat_part in _WORKGROUP_DISPLAY_ORDER:
                continue
            wg_part, sep, ag_part = seat_part.partition("/")
            if not sep:
                stem_guess = parse_member_seat_and_generation(seat_part)[0].lower()
                wg_part = _CANONICAL_ROLE_WORKGROUP.get(stem_guess, (f"{stem_guess}s", stem_guess))[
                    0
                ]
                ag_part = seat_part
            clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
                wg_part, ag_part
            )
            if base_full_seat in seat_records or base_full_seat in foreign_harness_seats:
                continue
            seat_records[base_full_seat] = {
                "rank": (3, 0),
                "workgroup": clean_group,
                "base_agent": base_agent,
                "active_agent": base_agent,
                "role_name": base_agent.split("-", 1)[0].capitalize(),
                "model": default_model,
                "state": "paused" if session_state == "stopped" else "sleeping",
                "item_ids": (),
                "has_conv": False,
                "live_profile_id": None,
                "node_label": explicit_node
                or leased_node_by_seat.get(base_full_seat, default_node),
            }

    return seat_records, active_models, saw_untyped_slot, session_state, default_node


def collect_session_active_harness_models(
    harness_key: str,
    session_directory: Path | None,
    *,
    members: Sequence[Mapping[str, object]] = (),
) -> tuple[str | None, ...]:
    """Collect active non-retired models running on `harness_key` across the session and sidecars."""
    normalized = normalize_budget_harness_key(harness_key)
    collected: list[str | None] = []
    seen: set[str | None] = set()

    def _record_model(raw_model: object, fallback_model: str | None = None) -> None:
        m_str = (
            str(raw_model).strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else fallback_model
        )
        key = m_str.lower() if m_str is not None else None
        if key not in seen:
            seen.add(key)
            collected.append(m_str)

    default_root_harness = normalized
    default_root_model: str | None = None
    resolved_caller_dir: Path | None = None
    if session_directory is not None:
        with suppress(OSError):
            resolved_caller_dir = session_directory.resolve()
        wf_rec = (
            read_json_object(
                session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        raw_def_h = str(wf_rec.get("harness") or "").strip()
        if raw_def_h:
            default_root_harness = normalize_budget_harness_key(raw_def_h)
        raw_def_m = str(wf_rec.get("model") or "").strip()
        if raw_def_m:
            default_root_model = raw_def_m

    for entry in members:
        st_val = str(entry.get("state") or "ready").strip().lower()
        if st_val in ("retired", "failed"):
            continue
        raw_h = str(entry.get("harness") or "").strip()
        member_h = normalize_budget_harness_key(raw_h) if raw_h else default_root_harness
        if member_h == normalized:
            _record_model(entry.get("model"), default_root_model)

    if session_directory is not None and session_directory.is_dir():
        owning_dir = resolve_owning_pool_session_dir(
            normalized,
            session_directory,
            filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
            prefer_enclosing_root=True,
        )
        coupled_dirs = _resolve_coupled_oauth_session_dirs(owning_dir)
        if owning_dir not in coupled_dirs and owning_dir.is_dir():
            coupled_dirs = (owning_dir, *coupled_dirs)
        for scope_dir in coupled_dirs:
            for target_dir in _iter_active_companion_state_dirs(scope_dir, normalized):
                is_sidecar = target_dir != scope_dir
                wf_record = (
                    read_json_object(
                        target_dir
                        / WorkflowConfig.RUNTIME_DIR_NAME
                        / WorkflowConfig.SESSION_RECORD_NAME
                    )
                    or {}
                )
                scope_default_h = normalize_budget_harness_key(
                    str(wf_record.get("harness") or normalized)
                )
                raw_scope_m = str(wf_record.get("model") or "").strip()
                scope_default_m = raw_scope_m or None
                has_live_coordinator = False
                use_caller_members = bool(
                    members
                    and resolved_caller_dir is not None
                    and target_dir.resolve() == resolved_caller_dir
                )
                raw_state_members: Sequence[object] | None
                if use_caller_members:
                    raw_state_members = members
                else:
                    loaded_states = read_cached_private_json(
                        target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
                    )
                    disk_members = (
                        loaded_states.get("members") if isinstance(loaded_states, Mapping) else None
                    )
                    raw_state_members = disk_members if isinstance(disk_members, list) else None
                if raw_state_members is not None:
                    for m_entry in raw_state_members:
                        if not isinstance(m_entry, Mapping):
                            continue
                        ag_raw = str(m_entry.get("agent") or "").strip()
                        role_raw = str(m_entry.get("role") or "").strip()
                        if is_sidecar and (ag_raw == "coordinator" or role_raw == "Coordinator"):
                            continue
                        st_val = str(m_entry.get("state") or "ready").strip().lower()
                        if st_val in ("retired", "failed"):
                            continue
                        if ag_raw == "coordinator" or role_raw == "Coordinator":
                            has_live_coordinator = True
                        raw_mh = str(m_entry.get("harness") or "").strip()
                        member_h = (
                            normalize_budget_harness_key(raw_mh) if raw_mh else scope_default_h
                        )
                        if member_h == normalized:
                            _record_model(m_entry.get("model"), scope_default_m)

                rev_dict = read_latest_task_revision(target_dir) or {}
                sub_dict = (
                    rev_dict.get("task_submission")
                    if isinstance(rev_dict, Mapping)
                    and isinstance(rev_dict.get("task_submission"), Mapping)
                    else rev_dict
                )
                team_dict = sub_dict.get("agent_team") if isinstance(sub_dict, Mapping) else None
                roles_dict = team_dict.get("roles") if isinstance(team_dict, Mapping) else None
                if isinstance(roles_dict, Mapping):
                    for role_key, raw_allocs in roles_dict.items():
                        if not isinstance(role_key, str) or not isinstance(raw_allocs, list):
                            continue
                        if is_sidecar and role_key.strip().lower() == "coordinator":
                            continue
                        for alloc in raw_allocs:
                            if not isinstance(alloc, Mapping) or alloc.get("quota", 1) == 0:
                                continue
                            raw_ah = str(alloc.get("harness") or "").strip()
                            alloc_h = (
                                normalize_budget_harness_key(raw_ah) if raw_ah else scope_default_h
                            )
                            if alloc_h == normalized:
                                _record_model(alloc.get("model"), scope_default_m)

                if not is_sidecar and not has_live_coordinator and scope_default_h == normalized:
                    if wf_record.get("entry_model"):
                        _record_model(wf_record.get("entry_model"))
                    elif scope_default_m:
                        _record_model(scope_default_m)
                    elif not collected:
                        _record_model(None)

    return tuple(collected)


def _discover_single_scope_seat_bindings(
    normalized: str,
    *,
    scope_dir: Path,
    scope_label: str,
    pool: SessionOAuthPoolSnapshot,
    all_saved: Sequence[SavedAccountProfile],
    saved_by_id: Mapping[str, SavedAccountProfile],
    home: Path | None,
    now: float,
) -> list[SeatAccountBinding]:
    seat_records, _, _, session_state, default_node = _collect_scope_raw_seat_records(
        normalized,
        scope_dir=scope_dir,
        pool=pool,
    )
    ordered_keys = sorted(
        seat_records,
        key=lambda full_key: (
            _WORKGROUP_DISPLAY_ORDER.get(str(seat_records[full_key]["workgroup"]), 50),
            str(seat_records[full_key]["workgroup"]),
            parse_member_seat_and_generation(str(seat_records[full_key]["base_agent"]))[1],
            str(seat_records[full_key]["base_agent"]),
        ),
    )
    enabled_by_id = {p.profile_id: p for p in pool.enabled_profiles}
    quota_cache = {
        p.profile_id: peek_cached_account_quota(normalized, profile_id=p.profile_id, home=home)
        for p in all_saved
    }
    results: list[SeatAccountBinding] = []
    for full_key in ordered_keys:
        rec = seat_records[full_key]
        wg, base_ag, active_ag = (
            str(rec["workgroup"]),
            str(rec["base_agent"]),
            str(rec["active_agent"]),
        )
        role_nm = str(rec["role_name"])
        model_nm = cast("str | None", rec["model"])
        st_nm = str(rec["state"])
        items_tup = cast("tuple[str, ...]", rec["item_ids"])
        live_pid = cast("str | None", rec["live_profile_id"])
        seat_node = str(rec.get("node_label") or default_node)

        assigned_tok = match_seat_assignment(
            pool.assignments,
            clean_group=wg,
            clean_agent=active_ag.lower(),
            base_agent=base_ag,
            base_full_seat=full_key,
            node_label=seat_node,
        )
        assigned_prof = _match_saved_profile(all_saved, assigned_tok) if assigned_tok else None
        assignment_mode: Literal["auto", "pinned"] = (
            "pinned" if assigned_prof is not None else "auto"
        )
        lease = pool.seat_leases.get(full_key)
        leased_prof = (
            _resolve_leased_profile(pool.enabled_profiles, lease) if lease is not None else None
        )
        is_mid_conv = is_member_mid_conversation(
            member_state=st_nm,
            active_item_ids=items_tup,
            has_saved_conversation=bool(rec["has_conv"]),
            inactive_all=(session_state in ("stopped", "completed", "failed")),
        )
        is_exec = st_nm in ("running", "queued")

        active_prof: SavedAccountProfile | None = None
        if (
            is_mid_conv
            and live_pid
            and (live_cand := enabled_by_id.get(live_pid) or saved_by_id.get(live_pid)) is not None
            and (
                is_exec
                or (
                    live_pid in enabled_by_id
                    and is_profile_quota_healthy(
                        normalized, live_cand, model=model_nm, home=home, now=now
                    )
                )
            )
        ):
            active_prof = live_cand
        elif (
            is_mid_conv
            and leased_prof is not None
            and (
                is_exec
                or is_profile_quota_healthy(
                    normalized, leased_prof, model=model_nm, home=home, now=now
                )
            )
        ):
            active_prof = leased_prof
        else:
            resolved_pid = resolve_member_session_oauth_profile_id(
                normalized, scope_dir, wg, active_ag, default_model=model_nm, home=home, now=now
            )
            active_prof = enabled_by_id.get(resolved_pid) or saved_by_id.get(resolved_pid)

        results.append(
            SeatAccountBinding(
                session_directory=scope_dir,
                session_scope_label=scope_label,
                workgroup=wg,
                base_agent=base_ag,
                base_full_seat=full_key,
                active_agent=active_ag,
                role_name=role_nm,
                harness=normalized,
                model=model_nm,
                member_state=st_nm,
                active_item_ids=items_tup,
                is_mid_conversation=is_mid_conv,
                assignment_mode=assignment_mode,
                assigned_profile_id=assigned_prof.profile_id if assigned_prof is not None else None,
                assigned_profile_label=assigned_prof.label if assigned_prof is not None else None,
                active_profile_id=active_prof.profile_id if active_prof is not None else None,
                active_profile_label=active_prof.label if active_prof is not None else None,
                pending_boundary_switch=bool(
                    assignment_mode == "pinned"
                    and assigned_prof is not None
                    and active_prof is not None
                    and assigned_prof.profile_id != active_prof.profile_id
                ),
                node_label=seat_node,
                model_family=format_seat_model_family(normalized, model_nm),
                matched_quota_summary=summarize_matched_model_bucket_quota(
                    normalized,
                    active_prof,
                    quota_cache.get(active_prof.profile_id) if active_prof is not None else None,
                    model_nm,
                    now=now,
                ),
            )
        )
    return results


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
    return {
        seat_key.strip().lower(): SeatProfileLease(
            profile_id=pid,
            model_key=str(entry.get("model_key") or "*").strip() or "*",
            pinned_at=_opt_float(entry.get("pinned_at")) or 0.0,
            fingerprint=str(entry.get("fingerprint") or "").strip(),
            anchor_long_reset_at=_opt_int(entry.get("anchor_long_reset_at")),
            anchor_short_reset_at=_opt_int(entry.get("anchor_short_reset_at")),
            post_long_reset_turn_at=_opt_float(entry.get("post_long_reset_turn_at")),
            last_turn_at=_opt_float(entry.get("last_turn_at")),
        )
        for seat_key, entry in raw_value.items()
        if isinstance(seat_key, str)
        and seat_key.strip()
        and isinstance(entry, Mapping)
        and (pid := str(entry.get("profile_id") or "").strip())
    }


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
    return (
        float(val)
        if isinstance(val, int | float) and not isinstance(val, bool) and math.isfinite(float(val))
        else None
    )


def _opt_int(val: object) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


# -------------------------------------------------------------------------
# Unified `AccountPoolSnapshot` model and non-secret `--ssh` control bridge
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
    node_lbl = _normalize_node_host_token(str(entry.get("node_label") or default_node))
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
            (pair[0], _opt_float(pair[1]))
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
    resolved = _enclosing_subworkflow_root_dir(session_directory)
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
    from forersi.agent_runtimes.account_profiles import inspect_local_harness_account

    base_now = time.time() if now is None else now
    owning_dir = (
        _resolve_owning_account_session_dir(session_directory, target_harness=target_harness)
        if session_directory is not None
        else None
    )
    default_node = _resolve_default_session_node_label(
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
        doc_node = _normalize_node_host_token(str(raw_doc.get("node_label") or default_node))
        raw_harnesses = cast("Mapping[str, object]", raw_doc.get("harnesses") or {})
        return AccountPoolSnapshot(
            node_label=doc_node,
            source_mode="remote_ssh",
            updated_at=_opt_float(raw_doc.get("updated_at")) or 0.0,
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
    from forersi.agent_runtimes.account_profiles import inspect_local_harness_account
    from forersi.agent_runtimes.quota_monitor import refresh_account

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
    from forersi.agent_runtimes.account_profiles import (
        activate_account_profile,
        clear_session_auth_override,
        configure_session_oauth_mode,
        has_explicit_env_credentials,
    )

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


def _cli_main() -> int:
    parser = argparse.ArgumentParser(prog="forersi-session-profiles")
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
