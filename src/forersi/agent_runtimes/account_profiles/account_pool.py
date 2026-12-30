# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic multi-account quota pool, cross-session occupancy, quota-exhausted standby, and cross-org scrub.

Single state owner for:
  - Cross-session `<state_root>/account_profiles/<harness>/active_occupancy.json` with locked
    per-seat sync, dead-PID / real `workflow.json` (`state`) & `agent_states.json` pruning, and
    immediate slot release on member retirement (`#71/#94`).
  - Waterfall drain scheduling by `min(weekly_reset_at, membership_expires_at)`, O(1) Desktop 20%
    5h buffer check, control-seat weight (`0.25`), fresh-conversation waterfall yielding, and
    unified `quota_exhausted` lease state preserving conversation context.
  - Cross-organization `thinking` signature / `redacted_thinking` scrubbing on real hex-encoded
    Pi `session.jsonl` and Claude Code workflow/native/subagent JSONL transcripts (`#20/#27`).
  - Dual-layer RSI coupled session discovery (`outer` <-> managed `inner` sessions), session OAuth
    pool configuration (`account_profiles.json`), seat discovery, and Pydantic-backed TUI / `--ssh`
    snapshot serialization.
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
import time
import zlib
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forersi.agent_runtimes.isolation import PAYG_API_KEY_ENV_VARS
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    normalize_budget_harness_key,
    read_latest_task_revision,
)

from .profile_store import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SavedAccountProfile,
    _desktop_agy_identity_fingerprint,
    activate_account_profile,
    active_account_profile_id,
    active_account_profile_stamp,
    delete_account_profile,
    import_desktop_agy_account,
    inspect_local_harness_account,
    invalidate_stat_cached_json,
    list_account_profiles,
    read_stat_cached_json,
    set_profile_membership_expiry,
    sign_out_active_profile,
)
from .quota_ledger import (
    AccountQuota,
    ProfileRunwayAssessment,
    _active_occupancy_path,
    _normalize_quota_model_key,
    _occupancy_entry_is_live,
    _quota_snapshot_path,
    _read_live_occupancy_entries,
    classify_harness_model_quota_family,
    currency_pool_matches_model,
    earliest_profile_quota_reset,
    evaluate_profile_runway_slack,
    format_compact_eta_seconds,
    has_depleted_model_bucket,
    is_profile_quota_healthy,
    peek_cached_account_quota,
    quota_pool_matches_model,
    quota_window_policy_for_harness,
    resolve_effective_harness_model,
    seat_load_weight,
)
from .session_keys import (
    SESSION_API_KEYS_FILENAME,
    SESSION_SINGLE_API_KEY_FILENAME,
    SessionAuthMode,
    _candidate_session_harness_dirs,
    _deterministic_member_slot_index,
    _resolve_owning_pool_session_dir,
    _session_harness_dir,
    clear_session_auth_override,
    configure_session_oauth_mode,
    describe_session_auth,
    has_explicit_env_credentials,
    infer_enclosing_session_dir,
    match_seat_assignment,
    mutate_locked_private_json,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
)

__all__ = [
    "REMOTE_ACCOUNT_CONTROL_FILENAME",
    "REMOTE_ACCOUNT_POOLS_FILENAME",
    "AccountPoolSnapshot",
    "SeatAccountBinding",
    "apply_account_pool_action",
    "apply_cli_session_account_profiles",
    "apply_remote_account_control",
    "bind_member_session_oauth_lease",
    "describe_session_oauth_pool",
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
    "release_member_session_oauth_lease",
    "resolve_member_session_oauth_profile_id",
    "sanitize_cross_org_thinking_signatures",
    "seed_child_session_oauth_profiles",
    "select_ephemeral_session_oauth_profile",
    "session_oauth_state_signature",
    "snapshot_remote_account_pools",
    "summarize_matched_model_bucket_quota",
    "summarize_session_model_family_readiness",
    "summarize_session_oauth_pool_health",
    "validate_cli_account_profile_specs",
]

_SESSION_OAUTH_PROFILES_FILENAME = "account_profiles.json"
REMOTE_ACCOUNT_POOLS_FILENAME = "remote_account_pools.json"
REMOTE_ACCOUNT_CONTROL_FILENAME = ".account-control.jsonl"

_HARNESS_ORDER = ("antigravity", "codex", "claude", "pi")
_SHORT_HARNESS = {"antigravity": "agy", "codex": "codex", "claude": "claude", "pi": "pi"}
_STOPPED_SESSION_STATES = frozenset({"stopped", "completed", "failed", "cancelled", "canceled"})
_SIGNATURE_FIELDS = frozenset({"signature", "thinkingSignature", "thoughtSignature"})
_SCRUBBED_THINKING_PLACEHOLDER = "[thinking omitted across account switch]"
_MAX_SIBLING_COUPLED_SCAN = 128
_SPEC_HARNESS_ALIASES = {
    "agy": "antigravity",
    "antigravity": "antigravity",
    "codex": "codex",
    "claude": "claude",
    "claude_code": "claude",
    "pi": "pi",
}
_CANONICAL_ROLE_WORKGROUP: dict[str, tuple[str, str]] = {
    "coordinator": ("global", "coordinator"),
    "lead": ("global", "lead"),
    "explorer": ("explorers", "explorer"),
    "experimenter": ("experimenters", "experimenter"),
    "checker": ("checkers", "checker"),
    "watchdog": ("watchdogs", "watchdog"),
    "knowledge": ("knowledge", "knowledge"),
    "supervisor": ("supervisors", "supervisor"),
    "maintainer": ("maintainers", "maintainer"),
    "auditor": ("auditors", "auditor"),
}
_WORKGROUP_DISPLAY_ORDER = {
    "global": 0,
    "explorers": 10,
    "experimenters": 20,
    "checkers": 30,
    "knowledge": 40,
    "watchdogs": 45,
}
_POST_IGNITION_GRACE_SECONDS = 30.0
_FAMILY_SLUGS: dict[tuple[str, str], tuple[str, ...]] = {
    ("agy", "Gemini"): ("gemini-4-neon", "gemini-4-carbon", "gemini-3.1-pro-high"),
    ("agy", "Gemini Flash"): ("gemini-4-hydrogen", "gemini-4-helium", "gemini-3-flash"),
    ("agy", "Claude"): ("claude-opus-4-6-thinking", "claude-sonnet-4-6"),
    ("codex", "Codex"): ("gpt-5.4",),
    ("codex", "Codex Spark"): ("gpt-5.3-codex-spark",),
    ("claude", "Claude Sonnet"): ("claude-sonnet-4-6",),
    ("claude", "Claude Opus"): ("claude-opus-4-6",),
    ("claude", "Claude Haiku"): ("claude-haiku-4-5",),
    ("pi", "Google Ultra"): ("google-ai-ultra/gemini-4-neon", "google-ai-ultra/gemini-4-carbon"),
    ("pi", "Google Pro"): ("google/gemini-3.1-pro-preview",),
    ("pi", "Google Flash"): ("google/gemini-3-flash-preview",),
    ("pi", "Codex"): ("openai-codex/gpt-5.4",),
    ("pi", "Codex Spark"): ("openai-codex/gpt-5.3-codex-spark",),
}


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


class _OAuthPoolFamilyHealth(BaseModel):
    model_config = ConfigDict(frozen=True)

    family: str
    enabled_count: int = 0
    healthy_count: int = 0
    cooling_count: int = 0
    earliest_reset_eta: str | None = None


class _SessionOAuthPoolHealth(BaseModel):
    model_config = ConfigDict(frozen=True)

    harness: str = ""
    enabled_count: int = 0
    total_saved_count: int = 0
    healthy_count: int = 0
    cooling_count: int = 0
    earliest_reset_eta: str | None = None
    enabled_labels: tuple[str, ...] = ()
    family_pools: tuple[_OAuthPoolFamilyHealth, ...] = ()

    @property
    def has_starved_family(self) -> bool:
        return any(
            family_pool.enabled_count > 0 and family_pool.healthy_count == 0
            for family_pool in self.family_pools
        )


class SeatAccountBinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_directory: Path = Path(".")
    session_scope_label: str = ""
    workgroup: str = ""
    base_agent: str
    base_full_seat: str = ""
    active_agent: str = ""
    role_name: str = ""
    harness: str
    model: str | None = None
    member_state: str = "idle"
    active_item_ids: tuple[str, ...] = ()
    is_mid_conversation: bool = False
    assignment_mode: Literal["auto", "pinned"] = "auto"
    assigned_profile_id: str | None = None
    assigned_profile_label: str | None = None
    active_profile_id: str | None = None
    active_profile_label: str | None = None
    pending_boundary_switch: bool = False
    node_label: str = ""
    model_family: str = ""
    matched_quota_summary: str = ""

    @model_validator(mode="before")
    @classmethod
    def _fill_defaults(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        workgroup = str(data.get("workgroup") or "").strip()
        base_agent = str(data.get("base_agent") or "").strip()
        harness = str(data.get("harness") or "").strip()
        model = str(data.get("model") or "").strip() or None
        data["model"] = model
        if not data.get("base_full_seat"):
            data["base_full_seat"] = f"{workgroup}/{base_agent}" if workgroup else base_agent
        if not data.get("active_agent"):
            data["active_agent"] = base_agent
        if not data.get("model_family") and harness:
            data["model_family"] = format_seat_model_family(harness, model)
        if data.get("assignment_mode") not in ("auto", "pinned"):
            data["assignment_mode"] = "auto"
        return data


class _HarnessAccountPoolView(BaseModel):
    model_config = ConfigDict(frozen=True)

    harness: str
    node_label: str = "local"
    source_mode: Literal["local", "remote_ssh"] = "local"
    has_synced_data: bool = True
    cli_installed: bool = False
    signed_in: bool = False
    has_oauth: bool = False
    has_api_key: bool = False
    identity: str = ""
    active_profile_id: str | None = None
    auth_mode: SessionAuthMode = "default"
    healthy_key_count: int = 0
    total_key_count: int = 0
    active_quota: AccountQuota | None = None
    profiles: tuple[SavedAccountProfile, ...] = ()
    enabled_profile_ids: frozenset[str] = frozenset()
    quotas_by_profile: dict[str, AccountQuota | None] = Field(default_factory=dict)
    pool_health: _SessionOAuthPoolHealth = Field(default_factory=_SessionOAuthPoolHealth)
    seat_bindings: tuple[SeatAccountBinding, ...] = ()
    node_labels: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _normalize_remote_payload(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        harness = str(data.get("harness") or "")
        node_label = str(data.get("node_label") or "local")
        merged_quotas: dict[str, object] = (
            dict(raw_quotas)
            if isinstance(raw_quotas := data.get("quotas_by_profile"), Mapping)
            else {}
        )
        if isinstance(raw_profiles := data.get("profiles"), Sequence) and not isinstance(
            raw_profiles, str | bytes
        ):
            normalized_profiles: list[object] = []
            for item in raw_profiles:
                if isinstance(item, Mapping):
                    profile_dict = {"harness": harness, "config_directory": None, **item}
                    profile_id = str(profile_dict.get("profile_id") or "").strip()
                    if profile_id and "quota" in profile_dict and profile_id not in merged_quotas:
                        merged_quotas[profile_id] = profile_dict.get("quota")
                    normalized_profiles.append(profile_dict)
                else:
                    normalized_profiles.append(item)
            data["profiles"] = normalized_profiles
        data["quotas_by_profile"] = merged_quotas
        if isinstance(health_raw := data.get("pool_health"), Mapping):
            data["pool_health"] = {"harness": harness, **health_raw}
        if not data.get("enabled_profile_ids") and data.get("profiles"):
            data["enabled_profile_ids"] = [
                profile_id
                for entry in data["profiles"]
                if (
                    profile_id := str(
                        entry["profile_id"]
                        if isinstance(entry, Mapping)
                        else getattr(entry, "profile_id", "")
                    )
                )
            ]
        if data.get("auth_mode") not in ("default", "oauth", "api_key"):
            data["auth_mode"] = "default"
        if not data.get("node_labels"):
            seat_nodes = [
                node
                for seat in (data.get("seat_bindings") or ())
                if (
                    node := str(
                        seat["node_label"]
                        if isinstance(seat, Mapping)
                        else getattr(seat, "node_label", "")
                    )
                )
            ]
            data["node_labels"] = tuple(dict.fromkeys([*seat_nodes, node_label]))
        return data


class AccountPoolSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    node_label: str
    source_mode: Literal["local", "remote_ssh"]
    updated_at: float
    harnesses: dict[str, _HarnessAccountPoolView]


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
    owning_dir = _owning_session_dir(normalized, workflow_directory)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    _sync_seat_occupancy(
        normalized,
        session_dir=owning_dir,
        base_full_seat=base_full,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        profile=None,
        home=home,
    )
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME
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
# Cross-organization thinking signature scrubbing on real session files (#20/#27)
# -------------------------------------------------------------------------


def _is_cross_organization_switch(
    old_profile: SavedAccountProfile | None, new_profile: SavedAccountProfile | None
) -> bool:
    if (
        old_profile is None
        or new_profile is None
        or old_profile.profile_id == new_profile.profile_id
    ):
        return False
    if (
        old_profile.fingerprint
        and new_profile.fingerprint
        and old_profile.fingerprint == new_profile.fingerprint
    ):
        return False
    if old_profile.organization_id and new_profile.organization_id:
        return old_profile.organization_id != new_profile.organization_id
    return True


def _scrub_jsonl_record(record: object, *, drop_all_thinking_blocks: bool) -> tuple[object, int]:
    """Scrub incompatible cross-org thinking blocks & cryptographic signature fields.

    For Claude Code (Anthropic API), leaving a `type="thinking"` block without a valid org-bound
    `signature` triggers HTTP 400, and leaving an empty text block (`text=""`) also triggers HTTP
    400 (`text content blocks must be non-empty`). When dropping thinking blocks empties an
    assistant content list, substitute a non-empty placeholder so the `uuid`/`parentUuid` chain
    remains valid across account switches.
    """
    removed = 0
    if isinstance(record, list):
        cleaned_list: list[object] = []
        dropped_any_block = False
        for item in record:
            if isinstance(item, Mapping):
                block_type = str(item.get("type") or "").strip().lower()
                if block_type == "redacted_thinking":
                    removed += 1
                    dropped_any_block = True
                    continue
                if block_type == "thinking" and (
                    drop_all_thinking_blocks or any(sig in item for sig in _SIGNATURE_FIELDS)
                ):
                    removed += 1
                    dropped_any_block = True
                    continue
            cleaned_item, count = _scrub_jsonl_record(
                item, drop_all_thinking_blocks=drop_all_thinking_blocks
            )
            removed += count
            cleaned_list.append(cleaned_item)
        if dropped_any_block and not cleaned_list:
            cleaned_list.append({"type": "text", "text": _SCRUBBED_THINKING_PLACEHOLDER})
        return cleaned_list, removed
    if isinstance(record, Mapping):
        cleaned_map: dict[str, object] = {}
        for key, value in record.items():
            if key in _SIGNATURE_FIELDS:
                removed += 1
                continue
            cleaned_val, count = _scrub_jsonl_record(
                value, drop_all_thinking_blocks=drop_all_thinking_blocks
            )
            removed += count
            cleaned_map[str(key)] = cleaned_val
        return cleaned_map, removed
    return record, 0


def _member_hex_stems(workgroup_name: str, agent_name: str) -> tuple[str, ...]:
    """Build exact hex-encoded `AgentRuntime.member_file_path` stems for `(workgroup, agent)`."""
    clean_group, clean_agent, base_agent, _ = normalize_member_base_seat(workgroup_name, agent_name)
    pairs = (
        (workgroup_name.strip(), agent_name.strip()),
        (clean_group, clean_agent),
        (clean_group, base_agent),
    )
    stems: list[str] = []
    for group_name, member_name in pairs:
        if group_name and member_name:
            stem = f"member-{group_name.encode().hex()}-{member_name.encode().hex()}"
            if stem not in stems:
                stems.append(stem)
    return tuple(stems)


def _collect_claude_scrub_targets(
    harness_dir: Path,
    stems: Sequence[str],
    *,
    old_profile: SavedAccountProfile | None,
) -> list[Path]:
    """Collect workflow-owned, unbound Turn-1 native profile, and subagent Claude JSONL files."""
    targets: list[Path] = []
    for stem in stems:
        record_files = [
            harness_dir / f"{stem}.session",
            *sorted(harness_dir.glob(f"{stem}.scope-*.session")),
        ]
        project_dir = harness_dir / "projects" / "agents" / stem
        matched_for_stem = False
        for record_file in record_files:
            binding = read_json_object(record_file)
            if not isinstance(binding, Mapping):
                continue
            conversation_id = str(binding.get("id") or "").strip()
            if not conversation_id:
                continue
            owned_jsonl = project_dir / f"{conversation_id}.jsonl"
            if owned_jsonl.is_file():
                targets.append(owned_jsonl)
                matched_for_stem = True
            owned_subagents = project_dir / conversation_id / "subagents"
            if owned_subagents.is_dir():
                with suppress(OSError):
                    targets.extend(sorted(owned_subagents.glob("*.jsonl")))
            native_roots: list[Path] = []
            raw_native_profile = str(binding.get("native_profile") or "").strip()
            if raw_native_profile:
                native_roots.append(Path(raw_native_profile).expanduser())
            if old_profile is not None and old_profile.config_directory is not None:
                native_roots.append(old_profile.config_directory.expanduser())
            for native_root in native_roots:
                native_projects = native_root / "projects"
                if not native_projects.is_dir():
                    continue
                with suppress(OSError):
                    for native_jsonl in sorted(native_projects.glob(f"*/{conversation_id}.jsonl")):
                        if native_jsonl.is_file():
                            targets.append(native_jsonl)
                            matched_for_stem = True
                        native_subagents = native_jsonl.parent / conversation_id / "subagents"
                        if native_subagents.is_dir():
                            targets.extend(sorted(native_subagents.glob("*.jsonl")))
        if not matched_for_stem and project_dir.is_dir():
            with suppress(OSError):
                targets.extend(sorted(project_dir.glob("*.jsonl")))
                targets.extend(sorted(project_dir.glob("*/subagents/*.jsonl")))
    return targets


def sanitize_cross_org_thinking_signatures(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    old_profile: SavedAccountProfile | None = None,
    new_profile: SavedAccountProfile | None = None,
    force: bool = False,
) -> int:
    """Scrub incompatible cross-org thinking blocks/signatures from real Pi & Claude JSONL (#20/#27)."""
    normalized = normalize_budget_harness_key(harness_key)
    if workflow_directory is None or (
        not force and not _is_cross_organization_switch(old_profile, new_profile)
    ):
        return 0
    if normalized not in ("claude", "pi"):
        return 0
    stems = _member_hex_stems(workgroup_name, agent_name)
    if not stems:
        return 0

    harness_dir = _session_harness_dir(normalized, workflow_directory.expanduser().resolve())
    if normalized == "pi":
        targets = [
            candidate
            for stem in stems
            if (candidate := harness_dir / stem / "session.jsonl").is_file()
        ]
    else:
        targets = _collect_claude_scrub_targets(harness_dir, stems, old_profile=old_profile)

    drop_all_thinking = normalized == "claude"
    total_removed = 0
    seen_paths: set[Path] = set()
    for path in targets:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        with suppress(OSError, UnicodeError):
            lines = resolved.read_text(encoding="utf-8").splitlines()
            rewritten: list[str] = []
            file_removed = 0
            for line in lines:
                if not line.strip():
                    rewritten.append(line)
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    rewritten.append(line)
                    continue
                cleaned, count = _scrub_jsonl_record(
                    parsed, drop_all_thinking_blocks=drop_all_thinking
                )
                file_removed += count
                rewritten.append(
                    json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
                    if count
                    else line
                )
            if file_removed:
                write_private_text(resolved, "\n".join(rewritten) + "\n")
                total_removed += file_removed
    return total_removed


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
    raw_policy, raw_leases = _locate_pool_payloads(normalized, session_directory)
    if raw_policy is None and raw_leases is None:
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
        assignments=_parse_str_map((raw_policy or {}).get("assignments")),
        seat_leases=_parse_leases((raw_leases or {}).get("seat_leases")),
        updated_at=_opt_float((raw_policy or {}).get("updated_at")) or 0.0,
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
    home: Path | None = None,
) -> dict[str, float]:
    loads: dict[str, float] = {}
    occupancy = _read_active_occupancy(normalized, home=home)
    for entry in occupancy.values():
        if exclude_seat and entry.seat == exclude_seat:
            continue
        loads[entry.profile_id] = loads.get(entry.profile_id, 0.0) + entry.weight
    if not occupancy:
        for seat, lease in pool.seat_leases.items():
            if seat != exclude_seat and lease.lease_state != "quota_exhausted":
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
    """Waterfall drain: earliest `min(weekly_reset_at, membership_expires_at)` day first, balancing same-day seats, non-desktop first."""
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

    def sort_key(item: ProfileRunwayAssessment) -> tuple[object, ...]:
        deadline = (
            item.effective_deadline_at if item.effective_deadline_at is not None else float("inf")
        )
        deadline_day = int(deadline // 86400) if math.isfinite(deadline) else float("inf")
        return (
            item.pi_tier,
            0 if (item.needs_long_ignition or item.needs_urgent_short_ignition) else 1,
            1 if item.is_desktop_active else 0,
            deadline_day,
            int(item.active_seat_count),
            item.active_seat_count,
            deadline,
            -(item.long_remaining_fraction or item.short_remaining_fraction or 0.0),
            (order_index[item.profile.profile_id] - (slot_hash % count)) % count,
        )

    assessed.sort(key=sort_key)
    return assessed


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

    candidates = [
        profile for profile in pool.enabled_profiles if profile.profile_id not in excluded
    ]
    if not candidates:
        return (None, None, False)
    loads = _weighted_profile_loads(normalized, pool, exclude_seat=base_full, home=home)

    # Preserve prompt cache on an active healthy lease unless a clean conversation boundary allows yielding.
    if (
        not allow_switch
        and lease is not None
        and lease.lease_state != "quota_exhausted"
        and lease.profile_id in by_id
        and lease.profile_id not in excluded
    ):
        current = by_id[lease.profile_id]
        current_assessment = evaluate_profile_runway_slack(
            normalized,
            current,
            model=default_model,
            lease=lease,
            active_seat_count=loads.get(current.profile_id, 0.0),
            home=home,
            now=now,
        )
        if current_assessment is not None:
            return (current, current_assessment, False)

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
    return (ranked[0].profile, ranked[0], False) if ranked else (None, None, False)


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


def is_member_mid_conversation(
    *,
    member_state: str,
    active_item_ids: Sequence[str] = (),
    has_saved_conversation: bool = False,
    turn_active: bool = False,
    inactive_all: bool = False,
) -> bool:
    """Return `True` strictly when a seat is mid-turn or holding an active mid-node conversation."""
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
    return has_saved_conversation and any(bool(str(item).strip()) for item in active_item_ids)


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


def format_seat_model_family(harness_key: str, model: str | None) -> str:
    return classify_harness_model_quota_family(harness_key, model)


def summarize_matched_model_bucket_quota(
    harness_key: str,
    profile: SavedAccountProfile | None,
    quota: AccountQuota | None,
    model: str | None,
    *,
    now: float | None = None,
) -> str:
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    if profile is not None:
        future_resets: list[float] = []
        if has_depleted_model_bucket(
            normalized,
            profile,
            target_models=(model,),
            quota_override=quota,
            now=base_now,
            future_resets_out=future_resets,
        ):
            eta = format_compact_eta_seconds(min(future_resets) - base_now) if future_resets else ""
            return f"0% ({eta})" if eta else "0%"
    if quota is None or not quota.readings:
        return ""
    effective_model = resolve_effective_harness_model(
        normalized,
        model,
        profile_id=profile.profile_id if profile else None,
        profile_dir=profile.config_directory if profile else None,
    )
    percent_rows = [
        row
        for row in quota.readings
        if row.unit == "%"
        and (row.resets_at is None or row.resets_at > base_now)
        and quota_pool_matches_model(row.pool, effective_model, harness=normalized)
    ]
    if percent_rows:
        parts = []
        for row in sorted(percent_rows, key=lambda item: item.minutes or 10_080)[:2]:
            label = f"{row.minutes // 60}h" if (row.minutes and row.minutes < 1440) else "wk"
            parts.append(f"{label} {round(row.remaining)}%")
        return " · ".join(parts)
    balances = [
        row
        for row in quota.readings
        if row.unit != "%"
        and currency_pool_matches_model(
            row.pool, effective_model, profile_dir=profile.config_directory if profile else None
        )
    ]
    return f"{balances[0].unit} {balances[0].remaining:.2f}" if balances else ""


def _mark_seat_quota_exhausted(
    payload: dict[str, object],
    leases: dict[str, _SeatProfileLease],
    *,
    normalized: str,
    owning_dir: Path,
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
        session_dir=owning_dir,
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
    owning_dir: Path,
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
        session_dir=owning_dir,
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
    allow_idle_ignition: bool = False,
    home: Path | None = None,
    now: float | None = None,
) -> str:
    """Atomically bind/refresh a seat lease and cross-session `active_occupancy.json`."""
    del allow_idle_ignition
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
    owning_dir = _owning_session_dir(normalized, workflow_directory)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(default_model)
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, owning_dir, home=home, now=base_now)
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
            session_dir=owning_dir,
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
                owning_dir=owning_dir,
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
            workflow_directory=workflow_directory,
            owning_dir=owning_dir,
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
    owning_dir = _owning_session_dir(normalized, workflow_directory)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(model)
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, owning_dir, home=home, now=now)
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
            session_dir=owning_dir,
            home=home,
            now=now,
            allow_switch=allow_conversation_switch,
        )
        should_switch = (
            desired is not None
            and desired.profile_id != profile_id
            and (
                is_explicit
                or allow_conversation_switch
                or current_profile is None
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
                workflow_directory=workflow_directory,
                owning_dir=owning_dir,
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
            current_assessment = evaluate_profile_runway_slack(
                normalized, current_profile, model=model, lease=existing, home=home, now=now
            )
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
                session_dir=owning_dir,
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
    owning_dir = _owning_session_dir(normalized, workflow_directory)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    model_key = _normalize_quota_model_key(model)
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        pool = describe_session_oauth_pool(normalized, owning_dir, home=home, now=base_now)
        by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
        old_profile = by_id.get(exhausted_profile_id)
        chosen, assessment, _ = _desired_seat_profile(
            normalized,
            pool,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            default_model=model,
            session_dir=owning_dir,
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
                owning_dir=owning_dir,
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
            workflow_directory=workflow_directory,
            owning_dir=owning_dir,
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
    owning_dir = _owning_session_dir(normalized, session_directory)
    saved = list_account_profiles(normalized, home=home)
    by_id = {profile.profile_id: profile for profile in saved}
    now = time.time()
    pool_file = _session_harness_dir(normalized, owning_dir) / _SESSION_OAUTH_PROFILES_FILENAME

    with mutate_locked_private_json(pool_file) as payload:
        if enabled_profile_ids is not None:
            resolved = [
                matched.profile_id
                for token in enabled_profile_ids
                if (matched := _match_profile(saved, token))
            ]
            payload["enabled_profiles"] = list(dict.fromkeys(resolved))
            payload["pool_configured_at"] = now
        if assignments is not None:
            cleaned_assignments: dict[str, str] = {}
            for raw_key, raw_value in assignments.items():
                if (clean_key := raw_key.strip().lower()) and (
                    matched := _match_profile(saved, raw_value)
                ):
                    cleaned_assignments[clean_key] = matched.profile_id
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
                    sibling_payload["updated_at"] = now
    return describe_session_oauth_pool(normalized, owning_dir, home=home)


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
    owning_dir = _owning_session_dir(normalized, session_directory)
    pool = describe_session_oauth_pool(normalized, owning_dir, home=home)
    _, _, _, base_full = normalize_member_base_seat(workgroup_name, agent_name)
    selector = (
        f"{node_label.strip().lower()}:{base_full}"
        if (node_label and node_label.strip())
        else base_full
    )
    assignments = dict(pool.assignments)
    if profile_id is None:
        assignments.pop(selector, None)
        assignments.pop(base_full, None)
    else:
        assignments[selector] = profile_id
    deferred = bool(defer_if_mid_conversation and base_full in pool.seat_leases)
    snapshot = _configure_session_oauth_profiles(
        normalized,
        owning_dir,
        assignments=assignments,
        defer_lease_rebind_seats=(base_full,) if deferred else (),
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
        snapshot = describe_session_oauth_pool(normalized, owning_dir, home=home)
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


def export_session_account_profile_specs(
    session_directory: Path, *, fallback_specs: Sequence[str] = (), home: Path | None = None
) -> tuple[str, ...]:
    output: list[str] = []
    for harness in _HARNESS_ORDER:
        pool = describe_session_oauth_pool(harness, session_directory, home=home)
        if not pool.restrict_profiles and not pool.assignments:
            continue
        short_name = _SHORT_HARNESS[harness]
        for profile_id in pool.configured_profile_ids:
            output.append(f"{short_name}:{profile_id}")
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
    for harness in _HARNESS_ORDER:
        parent_pool = describe_session_oauth_pool(harness, parent_session_directory, home=home)
        if parent_pool.restrict_profiles or parent_pool.assignments:
            _configure_session_oauth_profiles(
                harness,
                child_session_directory,
                enabled_profile_ids=(
                    parent_pool.configured_profile_ids if parent_pool.restrict_profiles else None
                ),
                assignments=parent_pool.assignments or None,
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
# Real disk-protocol seat scanning, health summaries & TUI / `--ssh` bridge
# -------------------------------------------------------------------------


def _iter_active_companion_state_dirs(scope_dir: Path) -> list[Path]:
    resolved_scope = scope_dir.expanduser().resolve()
    directories = [resolved_scope]
    parent_record = (
        read_json_object(
            resolved_scope / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    parent_state = str(parent_record.get("state") or "").strip().lower()
    subworkflows_dir = resolved_scope / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if subworkflows_dir.is_dir():
        with suppress(OSError):
            for child in sorted(subworkflows_dir.iterdir()):
                if not child.is_dir():
                    continue
                resolved_child = child.resolve()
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
                    stop_reason = str(child_record.get("stop_reason") or "").strip().lower()
                    if "quota" not in stop_reason and "parent session" not in stop_reason:
                        continue
                directories.append(resolved_child)
    return directories


def _has_persisted_member_conversation(
    normalized: str,
    member_dir: Path,
    workgroup: str,
    agent_name: str,
    *,
    native_session_id: str | None = None,
) -> bool:
    if native_session_id and native_session_id.strip():
        return True
    harness_dir = _session_harness_dir(normalized, member_dir)
    if not harness_dir.is_dir():
        return False
    stem = f"member-{workgroup.encode().hex()}-{agent_name.encode().hex()}"
    if normalized in ("antigravity", "codex"):
        return (harness_dir / f"{stem}.id").is_file()
    if normalized == "claude":
        return (harness_dir / f"{stem}.session").is_file()
    return (harness_dir / stem / "session.jsonl").is_file()


def _extract_leased_host(raw_unit: object) -> str | None:
    text = str(raw_unit or "").strip()
    if not text:
        return None
    if text.startswith("ssh://"):
        return _normalize_node_host(text)
    if "@" in text:
        return _normalize_node_host(text.split(":", 1)[0])
    if ":" in text:
        head, _ = text.split(":", 1)
        if head and not head.lower().startswith(
            ("gpu", "cuda", "cpu", "npu", "tpu", "slot", "unit")
        ):
            return _normalize_node_host(head)
    return None


def _resolve_scope_member_nodes(scope_dir: Path) -> dict[str, str]:
    states = read_stat_cached_json(
        scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    )
    if not isinstance(states, Mapping) or not isinstance(
        leases := states.get("hardware_leases"), list
    ):
        return {}
    node_map: dict[str, str] = {}
    for row in leases:
        if isinstance(row, Mapping):
            holder = str(row.get("holder") or row.get("member") or "").strip().lower()
            raw_host = row.get("host") or row.get("node")
            host = (
                _normalize_node_host(str(raw_host))
                if isinstance(raw_host, str) and raw_host.strip()
                else _extract_leased_host(row.get("unit_id"))
            )
            if holder and host:
                node_map[holder] = host
    return node_map


def _collect_scope_raw_seats(
    normalized: str,
    *,
    scope_dir: Path,
    pool: _SessionOAuthPoolSnapshot | None = None,
    live_members_override: tuple[Path, Sequence[Mapping[str, object]]] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str | None], str]:
    """Read real `workflow.json` (`state`), `agent_states.json`, `revision_<N>.json`, & saved members."""
    workflow_record = (
        read_json_object(
            scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    default_harness = normalize_budget_harness_key(
        str(workflow_record.get("harness") or normalized)
    )
    default_model = (
        str(workflow_record.get("model") or workflow_record.get("entry_model") or "").strip()
        or None
    )
    session_state = str(workflow_record.get("state") or "").strip().lower()
    default_node = _default_node_label()
    leased_nodes = _resolve_scope_member_nodes(scope_dir)

    seats: dict[str, dict[str, Any]] = {}
    foreign_seats: set[str] = set()
    active_models: list[str | None] = []

    def make_seat(
        rank: tuple[int, int],
        workgroup: str,
        base_agent: str,
        active_agent: str,
        *,
        state: str,
        role_name: str = "",
        model: str | None = default_model,
        item_ids: tuple[str, ...] = (),
        has_conversation: bool = False,
        live_profile_id: str | None = None,
        node_label: str = default_node,
    ) -> dict[str, Any]:
        return {
            "rank": rank,
            "workgroup": workgroup,
            "base_agent": base_agent,
            "active_agent": active_agent,
            "role_name": role_name or base_agent.split("-", 1)[0].capitalize(),
            "model": model,
            "state": state,
            "item_ids": item_ids,
            "has_conversation": has_conversation,
            "live_profile_id": live_profile_id,
            "node_label": node_label,
        }

    def note_model(model_value: str | None) -> None:
        if model_value not in active_models:
            active_models.append(model_value)

    for target_dir in _iter_active_companion_state_dirs(scope_dir):
        is_sidecar = target_dir != scope_dir
        if live_members_override is not None and target_dir.resolve() == live_members_override[0]:
            raw_members: Sequence[object] | None = live_members_override[1]
        else:
            loaded = read_stat_cached_json(
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            )
            disk_members = loaded.get("members") if isinstance(loaded, Mapping) else None
            raw_members = disk_members if isinstance(disk_members, list) else None

        if isinstance(raw_members, Sequence):
            for entry in raw_members:
                if not isinstance(entry, Mapping):
                    continue
                workgroup_raw = str(entry.get("workgroup") or "").strip()
                agent_raw = str(entry.get("agent") or "").strip()
                role_raw = str(entry.get("role") or "").strip()
                state_value = str(entry.get("state") or "ready").strip().lower()
                raw_harness = str(entry.get("harness") or "").strip()
                member_harness = (
                    normalize_budget_harness_key(raw_harness) if raw_harness else default_harness
                )
                model_value = str(entry["model"]).strip() if entry.get("model") else default_model
                if member_harness == normalized and state_value not in ("retired", "failed"):
                    note_model(model_value)
                if (
                    not workgroup_raw
                    or not agent_raw
                    or (is_sidecar and (agent_raw == "coordinator" or role_raw == "Coordinator"))
                ):
                    continue
                clean_group, _, base_agent, base_full = normalize_member_base_seat(
                    workgroup_raw, agent_raw
                )
                if member_harness != normalized:
                    if state_value != "retired":
                        foreign_seats.add(base_full)
                    continue
                rank = (
                    0 if state_value not in ("retired", "failed") else 1,
                    -parse_member_seat_and_generation(agent_raw)[2],
                )
                prior = seats.get(base_full)
                if prior is not None and prior["rank"] <= rank:
                    continue
                raw_items = entry.get("item_ids")
                item_ids = (
                    tuple(
                        str(item).strip()
                        for item in raw_items
                        if item is not None and str(item).strip()
                    )
                    if isinstance(raw_items, list)
                    else ()
                )
                native_session_id = str(entry.get("native_session_id") or "").strip() or None
                raw_account = str(entry.get("account_profile") or "").strip()
                seats[base_full] = make_seat(
                    rank,
                    clean_group,
                    base_agent,
                    agent_raw,
                    role_name=role_raw,
                    model=model_value,
                    state="sleeping" if state_value == "retired" else state_value,
                    item_ids=item_ids,
                    has_conversation=_has_persisted_member_conversation(
                        normalized,
                        target_dir,
                        workgroup_raw,
                        agent_raw,
                        native_session_id=native_session_id,
                    ),
                    live_profile_id=(
                        raw_account
                        if (raw_account and not raw_account.startswith("api_key:"))
                        else None
                    ),
                    node_label=(
                        _extract_leased_host(entry.get("node") or entry.get("host"))
                        or leased_nodes.get(base_full)
                        or leased_nodes.get(f"{workgroup_raw}/{agent_raw}".lower())
                        or default_node
                    ),
                )

        revision = read_latest_task_revision(target_dir) or {}
        submission = (
            revision.get("task_submission")
            if isinstance(revision, Mapping)
            and isinstance(revision.get("task_submission"), Mapping)
            else revision
        )
        team = submission.get("agent_team") if isinstance(submission, Mapping) else None
        roles = team.get("roles") if isinstance(team, Mapping) else None
        if isinstance(roles, Mapping):
            for role_key, raw_allocations in roles.items():
                if not isinstance(role_key, str) or not isinstance(raw_allocations, list):
                    continue
                role_lower = role_key.strip().lower()
                if is_sidecar and role_lower == "coordinator":
                    continue
                workgroup_name, stem = _CANONICAL_ROLE_WORKGROUP.get(
                    role_lower, (f"{role_lower}s", role_lower)
                )
                total_slots = 0
                matching_models: list[str | None] = []
                for allocation in raw_allocations:
                    if not isinstance(allocation, Mapping):
                        continue
                    quota_raw = allocation.get("quota", 1)
                    if quota_raw == 0:
                        continue
                    quota_count = (
                        1
                        if quota_raw == "unlimited"
                        else (int(quota_raw) if isinstance(quota_raw, int) else 1)
                    )
                    if quota_count <= 0:
                        continue
                    allocation_harness = normalize_budget_harness_key(
                        str(allocation.get("harness") or default_harness)
                    )
                    allocation_model = (
                        str(allocation["model"]).strip() if allocation.get("model") else None
                    )
                    total_slots += quota_count
                    if allocation_harness == normalized:
                        note_model(allocation_model or default_model)
                        matching_models.extend([allocation_model] * min(quota_count, 16))
                if not matching_models:
                    continue
                slot_indices = (
                    range(1, len(matching_models) + 1)
                    if len(matching_models) == total_slots
                    else range(1, min(total_slots, 16) + 1)
                )
                assigned = 0
                for slot_index in slot_indices:
                    seat_agent = stem if stem in ("coordinator", "lead") else f"{stem}-{slot_index}"
                    _, _, canonical_base, base_full = normalize_member_base_seat(
                        workgroup_name, seat_agent
                    )
                    if base_full in foreign_seats:
                        continue
                    if base_full in seats:
                        assigned += 1
                        continue
                    if assigned >= len(matching_models):
                        break
                    slot_model = matching_models[assigned]
                    assigned += 1
                    seats[base_full] = make_seat(
                        (2, slot_index),
                        workgroup_name,
                        canonical_base,
                        canonical_base,
                        role_name=role_key.strip(),
                        model=slot_model or default_model,
                        state="paused" if session_state == "stopped" else "unspawned",
                        node_label=leased_nodes.get(base_full, default_node),
                    )

    if default_harness == normalized:
        from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members

        with suppress(OSError):
            for saved_workgroup, saved_agent in discover_saved_members(scope_dir):
                clean_group, _, base_agent, base_full = normalize_member_base_seat(
                    saved_workgroup, saved_agent
                )
                if base_full in seats or base_full in foreign_seats:
                    continue
                seats[base_full] = make_seat(
                    (3, 0),
                    clean_group,
                    base_agent,
                    saved_agent,
                    state="paused" if session_state == "stopped" else "sleeping",
                    has_conversation=_has_persisted_member_conversation(
                        normalized, scope_dir, saved_workgroup, saved_agent
                    ),
                    node_label=leased_nodes.get(base_full, default_node),
                )

    if pool is not None:
        for seat_key in pool.seat_leases:
            if seat_key not in seats and seat_key not in foreign_seats and "/" in seat_key:
                workgroup_part, agent_part = seat_key.split("/", 1)
                seats[seat_key] = make_seat(
                    (4, 0),
                    workgroup_part,
                    agent_part,
                    agent_part,
                    state="paused" if session_state == "stopped" else "sleeping",
                    node_label=leased_nodes.get(seat_key, default_node),
                )

    return seats, active_models, session_state


def _collect_active_harness_models(
    harness_key: str,
    session_directory: Path | None,
    *,
    members: Sequence[Mapping[str, object]] = (),
) -> tuple[str | None, ...]:
    normalized = normalize_budget_harness_key(harness_key)
    models: list[str | None] = []
    for member in members:
        if str(member.get("state") or "ready").strip().lower() in ("retired", "failed"):
            continue
        raw_harness = str(member.get("harness") or "").strip()
        if raw_harness and normalize_budget_harness_key(raw_harness) == normalized:
            model_value = str(member.get("model") or "").strip() or None
            if model_value not in models:
                models.append(model_value)
    if session_directory is not None and session_directory.is_dir():
        owning_dir = _owning_session_dir(normalized, session_directory)
        for scope_dir in _coupled_session_dirs(owning_dir):
            _, scope_models, _ = _collect_scope_raw_seats(normalized, scope_dir=scope_dir)
            for model_value in scope_models:
                if model_value not in models:
                    models.append(model_value)
    return tuple(models)


def _discover_session_seat_bindings(
    harness_key: str,
    session_directory: Path | None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[SeatAccountBinding, ...]:
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    if session_directory is None or normalized not in ISOLATED_PROFILE_HARNESSES:
        return ()
    owning_dir = _owning_session_dir(normalized, session_directory)
    pool = describe_session_oauth_pool(normalized, owning_dir, home=home, now=base_now)
    saved_by_id = {
        profile.profile_id: profile
        for profile in list_account_profiles(normalized, home=home, now=base_now)
    }
    enabled_by_id = {profile.profile_id: profile for profile in pool.enabled_profiles}
    quota_cache = {
        profile_id: peek_cached_account_quota(
            normalized, profile_id=profile_id, home=home, now=base_now
        )
        for profile_id in saved_by_id
    }

    bindings: list[SeatAccountBinding] = []
    for scope_dir in _coupled_session_dirs(owning_dir):
        if describe_session_auth(normalized, scope_dir).mode == "api_key":
            continue
        scope_label = "" if scope_dir == owning_dir else scope_dir.name
        seat_records, _, session_state = _collect_scope_raw_seats(
            normalized, scope_dir=scope_dir, pool=pool
        )
        inactive_all = session_state in _STOPPED_SESSION_STATES
        ordered_keys = sorted(
            seat_records,
            key=lambda full_key: (
                _WORKGROUP_DISPLAY_ORDER.get(str(seat_records[full_key]["workgroup"]), 50),
                str(seat_records[full_key]["workgroup"]),
                parse_member_seat_and_generation(str(seat_records[full_key]["base_agent"]))[1],
                str(seat_records[full_key]["base_agent"]),
            ),
        )
        for full_key in ordered_keys:
            row = seat_records[full_key]
            workgroup = str(row["workgroup"])
            base_agent = str(row["base_agent"])
            active_agent = str(row["active_agent"])
            model_name = row["model"]
            member_state = str(row["state"])
            item_ids = tuple(row["item_ids"])
            seat_node = str(row["node_label"])
            mid_conversation = is_member_mid_conversation(
                member_state=member_state,
                active_item_ids=item_ids,
                has_saved_conversation=bool(row["has_conversation"]),
                inactive_all=inactive_all,
            )
            assigned_id = match_seat_assignment(
                pool.assignments,
                clean_group=workgroup,
                clean_agent=active_agent.lower(),
                base_agent=base_agent,
                base_full_seat=full_key,
                session_scope=scope_label,
                node_label=seat_node,
            )
            assigned_profile = (
                enabled_by_id.get(assigned_id) or saved_by_id.get(assigned_id)
                if assigned_id
                else None
            )
            live_profile_id = row["live_profile_id"]
            lease = pool.seat_leases.get(full_key)
            if live_profile_id and live_profile_id in saved_by_id:
                active_profile = saved_by_id[live_profile_id]
            elif lease and lease.profile_id in enabled_by_id:
                active_profile = enabled_by_id[lease.profile_id]
            else:
                resolved_profile_id = resolve_member_session_oauth_profile_id(
                    normalized,
                    scope_dir,
                    workgroup,
                    active_agent,
                    default_model=model_name,
                    home=home,
                    now=base_now,
                )
                active_profile = enabled_by_id.get(resolved_profile_id) or saved_by_id.get(
                    resolved_profile_id
                )
            bindings.append(
                SeatAccountBinding(
                    session_directory=scope_dir,
                    session_scope_label=scope_label,
                    workgroup=workgroup,
                    base_agent=base_agent,
                    base_full_seat=full_key,
                    active_agent=active_agent,
                    role_name=str(row["role_name"]),
                    harness=normalized,
                    model=model_name,
                    member_state=member_state,
                    active_item_ids=item_ids,
                    is_mid_conversation=mid_conversation,
                    assignment_mode="pinned" if assigned_id else "auto",
                    assigned_profile_id=(
                        assigned_profile.profile_id if assigned_profile else assigned_id
                    ),
                    assigned_profile_label=(
                        assigned_profile.label if assigned_profile else assigned_id
                    ),
                    active_profile_id=active_profile.profile_id if active_profile else None,
                    active_profile_label=active_profile.label if active_profile else None,
                    pending_boundary_switch=bool(
                        assigned_profile
                        and active_profile
                        and assigned_profile.profile_id != active_profile.profile_id
                    ),
                    node_label=seat_node,
                    model_family=format_seat_model_family(normalized, model_name),
                    matched_quota_summary=summarize_matched_model_bucket_quota(
                        normalized,
                        active_profile,
                        quota_cache.get(active_profile.profile_id) if active_profile else None,
                        model_name,
                        now=base_now,
                    ),
                )
            )
    return tuple(bindings)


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
) -> _SessionOAuthPoolHealth:
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    saved = (
        list_account_profiles(normalized, home=home, now=base_now)
        if normalized in ISOLATED_PROFILE_HARNESSES
        else ()
    )
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=base_now)
    enabled = pool.enabled_profiles
    models = (
        tuple(active_models)
        if active_models is not None
        else (
            _collect_active_harness_models(
                normalized, session_directory, members=live_members or members
            )
            or (model,)
        )
    )
    by_family: dict[str, list[str | None]] = {}
    for model_value in models:
        family = classify_harness_model_quota_family(normalized, model_value, home=home)
        by_family.setdefault(family, []).append(model_value)

    family_health: list[_OAuthPoolFamilyHealth] = []
    enabled_ids = [profile.profile_id for profile in enabled]
    for family, family_models in sorted(by_family.items()):
        healthy_count = sum(
            1
            for profile in enabled
            if any(
                is_profile_quota_healthy(
                    normalized, profile, model=family_model, home=home, now=base_now
                )
                for family_model in family_models
            )
        )
        reset = earliest_profile_quota_reset(
            normalized, candidate_models=family_models, profile_ids=enabled_ids, home=home
        )
        eta = (
            format_compact_eta_seconds(reset[1] - base_now)
            if (reset and reset[1] > base_now)
            else None
        )
        family_health.append(
            _OAuthPoolFamilyHealth(
                family=family,
                enabled_count=len(enabled),
                healthy_count=healthy_count,
                cooling_count=len(enabled) - healthy_count,
                earliest_reset_eta=eta,
            )
        )

    healthy_total = sum(
        1
        for profile in enabled
        if any(
            is_profile_quota_healthy(
                normalized, profile, model=target_model, home=home, now=base_now
            )
            for target_model in models
        )
    )
    global_reset = earliest_profile_quota_reset(
        normalized, candidate_models=models, profile_ids=enabled_ids, home=home
    )
    global_eta = (
        format_compact_eta_seconds(global_reset[1] - base_now)
        if (global_reset and global_reset[1] > base_now)
        else None
    )
    return _SessionOAuthPoolHealth(
        harness=normalized,
        enabled_count=len(enabled),
        total_saved_count=len(saved),
        healthy_count=healthy_total,
        cooling_count=len(enabled) - healthy_total,
        earliest_reset_eta=global_eta,
        enabled_labels=tuple(profile.label for profile in enabled),
        family_pools=tuple(family_health),
    )


def summarize_session_model_family_readiness(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[tuple[str, str, int, int, str | None, bool], ...]:
    base_now = time.time() if now is None else now
    rows: list[tuple[str, str, int, int, str | None, bool]] = []
    for harness in _HARNESS_ORDER:
        short_harness = _SHORT_HARNESS[harness]
        target_model = entry_model if harness == default_harness else None
        auth = describe_session_auth(harness, session_directory, default_model=target_model)
        if auth.mode == "api_key":
            family = classify_harness_model_quota_family(harness, target_model, home=home)
            rows.append(
                (short_harness, family, len(auth.healthy_keys), len(auth.all_keys), None, True)
            )
            continue
        if not inspect_local_harness_account(harness, home=home).cli_installed:
            continue
        health = summarize_session_oauth_pool_health(
            harness, session_directory, model=target_model, home=home, now=base_now
        )
        if health.enabled_count == 0:
            continue
        for family_pool in health.family_pools:
            rows.append(
                (
                    short_harness,
                    family_pool.family,
                    family_pool.healthy_count,
                    family_pool.enabled_count,
                    family_pool.earliest_reset_eta,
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
    del is_api_key, home
    slugs = list(_FAMILY_SLUGS.get((short_harness.strip().lower(), family), ()))
    if (
        entry_model
        and default_harness
        and _SHORT_HARNESS.get(normalize_budget_harness_key(default_harness))
        == short_harness.strip().lower()
        and entry_model not in slugs
    ):
        slugs.insert(0, entry_model)
    return tuple(slugs)


def format_session_model_family_readiness_line(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str | None:
    rows = summarize_session_model_family_readiness(
        session_directory,
        default_harness=default_harness,
        entry_model=entry_model,
        home=home,
        now=now,
    )
    if not rows:
        return None
    parts = [
        f"{short_harness}/{family} {healthy_count}/{total_count}"
        + (
            " (key)"
            if is_api_key
            else (f" (reset {reset_eta})" if healthy_count == 0 and reset_eta else "")
        )
        for short_harness, family, healthy_count, total_count, reset_eta, is_api_key in rows
    ]
    return "Account readiness: " + " | ".join(parts)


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
    del owns_local_storage
    base_now = time.time() if now is None else now
    node_label = _normalize_node_host(remote_ssh_target) or _default_node_label()
    harnesses = (
        (normalize_budget_harness_key(target_harness),) if target_harness else _HARNESS_ORDER
    )
    if remote_ssh and session_directory is not None:
        raw = read_stat_cached_json(
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
        )
        if isinstance(raw, Mapping) and isinstance(harness_map := raw.get("harnesses"), Mapping):
            remote_node = str(raw.get("node_label") or node_label)
            views = {
                harness: _hydrate_remote_view(harness, harness_map.get(harness), node=remote_node)
                for harness in harnesses
            }
            return AccountPoolSnapshot(
                node_label=remote_node,
                source_mode="remote_ssh",
                updated_at=_opt_float(raw.get("updated_at")) or base_now,
                harnesses=views,
            )
        return AccountPoolSnapshot(
            node_label=node_label,
            source_mode="remote_ssh",
            updated_at=0.0,
            harnesses={harness: _empty_remote_view(harness, node_label) for harness in harnesses},
        )

    local_views: dict[str, _HarnessAccountPoolView] = {}
    for harness in harnesses:
        local_account = inspect_local_harness_account(harness, home=home)
        auth = describe_session_auth(harness, session_directory)
        pool = describe_session_oauth_pool(harness, session_directory, home=home, now=base_now)
        profiles = (
            list_account_profiles(harness, home=home, now=base_now)
            if harness in ISOLATED_PROFILE_HARNESSES
            else ()
        )
        quotas = {
            profile.profile_id: peek_cached_account_quota(
                harness, profile_id=profile.profile_id, home=home, now=base_now
            )
            for profile in profiles
        }
        active_quota = (
            quotas.get(local_account.active_profile_id) if local_account.active_profile_id else None
        ) or peek_cached_account_quota(harness, home=home, now=base_now)
        health = summarize_session_oauth_pool_health(
            harness, session_directory, home=home, now=base_now
        )
        seats = _discover_session_seat_bindings(harness, session_directory, home=home, now=base_now)
        local_views[harness] = _HarnessAccountPoolView(
            harness=harness,
            node_label=node_label,
            source_mode="local",
            has_synced_data=True,
            cli_installed=local_account.cli_installed,
            signed_in=local_account.signed_in,
            has_oauth=local_account.has_oauth,
            has_api_key=local_account.has_api_key,
            identity=local_account.identity,
            active_profile_id=local_account.active_profile_id,
            auth_mode=auth.mode,
            healthy_key_count=len(auth.healthy_keys),
            total_key_count=len(auth.all_keys),
            active_quota=active_quota,
            profiles=profiles,
            enabled_profile_ids=frozenset(pool.configured_profile_ids),
            quotas_by_profile=quotas,
            pool_health=health,
            seat_bindings=seats,
            node_labels=(node_label,),
        )
    return AccountPoolSnapshot(
        node_label=node_label, source_mode="local", updated_at=base_now, harnesses=local_views
    )


def snapshot_remote_account_pools(
    session_directory: Path, *, refresh_quotas: bool = False, target_harness: str | None = None
) -> Path:
    if refresh_quotas:
        from forersi.agent_runtimes.quota_monitor import ensure_session_pool_quotas_fresh

        harnesses = (
            (normalize_budget_harness_key(target_harness),) if target_harness else _HARNESS_ORDER
        )
        for harness in harnesses:
            profiles = list_session_enabled_profiles(harness, session_directory)
            if profiles:
                with suppress(Exception):
                    asyncio.run(
                        ensure_session_pool_quotas_fresh(
                            session_directory, harness, profiles, min_checked_at=time.time()
                        )
                    )
    snapshot = load_account_pool_snapshot(session_directory, target_harness=target_harness)
    dumped = snapshot.model_dump(
        mode="json",
        exclude={"harnesses": {"__all__": {"profiles": {"__all__": {"config_directory"}}}}},
    )
    out_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
    write_private_text(out_path, json.dumps(dumped, ensure_ascii=False, indent=2) + "\n")
    invalidate_stat_cached_json(out_path)
    return out_path


def apply_account_pool_action(
    session_directory: Path, action_payload: Mapping[str, object], *, remote_ssh: bool = False
) -> tuple[bool, bool, int]:
    """Execute a local or queued remote account control action returning `(ok, deferred, count)`."""
    action = str(action_payload.get("action") or "").strip().lower()
    raw_harness = str(action_payload.get("harness") or "").strip()
    harness = normalize_budget_harness_key(raw_harness) if raw_harness else ""
    owning_dir = _owning_session_dir(harness or "antigravity", session_directory)

    if remote_ssh:
        if (
            action == "set_profile_enabled"
            and not bool(action_payload.get("enabled", True))
            and harness in ISOLATED_PROFILE_HARNESSES
        ):
            profile_id = str(action_payload.get("profile_id") or "").strip()
            cached_snapshot = load_account_pool_snapshot(
                owning_dir, remote_ssh=True, target_harness=harness
            )
            view = cached_snapshot.harnesses.get(harness)
            if (
                view is not None
                and view.has_synced_data
                and len(set(view.enabled_profile_ids) - {profile_id}) < 1
            ):
                raise ValueError("Keep at least one account profile enabled in the session pool.")
        _enqueue_remote_account_control(owning_dir, action_payload)
        return (True, bool(action_payload.get("is_mid_conversation", False)), 0)

    profile_id = str(action_payload.get("profile_id") or "").strip()
    if action == "set_profile_enabled" and harness in ISOLATED_PROFILE_HARNESSES:
        if not profile_id:
            return (False, False, 0)
        pool = _set_session_profile_enabled(
            harness, owning_dir, profile_id, enabled=bool(action_payload.get("enabled", True))
        )
        return (True, False, len(pool.enabled_profiles))
    if action == "activate_profile" and harness in ISOLATED_PROFILE_HARNESSES:
        if not profile_id or not activate_account_profile(harness, profile_id):
            return (False, False, 0)
        if describe_session_auth(harness, owning_dir).mode == "api_key":
            (
                configure_session_oauth_mode
                if has_explicit_env_credentials(harness)
                else clear_session_auth_override
            )(harness, owning_dir)
        pool = describe_session_oauth_pool(harness, owning_dir)
        if pool.restrict_profiles and all(
            profile.profile_id != profile_id for profile in pool.enabled_profiles
        ):
            pool = _set_session_profile_enabled(harness, owning_dir, profile_id, enabled=True)
        return (True, False, len(pool.enabled_profiles))
    if action in ("set_seat_assignment", "assign_seat") and harness in ISOLATED_PROFILE_HARNESSES:
        workgroup = str(action_payload.get("workgroup") or "").strip()
        active_agent = str(
            action_payload.get("active_agent")
            or action_payload.get("agent_name")
            or action_payload.get("base_agent")
            or ""
        ).strip()
        if not active_agent:
            return (False, False, 0)
        seat_session_name = str(action_payload.get("seat_session_name") or "").strip()
        target_dir = owning_dir
        if seat_session_name:
            for candidate in (
                owning_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / seat_session_name,
                owning_dir.parent / seat_session_name,
            ):
                if candidate.is_dir():
                    target_dir = candidate
                    break
        raw_model = action_payload.get("model")
        raw_node = action_payload.get("node_label")
        pool, deferred = _set_session_seat_assignment(
            harness,
            target_dir,
            workgroup,
            active_agent,
            profile_id=profile_id or None,
            default_model=(
                str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None
            ),
            defer_if_mid_conversation=bool(
                action_payload.get(
                    "defer_if_mid_conversation", action_payload.get("is_mid_conversation", False)
                )
            ),
            node_label=(
                str(raw_node).strip() if isinstance(raw_node, str) and raw_node.strip() else None
            ),
        )
        return (True, deferred, len(pool.enabled_profiles))
    if action == "clear_seat_assignments" and harness in ISOLATED_PROFILE_HARNESSES:
        pool = _configure_session_oauth_profiles(harness, owning_dir, assignments={})
        return (True, False, len(pool.enabled_profiles))
    if action == "set_membership_expiry" and harness in ISOLATED_PROFILE_HARNESSES:
        updated = set_profile_membership_expiry(
            harness, profile_id, _opt_float(action_payload.get("expires_at"))
        )
        return (updated, False, 1 if updated else 0)
    if action == "delete_profile" and harness in ISOLATED_PROFILE_HARNESSES:
        return (delete_account_profile(harness, profile_id), False, 1)
    if action == "sign_out" and harness in ISOLATED_PROFILE_HARNESSES:
        return (sign_out_active_profile(harness), False, 1)
    if action == "import_desktop_agy":
        imported = import_desktop_agy_account(activate=bool(action_payload.get("activate", True)))
        return (imported is not None, False, 1 if imported else 0)
    if action == "refresh_quotas":
        snapshot_remote_account_pools(
            session_directory, refresh_quotas=True, target_harness=harness or None
        )
        return (True, False, 0)
    return (False, False, 0)


def apply_remote_account_control(
    session_directory: Path, action_payload: Mapping[str, object]
) -> Path:
    if str(action_payload.get("action") or "").strip().lower() == "refresh_quotas":
        raw_harness = str(action_payload.get("harness") or "").strip()
        return snapshot_remote_account_pools(
            session_directory, refresh_quotas=True, target_harness=raw_harness or None
        )
    with suppress(ValueError, OSError):
        apply_account_pool_action(session_directory, action_payload, remote_ssh=False)
    return snapshot_remote_account_pools(session_directory, refresh_quotas=False)


def run_remote_account_cli(argv: Sequence[str] | None = None) -> int:
    """Execute `--snapshot-remote-accounts` or `--apply-account-control` for `--ssh` callers."""
    parser = argparse.ArgumentParser(prog="forersi-session-profiles")
    parser.add_argument("--snapshot-remote-accounts", default=None)
    parser.add_argument("--apply-account-control", nargs=2, metavar=("SESSION_DIR", "PAYLOAD_B64"))
    args = parser.parse_args(argv)
    if args.snapshot_remote_accounts:
        snapshot_remote_account_pools(Path(args.snapshot_remote_accounts))
        return 0
    if args.apply_account_control:
        session_dir, payload_b64 = args.apply_account_control
        decoded = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
        if isinstance(decoded, Mapping):
            apply_remote_account_control(Path(session_dir), decoded)
        return 0
    return 2


def _enqueue_remote_account_control(
    session_directory: Path, action_payload: Mapping[str, object]
) -> None:
    outbox = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
    outbox.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with outbox.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(action_payload), ensure_ascii=False, separators=(",", ":")) + "\n"
        )


# -------------------------------------------------------------------------
# Dual-layer RSI coupled session discovery & compact internal helpers
# -------------------------------------------------------------------------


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
) -> tuple[Mapping[str, object] | None, Mapping[str, object] | None]:
    candidates = _candidate_session_harness_dirs(normalized, session_directory)
    raw_leases = next(
        (
            doc
            for harness_dir in candidates
            if isinstance(
                doc := read_stat_cached_json(harness_dir / _SESSION_OAUTH_PROFILES_FILENAME),
                Mapping,
            )
        ),
        None,
    )
    raw_policy = next(
        (
            doc
            for harness_dir in reversed(candidates)
            if isinstance(
                doc := read_stat_cached_json(harness_dir / _SESSION_OAUTH_PROFILES_FILENAME),
                Mapping,
            )
        ),
        None,
    )
    return (raw_policy, raw_leases)


def _match_profile(saved: Sequence[SavedAccountProfile], token: str) -> SavedAccountProfile | None:
    needle = token.strip().lower()
    if not needle:
        return None
    for profile in saved:
        if profile.profile_id.lower() == needle or profile.label.strip().lower() == needle:
            return profile
    return next((profile for profile in saved if needle in profile.label.strip().lower()), None)


def _empty_remote_view(harness: str, node: str) -> _HarnessAccountPoolView:
    return _HarnessAccountPoolView(
        harness=harness,
        node_label=node,
        source_mode="remote_ssh",
        has_synced_data=False,
        pool_health=_SessionOAuthPoolHealth(harness=harness),
        node_labels=(node,),
    )


def _hydrate_remote_view(harness: str, raw: object, *, node: str) -> _HarnessAccountPoolView:
    if not isinstance(raw, Mapping):
        return _empty_remote_view(harness, node)
    payload = dict(raw)
    payload["harness"] = harness
    payload["node_label"] = node
    payload["source_mode"] = "remote_ssh"
    payload["has_synced_data"] = True
    with suppress(ValueError):
        return _HarnessAccountPoolView.model_validate(payload)
    return _empty_remote_view(harness, node)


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
