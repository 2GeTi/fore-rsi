# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""TUI and `--ssh` account pool snapshot builder, disk seat scanner, health summaries, and CLI.

Single owner for:
  - Read-only disk seat discovery across coupled outer/inner sessions (`workflow.json`,
    `agent_states.json`, `revision_<N>.json`, saved transcripts, and active leases).
  - Pool health and model-family readiness summaries consumed by workflows and TUI modals.
  - Pydantic-backed `AccountPoolSnapshot` / `SeatAccountBinding` serialization, local or queued
    remote control actions, and the direct `python -m forersi.agent_runtimes.account_profiles.pool_bridge`
    CLI invoked by `forersi.sessions.remote_responder`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import (
    normalize_budget_harness_key,
    read_latest_task_revision,
)

from .account_pool import (
    _HARNESS_ORDER,
    _SHORT_HARNESS,
    _configure_session_oauth_profiles,
    _coupled_session_dirs,
    _default_node_label,
    _normalize_node_host,
    _opt_float,
    _owning_session_dir,
    _SessionOAuthPoolSnapshot,
    _set_session_profile_enabled,
    _set_session_seat_assignment,
    describe_session_oauth_pool,
    list_session_enabled_profiles,
    resolve_member_session_oauth_profile_id,
)
from .profile_store import (
    ISOLATED_PROFILE_HARNESSES,
    SavedAccountProfile,
    activate_account_profile,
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
    classify_harness_model_quota_family,
    currency_pool_matches_model,
    earliest_profile_quota_reset,
    format_compact_eta_seconds,
    has_depleted_model_bucket,
    is_profile_quota_healthy,
    peek_cached_account_quota,
    quota_pool_matches_model,
    resolve_effective_harness_model,
)
from .session_keys import (
    SessionAuthMode,
    _session_harness_dir,
    clear_session_auth_override,
    configure_session_oauth_mode,
    describe_session_auth,
    has_explicit_env_credentials,
    match_seat_assignment,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
)

__all__ = [
    "REMOTE_ACCOUNT_CONTROL_FILENAME",
    "REMOTE_ACCOUNT_POOLS_FILENAME",
    "AccountPoolSnapshot",
    "SeatAccountBinding",
    "apply_account_pool_action",
    "format_seat_model_family",
    "format_session_model_family_readiness_line",
    "healthy_family_canonical_slugs",
    "is_member_mid_conversation",
    "load_account_pool_snapshot",
    "run_remote_account_cli",
    "summarize_matched_model_bucket_quota",
    "summarize_session_model_family_readiness",
    "summarize_session_oauth_pool_health",
]

REMOTE_ACCOUNT_POOLS_FILENAME = "remote_account_pools.json"
REMOTE_ACCOUNT_CONTROL_FILENAME = ".account-control.jsonl"

_STOPPED_SESSION_STATES = frozenset({"stopped", "completed", "failed", "cancelled", "canceled"})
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
# TUI / `--ssh` snapshot bridge, control actions, and remote CLI entrypoint
# -------------------------------------------------------------------------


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
    """Build a read-only `AccountPoolSnapshot` from local state or synced `--ssh` JSON."""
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
        _snapshot_remote_account_pools(
            session_directory, refresh_quotas=True, target_harness=harness or None
        )
        return (True, False, 0)
    return (False, False, 0)


def run_remote_account_cli(argv: Sequence[str] | None = None) -> int:
    """Execute `--snapshot-remote-accounts` or `--apply-account-control` for `--ssh` callers."""
    parser = argparse.ArgumentParser(prog="forersi.agent_runtimes.account_profiles.pool_bridge")
    parser.add_argument("--snapshot-remote-accounts", default=None)
    parser.add_argument("--apply-account-control", nargs=2, metavar=("SESSION_DIR", "PAYLOAD_B64"))
    args = parser.parse_args(argv)
    if args.snapshot_remote_accounts:
        _snapshot_remote_account_pools(Path(args.snapshot_remote_accounts))
        return 0
    if args.apply_account_control:
        session_dir, payload_b64 = args.apply_account_control
        decoded = json.loads(base64.b64decode(payload_b64).decode("utf-8"))
        if isinstance(decoded, Mapping):
            _apply_remote_account_control(Path(session_dir), decoded)
        return 0
    return 2


# -------------------------------------------------------------------------
# Pool health summaries, model-family readiness, and seat quota formatters
# -------------------------------------------------------------------------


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
    """Summarize enabled, healthy, and cooling OAuth account counts by active model family."""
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
    """Return per-(harness, model_family) healthy/total readiness rows across installed harnesses."""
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
    """Return canonical model slugs belonging to `(short_harness, family)`."""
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
    """Format a compact one-line account readiness summary for workflow briefings."""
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


def format_seat_model_family(harness_key: str, model: str | None) -> str:
    """Classify the display quota family label for `(harness_key, model)`."""
    return classify_harness_model_quota_family(harness_key, model)


def summarize_matched_model_bucket_quota(
    harness_key: str,
    profile: SavedAccountProfile | None,
    quota: AccountQuota | None,
    model: str | None,
    *,
    now: float | None = None,
) -> str:
    """Render a compact remaining-quota badge matching `(harness_key, model)`."""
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


# -------------------------------------------------------------------------
# Real disk-protocol seat scanning and remote snapshot persistence helpers
# -------------------------------------------------------------------------


def _snapshot_remote_account_pools(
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


def _apply_remote_account_control(
    session_directory: Path, action_payload: Mapping[str, object]
) -> Path:
    if str(action_payload.get("action") or "").strip().lower() == "refresh_quotas":
        raw_harness = str(action_payload.get("harness") or "").strip()
        return _snapshot_remote_account_pools(
            session_directory, refresh_quotas=True, target_harness=raw_harness or None
        )
    with suppress(ValueError, OSError):
        apply_account_pool_action(session_directory, action_payload, remote_ssh=False)
    return _snapshot_remote_account_pools(session_directory, refresh_quotas=False)


def _enqueue_remote_account_control(
    session_directory: Path, action_payload: Mapping[str, object]
) -> None:
    outbox = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
    outbox.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with outbox.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(dict(action_payload), ensure_ascii=False, separators=(",", ":")) + "\n"
        )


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


if __name__ == "__main__":
    raise SystemExit(run_remote_account_cli())
