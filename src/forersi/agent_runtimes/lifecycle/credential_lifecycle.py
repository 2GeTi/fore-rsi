# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Member OAuth lease preparation, mid-turn credential reload, and lock-free KV-cache profiles."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    HARNESS_DIR_ENV_VAR,
    ISOLATED_PROFILE_HARNESSES,
    SessionApiKeyEntry,
    SessionAuthMode,
    active_account_profile_stamp,
    bind_member_session_oauth_lease,
    describe_session_auth,
    list_session_enabled_profiles,
    probe_session_api_key_pool,
    resolve_member_session_oauth_profile_id,
    resolve_profile_config_dir,
    session_member_credential_tag,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    VendorCacheProfile,
    resolve_vendor_cache_profile,
)
from forersi.agent_runtimes.quota_monitor import schedule_session_pool_quota_probe
from forersi.config import AgentConfig
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "CredentialReloadHost",
    "prepare_member_oauth_lease_and_quotas",
    "reload_member_mid_turn_credentials",
    "resolve_member_credential_stamp",
    "resolve_member_vendor_cache_profile",
]


class CredentialReloadHost(Protocol):
    """Minimal runtime lifecycle contract used by `reload_member_mid_turn_credentials`."""

    @property
    def harness_name(self) -> str:
        """Canonical or short harness name owning this member."""
        ...

    workflow_directory: Path
    workgroup_name: str
    agent_name: str
    agent_config: AgentConfig
    closed: bool
    dormant: bool
    headless_active: bool
    lifecycle: asyncio.Lock
    current_pane_state: str
    launched_profile_stamp: tuple[str, int, int, str] | None
    profile_reload_pending: bool
    config_restart_pending: bool

    def resolve_member_api_key_entry(self) -> SessionApiKeyEntry | None:
        """Resolve this member slot's currently assigned session API key, if any."""
        ...

    def session_auth_mode(self) -> SessionAuthMode:
        """Return `'api_key'`, `'oauth'`, or `'default'` for this member's session."""
        ...

    def current_credential_stamp(self) -> tuple[str, int, int, str]:
        """Return `(profile_id, generation, mtime_ns, session_cred_tag)` in `<0.1ms`."""
        ...

    def notify_auth_required(self, required: bool) -> None:
        """Notify workflow state whether this member's harness needs interactive login."""
        ...

    def effective_system_prompt(self, system_prompt: str | None = None) -> str | None:
        """Return the effective system prompt including any subagent policy."""
        ...

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Persist lightweight member ID/instruction files before mounting dormant."""
        ...

    def acknowledge_profile_reload(self) -> None:
        """Clear pending reload flags and record the active credential stamp."""
        ...

    async def suspend_to_dormant_pane(self) -> None:
        """Suspend an active headless/PTY runtime to dormant while holding `lifecycle`."""
        ...

    async def reconnect(self, *, initial_state: str) -> bool:
        """Restart an interactive member pane in place onto refreshed credentials."""
        ...


async def prepare_member_oauth_lease_and_quotas(
    harness_name: str,
    workflow_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None,
    auth_mode: SessionAuthMode,
    has_saved_conversation: bool,
) -> None:
    """Schedule non-blocking quota probes and bind this member seat's OAuth lease off-loop.

    Called by `AgentRuntime` during `open_runtime`, `ensure_turn_ready`, and
    `attach_live_pane_runtime` while holding `self.lifecycle`. Fires a single-flight background
    quota probe when `>= 2` profiles are enabled so CLI subprocesses never stall turn startup,
    then persists the seat's `SeatProfileLease` via `asyncio.to_thread(...)`.

    Preparation flow:
        isolated-profile harness & auth_mode != "api_key"?
          --> to_thread(list_session_enabled_profiles)
          --> [len(enabled) >= 2] schedule_session_pool_quota_probe (non-blocking)
          --> to_thread(bind_member_session_oauth_lease, allow_idle_ignition=not has_saved_conversation)
    """
    normalized = normalize_budget_harness_key(harness_name)
    if normalized not in ISOLATED_PROFILE_HARNESSES or auth_mode == "api_key":
        return
    enabled = await asyncio.to_thread(
        list_session_enabled_profiles,
        normalized,
        workflow_directory,
    )
    if len(enabled) >= 2:
        schedule_session_pool_quota_probe(
            workflow_directory,
            normalized,
            enabled,
            model=default_model,
        )
    await asyncio.to_thread(
        bind_member_session_oauth_lease,
        normalized,
        workflow_directory,
        workgroup_name,
        agent_name,
        default_model=default_model,
        allow_idle_ignition=not has_saved_conversation,
    )


def resolve_member_credential_stamp(
    harness_name: str,
    workflow_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None,
) -> tuple[str, int, int, str]:
    """Return `(profile_id, generation, mtime_ns, session_cred_tag)` in `<0.1ms` read-only."""
    member_profile_id = resolve_member_session_oauth_profile_id(
        harness_name,
        workflow_directory,
        workgroup_name,
        agent_name,
        default_model=default_model,
    )
    profile_id, generation, stamp_ns = active_account_profile_stamp(
        harness_name,
        profile_id=member_profile_id,
    )
    cred_tag = session_member_credential_tag(
        harness_name,
        workflow_directory,
        workgroup_name,
        agent_name,
        default_model=default_model,
    )
    return (profile_id, generation, stamp_ns, cred_tag)


async def reload_member_mid_turn_credentials(
    host: CredentialReloadHost,
    *,
    launched_session_key_entry: SessionApiKeyEntry | None,
) -> bool:
    """Reload member credentials without pausing when profile/keys changed or one pool key hit cap.

    Called by `AgentRuntime.try_reload_mid_turn_credentials` during mid-turn quota/auth recovery.
    Re-probes multi-key pools to quarantine exhausted keys, suspends active headless daemons or
    reconnects interactive panes onto refreshed credentials, and returns `True` when reloaded.
    """
    if host.closed:
        return False
    prior_stamp = host.launched_profile_stamp
    current_stamp = host.current_credential_stamp()
    if (
        not host.profile_reload_pending
        and current_stamp == prior_stamp
        and launched_session_key_entry is not None
    ):
        snapshot = describe_session_auth(
            host.harness_name,
            host.workflow_directory,
            default_model=host.agent_config.model,
        )
        if snapshot.mode == "api_key" and len(snapshot.all_keys) > 1:
            report = await probe_session_api_key_pool(
                host.harness_name,
                host.workflow_directory,
                default_model=host.agent_config.model,
                use_cache=False,
                persist_quarantine=True,
            )
            if report.quarantined_verdicts and report.healthy_entries:
                logger.warning("{}", report.format_quarantine_notice(is_zh=False))
            current_stamp = host.current_credential_stamp()

    if not host.profile_reload_pending and current_stamp == prior_stamp:
        return False
    if host.session_auth_mode() == "api_key" and host.resolve_member_api_key_entry() is None:
        return False

    host.notify_auth_required(False)
    if not host.dormant:
        if host.headless_active:
            async with host.lifecycle:
                if host.closed:
                    return False
                if host.headless_active and not host.dormant:
                    await host.suspend_to_dormant_pane()
            host.prepare_dormant_identity(system_prompt=host.effective_system_prompt())
            host.acknowledge_profile_reload()
            return True
        host.config_restart_pending = True
        host.profile_reload_pending = True
        return await host.reconnect(initial_state=host.current_pane_state)
    host.prepare_dormant_identity(system_prompt=host.effective_system_prompt())
    host.acknowledge_profile_reload()
    return True


def resolve_member_vendor_cache_profile(
    harness_name: str,
    *,
    active_model: str | None,
    profile_id: str,
    extra_env: Mapping[str, str | None],
    profile_dir_hint: Path | None,
    member_key_entry: SessionApiKeyEntry | None,
) -> VendorCacheProfile:
    """Resolve the polymorphic KV/prefix-cache retention profile with zero disk writes or locks.

    Called by `AgentRuntime.vendor_cache_profile` on high-frequency usage/lifecycle polling paths.
    Always uses `ensure_links=False` and `session_directory=None` so provisioning locks and
    symlink materialization never run on the event loop.
    """
    norm_key = normalize_budget_harness_key(harness_name)
    dir_env_var = HARNESS_DIR_ENV_VAR.get(norm_key)
    profile_dir: Path | None = None
    if dir_env_var is not None:
        if profile_dir_hint is not None:
            profile_dir = profile_dir_hint
        else:
            with suppress(OSError, ValueError):
                profile_dir = resolve_profile_config_dir(
                    norm_key,
                    profile_id,
                    ensure_links=False,
                )

    merged_env: Mapping[str, str]
    if extra_env or (profile_dir is not None and dir_env_var is not None):
        env_copy = dict(os.environ)
        for key, value in extra_env.items():
            if isinstance(key, str) and isinstance(value, str):
                env_copy[key] = value
        if profile_dir is not None and dir_env_var is not None:
            env_copy[dir_env_var] = str(profile_dir)
        merged_env = env_copy
    else:
        merged_env = os.environ

    return resolve_vendor_cache_profile(
        harness_name,
        active_model,
        session_directory=None,
        profile_dir=profile_dir,
        member_key_entry=member_key_entry,
        env=merged_env,
    )
