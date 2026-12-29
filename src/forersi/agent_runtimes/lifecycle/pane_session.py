# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Managed terminal pane transport, dormant transcript caching, and shielded PTY launch."""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from loguru import logger

from forersi.agent_runtimes.lifecycle.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.pane_state import (
    AGENT_STATE_METADATA_KEY,
    AGENT_WAIT_TARGET_METADATA_KEY,
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.sessions.location import CONTEXT_SCOPE_ROOT_ENV
from forersi.utils.terminal import (
    PaneLocation,
    ensure_terminal_pane,
    focus_terminal_agent,
    get_terminal_agent,
    get_terminal_pane,
    remove_terminal_pane,
    report_terminal_metadata,
    send_terminal_agent_keys,
    start_terminal_agent,
    wait_terminal_agent,
)

_WAIT_TARGET_PANE_STATES: frozenset[str] = frozenset({"waiting", "queued", "sleeping"})
_QUIESCENT_PANE_STATES: frozenset[str] = frozenset(
    {"ready", "waiting", "sleeping", *PAUSED_PANE_STATES, *TERMINAL_PANE_STATES}
)
_HEADLESS_PREVIEW_INTERVAL_SECONDS = 0.4

__all__ = [
    "MemberPaneSession",
    "PaneSessionHost",
]


class PaneSessionHost(Protocol):
    """Minimal runtime state contract consumed by `MemberPaneSession`."""

    @property
    def harness_name(self) -> str:
        """Canonical or short harness identifier matching terminal `agent.kind`."""
        ...

    workgroup_name: str
    agent_name: str
    inner_session_name: str | None
    terminal_session_name: str
    workflow_directory: Path
    context_scope_root: Path
    pane_key: str
    pane_label: str
    pane_id: str | None
    terminal_id: str | None
    workspace_id: str | None
    is_entry_pane: bool
    closed: bool
    dormant: bool
    headless_active: bool
    turn_in_progress: bool
    current_pane_state: str
    desired_pane_tool_calls: int

    def model_selection(self) -> tuple[str | None, str | None]:
        """Return `(model, effort)` for dormant transcript header rendering."""
        ...

    def ensure_agent_working_directory(self) -> Path:
        """Materialize isolated `session-cwds/<uuid>` lazily before pane creation."""
        ...

    def effective_working_directory(self) -> Path:
        """Return the resolved working directory for pane and headless launches."""
        ...

    def launch_environment(self) -> Mapping[str, str | None]:
        """Return extra environment variables persisted on the terminal pane."""
        ...


class MemberPaneSession:
    """Own one member's terminal-pane transport, dormant signature cache, and live preview task.

    Composed privately inside `AgentRuntime` so pane state locks, orphaned `failed_pane_id`
    tracking, dormant transcript push deduplication, shielded PTY creation/readiness handshakes,
    and coalesced ~2.5 Hz headless previews share one cohesive owner with symmetric cancellation.
    """

    def __init__(self) -> None:
        """Initialize pane state lock, failed-pane rollback tracker, and dormant render caches."""
        self._state_lock = asyncio.Lock()
        self._failed_pane_id: str | None = None
        self._current_wait_target = ""
        self._pushed_dormant_signature: tuple[object, ...] | None = None
        self._pushed_placeholder_live = False
        self._last_headless_preview_at = 0.0
        self._headless_preview_dirty = False
        self._headless_preview_task: asyncio.Task[None] | None = None

    def clear_failed_pane_id(self) -> None:
        """Forget any newly created pane rollback marker once startup succeeds."""
        self._failed_pane_id = None

    def clear_dormant_cache(self) -> None:
        """Invalidate cached dormant transcript signature so the next mount hydrates freshly."""
        self._pushed_dormant_signature = None
        self._pushed_placeholder_live = False

    def cancel_headless_preview(self) -> None:
        """Cancel any in-flight coalesced headless pane preview task symmetrically on suspend/close."""
        self._headless_preview_dirty = False
        task, self._headless_preview_task = self._headless_preview_task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    def build_pane_metadata(self, host: PaneSessionHost, initial_state: str) -> dict[str, str]:
        """Build sidebar metadata tokens for `initial_state` and any active `wait_target`."""
        from forersi.agent_runtimes.usage.saved_transcript import workgroup_order

        resolved_wait = (
            self._current_wait_target if initial_state in _WAIT_TARGET_PANE_STATES else ""
        )
        pane_metadata = {
            "forersi_group": host.workgroup_name,
            "forersi_group_order": workgroup_order(host.workgroup_name),
            "forersi_member": host.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
            AGENT_WAIT_TARGET_METADATA_KEY: resolved_wait,
        }
        if host.inner_session_name:
            pane_metadata["forersi_inner_session"] = host.inner_session_name
        return pane_metadata

    async def mount_dormant_pane(
        self,
        host: PaneSessionHost,
        workspace_id: str,
        *,
        initial_state: str,
        force_full_text: bool = False,
    ) -> PaneLocation:
        """Create or update `host`'s zero-PTY dormant sidebar pane with deduplicated transcripts.

        Records `_failed_pane_id` whenever a brand-new pane is created so startup rollback can
        evict orphaned panes cleanly.
        """
        from forersi.agent_runtimes.usage.saved_transcript import (
            member_transcript_signature,
            normalize_transcript_model_label,
            sync_dormant_member_pane,
        )

        target_steps = max(0, int(host.desired_pane_tool_calls))
        pane_metadata = self.build_pane_metadata(host, initial_state)
        model_name, effort_name = host.model_selection()
        model_label = normalize_transcript_model_label(model_name, effort_name)
        live_headless = (
            host.headless_active and host.turn_in_progress and initial_state == "running"
        )
        is_viewed = force_full_text or get_pane_activation_manager(
            host.terminal_session_name
        ).is_pane_viewed(host.pane_id)
        existing_ready = bool(
            host.pane_id is not None
            and host.terminal_id is not None
            and (host.dormant or host.headless_active)
        )
        desired_sig: tuple[object, ...] | None = None
        if is_viewed:
            tx_sig = await asyncio.to_thread(
                member_transcript_signature,
                host.workflow_directory,
                host.workgroup_name,
                host.agent_name,
            )
            desired_sig = (tx_sig, model_label, live_headless, target_steps)
            if existing_ready and self._pushed_dormant_signature == desired_sig:
                is_viewed = False

        keep_existing = bool(
            host.pane_id is not None and self._pushed_dormant_signature is not None
        )
        can_skip_pane_ensure = existing_ready and (
            keep_existing or self._pushed_placeholder_live == live_headless
        )
        pane = await sync_dormant_member_pane(
            host.terminal_session_name,
            pane_key=host.pane_key,
            working_directory=host.effective_working_directory(),
            workspace_id=workspace_id,
            label=host.pane_label,
            tokens=pane_metadata,
            session_directory=host.workflow_directory,
            workgroup_name=host.workgroup_name,
            agent_name=host.agent_name,
            model_label=model_label,
            live_headless=live_headless,
            hydrate_full=is_viewed,
            tool_calls=target_steps,
            existing_pane_id=host.pane_id,
            existing_terminal_id=host.terminal_id,
            existing_dormant_ready=can_skip_pane_ensure,
            keep_existing_text=keep_existing,
        )
        if desired_sig is not None:
            self._pushed_dormant_signature = desired_sig
            self._pushed_placeholder_live = False
        elif not keep_existing:
            self._pushed_dormant_signature = None
            self._pushed_placeholder_live = live_headless
        if pane.get("created"):
            self._failed_pane_id = pane["terminal_id"]
            if desired_sig is None:
                self._pushed_dormant_signature = None
                self._pushed_placeholder_live = live_headless
        return pane

    def schedule_headless_preview(self, host: PaneSessionHost) -> None:
        """Queue a coalesced ~2.5 Hz transcript refresh while `host`'s headless pane is viewed."""
        if (
            host.headless_active
            and host.turn_in_progress
            and not host.closed
            and bool(host.workspace_id)
            and get_pane_activation_manager(host.terminal_session_name).is_pane_viewed(host.pane_id)
        ):
            self._headless_preview_dirty = True
            if self._headless_preview_task is None or self._headless_preview_task.done():
                self._headless_preview_task = asyncio.create_task(
                    self._refresh_viewed_headless_pane(host)
                )

    async def _refresh_viewed_headless_pane(self, host: PaneSessionHost) -> None:
        """Stream coalesced live transcript updates into a viewed headless pane (~2.5 Hz)."""
        while self._headless_preview_dirty and not host.closed:
            elapsed = time.monotonic() - self._last_headless_preview_at
            if elapsed < _HEADLESS_PREVIEW_INTERVAL_SECONDS:
                await asyncio.sleep(_HEADLESS_PREVIEW_INTERVAL_SECONDS - elapsed)
            if (
                host.closed
                or not host.headless_active
                or not host.turn_in_progress
                or host.workspace_id is None
                or not get_pane_activation_manager(host.terminal_session_name).is_pane_viewed(
                    host.pane_id
                )
            ):
                self._headless_preview_dirty = False
                return
            self._headless_preview_dirty = False
            self._last_headless_preview_at = time.monotonic()
            with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                pane = await self.mount_dormant_pane(
                    host,
                    host.workspace_id,
                    initial_state=host.current_pane_state,
                )
                host.pane_id, host.terminal_id = pane["pane_id"], pane["terminal_id"]

    async def launch_interactive_pane_shielded(
        self,
        host: PaneSessionHost,
        workspace_id: str,
        command: Sequence[str],
        *,
        initial_state: str,
        is_entry: bool,
        focus_pane: bool,
        ready_timeout_ms: int,
    ) -> dict[str, object]:
        """Ensure pane, start CLI under cancellation shield, optionally focus, and await ready.

        Called by `AgentRuntime.open_runtime` and `attach_live_pane_runtime` while holding
        `lifecycle`. Shielding pane creation + `agent.start` ensures `host.pane_id`,
        `host.terminal_id`, and `_failed_pane_id` are bound atomically before rollback runs if
        the outer task is cancelled mid-launch.

        Launch flow:
            shield(ensure_terminal_pane --> start_terminal_agent --> bind pane/terminal IDs)
              +-- CancelledError --> await claim completion --> mark live --> re-raise
              --> [if focus_pane] focus_terminal_agent
              --> wait_terminal_agent(until_ready=True) --> verify harness/terminal ownership
        """
        claim = asyncio.create_task(
            self._claim_and_start_pane(
                host,
                workspace_id,
                command,
                initial_state=initial_state,
                is_entry=is_entry,
            )
        )
        try:
            pane = await asyncio.shield(claim)
        except asyncio.CancelledError as cancellation:
            try:
                await claim
            except Exception as error:
                raise cancellation from error
            host.dormant = False
            host.headless_active = False
            raise
        if focus_pane:
            await focus_terminal_agent(host.terminal_session_name, target=pane["terminal_id"])
        return await self._wait_for_terminal_ready(
            host,
            pane,
            is_entry=is_entry,
            ready_timeout_ms=ready_timeout_ms,
        )

    async def _claim_and_start_pane(
        self,
        host: PaneSessionHost,
        workspace_id: str,
        command: Sequence[str],
        *,
        initial_state: str,
        is_entry: bool,
    ) -> PaneLocation:
        """Create/reuse the keyed pane, spawn `command`, bind IDs, and tag workspace entry."""
        pane_metadata = self.build_pane_metadata(host, initial_state)

        def _prepare_pane_launch() -> dict[str, str | None]:
            env: dict[str, str | None] = {
                CONTEXT_SCOPE_ROOT_ENV: str(host.context_scope_root),
                **host.launch_environment(),
            }
            host.ensure_agent_working_directory()
            return env

        pane_environment = await asyncio.to_thread(_prepare_pane_launch)
        pane = await ensure_terminal_pane(
            host.terminal_session_name,
            key=host.pane_key,
            working_directory=host.effective_working_directory(),
            workspace_id=workspace_id,
            command=command,
            label=host.pane_label,
            tokens=pane_metadata,
            environment=pane_environment,
        )
        if pane.get("created"):
            self._failed_pane_id = pane["terminal_id"]
        target = pane["terminal_id"]
        await start_terminal_agent(
            host.terminal_session_name,
            name=target,
            kind=host.harness_name,
            pane_id=pane["pane_id"],
            command=command,
        )
        host.pane_id, host.terminal_id = pane["pane_id"], target
        host.dormant = False
        host.headless_active = False
        self.clear_dormant_cache()
        if is_entry and host.inner_session_name is None:
            await report_terminal_metadata(
                host.terminal_session_name,
                "workspace",
                pane["workspace_id"],
                {"forersi_entry": target},
            )
        return pane

    async def _wait_for_terminal_ready(
        self,
        host: PaneSessionHost,
        pane: PaneLocation,
        *,
        is_entry: bool,
        ready_timeout_ms: int,
    ) -> dict[str, object]:
        """Wait for the terminal server to confirm the native CLI in `pane` is interactive-ready."""
        target = pane["terminal_id"]
        is_root_entry = is_entry and host.inner_session_name is None
        res = await wait_terminal_agent(
            host.terminal_session_name,
            target=target,
            until_ready=True,
            timeout_ms=None if is_root_entry else ready_timeout_ms,
        )
        raw_agent = res.get("agent")
        agent: dict[str, object] = dict(raw_agent) if isinstance(raw_agent, Mapping) else {}
        if (agent.get("terminal_id"), agent.get("name"), agent.get("agent")) != (
            target,
            target,
            host.harness_name,
        ):
            raise RuntimeError(f"{host.harness_name} no longer owns pane {pane['pane_id']}.")
        return agent

    async def publish_state(
        self,
        host: PaneSessionHost,
        state: str,
        *,
        tool_calls: int | None = None,
        wait_target: str | None = None,
    ) -> bool:
        """Publish `state` and `wait_target` to the sidebar pane; return whether `state` is quiescent."""
        async with self._state_lock:
            host.current_pane_state = state
            if tool_calls is not None:
                host.desired_pane_tool_calls = max(0, int(tool_calls))
            resolved_wait = (wait_target or "").strip() if state in _WAIT_TARGET_PANE_STATES else ""
            self._current_wait_target = resolved_wait
            is_quiescent = state in _QUIESCENT_PANE_STATES
            if is_quiescent:
                host.turn_in_progress = False
            if host.pane_id is None:
                return False
            try:
                await report_terminal_metadata(
                    host.terminal_session_name,
                    "pane",
                    host.pane_id,
                    {
                        AGENT_STATE_METADATA_KEY: state,
                        AGENT_WAIT_TARGET_METADATA_KEY: resolved_wait,
                    },
                )
            except (OSError, subprocess.CalledProcessError) as error:
                logger.warning(
                    "Could not publish {} state {} to pane {}: {}",
                    host.agent_name,
                    state,
                    host.pane_id,
                    error,
                )
        return is_quiescent

    async def get_live_agent(self, host: PaneSessionHost) -> dict[str, object] | None:
        """Return the live terminal agent descriptor in O(1) if `host.terminal_id` owns its pane."""
        if host.terminal_id is None or host.dormant or host.headless_active:
            return None
        agent = await get_terminal_agent(host.terminal_session_name, target=host.terminal_id)
        if (
            agent is not None
            and agent.get("terminal_id") == host.terminal_id == agent.get("name")
            and agent.get("agent") == host.harness_name
        ):
            return agent
        return None

    async def stop_live_agent(
        self,
        host: PaneSessionHost,
        *,
        exit_keys: Sequence[str],
        fast: bool = False,
    ) -> None:
        """Send `exit_keys` to `host`'s live PTY CLI and remove the pane if `fast=True` times out."""
        agent = await self.get_live_agent(host)
        if agent is None:
            return
        target = str(agent["terminal_id"])
        await send_terminal_agent_keys(
            host.terminal_session_name,
            target=target,
            keys=exit_keys,
        )
        timeout_ms = 1_500 if fast else 30_000
        try:
            await wait_terminal_agent(
                host.terminal_session_name,
                target=target,
                until_stopped=True,
                timeout_ms=timeout_ms,
            )
        except subprocess.CalledProcessError:
            if not fast:
                raise
            with suppress(subprocess.CalledProcessError):
                await remove_terminal_pane(
                    host.terminal_session_name,
                    key=host.pane_key,
                    terminal_id=target,
                )

    async def query_operator_input_unix_ms(self, host: PaneSessionHost) -> int | None:
        """Return the latest real human PTY/editor input epoch timestamp (`ms`) on `host`'s pane."""
        if host.closed or host.dormant or host.headless_active or host.pane_id is None:
            return None
        with suppress(OSError, RuntimeError, ValueError):
            pane = await get_terminal_pane(host.terminal_session_name, pane_id=host.pane_id)
            raw_ms = pane.get("last_input_unix_ms") if pane is not None else None
            if isinstance(raw_ms, int) and not isinstance(raw_ms, bool) and raw_ms > 0:
                return raw_ms
        return None

    async def remove_failed_pane(self, host: PaneSessionHost) -> None:
        """Remove any newly created terminal pane left behind by an aborted startup attempt."""
        if self._failed_pane_id is not None:
            await remove_terminal_pane(
                host.terminal_session_name,
                key=host.pane_key,
                terminal_id=self._failed_pane_id,
            )
            self._failed_pane_id = None
