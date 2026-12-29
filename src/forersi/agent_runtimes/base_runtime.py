# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base lifecycle state machine, lock invariants, and 4-harness adapter contract for agent runtimes."""

import asyncio
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from pathlib import Path
from typing import ClassVar

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    SessionApiKeyEntry,
    SessionAuthMode,
    describe_session_auth,
    resolve_member_session_oauth_profile_id,
    select_member_session_api_key,
    session_key_launch_overrides,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    CacheGapSample,
    EndpointCacheSamplePool,
    VendorCacheProfile,
    calibrate_effective_cache_horizon,
)
from forersi.agent_runtimes.lifecycle.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.lifecycle.credential_lifecycle import (
    prepare_member_oauth_lease_and_quotas,
    reload_member_mid_turn_credentials,
    resolve_member_credential_stamp,
    resolve_member_vendor_cache_profile,
)
from forersi.agent_runtimes.lifecycle.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.lifecycle.pane_session import MemberPaneSession
from forersi.agent_runtimes.lifecycle.turn_settling import (
    settle_lingering_completed_turn as run_lingering_turn_settler,
)
from forersi.agent_runtimes.pane_state import (
    PAUSED_PANE_STATES,
    PRESERVED_PAUSE_MEMBER_STATES,
    TERMINAL_PANE_STATES,
    InboxMessage,
    MessageDeliveryMode,
    member_pane_key,
)
from forersi.agent_runtimes.tools.tool_mcp import (
    AgentTool,
    ToolMcpHost,
    create_tool_mcp,
)
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.sessions.location import materialize_isolated_session_cwd_if_needed
from forersi.utils.paths import prune_covered_directories
from forersi.utils.terminal import (
    focus_terminal_agent,
    remove_terminal_pane,
    report_terminal_metadata,
    terminal_executable,
)

_MIN_HEADLESS_DAEMON_KEEPALIVE_SECONDS = 15.0
_MAX_HEADLESS_DAEMON_KEEPALIVE_SECONDS = 1_800.0
_STANDBY_ENTRY_PANE_STATES: frozenset[str] = frozenset(
    {*PAUSED_PANE_STATES, *PRESERVED_PAUSE_MEMBER_STATES}
)
_HIBERNATABLE_PANE_STATES: frozenset[str] = frozenset(
    {"waiting", "sleeping", *PAUSED_PANE_STATES, *TERMINAL_PANE_STATES}
)

__all__ = [
    "AgentRuntime",
]


class AgentRuntime(ABC):
    """Manage one workflow member's native CLI lifecycle, MCP endpoint, and activation state.

    Owned by `BaseAgent` and coordinated during startup/shutdown by `AgentScheduler` and
    `Workgroup`. Construction binds configuration, identity, and an in-memory `MCPServer`
    without spawning processes; `start()` acquires live execution resources, and `close()`
    releases the pane and tool route while preserving saved conversation transcripts on disk.
    `close()` is final: a closed runtime never starts or reconnects again.

    Lock ordering invariants:
        `self.lifecycle` -> `self.message_lock` (never acquired in reverse order)
        `self.preempt_lock` is strictly independent of `lifecycle` and `message_lock`
    """

    harness_name: ClassVar[str]
    supports_ephemeral_subagent: ClassVar[bool] = False
    supports_ephemeral_budget: ClassVar[bool] = False
    TERMINAL_READY_TIMEOUT_MS: ClassVar[int] = 90_000
    PANE_EXIT_KEYS: ClassVar[tuple[str, ...]] = ("ctrl+c", "ctrl+c")
    launched_profile_stamp: tuple[str, int, int, str] | None = None
    profile_reload_pending: bool = False
    turn_in_progress: bool = False
    pending_delivery: MessageDeliveryMode | None = None

    def __init__(
        self,
        agent_config: AgentConfig,
        workflow_directory: Path,
        *,
        workgroup_name: str,
        agent_name: str,
        tool_mcp_host: ToolMcpHost,
        tools: Sequence[AgentTool] = (),
        extra_directories: Sequence[Path] = (),
        agent_working_directory: Path | None = None,
        context_scope_root: Path | None = None,
    ) -> None:
        """Bind member identity, MCP tool definitions, and storage paths without starting processes.

        Called by `create_agent_runtime` during `BaseAgent` initialization. Initializes independent
        locks for lifecycle transitions (`lifecycle`), serialized prompt dispatch (`message_lock`),
        and out-of-band preemption/kick (`preempt_lock`).
        """
        self.workgroup_name = workgroup_name
        self.agent_name = agent_name
        self.inner_session_name: str | None = None
        self.pane_key = member_pane_key(workgroup_name, agent_name)
        self.pane_label = f"{workgroup_name}/{agent_name}"
        self.terminal_session_name = workflow_directory.name
        # Native session pickers list conversations across workflows; prefix with session and workgroup.
        self.session_display_name = f"{workflow_directory.name}/{workgroup_name}/{agent_name}"
        self.workflow_directory = workflow_directory
        self.agent_working_directory = (
            (agent_working_directory or Path.cwd()).expanduser().resolve()
        )
        self.context_scope_root = (
            (context_scope_root or self.agent_working_directory).expanduser().resolve()
        )
        self.extra_directories: tuple[Path, ...] = tuple(
            dict.fromkeys(Path(directory).expanduser().resolve() for directory in extra_directories)
        )
        self.skill_directories: tuple[Path, ...] = ()
        self.terminal_id: str | None = None
        self.agent_config = agent_config
        self.live_model_selection: tuple[str, str | None] | None = None
        self.on_model_selection_changed: Callable[[], None] | None = None
        self.on_auth_required_changed: Callable[[bool], None] | None = None
        self.on_entry_pane_activated: Callable[[], None] | None = None
        self.ephemeral_subagent_count: Callable[[], int] | None = None
        self.tool_mcp_host = tool_mcp_host
        self.tools = tuple(tools)
        self.tool_mcp = create_tool_mcp(self.tools)
        self.harness_directory = self.harness_dir(workflow_directory)
        self.pane_id: str | None = None
        self.workspace_id: str | None = None
        self.is_entry_pane = False
        self.operator_chat_owned = False
        self.system_prompt_text: str | None = None
        self.message_lock = asyncio.Lock()
        self.lifecycle = asyncio.Lock()
        self.preempt_lock = asyncio.Lock()
        self.failure: str | None = None
        self.queue: deque[str] = deque()
        self.steers: deque[InboxMessage] = deque()
        self.pending_delivery: MessageDeliveryMode | None = None
        self.last_prompt_accepted = True
        self.closed = False
        self.dormant = False
        self.headless_active = False
        self.turn_in_progress = False
        self.current_pane_state = "ready"
        self.desired_pane_tool_calls = 0
        self.step_completed = False
        self.step_completed_at: float | None = None
        self.last_stream_activity_at = 0.0
        self.last_assistant_activity_at = 0.0
        self.step_completed_event = asyncio.Event()
        self._pane = MemberPaneSession()
        self._launched_session_key_entry: SessionApiKeyEntry | None = (
            self.resolve_member_api_key_entry()
        )
        self.launched_profile_stamp: tuple[str, int, int, str] | None = (
            self.current_credential_stamp()
        )
        self.config_restart_pending = False
        self.profile_reload_pending = False
        self.pending_missing_session_briefing_reason: str | None = None
        self._cache_sample_pool: EndpointCacheSamplePool = EndpointCacheSamplePool()
        self._headless_keepalive_task: asyncio.Task[None] | None = None

    def bind_cache_sample_pool(self, pool: EndpointCacheSamplePool) -> None:
        """Bind this runtime to the shared session-wide `EndpointCacheSamplePool`."""
        self._cache_sample_pool = pool

    def consume_missing_session_briefing_reason(self) -> str | None:
        """Pop and return any proactive missing-conversation rotation reason queued for Turn 1."""
        reason, self.pending_missing_session_briefing_reason = (
            self.pending_missing_session_briefing_reason,
            None,
        )
        return reason

    def bind_terminal_scope(
        self,
        *,
        terminal_session_name: str,
        inner_session_name: str | None = None,
    ) -> None:
        """Scope this runtime's terminal server target and inner-session sidebar key/label."""
        self.terminal_session_name = terminal_session_name
        self.inner_session_name = inner_session_name
        base_key = member_pane_key(self.workgroup_name, self.agent_name)
        if inner_session_name:
            self.pane_key = f"forersi.inner.{inner_session_name}.{base_key}"
            self.pane_label = f"{inner_session_name}:{self.workgroup_name}/{self.agent_name}"
            self.session_display_name = (
                f"{terminal_session_name}/{inner_session_name}/"
                f"{self.workgroup_name}/{self.agent_name}"
            )
        else:
            self.pane_key = base_key
            self.pane_label = f"{self.workgroup_name}/{self.agent_name}"
            self.session_display_name = (
                f"{terminal_session_name}/{self.workgroup_name}/{self.agent_name}"
            )

    # -------------------------------------------------------------------------
    # Core workflow lifecycle (startup, turn activation, hibernation, teardown)
    # -------------------------------------------------------------------------

    async def start(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        is_entry: bool = False,
        focus_pane: bool | None = None,
        dormant: bool = False,
        system_prompt: str | None = None,
    ) -> None:
        """Open this member's native conversation, launch its pane, and wait until dispatch-ready.

        Called by `AgentScheduler.create_agent` once a role/model slot is granted. Serialized by
        `self.lifecycle`; refuses to run after `close()`.
        """
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot start again.")
            await self.open_runtime(
                workspace_id,
                initial_state=initial_state,
                is_entry=is_entry,
                focus_pane=focus_pane,
                dormant=dormant,
                system_prompt=system_prompt,
            )

    async def open_runtime(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        is_entry: bool,
        focus_pane: bool | None,
        dormant: bool = False,
        system_prompt: str | None,
    ) -> None:
        """Acquire the MCP route, native conversation, and pane while `self.lifecycle` is held.

        Called by `start()` and `reconnect()`. If any stage raises or is cancelled,
        `_rollback_failed_start` tears down protocol connections, newly created panes, and
        published MCP routes before re-raising.

        Startup sequence:
            remove_failed_pane
                +-- headless_only | dormant | !is_entry --> publish MCP + prepare_dormant_identity
                |                                           + mount_dormant_pane
                +-- interactive start                   --> ensure_installed --> publish MCP
                                                            --> open_conversation() --> build_launch_command
                                                            --> launch_interactive_pane_shielded
                                                            --> wait_for_dispatch_ready
                    (on any BaseException --> _rollback_failed_start --> re-raise)
        """
        if self.terminal_id is not None and not self.dormant:
            raise RuntimeError("This runtime already controls a terminal.")
        headless_only = not workspace_id
        self.workspace_id = workspace_id
        self.is_entry_pane = False if headless_only else is_entry
        self.current_pane_state = initial_state
        if system_prompt is not None:
            self.system_prompt_text = system_prompt

        # Stage 1: Clean up any pane left by an aborted start and mount dormant/non-entry/headless members.
        await self._pane.remove_failed_pane(self)
        if headless_only or dormant or not self.is_entry_pane:
            try:
                await self._prepare_oauth_lease_and_quotas()
                await self.tool_mcp_host.publish(
                    self.tool_mcp,
                    address_file=self.get_agent_file_path(".mcp-url"),
                )
                self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
                if headless_only:
                    self.pane_id = None
                    self.terminal_id = None
                else:
                    pane = await self._pane.mount_dormant_pane(
                        self, workspace_id, initial_state=initial_state
                    )
                    self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                    if self.is_entry_pane and self.inner_session_name is None:
                        await report_terminal_metadata(
                            self.terminal_session_name,
                            "workspace",
                            pane["workspace_id"],
                            {"forersi_entry": pane["terminal_id"]},
                        )
                    get_pane_activation_manager(self.terminal_session_name).register(self)
                self.dormant = True
                self.headless_active = False
                self._pane.clear_failed_pane_id()
                self.acknowledge_profile_reload()
                return
            except BaseException:
                await self._rollback_failed_start()
                raise

        executable = await self.ensure_installed()
        try:
            # Stage 2: Publish member MCP tools and initialize or resume its native conversation.
            await self._prepare_oauth_lease_and_quotas()
            await self.tool_mcp_host.publish(
                self.tool_mcp,
                address_file=self.get_agent_file_path(".mcp-url"),
            )
            self.ensure_agent_working_directory()
            await self.open_conversation()

            # Stage 3: Build replayable launch command, claim PTY pane under cancellation shield,
            # focus root entry pane so trust dialogs are visible, and await CLI + dispatch readiness.
            command = self.build_launch_command(
                executable, system_prompt=self.effective_system_prompt()
            )
            is_root_entry = is_entry and self.inner_session_name is None
            should_focus = focus_pane if focus_pane is not None else is_root_entry
            agent = await self._pane.launch_interactive_pane_shielded(
                self,
                workspace_id,
                command,
                initial_state=initial_state,
                is_entry=is_entry,
                focus_pane=should_focus,
                ready_timeout_ms=self.TERMINAL_READY_TIMEOUT_MS,
            )
            await self.wait_for_dispatch_ready(agent)
            self.dormant = False
            self.headless_active = False
            self._pane.clear_failed_pane_id()
            self.acknowledge_profile_reload()
            get_pane_activation_manager(self.terminal_session_name).register(self)
        except BaseException:
            await self._rollback_failed_start()
            raise

    def has_live_pane_process(self) -> bool:
        """Return whether an interactive PTY/CLI process is currently attached to `self.pane_id`."""
        return self.terminal_id is not None and not self.dormant and not self.headless_active

    def has_live_headless_process(self) -> bool:
        """Single-turn backends have no persistent daemon between requests."""
        return False

    def can_reuse_headless_turn(self) -> bool:
        """Keep a live daemon for immediate work only while spare permits remain."""
        if (
            not self.has_live_headless_process()
            or not self.headless_active
            or self.closed
            or self.turn_active
            or self.lifecycle.locked()
            or self.config_restart_pending
            or self.profile_reload_pending
        ):
            return False
        manager = get_pane_activation_manager(self.terminal_session_name)
        return (
            self in manager.headless_permit_holders and not manager.headless_turn_semaphore.locked()
        )

    async def ensure_turn_ready(self) -> None:
        """Wake a dormant member and hold a headless or PTY permit before dispatching a prompt."""
        manager = get_pane_activation_manager(self.terminal_session_name)
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot execute a turn.")
            self._cancel_headless_keepalive_timer()
            self.turn_in_progress = True
            try:
                if not self.dormant:
                    if self.headless_active:
                        if (
                            self.config_restart_pending
                            or self.profile_reload_pending
                            or not self.has_live_headless_process()
                        ):
                            await self.suspend_to_dormant_pane()
                        else:
                            if not self.is_entry_pane:
                                await manager.acquire_headless_turn_permit(self)
                            return
                    else:
                        if not self.is_entry_pane and self.has_live_pane_process():
                            await manager.acquire_turn_permit(self)
                        return
                if self.workspace_id is None:
                    raise RuntimeError("Start the runtime before dispatching a workflow turn.")
                await self._prepare_oauth_lease_and_quotas()
                self.ensure_agent_working_directory()
                if not self.is_entry_pane:
                    await manager.acquire_headless_turn_permit(self)
                    try:
                        if await self.open_headless_turn():
                            self.dormant = False
                            self.headless_active = True
                            if self.workspace_id and manager.is_pane_viewed(self.pane_id):
                                with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                                    pane = await self._pane.mount_dormant_pane(
                                        self,
                                        self.workspace_id,
                                        initial_state=self.current_pane_state,
                                    )
                                    self.pane_id, self.terminal_id = (
                                        pane["pane_id"],
                                        pane["terminal_id"],
                                    )
                            return
                    except BaseException:
                        manager.release_turn_permit(self)
                        raise
                    manager.release_turn_permit(self)
                if not self.workspace_id:
                    raise RuntimeError(
                        f"{self.harness_name!r} does not support headless execution without a terminal workspace."
                    )
                if not self.is_entry_pane:
                    await manager.acquire_turn_permit(self)
                try:
                    await self.attach_live_pane_runtime()
                except BaseException:
                    manager.release_turn_permit(self)
                    raise
            except BaseException:
                self.turn_in_progress = False
                raise

    async def attach_live_pane_runtime(self) -> None:
        """Attach the native interactive CLI in place onto `self.pane_key` while holding `lifecycle`."""
        if self.workspace_id is None:
            raise RuntimeError("Workspace identity is missing for pane activation.")
        if self.headless_active:
            self._pane.cancel_headless_preview()
            await self.release_headless_for_pane_attach()
        executable = await self.ensure_installed()
        prior_pane_state = self.current_pane_state
        promoted_entry = self.is_entry_pane and prior_pane_state in _STANDBY_ENTRY_PANE_STATES
        try:
            await self._prepare_oauth_lease_and_quotas()
            self.ensure_agent_working_directory()
            await self.open_conversation()
            command = self.build_launch_command(
                executable, system_prompt=self.effective_system_prompt()
            )
            if promoted_entry:
                self.current_pane_state = "ready"
            agent = await self._pane.launch_interactive_pane_shielded(
                self,
                self.workspace_id,
                command,
                initial_state=self.current_pane_state,
                is_entry=self.is_entry_pane,
                focus_pane=False,
                ready_timeout_ms=self.TERMINAL_READY_TIMEOUT_MS,
            )
            await self.wait_for_dispatch_ready(agent)
        except BaseException:
            if promoted_entry:
                self.current_pane_state = prior_pane_state
            try:
                await self.suspend_to_dormant_pane()
            except Exception as cleanup_error:
                logger.opt(exception=cleanup_error).warning(
                    "Could not fully suspend {} after a failed pane attach: {}",
                    self.agent_name,
                    cleanup_error,
                )
            raise
        self._pane.clear_failed_pane_id()
        self.acknowledge_profile_reload()
        if promoted_entry and self.on_entry_pane_activated is not None:
            self.on_entry_pane_activated()
        get_pane_activation_manager(self.terminal_session_name).register(self)

    async def rebind_live_entry_pane(self, *, focus: bool = False) -> None:
        """Re-open a fresh native conversation in place on `self.pane_key` without stealing focus.

        Called by `reset_conversation` and `discard_unsettled_conversation` while holding
        `self.lifecycle` after rotating the prior session for an active `is_entry_pane` member.
        """
        if self.closed or not self.workspace_id or not self.is_entry_pane:
            return
        await self.attach_live_pane_runtime()
        if focus and self.terminal_id is not None:
            await focus_terminal_agent(self.terminal_session_name, target=self.terminal_id)

    async def activate_for_viewer(self) -> None:
        """Wake the entry Coordinator CLI on focus, or refresh a background member's transcript pane."""
        if self.closed or not self.workspace_id:
            return
        if self.has_live_pane_process():
            if self.is_entry_pane:
                self.sync_profile_reload_if_needed()
                if self.profile_reload_pending and not self.turn_active:
                    await self.reconnect(initial_state=self.current_pane_state)
            return
        async with self.lifecycle:
            if self.closed or self.workspace_id is None or self.has_live_pane_process():
                return
            if not self.is_entry_pane:
                pane = await self._pane.mount_dormant_pane(
                    self,
                    self.workspace_id,
                    initial_state=self.current_pane_state,
                    force_full_text=True,
                )
                self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                get_pane_activation_manager(self.terminal_session_name).register(self)
                return
            if (
                self.has_pending_credential_reload()
                and (self.has_saved_conversation() or bool(self.conversation_files()))
                and not await asyncio.to_thread(self.has_substantive_conversation_work)
            ):
                async with self.message_lock:
                    await self._prepare_for_conversation_reset()
                    await self.purge_unsettled_conversation_files()
                    self.last_prompt_accepted = False
                    self._pane.clear_dormant_cache()
            await self.attach_live_pane_runtime()

    async def suspend_if_idle(self) -> None:
        """Release turn permits and either retain warm 0-PTY sticky daemons or hibernate to dormant."""
        if (
            self.closed
            or not self.workspace_id
            or self.is_entry_pane
            or self.dormant
            or self.turn_in_progress
            or self.lifecycle.locked()
            or self.message_lock.locked()
        ):
            return
        async with self.lifecycle, self.message_lock:
            if (
                self.closed
                or not self.workspace_id
                or self.is_entry_pane
                or self.dormant
                or self.turn_in_progress
                or self.current_pane_state not in _HIBERNATABLE_PANE_STATES
            ):
                return
            manager = get_pane_activation_manager(self.terminal_session_name)
            if (
                self.headless_active
                and self.has_live_headless_process()
                and self.current_pane_state in ("waiting", "sleeping")
                and not self.config_restart_pending
                and not self.profile_reload_pending
            ):
                manager.release_turn_permit(self)
                if not manager.headless_turn_semaphore.locked():
                    if self.workspace_id:
                        pane = await self._pane.mount_dormant_pane(
                            self,
                            self.workspace_id,
                            initial_state=self.current_pane_state,
                        )
                        self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                        manager.register(self)
                    self._cancel_headless_keepalive_timer()
                    cache_profile = self.vendor_cache_profile()
                    horizon_s = calibrate_effective_cache_horizon(
                        cache_profile,
                        self.cache_gap_samples(profile=cache_profile),
                    ).effective_horizon_seconds
                    keepalive_s = max(
                        _MIN_HEADLESS_DAEMON_KEEPALIVE_SECONDS,
                        min(_MAX_HEADLESS_DAEMON_KEEPALIVE_SECONDS, horizon_s),
                    )
                    self._headless_keepalive_task = asyncio.create_task(
                        self._reap_expired_headless_daemon(keepalive_s)
                    )
                    return
            await self.suspend_to_dormant_pane()

    async def suspend_to_dormant_pane(self) -> None:
        """Suspend this member in place to zero-PTY dormant mode while holding `lifecycle`."""
        self._cancel_headless_keepalive_timer()
        self._pane.cancel_headless_preview()
        manager = get_pane_activation_manager(self.terminal_session_name)
        try:
            if self.workspace_id:
                if self.headless_active:
                    try:
                        await self.stop_agent_runtime(fast=True)
                    finally:
                        self.dormant = True
                        self.headless_active = False
                        pane = await self._pane.mount_dormant_pane(
                            self,
                            self.workspace_id,
                            initial_state=self.current_pane_state,
                        )
                        self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                else:
                    try:
                        pane = await self._pane.mount_dormant_pane(
                            self,
                            self.workspace_id,
                            initial_state=self.current_pane_state,
                        )
                        self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                        self.dormant = True
                    finally:
                        self.headless_active = False
                        await self.stop_agent_runtime(fast=True)
                manager.register(self)
            else:
                self.headless_active = False
                await self.stop_agent_runtime(fast=True)
        finally:
            self.dormant = True
            self.headless_active = False
            manager.release_turn_permit(self)

    async def is_healthy(self) -> bool:
        """Return whether this member's terminal pane and control transport are still live."""
        if self.closed:
            return False
        if self.dormant:
            return self.pane_id is not None or self.workspace_id == ""
        self.sync_profile_reload_if_needed()
        if self.profile_reload_pending and not self.turn_active:
            return False
        if self.headless_active:
            return self.pane_id is not None or self.workspace_id == ""
        try:
            return await self.get_agent() is not None
        except (OSError, subprocess.CalledProcessError, ValueError):
            return False

    async def reconnect(self, *, initial_state: str) -> bool:
        """Restart a disconnected member runtime in place from a saved conversation or unaccepted prompt.

        Called by `BaseAgent` during transient network/process recovery. Teardown and reopen run
        under one `self.lifecycle` acquisition, so a concurrent `close()` either waits for the
        restart and tears it down, or wins first and makes this call raise.

        Restart flow:
            lifecycle --> closed? raise --> no workspace or retryable prompt/session? return False
                      --> [message_lock] suspend_to_dormant_pane or _release_runtime(fast=True)
                      --> attach_live_pane_runtime or open_runtime(...) --> True
        """
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot reconnect.")
            allow_fresh_profile_reload = self.profile_reload_pending and not self.turn_active
            if self.workspace_id is None or (
                not allow_fresh_profile_reload
                and self.last_prompt_accepted
                and not self.has_saved_conversation()
            ):
                return False
            was_dormant = self.dormant
            target_dormant = (not self.is_entry_pane) or was_dormant
            if self.pane_id is not None:
                self.current_pane_state = initial_state
                await self.tool_mcp_host.publish(
                    self.tool_mcp,
                    address_file=self.get_agent_file_path(".mcp-url"),
                )
                async with self.message_lock:
                    await self.suspend_to_dormant_pane()
                if target_dormant:
                    self.prepare_dormant_identity(system_prompt=self.effective_system_prompt())
                    self.acknowledge_profile_reload()
                else:
                    await self.attach_live_pane_runtime()
                return True
            async with self.message_lock:
                await self._release_runtime(fast=True)
            await self.open_runtime(
                self.workspace_id,
                initial_state=initial_state,
                is_entry=self.is_entry_pane,
                focus_pane=False,
                system_prompt=self.system_prompt_text,
                dormant=target_dormant,
            )
            return True

    async def close(
        self,
        *,
        fast: bool = False,
        preserve_retired_pane: bool = False,
    ) -> None:
        """Stop the running agent process and unpublish its MCP route while keeping saved transcripts.

        Called by `BaseAgent.close` during workgroup teardown or session shutdown (`fast=True`).
        Acquires `self.lifecycle` then `self.message_lock` and latches `self.closed` permanently.
        """
        async with self.lifecycle, self.message_lock:
            self.closed = True
            await self._release_runtime(
                fast=fast,
                preserve_retired_pane=preserve_retired_pane,
            )

    # -------------------------------------------------------------------------
    # Conversation rotation, out-of-band preemption, and kick teardown
    # -------------------------------------------------------------------------

    async def discard_unsettled_conversation(self, *, rebind_entry_pane: bool = True) -> bool:
        """Stop active CLI processes and purge a zero-progress Turn-1 stub without archiving.

        When `rebind_entry_pane=True` (the default) and this runtime was an active interactive
        entry pane, reattaches the live entry pane on the active target credentials immediately.
        """
        if self.closed:
            return False
        async with self.lifecycle:
            was_live_entry = self._is_live_entry_pane()
            async with self.message_lock:
                await self._prepare_for_conversation_reset()
                purged = await self.purge_unsettled_conversation_files()
                self.last_prompt_accepted = False
                self.pending_missing_session_briefing_reason = None
                self._pane.clear_dormant_cache()
                if self.workspace_id is not None and (purged or not self.dormant):
                    await self.suspend_to_dormant_pane()
            if rebind_entry_pane and was_live_entry:
                await self.rebind_live_entry_pane(focus=False)
            return purged

    async def reset_conversation(self) -> bool:
        """Archive the active native conversation so the next turn starts from clean zero context.

        Rotation flow:
            hold `self.lifecycle` --> check `was_live_entry` --> hold `self.message_lock`
                --> `_prepare_for_conversation_reset()` --> `archive_active_conversation()`
                --> suspend non-dormant pane --> rebind live entry pane without stealing focus
        """
        async with self.lifecycle:
            was_live_entry = self._is_live_entry_pane()
            async with self.message_lock:
                await self._prepare_for_conversation_reset()
                archived = await self.archive_active_conversation()
                if self.workspace_id is not None and (archived or not self.dormant):
                    await self.suspend_to_dormant_pane()
            if was_live_entry and archived:
                await self.rebind_live_entry_pane(focus=False)
            return archived

    async def preempt_and_steer(
        self,
        message: str,
        *,
        sender: str = "workflow",
    ) -> bool:
        """Preempt any active mid-turn stream or tool execution and inject `message` in place.

        Preserves the active native session/thread/conversation ID so the running `wait_for_settle()`
        absorbs the mid-turn interruption and continues waiting for the steered continuation turn.
        """
        await self.send_message(message, mode="steer", sender=sender)
        return True

    async def kick_and_archive_conversation(self) -> bool:
        """Kill any in-flight CLI process tree out-of-band and archive its native conversation.

        Operates under `self.preempt_lock` without waiting for `wait_for_settle()` or
        `foreground_turn_lock`, moving the active record into `.history-*` / `archive-*.jsonl` so
        token/USD billing stays lossless while Turn 1 opens a fresh native conversation UUID.
        """
        return await self.reset_conversation()

    async def finalize_kicked_pane_and_permits(self) -> None:
        """Release turn permits, clear buffered prompts/steers, and refresh the dormant pane view."""
        self._cancel_headless_keepalive_timer()
        self._pane.cancel_headless_preview()
        manager = get_pane_activation_manager(self.terminal_session_name)
        try:
            self.queue.clear()
            self.clear_steers()
            self.pending_delivery = None
            self.turn_in_progress = False
            self.live_model_selection = None
            self.reset_step_completion()
            if not self.is_entry_pane:
                self.dormant = True
                self.headless_active = False
            if self.workspace_id and not self.is_entry_pane and not self.closed:
                with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                    pane = await self._pane.mount_dormant_pane(
                        self,
                        self.workspace_id,
                        initial_state=self.current_pane_state,
                    )
                    self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                    manager.register(self)
        finally:
            if not self.is_entry_pane:
                self.dormant = True
                self.headless_active = False
            manager.release_turn_permit(self)

    def has_substantive_conversation_work(self) -> bool:
        """Return `True` when this member's saved or active transcripts contain real model/tool work."""
        from forersi.agent_runtimes.usage.saved_transcript import has_substantive_saved_member_work

        return has_substantive_saved_member_work(
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            extra_files=self.conversation_files(),
        )

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether `cls` owns any active, stashed, or archived conversation for this member."""
        _ = workflow_directory, workgroup_name, agent_name
        return False

    @classmethod
    def saved_member_mtime(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> float:
        """Return the latest filesystem modification timestamp across this member's harness entries."""
        base = cls.member_file_path(workflow_directory, workgroup_name, agent_name)
        parent = base.parent
        try:
            if not parent.is_dir():
                return 0.0
            entries = list(parent.iterdir())
        except OSError:
            return 0.0
        latest = 0.0
        prefix = base.name
        for entry in entries:
            if entry.name == prefix or entry.name.startswith(f"{prefix}."):
                try:
                    latest = max(latest, entry.stat().st_mtime)
                    if entry.is_dir():
                        for child in entry.iterdir():
                            latest = max(latest, child.stat().st_mtime)
                except OSError:
                    continue
        return latest

    def has_saved_conversation(self) -> bool:
        """Return whether this member currently has an active persisted conversation to resume."""
        return self.has_saved_member(self.workflow_directory, self.workgroup_name, self.agent_name)

    # -------------------------------------------------------------------------
    # Turn dispatch queues, stream activity, and post-submission settling
    # -------------------------------------------------------------------------

    async def wait_for_operator_turn(self) -> None:
        """Wait for any human-submitted turn to settle before arming the next workflow step.

        Called by `BaseAgent.send_message` prior to mutating `step_tool_calls`.
        """
        if self.current_pane_state not in TERMINAL_PANE_STATES:
            await self.ensure_turn_ready()

    @abstractmethod
    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: str = "workflow",
    ) -> None:
        """Deliver `message` to the native conversation via `"queue"` or `"steer"` mode.

        Called by `BaseAgent.send_message` after prepending queued workflow notices. Implementations
        must deliver `message` without clobbering any human draft in the interactive prompt editor.
        """

    @abstractmethod
    async def wait_for_settle(self) -> None:
        """Block until the native conversation finishes processing all submitted workflow inputs.

        Called by `BaseAgent.wait_for_settle`. Implementations must raise `RuntimeError` (or a
        backend subclass) if the turn aborts, disconnects, or stalls on an unattended prompt.
        """
        ...

    def enqueue_prompt(self, message: str, mode: MessageDeliveryMode, sender: str) -> None:
        """Keep the sender with a buffered steer until the native runtime takes it."""
        if mode == "steer":
            self.steers.append({"sender": sender, "message": message})
        else:
            self.queue.append(message)

    @property
    def has_pending_prompt(self) -> bool:
        """Keep notices with their dispatch until the runtime accepts or releases it."""
        return bool(self.queue) or self.pending_delivery is not None

    @property
    def turn_active(self) -> bool:
        """Return whether a workflow or interactive operator turn is currently in flight."""
        return self.turn_in_progress or self.has_pending_prompt

    def is_operator_turn_busy(self) -> bool:
        """Return whether an interactive operator turn or queued workflow dispatch is active."""
        return self.turn_active

    async def latest_operator_input_unix_ms(self) -> int | None:
        """Return the latest real human PTY/editor input epoch timestamp (`ms`) on this pane."""
        return await self._pane.query_operator_input_unix_ms(self)

    @property
    def has_ready_steers(self) -> bool:
        """Dispatch only unclaimed instructions for an unfinished, healthy step."""
        return (
            bool(self.steers)
            and self.pending_delivery != "steer"
            and not self.step_completed
            and self.failure is None
        )

    def begin_prompt(self, mode: MessageDeliveryMode) -> str:
        """Claim one prompt for native delivery, keeping a steer buffered until acknowledged."""
        self.pending_delivery = mode
        return self.queue.popleft() if mode == "queue" else self.steers[0]["message"]

    def accept_prompt(self) -> None:
        """Commit the current handoff without changing ownership of later messages."""
        if self.pending_delivery == "steer":
            self.steers.popleft()
        elif self.pending_delivery == "queue":
            self.last_prompt_accepted = True
        self.pending_delivery = None

    def clear_steers(self) -> None:
        """Release all buffered instructions, including any in transit when a session ends."""
        if self.pending_delivery == "steer":
            self.pending_delivery = None
        self.steers.clear()

    def drain_unconsumed_steers(self) -> list[str]:
        """Transfer remaining instructions in order once the first handoff is resolved."""
        if self.pending_delivery == "steer":
            return []
        pending = [notice["message"] for notice in self.steers]
        self.clear_steers()
        return pending

    def reset_step_completion(self) -> None:
        """Clear post-submission turn-completion tracking at the start of a new workflow prompt."""
        self.step_completed = False
        self.step_completed_at = None
        self.last_stream_activity_at = 0.0
        self.last_assistant_activity_at = 0.0
        self.step_completed_event.clear()

    def record_stream_activity(self, *, assistant_output: bool = False) -> None:
        """Record arrival of a live output or tool-progress event from the native CLI runtime."""
        now = time.monotonic()
        self.last_stream_activity_at = now
        if assistant_output:
            self.last_assistant_activity_at = now
        self._pane.schedule_headless_preview(self)

    def notify_step_completed(self) -> None:
        """Mark that all required workflow MCP submissions for the active step have been committed."""
        if not self.step_completed:
            self.step_completed = True
            self.step_completed_at = time.monotonic()
            self.step_completed_event.set()

    async def settle_lingering_completed_turn(self) -> None:
        """Interrupt an orphaned native turn in place once post-submission output goes quiescent."""
        await run_lingering_turn_settler(self)

    async def publish_agent_state_to_pane(
        self,
        state: str,
        *,
        tool_calls: int | None = None,
        wait_target: str | None = None,
    ) -> None:
        """Publish `state` and `wait_target` to the sidebar pane while tracking `tool_calls`."""
        is_quiescent = await self._pane.publish_state(
            self,
            state,
            tool_calls=tool_calls,
            wait_target=wait_target,
        )
        if bool(self.workspace_id) and is_quiescent:
            manager = get_pane_activation_manager(self.terminal_session_name)
            if self.is_entry_pane:
                manager.release_turn_permit(self)
            elif state != "ready":
                manager.notify_member_idle(self)

    async def get_agent(self) -> dict[str, object] | None:
        """Return the live terminal agent descriptor in O(1) if `self.terminal_id` owns its pane."""
        return await self._pane.get_live_agent(self)

    # -------------------------------------------------------------------------
    # Member credentials, profile reload state, model selection, and KV cache
    # -------------------------------------------------------------------------

    def resolve_member_api_key_entry(self) -> SessionApiKeyEntry | None:
        """Resolve this member slot's deterministically pinned session API key, if configured."""
        return select_member_session_api_key(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
        )

    def session_auth_mode(self) -> SessionAuthMode:
        """Return `'api_key'`, `'oauth'`, or `'default'` for this member's enclosing session."""
        return describe_session_auth(
            self.harness_name,
            self.workflow_directory,
            default_model=self.agent_config.model,
        ).mode

    def member_session_key_overrides(self) -> dict[str, str | None]:
        """Return environment and slot-home overrides enforcing this member's session auth mode."""
        return session_key_launch_overrides(
            self.harness_name,
            self.workflow_directory,
            entry=self.resolve_member_api_key_entry(),
            auth_mode=self.session_auth_mode(),
        )

    def resolve_member_oauth_profile_id(self) -> str:
        """Resolve this member seat's sticky isolated OAuth `profile_id` in `<0.05ms` read-only."""
        return resolve_member_session_oauth_profile_id(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
        )

    def current_credential_stamp(self) -> tuple[str, int, int, str]:
        """Return `(profile_id, generation, mtime_ns, session_cred_tag)` in `<0.1ms`."""
        return resolve_member_credential_stamp(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
        )

    def has_pending_credential_reload(self) -> bool:
        """Pure read-only `<0.1ms` check whether this member's active profile or session key changed."""
        if self.profile_reload_pending:
            return True
        if self.launched_profile_stamp is None:
            return False
        return self.current_credential_stamp() != self.launched_profile_stamp

    def sync_profile_reload_if_needed(self) -> bool:
        """Flag `profile_reload_pending` in `<0.1ms` when active profile or session key changed."""
        current_stamp = self.current_credential_stamp()
        if self.launched_profile_stamp is None:
            self.launched_profile_stamp = current_stamp
            self._launched_session_key_entry = self.resolve_member_api_key_entry()
            return self.profile_reload_pending
        if current_stamp != self.launched_profile_stamp:
            if self.dormant:
                self.launched_profile_stamp = current_stamp
                self._launched_session_key_entry = self.resolve_member_api_key_entry()
                self.on_session_credentials_updated()
                return self.profile_reload_pending
            self.config_restart_pending = True
            self.profile_reload_pending = True
            return True
        return self.profile_reload_pending

    def acknowledge_profile_reload(self) -> None:
        """Clear pending config/profile reload flags after starting or reconnecting onto active credentials."""
        self.launched_profile_stamp = self.current_credential_stamp()
        self._launched_session_key_entry = self.resolve_member_api_key_entry()
        self.config_restart_pending = False
        self.profile_reload_pending = False

    async def try_reload_mid_turn_credentials(self) -> bool:
        """Reload member credentials without pausing when profile/keys changed or one pool key hit cap."""
        return await reload_member_mid_turn_credentials(
            self,
            launched_session_key_entry=self._launched_session_key_entry,
        )

    def notify_auth_required(self, required: bool) -> None:
        """Report whether this member's CLI backend currently requires interactive sign-in."""
        if self.on_auth_required_changed is not None:
            self.on_auth_required_changed(required)

    def model_selection(self) -> tuple[str | None, str | None]:
        """Return the native pane's reported model and effort, falling back to launch settings."""
        return self.live_model_selection or (self.agent_config.model, self.agent_config.effort)

    def effective_auto_compact_tokens(self) -> int:
        """Return the active conversation's effective auto-compaction trigger threshold."""
        return resolve_auto_compact_tokens(
            self.active_model_identifier(),
            target=self.agent_config.auto_compact_tokens,
        )

    def active_model_identifier(self) -> str | None:
        """Return the currently active model slug reported by the runtime or configured on launch."""
        return (
            self.live_model_selection[0]
            if self.live_model_selection and self.live_model_selection[0]
            else None
        ) or self.agent_config.model

    def profile_config_dir_hint(self) -> Path | None:
        """Return an already-materialized isolated config dir hint without disk writes or locks."""
        return None

    def vendor_cache_profile(self) -> VendorCacheProfile:
        """Resolve the polymorphic KV/prefix-cache retention profile without disk writes or locks."""
        return resolve_member_vendor_cache_profile(
            self.harness_name,
            active_model=self.active_model_identifier(),
            profile_id=self.resolve_member_oauth_profile_id(),
            extra_env=self.agent_config.environment_variables,
            profile_dir_hint=self.profile_config_dir_hint(),
            member_key_entry=self.resolve_member_api_key_entry(),
        )

    def record_cache_gap_samples(
        self,
        conversation_key: str,
        samples: Sequence[CacheGapSample],
        *,
        model_override: str | None = None,
    ) -> None:
        """Record `(idle_gap_seconds, cache_read_ratio)` observations into the shared endpoint pool."""
        if not samples:
            return
        profile = self.vendor_cache_profile()
        eff_model = (model_override or "").strip() or self.active_model_identifier()
        self._cache_sample_pool.record_samples(
            harness=self.harness_name,
            vendor_family=profile.vendor_family,
            model=eff_model,
            conversation_key=conversation_key,
            samples=samples,
        )

    def cache_gap_samples(
        self,
        *,
        profile: VendorCacheProfile | None = None,
    ) -> tuple[CacheGapSample, ...]:
        """Return empirical `(idle_gap_seconds, cache_read_ratio)` samples shared on this endpoint."""
        resolved_profile = profile if profile is not None else self.vendor_cache_profile()
        return self._cache_sample_pool.get_samples(
            harness=self.harness_name,
            vendor_family=resolved_profile.vendor_family,
            model=self.active_model_identifier(),
        )

    def record_model_selection(self, model: object, effort: object = None) -> None:
        """Publish a changed native selection without modifying the scheduler's allocation."""
        if not isinstance(model, str):
            return
        cleaned = model.strip()
        if not cleaned or (cleaned.startswith("<") and cleaned.endswith(">")):
            return
        reported_effort = effort.strip() if isinstance(effort, str) else ""
        selection = (cleaned, reported_effort or None)
        if selection != self.live_model_selection:
            self.live_model_selection = selection
            if self.on_model_selection_changed is not None:
                self.on_model_selection_changed()

    # -------------------------------------------------------------------------
    # Backend adapter hooks and shared paths / directories / MCP stdio bridge
    # -------------------------------------------------------------------------

    @classmethod
    @abstractmethod
    async def ensure_installed(cls) -> Path:
        """Locate the backend's native CLI executable, installing it if missing."""
        ...

    @classmethod
    @abstractmethod
    async def ensure_authenticated(
        cls,
        executable: Path,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> None:
        """Verify credentials for `executable`, running interactive login on the TTY if needed."""
        ...

    @classmethod
    async def can_open_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Return non-interactively whether this backend CLI is installed and authenticated."""
        _ = model, session_dir
        return False

    @classmethod
    async def interactive_sign_in(
        cls,
        executable: Path,
        *,
        environment: dict[str, str],
        model: str | None = None,
    ) -> bool:
        """Run interactive CLI sign-in scoped to `environment` and return whether auth succeeded."""
        _ = (executable, environment, model)
        return False

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Persist lightweight member ID/instruction files before mounting a zero-PTY dormant pane."""

    async def open_headless_turn(self) -> bool:
        """Start a PTY-less background turn backend if supported by this harness, returning `True`."""
        return False

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any single-writer headless process before attaching an interactive CLI pane."""

    async def open_conversation(self) -> None:
        """Prepare a fresh or resumed native conversation before launching the member's pane."""

    @abstractmethod
    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the replayable argv command line used by the terminal server to run this pane."""
        ...

    async def archive_active_conversation(self) -> bool:
        """Archive the active member session/thread record into history before opening a clean session."""
        return False

    async def purge_unsettled_conversation_files(self) -> bool:
        """Delete an unsettled zero-progress Turn-1 session binding without recording history."""
        return False

    def on_session_credentials_updated(self) -> None:
        """Hook called when dormant member credentials change before the next turn wakes."""

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool call is still executing inside the native CLI."""
        return False

    async def refresh_foreground_work_state(self) -> None:
        """Refresh cached foreground tool or compaction flags when polling a completed step."""

    async def interrupt_completed_turn(self) -> None:
        """Settle a lingering native turn in place once its workflow step is complete and idle."""

    def native_session_id(self) -> str | None:
        """Return this member's native CLI conversation, thread, or session identifier if bound."""
        return None

    def native_active_subagents(self) -> int:
        """Return the number of native CLI subagents currently running inside this runtime."""
        return 0

    def conversation_files(self) -> tuple[Path, ...]:
        """Return resolved on-disk transcript files owned by this member, or `()` if unavailable."""
        return ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete backend-owned external conversation records registered to `workflow_directory`."""

    @classmethod
    def snapshot_portable_storage(
        cls,
        workflow_directory: Path,
        *,
        member_stems: Collection[str] | None = None,
    ) -> bool:
        """Snapshot external CLI conversation transcripts into `workflow_directory` for portability."""
        _ = workflow_directory, member_stems
        return True

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> bool:
        """Reconcile or archive host-local native CLI bindings after `workflow_directory` moves."""
        _ = workflow_directory
        return True

    def refresh_agent_config(self) -> None:
        """Sync on-disk role/instruction files when `self.agent_config` is updated mid-session."""

    def launch_environment(self) -> Mapping[str, str | None]:
        """Return extra environment variables (`None` to unset) persisted on this member's pane."""
        return {}

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait until the backend's private workflow input channel is connected and bound."""

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Exit the live CLI in this member's pane without submitting any buffered operator draft.

        During shutdown (`fast=True`), bounds the graceful exit-key wait to 1.5s and removes the
        pane immediately if a running tool call blocks prompt exit. Backends owning an out-of-pane
        protocol server or headless runner extend this hook to release it.
        """
        await self._pane.stop_live_agent(self, exit_keys=self.PANE_EXIT_KEYS, fast=fast)

    def effective_system_prompt(self, system_prompt: str | None = None) -> str | None:
        """Return `system_prompt` (or `self.system_prompt_text`) with any `max_subagents` policy appended."""
        base = system_prompt if system_prompt is not None else self.system_prompt_text
        if base is not None and "\n\nSubagent policy: " in base:
            base = base.split("\n\nSubagent policy: ", 1)[0]
        elif base is not None and base.startswith("Subagent policy: "):
            base = ""
        limit = self.agent_config.max_subagents
        if limit is None:
            return base or None
        if limit == 0:
            policy = (
                "Subagent policy: Do not invoke native CLI subagents or `delegate_subagent` "
                "(`max_subagents=0`); carry out all research, coding, and verification directly "
                "in this session."
            )
        else:
            policy = (
                f"Subagent policy: Up to `max_subagents={limit}` concurrent subagents are "
                f"available (via native CLI subagents or `delegate_subagent`); decide freely "
                f"when to use them. Keep native CLI subagents on your assigned role model "
                f"(default/`inherit`) unless the task explicitly authorizes another model."
            )
        return f"{base.rstrip()}\n\n{policy}" if base and base.strip() else policy

    def ensure_agent_working_directory(self) -> Path:
        """Materialize an isolated `session-cwds/<uuid>` directory lazily before launching a CLI process."""
        self.agent_working_directory = materialize_isolated_session_cwd_if_needed(
            self.agent_working_directory
        )
        return self.agent_working_directory

    def effective_working_directory(self) -> Path:
        """Return the directory passed as process `cwd` for panes and headless background turns."""
        return self.agent_working_directory

    def accessible_directories(self) -> tuple[Path, ...]:
        """Return minimal deduplicated resolved directories exposed to the CLI runtime via `--add-dir`."""
        resolved_workflow = self.workflow_directory.resolve()
        candidates = [
            directory
            for directory in (resolved_workflow, *self.extra_directories, *self.skill_directories)
            if directory == resolved_workflow or directory.exists()
        ]
        return prune_covered_directories(candidates)

    def set_extra_directories(self, directories: Sequence[Path]) -> None:
        """Update `extra_directories` and notify `refresh_agent_config()` when effective coverage changes."""
        normalized = prune_covered_directories(directories)
        previous_accessible = self.accessible_directories()
        if normalized != self.extra_directories:
            self.extra_directories = normalized
            if self.accessible_directories() != previous_accessible:
                self.refresh_agent_config()

    def tool_output_spill_directory(self) -> Path:
        """Return `<session>/runtime/tool_outputs` storing unfiltered oversized tool/command logs."""
        return self.workflow_directory.resolve() / WorkflowConfig.RUNTIME_DIR_NAME / "tool_outputs"

    def tool_stdio_server(self) -> dict[str, object]:
        """Return the `{command, args}` descriptor for the isolated `tool_stdio.py` MCP bridge."""
        bridge = terminal_executable().with_name("tool_stdio.py")
        return {
            "command": sys.executable,
            "args": ["-I", "-S", str(bridge), str(self.get_agent_file_path(".mcp-url"))],
        }

    @classmethod
    def harness_dir(cls, workflow_directory: Path) -> Path:
        """Return `<workflow>/runtime/harnesses/<harness>` owning this backend's local files."""
        return (
            workflow_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.HARNESSES_DIR_NAME
            / cls.harness_name
        )

    @classmethod
    def member_file_path(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
        suffix: str = "",
    ) -> Path:
        """Return `<workflow>/runtime/harnesses/<harness>/member-<group_hex>-<agent_hex><suffix>`."""
        group = workgroup_name.encode().hex()
        member = agent_name.encode().hex()
        return cls.harness_dir(workflow_directory) / f"member-{group}-{member}{suffix}"

    def get_agent_file_path(self, suffix: str) -> Path:
        """Return a collision-free path under `self.harness_directory` for `(workgroup, agent)`."""
        return self.member_file_path(
            self.workflow_directory, self.workgroup_name, self.agent_name, suffix
        )

    @classmethod
    async def run_ephemeral_subagent(
        cls,
        executable: Path,
        *,
        prompt: str,
        cwd: Path,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
        extra_directories: Sequence[Path] = (),
        skill_directories: Sequence[Path] = (),
        read_only: bool = False,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
        profile_id: str | None = None,
    ) -> EphemeralSubagentResult:
        """Execute a one-shot headless non-interactive subagent turn without persisting sessions.

        All four backends isolate host personal skills and mount only `skill_directories`
        symmetrically across `read_only=False` and `read_only=True`.
        """
        _ = (
            executable,
            prompt,
            cwd,
            model,
            effort,
            timeout_seconds,
            extra_directories,
            skill_directories,
            read_only,
            auto_compact_tokens,
            context_scope_root,
            profile_id,
        )
        raise NotImplementedError(
            f"{cls.harness_name!r} does not expose a headless ephemeral subagent mode."
        )

    # -------------------------------------------------------------------------
    # Private lifecycle teardown, keepalive, and preparation helpers
    # -------------------------------------------------------------------------

    async def _prepare_oauth_lease_and_quotas(self) -> None:
        """Schedule background quota probes and persist this seat's OAuth lease off-loop."""
        await prepare_member_oauth_lease_and_quotas(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
            auth_mode=self.session_auth_mode(),
            has_saved_conversation=self.has_saved_conversation(),
        )

    def _cancel_headless_keepalive_timer(self) -> None:
        """Cancel any pending idle-reap timer for a warm 0-PTY headless daemon."""
        task, self._headless_keepalive_task = self._headless_keepalive_task, None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _reap_expired_headless_daemon(self, delay_seconds: float) -> None:
        """Stop an idle 0-PTY headless daemon once its warm-cache keepalive window elapses."""
        try:
            await asyncio.sleep(max(1.0, delay_seconds))
        except asyncio.CancelledError:
            return
        if self.closed or self.turn_in_progress or self.dormant or not self.headless_active:
            return
        async with self.lifecycle, self.message_lock:
            if (
                self.closed
                or self.turn_in_progress
                or self.dormant
                or not self.headless_active
                or self.current_pane_state not in _HIBERNATABLE_PANE_STATES
            ):
                return
            await self.suspend_to_dormant_pane()

    def _is_live_entry_pane(self) -> bool:
        """Return whether this runtime currently owns a non-standby interactive entry pane."""
        return (
            bool(self.workspace_id)
            and self.is_entry_pane
            and self.has_live_pane_process()
            and not self.closed
            and self.current_pane_state not in _STANDBY_ENTRY_PANE_STATES
        )

    async def _prepare_for_conversation_reset(self) -> None:
        """Stop any active headless runner or live PTY before rotating member session files."""
        self._cancel_headless_keepalive_timer()
        self._pane.cancel_headless_preview()
        if self.headless_active:
            try:
                await self.stop_agent_runtime(fast=True)
            finally:
                self.dormant = True
                self.headless_active = False
                get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
        elif not self.dormant:
            await self.suspend_to_dormant_pane()
        self.pending_delivery = None
        self.live_model_selection = None

    async def _release_runtime(
        self,
        *,
        fast: bool,
        preserve_retired_pane: bool = False,
    ) -> None:
        """Stop the native CLI, remove or convert its pane to dormant `retired`, and unpublish MCP."""
        self._cancel_headless_keepalive_timer()
        self._pane.cancel_headless_preview()
        get_pane_activation_manager(self.terminal_session_name).unregister(self)
        target = self.terminal_id
        try:
            await self._pane.remove_failed_pane(self)
            await self.stop_agent_runtime(fast=fast)
            kept_retired_pane = False
            if preserve_retired_pane and not fast and bool(self.workspace_id):
                with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                    await self._pane.mount_dormant_pane(
                        self,
                        self.workspace_id,
                        initial_state="retired",
                        force_full_text=True,
                    )
                    self._pane.clear_failed_pane_id()
                    kept_retired_pane = True
            if target is not None and not kept_retired_pane:
                with suppress(OSError, subprocess.CalledProcessError):
                    await remove_terminal_pane(
                        self.terminal_session_name,
                        key=self.pane_key,
                        terminal_id=target,
                    )
            self.pane_id = self.terminal_id = None
            self.dormant = False
            self.headless_active = False
            self._pane.clear_dormant_cache()
            self.acknowledge_profile_reload()
        finally:
            await self.tool_mcp_host.unpublish(self.tool_mcp)

    async def _rollback_failed_start(self) -> None:
        """Tear down partial runtime state, failed panes, and MCP routes after `open_runtime` fails.

        Executes cleanup in reverse acquisition order via `AsyncExitStack` so secondary cleanup
        failures are logged without masking the original startup error.
        """
        self._cancel_headless_keepalive_timer()
        self._pane.cancel_headless_preview()
        try:
            async with AsyncExitStack() as rollback:
                rollback.push_async_callback(self.tool_mcp_host.unpublish, self.tool_mcp)
                rollback.push_async_callback(self._pane.remove_failed_pane, self)
                # A backend protocol connection can already exist even when pane creation fails.
                await self.stop_agent_runtime()
        except Exception as cleanup_error:
            logger.opt(exception=cleanup_error).warning(
                "Could not fully roll back {} after a failed start: {}",
                self.agent_name,
                cleanup_error,
            )
        finally:
            get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
            self.pane_id = self.terminal_id = None
