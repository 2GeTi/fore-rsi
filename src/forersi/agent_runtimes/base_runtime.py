# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base lifecycle, terminal-pane coordination, and rollback contract for native agent runtimes."""

import asyncio
import json
import os
import random
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Literal, Protocol, TypedDict, cast
from urllib.parse import quote, unquote

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    SessionApiKeyEntry,
    SessionAuthMode,
    active_account_profile_stamp,
    bind_member_session_oauth_lease,
    classify_profile_quota_or_auth_fault,
    clear_profile_quota_exhaustion,
    describe_session_auth,
    extract_quota_reset_timestamp,
    has_explicit_env_credentials,
    infer_enclosing_session_dir,
    is_burst_rate_limit_fault,
    list_session_enabled_profiles,
    parse_burst_retry_delay_seconds,
    probe_session_api_key_pool,
    record_profile_quota_exhausted,
    resolve_member_session_oauth_profile_id,
    resolve_quota_exhaustion_key,
    select_ephemeral_session_api_key,
    select_ephemeral_session_oauth_profile,
    select_member_session_api_key,
    session_key_launch_overrides,
    session_member_credential_tag,
)
from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentError,
    EphemeralSubagentResult,
    merge_ephemeral_results,
    unpriced_budget_model_error,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import (
    VendorCacheProfile,
    resolve_vendor_cache_profile,
)
from forersi.agent_runtimes.lifecycle.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.lifecycle.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.quota_monitor import schedule_session_pool_quota_probe
from forersi.agent_runtimes.tools.tool_mcp import (
    AgentTool,
    ToolMcpHost,
    create_tool_mcp,
)
from forersi.agent_runtimes.usage.pricing import resolve_model_pricing
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.sessions.location import (
    CONTEXT_SCOPE_ROOT_ENV,
    ensure_isolated_session_cwd,
    is_isolated_session_cwd,
    member_mcp_address_path,
)
from forersi.utils.paths import (
    prune_covered_directories,
    stage_runtime_asset,
    write_private_text,
)
from forersi.utils.terminal import (
    PaneLocation,
    call_terminal_rpc,
    ensure_terminal_pane,
    remove_terminal_pane,
    report_terminal_metadata,
    run_terminal,
    send_terminal_agent_keys,
    wait_terminal_agent,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

type MessageDeliveryMode = Literal["queue", "steer"]

AGENT_STATE_METADATA_KEY = "forersi_state"
AGENT_WAIT_TARGET_METADATA_KEY = "forersi_wait_target"
LOOPBACK_MCP_TIMEOUT_SECONDS = 86_400
_MIN_HEADLESS_DAEMON_KEEPALIVE_SECONDS = 15.0
_MAX_HEADLESS_DAEMON_KEEPALIVE_SECONDS = 1_800.0
_MAX_EPHEMERAL_FAILOVER_ATTEMPTS = 12
_MIN_EPHEMERAL_BURST_BACKOFF_SECONDS = 1.0
_LINGERING_TURN_POLL_SECONDS = 0.5
_LINGERING_POST_REPLY_QUIESCENT_SECONDS = 1.5
_LINGERING_NO_REPLY_WEDGED_SECONDS = 15.0
_LINGERING_POST_INTERRUPT_SLEEP_SECONDS = 0.8
_MAX_LINGERING_INTERRUPT_ATTEMPTS = 5
PAUSED_PANE_STATES: frozenset[str] = frozenset({"paused", "quota_exhausted"})
TERMINAL_PANE_STATES: frozenset[str] = frozenset({"retired", "failed"})
PRESERVED_PAUSE_MEMBER_STATES: frozenset[str] = frozenset(
    {*TERMINAL_PANE_STATES, "quota_exhausted", "auth_required"}
)
STANDBY_ENTRY_PANE_STATES: frozenset[str] = frozenset(
    {*PAUSED_PANE_STATES, *PRESERVED_PAUSE_MEMBER_STATES}
)
HIBERNATABLE_PANE_STATES: frozenset[str] = frozenset(
    {"waiting", "sleeping", *PAUSED_PANE_STATES, *TERMINAL_PANE_STATES}
)
QUIESCENT_PANE_STATES: frozenset[str] = frozenset({"ready", *HIBERNATABLE_PANE_STATES})
COMPLETED_WORKFLOW_TOKENS: frozenset[str] = frozenset({"completed", "stopped_condition"})
RESUMABLE_PAUSED_WORKFLOW_TOKENS: frozenset[str] = frozenset(
    {
        "paused",
        "paused_quota",
        "paused_quota_ready",
        "paused_auth",
        "paused_fault",
        "stopped",
        "stopped_budget",
        "stopped_deadline",
        "interrupted",
        "failed",
    }
)


def resolve_inactive_member_state(
    raw_state: str,
    *,
    completed: bool,
    fallback: str = "paused",
) -> str:
    """Resolve an inactive session's member state (`retired` when completed, keeping faults/quota/auth)."""
    if raw_state == "failed":
        return "failed"
    if completed:
        return "retired"
    if raw_state in PRESERVED_PAUSE_MEMBER_STATES:
        return raw_state
    return fallback


__all__ = [
    "AGENT_STATE_METADATA_KEY",
    "COMPLETED_WORKFLOW_TOKENS",
    "LOOPBACK_MCP_TIMEOUT_SECONDS",
    "PAUSED_PANE_STATES",
    "PRESERVED_PAUSE_MEMBER_STATES",
    "RESUMABLE_PAUSED_WORKFLOW_TOKENS",
    "TERMINAL_PANE_STATES",
    "AgentRuntime",
    "InboxMessage",
    "MessageDeliveryMode",
    "PromptStartTimeout",
    "member_pane_key",
    "parse_member_pane_key",
    "resolve_ephemeral_subagent_auth",
    "resolve_inactive_member_state",
]


class InboxMessage(TypedDict):
    """Workflow notice with its original sender, including during native delivery."""

    sender: str
    message: str


class PromptStartTimeout(RuntimeError):
    """The caller stopped waiting for a start that the runtime can still acknowledge."""


class BudgetCapableEphemeralRuntime(Protocol):
    """Structural contract for runtimes (`supports_ephemeral_budget = True`) enforcing mid-run USD caps."""

    async def resolve_ephemeral_model(
        self,
        executable: Path,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
        context_scope_root: Path | None = None,
    ) -> str | None:
        """Resolve the effective model identifier used by `run_ephemeral_subagent`."""
        ...

    async def run_ephemeral_subagent(
        self,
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
        max_cost_usd: float | None = None,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
        profile_id: str | None = None,
    ) -> EphemeralSubagentResult:
        """Execute a headless ephemeral subagent enforcing `max_cost_usd` mid-run."""
        ...


class AgentRuntime(ABC):
    """Manage one workflow member's native CLI conversation, MCP endpoint, and terminal pane.

    Owned by `BaseAgent` and coordinated during startup/shutdown by `AgentScheduler` and
    `Workgroup`. Construction binds configuration, identity, and an in-memory `MCPServer`
    without spawning processes; `start()` acquires all live execution resources, and `close()`
    releases the pane and tool route while preserving saved conversation transcripts on disk.
    `close()` is final: a closed runtime never starts or reconnects again.
    """

    harness_name: ClassVar[str]
    has_native_web_fetch: ClassVar[bool] = False
    supports_ephemeral_subagent: ClassVar[bool] = False
    supports_ephemeral_budget: ClassVar[bool] = False
    TERMINAL_READY_TIMEOUT_MS: ClassVar[int] = 90_000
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
        and ordered sidebar badge updates (`pane_state_lock`).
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
        self.extra_env_overrides: dict[str, str | None] = {}
        self.terminal_id: str | None = None
        self.agent_config = agent_config
        self.live_model_selection: tuple[str, str | None] | None = None
        self.on_model_selection_changed: Callable[[], None] | None = None
        self.on_auth_required_changed: Callable[[bool], None] | None = None
        self.on_entry_pane_activated: Callable[[], None] | None = None
        self.ephemeral_subagent_count: Callable[[], int] | None = None
        self.tool_mcp_host = tool_mcp_host
        self.playwright_mcp_url: str | None = None
        self.tools = tuple(tools)
        self.tool_mcp = create_tool_mcp(self.tools)
        self.harness_directory = self.harness_dir(workflow_directory)
        self.pane_id: str | None = None
        self.workspace_id: str | None = None
        self.is_entry_pane = False
        self.operator_chat_owned = False
        self.system_prompt_text: str | None = None
        self.message_lock = asyncio.Lock()
        self.pane_state_lock = asyncio.Lock()
        self.lifecycle = asyncio.Lock()
        self.failed_pane_id: str | None = None
        self.failure: str | None = None
        self.queue: deque[str] = deque()
        self.steers: deque[InboxMessage] = deque()
        self.pending_delivery: MessageDeliveryMode | None = None
        self.last_prompt_accepted = True
        self.closed = False
        self.dormant = False
        self.headless_active = False
        self.turn_in_progress = False
        self.awaiting_background_tasks = False
        self.preempt_lock = asyncio.Lock()
        self.current_pane_state = "ready"
        self.current_pane_wait_target = ""
        self.desired_pane_tool_calls = 0
        self.step_completed = False
        self.step_completed_at: float | None = None
        self.last_stream_activity_at = 0.0
        self.last_assistant_activity_at = 0.0
        self.step_completed_event = asyncio.Event()
        self.last_headless_preview_at = 0.0
        self.headless_preview_dirty = False
        self.headless_preview_task: asyncio.Task[None] | None = None
        self._pushed_dormant_signature: tuple[object, ...] | None = None
        self._pushed_placeholder_live = False
        self._launched_session_key_entry: SessionApiKeyEntry | None = (
            self.resolve_member_api_key_entry()
        )
        self.launched_profile_stamp: tuple[str, int, int, str] | None = (
            self.current_credential_stamp()
        )
        self.config_restart_pending = False
        self.profile_reload_pending = False
        self.pending_missing_session_briefing_reason: str | None = None
        self._headless_keepalive_task: asyncio.Task[None] | None = None

    def read_persisted_system_prompt_prefix(self) -> str | None:
        """Return existing `.instructions.md` contents when present on disk."""
        instructions = self.get_agent_file_path(".instructions.md")
        if not instructions.is_file():
            return None
        with suppress(OSError, UnicodeDecodeError):
            return instructions.read_text(encoding="utf-8", errors="replace").strip()
        return None

    def _write_instructions_unless_frozen(self, system_prompt: str | None) -> Path:
        """Write `.instructions.md` unless a saved conversation already froze its prefix on disk."""
        instructions = self.get_agent_file_path(".instructions.md")
        if system_prompt is not None and not (
            instructions.is_file() and self.has_saved_conversation()
        ):
            write_private_text(instructions, system_prompt)
        return instructions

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
    # Core workflow lifecycle (startup, turn dispatch, settlement, teardown)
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

    def _ensure_agent_working_directory_exists(self) -> None:
        """Materialize an isolated `session-cwds/<uuid>` folder (plus `.owner.json`) on real launch."""
        cwd = self.agent_working_directory
        if not is_isolated_session_cwd(cwd):
            return
        materialized = ensure_isolated_session_cwd(cwd.name)
        owner_file = materialized / ".owner.json"
        if not owner_file.is_file():
            with suppress(OSError):
                write_private_text(
                    owner_file,
                    json.dumps(
                        {
                            "session_dir": str(self.workflow_directory.resolve()),
                            "session_name": self.workflow_directory.name,
                            "pid": os.getpid(),
                            "created_at": time.time(),
                        }
                    )
                    + "\n",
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
        `rollback_failed_start` tears down protocol connections, newly created panes, and
        published MCP routes before re-raising.

        Startup sequence:
            remove_failed_pane
                +-- dormant | (!is_entry & !focus_pane) --> publish MCP + prepare_dormant_identity + mount_dormant_pane
                +-- interactive start                   --> ensure_installed --> publish MCP --> open_conversation()
                                                            --> build_launch_command --> launch_agent_pane (shielded)
                                                            --> [focus_pane / is_entry] focus pane
                                                            --> wait_for_terminal_ready --> wait_for_dispatch_ready
                    (on any BaseException --> rollback_failed_start --> re-raise)
        """
        if self.terminal_id is not None and not self.dormant:
            raise RuntimeError("This runtime already controls a terminal.")
        headless_only = not workspace_id
        self.workspace_id = workspace_id
        self.is_entry_pane = False if headless_only else is_entry
        self.current_pane_state = initial_state
        if system_prompt is not None:
            self.system_prompt_text = system_prompt

        # Step 1: Remove any pane left by an aborted startup and mount standby/non-entry/headless members dormant.
        await self.remove_failed_pane()
        await asyncio.to_thread(self._ensure_agent_working_directory_exists)
        if headless_only or dormant or not self.is_entry_pane:
            try:
                await self._prepare_member_oauth_lease_and_quotas()
                await self.tool_mcp_host.publish(
                    self.tool_mcp,
                    address_file=self.mcp_address_file(),
                )
                await asyncio.to_thread(
                    self.prepare_dormant_identity,
                    system_prompt=self.effective_system_prompt(),
                )
                if headless_only:
                    self.pane_id = None
                    self.terminal_id = None
                else:
                    pane = await self.mount_dormant_pane(workspace_id, initial_state=initial_state)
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
                self.failed_pane_id = None
                self.acknowledge_profile_reload()
                return
            except BaseException:
                await self.rollback_failed_start()
                raise

        executable = await self.ensure_installed()

        try:
            # Step 2: Expose this member's MCP tools on loopback and write its `.mcp-url` file.
            await self._prepare_member_oauth_lease_and_quotas()
            await self.tool_mcp_host.publish(
                self.tool_mcp,
                address_file=self.mcp_address_file(),
            )
            await self.ensure_playwright_mcp_url()

            # Step 3: Initialize or resume the member's native conversation.
            await self.open_conversation()

            # Step 4: Build the replayable CLI command and claim the terminal pane under a
            # cancellation shield so `pane_id` and `terminal_id` are bound atomically.
            command = self.build_launch_command(
                executable, system_prompt=self.effective_system_prompt()
            )
            claim = asyncio.create_task(
                self.launch_agent_pane(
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
                raise

            # Step 5: Focus the root entry pane before waiting so workspace-trust or hook-review
            # dialogs are immediately visible to the human operator.
            is_root_entry = is_entry and self.inner_session_name is None
            if focus_pane if focus_pane is not None else is_root_entry:
                rpc_focused = await call_terminal_rpc(
                    self.terminal_session_name,
                    "agent.focus",
                    {"target": pane["terminal_id"]},
                )
                if rpc_focused is None:
                    await run_terminal(
                        ["agent", "focus", pane["terminal_id"]],
                        self.terminal_session_name,
                        capture_output=True,
                    )

            # Step 6: Wait for both the native CLI pane and the workflow input channel.
            agent = await self.wait_for_terminal_ready(pane, is_entry=is_entry)
            await self.wait_for_dispatch_ready(agent)
            self.dormant = False
            self.headless_active = False
            self.failed_pane_id = None
            self.acknowledge_profile_reload()
            get_pane_activation_manager(self.terminal_session_name).register(self)
        except BaseException:
            await self.rollback_failed_start()
            raise

    def prepare_dormant_identity(self, *, system_prompt: str | None) -> None:
        """Persist lightweight member ID/instruction files before mounting a zero-PTY dormant pane."""

    async def open_headless_turn(self) -> bool:
        """Start a PTY-less background turn backend if supported by this harness, returning `True`."""
        return False

    async def release_headless_for_pane_attach(self) -> None:
        """Stop any single-writer headless process before attaching an interactive CLI pane."""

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
                or self.current_pane_state not in HIBERNATABLE_PANE_STATES
            ):
                return
            await self.suspend_to_dormant_pane()

    async def ensure_turn_ready(self) -> None:
        """Wake a dormant member and hold a headless or PTY permit before dispatching a prompt."""
        manager = get_pane_activation_manager(self.terminal_session_name)
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This runtime was closed and cannot execute a turn.")
            self._cancel_headless_keepalive_timer()
            self.turn_in_progress = True
            try:
                await asyncio.to_thread(self._ensure_agent_working_directory_exists)
                if not self.dormant:
                    if self.headless_active:
                        self.sync_profile_reload_if_needed()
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
                await self._prepare_member_oauth_lease_and_quotas()
                if not self.is_entry_pane:
                    await manager.acquire_headless_turn_permit(self)
                    try:
                        await self.ensure_playwright_mcp_url()
                        if await self.open_headless_turn():
                            self.dormant = False
                            self.headless_active = True
                            if self.workspace_id and manager.is_pane_viewed(self.pane_id):
                                with suppress(OSError, subprocess.CalledProcessError, RuntimeError):
                                    pane = await self.mount_dormant_pane(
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
        was_headless = self.headless_active
        if was_headless:
            await self.release_headless_for_pane_attach()
        executable = await self.ensure_installed()
        prior_pane_state = self.current_pane_state
        promoted_entry = self.is_entry_pane and prior_pane_state in STANDBY_ENTRY_PANE_STATES
        try:
            await asyncio.to_thread(self._ensure_agent_working_directory_exists)
            await self._prepare_member_oauth_lease_and_quotas()
            await self.ensure_playwright_mcp_url()
            await self.open_conversation()
            command = self.build_launch_command(
                executable, system_prompt=self.effective_system_prompt()
            )
            if promoted_entry:
                self.current_pane_state = "ready"
            claim = asyncio.create_task(
                self.launch_agent_pane(
                    self.workspace_id,
                    command,
                    initial_state=self.current_pane_state,
                    is_entry=self.is_entry_pane,
                )
            )
            try:
                pane = await asyncio.shield(claim)
            except asyncio.CancelledError as cancellation:
                try:
                    await claim
                except Exception as error:
                    raise cancellation from error
                self.dormant = False
                self.headless_active = False
                raise
            self.dormant = False
            self.headless_active = False
            agent = await self.wait_for_terminal_ready(pane, is_entry=self.is_entry_pane)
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
        self.failed_pane_id = None
        self.acknowledge_profile_reload()
        if promoted_entry and self.on_entry_pane_activated is not None:
            self.on_entry_pane_activated()
        get_pane_activation_manager(self.terminal_session_name).register(self)

    async def rebind_live_entry_pane(self, *, focus: bool = False) -> None:
        """Re-open a fresh native conversation in place on `self.pane_key` without stealing focus.

        Called by `reset_conversation` while holding `self.lifecycle` after archiving the prior
        session record for an active `is_entry_pane` member. Leaves the user's currently focused
        sidebar pane untouched unless `focus=True` is explicitly requested.
        """
        if self.closed or not self.workspace_id or not self.is_entry_pane:
            return
        await self.attach_live_pane_runtime()
        if focus and self.terminal_id is not None:
            rpc_focused = await call_terminal_rpc(
                self.terminal_session_name,
                "agent.focus",
                {"target": self.terminal_id},
            )
            if rpc_focused is None:
                await run_terminal(
                    ["agent", "focus", self.terminal_id],
                    self.terminal_session_name,
                    capture_output=True,
                )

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
                pane = await self.mount_dormant_pane(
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
                    await self.prepare_for_conversation_reset()
                    await self.purge_unsettled_conversation_files()
                    self.last_prompt_accepted = False
                    self._pushed_dormant_signature = None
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
                or self.current_pane_state not in HIBERNATABLE_PANE_STATES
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
                        pane = await self.mount_dormant_pane(
                            self.workspace_id,
                            initial_state=self.current_pane_state,
                        )
                        self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                        manager.register(self)
                    self._cancel_headless_keepalive_timer()
                    keepalive_s = max(
                        _MIN_HEADLESS_DAEMON_KEEPALIVE_SECONDS,
                        min(
                            _MAX_HEADLESS_DAEMON_KEEPALIVE_SECONDS,
                            self._calibrated_cache_horizon_seconds(),
                        ),
                    )
                    self._headless_keepalive_task = asyncio.create_task(
                        self._reap_expired_headless_daemon(keepalive_s)
                    )
                    return
            await self.suspend_to_dormant_pane()

    async def _cancel_headless_preview_task(self) -> None:
        """Cancel and await any background headless transcript preview refresh task."""
        self.headless_preview_dirty = False
        task, self.headless_preview_task = self.headless_preview_task, None
        if task is not None and task is not asyncio.current_task():
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    async def suspend_to_dormant_pane(self) -> None:
        """Suspend this member in place to zero-PTY dormant mode while holding `lifecycle`."""
        self._cancel_headless_keepalive_timer()
        await self._cancel_headless_preview_task()
        manager = get_pane_activation_manager(self.terminal_session_name)
        try:
            if self.workspace_id:
                if self.headless_active:
                    try:
                        await self.stop_agent_runtime(fast=True)
                    finally:
                        self.dormant = True
                        self.headless_active = False
                        pane = await self.mount_dormant_pane(
                            self.workspace_id, initial_state=self.current_pane_state
                        )
                        self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]
                else:
                    try:
                        pane = await self.mount_dormant_pane(
                            self.workspace_id, initial_state=self.current_pane_state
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

    async def prepare_for_conversation_reset(self) -> None:
        """Stop any active headless runner or live PTY before rotating member session files."""
        self._cancel_headless_keepalive_timer()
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

    async def archive_active_conversation(self) -> bool:
        """Archive the active member session/thread record into history before opening a clean session."""
        return False

    def has_substantive_conversation_work(self) -> bool:
        """Return `True` when this member's saved or active transcripts contain real model/tool work."""
        from forersi.agent_runtimes.usage.saved_transcript import has_substantive_saved_member_work

        return has_substantive_saved_member_work(
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            extra_files=self.conversation_files(),
        )

    async def purge_unsettled_conversation_files(self) -> bool:
        """Delete an unsettled zero-progress Turn-1 session binding without recording history."""
        return False

    async def discard_unsettled_conversation(self, *, rebind_entry_pane: bool = True) -> bool:
        """Stop active CLI processes and purge a zero-progress Turn-1 stub without archiving.

        When `rebind_entry_pane=True` (the default) and this runtime was an active interactive
        entry pane (`was_live_entry`), reattaches the live entry pane on the current target
        credentials immediately so interactive entry seats are never stranded in `dormant=True`.
        """
        if self.closed:
            return False
        async with self.lifecycle:
            was_live_entry = (
                bool(self.workspace_id)
                and self.is_entry_pane
                and not self.dormant
                and self.has_live_pane_process()
                and not self.closed
                and self.current_pane_state not in STANDBY_ENTRY_PANE_STATES
            )
            async with self.message_lock:
                await self.prepare_for_conversation_reset()
                purged = await self.purge_unsettled_conversation_files()
                self.last_prompt_accepted = False
                self.pending_missing_session_briefing_reason = None
                self._pushed_dormant_signature = None
                if self.workspace_id is not None and (purged or not self.dormant):
                    await self.suspend_to_dormant_pane()
            if rebind_entry_pane and was_live_entry:
                await self.rebind_live_entry_pane(focus=False)
            return purged

    async def reset_conversation(self) -> bool:
        """Archive the active native conversation so the next turn starts from clean zero context.

        Rotation flow:
            hold `self.lifecycle` --> check `was_live_entry` --> hold `self.message_lock`
                --> `prepare_for_conversation_reset()` --> `archive_active_conversation()`
                --> suspend non-dormant pane --> rebind live entry pane without stealing focus
        """
        async with self.lifecycle:
            was_live_entry = (
                bool(self.workspace_id)
                and self.is_entry_pane
                and self.has_live_pane_process()
                and not self.closed
                and self.current_pane_state not in STANDBY_ENTRY_PANE_STATES
            )
            async with self.message_lock:
                await self.prepare_for_conversation_reset()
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
        `foreground_turn_lock`. Moves the active session record into `.history-*` / `archive-*.jsonl`
        so token/USD billing and foldable dormant views remain 100% lossless while the next Turn 1
        opens a brand-new conversation UUID.
        """
        return await self.reset_conversation()

    async def finalize_kicked_pane_and_permits(self) -> None:
        """Release turn permits, clear buffered prompts/steers, and refresh the dormant pane view."""
        self._cancel_headless_keepalive_timer()
        await self._cancel_headless_preview_task()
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
                    pane = await self.mount_dormant_pane(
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

    async def wait_for_operator_turn(self) -> None:
        """Wait for any human-submitted turn to settle before arming the next workflow step.

        Called by `BaseAgent.send_message` prior to mutating `step_tool_calls`. Overridden by
        backends (such as Antigravity) where operator turns share the same runtime process.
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
        must deliver `message` through a private control channel without clobbering any human draft
        in the interactive prompt editor.
        """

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
        if self.closed or self.dormant or self.headless_active or self.pane_id is None:
            return None
        with suppress(OSError, RuntimeError, ValueError):
            payload = await call_terminal_rpc(
                self.terminal_session_name,
                "pane.get",
                {"pane_id": self.pane_id},
            )
            pane = payload.get("pane") if isinstance(payload, dict) else None
            raw_ms = pane.get("last_input_unix_ms") if isinstance(pane, dict) else None
            if isinstance(raw_ms, int) and not isinstance(raw_ms, bool) and raw_ms > 0:
                return raw_ms
        return None

    @property
    def has_unsettled_steers(self) -> bool:
        """Include instructions in transit until the native handoff succeeds."""
        return bool(self.steers)

    @property
    def has_ready_steers(self) -> bool:
        """Dispatch only unclaimed instructions for an unfinished, healthy step."""
        return (
            self.has_unsettled_steers
            and self.pending_delivery != "steer"
            and not self.step_completed
            and self.failure is None
        )

    def begin_prompt(self, mode: MessageDeliveryMode) -> str:
        """Claim one prompt for native delivery.

        The workflow owns retries of ordinary prompts. Keep a steer at the front
        of its buffer until the runtime acknowledges delivery.
        """
        self.pending_delivery = mode
        return self.queue.popleft() if mode == "queue" else self.steers[0]["message"]

    def accept_prompt(self) -> None:
        """Commit the current handoff without changing ownership of later messages.

        Only a queued prompt carries inbox notices. A steer acknowledges just
        the instruction at the front of the buffer.
        """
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

    @abstractmethod
    async def wait_for_settle(self) -> None:
        """Block until the native conversation finishes processing all submitted workflow inputs.

        Called by `BaseAgent.wait_for_settle`. Implementations must raise `RuntimeError` (or a
        backend subclass) if the turn aborts, disconnects, or stalls on an unattended prompt.
        """
        ...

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
        if (
            self.headless_active
            and self.turn_in_progress
            and not self.closed
            and bool(self.workspace_id)
            and get_pane_activation_manager(self.terminal_session_name).is_pane_viewed(self.pane_id)
        ):
            self.headless_preview_dirty = True
            if self.headless_preview_task is None or self.headless_preview_task.done():
                self.headless_preview_task = asyncio.create_task(
                    self.refresh_viewed_headless_pane()
                )

    async def refresh_viewed_headless_pane(self) -> None:
        """Stream coalesced live transcript updates into a viewed headless agent pane (~2.5 Hz)."""
        while self.headless_preview_dirty and not self.closed:
            elapsed = time.monotonic() - self.last_headless_preview_at
            if elapsed < 0.4:
                await asyncio.sleep(0.4 - elapsed)
            if (
                self.closed
                or not self.headless_active
                or not self.turn_in_progress
                or self.workspace_id is None
                or not get_pane_activation_manager(self.terminal_session_name).is_pane_viewed(
                    self.pane_id
                )
            ):
                self.headless_preview_dirty = False
                return
            self.headless_preview_dirty = False
            self.last_headless_preview_at = time.monotonic()
            with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                pane = await self.mount_dormant_pane(
                    self.workspace_id,
                    initial_state=self.current_pane_state,
                )
                self.pane_id, self.terminal_id = pane["pane_id"], pane["terminal_id"]

    def notify_step_completed(self) -> None:
        """Mark that all required workflow MCP submissions for the active step have been committed."""
        if not self.step_completed:
            self.step_completed = True
            self.step_completed_at = time.monotonic()
            self.step_completed_event.set()

    def has_active_foreground_work(self) -> bool:
        """Return whether a foreground tool call is still executing inside the native CLI."""
        return False

    async def refresh_foreground_work_state(self) -> None:
        """Refresh cached foreground tool or compaction flags when polling a completed step."""

    def latest_stream_activity(
        self, *, started_wall: float, started_mono: float
    ) -> tuple[float, float]:
        """Return `(latest_any_activity, latest_transcript_or_assistant_activity)` monotonic timestamps."""
        latest_any = self.last_stream_activity_at
        latest_output = self.last_assistant_activity_at
        if latest_any > 0.0:
            return latest_any, latest_output
        with suppress(OSError, RuntimeError, ValueError):
            for path in self.conversation_files():
                mtime = path.stat().st_mtime
                if mtime >= started_wall - 1.0:
                    mapped = started_mono + max(0.0, mtime - started_wall)
                    latest_any = max(latest_any, mapped)
                    if tail_has_closing_assistant_reply(path):
                        latest_output = max(latest_output, mapped)
        return latest_any, latest_output

    async def interrupt_completed_turn(self) -> None:
        """Settle a lingering native turn in place once its workflow step is complete and idle."""

    async def settle_lingering_completed_turn(self) -> None:
        """Interrupt an orphaned native turn in place once post-submission output goes quiescent.

        Normal turns finish naturally on their own (`wait_for_settle` wins first and cancels this
        task). When a backgrounded non-daemon child task keeps a native CLI turn open after the
        required MCP deliverable succeeded, all foreground tool calls finished, and the model's
        closing reply stopped streaming, calls `interrupt_completed_turn()` so the session settles
        cleanly in place without restarting the CLI process.
        """
        started_wall = time.time()
        started_mono = time.monotonic()
        await self.step_completed_event.wait()
        interrupt_attempts = 0
        tracked_completed_at: float | None = None
        while not self.closed:
            await asyncio.sleep(_LINGERING_TURN_POLL_SECONDS)
            completed_at = self.step_completed_at
            if not self.step_completed or completed_at is None:
                interrupt_attempts = 0
                tracked_completed_at = None
                await self.step_completed_event.wait()
                continue
            if tracked_completed_at != completed_at:
                tracked_completed_at = completed_at
                interrupt_attempts = 0
            await self.refresh_foreground_work_state()
            if self.has_active_foreground_work():
                continue
            now = time.monotonic()
            if self.last_stream_activity_at > 0.0:
                latest_any = self.last_stream_activity_at
                latest_output = self.last_assistant_activity_at
            else:
                latest_any, latest_output = await asyncio.to_thread(
                    self.latest_stream_activity,
                    started_wall=started_wall,
                    started_mono=started_mono,
                )
            post_reply_quiescent = (
                latest_output > completed_at + 0.1
                and (now - latest_any) >= _LINGERING_POST_REPLY_QUIESCENT_SECONDS
            )
            no_reply_wedged = (
                now - max(completed_at, latest_any)
            ) >= _LINGERING_NO_REPLY_WEDGED_SECONDS
            if post_reply_quiescent or no_reply_wedged:
                if interrupt_attempts >= _MAX_LINGERING_INTERRUPT_ATTEMPTS:
                    logger.warning(
                        "{} lingering native turn did not settle after {} interrupt attempts; "
                        "stopping in-place interrupt retries",
                        self.session_display_name,
                        interrupt_attempts,
                    )
                    return
                interrupt_attempts += 1
                logger.info(
                    "{} settling lingering native turn in place after completed step (attempt {}/{})",
                    self.session_display_name,
                    interrupt_attempts,
                    _MAX_LINGERING_INTERRUPT_ATTEMPTS,
                )
                with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                    await self.interrupt_completed_turn()
                await asyncio.sleep(_LINGERING_POST_INTERRUPT_SLEEP_SECONDS)

    async def close(
        self,
        *,
        fast: bool = False,
        preserve_retired_pane: bool = False,
    ) -> None:
        """Stop the running agent process and unpublish its MCP route while keeping saved transcripts.

        Called by `BaseAgent.close` during workgroup teardown or session shutdown (`fast=True`).
        Acquires both `self.lifecycle` and `self.message_lock` so no concurrent prompt dispatch or
        `reconnect()` can race teardown, and latches `self.closed` so neither can reopen the
        member afterwards.
        """
        async with self.lifecycle, self.message_lock:
            self.closed = True
            await self._cancel_headless_preview_task()
            await self.release_runtime(
                fast=fast,
                preserve_retired_pane=preserve_retired_pane,
            )

    @classmethod
    def has_saved_member(
        cls,
        workflow_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> bool:
        """Return whether `cls` owns any active, stashed, or archived conversation for `(workgroup_name, agent_name)`."""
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
        """Return whether this member currently has an active persisted conversation to resume in place."""
        return self.has_saved_member(self.workflow_directory, self.workgroup_name, self.agent_name)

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
        """Return environment and slot-home overrides enforcing this member's session auth and policy."""
        overrides = session_key_launch_overrides(
            self.harness_name,
            self.workflow_directory,
            entry=self.resolve_member_api_key_entry(),
            auth_mode=self.session_auth_mode(),
        )
        if self.extra_env_overrides:
            return {**overrides, **self.extra_env_overrides}
        return overrides

    async def _prepare_member_oauth_lease_and_quotas(self) -> None:
        """Schedule non-blocking quota probes and bind this member seat's OAuth lease off-loop.

        Called by `open_runtime`, `ensure_turn_ready`, and `attach_live_pane_runtime` while holding
        `self.lifecycle`. Triggers a background single-flight quota probe (`schedule_session_pool_quota_probe`) so CLI usage
        subprocesses never block turn startup, and persists the seat's `SeatProfileLease` via
        `asyncio.to_thread(bind_member_session_oauth_lease, ...)`.

        Preparation flow:
            verify isolated-profile harness & non-`api_key` session auth
              --> read `enabled` profiles off-loop (`list_session_enabled_profiles`)
              --> [if `len(enabled) >= 2`] fire `schedule_session_pool_quota_probe` (non-blocking)
              --> `asyncio.to_thread(bind_member_session_oauth_lease, ...)`
        """
        normalized = normalize_budget_harness_key(self.harness_name)
        if normalized not in ISOLATED_PROFILE_HARNESSES or self.session_auth_mode() == "api_key":
            return
        enabled = await asyncio.to_thread(
            list_session_enabled_profiles,
            normalized,
            self.workflow_directory,
        )
        if len(enabled) >= 2:
            schedule_session_pool_quota_probe(
                self.workflow_directory,
                normalized,
                enabled,
                model=self.agent_config.model,
            )
        await asyncio.to_thread(
            bind_member_session_oauth_lease,
            normalized,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
        )

    def resolve_member_oauth_profile_id(self, *, allow_edf_preempt: bool = True) -> str:
        """Resolve this member seat's sticky isolated OAuth `profile_id` in `<0.05ms` read-only."""
        if self.session_auth_mode() == "api_key" and self.resolve_member_api_key_entry() is None:
            return SIGNED_OUT_PROFILE_ID
        return resolve_member_session_oauth_profile_id(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
            allow_edf_preempt=allow_edf_preempt,
        )

    def current_credential_stamp(self) -> tuple[str, int, int, str]:
        """Return `(profile_id, generation, mtime_ns, session_cred_tag)` in `<0.1ms`."""
        member_profile_id = self.resolve_member_oauth_profile_id(allow_edf_preempt=False)
        profile_id, generation, stamp_ns = active_account_profile_stamp(
            self.harness_name,
            profile_id=member_profile_id,
        )
        cred_tag = session_member_credential_tag(
            self.harness_name,
            self.workflow_directory,
            self.workgroup_name,
            self.agent_name,
            default_model=self.agent_config.model,
        )
        return (profile_id, generation, stamp_ns, cred_tag)

    @staticmethod
    def _credential_stamp_requires_reload(
        launched: tuple[str, int, int, str],
        current: tuple[str, int, int, str],
    ) -> bool:
        """Ignore routine sibling OAuth token-refresh `mtime_ns` jitter on an unchanged isolated profile."""
        if current == launched:
            return False
        return not (
            current[0] == launched[0]
            and current[0] not in ("default", SIGNED_OUT_PROFILE_ID)
            and launched[1] > 0
            and current[1] == launched[1]
            and current[3] == launched[3]
        )

    def on_session_credentials_updated(self) -> None:
        """Hook called when dormant member credentials change before the next turn wakes."""

    def has_pending_credential_reload(self) -> bool:
        """Pure read-only `<0.1ms` check whether this member's active profile or session key changed."""
        if self.profile_reload_pending:
            return True
        if self.launched_profile_stamp is None:
            return False
        return self._credential_stamp_requires_reload(
            self.launched_profile_stamp,
            self.current_credential_stamp(),
        )

    def sync_profile_reload_if_needed(self) -> bool:
        """Flag `profile_reload_pending` in `<0.1ms` when active profile or session key changed."""
        current_stamp = self.current_credential_stamp()
        if self.launched_profile_stamp is None:
            self.launched_profile_stamp = current_stamp
            self._launched_session_key_entry = self.resolve_member_api_key_entry()
            return self.profile_reload_pending
        if self._credential_stamp_requires_reload(self.launched_profile_stamp, current_stamp):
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
        if self.closed:
            return False
        prior_stamp = self.launched_profile_stamp
        current_stamp = self.current_credential_stamp()
        if (
            not self.profile_reload_pending
            and current_stamp == prior_stamp
            and self._launched_session_key_entry is not None
        ):
            snapshot = describe_session_auth(
                self.harness_name,
                self.workflow_directory,
                default_model=self.agent_config.model,
            )
            if snapshot.mode == "api_key" and len(snapshot.all_keys) > 1:
                report = await probe_session_api_key_pool(
                    self.harness_name,
                    self.workflow_directory,
                    default_model=self.agent_config.model,
                    use_cache=False,
                    persist_quarantine=True,
                )
                if report.quarantined_verdicts and report.healthy_entries:
                    logger.warning("{}", report.format_quarantine_notice(is_zh=False))
                current_stamp = self.current_credential_stamp()

        if not self.profile_reload_pending and current_stamp == prior_stamp:
            return False
        if self.session_auth_mode() == "api_key" and self.resolve_member_api_key_entry() is None:
            return False

        self.notify_auth_required(False)
        if not self.dormant:
            if self.headless_active:
                async with self.lifecycle:
                    if self.closed:
                        return False
                    if self.headless_active and not self.dormant:
                        await self.suspend_to_dormant_pane()
                await asyncio.to_thread(
                    self.prepare_dormant_identity,
                    system_prompt=self.effective_system_prompt(),
                )
                self.acknowledge_profile_reload()
                return True
            self.config_restart_pending = True
            self.profile_reload_pending = True
            return await self.reconnect(initial_state=self.current_pane_state)
        await asyncio.to_thread(
            self.prepare_dormant_identity,
            system_prompt=self.effective_system_prompt(),
        )
        self.acknowledge_profile_reload()
        return True

    def effective_working_directory(self) -> Path:
        """Return the directory passed as process `cwd` for panes and headless background turns."""
        return self.agent_working_directory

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
        """Restart a disconnected member runtime in place from a saved conversation or an unaccepted first prompt.

        Called by `BaseAgent` during transient network/process recovery. Teardown and reopen run
        under one `self.lifecycle` acquisition, so a concurrent `close()` either waits for the
        restart and then tears it down, or wins first and makes this call raise. Reopens the
        persisted conversation inside `self.workspace_id` without stealing focus. Returns `True`
        if reconnected, or `False` when there is no safe way to restart.

        Restart flow:
            lifecycle --> closed? raise --> no workspace or retryable prompt/session? return False
                      --> [message_lock] release_runtime(fast=True) --> open_runtime(...) --> True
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
                    address_file=self.mcp_address_file(),
                )
                async with self.message_lock:
                    await self.suspend_to_dormant_pane()
                if target_dormant:
                    await asyncio.to_thread(
                        self.prepare_dormant_identity,
                        system_prompt=self.effective_system_prompt(),
                    )
                    self.acknowledge_profile_reload()
                else:
                    await self.attach_live_pane_runtime()
                return True
            async with self.message_lock:
                await self.release_runtime(fast=True)
            await self.open_runtime(
                self.workspace_id,
                initial_state=initial_state,
                is_entry=self.is_entry_pane,
                focus_pane=False,
                system_prompt=self.system_prompt_text,
                dormant=target_dormant,
            )
            return True

    @classmethod
    async def check_session_api_keys_ready(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool | None:
        """Return `True`/`False` via 1-token check when session API keys are active, else `None`."""
        snapshot = describe_session_auth(cls.harness_name, session_dir, default_model=model)
        if snapshot.mode != "api_key":
            return None
        report = await probe_session_api_key_pool(
            cls.harness_name,
            session_dir,
            default_model=model,
            use_cache=True,
            persist_quarantine=True,
        )
        if report.quarantined_verdicts and report.healthy_entries:
            logger.warning("{}", report.format_quarantine_notice(is_zh=False))
        return bool(report.healthy_entries)

    @classmethod
    async def verify_session_api_keys_or_exit(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Verify active session API keys with 1-token probes; return `False` when not in key mode."""
        snapshot = describe_session_auth(cls.harness_name, session_dir, default_model=model)
        if snapshot.mode != "api_key":
            return False
        report = await probe_session_api_key_pool(
            cls.harness_name,
            session_dir,
            default_model=model,
            use_cache=True,
            persist_quarantine=True,
        )
        if not report.healthy_entries:
            raise SystemExit(f"forersi: {report.format_failure_summary(is_zh=False)}")
        if report.quarantined_verdicts:
            logger.warning("{}", report.format_quarantine_notice(is_zh=False))
        return True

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
    async def _can_open_session_standby(
        cls,
        executable: Path | None,
        oauth_probe: Callable[[Path], Awaitable[bool]],
        *,
        model: str | None = None,
        session_dir: Path | None = None,
        extra_exceptions: tuple[type[BaseException], ...] = (),
    ) -> bool:
        """Shared standby check probing session API keys first, then `oauth_probe(executable)`."""
        if executable is None:
            return False
        try:
            if (
                keys_ok := await cls.check_session_api_keys_ready(
                    model=model,
                    session_dir=session_dir,
                )
            ) is not None:
                return keys_ok
            return await oauth_probe(executable)
        except (OSError, SystemExit, *extra_exceptions):
            return False

    @classmethod
    async def _ensure_session_or_interactive_auth(
        cls,
        executable: Path,
        oauth_probe: Callable[[Path], Awaitable[bool]],
        *,
        harness_key: str,
        model: str | None = None,
        session_dir: Path | None = None,
        sign_in_fn: Callable[[dict[str, str]], Awaitable[bool]] | None = None,
    ) -> None:
        """Shared session-key -> session-OAuth-pool -> isolated/default interactive sign-in guard."""
        from forersi.agent_runtimes.authentication import (
            CANCELLED_SIGN_IN,
            run_isolated_or_default_sign_in,
        )

        if await cls.verify_session_api_keys_or_exit(model=model, session_dir=session_dir):
            return
        if await oauth_probe(executable):
            return
        effective_sign_in = sign_in_fn or (
            lambda env: cls.interactive_sign_in(executable, environment=env, model=model)
        )
        if not await run_isolated_or_default_sign_in(harness_key, effective_sign_in):
            raise SystemExit(CANCELLED_SIGN_IN)

    async def publish_agent_state_to_pane(
        self,
        state: str,
        *,
        tool_calls: int | None = None,
        wait_target: str | None = None,
    ) -> None:
        """Publish `state` and `wait_target` to the sidebar pane while tracking latest `tool_calls`."""
        async with self.pane_state_lock:
            self.current_pane_state = state
            if tool_calls is not None:
                self.desired_pane_tool_calls = max(0, int(tool_calls))
            resolved_wait = (
                (wait_target or "").strip() if state in ("waiting", "queued", "sleeping") else ""
            )
            self.current_pane_wait_target = resolved_wait
            if state in QUIESCENT_PANE_STATES:
                self.turn_in_progress = False
            if self.pane_id is None:
                return
            try:
                await report_terminal_metadata(
                    self.terminal_session_name,
                    "pane",
                    self.pane_id,
                    {
                        AGENT_STATE_METADATA_KEY: state,
                        AGENT_WAIT_TARGET_METADATA_KEY: resolved_wait,
                    },
                )
            except (OSError, subprocess.CalledProcessError) as error:
                logger.warning(
                    "Could not publish {} state {} to pane {}: {}",
                    self.agent_name,
                    state,
                    self.pane_id,
                    error,
                )
        if bool(self.workspace_id) and state in QUIESCENT_PANE_STATES:
            if self.is_entry_pane:
                get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
            elif state != "ready":
                get_pane_activation_manager(self.terminal_session_name).notify_member_idle(self)

    def native_session_id(self) -> str | None:
        """Return this member's native CLI conversation, thread, or session identifier if bound."""
        return None

    def native_active_subagents(self) -> int:
        """Return the number of native CLI subagents currently running inside this runtime."""
        return 0

    def notify_auth_required(self, required: bool) -> None:
        """Report whether this member's CLI backend currently requires interactive sign-in."""
        if self.on_auth_required_changed is not None:
            self.on_auth_required_changed(required)

    def model_selection(self) -> tuple[str | None, str | None]:
        """Return the native pane's reported model and effort, falling back to launch settings."""
        return self.live_model_selection or (self.agent_config.model, self.agent_config.effort)

    def effective_auto_compact_tokens(self) -> int:
        """Return the active conversation's effective auto-compaction trigger threshold."""
        selected_model = (
            self.live_model_selection[0]
            if self.live_model_selection and self.live_model_selection[0]
            else None
        ) or self.agent_config.model
        return resolve_auto_compact_tokens(
            selected_model,
            target=self.agent_config.auto_compact_tokens,
        )

    def active_model_identifier(self) -> str | None:
        """Return the currently active model slug reported by the runtime or configured on launch."""
        return (
            self.live_model_selection[0]
            if self.live_model_selection and self.live_model_selection[0]
            else None
        ) or self.agent_config.model

    def vendor_cache_profile(self) -> VendorCacheProfile:
        """Resolve the nominal KV/prefix-cache retention profile for this runtime's backend."""
        return resolve_vendor_cache_profile(
            self.harness_name,
            self.active_model_identifier(),
        )

    def _calibrated_cache_horizon_seconds(self) -> float:
        """Return the nominal keepalive horizon (`seconds`) for idle warm headless daemons."""
        return self.vendor_cache_profile().nominal_horizon_seconds

    def tool_output_spill_directory(self) -> Path:
        """Return `<session>/runtime/tool_outputs` storing unfiltered oversized tool/command logs."""
        return self.workflow_directory.resolve() / WorkflowConfig.RUNTIME_DIR_NAME / "tool_outputs"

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

    def conversation_files(self) -> tuple[Path, ...]:
        """Return resolved on-disk transcript files owned by this member, or `()` if unavailable."""
        return ()

    @classmethod
    async def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Delete backend-owned external conversation records registered to `workflow_directory`.

        Called by `WorkflowRunner.delete_workflow_session` before deleting `workflow_directory`
        on `forersi delete`. Backends storing data outside `workflow_directory` override this hook.
        """

    # -------------------------------------------------------------------------
    # Backend adapter hooks implemented or overridden by concrete runtimes
    # -------------------------------------------------------------------------

    @classmethod
    @abstractmethod
    async def ensure_installed(cls) -> Path:
        """Locate the backend's native CLI executable, installing it if missing.

        Called during pre-session setup (`sessions.host`) and inside `open_runtime()`. Returns an
        absolute `Path` to the executable launcher.
        """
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
        """Verify credentials for `executable` (and optional `model`), running interactive login if needed.

        Called by `sessions.host` on the foreground TTY before spawning the detached workflow host.
        Raises `SystemExit` if authentication or required workspace setup is cancelled.
        """
        ...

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

    async def open_conversation(self) -> None:
        """Prepare a fresh or resumed native conversation before launching the member's pane.

        Called by `open_runtime()` and `attach_live_pane_runtime()` while `self.lifecycle` is held
        and MCP tools are already published. Backends that open conversations directly via CLI flags
        may leave this as a no-op.
        """

    @abstractmethod
    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the replayable argv command line used by the terminal server to run this pane.

        Called by `open_runtime()` after conversation preparation. Because the terminal server replays
        this command if a pane is restarted, arguments must reference stable discovery files rather
        than ephemeral ports.
        """
        ...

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

    def refresh_agent_config(self) -> None:
        """Sync on-disk role/instruction files when `self.agent_config` is updated mid-session."""

    def launch_environment(self) -> Mapping[str, str | None]:
        """Return extra environment variables (`None` to unset) persisted on this member's terminal pane.

        Called by `get_pane()` when creating or ensuring the terminal pane.
        """
        return {}

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Wait until the backend's private workflow input channel is connected and bound.

        Called at the end of `open_runtime()` after `wait_for_terminal_ready()` confirms the TUI is live.
        """

    STOP_EXIT_KEYS: ClassVar[tuple[str, ...]] = ("ctrl+c", "ctrl+c")

    async def stop_agent_runtime(self, *, fast: bool = False) -> None:
        """Exit the live CLI in this member's pane without submitting any buffered operator draft.

        Called by `release_runtime()` and `rollback_failed_start()`. During shutdown (`fast=True`),
        bounds the graceful exit-key wait to 1.5 seconds and removes the pane immediately if a running
        tool call prevents the CLI from exiting promptly. Backends that own a protocol process or
        private endpoint outside the pane extend this hook to release it.
        """
        agent = await self.get_agent()
        if agent is None:
            return
        await send_terminal_agent_keys(
            self.terminal_session_name,
            target=str(agent["terminal_id"]),
            keys=self.STOP_EXIT_KEYS,
        )
        timeout_ms = 1_500 if fast else 30_000
        try:
            await wait_terminal_agent(
                self.terminal_session_name,
                target=str(agent["terminal_id"]),
                until_stopped=True,
                timeout_ms=timeout_ms,
            )
        except subprocess.CalledProcessError:
            if not fast:
                raise
            with suppress(subprocess.CalledProcessError):
                await remove_terminal_pane(
                    self.terminal_session_name,
                    key=self.pane_key,
                    terminal_id=str(agent["terminal_id"]),
                )

    # -------------------------------------------------------------------------
    # Shared MCP stdio bridge, member file paths, pane management, and rollback
    # -------------------------------------------------------------------------

    async def ensure_playwright_mcp_url(self) -> str | None:
        """Lazily attach the session's shared Playwright MCP endpoint for non-native harnesses."""
        if self.has_native_web_fetch:
            self.playwright_mcp_url = None
            return None
        from forersi.agent_runtimes.tools.playwright_mcp import resolve_playwright_mcp_server

        server = resolve_playwright_mcp_server(self.tool_mcp_host)
        if server is None:
            return self.playwright_mcp_url
        self.playwright_mcp_url = await server.start()
        return self.playwright_mcp_url

    def tool_stdio_server(self) -> dict[str, object]:
        """Return the `{command, args}` descriptor for the isolated `tool_stdio.py` MCP bridge.

        Consumed by backends (Codex, Claude Code, Antigravity) whose native CLIs speak MCP over
        stdio. Runs Python with `-I -S` and resolves the live HTTP port from `.mcp-url` per request.
        """
        bridge = stage_runtime_asset(
            Path(__file__).resolve().parent / "tools" / "tool_stdio.py",
            "tools",
        )
        return {
            "command": sys.executable,
            "args": ["-I", "-S", str(bridge), str(self.mcp_address_file())],
        }

    def mcp_address_file(self) -> Path:
        """Return this member's private host-local `.mcp-url` path under `user_state_dir()/mcp/`."""
        return member_mcp_address_path(
            self.workflow_directory,
            self.harness_name,
            self.workgroup_name,
            self.agent_name,
        )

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

    @classmethod
    def snapshot_portable_storage(cls, workflow_directory: Path) -> None:
        """Snapshot external CLI conversation transcripts into `workflow_directory` for portability."""
        _ = workflow_directory

    @classmethod
    def reconcile_relocated_storage(cls, workflow_directory: Path) -> None:
        """Reconcile or archive host-local native CLI bindings after `workflow_directory` moves."""
        _ = workflow_directory

    def get_agent_file_path(self, suffix: str) -> Path:
        """Return a collision-free path under `self.harness_directory` for `(workgroup, agent)`.

        Hex-encoding both names preserves case distinctions on macOS/Windows filesystems and avoids
        path-separator hazards from arbitrary workgroup or agent identifiers.
        """
        return self.member_file_path(
            self.workflow_directory, self.workgroup_name, self.agent_name, suffix
        )

    async def mount_dormant_pane(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        force_full_text: bool = False,
    ) -> PaneLocation:
        """Create or update this member's zero-PTY dormant sidebar pane with its saved transcript."""
        from forersi.agent_runtimes.usage.saved_transcript import (
            member_transcript_signature,
            normalize_transcript_model_label,
            sync_dormant_member_pane,
            workgroup_order,
        )

        target_steps = max(0, int(self.desired_pane_tool_calls))
        resolved_wait = (
            self.current_pane_wait_target
            if initial_state in ("waiting", "queued", "sleeping")
            else ""
        )
        pane_metadata = {
            "forersi_group": self.workgroup_name,
            "forersi_group_order": workgroup_order(self.workgroup_name),
            "forersi_member": self.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
            AGENT_WAIT_TARGET_METADATA_KEY: resolved_wait,
        }
        if self.inner_session_name:
            pane_metadata["forersi_inner_session"] = self.inner_session_name
        model_name, effort_name = self.model_selection()
        model_label = normalize_transcript_model_label(model_name, effort_name)
        live_headless = (
            self.headless_active and self.turn_in_progress and initial_state == "running"
        )
        manager = get_pane_activation_manager(self.terminal_session_name)
        dormant_text_loaded = manager.is_dormant_text_loaded(self.pane_id)
        if not dormant_text_loaded:
            self._pushed_dormant_signature = None
        is_viewed = force_full_text or manager.is_pane_viewed(self.pane_id)
        existing_ready = bool(
            self.pane_id is not None
            and self.terminal_id is not None
            and (self.dormant or self.headless_active)
            and dormant_text_loaded
        )
        desired_sig: tuple[object, ...] | None = None
        if is_viewed:
            tx_sig = await asyncio.to_thread(
                member_transcript_signature,
                self.workflow_directory,
                self.workgroup_name,
                self.agent_name,
            )
            desired_sig = (tx_sig, model_label, live_headless, target_steps)
            if existing_ready and self._pushed_dormant_signature == desired_sig:
                is_viewed = False

        keep_existing = bool(
            self.pane_id is not None and self._pushed_dormant_signature is not None
        )
        can_skip_pane_ensure = existing_ready and (
            keep_existing or self._pushed_placeholder_live == live_headless
        )
        pane = await sync_dormant_member_pane(
            self.terminal_session_name,
            pane_key=self.pane_key,
            working_directory=self.effective_working_directory(),
            workspace_id=workspace_id,
            label=self.pane_label,
            tokens=pane_metadata,
            session_directory=self.workflow_directory,
            workgroup_name=self.workgroup_name,
            agent_name=self.agent_name,
            model_label=model_label,
            live_headless=live_headless,
            hydrate_full=is_viewed,
            tool_calls=target_steps,
            existing_pane_id=self.pane_id,
            existing_terminal_id=self.terminal_id,
            existing_dormant_ready=can_skip_pane_ensure,
            keep_existing_text=keep_existing,
        )
        if desired_sig is not None:
            self._pushed_dormant_signature = desired_sig
            self._pushed_placeholder_live = False
            manager.mark_dormant_text_loaded(pane["pane_id"])
        elif not keep_existing:
            self._pushed_dormant_signature = None
            self._pushed_placeholder_live = live_headless
            manager.mark_dormant_text_loaded(pane["pane_id"])
        if pane.get("created"):
            self.failed_pane_id = pane["terminal_id"]
            if desired_sig is None:
                self._pushed_dormant_signature = None
                self._pushed_placeholder_live = live_headless
        return pane

    async def launch_agent_pane(
        self,
        workspace_id: str,
        command: Sequence[str],
        *,
        initial_state: str,
        is_entry: bool,
    ) -> PaneLocation:
        """Ensure the member's terminal pane and start its CLI process as one shielded unit.

        Called by `open_runtime()` and `attach_live_pane_runtime()` inside `asyncio.shield` so
        `self.pane_id`, `self.terminal_id`, and `self.failed_pane_id` stay synchronized with the
        terminal server if cancelled mid-flight.
        """
        pane = await self.get_pane(workspace_id, command, initial_state=initial_state)
        await self.start_agent_in_pane(pane, command, is_entry=is_entry)
        return pane

    async def get_pane(
        self,
        workspace_id: str,
        command: Sequence[str],
        *,
        initial_state: str,
    ) -> PaneLocation:
        """Create or reuse this member's keyed terminal pane and publish its initial sidebar tokens.

        Records `self.failed_pane_id` whenever a brand-new pane is created so
        `rollback_failed_start` can remove an orphaned pane if startup fails before completion.
        """
        from forersi.agent_runtimes.usage.saved_transcript import workgroup_order

        resolved_wait = (
            self.current_pane_wait_target
            if initial_state in ("waiting", "queued", "sleeping")
            else ""
        )
        pane_metadata = {
            "forersi_group": self.workgroup_name,
            "forersi_group_order": workgroup_order(self.workgroup_name),
            "forersi_member": self.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
            AGENT_WAIT_TARGET_METADATA_KEY: resolved_wait,
        }
        if self.inner_session_name:
            pane_metadata["forersi_inner_session"] = self.inner_session_name
        pane_environment: dict[str, str | None] = {
            CONTEXT_SCOPE_ROOT_ENV: str(self.context_scope_root),
            **self.launch_environment(),
        }
        pane = await ensure_terminal_pane(
            self.terminal_session_name,
            key=self.pane_key,
            working_directory=self.effective_working_directory(),
            workspace_id=workspace_id,
            command=command,
            label=self.pane_label,
            tokens=pane_metadata,
            environment=pane_environment,
        )
        if pane.get("created"):
            self.failed_pane_id = pane["terminal_id"]
        return pane

    async def start_agent_in_pane(
        self,
        pane: PaneLocation,
        command: Sequence[str],
        *,
        is_entry: bool,
    ) -> None:
        """Spawn `command` inside `pane`, bind `pane_id`/`terminal_id`, and tag workspace entry."""
        target = pane["terminal_id"]
        rpc_started = await call_terminal_rpc(
            self.terminal_session_name,
            "agent.start",
            {
                "name": target,
                "kind": self.harness_name,
                "pane_id": pane["pane_id"],
                "managed_executable": command[0],
                "args": list(command[1:]),
            },
        )
        if rpc_started is None:
            await run_terminal(
                [
                    "agent",
                    "start",
                    target,
                    "--kind",
                    self.harness_name,
                    "--pane",
                    pane["pane_id"],
                    "--managed-executable",
                    command[0],
                    "--no-wait",
                    "--",
                    *command[1:],
                ],
                self.terminal_session_name,
                capture_output=True,
            )
        self.pane_id, self.terminal_id = pane["pane_id"], target
        self.dormant = False
        self.headless_active = False
        self._pushed_dormant_signature = None
        self._pushed_placeholder_live = False
        if is_entry and self.inner_session_name is None:
            await report_terminal_metadata(
                self.terminal_session_name,
                "workspace",
                pane["workspace_id"],
                {"forersi_entry": target},
            )

    async def wait_for_terminal_ready(
        self,
        pane: PaneLocation,
        *,
        is_entry: bool,
    ) -> dict[str, object]:
        """Wait for the terminal server to confirm the native CLI in `pane` is interactive-ready."""
        target = pane["terminal_id"]
        is_root_entry = is_entry and self.inner_session_name is None
        wait_params: dict[str, object] = {"target": target, "until_ready": True}
        if not is_root_entry:
            wait_params["timeout_ms"] = self.TERMINAL_READY_TIMEOUT_MS
        rpc_res = await call_terminal_rpc(
            self.terminal_session_name,
            "agent.wait",
            wait_params,
        )
        if rpc_res is not None:
            raw_agent = rpc_res.get("agent")
            agent: dict[str, object] = raw_agent if isinstance(raw_agent, dict) else {}
        else:
            timeout = [] if is_root_entry else ["--timeout", str(self.TERMINAL_READY_TIMEOUT_MS)]
            result = await run_terminal(
                ["agent", "wait", target, "--until-ready", *timeout],
                self.terminal_session_name,
                capture_output=True,
            )
            parsed_agent = json.loads(result.stdout)["result"]["agent"]
            agent = parsed_agent if isinstance(parsed_agent, dict) else {}
        if (agent.get("terminal_id"), agent.get("name"), agent.get("agent")) != (
            target,
            target,
            self.harness_name,
        ):
            raise RuntimeError(f"{self.harness_name} no longer owns pane {pane['pane_id']}.")
        return agent

    async def get_agent(self) -> dict | None:
        """Return the live terminal agent descriptor in O(1) if `self.terminal_id` owns its pane."""
        if self.terminal_id is None or self.dormant or self.headless_active:
            return None
        try:
            rpc_res = await call_terminal_rpc(
                self.terminal_session_name,
                "agent.get",
                {"target": self.terminal_id},
            )
        except subprocess.CalledProcessError:
            return None
        if rpc_res is not None:
            agent = rpc_res.get("agent")
            if (
                isinstance(agent, dict)
                and agent.get("terminal_id") == self.terminal_id == agent.get("name")
                and agent.get("agent") == self.harness_name
            ):
                return agent
            return None
        try:
            result = await run_terminal(
                ["agent", "get", self.terminal_id],
                self.terminal_session_name,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            return None
        agent = json.loads(result.stdout)["result"]["agent"]
        if (
            agent["terminal_id"] == self.terminal_id == agent.get("name")
            and agent.get("agent") == self.harness_name
        ):
            return agent
        return None

    async def remove_failed_pane(self) -> None:
        """Remove a newly created terminal pane left behind by an incomplete `open_runtime()` attempt."""
        if self.failed_pane_id is not None:
            await remove_terminal_pane(
                self.terminal_session_name,
                key=self.pane_key,
                terminal_id=self.failed_pane_id,
            )
            self.failed_pane_id = None

    async def release_runtime(
        self,
        *,
        fast: bool,
        preserve_retired_pane: bool = False,
    ) -> None:
        """Stop the native CLI, remove or convert its pane to dormant `retired`, and unpublish MCP."""
        self._cancel_headless_keepalive_timer()
        await self._cancel_headless_preview_task()
        get_pane_activation_manager(self.terminal_session_name).unregister(self)
        target = self.terminal_id
        try:
            await self.remove_failed_pane()
            await self.stop_agent_runtime(fast=fast)
            kept_retired_pane = False
            if preserve_retired_pane and not fast and bool(self.workspace_id):
                with suppress(OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                    await self.mount_dormant_pane(
                        self.workspace_id,
                        initial_state="retired",
                        force_full_text=True,
                    )
                    self.failed_pane_id = None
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
            self._pushed_dormant_signature = None
            self._pushed_placeholder_live = False
            self.acknowledge_profile_reload()
        finally:
            await self.tool_mcp_host.unpublish(self.tool_mcp)

    async def rollback_failed_start(self) -> None:
        """Tear down partial runtime state, failed panes, and MCP routes after `open_runtime` fails.

        Executes cleanup in reverse acquisition order under a cancellation shield so external
        cancellation cannot strand half-open processes, panes, or MCP routes. The caller re-raises
        the original startup error; a secondary cleanup failure is logged rather than replacing it.
        """

        async def _cleanup() -> None:
            async with AsyncExitStack() as rollback:
                rollback.push_async_callback(self.tool_mcp_host.unpublish, self.tool_mcp)
                rollback.push_async_callback(self.remove_failed_pane)
                # A backend protocol connection can already exist even when pane creation fails.
                await self.stop_agent_runtime(fast=True)

        cleanup_task = asyncio.create_task(_cleanup())
        cancelled = False
        try:
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                cancelled = True
                await cleanup_task
        except Exception as cleanup_error:
            logger.opt(exception=cleanup_error).warning(
                "Could not fully roll back {} after a failed start: {}",
                self.agent_name,
                cleanup_error,
            )
        finally:
            get_pane_activation_manager(self.terminal_session_name).release_turn_permit(self)
            self.pane_id = self.terminal_id = None
        if cancelled:
            raise asyncio.CancelledError

    @classmethod
    async def ensure_ephemeral_standby(
        cls,
        *,
        model: str | None = None,
        session_dir: Path | None = None,
    ) -> bool:
        """Verify `can_open_standby` across the session's enabled OAuth profile pool without mutating global `active.json`."""
        return await cls.can_open_standby(model=model, session_dir=session_dir)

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
        symmetrically across `read_only=False` and `read_only=True` (blind checks pass
        `skill_directories=()` so zero author skills load; explicit read-only skill directories
        remain accessible under each backend's read-only tool restrictions).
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

    @classmethod
    async def run_ephemeral_subagent_with_failover(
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
        max_cost_usd: float | None = None,
        auto_compact_tokens: int = AgentConfig.AUTO_COMPACT_TOKENS,
        context_scope_root: Path | None = None,
    ) -> EphemeralSubagentResult:
        """Execute `run_ephemeral_subagent`, preserving remaining time and USD budget across profile failover.

        Forwards caller-supplied `skill_directories` unchanged across all four backends so blind
        `read_only=True` checks (`skill_directories=()`) mount zero skills and block host personal
        skills while callers passing explicit read-only `skill_directories` get symmetric mounting.
        """
        effective_skill_dirs: tuple[Path, ...] = tuple(skill_directories)
        if max_cost_usd is not None and not cls.supports_ephemeral_budget:
            raise RuntimeError(
                f"Harness {cls.harness_name!r} does not report token usage mid-run and cannot "
                "enforce a USD budget cap."
            )
        started_at = time.monotonic()
        tried_profiles: set[str] = set()
        auth_expired_records: list[tuple[str, float]] = []
        burst_retries = 0
        key_failover_retries = 0
        harness_name = cls.harness_name
        harness_key = normalize_budget_harness_key(harness_name)
        supports_profiles = harness_key in ISOLATED_PROFILE_HARNESSES
        inferred_session = infer_enclosing_session_dir(
            (context_scope_root, cwd, *extra_directories)
        )
        shard_seed = f"{cwd}:{prompt[:256]}"
        prior_usage: EphemeralSubagentResult | None = None
        if supports_profiles and (
            describe_session_auth(harness_key, inferred_session, default_model=model).mode
            != "api_key"
        ):
            enabled_ephemeral = await asyncio.to_thread(
                list_session_enabled_profiles,
                harness_key,
                inferred_session,
            )
            if len(enabled_ephemeral) >= 2:
                schedule_session_pool_quota_probe(
                    inferred_session,
                    harness_key,
                    enabled_ephemeral,
                    model=model,
                )

        total_attempts = 0
        pending_next_profile: str | None = None
        while True:
            total_attempts += 1
            if total_attempts > _MAX_EPHEMERAL_FAILOVER_ATTEMPTS:
                msg = (
                    f"Ephemeral {harness_name} subagent exceeded maximum failover attempts "
                    f"({_MAX_EPHEMERAL_FAILOVER_ATTEMPTS})."
                )
                if prior_usage is not None and _ephemeral_result_has_usage(prior_usage):
                    raise EphemeralSubagentError(msg, partial_result=prior_usage)
                raise RuntimeError(msg)
            auth_mode = describe_session_auth(
                harness_key, inferred_session, default_model=model
            ).mode
            if supports_profiles and auth_mode != "api_key":
                if (
                    pending_next_profile is not None
                    and pending_next_profile != SIGNED_OUT_PROFILE_ID
                    and pending_next_profile not in tried_profiles
                ):
                    current_profile = pending_next_profile
                else:
                    current_profile = select_ephemeral_session_oauth_profile(
                        harness_key,
                        (context_scope_root, cwd, *extra_directories),
                        shard_seed=shard_seed,
                        default_model=model,
                        exclude_profile_ids=tried_profiles,
                    )[0]
                pending_next_profile = None
            elif auth_mode == "api_key":
                pending_next_profile = None
                current_profile = SIGNED_OUT_PROFILE_ID
            else:
                pending_next_profile = None
                current_profile = "default"
            tried_profiles.add(current_profile)
            if timeout_seconds is not None:
                remaining_timeout = timeout_seconds - (time.monotonic() - started_at)
                if remaining_timeout <= 0.0:
                    return merge_ephemeral_results(
                        prior_usage,
                        EphemeralSubagentResult(
                            harness=harness_name,
                            model=model,
                            output="",
                            timed_out=True,
                        ),
                    )
            else:
                remaining_timeout = None

            resolved_model: str | None = None
            if max_cost_usd is not None:
                budget_runtime = cast(BudgetCapableEphemeralRuntime, cls)
                try:
                    resolved_model = await budget_runtime.resolve_ephemeral_model(
                        executable,
                        model=model,
                        timeout_seconds=remaining_timeout,
                        context_scope_root=inferred_session or context_scope_root or cwd,
                    )
                except TimeoutError as exc:
                    if (
                        timeout_seconds is not None
                        and (time.monotonic() - started_at) >= timeout_seconds
                    ):
                        return merge_ephemeral_results(
                            prior_usage,
                            EphemeralSubagentResult(
                                harness=harness_name,
                                model=model,
                                output="",
                                timed_out=True,
                            ),
                        )
                    raise RuntimeError(
                        f"Timed out resolving effective {harness_name} model before USD budget check."
                    ) from exc
                if resolved_model is None or resolve_model_pricing(resolved_model) is None:
                    clean_requested = model.strip() if model and model.strip() else None
                    model_label = (
                        repr(resolved_model)
                        if resolved_model
                        else (
                            repr(clean_requested)
                            if clean_requested
                            else f"default {harness_name} model"
                        )
                    )
                    raise unpriced_budget_model_error(model_label)
                spent_so_far = (
                    prior_usage.accumulated_cost_usd
                    if prior_usage is not None and prior_usage.accumulated_cost_usd is not None
                    else 0.0
                )
                remaining_budget = max_cost_usd - spent_so_far
                if remaining_budget <= 0.0:
                    if prior_usage is not None:
                        return replace(prior_usage, output="", budget_exceeded=True)
                    return EphemeralSubagentResult(
                        harness=harness_name,
                        model=resolved_model or model,
                        output="",
                        budget_exceeded=True,
                    )
                if timeout_seconds is not None:
                    remaining_timeout = timeout_seconds - (time.monotonic() - started_at)
                    if remaining_timeout <= 0.0:
                        return merge_ephemeral_results(
                            prior_usage,
                            EphemeralSubagentResult(
                                harness=harness_name,
                                model=resolved_model or model,
                                output="",
                                timed_out=True,
                            ),
                        )
            else:
                remaining_budget = None

            try:
                if remaining_budget is not None:
                    attempt_result = await cast(
                        BudgetCapableEphemeralRuntime, cls
                    ).run_ephemeral_subagent(
                        executable,
                        prompt=prompt,
                        cwd=cwd,
                        model=model,
                        effort=effort,
                        timeout_seconds=remaining_timeout,
                        extra_directories=extra_directories,
                        skill_directories=effective_skill_dirs,
                        read_only=read_only,
                        max_cost_usd=remaining_budget,
                        auto_compact_tokens=auto_compact_tokens,
                        context_scope_root=context_scope_root,
                        profile_id=current_profile if supports_profiles else None,
                    )
                else:
                    attempt_result = await cls.run_ephemeral_subagent(
                        executable,
                        prompt=prompt,
                        cwd=cwd,
                        model=model,
                        effort=effort,
                        timeout_seconds=remaining_timeout,
                        extra_directories=extra_directories,
                        skill_directories=effective_skill_dirs,
                        read_only=read_only,
                        auto_compact_tokens=auto_compact_tokens,
                        context_scope_root=context_scope_root,
                        profile_id=current_profile if supports_profiles else None,
                    )
                return merge_ephemeral_results(prior_usage, attempt_result)
            except ToolError as error:
                if isinstance(error, EphemeralSubagentError) and error.partial_result is not None:
                    prior_usage = merge_ephemeral_results(prior_usage, error.partial_result)
                if (
                    max_cost_usd is not None
                    and prior_usage is not None
                    and (prior_usage.accumulated_cost_usd or 0.0) > max_cost_usd
                ):
                    return replace(prior_usage, output="", budget_exceeded=True)
                if (
                    timeout_seconds is not None
                    and (time.monotonic() - started_at) >= timeout_seconds
                ):
                    return merge_ephemeral_results(
                        prior_usage,
                        EphemeralSubagentResult(
                            harness=harness_name,
                            model=model,
                            output="",
                            timed_out=True,
                        ),
                    )
                detail = str(error)
                if is_burst_rate_limit_fault(detail) and burst_retries < 4:
                    burst_retries += 1
                    base_retry_delay = max(
                        _MIN_EPHEMERAL_BURST_BACKOFF_SECONDS,
                        parse_burst_retry_delay_seconds(detail)
                        or min(45.0, 10.0 * (2 ** (burst_retries - 1))),
                    )
                    retry_delay = max(
                        _MIN_EPHEMERAL_BURST_BACKOFF_SECONDS,
                        base_retry_delay * random.uniform(0.85, 1.30),
                    )
                    if (
                        timeout_seconds is None
                        or (time.monotonic() - started_at) + retry_delay < timeout_seconds
                    ):
                        logger.warning(
                            "Ephemeral {} subagent hit per-minute burst rate limit on profile '{}' "
                            "(retry {}/4 in {:.1f}s): {}",
                            harness_name,
                            current_profile,
                            burst_retries,
                            retry_delay,
                            detail[:240],
                        )
                        await asyncio.sleep(retry_delay)
                        tried_profiles.discard(current_profile)
                        continue
                is_quota_fault, is_auth_fault = classify_profile_quota_or_auth_fault(detail)
                if is_quota_fault or is_auth_fault:
                    session_snap = describe_session_auth(
                        harness_key, inferred_session, default_model=model
                    )
                    if (
                        session_snap.mode == "api_key"
                        and session_snap.source == "file"
                        and inferred_session is not None
                        and len(session_snap.all_keys) > 1
                        and key_failover_retries < len(session_snap.all_keys) - 1
                    ):
                        prior_healthy_fps = {
                            entry.fingerprint for entry in session_snap.healthy_keys
                        }
                        report = await probe_session_api_key_pool(
                            harness_key,
                            inferred_session,
                            default_model=model,
                            use_cache=False,
                            persist_quarantine=True,
                        )
                        next_healthy_fps = {entry.fingerprint for entry in report.healthy_entries}
                        if next_healthy_fps and next_healthy_fps != prior_healthy_fps:
                            key_failover_retries += 1
                            tried_profiles.discard(current_profile)
                            if key_failover_retries > 1:
                                await asyncio.sleep(0.5)
                            continue
                    if (
                        supports_profiles
                        and session_snap.mode != "api_key"
                        and not (
                            session_snap.mode == "default"
                            and has_explicit_env_credentials(harness_key)
                        )
                        and current_profile != SIGNED_OUT_PROFILE_ID
                    ):
                        now = time.time()
                        live_model = (
                            prior_usage.model
                            if prior_usage is not None and prior_usage.model
                            else (resolved_model or model)
                        )
                        await asyncio.to_thread(
                            record_profile_quota_exhausted,
                            harness_key,
                            current_profile,
                            model=None if is_auth_fault else model,
                            runtime_model=None if is_auth_fault else live_model,
                            reason=detail,
                            resets_at=(
                                None
                                if is_auth_fault
                                else extract_quota_reset_timestamp(detail, now=now)
                            ),
                            auth_expired=is_auth_fault,
                            now=now,
                        )
                        if is_auth_fault:
                            auth_expired_records.append((current_profile, now))
                            target_model = live_model or model
                        else:
                            exhausted_key = resolve_quota_exhaustion_key(
                                harness_key,
                                model,
                                runtime_model=live_model,
                                reason=detail,
                            )
                            target_model = (
                                live_model
                                or model
                                or (exhausted_key if exhausted_key != "*" else None)
                            )
                        next_profile = select_ephemeral_session_oauth_profile(
                            harness_key,
                            (context_scope_root, cwd, *extra_directories),
                            shard_seed=shard_seed,
                            default_model=target_model,
                            exclude_profile_ids=tried_profiles,
                            allow_unassessed_fallback=False,
                            now=now,
                        )[0]
                        if (
                            next_profile
                            and next_profile != SIGNED_OUT_PROFILE_ID
                            and next_profile not in tried_profiles
                        ):
                            pending_next_profile = next_profile
                            if len(tried_profiles) > 1:
                                await asyncio.sleep(0.5)
                            continue
                        for expired_pid, recorded_now in auth_expired_records:
                            await asyncio.to_thread(
                                clear_profile_quota_exhaustion,
                                harness_key,
                                expired_pid,
                                exact_key="*",
                                max_exhausted_at=recorded_now,
                                now=recorded_now,
                            )
                if prior_usage is not None and _ephemeral_result_has_usage(prior_usage):
                    raise EphemeralSubagentError(
                        str(error),
                        partial_result=prior_usage,
                    ) from error
                raise


def member_pane_key(workgroup_name: str, agent_name: str) -> str:
    """Return the canonical managed pane key shared across live, dormant, and saved member views."""
    return f"forersi.agent/{quote(workgroup_name, safe='')}/{quote(agent_name, safe='')}"


def parse_member_pane_key(pane_key: str) -> tuple[str, str] | None:
    """Decode `(workgroup_name, agent_name)` from a canonical `member_pane_key` string."""
    if not pane_key.startswith("forersi.agent/"):
        return None
    raw_group, sep, raw_agent = pane_key.removeprefix("forersi.agent/").partition("/")
    if not sep or not raw_group or not raw_agent or "/" in raw_agent:
        return None
    return (unquote(raw_group), unquote(raw_agent))


def _ephemeral_result_has_usage(result: EphemeralSubagentResult) -> bool:
    """Return whether `result` recorded any non-zero token counts or USD cost."""
    return (
        (
            max(0, result.input_tokens)
            + max(0, result.cache_read_tokens)
            + max(0, result.cache_write_tokens)
            + max(0, result.output_tokens)
        )
        > 0
        or (result.provider_cost_usd is not None and result.provider_cost_usd > 0.0)
        or (result.accumulated_cost_usd is not None and result.accumulated_cost_usd > 0.0)
    )


def resolve_ephemeral_subagent_auth(
    harness_key: str,
    *,
    cwd: Path,
    context_scope_root: Path | None,
    extra_directories: Sequence[Path],
    prompt: str,
    model: str | None,
    profile_id: str | None,
) -> tuple[SessionApiKeyEntry | None, Path | None, str | None, dict[str, str | None]]:
    """Resolve `(key_entry, session_dir, effective_profile_id, key_overrides)` for ephemeral turns."""
    shard_seed = f"{cwd}:{prompt[:256]}"
    scope_paths = (context_scope_root, cwd, *extra_directories)
    auth_mode, key_entry, session_dir = select_ephemeral_session_api_key(
        harness_key,
        scope_paths,
        shard_seed=shard_seed,
        default_model=model,
    )
    if auth_mode == "api_key" and key_entry is None:
        raise ToolError(
            f"Session API key pool for {harness_key!r} has no healthy API keys remaining; "
            "refusing to fall back to host OAuth credentials."
        )
    effective_profile = (
        None
        if key_entry is not None
        else (
            profile_id
            if profile_id is not None
            else select_ephemeral_session_oauth_profile(
                harness_key,
                scope_paths,
                shard_seed=shard_seed,
                default_model=model,
            )[0]
        )
    )
    key_overrides = session_key_launch_overrides(
        harness_key,
        session_dir,
        entry=key_entry,
        auth_mode=auth_mode,
    )
    return key_entry, session_dir, effective_profile, key_overrides


def tail_has_closing_assistant_reply(path: Path, *, max_bytes: int = 32768) -> bool:
    """Return True when the latest message in JSONL transcript `path` is a tool-free assistant reply."""
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        offset = max(0, size - max_bytes)
        handle.seek(offset)
        chunk = handle.read().decode("utf-8", errors="ignore")
    lines = chunk.splitlines()
    if offset > 0 and lines:
        lines = lines[1:]
    for raw in reversed(lines):
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
        role = msg.get("role") or entry.get("type")
        if role in ("user", "toolResult"):
            return False
        if role not in ("assistant", "agent"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return bool(content.strip())
        if isinstance(content, list):
            if any(
                isinstance(block, dict)
                and block.get("type") in ("tool_use", "toolCall", "server_tool_use")
                for block in content
            ):
                return False
            return any(
                (isinstance(block, str) and block.strip())
                or (isinstance(block, dict) and str(block.get("text") or "").strip())
                for block in content
            )
        return False
    return False
