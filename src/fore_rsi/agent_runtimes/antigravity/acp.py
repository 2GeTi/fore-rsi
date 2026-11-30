# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Private stdio ACP client owning one `agy acp --process-per-session` subprocess."""

import asyncio
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION, Client, RequestError, schema, spawn_agent_process
from acp.client import ClientSideConnection
from loguru import logger

USER_REQUEST_OPEN = "<USER_REQUEST>"
USER_REQUEST_CLOSE = "</USER_REQUEST>"
MCP_TOOL_PREFIX_PATTERN = re.compile(
    r"^(?:mcp__.+?__|mcp_(?:frsi_[0-9a-f]+|fore_rsi_[0-9a-f]+|[^_]+)_)"
)
MAX_TRACKED_TOOL_CALLS = 512


class AgyConnection:
    """Manage one `agy acp` process, session configuration, prompts, and ACP client callbacks.

    Owned by `AntigravityAgentRuntime`. Implements the ACP `Client` callback methods
    (`session_update`, `request_permission`, `create_elicitation`) to stream output into the
    member's panel, auto-approve only the workflow's own MCP tools, and decline unattended prompts.

    ACP session startup sequence (`open`):
        spawn `agy acp --stdio --process-per-session`
            --> `initialize` (verify PROTOCOL_VERSION and `load_session` / `systemPrompt.append` capabilities)
            --> [AGY_ADC_AUTH or GEMINI_API_KEY] `authenticate(method_id=...)`
            --> `session_id is None`?
                +-- True  --> `new_session(cwd, mcp_servers, additional_directories, antigravity=...)`
                +-- False --> `load_session(session_id, ...)`
            --> apply `set_config_option("model")` then `set_config_option("thought_level")`
            --> return bound `session_id`
    """

    def __init__(self, display: Callable[[str], None]) -> None:
        """Bind `display` callback used to forward streamed chunks and tool updates to the panel."""
        self.display = display
        self.session_id: str | None = None
        self.mcp_server_name: str | None = None
        self.connection: ClientSideConnection | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.resources = AsyncExitStack()
        self.context_used = 0
        self.context_size: int | None = None
        self.has_compact_command = False
        self.last_compacted_used: int | None = None
        self.loading_session = False
        self.suppress_load_replay = False
        self.seen_tool_calls: deque[str] = deque(maxlen=MAX_TRACKED_TOOL_CALLS)
        self.failed_tool_calls: deque[str] = deque(maxlen=MAX_TRACKED_TOOL_CALLS)

    # -------------------------------------------------------------------------
    # Session lifecycle (open, prompt, cancel, close, and credential probes)
    # -------------------------------------------------------------------------

    async def open(
        self,
        executable: Path,
        *,
        cwd: Path,
        environment: Mapping[str, str],
        session_id: str | None,
        mcp_server: dict[str, Any],
        system_prompt: str | None,
        model: str | None,
        effort: str | None,
        additional_directories: Sequence[Path] = (),
        suppress_load_replay: bool = False,
    ) -> str:
        """Spawn `agy acp`, open or load `session_id`, apply model/effort, and return `session_id`.

        Called by `AntigravityAgentRuntime.open_conversation()`. When `suppress_load_replay` is
        `True` (such as reconnecting after `capture_fork_snapshot()`), message and tool chunks
        streamed during `load_session` are suppressed so an already-populated transcript buffer is
        not duplicated. Closes the spawned subprocess via `self.resources` if any handshake fails.
        """
        if self.connection is not None:
            raise RuntimeError("This member already owns an ACP connection.")
        process = spawn_agent_process(
            cast(Client, self),
            str(executable),
            "acp",
            "--stdio",
            "--process-per-session",
            env=environment,
            cwd=cwd,
            transport_kwargs={"stderr": None},
        )
        try:
            connection, agent_process = await self.resources.enter_async_context(process)
            self.connection = connection
            self.process = agent_process
            initialization = await connection.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_info=schema.Implementation(
                    name="fore-rsi", version=version("fore-rsi")
                ),
                client_capabilities=schema.ClientCapabilities(
                    # Omit `elicitation` so `agy acp` skips interactive `ask_question` form prompts.
                    session=schema.ClientSessionCapabilities(
                        compaction=schema.CompactionCapabilities()
                    ),
                ),
            )
            capabilities = initialization.agent_capabilities
            if initialization.protocol_version != PROTOCOL_VERSION or capabilities is None:
                raise RuntimeError(
                    f"Unsupported ACP version: {initialization.protocol_version}"
                )
            if session_id is not None and not capabilities.load_session:
                raise RuntimeError("Antigravity ACP cannot load a native conversation.")

            if environment.get("AGY_ADC_AUTH", "").lower() == "true":
                await connection.authenticate(method_id="agent-platform")
            elif environment.get("GEMINI_API_KEY"):
                await connection.authenticate(method_id="gemini-api-key")

            self.mcp_server_name = str(mcp_server["name"])
            session_parameters: dict[str, Any] = {
                "cwd": str(cwd),
                "mcp_servers": [schema.McpServerStdio(**mcp_server, env=[])],
                "additional_directories": [str(path) for path in additional_directories] or None,
            }
            if system_prompt:
                extension = (capabilities.field_meta or {}).get("antigravity", {})
                if not extension.get("systemPrompt", {}).get("append"):
                    raise RuntimeError("Antigravity does not support role instructions.")
                # Extra keyword arguments are serialized under `_meta` by the ACP SDK.
                session_parameters["antigravity"] = {"systemPrompt": {"append": system_prompt}}

            if session_id is None:
                self.session_id = (await connection.new_session(**session_parameters)).session_id
            else:
                # Bind `self.session_id` before `load_session` so replayed history chunks stream to the panel.
                self.session_id = session_id
                self.loading_session = True
                self.suppress_load_replay = suppress_load_replay
                try:
                    await connection.load_session(session_id=session_id, **session_parameters)
                finally:
                    self.loading_session = False
                    self.suppress_load_replay = False

            # Set `model` before `thought_level` because switching models updates valid effort choices.
            for option, value in (("model", model), ("thought_level", effort)):
                if value is None:
                    continue
                selection = await connection.set_config_option(
                    config_id=option,
                    session_id=self.session_id,
                    value=value,
                )
                if not any(
                    item.id == option and item.current_value == value
                    for item in selection.config_options
                ):
                    raise ValueError(f"Antigravity did not select {option}={value!r}.")
            return self.session_id
        except BaseException:
            self.session_id = None
            self.connection = None
            self.process = None
            await self.resources.aclose()
            raise

    def is_running(self) -> bool:
        """Return whether the `agy acp` subprocess and client connection are both active."""
        return (
            self.connection is not None
            and self.process is not None
            and self.process.returncode is None
        )

    async def prompt(self, message: str) -> None:
        """Submit `message` to `self.session_id` and await `end_turn` completion.

        Called by `AntigravityAgentRuntime.run_prompt()`. When invoked while another `prompt()` is
        in flight, ACP steers the active native turn.
        """
        if self.connection is None or self.session_id is None:
            raise RuntimeError("Open the Antigravity member before submitting a prompt.")
        try:
            response = await self.connection.prompt(
                session_id=self.session_id,
                prompt=[schema.TextContentBlock(text=message)],
            )
        except (RequestError, OSError, EOFError, asyncio.IncompleteReadError) as error:
            raise RuntimeError(f"Antigravity prompt failed: {error}") from error
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"Antigravity turn ended: {response.stop_reason}.")

    async def compact_if_needed(
        self,
        *,
        context_window_tokens: int,
        auto_compact_percent: int,
    ) -> None:
        """Compact via ACP `/compact` when a `> 1M` model reaches `auto_compact_percent` of `target`.

        Called by `AntigravityAgentRuntime.run_prompt()` while holding `ordinary_turn` when the
        operator has not set `AGY_CLI_AUTO_COMPACT_OVERRIDE`. Models with `context_size <= 1M`
        rely exclusively on `AGY_CLI_AUTO_COMPACT_OVERRIDE=80%` so they never double-compact,
        while models exceeding `context_window_tokens` (such as Gemini 1,048,576) are clamped to
        the `context_window_tokens` budget post-turn.
        """
        if (
            self.connection is None
            or self.session_id is None
            or not self.has_compact_command
            or self.context_size is None
            or self.context_size <= context_window_tokens
            or self.context_used <= 0
        ):
            return
        effective_window = min(self.context_size, context_window_tokens)
        threshold = effective_window * auto_compact_percent // 100
        if self.context_used < threshold or self.context_used == self.last_compacted_used:
            return
        attempted_used = self.context_used
        self.display("\n[compact] Summarizing conversation context...\n")
        try:
            await self.connection.prompt(
                session_id=self.session_id,
                prompt=[schema.TextContentBlock(text="/compact")],
            )
        except RequestError as error:
            logger.warning("Antigravity post-turn compaction failed: {}", error)
            self.last_compacted_used = attempted_used
            return
        self.last_compacted_used = self.context_used

    async def cancel(self) -> None:
        """Send an ACP `cancel` notification to interrupt the active turn on `self.session_id`."""
        if self.connection is not None and self.session_id is not None:
            await self.connection.cancel(session_id=self.session_id)

    async def close(self) -> None:
        """Close the ACP session (with a 5-second bound) and reap the `agy` subprocess."""
        connection, self.connection = self.connection, None
        session_id, self.session_id = self.session_id, None
        process, self.process = self.process, None
        try:
            if (
                connection is not None
                and session_id is not None
                and (process is None or process.returncode is None)
            ):
                # Bound graceful session close so a hung or crashed worker cannot stall teardown.
                try:
                    async with asyncio.timeout(5):
                        await connection.close_session(session_id=session_id)
                except (
                    TimeoutError,
                    RequestError,
                    OSError,
                    EOFError,
                    asyncio.IncompleteReadError,
                ) as error:
                    logger.debug("Antigravity ACP close_session skipped: {}", error)
        finally:
            await self.resources.aclose()

    @classmethod
    async def check_auth_method(
        cls,
        executable: Path,
        environment: Mapping[str, str],
        *,
        method_id: str,
    ) -> bool:
        """Probe whether `agy acp` accepts `authenticate(method_id=...)` within 20 seconds.

        Called by `AntigravityAgentRuntime.ensure_authenticated()` for ADC and `GEMINI_API_KEY` modes.
        """
        probe = cls(lambda _text: None)
        process = spawn_agent_process(
            cast(Client, probe),
            str(executable),
            "acp",
            "--stdio",
            "--process-per-session",
            env=environment,
            cwd=Path.cwd(),
            transport_kwargs={"stderr": asyncio.subprocess.DEVNULL},
        )
        try:
            async with asyncio.timeout(20), process as (connection, _):
                await connection.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_info=schema.Implementation(
                        name="fore-rsi", version=version("fore-rsi")
                    ),
                )
                await connection.authenticate(method_id=method_id)
                return True
        except (OSError, RequestError, TimeoutError, RuntimeError):
            return False

    # -------------------------------------------------------------------------
    # ACP `Client` callbacks invoked by `ClientSideConnection`
    # -------------------------------------------------------------------------

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **_metadata: Any,
    ) -> None:
        """Record command/usage telemetry and forward streamed output chunks to `self.display`."""
        if self.connection is None:
            return
        if self.session_id is None:
            # `new_session` streams initial `AvailableCommandsUpdate` and `UsageUpdate` frames
            # before returning the allocated `session_id` response.
            self.session_id = session_id
        elif session_id != self.session_id:
            return
        match update:
            case schema.AvailableCommandsUpdate(available_commands=commands):
                self.has_compact_command = any(command.name == "compact" for command in commands)
                return
            case schema.UsageUpdate(used=used, size=size):
                if self.last_compacted_used is not None and (
                    used < self.last_compacted_used or size != self.context_size
                ):
                    self.last_compacted_used = None
                self.context_used = used
                self.context_size = size
                return

        if self.loading_session and self.suppress_load_replay:
            return

        match update:
            case schema.UserMessageChunk(content=schema.TextContentBlock(text=text)) if (
                self.loading_session
            ):
                if prompt := extract_user_request(text):
                    self.display(f"\n> {prompt}\n")
            case schema.AgentMessageChunk(content=schema.TextContentBlock(text=text)):
                self.display(text)
            case schema.ToolCallStart() | schema.ToolCallProgress():
                summary = tool_call_summary(update, mcp_server_name=self.mcp_server_name)
                if not summary:
                    return
                call_id = update.tool_call_id
                if call_id not in self.seen_tool_calls:
                    self.seen_tool_calls.append(call_id)
                    if update.status == "failed":
                        self.failed_tool_calls.append(call_id)
                        self.display(f"\n  • {summary} (failed)\n")
                    else:
                        self.display(f"\n  • {summary}\n")
                elif update.status == "failed" and call_id not in self.failed_tool_calls:
                    self.failed_tool_calls.append(call_id)
                    self.display(f"\n  • {summary} (failed)\n")

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **_metadata: Any,
    ) -> schema.RequestPermissionResponse:
        """Auto-approve tools on this workflow's `mcp_server_name` and deny all other prompts."""
        if session_id == self.session_id and self.mcp_server_name:
            prefixes = (
                f"mcp_{self.mcp_server_name}_",
                f"mcp__{self.mcp_server_name}__",
                f"{self.mcp_server_name}:",
                f"{self.mcp_server_name}/",
            )
            if (tool_call.name or "").startswith(prefixes):
                for option in options:
                    if option.kind in ("allow_once", "allow_always"):
                        return schema.RequestPermissionResponse(
                            outcome=schema.AllowedOutcome(option_id=option.option_id),
                        )
        if session_id == self.session_id:
            label = format_tool_label(
                tool_call.title or tool_call.name or tool_call.tool_call_id,
                mcp_server_name=self.mcp_server_name,
            )
            self.display(f"\n  • Permission denied: {label}\n")
        return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome())

    async def create_elicitation(
        self,
        message: str,
        mode: Any,
        **_metadata: Any,
    ) -> schema.DeclineElicitationResponse:
        """Decline interactive ACP elicitation forms during unattended workflow execution."""
        return schema.DeclineElicitationResponse()


def extract_user_request(content: str) -> str:
    """Extract the inner prompt from `<USER_REQUEST>...</USER_REQUEST>`, or strip `content`."""
    start = content.find(USER_REQUEST_OPEN)
    if start != -1:
        inner_start = start + len(USER_REQUEST_OPEN)
        end = content.find(USER_REQUEST_CLOSE, inner_start)
        if end != -1:
            return content[inner_start:end].strip()
    return content.strip()


def format_tool_label(raw_name: str, *, mcp_server_name: str | None = None) -> str:
    """Strip MCP server namespace prefixes (`mcp_<server>_`, `<server>:`) from `raw_name`."""
    cleaned = raw_name.strip()
    if mcp_server_name:
        for prefix in (
            f"mcp_{mcp_server_name}_",
            f"mcp__{mcp_server_name}__",
            f"{mcp_server_name}:",
            f"{mcp_server_name}/",
        ):
            if cleaned.startswith(prefix):
                return cleaned.removeprefix(prefix)
    return MCP_TOOL_PREFIX_PATTERN.sub("", cleaned)


def tool_call_summary(
    update: schema.ToolCallStart | schema.ToolCallProgress,
    *,
    mcp_server_name: str | None = None,
) -> str:
    """Derive a concise `agy`-style step summary for an ACP tool call event."""
    if isinstance(update.raw_input, Mapping):
        raw_summary = update.raw_input.get("toolSummary")
        if isinstance(raw_summary, str) and raw_summary.strip():
            return raw_summary.strip()
    candidate = update.title or update.name
    if not candidate and update.status in ("completed", "failed"):
        candidate = update.tool_call_id
    return format_tool_label(candidate, mcp_server_name=mcp_server_name) if candidate else ""
