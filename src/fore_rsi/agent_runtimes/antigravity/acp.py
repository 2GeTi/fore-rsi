# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Drive a single native Antigravity conversation over its private ACP connection."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION, Client, RequestError, schema, spawn_agent_process
from acp.client import ClientSideConnection


class AgyConnection:
    """Own one agy process and receive its native turn acknowledgements."""

    def __init__(self, display: Callable[[str], None]) -> None:
        """Bind the pane's output sink before starting its process."""
        self.display = display
        self.session_id: str | None = None
        self.connection: ClientSideConnection | None = None
        self.resources = AsyncExitStack()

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
    ) -> str:
        """Create or load this member's conversation and return its native ID."""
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
            connection, _ = await self.resources.enter_async_context(process)
            self.connection = connection
            initialization = await connection.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_info=schema.Implementation(
                    name="fore-rsi", version=version("fore-rsi")
                ),
                client_capabilities=schema.ClientCapabilities(
                    elicitation=schema.ElicitationCapabilities(
                        form=schema.ElicitationFormCapabilities()
                    ),
                ),
            )
            capabilities = initialization.agent_capabilities
            if initialization.protocol_version != PROTOCOL_VERSION or capabilities is None:
                raise RuntimeError(f"Unsupported ACP version: {initialization.protocol_version}")
            if session_id is not None and not capabilities.load_session:
                raise RuntimeError("Antigravity ACP cannot load a native conversation.")

            # Select a provider explicitly instead of using a cached personal session.
            adc = environment.get("AGY_ADC_AUTH", "").lower() == "true"
            await connection.authenticate(
                method_id="agent-platform" if adc else "gemini-api-key"
            )
            session_parameters: dict[str, Any] = {
                "cwd": str(cwd),
                "mcp_servers": [schema.McpServerStdio(**mcp_server, env=[])],
                "additional_directories": [str(path) for path in additional_directories]
                or None,
            }
            if system_prompt:
                extension = (capabilities.field_meta or {}).get("antigravity", {})
                if not extension.get("systemPrompt", {}).get("append"):
                    raise RuntimeError(
                        "Antigravity does not support role instructions."
                    )
                # The SDK maps extension kwargs into the request's _meta object.
                session_parameters["antigravity"] = {"systemPrompt": {"append": system_prompt}}

            if session_id is None:
                self.session_id = (await connection.new_session(**session_parameters)).session_id
            else:
                # load replays history before returning: display only the requested ID.
                self.session_id = session_id
                await connection.load_session(session_id=session_id, **session_parameters)

            # A model change refreshes the available thought levels.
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
            await self.resources.aclose()
            raise

    async def prompt(self, message: str) -> None:
        """Wait for a submitted turn; a concurrent prompt steers the native turn."""
        if self.connection is None or self.session_id is None:
            raise RuntimeError(
                "Open the Antigravity member before submitting a prompt."
            )
        try:
            response = await self.connection.prompt(
                session_id=self.session_id,
                prompt=[schema.TextContentBlock(text=message)],
            )
        except RequestError as error:
            raise RuntimeError(f"Antigravity prompt failed: {error}") from error
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"Antigravity turn ended: {response.stop_reason}.")

    async def cancel(self) -> None:
        """Interrupt this conversation's native turn without touching operator input."""
        if self.connection is not None and self.session_id is not None:
            await self.connection.cancel(session_id=self.session_id)

    async def close(self) -> None:
        """Release the native session and reap its process, keeping its history."""
        connection, self.connection = self.connection, None
        session_id, self.session_id = self.session_id, None
        try:
            if connection is not None and session_id is not None:
                # A stuck worker cannot keep the process alive during workflow shutdown.
                async with asyncio.timeout(5):
                    await connection.close_session(session_id=session_id)
        finally:
            await self.resources.aclose()

    async def session_update(
        self, session_id: str, update: Any, **_metadata: Any
    ) -> None:
        """Render this member's text and tool progress in its own pane."""
        if session_id != self.session_id:
            return
        match update:
            case schema.AgentMessageChunk(content=schema.TextContentBlock(text=text)):
                self.display(text)
            case schema.ToolCallStart() | schema.ToolCallProgress() if (
                update.title or update.status
            ):
                name = update.title or update.tool_call_id
                self.display(f"\n[{update.status or 'tool'}] {name}\n")

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **_metadata: Any,
    ) -> schema.RequestPermissionResponse:
        """Decline tool actions that still require an operator's authorization."""
        if session_id == self.session_id:
            name = tool_call.title or tool_call.tool_call_id
            self.display(f"\nPermission required: {name}\n")
        return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome())

    async def create_elicitation(
        self,
        message: str,
        mode: Any,
        **_metadata: Any,
    ) -> schema.DeclineElicitationResponse:
        """Decline a native question form instead of inventing an operator response."""
        return schema.DeclineElicitationResponse()
