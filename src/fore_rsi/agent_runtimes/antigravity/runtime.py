# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Run operator intake in agy and dispatch work to individually bound native ACP sessions."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self
from uuid import UUID

from starlette.requests import Request
from starlette.responses import Response, StreamingResponse

from fore_rsi.agent_runtimes.base_runtime import AgentRuntime, MessageDeliveryMode
from fore_rsi.agent_runtimes.installation import get_or_install_cli
from fore_rsi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from fore_rsi.config import AgentConfig
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.terminal import run_terminal

from .acp import AgyConnection
from .native_fork import fork_conversation
from .native_status import status_line_environment, status_line_settings
from .profile import prepare_profile


class AntigravityAgentRuntime(AgentRuntime):
    """Own one native conversation; only its ACP connection or its operator TUI writes to it."""

    harness_name = "agy"  # Canonical agent kind reported by the terminal.

    def __init__(
        self, agent_config: AgentConfig, workflow_directory: Path, *, workgroup_name: str,
        agent_name: str, tool_mcp_host: ToolMcpHost, tools: Sequence[AgentTool] = (),
    ) -> None:
        super().__init__(agent_config, workflow_directory, workgroup_name=workgroup_name, agent_name=agent_name,
                         tool_mcp_host=tool_mcp_host, tools=tools)
        self.tool_mcp.custom_route("/panel", methods=["GET"])(self.open_panel)
        self.tool_mcp.custom_route("/panel", methods=["POST"])(self.panel_input)
        self.native_entry = False
        self.entry_workspace = self.get_agent_file_path(".workspace").resolve()
        self.instructions: str | None = None
        self.native_environment: dict[str, str] = {}
        self.server_name = ""
        self.conversation_id: str | None = None
        self.connection: AgyConnection | None = None
        self.panel_output: asyncio.Queue[str | None] | None = None
        self.panel_connected = asyncio.Event()
        self.ordinary_turn = asyncio.Lock()
        self.workflow_turns: list[asyncio.Task[None]] = []
        self.operator_turn: asyncio.Task[None] | None = None

    async def start(
        self, workspace_id: str, *, initial_state: str, is_entry: bool = False, interactive_entry: bool = False,
        system_prompt: str | None = None, fork_source: Self | None = None,
    ) -> None:
        """Keep the human entry in the native composer; automated members share no input buffer with it."""
        self.native_environment, self.server_name = prepare_profile(self.harness_directory)
        self.instructions = system_prompt
        self.native_entry = interactive_entry
        if self.native_entry:
            write_private_text(self.entry_workspace / "AGENTS.md", system_prompt or "")
            servers = {self.server_name: self.tool_stdio_server()}
            write_private_text(self.entry_workspace / ".agents" / "mcp_config.json", json.dumps({"mcpServers": servers}))
        await super().start(workspace_id, initial_state=initial_state, is_entry=is_entry,
                            interactive_entry=interactive_entry, system_prompt=system_prompt, fork_source=fork_source)

    async def open_conversation(self) -> None:
        """Open a new or explicitly saved native conversation with this member's tools."""
        record = self.get_agent_file_path(".id")
        if record.is_file():
            self.conversation_id = str(UUID(record.read_text(encoding="utf-8").strip()))
        if self.native_entry:
            return
        connection = self.connection = AgyConnection(self.display)
        server = {"name": self.server_name, **self.tool_stdio_server()}
        executable = await self.ensure_installed()
        try:
            # No task budget is running yet during batch Coordinator startup.
            async with asyncio.timeout(90):
                session_id = await connection.open(
                    executable, cwd=Path.cwd(), environment=dict(os.environ) | self.native_environment,
                    session_id=self.conversation_id, mcp_server=server, system_prompt=self.instructions,
                    model=self.agent_config.model, effort=self.agent_config.effort,
                    additional_directories=[self.workflow_directory.resolve()],
                )
        except TimeoutError as error:
            raise RuntimeError("Timed out opening the Antigravity ACP conversation.") from error
        self.conversation_id = str(UUID(session_id))
        write_private_text(record, self.conversation_id + "\n")

    async def fork_from(self, seed: Self) -> None:
        """Fork the pinned idle seed in a private TUI, then hand only the confirmed child to ACP."""
        if self.native_entry or self.harness_directory != seed.harness_directory:
            raise ValueError("An Antigravity fork must belong to the same workflow and have its own ACP member.")
        record = self.get_agent_file_path(".id")
        if record.exists():
            raise FileExistsError(f"Antigravity member already has a conversation: {self.session_display_name}")
        if not seed.conversation_id or seed.workflow_turns or seed.operator_turn is not None:
            raise RuntimeError("Forking requires an identified, settled Antigravity conversation.")
        async with seed.message_lock:
            # Release the retained writer before a second agy process reopens the
            # parent. Its history and read-only pane outlive the ACP connection.
            await seed.close_connection()
            self.conversation_id = await fork_conversation(
                await self.ensure_installed(), seed.conversation_id, working_directory=Path.cwd(),
                environment=dict(os.environ) | self.native_environment,
            )
        # Preserve the allocated ID even if loading it fails; never fork a second child on retry.
        write_private_text(record, self.conversation_id + "\n")
        await self.open_conversation()

    def build_launch_command(
        self, executable: Path, *, system_prompt: str | None = None,
    ) -> list[str]:
        """Launch the operator CLI or the view attached to this member's existing ACP execution owner."""
        if not self.native_entry:
            return [sys.executable, "-I", "-m", "fore_rsi.agent_runtimes.antigravity.panel",
                    str(self.get_agent_file_path(".mcp-url")), self.session_display_name]
        options = ["--settings", json.dumps(status_line_settings()), "--add-dir", str(self.entry_workspace),
                   "--add-dir", str(self.workflow_directory.resolve())]
        if self.agent_config.model is not None:
            options += ["--model", self.agent_config.model]
        if self.agent_config.effort is not None:
            options += ["--effort", self.agent_config.effort]
        return [sys.executable, "-I", "-S", str(Path(__file__).with_name("native_entry.py")),
                str(executable), *options]

    def launch_environment(self) -> dict[str, str]:
        """Persist only nonsecret native profile and status paths with the operator's pane."""
        if not self.native_entry:
            return {}
        return self.native_environment | status_line_environment(self.get_agent_file_path(".status"))

    @classmethod
    def validate_launch_environment(cls) -> None:
        """Select an automation credential before allocating workflow storage or starting a terminal."""
        if not os.environ.get("GEMINI_API_KEY") and os.environ.get("AGY_ADC_AUTH", "").lower() != "true":
            raise ValueError("Antigravity needs GEMINI_API_KEY or Google Cloud Application Default "
                             "Credentials with AGY_ADC_AUTH=true.")

    @classmethod
    async def ensure_installed(cls) -> Path:
        """Locate the official agy executable, installing it for the current user if needed."""
        windows = os.name == "nt"
        installed = (Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "agy/bin/agy.exe"
                     if windows else Path.home() / ".local/bin/agy")
        return await get_or_install_cli("agy", installed,
                                        "https://antigravity.google/cli/install." + ("ps1" if windows else "sh"),
                                        shell="bash")

    def conversation_files(self) -> tuple[Path, ...]:
        """Give Watchdog the native transcript for this member's bound conversation only."""
        session_id = self.conversation_id
        if self.native_entry:
            status = self.get_agent_file_path(".status")
            if status.is_file():
                value = json.loads(status.read_bytes()).get("conversation_id")
                session_id = str(UUID(value)) if value else None
        if session_id is None:
            return ()
        transcript = (self.harness_directory / "home/.gemini/antigravity-cli/brain" / session_id
                      / ".system_generated/logs/transcript.jsonl")
        return (transcript,) if transcript.is_file() else ()

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Do not dispatch the first automated prompt before the member's attached panel is listening."""
        async with asyncio.timeout(30):
            await self.panel_connected.wait()

    def display(self, text: str) -> None:
        """Forward live output to the attached terminal without duplicating stored native history."""
        if self.panel_output is not None:
            self.panel_output.put_nowait(text)

    async def open_panel(self, request: Request) -> Response:
        """Attach one visible panel to this member until it leaves or its execution owner closes."""
        if self.connection is None or self.panel_output is not None:
            return Response(status_code=409)
        queue = self.panel_output = asyncio.Queue()
        self.panel_connected.set()

        async def events() -> AsyncIterator[str]:
            try:
                yield '""\n'
                while True:
                    text = await queue.get()
                    yield json.dumps(text) + "\n"
                    if text is None:
                        return
            finally:
                self.panel_output = None
                self.panel_connected.clear()

        return StreamingResponse(events(), media_type="application/x-ndjson")

    async def panel_input(self, request: Request) -> Response:
        """Accept a submitted operator message or cancellation; drafts never reach the workflow."""
        if self.connection is None or self.retained_for_fork or not self.panel_connected.is_set():
            return Response("This conversation is not accepting input.", status_code=409)
        data = await request.json()
        if data.get("cancel") is True:
            await self.connection.cancel()
            return Response(status_code=204)
        message = data.get("message")
        if not isinstance(message, str) or not message.strip():
            return Response("Expected a nonempty message.", status_code=400)
        if self.workflow_turns or self.operator_turn is not None:
            return Response("A turn is running. Send after it finishes, or interrupt it first.", status_code=409)
        self.operator_turn = asyncio.create_task(self.run_prompt(message, steer=False))
        self.operator_turn.add_done_callback(self.operator_finished)
        return Response(status_code=202)

    def operator_finished(self, task: asyncio.Task[None]) -> None:
        """Report a manual turn failure in its own pane rather than attributing it to workflow dispatch."""
        self.operator_turn = None
        if not task.cancelled() and (error := task.exception()) is not None:
            self.display(f"\n{error}\n")

    async def run_prompt(self, message: str, *, steer: bool) -> None:
        """Serialize ordinary prompts; a steer goes to the current native turn without using the editor."""
        connection = self.connection
        if connection is None:
            raise RuntimeError("No Antigravity ACP session is running.")
        if steer and self.ordinary_turn.locked():
            self.display(f"\n> {message}\n")
            await connection.prompt(message)
        else:
            async with self.ordinary_turn:
                self.display(f"\n> {message}\n")
                await connection.prompt(message)

    async def wait_for_operator_turn(self) -> None:
        """Keep a manual turn's tool calls out of the next workflow submission window."""
        while self.operator_turn is not None:
            await asyncio.wait([self.operator_turn])

    async def send_message(self, message: str, mode: MessageDeliveryMode = "queue") -> None:
        """Submit to the member's native session without writing into a human input buffer."""
        if self.connection is None or not self.panel_connected.is_set():
            raise RuntimeError("Antigravity workflow dispatch requires a connected ACP member.")
        if mode not in ("queue", "steer") or not message.strip():
            raise ValueError("Expected a nonempty queue or steer message.")
        self.workflow_turns.append(asyncio.create_task(self.run_prompt(message, steer=mode == "steer")))

    async def wait_for_settle(self) -> None:
        """Consume each native prompt result, including steers accepted while the main turn was running."""
        if not self.workflow_turns:
            raise RuntimeError("Submit an Antigravity prompt before waiting for its result.")
        while self.workflow_turns:
            task = self.workflow_turns[0]
            try:
                await asyncio.shield(task)
            finally:
                if task.done() and task in self.workflow_turns:
                    self.workflow_turns.remove(task)

    async def close_connection(self) -> None:
        """Stop the native execution owner and reap all prompt tasks, including cancelled startup work."""
        connection, self.connection = self.connection, None
        if connection is None:
            return
        try:
            await connection.close()
        finally:
            tasks = [*self.workflow_turns, *([self.operator_turn] if self.operator_turn is not None else [])]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.workflow_turns.clear()

    async def stop_agent_runtime(self) -> None:
        """Quit the native entry safely or close the ACP process and its attached panel together."""
        if self.native_entry:
            await super().stop_agent_runtime()
            return
        try:
            if self.panel_output is not None:
                self.panel_output.put_nowait(None)
                if self.terminal_id is not None:
                    await run_terminal(["agent", "wait", self.terminal_id, "--until-stopped", "--timeout", "30000"],
                                       self.terminal_session_name, capture_output=True)
        finally:
            await self.close_connection()
