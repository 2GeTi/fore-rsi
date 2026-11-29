# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Common lifecycle and input operations for one harness-managed agent conversation."""

import asyncio
import json
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import ClassVar, Literal, Self
from urllib.parse import quote

from loguru import logger

from fore_rsi.agent_runtimes.tool_mcp import (
    AgentTool,
    ToolMcpHost,
    create_tool_mcp,
)
from fore_rsi.config import AgentConfig, WorkflowConfig
from fore_rsi.utils.terminal import (
    PaneLocation,
    ensure_terminal_pane,
    report_terminal_metadata,
    run_terminal,
    terminal_executable,
)

type MessageDeliveryMode = Literal["queue", "steer"]

AGENT_STATE_METADATA_KEY = "fore_rsi_state"


class AgentRuntime(ABC):
    """Run and control one harness-managed agent for a workflow runner.

    Implementations bind configuration, tools, and conversation references during
    construction, then acquire execution resources in start(). The harness owns
    authentication and conversation storage.
    """

    harness_name: ClassVar[str]

    def __init__(
        self,
        agent_config: AgentConfig,
        workflow_directory: Path,
        *,
        workgroup_name: str,
        agent_name: str,
        tool_mcp_host: ToolMcpHost,
        tools: Sequence[AgentTool] = (),
    ) -> None:
        """Bind member identity, tools and storage without starting harness resources."""
        self.workgroup_name = workgroup_name
        self.agent_name = agent_name
        self.pane_key = f"fore-rsi.agent/{quote(workgroup_name, safe='')}/{quote(agent_name, safe='')}"
        self.terminal_session_name = workflow_directory.name
        # Native session pickers may include several workflows with identically named members.
        self.session_display_name = f"{self.terminal_session_name}/{workgroup_name}/{agent_name}"
        self.workflow_directory = workflow_directory
        self.terminal_id: str | None = None
        self.agent_config = agent_config
        self.tool_mcp_host = tool_mcp_host
        self.tools = tuple(tools)
        self.tool_mcp = create_tool_mcp(self.tools)
        self.harness_directory = workflow_directory / "harnesses" / self.harness_name
        self.pane_id: str | None = None
        self.message_lock = asyncio.Lock()
        self.pane_state_lock = asyncio.Lock()
        self.lifecycle = asyncio.Lock()
        self.retained_for_fork = False
        self.failed_pane_id: str | None = None

    async def open_conversation(self) -> None:
        """Prepare a new or saved conversation if the backend must open it before launching the pane."""

    @abstractmethod
    async def fork_from(self, seed: Self) -> None:
        """Prepare an independent branch of a retained idle seed or a closed session from the same harness.

        start() holds the child's lifecycle lock and publishes its tools before calling this hook.
        The harness owns the history and branch ID; tools and launch settings belong to the child.
        """
        ...

    async def start(
        self,
        workspace_id: str,
        *,
        initial_state: str,
        is_entry: bool = False,
        interactive_entry: bool = False,
        system_prompt: str | None = None,
        fork_source: Self | None = None,
    ) -> None:
        """Open this member's conversation, optionally inheriting a settled fork source's history."""
        async with self.lifecycle:
            if self.terminal_id is not None:
                raise RuntimeError("This runtime already controls a terminal.")
            if fork_source is not None:
                if type(fork_source) is not type(self):
                    raise TypeError("A conversation can only be forked by the same harness.")
                if fork_source.lifecycle.locked() or (fork_source.terminal_id is not None and not fork_source.retained_for_fork):
                    raise RuntimeError("A fork source must be a retained idle seed or a closed session.")
            await self.remove_failed_pane()
            executable = await self.ensure_installed()
            try:
                await self.tool_mcp_host.publish(
                    self.tool_mcp,
                    address_file=self.get_agent_file_path(".mcp-url"),
                )
                if fork_source is None:
                    await self.open_conversation()
                else:
                    await self.fork_from(fork_source)
                command = self.build_launch_command(executable, system_prompt=system_prompt)

                claim = asyncio.create_task(self.launch_agent_pane(workspace_id, command, initial_state, is_entry))
                try:
                    pane = await asyncio.shield(claim)
                except asyncio.CancelledError as cancellation:
                    try:
                        await claim
                    except Exception as error:
                        raise cancellation from error
                    raise
                if interactive_entry:
                    # Put login and model selection in front of the user before waiting for readiness.
                    await run_terminal(["agent", "focus", pane["terminal_id"]], self.terminal_session_name, capture_output=True)
                agent = await self.wait_for_terminal_ready(pane, interactive_entry=interactive_entry)
                if not interactive_entry:
                    await self.wait_for_dispatch_ready(agent)
                self.failed_pane_id = None
            except BaseException as error:
                try:
                    async with AsyncExitStack() as rollback:
                        rollback.push_async_callback(self.tool_mcp_host.unpublish, self.tool_mcp)
                        rollback.push_async_callback(self.remove_failed_pane)
                        # A protocol connection can already exist when pane creation fails.
                        await self.stop_agent_runtime()
                except Exception as cleanup_error:
                    raise error from cleanup_error
                finally:
                    self.pane_id = self.terminal_id = None
                raise

    async def wait_for_operator_turn(self) -> None:
        """Let an independently submitted human turn finish before the workflow arms its next step's tools."""

    @abstractmethod
    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
    ) -> None:
        """Deliver a prompt through the harness's queue or steering interface."""
        ...

    @abstractmethod
    async def wait_for_settle(self) -> None:
        """Wait until this harness's current attempt has settled."""
        ...

    async def close(self) -> None:
        """Stop this agent and remove its tool endpoint, preserving the conversation."""
        async with self.lifecycle, self.message_lock:
            try:
                await self.remove_failed_pane()
                await self.stop_agent_runtime()
                self.pane_id = self.terminal_id = None
                self.retained_for_fork = False
            finally:
                await self.tool_mcp_host.unpublish(self.tool_mcp)

    @classmethod
    def remove_workflow_storage(cls, workflow_directory: Path) -> None:
        """Remove links that still refer to a deleted workflow directory."""

    def launch_environment(self) -> Mapping[str, str]:
        """Return environment variables that the terminal must preserve for this agent process."""
        return {}

    def tool_stdio_server(self) -> dict[str, object]:
        """Describe the isolated stdio bridge that forwards this member's MCP requests."""
        bridge = terminal_executable().with_name("tool_stdio.py")
        return {
            "command": sys.executable,
            "args": ["-I", "-S", str(bridge), str(self.get_agent_file_path(".mcp-url"))],
        }

    @classmethod
    def validate_launch_environment(cls) -> None:
        """Reject missing launch-time configuration that cannot be supplied later in the native pane."""

    @classmethod
    @abstractmethod
    async def ensure_installed(cls) -> Path:
        """Return the selected CLI launcher, preparing it when missing."""
        ...

    @abstractmethod
    def build_launch_command(
        self,
        executable: Path,
        *,
        system_prompt: str | None = None,
    ) -> list[str]:
        """Return the native client's replayable command for this member's pane."""
        ...

    async def remove_failed_pane(self) -> None:
        """Remove a pane created by a startup attempt that did not complete."""
        if self.failed_pane_id is not None:
            await run_terminal(
                ["pane", "remove", "--key", self.pane_key, "--terminal-id", self.failed_pane_id],
                self.terminal_session_name, capture_output=True,
            )
            self.failed_pane_id = None

    def conversation_files(self) -> tuple[Path, ...]:
        """Return materialized native transcripts belonging to this member, if the backend exposes them."""
        return ()

    def get_agent_file_path(self, suffix: str) -> Path:
        """Keep group and member names distinct even on case-insensitive filesystems."""
        group = self.workgroup_name.encode().hex()
        member = self.agent_name.encode().hex()
        return self.harness_directory / f"member-{group}-{member}{suffix}"

    async def launch_agent_pane(
        self, workspace_id: str, command: Sequence[str], initial_state: str, is_entry: bool,
    ) -> PaneLocation:
        """Claim the pane and bind its terminal ID as one cancellation-shielded startup step."""
        pane = await self.get_pane(workspace_id, command, initial_state=initial_state)
        await self.start_agent_in_pane(pane, command, is_entry)
        return pane

    async def get_pane(self, workspace_id: str, command: Sequence[str], *, initial_state: str) -> PaneLocation:
        """Create or reuse the member's pane with its workflow identity and initial state."""
        terminal_session_name = self.terminal_session_name
        pane_metadata = {
            "fore_rsi_group": self.workgroup_name,
            "fore_rsi_member": self.agent_name,
            AGENT_STATE_METADATA_KEY: initial_state,
        }
        if self.workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME:
            pane_metadata["fore_rsi_group_order"] = "0"
        pane = await ensure_terminal_pane(
            terminal_session_name,
            key=self.pane_key,
            working_directory=Path.cwd(),
            workspace_id=workspace_id,
            command=command,
            label=f"{self.workgroup_name}/{self.agent_name}",
            tokens=pane_metadata,
            environment=self.launch_environment(),
        )
        if pane.get("created"):
            self.failed_pane_id = pane["terminal_id"]
        return pane

    async def publish_agent_state_to_pane(self, state: str) -> None:
        """Update the sidebar without turning a display failure into a failed workflow turn."""
        # Overlapping send, settle and close operations must reach the pane in transition order.
        async with self.pane_state_lock:
            if self.pane_id is None:
                return
            try:
                await report_terminal_metadata(
                    self.terminal_session_name, "pane", self.pane_id, {AGENT_STATE_METADATA_KEY: state}
                )
            except (OSError, subprocess.CalledProcessError) as error:
                logger.warning(
                    "Could not publish {} state {} to pane {}: {}", self.agent_name, state, self.pane_id, error
                )

    async def start_agent_in_pane(
        self,
        pane: PaneLocation,
        command: Sequence[str],
        is_entry: bool,
    ) -> None:
        """Start the selected CLI in a prepared pane and bind its Runtime identity."""
        terminal_session_name = self.terminal_session_name
        target = pane["terminal_id"]
        await run_terminal(
            ["agent", "start", target, "--kind", self.harness_name, "--pane", pane["pane_id"],
             "--managed-executable", command[0], "--no-wait", "--", *command[1:]],
            terminal_session_name,
            capture_output=True,
        )
        self.pane_id, self.terminal_id = pane["pane_id"], target
        if is_entry:
            await report_terminal_metadata(
                terminal_session_name,
                "workspace",
                pane["workspace_id"],
                {"fore_rsi_entry": target},
            )

    async def wait_for_terminal_ready(self, pane: PaneLocation, *, interactive_entry: bool) -> dict[str, object]:
        """Wait for the bound CLI; human setup has no dispatch deadline and a process exit still fails the wait."""
        target = pane["terminal_id"]
        timeout = [] if interactive_entry else ["--timeout", "30000"]
        result = await run_terminal(
            ["agent", "wait", target, "--until-ready", *timeout],
            self.terminal_session_name,
            capture_output=True,
        )
        agent = json.loads(result.stdout)["result"]["agent"]
        if (agent["terminal_id"], agent.get("name"), agent.get("agent")) != (target, target, self.harness_name):
            raise RuntimeError(f"{self.harness_name} no longer owns pane {pane['pane_id']}.")
        return agent

    async def wait_for_dispatch_ready(self, agent: dict[str, object]) -> None:
        """Let a backend confirm its workflow input channel before an automated first turn."""

    async def stop_agent_runtime(self) -> None:
        """Quit the bound editor without submitting any draft already in its input buffer."""
        agent = await self.get_agent()
        if agent is None:
            return
        await run_terminal(
            ["agent", "send-keys", agent["terminal_id"], "ctrl+c", "ctrl+c"],
            self.terminal_session_name, capture_output=True,
        )
        await run_terminal(
            ["agent", "wait", agent["terminal_id"], "--until-stopped", "--timeout", "30000"],
            self.terminal_session_name,
            capture_output=True,
        )

    async def get_agent(self) -> dict | None:
        """Return the live terminal record while the bound identity and agent still match."""
        if self.terminal_id is None:
            return None
        result = await run_terminal(["agent", "list"], self.terminal_session_name, capture_output=True)
        for agent in json.loads(result.stdout)["result"]["agents"]:
            if agent["terminal_id"] == self.terminal_id == agent.get("name") and agent.get("agent") == self.harness_name:
                return agent
        return None
