# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lazy backend resolution and factory entry points for native agent CLI runtimes."""

from collections.abc import Sequence
from pathlib import Path
from pkgutil import resolve_name

from fore_rsi.agent_runtimes.base_runtime import AgentRuntime
from fore_rsi.agent_runtimes.tool_mcp import AgentTool, ToolMcpHost
from fore_rsi.config import AgentConfig

AGENT_ENTRY_POINTS = {
    "pi": "fore_rsi.agent_runtimes.pi:PiAgentRuntime",
    "codex": "fore_rsi.agent_runtimes.codex:CodexAgentRuntime",
    "claude": "fore_rsi.agent_runtimes.claude_code:ClaudeCodeAgentRuntime",
    "antigravity": "fore_rsi.agent_runtimes.antigravity:AntigravityAgentRuntime",
}

__all__ = [
    "AGENT_ENTRY_POINTS",
    "AgentRuntime",
    "AgentTool",
    "ToolMcpHost",
    "create_agent_runtime",
    "get_agent_runtime_class",
]


def create_agent_runtime(
    agent_config: AgentConfig,
    workflow_directory: Path,
    *,
    workgroup_name: str,
    agent_name: str,
    tool_mcp_host: ToolMcpHost,
    tools: Sequence[AgentTool],
) -> AgentRuntime:
    """Construct the configured native runtime for one workflow agent without starting its pane.

    Called by `BaseAgent.__init__` when assembling a workflow member. Resolves only the selected
    backend module so unused CLI SDKs and transports are not imported, binds the member's
    identity and MCP tools, and defers subprocess/pane allocation to `AgentRuntime.start()`.
    """
    runtime_class = get_agent_runtime_class(agent_config.harness)
    return runtime_class(
        agent_config,
        workflow_directory,
        workgroup_name=workgroup_name,
        agent_name=agent_name,
        tool_mcp_host=tool_mcp_host,
        tools=tools,
    )


def get_agent_runtime_class(harness_name: str) -> type[AgentRuntime]:
    """Import and return the `AgentRuntime` subclass registered for `harness_name`.

    Called by `create_agent_runtime`, CLI configuration validation, pre-session installation and
    authentication checks in `sessions.host`, and storage teardown in `WorkflowRunner`. Accepts
    `"agy"` as an alias for `"antigravity"` to match the terminal's canonical agent kind.
    """
    canonical_name = "antigravity" if harness_name == "agy" else harness_name
    entry_point = AGENT_ENTRY_POINTS.get(canonical_name)
    if entry_point is None:
        available = ", ".join(AGENT_ENTRY_POINTS)
        raise ValueError(f"Unknown harness {harness_name!r}. Available harnesses: {available}.")
    return resolve_name(entry_point)
