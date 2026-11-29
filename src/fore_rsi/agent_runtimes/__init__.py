# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Select the native backend for a workflow member without loading the other clients."""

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


def create_agent_runtime(
    agent_config: AgentConfig,
    workflow_directory: Path,
    *,
    workgroup_name: str,
    agent_name: str,
    tool_mcp_host: ToolMcpHost,
    tools: Sequence[AgentTool],
) -> AgentRuntime:
    """Construct the selected runtime for one workflow member without opening its pane."""
    runtime_class = get_agent_runtime_class(agent_config.harness)
    return runtime_class(
        agent_config, workflow_directory,
        workgroup_name=workgroup_name, agent_name=agent_name,
        tool_mcp_host=tool_mcp_host, tools=tools,
    )


def get_agent_runtime_class(harness_name: str) -> type[AgentRuntime]:
    """Load the selected backend, accepting agy's native executable name for Antigravity."""
    entry_point = AGENT_ENTRY_POINTS.get("antigravity" if harness_name == "agy" else harness_name)
    if entry_point is None:
        raise ValueError(f"Unknown harness {harness_name!r}. Available harnesses: {', '.join(AGENT_ENTRY_POINTS)}.")
    return resolve_name(entry_point)
