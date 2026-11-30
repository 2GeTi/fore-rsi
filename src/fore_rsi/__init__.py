# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ForeRSI: an open-source framework for recursive self-improvement with agent teams.

Custom workflows subclass `BaseWorkflow` and `BaseAgent`, register role tools with
`register_agent_tool`, and run through the `fore-rsi` CLI via `--workflow`.
Imports are resolved lazily so CLI startup only loads modules needed for the active command.
"""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fore_rsi.agent_runtimes.tool_mcp import AgentTool, register_agent_tool
    from fore_rsi.config import (
        AgentConfig,
        AgentHarness,
        ReasoningEffort,
        WorkflowConfig,
    )
    from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow
    from fore_rsi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from fore_rsi.workflow_runtimes.base_agent import (
        AgentState,
        BaseAgent,
        ExpectedToolCalls,
        ForkSnapshot,
        InboxMessage,
    )
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
    from fore_rsi.workflow_runtimes.run_state import WorkflowState
    from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups

_EXPORTS = {
    "AgentAllocation": "fore_rsi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentConfig": "fore_rsi.config:AgentConfig",
    "AgentHarness": "fore_rsi.config:AgentHarness",
    "AgentScheduler": "fore_rsi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "fore_rsi.workflow_runtimes.base_agent:AgentState",
    "AgentTool": "fore_rsi.agent_runtimes.tool_mcp:AgentTool",
    "BaseAgent": "fore_rsi.workflow_runtimes.base_agent:BaseAgent",
    "BaseWorkflow": "fore_rsi.workflow_runtimes.base_workflow:BaseWorkflow",
    "DefaultWorkflow": "fore_rsi.rsi_workflows.default.workflow:DefaultWorkflow",
    "ExpectedToolCalls": "fore_rsi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "ForkSnapshot": "fore_rsi.workflow_runtimes.base_agent:ForkSnapshot",
    "InboxMessage": "fore_rsi.workflow_runtimes.base_agent:InboxMessage",
    "Quota": "fore_rsi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "fore_rsi.config:ReasoningEffort",
    "Workgroup": "fore_rsi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "fore_rsi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "fore_rsi.config:WorkflowConfig",
    "WorkflowState": "fore_rsi.workflow_runtimes.run_state:WorkflowState",
    "register_agent_tool": "fore_rsi.agent_runtimes.tool_mcp:register_agent_tool",
}

__all__ = [
    "AgentAllocation",
    "AgentConfig",
    "AgentHarness",
    "AgentScheduler",
    "AgentState",
    "AgentTool",
    "BaseAgent",
    "BaseWorkflow",
    "DefaultWorkflow",
    "ExpectedToolCalls",
    "ForkSnapshot",
    "InboxMessage",
    "Quota",
    "ReasoningEffort",
    "WorkflowConfig",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "register_agent_tool",
]


def __getattr__(name: str) -> object:
    """Resolve public framework symbols on first access."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
