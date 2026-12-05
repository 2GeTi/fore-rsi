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
    from fore_rsi.agent_runtimes.pricing import ModelPricing, PricingTier
    from fore_rsi.agent_runtimes.tool_mcp import AgentTool, register_agent_tool
    from fore_rsi.agent_runtimes.usage import (
        MemberUsage,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
    )
    from fore_rsi.config import (
        AgentConfig,
        AgentHarness,
        ReasoningEffort,
        WorkflowConfig,
    )
    from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow
    from fore_rsi.rsi_workflows.inference.workflow import InferenceWorkflow
    from fore_rsi.rsi_workflows.meta.agents import MetaArchitectAgent, MetaCheckerAgent
    from fore_rsi.rsi_workflows.meta.workflow import (
        MetaDefaultWorkflow,
        MetaInferenceWorkflow,
        build_meta_workflow_class,
    )
    from fore_rsi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from fore_rsi.workflow_runtimes.base_agent import (
        AgentState,
        BaseAgent,
        ExpectedToolCalls,
        InboxMessage,
    )
    from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow, SharedCache
    from fore_rsi.workflow_runtimes.exploration_pool import query_explorations
    from fore_rsi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        record_knowledge_entry,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from fore_rsi.workflow_runtimes.meta_workflow_store import MetaWorkflowStore
    from fore_rsi.workflow_runtimes.run_state import WorkflowState
    from fore_rsi.workflow_runtimes.trajectory_digest import (
        build_trajectory_digest,
        inspect_session_trajectories,
    )
    from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups

LAZY_EXPORTS = {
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
    "InboxMessage": "fore_rsi.workflow_runtimes.base_agent:InboxMessage",
    "InferenceWorkflow": "fore_rsi.rsi_workflows.inference.workflow:InferenceWorkflow",
    "KnowledgeBase": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "MemberUsage": "fore_rsi.agent_runtimes.usage:MemberUsage",
    "MetaArchitectAgent": "fore_rsi.rsi_workflows.meta.agents:MetaArchitectAgent",
    "MetaCheckerAgent": "fore_rsi.rsi_workflows.meta.agents:MetaCheckerAgent",
    "MetaDefaultWorkflow": "fore_rsi.rsi_workflows.meta.workflow:MetaDefaultWorkflow",
    "MetaInferenceWorkflow": "fore_rsi.rsi_workflows.meta.workflow:MetaInferenceWorkflow",
    "MetaWorkflowStore": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaWorkflowStore",
    "ModelPricing": "fore_rsi.agent_runtimes.pricing:ModelPricing",
    "PricingTier": "fore_rsi.agent_runtimes.pricing:PricingTier",
    "Quota": "fore_rsi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "fore_rsi.config:ReasoningEffort",
    "SessionUsageSummary": "fore_rsi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "fore_rsi.workflow_runtimes.base_workflow:SharedCache",
    "TokenUsage": "fore_rsi.agent_runtimes.usage:TokenUsage",
    "Workgroup": "fore_rsi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "fore_rsi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "fore_rsi.config:WorkflowConfig",
    "WorkflowState": "fore_rsi.workflow_runtimes.run_state:WorkflowState",
    "build_meta_workflow_class": "fore_rsi.rsi_workflows.meta.workflow:build_meta_workflow_class",
    "build_trajectory_digest": "fore_rsi.workflow_runtimes.trajectory_digest:build_trajectory_digest",
    "collect_session_usage": "fore_rsi.agent_runtimes.usage:collect_session_usage",
    "inspect_session_trajectories": "fore_rsi.workflow_runtimes.trajectory_digest:inspect_session_trajectories",
    "knowledge_template_path": "fore_rsi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "query_explorations": "fore_rsi.workflow_runtimes.exploration_pool:query_explorations",
    "record_knowledge_entry": "fore_rsi.workflow_runtimes.knowledge_base:record_knowledge_entry",
    "register_agent_tool": "fore_rsi.agent_runtimes.tool_mcp:register_agent_tool",
    "validate_knowledge_markdown": "fore_rsi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "fore_rsi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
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
    "InboxMessage",
    "InferenceWorkflow",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "MemberUsage",
    "MetaArchitectAgent",
    "MetaCheckerAgent",
    "MetaDefaultWorkflow",
    "MetaInferenceWorkflow",
    "MetaWorkflowStore",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReasoningEffort",
    "SessionUsageSummary",
    "SharedCache",
    "TokenUsage",
    "WorkflowConfig",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "build_meta_workflow_class",
    "build_trajectory_digest",
    "collect_session_usage",
    "inspect_session_trajectories",
    "knowledge_template_path",
    "query_explorations",
    "record_knowledge_entry",
    "register_agent_tool",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]


def __getattr__(name: str) -> object:
    """Resolve public framework symbols on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *LAZY_EXPORTS])
