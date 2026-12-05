# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ForeRSI: an open-source framework for recursive self-improvement with agent teams.

Custom workflows subclass `BaseWorkflow` and `BaseAgent`, register role tools with
`register_agent_tool`, and run through the `forersi` CLI via `--workflow`.
Imports are resolved lazily so CLI startup only loads modules needed for the active command.
"""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.agent_runtimes.pricing import ModelPricing, PricingTier
    from forersi.agent_runtimes.tool_mcp import AgentTool, register_agent_tool
    from forersi.agent_runtimes.usage import (
        MemberUsage,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
    )
    from forersi.config import (
        AgentConfig,
        AgentHarness,
        ReasoningEffort,
        WorkflowConfig,
    )
    from forersi.rsi_workflows.default.workflow import DefaultWorkflow
    from forersi.rsi_workflows.inference.workflow import InferenceWorkflow
    from forersi.rsi_workflows.meta.agents import MetaArchitectAgent, MetaCheckerAgent
    from forersi.rsi_workflows.meta.workflow import (
        MetaDefaultWorkflow,
        MetaInferenceWorkflow,
        build_meta_workflow_class,
    )
    from forersi.workflow_runtimes.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from forersi.workflow_runtimes.base_agent import (
        AgentState,
        BaseAgent,
        ExpectedToolCalls,
        InboxMessage,
    )
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow, SharedCache
    from forersi.workflow_runtimes.exploration_pool import query_explorations
    from forersi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        record_knowledge_entry,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.meta_workflow_store import MetaWorkflowStore
    from forersi.workflow_runtimes.run_state import WorkflowState
    from forersi.workflow_runtimes.trajectory_digest import (
        build_trajectory_digest,
        inspect_session_trajectories,
    )
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups

LAZY_EXPORTS = {
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentConfig": "forersi.config:AgentConfig",
    "AgentHarness": "forersi.config:AgentHarness",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "AgentTool": "forersi.agent_runtimes.tool_mcp:AgentTool",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "DefaultWorkflow": "forersi.rsi_workflows.default.workflow:DefaultWorkflow",
    "ExpectedToolCalls": "forersi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "InboxMessage": "forersi.workflow_runtimes.base_agent:InboxMessage",
    "InferenceWorkflow": "forersi.rsi_workflows.inference.workflow:InferenceWorkflow",
    "KnowledgeBase": "forersi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "forersi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "MemberUsage": "forersi.agent_runtimes.usage:MemberUsage",
    "MetaArchitectAgent": "forersi.rsi_workflows.meta.agents:MetaArchitectAgent",
    "MetaCheckerAgent": "forersi.rsi_workflows.meta.agents:MetaCheckerAgent",
    "MetaDefaultWorkflow": "forersi.rsi_workflows.meta.workflow:MetaDefaultWorkflow",
    "MetaInferenceWorkflow": "forersi.rsi_workflows.meta.workflow:MetaInferenceWorkflow",
    "MetaWorkflowStore": "forersi.workflow_runtimes.meta_workflow_store:MetaWorkflowStore",
    "ModelPricing": "forersi.agent_runtimes.pricing:ModelPricing",
    "PricingTier": "forersi.agent_runtimes.pricing:PricingTier",
    "Quota": "forersi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "forersi.config:ReasoningEffort",
    "SessionUsageSummary": "forersi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "TokenUsage": "forersi.agent_runtimes.usage:TokenUsage",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "forersi.config:WorkflowConfig",
    "WorkflowState": "forersi.workflow_runtimes.run_state:WorkflowState",
    "build_meta_workflow_class": "forersi.rsi_workflows.meta.workflow:build_meta_workflow_class",
    "build_trajectory_digest": "forersi.workflow_runtimes.trajectory_digest:build_trajectory_digest",
    "collect_session_usage": "forersi.agent_runtimes.usage:collect_session_usage",
    "inspect_session_trajectories": "forersi.workflow_runtimes.trajectory_digest:inspect_session_trajectories",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "query_explorations": "forersi.workflow_runtimes.exploration_pool:query_explorations",
    "record_knowledge_entry": "forersi.workflow_runtimes.knowledge_base:record_knowledge_entry",
    "register_agent_tool": "forersi.agent_runtimes.tool_mcp:register_agent_tool",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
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
