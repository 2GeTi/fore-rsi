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
    from forersi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        record_knowledge_entry,
        remove_knowledge_entry,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.lead_checker_workflow import (
        LeadCheckerCheckpoint,
        LeadCheckerPoolWorkflow,
    )
    from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
    from forersi.workflow_runtimes.run_state import WorkflowState
    from forersi.workflow_runtimes.shared_docs import (
        SharedDocEntry,
        SharedDocs,
        SharedVisibilityScope,
    )
    from forersi.workflow_runtimes.subworkflows import (
        SubworkflowBinding,
        SubworkflowResult,
    )
    from forersi.workflow_runtimes.task_pool_workflow import (
        BaseCoordinatorAgent,
        TaskPoolWorkflow,
    )
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflows.default.workflow import DefaultWorkflow
    from forersi.workflows.inference.workflow import InferenceWorkflow
    from forersi.workflows.knowledge.workflow import KnowledgeWorkflow
    from forersi.workflows.rsi_default.workflow import RsiDefaultWorkflow

LAZY_EXPORTS = {
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentConfig": "forersi.config:AgentConfig",
    "AgentHarness": "forersi.config:AgentHarness",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "AgentTool": "forersi.agent_runtimes.tool_mcp:AgentTool",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.task_pool_workflow:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "DefaultWorkflow": "forersi.workflows.default.workflow:DefaultWorkflow",
    "ExpectedToolCalls": "forersi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "InboxMessage": "forersi.workflow_runtimes.base_agent:InboxMessage",
    "InferenceWorkflow": "forersi.workflows.inference.workflow:InferenceWorkflow",
    "KnowledgeBase": "forersi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "forersi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "KnowledgeWorkflow": "forersi.workflows.knowledge.workflow:KnowledgeWorkflow",
    "LeadCheckerCheckpoint": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow": "forersi.workflow_runtimes.lead_checker_workflow:LeadCheckerPoolWorkflow",
    "MemberUsage": "forersi.agent_runtimes.usage:MemberUsage",
    "ModelPricing": "forersi.agent_runtimes.pricing:ModelPricing",
    "PricingTier": "forersi.agent_runtimes.pricing:PricingTier",
    "Quota": "forersi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "forersi.config:ReasoningEffort",
    "RsiDefaultWorkflow": "forersi.workflows.rsi_default.workflow:RsiDefaultWorkflow",
    "SessionUsageSummary": "forersi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.shared_docs:SharedVisibilityScope",
    "SubworkflowBinding": "forersi.workflow_runtimes.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.subworkflows:SubworkflowResult",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.task_pool_workflow:TaskPoolWorkflow",
    "TokenUsage": "forersi.agent_runtimes.usage:TokenUsage",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "forersi.config:WorkflowConfig",
    "WorkflowState": "forersi.workflow_runtimes.run_state:WorkflowState",
    "collect_session_usage": "forersi.agent_runtimes.usage:collect_session_usage",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "load_workflow_class_from_directory": "forersi.workflow_runtimes.loader:load_workflow_class_from_directory",
    "record_knowledge_entry": "forersi.workflow_runtimes.knowledge_base:record_knowledge_entry",
    "register_agent_tool": "forersi.agent_runtimes.tool_mcp:register_agent_tool",
    "remove_knowledge_entry": "forersi.workflow_runtimes.knowledge_base:remove_knowledge_entry",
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
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "DefaultWorkflow",
    "ExpectedToolCalls",
    "InboxMessage",
    "InferenceWorkflow",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "KnowledgeWorkflow",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberUsage",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReasoningEffort",
    "RsiDefaultWorkflow",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SubworkflowBinding",
    "SubworkflowResult",
    "TaskPoolWorkflow",
    "TokenUsage",
    "WorkflowConfig",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "collect_session_usage",
    "knowledge_template_path",
    "load_workflow_class_from_directory",
    "record_knowledge_entry",
    "register_agent_tool",
    "remove_knowledge_entry",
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
    """Return sorted module attributes including all lazy SDK exports."""
    return sorted([*globals(), *LAZY_EXPORTS])
