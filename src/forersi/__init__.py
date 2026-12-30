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
    from forersi.agent_runtimes.tools.tool_mcp import AgentTool, register_agent_tool
    from forersi.agent_runtimes.usage.pricing import ModelPricing, PricingTier
    from forersi.agent_runtimes.usage.summary import (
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
    )
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow, SharedCache
    from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
        LeadCheckerCheckpoint,
        LeadCheckerPoolWorkflow,
    )
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
        BaseCoordinatorAgent,
        TaskPoolWorkflow,
    )
    from forersi.workflow_runtimes.handoffs.briefing import (
        AttributionCategory,
        DeadEndAutopsy,
        HandoffSection,
        KickDirective,
        Turn1Briefing,
        VerifiedFact,
    )
    from forersi.workflow_runtimes.handoffs.turn_errors import AgentKickedTurnError
    from forersi.workflow_runtimes.knowledge.resolver import (
        ResolvedKnowledge,
        SnapshottedKnowledge,
        resolve_knowledge_output_target,
        resolve_knowledge_specs,
    )
    from forersi.workflow_runtimes.knowledge.search import (
        KnowledgeSearchHit,
        KnowledgeSearchSyncStats,
        search_knowledge,
        sync_knowledge_search_index,
    )
    from forersi.workflow_runtimes.knowledge.shared_docs import (
        SharedDocEntry,
        SharedDocs,
        SharedVisibilityScope,
    )
    from forersi.workflow_runtimes.knowledge.store import (
        CompanionAsset,
        KnowledgeEntry,
        KnowledgeStore,
        KnowledgeTurnDiff,
        diff_knowledge_snapshots,
        knowledge_template_path,
        rebuild_knowledge_index,
        restore_knowledge_files,
        snapshot_knowledge_files,
        validate_companion_overlay_tree,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
    from forersi.workflow_runtimes.state_graph import (
        ExpectedToolCalls,
        InboxMessage,
    )
    from forersi.workflow_runtimes.subworkflows import (
        SubworkflowBinding,
        SubworkflowResult,
    )
    from forersi.workflow_runtimes.types import WorkflowState
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflows.maintain.default.workflow import ForersiMaintainWorkflow
    from forersi.workflows.rsi.default.workflow import RsiDefaultWorkflow
    from forersi.workflows.sidecar.checker.workflow import SidecarCheckerWorkflow
    from forersi.workflows.sidecar.knowledge.distill.workflow import (
        SidecarKnowledgeDistillWorkflow,
    )
    from forersi.workflows.sidecar.knowledge.live.workflow import (
        SidecarKnowledgeLiveWorkflow,
    )
    from forersi.workflows.sidecar.knowledge.survey.workflow import (
        SidecarKnowledgeSurveyWorkflow,
    )
    from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow
    from forersi.workflows.task.default.workflow import (
        TaskDefaultWorkflow,
        WorkflowValidationError,
    )
    from forersi.workflows.task.inference.workflow import TaskInferenceWorkflow

LAZY_EXPORTS = {
    "AgentAllocation": "forersi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentConfig": "forersi.config:AgentConfig",
    "AgentHarness": "forersi.config:AgentHarness",
    "AgentKickedTurnError": "forersi.workflow_runtimes.handoffs.turn_errors:AgentKickedTurnError",
    "AgentScheduler": "forersi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.base_agent:AgentState",
    "AgentTool": "forersi.agent_runtimes.tools.tool_mcp:AgentTool",
    "AttributionCategory": "forersi.workflow_runtimes.handoffs.briefing:AttributionCategory",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.exploration_pool.task_pool_workflow:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "CompanionAsset": "forersi.workflow_runtimes.knowledge.store:CompanionAsset",
    "DeadEndAutopsy": "forersi.workflow_runtimes.handoffs.briefing:DeadEndAutopsy",
    "ExpectedToolCalls": "forersi.workflow_runtimes.state_graph:ExpectedToolCalls",
    "ForersiMaintainWorkflow": "forersi.workflows.maintain.default.workflow:ForersiMaintainWorkflow",
    "HandoffSection": "forersi.workflow_runtimes.handoffs.briefing:HandoffSection",
    "InboxMessage": "forersi.workflow_runtimes.state_graph:InboxMessage",
    "KickDirective": "forersi.workflow_runtimes.handoffs.briefing:KickDirective",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge.store:KnowledgeEntry",
    "KnowledgeSearchHit": "forersi.workflow_runtimes.knowledge.search:KnowledgeSearchHit",
    "KnowledgeSearchSyncStats": "forersi.workflow_runtimes.knowledge.search:KnowledgeSearchSyncStats",
    "KnowledgeStore": "forersi.workflow_runtimes.knowledge.store:KnowledgeStore",
    "KnowledgeTurnDiff": "forersi.workflow_runtimes.knowledge.store:KnowledgeTurnDiff",
    "LeadCheckerCheckpoint": "forersi.workflow_runtimes.exploration_pool.lead_checker_workflow:LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow": "forersi.workflow_runtimes.exploration_pool.lead_checker_workflow:LeadCheckerPoolWorkflow",
    "MemberUsage": "forersi.agent_runtimes.usage.summary:MemberUsage",
    "ModelPricing": "forersi.agent_runtimes.usage.pricing:ModelPricing",
    "PricingTier": "forersi.agent_runtimes.usage.pricing:PricingTier",
    "Quota": "forersi.workflow_runtimes.agent_scheduler:Quota",
    "ReasoningEffort": "forersi.config:ReasoningEffort",
    "ResolvedKnowledge": "forersi.workflow_runtimes.knowledge.resolver:ResolvedKnowledge",
    "RsiDefaultWorkflow": "forersi.workflows.rsi.default.workflow:RsiDefaultWorkflow",
    "SessionUsageSummary": "forersi.agent_runtimes.usage.summary:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.knowledge.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.knowledge.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.knowledge.shared_docs:SharedVisibilityScope",
    "SidecarCheckerWorkflow": "forersi.workflows.sidecar.checker.workflow:SidecarCheckerWorkflow",
    "SidecarKnowledgeDistillWorkflow": "forersi.workflows.sidecar.knowledge.distill.workflow:SidecarKnowledgeDistillWorkflow",
    "SidecarKnowledgeLiveWorkflow": "forersi.workflows.sidecar.knowledge.live.workflow:SidecarKnowledgeLiveWorkflow",
    "SidecarKnowledgeSurveyWorkflow": "forersi.workflows.sidecar.knowledge.survey.workflow:SidecarKnowledgeSurveyWorkflow",
    "SidecarWatchdogWorkflow": "forersi.workflows.sidecar.watchdog.workflow:SidecarWatchdogWorkflow",
    "SnapshottedKnowledge": "forersi.workflow_runtimes.knowledge.resolver:SnapshottedKnowledge",
    "SubworkflowBinding": "forersi.workflow_runtimes.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.subworkflows:SubworkflowResult",
    "TaskDefaultWorkflow": "forersi.workflows.task.default.workflow:TaskDefaultWorkflow",
    "TaskInferenceWorkflow": "forersi.workflows.task.inference.workflow:TaskInferenceWorkflow",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.exploration_pool.task_pool_workflow:TaskPoolWorkflow",
    "TokenUsage": "forersi.agent_runtimes.usage.summary:TokenUsage",
    "Turn1Briefing": "forersi.workflow_runtimes.handoffs.briefing:Turn1Briefing",
    "VerifiedFact": "forersi.workflow_runtimes.handoffs.briefing:VerifiedFact",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "WorkflowConfig": "forersi.config:WorkflowConfig",
    "WorkflowState": "forersi.workflow_runtimes.types:WorkflowState",
    "WorkflowValidationError": "forersi.workflows.task.default.workflow:WorkflowValidationError",
    "collect_session_usage": "forersi.agent_runtimes.usage.summary:collect_session_usage",
    "diff_knowledge_snapshots": "forersi.workflow_runtimes.knowledge.store:diff_knowledge_snapshots",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge.store:knowledge_template_path",
    "load_workflow_class_from_directory": "forersi.workflow_runtimes.loader:load_workflow_class_from_directory",
    "rebuild_knowledge_index": "forersi.workflow_runtimes.knowledge.store:rebuild_knowledge_index",
    "register_agent_tool": "forersi.agent_runtimes.tools.tool_mcp:register_agent_tool",
    "resolve_knowledge_output_target": "forersi.workflow_runtimes.knowledge.resolver:resolve_knowledge_output_target",
    "resolve_knowledge_specs": "forersi.workflow_runtimes.knowledge.resolver:resolve_knowledge_specs",
    "restore_knowledge_files": "forersi.workflow_runtimes.knowledge.store:restore_knowledge_files",
    "search_knowledge": "forersi.workflow_runtimes.knowledge.search:search_knowledge",
    "snapshot_knowledge_files": "forersi.workflow_runtimes.knowledge.store:snapshot_knowledge_files",
    "sync_knowledge_search_index": "forersi.workflow_runtimes.knowledge.search:sync_knowledge_search_index",
    "validate_companion_overlay_tree": "forersi.workflow_runtimes.knowledge.store:validate_companion_overlay_tree",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge.store:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge.store:validate_knowledge_tree",
}

__all__ = [
    "AgentAllocation",
    "AgentConfig",
    "AgentHarness",
    "AgentKickedTurnError",
    "AgentScheduler",
    "AgentState",
    "AgentTool",
    "AttributionCategory",
    "BaseAgent",
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "CompanionAsset",
    "DeadEndAutopsy",
    "ExpectedToolCalls",
    "ForersiMaintainWorkflow",
    "HandoffSection",
    "InboxMessage",
    "KickDirective",
    "KnowledgeEntry",
    "KnowledgeSearchHit",
    "KnowledgeSearchSyncStats",
    "KnowledgeStore",
    "KnowledgeTurnDiff",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberUsage",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReasoningEffort",
    "ResolvedKnowledge",
    "RsiDefaultWorkflow",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SidecarCheckerWorkflow",
    "SidecarKnowledgeDistillWorkflow",
    "SidecarKnowledgeLiveWorkflow",
    "SidecarKnowledgeSurveyWorkflow",
    "SidecarWatchdogWorkflow",
    "SnapshottedKnowledge",
    "SubworkflowBinding",
    "SubworkflowResult",
    "TaskDefaultWorkflow",
    "TaskInferenceWorkflow",
    "TaskPoolWorkflow",
    "TokenUsage",
    "Turn1Briefing",
    "VerifiedFact",
    "WorkflowConfig",
    "WorkflowState",
    "WorkflowValidationError",
    "Workgroup",
    "Workgroups",
    "collect_session_usage",
    "diff_knowledge_snapshots",
    "knowledge_template_path",
    "load_workflow_class_from_directory",
    "rebuild_knowledge_index",
    "register_agent_tool",
    "resolve_knowledge_output_target",
    "resolve_knowledge_specs",
    "restore_knowledge_files",
    "search_knowledge",
    "snapshot_knowledge_files",
    "sync_knowledge_search_index",
    "validate_companion_overlay_tree",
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
