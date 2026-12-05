# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared runtime primitives for scheduling agents, workgroups, tasks, and session artifacts."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fore_rsi.agent_runtimes.usage import (
        MemberUsage,
        ModelPricing,
        PricingTier,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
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
    from fore_rsi.workflow_runtimes.base_workflow import (
        BaseWorkflow,
        ReferenceSession,
        SharedCache,
    )
    from fore_rsi.workflow_runtimes.ephemeral_subagent import delegate_subagent
    from fore_rsi.workflow_runtimes.experiment_report import (
        ExperimentMetricResult,
        ExperimentReport,
        ExperimentReportSubmission,
        MetricTarget,
    )
    from fore_rsi.workflow_runtimes.exploration_pool import (
        ACTIVE_EXPLORATION_STATUSES,
        ExplorationItem,
        ExplorationPool,
        ExplorationSubmission,
        query_explorations,
    )
    from fore_rsi.workflow_runtimes.knowledge_base import (
        KnowledgeBase,
        KnowledgeEntry,
        KnowledgeKind,
        knowledge_template_path,
        record_knowledge_entry,
        validate_knowledge_markdown,
        validate_knowledge_tree,
    )
    from fore_rsi.workflow_runtimes.meta_workflow_store import (
        META_WORKFLOW_DIR_NAME,
        BasePatchRecord,
        MetaActiveStage,
        MetaRevisionRecord,
        MetaRevisionStage,
        MetaWorkflowManifest,
        MetaWorkflowStore,
    )
    from fore_rsi.workflow_runtimes.run_state import WorkflowState
    from fore_rsi.workflow_runtimes.shared_docs import (
        SHARED_DIR_NAME,
        SharedDocEntry,
        SharedDocs,
    )
    from fore_rsi.workflow_runtimes.task import (
        Task,
        TaskBudgets,
        TaskRevision,
        TaskStop,
        TaskSubmission,
    )
    from fore_rsi.workflow_runtimes.trajectory_digest import (
        build_trajectory_digest,
        inspect_session_trajectories,
    )
    from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
    from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner
    from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from fore_rsi.workflow_runtimes.workspace_provisioning import (
        provision_workspace_checkout,
        prune_git_worktrees,
        remove_provisioned_workspace,
    )

LAZY_EXPORTS = {
    "ACTIVE_EXPLORATION_STATUSES": "fore_rsi.workflow_runtimes.exploration_pool:ACTIVE_EXPLORATION_STATUSES",
    "AgentAllocation": "fore_rsi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentScheduler": "fore_rsi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "fore_rsi.workflow_runtimes.base_agent:AgentState",
    "BaseAgent": "fore_rsi.workflow_runtimes.base_agent:BaseAgent",
    "BasePatchRecord": "fore_rsi.workflow_runtimes.meta_workflow_store:BasePatchRecord",
    "BaseWorkflow": "fore_rsi.workflow_runtimes.base_workflow:BaseWorkflow",
    "ExpectedToolCalls": "fore_rsi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "ExperimentMetricResult": "fore_rsi.workflow_runtimes.experiment_report:ExperimentMetricResult",
    "ExperimentReport": "fore_rsi.workflow_runtimes.experiment_report:ExperimentReport",
    "ExperimentReportSubmission": "fore_rsi.workflow_runtimes.experiment_report:ExperimentReportSubmission",
    "ExplorationItem": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationItem",
    "ExplorationPool": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationPool",
    "ExplorationSubmission": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationSubmission",
    "InboxMessage": "fore_rsi.workflow_runtimes.base_agent:InboxMessage",
    "KnowledgeBase": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeBase",
    "KnowledgeEntry": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeEntry",
    "KnowledgeKind": "fore_rsi.workflow_runtimes.knowledge_base:KnowledgeKind",
    "META_WORKFLOW_DIR_NAME": "fore_rsi.workflow_runtimes.meta_workflow_store:META_WORKFLOW_DIR_NAME",
    "MemberUsage": "fore_rsi.agent_runtimes.usage:MemberUsage",
    "MetaActiveStage": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaActiveStage",
    "MetaRevisionRecord": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaRevisionRecord",
    "MetaRevisionStage": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaRevisionStage",
    "MetaWorkflowManifest": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaWorkflowManifest",
    "MetaWorkflowStore": "fore_rsi.workflow_runtimes.meta_workflow_store:MetaWorkflowStore",
    "MetricTarget": "fore_rsi.workflow_runtimes.experiment_report:MetricTarget",
    "ModelPricing": "fore_rsi.agent_runtimes.usage:ModelPricing",
    "PricingTier": "fore_rsi.agent_runtimes.usage:PricingTier",
    "Quota": "fore_rsi.workflow_runtimes.agent_scheduler:Quota",
    "ReferenceSession": "fore_rsi.workflow_runtimes.base_workflow:ReferenceSession",
    "SHARED_DIR_NAME": "fore_rsi.workflow_runtimes.shared_docs:SHARED_DIR_NAME",
    "SessionUsageSummary": "fore_rsi.agent_runtimes.usage:SessionUsageSummary",
    "SharedCache": "fore_rsi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "fore_rsi.workflow_runtimes.shared_docs:SharedDocEntry",
    "SharedDocs": "fore_rsi.workflow_runtimes.shared_docs:SharedDocs",
    "Task": "fore_rsi.workflow_runtimes.task:Task",
    "TaskBudgets": "fore_rsi.workflow_runtimes.task:TaskBudgets",
    "TaskRevision": "fore_rsi.workflow_runtimes.task:TaskRevision",
    "TaskStop": "fore_rsi.workflow_runtimes.task:TaskStop",
    "TaskSubmission": "fore_rsi.workflow_runtimes.task:TaskSubmission",
    "TokenUsage": "fore_rsi.agent_runtimes.usage:TokenUsage",
    "WatchdogReports": "fore_rsi.workflow_runtimes.watchdog_reports:WatchdogReports",
    "WorkflowRunner": "fore_rsi.workflow_runtimes.workflow_runner:WorkflowRunner",
    "WorkflowState": "fore_rsi.workflow_runtimes.run_state:WorkflowState",
    "Workgroup": "fore_rsi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "fore_rsi.workflow_runtimes.workgroup:Workgroups",
    "build_trajectory_digest": "fore_rsi.workflow_runtimes.trajectory_digest:build_trajectory_digest",
    "collect_session_usage": "fore_rsi.agent_runtimes.usage:collect_session_usage",
    "delegate_subagent": "fore_rsi.workflow_runtimes.ephemeral_subagent:delegate_subagent",
    "inspect_session_trajectories": "fore_rsi.workflow_runtimes.trajectory_digest:inspect_session_trajectories",
    "knowledge_template_path": "fore_rsi.workflow_runtimes.knowledge_base:knowledge_template_path",
    "provision_workspace_checkout": "fore_rsi.workflow_runtimes.workspace_provisioning:provision_workspace_checkout",
    "prune_git_worktrees": "fore_rsi.workflow_runtimes.workspace_provisioning:prune_git_worktrees",
    "query_explorations": "fore_rsi.workflow_runtimes.exploration_pool:query_explorations",
    "record_knowledge_entry": "fore_rsi.workflow_runtimes.knowledge_base:record_knowledge_entry",
    "remove_provisioned_workspace": "fore_rsi.workflow_runtimes.workspace_provisioning:remove_provisioned_workspace",
    "validate_knowledge_markdown": "fore_rsi.workflow_runtimes.knowledge_base:validate_knowledge_markdown",
    "validate_knowledge_tree": "fore_rsi.workflow_runtimes.knowledge_base:validate_knowledge_tree",
}

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "META_WORKFLOW_DIR_NAME",
    "SHARED_DIR_NAME",
    "AgentAllocation",
    "AgentScheduler",
    "AgentState",
    "BaseAgent",
    "BasePatchRecord",
    "BaseWorkflow",
    "ExpectedToolCalls",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExplorationItem",
    "ExplorationPool",
    "ExplorationSubmission",
    "InboxMessage",
    "KnowledgeBase",
    "KnowledgeEntry",
    "KnowledgeKind",
    "MemberUsage",
    "MetaActiveStage",
    "MetaRevisionRecord",
    "MetaRevisionStage",
    "MetaWorkflowManifest",
    "MetaWorkflowStore",
    "MetricTarget",
    "ModelPricing",
    "PricingTier",
    "Quota",
    "ReferenceSession",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "Task",
    "TaskBudgets",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "TokenUsage",
    "WatchdogReports",
    "WorkflowRunner",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "build_trajectory_digest",
    "collect_session_usage",
    "delegate_subagent",
    "inspect_session_trajectories",
    "knowledge_template_path",
    "provision_workspace_checkout",
    "prune_git_worktrees",
    "query_explorations",
    "record_knowledge_entry",
    "remove_provisioned_workspace",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
]


def __getattr__(name: str) -> object:
    """Resolve workflow runtime symbols on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *LAZY_EXPORTS])
