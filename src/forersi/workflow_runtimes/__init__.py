# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared runtime primitives for scheduling agents, workgroups, tasks, and session artifacts."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.agent_runtimes.usage.summary import (
        MemberUsage,
        ModelPricing,
        PricingTier,
        SessionUsageSummary,
        TokenUsage,
        collect_session_usage,
    )
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import (
        BaseWorkflow,
        ReferenceSession,
        SharedCache,
    )
    from forersi.workflow_runtimes.evaluation.ladder import (
        DeterministicEvalContract,
        EvaluationLadder,
        EvaluationRung,
    )
    from forersi.workflow_runtimes.evaluation.readonly_integrity import (
        ReadonlyIntegrityManifest,
    )
    from forersi.workflow_runtimes.evaluation.report import (
        ExecutionMode,
        ExperimentMetricResult,
        ExperimentReport,
        ExperimentReportSubmission,
        MetricTarget,
        WarmStateHygieneReceipt,
    )
    from forersi.workflow_runtimes.evaluation.wave_planning import (
        PlannedWaveRun,
        WaveCandidateDescriptor,
        order_wave_candidates_by_affinity,
    )
    from forersi.workflow_runtimes.exploration_pool import (
        ACTIVE_EXPLORATION_STATUSES,
        ExplorationItem,
        ExplorationPool,
        ExplorationSubmission,
        validate_and_select_parent_anchors,
    )
    from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
    from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import LeadCheckerCheckpoint
    from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
        LeadCheckerPoolWorkflow,
    )
    from forersi.workflow_runtimes.exploration_pool.task import (
        ReferenceBenchmark,
        Task,
        TaskBudgets,
        TaskRevision,
        TaskStop,
        TaskSubmission,
    )
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow
    from forersi.workflow_runtimes.handoffs.briefing import (
        MAX_TURN1_BRIEFING_BYTES,
        AttributionCategory,
        BriefingKind,
        DeadEndAutopsy,
        HandoffSection,
        KickDirective,
        Turn1Briefing,
        VerifiedFact,
    )
    from forersi.workflow_runtimes.handoffs.register import (
        WORKING_REGISTER_FILENAME,
        append_working_register_reminder,
        build_and_persist_working_register,
        working_register_path,
    )
    from forersi.workflow_runtimes.handoffs.register_projection import (
        format_working_register_reminder,
        match_sensitive_principle_paths,
    )
    from forersi.workflow_runtimes.handoffs.turn_errors import AgentKickedTurnError
    from forersi.workflow_runtimes.knowledge.markdown import (
        knowledge_template_path,
        validate_knowledge_markdown,
    )
    from forersi.workflow_runtimes.knowledge.publication import (
        KnowledgeTurnDiff,
        copy_knowledge_tree,
        diff_knowledge_snapshots,
        initialize_empty_knowledge_tree,
        mirror_knowledge_tree,
        rebuild_knowledge_index,
        snapshot_knowledge_files,
        validate_companion_overlay_tree,
        validate_knowledge_tree,
    )
    from forersi.workflow_runtimes.knowledge.resolver import (
        ResolvedKnowledge,
        SnapshottedKnowledge,
        discover_available_knowledge,
        load_snapshotted_session_knowledge,
        resolve_builtin_knowledge_dir,
        resolve_knowledge_output_target,
        resolve_knowledge_specs,
        session_knowledge_snapshots_root,
        snapshot_session_knowledge,
    )
    from forersi.workflow_runtimes.knowledge.shared_docs import (
        MESSAGES_DIR_NAME,
        SHARED_DIR_NAME,
        WORKGROUPS_SHARED_DIR_NAME,
        SharedDocEntry,
        SharedDocs,
        SharedVisibilityScope,
    )
    from forersi.workflow_runtimes.knowledge.store import (
        CompanionAsset,
        KnowledgeEntry,
        KnowledgeStore,
    )
    from forersi.workflow_runtimes.monitoring.session_monitor import (
        InFlightPulseMonitor,
        MemberInFlightPulse,
        SessionMonitor,
        SessionSnapshot,
        build_monitored_session_context,
        capture_session_snapshot,
        evaluate_wakeup_reasons,
        resolve_monitored_session_target,
        summarize_session_agent_conversations,
    )
    from forersi.workflow_runtimes.monitoring.status_header import (
        build_checker_header,
        build_session_overview,
        build_status_header,
    )
    from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
    from forersi.workflow_runtimes.runtime.agent_scheduler import (
        AgentAllocation,
        AgentScheduler,
        Quota,
    )
    from forersi.workflow_runtimes.runtime.subworkflows import (
        SubworkflowBinding,
        SubworkflowResult,
        delegate_subagent,
    )
    from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
    from forersi.workflow_runtimes.state_graph import (
        ExpectedToolCalls,
        InboxMessage,
        StateGraph,
        StateTransitionError,
        StepSpec,
        TransitionRecord,
    )
    from forersi.workflow_runtimes.types import AgentState, WorkflowState
    from forersi.workflow_runtimes.workflow_check.hygiene import (
        WorkflowHygieneReport,
        check_workflow_hygiene,
    )
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups
    from forersi.workflow_runtimes.workspaces.change_summary import collect_workspace_numstat_lines
    from forersi.workflow_runtimes.workspaces.provisioning import (
        provision_workspace_checkout,
        prune_git_worktrees,
        remove_provisioned_workspace,
    )

LAZY_EXPORTS = {
    "ACTIVE_EXPLORATION_STATUSES": "forersi.workflow_runtimes.exploration_pool:ACTIVE_EXPLORATION_STATUSES",
    "AgentAllocation": "forersi.workflow_runtimes.runtime.agent_scheduler:AgentAllocation",
    "AgentKickedTurnError": "forersi.workflow_runtimes.handoffs.turn_errors:AgentKickedTurnError",
    "AgentScheduler": "forersi.workflow_runtimes.runtime.agent_scheduler:AgentScheduler",
    "AgentState": "forersi.workflow_runtimes.types:AgentState",
    "AttributionCategory": "forersi.workflow_runtimes.handoffs.briefing:AttributionCategory",
    "BaseAgent": "forersi.workflow_runtimes.base_agent:BaseAgent",
    "BaseCoordinatorAgent": "forersi.workflow_runtimes.exploration_pool.coordinator:BaseCoordinatorAgent",
    "BaseWorkflow": "forersi.workflow_runtimes.base_workflow:BaseWorkflow",
    "BriefingKind": "forersi.workflow_runtimes.handoffs.briefing:BriefingKind",
    "CompanionAsset": "forersi.workflow_runtimes.knowledge.store:CompanionAsset",
    "DeadEndAutopsy": "forersi.workflow_runtimes.handoffs.briefing:DeadEndAutopsy",
    "DeterministicEvalContract": "forersi.workflow_runtimes.evaluation.ladder:DeterministicEvalContract",
    "EvaluationLadder": "forersi.workflow_runtimes.evaluation.ladder:EvaluationLadder",
    "EvaluationRung": "forersi.workflow_runtimes.evaluation.ladder:EvaluationRung",
    "ExecutionMode": "forersi.workflow_runtimes.evaluation.report:ExecutionMode",
    "ExpectedToolCalls": "forersi.workflow_runtimes.state_graph:ExpectedToolCalls",
    "ExperimentMetricResult": "forersi.workflow_runtimes.evaluation.report:ExperimentMetricResult",
    "ExperimentReport": "forersi.workflow_runtimes.evaluation.report:ExperimentReport",
    "ExperimentReportSubmission": "forersi.workflow_runtimes.evaluation.report:ExperimentReportSubmission",
    "ExplorationItem": "forersi.workflow_runtimes.exploration_pool:ExplorationItem",
    "ExplorationPool": "forersi.workflow_runtimes.exploration_pool:ExplorationPool",
    "ExplorationSubmission": "forersi.workflow_runtimes.exploration_pool:ExplorationSubmission",
    "HandoffSection": "forersi.workflow_runtimes.handoffs.briefing:HandoffSection",
    "InFlightPulseMonitor": "forersi.workflow_runtimes.monitoring.session_monitor:InFlightPulseMonitor",
    "InboxMessage": "forersi.workflow_runtimes.state_graph:InboxMessage",
    "KickDirective": "forersi.workflow_runtimes.handoffs.briefing:KickDirective",
    "KnowledgeEntry": "forersi.workflow_runtimes.knowledge.store:KnowledgeEntry",
    "KnowledgeStore": "forersi.workflow_runtimes.knowledge.store:KnowledgeStore",
    "KnowledgeTurnDiff": "forersi.workflow_runtimes.knowledge.publication:KnowledgeTurnDiff",
    "LeadCheckerCheckpoint": "forersi.workflow_runtimes.exploration_pool.cycle_checkpoint:LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow": "forersi.workflow_runtimes.exploration_pool.lead_checker_workflow:LeadCheckerPoolWorkflow",
    "MAX_TURN1_BRIEFING_BYTES": "forersi.workflow_runtimes.handoffs.briefing:MAX_TURN1_BRIEFING_BYTES",
    "MESSAGES_DIR_NAME": "forersi.workflow_runtimes.knowledge.shared_docs:MESSAGES_DIR_NAME",
    "MemberInFlightPulse": "forersi.workflow_runtimes.monitoring.session_monitor:MemberInFlightPulse",
    "MemberUsage": "forersi.agent_runtimes.usage.summary:MemberUsage",
    "MetricTarget": "forersi.workflow_runtimes.evaluation.report:MetricTarget",
    "ModelPricing": "forersi.agent_runtimes.usage.summary:ModelPricing",
    "PlannedWaveRun": "forersi.workflow_runtimes.evaluation.wave_planning:PlannedWaveRun",
    "PricingTier": "forersi.agent_runtimes.usage.summary:PricingTier",
    "Quota": "forersi.workflow_runtimes.runtime.agent_scheduler:Quota",
    "ReadonlyIntegrityManifest": "forersi.workflow_runtimes.evaluation.readonly_integrity:ReadonlyIntegrityManifest",
    "ReferenceBenchmark": "forersi.workflow_runtimes.exploration_pool.task:ReferenceBenchmark",
    "ReferenceSession": "forersi.workflow_runtimes.base_workflow:ReferenceSession",
    "ResolvedKnowledge": "forersi.workflow_runtimes.knowledge.resolver:ResolvedKnowledge",
    "SHARED_DIR_NAME": "forersi.workflow_runtimes.knowledge.shared_docs:SHARED_DIR_NAME",
    "SessionMonitor": "forersi.workflow_runtimes.monitoring.session_monitor:SessionMonitor",
    "SessionSnapshot": "forersi.workflow_runtimes.monitoring.session_monitor:SessionSnapshot",
    "SessionUsageSummary": "forersi.agent_runtimes.usage.summary:SessionUsageSummary",
    "SharedCache": "forersi.workflow_runtimes.base_workflow:SharedCache",
    "SharedDocEntry": "forersi.workflow_runtimes.knowledge.shared_docs:SharedDocEntry",
    "SharedDocs": "forersi.workflow_runtimes.knowledge.shared_docs:SharedDocs",
    "SharedVisibilityScope": "forersi.workflow_runtimes.knowledge.shared_docs:SharedVisibilityScope",
    "SnapshottedKnowledge": "forersi.workflow_runtimes.knowledge.resolver:SnapshottedKnowledge",
    "StateGraph": "forersi.workflow_runtimes.state_graph:StateGraph",
    "StateTransitionError": "forersi.workflow_runtimes.state_graph:StateTransitionError",
    "StepSpec": "forersi.workflow_runtimes.state_graph:StepSpec",
    "SubworkflowBinding": "forersi.workflow_runtimes.runtime.subworkflows:SubworkflowBinding",
    "SubworkflowResult": "forersi.workflow_runtimes.runtime.subworkflows:SubworkflowResult",
    "Task": "forersi.workflow_runtimes.exploration_pool.task:Task",
    "TaskBudgets": "forersi.workflow_runtimes.exploration_pool.task:TaskBudgets",
    "TaskPoolWorkflow": "forersi.workflow_runtimes.exploration_pool.task_pool_workflow:TaskPoolWorkflow",
    "TaskRevision": "forersi.workflow_runtimes.exploration_pool.task:TaskRevision",
    "TaskStop": "forersi.workflow_runtimes.exploration_pool.task:TaskStop",
    "TaskSubmission": "forersi.workflow_runtimes.exploration_pool.task:TaskSubmission",
    "TokenUsage": "forersi.agent_runtimes.usage.summary:TokenUsage",
    "TransitionRecord": "forersi.workflow_runtimes.state_graph:TransitionRecord",
    "Turn1Briefing": "forersi.workflow_runtimes.handoffs.briefing:Turn1Briefing",
    "VerifiedFact": "forersi.workflow_runtimes.handoffs.briefing:VerifiedFact",
    "WORKGROUPS_SHARED_DIR_NAME": "forersi.workflow_runtimes.knowledge.shared_docs:WORKGROUPS_SHARED_DIR_NAME",
    "WORKING_REGISTER_FILENAME": "forersi.workflow_runtimes.handoffs.register:WORKING_REGISTER_FILENAME",
    "WarmStateHygieneReceipt": "forersi.workflow_runtimes.evaluation.report:WarmStateHygieneReceipt",
    "WatchdogReports": "forersi.workflow_runtimes.monitoring.watchdog_reports:WatchdogReports",
    "WaveCandidateDescriptor": "forersi.workflow_runtimes.evaluation.wave_planning:WaveCandidateDescriptor",
    "WorkflowHygieneReport": "forersi.workflow_runtimes.workflow_check.hygiene:WorkflowHygieneReport",
    "WorkflowRunner": "forersi.workflow_runtimes.runtime.workflow_runner:WorkflowRunner",
    "WorkflowState": "forersi.workflow_runtimes.types:WorkflowState",
    "Workgroup": "forersi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "forersi.workflow_runtimes.workgroup:Workgroups",
    "append_working_register_reminder": "forersi.workflow_runtimes.handoffs.register:append_working_register_reminder",
    "build_and_persist_working_register": "forersi.workflow_runtimes.handoffs.register:build_and_persist_working_register",
    "build_checker_header": "forersi.workflow_runtimes.monitoring.status_header:build_checker_header",
    "build_monitored_session_context": "forersi.workflow_runtimes.monitoring.session_monitor:build_monitored_session_context",
    "build_session_overview": "forersi.workflow_runtimes.monitoring.status_header:build_session_overview",
    "build_status_header": "forersi.workflow_runtimes.monitoring.status_header:build_status_header",
    "capture_session_snapshot": "forersi.workflow_runtimes.monitoring.session_monitor:capture_session_snapshot",
    "check_workflow_hygiene": "forersi.workflow_runtimes.workflow_check.hygiene:check_workflow_hygiene",
    "collect_session_usage": "forersi.agent_runtimes.usage.summary:collect_session_usage",
    "collect_workspace_numstat_lines": "forersi.workflow_runtimes.workspaces.change_summary:collect_workspace_numstat_lines",
    "copy_knowledge_tree": "forersi.workflow_runtimes.knowledge.publication:copy_knowledge_tree",
    "delegate_subagent": "forersi.workflow_runtimes.runtime.subworkflows:delegate_subagent",
    "diff_knowledge_snapshots": "forersi.workflow_runtimes.knowledge.publication:diff_knowledge_snapshots",
    "discover_available_knowledge": "forersi.workflow_runtimes.knowledge.resolver:discover_available_knowledge",
    "evaluate_wakeup_reasons": "forersi.workflow_runtimes.monitoring.session_monitor:evaluate_wakeup_reasons",
    "format_working_register_reminder": "forersi.workflow_runtimes.handoffs.register_projection:format_working_register_reminder",
    "initialize_empty_knowledge_tree": "forersi.workflow_runtimes.knowledge.publication:initialize_empty_knowledge_tree",
    "knowledge_template_path": "forersi.workflow_runtimes.knowledge.markdown:knowledge_template_path",
    "load_snapshotted_session_knowledge": "forersi.workflow_runtimes.knowledge.resolver:load_snapshotted_session_knowledge",
    "match_sensitive_principle_paths": "forersi.workflow_runtimes.handoffs.register_projection:match_sensitive_principle_paths",
    "mirror_knowledge_tree": "forersi.workflow_runtimes.knowledge.publication:mirror_knowledge_tree",
    "order_wave_candidates_by_affinity": "forersi.workflow_runtimes.evaluation.wave_planning:order_wave_candidates_by_affinity",
    "provision_workspace_checkout": "forersi.workflow_runtimes.workspaces.provisioning:provision_workspace_checkout",
    "prune_git_worktrees": "forersi.workflow_runtimes.workspaces.provisioning:prune_git_worktrees",
    "rebuild_knowledge_index": "forersi.workflow_runtimes.knowledge.publication:rebuild_knowledge_index",
    "remove_provisioned_workspace": "forersi.workflow_runtimes.workspaces.provisioning:remove_provisioned_workspace",
    "resolve_builtin_knowledge_dir": "forersi.workflow_runtimes.knowledge.resolver:resolve_builtin_knowledge_dir",
    "resolve_knowledge_output_target": "forersi.workflow_runtimes.knowledge.resolver:resolve_knowledge_output_target",
    "resolve_knowledge_specs": "forersi.workflow_runtimes.knowledge.resolver:resolve_knowledge_specs",
    "resolve_monitored_session_target": "forersi.workflow_runtimes.monitoring.session_monitor:resolve_monitored_session_target",
    "session_knowledge_snapshots_root": "forersi.workflow_runtimes.knowledge.resolver:session_knowledge_snapshots_root",
    "snapshot_knowledge_files": "forersi.workflow_runtimes.knowledge.publication:snapshot_knowledge_files",
    "snapshot_session_knowledge": "forersi.workflow_runtimes.knowledge.resolver:snapshot_session_knowledge",
    "summarize_session_agent_conversations": "forersi.workflow_runtimes.monitoring.session_monitor:summarize_session_agent_conversations",
    "validate_and_select_parent_anchors": "forersi.workflow_runtimes.exploration_pool:validate_and_select_parent_anchors",
    "validate_companion_overlay_tree": "forersi.workflow_runtimes.knowledge.publication:validate_companion_overlay_tree",
    "validate_knowledge_markdown": "forersi.workflow_runtimes.knowledge.markdown:validate_knowledge_markdown",
    "validate_knowledge_tree": "forersi.workflow_runtimes.knowledge.publication:validate_knowledge_tree",
    "working_register_path": "forersi.workflow_runtimes.handoffs.register:working_register_path",
}

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "MAX_TURN1_BRIEFING_BYTES",
    "MESSAGES_DIR_NAME",
    "SHARED_DIR_NAME",
    "WORKGROUPS_SHARED_DIR_NAME",
    "WORKING_REGISTER_FILENAME",
    "AgentAllocation",
    "AgentKickedTurnError",
    "AgentScheduler",
    "AgentState",
    "AttributionCategory",
    "BaseAgent",
    "BaseCoordinatorAgent",
    "BaseWorkflow",
    "BriefingKind",
    "CompanionAsset",
    "DeadEndAutopsy",
    "DeterministicEvalContract",
    "EvaluationLadder",
    "EvaluationRung",
    "ExecutionMode",
    "ExpectedToolCalls",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExplorationItem",
    "ExplorationPool",
    "ExplorationSubmission",
    "HandoffSection",
    "InFlightPulseMonitor",
    "InboxMessage",
    "KickDirective",
    "KnowledgeEntry",
    "KnowledgeStore",
    "KnowledgeTurnDiff",
    "LeadCheckerCheckpoint",
    "LeadCheckerPoolWorkflow",
    "MemberInFlightPulse",
    "MemberUsage",
    "MetricTarget",
    "ModelPricing",
    "PlannedWaveRun",
    "PricingTier",
    "Quota",
    "ReadonlyIntegrityManifest",
    "ReferenceBenchmark",
    "ReferenceSession",
    "ResolvedKnowledge",
    "SessionMonitor",
    "SessionSnapshot",
    "SessionUsageSummary",
    "SharedCache",
    "SharedDocEntry",
    "SharedDocs",
    "SharedVisibilityScope",
    "SnapshottedKnowledge",
    "StateGraph",
    "StateTransitionError",
    "StepSpec",
    "SubworkflowBinding",
    "SubworkflowResult",
    "Task",
    "TaskBudgets",
    "TaskPoolWorkflow",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "TokenUsage",
    "TransitionRecord",
    "Turn1Briefing",
    "VerifiedFact",
    "WarmStateHygieneReceipt",
    "WatchdogReports",
    "WaveCandidateDescriptor",
    "WorkflowHygieneReport",
    "WorkflowRunner",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
    "append_working_register_reminder",
    "build_and_persist_working_register",
    "build_checker_header",
    "build_monitored_session_context",
    "build_session_overview",
    "build_status_header",
    "capture_session_snapshot",
    "check_workflow_hygiene",
    "collect_session_usage",
    "collect_workspace_numstat_lines",
    "copy_knowledge_tree",
    "delegate_subagent",
    "diff_knowledge_snapshots",
    "discover_available_knowledge",
    "evaluate_wakeup_reasons",
    "format_working_register_reminder",
    "initialize_empty_knowledge_tree",
    "knowledge_template_path",
    "load_snapshotted_session_knowledge",
    "match_sensitive_principle_paths",
    "mirror_knowledge_tree",
    "order_wave_candidates_by_affinity",
    "provision_workspace_checkout",
    "prune_git_worktrees",
    "rebuild_knowledge_index",
    "remove_provisioned_workspace",
    "resolve_builtin_knowledge_dir",
    "resolve_knowledge_output_target",
    "resolve_knowledge_specs",
    "resolve_monitored_session_target",
    "session_knowledge_snapshots_root",
    "snapshot_knowledge_files",
    "snapshot_session_knowledge",
    "summarize_session_agent_conversations",
    "validate_and_select_parent_anchors",
    "validate_companion_overlay_tree",
    "validate_knowledge_markdown",
    "validate_knowledge_tree",
    "working_register_path",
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
    """Return sorted workflow runtime attributes including lazy SDK symbols."""
    return sorted([*globals(), *LAZY_EXPORTS])
