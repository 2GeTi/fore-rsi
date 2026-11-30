# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared runtime primitives for scheduling agents, workgroups, tasks, and session artifacts."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
    from fore_rsi.workflow_runtimes.experiment_report import (
        EXPERIMENT_TIER_ORDER,
        ExperimentMetricResult,
        ExperimentReport,
        ExperimentReportSubmission,
        ExperimentTier,
        MetricTarget,
    )
    from fore_rsi.workflow_runtimes.exploration_pool import (
        ExplorationItem,
        ExplorationPool,
        ExplorationSubmission,
    )
    from fore_rsi.workflow_runtimes.run_state import WorkflowState
    from fore_rsi.workflow_runtimes.task import (
        Task,
        TaskRevision,
        TaskStop,
        TaskSubmission,
    )
    from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
    from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner
    from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups

_EXPORTS = {
    "AgentAllocation": "fore_rsi.workflow_runtimes.agent_scheduler:AgentAllocation",
    "AgentScheduler": "fore_rsi.workflow_runtimes.agent_scheduler:AgentScheduler",
    "AgentState": "fore_rsi.workflow_runtimes.base_agent:AgentState",
    "BaseAgent": "fore_rsi.workflow_runtimes.base_agent:BaseAgent",
    "BaseWorkflow": "fore_rsi.workflow_runtimes.base_workflow:BaseWorkflow",
    "EXPERIMENT_TIER_ORDER": "fore_rsi.workflow_runtimes.experiment_report:EXPERIMENT_TIER_ORDER",
    "ExpectedToolCalls": "fore_rsi.workflow_runtimes.base_agent:ExpectedToolCalls",
    "ExperimentMetricResult": "fore_rsi.workflow_runtimes.experiment_report:ExperimentMetricResult",
    "ExperimentReport": "fore_rsi.workflow_runtimes.experiment_report:ExperimentReport",
    "ExperimentReportSubmission": "fore_rsi.workflow_runtimes.experiment_report:ExperimentReportSubmission",
    "ExperimentTier": "fore_rsi.workflow_runtimes.experiment_report:ExperimentTier",
    "ExplorationItem": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationItem",
    "ExplorationPool": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationPool",
    "ExplorationSubmission": "fore_rsi.workflow_runtimes.exploration_pool:ExplorationSubmission",
    "ForkSnapshot": "fore_rsi.workflow_runtimes.base_agent:ForkSnapshot",
    "InboxMessage": "fore_rsi.workflow_runtimes.base_agent:InboxMessage",
    "MetricTarget": "fore_rsi.workflow_runtimes.experiment_report:MetricTarget",
    "Quota": "fore_rsi.workflow_runtimes.agent_scheduler:Quota",
    "Task": "fore_rsi.workflow_runtimes.task:Task",
    "TaskRevision": "fore_rsi.workflow_runtimes.task:TaskRevision",
    "TaskStop": "fore_rsi.workflow_runtimes.task:TaskStop",
    "TaskSubmission": "fore_rsi.workflow_runtimes.task:TaskSubmission",
    "WatchdogReports": "fore_rsi.workflow_runtimes.watchdog_reports:WatchdogReports",
    "WorkflowRunner": "fore_rsi.workflow_runtimes.workflow_runner:WorkflowRunner",
    "WorkflowState": "fore_rsi.workflow_runtimes.run_state:WorkflowState",
    "Workgroup": "fore_rsi.workflow_runtimes.workgroup:Workgroup",
    "Workgroups": "fore_rsi.workflow_runtimes.workgroup:Workgroups",
}

__all__ = [
    "EXPERIMENT_TIER_ORDER",
    "AgentAllocation",
    "AgentScheduler",
    "AgentState",
    "BaseAgent",
    "BaseWorkflow",
    "ExpectedToolCalls",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExperimentTier",
    "ExplorationItem",
    "ExplorationPool",
    "ExplorationSubmission",
    "ForkSnapshot",
    "InboxMessage",
    "MetricTarget",
    "Quota",
    "Task",
    "TaskRevision",
    "TaskStop",
    "TaskSubmission",
    "WatchdogReports",
    "WorkflowRunner",
    "WorkflowState",
    "Workgroup",
    "Workgroups",
]


def __getattr__(name: str) -> object:
    """Resolve workflow runtime symbols on first access."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])
