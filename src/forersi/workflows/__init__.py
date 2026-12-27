# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in ForeRSI workflows across the Task, Workflow, and Infrastructure layers plus reusable sidecars."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflows.maintain.default.workflow import ForersiMaintainWorkflow
    from forersi.workflows.rsi.default.workflow import RsiDefaultWorkflow
    from forersi.workflows.sidecar.checker.workflow import SidecarCheckerWorkflow
    from forersi.workflows.sidecar.knowledge.distill.workflow import (
        SidecarKnowledgeDistillWorkflow,
    )
    from forersi.workflows.sidecar.knowledge.live.workflow import SidecarKnowledgeLiveWorkflow
    from forersi.workflows.sidecar.knowledge.survey.workflow import SidecarKnowledgeSurveyWorkflow
    from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow
    from forersi.workflows.task.default.workflow import TaskDefaultWorkflow
    from forersi.workflows.task.inference.workflow import TaskInferenceWorkflow

LAZY_EXPORTS = {
    "ForersiMaintainWorkflow": "forersi.workflows.maintain.default.workflow:ForersiMaintainWorkflow",
    "RsiDefaultWorkflow": "forersi.workflows.rsi.default.workflow:RsiDefaultWorkflow",
    "SidecarCheckerWorkflow": "forersi.workflows.sidecar.checker.workflow:SidecarCheckerWorkflow",
    "SidecarKnowledgeDistillWorkflow": (
        "forersi.workflows.sidecar.knowledge.distill.workflow:SidecarKnowledgeDistillWorkflow"
    ),
    "SidecarKnowledgeLiveWorkflow": (
        "forersi.workflows.sidecar.knowledge.live.workflow:SidecarKnowledgeLiveWorkflow"
    ),
    "SidecarKnowledgeSurveyWorkflow": (
        "forersi.workflows.sidecar.knowledge.survey.workflow:SidecarKnowledgeSurveyWorkflow"
    ),
    "SidecarWatchdogWorkflow": "forersi.workflows.sidecar.watchdog.workflow:SidecarWatchdogWorkflow",
    "TaskDefaultWorkflow": "forersi.workflows.task.default.workflow:TaskDefaultWorkflow",
    "TaskInferenceWorkflow": "forersi.workflows.task.inference.workflow:TaskInferenceWorkflow",
}

__all__ = [
    "ForersiMaintainWorkflow",
    "RsiDefaultWorkflow",
    "SidecarCheckerWorkflow",
    "SidecarKnowledgeDistillWorkflow",
    "SidecarKnowledgeLiveWorkflow",
    "SidecarKnowledgeSurveyWorkflow",
    "SidecarWatchdogWorkflow",
    "TaskDefaultWorkflow",
    "TaskInferenceWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve built-in workflow classes lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy workflow classes."""
    return sorted([*globals(), *LAZY_EXPORTS])
