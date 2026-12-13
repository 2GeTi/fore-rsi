# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-1 task execution workflows (`task-default`, `task-inference`)."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflows.task.default.workflow import TaskDefaultWorkflow
    from forersi.workflows.task.inference.workflow import TaskInferenceWorkflow

LAZY_EXPORTS = {
    "TaskDefaultWorkflow": "forersi.workflows.task.default.workflow:TaskDefaultWorkflow",
    "TaskInferenceWorkflow": "forersi.workflows.task.inference.workflow:TaskInferenceWorkflow",
}

__all__ = [
    "TaskDefaultWorkflow",
    "TaskInferenceWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve built-in task workflow classes lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy workflow classes."""
    return sorted([*globals(), *LAZY_EXPORTS])
