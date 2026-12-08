# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-1 task workflows (`default`, `inference`)."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .default.workflow import DefaultWorkflow
    from .inference.workflow import InferenceWorkflow

LAZY_EXPORTS = {
    "DefaultWorkflow": "forersi.task_workflows.default.workflow:DefaultWorkflow",
    "InferenceWorkflow": "forersi.task_workflows.inference.workflow:InferenceWorkflow",
}

__all__ = [
    "DefaultWorkflow",
    "InferenceWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve built-in task workflow classes lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value
