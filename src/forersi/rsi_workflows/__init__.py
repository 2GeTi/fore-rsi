# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Layer-2 RSI workflows (`rsi-default`)."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .default.preflight import preflight_workflow_directory
    from .default.workflow import DefaultRsiWorkflow

LAZY_EXPORTS = {
    "DefaultRsiWorkflow": "forersi.rsi_workflows.default.workflow:DefaultRsiWorkflow",
    "preflight_workflow_directory": "forersi.rsi_workflows.default.preflight:preflight_workflow_directory",
}

__all__ = [
    "DefaultRsiWorkflow",
    "preflight_workflow_directory",
]


def __getattr__(name: str) -> object:
    """Resolve built-in RSI workflow symbols lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value
