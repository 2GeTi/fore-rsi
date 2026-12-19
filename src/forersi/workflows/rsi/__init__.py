# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in Workflow-layer recursive self-improvement packages (`rsi-default`)."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflows.rsi.default.workflow import RsiDefaultWorkflow

LAZY_EXPORTS = {
    "RsiDefaultWorkflow": "forersi.workflows.rsi.default.workflow:RsiDefaultWorkflow",
}

__all__ = ["RsiDefaultWorkflow"]


def __getattr__(name: str) -> object:
    """Resolve built-in RSI workflow classes lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy workflow classes."""
    return sorted([*globals(), *LAZY_EXPORTS])
