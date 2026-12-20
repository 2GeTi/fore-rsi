# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""General-purpose reusable sidecar workflows (`sidecar-watchdog`, `sidecar-checker`, `sidecar-knowledge`)."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflows.sidecar.checker.workflow import SidecarCheckerWorkflow
    from forersi.workflows.sidecar.knowledge.workflow import SidecarKnowledgeWorkflow
    from forersi.workflows.sidecar.watchdog.workflow import SidecarWatchdogWorkflow

LAZY_EXPORTS = {
    "SidecarCheckerWorkflow": "forersi.workflows.sidecar.checker.workflow:SidecarCheckerWorkflow",
    "SidecarKnowledgeWorkflow": "forersi.workflows.sidecar.knowledge.workflow:SidecarKnowledgeWorkflow",
    "SidecarWatchdogWorkflow": "forersi.workflows.sidecar.watchdog.workflow:SidecarWatchdogWorkflow",
}

__all__ = [
    "SidecarCheckerWorkflow",
    "SidecarKnowledgeWorkflow",
    "SidecarWatchdogWorkflow",
]


def __getattr__(name: str) -> object:
    """Resolve built-in sidecar workflow classes lazily on first access."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy workflow classes."""
    return sorted([*globals(), *LAZY_EXPORTS])
