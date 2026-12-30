# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for continuous full-team and self-auditing oversight."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attach import ATTACHED_WATCHDOG_SIDECAR_NAME, run_attached_watchdog_sidecar
    from .checkpoint import WATCHDOG_CAUSAL_RESET_FILENAME, SidecarWatchdogCheckpoint
    from .tools import (
        CoordinatorAgent,
        NodeInvalidation,
        SeatRestart,
        WatchdogAgent,
        WatchdogDecision,
        WatchdogMessage,
        WatchdogRoleQuota,
    )
    from .workflow import SidecarWatchdogWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()

__all__ = [
    "ATTACHED_WATCHDOG_SIDECAR_NAME",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "CoordinatorAgent",
    "NodeInvalidation",
    "SeatRestart",
    "SidecarWatchdogCheckpoint",
    "SidecarWatchdogWorkflow",
    "WatchdogAgent",
    "WatchdogDecision",
    "WatchdogMessage",
    "WatchdogRoleQuota",
    "run_attached_watchdog_sidecar",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `SidecarWatchdogWorkflow`, `run_attached_watchdog_sidecar`, and schemas."""
    if name == "SidecarWatchdogWorkflow":
        from .workflow import SidecarWatchdogWorkflow

        return SidecarWatchdogWorkflow
    if name in ("ATTACHED_WATCHDOG_SIDECAR_NAME", "run_attached_watchdog_sidecar"):
        from . import attach

        return getattr(attach, name)
    if name in ("WATCHDOG_CAUSAL_RESET_FILENAME", "SidecarWatchdogCheckpoint"):
        from . import checkpoint

        return getattr(checkpoint, name)
    if name in (
        "CoordinatorAgent",
        "NodeInvalidation",
        "SeatRestart",
        "WatchdogAgent",
        "WatchdogDecision",
        "WatchdogMessage",
        "WatchdogRoleQuota",
    ):
        from . import tools

        return getattr(tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
