# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-watchdog` workflow for continuous telemetry oversight and blind-checked interventions."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agents.auditor.tools import (
        MatureNodeDemotionSpec,
        MeasurementInvalidationSpec,
        QueuedExperimentCancellationSpec,
        WatchdogAuditDecision,
    )
    from .agents.checker.tools import InterventionCheckDecision
    from .attach import ATTACHED_WATCHDOG_SIDECAR_NAME, run_attached_watchdog_sidecar
    from .workflow import SidecarWatchdogWorkflow

PACKAGE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()

__all__ = [
    "ATTACHED_WATCHDOG_SIDECAR_NAME",
    "PACKAGE_DIR",
    "PROMPTS_DIR",
    "InterventionCheckDecision",
    "MatureNodeDemotionSpec",
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "SidecarWatchdogWorkflow",
    "WatchdogAuditDecision",
    "run_attached_watchdog_sidecar",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `SidecarWatchdogWorkflow`, `run_attached_watchdog_sidecar`, and schema types."""
    if name == "SidecarWatchdogWorkflow":
        from .workflow import SidecarWatchdogWorkflow

        return SidecarWatchdogWorkflow
    if name in ("ATTACHED_WATCHDOG_SIDECAR_NAME", "run_attached_watchdog_sidecar"):
        from . import attach

        return getattr(attach, name)
    if name == "InterventionCheckDecision":
        from .agents.checker.tools import InterventionCheckDecision

        return InterventionCheckDecision
    if name in (
        "MatureNodeDemotionSpec",
        "MeasurementInvalidationSpec",
        "QueuedExperimentCancellationSpec",
        "WatchdogAuditDecision",
    ):
        from .agents.auditor import tools as auditor_tools

        return getattr(auditor_tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
