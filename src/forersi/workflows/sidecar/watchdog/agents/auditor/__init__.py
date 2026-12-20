# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Auditor role package for `SidecarWatchdogWorkflow`."""

from .agent import (
    AuditorAgent,
    build_watchdog_coverage_cursor,
    collect_watchdog_telemetry,
)
from .staging import (
    ApplyStagedResult,
    StagedDiffSummary,
    WatchdogStagingArea,
    apply_staged_changes,
    clear_watchdog_staging,
    collect_staged_changes,
    prepare_watchdog_staging,
)
from .tools import (
    MatureNodeDemotionSpec,
    MeasurementInvalidationSpec,
    QueuedExperimentCancellationSpec,
    WatchdogAuditDecision,
    is_urgent_watchdog_incident,
)

__all__ = [
    "ApplyStagedResult",
    "AuditorAgent",
    "MatureNodeDemotionSpec",
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "StagedDiffSummary",
    "WatchdogAuditDecision",
    "WatchdogStagingArea",
    "apply_staged_changes",
    "build_watchdog_coverage_cursor",
    "clear_watchdog_staging",
    "collect_staged_changes",
    "collect_watchdog_telemetry",
    "is_urgent_watchdog_incident",
    "prepare_watchdog_staging",
]
