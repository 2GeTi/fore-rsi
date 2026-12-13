# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Canonical execution and host-liveness states for ForeRSI workflow sessions.

`WorkflowRunner` records lifecycle transitions (`RUNNING` -> `COMPLETED` / `STOPPED` /
`FAILED`) in `workflow.json`, while `sessions.manager` (`forersi list`) and
`WorkProgressApp` reconcile a saved `RUNNING` state against host process liveness
(`INTERRUPTED` or `UNKNOWN`).
"""

from enum import StrEnum

__all__ = ["WorkflowState"]


class WorkflowState(StrEnum):
    """Persisted outcomes and observed liveness states for a workflow session.

    Lifecycle transitions:
        RUNNING --> COMPLETED    (all workflow branches settled normally)
                +-> STOPPED      (stopped via `forersi stop`, Ctrl+C, deadline, or stop condition)
                +-> FAILED       (unhandled workflow exception)
                +-> INTERRUPTED  (observed when saved state is RUNNING but host process exited)
        UNKNOWN                  (host PID/timestamp missing or OS denied process inspection)
    """

    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    UNKNOWN = "unknown"
