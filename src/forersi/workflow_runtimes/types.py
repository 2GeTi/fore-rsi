# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared Pydantic string validation aliases used across workflow stores and MCP tool schemas.

Consumed by `TaskSubmission`, `ExplorationPool`, `ExperimentReport`, `AgentScheduler`,
and role MCP tool handlers so empty strings, whitespace-only values, and non-whitespace
control bytes are rejected uniformly while embedded line breaks normalize to single spaces.
"""

import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BeforeValidator, StringConstraints

type RoleActivityKind = Literal[
    "coordinating",
    "supervising",
    "working",
    "measuring",
    "reviewing",
    "oversight",
]

VALID_ROLE_ACTIVITY_KINDS: frozenset[str] = frozenset(
    {
        "coordinating",
        "supervising",
        "working",
        "measuring",
        "reviewing",
        "oversight",
    }
)

__all__ = [
    "BASELINE_ID",
    "VALID_ROLE_ACTIVITY_KINDS",
    "RequiredText",
    "RoleActivityKind",
    "SingleLineText",
    "WorkflowState",
]

# Built-in and custom workflows register the initial unedited configuration as exploration `#0`.
BASELINE_ID = "0"

LINE_BREAK_WHITESPACE_RE = re.compile(r"\s*[\r\n\t\u2028\u2029]+\s*")


def normalize_single_line_text(value: object) -> object:
    """Collapse embedded line breaks, tabs, and Unicode line separators into single spaces."""
    if isinstance(value, str):
        return LINE_BREAK_WHITESPACE_RE.sub(" ", value).strip()
    return value


# Non-empty string stripped of leading and trailing whitespace.
RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Single-line `RequiredText` normalizing line breaks/tabs and rejecting remaining control bytes.
SingleLineText = Annotated[
    RequiredText,
    BeforeValidator(normalize_single_line_text),
    StringConstraints(pattern=r"^[^\x00-\x1f\x7f-\x9f  ]+$"),
]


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
