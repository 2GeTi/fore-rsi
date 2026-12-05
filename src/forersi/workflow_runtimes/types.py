# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared Pydantic string validation aliases used across workflow stores and MCP tool schemas.

Consumed by `TaskSubmission`, `ExplorationPool`, `ExperimentReport`, `AgentScheduler`,
and role MCP tool handlers so empty strings, whitespace-only values, and embedded control
or line-break characters are rejected uniformly at schema validation boundaries.
"""

from typing import Annotated

from pydantic import StringConstraints

# Non-empty string stripped of leading and trailing whitespace.
RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Single-line `RequiredText` rejecting ASCII control bytes and Unicode line/paragraph separators (U+2028/U+2029).
SingleLineText = Annotated[RequiredText, StringConstraints(pattern=r"^[^\x00-\x1f\x7f-\x9f  ]+$")]
