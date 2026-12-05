# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pi Coding Agent CLI runtime adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import PiAgentRuntime

__all__ = ["PiAgentRuntime"]


def __getattr__(name: str) -> object:
    """Lazily import `PiAgentRuntime` so lightweight `pi.usage` scans avoid loading runtime plumbing."""
    if name == "PiAgentRuntime":
        from .runtime import PiAgentRuntime

        globals()[name] = PiAgentRuntime
        return PiAgentRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
