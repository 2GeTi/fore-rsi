# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Claude Code CLI runtime adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import ClaudeCodeAgentRuntime

__all__ = ["ClaudeCodeAgentRuntime"]


def __getattr__(name: str) -> object:
    """Lazily import `ClaudeCodeAgentRuntime` so `claude_code.usage` scans avoid runtime imports."""
    if name == "ClaudeCodeAgentRuntime":
        from .runtime import ClaudeCodeAgentRuntime

        globals()[name] = ClaudeCodeAgentRuntime
        return ClaudeCodeAgentRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
