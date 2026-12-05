# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""OpenAI Codex CLI runtime adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import CodexAgentRuntime

__all__ = ["CodexAgentRuntime"]


def __getattr__(name: str) -> object:
    """Lazily import `CodexAgentRuntime` so `codex.usage` scans avoid loading runtime plumbing."""
    if name == "CodexAgentRuntime":
        from .runtime import CodexAgentRuntime

        globals()[name] = CodexAgentRuntime
        return CodexAgentRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
