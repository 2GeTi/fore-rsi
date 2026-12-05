# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity CLI (`agy`) runtime adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import AntigravityAgentRuntime

__all__ = ["AntigravityAgentRuntime"]


def __getattr__(name: str) -> object:
    """Lazily import `AntigravityAgentRuntime` so `antigravity.usage` avoids loading runtime plumbing."""
    if name == "AntigravityAgentRuntime":
        from .runtime import AntigravityAgentRuntime

        globals()[name] = AntigravityAgentRuntime
        return AntigravityAgentRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
