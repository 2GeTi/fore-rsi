# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only SQLite session snapshot, activity ledger, member snapshots, and Watchdog report store."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session_snapshot import (
        MemberSnapshot,
        NodeSnapshot,
        SessionSnapshot,
        capture_session_snapshot,
        format_session_snapshot,
    )

__all__ = [
    "MemberSnapshot",
    "NodeSnapshot",
    "SessionSnapshot",
    "capture_session_snapshot",
    "format_session_snapshot",
]


def __getattr__(name: str) -> object:
    """Lazily resolve `session_snapshot` symbols to avoid circular imports during package init."""
    if name in __all__:
        from . import session_snapshot

        return getattr(session_snapshot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
