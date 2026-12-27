# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Real-SQLite active-path verification contrasting schema drift against MagicMock false greens.

Verification flow:
    TelemetryStore (SQLite WAL producer) --> evaluate_slo_clean (active-path consumer)
                                         +-> evaluate_slo_stale_schema_caller (exposes drift)
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

__all__ = [
    "LatencySummary",
    "TelemetryReaderProtocol",
    "TelemetryStore",
    "evaluate_slo_clean",
    "evaluate_slo_stale_schema_caller",
]


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Aggregated tail latency snapshot computed across real persisted events."""

    service: str
    sample_count: int
    p95_ms: float
    breached_slo: bool


class TelemetryReaderProtocol(Protocol):
    """Structural read contract consumed by SLO alert evaluators."""

    def fetch_recent_events(self, *, service: str, limit: int = 100) -> list[dict[str, int]]: ...


class TelemetryStore:
    """Real single-owner SQLite telemetry store persisting microsecond `duration_us` rows."""

    __slots__ = ("_conn",)

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE events (service TEXT NOT NULL, duration_us INTEGER NOT NULL)"
        )

    def close(self) -> None:
        """Close underlying SQLite connection handle."""
        self._conn.close()

    def fetch_recent_events(self, *, service: str, limit: int = 100) -> list[dict[str, int]]:
        """Return persisted telemetry rows using canonical `duration_us` microsecond keys."""
        rows = self._conn.execute(
            "SELECT duration_us FROM events WHERE service = ? ORDER BY rowid DESC LIMIT ?",
            (service, limit),
        ).fetchall()
        return [{"duration_us": int(r[0])} for r in rows]

    def record_batch(self, service: str, *, durations_ms: Sequence[float]) -> None:
        """Persist `durations_ms` atomically in microseconds under `BEGIN IMMEDIATE`."""
        rows = [(service, round(ms * 1000.0)) for ms in durations_ms]
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.executemany("INSERT INTO events (service, duration_us) VALUES (?, ?)", rows)
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise


def evaluate_slo_clean(
    store: TelemetryReaderProtocol,
    service: str,
    *,
    slo_p95_ms: float,
) -> LatencySummary:
    """Compute P95 latency in milliseconds from real `duration_us` rows."""
    rows = store.fetch_recent_events(service=service)
    if not rows:
        return LatencySummary(service=service, sample_count=0, p95_ms=0.0, breached_slo=False)
    ordered = sorted(float(row["duration_us"]) / 1000.0 for row in rows)
    idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    p95 = ordered[idx]
    return LatencySummary(
        service=service,
        sample_count=len(ordered),
        p95_ms=p95,
        breached_slo=(p95 > slo_p95_ms),
    )


def evaluate_slo_stale_schema_caller(
    store: TelemetryReaderProtocol,
    service: str,
    *,
    slo_p95_ms: float,
) -> LatencySummary:
    """Counterexample consumer reading stale `duration_ms` key after producer migration."""
    rows = store.fetch_recent_events(service=service)
    ordered = sorted(float(row["duration_ms"]) for row in rows)
    idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    p95 = ordered[idx] if ordered else 0.0
    return LatencySummary(
        service=service,
        sample_count=len(ordered),
        p95_ms=p95,
        breached_slo=(p95 > slo_p95_ms),
    )
