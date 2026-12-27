# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner transactional lease store and AST pass-through glue detector.

Ownership flow:
    caller --> TaskLeaseStore (single SQLite owner: priority claim, auto-expire, zombie guard)
    source --> detect_passthrough_wrappers (AST audit flagging 0-value 1-line forwarding glue)
"""

from __future__ import annotations

import ast
import sqlite3
from dataclasses import dataclass

__all__ = [
    "ClaimedLease",
    "TaskLeaseStore",
    "detect_passthrough_wrappers",
]


@dataclass(frozen=True, slots=True)
class ClaimedLease:
    """Immutable lease snapshot returned to a worker upon atomic claim."""

    task_id: str
    worker_id: str
    priority: int
    lease_expires_at: float


class TaskLeaseStore:
    """Single-owner deep module managing task queueing, expiring leases, and worker capacity."""

    __slots__ = ("_conn", "_lease_ttl_s")

    def __init__(self, *, lease_ttl_s: float = 30.0) -> None:
        if lease_ttl_s <= 0.0:
            raise ValueError(f"lease_ttl_s must be > 0, got {lease_ttl_s}")
        self._lease_ttl_s = lease_ttl_s
        self._conn = sqlite3.connect(":memory:", isolation_level=None)
        self._conn.execute(
            """
            CREATE TABLE tasks (
                task_id TEXT PRIMARY KEY,
                priority INTEGER NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('queued', 'leased', 'completed')),
                worker_id TEXT,
                expires_at REAL
            )
            """
        )

    def active_lease_count(self, *, now_s: float) -> int:
        """Return count of currently unexpired leased tasks."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE state = 'leased' AND expires_at > ?",
            (now_s,),
        ).fetchone()
        return int(row[0])

    def enqueue(self, task_id: str, *, priority: int) -> None:
        """Insert a fresh task into the `'queued'` state."""
        self._conn.execute(
            "INSERT INTO tasks (task_id, priority, state, worker_id, expires_at) "
            "VALUES (?, ?, 'queued', NULL, NULL)",
            (task_id, priority),
        )

    def claim_next(
        self,
        worker_id: str,
        *,
        now_s: float,
        max_concurrent_per_worker: int = 1,
    ) -> ClaimedLease | None:
        """Reclaim any expired leases and atomically lease the highest-priority runnable task.

        Flow:
            BEGIN IMMEDIATE --> _reclaim_expired_locked(now_s)
                            --> check worker capacity --> select highest-priority queued task
                            --> mark leased + COMMIT (or ROLLBACK on error)
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._reclaim_expired_locked(now_s=now_s)
            held = self._conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE state = 'leased' AND worker_id = ?",
                (worker_id,),
            ).fetchone()[0]
            if int(held) >= max_concurrent_per_worker:
                self._conn.execute("COMMIT")
                return None

            row = self._conn.execute(
                """
                SELECT task_id, priority FROM tasks
                WHERE state = 'queued'
                ORDER BY priority DESC, task_id ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                self._conn.execute("COMMIT")
                return None

            task_id, priority = str(row[0]), int(row[1])
            expires_at = now_s + self._lease_ttl_s
            self._conn.execute(
                "UPDATE tasks SET state = 'leased', worker_id = ?, expires_at = ? "
                "WHERE task_id = ?",
                (worker_id, expires_at, task_id),
            )
            self._conn.execute("COMMIT")
            return ClaimedLease(
                task_id=task_id,
                worker_id=worker_id,
                priority=priority,
                lease_expires_at=expires_at,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def complete(self, task_id: str, *, worker_id: str, now_s: float) -> bool:
        """Mark `task_id` completed if and only if `worker_id` still holds an unexpired lease."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._reclaim_expired_locked(now_s=now_s)
            cur = self._conn.execute(
                "UPDATE tasks SET state = 'completed', worker_id = NULL, expires_at = NULL "
                "WHERE task_id = ? AND state = 'leased' AND worker_id = ?",
                (task_id, worker_id),
            )
            self._conn.execute("COMMIT")
            return cur.rowcount == 1
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _reclaim_expired_locked(self, *, now_s: float) -> None:
        self._conn.execute(
            "UPDATE tasks SET state = 'queued', worker_id = NULL, expires_at = NULL "
            "WHERE state = 'leased' AND expires_at <= ?",
            (now_s,),
        )


def detect_passthrough_wrappers(python_source: str) -> list[str]:
    """Return function names that merely forward all parameters unchanged to a single callee."""
    tree = ast.parse(python_source)
    shallow: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = [
            stmt
            for stmt in node.body
            if not (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
        ]
        if (
            len(body) != 1
            or not isinstance(body[0], ast.Return)
            or not isinstance(body[0].value, ast.Call)
        ):
            continue
        call = body[0].value
        declared = [
            a.arg
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            if a.arg != "self"
        ]
        forwarded_pos = [a.id for a in call.args if isinstance(a, ast.Name)]
        forwarded_kw = [
            kw.value.id
            for kw in call.keywords
            if kw.arg == getattr(kw.value, "id", None) and isinstance(kw.value, ast.Name)
        ]
        if (
            declared
            and (forwarded_pos + forwarded_kw) == declared
            and len(call.args) + len(call.keywords) == len(declared)
        ):
            shallow.append(node.name)
    return shallow
