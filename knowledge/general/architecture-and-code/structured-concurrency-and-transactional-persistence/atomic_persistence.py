# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured concurrency (`asyncio.TaskGroup`), crash-atomic `os.replace`, and WAL idempotency.

Execution flow:
    async tasks  --> run_scoped_workers(timeout_s) --> cancels & awaits all siblings before exit
    file writes  --> atomic_write_text(path, data) --> sibling .tmp + fsync + os.replace
    DB mutations --> IdempotentLedgerStore         --> WAL + BEGIN IMMEDIATE + idempotency_key
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "IdempotencyConflictError",
    "IdempotentLedgerStore",
    "LedgerCommitResult",
    "atomic_write_text",
    "run_scoped_workers",
]


class IdempotencyConflictError(ValueError):
    """Raised when an idempotency key is reused with different mutation parameters."""


@dataclass(frozen=True, slots=True)
class LedgerCommitResult:
    """Outcome of an idempotent transactional credit/debit operation."""

    account_id: str
    new_balance: int
    replayed_from_ledger: bool


def atomic_write_text(
    target_path: Path,
    content: str,
    *,
    inject_mid_write_fault: bool = False,
) -> None:
    """Atomically replace `target_path` via same-directory temp file, fsync, and os.replace."""
    parent = target_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(raw_tmp)
    try:
        payload = content.encode("utf-8")
        half = len(payload) // 2
        os.write(fd, payload[:half])
        if inject_mid_write_fault:
            raise RuntimeError("Simulated mid-write crash after writing half payload.")
        os.write(fd, payload[half:])
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_path, target_path)
    except BaseException:
        if fd != -1:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


async def run_scoped_workers(
    jobs: Sequence[Callable[[], Awaitable[str]]],
    *,
    timeout_s: float,
) -> list[str]:
    """Run all `jobs` inside one lexical TaskGroup bounded by a monotonic timeout."""
    results: list[str] = [""] * len(jobs)

    async def _run_indexed(idx: int, fn: Callable[[], Awaitable[str]]) -> None:
        results[idx] = await fn()

    async with asyncio.timeout(timeout_s), asyncio.TaskGroup() as group:
        for i, job_fn in enumerate(jobs):
            group.create_task(_run_indexed(i, job_fn))
    return results


class IdempotentLedgerStore:
    """SQLite WAL store combining domain mutation and idempotency recording in one transaction."""

    __slots__ = ("_conn",)

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=5.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS accounts ("
            "account_id TEXT PRIMARY KEY, balance INTEGER NOT NULL)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applied_intents (
                idempotency_key TEXT PRIMARY KEY,
                payload_sha256 TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    def apply_delta(
        self,
        account_id: str,
        delta: int,
        *,
        idempotency_key: str,
    ) -> LedgerCommitResult:
        """Apply `delta` exactly once per `idempotency_key` under `BEGIN IMMEDIATE`."""
        fingerprint = hashlib.sha256(f"{account_id}:{delta}".encode()).hexdigest()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT payload_sha256, result_json FROM applied_intents WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                saved_hash, saved_json = str(existing[0]), str(existing[1])
                if saved_hash != fingerprint:
                    raise IdempotencyConflictError(
                        f"Key {idempotency_key!r} reused with altered delta."
                    )
                parsed = json.loads(saved_json)
                self._conn.execute("COMMIT")
                return LedgerCommitResult(
                    account_id=str(parsed["account_id"]),
                    new_balance=int(parsed["new_balance"]),
                    replayed_from_ledger=True,
                )

            row = self._conn.execute(
                "SELECT balance FROM accounts WHERE account_id = ?",
                (account_id,),
            ).fetchone()
            cur_bal = int(row[0]) if row is not None else 0
            new_bal = cur_bal + delta
            if new_bal < 0:
                raise ValueError(f"Insufficient balance ({cur_bal}) for delta {delta}.")

            self._conn.execute(
                "INSERT INTO accounts (account_id, balance) VALUES (?, ?) "
                "ON CONFLICT(account_id) DO UPDATE SET balance = excluded.balance",
                (account_id, new_bal),
            )
            result_blob = json.dumps({"account_id": account_id, "new_balance": new_bal})
            self._conn.execute(
                "INSERT INTO applied_intents (idempotency_key, payload_sha256, result_json) "
                "VALUES (?, ?, ?)",
                (idempotency_key, fingerprint, result_blob),
            )
            self._conn.execute("COMMIT")
            return LedgerCommitResult(
                account_id=account_id,
                new_balance=new_bal,
                replayed_from_ledger=False,
            )
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
