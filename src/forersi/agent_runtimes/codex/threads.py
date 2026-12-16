# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Persistent ownership bindings and rollout lookup for workflow-managed Codex threads."""

import re
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from forersi.sessions.manager import open_session_index
from forersi.utils.paths import write_private_text

__all__ = [
    "CodexThread",
    "archive_member_thread",
    "member_record_files",
    "member_subagent_files",
    "member_thread_id",
    "open_thread_index",
    "register_subagent_thread",
]

EXPECTED_THREAD_COLUMNS = frozenset(
    {"workflow", "member", "thread_id", "codex_home", "sqlite_home", "log_dir"}
)


@dataclass(frozen=True)
class CodexThread:
    """Thread UUID, initial rollout path, and Codex storage directories for one workflow member."""

    id: str
    rollout: Path
    home: Path
    sqlite_home: Path
    log_dir: str | None

    def register(self, workflow: Path, record: Path) -> None:
        """Record `(workflow, member) -> thread_id` in the user's SQLite index and `<member>.id`.

        Called by `CodexAgentRuntime.bind_conversation()` before attaching the TUI pane so
        `forersi delete` can locate and delete native threads even if startup fails afterward.
        """
        with open_thread_index() as index:
            index.execute(
                "INSERT INTO codex_threads "
                "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(workflow),
                    record.name,
                    self.id,
                    str(self.home),
                    str(self.sqlite_home),
                    self.log_dir,
                ),
            )
        write_private_text(record, self.id + "\n")

    def record_files(self) -> tuple[Path, ...]:
        """Locate all rollout files for `self.id` across active, archived, and compressed stores.

        Consumed by `CodexAgentRuntime.conversation_files()` for Watchdog transcript audits. A
        native revert writes a replacement rollout file for the same thread UUID; when both `.jsonl`
        and `.jsonl.zst` exist for the same stem, prefers the uncompressed `.jsonl`.
        """
        pattern = f"rollout-*-{self.id}*.jsonl*"
        candidates = {
            self.rollout,
            *(self.home / "sessions").glob(pattern),
            *(self.home / "sessions").glob(f"*/*/*/{pattern}"),
            *(self.home / "archived_sessions").glob(pattern),
        }
        filename = re.compile(
            rf"rollout-[\dT-]+-{re.escape(self.id)}(?:_[\da-f-]+)?\.jsonl(?:\.zst)?"
        )
        return tuple(
            sorted(
                path
                for path in candidates
                if filename.fullmatch(path.name)
                and path.is_file()
                and not (path.suffix == ".zst" and path.with_suffix("").is_file())
            )
        )


def member_thread_id(workflow: Path, record: Path) -> str | None:
    """Return the bound Codex `thread_id` when both `open_thread_index()` and `record` agree.

    Called by `CodexAgentRuntime.open_conversation()`. Raises `ValueError` if a
    copied or tampered project cache disagrees with the user-level SQLite ownership table.
    """
    with open_thread_index() as index:
        row = index.execute(
            "SELECT thread_id FROM codex_threads WHERE workflow = ? AND member = ?",
            (str(workflow), record.name),
        ).fetchone()
    registered = row[0] if row else None
    saved = record.read_text(encoding="utf-8").strip() if record.is_file() else None
    if saved != registered:
        raise ValueError(f"Codex member binding does not match the registered workflow: {record}")
    return registered


def archive_member_thread(workflow: Path, record: Path) -> bool:
    """Move `(workflow, record.name)` from `codex_threads` into `codex_thread_history` on reset."""
    with open_thread_index() as index:
        row = index.execute(
            "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
            "WHERE workflow = ? AND member = ?",
            (str(workflow), record.name),
        ).fetchone()
        if row is None:
            record.unlink(missing_ok=True)
            return False
        thread_id, codex_home, sqlite_home, log_dir = row
        index.execute(
            "INSERT OR IGNORE INTO codex_thread_history "
            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (str(workflow), record.name, thread_id, codex_home, sqlite_home, log_dir),
        )
        index.execute(
            "DELETE FROM codex_threads WHERE workflow = ? AND member = ?",
            (str(workflow), record.name),
        )
    record.unlink(missing_ok=True)
    return True


def register_subagent_thread(
    workflow: Path,
    record: Path,
    subagent_thread_id: str,
    parent: CodexThread,
) -> None:
    """Record a native child subagent `thread_id` under `(workflow, record.name)` for usage and cleanup."""
    clean_id = subagent_thread_id.strip()
    if not clean_id or clean_id == parent.id:
        return
    with open_thread_index() as index:
        index.execute(
            "INSERT OR IGNORE INTO codex_subagent_threads "
            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(workflow),
                record.name,
                clean_id,
                str(parent.home),
                str(parent.sqlite_home),
                parent.log_dir,
            ),
        )


def member_record_files(workflow: Path, record: Path) -> tuple[Path, ...]:
    """Return all historical, scoped, and active rollout files owned by `(workflow, record)`."""
    canonical_stem = record.name.split(".", 1)[0]
    exact_member = f"{canonical_stem}.id"
    scoped_pattern = f"{canonical_stem}.scope-%.id"
    with open_thread_index() as index:
        history_rows = index.execute(
            "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_thread_history "
            "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
            (str(workflow), exact_member, scoped_pattern),
        ).fetchall()
        active_rows = index.execute(
            "SELECT member, thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
            "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
            (str(workflow), exact_member, scoped_pattern),
        ).fetchall()
    files: list[Path] = []
    for thread_id, codex_home, sqlite_home, log_dir in history_rows:
        home = Path(codex_home)
        for path in CodexThread(
            id=thread_id,
            rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
            home=home,
            sqlite_home=Path(sqlite_home),
            log_dir=log_dir,
        ).record_files():
            if path not in files:
                files.append(path)
    for member_col, thread_id, codex_home, sqlite_home, log_dir in active_rows:
        id_candidate = record.parent / str(member_col)
        if id_candidate.is_file() and id_candidate.read_text(encoding="utf-8").strip() == thread_id:
            home = Path(codex_home)
            for path in CodexThread(
                id=thread_id,
                rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
                home=home,
                sqlite_home=Path(sqlite_home),
                log_dir=log_dir,
            ).record_files():
                if path not in files:
                    files.append(path)
    return tuple(files)


def member_subagent_files(workflow: Path, record: Path) -> tuple[Path, ...]:
    """Return native child subagent rollout files recorded under `(workflow, record)`."""
    canonical_stem = record.name.split(".", 1)[0]
    exact_member = f"{canonical_stem}.id"
    scoped_pattern = f"{canonical_stem}.scope-%.id"
    with open_thread_index() as index:
        subagent_rows = index.execute(
            "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_subagent_threads "
            "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
            (str(workflow), exact_member, scoped_pattern),
        ).fetchall()
    files: list[Path] = []
    for thread_id, codex_home, sqlite_home, log_dir in subagent_rows:
        home = Path(codex_home)
        for path in CodexThread(
            id=thread_id,
            rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
            home=home,
            sqlite_home=Path(sqlite_home),
            log_dir=log_dir,
        ).record_files():
            if path not in files:
                files.append(path)
    return tuple(files)


INITIALIZED_CODEX_THREAD_INDEXES: set[Path] = set()


@contextmanager
def open_thread_index() -> Generator[sqlite3.Connection]:
    """Open a SQLite transaction on `codex_threads` inside the user's ForeRSI session index.

    Keeping thread ownership in `Config.SESSION_INDEX_PATH` rather than inside the project's
    `cache/` directory prevents untrusted files in `cache/` from steering `forersi delete` into
    deleting unrelated Codex conversations.
    """
    from forersi.sessions.manager import session_index_path

    resolved_index = session_index_path().resolve()
    needs_init = (
        resolved_index not in INITIALIZED_CODEX_THREAD_INDEXES or not resolved_index.is_file()
    )
    with open_session_index() as index:
        if needs_init:
            index.execute(
                "CREATE TABLE IF NOT EXISTS codex_threads ("
                "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT, "
                "PRIMARY KEY (workflow, member))"
            )
            index.execute(
                "CREATE TABLE IF NOT EXISTS codex_thread_history ("
                "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT)"
            )
            index.execute(
                "CREATE TABLE IF NOT EXISTS codex_subagent_threads ("
                "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT)"
            )
            for table in ("codex_threads", "codex_thread_history", "codex_subagent_threads"):
                columns = {row[1] for row in index.execute(f"PRAGMA table_info({table})")}
                if columns != EXPECTED_THREAD_COLUMNS:
                    raise RuntimeError(
                        f"Codex thread table {table!r} in ForeRSI's session index uses an "
                        "incompatible schema; remove the outdated index database and retry."
                    )
            INITIALIZED_CODEX_THREAD_INDEXES.add(resolved_index)
        yield index
