# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate ForeRSI session lifecycles (`list`, `stop`, `delete`) and SQLite storage bindings."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import subprocess
import threading
from collections.abc import Generator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from time import monotonic

from loguru import logger

from forersi.config import Config, session_index_path
from forersi.sessions.location import (
    cleanup_session_agent_working_directories,
    is_relocated_session_directory,
    is_valid_terminal_session_name,
)
from forersi.utils.paths import (
    open_lock_file_handle,
    resolve_project_path,
    try_lock_file_nonblocking,
    unlock_file,
)
from forersi.utils.terminal import run_terminal, terminal_attached_clients
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "SessionLockedError",
    "bind_session_storage",
    "delete_session",
    "find_terminal_session",
    "get_workflow_session_directory",
    "immediate_sqlite_transaction",
    "list_sessions",
    "open_session_index",
    "read_session_bindings",
    "resolve_session_storage",
    "session_startup",
    "stop_inactive_session",
    "stop_session",
    "stop_workflow_and_terminal",
    "unbind_session_storage",
]


class SessionLockedError(RuntimeError):
    """Raised when `session_startup` cannot acquire the non-blocking lock for a session."""


EXPECTED_SESSIONS_COLUMNS = frozenset({"session_name", "output_dir"})
SQLITE_BUSY_TIMEOUT_MS = 30_000
INITIALIZED_SESSION_INDEXES: set[Path] = set()
_SESSION_INDEX_INIT_LOCK = threading.Lock()


def _collect_local_sessions(
    output_dir: Path,
) -> tuple[dict[str, Path], dict[str, dict[str, object]]]:
    bindings = read_session_bindings()
    canonical_bindings = {k: resolve_project_path(v).resolve() for k, v in bindings.items()}
    canonical_default = resolve_project_path(output_dir).resolve()
    scan_dirs: dict[Path, Path] = {}
    for candidate in (output_dir, *bindings.values()):
        scan_dirs.setdefault(resolve_project_path(candidate).resolve(), candidate)
    workflows: dict[str, dict[str, object]] = {}
    for canonical_dir, directory in scan_dirs.items():
        for session in WorkflowRunner.list_workflow_sessions(directory):
            name = str(session["session_name"])
            if canonical_bindings.get(name, canonical_default) == canonical_dir:
                workflows[name] = session
    return bindings, workflows


async def list_sessions(output_dir: Path) -> None:
    """Print a combined table of workflow records and local terminal server sessions to stdout."""
    bindings, workflows = await asyncio.to_thread(_collect_local_sessions, output_dir)
    result = await run_terminal(["session", "list", "--json"], capture_output=True)
    terminals = {s["name"]: s for s in json.loads(result.stdout)["sessions"]}

    rows = [("SESSION", "WORKFLOW", "WORKFLOW_STATE", "TERMINAL_SERVER")]
    for name in sorted(bindings.keys() | workflows.keys() | terminals.keys()):
        term = terminals.get(name)
        if term is None:
            term_status = "—"
        elif term.get("connection_error") is not None:
            term_status = "unavailable"
            logger.warning("{}: terminal server unavailable: {}", name, term["connection_error"])
        else:
            term_status = "running" if term["running"] else "stopped"
        wf = workflows.get(name)
        rows.append(
            (
                name,
                str(wf["workflow_name"]) if wf else "—",
                str(wf.get("state", "—")) if wf else "—",
                term_status,
            )
        )

    widths = [max(len(v) for v in col) for col in zip(*rows, strict=True)]
    for row in rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths, strict=True)).rstrip())


def _resolve_stop_target(name: str, output_dir: Path, *, honor_binding: bool) -> tuple[Path, bool]:
    bound_dir = read_session_bindings().get(name)
    if honor_binding:
        output_dir = resolve_session_storage(name, output_dir)
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    bound_exists = (
        bound_dir is not None and WorkflowRunner.session_record_path(bound_dir, name).is_file()
    )
    owns_terminal = not is_relocated_session_directory(session_dir) and (
        honor_binding
        or bound_dir is None
        or not bound_exists
        or resolve_project_path(bound_dir).resolve() == resolve_project_path(output_dir).resolve()
    )
    return output_dir, owns_terminal


async def stop_session(name: str, output_dir: Path, *, honor_binding: bool = True) -> None:
    """Stop `name`'s workflow host and terminal server while preserving all saved session data."""
    output_dir, owns_terminal = await asyncio.to_thread(
        _resolve_stop_target, name, output_dir, honor_binding=honor_binding
    )
    session = await find_terminal_session(name) if owns_terminal else None
    workflow_state = await stop_workflow_and_terminal(
        name,
        output_dir,
        session,
        allow_relocated_record=not honor_binding,
    )
    if session is None and workflow_state is None:
        raise ValueError(f"Session {name!r} was not found.")
    print(f"stopped session {name}")


async def stop_inactive_session(name: str, output_dir: Path) -> bool:
    """Stop `name`'s standby host and terminal server when unattached and not actively `RUNNING`."""
    output_dir = await asyncio.to_thread(resolve_session_storage, name, output_dir)
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    if await asyncio.to_thread(_read_workflow_state, session_dir) == WorkflowState.RUNNING.value:
        return False

    deadline = monotonic() + 0.3
    attached = await terminal_attached_clients(name)
    while attached is not None and attached > 0 and monotonic() < deadline:
        await asyncio.sleep(0.02)
        attached = await terminal_attached_clients(name)
    if attached is not None and attached > 0:
        return False

    if await asyncio.to_thread(_read_workflow_state, session_dir) == WorkflowState.RUNNING.value:
        return False

    terminal_session = await find_terminal_session(name)
    await stop_workflow_and_terminal(name, output_dir, terminal_session, best_effort=True)
    from forersi.workflow_runtimes.handoffs.quota_recovery import (
        spawn_detached_quota_resume_watcher,
    )

    await asyncio.to_thread(spawn_detached_quota_resume_watcher, name, session_dir)
    return True


def _resolve_delete_target(
    name: str, output_dir: Path, *, honor_binding: bool
) -> tuple[Path, Path, Path | None, bool, bool, bool]:
    bound_dir = read_session_bindings().get(name)
    if honor_binding and bound_dir is not None:
        output_dir = bound_dir
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    matches_binding = (
        bound_dir is not None
        and resolve_project_path(bound_dir).resolve() == resolve_project_path(output_dir).resolve()
    )
    bound_exists = (
        bound_dir is not None and WorkflowRunner.session_record_path(bound_dir, name).is_file()
    )
    owns_terminal = not is_relocated_session_directory(session_dir) and (
        honor_binding or not bound_exists or matches_binding
    )
    has_session_record = WorkflowRunner.session_record_path(output_dir, name).exists()
    return output_dir, session_dir, bound_dir, matches_binding, owns_terminal, has_session_record


async def delete_session(name: str, output_dir: Path, *, honor_binding: bool = True) -> None:
    """Stop `name` and remove its terminal session, session output directory, and storage binding."""
    (
        output_dir,
        session_dir,
        bound_dir,
        matches_binding,
        owns_terminal,
        has_session_record,
    ) = await asyncio.to_thread(
        _resolve_delete_target, name, output_dir, honor_binding=honor_binding
    )
    session = await find_terminal_session(name) if owns_terminal else None
    has_binding = (honor_binding and bound_dir is not None) or matches_binding
    if not (has_session_record or has_binding or session is not None):
        raise ValueError(f"Session {name!r} was not found.")
    await stop_workflow_and_terminal(name, output_dir, session, best_effort=True)
    if session is not None:
        await run_terminal(["session", "delete", "--", name], capture_output=True)

    if has_session_record or has_binding:
        await asyncio.to_thread(cleanup_session_agent_working_directories, session_dir)
        await WorkflowRunner.delete_workflow_session(name, output_dir)
    if bound_dir is not None and (honor_binding or matches_binding):
        await asyncio.to_thread(unbind_session_storage, name, bound_dir)
    print(f"deleted session {name}")


@contextmanager
def session_startup(name: str) -> Generator[None]:
    """Serialize startup, stop, and deletion operations for `name` via non-blocking OS file lock."""
    WorkflowRunner.session_directory(Path(), name)
    lock_stem = (
        name
        if is_valid_terminal_session_name(name)
        else f"dir-{hashlib.sha256(name.encode('utf-8')).hexdigest()[:16]}"
    )
    lock_path = session_index_path().parent / "session-locks" / f"{lock_stem}.lock"
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = open_lock_file_handle(lock_path)
    locked = False
    try:
        locked = try_lock_file_nonblocking(handle)
        if not locked:
            raise SessionLockedError(f"Session {name!r} is already being opened or managed.")
        yield
    finally:
        try:
            if locked:
                unlock_file(handle)
        finally:
            handle.close()


def resolve_session_storage(session_name: str | None, output_dir: Path) -> Path:
    """Return the bound output directory for `session_name`, or `output_dir` for a new session."""
    name = session_name if session_name is not None else Config.DEFAULT_SESSION_NAME
    bound = read_session_bindings().get(name)
    return resolve_project_path(bound) if bound is not None else resolve_project_path(output_dir)


def get_workflow_session_directory(session_name: str) -> Path:
    """Return `<bound_output_dir>/<session_name>` for read-only UI viewers."""
    output_dir = read_session_bindings().get(session_name)
    if output_dir is None:
        raise ValueError(f"Session {session_name!r} has no saved storage binding.")
    return WorkflowRunner.session_directory(resolve_project_path(output_dir), session_name)


def read_session_bindings() -> dict[str, Path]:
    """Read all `session_name -> output_dir` bindings without creating an empty database file."""
    index_path = session_index_path()
    if not index_path.exists():
        return {}
    with (
        open_session_index() as index,
        closing(index.execute("SELECT session_name, output_dir FROM sessions")) as cursor,
    ):
        return {name: Path(directory) for name, directory in cursor.fetchall()}


def bind_session_storage(session_name: str | None, output_dir: Path) -> bool:
    """Bind `session_name` to canonical absolute `output_dir` in `sessions.sqlite3`."""
    name = session_name if session_name is not None else Config.DEFAULT_SESSION_NAME
    resolved_output = resolve_project_path(output_dir)
    with open_session_index(write=True) as index:
        with closing(
            index.execute(
                "INSERT INTO sessions (session_name, output_dir) VALUES (?, ?) "
                "ON CONFLICT(session_name) DO NOTHING",
                (name, str(resolved_output)),
            )
        ) as insert_cursor:
            was_inserted = insert_cursor.rowcount == 1
        with closing(
            index.execute("SELECT output_dir FROM sessions WHERE session_name = ?", (name,))
        ) as select_cursor:
            row = select_cursor.fetchone()
        existing_dir = Path(row[0])
        if resolve_project_path(existing_dir).resolve() != resolved_output.resolve():
            raise RuntimeError(
                f"Session {name!r} was bound to {row[0]!r} by another startup. "
                "Run the command again to use that location."
            )
        if not existing_dir.is_absolute():
            with closing(
                index.execute(
                    "UPDATE sessions SET output_dir = ? WHERE session_name = ?",
                    (str(resolved_output), name),
                )
            ):
                pass
        return was_inserted


def unbind_session_storage(name: str, output_dir: Path) -> None:
    """Delete the `(name, output_dir)` binding after session deletion or startup rollback."""
    canonical_output = resolve_project_path(output_dir).resolve()
    with open_session_index(write=True) as index:
        with closing(
            index.execute("SELECT output_dir FROM sessions WHERE session_name = ?", (name,))
        ) as cursor:
            row = cursor.fetchone()
        if row is not None and resolve_project_path(Path(row[0])).resolve() == canonical_output:
            with closing(index.execute("DELETE FROM sessions WHERE session_name = ?", (name,))):
                pass


@contextmanager
def immediate_sqlite_transaction(connection: sqlite3.Connection) -> Generator[sqlite3.Connection]:
    """Execute a mutating SQLite block under `BEGIN IMMEDIATE` with rollback on error."""
    if connection.in_transaction:
        yield connection
        return
    with closing(connection.execute("BEGIN IMMEDIATE")):
        pass
    try:
        yield connection
    except BaseException:
        if connection.in_transaction:
            with suppress(sqlite3.Error), closing(connection.execute("ROLLBACK")):
                pass
        raise
    else:
        if connection.in_transaction:
            with closing(connection.execute("COMMIT")):
                pass


@contextmanager
def open_session_index(*, write: bool = False) -> Generator[sqlite3.Connection]:
    """Open a WAL-backed SQLite connection on `session_index_path()` (shared with Codex threads)."""
    index_path = session_index_path()
    index_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_index = index_path.resolve()
    with _SESSION_INDEX_INIT_LOCK:
        file_missing = not resolved_index.is_file()
        needs_init = resolved_index not in INITIALIZED_SESSION_INDEXES or file_missing
    with closing(sqlite3.connect(resolved_index, timeout=30.0, isolation_level=None)) as index:
        for pragma_sql in (
            f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}",
            "PRAGMA synchronous=NORMAL",
            "PRAGMA foreign_keys=ON",
        ):
            with closing(index.execute(pragma_sql)):
                pass
        if needs_init:
            with _SESSION_INDEX_INIT_LOCK:
                if resolved_index not in INITIALIZED_SESSION_INDEXES or file_missing:
                    with closing(index.execute("PRAGMA journal_mode=WAL")):
                        pass
                    with immediate_sqlite_transaction(index):
                        with closing(
                            index.execute(
                                "CREATE TABLE IF NOT EXISTS sessions ("
                                "session_name TEXT PRIMARY KEY NOT NULL, output_dir TEXT NOT NULL)"
                            )
                        ):
                            pass
                        with closing(index.execute("PRAGMA table_info(sessions)")) as cursor:
                            columns = {row[1] for row in cursor.fetchall()}
                        if columns != EXPECTED_SESSIONS_COLUMNS:
                            raise RuntimeError(
                                f"Session index at {index_path} uses an incompatible schema; "
                                f"remove {index_path} and retry."
                            )
                    INITIALIZED_SESSION_INDEXES.add(resolved_index)
        if write:
            with immediate_sqlite_transaction(index):
                yield index
        else:
            yield index


async def find_terminal_session(name: str) -> dict[str, object] | None:
    """Look up `name` in `forersi-terminal session list --json`; return `None` if absent."""
    if not is_valid_terminal_session_name(name):
        return None
    result = await run_terminal(["session", "list", "--json"], capture_output=True)
    return next(
        (s for s in json.loads(result.stdout)["sessions"] if s["name"] == name),
        None,
    )


async def stop_workflow_and_terminal(
    name: str,
    output_dir: Path,
    session: dict[str, object] | None,
    *,
    best_effort: bool = False,
    allow_relocated_record: bool = False,
    teardown_leases: bool = True,
) -> WorkflowState | None:
    """Stop any lazy hydration watcher and workflow host before stopping the terminal server."""
    from forersi.sessions.host import cancel_lazy_pane_hydration

    await cancel_lazy_pane_hydration(name)
    workflow_state = await WorkflowRunner.stop_workflow_session(
        name,
        output_dir,
        best_effort=best_effort,
        allow_relocated_record=allow_relocated_record,
        teardown_leases=teardown_leases,
    )
    current = await find_terminal_session(name) if session is not None else None
    if current is not None and (current["running"] or current.get("connection_error") is not None):
        try:
            await run_terminal(["session", "stop", "--", name], capture_output=True)
        except subprocess.CalledProcessError:
            refreshed = await find_terminal_session(name)
            if (
                not best_effort
                and refreshed is not None
                and (refreshed["running"] or refreshed.get("connection_error") is not None)
            ):
                raise
    return workflow_state


def _read_workflow_state(session_dir: Path) -> str | None:
    """Read `state` from `<session_dir>/runtime/workflow.json`, returning `None` on errors."""
    try:
        wf = WorkflowRunner.read_workflow_session(session_dir)
        return str(wf.get("state")) if wf is not None else None
    except (OSError, ValueError, TypeError, KeyError):
        return None
