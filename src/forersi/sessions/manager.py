# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate ForeRSI session lifecycles (`list`, `stop`, `delete`) and SQLite storage bindings."""

import asyncio
import errno
import hashlib
import json
import os
import sqlite3
import subprocess
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from time import monotonic

from loguru import logger

from forersi.config import Config, session_index_path
from forersi.utils.paths import resolve_project_path
from forersi.utils.terminal import run_terminal, terminal_attached_clients
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import (
    is_relocated_session_directory,
    is_valid_terminal_session_name,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "bind_session_storage",
    "delete_session",
    "find_terminal_session",
    "get_workflow_session_directory",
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

EXPECTED_SESSIONS_COLUMNS = frozenset({"session_name", "output_dir"})

# ------------------------------------------------------------------
# Top-level session commands (`list`, `stop`, `delete`)
# ------------------------------------------------------------------


async def list_sessions(output_dir: Path) -> None:
    """Print a combined table of workflow records and local terminal server sessions to stdout.

    Called by `forersi list`. Combines bound sessions from `sessions.sqlite3`, unbound
    records under `output_dir`, and terminal sessions reported by `forersi-terminal session list`.
    """
    bindings = read_session_bindings()
    canonical_bindings = {
        bound_name: resolve_project_path(bound_path).resolve()
        for bound_name, bound_path in bindings.items()
    }
    canonical_default = resolve_project_path(output_dir).resolve()
    scan_directories: dict[Path, Path] = {}
    for candidate in (output_dir, *bindings.values()):
        scan_directories.setdefault(resolve_project_path(candidate).resolve(), candidate)
    workflows = {}
    for canonical_dir, directory in scan_directories.items():
        for session in WorkflowRunner.list_workflow_sessions(directory):
            name = str(session["session_name"])
            if canonical_bindings.get(name, canonical_default) == canonical_dir:
                workflows[name] = session
    result = await run_terminal(["session", "list", "--json"], capture_output=True)
    terminals = {session["name"]: session for session in json.loads(result.stdout)["sessions"]}

    rows = [("SESSION", "WORKFLOW", "WORKFLOW_STATE", "TERMINAL_SERVER")]
    for name in sorted(bindings.keys() | workflows.keys() | terminals.keys()):
        terminal = terminals.get(name)
        if terminal is None:
            terminal_status = "—"
        elif terminal.get("connection_error") is not None:
            terminal_status = "unavailable"
            logger.warning(
                "{}: terminal server unavailable: {}", name, terminal["connection_error"]
            )
        else:
            terminal_status = "running" if terminal["running"] else "stopped"

        workflow = workflows.get(name)
        if workflow is None:
            workflow_name = workflow_state = "—"
        else:
            workflow_name = str(workflow["workflow_name"])
            workflow_state = str(workflow.get("state", "—"))
        rows.append((name, workflow_name, workflow_state, terminal_status))

    widths = [max(len(value) for value in column) for column in zip(*rows, strict=True)]
    for row in rows:
        print(
            "  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip()
        )


async def stop_session(
    name: str,
    output_dir: Path,
    *,
    honor_binding: bool = True,
) -> None:
    """Stop `name`'s workflow host and terminal server while preserving all saved session data.

    Shutdown order:
        stop workflow host (wait for agent & report cleanup) --> stop terminal server --> retain storage
    """
    bound_output_dir = read_session_bindings().get(name)
    if honor_binding:
        output_dir = resolve_session_storage(name, output_dir)
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    bound_record_exists = (
        bound_output_dir is not None
        and WorkflowRunner.session_record_path(bound_output_dir, name).is_file()
    )
    owns_terminal = not is_relocated_session_directory(session_dir) and (
        honor_binding
        or bound_output_dir is None
        or not bound_record_exists
        or resolve_project_path(bound_output_dir).resolve()
        == resolve_project_path(output_dir).resolve()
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
    """Stop `name`'s standby host and terminal server when unattached and not actively `RUNNING`.

    Called by `forersi.main.main` when the foreground client detaches or closes without `Ctrl+C`.
    Leaves actively `RUNNING` sessions untouched for background execution, and leaves workspace
    servers alive if another terminal client is still attached (`attached_clients > 0`).

    Teardown check:
        read workflow state == RUNNING --> return False (keep running in background)
            --> poll `terminal_attached_clients(name)` up to 300 ms for socket close to settle
                +-- `attached > 0`     --> return False (another viewer is still attached)
                +-- `0` or `None`      --> re-verify not RUNNING --> stop standby host & terminal
    """
    output_dir = resolve_session_storage(name, output_dir)
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    try:
        workflow = WorkflowRunner.read_workflow_session(session_dir)
    except (OSError, ValueError, TypeError, KeyError):
        workflow = None
    if workflow is not None and workflow.get("state") == WorkflowState.RUNNING.value:
        return False

    deadline = monotonic() + 0.3
    attached = await terminal_attached_clients(name)
    while attached is not None and attached > 0 and monotonic() < deadline:
        await asyncio.sleep(0.02)
        attached = await terminal_attached_clients(name)
    if attached is not None and attached > 0:
        return False

    try:
        latest = WorkflowRunner.read_workflow_session(session_dir)
    except (OSError, ValueError, TypeError, KeyError):
        latest = None
    if latest is not None and latest.get("state") == WorkflowState.RUNNING.value:
        return False

    terminal_session = await find_terminal_session(name)
    await stop_workflow_and_terminal(name, output_dir, terminal_session, best_effort=True)
    from forersi.workflow_runtimes.quota_recovery import spawn_detached_quota_resume_watcher

    spawn_detached_quota_resume_watcher(name, session_dir)
    return True


async def delete_session(
    name: str,
    output_dir: Path,
    *,
    honor_binding: bool = True,
) -> None:
    """Stop `name` and remove its terminal session, session output directory, and storage binding.

    Deletion order:
        stop workflow host --> stop & delete terminal session
                           --> remove session output directory & external harness threads
                           --> unbind session from sessions.sqlite3
    Shared caches under `--cache-dir` are preserved; if stopping or terminal deletion fails, the
    session output directory and binding remain intact.
    """
    bound_output_dir = read_session_bindings().get(name)
    if honor_binding and bound_output_dir is not None:
        output_dir = bound_output_dir
    session_dir = WorkflowRunner.session_directory(output_dir, name)
    matches_binding = (
        bound_output_dir is not None
        and resolve_project_path(bound_output_dir).resolve()
        == resolve_project_path(output_dir).resolve()
    )
    bound_record_exists = (
        bound_output_dir is not None
        and WorkflowRunner.session_record_path(bound_output_dir, name).is_file()
    )
    owns_terminal = not is_relocated_session_directory(session_dir) and (
        honor_binding or not bound_record_exists or matches_binding
    )
    session = await find_terminal_session(name) if owns_terminal else None
    workflow_state = await stop_workflow_and_terminal(name, output_dir, session, best_effort=True)
    if (
        session is None
        and workflow_state is None
        and not (honor_binding and bound_output_dir is not None)
        and not matches_binding
        and not session_dir.exists()
    ):
        raise ValueError(f"Session {name!r} was not found.")
    if session is not None:
        await run_terminal(["session", "delete", "--", name], capture_output=True)

    await WorkflowRunner.delete_workflow_session(name, output_dir)
    if bound_output_dir is not None and (honor_binding or matches_binding):
        unbind_session_storage(name, bound_output_dir)
    print(f"deleted session {name}")


@contextmanager
def session_startup(name: str) -> Generator[None]:
    """Serialize startup, stop, and deletion operations for `name` across processes.

    Called by `main` and `sessions.host` before inspecting or mutating a session's
    output directory or terminal server. Uses an OS file lock on a persistent
    per-session lockfile so concurrent commands never lock different inodes.
    """
    WorkflowRunner.session_directory(Path(), name)
    lock_stem = (
        name
        if is_valid_terminal_session_name(name)
        else f"dir-{hashlib.sha256(name.encode('utf-8')).hexdigest()[:16]}"
    )
    lock_path = session_index_path().parent / "session-locks" / f"{lock_stem}.lock"
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock_path.open("ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise SystemExit(
                f"forersi: Session {name!r} is already being opened or managed."
            ) from None
        yield


# ------------------------------------------------------------------
# Storage binding index and terminal inventory helpers
# ------------------------------------------------------------------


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


def bind_session_storage(session_name: str | None, output_dir: Path) -> bool:
    """Bind `session_name` to canonical absolute `output_dir` in `sessions.sqlite3`; return True if newly created."""
    name = session_name if session_name is not None else Config.DEFAULT_SESSION_NAME
    resolved_output_dir = resolve_project_path(output_dir)
    with open_session_index() as index:
        inserted = index.execute(
            "INSERT INTO sessions (session_name, output_dir) VALUES (?, ?) "
            "ON CONFLICT(session_name) DO NOTHING",
            (name, str(resolved_output_dir)),
        )
        row = index.execute(
            "SELECT output_dir FROM sessions WHERE session_name = ?", (name,)
        ).fetchone()
        existing_dir = Path(row[0])
        if not existing_dir.is_absolute():
            index.execute(
                "UPDATE sessions SET output_dir = ? WHERE session_name = ?",
                (str(resolved_output_dir), name),
            )
            existing_dir = resolved_output_dir
        if resolve_project_path(existing_dir).resolve() != resolved_output_dir.resolve():
            raise RuntimeError(
                f"Session {name!r} was bound to {row[0]!r} by another startup. "
                "Run the command again to use that location."
            )
        return inserted.rowcount == 1


def unbind_session_storage(name: str, output_dir: Path) -> None:
    """Delete the `(name, output_dir)` binding after session deletion or startup rollback."""
    canonical_output_dir = resolve_project_path(output_dir).resolve()
    with open_session_index() as index:
        row = index.execute(
            "SELECT output_dir FROM sessions WHERE session_name = ?",
            (name,),
        ).fetchone()
        if row is not None and resolve_project_path(Path(row[0])).resolve() == canonical_output_dir:
            index.execute("DELETE FROM sessions WHERE session_name = ?", (name,))


def read_session_bindings() -> dict[str, Path]:
    """Read all `session_name -> output_dir` bindings without creating an empty database file."""
    index_path = session_index_path()
    if not index_path.exists():
        return {}
    with open_session_index() as index:
        return {
            name: Path(directory)
            for name, directory in index.execute("SELECT session_name, output_dir FROM sessions")
        }


INITIALIZED_SESSION_INDEXES: set[Path] = set()


@contextmanager
def open_session_index() -> Generator[sqlite3.Connection]:
    """Open a WAL-backed SQLite transaction on `session_index_path()` (shared with Codex threads)."""
    index_path = session_index_path()
    index_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    resolved_index = index_path.resolve()
    needs_init = resolved_index not in INITIALIZED_SESSION_INDEXES or not resolved_index.is_file()
    with closing(sqlite3.connect(resolved_index, timeout=30.0)) as index:
        index.execute("PRAGMA journal_mode=WAL")
        index.execute("PRAGMA synchronous=NORMAL")
        with index:
            if needs_init:
                index.execute(
                    "CREATE TABLE IF NOT EXISTS sessions ("
                    "session_name TEXT PRIMARY KEY NOT NULL, output_dir TEXT NOT NULL)"
                )
                columns = {row[1] for row in index.execute("PRAGMA table_info(sessions)")}
                if columns != EXPECTED_SESSIONS_COLUMNS:
                    raise RuntimeError(
                        f"Session index at {index_path} uses an incompatible schema; "
                        f"remove {index_path} and retry."
                    )
                INITIALIZED_SESSION_INDEXES.add(resolved_index)
            yield index


async def find_terminal_session(name: str) -> dict[str, object] | None:
    """Look up `name` in `forersi-terminal session list --json`; return `None` if absent."""
    if not is_valid_terminal_session_name(name):
        return None
    result = await run_terminal(["session", "list", "--json"], capture_output=True)
    return next(
        (session for session in json.loads(result.stdout)["sessions"] if session["name"] == name),
        None,
    )


async def stop_workflow_and_terminal(
    name: str,
    output_dir: Path,
    session: dict[str, object] | None,
    *,
    best_effort: bool = False,
    allow_relocated_record: bool = False,
) -> WorkflowState | None:
    """Stop the workflow host first so agent panes close cleanly before stopping the terminal server."""
    workflow_state = await WorkflowRunner.stop_workflow_session(
        name,
        output_dir,
        best_effort=best_effort,
        allow_relocated_record=allow_relocated_record,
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
