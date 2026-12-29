# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Persistent ownership bindings, rollout lookup, and portable storage for Codex threads."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    default_harness_config_dir,
    resolve_profile_config_dir,
)
from forersi.agent_runtimes.usage.store import mirror_transcript_file, stat_sig
from forersi.sessions.location import owns_native_harness_storage
from forersi.sessions.manager import (
    immediate_sqlite_transaction,
    open_session_index,
    session_index_path,
)
from forersi.utils.paths import (
    append_unique_lines,
    exclusive_file_lock,
    is_link_or_junction,
    read_unique_lines,
    safe_expanduser,
    write_private_text,
)

__all__ = [
    "CODEX_THREAD_TABLES",
    "CodexThread",
    "archive_member_thread",
    "dir_tree_sig_matches",
    "discard_member_thread",
    "find_codex_home_rollouts",
    "find_mirrored_codex_rollouts",
    "member_record_files",
    "member_subagent_files",
    "member_thread_id",
    "open_thread_index",
    "reconcile_codex_relocated_storage",
    "recorded_member_sqlite_home",
    "register_subagent_thread",
    "remove_codex_workflow_storage",
    "resolve_recorded_codex_home",
    "sanitize_codex_thread_encrypted_content",
    "snapshot_codex_dir_tree_sig",
    "snapshot_codex_member_thread",
    "snapshot_codex_portable_storage",
]

CODEX_THREAD_TABLES = ("codex_threads", "codex_thread_history", "codex_subagent_threads")
EXPECTED_THREAD_COLUMNS = frozenset(
    {"workflow", "member", "thread_id", "codex_home", "sqlite_home", "log_dir"}
)
CODEX_ROLLOUT_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
CODEX_ROLLOUT_INDEX_LOCK = threading.Lock()
MAX_CACHED_CODEX_DIR_INDEXES = 128
INITIALIZED_CODEX_THREAD_INDEXES: set[Path] = set()

type DirStatEntry = tuple[Path, int, int, int]
type ExternalThreadDeleter = Callable[[str, str, str | None, Sequence[str]], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class CodexRolloutDirIndex:
    """Cached `O(R)` rollout filename index for one `sessions/` or `archived_sessions/` tree."""

    tree_sig: tuple[DirStatEntry, ...]
    by_uuid: dict[str, tuple[Path, ...]]
    all_files: tuple[Path, ...]


CODEX_ROLLOUT_DIR_INDEX_CACHE: OrderedDict[tuple[Path, bool], CodexRolloutDirIndex] = OrderedDict()


@dataclass(frozen=True)
class CodexThread:
    """Thread UUID, initial rollout path, and Codex storage directories for one workflow member."""

    id: str
    rollout: Path
    home: Path
    sqlite_home: Path
    log_dir: str | None
    name_on_open: str | None = None

    def register(
        self,
        workflow: Path,
        record: Path,
        *,
        replace_existing: bool = False,
    ) -> None:
        """Record `(workflow, member) -> thread_id` in the user's SQLite index and `<member>.id`."""
        statement = "INSERT OR REPLACE" if replace_existing else "INSERT"
        with (
            open_thread_index(write=True) as index,
            closing(
                index.execute(
                    f"{statement} INTO codex_threads "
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
            ),
        ):
            pass
        write_private_text(record, self.id + "\n")

    def has_record(self) -> bool:
        """Check the native rollout first, falling back to archived or relocated history."""
        return _is_thread_rollout(self.rollout, self.id) or bool(self.record_files())

    def record_files(self) -> tuple[Path, ...]:
        """Locate all rollout files for `self.id` across active, archived, and compressed stores."""
        return find_codex_home_rollouts(
            self.home,
            (self.id,),
            explicit_rollouts={self.id: self.rollout},
        ).get(self.id, ())


def recorded_member_sqlite_home(workflow: Path, record: Path) -> Path | None:
    """Return the persisted `sqlite_home` for `(workflow, record.name)` in `codex_threads`, if any."""
    with (
        open_thread_index() as index,
        closing(
            index.execute(
                "SELECT sqlite_home FROM codex_threads WHERE workflow = ? AND member = ?",
                (str(workflow), record.name),
            )
        ) as cursor,
    ):
        row = cursor.fetchone()
    if row is None or not row[0]:
        return None
    return safe_expanduser(str(row[0]))


def _strip_encrypted_content_fields(payload: object) -> bool:
    """Recursively drop OpenAI Workspace-bound `encrypted_content` keys while preserving `summary`."""
    mutated = False
    if isinstance(payload, dict):
        if "encrypted_content" in payload:
            payload.pop("encrypted_content", None)
            if payload.get("type") == "reasoning" and not isinstance(payload.get("summary"), list):
                payload["summary"] = []
            mutated = True
        for value in payload.values():
            if _strip_encrypted_content_fields(value):
                mutated = True
    elif isinstance(payload, list):
        for entry in payload:
            if _strip_encrypted_content_fields(entry):
                mutated = True
    return mutated


def sanitize_codex_thread_encrypted_content(
    thread_ids: Sequence[str],
    *,
    homes: Sequence[Path],
    sqlite_homes: Sequence[Path] = (),
) -> int:
    """Strip foreign-Workspace `encrypted_content` from Codex rollout `.jsonl` files and cached SQLite projections.

    Called before `thread/resume` when an active Codex seat switches across OpenAI Workspaces or
    isolated profiles (and reactively if an API turn rejects `encrypted_content` with HTTP 400).
    Preserves plaintext `reasoning.summary` items intact so conversation continuity survives without
    400 decryption failures, and clears cached `thread_history_*.sqlite` byte-offset projections so
    `codex app-server` re-projects the sanitized rollout cleanly.
    """
    clean_ids = tuple(dict.fromkeys(tid.strip() for tid in thread_ids if tid and tid.strip()))
    if not clean_ids:
        return 0
    candidate_files: list[Path] = []
    seen_resolved: set[Path] = set()
    for raw_home in homes:
        if not raw_home.is_dir():
            continue
        matched = find_codex_home_rollouts(raw_home, clean_ids)
        for tid in clean_ids:
            for path in matched.get(tid, ()):
                if path.suffix != ".jsonl" or not path.is_file():
                    continue
                with suppress(OSError):
                    resolved_file = path.resolve()
                    if resolved_file not in seen_resolved:
                        seen_resolved.add(resolved_file)
                        candidate_files.append(resolved_file)
        mirrored = find_mirrored_codex_rollouts(raw_home / "sessions", clean_ids)
        for path in mirrored:
            if path.suffix != ".jsonl" or not path.is_file():
                continue
            with suppress(OSError):
                resolved_file = path.resolve()
                if resolved_file not in seen_resolved:
                    seen_resolved.add(resolved_file)
                    candidate_files.append(resolved_file)

    stripped_files = 0
    for rollout_file in candidate_files:
        lock_path = rollout_file.parent / f".{rollout_file.name}.forersi.lock"
        with suppress(OSError, TimeoutError), exclusive_file_lock(lock_path):
            raw_text = rollout_file.read_text(encoding="utf-8", errors="replace")
            if "encrypted_content" not in raw_text:
                continue
            rewritten_lines: list[str] = []
            file_changed = False
            for line in raw_text.splitlines():
                if "encrypted_content" not in line:
                    rewritten_lines.append(line)
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    rewritten_lines.append(line)
                    continue
                if _strip_encrypted_content_fields(parsed):
                    file_changed = True
                    rewritten_lines.append(json.dumps(parsed, ensure_ascii=False))
                else:
                    rewritten_lines.append(line)
            if file_changed:
                write_private_text(rollout_file, "\n".join(rewritten_lines) + "\n")
                stripped_files += 1

    seen_sqlite_dirs: set[Path] = set()
    for raw_sq in (*sqlite_homes, *homes):
        with suppress(OSError):
            resolved_sq = raw_sq.resolve()
            if not resolved_sq.is_dir() or resolved_sq in seen_sqlite_dirs:
                continue
            seen_sqlite_dirs.add(resolved_sq)
            for history_db in resolved_sq.glob("thread_history_*.sqlite"):
                if not history_db.is_file():
                    continue
                with suppress(sqlite3.Error, OSError):
                    conn = sqlite3.connect(str(history_db), timeout=5.0)
                    try:
                        conn.execute("PRAGMA busy_timeout = 5000")
                        placeholders = ", ".join("?" for _ in clean_ids)
                        with conn:
                            for table_name in (
                                "thread_items",
                                "thread_turns",
                                "thread_history_projection_state",
                            ):
                                with suppress(sqlite3.Error):
                                    conn.execute(
                                        f"DELETE FROM {table_name} WHERE thread_id IN ({placeholders})",
                                        clean_ids,
                                    )
                    finally:
                        conn.close()
    return stripped_files


def member_thread_id(workflow: Path, record: Path) -> str | None:
    """Return the bound Codex `thread_id` when both `open_thread_index()` and `record` agree."""
    with (
        open_thread_index() as index,
        closing(
            index.execute(
                "SELECT thread_id FROM codex_threads WHERE workflow = ? AND member = ?",
                (str(workflow), record.name),
            )
        ) as cursor,
    ):
        row = cursor.fetchone()
    registered = row[0] if row else None
    saved = record.read_text(encoding="utf-8").strip() if record.is_file() else None
    if saved != registered:
        raise ValueError(f"Codex member binding does not match the registered workflow: {record}")
    return registered


def _prune_thread_ids_from_history_file(path: Path, remove_ids: Collection[str]) -> None:
    """Remove `remove_ids` from a `.history-ids` or `.subagent-ids` file, unlinking it when empty."""
    if not remove_ids or not path.is_file():
        return
    excluded = {tid.strip() for tid in remove_ids if tid and tid.strip()}
    if not excluded:
        return
    kept = [line for line in read_unique_lines(path) if line not in excluded]
    try:
        if not kept:
            path.unlink(missing_ok=True)
        else:
            write_private_text(path, "\n".join(kept) + "\n")
    except OSError as error:
        logger.debug("Failed to prune Codex history file {}: {}", path, error)


def _evict_rollout_dir_index_cache(root: Path) -> None:
    """Evict in-memory `CODEX_ROLLOUT_DIR_INDEX_CACHE` entries rooted under `root`."""
    with suppress(OSError):
        resolved_root = root.resolve()
        with CODEX_ROLLOUT_INDEX_LOCK:
            for key in [k for k in CODEX_ROLLOUT_DIR_INDEX_CACHE if k[0] == resolved_root]:
                CODEX_ROLLOUT_DIR_INDEX_CACHE.pop(key, None)


def _purge_codex_native_sqlite_threads(
    sqlite_homes: Sequence[Path],
    thread_ids: Sequence[str],
) -> None:
    """Delete unreferenced zero-progress `thread_ids` from Codex native `state*.sqlite` stores."""
    clean_ids = tuple(dict.fromkeys(tid.strip() for tid in thread_ids if tid and tid.strip()))
    if not clean_ids:
        return
    placeholders = ", ".join("?" for _ in clean_ids)
    seen_dbs: set[Path] = set()
    for sqlite_dir in sqlite_homes:
        if not sqlite_dir.is_dir():
            continue
        db_candidates: list[Path] = []
        with suppress(OSError):
            db_candidates = sorted(sqlite_dir.glob("state*.sqlite"))
        for db_path in db_candidates:
            try:
                resolved_db = db_path.resolve()
                if resolved_db in seen_dbs or not resolved_db.is_file():
                    continue
                seen_dbs.add(resolved_db)
            except OSError:
                continue
            try:
                with closing(sqlite3.connect(db_path, timeout=5.0, isolation_level=None)) as conn:
                    conn.execute("PRAGMA busy_timeout = 5000")
                    conn.execute("PRAGMA foreign_keys = ON")
                    with closing(
                        conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                    ) as cursor:
                        existing_tables = {str(r[0]) for r in cursor.fetchall()}
                    if "threads" not in existing_tables and not (
                        existing_tables
                        & {
                            "thread_dynamic_tools",
                            "thread_attachments",
                            "guardian_review_feedback",
                            "thread_read_receipts",
                            "thread_spawn_edges",
                            "session_model_ids",
                        }
                    ):
                        continue
                    with immediate_sqlite_transaction(conn):
                        for child_table in (
                            "thread_dynamic_tools",
                            "thread_attachments",
                            "guardian_review_feedback",
                            "thread_read_receipts",
                        ):
                            if child_table in existing_tables:
                                conn.execute(
                                    f"DELETE FROM {child_table} WHERE thread_id IN ({placeholders})",
                                    clean_ids,
                                )
                        if "thread_spawn_edges" in existing_tables:
                            conn.execute(
                                f"DELETE FROM thread_spawn_edges "
                                f"WHERE parent_thread_id IN ({placeholders}) "
                                f"OR child_thread_id IN ({placeholders})",
                                (*clean_ids, *clean_ids),
                            )
                        if "session_model_ids" in existing_tables:
                            conn.execute(
                                f"DELETE FROM session_model_ids WHERE session_id IN ({placeholders})",
                                clean_ids,
                            )
                        if "threads" in existing_tables:
                            conn.execute(
                                f"DELETE FROM threads WHERE id IN ({placeholders})",
                                clean_ids,
                            )
            except (OSError, sqlite3.Error) as error:
                logger.debug(
                    "Failed to purge Codex native SQLite threads in {}: {}", db_path, error
                )


def discard_member_thread(workflow: Path, record: Path) -> bool:
    """Delete `(workflow, record.name)` from `codex_threads` and purge its unreferenced stub state.

    Cleans `codex_threads` (and any Turn-1 child `codex_subagent_threads` under `record.name`),
    `<stem>.id`, `<stem>.history-ids` / `<stem>.subagent-ids`, mirrored/native `rollout-*.jsonl`
    files, and native `<sqlite_home>/state*.sqlite` thread rows so zero-progress stubs never cause
    `has_saved_member` false positives or resurrect during `reconcile_codex_relocated_storage`.
    """
    saved_id = ""
    if record.is_file():
        with suppress(OSError):
            saved_id = record.read_text(encoding="utf-8", errors="replace").strip()
    removed_row = False
    candidate_ids: list[str] = [saved_id] if saved_id else []
    recorded_homes: list[Path] = []
    recorded_sqlite_homes: list[Path] = []
    resolved_workflow = workflow.resolve()

    def _note_homes(raw_home: object, raw_sqlite: object) -> None:
        home_str = str(raw_home).strip() if raw_home else ""
        sqlite_str = str(raw_sqlite).strip() if raw_sqlite else ""
        if home_str:
            resolved_h = resolve_recorded_codex_home(home_str, sqlite_str or None)
            if resolved_h not in recorded_homes:
                recorded_homes.append(resolved_h)
            if resolved_h not in recorded_sqlite_homes:
                recorded_sqlite_homes.append(resolved_h)
        if (
            sqlite_str
            and (sqlite_path := safe_expanduser(sqlite_str)) is not None
            and sqlite_path not in recorded_sqlite_homes
        ):
            recorded_sqlite_homes.append(sqlite_path)

    with open_thread_index(write=True) as index:
        for active_table in ("codex_threads", "codex_subagent_threads"):
            matched_workflows = resolve_matching_codex_workflows(
                index,
                active_table,
                workflow_directory=workflow,
                resolved_workflow=resolved_workflow,
            )
            lookup_workflows = matched_workflows or (str(workflow),)
            placeholders = ", ".join("?" for _ in lookup_workflows)
            with closing(
                index.execute(
                    f"SELECT thread_id, codex_home, sqlite_home FROM {active_table} "
                    f"WHERE workflow IN ({placeholders}) AND member = ?",
                    (*lookup_workflows, record.name),
                )
            ) as cursor:
                rows = cursor.fetchall()
            if rows:
                removed_row = True
                for row_tid, raw_home, raw_sqlite in rows:
                    clean_tid = str(row_tid or "").strip()
                    if clean_tid and clean_tid not in candidate_ids:
                        candidate_ids.append(clean_tid)
                    _note_homes(raw_home, raw_sqlite)
                with closing(
                    index.execute(
                        f"DELETE FROM {active_table} "
                        f"WHERE workflow IN ({placeholders}) AND member = ?",
                        (*lookup_workflows, record.name),
                    )
                ):
                    pass

        unreferenced_ids: list[str] = []
        for tid in candidate_ids:
            still_referenced = False
            for table_name in CODEX_THREAD_TABLES:
                with closing(
                    index.execute(
                        f"SELECT 1 FROM {table_name} WHERE thread_id = ? LIMIT 1",
                        (tid,),
                    )
                ) as check_cur:
                    if check_cur.fetchone() is not None:
                        still_referenced = True
                        break
            if not still_referenced:
                unreferenced_ids.append(tid)

    had_file = record.is_file()
    record.unlink(missing_ok=True)
    if unreferenced_ids:
        codex_dir = record.parent
        canonical_stem = record.name.split(".", 1)[0]
        exact_stem = record.with_suffix("").name
        history_candidates: list[Path] = [
            codex_dir / f"{canonical_stem}.history-ids",
            codex_dir / f"{canonical_stem}.subagent-ids",
            codex_dir / f"{exact_stem}.history-ids",
            codex_dir / f"{exact_stem}.subagent-ids",
        ]
        if codex_dir.is_dir():
            with suppress(OSError):
                history_candidates.extend(
                    sorted(codex_dir.glob(f"{canonical_stem}.scope-*.history-ids"))
                )
                history_candidates.extend(
                    sorted(codex_dir.glob(f"{canonical_stem}.scope-*.subagent-ids"))
                )
        for hist_path in dict.fromkeys(history_candidates):
            _prune_thread_ids_from_history_file(hist_path, unreferenced_ids)

        sessions_mirror = codex_dir / "sessions"
        if sessions_mirror.is_dir():
            for mirrored in find_mirrored_codex_rollouts(sessions_mirror, unreferenced_ids):
                try:
                    mirrored.unlink(missing_ok=True)
                except OSError as error:
                    logger.debug("Failed to unlink mirrored Codex rollout {}: {}", mirrored, error)
            _evict_rollout_dir_index_cache(sessions_mirror)

        if owns_native_harness_storage(resolved_workflow):
            for extra_home in (
                resolve_profile_config_dir("codex"),
                default_harness_config_dir("codex"),
            ):
                if extra_home not in recorded_homes:
                    recorded_homes.append(extra_home)
                if extra_home not in recorded_sqlite_homes:
                    recorded_sqlite_homes.append(extra_home)
            if (
                (env_sqlite := os.environ.get("CODEX_SQLITE_HOME", "").strip())
                and (env_sqlite_path := safe_expanduser(env_sqlite)) is not None
                and env_sqlite_path not in recorded_sqlite_homes
            ):
                recorded_sqlite_homes.append(env_sqlite_path)
            for candidate_home in recorded_homes:
                if not candidate_home.is_dir():
                    continue
                home_matches = find_codex_home_rollouts(candidate_home, unreferenced_ids)
                unlinked_any = False
                for tid in unreferenced_ids:
                    for rollout_path in home_matches.get(tid, ()):
                        try:
                            rollout_path.unlink(missing_ok=True)
                            unlinked_any = True
                        except OSError as error:
                            logger.debug(
                                "Failed to unlink native Codex rollout {}: {}", rollout_path, error
                            )
                if unlinked_any:
                    _evict_rollout_dir_index_cache(candidate_home / "sessions")
                    _evict_rollout_dir_index_cache(candidate_home / "archived_sessions")
            _purge_codex_native_sqlite_threads(recorded_sqlite_homes, unreferenced_ids)
    with suppress(OSError):
        record.with_suffix(".instructions.md").unlink(missing_ok=True)
    return removed_row or had_file


def archive_member_thread(workflow: Path, record: Path) -> bool:
    """Move `(workflow, record.name)` from `codex_threads` into `codex_thread_history` on reset."""
    with open_thread_index(write=True) as index:
        with closing(
            index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                "WHERE workflow = ? AND member = ?",
                (str(workflow), record.name),
            )
        ) as cursor:
            row = cursor.fetchone()
        if row is None:
            record.unlink(missing_ok=True)
            with suppress(OSError):
                record.with_suffix(".instructions.md").unlink(missing_ok=True)
            return False
        thread_id, codex_home, sqlite_home, log_dir = row
        with closing(
            index.execute(
                "INSERT OR IGNORE INTO codex_thread_history "
                "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (str(workflow), record.name, thread_id, codex_home, sqlite_home, log_dir),
            )
        ):
            pass
        with closing(
            index.execute(
                "DELETE FROM codex_threads WHERE workflow = ? AND member = ?",
                (str(workflow), record.name),
            )
        ):
            pass
    record.unlink(missing_ok=True)
    with suppress(OSError):
        record.with_suffix(".instructions.md").unlink(missing_ok=True)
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
    with (
        open_thread_index(write=True) as index,
        closing(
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
        ),
    ):
        pass


def member_record_files(workflow: Path, record: Path) -> tuple[Path, ...]:
    """Return all historical, scoped, and active rollout files owned by `(workflow, record)`."""
    canonical_stem = record.name.split(".", 1)[0]
    exact_member = f"{canonical_stem}.id"
    scoped_pattern = f"{canonical_stem}.scope-%.id"
    with open_thread_index() as index:
        with closing(
            index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_thread_history "
                "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
                (str(workflow), exact_member, scoped_pattern),
            )
        ) as history_cursor:
            history_rows = history_cursor.fetchall()
        with closing(
            index.execute(
                "SELECT member, thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
                (str(workflow), exact_member, scoped_pattern),
            )
        ) as active_cursor:
            active_rows = active_cursor.fetchall()
    ordered_pairs: list[tuple[str, Path]] = [
        (thread_id, resolve_recorded_codex_home(codex_home, sqlite_home))
        for thread_id, codex_home, sqlite_home, _ in history_rows
    ]
    for member_col, thread_id, codex_home, sqlite_home, _ in active_rows:
        id_candidate = record.parent / str(member_col)
        if id_candidate.is_file() and id_candidate.read_text(encoding="utf-8").strip() == thread_id:
            ordered_pairs.append((thread_id, resolve_recorded_codex_home(codex_home, sqlite_home)))
    return resolve_ordered_home_rollouts(ordered_pairs)


def member_subagent_files(workflow: Path, record: Path) -> tuple[Path, ...]:
    """Return native child subagent rollout files recorded under `(workflow, record)`."""
    canonical_stem = record.name.split(".", 1)[0]
    exact_member = f"{canonical_stem}.id"
    scoped_pattern = f"{canonical_stem}.scope-%.id"
    with (
        open_thread_index() as index,
        closing(
            index.execute(
                "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_subagent_threads "
                "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
                (str(workflow), exact_member, scoped_pattern),
            )
        ) as cursor,
    ):
        subagent_rows = cursor.fetchall()
    ordered_pairs = [
        (thread_id, resolve_recorded_codex_home(codex_home, sqlite_home))
        for thread_id, codex_home, sqlite_home, _ in subagent_rows
    ]
    return resolve_ordered_home_rollouts(ordered_pairs)


async def remove_codex_workflow_storage(
    workflow_directory: Path,
    *,
    delete_external_threads: ExternalThreadDeleter | None = None,
) -> None:
    """Delete native Codex threads owned by `workflow_directory` and clean index bindings."""
    resolved_workflow = workflow_directory.resolve()
    workflow_keys = tuple(dict.fromkeys((str(workflow_directory), str(resolved_workflow))))
    placeholders = ",".join("?" for _ in workflow_keys)
    records_list: list[tuple[str, str, str | None, str]] = []
    with open_thread_index() as index:
        for table_name in ("codex_subagent_threads", "codex_threads", "codex_thread_history"):
            with closing(
                index.execute(
                    f"SELECT codex_home, sqlite_home, log_dir, thread_id FROM {table_name} "
                    f"WHERE workflow IN ({placeholders}) ORDER BY rowid DESC",
                    workflow_keys,
                )
            ) as cursor:
                records_list.extend(cursor.fetchall())
    records = sorted(records_list, key=lambda row: (row[0], row[1], row[2] or ""))
    if not records:
        return

    in_session_thread_ids: list[str] = []
    external_records: list[tuple[str, str, str | None, str]] = []
    for row in records:
        codex_home_raw, sqlite_home_raw, _, thread_id = row
        is_in_session_home = False
        with suppress(OSError):
            codex_home_path = safe_expanduser(codex_home_raw)
            if codex_home_path is not None:
                resolved_codex_home = codex_home_path.resolve()
                if not sqlite_home_raw:
                    sqlite_inside = True
                else:
                    sqlite_expanded = safe_expanduser(sqlite_home_raw)
                    sqlite_inside = (
                        sqlite_expanded is not None
                        and sqlite_expanded.resolve().is_relative_to(resolved_workflow)
                    )
                sessions_dir = codex_home_path / "sessions"
                sessions_inside = not (
                    sessions_dir.exists() or is_link_or_junction(sessions_dir)
                ) or sessions_dir.resolve().is_relative_to(resolved_workflow)
                is_in_session_home = (
                    resolved_codex_home.is_relative_to(resolved_workflow)
                    and sqlite_inside
                    and sessions_inside
                )
        if is_in_session_home:
            in_session_thread_ids.append(thread_id)
        else:
            external_records.append(row)

    if in_session_thread_ids:
        with open_thread_index(write=True) as index:
            for thread_id in dict.fromkeys(in_session_thread_ids):
                for table_name in CODEX_THREAD_TABLES:
                    with closing(
                        index.execute(
                            f"DELETE FROM {table_name} WHERE workflow IN ({placeholders}) AND thread_id = ?",
                            (*workflow_keys, thread_id),
                        )
                    ):
                        pass
    if not external_records:
        return
    if delete_external_threads is None:
        with open_thread_index(write=True) as index:
            for table_name in CODEX_THREAD_TABLES:
                with closing(
                    index.execute(
                        f"DELETE FROM {table_name} WHERE workflow IN ({placeholders})",
                        workflow_keys,
                    )
                ):
                    pass
        return

    for (home, sqlite_home, log_dir), threads in groupby(external_records, key=itemgetter(0, 1, 2)):
        unique_thread_ids = list(dict.fromkeys(thread_id for *_, thread_id in threads))
        await delete_external_threads(home, sqlite_home, log_dir, unique_thread_ids)
        with open_thread_index(write=True) as index:
            for thread_id in unique_thread_ids:
                for table_name in CODEX_THREAD_TABLES:
                    with closing(
                        index.execute(f"DELETE FROM {table_name} WHERE thread_id = ?", (thread_id,))
                    ):
                        pass


def snapshot_codex_member_thread(
    workflow_directory: Path,
    codex_directory: Path,
    id_file: Path,
    *,
    active_thread: CodexThread | None,
    pending_subagent_ids: Iterable[str],
) -> None:
    """Mirror only one member's active Codex thread and its subagents into `codex_directory`."""
    resolved_workflow = workflow_directory.resolve()
    if not owns_native_harness_storage(resolved_workflow):
        return
    codex_home = resolve_profile_config_dir("codex")
    stem = id_file.name.split(".", 1)[0]

    active_thread_id: str | None = None
    explicit_rollouts: dict[str, Path] = {}
    thread_homes: dict[str, list[Path]] = {}
    if active_thread is not None:
        active_thread_id = active_thread.id
        explicit_rollouts[active_thread_id] = active_thread.rollout
        thread_homes.setdefault(active_thread_id, []).append(active_thread.home)
    elif id_file.is_file():
        with suppress(OSError):
            saved = id_file.read_text(encoding="utf-8", errors="replace").strip()
            if saved:
                active_thread_id = saved

    subagent_ids: list[str] = []
    with suppress(OSError, sqlite3.Error), open_thread_index() as index:
        matched_active = resolve_matching_codex_workflows(
            index,
            "codex_threads",
            workflow_directory=workflow_directory,
            resolved_workflow=resolved_workflow,
        )
        if active_thread_id is not None and matched_active:
            placeholders = ", ".join("?" for _ in matched_active)
            with closing(
                index.execute(
                    f"SELECT thread_id, codex_home FROM codex_threads "
                    f"WHERE workflow IN ({placeholders}) AND member = ?",
                    (*matched_active, id_file.name),
                )
            ) as cursor:
                row = cursor.fetchone()
            if row is not None and str(row[0] or "") == active_thread_id and row[1]:
                home_path = Path(str(row[1]))
                if home_path not in thread_homes.setdefault(active_thread_id, []):
                    thread_homes[active_thread_id].append(home_path)
        matched_subagents = resolve_matching_codex_workflows(
            index,
            "codex_subagent_threads",
            workflow_directory=workflow_directory,
            resolved_workflow=resolved_workflow,
        )
        if matched_subagents:
            placeholders = ", ".join("?" for _ in matched_subagents)
            with closing(
                index.execute(
                    f"SELECT thread_id, codex_home FROM codex_subagent_threads "
                    f"WHERE workflow IN ({placeholders}) AND member = ? ORDER BY rowid ASC",
                    (*matched_subagents, id_file.name),
                )
            ) as cursor:
                for sub_id_raw, home_raw in cursor.fetchall():
                    sub_id = str(sub_id_raw or "").strip()
                    if not sub_id:
                        continue
                    if sub_id not in subagent_ids:
                        subagent_ids.append(sub_id)
                    home_path = Path(str(home_raw)) if home_raw else codex_home
                    if home_path not in thread_homes.setdefault(sub_id, []):
                        thread_homes[sub_id].append(home_path)

    for pending_sub in sorted(pending_subagent_ids):
        clean_sub = pending_sub.strip()
        if clean_sub and clean_sub not in subagent_ids:
            subagent_ids.append(clean_sub)
            default_home = active_thread.home if active_thread is not None else codex_home
            if default_home not in thread_homes.setdefault(clean_sub, []):
                thread_homes[clean_sub].append(default_home)

    if active_thread_id:
        if codex_home not in thread_homes.setdefault(active_thread_id, []):
            thread_homes[active_thread_id].append(codex_home)
        with suppress(OSError):
            append_unique_lines(codex_directory / f"{stem}.history-ids", (active_thread_id,))
    if subagent_ids:
        for sub_id in subagent_ids:
            if codex_home not in thread_homes.setdefault(sub_id, []):
                thread_homes[sub_id].append(codex_home)
        with suppress(OSError):
            append_unique_lines(codex_directory / f"{stem}.subagent-ids", subagent_ids)

    if thread_homes:
        mirror_codex_thread_rollouts(
            codex_directory / "sessions",
            thread_homes,
            explicit_rollouts=explicit_rollouts,
        )


_CODEX_EMPTY_SNAPSHOT_CACHE_LOCK = threading.Lock()
_CODEX_EMPTY_SNAPSHOT_CACHE: OrderedDict[
    tuple[Path, Path],
    tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None],
] = OrderedDict()


def _codex_index_stat_sig() -> tuple[
    Path,
    tuple[
        tuple[int, int] | None,
        tuple[int, int] | None,
        tuple[int, int] | None,
    ],
]:
    index_path = session_index_path()
    return (
        index_path,
        (
            stat_sig(index_path),
            stat_sig(Path(f"{index_path}-wal")),
            stat_sig(Path(f"{index_path}-shm")),
        ),
    )


def snapshot_codex_portable_storage(
    workflow_directory: Path,
    codex_directory: Path,
    *,
    member_stems: Collection[str] | None = None,
) -> bool:
    """Snapshot external Codex rollout JSONL files and thread history into `codex_directory`."""
    resolved_workflow = workflow_directory.resolve()
    if not owns_native_harness_storage(resolved_workflow):
        return True
    stem_filter = (
        frozenset(s.strip() for s in member_stems if s and s.strip())
        if member_stems is not None
        else None
    )
    if stem_filter is not None and not stem_filter:
        return True

    has_codex_dir = codex_directory.is_dir()
    index_path_and_sig = _codex_index_stat_sig() if not has_codex_dir else None
    if not has_codex_dir and index_path_and_sig is not None:
        index_path, index_sig = index_path_and_sig
        if index_sig == (None, None, None):
            return True
        empty_cache_key = (resolved_workflow, index_path)
        with _CODEX_EMPTY_SNAPSHOT_CACHE_LOCK:
            if _CODEX_EMPTY_SNAPSHOT_CACHE.get(empty_cache_key) == index_sig:
                _CODEX_EMPTY_SNAPSHOT_CACHE.move_to_end(empty_cache_key)
                return True
    else:
        index_path, index_sig = None, None

    active_home = resolve_profile_config_dir("codex")
    codex_home = (
        active_home if (active_home / "sessions").is_dir() else default_harness_config_dir("codex")
    )

    member_threads: dict[str, list[tuple[str, Path]]] = {}
    subagent_threads: dict[str, list[tuple[str, Path]]] = {}
    owned_indexed_ids: set[str] = set()
    active_id_file_ids: set[str] = set()
    matching_workflows_by_table: dict[str, tuple[str, ...]] = {}
    all_ok = True
    try:
        with open_thread_index() as index:
            for table_name in ("codex_thread_history", "codex_threads", "codex_subagent_threads"):
                matched_workflows = resolve_matching_codex_workflows(
                    index,
                    table_name,
                    workflow_directory=workflow_directory,
                    resolved_workflow=resolved_workflow,
                )
                matching_workflows_by_table[table_name] = matched_workflows
                if not matched_workflows:
                    continue
                placeholders = ", ".join("?" for _ in matched_workflows)
                with closing(
                    index.execute(
                        f"SELECT member, thread_id, codex_home, sqlite_home FROM {table_name} "
                        f"WHERE workflow IN ({placeholders}) ORDER BY rowid ASC",
                        matched_workflows,
                    )
                ) as cursor:
                    for member_name, thread_id, home_raw, sqlite_raw in cursor.fetchall():
                        if not thread_id or not member_name:
                            continue
                        clean_thread_id = str(thread_id)
                        stem = str(member_name).split(".", 1)[0]
                        if stem_filter is not None and stem not in stem_filter:
                            continue
                        home_path = (
                            resolve_recorded_codex_home(
                                str(home_raw), str(sqlite_raw) if sqlite_raw else None
                            )
                            if home_raw
                            else codex_home
                        )
                        owned_indexed_ids.add(clean_thread_id)
                        target = (
                            subagent_threads
                            if table_name == "codex_subagent_threads"
                            else member_threads
                        )
                        target.setdefault(stem, []).append((clean_thread_id, home_path))
    except (OSError, sqlite3.Error) as error:
        logger.warning(
            "Failed to read Codex thread index during portable snapshot for {}: {}",
            resolved_workflow,
            error,
        )
        all_ok = False

    unindexed_candidate_ids: set[str] = set()
    if has_codex_dir:
        for id_file in sorted(codex_directory.glob("*.id")):
            stem = id_file.name.split(".", 1)[0]
            if stem_filter is not None and stem not in stem_filter:
                continue
            try:
                saved_id = id_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError as error:
                logger.warning("Failed to read Codex id file {}: {}", id_file, error)
                all_ok = False
                continue
            if not saved_id:
                continue
            active_id_file_ids.add(saved_id)
            if saved_id not in owned_indexed_ids:
                unindexed_candidate_ids.add(saved_id)
            member_threads.setdefault(stem, []).append((saved_id, codex_home))
        for pattern, target in (
            ("*.history-ids", member_threads),
            ("*.subagent-ids", subagent_threads),
        ):
            for history_file in sorted(codex_directory.glob(pattern)):
                stem = history_file.name.split(".", 1)[0]
                if stem_filter is not None and stem not in stem_filter:
                    continue
                try:
                    history_ids = read_unique_lines(history_file)
                except OSError as error:
                    logger.warning("Failed to read Codex history file {}: {}", history_file, error)
                    all_ok = False
                    continue
                for clean_id in history_ids:
                    if clean_id not in owned_indexed_ids:
                        unindexed_candidate_ids.add(clean_id)
                    target.setdefault(stem, []).append((clean_id, codex_directory))

    if not member_threads and not subagent_threads:
        if (
            not has_codex_dir
            and all_ok
            and stem_filter is None
            and index_path is not None
            and index_sig is not None
        ):
            empty_cache_key = (resolved_workflow, index_path)
            with _CODEX_EMPTY_SNAPSHOT_CACHE_LOCK:
                _CODEX_EMPTY_SNAPSHOT_CACHE[empty_cache_key] = index_sig
                _CODEX_EMPTY_SNAPSHOT_CACHE.move_to_end(empty_cache_key)
                while len(_CODEX_EMPTY_SNAPSHOT_CACHE) > 256:
                    _CODEX_EMPTY_SNAPSHOT_CACHE.popitem(last=False)
        return all_ok

    foreign_thread_ids: set[str] = set()
    if unindexed_candidate_ids:
        try:
            with open_thread_index() as index:
                foreign_thread_ids = find_foreign_codex_thread_ids(
                    index,
                    unindexed_candidate_ids,
                    matching_workflows_by_table=matching_workflows_by_table,
                )
        except (OSError, sqlite3.Error) as error:
            logger.warning(
                "Failed to resolve foreign Codex threads during portable snapshot for {}: {}",
                resolved_workflow,
                error,
            )
            all_ok = False

    thread_source_homes: dict[str, list[Path]] = {}
    for thread_groups in (member_threads, subagent_threads):
        for pairs in thread_groups.values():
            for thread_id, source_home in pairs:
                if not thread_id or thread_id in foreign_thread_ids:
                    continue
                homes = thread_source_homes.setdefault(thread_id, [])
                if source_home != codex_directory and source_home not in homes:
                    homes.append(source_home)
                if (
                    thread_id in owned_indexed_ids or thread_id in active_id_file_ids
                ) and codex_home not in homes:
                    homes.append(codex_home)

    for suffix, thread_groups in (
        (".history-ids", member_threads),
        (".subagent-ids", subagent_threads),
    ):
        for stem, pairs in sorted(thread_groups.items()):
            ordered_ids = list(dict.fromkeys(thread_id for thread_id, _ in pairs))
            history_target = codex_directory / f"{stem}{suffix}"
            try:
                append_unique_lines(history_target, ordered_ids)
            except OSError as error:
                logger.warning("Failed to persist Codex history {}: {}", history_target, error)
                all_ok = False

    if not mirror_codex_thread_rollouts(codex_directory / "sessions", thread_source_homes):
        all_ok = False
    return all_ok


def reconcile_codex_relocated_storage(workflow_directory: Path, codex_directory: Path) -> bool:
    """Reconcile relocated `member-*.id` files against `codex_threads` and local rollout files."""
    if not codex_directory.is_dir():
        return True
    resolved_workflow = workflow_directory.resolve()
    codex_home = resolve_profile_config_dir("codex")
    owned_sessions = codex_directory / "sessions"
    seen_records: set[str] = set()
    all_ok = True

    own_active_rows: dict[str, list[tuple[str, str, str, str, str | None]]] = {}
    owned_indexed_ids: set[str] = set()
    matching_workflows_by_table: dict[str, tuple[str, ...]] = {}
    with open_thread_index() as index:
        for table_name in CODEX_THREAD_TABLES:
            matched_workflows = resolve_matching_codex_workflows(
                index,
                table_name,
                workflow_directory=workflow_directory,
                resolved_workflow=resolved_workflow,
            )
            matching_workflows_by_table[table_name] = matched_workflows
            if not matched_workflows:
                continue
            placeholders = ", ".join("?" for _ in matched_workflows)
            if table_name == "codex_threads":
                with closing(
                    index.execute(
                        "SELECT workflow, member, thread_id, codex_home, sqlite_home, log_dir "
                        f"FROM codex_threads WHERE workflow IN ({placeholders})",
                        matched_workflows,
                    )
                ) as cursor:
                    for (
                        owner_workflow,
                        member_name,
                        thread_id,
                        home_raw,
                        sqlite_raw,
                        log_raw,
                    ) in cursor.fetchall():
                        if not thread_id:
                            continue
                        clean_id = str(thread_id)
                        owned_indexed_ids.add(clean_id)
                        if member_name:
                            own_active_rows.setdefault(str(member_name), []).append(
                                (
                                    str(owner_workflow or ""),
                                    clean_id,
                                    str(home_raw or ""),
                                    str(sqlite_raw or ""),
                                    str(log_raw) if log_raw is not None else None,
                                )
                            )
            else:
                with closing(
                    index.execute(
                        f"SELECT thread_id FROM {table_name} WHERE workflow IN ({placeholders})",
                        matched_workflows,
                    )
                ) as cursor:
                    for (thread_id,) in cursor.fetchall():
                        if thread_id:
                            owned_indexed_ids.add(str(thread_id))

    candidate_ids: set[str] = set()
    parsed_id_files: list[tuple[Path, str]] = []
    for id_file in sorted(codex_directory.glob("member-*.id")):
        seen_records.add(id_file.name)
        try:
            saved_thread_id = id_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            logger.warning("Failed to read relocated Codex id {}: {}", id_file, error)
            all_ok = False
            continue
        parsed_id_files.append((id_file, saved_thread_id))
        if saved_thread_id and saved_thread_id not in owned_indexed_ids:
            candidate_ids.add(saved_thread_id)

    parsed_history_files: list[tuple[Path, str, list[str]]] = []
    for pattern, table_name in (
        ("member-*.history-ids", "codex_thread_history"),
        ("member-*.subagent-ids", "codex_subagent_threads"),
    ):
        for history_file in sorted(codex_directory.glob(pattern)):
            try:
                recorded_ids = read_unique_lines(history_file)
            except OSError as error:
                logger.warning("Failed to read relocated Codex history {}: {}", history_file, error)
                all_ok = False
                continue
            if recorded_ids:
                parsed_history_files.append((history_file, table_name, recorded_ids))
                for recorded_id in recorded_ids:
                    if recorded_id not in owned_indexed_ids:
                        candidate_ids.add(recorded_id)

    foreign_thread_ids: set[str] = set()
    if candidate_ids:
        with open_thread_index() as index:
            foreign_thread_ids = find_foreign_codex_thread_ids(
                index,
                candidate_ids,
                matching_workflows_by_table=matching_workflows_by_table,
            )

    for id_file, saved_thread_id in parsed_id_files:
        matched_rows = own_active_rows.get(id_file.name, [])
        has_live_binding = False
        if saved_thread_id:
            for _, registered_id, home_raw, sqlite_raw, log_raw in matched_rows:
                if registered_id != saved_thread_id:
                    continue
                thread = CodexThread(
                    id=saved_thread_id,
                    rollout=Path(home_raw) / "sessions",
                    home=Path(home_raw),
                    sqlite_home=Path(sqlite_raw),
                    log_dir=log_raw,
                )
                if thread.record_files():
                    has_live_binding = True
                    break
        if has_live_binding:
            continue

        if matched_rows:
            for owner_workflow_raw, *_ in matched_rows:
                archive_member_thread(Path(owner_workflow_raw), id_file)
        elif saved_thread_id:
            history_home = (
                codex_directory
                if (
                    owned_sessions.is_dir()
                    and any(owned_sessions.rglob(f"*{saved_thread_id}*.jsonl"))
                )
                else codex_home
            )
            if saved_thread_id not in foreign_thread_ids:
                with (
                    open_thread_index(write=True) as index,
                    closing(
                        index.execute(
                            "INSERT OR IGNORE INTO codex_thread_history "
                            "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                str(resolved_workflow),
                                id_file.name,
                                saved_thread_id,
                                str(history_home),
                                str(history_home),
                                None,
                            ),
                        )
                    ),
                ):
                    pass
            canonical_stem = id_file.name.split(".", 1)[0]
            try:
                append_unique_lines(
                    codex_directory / f"{canonical_stem}.history-ids",
                    (saved_thread_id,),
                )
                id_file.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Failed to archive relocated Codex id {}: {}", id_file, error)
                all_ok = False

    for history_file, table_name, recorded_ids in parsed_history_files:
        member_stem = history_file.name.split(".", 1)[0]
        member_id_name = f"{member_stem}.id"
        with open_thread_index(write=True) as index:
            for recorded_id in recorded_ids:
                if recorded_id in foreign_thread_ids:
                    continue
                history_home = (
                    codex_directory
                    if (
                        owned_sessions.is_dir()
                        and any(owned_sessions.rglob(f"*{recorded_id}*.jsonl"))
                    )
                    else codex_home
                )
                with closing(
                    index.execute(
                        f"INSERT OR IGNORE INTO {table_name} "
                        "(workflow, member, thread_id, codex_home, sqlite_home, log_dir) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            str(resolved_workflow),
                            member_id_name,
                            recorded_id,
                            str(history_home),
                            str(history_home),
                            None,
                        ),
                    )
                ):
                    pass

    for member_record_name, matched_rows in own_active_rows.items():
        if member_record_name not in seen_records:
            for owner_workflow_raw, *_ in matched_rows:
                archive_member_thread(
                    Path(owner_workflow_raw), codex_directory / member_record_name
                )
    return all_ok


def resolve_recorded_codex_home(codex_home: str, sqlite_home: str | None = None) -> Path:
    """Return `Path(codex_home)`, falling back to `Path(sqlite_home)` when an isolated dir was deleted."""
    home = Path(codex_home)
    return home if home.is_dir() or not sqlite_home else Path(sqlite_home)


@contextmanager
def open_thread_index(*, write: bool = False) -> Generator[sqlite3.Connection]:
    """Open a WAL-backed SQLite connection on Codex thread tables inside `sessions.sqlite3`."""
    resolved_index = session_index_path().resolve()
    needs_init = (
        resolved_index not in INITIALIZED_CODEX_THREAD_INDEXES or not resolved_index.is_file()
    )
    with open_session_index(write=write) as index:
        if needs_init:
            with immediate_sqlite_transaction(index):
                with closing(
                    index.execute(
                        "CREATE TABLE IF NOT EXISTS codex_threads ("
                        "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                        "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT, "
                        "PRIMARY KEY (workflow, member))"
                    )
                ):
                    pass
                with closing(
                    index.execute(
                        "CREATE TABLE IF NOT EXISTS codex_thread_history ("
                        "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                        "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT)"
                    )
                ):
                    pass
                with closing(
                    index.execute(
                        "CREATE TABLE IF NOT EXISTS codex_subagent_threads ("
                        "workflow TEXT NOT NULL, member TEXT NOT NULL, thread_id TEXT UNIQUE NOT NULL, "
                        "codex_home TEXT NOT NULL, sqlite_home TEXT NOT NULL, log_dir TEXT)"
                    )
                ):
                    pass
                for table in CODEX_THREAD_TABLES:
                    with closing(index.execute(f"PRAGMA table_info({table})")) as cursor:
                        columns = {row[1] for row in cursor.fetchall()}
                    if columns != EXPECTED_THREAD_COLUMNS:
                        raise RuntimeError(
                            f"Codex thread table {table!r} in ForeRSI's session index uses an "
                            "incompatible schema; remove the outdated index database and retry."
                        )
            INITIALIZED_CODEX_THREAD_INDEXES.add(resolved_index)
        yield index


def find_mirrored_codex_rollouts(
    sessions_dir: Path,
    thread_ids: Sequence[str],
) -> list[Path]:
    """Resolve mirrored `rollout-*{thread_id}*.jsonl` files under `sessions_dir` in one `O(R)` pass."""
    ordered_ids = [tid.strip() for tid in thread_ids if tid and tid.strip()]
    if not ordered_ids or not sessions_dir.is_dir():
        return []
    index, fresh = load_codex_rollout_dir_index(sessions_dir, include_zst=False)
    matched = lookup_thread_ids_in_index(index, ordered_ids)
    if not fresh and any(not matched.get(tid) for tid in ordered_ids):
        index, _ = load_codex_rollout_dir_index(sessions_dir, include_zst=False, force_rescan=True)
        matched = lookup_thread_ids_in_index(index, ordered_ids)
    found: list[Path] = []
    for tid in ordered_ids:
        found.extend(matched.get(tid, ()))
    return found


def _is_thread_rollout(path: Path, thread_id: str) -> bool:
    """Match a persisted rollout, preferring the uncompressed copy when both exist."""
    pattern = rf"rollout-[\dT-]+-{re.escape(thread_id)}(?:_[\da-f-]+)?\.jsonl(?:\.zst)?"
    return (
        re.fullmatch(pattern, path.name) is not None
        and path.is_file()
        and not (path.suffix == ".zst" and path.with_suffix("").is_file())
    )


def find_codex_home_rollouts(
    home: Path,
    thread_ids: Sequence[str],
    *,
    explicit_rollouts: Mapping[str, Path] | None = None,
) -> dict[str, tuple[Path, ...]]:
    """Resolve native Codex rollouts under `home/sessions` and `home/archived_sessions` in `O(R)`."""
    ordered_ids = list(dict.fromkeys(tid.strip() for tid in thread_ids if tid and tid.strip()))
    if not ordered_ids:
        return {}
    search_dirs = [d for d in (home / "sessions", home / "archived_sessions") if d.is_dir()]
    indexed_dirs: list[tuple[Path, CodexRolloutDirIndex, bool]] = []
    for search_dir in search_dirs:
        dir_index, fresh = load_codex_rollout_dir_index(search_dir, include_zst=True)
        indexed_dirs.append((search_dir, dir_index, fresh))

    def collect_for_ids(
        dirs_state: list[tuple[Path, CodexRolloutDirIndex, bool]],
    ) -> dict[str, tuple[Path, ...]]:
        candidates_by_id: dict[str, set[Path]] = {tid: set() for tid in ordered_ids}
        if explicit_rollouts:
            for tid in ordered_ids:
                explicit = explicit_rollouts.get(tid)
                if explicit is not None and explicit.is_file():
                    candidates_by_id[tid].add(explicit)
        for _, dir_index, _ in dirs_state:
            hits = lookup_thread_ids_in_index(dir_index, ordered_ids)
            for tid, paths in hits.items():
                candidates_by_id[tid].update(paths)
        resolved: dict[str, tuple[Path, ...]] = {}
        for tid in ordered_ids:
            resolved[tid] = tuple(
                sorted(path for path in candidates_by_id[tid] if _is_thread_rollout(path, tid))
            )
        return resolved

    resolved = collect_for_ids(indexed_dirs)
    if any(not fresh for _, _, fresh in indexed_dirs) and any(
        not resolved.get(tid) for tid in ordered_ids
    ):
        rescanned = [
            (
                search_dir,
                *(
                    load_codex_rollout_dir_index(search_dir, include_zst=True, force_rescan=True)
                    if not fresh
                    else (dir_index, True)
                ),
            )
            for search_dir, dir_index, fresh in indexed_dirs
        ]
        resolved = collect_for_ids(rescanned)
    return resolved


def snapshot_codex_dir_tree_sig(
    root: Path, *, include_zst: bool = False
) -> tuple[DirStatEntry, ...]:
    """Return the cached or freshly scanned directory-tree signature for `root` (`()` if missing)."""
    if not root.is_dir():
        return ()
    index, _ = load_codex_rollout_dir_index(root, include_zst=include_zst, force_rescan=False)
    return index.tree_sig


def dir_tree_sig_matches(tree_sig: tuple[DirStatEntry, ...]) -> bool:
    """Return whether every tracked directory in `tree_sig` still has identical metadata."""
    for directory, mtime_ns, ctime_ns, size in tree_sig:
        current = dir_stat_entry(directory)
        if current is None or current[1:] != (mtime_ns, ctime_ns, size):
            return False
    return True


def dir_stat_entry(directory: Path) -> DirStatEntry | None:
    """Return `(directory, mtime_ns, ctime_ns, size)` for an existing directory, else `None`."""
    try:
        st = directory.stat()
    except OSError:
        return None
    return (directory, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def scan_codex_rollout_dir(root: Path, *, include_zst: bool) -> CodexRolloutDirIndex:
    """Walk `root` once in `O(R)` to index every `rollout-*.jsonl` (and optional `.jsonl.zst`)."""
    tree_entries: list[DirStatEntry] = []
    matched_paths: list[Path] = []
    for current_root, dirnames, filenames in os.walk(root):
        dirnames.sort()
        dir_path = Path(current_root)
        entry = dir_stat_entry(dir_path)
        if entry is not None:
            tree_entries.append(entry)
        for name in filenames:
            if not name.startswith("rollout-"):
                continue
            if name.endswith(".jsonl") or (include_zst and name.endswith(".jsonl.zst")):
                matched_paths.append(dir_path / name)

    all_set = set(matched_paths)
    filtered = sorted(
        path
        for path in matched_paths
        if not (path.suffix == ".zst" and path.with_suffix("") in all_set)
    )
    by_uuid_lists: dict[str, list[Path]] = {}
    for path in filtered:
        for match in CODEX_ROLLOUT_UUID_RE.finditer(path.name):
            uid = match.group(0).lower()
            bucket = by_uuid_lists.setdefault(uid, [])
            if not bucket or bucket[-1] != path:
                bucket.append(path)
    return CodexRolloutDirIndex(
        tree_sig=tuple(tree_entries),
        by_uuid={uid: tuple(paths) for uid, paths in by_uuid_lists.items()},
        all_files=tuple(filtered),
    )


def load_codex_rollout_dir_index(
    root: Path,
    *,
    include_zst: bool,
    force_rescan: bool = False,
) -> tuple[CodexRolloutDirIndex, bool]:
    """Return `(index, freshly_scanned)` for `root`, reusing the cached index when dir mtimes match."""
    resolved_root = root.resolve()
    cache_key = (resolved_root, include_zst)
    if not force_rescan:
        with CODEX_ROLLOUT_INDEX_LOCK:
            cached = CODEX_ROLLOUT_DIR_INDEX_CACHE.get(cache_key)
            if cached is not None:
                CODEX_ROLLOUT_DIR_INDEX_CACHE.move_to_end(cache_key)
        if cached is not None and dir_tree_sig_matches(cached.tree_sig):
            return cached, False

    scanned = scan_codex_rollout_dir(resolved_root, include_zst=include_zst)
    with CODEX_ROLLOUT_INDEX_LOCK:
        CODEX_ROLLOUT_DIR_INDEX_CACHE[cache_key] = scanned
        CODEX_ROLLOUT_DIR_INDEX_CACHE.move_to_end(cache_key)
        while len(CODEX_ROLLOUT_DIR_INDEX_CACHE) > MAX_CACHED_CODEX_DIR_INDEXES:
            CODEX_ROLLOUT_DIR_INDEX_CACHE.popitem(last=False)
    return scanned, True


def lookup_thread_ids_in_index(
    index: CodexRolloutDirIndex,
    thread_ids: Sequence[str],
) -> dict[str, tuple[Path, ...]]:
    """Resolve `thread_ids` against an in-memory `CodexRolloutDirIndex` in `O(1)` per UUID."""
    results: dict[str, tuple[Path, ...]] = {}
    for thread_id in thread_ids:
        if thread_id in results:
            continue
        if CODEX_ROLLOUT_UUID_RE.fullmatch(thread_id):
            results[thread_id] = index.by_uuid.get(thread_id.lower(), ())
        else:
            results[thread_id] = tuple(path for path in index.all_files if thread_id in path.name)
    return results


def resolve_ordered_home_rollouts(ordered_pairs: Sequence[tuple[str, Path]]) -> tuple[Path, ...]:
    """Batch-resolve `(thread_id, codex_home)` pairs in one `O(R)` index lookup per unique home."""
    if not ordered_pairs:
        return ()
    ids_by_home: dict[Path, list[str]] = {}
    for thread_id, home in ordered_pairs:
        ids_by_home.setdefault(home, []).append(thread_id)
    resolved_by_home = {
        home: find_codex_home_rollouts(
            home,
            thread_ids,
            explicit_rollouts={
                tid: home / "sessions" / f"rollout-{tid}.jsonl" for tid in thread_ids
            },
        )
        for home, thread_ids in ids_by_home.items()
    }
    files: list[Path] = []
    seen: set[Path] = set()
    for thread_id, home in ordered_pairs:
        for path in resolved_by_home[home].get(thread_id, ()):
            if path not in seen:
                seen.add(path)
                files.append(path)
    return tuple(files)


def mirror_codex_thread_rollouts(
    sessions_destination: Path,
    thread_source_homes: dict[str, list[Path]],
    *,
    explicit_rollouts: dict[str, Path] | None = None,
) -> bool:
    """Batch-index each unique `codex_home` once and mirror matching `.jsonl` rollouts."""
    ids_by_home: dict[Path, list[str]] = {}
    for thread_id, homes in thread_source_homes.items():
        for home in homes:
            ids_by_home.setdefault(home, []).append(thread_id)
    all_ok = True
    for candidate_home, thread_ids in ids_by_home.items():
        home_explicit = {
            tid: (
                explicit_rollouts[tid]
                if explicit_rollouts and tid in explicit_rollouts
                else candidate_home / "sessions" / f"rollout-{tid}.jsonl"
            )
            for tid in thread_ids
        }
        matched = find_codex_home_rollouts(
            candidate_home,
            thread_ids,
            explicit_rollouts=home_explicit,
        )
        for thread_id in thread_ids:
            for rollout in matched.get(thread_id, ()):
                if rollout.suffix != ".jsonl" or not rollout.is_file():
                    continue
                target_rollout = sessions_destination / rollout.name
                try:
                    sessions_destination.mkdir(mode=0o700, parents=True, exist_ok=True)
                    if target_rollout.is_file() and target_rollout.resolve() == rollout.resolve():
                        continue
                    mirror_transcript_file(rollout, target_rollout)
                except OSError as error:
                    logger.warning(
                        "Failed to mirror Codex rollout {} -> {}: {}",
                        rollout,
                        target_rollout,
                        error,
                    )
                    all_ok = False
    return all_ok


def resolve_matching_codex_workflows(
    index: sqlite3.Connection,
    table_name: str,
    *,
    workflow_directory: Path,
    resolved_workflow: Path,
) -> tuple[str, ...]:
    """Return raw `workflow` keys in `table_name` resolving to `resolved_workflow` (including symlinks)."""
    workflow_key_set = {str(workflow_directory), str(resolved_workflow)}
    matched: list[str] = []
    with closing(index.execute(f"SELECT DISTINCT workflow FROM {table_name}")) as cursor:
        rows = cursor.fetchall()
    for (raw_owner,) in rows:
        if not raw_owner:
            continue
        owner_str = str(raw_owner)
        if owner_str in workflow_key_set:
            matched.append(owner_str)
            continue
        try:
            if Path(owner_str).resolve() == resolved_workflow:
                matched.append(owner_str)
        except OSError:
            continue
    return tuple(sorted(dict.fromkeys(matched)))


def find_foreign_codex_thread_ids(
    index: sqlite3.Connection,
    candidate_ids: set[str],
    *,
    matching_workflows_by_table: dict[str, tuple[str, ...]],
) -> set[str]:
    """Return subset of `candidate_ids` owned by another workflow via indexed `thread_id` lookups."""
    if not candidate_ids:
        return set()
    ordered_ids = sorted(candidate_ids)
    foreign: set[str] = set()
    chunk_size = 400
    for table_name in CODEX_THREAD_TABLES:
        matched_workflows = matching_workflows_by_table.get(table_name, ())
        for offset in range(0, len(ordered_ids), chunk_size):
            batch = ordered_ids[offset : offset + chunk_size]
            id_placeholders = ", ".join("?" for _ in batch)
            if matched_workflows:
                wf_placeholders = ", ".join("?" for _ in matched_workflows)
                query = (
                    f"SELECT thread_id FROM {table_name} "
                    f"WHERE thread_id IN ({id_placeholders}) "
                    f"AND workflow NOT IN ({wf_placeholders})"
                )
                params = (*batch, *matched_workflows)
            else:
                query = f"SELECT thread_id FROM {table_name} WHERE thread_id IN ({id_placeholders})"
                params = tuple(batch)
            with closing(index.execute(query, params)) as cursor:
                for (thread_id,) in cursor.fetchall():
                    if thread_id:
                        foreign.add(str(thread_id))
    return foreign
