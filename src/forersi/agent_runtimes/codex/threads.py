# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Persistent ownership bindings and rollout lookup for workflow-managed Codex threads."""

import os
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from forersi.sessions.manager import open_session_index
from forersi.utils.paths import write_private_text

__all__ = [
    "CodexThread",
    "archive_member_thread",
    "dir_tree_sig_matches",
    "find_codex_home_rollouts",
    "find_mirrored_codex_rollouts",
    "member_record_files",
    "member_subagent_files",
    "member_thread_id",
    "open_thread_index",
    "register_subagent_thread",
    "resolve_recorded_codex_home",
    "snapshot_codex_dir_tree_sig",
]

EXPECTED_THREAD_COLUMNS = frozenset(
    {"workflow", "member", "thread_id", "codex_home", "sqlite_home", "log_dir"}
)
CODEX_ROLLOUT_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
CODEX_ROLLOUT_INDEX_LOCK = threading.Lock()
MAX_CACHED_CODEX_DIR_INDEXES = 128

type DirStatEntry = tuple[Path, int, int, int]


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

    def register(
        self,
        workflow: Path,
        record: Path,
        *,
        replace_existing: bool = False,
    ) -> None:
        """Record `(workflow, member) -> thread_id` in the user's SQLite index and `<member>.id`.

        Called by `CodexAgentRuntime.bind_conversation()` before attaching the TUI pane so
        `forersi delete` can locate and delete native threads even if startup fails afterward.
        """
        statement = "INSERT OR REPLACE" if replace_existing else "INSERT"
        with open_thread_index() as index:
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
        write_private_text(record, self.id + "\n")

    def record_files(self) -> tuple[Path, ...]:
        """Locate all rollout files for `self.id` across active, archived, and compressed stores.

        Consumed by `CodexAgentRuntime.conversation_files()` for Watchdog transcript audits. A
        native revert writes a replacement rollout file for the same thread UUID; when both `.jsonl`
        and `.jsonl.zst` exist for the same stem, prefers the uncompressed `.jsonl`.
        """
        return find_codex_home_rollouts(
            self.home,
            (self.id,),
            explicit_rollouts={self.id: self.rollout},
        ).get(self.id, ())


def dir_stat_entry(directory: Path) -> DirStatEntry | None:
    """Return `(directory, mtime_ns, ctime_ns, size)` for an existing directory, else `None`."""
    try:
        st = directory.stat()
    except OSError:
        return None
    return (directory, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def dir_tree_sig_matches(tree_sig: tuple[DirStatEntry, ...]) -> bool:
    """Return whether every tracked directory in `tree_sig` still has identical metadata."""
    for directory, mtime_ns, ctime_ns, size in tree_sig:
        current = dir_stat_entry(directory)
        if current is None or current[1:] != (mtime_ns, ctime_ns, size):
            return False
    return True


def snapshot_codex_dir_tree_sig(
    root: Path, *, include_zst: bool = False
) -> tuple[DirStatEntry, ...]:
    """Return the cached or freshly scanned directory-tree signature for `root` (`()` if missing)."""
    if not root.is_dir():
        return ()
    index, _ = load_codex_rollout_dir_index(root, include_zst=include_zst, force_rescan=False)
    return index.tree_sig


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
    # Guard against same-tick creation on coarse-clock filesystems: rescan once if any ID missed.
    if not fresh and any(not matched.get(tid) for tid in ordered_ids):
        index, _ = load_codex_rollout_dir_index(sessions_dir, include_zst=False, force_rescan=True)
        matched = lookup_thread_ids_in_index(index, ordered_ids)
    found: list[Path] = []
    for tid in ordered_ids:
        found.extend(matched.get(tid, ()))
    return found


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
            filename_re = re.compile(
                rf"rollout-[\dT-]+-{re.escape(tid)}(?:_[\da-f-]+)?\.jsonl(?:\.zst)?"
            )
            valid = sorted(
                path
                for path in candidates_by_id[tid]
                if filename_re.fullmatch(path.name)
                and path.is_file()
                and not (path.suffix == ".zst" and path.with_suffix("").is_file())
            )
            resolved[tid] = tuple(valid)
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


def resolve_recorded_codex_home(codex_home: str, sqlite_home: str | None = None) -> Path:
    """Return `Path(codex_home)`, falling back to `Path(sqlite_home)` when an isolated dir was deleted."""
    home = Path(codex_home)
    return home if home.is_dir() or not sqlite_home else Path(sqlite_home)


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
    with open_thread_index() as index:
        subagent_rows = index.execute(
            "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_subagent_threads "
            "WHERE workflow = ? AND (member = ? OR member LIKE ?) ORDER BY rowid ASC",
            (str(workflow), exact_member, scoped_pattern),
        ).fetchall()
    ordered_pairs = [
        (thread_id, resolve_recorded_codex_home(codex_home, sqlite_home))
        for thread_id, codex_home, sqlite_home, _ in subagent_rows
    ]
    return resolve_ordered_home_rollouts(ordered_pairs)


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
