# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional SQLite and Markdown exploration lineage store (`ExplorationPool`).

`ExplorationPool` owns `<session>/explorations/lineage.sqlite3` and each item's `<id>/`
directory (`record.md`). Active workflows open the pool in read-write mode to register items,
record reviews and measurements, and publish team slot occupancy; viewers such as `WorkProgressApp`
and `write_task_report` read consistent snapshots without mutating saved sessions.
"""

from __future__ import annotations

import builtins
import json
import math
import re
import sqlite3
import threading
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from loguru import logger

from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE, remove_directory_tree, write_private_text
from forersi.workflow_runtimes.evaluation.report import (
    ExperimentMetricResult,
    ExperimentResultRecord,
    ResultVisibilityRole,
    RetryEvaluationRecord,
    StageEvaluationRecord,
    format_explorer_result_block,
)
from forersi.workflow_runtimes.exploration_pool.lineage_queries import build_comparison_catalog
from forersi.workflow_runtimes.exploration_pool.models import (
    EXPLORATION_DB_FILENAME,
    EXPLORATION_RECORD_FILENAME,
    EXPLORATIONS_DIR_NAME,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationItemStatus,
    SessionProgress,
    claim_uncovered_active_work_window,
    exploration_item_directory,
    latest_closed_overlap_end,
    merge_closed_active_work_interval,
)
from forersi.workflow_runtimes.exploration_pool.record_markdown import (
    record_markdown,
)
from forersi.workflow_runtimes.exploration_pool.sqlite_store import (
    ADDITIVE_EXPLORATION_COLUMNS,
    CREATE_EXPLORATIONS_TABLE_SQL,
    INSERT_EXPLORATION_SQL,
    SQLITE_BUSY_TIMEOUT_SECONDS,
    UPDATE_EXPLORATION_SQL,
    DatabaseCommitToken,
    allocate_item_workspace,
    ancestor_ids_for_parents,
    database_commit_token,
    downgrade_measurements_to_failed,
    item_from_row,
    next_evaluation_step,
    read_items,
    read_only_sqlite_uri,
    row_values,
    sync_record_file,
    validate_exploration_schema,
    validate_parent_links,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ReferenceLandmark,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "ExplorationPool",
    "PoolChangeMonitor",
]

_WAL_CHECKPOINT_INTERVAL = 16
_WAL_TRUNCATE_THRESHOLD_BYTES = 512 * 1024
_WAL_CHECKPOINT_BUSY_TIMEOUT_MS = 50

type _DatabaseFileIdentity = tuple[
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[int, int] | None,
]


class PoolChangeMonitor:
    """Self-healing read-only SQLite change monitor combining commit tokens with `PRAGMA data_version`.

    Owned by `SessionPollCache` (one instance per viewed session). Unlike a Python generator that
    terminates permanently into `StopIteration` on the first unexpected SQLite or filesystem error,
    every transient fault closes the stale connection, latches `_dirty_retry = True`, and reconnects
    cleanly on the next `poll()` call.

    Polling & self-healing flow:
        poll() --> lock `_lock` --> read stateless `database_commit_token(db + -wal + -shm)`
            +-- DB missing                       --> close connection, return True once on disappearance
            +-- DB / -wal / -shm inode changed   --> close stale FD/mmap & reopen read-only connection
            +-- query `PRAGMA data_version`
                +-- token or data_version changed, or `_dirty_retry` latched --> return True
                +-- unchanged                                                --> return False
            [any sqlite3.Error / OSError] --> close connection, latch `_dirty_retry`, return False
    """

    def __init__(self, pool: ExplorationPool) -> None:
        """Bind a self-healing read-only change monitor to `pool.database_path`."""
        self._pool = pool
        self._lock = threading.Lock()
        self._closed = False
        self._connection: sqlite3.Connection | None = None
        self._db_identity: _DatabaseFileIdentity | None = None
        self._last_data_version: int | None = None
        self._last_commit_token: DatabaseCommitToken | None = None
        self._had_database = False
        self._dirty_retry = True

    @property
    def closed(self) -> bool:
        """Return `True` after `close()` has released this monitor's SQLite handle."""
        return self._closed

    def mark_dirty(self) -> None:
        """Force the next `poll()` to report `True` when a downstream snapshot read failed transiently."""
        with self._lock:
            if not self._closed:
                self._dirty_retry = True

    def close(self) -> None:
        """Close any open read-only SQLite handle thread-safely after in-flight `poll()` completes."""
        with self._lock:
            self._closed = True
            self._close_connection_locked()

    def poll(self) -> bool:
        """Return `True` when `lineage.sqlite3` committed new changes or awaits retry after a fault."""
        with self._lock:
            if self._closed:
                return False
            try:
                db_path = self._pool.database_path
                token = database_commit_token(db_path)
                if token is None:
                    self._close_connection_locked()
                    changed = self._had_database or self._dirty_retry
                    if changed:
                        self._pool._invalidate_snapshot_cache()
                    self._had_database = False
                    self._last_commit_token = None
                    self._dirty_retry = False
                    return changed

                identity = _database_file_identity(db_path)
                if identity[0] is None:
                    self._close_connection_locked()
                    self._dirty_retry = True
                    return False
                reopened = self._connection is None or self._db_identity != identity
                if reopened:
                    self._close_connection_locked()
                    uri = read_only_sqlite_uri(db_path)
                    self._connection = sqlite3.connect(
                        uri,
                        uri=True,
                        timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
                        check_same_thread=False,
                    )
                    self._db_identity = identity
                    self._last_data_version = None

                assert self._connection is not None
                cursor = self._connection.execute("PRAGMA data_version")
                try:
                    row = cursor.fetchone()
                finally:
                    cursor.close()
                if row is None:
                    raise sqlite3.DatabaseError("PRAGMA data_version returned no row")
                if reopened and (identity[1] is None or identity[2] is None):
                    # Opening a WAL-mode DB when `-wal`/`-shm` were absent materializes them on first
                    # query; record the materialized inodes so the next idle poll skips reconnecting.
                    post_identity = _database_file_identity(db_path)
                    if post_identity[0] == identity[0]:
                        self._db_identity = post_identity
                data_version = int(row[0])
                data_version_changed = data_version != self._last_data_version
                token_changed = token != self._last_commit_token
                changed = (
                    not self._had_database
                    or self._dirty_retry
                    or data_version_changed
                    or token_changed
                )
                if changed:
                    # Clear snapshot caches whenever `PRAGMA data_version` or the stat token
                    # advances (or on retry): even when `token_changed` is True relative to
                    # `_last_commit_token`, an interleaved `read_progress()` may have already
                    # cached `token` before a second same-tick in-place WAL commit bumped
                    # `data_version`.
                    self._pool._invalidate_snapshot_cache()
                self._had_database = True
                self._last_data_version = data_version
                self._last_commit_token = token
                self._dirty_retry = False
                return changed
            except (OSError, sqlite3.Error, TypeError, ValueError):
                self._close_connection_locked()
                self._dirty_retry = True
                return False

    def _close_connection_locked(self) -> None:
        conn = self._connection
        self._connection = None
        self._db_identity = None
        self._last_data_version = None
        if conn is not None:
            with suppress(sqlite3.Error, OSError):
                conn.close()


class ExplorationPool:
    """Own durable exploration lineage in SQLite and synchronized per-item Markdown records.

    Item lifecycle in the pool:
        add() [pending_confirmation | mature]
            --> update(status="approved" | "rejected")
            --> update(status="exploring")
            --> update(status="queued_for_experiment") --> update(status="experimenting")
            --> update(status="mature" | "reference" | "retired")

    Every graph write executes inside `BEGIN IMMEDIATE` and pairs filesystem mutations
    (`record.md`, directory renames) with an `ExitStack` rollback log so SQLite
    rows and item files stay consistent on failure.
    """

    next_evaluation_step = staticmethod(next_evaluation_step)
    read_items = staticmethod(read_items)

    def __init__(
        self,
        workspace: Path,
        *,
        read_only: bool = False,
        elapsed_clock: Callable[[], float] | None = None,
    ) -> None:
        """Bind `<workspace>/explorations`, initializing SQLite tables unless `read_only` is True.

        Called in read-write mode by `TaskPoolWorkflow` / `LeadCheckerPoolWorkflow` and in
        read-only mode by `WorkProgressApp` so inspecting a session never mutates disk.
        """
        self.workspace = workspace.resolve()
        self.directory = self.workspace / EXPLORATIONS_DIR_NAME
        self.database_path = self.directory / EXPLORATION_DB_FILENAME
        self.read_only = read_only
        self.elapsed_clock = elapsed_clock
        self.on_update: Callable[[], None] | None = None
        self.on_settled: Callable[[], None] | None = None
        self.cache_lock = threading.RLock()
        self.cached_token: DatabaseCommitToken | None = None
        self.cached_all_items: tuple[ExplorationItem, ...] = ()
        self.cached_items_by_id: dict[str, ExplorationItem] = {}
        self.cached_catalog: tuple[dict[str, object], ...] | None = None
        self.cached_catalog_landmarks: tuple[ReferenceLandmark, ...] | None = None
        self.active_work_span_counts: dict[str, int] = {}
        self.closed_active_work_spans: dict[str, list[tuple[float, float]]] = {}
        self.progress_field_cache: dict[str, tuple[object, DatabaseCommitToken | None]] = {}
        self._cached_progress_token: DatabaseCommitToken | None = None
        self._cached_session_progress: SessionProgress = SessionProgress()
        self._record_locks_guard = threading.Lock()
        self._record_locks: dict[str, threading.Lock] = {}
        self._writes_since_checkpoint = 0
        if not read_only:
            self.directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
            self.initialize_schema()

    # ------------------------------------------------------------------
    # Read-only queries, snapshot views, and path resolvers
    # ------------------------------------------------------------------

    def get(
        self,
        exploration_id: str,
        *,
        viewer: ResultVisibilityRole = "explorer",
    ) -> ExplorationItem:
        """Fetch one registered `ExplorationItem` projected for `viewer`, raising `FileNotFoundError` if absent."""
        with self.cache_lock:
            self.refresh_snapshot_cache(require_db=True)
            cached = self.cached_items_by_id.get(exploration_id)
            if cached is None:
                raise FileNotFoundError(
                    f"Exploration {exploration_id!r} not found in {self.directory}"
                )
            return cached.model_copy(deep=True).for_viewer(viewer)

    def snapshot_items(
        self,
        *,
        viewer: ResultVisibilityRole = "explorer",
    ) -> tuple[ExplorationItem, ...]:
        """Return a zero-copy tuple snapshot of cached items (read-only callers must not mutate)."""
        with self.cache_lock:
            try:
                items = self.refresh_snapshot_cache(require_db=False)
            except FileNotFoundError:
                return ()
            if viewer == "experimenter":
                return items
            return tuple(item.for_viewer(viewer) for item in items)

    def list(
        self,
        task_revision_number: int | None = None,
        *,
        statuses: Collection[ExplorationItemStatus] | None = None,
        viewer: ResultVisibilityRole = "explorer",
    ) -> builtins.list[ExplorationItem]:
        """Return matching exploration items projected for `viewer` in ID order, or `[]` if no DB exists."""
        with self.cache_lock:
            try:
                items = self.refresh_snapshot_cache(require_db=False)
            except FileNotFoundError:
                return []
            return [
                item.model_copy(deep=True).for_viewer(viewer)
                for item in items
                if (
                    task_revision_number is None
                    or item.task_revision_number == task_revision_number
                )
                and (statuses is None or item.status in statuses)
            ]

    def list_experiment_queue(
        self,
        *,
        viewer: ResultVisibilityRole = "experimenter",
        include_in_progress: bool = True,
    ) -> builtins.list[ExplorationItem]:
        """Return all queued (and optionally in-progress) candidates across the pool, `#0` first."""
        target_statuses: frozenset[ExplorationItemStatus] = (
            frozenset({"queued_for_experiment", "experimenting"})
            if include_in_progress
            else frozenset({"queued_for_experiment"})
        )
        queued = self.list(statuses=target_statuses, viewer=viewer)
        queued.sort(key=lambda item: 0 if item.exploration_id == BASELINE_ID else 1)
        return queued

    def is_empty(self) -> bool:
        """Return True when no exploration items (including baseline `#0`) have been registered yet."""
        with self.cache_lock:
            return len(self.refresh_snapshot_cache(require_db=False)) == 0

    def ancestor_ids(self, exploration_id: str) -> set[str]:
        """Return all direct and transitive ancestor IDs of `exploration_id` in this pool."""
        with self.cache_lock:
            self.refresh_snapshot_cache(require_db=True)
            item = self.cached_items_by_id.get(exploration_id)
            if item is None:
                raise FileNotFoundError(
                    f"Exploration {exploration_id!r} not found in {self.directory}"
                )
            ancestors: set[str] = set()
            frontier = list(item.parent_exploration_ids)
            while frontier:
                current = frontier.pop()
                if current in ancestors:
                    continue
                ancestors.add(current)
                parent_item = self.cached_items_by_id.get(current)
                if parent_item is not None:
                    frontier.extend(parent_item.parent_exploration_ids)
            return ancestors

    def comparison_catalog(
        self,
        landmarks: Sequence[ReferenceLandmark] | None = None,
    ) -> builtins.list[dict[str, object]]:
        """Return canonical comparison keys with `#0` baseline, strongest node, and external landmark gaps."""
        resolved_landmarks = (
            tuple(landmarks) if landmarks is not None else read_reference_landmarks(self.workspace)
        )
        with self.cache_lock:
            try:
                items = list(self.refresh_snapshot_cache(require_db=False))
            except FileNotFoundError:
                return []
            if not items:
                return []
            if self.cached_catalog is None or self.cached_catalog_landmarks != resolved_landmarks:
                self.cached_catalog = build_comparison_catalog(
                    items,
                    landmarks=resolved_landmarks,
                )
                self.cached_catalog_landmarks = resolved_landmarks
            return [dict(row) for row in self.cached_catalog]

    def read_progress(
        self,
        *,
        viewer: ResultVisibilityRole = "explorer",
    ) -> tuple[builtins.list[ExplorationItem], SessionProgress]:
        """Read a single transactional snapshot of all items (deep-copied and viewer-projected) and progress."""
        with self.cache_lock:
            token = database_commit_token(self.database_path)
            if token is None and not self.database_path.exists():
                self._invalidate_snapshot_cache()
                self.cached_all_items = ()
                self.cached_items_by_id = {}
                self._cached_session_progress = SessionProgress()
                return [], SessionProgress()
            if (
                token is not None
                and token == self.cached_token
                and token == self._cached_progress_token
            ):
                return (
                    [
                        item.model_copy(deep=True).for_viewer(viewer)
                        for item in self.cached_all_items
                    ],
                    self._cached_session_progress,
                )
            try:
                with self.connection() as database:
                    database.execute("BEGIN")
                    try:
                        validate_exploration_schema(database)
                        if token is not None and token == self.cached_token:
                            items_tuple = self.cached_all_items
                        else:
                            items_tuple = tuple(
                                read_items(database, session_directory=self.directory.parent)
                            )
                        row = database.execute("SELECT * FROM session_progress").fetchone()
                        slots = (
                            None
                            if row["explorer_quota"] is None
                            else (row["active_explorers"], row["explorer_quota"])
                        )
                        progress = SessionProgress(
                            slots,
                            row["experiment_blocker"],
                            frozenset(json.loads(row["blocked_experiments"])),
                        )
                        post_token = database_commit_token(self.database_path)
                    finally:
                        if database.in_transaction:
                            with suppress(sqlite3.Error):
                                database.execute("ROLLBACK")
            except FileNotFoundError:
                self._invalidate_snapshot_cache()
                self.cached_all_items = ()
                self.cached_items_by_id = {}
                self._cached_session_progress = SessionProgress()
                return [], SessionProgress()
            self.cached_all_items = items_tuple
            self.cached_items_by_id = {
                item.exploration_id: item for item in items_tuple if item.exploration_id is not None
            }
            self.cached_catalog = None
            self.cached_catalog_landmarks = None
            valid_token = post_token if post_token == token else None
            self.cached_token = valid_token
            self._cached_progress_token = valid_token
            self._cached_session_progress = progress
            return (
                [item.model_copy(deep=True).for_viewer(viewer) for item in items_tuple],
                progress,
            )

    def open_change_monitor(self) -> PoolChangeMonitor:
        """Create a self-healing read-only `PoolChangeMonitor` tracking commits to `self.database_path`."""
        return PoolChangeMonitor(self)

    def sample_elapsed_seconds(self) -> float | None:
        """Return current active session runtime in seconds when a task clock or `elapsed.json` exists."""
        if self.elapsed_clock is not None:
            return max(0.0, float(self.elapsed_clock()))
        elapsed_file = self.workspace / "runtime" / "task" / "elapsed.json"
        try:
            data = json.loads(elapsed_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        raw = data.get("elapsed_seconds")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)
        return None

    def item_directory(self, exploration_id: str) -> Path:
        """Return `<pool>/<encoded-id>` for an exploration item's working files."""
        return exploration_item_directory(self.directory, exploration_id)

    def item_file(self, exploration_id: str, filename: str) -> Path:
        """Return the absolute path of `filename` inside `exploration_id`'s directory without following symlinks."""
        return (self.item_directory(exploration_id) / filename).absolute()

    def exploration_record_path(self, exploration_id: str) -> Path:
        """Return the absolute path to `exploration_id`'s `record.md` file."""
        return self.item_file(exploration_id, EXPLORATION_RECORD_FILENAME)

    # ------------------------------------------------------------------
    # Transactional graph & record mutations
    # ------------------------------------------------------------------

    def add(
        self,
        exploration: ExplorationItem,
        *,
        task_revision_number: int,
        record_entry: str = "",
        workspace_root: Path | None = None,
    ) -> str:
        """Register a new exploration node, write its Markdown files, and return its assigned ID.

        Called by `submit_exploration_item` when registering baseline `#0` or a candidate proposal.
        When `exploration.code_workspace_path` is `None` and `workspace_root` is supplied, allocates
        a matching `<workspace_root>/<id>/` directory atomically inside the same transaction.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> allocate next numeric ID (or check explicit ID uniqueness)
                --> validate acyclic parent links --> [optional] allocate `<workspace_root>/<id>`
                --> stamp active-runtime timing & evaluation step --> INSERT row into `explorations`
                --> create `<id>/` with `record.md`
                --> COMMIT (or unwind created files via `ExitStack`) --> fire `on_update`
        """
        now = self.sample_elapsed_seconds()
        needs_workspace_alloc = (
            exploration.code_workspace_path is None and workspace_root is not None
        )
        with self.write_transaction(notify=not needs_workspace_alloc) as (database, _undo):
            exploration_id = exploration.exploration_id
            if exploration_id is None:
                last = database.execute(
                    """SELECT exploration_id FROM explorations
                    WHERE exploration_id NOT GLOB '*[^0-9]*'
                    ORDER BY length(ltrim(exploration_id, '0')) DESC, ltrim(exploration_id, '0') DESC
                    LIMIT 1"""
                ).fetchone()
                exploration_id = str(int(last[0]) + 1) if last else "0"
            elif database.execute(
                "SELECT 1 FROM explorations WHERE exploration_id = ?",
                (exploration_id,),
            ).fetchone():
                raise FileExistsError(f"Exploration {exploration_id!r} already exists.")

            validate_parent_links(database, exploration_id, exploration.parent_exploration_ids)
            updates: dict[str, object] = {"exploration_id": exploration_id}
            is_prior_settled_reuse = (
                bool(exploration.reused_from) and exploration.status in SETTLED_EXPLORATION_STATUSES
            )
            if (
                exploration.started_at_seconds is None
                and not is_prior_settled_reuse
                and now is not None
            ):
                updates["started_at_seconds"] = round(now, 3)
            if (
                exploration.measurements or exploration.experiment_result is not None
            ) and not is_prior_settled_reuse:
                raw_start = updates.get("started_at_seconds", exploration.started_at_seconds)
                start_ref = float(raw_start) if isinstance(raw_start, int | float) else 0.0
                if exploration.measured_at_seconds is None and now is not None:
                    updates["measured_at_seconds"] = round(max(now, start_ref), 3)
                if (
                    exploration.evaluation_step is None
                    and exploration.measurements
                    and exploration_id != BASELINE_ID
                ):
                    updates["evaluation_step"] = next_evaluation_step(database)
            if (
                exploration.status in SETTLED_EXPLORATION_STATUSES
                and exploration.completed_at_seconds is None
                and not is_prior_settled_reuse
                and now is not None
            ):
                raw_start = updates.get("started_at_seconds", exploration.started_at_seconds)
                raw_meas = updates.get("measured_at_seconds", exploration.measured_at_seconds)
                start_ref = float(raw_start) if isinstance(raw_start, int | float) else 0.0
                meas_ref = float(raw_meas) if isinstance(raw_meas, int | float) else 0.0
                updates["completed_at_seconds"] = round(max(now, meas_ref, start_ref), 3)

            item = exploration.model_copy(update=updates)
            item.task_revision_number = task_revision_number
            database.execute(INSERT_EXPLORATION_SQL, row_values(item))

        directory = self.item_directory(exploration_id)
        if needs_workspace_alloc:
            assert workspace_root is not None
            with ExitStack() as ws_undo:
                try:
                    allocated_ws = allocate_item_workspace(workspace_root, directory.name, ws_undo)
                    with self.write_transaction(notify=True) as (database, _undo):
                        database.execute(
                            "UPDATE explorations SET code_workspace_path = ? WHERE exploration_id = ?",
                            (str(allocated_ws), exploration_id),
                        )
                    item = item.model_copy(update={"code_workspace_path": str(allocated_ws)})
                    ws_undo.pop_all()
                except BaseException:
                    with (
                        suppress(sqlite3.Error, OSError),
                        self.write_transaction(notify=False) as (database, _undo),
                    ):
                        database.execute(
                            "DELETE FROM explorations WHERE exploration_id = ?",
                            (exploration_id,),
                        )
                    raise

        self._sync_node_record_file(
            exploration_id,
            fallback_before=item,
            extra_entry=record_entry or None,
            create_dir=True,
        )

        exploration.exploration_id = exploration_id
        exploration.task_revision_number = task_revision_number
        if item.code_workspace_path is not None:
            exploration.code_workspace_path = item.code_workspace_path
        exploration.started_at_seconds = item.started_at_seconds
        exploration.measured_at_seconds = item.measured_at_seconds
        exploration.completed_at_seconds = item.completed_at_seconds
        exploration.active_work_seconds = item.active_work_seconds
        exploration.active_work_started_at_seconds = item.active_work_started_at_seconds
        exploration.evaluation_step = item.evaluation_step
        is_settled_insert = item.status in SETTLED_EXPLORATION_STATUSES and not item.cleanup_pending
        if is_settled_insert and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return exploration_id

    def update(
        self,
        exploration_id: str,
        changes: Mapping[str, object] | None = None,
        *,
        reset_experiment: Literal["retry", "advance"] | None = None,
        record_entry: str | None = None,
        parent_entries: Mapping[str, str] | None = None,
        **fields: object,
    ) -> ExplorationItem:
        """Update an exploration node, refresh `record.md`, and append follow-ups.

        Pass `reset_experiment="advance"` to archive the completed stage into
        `prior_stage_evaluations`, or `reset_experiment="retry"` to archive superseded results
        into `experiment_results.attempt-<n>.json` while resetting current-round evaluation fields.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> merge & validate `ExplorationItem` --> recheck parent DAG & ancestors
                --> stamp evaluation completion / node settlement timing --> UPDATE `explorations` row
                --> sync `record.md`
                --> append optional `record_entry` and attributed follow-ups on ancestor items
                --> COMMIT (or restore files via `ExitStack`) --> fire `on_update`
        """
        if not (changes or fields or record_entry or parent_entries or reset_experiment):
            return self.get(exploration_id)
        now = self.sample_elapsed_seconds()
        pending_retry_archive: tuple[int, builtins.list[dict[str, object]]] | None = None
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            merged_changes: dict[str, object] = {}
            if reset_experiment is not None:
                reset_changes, pending_retry_archive = self._reset_experiment_round(
                    item, reset_experiment
                )
                merged_changes.update(reset_changes)
            merged_changes.update({**(changes or {}), **fields})
            is_prior_settled_reuse = (
                bool(merged_changes.get("reused_from", item.reused_from))
                and item.status in SETTLED_EXPLORATION_STATUSES
            )
            if (
                item.started_at_seconds is None
                and "started_at_seconds" not in merged_changes
                and not is_prior_settled_reuse
                and now is not None
            ):
                merged_changes["started_at_seconds"] = round(now, 3)

            candidate = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    **merged_changes,
                    "exploration_id": exploration_id,
                },
                context={"from_storage": True},
            )
            if candidate.status in ("retired", "rejected") and candidate.reusable_contributions:
                candidate = candidate.model_copy(update={"reusable_contributions": []})
            recording_eval = (
                ("measurements" in merged_changes or "experiment_result" in merged_changes)
                and bool(candidate.measurements or candidate.experiment_result)
                and (
                    candidate.measurements != item.measurements
                    or candidate.experiment_result != item.experiment_result
                )
            )
            timing_patches: dict[str, object] = {}
            if recording_eval and not is_prior_settled_reuse:
                if "measured_at_seconds" not in merged_changes and now is not None:
                    timing_patches["measured_at_seconds"] = round(
                        max(now, candidate.started_at_seconds or 0.0), 3
                    )
                if (
                    "evaluation_step" not in merged_changes
                    and candidate.measurements
                    and exploration_id != BASELINE_ID
                ):
                    timing_patches["evaluation_step"] = next_evaluation_step(database)
            timing_patches.update(
                self._settle_candidate_timing_and_spans(
                    exploration_id,
                    item=item,
                    candidate=candidate,
                    merged_changes=merged_changes,
                    now=now,
                    is_prior_settled_reuse=is_prior_settled_reuse,
                    measured_at_override=timing_patches.get("measured_at_seconds"),
                    undo=undo,
                )
            )

            updated = candidate.model_copy(update=timing_patches) if timing_patches else candidate
            parents = self.resolve_validated_parent_entries(
                database,
                exploration_id=exploration_id,
                previous_parents=item.parent_exploration_ids,
                updated_parents=updated.parent_exploration_ids,
                parent_entries=parent_entries,
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

        directory = self.item_directory(exploration_id)
        if pending_retry_archive is not None:
            attempt_num, safe_payload = pending_retry_archive
            with self._record_lock_for(exploration_id), suppress(OSError):
                if directory.is_dir():
                    while (directory / f"experiment_results.attempt-{attempt_num}.json").exists():
                        attempt_num += 1
                    results_archive = directory / f"experiment_results.attempt-{attempt_num}.json"
                    write_private_text(
                        results_archive,
                        json.dumps(safe_payload, indent=2, ensure_ascii=False) + "\n",
                    )
        self._sync_node_record_file(
            exploration_id,
            fallback_before=item,
            extra_entry=record_entry,
        )
        self.append_parent_followups(exploration_id, directory, parents)
        became_reclaimable = (
            updated.status in SETTLED_EXPLORATION_STATUSES
            and not updated.cleanup_pending
            and (item.status not in SETTLED_EXPLORATION_STATUSES or item.cleanup_pending)
        )
        if became_reclaimable and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return updated

    def _reset_experiment_round(
        self,
        item: ExplorationItem,
        mode: Literal["retry", "advance"],
    ) -> tuple[dict[str, object], tuple[int, builtins.list[dict[str, object]]] | None]:
        """Prepare prior stage/attempt history and reset current-round evaluation fields (pure SQLite, zero NFS I/O)."""
        if item.cleanup_pending:
            raise ValueError(
                "Confirm experiment resource cleanup before starting another evaluation round."
            )
        if item.status not in ("exploring", "selecting"):
            raise ValueError(
                f"Can only {mode} an 'exploring' or 'selecting' node (got status={item.status!r} on #{item.exploration_id})."
            )

        assert item.exploration_id is not None
        had_evaluation = bool(
            item.experiment_result
            or item.experiment_results
            or item.measurements
            or item.experiment_duration_seconds is not None
            or item.execution_mode is not None
        )

        changes: dict[str, object] = {
            "status": item.status,
            "experiment_result": None,
            "experiment_summary": None,
            "measured_at_seconds": None,
            "evaluation_step": None,
            "experiment_duration_seconds": None,
            "experiment_unit_seconds": None,
            "execution_mode": None,
            "topology_key": "default",
            "startup_load_seconds": None,
            "active_eval_seconds": None,
            "profile_paths": [],
            "experiment_commands": [],
            "estimated_seconds": None,
            "verified_workspace_fingerprint": None,
            "analysis_summary": None,
        }
        if mode == "retry":
            changes["causal_notes"] = ""
            # Only wipe measurements when retrying changed code; `mode="advance"` runs an additional
            # condition/stage on the unchanged workspace and must keep earlier conditions visible.
            changes["measurements"] = []

        duration_secs = item.current_experiment_seconds()
        unit_secs = (
            max(0, item.experiment_unit_seconds)
            if item.experiment_unit_seconds is not None and item.experiment_unit_seconds > 0
            else (duration_secs * max(1, item.required_units) if duration_secs > 0 else None)
        )
        pending_retry_archive: tuple[int, builtins.list[dict[str, object]]] | None = None

        if mode == "advance":
            changes["expected_duration_seconds"] = None
            if had_evaluation:
                history = item.prior_stage_evaluations
                stage_number = history[-1].stage + 1 if history else 1
                stage = StageEvaluationRecord(
                    stage=stage_number,
                    duration_seconds=duration_secs,
                    unit_seconds=unit_secs,
                    expected_duration_seconds=item.expected_duration_seconds,
                    estimated_seconds=item.estimated_seconds,
                    measured_at_seconds=item.measured_at_seconds,
                    evaluation_step=item.evaluation_step,
                    execution_mode=item.execution_mode,
                    topology_key=item.topology_key or "default",
                    startup_load_seconds=item.startup_load_seconds,
                    active_eval_seconds=item.active_eval_seconds,
                    profile_paths=list(item.profile_paths),
                    measurements=list(item.measurements),
                )
                changes["prior_stage_evaluations"] = [*history, stage]
        elif mode == "retry":
            changes["experiment_results"] = []
            changes["prior_stage_evaluations"] = []
            changes["checker_conclusion"] = None
            changes["checker_name"] = None
            changes["checker_model"] = None
            retry_history = list(item.prior_retry_evaluations)
            next_attempt = (retry_history[-1].attempt + 1) if retry_history else 1
            folded_retries: builtins.list[RetryEvaluationRecord] = []
            unit_scale = max(1, item.required_units)
            for stage in item.prior_stage_evaluations:
                stage_dur = stage.effective_duration_seconds()
                stage_units = (
                    stage.unit_seconds
                    if stage.unit_seconds is not None and stage.unit_seconds > 0
                    else (stage_dur * unit_scale if stage_dur > 0 else None)
                )
                if stage_dur > 0 or stage.measured_at_seconds is not None:
                    folded_retries.append(
                        RetryEvaluationRecord(
                            attempt=next_attempt,
                            duration_seconds=stage_dur,
                            unit_seconds=stage_units,
                            measured_at_seconds=stage.measured_at_seconds,
                        )
                    )
                    next_attempt += 1
            if had_evaluation:
                if item.experiment_results:
                    safe_payload = [
                        rec.for_viewer("explorer").model_dump(mode="json")
                        for rec in item.experiment_results
                    ]
                    pending_retry_archive = (next_attempt, safe_payload)
                if duration_secs > 0 or item.measured_at_seconds is not None:
                    folded_retries.append(
                        RetryEvaluationRecord(
                            attempt=next_attempt,
                            duration_seconds=duration_secs,
                            unit_seconds=unit_secs,
                            measured_at_seconds=item.measured_at_seconds,
                        )
                    )
            if folded_retries:
                changes["prior_retry_evaluations"] = [*retry_history, *folded_retries]

        return changes, pending_retry_archive

    def append_experiment_results(
        self,
        results: ExperimentResultRecord | Sequence[ExperimentResultRecord],
        *,
        transition_to_exploring: bool = True,
        extra_updates: Mapping[str, Mapping[str, object]] | None = None,
        extra_updates_fn: (
            Callable[[ExplorationItem, builtins.list[ExperimentResultRecord]], Mapping[str, object]]
            | None
        ) = None,
    ) -> builtins.list[ExperimentResultRecord]:
        """Atomically append one or more verdict-free `ExperimentResultRecord`s into SQLite.

        Called by `Experimenter`'s `submit_result(...)` tool for single or batch submissions.
        Multiple records with the same or distinct `label`s append chronologically onto each target
        candidate without overwriting earlier runs. Optional `extra_updates` (keyed by
        `candidate_id`) merge atomically inside the same `BEGIN IMMEDIATE` transaction.

        Write flow (atomic across all candidates in the batch):
            validate records & stamp UTC `submitted_at` --> BEGIN IMMEDIATE
                --> fetch each `candidate_id` --> append records & merge optional `extra_updates`
                --> transition `queued_for_experiment`/`experimenting` -> `exploring` (optional)
                --> UPDATE `explorations` & sync `record.md`
                --> COMMIT (or rollback all rows & files) --> fire `on_update`
        """
        raw_batch = [results] if isinstance(results, ExperimentResultRecord) else list(results)
        if not raw_batch:
            return []

        submitted_at_default = datetime.now(UTC).isoformat(timespec="seconds")
        stamped_records: builtins.list[ExperimentResultRecord] = []
        grouped: dict[str, builtins.list[ExperimentResultRecord]] = {}
        for raw_record in raw_batch:
            validated = ExperimentResultRecord.model_validate(raw_record)
            record = (
                validated
                if validated.submitted_at
                else validated.model_copy(update={"submitted_at": submitted_at_default})
            )
            stamped_records.append(record)
            grouped.setdefault(record.candidate_id, []).append(record)

        now = self.sample_elapsed_seconds()
        pending_record_syncs: builtins.list[tuple[str, ExplorationItem]] = []
        with self.write_transaction() as (database, _undo):
            for candidate_id, candidate_records in grouped.items():
                item = self.fetch_item(database, candidate_id)
                if item.status in ("retired", "rejected"):
                    raise ValueError(
                        f"Exploration #{candidate_id} is already {item.status!r} and cannot accept new experiment results."
                    )
                updates: dict[str, object] = {
                    "experiment_results": [*item.experiment_results, *candidate_records],
                }
                if now is not None:
                    updates["measured_at_seconds"] = round(
                        max(now, item.started_at_seconds or 0.0), 3
                    )
                if item.evaluation_step is None and candidate_id != BASELINE_ID:
                    updates["evaluation_step"] = next_evaluation_step(database)
                if transition_to_exploring and item.status in (
                    "queued_for_experiment",
                    "experimenting",
                ):
                    updates["status"] = "exploring" if item.direction_committed else "selecting"

                last_summary = next(
                    (
                        clean
                        for rec in reversed(candidate_records)
                        if (clean := _clean_single_line_text(rec.summary))
                    ),
                    None,
                )
                if last_summary is not None:
                    updates["experiment_summary"] = last_summary
                if item.experimenter_name is None:
                    last_submitter = next(
                        (
                            clean
                            for rec in reversed(candidate_records)
                            if (clean := _clean_single_line_text(rec.submitted_by))
                        ),
                        None,
                    )
                    if last_submitter is not None:
                        updates["experimenter_name"] = last_submitter
                if not (candidate_id == BASELINE_ID and extra_updates_fn is not None):
                    last_elapsed = next(
                        (
                            rec.elapsed_seconds
                            for rec in reversed(candidate_records)
                            if rec.elapsed_seconds is not None and not rec.early_stopped
                        ),
                        None,
                    )
                    if last_elapsed is None and (
                        candidate_id != BASELINE_ID or item.experiment_duration_seconds is None
                    ):
                        last_elapsed = next(
                            (
                                rec.elapsed_seconds
                                for rec in reversed(candidate_records)
                                if rec.elapsed_seconds is not None
                            ),
                            None,
                        )
                    if last_elapsed is not None:
                        updates["experiment_duration_seconds"] = max(0, round(float(last_elapsed)))
                all_candidate_results = [*item.experiment_results, *candidate_records]
                if extra_updates and (per_item_extra := extra_updates.get(candidate_id)):
                    updates.update(per_item_extra)
                if extra_updates_fn is not None:
                    updates.update(extra_updates_fn(item, all_candidate_results))
                updates["experiment_results"] = all_candidate_results
                if not transition_to_exploring:
                    stage_dur_raw = updates.get("experiment_duration_seconds")
                    if (
                        isinstance(stage_dur_raw, int)
                        and not isinstance(stage_dur_raw, bool)
                        and stage_dur_raw >= 0
                    ):
                        stage_dur = stage_dur_raw
                    else:
                        rec_elapsed = next(
                            (
                                rec.elapsed_seconds
                                for rec in reversed(candidate_records)
                                if rec.elapsed_seconds is not None and rec.elapsed_seconds >= 0
                            ),
                            None,
                        )
                        stage_dur = (
                            max(0, round(float(rec_elapsed))) if rec_elapsed is not None else 0
                        )
                    raw_unit_secs = updates.get(
                        "experiment_unit_seconds", item.experiment_unit_seconds
                    )
                    stage_unit_secs = (
                        max(0, raw_unit_secs)
                        if isinstance(raw_unit_secs, int)
                        and not isinstance(raw_unit_secs, bool)
                        and raw_unit_secs > 0
                        else (stage_dur * max(1, item.required_units) if stage_dur > 0 else None)
                    )
                    stage_labels = {rec.label for rec in candidate_records}
                    merged_measurements = updates.get("measurements", item.measurements)
                    stage_measurements = (
                        [
                            m
                            for m in merged_measurements
                            if isinstance(m, ExperimentMetricResult) and m.condition in stage_labels
                        ]
                        if isinstance(merged_measurements, Sequence)
                        else []
                    )
                    raw_measured_at = updates.get("measured_at_seconds", item.measured_at_seconds)
                    stage_measured_at = (
                        float(raw_measured_at)
                        if isinstance(raw_measured_at, int | float)
                        and not isinstance(raw_measured_at, bool)
                        else None
                    )
                    raw_eval_step = updates.get("evaluation_step", item.evaluation_step)
                    stage_eval_step = (
                        raw_eval_step
                        if isinstance(raw_eval_step, int)
                        and not isinstance(raw_eval_step, bool)
                        and raw_eval_step >= 1
                        else None
                    )
                    raw_topo = updates.get("topology_key", item.topology_key)
                    stage_topo = (
                        raw_topo if isinstance(raw_topo, str) and raw_topo.strip() else "default"
                    )
                    raw_startup = updates.get("startup_load_seconds", item.startup_load_seconds)
                    stage_startup = (
                        float(raw_startup)
                        if isinstance(raw_startup, int | float)
                        and not isinstance(raw_startup, bool)
                        and float(raw_startup) >= 0.0
                        else None
                    )
                    raw_active_eval = updates.get("active_eval_seconds", item.active_eval_seconds)
                    stage_active_eval = (
                        float(raw_active_eval)
                        if isinstance(raw_active_eval, int | float)
                        and not isinstance(raw_active_eval, bool)
                        and float(raw_active_eval) >= 0.0
                        else None
                    )
                    raw_profiles = updates.get("profile_paths", item.profile_paths)
                    stage_profiles = (
                        [p for p in raw_profiles if isinstance(p, str) and p.strip()]
                        if isinstance(raw_profiles, Sequence) and not isinstance(raw_profiles, str)
                        else []
                    )
                    history = item.prior_stage_evaluations
                    stage_number = history[-1].stage + 1 if history else 1
                    archived_stage = StageEvaluationRecord(
                        stage=stage_number,
                        duration_seconds=stage_dur,
                        unit_seconds=stage_unit_secs,
                        expected_duration_seconds=item.expected_duration_seconds,
                        estimated_seconds=item.estimated_seconds,
                        measured_at_seconds=stage_measured_at,
                        evaluation_step=stage_eval_step,
                        execution_mode=item.execution_mode,
                        topology_key=stage_topo,
                        startup_load_seconds=stage_startup,
                        active_eval_seconds=stage_active_eval,
                        profile_paths=stage_profiles,
                        measurements=stage_measurements,
                    )
                    updates["prior_stage_evaluations"] = [*history, archived_stage]
                    updates["experiment_duration_seconds"] = None
                    updates["experiment_unit_seconds"] = None
                    updates["startup_load_seconds"] = None
                    updates["active_eval_seconds"] = None
                    updates["estimated_seconds"] = None

                updated = ExplorationItem.model_validate(
                    {
                        **item.model_dump(),
                        **updates,
                        "exploration_id": candidate_id,
                    },
                    context={"from_storage": True},
                )
                database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))
                pending_record_syncs.append((candidate_id, item))

        for candidate_id, prev_item in pending_record_syncs:
            self._sync_node_record_file(
                candidate_id,
                fallback_before=prev_item,
                only_if_exists=True,
            )

        return stamped_records

    def remove_unsettled_baseline(self, *, allow_settled_bootstrap: bool = False) -> bool:
        """Delete an isolated `#0` row when zero derived nodes exist so bootstrap or a new team can recreate `#0`."""
        if self.read_only or not self.database_path.is_file():
            return False
        removed_dir: Path | None = None
        with self.write_transaction() as (database, _undo):
            try:
                baseline = self.fetch_item(database, BASELINE_ID)
            except FileNotFoundError:
                return False
            if not allow_settled_bootstrap and baseline.status in SETTLED_EXPLORATION_STATUSES:
                return False
            has_other = (
                database.execute(
                    "SELECT 1 FROM explorations WHERE exploration_id != ? LIMIT 1",
                    (BASELINE_ID,),
                ).fetchone()
                is not None
            )
            if has_other:
                return False
            database.execute(
                "DELETE FROM explorations WHERE exploration_id = ?",
                (BASELINE_ID,),
            )
            removed_dir = self.item_directory(BASELINE_ID)
        with self.cache_lock:
            self.active_work_span_counts.pop(BASELINE_ID, None)
            self.closed_active_work_spans.pop(BASELINE_ID, None)
        if removed_dir is not None and removed_dir.is_dir():
            remove_directory_tree(removed_dir, ignore_errors=True)
        return True

    def invalidate_measurements(
        self,
        exploration_id: str,
        reason: str,
        *,
        conditions: Collection[str] | None = None,
        retire: bool = False,
        pending_analysis_summary: str | None = None,
        pending_reusable_contributions: Sequence[str] | None = None,
        checker_name: str | None = None,
        checker_model: str | None = None,
        checker_conclusion: str | None = None,
    ) -> builtins.list[str]:
        """Mark distorted `"valid"` or `"reference"` measurements on `exploration_id` as `"failed"`.

        When no `"valid"` or `"reference"` measurement remains on `exploration_id` across active or
        prior stages (or when the node is retired without a replacement `checker_conclusion`),
        archives unverified `analysis_summary`, `experiment_summary`, `reusable_contributions`,
        and prior promotional `checker_conclusion` into `record.md` and clears those fields
        atomically so both `Checker` and `Watchdog` invalidation paths leave identical failed-trace
        lineage without leaking invalidated performance claims into `exploration_map.md` or
        `report.md`.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> rewrite matching `"valid"`/`"reference"` rows to `status="failed", value=None`
                --> retire non-`#0` nodes when `retire=True` or when a `mature` node is left without valid metrics
                --> archive & clear unverified claims when zero `"valid"`/`"reference"` rows remain
                --> rewrite `experiment_report*.json` & sync `record.md`
                --> COMMIT --> fire `on_update`
        """
        clean_reason = " ".join(reason.split()).strip()
        if not clean_reason:
            raise ValueError("Measurement invalidation requires a non-empty reason.")
        target_conds = (
            {c.strip() for c in conditions if c and c.strip()} if conditions is not None else None
        )

        now = self.sample_elapsed_seconds()
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            (
                new_measurements,
                new_prior_evals,
                affected_conditions,
                active_changed,
                prior_changed,
            ) = downgrade_measurements_to_failed(
                item.measurements,
                item.prior_stage_evaluations,
                tag_prefix="invalidated",
                reason=clean_reason,
                target_conditions=target_conds,
            )
            removed_results = [
                rec
                for rec in item.experiment_results
                if target_conds is None or rec.label in target_conds
            ]
            remaining_results = [
                rec
                for rec in item.experiment_results
                if target_conds is not None and rec.label not in target_conds
            ]
            results_changed = bool(removed_results)
            for rec in removed_results:
                if rec.label not in affected_conditions:
                    affected_conditions.append(rec.label)

            has_remaining_active_valid = any(m.status == "valid" for m in new_measurements) or (
                not new_measurements
                and any(
                    not r.early_stopped and (not r.checks or all(r.checks.values()))
                    for r in remaining_results
                )
            )
            has_remaining_active_usable = any(
                m.status in ("valid", "reference") for m in new_measurements
            ) or bool(remaining_results)
            has_remaining_prior_usable = any(
                m.status in ("valid", "reference")
                for stage in new_prior_evals
                for m in stage.measurements
            )
            all_usable_gone = not has_remaining_active_usable and not has_remaining_prior_usable

            orig_analysis = (
                pending_analysis_summary
                if pending_analysis_summary is not None
                else (item.analysis_summary or "")
            ).strip()
            orig_causal = item.causal_notes.strip()
            orig_exp_summary = (item.experiment_summary or "").strip()
            orig_stop_reason = (item.branch_stop_reason or "").strip()
            orig_checker_conclusion = (item.checker_conclusion or "").strip()
            raw_contributions = (
                pending_reusable_contributions
                if pending_reusable_contributions is not None
                else item.reusable_contributions
            )
            orig_contributions = [
                " ".join(entry.split()) for entry in raw_contributions if str(entry).strip()
            ]
            needs_claim_scrub = all_usable_gone and bool(
                orig_analysis
                or orig_causal
                or orig_exp_summary
                or orig_contributions
                or orig_checker_conclusion
            )
            needs_status_or_checker = (
                (retire and exploration_id != BASELINE_ID)
                or checker_name is not None
                or checker_model is not None
                or checker_conclusion is not None
            )
            if (
                not active_changed
                and not prior_changed
                and not results_changed
                and not needs_claim_scrub
                and not needs_status_or_checker
            ):
                return []

            remaining_verified_fp = (
                item.verified_workspace_fingerprint if has_remaining_active_usable else None
            )
            new_status = item.status
            new_stop_reason = item.branch_stop_reason
            if exploration_id != BASELINE_ID:
                if retire:
                    new_status = "retired"
                    new_stop_reason = clean_reason
                elif item.status == "mature" and not has_remaining_active_valid:
                    new_status = "retired"
                    new_stop_reason = (
                        f"Demoted after all valid measurements were invalidated: {clean_reason}"
                    )
                elif all_usable_gone and new_status in SETTLED_EXPLORATION_STATUSES:
                    new_stop_reason = clean_reason

            new_analysis_summary = (
                orig_analysis or None
                if pending_analysis_summary is not None
                else item.analysis_summary
            )
            new_causal_notes = item.causal_notes
            new_experiment_summary = item.experiment_summary
            new_reusable_contributions = (
                orig_contributions
                if pending_reusable_contributions is not None
                else list(item.reusable_contributions)
            )
            if all_usable_gone:
                new_analysis_summary = None
                new_causal_notes = ""
                new_experiment_summary = None
                new_reusable_contributions = []
            elif new_status == "retired":
                new_reusable_contributions = []

            cleaned_checker_conclusion = (
                checker_conclusion.strip() if checker_conclusion is not None else ""
            )
            should_clear_checker_conclusion = (
                (all_usable_gone or new_status == "retired")
                and not cleaned_checker_conclusion
                and bool(orig_checker_conclusion)
            )
            if cleaned_checker_conclusion:
                new_checker_conclusion: str | None = cleaned_checker_conclusion
            elif all_usable_gone or new_status == "retired":
                new_checker_conclusion = None
            else:
                new_checker_conclusion = item.checker_conclusion

            if all_usable_gone or (not has_remaining_active_usable and not remaining_results):
                new_experiment_result: str | None = None
            elif results_changed:
                new_experiment_result = (
                    "\n\n".join(format_explorer_result_block(r) for r in remaining_results)
                    if remaining_results
                    else None
                )
            else:
                new_experiment_result = item.experiment_result

            candidate = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    "exploration_id": exploration_id,
                    "status": new_status,
                    "branch_stop_reason": new_stop_reason,
                    "measurements": new_measurements,
                    "prior_stage_evaluations": new_prior_evals,
                    "experiment_results": remaining_results,
                    "experiment_result": new_experiment_result,
                    "verified_workspace_fingerprint": remaining_verified_fp,
                    "analysis_summary": new_analysis_summary,
                    "causal_notes": new_causal_notes,
                    "experiment_summary": new_experiment_summary,
                    "reusable_contributions": new_reusable_contributions,
                    "checker_name": (
                        checker_name if checker_name is not None else item.checker_name
                    ),
                    "checker_model": (
                        checker_model if checker_model is not None else item.checker_model
                    ),
                    "checker_conclusion": new_checker_conclusion,
                },
                context={"from_storage": True},
            )
            is_prior_settled_reuse = (
                bool(item.reused_from) and item.status in SETTLED_EXPLORATION_STATUSES
            )
            timing_patches = self._settle_candidate_timing_and_spans(
                exploration_id,
                item=item,
                candidate=candidate,
                merged_changes={},
                now=now,
                is_prior_settled_reuse=is_prior_settled_reuse,
                measured_at_override=None,
                undo=undo,
            )
            updated = candidate.model_copy(update=timing_patches) if timing_patches else candidate
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            cond_clause = (
                f" ({', '.join(f'`{c}`' for c in affected_conditions)})"
                if affected_conditions
                else ""
            )
            note_sections = [
                f"Measurements invalidated to `failed`{cond_clause}: {clean_reason}",
            ]
            if removed_results:
                archived_blocks = [
                    f"- `[{safe.label}]`: "
                    + (
                        safe.summary
                        or ", ".join(f"{k}={v:g}" for k, v in safe.metrics.items())
                        or "recorded"
                    )
                    for rec in removed_results
                    for safe in (rec.for_viewer("explorer"),)
                ]
                note_sections.append(
                    "Invalidated experiment results:\n" + "\n".join(archived_blocks)
                )
            if all_usable_gone:
                if orig_analysis:
                    note_sections.append(f"Original analysis: {orig_analysis}")
                if orig_causal and orig_causal != orig_analysis:
                    note_sections.append(f"Original causal notes: {orig_causal}")
                if orig_exp_summary and orig_exp_summary != orig_analysis:
                    note_sections.append(f"Original experiment summary: {orig_exp_summary}")
                if orig_stop_reason and orig_stop_reason not in (
                    orig_analysis,
                    orig_exp_summary,
                    clean_reason,
                    new_stop_reason or "",
                ):
                    note_sections.append(f"Original stop note: {orig_stop_reason}")
            if (all_usable_gone or new_status == "retired") and orig_contributions:
                note_sections.append(
                    "Unverified contributions:\n" + "\n".join(f"- {c}" for c in orig_contributions)
                )
            if should_clear_checker_conclusion:
                note_sections.append(f"Original checker conclusion: {orig_checker_conclusion}")
        self._sync_node_record_file(
            exploration_id,
            fallback_before=item,
            extra_entry="\n\n".join(note_sections),
        )
        became_reclaimable = (
            updated.status in SETTLED_EXPLORATION_STATUSES
            and not updated.cleanup_pending
            and (item.status not in SETTLED_EXPLORATION_STATUSES or item.cleanup_pending)
        )
        if became_reclaimable and self.on_settled is not None:
            with logger.catch(message="Exploration settled but settlement notification failed"):
                self.on_settled()
        return affected_conditions

    def restore_node_snapshot(
        self,
        exploration_id: str,
        *,
        status: str,
        measurements: Sequence[Mapping[str, object]],
        experiment_results: Sequence[Mapping[str, object]] | None = None,
        experiment_result: str | None = None,
        analysis_summary: str | None = None,
        causal_notes: str | None = None,
        experiment_summary: str | None = None,
        reusable_contributions: Sequence[str] | None = None,
        prior_stage_evaluations: Sequence[Mapping[str, object]] | None = None,
        checker_conclusion: str | None = None,
        verified_workspace_fingerprint: str | None = None,
        branch_stop_reason: str | None = None,
        completed_at_seconds: float | None = None,
        reason: str = "Restored prior node state after invalidation reversal.",
    ) -> bool:
        """Atomically restore an invalidated node's status, measurements, metadata, and archived workspace."""
        clean_reason = " ".join(reason.split()).strip() or "Restored prior node state."
        restored_measurements = [ExperimentMetricResult.model_validate(m) for m in measurements]
        restored_results = (
            [
                ExperimentResultRecord.model_validate(r, context={"from_storage": True})
                for r in experiment_results
            ]
            if experiment_results is not None
            else None
        )
        restored_prior_stages = (
            [StageEvaluationRecord.model_validate(s) for s in prior_stage_evaluations]
            if prior_stage_evaluations is not None
            else None
        )
        with self.write_transaction() as (database, _undo):
            item = self.fetch_item(database, exploration_id)
            restored = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    "exploration_id": exploration_id,
                    "status": status,
                    "measurements": restored_measurements,
                    "prior_stage_evaluations": (
                        restored_prior_stages
                        if restored_prior_stages is not None
                        else item.prior_stage_evaluations
                    ),
                    "experiment_results": (
                        restored_results
                        if restored_results is not None
                        else item.experiment_results
                    ),
                    "experiment_result": (
                        experiment_result
                        if experiment_result is not None
                        else (
                            "\n\n".join(format_explorer_result_block(r) for r in restored_results)
                            if restored_results
                            else item.experiment_result
                        )
                    ),
                    "analysis_summary": (
                        analysis_summary if analysis_summary is not None else item.analysis_summary
                    ),
                    "causal_notes": (
                        causal_notes if causal_notes is not None else item.causal_notes
                    ),
                    "experiment_summary": (
                        experiment_summary
                        if experiment_summary is not None
                        else item.experiment_summary
                    ),
                    "reusable_contributions": (
                        []
                        if status in ("retired", "rejected")
                        else (
                            list(reusable_contributions)
                            if reusable_contributions is not None
                            else list(item.reusable_contributions)
                        )
                    ),
                    "checker_conclusion": (
                        checker_conclusion
                        if checker_conclusion is not None
                        else item.checker_conclusion
                    ),
                    "verified_workspace_fingerprint": (
                        verified_workspace_fingerprint
                        if verified_workspace_fingerprint is not None
                        else item.verified_workspace_fingerprint
                    ),
                    "branch_stop_reason": (
                        None if status in ("mature", "reference") else branch_stop_reason
                    ),
                    "completed_at_seconds": (
                        (
                            completed_at_seconds
                            if completed_at_seconds is not None
                            else item.completed_at_seconds
                        )
                        if status in SETTLED_EXPLORATION_STATUSES
                        else None
                    ),
                },
                context={"from_storage": True},
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(restored))
        self._sync_node_record_file(
            exploration_id,
            fallback_before=item,
            extra_entry=clean_reason,
        )
        restored_ws_raw = restored.code_workspace_path
        if restored_ws_raw and status != "retired" and not Path(restored_ws_raw).is_dir():
            patch_path = self.item_directory(exploration_id) / "workspace.patch"
            if patch_path.is_file():
                from forersi.workflow_runtimes.workspaces.reclamation import (
                    provision_workspace_from_parent,
                )

                with suppress(OSError, ValueError, RuntimeError):
                    provision_workspace_from_parent(
                        self,
                        exploration_id,
                        Path(restored_ws_raw),
                        overwrite_non_empty=False,
                    )
        return True

    def _settle_candidate_timing_and_spans(
        self,
        exploration_id: str,
        *,
        item: ExplorationItem,
        candidate: ExplorationItem,
        merged_changes: Mapping[str, object],
        now: float | None,
        is_prior_settled_reuse: bool,
        measured_at_override: object,
        undo: ExitStack,
    ) -> dict[str, object]:
        """Stamp `completed_at_seconds` and fold any open 1D active-work span when `candidate` settles."""
        if candidate.status not in SETTLED_EXPLORATION_STATUSES:
            return {}
        timing_patches: dict[str, object] = {}
        if (
            item.status not in SETTLED_EXPLORATION_STATUSES
            and "completed_at_seconds" not in merged_changes
            and not is_prior_settled_reuse
            and now is not None
        ):
            raw_meas = (
                measured_at_override
                if measured_at_override is not None
                else candidate.measured_at_seconds
            )
            meas_ref = float(raw_meas) if isinstance(raw_meas, int | float) else 0.0
            timing_patches["completed_at_seconds"] = round(
                max(now, meas_ref, candidate.started_at_seconds or 0.0), 3
            )
        with self.cache_lock:
            previous_span_count = self.active_work_span_counts.get(exploration_id, 0)
            previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            if candidate.active_work_started_at_seconds is not None:
                span_start = float(candidate.active_work_started_at_seconds)
                span_delta = 0.0
                if now is not None and math.isfinite(now):
                    end_val = round(max(span_start, now), 3)
                    span_delta, merged_intervals = claim_uncovered_active_work_window(
                        previous_intervals,
                        span_start,
                        end_val,
                    )
                    self.closed_active_work_spans[exploration_id] = merged_intervals
                if (
                    now is not None
                    and math.isfinite(now)
                    and "active_work_seconds" not in merged_changes
                ):
                    timing_patches["active_work_seconds"] = round(
                        float(candidate.active_work_seconds or 0.0) + span_delta, 3
                    )
                timing_patches["active_work_started_at_seconds"] = None
            self.active_work_span_counts.pop(exploration_id, None)

        def restore_settle_spans() -> None:
            with self.cache_lock:
                if previous_span_count > 0:
                    self.active_work_span_counts[exploration_id] = previous_span_count
                self.restore_closed_active_work_spans(exploration_id, previous_intervals)

        undo.callback(restore_settle_spans)
        return timing_patches

    # ------------------------------------------------------------------
    # 1D active-work span tracking and session progress mutations
    # ------------------------------------------------------------------

    def clear_open_active_work_spans(self) -> None:
        """Fold any open active-work spans from a prior process or pause into `active_work_seconds`."""
        if self.read_only:
            return
        with self.cache_lock:
            self.active_work_span_counts.clear()
            self.closed_active_work_spans.clear()
        if not any(item.active_work_started_at_seconds is not None for item in self.list()):
            return
        now = self.sample_elapsed_seconds()
        with self.write_transaction(notify=False) as (database, undo):
            open_rows = database.execute(
                "SELECT exploration_id FROM explorations "
                "WHERE active_work_started_at_seconds IS NOT NULL"
            ).fetchall()
            for row in open_rows:
                exploration_id = str(row["exploration_id"])
                item = self.fetch_item(database, exploration_id)
                span_start = item.active_work_started_at_seconds
                if span_start is None:
                    continue
                updates: dict[str, object] = {"active_work_started_at_seconds": None}
                if now is not None and math.isfinite(now):
                    end_cap = (
                        min(now, float(item.completed_at_seconds))
                        if exploration_id != BASELINE_ID
                        and item.status in SETTLED_EXPLORATION_STATUSES
                        and item.completed_at_seconds is not None
                        and float(item.completed_at_seconds) >= float(span_start)
                        else now
                    )
                    delta = max(0.0, end_cap - float(span_start))
                    updates["active_work_seconds"] = round(
                        float(item.active_work_seconds or 0.0) + delta, 3
                    )
                self.persist_active_work_updates(database, undo, exploration_id, item, updates)

    def begin_active_work_span(
        self,
        exploration_id: str | None,
        *,
        started_at_elapsed: float | None = None,
        allow_settled: bool = False,
    ) -> None:
        """Open or reference-count a 1D active-work span on `exploration_id` on the session clock."""
        if not exploration_id or self.read_only:
            return
        start_ts = (
            float(started_at_elapsed)
            if started_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        with self.cache_lock:
            previous_count = self.active_work_span_counts.get(exploration_id, 0)
            if previous_count > 0:
                self.active_work_span_counts[exploration_id] = previous_count + 1
        if previous_count > 0:
            if started_at_elapsed is not None and start_ts is not None and math.isfinite(start_ts):
                self.extend_active_work_span_start(
                    exploration_id,
                    start_ts,
                    allow_settled=allow_settled,
                )
            return
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if not allow_settled and item.status in SETTLED_EXPLORATION_STATUSES:
                return
            with self.cache_lock:
                live_count = self.active_work_span_counts.get(exploration_id, 0)
                previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
                self.active_work_span_counts[exploration_id] = live_count + 1

            def restore_begin_state() -> None:
                with self.cache_lock:
                    if live_count > 0:
                        self.active_work_span_counts[exploration_id] = live_count
                    else:
                        self.active_work_span_counts.pop(exploration_id, None)
                    self.restore_closed_active_work_spans(exploration_id, previous_intervals)

            undo.callback(restore_begin_state)
            if start_ts is not None and math.isfinite(start_ts):
                requested_start = round(max(0.0, start_ts), 3)
                if item.active_work_started_at_seconds is None:
                    overlap_end = latest_closed_overlap_end(previous_intervals, requested_start)
                    open_start = (
                        max(requested_start, overlap_end)
                        if overlap_end is not None
                        else requested_start
                    )
                    pre_credit = 0.0
                    if open_start > requested_start:
                        pre_credit, merged_intervals = claim_uncovered_active_work_window(
                            previous_intervals,
                            requested_start,
                            open_start,
                        )
                        with self.cache_lock:
                            self.closed_active_work_spans[exploration_id] = merged_intervals
                    updates: dict[str, object] = {"active_work_started_at_seconds": open_start}
                    if pre_credit > 0.0:
                        updates["active_work_seconds"] = round(
                            float(item.active_work_seconds or 0.0) + pre_credit, 3
                        )
                    if (backdated := self.backdated_started_at(item, requested_start)) is not None:
                        updates["started_at_seconds"] = backdated
                    self.persist_active_work_updates(
                        database,
                        undo,
                        exploration_id,
                        item,
                        updates,
                        sync_progress=pre_credit > 0.0,
                    )
                elif started_at_elapsed is not None and requested_start < float(
                    item.active_work_started_at_seconds
                ):
                    current_open = float(item.active_work_started_at_seconds)
                    overlap_end = latest_closed_overlap_end(
                        previous_intervals,
                        requested_start,
                        upper_bound=current_open,
                    )
                    new_open = min(
                        current_open,
                        max(requested_start, overlap_end)
                        if overlap_end is not None
                        else requested_start,
                    )
                    pre_credit = 0.0
                    if new_open > requested_start:
                        pre_credit, merged_intervals = claim_uncovered_active_work_window(
                            previous_intervals,
                            requested_start,
                            new_open,
                        )
                        with self.cache_lock:
                            self.closed_active_work_spans[exploration_id] = merged_intervals
                    updates = {"active_work_started_at_seconds": new_open}
                    if pre_credit > 0.0:
                        updates["active_work_seconds"] = round(
                            float(item.active_work_seconds or 0.0) + pre_credit, 3
                        )
                    if (backdated := self.backdated_started_at(item, requested_start)) is not None:
                        updates["started_at_seconds"] = backdated
                    self.persist_active_work_updates(
                        database,
                        undo,
                        exploration_id,
                        item,
                        updates,
                        sync_progress=pre_credit > 0.0,
                        require_open_span=True,
                    )

    def extend_active_work_span_start(
        self,
        exploration_id: str | None,
        started_at_elapsed: float,
        *,
        allow_settled: bool = False,
    ) -> None:
        """Widen an already-open 1D active-work span start backward to `started_at_elapsed`."""
        if not exploration_id or self.read_only or not math.isfinite(started_at_elapsed):
            return
        requested_start = round(max(0.0, float(started_at_elapsed)), 3)
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if (
                not allow_settled and item.status in SETTLED_EXPLORATION_STATUSES
            ) or item.active_work_started_at_seconds is None:
                return
            current_open = float(item.active_work_started_at_seconds)
            if requested_start >= current_open:
                return
            with self.cache_lock:
                previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            undo.callback(self.restore_closed_active_work_spans, exploration_id, previous_intervals)
            overlap_end = latest_closed_overlap_end(
                previous_intervals,
                requested_start,
                upper_bound=current_open,
            )
            new_open = min(
                current_open,
                max(requested_start, overlap_end) if overlap_end is not None else requested_start,
            )
            pre_credit = 0.0
            if new_open > requested_start:
                pre_credit, merged_intervals = claim_uncovered_active_work_window(
                    previous_intervals,
                    requested_start,
                    new_open,
                )
                with self.cache_lock:
                    self.closed_active_work_spans[exploration_id] = merged_intervals
            updates: dict[str, object] = {"active_work_started_at_seconds": new_open}
            if pre_credit > 0.0:
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + pre_credit, 3
                )
            if (backdated := self.backdated_started_at(item, requested_start)) is not None:
                updates["started_at_seconds"] = backdated
            self.persist_active_work_updates(
                database,
                undo,
                exploration_id,
                item,
                updates,
                sync_progress=pre_credit > 0.0,
                require_open_span=True,
            )

    def end_active_work_span(
        self,
        exploration_id: str | None,
        *,
        ended_at_elapsed: float | None = None,
    ) -> None:
        """Close one reference on `exploration_id`'s 1D active-work span; credit only on `1 -> 0`."""
        if not exploration_id or self.read_only:
            return
        with self.cache_lock:
            current_count = self.active_work_span_counts.get(exploration_id, 0)
            if current_count > 1:
                self.active_work_span_counts[exploration_id] = current_count - 1
                return
        end_ts = (
            float(ended_at_elapsed)
            if ended_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            with self.cache_lock:
                live_count = self.active_work_span_counts.get(exploration_id, 0)
                if live_count > 1:
                    self.active_work_span_counts[exploration_id] = live_count - 1
                    return
                previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
                self.active_work_span_counts.pop(exploration_id, None)

            def restore_span_state() -> None:
                with self.cache_lock:
                    if live_count > 0:
                        self.active_work_span_counts[exploration_id] = live_count
                    self.restore_closed_active_work_spans(exploration_id, previous_intervals)

            undo.callback(restore_span_state)
            item = self.fetch_item(database, exploration_id)
            span_start = item.active_work_started_at_seconds
            if span_start is None:
                return
            updates: dict[str, object] = {"active_work_started_at_seconds": None}
            if end_ts is not None and math.isfinite(end_ts):
                end_val = round(max(float(span_start), end_ts), 3)
                claimed, merged_intervals = claim_uncovered_active_work_window(
                    previous_intervals,
                    float(span_start),
                    end_val,
                )
                with self.cache_lock:
                    self.closed_active_work_spans[exploration_id] = merged_intervals
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + claimed, 3
                )
            self.persist_active_work_updates(database, undo, exploration_id, item, updates)

    def claim_active_work_segment(
        self,
        exploration_id: str,
        started_clock: float,
        ended_clock: float,
        *,
        max_seconds: float | None = None,
        earliest_started_at: float | None = None,
        notify: bool = False,
    ) -> float:
        """Claim uncovered 1D active-work seconds on `exploration_id` within `[started_clock, ended_clock]`."""
        if (
            not exploration_id
            or self.read_only
            or not math.isfinite(started_clock)
            or not math.isfinite(ended_clock)
        ):
            return 0.0
        segment_start = max(0.0, float(started_clock))
        segment_end = float(ended_clock)
        if segment_end <= segment_start:
            return 0.0
        with suppress(FileNotFoundError), self.write_transaction(notify=notify) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if exploration_id != BASELINE_ID and item.status in SETTLED_EXPLORATION_STATUSES:
                if (
                    item.completed_at_seconds is None
                    or float(item.completed_at_seconds) <= segment_start
                ):
                    return 0.0
                segment_end = min(segment_end, float(item.completed_at_seconds))
                if segment_end <= segment_start:
                    return 0.0
            with self.cache_lock:
                previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            effective_intervals = previous_intervals
            if item.active_work_started_at_seconds is not None:
                open_start = float(item.active_work_started_at_seconds)
                if open_start < segment_end:
                    effective_intervals = merge_closed_active_work_interval(
                        previous_intervals,
                        open_start,
                        segment_end,
                    )
            claimed, _ = claim_uncovered_active_work_window(
                effective_intervals,
                segment_start,
                segment_end,
                max_seconds=max_seconds,
            )
            if claimed <= 0.0:
                return 0.0
            closed_cap = (
                min(segment_end, float(item.active_work_started_at_seconds))
                if item.active_work_started_at_seconds is not None
                else segment_end
            )
            _, new_closed = claim_uncovered_active_work_window(
                previous_intervals,
                segment_start,
                closed_cap,
                max_seconds=claimed,
            )
            with self.cache_lock:
                self.closed_active_work_spans[exploration_id] = new_closed
            undo.callback(self.restore_closed_active_work_spans, exploration_id, previous_intervals)
            updates: dict[str, object] = {
                "active_work_seconds": round(float(item.active_work_seconds or 0.0) + claimed, 3)
            }
            backdate_ref = (
                float(earliest_started_at)
                if earliest_started_at is not None and math.isfinite(earliest_started_at)
                else segment_start
            )
            if (backdated := self.backdated_started_at(item, backdate_ref)) is not None:
                updates["started_at_seconds"] = backdated
            self.persist_active_work_updates(database, undo, exploration_id, item, updates)
            return claimed
        return 0.0

    def set_experiment_blocker(
        self,
        reason: str | None,
        blocked_items: Collection[str] = (),
    ) -> None:
        """Publish or clear a team-wide exploration/experiment blocker in `session_progress`."""
        if self.read_only:
            return
        normalized_reason = reason.strip() if reason and reason.strip() else None
        if normalized_reason is None and not self.database_path.is_file():
            return
        if not self.database_path.exists():
            self.directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
            self.initialize_schema()
        normalized_blocked = (
            tuple(sorted({eid.strip() for eid in blocked_items if eid and eid.strip()}))
            if normalized_reason is not None
            else ()
        )
        expected = (normalized_reason, normalized_blocked)
        if self.progress_field_unchanged("experiment_blocker", expected):
            return
        with self.write_transaction(
            notify=False,
            progress_field="experiment_blocker",
            progress_value=expected,
        ) as (database, _undo):
            database.execute(
                "UPDATE session_progress SET experiment_blocker = ?, blocked_experiments = ? WHERE id = 1",
                (normalized_reason, json.dumps(list(normalized_blocked))),
            )

    @staticmethod
    def backdated_started_at(
        item: ExplorationItem,
        candidate_start: float | None,
    ) -> float | None:
        """Return a clamped earlier `started_at_seconds` when `item` is eligible for backdating."""
        if (
            candidate_start is None
            or not math.isfinite(candidate_start)
            or (item.reused_from is not None and item.status in SETTLED_EXPLORATION_STATUSES)
            or item.started_at_seconds is None
        ):
            return None
        clamped = round(max(0.0, float(candidate_start)), 3)
        return clamped if clamped < float(item.started_at_seconds) else None

    def persist_active_work_updates(
        self,
        database: sqlite3.Connection,
        undo: ExitStack,
        exploration_id: str,
        item: ExplorationItem,
        updates: Mapping[str, object],
        *,
        sync_progress: bool = True,
        require_open_span: bool = False,
    ) -> None:
        """Write active-work timing fields onto `explorations`."""
        _ = undo, sync_progress
        updated = item.model_copy(update=dict(updates))
        where_clause = (
            "WHERE exploration_id = ? AND active_work_started_at_seconds IS NOT NULL"
            if require_open_span
            else "WHERE exploration_id = ?"
        )
        database.execute(
            f"UPDATE explorations SET "
            f"active_work_seconds = ?, active_work_started_at_seconds = ?, started_at_seconds = ? "
            f"{where_clause}",
            (
                updated.active_work_seconds,
                updated.active_work_started_at_seconds,
                updated.started_at_seconds,
                exploration_id,
            ),
        )

    def restore_closed_active_work_spans(
        self,
        exploration_id: str,
        previous_intervals: builtins.list[tuple[float, float]],
    ) -> None:
        """Restore `closed_active_work_spans[exploration_id]` when a SQLite transaction rolls back."""
        with self.cache_lock:
            if previous_intervals:
                self.closed_active_work_spans[exploration_id] = previous_intervals
            else:
                self.closed_active_work_spans.pop(exploration_id, None)

    def progress_field_unchanged(self, field_name: str, expected_value: object) -> bool:
        """Return True when `session_progress` already holds `expected_value` at the current commit token."""
        with self.cache_lock:
            cached = self.progress_field_cache.get(field_name)
            return (
                cached is not None
                and cached[0] == expected_value
                and cached[1] is not None
                and database_commit_token(self.database_path) == cached[1]
            )

    # ------------------------------------------------------------------
    # SQLite connections, write transactions, caching, and schema setup
    # ------------------------------------------------------------------

    @contextmanager
    def connection(self, *, check_same_thread: bool = True) -> Generator[sqlite3.Connection]:
        """Open a SQLite connection (`ro` for viewers, `rwc` for workflow writers) and close on exit."""
        uri = (
            read_only_sqlite_uri(self.database_path)
            if self.read_only
            else f"{self.database_path.resolve().as_uri()}?mode=rwc"
        )
        try:
            connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
                isolation_level=None,
                check_same_thread=check_same_thread,
            )
        except sqlite3.OperationalError as error:
            if self.read_only and not self.database_path.exists():
                raise FileNotFoundError(self.database_path) from error
            raise
        with closing(connection) as database:
            database.row_factory = sqlite3.Row
            busy_timeout_ms = int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)
            database.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
            if not self.read_only:
                with suppress(sqlite3.OperationalError):
                    database.execute("PRAGMA synchronous = NORMAL")
                database.execute("PRAGMA foreign_keys = ON")
            yield database

    @contextmanager
    def write_transaction(
        self,
        *,
        notify: bool = True,
        progress_field: Literal["experiment_blocker"] | None = None,
        progress_value: object = None,
    ) -> Generator[tuple[sqlite3.Connection, ExitStack]]:
        """Run a `BEGIN IMMEDIATE` transaction paired with an `ExitStack` that rolls back file edits on error."""
        if self.read_only:
            raise PermissionError("Cannot modify a read-only exploration pool.")
        post_token: DatabaseCommitToken | None = None
        external_write_seen = False
        with self.connection() as database, ExitStack() as undo:
            database.execute("BEGIN IMMEDIATE")
            pre_data_version: int | None = None
            if progress_field is not None:
                pre_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
            try:
                yield database, undo
                database.execute("COMMIT")
            except BaseException:
                if database.in_transaction:
                    with suppress(sqlite3.Error):
                        database.execute("ROLLBACK")
                raise
            undo.pop_all()
            if progress_field is not None:
                self._checkpoint_wal(database, prefer_truncate=True)
                post_token = database_commit_token(self.database_path)
                post_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
                external_write_seen = (
                    pre_data_version is None or post_data_version != pre_data_version
                )
            else:
                should_checkpoint = False
                prefer_truncate = False
                with self.cache_lock:
                    self._writes_since_checkpoint += 1
                    if self._writes_since_checkpoint >= _WAL_CHECKPOINT_INTERVAL:
                        self._writes_since_checkpoint = 0
                        should_checkpoint = True
                wal_path = self.database_path.with_name(f"{self.database_path.name}-wal")
                wal_bytes = 0
                with suppress(OSError):
                    wal_bytes = wal_path.stat().st_size
                if wal_bytes >= _WAL_TRUNCATE_THRESHOLD_BYTES:
                    should_checkpoint = True
                    prefer_truncate = notify
                    with self.cache_lock:
                        self._writes_since_checkpoint = 0
                if should_checkpoint:
                    self._checkpoint_wal(database, prefer_truncate=prefer_truncate)
        with self.cache_lock:
            # Always drop cached item snapshots on commit: a fresh SQLite connection's
            # `PRAGMA data_version` starts at 1 and cannot rule out an earlier external in-place
            # WAL write inside the same coarse `mtime_ns` tick as `cached_token`.
            self.cached_token = None
            self._cached_progress_token = None
            self.cached_catalog = None
            self.cached_catalog_landmarks = None
            if progress_field is not None and not external_write_seen and post_token is not None:
                self.progress_field_cache[progress_field] = (progress_value, post_token)
            else:
                self.progress_field_cache.clear()
        if notify and self.on_update is not None:
            # Error Kernel: a report hook runs after COMMIT and must never trigger caller rollback.
            with logger.catch(message="Exploration committed but update notification failed"):
                self.on_update()

    def _invalidate_snapshot_cache(self) -> None:
        """Drop in-memory snapshot caches so the next read queries SQLite directly."""
        with self.cache_lock:
            self.cached_token = None
            self._cached_progress_token = None
            self.cached_catalog = None
            self.cached_catalog_landmarks = None
            self.progress_field_cache.clear()

    def refresh_snapshot_cache(self, *, require_db: bool) -> tuple[ExplorationItem, ...]:
        """Refresh `cached_all_items` and `cached_items_by_id` when the SQLite/WAL commit token changes."""
        token = database_commit_token(self.database_path)
        if token is None and not self.database_path.exists():
            self._invalidate_snapshot_cache()
            self.cached_all_items = ()
            self.cached_items_by_id = {}
            self._cached_session_progress = SessionProgress()
            if require_db and self.read_only:
                raise FileNotFoundError(self.database_path)
            if not self.read_only:
                with self.connection() as database:
                    items = tuple(read_items(database, session_directory=self.directory.parent))
                self.cached_all_items = items
                self.cached_items_by_id = {
                    item.exploration_id: item for item in items if item.exploration_id is not None
                }
                self.cached_catalog = None
                self.cached_catalog_landmarks = None
                self.cached_token = database_commit_token(self.database_path)
                return self.cached_all_items
            return ()
        if (
            self.read_only
            and not require_db
            and token is not None
            and token.db_size == 0
            and token.wal_size == 0
        ):
            # Concurrent writer created a 0-byte `lineage.sqlite3` before committing `initialize_schema`.
            self._invalidate_snapshot_cache()
            self.cached_all_items = ()
            self.cached_items_by_id = {}
            self._cached_session_progress = SessionProgress()
            return ()
        if token is not None and token == self.cached_token:
            return self.cached_all_items
        with self.connection() as database:
            items = tuple(read_items(database, session_directory=self.directory.parent))
            post_token = database_commit_token(self.database_path)
        self.cached_all_items = items
        self.cached_items_by_id = {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        self.cached_catalog = None
        self.cached_catalog_landmarks = None
        self.cached_token = post_token if post_token == token else None
        return self.cached_all_items

    def fetch_item(self, database: sqlite3.Connection, exploration_id: str) -> ExplorationItem:
        """Decode one `ExplorationItem` inside `database`'s active transaction."""
        row = database.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?",
            (exploration_id,),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Exploration {exploration_id!r} not found in {self.directory}")
        return item_from_row(row, session_directory=self.directory.parent)

    def resolve_validated_parent_entries(
        self,
        database: sqlite3.Connection,
        *,
        exploration_id: str,
        previous_parents: builtins.list[str],
        updated_parents: builtins.list[str],
        parent_entries: Mapping[str, str] | None,
    ) -> dict[str, tuple[ExplorationItem, str]]:
        """Validate changed `parent_exploration_ids` and resolve ancestor rows for `parent_entries`."""
        if updated_parents != previous_parents:
            validate_parent_links(database, exploration_id, updated_parents)
        resolved: dict[str, tuple[ExplorationItem, str]] = {}
        if parent_entries:
            ancestors = ancestor_ids_for_parents(database, updated_parents)
            for parent_id, entry in parent_entries.items():
                if parent_id not in ancestors:
                    raise ValueError(
                        f"Exploration {parent_id!r} is not an ancestor of {exploration_id!r}."
                    )
                resolved[parent_id] = (self.fetch_item(database, parent_id), entry)
        return resolved

    def _checkpoint_wal(
        self,
        database: sqlite3.Connection,
        *,
        prefer_truncate: bool,
    ) -> None:
        """Bound `-wal` growth via non-blocking `PASSIVE` or brief-timeout `TRUNCATE` checkpoints."""
        if not prefer_truncate:
            with suppress(sqlite3.OperationalError):
                database.execute("PRAGMA wal_checkpoint(PASSIVE)")
            return
        try:
            database.execute(f"PRAGMA busy_timeout = {_WAL_CHECKPOINT_BUSY_TIMEOUT_MS}")
            row = database.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if row is not None and int(row[0]) != 0:
                database.execute("PRAGMA wal_checkpoint(PASSIVE)")
        except sqlite3.OperationalError:
            with suppress(sqlite3.OperationalError):
                database.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            with suppress(sqlite3.OperationalError):
                database.execute(f"PRAGMA busy_timeout = {int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)}")

    def _record_lock_for(self, exploration_id: str) -> threading.Lock:
        """Return the per-node in-process lock serializing `record.md` writes outside SQLite."""
        with self._record_locks_guard:
            lock = self._record_locks.get(exploration_id)
            if lock is None:
                lock = threading.Lock()
                self._record_locks[exploration_id] = lock
            return lock

    def _sync_node_record_file(
        self,
        exploration_id: str,
        *,
        fallback_before: ExplorationItem | None = None,
        extra_entry: str | None = None,
        only_if_exists: bool = False,
        create_dir: bool = False,
    ) -> None:
        """Serialize `<id>/record.md` updates per node, re-reading the latest committed SQLite row."""
        directory = self.item_directory(exploration_id)
        with self._record_lock_for(exploration_id), suppress(OSError, FileNotFoundError):
            latest_item = self.get(exploration_id, viewer="experimenter")
            if create_dir:
                directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, exist_ok=True)
            if not directory.is_dir():
                return
            with ExitStack() as fs_undo:
                sync_record_file(
                    directory,
                    fallback_before or latest_item,
                    latest_item,
                    fs_undo,
                    extra_entry=extra_entry,
                    only_if_exists=only_if_exists,
                )
                fs_undo.pop_all()

    def append_parent_followups(
        self,
        exploration_id: str,
        child_directory: Path,
        parents: Mapping[str, tuple[ExplorationItem, str]],
        undo: ExitStack | None = None,
    ) -> None:
        """Append attributed follow-up comparison notes onto ancestor `record.md` files under per-node locks."""
        _ = undo
        link = f"../{quote(child_directory.name)}/{EXPLORATION_RECORD_FILENAME}"
        for parent_id, (parent, entry) in parents.items():
            self._sync_node_record_file(
                parent_id,
                fallback_before=parent,
                extra_entry=f"### Follow-up from [exploration #{exploration_id}]({link})\n\n{entry}",
            )

    def initialize_schema(self) -> None:
        """Create SQLite tables, indexes, and missing `record.md` summaries on writable startup."""
        items_to_sync: builtins.list[tuple[str, ExplorationItem, Path]] = []
        with self.connection() as database:
            with suppress(sqlite3.OperationalError):
                database.execute("PRAGMA journal_mode=WAL")
            database.execute("BEGIN IMMEDIATE")
            try:
                database.execute(CREATE_EXPLORATIONS_TABLE_SQL)
                existing_cols = {
                    row["name"]
                    for row in database.execute("PRAGMA table_info(explorations)").fetchall()
                }
                added_active_work_col = "active_work_seconds" not in existing_cols
                for col_name, col_def in ADDITIVE_EXPLORATION_COLUMNS.items():
                    if col_name not in existing_cols:
                        database.execute(
                            f"ALTER TABLE explorations ADD COLUMN {col_name} {col_def}"
                        )
                if added_active_work_col:
                    now = self.sample_elapsed_seconds()
                    if now is not None:
                        database.execute(
                            "UPDATE explorations "
                            "SET active_work_seconds = ROUND(MAX(0.0, ? - started_at_seconds), 3) "
                            "WHERE active_work_seconds IS NULL "
                            "AND reused_from IS NULL "
                            "AND started_at_seconds IS NOT NULL "
                            "AND status NOT IN ('mature', 'reference', 'retired', 'rejected')",
                            (now,),
                        )
                validate_exploration_schema(database)
                database.execute(
                    """CREATE TABLE IF NOT EXISTS session_progress (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        active_explorers INTEGER,
                        explorer_quota NUMERIC,
                        experiment_blocker TEXT,
                        blocked_experiments TEXT NOT NULL DEFAULT '[]'
                    )"""
                )
                database.execute("INSERT OR IGNORE INTO session_progress (id) VALUES (1)")
                database.execute(
                    """CREATE INDEX IF NOT EXISTS numeric_exploration_ids ON explorations
                    (length(ltrim(exploration_id, '0')), ltrim(exploration_id, '0'))
                    WHERE exploration_id NOT GLOB '*[^0-9]*'"""
                )
                for row in database.execute("SELECT * FROM explorations"):
                    decoded_item = item_from_row(row, session_directory=self.directory.parent)
                    eid = str(row["exploration_id"])
                    item_dir = self.item_directory(eid)
                    items_to_sync.append((eid, decoded_item, item_dir))
                database.execute("COMMIT")
            except BaseException:
                if database.in_transaction:
                    with suppress(sqlite3.Error):
                        database.execute("ROLLBACK")
                raise

        # Sync record.md files strictly outside the SQLite write lock so disk I/O never stalls writers.
        for eid, decoded_item, item_dir in items_to_sync:
            rec_path = item_dir / EXPLORATION_RECORD_FILENAME
            if not rec_path.exists() or rec_path.stat().st_size == 0:
                with self._record_lock_for(eid), suppress(OSError):
                    item_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, exist_ok=True)
                    write_private_text(rec_path, record_markdown(decoded_item))
            elif item_dir.is_dir():
                self._sync_node_record_file(
                    eid,
                    fallback_before=decoded_item,
                    only_if_exists=True,
                )


def _clean_single_line_text(raw: str) -> str:
    """Normalize optional free-form text into a single printable line safe for `SingleLineText`."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+", " ", " ".join(raw.split())).strip()


def _stat_file_inode(path: Path) -> tuple[int, int] | None:
    """Return `(st_dev, st_ino)` for `path`, or `None` when absent."""
    try:
        stat_result = path.stat()
    except OSError:
        return None
    return (stat_result.st_dev, stat_result.st_ino)


def _database_file_identity(database_path: Path) -> _DatabaseFileIdentity:
    """Return `(db, -wal, -shm)` `(st_dev, st_ino)` identities without `mtime` or `size`."""
    return (
        _stat_file_inode(database_path),
        _stat_file_inode(database_path.with_name(f"{database_path.name}-wal")),
        _stat_file_inode(database_path.with_name(f"{database_path.name}-shm")),
    )
