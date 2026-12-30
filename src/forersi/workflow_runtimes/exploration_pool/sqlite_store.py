# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""SQLite schema specification, WAL commit tokens, row serialization, and transactional file helpers.

Owns the single canonical `explorations` table column specification (generating `CREATE TABLE`,
`INSERT`, and `UPDATE` statements without duplicated column lists), POSIX-lock-safe WAL
commit-token detection, recursive-CTE DAG cycle checks, and `ExitStack`-paired item file helpers.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Collection, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from stat import S_ISREG
from typing import NamedTuple

from pydantic import ValidationError

from forersi.sessions.location import rebase_workspace_path_string
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentMetricResult,
    StageEvaluationRecord,
)
from forersi.workflow_runtimes.exploration_pool.models import (
    EXPLORATION_RECORD_FILENAME,
    EXPLORATIONS_DIR_NAME,
    PROGRESS_FILENAME,
    ExplorationItem,
    exploration_item_directory,
)
from forersi.workflow_runtimes.exploration_pool.record_markdown import (
    MAX_STRUCTURED_RECORD_BYTES,
    clip_record_lines_bytes,
    parse_exploration_record,
    progress_markdown,
    record_markdown,
)

__all__ = [
    "ADDITIVE_EXPLORATION_COLUMNS",
    "CREATE_EXPLORATIONS_TABLE_SQL",
    "INSERT_EXPLORATION_SQL",
    "SQLITE_BUSY_TIMEOUT_SECONDS",
    "UPDATE_EXPLORATION_SQL",
    "DatabaseCommitToken",
    "allocate_item_workspace",
    "ancestor_ids_for_parents",
    "database_commit_token",
    "downgrade_measurements_to_failed",
    "initial_record_markdown",
    "item_from_row",
    "next_evaluation_step",
    "read_items",
    "read_only_sqlite_uri",
    "row_values",
    "sync_progress_file",
    "sync_rebased_exploration_files",
    "sync_record_file",
    "sync_report_json_measurements",
    "validate_exploration_schema",
    "validate_parent_links",
]

SQLITE_BUSY_TIMEOUT_SECONDS = 30.0

EXPLORATION_TABLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("exploration_id", "TEXT PRIMARY KEY NOT NULL"),
    ("task_revision_number", "INTEGER NOT NULL"),
    ("name", "TEXT NOT NULL"),
    ("description", "TEXT NOT NULL"),
    ("status", "TEXT NOT NULL"),
    ("parent_exploration_ids", "TEXT NOT NULL"),
    ("required_parent_exploration_id", "TEXT"),
    ("provisioned_from_parent_id", "TEXT"),
    ("code_workspace_path", "TEXT"),
    ("submitted_workspace_fingerprint", "TEXT"),
    ("verified_workspace_fingerprint", "TEXT"),
    ("experiment_spec", "TEXT"),
    ("experiment_result", "TEXT"),
    ("branch_stop_reason", "TEXT"),
    ("cleanup_pending", "INTEGER NOT NULL DEFAULT 0"),
    ("reused_from", "TEXT"),
    ("started_at_seconds", "REAL"),
    ("measured_at_seconds", "REAL"),
    ("completed_at_seconds", "REAL"),
    ("active_work_seconds", "REAL"),
    ("active_work_started_at_seconds", "REAL"),
    ("evaluation_step", "INTEGER"),
    ("prior_stage_evaluations", "TEXT NOT NULL DEFAULT '[]'"),
    ("prior_retry_evaluations", "TEXT NOT NULL DEFAULT '[]'"),
    ("experiment_commands", "TEXT NOT NULL DEFAULT '[]'"),
    ("expected_duration_seconds", "INTEGER"),
    ("estimated_seconds", "INTEGER"),
    ("experiment_duration_seconds", "INTEGER"),
    ("experiment_unit_seconds", "INTEGER"),
    ("execution_mode", "TEXT"),
    ("topology_key", "TEXT NOT NULL DEFAULT 'default'"),
    ("startup_load_seconds", "REAL"),
    ("active_eval_seconds", "REAL"),
    ("profile_paths", "TEXT NOT NULL DEFAULT '[]'"),
    ("required_units", "INTEGER NOT NULL DEFAULT 1"),
    ("target_metrics", "TEXT NOT NULL DEFAULT '[]'"),
    ("experiment_summary", "TEXT"),
    ("experiment_results", "TEXT NOT NULL DEFAULT '[]'"),
    ("measurements", "TEXT NOT NULL DEFAULT '[]'"),
    ("analysis_summary", "TEXT"),
    ("adopted_conditions", "TEXT NOT NULL DEFAULT '[]'"),
    ("workgroup_name", "TEXT"),
    ("explorer_name", "TEXT"),
    ("explorer_model", "TEXT"),
    ("checker_name", "TEXT"),
    ("checker_model", "TEXT"),
    ("experimenter_name", "TEXT"),
    ("experimenter_model", "TEXT"),
    ("workflow_source", "TEXT"),
    ("mechanism_family", "TEXT NOT NULL DEFAULT ''"),
    ("external_refs", "TEXT NOT NULL DEFAULT '[]'"),
    ("knowledge_refs", "TEXT NOT NULL DEFAULT '[]'"),
    ("probe_command", "TEXT NOT NULL DEFAULT ''"),
    ("probe_summary", "TEXT NOT NULL DEFAULT ''"),
    ("causal_notes", "TEXT NOT NULL DEFAULT ''"),
    ("reusable_contributions", "TEXT NOT NULL DEFAULT '[]'"),
)

ADDITIVE_EXPLORATION_COLUMNS: dict[str, str] = {
    "required_parent_exploration_id": "TEXT",
    "provisioned_from_parent_id": "TEXT",
    "explorer_model": "TEXT",
    "checker_model": "TEXT",
    "experimenter_model": "TEXT",
    "workflow_source": "TEXT",
    "experiment_unit_seconds": "INTEGER",
    "execution_mode": "TEXT",
    "topology_key": "TEXT NOT NULL DEFAULT 'default'",
    "startup_load_seconds": "REAL",
    "active_eval_seconds": "REAL",
    "profile_paths": "TEXT NOT NULL DEFAULT '[]'",
    "submitted_workspace_fingerprint": "TEXT",
    "verified_workspace_fingerprint": "TEXT",
    "active_work_seconds": "REAL",
    "active_work_started_at_seconds": "REAL",
    "mechanism_family": "TEXT NOT NULL DEFAULT ''",
    "external_refs": "TEXT NOT NULL DEFAULT '[]'",
    "knowledge_refs": "TEXT NOT NULL DEFAULT '[]'",
    "probe_command": "TEXT NOT NULL DEFAULT ''",
    "probe_summary": "TEXT NOT NULL DEFAULT ''",
    "causal_notes": "TEXT NOT NULL DEFAULT ''",
    "reusable_contributions": "TEXT NOT NULL DEFAULT '[]'",
    "prior_retry_evaluations": "TEXT NOT NULL DEFAULT '[]'",
    "expected_duration_seconds": "INTEGER",
    "experiment_results": "TEXT NOT NULL DEFAULT '[]'",
}

RETIRED_EXPLORATION_COLUMNS: frozenset[str] = frozenset(
    {
        "prior_stage_durations",
        "prior_stage_unit_durations",
    }
)

EXPLORATION_COLUMN_NAMES: tuple[str, ...] = tuple(name for name, _ in EXPLORATION_TABLE_COLUMNS)
EXPECTED_EXPLORATION_COLUMNS: frozenset[str] = frozenset(EXPLORATION_COLUMN_NAMES)

CREATE_EXPLORATIONS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS explorations (\n    "
    + ",\n    ".join(f"{name} {definition}" for name, definition in EXPLORATION_TABLE_COLUMNS)
    + "\n)"
)

INSERT_EXPLORATION_SQL = (
    "INSERT INTO explorations ("
    + ", ".join(EXPLORATION_COLUMN_NAMES)
    + ") VALUES ("
    + ", ".join(f":{name}" for name in EXPLORATION_COLUMN_NAMES)
    + ")"
)

UPDATE_EXPLORATION_SQL = (
    "UPDATE explorations SET "
    + ", ".join(f"{name}=:{name}" for name in EXPLORATION_COLUMN_NAMES if name != "exploration_id")
    + " WHERE exploration_id=:exploration_id"
)

JSON_SERIALIZED_COLUMNS: tuple[str, ...] = (
    "parent_exploration_ids",
    "experiment_commands",
    "profile_paths",
    "prior_stage_evaluations",
    "prior_retry_evaluations",
    "target_metrics",
    "experiment_results",
    "measurements",
    "adopted_conditions",
    "external_refs",
    "knowledge_refs",
    "reusable_contributions",
)

_ARCHIVED_ATTEMPT_FILE_RE = re.compile(r"^experiment_report\.attempt-(\d+)(?:-(\d+)s)?\.json$")


class DatabaseCommitToken(NamedTuple):
    """Stateless, POSIX-lock-safe change fingerprint for a SQLite WAL database."""

    db_dev: int
    db_ino: int
    db_size: int
    db_mtime_ns: int
    wal_ino: int
    wal_size: int
    wal_mtime_ns: int
    wal_header: bytes
    shm_ino: int
    shm_size: int


def database_commit_token(database_path: Path) -> DatabaseCommitToken | None:
    """Read a POSIX-lock-safe SQLite DB/WAL/SHM commit fingerprint without opening locked files.

    Called by `PoolChangeMonitor`, `ExplorationPool`, and `session_monitor` to detect external or
    in-process commits across Linux, macOS, and Windows.

    Invariant: on POSIX, calling `close()` on any file descriptor opened against `lineage.sqlite3`
    or `lineage.sqlite3-shm` immediately drops all `fcntl()` advisory locks (including SQLite's
    `WAL_DMS` and `WAL_READ_LOCK` locks) held by every open SQLite connection in the same process,
    allowing concurrent writers or `--ssh` mirrors to truncate `-shm` underneath active readers and
    trigger `SIGBUS` in `walFindFrame`. Inspect `lineage.sqlite3` and `-shm` strictly via `stat()`,
    reading only the 24-byte WAL header (`bytes[12:24]`) from `-wal` where SQLite holds no locks.

    Trade-off: because `lineage.sqlite3` and `-shm` are inspected via `stat()` only, two in-place
    post-checkpoint WAL writes within one coarse filesystem `mtime_ns` tick can share a token;
    long-lived watchers (`PoolChangeMonitor`) pair this token with `PRAGMA data_version` to catch
    same-tick in-place commits without leaking persistent SQLite handles onto stateless callers.
    """
    try:
        db_stat = database_path.stat()
    except OSError:
        return None
    wal_path = database_path.with_name(f"{database_path.name}-wal")
    wal_ino = 0
    wal_size = 0
    wal_mtime_ns = 0
    wal_header = b""
    try:
        wal_stat = wal_path.stat()
        # Only a `-wal` file with a complete 24-byte checkpoint/salt header can carry committed WAL
        # frames; normalize 0..23-byte files, concurrent truncations, and stat-vs-open inode swaps
        # to all-zero WAL/SHM fields so callers never observe a hybrid token.
        if wal_stat.st_size >= 24:
            with wal_path.open("rb") as wal_stream:
                open_stat = os.fstat(wal_stream.fileno())
                if (
                    open_stat.st_dev == wal_stat.st_dev
                    and open_stat.st_ino == wal_stat.st_ino
                    and open_stat.st_size >= 24
                ):
                    raw_header = wal_stream.read(24)
                    if len(raw_header) == 24:
                        wal_ino = open_stat.st_ino
                        wal_size = open_stat.st_size
                        wal_mtime_ns = open_stat.st_mtime_ns
                        wal_header = raw_header[12:24]
    except OSError:
        wal_ino = 0
        wal_size = 0
        wal_mtime_ns = 0
        wal_header = b""
    shm_path = database_path.with_name(f"{database_path.name}-shm")
    shm_ino = 0
    shm_size = 0
    if wal_size > 0:
        try:
            shm_stat = shm_path.stat()
            shm_ino = shm_stat.st_ino
            shm_size = shm_stat.st_size
        except OSError:
            shm_ino = 0
            shm_size = 0
    return DatabaseCommitToken(
        db_dev=db_stat.st_dev,
        db_ino=db_stat.st_ino,
        db_size=db_stat.st_size,
        db_mtime_ns=db_stat.st_mtime_ns,
        wal_ino=wal_ino,
        wal_size=wal_size,
        wal_mtime_ns=wal_mtime_ns,
        wal_header=wal_header,
        shm_ino=shm_ino,
        shm_size=shm_size,
    )


def read_only_sqlite_uri(database_path: Path, *, zero_touch: bool = False) -> str:
    """Build a read-only SQLite file URI, falling back to `immutable=1` on unwriteable WAL dirs.

    Pass `zero_touch=True` for one-shot inspections (such as `forersi check --reference`) that must
    never materialize `-wal`/`-shm` sidecar files in a cleanly checkpointed directory.
    """
    base_uri = database_path.resolve().as_uri()
    shm_path = database_path.with_name(f"{database_path.name}-shm")
    wal_path = database_path.with_name(f"{database_path.name}-wal")
    has_live_wal = False
    with suppress(OSError):
        has_live_wal = wal_path.is_file() and wal_path.stat().st_size > 0
    if zero_touch and not has_live_wal and not shm_path.is_file():
        return f"{base_uri}?mode=ro&immutable=1"
    can_open_wal_shm = os.access(database_path.parent, os.W_OK) or (
        shm_path.is_file() and os.access(shm_path, os.W_OK)
    )
    return (
        f"{base_uri}?mode=ro"
        if (can_open_wal_shm or has_live_wal)
        else f"{base_uri}?mode=ro&immutable=1"
    )


def validate_exploration_schema(database: sqlite3.Connection) -> None:
    """Verify that the `explorations` SQLite table matches `EXPECTED_EXPLORATION_COLUMNS`."""
    columns = {
        row["name"] for row in database.execute("PRAGMA table_info(explorations)").fetchall()
    }
    required_columns = EXPECTED_EXPLORATION_COLUMNS - frozenset(ADDITIVE_EXPLORATION_COLUMNS)
    allowed_columns = EXPECTED_EXPLORATION_COLUMNS | RETIRED_EXPLORATION_COLUMNS
    if not required_columns.issubset(columns) or not columns.issubset(allowed_columns):
        raise ValueError("ExplorationPool 'explorations' table uses an incompatible schema.")


def ancestor_ids_for_parents(database: sqlite3.Connection, parents: Sequence[str]) -> set[str]:
    """Return all direct and transitive ancestor IDs reachable from `parents`."""
    if not parents:
        return set()
    rows = database.execute(
        """WITH RECURSIVE ancestors(id) AS (
               SELECT value FROM json_each(:parents)
               UNION
               SELECT parent.value FROM ancestors
               JOIN explorations AS item ON item.exploration_id = ancestors.id
               CROSS JOIN json_each(item.parent_exploration_ids) AS parent
           )
           SELECT id FROM ancestors""",
        {"parents": json.dumps(list(parents))},
    ).fetchall()
    return {row["id"] for row in rows}


def validate_parent_links(
    database: sqlite3.Connection,
    exploration_id: str,
    parents: list[str],
) -> None:
    """Verify via recursive CTE that linking `exploration_id` under `parents` introduces no cycle.

    Called inside `ExplorationPool.add` and `ExplorationPool.update` write transactions;
    external parent IDs absent from the table are treated as leaf ancestors.
    """
    if exploration_id in ancestor_ids_for_parents(database, parents):
        raise ValueError(f"Exploration {exploration_id!r} cannot be its own ancestor.")


def next_evaluation_step(database: sqlite3.Connection) -> int:
    """Allocate the next 1-based monotonic evaluation step across active and archived stages."""
    max_step = 0
    for row in database.execute(
        "SELECT evaluation_step, prior_stage_evaluations FROM explorations"
    ):
        step = row["evaluation_step"]
        if isinstance(step, int) and step > max_step:
            max_step = step
        raw_prior = row["prior_stage_evaluations"]
        if raw_prior:
            with suppress(ValueError, TypeError):
                for entry in json.loads(raw_prior):
                    if isinstance(entry, dict):
                        pstep = entry.get("evaluation_step")
                        if isinstance(pstep, int) and pstep > max_step:
                            max_step = pstep
    return max_step + 1


def row_values(item: ExplorationItem) -> dict[str, object]:
    """Serialize one validated `ExplorationItem` into SQLite named-parameter bindings."""
    return {
        "exploration_id": item.exploration_id,
        "task_revision_number": item.task_revision_number,
        "name": item.name,
        "description": item.description,
        "status": item.status,
        "branch_stop_reason": item.branch_stop_reason,
        "cleanup_pending": item.cleanup_pending,
        "reused_from": item.reused_from,
        "started_at_seconds": item.started_at_seconds,
        "measured_at_seconds": item.measured_at_seconds,
        "completed_at_seconds": item.completed_at_seconds,
        "active_work_seconds": item.active_work_seconds,
        "active_work_started_at_seconds": item.active_work_started_at_seconds,
        "evaluation_step": item.evaluation_step,
        "prior_stage_evaluations": json.dumps(
            [stage.model_dump(mode="json") for stage in item.prior_stage_evaluations],
            ensure_ascii=False,
        ),
        "prior_retry_evaluations": json.dumps(
            [retry.model_dump(mode="json") for retry in item.prior_retry_evaluations],
            ensure_ascii=False,
        ),
        "parent_exploration_ids": json.dumps(item.parent_exploration_ids, ensure_ascii=False),
        "required_parent_exploration_id": item.required_parent_exploration_id,
        "provisioned_from_parent_id": item.provisioned_from_parent_id,
        "code_workspace_path": item.code_workspace_path,
        "submitted_workspace_fingerprint": item.submitted_workspace_fingerprint,
        "verified_workspace_fingerprint": item.verified_workspace_fingerprint,
        "experiment_spec": item.experiment_spec,
        "experiment_commands": json.dumps(item.experiment_commands, ensure_ascii=False),
        "expected_duration_seconds": item.expected_duration_seconds,
        "estimated_seconds": item.estimated_seconds,
        "experiment_duration_seconds": item.experiment_duration_seconds,
        "experiment_unit_seconds": item.experiment_unit_seconds,
        "execution_mode": item.execution_mode,
        "topology_key": item.topology_key or "default",
        "startup_load_seconds": item.startup_load_seconds,
        "active_eval_seconds": item.active_eval_seconds,
        "profile_paths": json.dumps(item.profile_paths, ensure_ascii=False),
        "required_units": item.required_units,
        "target_metrics": json.dumps(
            [target.model_dump(mode="json") for target in item.target_metrics],
            ensure_ascii=False,
        ),
        "experiment_result": item.experiment_result,
        "experiment_summary": item.experiment_summary,
        "experiment_results": json.dumps(
            [record.model_dump(mode="json") for record in item.experiment_results],
            ensure_ascii=False,
        ),
        "measurements": json.dumps(
            [measurement.model_dump(mode="json") for measurement in item.measurements],
            ensure_ascii=False,
        ),
        "analysis_summary": item.analysis_summary,
        "adopted_conditions": json.dumps(item.adopted_conditions, ensure_ascii=False),
        "workgroup_name": item.workgroup_name,
        "explorer_name": item.explorer_name,
        "explorer_model": item.explorer_model,
        "checker_name": item.checker_name,
        "checker_model": item.checker_model,
        "experimenter_name": item.experimenter_name,
        "experimenter_model": item.experimenter_model,
        "workflow_source": item.workflow_source,
        "mechanism_family": item.mechanism_family,
        "external_refs": json.dumps(item.external_refs, ensure_ascii=False),
        "knowledge_refs": json.dumps(item.knowledge_refs, ensure_ascii=False),
        "probe_command": item.probe_command,
        "probe_summary": item.probe_summary,
        "causal_notes": item.causal_notes,
        "reusable_contributions": json.dumps(item.reusable_contributions, ensure_ascii=False),
    }


def item_from_row(
    row: sqlite3.Row,
    *,
    session_directory: Path | None = None,
) -> ExplorationItem:
    """Deserialize a SQLite `explorations` row into an `ExplorationItem`."""
    fields = dict(row)
    for retired_column in RETIRED_EXPLORATION_COLUMNS:
        fields.pop(retired_column, None)
    for key in JSON_SERIALIZED_COLUMNS:
        if fields.get(key) is not None:
            fields[key] = json.loads(fields[key])
    if fields.get("mechanism_family") is None:
        fields["mechanism_family"] = ""
    if fields.get("external_refs") is None:
        fields["external_refs"] = []
    if fields.get("knowledge_refs") is None:
        fields["knowledge_refs"] = []
    if fields.get("probe_command") is None:
        fields["probe_command"] = ""
    if fields.get("probe_summary") is None:
        fields["probe_summary"] = ""
    if fields.get("causal_notes") is None:
        fields["causal_notes"] = ""
    if fields.get("profile_paths") is None:
        fields["profile_paths"] = []
    if fields.get("reusable_contributions") is None:
        fields["reusable_contributions"] = []
    if fields.get("prior_retry_evaluations") is None:
        fields["prior_retry_evaluations"] = []
    if fields.get("experiment_results") is None:
        fields["experiment_results"] = []
    if "cleanup_pending" in fields:
        fields["cleanup_pending"] = bool(fields["cleanup_pending"])
    if fields.get("required_units") is None:
        fields["required_units"] = 1
    if (
        not fields["prior_retry_evaluations"]
        and session_directory is not None
        and fields.get("exploration_id") is not None
        and isinstance(fields.get("name"), str)
    ):
        fields["prior_retry_evaluations"] = _backfill_legacy_retry_evaluations(
            session_directory,
            exploration_id=str(fields["exploration_id"]),
            name=fields["name"],
            required_units=max(1, int(fields["required_units"])),
        )
    if fields.get("execution_mode") not in (None, "hot_reload", "warm_reuse", "cold_start"):
        fields["execution_mode"] = None
    raw_topo = str(fields.get("topology_key") or "").strip()
    fields["topology_key"] = raw_topo or "default"
    raw_exp_dur = fields.get("expected_duration_seconds")
    if raw_exp_dur is not None:
        try:
            ival = int(raw_exp_dur)
            fields["expected_duration_seconds"] = ival if ival > 0 else None
        except (TypeError, ValueError):
            fields["expected_duration_seconds"] = None
    for sec_key in ("startup_load_seconds", "active_eval_seconds"):
        raw_sec = fields.get(sec_key)
        if raw_sec is not None:
            try:
                fval = float(raw_sec)
                fields[sec_key] = fval if fval >= 0.0 else None
            except (TypeError, ValueError):
                fields[sec_key] = None
    if session_directory is not None and isinstance(fields.get("code_workspace_path"), str):
        raw_exploration_id = fields.get("exploration_id")
        fields["code_workspace_path"] = rebase_workspace_path_string(
            fields["code_workspace_path"],
            session_directory,
            exploration_id=str(raw_exploration_id) if raw_exploration_id is not None else None,
        )
    return ExplorationItem.model_validate(fields, context={"from_storage": True})


def _backfill_legacy_retry_evaluations(
    session_directory: Path,
    *,
    exploration_id: str,
    name: str,
    required_units: int,
) -> list[dict[str, object]]:
    """Hydrate `prior_retry_evaluations` from legacy `experiment_report.attempt-*.json` files."""
    item_dir = exploration_item_directory(
        session_directory / EXPLORATIONS_DIR_NAME,
        exploration_id,
        name,
    )
    if not item_dir.is_dir():
        return []
    try:
        attempt_files = sorted(item_dir.glob("experiment_report.attempt-*.json"))
    except OSError:
        return []
    records: list[dict[str, object]] = []
    for idx, report_path in enumerate(attempt_files, start=1):
        match = _ARCHIVED_ATTEMPT_FILE_RE.match(report_path.name)
        attempt_num = int(match.group(1)) if match is not None else idx
        dur_secs = int(match.group(2)) if (match is not None and match.group(2) is not None) else 0
        meas_at: float | None = None
        if dur_secs <= 0:
            with suppress(OSError, ValueError, TypeError):
                payload = json.loads(report_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    raw_direct = payload.get("experiment_duration_seconds") or payload.get(
                        "duration_seconds"
                    )
                    if (
                        isinstance(raw_direct, int | float)
                        and not isinstance(raw_direct, bool)
                        and float(raw_direct) > 0.0
                    ):
                        dur_secs = max(1, round(float(raw_direct)))
                    if dur_secs <= 0:
                        load_s = payload.get("startup_load_seconds")
                        act_s = payload.get("active_eval_seconds")
                        span = (
                            float(load_s)
                            if isinstance(load_s, int | float) and not isinstance(load_s, bool)
                            else 0.0
                        ) + (
                            float(act_s)
                            if isinstance(act_s, int | float) and not isinstance(act_s, bool)
                            else 0.0
                        )
                        if span > 0.0:
                            dur_secs = max(1, round(span))
                    raw_mat = payload.get("measured_at_seconds")
                    if (
                        isinstance(raw_mat, int | float)
                        and not isinstance(raw_mat, bool)
                        and float(raw_mat) >= 0.0
                    ):
                        meas_at = float(raw_mat)
        if dur_secs > 0 or meas_at is not None:
            records.append(
                {
                    "attempt": max(1, attempt_num),
                    "duration_seconds": max(0, dur_secs),
                    "unit_seconds": max(0, dur_secs) * required_units if dur_secs > 0 else None,
                    "measured_at_seconds": meas_at,
                }
            )
    return records


def read_items(
    database: sqlite3.Connection,
    task_revision_number: int | None = None,
    *,
    session_directory: Path | None = None,
) -> list[ExplorationItem]:
    """Query exploration items in numeric-then-lexical ID order within `database`'s snapshot."""
    query = "SELECT * FROM explorations"
    parameters = () if task_revision_number is None else (task_revision_number,)
    if parameters:
        query += " WHERE task_revision_number = ?"
    query += """ ORDER BY exploration_id GLOB '*[^0-9]*',
        CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN length(ltrim(exploration_id, '0')) END,
        CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN ltrim(exploration_id, '0') END, exploration_id"""
    return [
        item_from_row(row, session_directory=session_directory)
        for row in database.execute(query, parameters)
    ]


def require_record_file(path: Path) -> None:
    """Ensure `path` is an existing regular file with no symlink hops along its path."""
    path = path.absolute()
    if path.resolve(strict=True) != path or not S_ISREG(path.stat().st_mode):
        raise OSError(
            f"Expected a regular file at the assigned path, not a link or directory: {path}"
        )


def allocate_item_workspace(workspace_root: Path, directory_name: str, undo: ExitStack) -> Path:
    """Create `<workspace_root>/<directory_name>` matching an item's `explorations/` directory."""
    root = workspace_root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    candidate = root / directory_name
    suffix = 2
    while candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        candidate = root / f"{directory_name}--{suffix}"
        suffix += 1
    created = not candidate.exists()
    candidate.mkdir(mode=0o755, parents=True, exist_ok=True)
    if created:
        undo.callback(candidate.rmdir)
    return candidate.resolve()


def _normalize_supplemental_entry(item: ExplorationItem, raw_entry: str | None) -> str:
    """Strip outer whitespace/bold and drop `raw_entry` when it merely repeats `record_markdown(item)`."""
    if not raw_entry or not raw_entry.strip():
        return ""
    cleaned = raw_entry.replace("**", "").strip()
    base = record_markdown(item).strip()
    if cleaned == base:
        return ""
    non_heading_lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not non_heading_lines:
        return ""
    collapsed_body = " ".join(" ".join(non_heading_lines).split())
    collapsed_desc = " ".join(item.description.replace("**", "").split())
    return "" if collapsed_body == collapsed_desc else cleaned


def _compose_structured_record_text(item: ExplorationItem, supplement: str) -> str:
    """Combine `record_markdown(item)` and optional `supplement` within `MAX_STRUCTURED_RECORD_BYTES`."""
    clean_supplement = supplement.replace("**", "").strip()
    base = record_markdown(item).rstrip("\n")
    if not clean_supplement:
        return f"{base}\n"
    combined = f"{base}\n\n---\n\n{clean_supplement}\n"
    if len(combined.encode("utf-8")) <= MAX_STRUCTURED_RECORD_BYTES:
        return combined
    clipped_supplement = clip_record_lines_bytes(
        f"{clean_supplement}\n",
        max_bytes=760,
    ).rstrip("\n")
    supp_overhead = len(f"\n\n---\n\n{clipped_supplement}\n".encode())
    shrunk_base = record_markdown(
        item,
        max_bytes=max(1200, MAX_STRUCTURED_RECORD_BYTES - supp_overhead),
    ).rstrip("\n")
    return clip_record_lines_bytes(
        f"{shrunk_base}\n\n---\n\n{clipped_supplement}\n",
        max_bytes=MAX_STRUCTURED_RECORD_BYTES,
    )


def initial_record_markdown(item: ExplorationItem, *, extra_entry: str = "") -> str:
    """Render initial `<directory>/record.md` combining deterministic `record_markdown` and notes."""
    supplement = _normalize_supplemental_entry(item, extra_entry)
    return _compose_structured_record_text(item, supplement)


def sync_record_file(
    directory: Path,
    before_item: ExplorationItem,
    after_item: ExplorationItem,
    undo: ExitStack,
    *,
    extra_entry: str | None = None,
    only_if_exists: bool = False,
) -> None:
    """Refresh `<directory>/record.md` deterministically from `after_item` while preserving notes.

    Preserves any supplemental provenance, invalidation, or child follow-up notes appended below
    `---` within `MAX_STRUCTURED_RECORD_BYTES`, leaves pre-existing legacy hand-written `record.md`
    files intact on resumed sessions, and restores prior file contents on SQLite transaction rollback.
    """
    record_path = directory / EXPLORATION_RECORD_FILENAME
    file_existed = record_path.is_file()
    if only_if_exists and not file_existed:
        return
    if file_existed:
        require_record_file(record_path)
        before_text = record_path.read_text(encoding="utf-8", errors="replace")
    else:
        before_text = ""

    parsed_before = parse_exploration_record(before_text, before_item)
    new_supplement = _normalize_supplemental_entry(after_item, extra_entry)
    if parsed_before.is_structured:
        parts: list[str] = []
        if parsed_before.supplement:
            parts.append(parsed_before.supplement)
        if new_supplement and new_supplement not in parsed_before.supplement:
            parts.append(new_supplement)
        after_text = _compose_structured_record_text(after_item, "\n\n".join(parts))
    else:
        raw_extra = (extra_entry or "").strip()
        after_text = (
            f"{before_text.rstrip()}\n\n{raw_extra}\n"
            if raw_extra and raw_extra not in before_text
            else before_text
        )

    if after_text != before_text:
        write_private_text(record_path, after_text)
        if file_existed:
            undo.callback(write_private_text, record_path, before_text)
        else:
            undo.callback(record_path.unlink)


def sync_rebased_exploration_files(
    session_directory: Path,
    database: sqlite3.Connection,
    exploration_ids: Sequence[str],
) -> None:
    """Refresh on-disk `progress.md` and structured `record.md` files after SQLite path rebasing.

    Called by `session_portability.rebase_lineage_workspaces` after committing relocated
    `code_workspace_path` or `workflow_source` updates in `lineage.sqlite3`. Re-renders structured
    `record.md` headers (preserving any `---` supplement notes) and `progress.md` summaries so disk
    artifacts match SQLite immediately, while leaving legacy hand-written `record.md` prose intact.
    """
    unique_ids = tuple(dict.fromkeys(eid for eid in exploration_ids if eid))
    if not unique_ids:
        return
    session_root = session_directory.resolve()
    explorations_dir = session_root / EXPLORATIONS_DIR_NAME
    if not explorations_dir.is_dir():
        return
    placeholders = ", ".join("?" for _ in unique_ids)
    previous_factory = database.row_factory
    database.row_factory = sqlite3.Row
    try:
        rows = database.execute(
            f"SELECT * FROM explorations WHERE exploration_id IN ({placeholders})",
            unique_ids,
        ).fetchall()
    finally:
        database.row_factory = previous_factory

    for row in rows:
        with suppress(ValidationError, ValueError, KeyError, TypeError, OSError):
            rebased_item = item_from_row(row, session_directory=session_root)
            if rebased_item.exploration_id is None:
                continue
            item_dir = exploration_item_directory(
                explorations_dir,
                rebased_item.exploration_id,
                rebased_item.name,
            )
            if not item_dir.is_dir():
                continue
            progress_path = item_dir / PROGRESS_FILENAME
            if progress_path.is_file():
                rendered_progress = progress_markdown(rebased_item)
                if progress_path.read_text(encoding="utf-8", errors="replace") != rendered_progress:
                    write_private_text(progress_path, rendered_progress)
            with ExitStack() as undo:
                sync_record_file(
                    item_dir,
                    rebased_item,
                    rebased_item,
                    undo,
                    only_if_exists=True,
                )
                undo.pop_all()


def sync_progress_file(
    directory: Path,
    before_item: ExplorationItem,
    after_item: ExplorationItem,
    undo: ExitStack,
    *,
    only_if_exists: bool = False,
) -> None:
    """Rewrite `<directory>/progress.md` when `after_item` changes its rendered Markdown summary."""
    progress_path = directory / PROGRESS_FILENAME
    if only_if_exists and not progress_path.is_file():
        return
    before_text = progress_markdown(before_item)
    after_text = progress_markdown(after_item)
    if before_text != after_text:
        write_private_text(progress_path, after_text)
        undo.callback(write_private_text, progress_path, before_text)


def downgrade_measurements_to_failed(
    measurements: Sequence[ExperimentMetricResult],
    prior_stage_evaluations: Sequence[StageEvaluationRecord],
    *,
    tag_prefix: str,
    reason: str,
    target_conditions: Collection[str] | None = None,
) -> tuple[
    list[ExperimentMetricResult],
    list[StageEvaluationRecord],
    list[str],
    bool,
    bool,
]:
    """Downgrade matching `valid`/`reference` measurements to `failed` across active and prior stages."""
    affected_conditions: list[str] = []

    def rewrite_rows(
        rows: Sequence[ExperimentMetricResult],
    ) -> tuple[list[ExperimentMetricResult], bool]:
        changed = False
        rewritten: list[ExperimentMetricResult] = []
        for row in rows:
            if row.status in ("valid", "reference") and (
                target_conditions is None or row.condition in target_conditions
            ):
                changed = True
                if row.condition not in affected_conditions:
                    affected_conditions.append(row.condition)
                prior_val = (
                    f"{row.value} {row.unit}".strip() if row.value is not None else row.status
                )
                tag = f"[{tag_prefix} {row.status} ({prior_val}): {reason}]"
                evidence = row.evidence or ""
                updated_evidence = evidence if tag in evidence else f"{evidence} {tag}".strip()
                rewritten.append(
                    row.model_copy(
                        update={
                            "status": "failed",
                            "value": None,
                            "evidence": updated_evidence,
                        }
                    )
                )
            else:
                rewritten.append(row)
        return rewritten, changed

    new_measurements, active_changed = rewrite_rows(measurements)
    new_prior_evals: list[StageEvaluationRecord] = []
    prior_changed = False
    for stage_record in prior_stage_evaluations:
        stage_rows, stage_modified = rewrite_rows(stage_record.measurements)
        if stage_modified:
            prior_changed = True
            new_prior_evals.append(stage_record.model_copy(update={"measurements": stage_rows}))
        else:
            new_prior_evals.append(stage_record)
    return new_measurements, new_prior_evals, affected_conditions, active_changed, prior_changed


def sync_report_json_measurements(
    directory: Path,
    new_measurements: Sequence[ExperimentMetricResult],
    new_prior_evals: Sequence[StageEvaluationRecord],
    *,
    active_changed: bool,
    prior_changed: bool,
    undo: ExitStack,
) -> None:
    """Synchronize downgraded `measurements` into `experiment_report.json` and `stage-*.json` files."""

    def rewrite_json_file(json_path: Path, rows: Sequence[ExperimentMetricResult]) -> None:
        if not json_path.is_file():
            return
        with suppress(OSError, ValueError):
            before_json = json_path.read_text(encoding="utf-8")
            parsed = json.loads(before_json)
            if isinstance(parsed, dict):
                parsed["measurements"] = [metric.model_dump(mode="json") for metric in rows]
                after_json = json.dumps(parsed, indent=2, ensure_ascii=False) + "\n"
                if after_json != before_json:
                    write_private_text(json_path, after_json)
                    undo.callback(write_private_text, json_path, before_json)

    if active_changed:
        rewrite_json_file(directory / EXPERIMENT_REPORT_FILENAME, new_measurements)
    if prior_changed:
        for stage_record in new_prior_evals:
            for stage_file in sorted(
                directory.glob(f"experiment_report.stage-{stage_record.stage}-*.json")
            ):
                rewrite_json_file(stage_file, stage_record.measurements)
