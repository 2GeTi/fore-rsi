# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Store the exploration graph in SQLite and publish each item's progress beside its working notes."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from os.path import samestat
from pathlib import Path
from textwrap import indent
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.experiment_report import ExperimentMetricResult
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

EXPLORATION_RECORD_FILENAME = "exploration_record.md"
PROGRESS_FILENAME = "progress.md"

ExplorationItemStatus = Literal[
    "pending_confirmation",
    "approved",
    "rejected",
    "exploring",
    "queued_for_experiment",
    "experimenting",
    "retired",
    "mature",
]


class ExplorationSubmission(BaseModel):
    """The proposed direction, parent references and experiment instructions an Explorer can submit."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    name: RequiredText = Field(
        description="A short name identifying the starting point or proposed direction."
    )
    description: RequiredText = Field(
        description="The baseline revision and configuration, or the proposed change and its purpose."
    )
    parent_exploration_ids: list[RequiredText] = Field(
        default_factory=list,
        description="IDs of the direct parents. The initial baseline has no parents.",
    )
    code_workspace_path: RequiredText | None = Field(
        default=None,
        description="Absolute path of the source checkout, if one has been prepared.",
    )
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Commands for the Experimenter, in execution order.",
    )


class ExplorationItem(ExplorationSubmission):
    """An exploration with the identity and progress fields maintained by the workflow."""

    exploration_id: RequiredText | None = Field(
        default=None,
        description="Assigned by the exploration pool on registration, starting at '0'.",
    )
    task_revision_number: int | None = Field(
        default=None, ge=1, description="Task revision current at registration."
    )
    exploration_record_path: Literal["exploration_record.md"] = Field(
        default=EXPLORATION_RECORD_FILENAME,
        description="Path within the item's directory to its Markdown plan, design notes, experiments and conclusions.",
    )
    status: ExplorationItemStatus = "pending_confirmation"
    branch_stop_reason: RequiredText | None = Field(
        default=None, description="Why the workflow stopped this branch early, independent of the item's status."
    )
    cleanup_pending: bool = False
    experiment_result: RequiredText | None = Field(
        default=None, description="The Experimenter's report for this command sequence."
    )
    experiment_summary: SingleLineText | None = Field(
        default=None, description="Short outcome label submitted with the experiment report."
    )
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    analysis_summary: RequiredText | None = None
    adopted_conditions: list[SingleLineText] = Field(default_factory=list)

    @property
    def adoptable_conditions(self) -> list[str]:
        """List conditions the Explorer may adopt, in first-observed order."""
        valid = {}
        for measurement in self.measurements:
            condition = measurement.condition
            valid[condition] = valid.get(condition, True) and measurement.status == "valid"
        return [condition for condition, all_valid in valid.items() if all_valid]


def progress_markdown(item: ExplorationItem) -> str:
    """Render the current pool entry for someone opening the item's directory."""
    parents = ", ".join(f"#{parent}" for parent in item.parent_exploration_ids) or "None"
    checkout = f"`{item.code_workspace_path}`" if item.code_workspace_path else "Not assigned"
    summary = f"- Experiment: {item.experiment_summary}\n" if item.experiment_summary else ""
    status = "blocked" if item.cleanup_pending else item.status
    header = (
        f"# Exploration {item.exploration_id}: {item.name}\n\n{item.description}\n\n"
        f"- Status: `{status}`\n- Task revision: {item.task_revision_number}\n"
        f"- Parents: {parents}\n- Recorded checkout: {checkout}\n{summary}\n"
        f"[Detailed exploration record]({EXPLORATION_RECORD_FILENAME})\n"
    )
    sections = [header]
    if item.branch_stop_reason:
        sections.append(f"\n## Branch stop reason\n\n{item.branch_stop_reason}\n")
    if item.cleanup_pending:
        sections.append("\n## Resource cleanup\n\nThe experiment's resource cleanup has not been confirmed.\n")
    if item.measurements:
        sections.append("\n## Measurements\n\n")
        for measurement in item.measurements:
            value = "No value" if measurement.value is None else str(measurement.value)
            sections.append(
                f"- **{measurement.condition} / {measurement.metric}:** {value} "
                f"({measurement.unit}; {measurement.direction} is better; {measurement.status})\n"
                f"{indent(f'- Evidence: {measurement.evidence}', '  ')}\n"
            )
            if parent := measurement.parent:
                comparison = f"- Measured parent #{parent.exploration_id}: {parent.value} — {parent.evidence}\n"
                sections.append(indent(comparison, "  "))
    if item.analysis_summary or item.adopted_conditions:
        sections.append("\n## Analysis\n\n")
        if item.analysis_summary:
            sections.append(f"{item.analysis_summary}\n\n")
        if item.adopted_conditions:
            sections.append("Adopted conditions: " + ", ".join(item.adopted_conditions) + "\n")
    return "".join(sections)


def row_values(item: ExplorationItem) -> dict[str, object]:
    """Bind one validated item to SQL, preserving the order of its lists."""
    return {
        "exploration_id": item.exploration_id,
        "task_revision_number": item.task_revision_number,
        "name": item.name,
        "description": item.description,
        "status": item.status,
        "branch_stop_reason": item.branch_stop_reason,
        "cleanup_pending": item.cleanup_pending,
        "parent_exploration_ids": json.dumps(
            item.parent_exploration_ids, ensure_ascii=False
        ),
        "code_workspace_path": item.code_workspace_path,
        "experiment_commands": json.dumps(item.experiment_commands, ensure_ascii=False),
        "experiment_result": item.experiment_result,
        "experiment_summary": item.experiment_summary,
        "measurements": json.dumps([measurement.model_dump(mode="json") for measurement in item.measurements], ensure_ascii=False),
        "analysis_summary": item.analysis_summary,
        "adopted_conditions": json.dumps(item.adopted_conditions, ensure_ascii=False),
    }


def item_from_row(row: sqlite3.Row) -> ExplorationItem:
    """Decode the stored fields, leaving absent legacy columns to the model defaults."""
    fields = dict(row)
    for key in ("parent_exploration_ids", "experiment_commands", "measurements", "adopted_conditions"):
        if key in fields:
            fields[key] = json.loads(fields[key])
    if "cleanup_pending" in fields:
        fields["cleanup_pending"] = bool(fields["cleanup_pending"])
    return ExplorationItem.model_validate(fields)


def validate_parent_links(
    database: sqlite3.Connection, exploration_id: str, parents: list[str]
) -> None:
    """Reject an edge back to this node; ancestors outside the pool are valid leaves."""
    if not parents:
        return
    cycle = database.execute(
        """WITH RECURSIVE ancestors(id) AS (
               SELECT value FROM json_each(:parents)
               UNION
               SELECT parent.value FROM ancestors
               JOIN explorations AS item ON item.exploration_id = ancestors.id
               CROSS JOIN json_each(item.parent_exploration_ids) AS parent
           )
           SELECT 1 FROM ancestors WHERE id = :id LIMIT 1""",
        {"parents": json.dumps(parents), "id": exploration_id},
    ).fetchone()
    if cycle is not None:
        raise ValueError(f"Exploration {exploration_id!r} cannot be its own ancestor.")


@dataclass(frozen=True)
class SessionProgress:
    """Session-wide scheduling facts published by the workflow for independent viewers."""

    explorer_slots: tuple[int, int | Literal["unlimited"]] | None = None
    experiment_blocker: str | None = None
    blocked_experiments: frozenset[str] = frozenset()


class ExplorationPool:
    """Own durable exploration state and the session's read-only progress surface."""

    def __init__(self, workspace: Path, *, read_only: bool = False) -> None:
        """Prepare a workflow's database, or bind a viewer without creating session data."""
        self.directory = workspace / "exploration_pool"
        self.database_path = self.directory / "exploration_status.sqlite3"
        self.read_only = read_only
        self.on_update: Callable[[], None] | None = None
        if not read_only:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self.connection() as database, database:
                database.execute("BEGIN IMMEDIATE")
                progress_columns = {
                    "branch_stop_reason": "TEXT",
                    "cleanup_pending": "INTEGER NOT NULL DEFAULT 0",
                    "experiment_summary": "TEXT",
                    "measurements": "TEXT NOT NULL DEFAULT '[]'",
                    "analysis_summary": "TEXT",
                    "adopted_conditions": "TEXT NOT NULL DEFAULT '[]'",
                }
                progress_schema = ", ".join(f"{name} {definition}" for name, definition in progress_columns.items())
                database.execute(f"""CREATE TABLE IF NOT EXISTS explorations (
                    exploration_id TEXT PRIMARY KEY NOT NULL,
                    task_revision_number INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    parent_exploration_ids TEXT NOT NULL,
                    code_workspace_path TEXT,
                    experiment_commands TEXT NOT NULL,
                    experiment_result TEXT,
                    {progress_schema}
                )""")
                columns = {row["name"] for row in database.execute("PRAGMA table_info(explorations)")}
                for name, definition in progress_columns.items():
                    if name not in columns:
                        database.execute(f"ALTER TABLE explorations ADD COLUMN {name} {definition}")
                database.execute("""CREATE TABLE IF NOT EXISTS session_progress (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active_explorers INTEGER,
                    explorer_quota NUMERIC,
                    experiment_blocker TEXT,
                    blocked_experiments TEXT NOT NULL DEFAULT '[]'
                )""")
                database.execute("INSERT OR IGNORE INTO session_progress (id) VALUES (1)")
                # Numeric IDs are strings; ordering the significant digits also handles explicit IDs
                # beyond SQLite's integer range. This index keeps allocation from scanning the graph.
                database.execute("""CREATE INDEX IF NOT EXISTS numeric_exploration_ids ON explorations
                    (length(ltrim(exploration_id, '0')), ltrim(exploration_id, '0'))
                    WHERE exploration_id NOT GLOB '*[^0-9]*'""")
                # Restore generated summaries for older pools or an interrupted file/SQL update.
                # A read-only viewer never changes a saved session.
                for row in database.execute("SELECT * FROM explorations"):
                    path = self.item_directory(row["exploration_id"], row["name"]) / PROGRESS_FILENAME
                    text = progress_markdown(item_from_row(row))
                    if not path.exists() or path.read_text(encoding="utf-8") != text:
                        write_private_text(path, text)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Scope a connection to the operation and thread that opened it."""
        mode = "ro" if self.read_only else "rwc"
        uri = f"{self.database_path.resolve().as_uri()}?mode={mode}"
        try:
            connection = sqlite3.connect(uri, uri=True)
        except sqlite3.OperationalError as error:
            if self.read_only and not self.database_path.exists():
                raise FileNotFoundError(self.database_path) from error
            raise
        with closing(connection) as database:
            database.row_factory = sqlite3.Row
            yield database

    @contextmanager
    def write_transaction(self) -> Iterator[tuple[sqlite3.Connection, ExitStack]]:
        """Hold the writer lock and undo record-file changes if the operation or its commit fails."""
        with self.connection() as database, ExitStack() as undo:
            database.execute("BEGIN IMMEDIATE")
            yield database, undo
            database.commit()
            undo.pop_all()
        if self.on_update is not None:
            self.on_update()

    def add(self, exploration: ExplorationItem, *, task_revision_number: int) -> str:
        """Register one node with its progress summary and working record, then return its stable ID."""
        with self.write_transaction() as (database, undo):
            exploration_id = exploration.exploration_id
            if exploration_id is None:
                last = database.execute("""SELECT exploration_id FROM explorations
                    WHERE exploration_id NOT GLOB '*[^0-9]*'
                    ORDER BY length(ltrim(exploration_id, '0')) DESC, ltrim(exploration_id, '0') DESC
                    LIMIT 1""").fetchone()
                exploration_id = str(int(last[0]) + 1) if last else "0"
            elif database.execute(
                "SELECT 1 FROM explorations WHERE exploration_id = ?", (exploration_id,)
            ).fetchone():
                raise FileExistsError(f"Exploration {exploration_id!r} already exists.")

            validate_parent_links(
                database, exploration_id, exploration.parent_exploration_ids
            )
            item = exploration.model_copy(update={"exploration_id": exploration_id})
            item.task_revision_number = task_revision_number
            database.execute(
                """INSERT INTO explorations
                   (exploration_id, task_revision_number, name, description, status, branch_stop_reason,
                    cleanup_pending, parent_exploration_ids, code_workspace_path, experiment_commands,
                    experiment_result, experiment_summary, measurements, analysis_summary, adopted_conditions)
                   VALUES (:exploration_id, :task_revision_number, :name, :description, :status, :branch_stop_reason,
                           :cleanup_pending, :parent_exploration_ids, :code_workspace_path, :experiment_commands,
                           :experiment_result, :experiment_summary, :measurements, :analysis_summary, :adopted_conditions)""",
                row_values(item),
            )
            directory = self.item_directory(exploration_id, item.name)
            directory.mkdir(mode=0o700)
            undo.callback(directory.rmdir)
            record = directory / EXPLORATION_RECORD_FILENAME
            record.touch(mode=0o600, exist_ok=False)
            undo.callback(record.unlink)
            progress = directory / PROGRESS_FILENAME
            write_private_text(progress, progress_markdown(item))
            undo.callback(progress.unlink)

        exploration.exploration_id = exploration_id
        exploration.task_revision_number = task_revision_number
        return exploration_id

    def update(
        self,
        exploration_id: str,
        changes: Mapping[str, object] | None = None,
        **fields: object,
    ) -> ExplorationItem:
        """Update one node by ID, moving its record and artifacts if its directory name changes."""
        if not changes and not fields:
            return self.get(exploration_id)
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            updated = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    **(changes or {}),
                    **fields,
                    "exploration_id": exploration_id,
                }
            )
            if updated.parent_exploration_ids != item.parent_exploration_ids:
                validate_parent_links(
                    database, exploration_id, updated.parent_exploration_ids
                )
            database.execute(
                """UPDATE explorations SET name=:name, description=:description, status=:status,
                   branch_stop_reason=:branch_stop_reason, cleanup_pending=:cleanup_pending,
                   task_revision_number=:task_revision_number, parent_exploration_ids=:parent_exploration_ids,
                   code_workspace_path=:code_workspace_path, experiment_commands=:experiment_commands,
                   experiment_result=:experiment_result, experiment_summary=:experiment_summary,
                   measurements=:measurements, analysis_summary=:analysis_summary, adopted_conditions=:adopted_conditions
                   WHERE exploration_id=:exploration_id""",
                row_values(updated),
            )
            previous = self.item_directory(exploration_id, item.name)
            directory = self.item_directory(exploration_id, updated.name)
            if directory != previous:
                previous.rename(directory)
                undo.callback(directory.rename, previous)
            progress = directory / PROGRESS_FILENAME
            before, after = progress_markdown(item), progress_markdown(updated)
            if before != after:
                write_private_text(progress, after)
                undo.callback(write_private_text, progress, before)
        return updated

    def item_directory(self, exploration_id: str, name: str) -> Path:
        """Locate an item's notes using a path-safe ID and readable name."""
        key = quote(exploration_id, safe="").replace(".", "%2E").replace("-", "%2D")
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]|[ .]+$', "-", name)
        return self.directory / f"{key}-{label}"

    def exploration_record_path(
        self, exploration_id: str, *, name: str | None = None
    ) -> Path:
        """Locate the Markdown record using a known item name or the latest name in the pool."""
        if name is None:
            name = self.get(exploration_id).name
        return (
            self.item_directory(exploration_id, name) / EXPLORATION_RECORD_FILENAME
        ).resolve()

    def append_record(self, exploration_id: str, record_entry: str) -> None:
        """Append working notes without changing the graph."""
        if self.read_only:
            raise PermissionError(
                "Cannot append notes through a read-only exploration pool."
            )
        with self.exploration_record_path(exploration_id).open(
            "a", encoding="utf-8"
        ) as record:
            record.write(record_entry.rstrip("\n") + "\n")

    def fetch_item(
        self, database: sqlite3.Connection, exploration_id: str
    ) -> ExplorationItem:
        """Read one node within the caller's transaction."""
        row = database.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?", (exploration_id,)
        ).fetchone()
        if row is None:
            raise FileNotFoundError(
                f"Exploration {exploration_id!r} not found in {self.directory}"
            )
        return item_from_row(row)

    def get(self, exploration_id: str) -> ExplorationItem:
        """Read one registered exploration by its stable ID."""
        with self.connection() as database:
            return self.fetch_item(database, exploration_id)

    def is_empty(self) -> bool:
        """Tell the submitting workflow whether a baseline has been registered."""
        with self.connection() as database:
            return database.execute("SELECT 1 FROM explorations LIMIT 1").fetchone() is None

    def set_explorer_slots(self, active: int, quota: int | Literal["unlimited"]) -> None:
        """Publish the scheduler's current group occupancy and quota without regenerating reports."""
        with self.connection() as database, database:
            database.execute("""UPDATE session_progress SET active_explorers = ?, explorer_quota = ?
                          WHERE active_explorers IS NOT ? OR explorer_quota IS NOT ?""",
                       (active, quota, active, quota))

    def set_experiment_blocker(self, reason: str | None, queued_items: set[str]) -> None:
        """Publish the experiment team's failure and exact waiting queue without rewriting its items."""
        blocked = json.dumps(sorted(queued_items) if reason is not None else [])
        with self.connection() as database, database:
            database.execute("""UPDATE session_progress SET experiment_blocker = ?, blocked_experiments = ?
                          WHERE experiment_blocker IS NOT ? OR blocked_experiments != ?""",
                       (reason, blocked, reason, blocked))

    def read_progress(self) -> tuple[list[ExplorationItem], SessionProgress]:
        """Return one SQLite snapshot of graph and team facts, including sessions predating the view."""
        try:
            with self.connection() as database, database:
                database.execute("BEGIN")
                items = self.read_items(database)
                if not database.execute("SELECT 1 FROM sqlite_master WHERE name = 'session_progress'").fetchone():
                    return items, SessionProgress()
                row = database.execute("SELECT * FROM session_progress").fetchone()
                slots = None if row["explorer_quota"] is None else (row["active_explorers"], row["explorer_quota"])
                return items, SessionProgress(slots, row["experiment_blocker"], frozenset(json.loads(row["blocked_experiments"])))
        except FileNotFoundError:
            return [], SessionProgress()

    def list(self, task_revision_number: int | None = None) -> list[ExplorationItem]:
        """Read a snapshot in numeric-then-text ID order, optionally for one task revision."""
        try:
            with self.connection() as database:
                return self.read_items(database, task_revision_number)
        except FileNotFoundError:
            return []

    @staticmethod
    def read_items(database: sqlite3.Connection, task_revision_number: int | None = None) -> list[ExplorationItem]:
        """Read the ordered graph within the caller's snapshot."""
        query = "SELECT * FROM explorations"
        parameters = () if task_revision_number is None else (task_revision_number,)
        if parameters:
            query += " WHERE task_revision_number = ?"
        query += """ ORDER BY exploration_id GLOB '*[^0-9]*',
            CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN length(ltrim(exploration_id, '0')) END,
            CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN ltrim(exploration_id, '0') END, exploration_id"""
        return [item_from_row(row) for row in database.execute(query, parameters)]

    def changes(self) -> Generator[bool]:
        """Yield whether the viewer should reload on each poll; close the iterator when the viewer exits."""
        previous = None
        while True:
            try:
                identity = self.database_path.stat()
                # data_version is connection-local. Reconnect if a session of the same name replaces it.
                with self.connection() as database:
                    previous = None
                    while samestat(identity, self.database_path.stat()):
                        version = database.execute("PRAGMA data_version").fetchone()[0]
                        changed = version != previous
                        previous = version
                        yield changed
            except FileNotFoundError:
                changed = previous is not None
                previous = None
                yield changed
