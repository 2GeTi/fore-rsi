# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable SQLite exploration lineage store and per-item Markdown progress files.

`ExplorationPool` owns `<session>/exploration_pool/exploration_status.sqlite3` and each
item's `<id>-<label>/` directory (`exploration_record.md` and `progress.md`). Active
workflows open the pool in read-write mode to register items, record reviews and
measurements, and publish team slot occupancy; viewers such as `WorkProgressApp` and
`write_task_report` read consistent snapshots without mutating saved sessions.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from os import SEEK_END
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from textwrap import indent
from typing import Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from fore_rsi.reporting import (
    ComparisonKey,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentMetricResult,
    ExperimentTier,
    MetricTarget,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

EXPLORATION_RECORD_FILENAME = "exploration_record.md"
PROGRESS_FILENAME = "progress.md"
SQLITE_BUSY_TIMEOUT_SECONDS = 30.0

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
    """Proposed direction, parent references, and experiment commands submitted by an Explorer."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    name: SingleLineText = Field(
        max_length=160,
        description="A short name identifying the starting point or proposed direction.",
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
    experiment_tier: ExperimentTier = Field(
        default="full",
        description=(
            "Experiment scope: 'micro' (isolated component/kernel check), "
            "'probe' (single decisive end-to-end slice), or 'full' (complete target acceptance)."
        ),
    )
    required_units: PositiveInt = Field(
        default=1,
        description="Number of units from experiment_resources.units required concurrently by experiment_commands.",
    )
    target_metrics: list[MetricTarget] = Field(
        default_factory=list,
        description="Canonical (condition, metric, unit, direction) targets declared for comparable runs.",
    )


class ExplorationItem(ExplorationSubmission):
    """Registered exploration graph node enriched with workflow status, measurements, and conclusions."""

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
        default=None,
        description="Why the workflow stopped this branch early, independent of the item's status.",
    )
    cleanup_pending: bool = False
    prior_experiment_tiers: list[ExperimentTier] = Field(
        default_factory=list,
        description="Completed screening experiment tiers archived on this item before its current stage.",
    )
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
        """Return condition names whose reported metrics are all `valid`, in first-observed order.

        Consumed by `submit_next_action` and reporting views so Explorers only adopt
        workload conditions backed exclusively by valid measurements.
        """
        valid: dict[str, bool] = {}
        for measurement in self.measurements:
            condition = measurement.condition
            valid[condition] = valid.get(condition, True) and measurement.status == "valid"
        return [condition for condition, all_valid in valid.items() if all_valid]


@dataclass(frozen=True)
class SessionProgress:
    """Session-wide scheduling occupancy and experiment-queue blockers published for live viewers."""

    explorer_slots: tuple[int, int | Literal["unlimited"]] | None = None
    experiment_blocker: str | None = None
    blocked_experiments: frozenset[str] = frozenset()


class ExplorationPool:
    """Own durable exploration lineage in SQLite and synchronized per-item Markdown records.

    Item lifecycle in the pool:
        add() [pending_confirmation | mature]
            --> update(status="approved" | "rejected")
            --> update(status="exploring")
            --> update(status="queued_for_experiment") --> update(status="experimenting")
            --> update(status="mature" | "retired")

    Every graph write executes inside `BEGIN IMMEDIATE` and pairs filesystem mutations
    (`exploration_record.md`, `progress.md`, directory renames) with an `ExitStack`
    rollback log so SQLite rows and item files stay consistent on failure.
    """

    def __init__(self, workspace: Path, *, read_only: bool = False) -> None:
        """Bind `<workspace>/exploration_pool`, initializing SQLite tables unless `read_only` is True.

        Called in read-write mode by `DefaultWorkflow.__init__` and in read-only mode
        by `WorkProgressApp` so inspecting a session never creates or alters files on disk.
        """
        self.directory = workspace.resolve() / "exploration_pool"
        self.database_path = self.directory / "exploration_status.sqlite3"
        self.read_only = read_only
        self.on_update: Callable[[], None] | None = None
        if not read_only:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.initialize_schema()

    # ------------------------------------------------------------------
    # Core graph mutations and queries
    # ------------------------------------------------------------------

    def add(
        self,
        exploration: ExplorationItem,
        *,
        task_revision_number: int,
        record_entry: str = "",
    ) -> str:
        """Register a new exploration node, write its Markdown files, and return its assigned ID.

        Called by `submit_exploration_item` when registering baseline `#0` or a candidate proposal.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> allocate next numeric ID (or check explicit ID uniqueness)
                --> validate acyclic parent links --> INSERT row into `explorations`
                --> create `<id>-<name>/` with `exploration_record.md` and `progress.md`
                --> COMMIT (or unwind created files via `ExitStack`) --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            # Stage 1: Allocate the next monotonic numeric string ID unless an explicit ID was supplied.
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

            # Stage 2: Enforce DAG acyclicity and insert the validated row.
            validate_parent_links(
                database, exploration_id, exploration.parent_exploration_ids
            )
            item = exploration.model_copy(update={"exploration_id": exploration_id})
            item.task_revision_number = task_revision_number
            database.execute(
                """INSERT INTO explorations
                   (exploration_id, task_revision_number, name, description, status, branch_stop_reason,
                    cleanup_pending, parent_exploration_ids, code_workspace_path, experiment_commands,
                    experiment_tier, prior_experiment_tiers, required_units, target_metrics,
                    experiment_result, experiment_summary, measurements, analysis_summary,
                    adopted_conditions)
                   VALUES (:exploration_id, :task_revision_number, :name, :description, :status, :branch_stop_reason,
                           :cleanup_pending, :parent_exploration_ids, :code_workspace_path, :experiment_commands,
                           :experiment_tier, :prior_experiment_tiers, :required_units, :target_metrics,
                           :experiment_result, :experiment_summary, :measurements, :analysis_summary,
                           :adopted_conditions)""",
                row_values(item),
            )

            # Stage 3: Materialize the item directory and initial Markdown records with LIFO rollback callbacks.
            directory = self.item_directory(exploration_id, item.name)
            directory.mkdir(mode=0o700)
            undo.callback(directory.rmdir)
            record = directory / EXPLORATION_RECORD_FILENAME
            write_private_text(record, record_entry.rstrip("\n") + "\n" if record_entry else "")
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
        *,
        record_entry: str | None = None,
        parent_entries: Mapping[str, str] | None = None,
        **fields: object,
    ) -> ExplorationItem:
        """Update an exploration node, refresh `progress.md`, and append optional item/parent records.

        Called by subflows and role MCP tools across direction review, implementation,
        experiment reporting, conclusion, and early retirement.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> merge & validate `ExplorationItem` --> recheck parent DAG & ancestors
                --> UPDATE `explorations` row --> rename item directory if `name` changed
                --> rewrite `progress.md` if rendered summary changed
                --> append `record_entry` and attributed follow-ups on ancestor items
                --> COMMIT (or truncate/restore files via `ExitStack`) --> fire `on_update`
        """
        if not (changes or fields or record_entry or parent_entries):
            return self.get(exploration_id)
        with self.write_transaction() as (database, undo):
            # Stage 1: Merge requested field updates and validate invariants against the current row.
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
            parents = {}
            if parent_entries:
                ancestors = ancestor_ids_for_parents(database, updated.parent_exploration_ids)
                for parent_id, entry in parent_entries.items():
                    if parent_id not in ancestors:
                        raise ValueError(
                            f"Exploration {parent_id!r} is not an ancestor of {exploration_id!r}."
                        )
                    parents[parent_id] = self.fetch_item(database, parent_id), entry

            # Stage 2: Persist the updated node fields in SQLite.
            database.execute(
                """UPDATE explorations SET name=:name, description=:description, status=:status,
                   branch_stop_reason=:branch_stop_reason, cleanup_pending=:cleanup_pending,
                   task_revision_number=:task_revision_number, parent_exploration_ids=:parent_exploration_ids,
                   code_workspace_path=:code_workspace_path, experiment_commands=:experiment_commands,
                   experiment_tier=:experiment_tier, prior_experiment_tiers=:prior_experiment_tiers,
                   required_units=:required_units, target_metrics=:target_metrics,
                   experiment_result=:experiment_result, experiment_summary=:experiment_summary,
                   measurements=:measurements, analysis_summary=:analysis_summary,
                   adopted_conditions=:adopted_conditions
                   WHERE exploration_id=:exploration_id""",
                row_values(updated),
            )

            # Stage 3: Synchronize the item directory, `progress.md`, and appended `exploration_record.md` entries.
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
            if record_entry:
                self.append_record_file(directory / EXPLORATION_RECORD_FILENAME, record_entry, undo)
            # Invariant: Evidence belongs to the child item; ancestors receive only an attributed note,
            # never a mutation to their own `measurements` or `status`.
            for parent_id, (parent, entry) in parents.items():
                parent_directory = self.item_directory(parent_id, parent.name)
                link = f"../{quote(directory.name)}/{EXPLORATION_RECORD_FILENAME}"
                self.append_record_file(parent_directory / EXPLORATION_RECORD_FILENAME, (
                    f"\n**Follow-up from [exploration #{exploration_id}]({link}):**\n\n{entry}\n"
                ), undo)
        return updated

    def append_record(self, exploration_id: str, record_entry: str) -> None:
        """Append Markdown working notes to `exploration_record.md` under SQLite's write lock.

        Called by `ExplorationSubflow`, `ExperimentSubflow`, and `CheckerAgent` to log
        review verdicts, resource grants, and stop-condition evaluations in place without
        triggering `report.md` rebuilds.
        """
        with self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            path = self.item_directory(exploration_id, item.name) / EXPLORATION_RECORD_FILENAME
            self.append_record_file(path, record_entry, undo)

    def get(self, exploration_id: str) -> ExplorationItem:
        """Fetch one registered `ExplorationItem` by ID, raising `FileNotFoundError` if absent."""
        with self.connection() as database:
            return self.fetch_item(database, exploration_id)

    def ancestor_ids(self, exploration_id: str) -> set[str]:
        """Return all direct and transitive ancestor IDs of `exploration_id` in this pool."""
        with self.connection() as database:
            item = self.fetch_item(database, exploration_id)
            return ancestor_ids_for_parents(database, item.parent_exploration_ids)

    def list(self, task_revision_number: int | None = None) -> list[ExplorationItem]:
        """Return all exploration items in numeric-then-lexical ID order, or `[]` if no DB exists yet.

        Consumed by `DefaultWorkflow.finalize_progress`, `write_task_report`, and
        `submit_exploration_item` workspace-claim checks.
        """
        try:
            with self.connection() as database:
                return self.read_items(database, task_revision_number)
        except FileNotFoundError:
            return []

    def is_empty(self) -> bool:
        """Return True when no exploration items (including baseline `#0`) have been registered yet."""
        with self.connection() as database:
            return database.execute("SELECT 1 FROM explorations LIMIT 1").fetchone() is None

    def prepare_experiment_retry(
        self,
        exploration_id: str,
        *,
        experiment_commands: list[str],
        record_entry: str,
        required_units: int | None = None,
        target_metrics: list[MetricTarget] | None = None,
    ) -> ExplorationItem:
        """Archive a failed root item's `experiment_report.json` and reset its state for a command retry.

        Called by `submit_exploration_update` when baseline `#0` revises broken experiment
        commands before `#0` is finalized.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> verify root item & `not cleanup_pending` & unfinalized
                --> clear prior `experiment_result`/`measurements`/`analysis_summary` & set `status="exploring"`
                --> rename existing `experiment_report.json` to `experiment_report.attempt-<k>.json`
                --> rewrite `progress.md` & append `record_entry` --> COMMIT --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if item.cleanup_pending:
                raise ValueError("Confirm resource cleanup before retrying this experiment.")
            if item.status in ("mature", "retired"):
                raise ValueError(
                    f"Cannot retry finalized exploration {exploration_id!r} (status={item.status!r})."
                )
            if item.parent_exploration_ids:
                raise ValueError(
                    "Only a root baseline item without parents may retry in place; submit a child item instead."
                )
            changes: dict[str, object] = {
                "status": "exploring",
                "experiment_commands": experiment_commands,
                "experiment_tier": "full",
                "experiment_result": None,
                "experiment_summary": None,
                "measurements": [],
                "analysis_summary": None,
                "adopted_conditions": [],
            }
            if required_units is not None:
                changes["required_units"] = required_units
            if target_metrics is not None:
                changes["target_metrics"] = target_metrics
            updated = ExplorationItem.model_validate(
                {**item.model_dump(), **changes, "exploration_id": exploration_id}
            )
            database.execute(
                """UPDATE explorations SET name=:name, description=:description, status=:status,
                   branch_stop_reason=:branch_stop_reason, cleanup_pending=:cleanup_pending,
                   task_revision_number=:task_revision_number, parent_exploration_ids=:parent_exploration_ids,
                   code_workspace_path=:code_workspace_path, experiment_commands=:experiment_commands,
                   experiment_tier=:experiment_tier, prior_experiment_tiers=:prior_experiment_tiers,
                   required_units=:required_units, target_metrics=:target_metrics,
                   experiment_result=:experiment_result, experiment_summary=:experiment_summary,
                   measurements=:measurements, analysis_summary=:analysis_summary,
                   adopted_conditions=:adopted_conditions
                   WHERE exploration_id=:exploration_id""",
                row_values(updated),
            )

            directory = self.item_directory(exploration_id, updated.name)
            report_file = directory / EXPERIMENT_REPORT_FILENAME
            if report_file.exists():
                attempt = 1
                while (
                    archived := directory / f"experiment_report.attempt-{attempt}.json"
                ).exists():
                    attempt += 1
                report_file.rename(archived)
                undo.callback(archived.rename, report_file)

            progress = directory / PROGRESS_FILENAME
            before, after = progress_markdown(item), progress_markdown(updated)
            if before != after:
                write_private_text(progress, after)
                undo.callback(write_private_text, progress, before)
            if record_entry:
                self.append_record_file(
                    directory / EXPLORATION_RECORD_FILENAME, record_entry, undo
                )
        return updated

    def advance_experiment_stage(self, exploration_id: str) -> ExplorationItem:
        """Archive a completed screening stage (`micro` or `probe`) and reopen `exploration_id` for escalation.

        Called by `ExplorationSubflow.conclude_item` when `action == "advance_experiment"` so a
        promising candidate promotes in place (`micro -> probe -> full`) on the same lineage node
        without paying extra direction-proposal rounds or creating duplicate DAG nodes.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> verify candidate item, `not cleanup_pending`, unfinalized, & non-`full` report
                --> append `experiment_tier` to `prior_experiment_tiers` & reset active report fields
                --> rename `experiment_report.json` to `experiment_report.stage-<k>-<tier>.json`
                --> rewrite `progress.md` & append stage archive note to `exploration_record.md`
                --> COMMIT --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if item.cleanup_pending:
                raise ValueError(
                    "Confirm resource cleanup before escalating this exploration to a higher tier."
                )
            if item.status in ("mature", "retired"):
                raise ValueError(
                    f"Cannot escalate finalized exploration {exploration_id!r} (status={item.status!r})."
                )
            if not item.parent_exploration_ids:
                raise ValueError(
                    "Root baseline item cannot escalate experiment tiers; use prepare_experiment_retry instead."
                )
            if item.experiment_result is None:
                raise ValueError(
                    f"Exploration {exploration_id!r} has no completed stage report to archive before escalating."
                )
            if item.experiment_tier == "full":
                raise ValueError(
                    f"Exploration {exploration_id!r} already ran at 'full' tier; conclude it instead of escalating."
                )

            prior_tier = item.experiment_tier
            stage_number = len(item.prior_experiment_tiers) + 1
            next_tier: ExperimentTier = "probe" if prior_tier == "micro" else "full"
            changes: dict[str, object] = {
                "status": "exploring",
                "experiment_commands": [],
                "experiment_tier": next_tier,
                "prior_experiment_tiers": [*item.prior_experiment_tiers, prior_tier],
                "experiment_result": None,
                "experiment_summary": None,
                "measurements": [],
                "analysis_summary": None,
                "adopted_conditions": [],
            }
            updated = ExplorationItem.model_validate(
                {**item.model_dump(), **changes, "exploration_id": exploration_id}
            )
            database.execute(
                """UPDATE explorations SET name=:name, description=:description, status=:status,
                   branch_stop_reason=:branch_stop_reason, cleanup_pending=:cleanup_pending,
                   task_revision_number=:task_revision_number, parent_exploration_ids=:parent_exploration_ids,
                   code_workspace_path=:code_workspace_path, experiment_commands=:experiment_commands,
                   experiment_tier=:experiment_tier, prior_experiment_tiers=:prior_experiment_tiers,
                   required_units=:required_units, target_metrics=:target_metrics,
                   experiment_result=:experiment_result, experiment_summary=:experiment_summary,
                   measurements=:measurements, analysis_summary=:analysis_summary,
                   adopted_conditions=:adopted_conditions
                   WHERE exploration_id=:exploration_id""",
                row_values(updated),
            )

            directory = self.item_directory(exploration_id, updated.name)
            report_file = directory / EXPERIMENT_REPORT_FILENAME
            archived_name: str | None = None
            if report_file.exists():
                stem = f"experiment_report.stage-{stage_number}-{prior_tier}"
                archived = directory / f"{stem}.json"
                suffix = 2
                while archived.exists():
                    archived = directory / f"{stem}-{suffix}.json"
                    suffix += 1
                report_file.rename(archived)
                undo.callback(archived.rename, report_file)
                archived_name = archived.name

            archive_summary = item.experiment_summary or "Completed screening stage"
            archive_lines = [
                f"\n**Archived stage {stage_number} (`{prior_tier}`) summary:** {archive_summary}"
            ]
            if archived_name is not None:
                archive_lines.append(f"- Archived report: `{archived_name}`")
            for measurement in item.measurements:
                value = "No value" if measurement.value is None else str(measurement.value)
                archive_lines.append(
                    f"- `{measurement.condition} / {measurement.metric}`: "
                    f"{value} {measurement.unit} ({measurement.status})"
                )
            self.append_record_file(
                directory / EXPLORATION_RECORD_FILENAME, "\n".join(archive_lines) + "\n", undo
            )

            progress = directory / PROGRESS_FILENAME
            before, after = progress_markdown(item), progress_markdown(updated)
            if before != after:
                write_private_text(progress, after)
                undo.callback(write_private_text, progress, before)
        return updated

    def comparison_catalog(self) -> list[dict[str, object]]:
        """Return canonical comparison keys across declared `target_metrics` and observed measurements.

        Consumed by Explorer and Experimenter prompt templates so parallel branches reuse
        identical `(condition, metric, unit, direction)` tuples and see resolved `#0` baselines.
        """
        items = self.list()
        if not items:
            return []
        baseline_index, grouped = group_measurements(items)
        comparable = comparable_groups(items, grouped)
        ordered_keys: list[ComparisonKey] = []
        seen: set[ComparisonKey] = set()
        for item in items:
            if item.status == "rejected" or item.experiment_tier != "full":
                continue
            for target in item.target_metrics:
                key = target.comparison_key()
                if key not in seen:
                    seen.add(key)
                    ordered_keys.append(key)
        for key in comparable:
            if key not in seen:
                seen.add(key)
                ordered_keys.append(key)

        catalog: list[dict[str, object]] = []
        for key in ordered_keys:
            condition, metric, unit, direction = key
            observations = grouped.get(key, [])
            resolved = comparison_baseline(observations, baseline_index) if observations else None
            catalog.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "unit": unit,
                    "direction": direction,
                    "baseline_value": resolved.value if resolved is not None else None,
                    "baseline_source": (
                        f"#{resolved.source.exploration_id}" if resolved is not None else None
                    ),
                }
            )
        return catalog

    # ------------------------------------------------------------------
    # Live session progress and viewer polling
    # ------------------------------------------------------------------

    def read_progress(self) -> tuple[list[ExplorationItem], SessionProgress]:
        """Read a single transactional snapshot of all items and team scheduling metadata.

        Called by `WorkProgressApp` to render the lineage graph, slot occupancy badge,
        and blocked experiment notices from one consistent SQLite read transaction.
        """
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

    def set_explorer_slots(self, active: int, quota: int | Literal["unlimited"]) -> None:
        """Publish active Explorer/Checker workgroup occupancy and quota without triggering `report.md` rebuilds.

        Invoked via `AgentScheduler.on_capacity_change` (`ExplorationSubflow.publish_explorer_slots`).
        """
        with self.write_transaction(notify=False) as (database, _):
            database.execute(
                """UPDATE session_progress SET active_explorers = ?, explorer_quota = ?
                   WHERE active_explorers IS NOT ? OR explorer_quota IS NOT ?""",
                (active, quota, active, quota),
            )

    def set_experiment_blocker(self, reason: str | None, queued_items: set[str]) -> None:
        """Publish an experiment-team coordination blocker and waiting item IDs for live viewers.

        Called by `ExperimentSubflow.run` on each dispatch cycle and cleared on subflow exit.
        """
        blocked = json.dumps(sorted(queued_items) if reason is not None else [])
        with self.write_transaction(notify=False) as (database, _):
            database.execute(
                """UPDATE session_progress SET experiment_blocker = ?, blocked_experiments = ?
                   WHERE experiment_blocker IS NOT ? OR blocked_experiments != ?""",
                (reason, blocked, reason, blocked),
            )

    def changes(self) -> Generator[bool]:
        """Yield True whenever another connection commits to the SQLite pool, or False if unchanged.

        Consumed by `WorkProgressApp` on a periodic timer (serialized across worker threads);
        close the generator on viewer exit so its dedicated read connection closes cleanly.

        Polling flow:
            stat DB file --> open connection --> poll `PRAGMA data_version` while inode matches
                +-- version changed     --> yield True
                +-- inode replaced      --> reopen connection against the new session DB
                +-- DB missing          --> yield True once on disappearance, then False
                +-- transient lock err  --> close, yield False, and resync on next poll
        """
        previous = None
        while True:
            try:
                identity = self.database_path.stat()
                # Invariant: SQLite `PRAGMA data_version` is connection-local; keep one connection
                # open across polls and reconnect only if a recreated session replaces the file inode.
                # `check_same_thread=False` allows serialized `asyncio.to_thread` callers in `WorkProgressApp`.
                with self.connection(check_same_thread=False) as database:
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
            except sqlite3.OperationalError:
                yield False

    # ------------------------------------------------------------------
    # Item paths, SQLite transactions, and schema setup
    # ------------------------------------------------------------------

    def item_directory(self, exploration_id: str, name: str) -> Path:
        """Return `<pool>/<encoded-id>-<sanitized-name>` for an exploration item's working files."""
        key = quote(exploration_id, safe="").replace(".", "%2E").replace("-", "%2D")
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]|[ .]+$', "-", name)
        return self.directory / f"{key}-{label}"

    def item_file(self, exploration_id: str, filename: str, *, name: str | None = None) -> Path:
        """Return the absolute path of `filename` inside `exploration_id`'s directory without following symlinks.

        Used by subflows and agents to locate `exploration_update.json`,
        `exploration_conclusion.json`, `experiment_report.json`, and `exploration_record.md`.
        """
        if name is None:
            name = self.get(exploration_id).name
        return (self.item_directory(exploration_id, name) / filename).absolute()

    def exploration_record_path(
        self, exploration_id: str, *, name: str | None = None
    ) -> Path:
        """Return the absolute path to `exploration_id`'s `exploration_record.md` file."""
        return self.item_file(exploration_id, EXPLORATION_RECORD_FILENAME, name=name)

    @contextmanager
    def connection(self, *, check_same_thread: bool = True) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection (`ro` for viewers, `rwc` for workflow writers) and close on exit."""
        mode = "ro" if self.read_only else "rwc"
        uri = f"{self.database_path.resolve().as_uri()}?mode={mode}"
        try:
            connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=SQLITE_BUSY_TIMEOUT_SECONDS,
                check_same_thread=check_same_thread,
            )
        except sqlite3.OperationalError as error:
            if self.read_only and not self.database_path.exists():
                raise FileNotFoundError(self.database_path) from error
            raise
        with closing(connection) as database:
            database.row_factory = sqlite3.Row
            yield database

    @contextmanager
    def write_transaction(
        self, *, notify: bool = True,
    ) -> Iterator[tuple[sqlite3.Connection, ExitStack]]:
        """Run a `BEGIN IMMEDIATE` transaction paired with an `ExitStack` that rolls back file edits on error.

        Fires `self.on_update()` after both the SQLite commit and filesystem changes succeed
        unless `notify=False` (used for live slot/blocker badges and working-note appends).
        """
        if self.read_only:
            raise PermissionError("Cannot modify a read-only exploration pool.")
        with self.connection() as database, ExitStack() as undo:
            database.execute("BEGIN IMMEDIATE")
            yield database, undo
            database.commit()
            undo.pop_all()
        if notify and self.on_update is not None:
            self.on_update()

    def fetch_item(
        self, database: sqlite3.Connection, exploration_id: str
    ) -> ExplorationItem:
        """Decode one `ExplorationItem` inside `database`'s active transaction."""
        row = database.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?", (exploration_id,)
        ).fetchone()
        if row is None:
            raise FileNotFoundError(
                f"Exploration {exploration_id!r} not found in {self.directory}"
            )
        return item_from_row(row)

    @staticmethod
    def read_items(database: sqlite3.Connection, task_revision_number: int | None = None) -> list[ExplorationItem]:
        """Query exploration items in numeric-then-lexical ID order within `database`'s snapshot."""
        query = "SELECT * FROM explorations"
        parameters = () if task_revision_number is None else (task_revision_number,)
        if parameters:
            query += " WHERE task_revision_number = ?"
        query += """ ORDER BY exploration_id GLOB '*[^0-9]*',
            CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN length(ltrim(exploration_id, '0')) END,
            CASE WHEN exploration_id NOT GLOB '*[^0-9]*' THEN ltrim(exploration_id, '0') END, exploration_id"""
        return [item_from_row(row) for row in database.execute(query, parameters)]

    @staticmethod
    def append_record_file(path: Path, entry: str, undo: ExitStack) -> None:
        """Append `entry` to regular file `path` and register a byte-offset truncation callback on `undo`."""
        require_record_file(path)
        with path.open("r+b") as record:
            size = record.seek(0, SEEK_END)
            undo.callback(truncate_record, path, size)
            record.write((entry.rstrip("\n") + "\n").encode("utf-8"))

    def initialize_schema(self) -> None:
        """Create or migrate SQLite tables, indexes, and missing `progress.md` summaries on writable startup."""
        with self.connection() as database, database:
            database.execute("BEGIN IMMEDIATE")
            progress_columns = {
                "branch_stop_reason": "TEXT",
                "cleanup_pending": "INTEGER NOT NULL DEFAULT 0",
                "experiment_tier": "TEXT NOT NULL DEFAULT 'full'",
                "prior_experiment_tiers": "TEXT NOT NULL DEFAULT '[]'",
                "required_units": "INTEGER NOT NULL DEFAULT 1",
                "target_metrics": "TEXT NOT NULL DEFAULT '[]'",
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
            # Numeric IDs are stored as TEXT; indexing significant-digit length + trimmed digits keeps
            # `add()` O(log N) and supports explicit IDs larger than SQLite's 64-bit signed integer limit.
            database.execute("""CREATE INDEX IF NOT EXISTS numeric_exploration_ids ON explorations
                (length(ltrim(exploration_id, '0')), ltrim(exploration_id, '0'))
                WHERE exploration_id NOT GLOB '*[^0-9]*'""")
            # Repair missing or stale `progress.md` files left by older schemas or interrupted runs.
            for row in database.execute("SELECT * FROM explorations"):
                path = self.item_directory(row["exploration_id"], row["name"]) / PROGRESS_FILENAME
                text = progress_markdown(item_from_row(row))
                if not path.exists() or path.read_text(encoding="utf-8") != text:
                    write_private_text(path, text)


# ------------------------------------------------------------------
# Submission validation, SQLite serialization, and Markdown helpers
# ------------------------------------------------------------------


def read_submission[Submission: BaseModel](path: Path, model: type[Submission]) -> Submission:
    """Validate a JSON deliverable file at `path` against `model`, rejecting symlinks and formatting errors.

    Called by Explorer and Experimenter submission handlers (`submit_exploration_item`,
    `submit_exploration_update`, `submit_next_action`, `read_experiment_report`) so
    rejected JSON returns actionable field-level `ValueError` diagnostics to the agent.
    """
    try:
        require_record_file(path)
        return model.model_validate_json(path.read_bytes())
    except OSError as error:
        raise ValueError(f"Cannot read submission at {path}: {error.strerror or error}.") from error
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, entry['loc'])) or 'file'}: {entry['msg']}"
            for entry in error.errors(include_input=False, include_url=False)
        )
        raise ValueError(f"Invalid submission at {path}: {problems}") from error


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
    database: sqlite3.Connection, exploration_id: str, parents: list[str]
) -> None:
    """Verify via recursive CTE that linking `exploration_id` under `parents` introduces no cycle.

    Called inside `ExplorationPool.add` and `ExplorationPool.update` write transactions;
    external parent IDs absent from the table are treated as leaf ancestors.
    """
    if exploration_id in ancestor_ids_for_parents(database, parents):
        raise ValueError(f"Exploration {exploration_id!r} cannot be its own ancestor.")


def progress_markdown(item: ExplorationItem) -> str:
    """Render `item`'s human-readable `progress.md` summary placed alongside `exploration_record.md`."""
    parents = ", ".join(f"#{parent}" for parent in item.parent_exploration_ids) or "None"
    checkout = f"`{item.code_workspace_path}`" if item.code_workspace_path else "Not assigned"
    tier_line = ""
    if item.experiment_commands or item.experiment_result or item.prior_experiment_tiers:
        prior = (
            f" (prior: {' -> '.join(item.prior_experiment_tiers)})"
            if item.prior_experiment_tiers
            else ""
        )
        tier_line = f"- Experiment tier: `{item.experiment_tier}`{prior}\n"
    summary = f"- Experiment: {item.experiment_summary}\n" if item.experiment_summary else ""
    status = "blocked" if item.cleanup_pending else item.status
    header = (
        f"# Exploration {item.exploration_id}: {item.name}\n\n{item.description}\n\n"
        f"- Status: `{status}`\n"
        f"- Parents: {parents}\n- Recorded checkout: {checkout}\n{tier_line}{summary}\n"
        f"[Detailed exploration record]({EXPLORATION_RECORD_FILENAME})\n"
    )
    sections = [header]
    if item.branch_stop_reason:
        sections.append(f"\n## Branch stop reason\n\n{item.branch_stop_reason}\n")
    if item.cleanup_pending:
        sections.append("\n## Resource cleanup\n\nThe experiment's resource cleanup has not been confirmed.\n")
    if item.target_metrics and not item.measurements:
        sections.append("\n## Target metrics\n\n")
        for target in item.target_metrics:
            sections.append(
                f"- **{target.condition} / {target.metric}:** ({target.unit}; {target.direction} is better)\n"
            )
    if item.measurements:
        sections.append("\n## Measurements\n\n")
        for measurement in item.measurements:
            value = "No value" if measurement.value is None else str(measurement.value)
            sections.append(
                f"- **{measurement.condition} / {measurement.metric}:** {value} "
                f"({measurement.unit}; {measurement.direction} is better; {measurement.status})\n"
                f"{indent(f'- Evidence: {measurement.evidence}', '  ')}\n"
            )
            for parent in measurement.parents:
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
    """Serialize one validated `ExplorationItem` into SQLite named-parameter bindings."""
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
        "experiment_tier": item.experiment_tier,
        "prior_experiment_tiers": json.dumps(item.prior_experiment_tiers, ensure_ascii=False),
        "required_units": item.required_units,
        "target_metrics": json.dumps(
            [target.model_dump(mode="json") for target in item.target_metrics],
            ensure_ascii=False,
        ),
        "experiment_result": item.experiment_result,
        "experiment_summary": item.experiment_summary,
        "measurements": json.dumps([measurement.model_dump(mode="json") for measurement in item.measurements], ensure_ascii=False),
        "analysis_summary": item.analysis_summary,
        "adopted_conditions": json.dumps(item.adopted_conditions, ensure_ascii=False),
    }


def item_from_row(row: sqlite3.Row) -> ExplorationItem:
    """Deserialize a SQLite `explorations` row into an `ExplorationItem`, migrating legacy single-parent entries."""
    fields = dict(row)
    for key in (
        "parent_exploration_ids",
        "experiment_commands",
        "prior_experiment_tiers",
        "target_metrics",
        "measurements",
        "adopted_conditions",
    ):
        if fields.get(key) is not None:
            fields[key] = json.loads(fields[key])
    for measurement in fields.get("measurements", []):
        if "parent" in measurement:
            parent = measurement.pop("parent")
            measurement.setdefault("parents", [] if parent is None else [parent])
    if "cleanup_pending" in fields:
        fields["cleanup_pending"] = bool(fields["cleanup_pending"])
    if fields.get("required_units") is None:
        fields["required_units"] = 1
    return ExplorationItem.model_validate(fields)


def require_record_file(path: Path) -> None:
    """Ensure `path` is an existing regular file with no symlink hops along its path."""
    path = path.absolute()
    if path.resolve(strict=True) != path or not S_ISREG(path.stat().st_mode):
        raise OSError(f"Expected a regular file at the assigned path, not a link or directory: {path}")


def truncate_record(path: Path, size: int) -> None:
    """Restore `path` to byte length `size` when rolling back an aborted `write_transaction`."""
    with path.open("r+b") as record:
        record.truncate(size)
