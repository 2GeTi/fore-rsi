# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable SQLite exploration lineage store and per-item Markdown progress files.

`ExplorationPool` owns `<session>/explorations/lineage.sqlite3` and each item's
`<id>-<label>/` directory (`record.md` and `progress.md`). Active workflows open the
pool in read-write mode to register items, record reviews and measurements, and publish
team slot occupancy; viewers such as `WorkProgressApp` and `write_task_report` read
consistent snapshots without mutating saved sessions.
"""

import builtins
import json
import math
import re
import sqlite3
import threading
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from os import SEEK_END
from os.path import samestat
from pathlib import Path
from stat import S_ISREG
from textwrap import indent
from typing import Literal
from urllib.parse import quote

from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    ValidationError,
    field_validator,
)
from rich.cells import cell_len

from forersi.utils.paths import replace_path, write_private_text
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    MetricTarget,
    StageEvaluationRecord,
)
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from forersi.workflow_runtimes.session_location import rebase_workspace_path_string
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "EXPLORATIONS_DIR_NAME",
    "EXPLORATION_DB_FILENAME",
    "EXPLORATION_RECORD_FILENAME",
    "PROGRESS_FILENAME",
    "ExplorationItem",
    "ExplorationItemStatus",
    "ExplorationPool",
    "ExplorationSubmission",
    "SessionProgress",
    "database_commit_token",
    "format_compact_duration",
    "format_seconds",
    "read_submission",
]

EXPLORATIONS_DIR_NAME = "explorations"
EXPLORATION_DB_FILENAME = "lineage.sqlite3"
EXPLORATION_RECORD_FILENAME = "record.md"
PROGRESS_FILENAME = "progress.md"
SQLITE_BUSY_TIMEOUT_SECONDS = 30.0
EXPECTED_EXPLORATION_COLUMNS = frozenset(
    {
        "exploration_id",
        "task_revision_number",
        "name",
        "description",
        "status",
        "parent_exploration_ids",
        "required_parent_exploration_id",
        "provisioned_from_parent_id",
        "code_workspace_path",
        "submitted_workspace_fingerprint",
        "verified_workspace_fingerprint",
        "experiment_spec",
        "experiment_result",
        "branch_stop_reason",
        "cleanup_pending",
        "reused_from",
        "started_at_seconds",
        "measured_at_seconds",
        "completed_at_seconds",
        "active_work_seconds",
        "active_work_started_at_seconds",
        "evaluation_step",
        "prior_stage_evaluations",
        "experiment_commands",
        "estimated_seconds",
        "prior_stage_durations",
        "prior_stage_unit_durations",
        "experiment_duration_seconds",
        "experiment_unit_seconds",
        "required_units",
        "target_metrics",
        "experiment_summary",
        "measurements",
        "analysis_summary",
        "adopted_conditions",
        "workgroup_name",
        "explorer_name",
        "explorer_model",
        "checker_name",
        "checker_model",
        "experimenter_name",
        "experimenter_model",
        "workflow_source",
    }
)
ADDITIVE_EXPLORATION_COLUMNS: dict[str, str] = {
    "required_parent_exploration_id": "TEXT",
    "provisioned_from_parent_id": "TEXT",
    "explorer_model": "TEXT",
    "checker_model": "TEXT",
    "experimenter_model": "TEXT",
    "workflow_source": "TEXT",
    "prior_stage_unit_durations": "TEXT NOT NULL DEFAULT '[]'",
    "experiment_unit_seconds": "INTEGER",
    "submitted_workspace_fingerprint": "TEXT",
    "verified_workspace_fingerprint": "TEXT",
    "active_work_seconds": "REAL",
    "active_work_started_at_seconds": "REAL",
}
UPDATE_EXPLORATION_SQL = """UPDATE explorations SET
    name=:name, description=:description, status=:status,
    branch_stop_reason=:branch_stop_reason, cleanup_pending=:cleanup_pending,
    reused_from=:reused_from,
    started_at_seconds=:started_at_seconds,
    measured_at_seconds=:measured_at_seconds,
    completed_at_seconds=:completed_at_seconds,
    active_work_seconds=:active_work_seconds,
    active_work_started_at_seconds=:active_work_started_at_seconds,
    evaluation_step=:evaluation_step,
    prior_stage_evaluations=:prior_stage_evaluations,
    task_revision_number=:task_revision_number, parent_exploration_ids=:parent_exploration_ids,
    required_parent_exploration_id=:required_parent_exploration_id,
    provisioned_from_parent_id=:provisioned_from_parent_id,
    code_workspace_path=:code_workspace_path,
    submitted_workspace_fingerprint=:submitted_workspace_fingerprint,
    verified_workspace_fingerprint=:verified_workspace_fingerprint,
    experiment_spec=:experiment_spec,
    experiment_commands=:experiment_commands, estimated_seconds=:estimated_seconds,
    prior_stage_durations=:prior_stage_durations,
    prior_stage_unit_durations=:prior_stage_unit_durations,
    experiment_duration_seconds=:experiment_duration_seconds,
    experiment_unit_seconds=:experiment_unit_seconds,
    required_units=:required_units, target_metrics=:target_metrics,
    experiment_result=:experiment_result, experiment_summary=:experiment_summary,
    measurements=:measurements, analysis_summary=:analysis_summary,
    adopted_conditions=:adopted_conditions,
    workgroup_name=:workgroup_name, explorer_name=:explorer_name, explorer_model=:explorer_model,
    checker_name=:checker_name, checker_model=:checker_model,
    experimenter_name=:experimenter_name, experimenter_model=:experimenter_model,
    workflow_source=:workflow_source
    WHERE exploration_id=:exploration_id"""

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

ACTIVE_EXPLORATION_STATUSES: frozenset[ExplorationItemStatus] = frozenset(
    {
        "pending_confirmation",
        "approved",
        "exploring",
        "queued_for_experiment",
        "experimenting",
    }
)


MAX_EXPLORATION_NAME_CELLS = 64


class ExplorationSubmission(BaseModel):
    """Proposed direction, parent references, and experiment specification submitted by an Explorer."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    name: SingleLineText = Field(
        max_length=160,
        description=(
            "Plain-language node title within 64 display cells (<= 32 Chinese characters or <= 64 "
            "English characters) stating clearly what mechanism is introduced or combined."
        ),
    )

    @field_validator("name")
    @classmethod
    def validate_card_name(cls, value: str) -> str:
        """Enforce `<= 64` display cells on node names so titles stay concise and readable."""
        width = cell_len(value)
        if width > MAX_EXPLORATION_NAME_CELLS:
            raise ValueError(
                f"Node `name` is {width} display cells ({value!r}); keep it <= {MAX_EXPLORATION_NAME_CELLS} "
                "display cells (at most 32 Chinese characters or 64 English characters) in plain "
                "natural words."
            )
        return value

    description: RequiredText = Field(
        description=(
            "Concise Markdown executive lead displayed at the top of `Work progress -> Proposal` "
            "(directly above the full detailed technical logic from `record.md`). Write 2-3 clear "
            "bullets or short sentences stating: (1) the concrete bottleneck or problem addressed, "
            "(2) the core mechanism change and intuitive reason it helps, and (3) how it is "
            "verified, while writing the full quantitative reasoning, architecture/algorithm logic, "
            "invariants, and stage-by-stage design in `record.md`."
        )
    )
    parent_exploration_ids: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Ordered direct parent IDs where `parent_exploration_ids[0]` is the primary parent "
            "whose checkout initializes the candidate workspace. The initial baseline has no parents."
        ),
    )
    code_workspace_path: RequiredText | None = Field(
        default=None,
        description="Absolute path of the source checkout, if one has been prepared.",
    )
    experiment_spec: RequiredText | None = Field(
        default=None,
        description=(
            "Experiment requirements and evaluation goal for the Experimenter (what to evaluate in "
            "code_workspace_path, target workload/conditions, configuration/entry points, and "
            "diagnostic or acceptance criteria); null when no experiment run is needed."
        ),
    )
    required_units: PositiveInt = Field(
        default=1,
        description="Number of units from experiment_resources.units required concurrently by the experiment.",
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
    exploration_record_path: Literal["record.md"] = Field(
        default=EXPLORATION_RECORD_FILENAME,
        description="Path within the item's directory to its Markdown plan, design notes, experiments and conclusions.",
    )
    status: ExplorationItemStatus = "pending_confirmation"
    branch_stop_reason: RequiredText | None = Field(
        default=None,
        description="Why the workflow stopped this branch early, independent of the item's status.",
    )
    cleanup_pending: bool = False
    reused_from: SingleLineText | None = Field(
        default=None,
        description="Source `<session> #<id>` when adopted from a `--reference` session.",
    )
    required_parent_exploration_id: SingleLineText | None = Field(
        default=None,
        description="Assigned continuation parent ID that must remain in `parent_exploration_ids` across updates and retries.",
    )
    provisioned_from_parent_id: SingleLineText | None = Field(
        default=None,
        description="Actual parent or ancestor exploration ID whose checkout materialized this node's starting workspace.",
    )
    started_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when work on this node began.",
    )
    measured_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when the latest evaluation completed.",
    )
    completed_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when this node settled (`mature`, `retired`, `rejected`).",
    )
    active_work_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Cumulative active work seconds spent executing turns, experiments, and reviews on this node (excluding parked/suspended idle spans).",
    )
    active_work_started_at_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Active session runtime in seconds when an in-flight turn or experiment span began on this node, or None when idle/settled.",
    )
    evaluation_step: PositiveInt | None = Field(
        default=None,
        description="1-based completion order of the latest evaluation across the session.",
    )
    prior_stage_evaluations: list[StageEvaluationRecord] = Field(
        default_factory=list,
        description="Archived stage evaluations preserved across `advance_experiment` iterations.",
    )
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands constructed and executed by the Experimenter.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description="Pre-run wall-clock runtime estimate in seconds determined by the Experimenter.",
    )
    prior_stage_durations: list[int] = Field(
        default_factory=list,
        description="Completed exploratory stage durations (in seconds) archived before the current stage.",
    )
    prior_stage_unit_durations: list[int] = Field(
        default_factory=list,
        description="Completed exploratory stage resource-unit-seconds archived before the current stage.",
    )
    experiment_duration_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Measured wall-clock duration in seconds of the latest completed experiment run.",
    )
    experiment_unit_seconds: int | None = Field(
        default=None,
        ge=0,
        description="Measured resource-unit-seconds (`wall_seconds * leased_units`) of the latest completed run.",
    )
    experiment_result: RequiredText | None = Field(
        default=None, description="The Experimenter's report for this evaluation."
    )
    experiment_summary: SingleLineText | None = Field(
        default=None, description="Short outcome label submitted with the experiment report."
    )
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    analysis_summary: RequiredText | None = None
    adopted_conditions: list[SingleLineText] = Field(default_factory=list)
    workgroup_name: SingleLineText | None = None
    explorer_name: SingleLineText | None = None
    explorer_model: SingleLineText | None = None
    checker_name: SingleLineText | None = None
    checker_model: SingleLineText | None = None
    experimenter_name: SingleLineText | None = None
    experimenter_model: SingleLineText | None = None
    workflow_source: SingleLineText | None = None
    submitted_workspace_fingerprint: SingleLineText | None = Field(
        default=None,
        description="Deterministic content fingerprint captured when implementation was submitted.",
    )
    verified_workspace_fingerprint: SingleLineText | None = Field(
        default=None,
        description="Deterministic content fingerprint captured when the latest measurement settled.",
    )

    def drifted_during_measurement(self) -> bool:
        """Return True when settled measurements lack a verified fingerprint after a submitted tree."""
        return (
            self.verified_workspace_fingerprint is None
            and self.submitted_workspace_fingerprint is not None
            and not self.cleanup_pending
            and any(m.status in ("valid", "reference") for m in self.measurements)
        )

    @property
    def adoptable_conditions(self) -> list[str]:
        """Return condition names whose reported metrics are all `valid`, in first-observed order.

        Consumed by `submit_next_action` and reporting views so Explorers only adopt
        workload conditions backed exclusively by valid measurements.
        """
        if not self.experiment_result:
            return []
        valid: dict[str, bool] = {}
        for measurement in self.measurements:
            condition = measurement.condition
            valid[condition] = valid.get(condition, True) and measurement.status == "valid"
        return [condition for condition, all_valid in valid.items() if all_valid]

    def total_experiment_seconds(self) -> int:
        """Return cumulative measured benchmark wall-clock seconds across all completed stages."""
        return sum(s for s in self.prior_stage_durations if s > 0) + (
            self.experiment_duration_seconds or 0
        )

    def total_experiment_unit_seconds(self) -> int:
        """Return cumulative measured resource-unit-seconds across all completed stages."""
        unit_scale = max(1, self.required_units)
        prior_units = 0
        for idx, stage_secs in enumerate(self.prior_stage_durations):
            stage_unit_secs = (
                self.prior_stage_unit_durations[idx]
                if idx < len(self.prior_stage_unit_durations)
                else 0
            )
            if stage_unit_secs > 0:
                prior_units += stage_unit_secs
            elif stage_secs > 0:
                prior_units += stage_secs * unit_scale
        latest_units = (
            self.experiment_unit_seconds
            if self.experiment_unit_seconds is not None
            else (self.experiment_duration_seconds or 0) * unit_scale
        )
        return prior_units + max(0, latest_units)

    def node_lifespan_seconds(self, current_elapsed_seconds: float | None = None) -> int | None:
        """Return session-clock lifespan from node creation to settlement (or live clock)."""
        if self.started_at_seconds is None:
            return None
        if self.status in ("mature", "retired", "rejected"):
            end_s = (
                self.completed_at_seconds
                if self.completed_at_seconds is not None
                else self.measured_at_seconds
            )
        else:
            end_s = (
                current_elapsed_seconds
                if current_elapsed_seconds is not None
                else self.measured_at_seconds
            )
        if end_s is None:
            return None
        raw_span = max(0.0, end_s - self.started_at_seconds)
        return max(1, round(raw_span)) if raw_span > 0.0 else 0

    def node_duration_seconds(self, current_elapsed_seconds: float | None = None) -> int | None:
        """Return active work seconds spent on this node, falling back to session lifespan for legacy rows.

        Always respects `total_experiment_seconds()` as the physical lower bound so externally
        relayed or fast-harness runs with explicit benchmark durations never under-report, while
        excluding idle/parked spans when `active_work_seconds` is tracked.
        """
        experiment_seconds = self.total_experiment_seconds()
        if self.active_work_seconds is not None:
            total_work = float(self.active_work_seconds)
            if (
                (
                    self.exploration_id == BASELINE_ID
                    or self.status not in ("mature", "retired", "rejected")
                )
                and self.active_work_started_at_seconds is not None
                and current_elapsed_seconds is not None
            ):
                total_work += max(
                    0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
                )
            work_secs = max(1, round(total_work)) if total_work > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            (
                self.exploration_id == BASELINE_ID
                or self.status not in ("mature", "retired", "rejected")
            )
            and self.active_work_started_at_seconds is not None
            and current_elapsed_seconds is not None
        ):
            live_delta = max(
                0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
            )
            work_secs = max(1, round(live_delta)) if live_delta > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            self.status in ("mature", "retired", "rejected")
            and self.reused_from
            and self.started_at_seconds is None
        ):
            return experiment_seconds if experiment_seconds > 0 else None
        lifespan_secs = self.node_lifespan_seconds(current_elapsed_seconds)
        if lifespan_secs is not None:
            return max(experiment_seconds, lifespan_secs)
        return experiment_seconds if experiment_seconds > 0 else None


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
    (`record.md`, `progress.md`, directory renames) with an `ExitStack`
    rollback log so SQLite rows and item files stay consistent on failure.
    """

    def __init__(
        self,
        workspace: Path,
        *,
        read_only: bool = False,
        elapsed_clock: Callable[[], float] | None = None,
    ) -> None:
        """Bind `<workspace>/explorations`, initializing SQLite tables unless `read_only` is True.

        Called in read-write mode by `TaskDefaultWorkflow.__init__` and in read-only mode
        by `WorkProgressApp` so inspecting a session never creates or alters files on disk.
        """
        self.workspace = workspace.resolve()
        self.directory = self.workspace / EXPLORATIONS_DIR_NAME
        self.database_path = self.directory / EXPLORATION_DB_FILENAME
        self.read_only = read_only
        self.elapsed_clock = elapsed_clock
        self.on_update: Callable[[], None] | None = None
        self.cache_lock = threading.RLock()
        self.cached_token: tuple[object, ...] | None = None
        self.cached_all_items: tuple[ExplorationItem, ...] = ()
        self.cached_items_by_id: dict[str, ExplorationItem] = {}
        self.cached_catalog: tuple[dict[str, object], ...] | None = None
        self.active_work_span_counts: dict[str, int] = {}
        self.closed_active_work_spans: dict[str, list[tuple[float, float]]] = {}
        self.last_explorer_slots: tuple[int, int | Literal["unlimited"]] | None = None
        self.last_explorer_slots_token: tuple[object, ...] | None = None
        self.last_experiment_blocker: tuple[str | None, str] | None = None
        self.last_experiment_blocker_token: tuple[object, ...] | None = None
        if not read_only:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.initialize_schema()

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

    @staticmethod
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

    # ------------------------------------------------------------------
    # Core graph mutations and queries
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
        a matching `<workspace_root>/<id>-<name>/` directory atomically inside the same transaction.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> allocate next numeric ID (or check explicit ID uniqueness)
                --> validate acyclic parent links --> [optional] allocate `<workspace_root>/<id>-<name>`
                --> stamp active-runtime timing & evaluation step --> INSERT row into `explorations`
                --> create `<id>-<name>/` with `record.md` and `progress.md`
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

            # Stage 2: Enforce DAG acyclicity, optionally allocate matching workspace, and insert row.
            validate_parent_links(database, exploration_id, exploration.parent_exploration_ids)
            directory = self.item_directory(exploration_id, exploration.name)
            updates: dict[str, object] = {"exploration_id": exploration_id}
            if exploration.code_workspace_path is None and workspace_root is not None:
                allocated_ws = allocate_item_workspace(workspace_root, directory.name, undo)
                updates["code_workspace_path"] = str(allocated_ws)
            now = self.sample_elapsed_seconds()
            is_prior_settled_reuse = bool(exploration.reused_from) and exploration.status in (
                "mature",
                "retired",
                "rejected",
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
                    and exploration_id != "0"
                ):
                    updates["evaluation_step"] = self.next_evaluation_step(database)
            if (
                exploration.status in ("mature", "retired", "rejected")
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
            database.execute(
                """INSERT INTO explorations
                   (exploration_id, task_revision_number, name, description, status, branch_stop_reason,
                    cleanup_pending, reused_from, started_at_seconds, measured_at_seconds,
                    completed_at_seconds, active_work_seconds, active_work_started_at_seconds,
                    evaluation_step, prior_stage_evaluations,
                    parent_exploration_ids, required_parent_exploration_id,
                    provisioned_from_parent_id, code_workspace_path,
                    submitted_workspace_fingerprint, verified_workspace_fingerprint,
                    experiment_spec,
                    experiment_commands, estimated_seconds, prior_stage_durations,
                    prior_stage_unit_durations, experiment_duration_seconds,
                    experiment_unit_seconds, required_units, target_metrics, experiment_result,
                    experiment_summary, measurements, analysis_summary, adopted_conditions,
                    workgroup_name, explorer_name, explorer_model, checker_name, checker_model,
                    experimenter_name, experimenter_model, workflow_source)
                   VALUES (:exploration_id, :task_revision_number, :name, :description, :status, :branch_stop_reason,
                           :cleanup_pending, :reused_from, :started_at_seconds, :measured_at_seconds,
                           :completed_at_seconds, :active_work_seconds, :active_work_started_at_seconds,
                           :evaluation_step, :prior_stage_evaluations,
                           :parent_exploration_ids, :required_parent_exploration_id,
                           :provisioned_from_parent_id, :code_workspace_path,
                           :submitted_workspace_fingerprint, :verified_workspace_fingerprint,
                           :experiment_spec,
                           :experiment_commands, :estimated_seconds, :prior_stage_durations,
                           :prior_stage_unit_durations, :experiment_duration_seconds,
                           :experiment_unit_seconds, :required_units, :target_metrics, :experiment_result,
                           :experiment_summary, :measurements, :analysis_summary, :adopted_conditions,
                           :workgroup_name, :explorer_name, :explorer_model, :checker_name, :checker_model,
                           :experimenter_name, :experimenter_model, :workflow_source)""",
                row_values(item),
            )

            # Stage 3: Materialize the item directory and initial Markdown records with LIFO rollback callbacks.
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
        if item.code_workspace_path is not None:
            exploration.code_workspace_path = item.code_workspace_path
        exploration.started_at_seconds = item.started_at_seconds
        exploration.measured_at_seconds = item.measured_at_seconds
        exploration.completed_at_seconds = item.completed_at_seconds
        exploration.active_work_seconds = item.active_work_seconds
        exploration.active_work_started_at_seconds = item.active_work_started_at_seconds
        exploration.evaluation_step = item.evaluation_step
        return exploration_id

    def restore_closed_active_work_spans(
        self,
        exploration_id: str,
        previous_intervals: list[tuple[float, float]],
    ) -> None:
        """Restore `closed_active_work_spans[exploration_id]` when a SQLite transaction rolls back."""
        if previous_intervals:
            self.closed_active_work_spans[exploration_id] = previous_intervals
        else:
            self.closed_active_work_spans.pop(exploration_id, None)

    def clear_open_active_work_spans(self) -> None:
        """Fold any open active-work spans from a prior process or pause into `active_work_seconds`."""
        if self.read_only:
            return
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
                        and item.status in ("mature", "retired", "rejected")
                        and item.completed_at_seconds is not None
                        and float(item.completed_at_seconds) >= float(span_start)
                        else now
                    )
                    delta = max(0.0, end_cap - float(span_start))
                    updates["active_work_seconds"] = round(
                        float(item.active_work_seconds or 0.0) + delta, 3
                    )
                updated = item.model_copy(update=updates)
                database.execute(
                    "UPDATE explorations "
                    "SET active_work_seconds = ?, active_work_started_at_seconds = ? "
                    "WHERE exploration_id = ?",
                    (
                        updated.active_work_seconds,
                        updated.active_work_started_at_seconds,
                        exploration_id,
                    ),
                )
                directory = self.item_directory(exploration_id, updated.name)
                progress = directory / PROGRESS_FILENAME
                if progress.is_file():
                    before, after = progress_markdown(item), progress_markdown(updated)
                    if before != after:
                        write_private_text(progress, after)
                        undo.callback(write_private_text, progress, before)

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
        previous_count = self.active_work_span_counts.get(exploration_id, 0)
        start_ts = (
            float(started_at_elapsed)
            if started_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        if previous_count > 0:
            if started_at_elapsed is not None and start_ts is not None and math.isfinite(start_ts):
                self.extend_active_work_span_start(
                    exploration_id,
                    start_ts,
                    allow_settled=allow_settled,
                )
            self.active_work_span_counts[exploration_id] = previous_count + 1
            return
        with suppress(FileNotFoundError), self.write_transaction(notify=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if not allow_settled and item.status in ("mature", "retired", "rejected"):
                return
            previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
            self.active_work_span_counts[exploration_id] = 1

            def restore_begin_state() -> None:
                self.active_work_span_counts.pop(exploration_id, None)
                self.restore_closed_active_work_spans(exploration_id, previous_intervals)

            undo.callback(restore_begin_state)
            if start_ts is not None and math.isfinite(start_ts):
                requested_start = round(max(0.0, start_ts), 3)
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
                    self.closed_active_work_spans[exploration_id] = merged_intervals
                updates: dict[str, object] = {}
                if item.active_work_started_at_seconds is None:
                    updates["active_work_started_at_seconds"] = open_start
                if pre_credit > 0.0:
                    updates["active_work_seconds"] = round(
                        float(item.active_work_seconds or 0.0) + pre_credit, 3
                    )
                if (
                    (
                        item.reused_from is None
                        or item.status not in ("mature", "retired", "rejected")
                    )
                    and item.started_at_seconds is not None
                    and requested_start < float(item.started_at_seconds)
                ):
                    updates["started_at_seconds"] = requested_start
                if updates:
                    updated = item.model_copy(update=updates)
                    database.execute(
                        "UPDATE explorations SET "
                        "active_work_seconds = ?, "
                        "active_work_started_at_seconds = ?, "
                        "started_at_seconds = ? "
                        "WHERE exploration_id = ?",
                        (
                            updated.active_work_seconds,
                            updated.active_work_started_at_seconds,
                            updated.started_at_seconds,
                            exploration_id,
                        ),
                    )
                    if pre_credit > 0.0:
                        directory = self.item_directory(exploration_id, updated.name)
                        progress = directory / PROGRESS_FILENAME
                        if progress.is_file():
                            before, after = progress_markdown(item), progress_markdown(updated)
                            if before != after:
                                write_private_text(progress, after)
                                undo.callback(write_private_text, progress, before)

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
                not allow_settled and item.status in ("mature", "retired", "rejected")
            ) or item.active_work_started_at_seconds is None:
                return
            current_open = float(item.active_work_started_at_seconds)
            if requested_start >= current_open:
                return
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
                self.closed_active_work_spans[exploration_id] = merged_intervals
            updates: dict[str, object] = {"active_work_started_at_seconds": new_open}
            if pre_credit > 0.0:
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + pre_credit, 3
                )
            if (
                (item.reused_from is None or item.status not in ("mature", "retired", "rejected"))
                and item.started_at_seconds is not None
                and requested_start < float(item.started_at_seconds)
            ):
                updates["started_at_seconds"] = requested_start
            updated = item.model_copy(update=updates)
            database.execute(
                "UPDATE explorations SET "
                "active_work_seconds = ?, "
                "active_work_started_at_seconds = ?, "
                "started_at_seconds = ? "
                "WHERE exploration_id = ? "
                "AND active_work_started_at_seconds IS NOT NULL",
                (
                    updated.active_work_seconds,
                    updated.active_work_started_at_seconds,
                    updated.started_at_seconds,
                    exploration_id,
                ),
            )
            if pre_credit > 0.0:
                directory = self.item_directory(exploration_id, updated.name)
                progress = directory / PROGRESS_FILENAME
                if progress.is_file():
                    before, after = progress_markdown(item), progress_markdown(updated)
                    if before != after:
                        write_private_text(progress, after)
                        undo.callback(write_private_text, progress, before)

    def end_active_work_span(
        self,
        exploration_id: str | None,
        *,
        ended_at_elapsed: float | None = None,
    ) -> None:
        """Close one reference on `exploration_id`'s 1D active-work span; credit only on `1 -> 0`."""
        if not exploration_id or self.read_only:
            return
        current_count = self.active_work_span_counts.get(exploration_id, 0)
        remaining = max(0, current_count - 1)
        if remaining > 0:
            self.active_work_span_counts[exploration_id] = remaining
            return
        end_ts = (
            float(ended_at_elapsed)
            if ended_at_elapsed is not None
            else self.sample_elapsed_seconds()
        )
        previous_intervals = list(self.closed_active_work_spans.get(exploration_id, ()))
        self.active_work_span_counts.pop(exploration_id, None)

        def restore_span_state() -> None:
            if current_count > 0:
                self.active_work_span_counts[exploration_id] = current_count
            self.restore_closed_active_work_spans(exploration_id, previous_intervals)

        with suppress(FileNotFoundError), self.write_transaction() as (database, undo):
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
                self.closed_active_work_spans[exploration_id] = merged_intervals
                updates["active_work_seconds"] = round(
                    float(item.active_work_seconds or 0.0) + claimed, 3
                )
            updated = item.model_copy(update=updates)
            database.execute(
                "UPDATE explorations "
                "SET active_work_seconds = ?, active_work_started_at_seconds = ? "
                "WHERE exploration_id = ?",
                (
                    updated.active_work_seconds,
                    updated.active_work_started_at_seconds,
                    exploration_id,
                ),
            )
            directory = self.item_directory(exploration_id, updated.name)
            progress = directory / PROGRESS_FILENAME
            if progress.is_file():
                before, after = progress_markdown(item), progress_markdown(updated)
                if before != after:
                    write_private_text(progress, after)
                    undo.callback(write_private_text, progress, before)

    def claim_active_work_segment(
        self,
        exploration_id: str,
        started_clock: float,
        ended_clock: float,
        *,
        max_seconds: float | None = None,
        earliest_started_at: float | None = None,
        notify: bool = True,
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
            if exploration_id != BASELINE_ID and item.status in ("mature", "retired", "rejected"):
                if (
                    item.completed_at_seconds is None
                    or float(item.completed_at_seconds) <= segment_start
                ):
                    return 0.0
                segment_end = min(segment_end, float(item.completed_at_seconds))
                if segment_end <= segment_start:
                    return 0.0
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
            if (
                item.reused_from is None or item.status not in ("mature", "retired", "rejected")
            ) and item.started_at_seconds is not None:
                clamped_start = round(max(0.0, backdate_ref), 3)
                if clamped_start < float(item.started_at_seconds):
                    updates["started_at_seconds"] = clamped_start
            updated = item.model_copy(update=updates)
            database.execute(
                "UPDATE explorations "
                "SET active_work_seconds = ?, started_at_seconds = ? "
                "WHERE exploration_id = ?",
                (updated.active_work_seconds, updated.started_at_seconds, exploration_id),
            )
            directory = self.item_directory(exploration_id, updated.name)
            progress = directory / PROGRESS_FILENAME
            if progress.is_file():
                before, after = progress_markdown(item), progress_markdown(updated)
                if before != after:
                    write_private_text(progress, after)
                    undo.callback(write_private_text, progress, before)
            return claimed
        return 0.0

    def record_active_work_seconds(
        self,
        exploration_id: str,
        duration_seconds: float,
        *,
        notify: bool = True,
        earliest_started_at: float | None = None,
    ) -> None:
        """Atomically accumulate active work seconds on `exploration_id` and sync `progress.md`."""
        delta = float(duration_seconds)
        if not math.isfinite(delta) or delta <= 0.0:
            return
        with self.write_transaction(notify=notify) as (database, undo):
            try:
                item = self.fetch_item(database, exploration_id)
            except FileNotFoundError as exc:
                raise KeyError(f"Unknown exploration_id: {exploration_id}") from exc
            updates: dict[str, object] = {
                "active_work_seconds": round(float(item.active_work_seconds or 0.0) + delta, 3)
            }
            if (
                earliest_started_at is not None
                and math.isfinite(earliest_started_at)
                and (
                    item.reused_from is None or item.status not in ("mature", "retired", "rejected")
                )
                and item.started_at_seconds is not None
            ):
                clamped_start = round(max(0.0, float(earliest_started_at)), 3)
                if clamped_start < float(item.started_at_seconds):
                    updates["started_at_seconds"] = clamped_start
            updated = item.model_copy(update=updates)
            database.execute(
                "UPDATE explorations "
                "SET active_work_seconds = ?, started_at_seconds = ? "
                "WHERE exploration_id = ?",
                (updated.active_work_seconds, updated.started_at_seconds, exploration_id),
            )
            directory = self.item_directory(exploration_id, updated.name)
            progress = directory / PROGRESS_FILENAME
            if progress.is_file():
                before, after = progress_markdown(item), progress_markdown(updated)
                if before != after:
                    write_private_text(progress, after)
                    undo.callback(write_private_text, progress, before)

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
                --> stamp evaluation completion / node settlement timing --> UPDATE `explorations` row
                --> rename item directory if `name` changed --> rewrite `progress.md` if changed
                --> append `record_entry` and attributed follow-ups on ancestor items
                --> COMMIT (or truncate/restore files via `ExitStack`) --> fire `on_update`
        """
        if not (changes or fields or record_entry or parent_entries):
            return self.get(exploration_id)
        with self.write_transaction() as (database, undo):
            # Stage 1: Merge requested field updates and validate invariants against the current row.
            item = self.fetch_item(database, exploration_id)
            merged_changes: dict[str, object] = {**(changes or {}), **fields}
            now = self.sample_elapsed_seconds()
            is_prior_settled_reuse = bool(
                merged_changes.get("reused_from", item.reused_from)
            ) and item.status in ("mature", "retired", "rejected")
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
                }
            )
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
                    and exploration_id != "0"
                ):
                    timing_patches["evaluation_step"] = self.next_evaluation_step(database)
            if candidate.status in ("mature", "retired", "rejected"):
                if (
                    item.status not in ("mature", "retired", "rejected")
                    and "completed_at_seconds" not in merged_changes
                    and not is_prior_settled_reuse
                    and now is not None
                ):
                    raw_meas = timing_patches.get(
                        "measured_at_seconds", candidate.measured_at_seconds
                    )
                    meas_ref = float(raw_meas) if isinstance(raw_meas, int | float) else 0.0
                    timing_patches["completed_at_seconds"] = round(
                        max(now, meas_ref, candidate.started_at_seconds or 0.0), 3
                    )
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
                    if previous_span_count > 0:
                        self.active_work_span_counts[exploration_id] = previous_span_count
                    self.restore_closed_active_work_spans(exploration_id, previous_intervals)

                undo.callback(restore_settle_spans)
            updated = candidate.model_copy(update=timing_patches) if timing_patches else candidate
            if updated.parent_exploration_ids != item.parent_exploration_ids:
                validate_parent_links(database, exploration_id, updated.parent_exploration_ids)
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
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            # Stage 3: Synchronize the item directory, `progress.md`, and appended `record.md` entries.
            previous = self.item_directory(exploration_id, item.name)
            directory = self.item_directory(exploration_id, updated.name)
            if directory != previous:
                replace_path(previous, directory)
                undo.callback(replace_path, directory, previous)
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
                self.append_record_file(
                    parent_directory / EXPLORATION_RECORD_FILENAME,
                    (f"\n**Follow-up from [exploration #{exploration_id}]({link}):**\n\n{entry}\n"),
                    undo,
                )
        return updated

    def append_record(self, exploration_id: str, record_entry: str) -> None:
        """Append Markdown working notes to `record.md` under SQLite's write lock.

        Called by `ExplorationSubflow`, `ExperimentSubflow`, and `CheckerAgent` to log
        review verdicts, resource grants, and stop-condition evaluations in place without
        triggering `report.md` rebuilds or invalidating in-memory item caches.
        """
        with self.write_transaction(notify=False, invalidate_items=False) as (database, undo):
            item = self.fetch_item(database, exploration_id)
            path = self.item_directory(exploration_id, item.name) / EXPLORATION_RECORD_FILENAME
            self.append_record_file(path, record_entry, undo)

    def get(self, exploration_id: str) -> ExplorationItem:
        """Fetch one registered `ExplorationItem` by ID, raising `FileNotFoundError` if absent."""
        with self.cache_lock:
            self.refresh_snapshot_cache(require_db=True)
            cached = self.cached_items_by_id.get(exploration_id)
            if cached is None:
                raise FileNotFoundError(
                    f"Exploration {exploration_id!r} not found in {self.directory}"
                )
            return cached.model_copy(deep=True)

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

    def list(
        self,
        task_revision_number: int | None = None,
        *,
        statuses: Collection[ExplorationItemStatus] | None = None,
    ) -> list[ExplorationItem]:
        """Return matching exploration items in numeric-then-lexical ID order, or `[]` if no DB exists yet.

        Consumed by `TaskDefaultWorkflow.finalize_progress`, `write_task_report`, and
        `submit_exploration_item` workspace-claim checks.
        """
        with self.cache_lock:
            try:
                items = self.refresh_snapshot_cache(require_db=False)
            except FileNotFoundError:
                return []
            return [
                item.model_copy(deep=True)
                for item in items
                if (
                    task_revision_number is None
                    or item.task_revision_number == task_revision_number
                )
                and (statuses is None or item.status in statuses)
            ]

    def is_empty(self) -> bool:
        """Return True when no exploration items (including baseline `#0`) have been registered yet."""
        with self.cache_lock:
            items = self.refresh_snapshot_cache(require_db=False)
            return len(items) == 0

    def archived_attempt_count(
        self,
        exploration_id: str,
        *,
        name: str | None = None,
    ) -> int:
        """Return the number of archived failed `experiment_report.attempt-*.json` files for `exploration_id`."""
        item_name = name if name is not None else self.get(exploration_id).name
        item_dir = self.item_directory(exploration_id, item_name)
        if not item_dir.is_dir():
            return 0
        return sum(1 for _ in item_dir.glob("experiment_report.attempt-*.json"))

    def prepare_experiment_retry(
        self,
        exploration_id: str,
        *,
        experiment_spec: str,
        record_entry: str,
        required_units: int | None = None,
        target_metrics: builtins.list[MetricTarget] | None = None,
        parent_exploration_ids: builtins.list[str] | None = None,
        submitted_workspace_fingerprint: str | None = None,
        parent_entries: Mapping[str, str] | None = None,
    ) -> ExplorationItem:
        """Archive an item's failed `experiment_report.json` and reset its state for a measurement retry.

        Called by `submit_exploration_update` when `#0` or an unfinalized candidate item revises
        its `experiment_spec` or workspace setup (`action='retry_experiment'`).

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> verify `not cleanup_pending` & unfinalized
                --> validate any updated `parent_exploration_ids` & `parent_entries`
                --> clear prior commands/estimate/report/measurements & set `status="exploring"`
                --> rename existing `experiment_report.json` to `experiment_report.attempt-<k>.json`
                --> rewrite `progress.md`, append `record_entry`, & append ancestor notes
                --> COMMIT --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if item.cleanup_pending:
                raise ValueError("Confirm resource cleanup before retrying this experiment.")
            if item.status in ("mature", "retired"):
                raise ValueError(
                    f"Cannot retry finalized exploration {exploration_id!r} (status={item.status!r})."
                )
            changes: dict[str, object] = {
                "status": "exploring",
                "experiment_spec": experiment_spec,
                "experiment_commands": [],
                "estimated_seconds": None,
                "experiment_duration_seconds": None,
                "experiment_unit_seconds": None,
                "measured_at_seconds": None,
                "completed_at_seconds": None,
                "evaluation_step": None,
                "experiment_result": None,
                "experiment_summary": None,
                "measurements": [],
                "analysis_summary": None,
                "adopted_conditions": [],
                "submitted_workspace_fingerprint": submitted_workspace_fingerprint,
                "verified_workspace_fingerprint": None,
            }
            if required_units is not None:
                changes["required_units"] = required_units
            if target_metrics is not None:
                changes["target_metrics"] = target_metrics
            if parent_exploration_ids is not None:
                changes["parent_exploration_ids"] = parent_exploration_ids
            updated = ExplorationItem.model_validate(
                {**item.model_dump(), **changes, "exploration_id": exploration_id}
            )
            if updated.parent_exploration_ids != item.parent_exploration_ids:
                validate_parent_links(database, exploration_id, updated.parent_exploration_ids)
            parents = {}
            if parent_entries:
                ancestors = ancestor_ids_for_parents(database, updated.parent_exploration_ids)
                for parent_id, entry in parent_entries.items():
                    if parent_id not in ancestors:
                        raise ValueError(
                            f"Exploration {parent_id!r} is not an ancestor of {exploration_id!r}."
                        )
                    parents[parent_id] = self.fetch_item(database, parent_id), entry
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            directory = self.item_directory(exploration_id, updated.name)
            report_file = directory / EXPERIMENT_REPORT_FILENAME
            report_md = directory / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            if report_file.exists() or report_md.exists():
                attempt = 1
                while (directory / f"experiment_report.attempt-{attempt}.json").exists() or (
                    directory / f"experiment_report.attempt-{attempt}.md"
                ).exists():
                    attempt += 1
                if report_file.exists():
                    archived = directory / f"experiment_report.attempt-{attempt}.json"
                    replace_path(report_file, archived)
                    undo.callback(replace_path, archived, report_file)
                if report_md.exists():
                    archived_md = directory / f"experiment_report.attempt-{attempt}.md"
                    replace_path(report_md, archived_md)
                    undo.callback(replace_path, archived_md, report_md)

            progress = directory / PROGRESS_FILENAME
            before, after = progress_markdown(item), progress_markdown(updated)
            if before != after:
                write_private_text(progress, after)
                undo.callback(write_private_text, progress, before)
            if record_entry:
                self.append_record_file(directory / EXPLORATION_RECORD_FILENAME, record_entry, undo)
            for parent_id, (parent, entry) in parents.items():
                parent_directory = self.item_directory(parent_id, parent.name)
                link = f"../{quote(directory.name)}/{EXPLORATION_RECORD_FILENAME}"
                self.append_record_file(
                    parent_directory / EXPLORATION_RECORD_FILENAME,
                    (f"\n**Follow-up from [exploration #{exploration_id}]({link}):**\n\n{entry}\n"),
                    undo,
                )
        return updated

    def advance_experiment_stage(self, exploration_id: str) -> ExplorationItem:
        """Archive a completed stage and reopen `exploration_id` for another in-node iteration.

        Called by `ExplorationSubflow` when `action == "advance_experiment"` so a single lineage
        node can iterate across multiple `explore -> experiment` stages in place—spanning unmeasured
        architectural/refactoring milestones (`experiment_result is None`), fast screening slices,
        diagnostic refinements, and full task evaluations without spawning extra nodes.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> verify `not cleanup_pending` & unfinalized
                --> append stage duration (`0` when unmeasured) to `prior_stage_durations` & reset active report fields
                --> rename `experiment_report.{json,md}` (when present) to `experiment_report.stage-<k>-<tag>.{json,md}`
                --> append stage summary note to `record.md` & rewrite `progress.md`
                --> COMMIT --> fire `on_update`
        """
        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            if item.cleanup_pending:
                raise ValueError(
                    "Confirm resource cleanup before advancing this exploration to a follow-up stage."
                )
            if item.status in ("mature", "retired"):
                raise ValueError(
                    f"Cannot advance finalized exploration {exploration_id!r} (status={item.status!r})."
                )

            had_experiment = item.experiment_result is not None
            stage_seconds = (
                (
                    item.experiment_duration_seconds
                    if item.experiment_duration_seconds is not None
                    else (item.estimated_seconds or 0)
                )
                if had_experiment
                else 0
            )
            stage_unit_seconds = (
                (
                    item.experiment_unit_seconds
                    if item.experiment_unit_seconds is not None
                    else stage_seconds * max(1, item.required_units)
                )
                if had_experiment
                else 0
            )
            stage_number = len(item.prior_stage_durations) + 1
            padded_prior_units = [
                *item.prior_stage_unit_durations,
                *(
                    item.prior_stage_durations[i] * max(1, item.required_units)
                    for i in range(
                        len(item.prior_stage_unit_durations), len(item.prior_stage_durations)
                    )
                ),
            ]
            prior_evals = list(item.prior_stage_evaluations)
            if had_experiment and item.measurements:
                prior_evals.append(
                    StageEvaluationRecord(
                        stage=stage_number,
                        duration_seconds=stage_seconds,
                        measured_at_seconds=item.measured_at_seconds,
                        evaluation_step=item.evaluation_step,
                        measurements=list(item.measurements),
                    )
                )
            changes: dict[str, object] = {
                "status": "exploring",
                "experiment_spec": None,
                "experiment_commands": [],
                "estimated_seconds": None,
                "experiment_duration_seconds": None,
                "experiment_unit_seconds": None,
                "measured_at_seconds": None,
                "completed_at_seconds": None,
                "evaluation_step": None,
                "prior_stage_durations": [*item.prior_stage_durations, stage_seconds],
                "prior_stage_unit_durations": [*padded_prior_units, stage_unit_seconds],
                "prior_stage_evaluations": prior_evals,
                "experiment_result": None,
                "experiment_summary": None,
                "measurements": [],
                "analysis_summary": None,
                "adopted_conditions": [],
                "submitted_workspace_fingerprint": None,
                "verified_workspace_fingerprint": None,
            }
            updated = ExplorationItem.model_validate(
                {**item.model_dump(), **changes, "exploration_id": exploration_id}
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            directory = self.item_directory(exploration_id, updated.name)
            report_file = directory / EXPERIMENT_REPORT_FILENAME
            report_md = directory / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            archived_name: str | None = None
            if report_file.exists() or report_md.exists():
                tag = f"{stage_seconds}s" if stage_seconds > 0 else "exploratory"
                stem = f"experiment_report.stage-{stage_number}-{tag}"
                archived_stem = stem
                suffix = 2
                while (directory / f"{archived_stem}.json").exists() or (
                    directory / f"{archived_stem}.md"
                ).exists():
                    archived_stem = f"{stem}-{suffix}"
                    suffix += 1
                if report_file.exists():
                    archived = directory / f"{archived_stem}.json"
                    replace_path(report_file, archived)
                    undo.callback(replace_path, archived, report_file)
                    archived_name = archived.name
                if report_md.exists():
                    archived_md = directory / f"{archived_stem}.md"
                    replace_path(report_md, archived_md)
                    undo.callback(replace_path, archived_md, report_md)
                    if archived_name is None:
                        archived_name = archived_md.name

            if had_experiment:
                archive_summary = (
                    item.experiment_summary
                    or item.analysis_summary
                    or "Completed exploratory stage"
                )
                duration_note = f" ({format_seconds(stage_seconds)})" if stage_seconds > 0 else ""
            else:
                archive_summary = (
                    item.analysis_summary or "Completed unmeasured implementation stage"
                )
                duration_note = " (unmeasured milestone)"
            archive_lines = [
                f"\n**Archived stage {stage_number}{duration_note} summary:** {archive_summary}"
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

    def invalidate_measurements(
        self,
        exploration_id: str,
        reason: str,
        *,
        conditions: Collection[str] | None = None,
    ) -> builtins.list[str]:
        """Mark distorted `"valid"` or `"reference"` measurements on `exploration_id` as `"failed"`.

        Called by `Watchdog` (`submit_watchdog_report`) or `Checker` (`submit_publication_check`)
        whenever a recorded measurement violated completed-workload parity, suffered timeout/grace
        truncation, or loaded the wrong binary—purging distorted numbers from `best_value`,
        `best_reference_value`, near-winner excavation, and progress charts in one transaction
        while preserving the raw reading inside `evidence` and `record.md`.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> rewrite matching `"valid"`/`"reference"` rows to `status="failed", value=None`
                --> strip invalidated conditions from `adopted_conditions`
                --> append audit note to `record.md` & rewrite `progress.md`
                --> COMMIT --> fire `on_update`
        """
        clean_reason = " ".join(reason.split()).strip()
        if not clean_reason:
            raise ValueError("Measurement invalidation requires a non-empty reason.")
        target_conds = (
            {c.strip() for c in conditions if c and c.strip()} if conditions is not None else None
        )

        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, exploration_id)
            affected_conditions: list[str] = []

            def invalidate_rows(
                rows: Sequence[ExperimentMetricResult],
            ) -> tuple[list[ExperimentMetricResult], bool]:
                changed = False
                rewritten: list[ExperimentMetricResult] = []
                for row in rows:
                    if row.status in ("valid", "reference") and (
                        target_conds is None or row.condition in target_conds
                    ):
                        changed = True
                        if row.condition not in affected_conditions:
                            affected_conditions.append(row.condition)
                        prior_val = (
                            f"{row.value} {row.unit}".strip()
                            if row.value is not None
                            else row.status
                        )
                        tag = f"[invalidated {row.status} ({prior_val}): {clean_reason}]"
                        ev = row.evidence or ""
                        new_ev = ev if tag in ev else f"{ev} {tag}".strip()
                        rewritten.append(
                            row.model_copy(
                                update={
                                    "status": "failed",
                                    "value": None,
                                    "evidence": new_ev,
                                }
                            )
                        )
                    else:
                        rewritten.append(row)
                return rewritten, changed

            new_measurements, active_changed = invalidate_rows(item.measurements)
            new_prior_evals: list[StageEvaluationRecord] = []
            prior_changed = False
            for stage_rec in item.prior_stage_evaluations:
                stage_rows, stage_mod = invalidate_rows(stage_rec.measurements)
                if stage_mod:
                    prior_changed = True
                    new_prior_evals.append(
                        stage_rec.model_copy(update={"measurements": stage_rows})
                    )
                else:
                    new_prior_evals.append(stage_rec)

            if not active_changed and not prior_changed:
                return []

            affected_set = set(affected_conditions)
            remaining_adopted = [c for c in item.adopted_conditions if c not in affected_set]
            new_status = item.status
            new_stop_reason = item.branch_stop_reason
            if (
                exploration_id != BASELINE_ID
                and item.status == "mature"
                and bool(new_measurements)
                and not remaining_adopted
                and not any(m.status == "valid" for m in new_measurements)
            ):
                new_status = "retired"
                if not new_stop_reason:
                    new_stop_reason = (
                        f"Demoted after all valid measurements were invalidated: {clean_reason}"
                    )
            remaining_verified_fp = (
                item.verified_workspace_fingerprint
                if any(m.status in ("valid", "reference") for m in new_measurements)
                else None
            )
            updated = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    "exploration_id": exploration_id,
                    "status": new_status,
                    "branch_stop_reason": new_stop_reason,
                    "measurements": new_measurements,
                    "prior_stage_evaluations": new_prior_evals,
                    "adopted_conditions": remaining_adopted,
                    "verified_workspace_fingerprint": remaining_verified_fp,
                }
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            directory = self.item_directory(exploration_id, updated.name)
            if active_changed:
                report_json = directory / EXPERIMENT_REPORT_FILENAME
                if report_json.is_file():
                    with suppress(OSError, ValueError):
                        before_json = report_json.read_text(encoding="utf-8")
                        parsed_json = json.loads(before_json)
                        if isinstance(parsed_json, dict):
                            parsed_json["measurements"] = [
                                m.model_dump(mode="json") for m in new_measurements
                            ]
                            after_json = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False) + "\n"
                            )
                            if after_json != before_json:
                                write_private_text(report_json, after_json)
                                undo.callback(write_private_text, report_json, before_json)
            if prior_changed:
                stage_by_num = {rec.stage: rec.measurements for rec in new_prior_evals}
                for stage_num, stage_rows in stage_by_num.items():
                    for stage_file in sorted(
                        directory.glob(f"experiment_report.stage-{stage_num}-*.json")
                    ):
                        with suppress(OSError, ValueError):
                            before_stage = stage_file.read_text(encoding="utf-8")
                            parsed_stage = json.loads(before_stage)
                            if isinstance(parsed_stage, dict):
                                parsed_stage["measurements"] = [
                                    m.model_dump(mode="json") for m in stage_rows
                                ]
                                after_stage = (
                                    json.dumps(parsed_stage, indent=2, ensure_ascii=False) + "\n"
                                )
                                if after_stage != before_stage:
                                    write_private_text(stage_file, after_stage)
                                    undo.callback(write_private_text, stage_file, before_stage)
            cond_txt = ", ".join(f"`{c}`" for c in affected_conditions)
            self.append_record_file(
                directory / EXPLORATION_RECORD_FILENAME,
                f"\n**Measurements invalidated to `failed` ({cond_txt}):** {clean_reason}\n",
                undo,
            )
            progress = directory / PROGRESS_FILENAME
            before, after = progress_markdown(item), progress_markdown(updated)
            if before != after:
                write_private_text(progress, after)
                undo.callback(write_private_text, progress, before)
        return affected_conditions

    def demote_mature_item(
        self,
        exploration_id: str,
        reason: str,
    ) -> bool:
        """Demote a tainted non-`#0` `'mature'` node to `'retired'` and purge active valid/reference readings.

        Called by `Watchdog` (`apply_verified_intervention`) after blind `Checker` verification
        whenever a `'mature'` promotion (including `adopted_conditions=[]` foundations or qualitative
        `design` milestones) violated task or `operator_intent.md` contracts, copied precompiled
        artifacts instead of editable source, leaked evaluation splits, or failed deliverable craft.

        Write flow (atomic across SQLite and item files):
            BEGIN IMMEDIATE --> verify `exploration_id != '0'` and `item.status == 'mature'`
                --> downgrade any `'valid'` / `'reference'` measurements to `status='failed', value=None`
                --> set `status='retired'`, `adopted_conditions=[]`, and `branch_stop_reason`
                --> rewrite `experiment_report*.json`, append audit note to `record.md`, rewrite `progress.md`
                --> COMMIT --> fire `on_update`
        """
        clean_id = exploration_id.strip().lstrip("#").strip()
        if not clean_id or clean_id == BASELINE_ID:
            raise ValueError(
                "Cannot demote baseline '#0'; re-seed or repair the baseline checkout instead."
            )
        clean_reason = " ".join(reason.split()).strip()
        if not clean_reason:
            raise ValueError("Mature-node demotion requires a non-empty reason.")

        with self.write_transaction() as (database, undo):
            item = self.fetch_item(database, clean_id)
            if item.status != "mature":
                return False

            def demote_rows(
                rows: Sequence[ExperimentMetricResult],
            ) -> tuple[list[ExperimentMetricResult], bool]:
                changed = False
                rewritten: list[ExperimentMetricResult] = []
                for row in rows:
                    if row.status in ("valid", "reference"):
                        changed = True
                        prior_value = (
                            f"{row.value} {row.unit}".strip()
                            if row.value is not None
                            else row.status
                        )
                        tag = f"[demoted mature {row.status} ({prior_value}): {clean_reason}]"
                        evidence = row.evidence or ""
                        updated_evidence = (
                            evidence if tag in evidence else f"{evidence} {tag}".strip()
                        )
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

            new_measurements, active_changed = demote_rows(item.measurements)
            updated_prior_evaluations: list[StageEvaluationRecord] = []
            prior_changed = False
            for stage_record in item.prior_stage_evaluations:
                stage_rows, stage_modified = demote_rows(stage_record.measurements)
                if stage_modified:
                    prior_changed = True
                    updated_prior_evaluations.append(
                        stage_record.model_copy(update={"measurements": stage_rows})
                    )
                else:
                    updated_prior_evaluations.append(stage_record)

            new_stop_reason = (
                item.branch_stop_reason
                or f"Demoted from mature after quality/contract audit: {clean_reason}"
            )
            updated = ExplorationItem.model_validate(
                {
                    **item.model_dump(),
                    "exploration_id": clean_id,
                    "status": "retired",
                    "branch_stop_reason": new_stop_reason,
                    "measurements": new_measurements,
                    "prior_stage_evaluations": updated_prior_evaluations,
                    "adopted_conditions": [],
                }
            )
            database.execute(UPDATE_EXPLORATION_SQL, row_values(updated))

            directory = self.item_directory(clean_id, updated.name)
            if active_changed:
                report_json = directory / EXPERIMENT_REPORT_FILENAME
                if report_json.is_file():
                    with suppress(OSError, ValueError):
                        before_json = report_json.read_text(encoding="utf-8")
                        parsed_json = json.loads(before_json)
                        if isinstance(parsed_json, dict):
                            parsed_json["measurements"] = [
                                metric.model_dump(mode="json") for metric in new_measurements
                            ]
                            after_json = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False) + "\n"
                            )
                            if after_json != before_json:
                                write_private_text(report_json, after_json)
                                undo.callback(write_private_text, report_json, before_json)
            if prior_changed:
                stages_by_number = {
                    record.stage: record.measurements for record in updated_prior_evaluations
                }
                for stage_number, stage_rows in stages_by_number.items():
                    for stage_file in sorted(
                        directory.glob(f"experiment_report.stage-{stage_number}-*.json")
                    ):
                        with suppress(OSError, ValueError):
                            before_stage_json = stage_file.read_text(encoding="utf-8")
                            parsed_stage_json = json.loads(before_stage_json)
                            if isinstance(parsed_stage_json, dict):
                                parsed_stage_json["measurements"] = [
                                    metric.model_dump(mode="json") for metric in stage_rows
                                ]
                                after_stage_json = (
                                    json.dumps(parsed_stage_json, indent=2, ensure_ascii=False)
                                    + "\n"
                                )
                                if after_stage_json != before_stage_json:
                                    write_private_text(stage_file, after_stage_json)
                                    undo.callback(write_private_text, stage_file, before_stage_json)

            audit_note = f"\n## Mature Promotion Demoted (`Watchdog` / `Checker`)\n\n- Reason: {clean_reason}\n"
            self.append_record_file(directory / EXPLORATION_RECORD_FILENAME, audit_note, undo)
            progress = directory / PROGRESS_FILENAME
            before_progress, after_progress = progress_markdown(item), progress_markdown(updated)
            if before_progress != after_progress:
                write_private_text(progress, after_progress)
                undo.callback(write_private_text, progress, before_progress)
        return True

    def active_items_summary(
        self, *, exclude_id: str | None = None
    ) -> builtins.list[dict[str, object]]:
        """Return compact read-only descriptors for in-flight pool items (`pending_confirmation`..`experimenting`).

        Called by workflow agents when rendering direction-selection and review prompts so
        concurrent workgroups see active sibling mechanisms and parents without mutating pool state.
        """
        summary: list[dict[str, object]] = []
        for item in self.list():
            if item.exploration_id == exclude_id or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            entry: dict[str, object] = {
                "id": item.exploration_id,
                "name": item.name,
                "status": item.status,
                "parents": item.parent_exploration_ids,
            }
            if item.workgroup_name:
                entry["workgroup"] = item.workgroup_name
            summary.append(entry)
        return summary

    def comparison_catalog(self) -> builtins.list[dict[str, object]]:
        """Return canonical comparison keys with `#0` baseline and strongest node.

        Consumed by reports and role prompt templates so parallel branches reuse identical
        `(condition, metric, unit, direction)` tuples and compare progress directly against `#0`
        and the strongest valid node so far without artificial numeric target caps.
        """
        with self.cache_lock:
            try:
                items = list(self.refresh_snapshot_cache(require_db=False))
            except FileNotFoundError:
                return []
            if not items:
                return []
            if self.cached_catalog is not None:
                return [dict(row) for row in self.cached_catalog]
            baseline_index, grouped = group_measurements(items)
            comparable = comparable_groups(items, grouped)
            ordered_keys: list[ComparisonKey] = []
            seen: set[ComparisonKey] = set()
            for item in items:
                if item.status == "rejected":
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

            def completion_order_key(idx: int) -> tuple[int, float, int]:
                it = items[idx]
                if it.completed_at_seconds is not None:
                    return (0, float(it.completed_at_seconds), idx)
                if it.measured_at_seconds is not None:
                    return (0, float(it.measured_at_seconds), idx)
                if it.evaluation_step is not None:
                    return (1, float(it.evaluation_step), idx)
                return (2, float(idx), idx)

            settled_session_non_base_indices = [
                idx
                for idx, item in enumerate(items)
                if item.exploration_id != BASELINE_ID
                and item.reused_from is None
                and item.status in ("mature", "retired")
            ]
            mature_session_non_base_indices = [
                idx for idx in settled_session_non_base_indices if items[idx].status == "mature"
            ]
            status_by_id = {
                item.exploration_id: item.status
                for item in items
                if item.exploration_id is not None
            }

            catalog: list[dict[str, object]] = []
            for key in ordered_keys:
                condition, metric, unit, direction = key
                observations = grouped.get(key, [])
                resolved = (
                    comparison_baseline(observations, baseline_index) if observations else None
                )
                best_obs: Observation | None = None
                best_oriented: float | None = None
                for obs in observations:
                    if obs.measurement.status != "valid" or obs.measurement.value is None:
                        continue
                    val = obs.measurement.value
                    oriented = val if direction == "higher" else -val
                    if best_obs is None or best_oriented is None or oriented > best_oriented:
                        best_obs = obs
                        best_oriented = oriented
                    elif (
                        oriented == best_oriented
                        and status_by_id.get(obs.exploration_id) == "mature"
                        and status_by_id.get(best_obs.exploration_id) != "mature"
                    ):
                        best_obs = obs

                # Track any final-stage `status == "reference"` observation that strictly exceeds
                # `#0` and the strongest `valid` node (or leads all `"reference"` observations when
                # no `"valid"` anchor exists yet) so fast-screen winners stay visible and keep
                # their checkouts until a full `valid` evaluation matches or surpasses them.
                best_ref_obs: Observation | None = None
                best_ref_oriented: float | None = None
                valid_floor: float | None = None
                if resolved is not None:
                    base_oriented = resolved.value if direction == "higher" else -resolved.value
                    valid_floor = (
                        max(base_oriented, best_oriented)
                        if best_oriented is not None
                        else base_oriented
                    )
                elif best_oriented is not None:
                    valid_floor = best_oriented
                for obs in observations:
                    if (
                        obs.exploration_id == BASELINE_ID
                        or obs.measurement.status != "reference"
                        or obs.measurement.value is None
                        or status_by_id.get(obs.exploration_id) == "rejected"
                    ):
                        continue
                    val = obs.measurement.value
                    oriented = val if direction == "higher" else -val
                    if valid_floor is not None and oriented <= valid_floor:
                        continue
                    if (
                        best_ref_obs is None
                        or best_ref_oriented is None
                        or oriented > best_ref_oriented
                    ):
                        best_ref_obs = obs
                        best_ref_oriented = oriented

                best_value = best_obs.measurement.value if best_obs is not None else None
                best_source = f"#{best_obs.exploration_id}" if best_obs is not None else None
                best_gain = (
                    improvement_percent(best_obs.measurement, resolved)
                    if best_obs is not None and best_obs.exploration_id != BASELINE_ID
                    else None
                )
                best_vs_baseline = (
                    format_improvement_percent(best_gain) if best_gain is not None else None
                )
                best_ref_value = (
                    best_ref_obs.measurement.value if best_ref_obs is not None else None
                )
                best_ref_source = (
                    f"#{best_ref_obs.exploration_id}" if best_ref_obs is not None else None
                )
                best_ref_vs_baseline: str | None = None
                if best_ref_value is not None and resolved is not None and resolved.value != 0:
                    ref_change = (
                        best_ref_value - resolved.value
                        if direction == "higher"
                        else resolved.value - best_ref_value
                    )
                    best_ref_vs_baseline = format_improvement_percent(
                        ref_change / abs(resolved.value) * 100.0
                    )
                if best_obs is None:
                    settled_since_best = 0
                    mature_since_best = 0
                elif (
                    best_obs.exploration_id == BASELINE_ID
                    or items[best_obs.index].reused_from is not None
                ):
                    settled_since_best = len(settled_session_non_base_indices)
                    mature_since_best = len(mature_session_non_base_indices)
                else:
                    best_key = completion_order_key(best_obs.index)
                    settled_since_best = sum(
                        1
                        for idx in settled_session_non_base_indices
                        if idx != best_obs.index and completion_order_key(idx) > best_key
                    )
                    mature_since_best = sum(
                        1
                        for idx in mature_session_non_base_indices
                        if idx != best_obs.index and completion_order_key(idx) > best_key
                    )
                row: dict[str, object] = {
                    "condition": condition,
                    "metric": metric,
                    "unit": unit,
                    "direction": direction,
                    "baseline_value": resolved.value if resolved is not None else None,
                    "baseline_source": (
                        f"#{resolved.source.exploration_id}"
                        + (
                            " (reference)"
                            if resolved.source.measurement.status == "reference"
                            else ""
                        )
                        if resolved is not None
                        else None
                    ),
                    "best_value": best_value,
                    "best_source": best_source,
                    "best_vs_baseline": best_vs_baseline,
                    "settled_since_best": settled_since_best,
                    "mature_since_best": mature_since_best,
                    "best_reference_value": best_ref_value,
                    "best_reference_source": best_ref_source,
                    "best_reference_vs_baseline": best_ref_vs_baseline,
                }
                catalog.append(row)
            self.cached_catalog = tuple(catalog)
            return [dict(row) for row in self.cached_catalog]

    # ------------------------------------------------------------------
    # Live session progress and viewer polling
    # ------------------------------------------------------------------

    def read_progress(self) -> tuple[builtins.list[ExplorationItem], SessionProgress]:
        """Read a single transactional snapshot of all items and team scheduling metadata.

        Called by `WorkProgressApp` to render the lineage graph, slot occupancy badge,
        and blocked experiment notices from one consistent SQLite read transaction.
        """
        try:
            with self.connection() as database, database:
                database.execute("BEGIN")
                validate_exploration_schema(database)
                items = self.read_items(database, session_directory=self.directory.parent)
                row = database.execute("SELECT * FROM session_progress").fetchone()
                slots = (
                    None
                    if row["explorer_quota"] is None
                    else (row["active_explorers"], row["explorer_quota"])
                )
                return items, SessionProgress(
                    slots,
                    row["experiment_blocker"],
                    frozenset(json.loads(row["blocked_experiments"])),
                )
        except FileNotFoundError:
            return [], SessionProgress()

    def set_explorer_slots(self, active: int, quota: int | Literal["unlimited"]) -> None:
        """Publish active Explorer/Checker workgroup occupancy and quota without invalidating item caches.

        Invoked via `AgentScheduler.on_capacity_change` (`ExplorationSubflow.publish_explorer_slots`).
        Skips no-op writes when unchanged and preserves `cached_token`/`cached_catalog`.
        """
        next_slots = (active, quota)
        with self.cache_lock:
            if (
                self.last_explorer_slots == next_slots
                and self.last_explorer_slots_token is not None
                and database_commit_token(self.database_path) == self.last_explorer_slots_token
            ):
                return
        with self.write_transaction(
            notify=False,
            invalidate_items=False,
            progress_field="explorer_slots",
            progress_value=next_slots,
        ) as (database, _):
            database.execute(
                """UPDATE session_progress SET active_explorers = ?, explorer_quota = ?
                   WHERE active_explorers IS NOT ? OR explorer_quota IS NOT ?""",
                (active, quota, active, quota),
            )

    def set_experiment_blocker(self, reason: str | None, queued_items: set[str]) -> None:
        """Publish an experiment-team coordination blocker and waiting item IDs without invalidating item caches.

        Called by `ExperimentSubflow.run` on each dispatch cycle and cleared on subflow exit.
        Skips no-op writes when unchanged and preserves `cached_token`/`cached_catalog`.
        """
        blocked = json.dumps(sorted(queued_items) if reason is not None else [])
        next_blocker = (reason, blocked)
        with self.cache_lock:
            if (
                self.last_experiment_blocker == next_blocker
                and self.last_experiment_blocker_token is not None
                and database_commit_token(self.database_path) == self.last_experiment_blocker_token
            ):
                return
        with self.write_transaction(
            notify=False,
            invalidate_items=False,
            progress_field="experiment_blocker",
            progress_value=next_blocker,
        ) as (database, _):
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

        Used by subflows and agents to locate `experiment_report.json`, `record.md`,
        and `progress.md`.
        """
        if name is None:
            name = self.get(exploration_id).name
        return (self.item_directory(exploration_id, name) / filename).absolute()

    def exploration_record_path(self, exploration_id: str, *, name: str | None = None) -> Path:
        """Return the absolute path to `exploration_id`'s `record.md` file."""
        return self.item_file(exploration_id, EXPLORATION_RECORD_FILENAME, name=name)

    @contextmanager
    def connection(self, *, check_same_thread: bool = True) -> Generator[sqlite3.Connection]:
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
        self,
        *,
        notify: bool = True,
        invalidate_items: bool = True,
        progress_field: Literal["explorer_slots", "experiment_blocker"] | None = None,
        progress_value: object = None,
    ) -> Generator[tuple[sqlite3.Connection, ExitStack]]:
        """Run a `BEGIN IMMEDIATE` transaction paired with an `ExitStack` that rolls back file edits on error.

        Fires `self.on_update()` after both the SQLite commit and filesystem changes succeed
        unless `notify=False`. Passing `invalidate_items=False` (used by `session_progress` and
        `append_record` writes that never modify the `explorations` table) advances `cached_token`
        across the WAL commit when no external writer intervened so `cached_all_items` and
        `cached_catalog` remain warm.
        """
        if self.read_only:
            raise PermissionError("Cannot modify a read-only exploration pool.")
        pre_token: tuple[object, ...] | None = None
        post_token: tuple[object, ...] | None = None
        external_write_seen = False
        with self.connection() as database, ExitStack() as undo:
            database.execute("BEGIN IMMEDIATE")
            pre_data_version: int | None = None
            if not invalidate_items:
                pre_token = database_commit_token(self.database_path)
                pre_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
            yield database, undo
            database.commit()
            undo.pop_all()
            if not invalidate_items:
                # Non-blocking WAL truncate (`busy_timeout = 0`) keeps `post_token` aligned with
                # post-close disk state when idle without ever blocking on concurrent readers.
                try:
                    database.execute("PRAGMA busy_timeout = 0")
                    with suppress(sqlite3.OperationalError):
                        database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    with suppress(sqlite3.OperationalError):
                        database.execute(
                            f"PRAGMA busy_timeout = {int(SQLITE_BUSY_TIMEOUT_SECONDS * 1000)}"
                        )
                post_token = database_commit_token(self.database_path)
                post_data_version = int(database.execute("PRAGMA data_version").fetchone()[0])
                external_write_seen = (
                    pre_data_version is None or post_data_version != pre_data_version
                )
        with self.cache_lock:
            if invalidate_items or external_write_seen:
                self.cached_token = None
                self.cached_catalog = None
                self.last_explorer_slots_token = None
                self.last_experiment_blocker_token = None
            else:
                if (
                    self.cached_token is not None
                    and pre_token is not None
                    and self.cached_token == pre_token
                    and post_token is not None
                ):
                    self.cached_token = post_token
                if progress_field == "explorer_slots":
                    if isinstance(progress_value, tuple) and len(progress_value) == 2:
                        self.last_explorer_slots = progress_value
                    self.last_explorer_slots_token = post_token
                elif (
                    self.last_explorer_slots_token is not None
                    and pre_token is not None
                    and self.last_explorer_slots_token == pre_token
                    and post_token is not None
                ):
                    self.last_explorer_slots_token = post_token
                else:
                    self.last_explorer_slots_token = None
                if progress_field == "experiment_blocker":
                    if isinstance(progress_value, tuple) and len(progress_value) == 2:
                        self.last_experiment_blocker = progress_value
                    self.last_experiment_blocker_token = post_token
                elif (
                    self.last_experiment_blocker_token is not None
                    and pre_token is not None
                    and self.last_experiment_blocker_token == pre_token
                    and post_token is not None
                ):
                    self.last_experiment_blocker_token = post_token
                else:
                    self.last_experiment_blocker_token = None
        if notify and self.on_update is not None:
            # A report hook runs after COMMIT. Its failure must never trigger a caller's rollback.
            with logger.catch(message="Exploration committed but update notification failed"):
                self.on_update()

    def refresh_snapshot_cache(self, *, require_db: bool) -> tuple[ExplorationItem, ...]:
        """Refresh `cached_all_items` and `cached_items_by_id` when the SQLite/WAL commit token changes."""
        token = database_commit_token(self.database_path)
        if token is None and not self.database_path.exists():
            self.cached_token = None
            self.cached_all_items = ()
            self.cached_items_by_id = {}
            self.cached_catalog = None
            if require_db and self.read_only:
                raise FileNotFoundError(self.database_path)
            if not self.read_only:
                with self.connection() as database:
                    items = tuple(
                        self.read_items(database, session_directory=self.directory.parent)
                    )
                self.cached_all_items = items
                self.cached_items_by_id = {
                    item.exploration_id: item for item in items if item.exploration_id is not None
                }
                self.cached_catalog = None
                self.cached_token = database_commit_token(self.database_path)
                return self.cached_all_items
            return ()
        if token is not None and token == self.cached_token:
            return self.cached_all_items
        with self.connection() as database:
            items = tuple(self.read_items(database, session_directory=self.directory.parent))
            post_token = database_commit_token(self.database_path)
        self.cached_all_items = items
        self.cached_items_by_id = {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        self.cached_catalog = None
        self.cached_token = post_token if post_token == token else None
        return self.cached_all_items

    def fetch_item(self, database: sqlite3.Connection, exploration_id: str) -> ExplorationItem:
        """Decode one `ExplorationItem` inside `database`'s active transaction."""
        row = database.execute(
            "SELECT * FROM explorations WHERE exploration_id = ?", (exploration_id,)
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Exploration {exploration_id!r} not found in {self.directory}")
        return item_from_row(row, session_directory=self.directory.parent)

    @staticmethod
    def read_items(
        database: sqlite3.Connection,
        task_revision_number: int | None = None,
        *,
        session_directory: Path | None = None,
    ) -> builtins.list[ExplorationItem]:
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

    @staticmethod
    def append_record_file(path: Path, entry: str, undo: ExitStack) -> None:
        """Append `entry` to regular file `path` and register a byte-offset truncation callback on `undo`."""
        require_record_file(path)
        with path.open("r+b") as record:
            size = record.seek(0, SEEK_END)
            undo.callback(truncate_record, path, size)
            record.write((entry.rstrip("\n") + "\n").encode("utf-8"))

    def initialize_schema(self) -> None:
        """Create SQLite tables, indexes, and missing `progress.md` summaries on writable startup."""
        with self.connection() as database, database:
            with suppress(sqlite3.OperationalError):
                database.execute("PRAGMA journal_mode=WAL")
                database.execute("PRAGMA synchronous=NORMAL")
            database.execute("BEGIN IMMEDIATE")
            database.execute("""CREATE TABLE IF NOT EXISTS explorations (
                exploration_id TEXT PRIMARY KEY NOT NULL,
                task_revision_number INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                parent_exploration_ids TEXT NOT NULL,
                required_parent_exploration_id TEXT,
                provisioned_from_parent_id TEXT,
                code_workspace_path TEXT,
                submitted_workspace_fingerprint TEXT,
                verified_workspace_fingerprint TEXT,
                experiment_spec TEXT,
                experiment_result TEXT,
                branch_stop_reason TEXT,
                cleanup_pending INTEGER NOT NULL DEFAULT 0,
                reused_from TEXT,
                started_at_seconds REAL,
                measured_at_seconds REAL,
                completed_at_seconds REAL,
                active_work_seconds REAL,
                active_work_started_at_seconds REAL,
                evaluation_step INTEGER,
                prior_stage_evaluations TEXT NOT NULL DEFAULT '[]',
                experiment_commands TEXT NOT NULL DEFAULT '[]',
                estimated_seconds INTEGER,
                prior_stage_durations TEXT NOT NULL DEFAULT '[]',
                prior_stage_unit_durations TEXT NOT NULL DEFAULT '[]',
                experiment_duration_seconds INTEGER,
                experiment_unit_seconds INTEGER,
                required_units INTEGER NOT NULL DEFAULT 1,
                target_metrics TEXT NOT NULL DEFAULT '[]',
                experiment_summary TEXT,
                measurements TEXT NOT NULL DEFAULT '[]',
                analysis_summary TEXT,
                adopted_conditions TEXT NOT NULL DEFAULT '[]',
                workgroup_name TEXT,
                explorer_name TEXT,
                explorer_model TEXT,
                checker_name TEXT,
                checker_model TEXT,
                experimenter_name TEXT,
                experimenter_model TEXT,
                workflow_source TEXT
            )""")
            existing_cols = {
                row["name"]
                for row in database.execute("PRAGMA table_info(explorations)").fetchall()
            }
            added_active_work_col = "active_work_seconds" not in existing_cols
            for col_name, col_def in ADDITIVE_EXPLORATION_COLUMNS.items():
                if col_name not in existing_cols:
                    database.execute(f"ALTER TABLE explorations ADD COLUMN {col_name} {col_def}")
            if added_active_work_col:
                now = self.sample_elapsed_seconds()
                if now is not None:
                    database.execute(
                        "UPDATE explorations "
                        "SET active_work_seconds = ROUND(MAX(0.0, ? - started_at_seconds), 3) "
                        "WHERE active_work_seconds IS NULL "
                        "AND reused_from IS NULL "
                        "AND started_at_seconds IS NOT NULL "
                        "AND status NOT IN ('mature', 'retired', 'rejected')",
                        (now,),
                    )
            validate_exploration_schema(database)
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

    Called by `ExperimentSubflow` when validating external `experiment_report.json` files so
    rejected JSON returns actionable field-level `ValueError` diagnostics to the caller.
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


def format_seconds(seconds: int) -> str:
    """Format integer seconds into a concise duration label (`45s`, `3m`, `2m 14s`, `1h 10m`)."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    if minutes:
        return f"{minutes}m {remaining_seconds}s" if remaining_seconds else f"{minutes}m"
    return f"{remaining_seconds}s"


def format_compact_duration(seconds: int) -> str:
    """Format duration seconds compactly (`42s`, `7m20s`, `23m`, `1h12m`) for badges and charts."""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    if total < 600:
        minutes, remaining_seconds = divmod(total, 60)
        return f"{minutes}m{remaining_seconds:02d}s" if remaining_seconds else f"{minutes}m"
    rounded_minutes = round(total / 60)
    if rounded_minutes < 60:
        return f"{rounded_minutes}m"
    hours, remaining_minutes = divmod(rounded_minutes, 60)
    return f"{hours}h{remaining_minutes:02d}m" if remaining_minutes else f"{hours}h"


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


def validate_exploration_schema(database: sqlite3.Connection) -> None:
    """Verify that the `explorations` SQLite table matches `EXPECTED_EXPLORATION_COLUMNS`."""
    columns = {
        row["name"] for row in database.execute("PRAGMA table_info(explorations)").fetchall()
    }
    required_columns = EXPECTED_EXPLORATION_COLUMNS - frozenset(ADDITIVE_EXPLORATION_COLUMNS)
    if not required_columns.issubset(columns) or not columns.issubset(EXPECTED_EXPLORATION_COLUMNS):
        raise ValueError("ExplorationPool 'explorations' table uses an incompatible schema.")


def progress_markdown(item: ExplorationItem) -> str:
    """Render `item`'s human-readable `progress.md` summary placed alongside `record.md`."""
    parents = ", ".join(f"#{parent}" for parent in item.parent_exploration_ids) or "None"
    primary_parent_id = item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    provisioned_note = ""
    if item.provisioned_from_parent_id:
        if primary_parent_id is not None and item.provisioned_from_parent_id != primary_parent_id:
            provisioned_note = (
                f" (workspace provisioned from `#{item.provisioned_from_parent_id}`; "
                f"fallback from primary `#{primary_parent_id}`)"
            )
        elif len(item.parent_exploration_ids) > 1:
            provisioned_note = (
                f" (workspace provisioned from primary `#{item.provisioned_from_parent_id}`)"
            )
    checkout = f"`{item.code_workspace_path}`" if item.code_workspace_path else "Not assigned"
    fp_line = ""
    if item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint:
        if item.drifted_during_measurement():
            fp_line = (
                f"- Workspace fingerprint: submitted `{item.submitted_workspace_fingerprint}` "
                "(drifted during measurement; re-measure required)\n"
            )
        elif item.verified_workspace_fingerprint:
            fp_line = f"- Workspace fingerprint: verified `{item.verified_workspace_fingerprint}`\n"
        else:
            fp_line = (
                f"- Workspace fingerprint: submitted `{item.submitted_workspace_fingerprint}`\n"
            )
    node_dur = item.node_duration_seconds()
    node_duration_line = (
        f"- Node duration: {format_seconds(node_dur)}\n"
        if node_dur is not None and node_dur > 0
        else ""
    )
    timing_details: list[str] = []
    if item.estimated_seconds is not None:
        timing_details.append(f"estimated: {format_seconds(item.estimated_seconds)}")
    if item.experiment_duration_seconds is not None:
        timing_details.append(f"actual: {format_seconds(item.experiment_duration_seconds)}")
    if item.prior_stage_durations:
        prior_labels = [format_seconds(s) for s in item.prior_stage_durations if s > 0]
        prior_text = (
            " -> ".join(prior_labels)
            if prior_labels
            else f"{len(item.prior_stage_durations)} stage(s)"
        )
        timing_details.append(f"prior stages: {prior_text}")
    timing_line = f"- Experiment duration: {', '.join(timing_details)}\n" if timing_details else ""
    summary = f"- Experiment: {item.experiment_summary}\n" if item.experiment_summary else ""
    reused = f"- Reused from: `{item.reused_from}`\n" if item.reused_from else ""
    wf_line = f"- Workflow: `{item.workflow_source}`\n" if item.workflow_source else ""
    role_bits: list[str] = []
    for role_label, agent_name, model_name in (
        ("Explorer", item.explorer_name, item.explorer_model),
        ("Checker", item.checker_name, item.checker_model),
        ("Experimenter", item.experimenter_name, item.experimenter_model),
    ):
        if agent_name and model_name:
            role_bits.append(f"{role_label}: `{agent_name}` (`{model_name}`)")
        elif agent_name:
            role_bits.append(f"{role_label}: `{agent_name}`")
        elif model_name:
            role_bits.append(f"{role_label}: `{model_name}`")
    owners_line = f"- Attribution: {', '.join(role_bits)}\n" if role_bits else ""
    status = "blocked" if item.cleanup_pending else item.status
    header = (
        f"# Exploration {item.exploration_id}: {item.name}\n\n{item.description}\n\n"
        f"- Status: `{status}`\n{reused}{wf_line}{owners_line}"
        f"- Parents: {parents}{provisioned_note}\n- Recorded checkout: {checkout}\n{fp_line}{node_duration_line}{timing_line}{summary}\n"
        f"[Detailed exploration record]({EXPLORATION_RECORD_FILENAME})\n"
    )
    sections = [header]
    if item.branch_stop_reason:
        sections.append(f"\n## Branch stop reason\n\n{item.branch_stop_reason}\n")
    if item.cleanup_pending:
        sections.append(
            "\n## Resource cleanup\n\nThe experiment's resource cleanup has not been confirmed.\n"
        )
    if item.experiment_spec:
        sections.append(f"\n## Experiment request\n\n{item.experiment_spec}\n")
    if item.experiment_commands:
        commands_text = "\n".join(item.experiment_commands)
        sections.append(f"\n## Executed commands\n\n```sh\n{commands_text}\n```\n")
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
                comparison = f"- Measured parent #{parent.exploration_id}: {parent.value} ({parent.evidence})\n"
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
        "parent_exploration_ids": json.dumps(item.parent_exploration_ids, ensure_ascii=False),
        "required_parent_exploration_id": item.required_parent_exploration_id,
        "provisioned_from_parent_id": item.provisioned_from_parent_id,
        "code_workspace_path": item.code_workspace_path,
        "submitted_workspace_fingerprint": item.submitted_workspace_fingerprint,
        "verified_workspace_fingerprint": item.verified_workspace_fingerprint,
        "experiment_spec": item.experiment_spec,
        "experiment_commands": json.dumps(item.experiment_commands, ensure_ascii=False),
        "estimated_seconds": item.estimated_seconds,
        "prior_stage_durations": json.dumps(item.prior_stage_durations, ensure_ascii=False),
        "prior_stage_unit_durations": json.dumps(
            item.prior_stage_unit_durations, ensure_ascii=False
        ),
        "experiment_duration_seconds": item.experiment_duration_seconds,
        "experiment_unit_seconds": item.experiment_unit_seconds,
        "required_units": item.required_units,
        "target_metrics": json.dumps(
            [target.model_dump(mode="json") for target in item.target_metrics],
            ensure_ascii=False,
        ),
        "experiment_result": item.experiment_result,
        "experiment_summary": item.experiment_summary,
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
    }


def item_from_row(
    row: sqlite3.Row,
    *,
    session_directory: Path | None = None,
) -> ExplorationItem:
    """Deserialize a SQLite `explorations` row into an `ExplorationItem`."""
    fields = dict(row)
    for key in (
        "parent_exploration_ids",
        "experiment_commands",
        "prior_stage_durations",
        "prior_stage_unit_durations",
        "prior_stage_evaluations",
        "target_metrics",
        "measurements",
        "adopted_conditions",
    ):
        if fields.get(key) is not None:
            fields[key] = json.loads(fields[key])
    if "cleanup_pending" in fields:
        fields["cleanup_pending"] = bool(fields["cleanup_pending"])
    if fields.get("required_units") is None:
        fields["required_units"] = 1
    if session_directory is not None and isinstance(fields.get("code_workspace_path"), str):
        raw_exploration_id = fields.get("exploration_id")
        fields["code_workspace_path"] = rebase_workspace_path_string(
            fields["code_workspace_path"],
            session_directory,
            exploration_id=str(raw_exploration_id) if raw_exploration_id is not None else None,
        )
    return ExplorationItem.model_validate(fields)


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


def truncate_record(path: Path, size: int) -> None:
    """Restore `path` to byte length `size` when rolling back an aborted `write_transaction`."""
    with path.open("r+b") as record:
        record.truncate(size)


def database_commit_token(database_path: Path) -> tuple[object, ...] | None:
    """Read SQLite's file-change counter and WAL salt/size header without holding open descriptors.

    Combines `lineage.sqlite3`'s 32-bit change counter (`bytes[24:28]`) with `lineage.sqlite3-wal`'s
    checkpoint/salt header (`bytes[12:24]`) and byte length so both in-process and external commits
    invalidate `ExplorationPool`'s RAM cache deterministically across Linux, macOS, and Windows.
    """
    try:
        db_stat = database_path.stat()
        with database_path.open("rb") as db_stream:
            db_header = db_stream.read(28)
    except OSError:
        return None
    change_counter = db_header[24:28] if len(db_header) >= 28 else b""
    wal_path = database_path.with_name(f"{database_path.name}-wal")
    wal_size = 0
    wal_mtime = 0
    wal_header = b""
    try:
        wal_stat = wal_path.stat()
        wal_size = wal_stat.st_size
        # An empty 0-byte `-wal` file carries zero uncommitted frames; normalize its mtime to 0 so
        # merely opening a read connection never perturbs the commit token.
        if wal_size > 0:
            wal_mtime = wal_stat.st_mtime_ns
            if wal_size >= 24:
                with wal_path.open("rb") as wal_stream:
                    wal_header = wal_stream.read(24)[12:24]
    except OSError:
        pass
    return (
        db_stat.st_ino,
        db_stat.st_size,
        db_stat.st_mtime_ns,
        change_counter,
        wal_size,
        wal_mtime,
        wal_header,
    )


def merge_closed_active_work_interval(
    intervals: Sequence[tuple[float, float]],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    """Merge `[start, end]` into sorted non-overlapping 1D closed intervals."""
    lower_bound = round(max(0.0, min(float(start), float(end))), 3)
    upper_bound = round(max(lower_bound, max(float(start), float(end))), 3)
    if upper_bound <= lower_bound:
        return list(intervals)
    merged: list[tuple[float, float]] = []
    inserted = False
    for interval_start, interval_end in intervals:
        if interval_end < lower_bound:
            merged.append((interval_start, interval_end))
        elif interval_start > upper_bound:
            if not inserted:
                merged.append((lower_bound, upper_bound))
                inserted = True
            merged.append((interval_start, interval_end))
        else:
            lower_bound = min(lower_bound, interval_start)
            upper_bound = max(upper_bound, interval_end)
    if not inserted:
        merged.append((lower_bound, upper_bound))
    return merged


def claim_uncovered_active_work_window(
    intervals: Sequence[tuple[float, float]],
    start: float,
    end: float,
    *,
    max_seconds: float | None = None,
) -> tuple[float, list[tuple[float, float]]]:
    """Claim up to `max_seconds` of uncovered 1D time inside `[start, end]` and merge claimed slices."""
    lower_bound = round(max(0.0, float(start)), 3)
    upper_bound = round(max(lower_bound, float(end)), 3)
    budget = (
        upper_bound - lower_bound
        if max_seconds is None
        else max(0.0, min(upper_bound - lower_bound, float(max_seconds)))
    )
    if upper_bound <= lower_bound or budget <= 0.0:
        return 0.0, list(intervals)
    remaining = budget
    claimed = 0.0
    cursor = lower_bound
    claimed_slices: list[tuple[float, float]] = []
    for interval_start, interval_end in intervals:
        if interval_end <= cursor:
            continue
        if interval_start >= upper_bound:
            break
        if interval_start > cursor and remaining > 0.0:
            gap_end = min(upper_bound, interval_start)
            take = min(remaining, gap_end - cursor)
            if take > 0.0:
                claimed_slices.append((cursor, round(cursor + take, 3)))
                claimed += take
                remaining -= take
        cursor = max(cursor, interval_end)
    if cursor < upper_bound and remaining > 0.0:
        take = min(remaining, upper_bound - cursor)
        if take > 0.0:
            claimed_slices.append((cursor, round(cursor + take, 3)))
            claimed += take
    updated = list(intervals)
    for slice_start, slice_end in claimed_slices:
        updated = merge_closed_active_work_interval(updated, slice_start, slice_end)
    return round(claimed, 3), updated


def latest_closed_overlap_end(
    intervals: Sequence[tuple[float, float]],
    start: float,
    *,
    upper_bound: float | None = None,
) -> float | None:
    """Return the latest closed-interval end strictly after `start` (optionally starting `< upper_bound`)."""
    matched = [
        interval_end
        for interval_start, interval_end in intervals
        if interval_end > start and (upper_bound is None or interval_start < upper_bound)
    ]
    return max(matched) if matched else None
