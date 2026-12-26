# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Typed exploration lineage models, progress Markdown rendering, and 1D active-work intervals.

Owns the `ExplorationSubmission`, `ExplorationItem`, and `SessionProgress` domain contracts,
human-readable duration and `progress.md` formatters, and non-overlapping 1D active-work span
interval algebra shared across `ExplorationPool` and runtime telemetry readers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from textwrap import indent
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    field_validator,
)
from rich.cells import cell_len

from forersi.workflow_runtimes.experiment_report import (
    ExecutionMode,
    ExperimentMetricResult,
    MetricTarget,
    RetryEvaluationRecord,
    StageEvaluationRecord,
)
from forersi.workflow_runtimes.types import BASELINE_ID, RequiredText, SingleLineText

__all__ = [
    "ACTIVE_EXPLORATION_STATUSES",
    "EXPLORATIONS_DIR_NAME",
    "EXPLORATION_DB_FILENAME",
    "EXPLORATION_NAME_FIELD_DESCRIPTION",
    "EXPLORATION_RECORD_FILENAME",
    "MAX_EXPLORATION_NAME_CELLS",
    "PROGRESS_FILENAME",
    "SETTLED_EXPLORATION_STATUSES",
    "ExecutionEfficiencySummary",
    "ExplorationItem",
    "ExplorationItemStatus",
    "ExplorationNameInput",
    "ExplorationSubmission",
    "SessionProgress",
    "claim_uncovered_active_work_window",
    "format_compact_duration",
    "format_item_execution_efficiency",
    "format_minute_duration",
    "format_seconds",
    "latest_closed_overlap_end",
    "merge_closed_active_work_interval",
    "progress_markdown",
    "summarize_evaluation_turnaround_telemetry",
    "summarize_execution_efficiency",
]

EXPLORATIONS_DIR_NAME = "explorations"
EXPLORATION_DB_FILENAME = "lineage.sqlite3"
EXPLORATION_RECORD_FILENAME = "record.md"
PROGRESS_FILENAME = "progress.md"
MAX_EXPLORATION_NAME_CELLS = 64
EXPLORATION_NAME_FIELD_DESCRIPTION = (
    "Natural everyday engineering title in the active task's language within 64 display cells "
    "(<= 32 Chinese characters or <= 64 English characters): for derived nodes, state plainly "
    "with ordinary verbs which parent `#ID` (or merged `#ID`s) this node builds on and what "
    "concrete change it makes (for example, 'Build on #12 to replace linear scan with hash join' "
    "or 'Merge #12 and #15 shard routing and zero-copy buffer' in the task's language; on `#0`, "
    "name the starting baseline), avoiding telegraphic abbreviations, verb-less noun piles, or "
    "ceremonial wrappers."
)

type ExplorationItemStatus = Literal[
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

SETTLED_EXPLORATION_STATUSES: frozenset[ExplorationItemStatus] = frozenset(
    {
        "mature",
        "retired",
        "rejected",
    }
)


ExplorationNameInput = Annotated[
    SingleLineText,
    Field(max_length=160, description=EXPLORATION_NAME_FIELD_DESCRIPTION),
]


class ExplorationSubmission(BaseModel):
    """Proposed direction, parent references, and experiment specification submitted by an Explorer."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    name: SingleLineText = Field(
        max_length=160,
        description=EXPLORATION_NAME_FIELD_DESCRIPTION,
    )

    @field_validator("name")
    @classmethod
    def validate_card_name(cls, value: str) -> str:
        """Enforce `<= 64` display cells on node names so titles stay concise and readable."""
        width = cell_len(value)
        if width > MAX_EXPLORATION_NAME_CELLS:
            raise ValueError(
                f"Node `name` is {width} display cells ({value!r}); keep it <= {MAX_EXPLORATION_NAME_CELLS} "
                "display cells (at most 32 Chinese characters or 64 English characters), written "
                "as a natural everyday phrase in the task's language stating which `#ID` it "
                "builds on or merges and what concrete change it makes."
            )
        return value

    description: RequiredText = Field(
        description=(
            "Concise Markdown executive summary displayed at the top of `Work progress -> Proposal -> "
            "Proposal summary` (`方案说明`). For non-baseline nodes, state directly in 2-4 plain "
            "sentences: (1) the concrete bottleneck or correctness bug addressed and core mechanism "
            "change, (2) the expected quantitative net delta vs the strongest parent (and `#0`) plus "
            "concrete target value on the actual requested evaluation condition (`screen` or `full`, "
            "matching `target_metrics[i].expected_value`), and (3) the targeted sub-component's "
            "measured cost/loss ceiling from `target_profile.md`, diagnostic artifacts, or `<5-15s` "
            "probes bounding that prediction, keeping full derivations and iteration logs in `record.md`."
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
    mechanism_family: str = Field(
        default="",
        max_length=120,
        description=(
            "Optional concise underlying mathematical representation or algorithmic family label "
            "illuminating mechanism diversity across the exploration frontier."
        ),
    )
    external_refs: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional external paper IDs, URLs, or cached repository/literature paths grounding "
            "this node's mechanism."
        ),
    )
    reusable_contributions: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Optional concise list of reusable assets left behind by this node (for any node, "
            "whether dedicated infrastructure or not, and whether promoted or retired), such as "
            "C/C++/CUDA/Rust rewrites, alternative algorithmic or mathematical formulations, "
            "decoupled modules, data/feature/placement pipelines, shared/ probes or evaluation "
            "scripts, or verified sub-stage findings with their paths."
        ),
    )

    @field_validator("mechanism_family")
    @classmethod
    def normalize_mechanism_family(cls, value: str) -> str:
        """Collapse whitespace so mechanism-family labels group cleanly across nodes."""
        return " ".join(value.split())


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
    prior_retry_evaluations: list[RetryEvaluationRecord] = Field(
        default_factory=list,
        description="Archived attempt timings preserved across `retry_experiment` resets.",
    )
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands constructed and executed by the Experimenter.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description="Pre-run wall-clock runtime estimate in seconds determined by the Experimenter.",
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
    execution_mode: ExecutionMode | None = Field(
        default=None,
        description="Execution launch mode ('hot_reload', 'warm_reuse', or 'cold_start') of the latest evaluation.",
    )
    startup_load_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Wall-clock startup/load seconds before active scoring on the latest evaluation.",
    )
    active_eval_seconds: FiniteFloat | None = Field(
        default=None,
        ge=0,
        description="Wall-clock active benchmark evaluation seconds on the latest evaluation.",
    )
    profile_paths: list[RequiredText] = Field(
        default_factory=list,
        description="On-disk profiling, trace, or diagnostic artifact paths recorded on the latest evaluation.",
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

    def drifted_during_measurement(self) -> bool:
        """Return True when settled measurements lack a verified fingerprint after a submitted tree."""
        return (
            self.verified_workspace_fingerprint is None
            and self.submitted_workspace_fingerprint is not None
            and not self.cleanup_pending
            and any(m.status in ("valid", "reference") for m in self.measurements)
        )

    def current_experiment_seconds(self) -> int:
        """Return measured wall-clock seconds of the active/latest round (with load+eval fallback)."""
        if (self.experiment_duration_seconds or 0) > 0:
            return int(self.experiment_duration_seconds or 0)
        span = float(self.startup_load_seconds or 0.0) + float(self.active_eval_seconds or 0.0)
        return max(1, round(span)) if span > 0.0 else 0

    def total_experiment_seconds(self) -> int:
        """Return cumulative measured benchmark wall-clock seconds across all stages and retries."""
        prior_stage_secs = sum(
            stage.effective_duration_seconds() for stage in self.prior_stage_evaluations
        )
        prior_retry_secs = sum(
            retry.duration_seconds
            for retry in self.prior_retry_evaluations
            if retry.duration_seconds > 0
        )
        return prior_stage_secs + prior_retry_secs + self.current_experiment_seconds()

    def total_experiment_unit_seconds(self) -> int:
        """Return cumulative measured resource-unit-seconds across all stages and retries."""
        unit_scale = max(1, self.required_units)
        prior_stage_units = sum(
            (
                stage.unit_seconds
                if stage.unit_seconds is not None and stage.unit_seconds > 0
                else stage.effective_duration_seconds() * unit_scale
            )
            for stage in self.prior_stage_evaluations
            if (stage.unit_seconds or stage.effective_duration_seconds()) > 0
        )
        prior_retry_units = sum(
            (
                retry.unit_seconds
                if retry.unit_seconds is not None and retry.unit_seconds > 0
                else retry.duration_seconds * unit_scale
            )
            for retry in self.prior_retry_evaluations
            if (retry.unit_seconds or retry.duration_seconds) > 0
        )
        current_secs = self.current_experiment_seconds()
        latest_units = (
            self.experiment_unit_seconds
            if self.experiment_unit_seconds is not None and self.experiment_unit_seconds > 0
            else current_secs * unit_scale
        )
        return prior_stage_units + prior_retry_units + max(0, latest_units)

    def node_lifespan_seconds(self, current_elapsed_seconds: float | None = None) -> int | None:
        """Return session-clock lifespan from node creation to settlement (or live clock)."""
        if self.started_at_seconds is None:
            return None
        if self.status in SETTLED_EXPLORATION_STATUSES:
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
        allows_live_open_span = (
            self.exploration_id == BASELINE_ID or self.status not in SETTLED_EXPLORATION_STATUSES
        )
        if self.active_work_seconds is not None:
            total_work = float(self.active_work_seconds)
            if (
                allows_live_open_span
                and self.active_work_started_at_seconds is not None
                and current_elapsed_seconds is not None
            ):
                total_work += max(
                    0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
                )
            work_secs = max(1, round(total_work)) if total_work > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            allows_live_open_span
            and self.active_work_started_at_seconds is not None
            and current_elapsed_seconds is not None
        ):
            live_delta = max(
                0.0, float(current_elapsed_seconds) - float(self.active_work_started_at_seconds)
            )
            work_secs = max(1, round(live_delta)) if live_delta > 0.0 else 0
            return max(experiment_seconds, work_secs)
        if (
            self.status in SETTLED_EXPLORATION_STATUSES
            and self.reused_from
            and self.started_at_seconds is None
        ):
            return experiment_seconds if experiment_seconds > 0 else None
        lifespan_secs = self.node_lifespan_seconds(current_elapsed_seconds)
        if lifespan_secs is not None:
            return max(experiment_seconds, lifespan_secs)
        return experiment_seconds if experiment_seconds > 0 else None


@dataclass(frozen=True, slots=True)
class ExecutionEfficiencySummary:
    """Session-wide `hot_reload / warm_reuse / cold_start` hit counts and load-vs-eval time split."""

    total_runs: int = 0
    hot_reload_runs: int = 0
    warm_reuse_runs: int = 0
    cold_start_runs: int = 0
    unclassified_runs: int = 0
    timed_runs: int = 0
    startup_load_seconds: float = 0.0
    active_eval_seconds: float = 0.0

    @property
    def warm_or_hot_runs(self) -> int:
        """Return runs avoiding cold service/weight reloads (`hot_reload + warm_reuse`)."""
        return self.hot_reload_runs + self.warm_reuse_runs

    @property
    def classified_runs(self) -> int:
        """Return runs with an explicit `execution_mode` tag."""
        return self.hot_reload_runs + self.warm_reuse_runs + self.cold_start_runs

    @property
    def warm_or_hot_pct(self) -> float | None:
        """Return percentage (`0..100`) of classified runs using `hot_reload` or `warm_reuse`."""
        if self.classified_runs <= 0:
            return None
        return round(self.warm_or_hot_runs / self.classified_runs * 100.0, 1)

    @property
    def load_share_pct(self) -> float | None:
        """Return percentage (`0..100`) of timed benchmark runtime spent in startup/load."""
        span = self.startup_load_seconds + self.active_eval_seconds
        if span <= 0.0:
            return None
        return round(self.startup_load_seconds / span * 100.0, 1)

    def format_summary(self, *, is_zh: bool = False) -> str:
        """Format a compact human-readable execution-mode and startup-vs-eval split clause."""
        if self.total_runs <= 0:
            return "暂无已记录的评测运行" if is_zh else "0 evaluation runs recorded"
        counts_clause = (
            f"hot_reload {self.hot_reload_runs} / warm_reuse {self.warm_reuse_runs} / "
            f"cold_start {self.cold_start_runs}"
        )
        hit_pct = self.warm_or_hot_pct
        if hit_pct is not None:
            uncls = (
                (
                    f"，另 {self.unclassified_runs} 次未标注模式"
                    if is_zh
                    else f", +{self.unclassified_runs} unrecorded"
                )
                if self.unclassified_runs > 0
                else ""
            )
            rate_clause = (
                f"（热加载/常驻连测命中率 {hit_pct:.0f}%{uncls}）"
                if is_zh
                else f" ({hit_pct:.0f}% warm/hot reuse{uncls})"
            )
        else:
            rate_clause = (
                f"（共 {self.total_runs} 次评测未标注启动模式）"
                if is_zh
                else f" (execution_mode unrecorded across {self.total_runs} run(s))"
            )
        span = self.startup_load_seconds + self.active_eval_seconds
        if self.timed_runs > 0 and span > 0.0:
            load_pct = round(self.startup_load_seconds / span * 100.0)
            eval_pct = max(0, 100 - load_pct)
            load_lbl = format_seconds(round(self.startup_load_seconds))
            eval_lbl = format_seconds(round(self.active_eval_seconds))
            time_clause = (
                f"；启动加载 {load_lbl}（{load_pct}%）vs 有效压测 {eval_lbl}（{eval_pct}%）"
                if is_zh
                else f"; startup/load {load_lbl} ({load_pct}%) vs active eval {eval_lbl} ({eval_pct}%)"
            )
        else:
            time_clause = ""
        return f"{counts_clause}{rate_clause}{time_clause}"


def summarize_execution_efficiency(
    items: Sequence[ExplorationItem],
) -> ExecutionEfficiencySummary:
    """Aggregate session-native `hot_reload / warm_reuse / cold_start` counts and load/eval times."""
    total_runs = 0
    hot_n = 0
    warm_n = 0
    cold_n = 0
    uncls_n = 0
    timed_n = 0
    load_secs = 0.0
    eval_secs = 0.0

    def tally(
        mode: ExecutionMode | None,
        load_s: float | None,
        active_s: float | None,
    ) -> None:
        nonlocal total_runs, hot_n, warm_n, cold_n, uncls_n, timed_n, load_secs, eval_secs
        total_runs += 1
        if mode == "hot_reload":
            hot_n += 1
        elif mode == "warm_reuse":
            warm_n += 1
        elif mode == "cold_start":
            cold_n += 1
        else:
            uncls_n += 1
        if load_s is not None or active_s is not None:
            timed_n += 1
            if load_s is not None and load_s > 0.0:
                load_secs += float(load_s)
            if active_s is not None and active_s > 0.0:
                eval_secs += float(active_s)

    for item in items:
        if item.reused_from is not None or item.status == "rejected":
            continue
        for stage in item.prior_stage_evaluations:
            if (
                stage.measurements
                or stage.duration_seconds > 0
                or stage.execution_mode is not None
                or stage.startup_load_seconds is not None
                or stage.active_eval_seconds is not None
            ):
                tally(
                    stage.execution_mode,
                    stage.startup_load_seconds,
                    stage.active_eval_seconds,
                )
        has_current_eval = bool(
            item.experiment_result is not None
            or item.measurements
            or item.execution_mode is not None
            or item.startup_load_seconds is not None
            or item.active_eval_seconds is not None
            or (item.experiment_duration_seconds or 0) > 0
        )
        if has_current_eval:
            tally(
                item.execution_mode,
                item.startup_load_seconds,
                item.active_eval_seconds,
            )

    return ExecutionEfficiencySummary(
        total_runs=total_runs,
        hot_reload_runs=hot_n,
        warm_reuse_runs=warm_n,
        cold_start_runs=cold_n,
        unclassified_runs=uncls_n,
        timed_runs=timed_n,
        startup_load_seconds=round(load_secs, 2),
        active_eval_seconds=round(eval_secs, 2),
    )


def summarize_evaluation_turnaround_telemetry(
    items: Sequence[ExplorationItem],
    *,
    oldest_queued_wait_seconds: int = 0,
) -> str:
    """Summarize domain-neutral `t_screen / t_full` ratio, startup share, warm/hot reuse, and queue wait."""
    screen_durs: list[float] = []
    full_durs: list[float] = []

    def record_run(
        dur: float | None,
        load_s: float | None,
        active_s: float | None,
        measurements: Sequence[ExperimentMetricResult],
    ) -> None:
        eff_dur = float(dur or 0.0) or (float(load_s or 0.0) + float(active_s or 0.0))
        if eff_dur <= 0.0:
            return
        if any(m.status == "valid" and m.value is not None for m in measurements):
            full_durs.append(eff_dur)
        elif any(m.status == "reference" and m.value is not None for m in measurements):
            screen_durs.append(eff_dur)

    for item in items:
        if item.reused_from is not None or item.status == "rejected":
            continue
        for st in item.prior_stage_evaluations:
            record_run(
                st.duration_seconds,
                st.startup_load_seconds,
                st.active_eval_seconds,
                st.measurements,
            )
        record_run(
            item.experiment_duration_seconds,
            item.startup_load_seconds,
            item.active_eval_seconds,
            item.measurements,
        )

    exec_eff = summarize_execution_efficiency(items)
    recent_screen, recent_full = screen_durs[-8:], full_durs[-8:]
    t_screen = round(float(median(recent_screen))) if recent_screen else None
    t_full = round(float(median(recent_full))) if recent_full else None
    ratio = (float(t_screen) / float(t_full)) if (t_screen is not None and t_full) else None

    clauses: list[str] = []
    if t_screen is not None and t_full is not None and ratio is not None:
        clauses.append(
            f"recent `screen` median {t_screen}s (n={len(recent_screen)}) vs `full` median {t_full}s "
            f"(n={len(recent_full)}), `t_screen/t_full`={ratio:.2f}"
        )
    elif t_full is not None:
        clauses.append(f"recent `full` median {t_full}s (n={len(recent_full)}, 0 `screen` runs)")
    elif t_screen is not None:
        clauses.append(
            f"recent `screen` median {t_screen}s (n={len(recent_screen)}, 0 `full` runs)"
        )

    span = exec_eff.startup_load_seconds + exec_eff.active_eval_seconds
    startup_share = (
        (exec_eff.startup_load_seconds / span) if (exec_eff.timed_runs > 0 and span > 0.0) else None
    )
    if startup_share is not None:
        clauses.append(
            f"startup/load share {round(startup_share * 100.0)}% ({round(exec_eff.startup_load_seconds)}s startup vs "
            f"{round(exec_eff.active_eval_seconds)}s active eval across {exec_eff.timed_runs} timed run(s))"
        )
    if exec_eff.classified_runs > 0:
        hit_pct = round(exec_eff.warm_or_hot_runs / exec_eff.classified_runs * 100.0)
        clauses.append(
            f"warm/hot reuse {hit_pct}% ({exec_eff.warm_or_hot_runs}/{exec_eff.classified_runs})"
        )
    if oldest_queued_wait_seconds > 0:
        clauses.append(f"oldest queued wait {oldest_queued_wait_seconds}s")
    if not clauses:
        return ""

    flags: list[str] = []
    if ratio is not None and ratio >= 0.55:
        flags.append(
            f"`t_screen/t_full`={ratio:.2f} (>=0.55: two separate passes spend nearly 2x wall-clock; "
            "consider folding opening invariant/regression early-stop gates into a single-pass `full` pipeline or trimming `screen` cost)"
        )
    if startup_share is not None and startup_share >= 0.45:
        flags.append(
            f"startup/load={round(startup_share * 100.0)}% (>=45%: amortize via `<0.1s` offline-prechecked `warm_reuse`/`hot_reload` batches or single-pass progressive early-stop `full` runs)"
        )
    ref_dur = t_full or t_screen or 180
    if oldest_queued_wait_seconds >= max(300, round(ref_dur * 1.5)):
        flags.append(
            f"oldest queued wait {oldest_queued_wait_seconds}s exceeds 1.5x median run ({ref_dur}s)"
        )
    return "; ".join(clauses) + (f" [{' ; '.join(flags)}]" if flags else "")


def format_item_execution_efficiency(
    item: ExplorationItem,
    *,
    is_zh: bool = False,
) -> str:
    """Format a compact per-node execution mode and startup/active-eval timing tag."""
    parts: list[str] = []
    if item.execution_mode:
        parts.append(item.execution_mode)
    if item.startup_load_seconds is not None or item.active_eval_seconds is not None:
        load_s = round(float(item.startup_load_seconds or 0.0), 1)
        act_s = round(float(item.active_eval_seconds or 0.0), 1)
        parts.append(
            f"加载 {load_s:g}s / 压测 {act_s:g}s"
            if is_zh
            else f"load {load_s:g}s / eval {act_s:g}s"
        )
    return ", ".join(parts)


@dataclass(frozen=True)
class SessionProgress:
    """Session-wide scheduling occupancy and experiment-queue blockers published for live viewers."""

    explorer_slots: tuple[int, int | Literal["unlimited"]] | None = None
    experiment_blocker: str | None = None
    blocked_experiments: frozenset[str] = frozenset()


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


def format_minute_duration(seconds: int | float) -> str:
    """Format `seconds` into clean minute/hour units (`<1m`, `1m`, `13m`, `1h 22m`, `2h 4m`)."""
    total = max(0, round(float(seconds)))
    if total < 60:
        return "<1m"
    total_minutes = (total + 30) // 60
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m" if minutes > 0 else f"{hours}h"
    return f"{minutes}m"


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
        f"- Node duration: {format_minute_duration(node_dur)}\n"
        if node_dur is not None and node_dur > 0
        else ""
    )
    timing_details: list[str] = []
    if item.estimated_seconds is not None:
        timing_details.append(f"estimated: {format_seconds(item.estimated_seconds)}")
    exp_secs = item.total_experiment_seconds()
    if item.experiment_duration_seconds is not None or exp_secs > 0:
        timing_details.append(f"actual: {format_seconds(exp_secs)}")
    if eff_tag := format_item_execution_efficiency(item, is_zh=False):
        timing_details.append(eff_tag)
    timing_line = f"- Experiment duration: {', '.join(timing_details)}\n" if timing_details else ""
    summary = f"- Experiment: {item.experiment_summary}\n" if item.experiment_summary else ""
    reusable_line = (
        f"- Reusable contributions: {'; '.join(item.reusable_contributions)}\n"
        if item.reusable_contributions
        else ""
    )
    reused = f"- Reused from: `{item.reused_from}`\n" if item.reused_from else ""
    wf_line = f"- Workflow: `{item.workflow_source}`\n" if item.workflow_source else ""
    role_bits: list[str] = []
    for role_label, agent_name, model_name in (
        ("Explorer", item.explorer_name, item.explorer_model),
        ("Checker", item.checker_name, item.checker_model),
        ("Experimenter", item.experimenter_name, item.experimenter_model),
    ):
        clean_agent = agent_name.rsplit("/", 1)[-1].strip() if agent_name else ""
        if clean_agent and model_name:
            role_bits.append(f"{role_label}: `{clean_agent}` (`{model_name}`)")
        elif clean_agent:
            role_bits.append(f"{role_label}: `{clean_agent}`")
        elif model_name:
            role_bits.append(f"{role_label}: `{model_name}`")
    owners_line = f"- Attribution: {', '.join(role_bits)}\n" if role_bits else ""
    status = "blocked" if item.cleanup_pending else item.status
    header = (
        f"# Exploration {item.exploration_id}: {item.name}\n\n{item.description}\n\n"
        f"- Status: `{status}`\n{reused}{wf_line}{owners_line}"
        f"- Parents: {parents}{provisioned_note}\n- Recorded checkout: {checkout}\n"
        f"{fp_line}{node_duration_line}{timing_line}{summary}{reusable_line}\n"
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
    if item.profile_paths:
        profile_lines = "".join(f"- `{p}`\n" for p in item.profile_paths)
        sections.append(f"\n## Profile & diagnostic artifacts\n\n{profile_lines}")
    if item.target_metrics and not item.measurements:
        sections.append("\n## Target metrics\n\n")
        for target in item.target_metrics:
            exp_clause = (
                f"expected {target.expected_value:g} " if target.expected_value is not None else ""
            )
            sections.append(
                f"- `{target.condition} / {target.metric}`: {exp_clause}"
                f"({target.unit}; {target.direction} is better)\n"
            )
    if item.measurements:
        sections.append("\n## Measurements\n\n")
        for measurement in item.measurements:
            value = "No value" if measurement.value is None else str(measurement.value)
            sections.append(
                f"- `{measurement.condition} / {measurement.metric}`: {value} "
                f"({measurement.unit}; {measurement.direction} is better; {measurement.status})\n"
                f"{indent(f'- Evidence: {measurement.evidence}', '  ')}\n"
            )
            for parent in measurement.parents:
                comparison = (
                    f"- Measured parent #{parent.exploration_id}: "
                    f"{parent.value} ({parent.evidence})\n"
                )
                sections.append(indent(comparison, "  "))
    if item.analysis_summary or item.adopted_conditions:
        sections.append("\n## Analysis\n\n")
        if item.analysis_summary:
            sections.append(f"{item.analysis_summary}\n\n")
        if item.adopted_conditions:
            sections.append("Adopted conditions: " + ", ".join(item.adopted_conditions) + "\n")
    return "".join(sections)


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
