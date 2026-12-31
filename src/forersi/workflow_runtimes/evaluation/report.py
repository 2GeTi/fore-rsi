# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Objective experiment result records, visibility redaction, and structured metric models.

Owns `ExperimentResultRecord`, the universal, verdict-free record an `Experimenter` submits for
a candidate under any free-form `label` (such as `"fast"`, `"dev_150"`, `"blind_90"`, `"cuda_fp8"`,
or `"ablation_1"`), together with role-scoped visibility redaction for `hidden_detail_paths`
(`.private_eval/<session>/`) and structured metric models read by saved sessions and viewers.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "PRIVATE_EVAL_CONTAINER_NAME",
    "PRIVILEGED_RESULT_ROLES",
    "ExecutionMode",
    "ExperimentMetricResult",
    "ExperimentResultRecord",
    "MetricTarget",
    "ParentMetricValue",
    "ResultVisibilityRole",
    "RetryEvaluationRecord",
    "StageEvaluationRecord",
    "format_explorer_result_block",
    "private_eval_directory_for_session",
    "resolve_existing_private_eval_directory",
    "strip_evidence_locator",
]

type ExecutionMode = Literal["hot_reload", "warm_reuse", "cold_start"]
type ResultVisibilityRole = Literal["explorer", "experimenter", "checker", "watchdog"]
type NonNegativeSeconds = Annotated[FiniteFloat, Field(ge=0)]

PRIVILEGED_RESULT_ROLES: frozenset[ResultVisibilityRole] = frozenset(
    {"experimenter", "checker", "watchdog"}
)

PRIVATE_EVAL_CONTAINER_NAME = ".private_eval"

_ORDERED_METRICS_JSON_SCHEMA: dict[str, object] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "value": {"type": "number"},
        },
        "required": ["name", "value"],
        "additionalProperties": False,
    },
    "default": [],
    "description": (
        "Optional primary named scalar metrics ordered from most important to least important "
        "(for example [{'name': 'overall_score', 'value': 32.78}, ...]); keep secondary "
        "low-level diagnostics in `artifacts`."
    ),
}


class ExperimentResultRecord(BaseModel):
    """Universal, verdict-free objective experiment result for one candidate under a run `label`.

    Experimenters submit pure factual observations and never decide promotion (`passed` is
    deliberately absent and rejected by `extra="forbid"`). Multiple records may be appended to the
    same candidate across labels (such as `"fast"`, `"dev_150"`, `"blind_90"`, `"cuda_fp8"`, or
    `"ablation_1"`) or repeated re-runs.

    Visibility invariant:
        `hidden_detail_paths` (for example per-item holdout logs under `.private_eval/<session>/`)
        are visible only to `Experimenter`, `Checker`, and `Watchdog`. Calling
        `for_viewer("explorer")` (the fail-closed default) strips `hidden_detail_paths` to `[]`
        while preserving `metrics`, `checks`, `artifacts`, `summary`, and `elapsed_seconds`.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    candidate_id: RequiredText = Field(
        description="Target exploration node ID (for example `'0'` or `'12'`)."
    )
    label: SingleLineText = Field(
        description=(
            "Free-form run label identifying the suite, slice, hardware, or ablation "
            "(for example `'fast'`, `'dev_150'`, `'blind_90'`, `'cuda_fp8'`, or `'ablation_1'`)."
        )
    )
    metrics: Annotated[
        dict[SingleLineText, FiniteFloat],
        WithJsonSchema(_ORDERED_METRICS_JSON_SCHEMA, mode="validation"),
    ] = Field(
        default_factory=dict,
        description=(
            "Optional primary named scalar metrics ordered from most important to least important; "
            "keep secondary low-level diagnostics in `artifacts`."
        ),
    )
    checks: dict[SingleLineText, bool] = Field(
        default_factory=dict,
        description="Objective factual pass/fail checks observed during the run.",
    )
    artifacts: list[RequiredText] = Field(
        default_factory=list,
        description="Paths to public raw outputs, logs, screenshots, traces, or proofs.",
    )
    summary: str = Field(
        default="",
        description=(
            "One short factual sentence summarizing this run (put detailed breakdowns in "
            "`artifacts`), including early-stop reason if stopped early."
        ),
    )
    elapsed_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description="Optional measured wall-clock runtime in seconds.",
    )
    early_stopped: bool = Field(
        default=False,
        description=(
            "Set `True` whenever this run was stopped early or aborted before completing the full "
            "evaluation protocol so partial metrics record as `reference` rather than canonical `valid`."
        ),
    )
    hidden_detail_paths: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Paths inside `.private_eval/<session>/` (`private_eval_dir`) visible only to "
            "`Experimenter`, `Checker`, and `Watchdog`; never exposed to `Explorer`."
        ),
    )
    submitted_by: str = Field(
        default="",
        description="Seat or role name that submitted this factual result.",
    )
    submitted_at: str = Field(
        default="",
        description="ISO-8601 UTC timestamp recorded when this result was persisted.",
    )

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _normalize_candidate_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lstrip("#")
        return value

    @field_validator("metrics", mode="before")
    @classmethod
    def _normalize_metrics(cls, value: object) -> object:
        return _coerce_ordered_metrics(value)

    @field_validator("summary", "submitted_by", "submitted_at")
    @classmethod
    def _strip_optional_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("artifacts")
    @classmethod
    def _reject_private_eval_in_public_artifacts(
        cls, value: list[str], info: ValidationInfo
    ) -> list[str]:
        if isinstance(info.context, Mapping) and info.context.get("from_storage"):
            return value
        if leaked := [path for path in value if _is_private_eval_path(path)]:
            raise ValueError(
                "Paths under the isolated private holdout directory (`.private_eval/<session>/`) "
                f"must go in `hidden_detail_paths`, not public `artifacts`: {', '.join(leaked)}."
            )
        return value

    def for_viewer(self, viewer: ResultVisibilityRole = "explorer") -> Self:
        """Return a visibility-scoped record stripping `hidden_detail_paths` for `explorer`."""
        if viewer in PRIVILEGED_RESULT_ROLES:
            return self
        filtered_artifacts = [path for path in self.artifacts if not _is_private_eval_path(path)]
        if not self.hidden_detail_paths and len(filtered_artifacts) == len(self.artifacts):
            return self
        return self.model_copy(
            update={
                "artifacts": filtered_artifacts,
                "hidden_detail_paths": [],
            }
        )


class MetricTarget(BaseModel):
    """Canonical `(condition, metric, unit, direction)` key and optional expected target value."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    condition: SingleLineText = Field(
        description="Canonical workload, sample size, and concurrency condition name."
    )
    metric: SingleLineText = Field(
        description="Canonical metric name, including the statistic when relevant."
    )
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    expected_value: FiniteFloat | None = Field(
        default=None,
        description="Optional pre-run predicted metric outcome on the target condition.",
    )
    scope: SingleLineText | None = Field(
        default=None,
        description="Optional applicability scope (`'global'` or a sub-problem slice).",
    )

    def comparison_key(self) -> tuple[str, str, str, str]:
        """Return the 4-tuple comparison key shared with `reporting.comparison_key`."""
        return self.condition, self.metric, self.unit, self.direction


class ParentMetricValue(BaseModel):
    """Measured reference value for an ancestor exploration under the same condition and metric."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    exploration_id: RequiredText
    value: FiniteFloat
    evidence: RequiredText = Field(
        description="Source file or log reference for this parent value."
    )


class ExperimentMetricResult(BaseModel):
    """Single quantitative metric observation (or failed attempt) under one named condition."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    condition: SingleLineText
    metric: SingleLineText
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    status: Literal["valid", "reference", "failed"]
    value: FiniteFloat | None = None
    evidence: RequiredText
    parents: list[ParentMetricValue] = Field(default_factory=list)
    scope: SingleLineText | None = None

    @model_validator(mode="after")
    def _check_value(self) -> Self:
        if self.status == "valid" and self.value is None:
            raise ValueError("A valid measurement requires a value.")
        if self.status == "failed" and self.value is not None:
            raise ValueError("A failed measurement cannot have a value.")
        return self


class StageEvaluationRecord(BaseModel):
    """Archived measurements and timing from an earlier evaluation stage."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    stage: PositiveInt
    duration_seconds: int = Field(default=0, ge=0)
    unit_seconds: int | None = Field(default=None, ge=0)
    expected_duration_seconds: PositiveInt | None = None
    estimated_seconds: PositiveInt | None = None
    measured_at_seconds: FiniteFloat | None = Field(default=None, ge=0)
    evaluation_step: PositiveInt | None = None
    execution_mode: ExecutionMode | None = None
    topology_key: SingleLineText = "default"
    startup_load_seconds: NonNegativeSeconds | None = None
    active_eval_seconds: NonNegativeSeconds | None = None
    profile_paths: list[RequiredText] = Field(default_factory=list)
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)

    def effective_duration_seconds(self) -> int:
        """Return wall-clock seconds, falling back to `startup_load_seconds + active_eval_seconds`."""
        if self.duration_seconds > 0:
            return int(self.duration_seconds)
        span = float(self.startup_load_seconds or 0.0) + float(self.active_eval_seconds or 0.0)
        return max(1, round(span)) if span > 0.0 else 0


class RetryEvaluationRecord(BaseModel):
    """Archived completion timing from an earlier evaluation retry attempt."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    attempt: PositiveInt
    duration_seconds: int = Field(default=0, ge=0)
    unit_seconds: int | None = Field(default=None, ge=0)
    measured_at_seconds: FiniteFloat | None = Field(default=None, ge=0)


# ------------------------------------------------------------------
# Public private-eval path resolution, formatting, and locator helpers
# ------------------------------------------------------------------


def private_eval_directory_for_session(session_directory: Path) -> Path:
    """Return `<session_root.parent>/.private_eval/<session_name>`, physically outside `<session>`."""
    resolved = session_directory.expanduser().resolve()
    return (resolved.parent / PRIVATE_EVAL_CONTAINER_NAME / resolved.name).resolve()


def resolve_existing_private_eval_directory(session_directory: Path) -> Path | None:
    """Return the active isolated `private_eval` directory if present, falling back to legacy `<session>/runtime/private_eval`."""
    isolated = private_eval_directory_for_session(session_directory)
    if isolated.is_dir():
        return isolated
    legacy = (
        session_directory.expanduser().resolve() / WorkflowConfig.RUNTIME_DIR_NAME / "private_eval"
    ).resolve()
    return legacy if legacy.is_dir() else None


def format_explorer_result_block(record: ExperimentResultRecord) -> str:
    """Format one `ExperimentResultRecord` as Explorer-safe prose without exposing `hidden_detail_paths`."""
    safe = record.for_viewer("explorer")
    all_checks_ok = all(safe.checks.values()) if safe.checks else True
    fallback_msg = "Evaluation completed." if all_checks_ok else "Evaluation checks failed."
    tag = f"[{safe.label} | early_stopped]" if safe.early_stopped else f"[{safe.label}]"
    lines = [f"{tag} {safe.summary.strip() or fallback_msg}"]
    if safe.metrics:
        lines.append("- Metrics: " + ", ".join(f"{k}={v:g}" for k, v in safe.metrics.items()))
    if safe.checks:
        lines.append(
            "- Checks: "
            + ", ".join(f"{k}={'pass' if ok else 'fail'}" for k, ok in safe.checks.items())
        )
    if safe.elapsed_seconds is not None:
        lines.append(f"- Elapsed: {safe.elapsed_seconds:.1f}s")
    public_artifacts = [p.strip() for p in safe.artifacts if p.strip()]
    if public_artifacts:
        lines.append("- Artifacts: " + ", ".join(f"`{p}`" for p in public_artifacts))
    if record.hidden_detail_paths:
        lines.append(
            "- Hidden holdout logs stored in the restricted private holdout directory (Checker/Watchdog only)."
        )
    if safe.submitted_by:
        lines.append(f"- Submitted by: {safe.submitted_by}")
    return "\n".join(lines)


def strip_evidence_locator(reference: str) -> str:
    """Strip trailing `#fragment` (only after the last path separator) and `:line[:col]` suffixes.

    Directory segments containing `#` (such as `explorations/#0-baseline/artifacts/metrics.json`)
    are preserved intact; `#fragment` is removed only when it follows a non-empty filename segment
    after the final `/` or `\\`.
    """
    last_sep = max(reference.rfind("/"), reference.rfind("\\"))
    hash_index = reference.find("#", last_sep + 2)
    without_fragment = reference[:hash_index] if hash_index != -1 else reference
    return re.sub(r":\d+(?::\d+)?$", "", without_fragment.rstrip()).rstrip(":")


# ------------------------------------------------------------------
# Internal normalization and private-eval path guards
# ------------------------------------------------------------------


def _path_has_private_eval_segment(raw_path: str) -> bool:
    normalized = posixpath.normpath(raw_path.strip().replace("\\", "/"))
    parts = [segment.lower() for segment in normalized.split("/") if segment and segment != "."]
    if parts and len(parts[0]) >= 2 and parts[0][1] == ":" and parts[0][0].isalpha():
        drive_tail = parts[0][2:]
        if drive_tail:
            parts[0] = drive_tail
        else:
            parts.pop(0)
    while parts and parts[0] == "..":
        parts.pop(0)
    if not parts:
        return False
    if PRIVATE_EVAL_CONTAINER_NAME in parts or parts[0] == "private_eval":
        return True
    return any(
        parts[idx] == "runtime" and parts[idx + 1] == "private_eval"
        for idx in range(len(parts) - 1)
    )


def _is_private_eval_path(raw_path: str) -> bool:
    """Return True when `raw_path` (or its resolved symlink target) references `.private_eval/` or `runtime/private_eval/`."""
    stripped = strip_evidence_locator(raw_path).strip()
    if not stripped:
        return False
    if _path_has_private_eval_segment(stripped):
        return True
    try:
        candidate = Path(stripped).expanduser()
        resolved = str(candidate.resolve())
        if _path_has_private_eval_segment(resolved):
            return True
    except (OSError, RuntimeError, ValueError):
        try:
            for parent in Path(stripped).expanduser().parents:
                if parent.is_symlink() or parent.exists():
                    if _path_has_private_eval_segment(str(parent.resolve())):
                        return True
                    break
        except (OSError, RuntimeError, ValueError):
            return False
    return False


def _coerce_ordered_metrics(value: object) -> object:
    """Convert ordered `[{'name', 'value'}]` or `[[name, value]]` arrays into an ordered `dict`."""
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, list):
        return value
    ordered: dict[str, object] = {}
    for index, entry in enumerate(value):
        if isinstance(entry, Mapping):
            extra_keys = set(entry) - {"name", "value"}
            if extra_keys:
                raise ValueError(
                    f"metrics[{index}] has unexpected keys: {', '.join(sorted(map(str, extra_keys)))}"
                )
            if "name" not in entry or "value" not in entry:
                raise ValueError(f"metrics[{index}] must provide both 'name' and 'value'")
            name, metric_val = entry["name"], entry["value"]
        elif isinstance(entry, list | tuple) and len(entry) == 2:
            name, metric_val = entry
        else:
            raise ValueError(f"metrics[{index}] must be an object {{'name': str, 'value': number}}")
        if not isinstance(name, str):
            raise ValueError(f"metrics[{index}].name must be a string, got {type(name).__name__}")
        if name in ordered:
            raise ValueError(f"Duplicate metric name {name!r} in metrics")
        ordered[name] = metric_val
    return ordered
