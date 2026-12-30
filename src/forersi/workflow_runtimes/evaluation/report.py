# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Objective experiment result records, legacy report adapters, and local evidence checks.

Owns `ExperimentResultRecord`, the universal, verdict-free record an `Experimenter` submits for
a candidate under any free-form `label` (such as `"fast"`, `"dev_150"`, `"blind_90"`, `"cuda_fp8"`,
or `"ablation_1"`), together with role-scoped visibility redaction for `hidden_detail_paths`
(`.private_eval/<session>/`), local file-citation validation, and transitional structured metric
models still read by saved sessions and viewers.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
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
    "EXPERIMENT_REPORT_FILENAME",
    "EXPERIMENT_REPORT_MARKDOWN_FILENAME",
    "PRIVATE_EVAL_CONTAINER_NAME",
    "PRIVILEGED_RESULT_ROLES",
    "ExecutionMode",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "ExperimentResultRecord",
    "MetricTarget",
    "ParentMetricValue",
    "ResultVisibilityRole",
    "RetryEvaluationRecord",
    "StageEvaluationRecord",
    "evidence_path_candidates",
    "format_explorer_result_block",
    "private_eval_directory_for_session",
    "resolve_existing_private_eval_directory",
    "strip_evidence_locator",
    "validate_local_evidence",
    "validate_local_profile_path",
]

type ExecutionMode = Literal["hot_reload", "warm_reuse", "cold_start"]
type ResultVisibilityRole = Literal["explorer", "experimenter", "checker", "watchdog"]
type NonNegativeSeconds = Annotated[FiniteFloat, Field(ge=0)]

PRIVILEGED_RESULT_ROLES: frozenset[ResultVisibilityRole] = frozenset(
    {"experimenter", "checker", "watchdog"}
)

EXPERIMENT_REPORT_FILENAME = "experiment_report.json"
EXPERIMENT_REPORT_MARKDOWN_FILENAME = "experiment_report.md"
PRIVATE_EVAL_CONTAINER_NAME = ".private_eval"
MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES = 1024 * 1024
_REMOTE_LOCATOR_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|[A-Za-z0-9._@-]{2,}:(?![\\/]))")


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


def _is_private_eval_path(raw_path: str) -> bool:
    """Return True when `raw_path` references ForeRSI's isolated `.private_eval/` or legacy `runtime/private_eval/` directory."""
    normalized = posixpath.normpath(strip_evidence_locator(raw_path).replace("\\", "/"))
    parts = [segment.lower() for segment in normalized.split("/") if segment and segment != "."]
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


def _coerce_ordered_metrics(value: object) -> object:
    """Convert ordered `[{'name', 'value'}]` or `[[name, value]]` arrays into an ordered `dict`."""
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, list):
        return value
    ordered: dict[object, object] = {}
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
        if name in ordered:
            raise ValueError(f"Duplicate metric name {name!r} in metrics")
        ordered[name] = metric_val
    return ordered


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
        BeforeValidator(_coerce_ordered_metrics),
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
        description="Objective factual observation, including early-stop reason if stopped early.",
    )
    elapsed_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description="Optional measured wall-clock runtime in seconds.",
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


def format_explorer_result_block(record: ExperimentResultRecord) -> str:
    """Format one `ExperimentResultRecord` as Explorer-safe prose without exposing `hidden_detail_paths`."""
    safe = record.for_viewer("explorer")
    all_checks_ok = all(safe.checks.values()) if safe.checks else True
    fallback_msg = "Evaluation completed." if all_checks_ok else "Evaluation checks failed."
    lines = [f"[{safe.label}] {safe.summary.strip() or fallback_msg}"]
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


# ------------------------------------------------------------------
# Transitional structured metric & report models (read by saved sessions & viewers)
# ------------------------------------------------------------------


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
    rung_id: SingleLineText | None = Field(
        default=None,
        description="Optional legacy evaluation tier tag preserved for saved session compatibility.",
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
    rung_id: SingleLineText | None = None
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


@dataclass(frozen=True)
class ExperimentReport:
    """Validated runtime representation of one exploration item's measurement outcome."""

    text: str
    summary: str | None
    resources_released: bool
    measurements: list[ExperimentMetricResult] = field(default_factory=list)
    experiment_commands: list[str] = field(default_factory=list)
    estimated_seconds: int | None = None
    execution_mode: ExecutionMode | None = None
    startup_load_seconds: float | None = None
    active_eval_seconds: float | None = None
    profile_paths: list[str] = field(default_factory=list)

    def validate_measurements(
        self,
        ancestor_ids: Collection[str],
        *,
        local_roots: Sequence[Path] = (),
        relative_base: Path | None = None,
    ) -> None:
        """Verify unique `(condition, metric)` keys, ancestor references, and local evidence paths."""
        seen: set[tuple[str, str]] = set()
        for measurement in self.measurements:
            key = measurement.condition, measurement.metric
            if key in seen:
                raise ValueError(
                    f"Duplicate measurement for condition {measurement.condition!r} and metric {measurement.metric!r}."
                )
            seen.add(key)

            ids = [parent.exploration_id for parent in measurement.parents]
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"Repeated parent comparison for condition {key[0]!r} and metric {key[1]!r}."
                )
            if unrelated := set(ids).difference(ancestor_ids):
                raise ValueError(
                    f"Not ancestors for {key[0]!r} / {key[1]!r}: {', '.join(sorted(unrelated))}."
                )

            validate_local_evidence(
                measurement.evidence, local_roots=local_roots, relative_base=relative_base
            )
            for parent in measurement.parents:
                validate_local_evidence(
                    parent.evidence, local_roots=local_roots, relative_base=relative_base
                )
        for profile_path in self.profile_paths:
            validate_local_profile_path(
                profile_path,
                local_roots=local_roots,
                relative_base=relative_base,
            )

    def parent_record_entries(self) -> dict[str, str]:
        """Format measured parent observations as attributed Markdown bullets keyed by `parent_id`."""
        entries: dict[str, list[str]] = {}
        for measurement in self.measurements:
            for parent in measurement.parents:
                entries.setdefault(parent.exploration_id, []).append(
                    f"- {measurement.condition} / {measurement.metric}: {parent.value} "
                    f"{measurement.unit} — {parent.evidence}"
                )
        return {parent_id: "\n".join(lines) for parent_id, lines in entries.items()}


class ExperimentReportSubmission(BaseModel):
    """JSON schema for `experiment_report.json` (with optional companion `experiment_report.md`)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    experiment_commands: list[RequiredText] = Field(default_factory=list)
    estimated_seconds: PositiveInt | None = None
    execution_mode: ExecutionMode | None = None
    startup_load_seconds: NonNegativeSeconds | None = None
    active_eval_seconds: NonNegativeSeconds | None = None
    profile_paths: list[RequiredText] = Field(default_factory=list)
    experiment_summary: SingleLineText
    resources_released: bool
    measurements: list[ExperimentMetricResult]

    def synthesize_report_text(self) -> str:
        """Format a concise factual receipt when `experiment_report.md` is omitted or empty."""
        lines: list[str] = [self.experiment_summary.strip()]
        exec_bits: list[str] = []
        if self.execution_mode:
            exec_bits.append(f"mode `{self.execution_mode}`")
        if self.startup_load_seconds is not None:
            exec_bits.append(f"startup/load {float(self.startup_load_seconds):g}s")
        if self.active_eval_seconds is not None:
            exec_bits.append(f"active eval {float(self.active_eval_seconds):g}s")
        if exec_bits:
            lines.append("- Execution: " + ", ".join(exec_bits))
        if self.profile_paths:
            lines.append(
                "- Profile & diagnostic artifacts: "
                + ", ".join(f"`{p}`" for p in self.profile_paths)
            )
        if self.experiment_commands:
            lines.append(
                "- Executed commands: " + "; ".join(f"`{cmd}`" for cmd in self.experiment_commands)
            )
        for row in self.measurements:
            val_txt = "failed" if row.value is None else f"{row.value} {row.unit}".strip()
            lines.append(
                f"- `{row.condition} / {row.metric}`: {val_txt} "
                f"(`{row.status}`, evidence: `{row.evidence}`)"
            )
        return "\n".join(lines)

    def report_for(
        self,
        exploration_id: str,
        *,
        report_markdown_path: Path | None = None,
    ) -> ExperimentReport:
        """Convert this JSON submission (plus optional `experiment_report.md`) into an `ExperimentReport`."""
        if self.exploration_id != exploration_id:
            raise ValueError(
                f"This file must describe exploration {exploration_id!r}, not {self.exploration_id!r}."
            )
        report_text = ""
        if report_markdown_path is not None:
            if report_markdown_path.is_symlink():
                raise ValueError(f"Expected a regular file, not a symlink: {report_markdown_path}")
            if report_markdown_path.is_file():
                size = report_markdown_path.stat().st_size
                if size > MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES:
                    raise ValueError(
                        f"{report_markdown_path.name} ({size} bytes) exceeds the 1 MiB limit; "
                        "keep raw logs in artifacts/ or remote storage."
                    )
                report_text = report_markdown_path.read_text(encoding="utf-8").strip()
        if not report_text:
            report_text = self.synthesize_report_text()
        return ExperimentReport(
            report_text,
            self.experiment_summary,
            self.resources_released,
            self.measurements,
            self.experiment_commands,
            self.estimated_seconds,
            self.execution_mode,
            float(self.startup_load_seconds) if self.startup_load_seconds is not None else None,
            float(self.active_eval_seconds) if self.active_eval_seconds is not None else None,
            list(self.profile_paths),
        )


# ------------------------------------------------------------------
# Local evidence citation validation and locator parsing
# ------------------------------------------------------------------


def validate_local_evidence(
    evidence: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that explicit local file citations under `local_roots` or `artifacts/` exist on disk."""
    resolved_roots = tuple(root.resolve() for root in local_roots)
    resolved_base = relative_base.resolve() if relative_base is not None else None
    missing: Path | None = None

    for reference in evidence_path_candidates(evidence):
        path = Path(strip_evidence_locator(reference))
        try:
            if path.is_absolute():
                candidate = path.resolve()
                if not any(candidate.is_relative_to(root) for root in resolved_roots):
                    continue
            elif resolved_base is not None and path.parts and path.parts[0] == "artifacts":
                candidate = (resolved_base / path).resolve()
                if not candidate.is_relative_to(resolved_base):
                    raise ValueError(f"Evidence path escapes the item directory: {reference}")
            else:
                continue
            if candidate.exists():
                return
            missing = candidate
        except OSError:
            continue

    if missing is not None:
        raise ValueError(f"Evidence path does not exist: {missing}")


def validate_local_profile_path(
    profile_path: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that local `profile_paths` entries (`artifacts/...` or local roots) exist."""
    raw = strip_evidence_locator(profile_path.strip().strip("`\"'"))
    if not raw or _REMOTE_LOCATOR_RE.match(raw):
        return
    resolved_roots = tuple(root.resolve() for root in local_roots)
    resolved_base = relative_base.resolve() if relative_base is not None else None
    path = Path(raw)
    if path.is_absolute():
        candidate = path.resolve()
        if (
            any(candidate.is_relative_to(root) for root in resolved_roots)
            and not candidate.exists()
        ):
            raise ValueError(f"Profile path does not exist: {candidate}")
        return

    allowed_bases: list[Path] = []
    if resolved_base is not None:
        allowed_bases.append(resolved_base)
    for root in resolved_roots:
        if root not in allowed_bases:
            allowed_bases.append(root)
    if not allowed_bases:
        return

    if resolved_base is not None and path.parts and path.parts[0] == "artifacts":
        candidate = (resolved_base / path).resolve()
        if not candidate.is_relative_to(resolved_base):
            raise ValueError(f"Profile path escapes the item directory: {profile_path}")
        if not candidate.exists():
            raise ValueError(f"Profile path does not exist: {candidate}")
        return

    in_bounds_candidates: list[Path] = []
    for base in allowed_bases:
        candidate = (base / path).resolve()
        if any(candidate.is_relative_to(b) for b in allowed_bases):
            if candidate.exists():
                return
            in_bounds_candidates.append(candidate)
    if not in_bounds_candidates:
        raise ValueError(f"Profile path escapes session directories: {profile_path}")
    raise ValueError(f"Profile path does not exist: {in_bounds_candidates[0]}")


def evidence_path_candidates(evidence: str) -> list[str]:
    """Extract candidate leading file paths from `evidence`, handling quotes/backticks and prose."""
    text = evidence.strip()
    if not text:
        return []
    if text[0] in "`\"'":
        reference, closing, _ = text[1:].partition(text[0])
        return [reference] if closing else []
    candidates = [text]
    for sep in ("; ", " — ", " (", ", "):
        if sep in text:
            head = text.partition(sep)[0].strip().rstrip(",;:)")
            if head and head not in candidates:
                candidates.append(head)
    if len(words := text.split(maxsplit=1)) == 2:
        token = words[0].rstrip(",;:)")
        if token and token not in candidates:
            candidates.append(token)
    return candidates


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
