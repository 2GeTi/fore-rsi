# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured experiment report models and local evidence citation verification.

Experimenters and external operators write structured metrics to `experiment_report.json`
(`ExperimentReportSubmission`) and detailed narrative notes to `experiment_report.md` in an
item's pool directory. `ExperimentSubflow` converts and validates them into an `ExperimentReport`
before persisting `ExperimentMetricResult` rows into `ExplorationPool`, where `write_task_report`
and `WorkProgressApp` compare candidates against baseline `#0` and ancestor explorations.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    model_validator,
)

from forersi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "EXPERIMENT_REPORT_FILENAME",
    "EXPERIMENT_REPORT_MARKDOWN_FILENAME",
    "MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "MetricTarget",
    "ParentMetricValue",
    "StageEvaluationRecord",
    "evidence_path_candidates",
    "strip_evidence_locator",
    "validate_local_evidence",
]

EXPERIMENT_REPORT_FILENAME = "experiment_report.json"
EXPERIMENT_REPORT_MARKDOWN_FILENAME = "experiment_report.md"
MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES = 1024 * 1024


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
        description=(
            "Optional pre-run predicted metric outcome for this specific candidate node "
            "(used to diagnose predicted-vs-measured mechanism deltas; omit on baseline #0, "
            "as whole-task optimization always pushes toward physical limits without a preset cap)."
        ),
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

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        json_schema_extra={
            "examples": [
                {
                    "condition": "random workload, 32 requests, concurrency 1",
                    "metric": "output token throughput",
                    "unit": "tok/s",
                    "direction": "higher",
                    "status": "valid",
                    "value": 120.5,
                    "evidence": "example/candidate/metrics.json#output_throughput",
                    "parents": [
                        {
                            "exploration_id": "0",
                            "value": 100.2,
                            "evidence": "example/initial/metrics.json#output_throughput",
                        }
                    ],
                }
            ]
        },
    )

    condition: SingleLineText = Field(
        description=(
            "Name the dataset or workload, sample and execution conditions. Distinguish an exploratory "
            "slice from the canonical evaluation; reuse the exact name across comparable runs."
        )
    )
    metric: SingleLineText = Field(
        description="Metric name, including the statistic when relevant."
    )
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    status: Literal["valid", "reference", "failed"] = Field(
        description="Comparable and meets task constraints, reference only, or a failed attempt, respectively.",
    )
    value: FiniteFloat | None = Field(
        default=None, description="Measured value; required for valid and absent for failed."
    )
    evidence: RequiredText = Field(
        description="Source file or log reference for the value or failed attempt."
    )
    parents: list[ParentMetricValue] = Field(
        default_factory=list,
        description="Ancestor configurations (such as baseline #0 or direct parents) actually measured under this row's condition, metric and unit.",
    )

    @model_validator(mode="after")
    def check_value(self) -> Self:
        """Enforce that `valid` rows carry a finite number and `failed` rows omit `value`."""
        if self.status == "valid" and self.value is None:
            raise ValueError("A valid measurement requires a value.")
        if self.status == "failed" and self.value is not None:
            raise ValueError("A failed measurement cannot have a value.")
        return self


class StageEvaluationRecord(BaseModel):
    """Archived measurements and completion timing from an earlier `advance_experiment` stage."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    stage: PositiveInt
    duration_seconds: int = Field(default=0, ge=0)
    measured_at_seconds: FiniteFloat | None = Field(default=None, ge=0)
    evaluation_step: PositiveInt | None = None
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)


@dataclass(frozen=True)
class ExperimentReport:
    """Validated runtime representation of one exploration item's measurement outcome and cleanup status."""

    text: str
    summary: str | None
    resources_released: bool
    measurements: list[ExperimentMetricResult] = field(default_factory=list)
    experiment_commands: list[str] = field(default_factory=list)
    estimated_seconds: int | None = None

    def validate_measurements(
        self,
        ancestor_ids: Collection[str],
        *,
        local_roots: Sequence[Path] = (),
        relative_base: Path | None = None,
    ) -> None:
        """Verify unique `(condition, metric)` keys, ancestor references, and local evidence paths.

        Called by `ExperimentSubflow.read_experiment_report` before accepting a report.

        Validation pipeline per `ExperimentMetricResult`:
            check unique (condition, metric) --> check unique & valid ancestor `parents` IDs
                --> verify candidate `evidence` path --> verify each parent's `evidence` path
        """
        seen: set[tuple[str, str]] = set()
        for measurement in self.measurements:
            # Stage 1: Reject duplicate metric rows within the same report.
            key = measurement.condition, measurement.metric
            if key in seen:
                raise ValueError(
                    f"Duplicate measurement for condition {measurement.condition!r} and metric {measurement.metric!r}."
                )
            seen.add(key)

            # Stage 2: Ensure parent comparisons reference distinct ancestors of this item.
            ids = [parent.exploration_id for parent in measurement.parents]
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"Repeated parent comparison for condition {key[0]!r} and metric {key[1]!r}."
                )
            if unrelated := set(ids).difference(ancestor_ids):
                raise ValueError(
                    f"Not ancestors for {key[0]!r} / {key[1]!r}: {', '.join(sorted(unrelated))}."
                )

            # Stage 3: Verify any local session or workspace file paths cited as evidence exist on disk.
            validate_local_evidence(
                measurement.evidence, local_roots=local_roots, relative_base=relative_base
            )
            for parent in measurement.parents:
                validate_local_evidence(
                    parent.evidence, local_roots=local_roots, relative_base=relative_base
                )

    def parent_record_entries(self) -> dict[str, str]:
        """Format measured parent observations as attributed Markdown bullets keyed by `parent_id`.

        Passed to `ExplorationPool.update(parent_entries=...)` by `ExperimentSubflow.finish_measurement`
        so parent records link follow-up comparisons without altering parent `measurements`.
        """
        entries: dict[str, list[str]] = {}
        for measurement in self.measurements:
            for parent in measurement.parents:
                entries.setdefault(parent.exploration_id, []).append(
                    f"- {measurement.condition} / {measurement.metric}: {parent.value} "
                    f"{measurement.unit} — {parent.evidence}"
                )
        return {parent_id: "\n".join(lines) for parent_id, lines in entries.items()}


class ExperimentReportSubmission(BaseModel):
    """JSON schema for `experiment_report.json` paired with `experiment_report.md`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands executed for this experiment, in execution order.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description="Pre-run wall-clock estimate in seconds determined by the Experimenter.",
    )
    experiment_summary: SingleLineText
    resources_released: bool
    measurements: list[ExperimentMetricResult]

    def report_for(
        self,
        exploration_id: str,
        *,
        report_markdown_path: Path,
    ) -> ExperimentReport:
        """Convert this JSON submission and companion `experiment_report.md` into an `ExperimentReport`."""
        if self.exploration_id != exploration_id:
            raise ValueError(
                f"This file must describe exploration {exploration_id!r}, not {self.exploration_id!r}."
            )
        if report_markdown_path.is_symlink():
            raise ValueError(f"Expected a regular file, not a symlink: {report_markdown_path}")
        if not report_markdown_path.is_file():
            raise ValueError(f"Write the Markdown report to {EXPERIMENT_REPORT_MARKDOWN_FILENAME}.")
        size = report_markdown_path.stat().st_size
        if size > MAX_EXPERIMENT_REPORT_MARKDOWN_BYTES:
            raise ValueError(
                f"{report_markdown_path.name} ({size} bytes) exceeds the 1 MiB limit; "
                "keep raw logs in artifacts/ or remote storage."
            )
        report_text = report_markdown_path.read_text(encoding="utf-8").strip()
        if not report_text:
            raise ValueError(f"{report_markdown_path.name} must not be empty.")
        return ExperimentReport(
            report_text,
            self.experiment_summary,
            self.resources_released,
            self.measurements,
            self.experiment_commands,
            self.estimated_seconds,
        )


def validate_local_evidence(
    evidence: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that explicit local file citations under `local_roots` or `artifacts/` exist on disk.

    Called by `ExperimentReport.validate_measurements` and `submit_exploration_update`.
    Absolute paths outside `local_roots` (for example remote cluster logs) and free-form
    prose notes are left to human/Checker review; paths under `local_roots` or relative
    `artifacts/...` paths under `relative_base` must resolve within bounds and exist.
    """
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


# ------------------------------------------------------------------
# Evidence string parsing helpers
# ------------------------------------------------------------------


def evidence_path_candidates(evidence: str) -> list[str]:
    """Extract candidate leading file paths from `evidence`, handling quotes/backticks and trailing prose."""
    text = evidence.strip()
    if not text:
        return []
    if text[0] in "`\"'":
        reference, closing, _ = text[1:].partition(text[0])
        return [reference] if closing else []
    # Check the full string first (paths may contain spaces), then delimiter-trimmed prefixes and the leading token.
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
    """Strip trailing `#json_pointer` fragments and `:line[:col]` suffixes from a file citation."""
    without_fragment = reference.partition("#")[0].rstrip()
    return re.sub(r":\d+(?::\d+)?$", "", without_fragment).rstrip(":")
