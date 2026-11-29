# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experiment reports submitted by Experimenters or external operators for an exploration item."""

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText


class ParentMetricValue(BaseModel):
    """Evidence for a direct parent configuration measured on the same comparison basis."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    exploration_id: RequiredText
    value: FiniteFloat
    evidence: RequiredText = Field(description="Source file or log reference for this parent value.")


class ExperimentMetricResult(BaseModel):
    """One reported metric under a specific workload and set of conditions."""

    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True,
        json_schema_extra={"examples": [{
            "condition": "random workload, 32 requests, concurrency 1",
            "metric": "output token throughput",
            "unit": "tok/s",
            "direction": "higher",
            "status": "valid",
            "value": 120.5,
            "evidence": "example/candidate/metrics.json#output_throughput",
            "parent": {
                "exploration_id": "0",
                "value": 100.2,
                "evidence": "example/initial/metrics.json#output_throughput",
            },
        }]},
    )

    condition: SingleLineText = Field(description=(
        "Name the dataset or workload, sample and execution conditions. Distinguish a focused probe "
        "from the full evaluation; reuse the same name for comparable runs."
    ))
    metric: SingleLineText = Field(description="Metric name, including the statistic when relevant.")
    unit: SingleLineText
    direction: Literal["higher", "lower"]
    status: Literal["valid", "reference", "failed"] = Field(
        description="Comparable and meets task constraints, reference only, or a failed attempt, respectively.",
    )
    value: FiniteFloat | None = Field(default=None, description="Measured value; required for valid and absent for failed.")
    evidence: RequiredText = Field(description="Source file or log reference for the value or failed attempt.")
    parent: ParentMetricValue | None = Field(
        default=None,
        description="Only a measured direct parent configuration; inherits this row's condition, metric and unit.",
    )

    @model_validator(mode="after")
    def check_value(self) -> Self:
        """Reject status/value combinations that report a missing or unobserved result as valid."""
        if self.status == "valid" and self.value is None:
            raise ValueError("A valid measurement requires a value.")
        if self.status == "failed" and self.value is not None:
            raise ValueError("A failed measurement cannot have a value.")
        return self


@dataclass(frozen=True)
class ExperimentReport:
    """The result for one exploration item, including whether its resources can be reused."""

    text: str
    summary: str | None
    resources_released: bool
    measurements: list[ExperimentMetricResult] = field(default_factory=list)

    def validate_measurements(self, direct_parent_ids: Collection[str]) -> None:
        """Before accepting the report, check for repeated metrics and unrelated comparison parents."""
        seen: set[tuple[str, str]] = set()
        for measurement in self.measurements:
            key = measurement.condition, measurement.metric
            if key in seen:
                raise ValueError(
                    f"Duplicate measurement for condition {measurement.condition!r} and metric {measurement.metric!r}."
                )
            seen.add(key)

            # A parent may be remeasured alongside the candidate; its value need not match an earlier report.
            parent = measurement.parent
            if parent is not None and parent.exploration_id not in direct_parent_ids:
                raise ValueError(
                    f"Measurement parent {parent.exploration_id!r} is not a direct parent "
                    f"for condition {measurement.condition!r} and metric {measurement.metric!r}."
                )
