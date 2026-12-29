# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured experiment report models and local evidence citation verification.

Experimenters and external operators write structured metrics, profiling artifact paths, and
executed commands directly to `experiment_report.json` (`ExperimentReportSubmission`), with
`experiment_report.md` optional (auto-synthesizing a concise factual receipt when omitted).
`ExperimentLeaseTable` validates them into an `ExperimentReport` before persisting rows into
`ExplorationPool`, where `write_task_report` and `WorkProgressApp` compare candidates against
baseline `#0` and ancestor explorations.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Self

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
    "ExecutionMode",
    "ExperimentMetricResult",
    "ExperimentReport",
    "ExperimentReportSubmission",
    "MetricTarget",
    "ParentMetricValue",
    "RetryEvaluationRecord",
    "StageEvaluationRecord",
    "WarmStateHygieneReceipt",
    "split_evidence_locator",
    "strip_evidence_locator",
    "validate_local_evidence",
    "validate_local_profile_path",
]

type ExecutionMode = Literal["hot_reload", "warm_reuse", "cold_start"]
type NonNegativeSeconds = Annotated[FiniteFloat, Field(ge=0)]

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
            "Optional pre-run predicted metric outcome for this specific candidate node on the "
            "evaluation rung and condition actually requested (non-canonical ladder rungs align "
            "to matching `reference` or canonical sub-slice baselines; canonical rungs align to "
            "canonical baselines), bounded by the targeted sub-component's measured cost or loss "
            "share in `target_profile.md`, diagnostic outputs (`shared/findings.json`), or "
            "`<5-15s` probes (omit on baseline #0; bugfix or parity-decoupling nodes state honest "
            "expected post-fix or parity values)."
        ),
    )
    rung_id: SingleLineText | None = Field(
        default=None,
        description="Optional evaluation ladder rung ID (`'probe'`, `'screen'`, `'screen:dqi'`, `'full'`).",
    )
    scope: SingleLineText | None = Field(
        default=None,
        description="Optional applicability scope (`'global'`, `'invsqrt'`, `'dqi'`, `'prefill'`, `'fold-0'`).",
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
    rung_id: SingleLineText | None = Field(
        default=None,
        description="Optional evaluation ladder rung ID that produced this measurement.",
    )
    scope: SingleLineText | None = Field(
        default=None,
        description="Optional applicability scope (`'global'` or a sub-problem/stage slice such as `'dqi'` or `'prefill'`).",
    )

    @model_validator(mode="after")
    def check_value(self) -> Self:
        """Enforce that `valid` rows carry a finite number and `failed` rows omit `value`."""
        if self.status == "valid" and self.value is None:
            raise ValueError("A valid measurement requires a value.")
        if self.status == "failed" and self.value is not None:
            raise ValueError("A failed measurement cannot have a value.")
        return self


class WarmStateHygieneReceipt(BaseModel):
    """Structured state-flush and workload-conservation receipt for `warm_reuse` / `hot_reload` runs."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    mutable_state_flushed: bool = Field(
        description=(
            "True when mutable resident caches, KV/radix buffers, and per-request session state "
            "were explicitly flushed or reset before active benchmark scoring began."
        )
    )
    flushed_surfaces: list[SingleLineText] = Field(
        default_factory=list,
        description=(
            "Concrete resident state surfaces flushed or reset before scoring (for example "
            "`kv_cache`, `radix_prefix_cache`, `cudagraph_workspace`, or `query_plan_cache`; "
            "may be empty for stateless resident workers)."
        ),
    )
    cached_hit_residual: FiniteFloat = Field(
        default=0.0,
        ge=0,
        description=(
            "Observed residual cross-run cache hit count or fraction at run start after flush "
            "(must equal `0.0` so prior-candidate resident state never leaks into active scoring)."
        ),
    )
    expected_workload_units: FiniteFloat = Field(
        gt=0,
        description=(
            "Baseline `#0` or rung target workload volume for the evaluated slice "
            "(such as request count, prompt/output tokens, samples, or circuit shots)."
        ),
    )
    observed_workload_units: FiniteFloat = Field(
        gt=0,
        description="Actual workload volume processed and scored during this warm/hot evaluation.",
    )
    workload_unit: SingleLineText = Field(
        default="units",
        description=(
            "Physical unit of `expected_workload_units` and `observed_workload_units` "
            "(such as `requests`, `tokens`, `samples`, or `shots`)."
        ),
    )
    max_workload_drift_pct: FiniteFloat = Field(
        default=0.0,
        ge=0,
        le=20.0,
        description=(
            "Maximum permitted relative drift percentage between `observed_workload_units` and "
            "`expected_workload_units` (`0.0` for exact counts; up to `20.0` only when stochastic "
            "output length varies within `#0` parity rules)."
        ),
    )
    evidence: RequiredText = Field(
        description=(
            "Local `artifacts/...` log or JSON citation recording the pre-run state flush "
            "and post-run processed workload count."
        )
    )

    @model_validator(mode="after")
    def check_hygiene_and_workload_conservation(self) -> Self:
        """Enforce explicit state flush, zero cross-run cache residual, and workload conservation."""
        if not self.mutable_state_flushed:
            raise ValueError(
                "`warm_state_hygiene.mutable_state_flushed` must be `true` for comparable warm/hot evaluations."
            )
        if float(self.cached_hit_residual) != 0.0:
            raise ValueError(
                "`warm_state_hygiene.cached_hit_residual` must equal `0.0` after flushing mutable "
                f"resident state (got {self.cached_hit_residual})."
            )
        drift_pct = (
            abs(float(self.observed_workload_units) - float(self.expected_workload_units))
            / float(self.expected_workload_units)
            * 100.0
        )
        if drift_pct > float(self.max_workload_drift_pct) + 1e-6:
            raise ValueError(
                f"`warm_state_hygiene` workload drift {drift_pct:.3f}% "
                f"(`observed={self.observed_workload_units}` vs `expected={self.expected_workload_units}` "
                f"{self.workload_unit}) exceeds `max_workload_drift_pct={self.max_workload_drift_pct}%`."
            )
        return self


class StageEvaluationRecord(BaseModel):
    """Archived measurements and completion timing from an earlier `advance_experiment` stage."""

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
        """Return recorded wall-clock seconds, falling back to `startup_load_seconds + active_eval_seconds`."""
        if self.duration_seconds > 0:
            return int(self.duration_seconds)
        span = float(self.startup_load_seconds or 0.0) + float(self.active_eval_seconds or 0.0)
        return max(1, round(span)) if span > 0.0 else 0


class RetryEvaluationRecord(BaseModel):
    """Archived completion timing from an earlier `retry_experiment` evaluation attempt."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    attempt: PositiveInt
    duration_seconds: int = Field(default=0, ge=0)
    unit_seconds: int | None = Field(default=None, ge=0)
    measured_at_seconds: FiniteFloat | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class ExperimentReport:
    """Validated runtime representation of one exploration item's measurement outcome and cleanup status."""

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
    warm_state_hygiene: WarmStateHygieneReceipt | None = None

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
        for profile_path in self.profile_paths:
            validate_local_profile_path(
                profile_path,
                local_roots=local_roots,
                relative_base=relative_base,
            )
        if self.warm_state_hygiene is not None:
            validate_local_evidence(
                self.warm_state_hygiene.evidence,
                local_roots=local_roots,
                relative_base=relative_base,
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
    """JSON schema for `experiment_report.json` (with optional companion `experiment_report.md`)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    experiment_commands: list[RequiredText] = Field(
        default_factory=list,
        description="Concrete shell commands actually executed (or adjusted) for this experiment, in execution order.",
    )
    estimated_seconds: PositiveInt | None = Field(
        default=None,
        description=(
            "Optional pre-run wall-clock estimate fallback for manually relayed external runs "
            "(omit on normal `Experimenter` runs, where pre-run estimates calibrate automatically "
            "before measurement and are never overwritten post-run)."
        ),
    )
    execution_mode: ExecutionMode | None = Field(
        default=None,
        description=(
            "How this benchmark run launched: 'hot_reload' (in-place operator, hook, or weight "
            "hot-swap on a live resident service), 'warm_reuse' (back-to-back evaluation reusing "
            "an already-loaded resident service/container without cold reload), or 'cold_start' "
            "(full process launch and cold model/asset initialization)."
        ),
    )
    startup_load_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description=(
            "Wall-clock seconds spent starting processes, compiling, or loading weights/assets "
            "before active benchmark scoring began (0.0 when already resident)."
        ),
    )
    active_eval_seconds: NonNegativeSeconds | None = Field(
        default=None,
        description=(
            "Wall-clock seconds spent in active benchmark workload execution after startup/load."
        ),
    )
    profile_paths: list[RequiredText] = Field(
        default_factory=list,
        description=(
            "Optional paths to profiling, trace, or diagnostic artifacts produced or updated "
            "during this evaluation (such as `artifacts/...` or `shared/findings.json`)."
        ),
    )
    warm_state_hygiene: WarmStateHygieneReceipt | None = Field(
        default=None,
        description=(
            "Optional structured state-flush and workload-conservation receipt for completed "
            "non-`#0` `warm_reuse` and `hot_reload` evaluations on stateful resident services "
            "(`mutable_state_flushed=true`, `flushed_surfaces=[...]`, `cached_hit_residual=0.0`, "
            "`expected_workload_units`, `observed_workload_units`, and local `artifacts/...` "
            "`evidence`); may be omitted by stateless resident workers."
        ),
    )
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
        if self.warm_state_hygiene is not None:
            hyg = self.warm_state_hygiene
            surfaces = ", ".join(f"`{s}`" for s in hyg.flushed_surfaces) or "none (stateless)"
            lines.append(
                f"- Warm-state hygiene: flushed {surfaces} (residual={hyg.cached_hit_residual:g}), "
                f"workload {hyg.observed_workload_units:g}/{hyg.expected_workload_units:g} "
                f"{hyg.workload_unit} (evidence: `{hyg.evidence}`)"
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
            self.warm_state_hygiene,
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
        canonical_str = strip_evidence_locator(reference)
        for variant_str, require_file in _evidence_locator_path_variants(reference):
            if not variant_str:
                continue
            path = Path(variant_str)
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
                if candidate.is_file() if require_file else candidate.exists():
                    return
                if missing is None and variant_str == canonical_str:
                    missing = candidate
            except OSError:
                continue

    if missing is not None:
        raise ValueError(f"Evidence path does not exist: {missing}")


REMOTE_LOCATOR_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|[A-Za-z0-9._@-]{2,}:(?![\\/]))")


def validate_local_profile_path(
    profile_path: str,
    *,
    local_roots: Sequence[Path],
    relative_base: Path | None = None,
) -> None:
    """Verify that local `profile_paths` entries (`artifacts/...`, `shared/...`, or local roots) exist."""
    cleaned_input = profile_path.strip().strip("`\"'")
    raw = strip_evidence_locator(cleaned_input)
    if not raw or REMOTE_LOCATOR_RE.match(raw):
        return
    resolved_roots = tuple(root.resolve() for root in local_roots)
    resolved_base = relative_base.resolve() if relative_base is not None else None
    variants = _evidence_locator_path_variants(cleaned_input)

    canonical_path = Path(raw)
    if canonical_path.is_absolute():
        missing_abs: Path | None = None
        for variant_str, require_file in variants:
            if not variant_str:
                continue
            v_path = Path(variant_str)
            if not v_path.is_absolute():
                continue
            candidate = v_path.resolve()
            if not any(candidate.is_relative_to(root) for root in resolved_roots):
                continue
            if candidate.is_file() if require_file else candidate.exists():
                return
            if missing_abs is None and variant_str == raw:
                missing_abs = candidate
        if missing_abs is not None:
            raise ValueError(f"Profile path does not exist: {missing_abs}")
        return

    allowed_bases: list[Path] = []
    if resolved_base is not None:
        allowed_bases.append(resolved_base)
    for root in resolved_roots:
        if root not in allowed_bases:
            allowed_bases.append(root)
    if not allowed_bases:
        return

    if resolved_base is not None and canonical_path.parts and canonical_path.parts[0] == "artifacts":
        missing_art: Path | None = None
        for variant_str, require_file in variants:
            if not variant_str:
                continue
            candidate = (resolved_base / Path(variant_str)).resolve()
            if not candidate.is_relative_to(resolved_base):
                raise ValueError(f"Profile path escapes the item directory: {profile_path}")
            if candidate.is_file() if require_file else candidate.exists():
                return
            if missing_art is None and variant_str == raw:
                missing_art = candidate
        raise ValueError(f"Profile path does not exist: {missing_art or (resolved_base / canonical_path).resolve()}")

    in_bounds_candidates: list[Path] = []
    for base in allowed_bases:
        for variant_str, require_file in variants:
            if not variant_str:
                continue
            candidate = (base / Path(variant_str)).resolve()
            if any(candidate.is_relative_to(b) for b in allowed_bases):
                if candidate.is_file() if require_file else candidate.exists():
                    return
                if variant_str == raw:
                    in_bounds_candidates.append(candidate)
    if not in_bounds_candidates:
        raise ValueError(f"Profile path escapes session directories: {profile_path}")
    raise ValueError(f"Profile path does not exist: {in_bounds_candidates[0]}")


# ------------------------------------------------------------------
# Evidence string parsing helpers
# ------------------------------------------------------------------

_EXTENSION_FRAGMENT_RE = re.compile(
    r"\.(?:json|jsonl|yaml|yml|toml|csv|tsv|md|txt|log|xml|html|htm|out|err)(#[^\s]+)$",
    re.IGNORECASE,
)


def _strip_line_col_suffix(text: str) -> str:
    return re.sub(r":\d+(?::\d+)?$", "", text.rstrip()).rstrip(":")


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


def split_evidence_locator(reference: str) -> tuple[str, str]:
    """Split a citation into `(path_without_locator, trailing_fragment)` without truncating `#` in directory names."""
    text = reference.strip()
    if not text:
        return "", ""
    if "#" in text:
        last_sep = max(text.rfind("/"), text.rfind("\\"))
        if (tail_hash := text.rfind("#", last_sep + 1)) > last_sep + 1:
            return _strip_line_col_suffix(text[:tail_hash]), text[tail_hash:]
        if match := _EXTENSION_FRAGMENT_RE.search(text):
            frag_start = match.start(1)
            return _strip_line_col_suffix(text[:frag_start]), text[frag_start:]
    return _strip_line_col_suffix(text), ""


def strip_evidence_locator(reference: str) -> str:
    """Strip trailing `#json_pointer` fragments and `:line[:col]` suffixes without truncating `#` in directory names."""
    return split_evidence_locator(reference)[0]


def _evidence_locator_path_variants(reference: str) -> list[tuple[str, bool]]:
    """Return `(candidate_path, require_file)` pairs covering literal `#` filenames and trailing `#` fragments."""
    text = reference.strip()
    if not text:
        return []
    variants: list[tuple[str, bool]] = []
    seen: set[str] = set()

    def _add(path_str: str, *, require_file: bool) -> None:
        cleaned = path_str.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            variants.append((cleaned, require_file))

    unstripped = _strip_line_col_suffix(text)
    canonical, frag = split_evidence_locator(text)
    _add(unstripped, require_file=False)
    # Any path that stripped a `#fragment` must resolve to an actual file, never an existing directory.
    _add(canonical, require_file=bool(frag))
    # Handle extensionless files followed by `#/json/pointer` fragments without matching parent directories.
    if "#" in text:
        search_end = len(text)
        while (pos := text.rfind("#", 0, search_end)) > 0:
            if text[pos - 1] not in ("/", "\\"):
                _add(_strip_line_col_suffix(text[:pos]), require_file=True)
            search_end = pos
    return variants
