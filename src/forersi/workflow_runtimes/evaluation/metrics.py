# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral baseline and multi-anchor reference comparison primitives.

Owns the `(condition, metric, unit, direction)` comparison primitives, external landmark gap
evaluation (`AnchorGapSummary`, `evaluate_landmark_gaps`), and `<session>/explorations/` artifact
filename constants shared between `workflow_runtimes` (`ExplorationPool`, `SessionMonitor`,
`TaskPoolWorkflow`, `telemetry_header`) and read-only presentation layers (`reporting`, `ui/tui`,
`ui/web`), so `workflow_runtimes` never imports backward from `forersi.reporting`.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from decimal import Decimal
from statistics import median
from typing import TYPE_CHECKING, Literal

from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.workflow_runtimes.evaluation.report import (
        ExperimentMetricResult,
        ParentMetricValue,
    )
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.exploration_pool.task_state import ReferenceLandmark

type ComparisonKey = tuple[str, str, str, str]
type AnchorVerdict = Literal["BEAT", "MATCHED", "BEHIND", "GAP"]

FRONTIER_BRIEF_FILENAME = "frontier_brief.md"

__all__ = [
    "BASELINE_ID",
    "FRONTIER_BRIEF_FILENAME",
    "AnchorDelta",
    "AnchorGapSummary",
    "AnchorVerdict",
    "ComparisonKey",
    "MeasuredBaseline",
    "Observation",
    "ParentComparisonSummary",
    "ParentMetricAnchor",
    "build_reference_match_tokens",
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "count_nodes_referencing_token",
    "evaluate_landmark_gaps",
    "format_declared_expected_vs_parents",
    "format_improvement_percent",
    "format_landmark_number",
    "format_node_expectation_reconciliation",
    "format_recorded_measurement_comparisons",
    "group_measurements",
    "improvement_percent",
    "is_stepping_stone_or_bugfix_candidate",
    "match_active_landmarks_for_key",
    "match_landmarks_for_key",
    "node_references_token",
    "relative_improvement_percent",
    "resolve_parent_metric_anchors",
    "select_item_key_measurement",
    "summarize_longitudinal_expectation_calibration",
]


@dataclass(frozen=True)
class Observation:
    """One recorded `ExperimentMetricResult` paired with its pool order, timing, and lineage."""

    exploration_id: str
    index: int
    measurement: ExperimentMetricResult
    adopted: bool
    parent_ids: list[str]
    ancestor_ids: frozenset[str] = frozenset()
    item_name: str = ""
    measured_at_seconds: float | None = None
    evaluation_step: int | None = None
    node_duration_seconds: int | None = None
    experiment_unit_seconds: int | None = None
    reused_from: str | None = None
    stage: int | None = None


@dataclass(frozen=True)
class MeasuredBaseline:
    """Reference numeric value for `#0` and the `Observation` that reported it in pool order."""

    value: float
    source: Observation


@dataclass(frozen=True, slots=True)
class AnchorDelta:
    """Signed physical delta and anchor-denominator relative gap against one external landmark."""

    anchor: ReferenceLandmark
    role: Literal["floor", "target"]
    unit: str
    candidate_value: float
    signed_delta: float
    relative_vs_anchor_pct: float | None
    verdict: AnchorVerdict

    @property
    def is_behind(self) -> bool:
        """Return True when `candidate_value` has not yet reached `anchor.value`."""
        return self.verdict in ("BEHIND", "GAP")

    def format_delta_only(self, *, is_zh: bool = False) -> str:
        """Format `BEHIND by +20880 ms (-21.51% vs floor)` without repeating the anchor label."""
        unit_suffix = f" {self.unit}" if self.unit else ""
        delta_txt = format_landmark_number(self.signed_delta, signed=True)
        pct_txt = (
            "0%"
            if (
                self.relative_vs_anchor_pct is not None and abs(self.relative_vs_anchor_pct) < 0.005
            )
            else (
                f"{self.relative_vs_anchor_pct:+.2f}%"
                if self.relative_vs_anchor_pct is not None
                else "n/a"
            )
        )
        if is_zh:
            if self.verdict == "BEAT":
                return f"领先 {delta_txt}{unit_suffix}（{pct_txt}）"
            if self.verdict == "MATCHED":
                return "持平"
            if self.verdict == "BEHIND":
                return f"落后 {delta_txt}{unit_suffix}（{pct_txt}）"
            return f"差距 {delta_txt}{unit_suffix}（{pct_txt}）"

        role_word = "floor" if self.role == "floor" else "target"
        if self.verdict == "BEAT":
            return f"ahead of {role_word} by {delta_txt}{unit_suffix} ({pct_txt})"
        if self.verdict == "MATCHED":
            return f"on par with {role_word}"
        if self.verdict == "BEHIND":
            return f"trails floor by {delta_txt}{unit_suffix} ({pct_txt})"
        return f"gap to target {delta_txt}{unit_suffix} ({pct_txt})"

    def format_clause(
        self,
        *,
        include_label: bool = True,
        include_source: bool = False,
        is_zh: bool = False,
    ) -> str:
        """Format a complete human/agent-readable anchor comparison clause."""
        delta_clause = self.format_delta_only(is_zh=is_zh)
        if not include_label:
            return delta_clause
        unit_suffix = f" {self.unit}" if self.unit else ""
        anchor_val_txt = format_landmark_number(self.anchor.value)
        src_clause = (
            f", {self.anchor.source_ref}" if (include_source and self.anchor.source_ref) else ""
        )
        if is_zh:
            return (
                f"{self.anchor.label}（{anchor_val_txt}{unit_suffix}{src_clause}）：{delta_clause}"
            )
        return f"{self.anchor.label} ({anchor_val_txt}{unit_suffix}{src_clause}): {delta_clause}"

    def to_dict(self) -> dict[str, object]:
        """Serialize this anchor comparison into JSON-safe primitives for prompt catalogs."""
        return {
            "label": self.anchor.label,
            "kind": self.anchor.kind,
            "anchor_value": self.anchor.value,
            "source_ref": self.anchor.source_ref,
            "reproducible_in_env": self.anchor.reproducible_in_env,
            "falsified_by_checker": self.anchor.falsified_by_checker,
            "signed_delta": round(self.signed_delta, 8),
            "relative_vs_anchor_pct": (
                round(self.relative_vs_anchor_pct, 4)
                if self.relative_vs_anchor_pct is not None
                else None
            ),
            "verdict": self.verdict,
            "summary": self.format_clause(include_label=True, is_zh=False),
            "summary_zh": self.format_clause(include_label=True, is_zh=True),
        }


@dataclass(frozen=True, slots=True)
class AnchorGapSummary:
    """Strongest reproducible floor, strongest target/bound, and all landmark gap deltas on `key`."""

    key: ComparisonKey
    matched_landmarks: tuple[ReferenceLandmark, ...] = ()
    strongest_floor: ReferenceLandmark | None = None
    strongest_target: ReferenceLandmark | None = None
    vs_floor: AnchorDelta | None = None
    vs_target: AnchorDelta | None = None
    all_deltas: tuple[AnchorDelta, ...] = ()


@dataclass(frozen=True, slots=True)
class ParentMetricAnchor:
    """Resolved non-`#0` parent (or nearest measured non-`#0` ancestor) benchmark on one `ComparisonKey`."""

    direct_parent_id: str
    resolved_id: str
    value: float
    status: Literal["valid", "reference"]
    is_ancestor_fallback: bool = False
    evidence: str = ""


@dataclass(frozen=True, slots=True)
class ParentComparisonSummary:
    """Deduplicated parent/ancestor anchors, per-direct-parent lookup, and strongest parent on `key`."""

    key: ComparisonKey
    anchors: tuple[ParentMetricAnchor, ...] = ()
    by_direct_parent: Mapping[str, ParentMetricAnchor] = field(default_factory=dict)
    strongest_parent: ParentMetricAnchor | None = None


WILDCARD_LANDMARK_CONDITIONS: frozenset[str] = frozenset({"", "default", "*"})


def match_landmarks_for_key(
    key: ComparisonKey,
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[ReferenceLandmark, ...]:
    """Match external landmarks to `(condition, metric, unit, direction)` without substring guessing.

    Matching proceeds across three explicit structural tiers after verifying compatible `direction`
    and `unit`:
      1. Exact `(condition, metric)` match (case-folded, trimmed).
      2. Wildcard/default condition (`""`, `"default"`, `"*"`) paired with an exact `metric` match.
      3. Explicit composite `<sub_benchmark>_<sub_metric>` or `<sub_benchmark>/<sub_metric>` join
         when a multi-benchmark suite records per-benchmark metrics under one evaluation condition
         (for example `condition="kaggle_full", metric="dfthcsos_ratio"` paired with a landmark
         declaring `condition="dfthcsos", metric="ratio"` or `metric="dfthcsos_ratio"`).
    """
    condition, metric, unit, direction = key
    condition_clean = condition.strip().lower()
    metric_clean = metric.strip().lower()
    unit_clean = unit.strip().lower()

    compatible = [
        landmark
        for landmark in landmarks
        if (landmark.direction is None or landmark.direction == direction)
        and (not landmark.unit or not unit_clean or landmark.unit.strip().lower() == unit_clean)
    ]
    if not compatible:
        return ()

    exact = tuple(
        landmark
        for landmark in compatible
        if landmark.condition.strip().lower() == condition_clean
        and landmark.metric.strip().lower() == metric_clean
    )
    if exact:
        return exact

    wildcard_condition = tuple(
        landmark
        for landmark in compatible
        if landmark.metric.strip().lower() == metric_clean
        and (
            landmark.condition.strip().lower() in WILDCARD_LANDMARK_CONDITIONS
            or condition_clean in WILDCARD_LANDMARK_CONDITIONS
        )
    )
    if wildcard_condition:
        return wildcard_condition

    composite_scoped: list[ReferenceLandmark] = []
    measurement_joined = {
        f"{condition_clean}_{metric_clean}",
        f"{condition_clean}/{metric_clean}",
        f"{condition_clean}.{metric_clean}",
    }
    for landmark in compatible:
        landmark_condition = landmark.condition.strip().lower()
        landmark_metric = landmark.metric.strip().lower()
        if not landmark_metric:
            continue
        landmark_joined = (
            {
                f"{landmark_condition}_{landmark_metric}",
                f"{landmark_condition}/{landmark_metric}",
                f"{landmark_condition}.{landmark_metric}",
            }
            if landmark_condition and landmark_condition not in WILDCARD_LANDMARK_CONDITIONS
            else set()
        )
        same_condition_scoped_tail = landmark_condition == condition_clean and any(
            metric_clean == f"{condition_clean}{sep}{landmark_metric}" for sep in ("/", "_", ".")
        )
        if (
            metric_clean in landmark_joined
            or landmark_metric in measurement_joined
            or same_condition_scoped_tail
        ):
            composite_scoped.append(landmark)
    return tuple(composite_scoped)


def match_active_landmarks_for_key(
    key: ComparisonKey,
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[ReferenceLandmark, ...]:
    """Return unfalsified landmarks matching `key`, requiring floor reproducibility in env."""
    return tuple(
        landmark
        for landmark in match_landmarks_for_key(key, landmarks)
        if not landmark.falsified_by_checker
        and (
            landmark.kind not in ("oss_floor", "official_reference")
            or landmark.reproducible_in_env is not False
        )
    )


def build_reference_match_tokens(raw_reference: str) -> tuple[str, ...]:
    """Derive case-folded identifier tokens (`owner__repo`, `owner/repo`, `repo`) for citation checks."""
    cleaned = raw_reference.strip().strip("/").lower()
    if not cleaned:
        return ()
    for prefix in ("https://", "http://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix)
    for host_prefix in ("github.com/", "www.github.com/", "gitlab.com/", "huggingface.co/"):
        if cleaned.startswith(host_prefix):
            cleaned = cleaned.removeprefix(host_prefix)
    cleaned = cleaned.removesuffix(".git").strip("/")
    if not cleaned:
        return ()

    tokens: list[str] = [cleaned]
    parts = [segment for segment in cleaned.split("/") if segment]
    if len(parts) >= 2:
        owner_repo = f"{parts[0]}/{parts[1]}"
        tokens.append(owner_repo)
        tokens.append(f"{parts[0]}__{parts[1]}")
        if len(parts[1]) >= 5:
            tokens.append(parts[1])
    base = parts[-1]
    tokens.append(base)
    if "__" in base:
        owner, repo = base.split("__", 1)
        if owner and repo:
            tokens.append(f"{owner}/{repo}")
            if len(repo) >= 5:
                tokens.append(repo)
    return tuple(dict.fromkeys(token for token in tokens if len(token) >= 4))


def node_references_token(item: ExplorationItem, raw_reference: str) -> bool:
    """Return `True` when `item` cites `raw_reference` in `external_refs` or primary node fields."""
    variants = build_reference_match_tokens(raw_reference)
    if not variants:
        return False
    haystack = " ".join(
        [
            item.name,
            item.description,
            item.analysis_summary or "",
            item.branch_stop_reason or "",
            *item.external_refs,
        ]
    ).lower()
    return any(token in haystack for token in variants)


def count_nodes_referencing_token(
    nodes: Sequence[ExplorationItem],
    raw_reference: str,
) -> int:
    """Count how many `nodes` cite `raw_reference` (or its normalized `owner/repo` slug)."""
    return sum(1 for item in nodes if node_references_token(item, raw_reference))


def evaluate_landmark_gaps(
    key: ComparisonKey,
    candidate_value: float | None,
    landmarks: Sequence[ReferenceLandmark],
) -> AnchorGapSummary:
    """Select `strongest_floor` and `strongest_target` on `key` and compute anchor-denominator gaps.

    Floor selection picks the best landmark with `kind in ('oss_floor', 'official_reference')`,
    `reproducible_in_env is not False`, and `not falsified_by_checker`. Target selection picks the
    best landmark with `kind in ('leaderboard_target', 'theoretical_bound')` and
    `not falsified_by_checker`. Relative percentage gaps divide by `abs(anchor.value)` so trailing
    a fast anchor (such as `117,952 ms` vs `97,072 ms`) reports an uncompressed deficit
    (`BEHIND by +20880 ms (-21.51% vs floor)`).
    """
    if not landmarks:
        return AnchorGapSummary(key=key)

    _, _, unit, direction = key
    higher_is_better = direction == "higher"
    matched = match_active_landmarks_for_key(key, landmarks)
    if not matched:
        return AnchorGapSummary(key=key)

    floor_candidates = [
        landmark for landmark in matched if landmark.kind in ("oss_floor", "official_reference")
    ]
    target_candidates = [
        landmark
        for landmark in matched
        if landmark.kind in ("leaderboard_target", "theoretical_bound")
    ]

    def orient(landmark: ReferenceLandmark) -> float:
        return landmark.value if higher_is_better else -landmark.value

    strongest_floor = max(floor_candidates, key=orient) if floor_candidates else None
    strongest_target = max(target_candidates, key=orient) if target_candidates else None

    if candidate_value is None or not math.isfinite(candidate_value):
        return AnchorGapSummary(
            key=key,
            matched_landmarks=matched,
            strongest_floor=strongest_floor,
            strongest_target=strongest_target,
        )

    vs_floor = (
        compute_single_anchor_delta(
            anchor=strongest_floor,
            role="floor",
            unit=unit or strongest_floor.unit,
            direction=direction,
            candidate_value=float(candidate_value),
        )
        if strongest_floor is not None
        else None
    )
    vs_target = (
        compute_single_anchor_delta(
            anchor=strongest_target,
            role="target",
            unit=unit or strongest_target.unit,
            direction=direction,
            candidate_value=float(candidate_value),
        )
        if strongest_target is not None
        else None
    )
    ordered_landmarks = sorted(matched, key=orient)
    all_deltas = tuple(
        compute_single_anchor_delta(
            anchor=landmark,
            role=("floor" if landmark.kind in ("oss_floor", "official_reference") else "target"),
            unit=unit or landmark.unit,
            direction=direction,
            candidate_value=float(candidate_value),
        )
        for landmark in ordered_landmarks
    )
    return AnchorGapSummary(
        key=key,
        matched_landmarks=matched,
        strongest_floor=strongest_floor,
        strongest_target=strongest_target,
        vs_floor=vs_floor,
        vs_target=vs_target,
        all_deltas=all_deltas,
    )


def _anchor_rounding_tolerance(value: float) -> float:
    """Return half-ULP decimal rounding tolerance (`0.5 * 10^-d`) when `value` carries fractional digits."""
    if not math.isfinite(value):
        return 1e-12
    abs_val = abs(value)
    base_tol = max(1e-12, abs_val * 1e-9)
    normalized = Decimal(str(abs_val)).normalize()
    exponent = normalized.as_tuple().exponent
    decimals = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    if decimals <= 0:
        return base_tol
    return max(base_tol, 0.5 * (10.0**-decimals) + base_tol)


def compute_single_anchor_delta(
    *,
    anchor: ReferenceLandmark,
    role: Literal["floor", "target"],
    unit: str,
    direction: str,
    candidate_value: float,
) -> AnchorDelta:
    """Compute signed physical difference and `abs(anchor.value)`-normalized percentage gap."""
    signed_delta = candidate_value - anchor.value
    oriented_gain = signed_delta if direction == "higher" else -signed_delta
    denom = abs(anchor.value)
    relative_pct = (oriented_gain / denom * 100.0) if denom > 0.0 else None
    tol = _anchor_rounding_tolerance(anchor.value)
    if abs(oriented_gain) <= tol:
        verdict: AnchorVerdict = "MATCHED"
    elif oriented_gain > 0.0:
        verdict = "BEAT"
    else:
        verdict = "BEHIND" if role == "floor" else "GAP"
    return AnchorDelta(
        anchor=anchor,
        role=role,
        unit=unit,
        candidate_value=candidate_value,
        signed_delta=signed_delta,
        relative_vs_anchor_pct=relative_pct,
        verdict=verdict,
    )


def format_landmark_number(value: float, *, signed: bool = False) -> str:
    """Format physical metric values and deltas without scientific-notation distortion on integers."""
    if not math.isfinite(value):
        return str(value)
    if abs(value) < 1e-15:
        return "+0" if signed else "0"
    abs_val = abs(value)
    if abs_val >= 1.0 and abs_val < 1e12 and abs(value - round(value)) < 1e-6:
        rounded_int = round(value)
        return f"{rounded_int:+d}" if signed else f"{rounded_int:d}"
    if 1e-4 <= abs_val < 1e9:
        decimals = 2 if abs_val >= 1000.0 else 5
        text = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
        stripped = text.rstrip("0").rstrip(".")
        return stripped if stripped not in ("", "+", "-") else ("+0" if signed else "0")
    return f"{value:+.3e}" if signed else f"{value:.3e}"


def compute_ancestors_map(items: Sequence[ExplorationItem]) -> dict[str, frozenset[str]]:
    """Return `{exploration_id: transitive_ancestor_ids}` across `items`."""
    parents_by_id = {
        item.exploration_id: tuple(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
    }
    ancestors_by_id: dict[str, frozenset[str]] = {}

    def resolve_ancestors(node_id: str, visiting: frozenset[str] = frozenset()) -> frozenset[str]:
        if node_id in ancestors_by_id:
            return ancestors_by_id[node_id]
        direct = parents_by_id.get(node_id, ())
        found = set(direct)
        next_visiting = visiting | {node_id}
        for parent_id in direct:
            if parent_id not in next_visiting:
                found.update(resolve_ancestors(parent_id, next_visiting))
        resolved = frozenset(found)
        ancestors_by_id[node_id] = resolved
        return resolved

    for node_id in parents_by_id:
        resolve_ancestors(node_id)
    return ancestors_by_id


def group_measurements(
    items: list[ExplorationItem],
    *,
    include_stage_history: bool = False,
    current_elapsed_seconds: float | None = None,
) -> tuple[int | None, dict[ComparisonKey, list[Observation]]]:
    """Partition `items`'s measurements by `(condition, metric, unit, direction)`.

    Returns `(baseline_index, grouped_observations)`, where `baseline_index` is `#0`'s position
    in `items` (or `None` if `#0` is absent).
    """
    baseline_index = None
    ancestors_by_id = compute_ancestors_map(items)

    groups: defaultdict[ComparisonKey, list[Observation]] = defaultdict(list)
    for index, item in enumerate(items):
        exploration_id = item.exploration_id
        assert exploration_id is not None
        if exploration_id == BASELINE_ID:
            baseline_index = index
        ancestors = ancestors_by_id[exploration_id]
        node_duration = item.node_duration_seconds(current_elapsed_seconds)
        unit_scale = max(1, item.required_units)
        if include_stage_history:
            for stage_record in item.prior_stage_evaluations:
                stage_duration = (
                    stage_record.duration_seconds if stage_record.duration_seconds > 0 else None
                )
                raw_stage_units = (
                    stage_record.unit_seconds
                    if stage_record.unit_seconds is not None
                    else stage_record.duration_seconds * unit_scale
                )
                stage_unit_seconds = raw_stage_units if raw_stage_units > 0 else None
                for result in stage_record.measurements:
                    groups[comparison_key(result)].append(
                        Observation(
                            exploration_id,
                            index,
                            result,
                            False,
                            item.parent_exploration_ids,
                            ancestors,
                            item.name,
                            measured_at_seconds=stage_record.measured_at_seconds,
                            evaluation_step=stage_record.evaluation_step,
                            node_duration_seconds=stage_duration,
                            experiment_unit_seconds=stage_unit_seconds,
                            reused_from=item.reused_from,
                            stage=stage_record.stage,
                        )
                    )
            latest_units = (
                item.experiment_unit_seconds
                if item.experiment_unit_seconds is not None
                else (item.experiment_duration_seconds or 0) * unit_scale
            )
            final_unit_seconds = latest_units if latest_units > 0 else None
        else:
            total_units = item.total_experiment_unit_seconds()
            final_unit_seconds = total_units if total_units > 0 else None
        for result in item.measurements:
            groups[comparison_key(result)].append(
                Observation(
                    exploration_id,
                    index,
                    result,
                    result.condition in item.adopted_conditions,
                    item.parent_exploration_ids,
                    ancestors,
                    item.name,
                    measured_at_seconds=item.measured_at_seconds,
                    evaluation_step=item.evaluation_step,
                    node_duration_seconds=node_duration,
                    experiment_unit_seconds=final_unit_seconds,
                    reused_from=item.reused_from,
                    stage=None,
                )
            )
    return baseline_index, dict(groups)


def comparison_baseline(
    observations: list[Observation],
    baseline_index: int | None,
) -> MeasuredBaseline | None:
    """Resolve the `#0` baseline value for one comparable `observations` series.

    Prefers `#0`'s own `"valid"` measurement when present, then the earliest `"valid"` descendant
    that measured `#0` as an explicit control, and finally `#0`'s numeric `"reference"` measurement
    when the unedited starting point partially violated task constraints under load.
    """
    if baseline_index is None:
        return None
    for row in observations:
        if row.index == baseline_index and row.measurement.status == "valid":
            assert row.measurement.value is not None
            return MeasuredBaseline(row.measurement.value, row)
    for row in observations:
        if row.measurement.status == "valid" and BASELINE_ID in row.ancestor_ids:
            for control in row.measurement.parents:
                if control.exploration_id == BASELINE_ID:
                    return MeasuredBaseline(control.value, row)
    for row in observations:
        if (
            row.index == baseline_index
            and row.measurement.status == "reference"
            and row.measurement.value is not None
        ):
            return MeasuredBaseline(row.measurement.value, row)
    for row in observations:
        if row.measurement.status == "reference" and BASELINE_ID in row.ancestor_ids:
            for control in row.measurement.parents:
                if control.exploration_id == BASELINE_ID:
                    return MeasuredBaseline(control.value, row)
    return None


def relative_improvement_percent(
    result: ExperimentMetricResult,
    reference_value: float | None,
    *,
    allow_reference: bool = False,
) -> float | None:
    """Compute signed percentage gain of `result` over `reference_value` (positive = better)."""
    allowed_statuses = ("valid", "reference") if allow_reference else ("valid",)
    if (
        result.status not in allowed_statuses
        or result.value is None
        or reference_value is None
        or reference_value == 0
    ):
        return None
    change = (
        result.value - reference_value
        if result.direction == "higher"
        else reference_value - result.value
    )
    return change / abs(reference_value) * 100


def improvement_percent(
    result: ExperimentMetricResult,
    baseline: MeasuredBaseline | None,
    *,
    allow_reference: bool = False,
) -> float | None:
    """Compute signed percentage gain of `result` over `baseline` (positive = better)."""
    return relative_improvement_percent(
        result,
        baseline.value if baseline is not None else None,
        allow_reference=allow_reference,
    )


def format_improvement_percent(gain: float) -> str:
    """Format a percentage gain cleanly (`+1120%`, `+61.2%`, `0%`) without scientific notation."""
    if abs(gain) < 0.005:
        return "0%"
    if abs(gain) >= 100:
        return f"{gain:+.0f}%"
    return f"{gain:+.3g}%"


def comparable_groups(
    items: list[ExplorationItem],
    groups: dict[ComparisonKey, list[Observation]],
) -> dict[ComparisonKey, list[Observation]]:
    """Filter `groups` to cross-exploration comparison series, excluding exploratory-only metrics."""
    target_keys = {
        target.comparison_key()
        for item in items
        if item.status != "rejected"
        for target in item.target_metrics
    }
    return {
        key: observations
        for key, observations in groups.items()
        if key in target_keys
        or any(
            obs.measurement.status == "valid"
            or obs.exploration_id == BASELINE_ID
            or any(ctrl.exploration_id == BASELINE_ID for ctrl in obs.measurement.parents)
            for obs in observations
        )
        or len(
            {
                obs.exploration_id
                for obs in observations
                if obs.measurement.status == "reference" and obs.measurement.value is not None
            }
        )
        >= 2
    }


def comparison_key(result: ExperimentMetricResult) -> ComparisonKey:
    """Return `(condition, metric, unit, direction)` identifying comparable measurements."""
    return result.condition, result.metric, result.unit, result.direction


def select_item_key_measurement(
    candidate: ExplorationItem,
    key: ComparisonKey,
    *,
    allow_reference: bool,
) -> tuple[float, Literal["valid", "reference"], str] | None:
    """Return `(value, status, evidence)` on `candidate` for `key`, preferring `'valid'` over `'reference'`."""

    def _pick(
        rows: Sequence[ExperimentMetricResult],
    ) -> tuple[float, Literal["valid", "reference"], str] | None:
        matches = [m for m in rows if comparison_key(m) == key and m.value is not None]
        for m in matches:
            if m.status == "valid" and m.value is not None:
                return float(m.value), "valid", m.evidence
        if allow_reference:
            for m in matches:
                if m.status == "reference" and m.value is not None:
                    return float(m.value), "reference", m.evidence
        return None

    if (hit := _pick(candidate.measurements)) is not None:
        return hit
    if any(comparison_key(m) == key and m.status == "failed" for m in candidate.measurements):
        return None
    for stage_rec in reversed(candidate.prior_stage_evaluations):
        if (stage_hit := _pick(stage_rec.measurements)) is not None:
            return stage_hit
    return None


def resolve_parent_metric_anchors(
    item: ExplorationItem,
    key: ComparisonKey,
    items_by_id: Mapping[str, ExplorationItem],
    *,
    same_run_controls: Sequence[ParentMetricValue] = (),
    allow_reference: bool = False,
    candidate_is_reference: bool = False,
) -> ParentComparisonSummary:
    """Resolve non-`#0` parent benchmarks (with nearest non-`#0` ancestor fallback) and strongest parent."""
    if item.exploration_id == BASELINE_ID:
        return ParentComparisonSummary(key=key, by_direct_parent={})

    higher_is_better = key[3] == "higher"
    control_by_id = {c.exploration_id: (float(c.value), c.evidence) for c in same_run_controls}
    control_status: Literal["valid", "reference"] = (
        "reference" if (candidate_is_reference and allow_reference) else "valid"
    )

    def rank_pair(val: float, st: Literal["valid", "reference"]) -> tuple[int, float]:
        return (1 if st == "valid" else 0, val if higher_is_better else -val)

    by_direct: dict[str, ParentMetricAnchor] = {}
    for direct_pid in dict.fromkeys(item.parent_exploration_ids):
        if not direct_pid or direct_pid == BASELINE_ID:
            continue
        if direct_pid in control_by_id:
            ctrl_val, ctrl_ev = control_by_id[direct_pid]
            by_direct[direct_pid] = ParentMetricAnchor(
                direct_parent_id=direct_pid,
                resolved_id=direct_pid,
                value=ctrl_val,
                status=control_status,
                is_ancestor_fallback=False,
                evidence=ctrl_ev,
            )
            continue
        direct_item = items_by_id.get(direct_pid)
        if direct_item is None:
            continue
        direct_hit = select_item_key_measurement(
            direct_item,
            key,
            allow_reference=allow_reference,
        )
        if direct_hit is not None:
            by_direct[direct_pid] = ParentMetricAnchor(
                direct_parent_id=direct_pid,
                resolved_id=direct_pid,
                value=direct_hit[0],
                status=direct_hit[1],
                is_ancestor_fallback=False,
                evidence=direct_hit[2],
            )
            continue
        if any(comparison_key(m) == key and m.status == "failed" for m in direct_item.measurements):
            continue

        frontier_ids = [
            pid
            for pid in dict.fromkeys(direct_item.parent_exploration_ids)
            if pid and pid != BASELINE_ID
        ]
        visited: set[str] = {direct_pid}
        best_anc: tuple[str, float, Literal["valid", "reference"], str] | None = None
        while frontier_ids and best_anc is None:
            next_frontier: list[str] = []
            hop_hits: list[tuple[str, float, Literal["valid", "reference"], str]] = []
            for anc_id in frontier_ids:
                if anc_id in visited or anc_id == BASELINE_ID:
                    continue
                visited.add(anc_id)
                if anc_id in control_by_id:
                    ctrl_val, ctrl_ev = control_by_id[anc_id]
                    hop_hits.append((anc_id, ctrl_val, control_status, ctrl_ev))
                    continue
                anc_item = items_by_id.get(anc_id)
                if anc_item is None:
                    continue
                hit = select_item_key_measurement(
                    anc_item,
                    key,
                    allow_reference=allow_reference,
                )
                if hit is not None:
                    hop_hits.append((anc_id, hit[0], hit[1], hit[2]))
                elif not any(
                    comparison_key(m) == key and m.status == "failed" for m in anc_item.measurements
                ):
                    next_frontier.extend(
                        p
                        for p in dict.fromkeys(anc_item.parent_exploration_ids)
                        if p and p != BASELINE_ID and p not in visited
                    )
            if hop_hits:
                best_anc = max(hop_hits, key=lambda row: rank_pair(row[1], row[2]))
            else:
                frontier_ids = next_frontier
        if best_anc is not None:
            by_direct[direct_pid] = ParentMetricAnchor(
                direct_parent_id=direct_pid,
                resolved_id=best_anc[0],
                value=best_anc[1],
                status=best_anc[2],
                is_ancestor_fallback=True,
                evidence=best_anc[3],
            )

    dedup_by_resolved: dict[str, ParentMetricAnchor] = {}
    for anchor in by_direct.values():
        existing = dedup_by_resolved.get(anchor.resolved_id)
        if existing is None or (existing.is_ancestor_fallback and not anchor.is_ancestor_fallback):
            dedup_by_resolved[anchor.resolved_id] = anchor

    unique_anchors = tuple(dedup_by_resolved.values())
    strongest = (
        max(unique_anchors, key=lambda a: rank_pair(a.value, a.status)) if unique_anchors else None
    )
    return ParentComparisonSummary(
        key=key,
        anchors=unique_anchors,
        by_direct_parent=by_direct,
        strongest_parent=strongest,
    )


_STEPPING_STONE_CANDIDATE_MARKERS: tuple[str, ...] = (
    "fix bug",
    "bugfix",
    "bug fix",
    "stepping stone",
    "stepping-stone",
    "adopted_conditions=[]",
    "refactor",
    "decoupl",
    "parity fix",
    "diagnostic infra",
    "harness",
    "foundation",
)


def is_stepping_stone_or_bugfix_candidate(item: ExplorationItem) -> bool:
    """Return True when `item` declares a bugfix, diagnostic-infra, or stepping-stone foundation role."""
    text_low = " ".join([item.name, item.mechanism_family, item.description[:360]]).lower()
    return any(marker in text_low for marker in _STEPPING_STONE_CANDIDATE_MARKERS)


def format_declared_expected_vs_parents(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    *,
    evaluation_mode: str = "",
    include_role_tag: bool = False,
    known_ref_conditions: AbstractSet[str] = frozenset(),
    known_valid_conditions: AbstractSet[str] = frozenset(),
    max_targets: int = 3,
) -> str:
    """Format `item`'s declared `target_metrics.expected_value` net delta and `%` vs its own strongest parent."""
    eid = item.exploration_id or ""
    if not eid or eid == BASELINE_ID:
        return ""
    role_prefix = (
        (
            "stepping-stone/bugfix/foundation candidate; "
            if is_stepping_stone_or_bugfix_candidate(item)
            else "score-advancing candidate; "
        )
        if include_role_tag
        else ""
    )
    targets_with_exp = [tm for tm in item.target_metrics if tm.expected_value is not None]
    if not targets_with_exp:
        mode_note = (
            f" (requested `evaluation_mode={evaluation_mode!r}`)"
            if evaluation_mode and not include_role_tag
            else ""
        )
        return f"{role_prefix}no numeric `expected_value` declared in `target_metrics`{mode_note}"

    is_canon_req = not evaluation_mode or evaluation_mode.strip().lower() in ("full", "canonical")
    prefer_ref = not is_canon_req
    clauses: list[str] = []
    for tm in targets_with_exp[:max_targets]:
        assert tm.expected_value is not None
        exp_val = float(tm.expected_value)
        t_key = tm.comparison_key()
        usuf = f" {tm.unit}" if tm.unit else ""
        p_sum = resolve_parent_metric_anchors(
            item,
            t_key,
            items_by_id,
            allow_reference=prefer_ref,
            candidate_is_reference=prefer_ref,
        )
        if p_sum.strongest_parent is None and not prefer_ref:
            p_sum = resolve_parent_metric_anchors(
                item,
                t_key,
                items_by_id,
                allow_reference=True,
                candidate_is_reference=True,
            )
        sp = p_sum.strongest_parent
        base = baselines_by_key.get(t_key)
        if sp is not None:
            anchor_val: float | None = sp.value
            anchor_lbl = (
                f"own strongest parent #{sp.resolved_id}"
                if len(p_sum.anchors) > 1
                else (
                    f"own nearest ancestor #{sp.resolved_id}"
                    if sp.is_ancestor_fallback
                    else f"own parent #{sp.resolved_id}"
                )
            )
        elif base is not None:
            anchor_val = base.value
            anchor_lbl = f"own parent #{base.source.exploration_id}"
        else:
            anchor_val, anchor_lbl = None, ""

        exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
        if anchor_val is not None:
            signed_delta = exp_val - anchor_val
            oriented = signed_delta if tm.direction == "higher" else -signed_delta
            pct_txt = (
                f" / {format_improvement_percent(oriented / abs(anchor_val) * 100.0)}"
                if anchor_val != 0
                else ""
            )
            base_clause = ""
            if (
                sp is not None
                and base is not None
                and sp.resolved_id != base.source.exploration_id
                and base.value != 0
            ):
                base_oriented = (
                    (exp_val - base.value) if tm.direction == "higher" else (base.value - exp_val)
                )
                base_clause = (
                    f"; {format_improvement_percent(base_oriented / abs(base.value) * 100.0)} "
                    f"vs #{base.source.exploration_id}"
                )
            delta_txt = (
                f" ({format_landmark_number(signed_delta, signed=True)}{usuf}{pct_txt} "
                f"vs {anchor_lbl}={format_landmark_number(anchor_val)}{usuf}{base_clause})"
            )
        else:
            delta_txt = " (no measured parent/baseline on this condition yet)"
        clauses.append(f"`{tm.condition}/{tm.metric}` expected {exp_txt}{delta_txt}")
    if len(targets_with_exp) > max_targets:
        clauses.append(f"+{len(targets_with_exp) - max_targets} more")

    declared_conds = {tm.condition.strip().lower() for tm in targets_with_exp}
    mismatch = ""
    if (
        prefer_ref
        and known_ref_conditions
        and declared_conds
        and declared_conds <= (known_valid_conditions - known_ref_conditions)
    ):
        mismatch = (
            f" [condition mismatch: `evaluation_mode={evaluation_mode!r}` requested, "
            "but `expected_value` only covers canonical `full` condition(s)]"
        )
    elif (
        is_canon_req
        and evaluation_mode
        and known_valid_conditions
        and declared_conds
        and declared_conds <= (known_ref_conditions - known_valid_conditions)
    ):
        mismatch = " [condition mismatch: canonical `evaluation_mode` requested, but `expected_value` only covers non-canonical `reference` condition(s)]"
    sep = ", " if include_role_tag else "; "
    return role_prefix + sep.join(clauses) + mismatch


def format_recorded_measurement_comparisons(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    landmarks: Sequence[ReferenceLandmark] = (),
    *,
    limit: int | None = None,
    include_evidence: bool = False,
) -> tuple[list[str], list[str]]:
    """Format post-run measurement lines comparing actual values against expected, parents, `#0`, and landmarks."""
    eid = item.exploration_id or ""
    expected_by_pair = {
        (tm.condition.strip().lower(), tm.metric.strip().lower()): float(tm.expected_value)
        for tm in item.target_metrics
        if tm.expected_value is not None
    }
    matched_pairs: set[tuple[str, str]] = set()
    rows: list[str] = []
    shown_measurements = item.measurements[:limit] if limit is not None else item.measurements
    for m in shown_measurements:
        m_key, usuf = comparison_key(m), (f" {m.unit}" if m.unit else "")
        val_txt = f"{format_landmark_number(m.value)}{usuf}" if m.value is not None else "null"
        comps: list[str] = []
        pair_low = (m.condition.strip().lower(), m.metric.strip().lower())
        exp_val = expected_by_pair.get(pair_low)
        if eid != BASELINE_ID and exp_val is not None:
            matched_pairs.add(pair_low)
            exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
            if m.value is not None:
                diff_exp = format_landmark_number(m.value - exp_val, signed=True)
                pct_exp = relative_improvement_percent(m, exp_val, allow_reference=True)
                pct_txt = f" / {format_improvement_percent(pct_exp)}" if pct_exp is not None else ""
                comps.append(
                    f"pre-run expected {exp_txt} (actual vs expected: {diff_exp}{usuf}{pct_txt})"
                )
            else:
                comps.append(f"pre-run expected {exp_txt}")
        if eid != BASELINE_ID and m.value is not None:
            allow_ref = m.status == "reference"
            p_summary = resolve_parent_metric_anchors(
                item,
                m_key,
                items_by_id,
                same_run_controls=m.parents,
                allow_reference=allow_ref,
                candidate_is_reference=allow_ref,
            )
            sp = p_summary.strongest_parent
            if m.status in ("valid", "reference") and sp is not None:
                sp_pct = relative_improvement_percent(m, sp.value, allow_reference=True)
                if sp_pct is not None:
                    sp_delta = format_landmark_number(m.value - sp.value, signed=True)
                    sp_tag = (
                        f"strongest parent #{sp.resolved_id}"
                        if len(p_summary.anchors) > 1
                        else (
                            f"nearest ancestor #{sp.resolved_id}"
                            if sp.is_ancestor_fallback
                            else f"parent #{sp.resolved_id}"
                        )
                    )
                    comps.append(
                        f"{format_improvement_percent(sp_pct)} ({sp_delta}{usuf}) vs {sp_tag} ({format_landmark_number(sp.value)}{usuf})"
                    )
                for anc in p_summary.anchors:
                    if anc.resolved_id == sp.resolved_id or len(comps) >= 4:
                        continue
                    anc_pct = relative_improvement_percent(m, anc.value, allow_reference=True)
                    if anc_pct is not None:
                        anc_lbl = (
                            f"ancestor #{anc.resolved_id}"
                            if anc.is_ancestor_fallback
                            else f"parent #{anc.resolved_id}"
                        )
                        comps.append(
                            f"{format_improvement_percent(anc_pct)} vs {anc_lbl} ({format_landmark_number(anc.value)}{usuf})"
                        )
            base = baselines_by_key.get(m_key)
            if (
                base is not None
                and m.status in ("valid", "reference")
                and (g0 := improvement_percent(m, base, allow_reference=allow_ref)) is not None
            ):
                base_eid = base.source.exploration_id
                cum_tag = (
                    f"#{base_eid} cumulative"
                    if sp is not None and base_eid == BASELINE_ID
                    else f"#{base_eid}"
                )
                comps.append(
                    f"{format_improvement_percent(g0)} vs {cum_tag} ({format_landmark_number(base.value)}{usuf})"
                )
            for delta in evaluate_landmark_gaps(m_key, m.value, landmarks).all_deltas:
                prefix = (
                    "vs external floor "
                    if delta.role == "floor"
                    else (
                        "vs theoretical bound "
                        if delta.anchor.kind == "theoretical_bound"
                        else "vs leaderboard target "
                    )
                )
                comps.append(
                    prefix
                    + delta.format_clause(include_label=True, include_source=False, is_zh=False)
                )
        comp_txt = f" ({'; '.join(comps)})" if comps else ""
        ev_txt = f" (raw evidence: {m.evidence})" if include_evidence else ""
        st_fmt = f"({m.status})" if include_evidence else f"(`{m.status}`)"
        rows.append(f"`{m.condition} / {m.metric}` {st_fmt}: `{val_txt}`{comp_txt}{ev_txt}")

    alignment_notes: list[str] = []
    if eid != BASELINE_ID and item.measurements:
        unmatched = [
            f"`{tm.condition} / {tm.metric}`={format_landmark_number(tm.expected_value)}{f' {tm.unit}' if tm.unit else ''}"
            for tm in item.target_metrics
            if tm.expected_value is not None
            and (tm.condition.strip().lower(), tm.metric.strip().lower()) not in matched_pairs
        ]
        if not expected_by_pair:
            alignment_notes.append(
                "pre-run `expected_value` alignment: none declared in `target_metrics` for measured conditions"
            )
        elif unmatched:
            alignment_notes.append(
                "pre-run `expected_value` condition mismatch (declared on unmeasured condition(s)): "
                + ", ".join(unmatched[:4])
            )
    return rows, alignment_notes


_SEAT_ROTATION_RE = re.compile(r"^([a-z0-9_]+-\d+)(?:-(\d+))?$")


def _normalize_seat_base(member_name: str | None) -> str:
    """Collapse rotated member names (`explorers/explorer-2-3`) to their canonical seat (`explorer-2`)."""
    raw = (member_name or "").strip().rsplit("/", 1)[-1].strip()
    if not raw:
        return "unattributed"
    match = _SEAT_ROTATION_RE.fullmatch(raw)
    return match.group(1) if match is not None else raw


def _resolve_actual_benchmark_span(
    item: ExplorationItem,
    *,
    load_override: float | None = None,
    eval_override: float | None = None,
) -> tuple[int, float | None, float | None, int]:
    """Return `(benchmark_seconds, load_seconds, active_eval_seconds, outer_wall_seconds)`."""
    load_s = load_override if load_override is not None else item.startup_load_seconds
    eval_s = eval_override if eval_override is not None else item.active_eval_seconds
    wall_s = item.current_experiment_seconds()
    if load_s is not None or eval_s is not None:
        clean_load = max(0.0, float(load_s or 0.0))
        clean_eval = max(0.0, float(eval_s or 0.0))
        span = round(clean_load + clean_eval)
        if span > 0:
            return span, clean_load, clean_eval, wall_s
    return (
        wall_s,
        (float(load_s) if load_s is not None else None),
        (float(eval_s) if eval_s is not None else None),
        wall_s,
    )


def _collect_node_expectation_deltas(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
) -> list[tuple[str, str, str, float, float, str | None, float | None, float | None]]:
    """Collect `(condition, metric, unit, expected_val, actual_val, anchor_id, expected_pct, actual_pct)`."""
    if item.exploration_id == BASELINE_ID or not item.target_metrics or not item.measurements:
        return []
    meas_by_pair = {
        (m.condition.strip().lower(), m.metric.strip().lower()): m
        for m in item.measurements
        if m.status in ("valid", "reference") and m.value is not None
    }
    deltas: list[tuple[str, str, str, float, float, str | None, float | None, float | None]] = []
    for tm in item.target_metrics:
        if tm.expected_value is None:
            continue
        pair = (tm.condition.strip().lower(), tm.metric.strip().lower())
        m = meas_by_pair.get(pair)
        if m is None or m.value is None:
            continue
        m_key = comparison_key(m)
        allow_ref = m.status == "reference"
        p_sum = resolve_parent_metric_anchors(
            item,
            m_key,
            items_by_id,
            same_run_controls=m.parents,
            allow_reference=allow_ref,
            candidate_is_reference=allow_ref,
        )
        sp = p_sum.strongest_parent
        base = baselines_by_key.get(m_key)
        anchor_id: str | None = None
        anchor_val: float | None = None
        if sp is not None:
            anchor_id = sp.resolved_id
            anchor_val = sp.value
        elif base is not None:
            anchor_id = base.source.exploration_id
            anchor_val = base.value
        exp_val = float(tm.expected_value)
        act_val = float(m.value)
        exp_pct: float | None = None
        act_pct: float | None = None
        if anchor_val is not None and anchor_val != 0.0:
            sign = 1.0 if m.direction == "higher" else -1.0
            exp_pct = sign * (exp_val - anchor_val) / abs(anchor_val) * 100.0
            act_pct = sign * (act_val - anchor_val) / abs(anchor_val) * 100.0
        deltas.append(
            (m.condition, m.metric, m.unit, exp_val, act_val, anchor_id, exp_pct, act_pct)
        )
    return deltas


def format_node_expectation_reconciliation(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    *,
    exec_mode_override: str | None = None,
    load_seconds_override: float | None = None,
    active_eval_seconds_override: float | None = None,
    max_metrics: int = 4,
) -> list[str]:
    """Format concise dual-dimension (effect vs strongest parent + runtime) pre-run vs actual lines.

    Called by `telemetry_header._build_inspected_nodes_lines` (for `Checker` and `Watchdog` Screen 1)
    and `ExplorerPoolDriver` (`CONCLUDE_EXPLORATION`) so reviewers see objective prediction accuracy
    without adding workflow steps or prompt bloat.
    """
    if item.exploration_id == BASELINE_ID:
        return []
    lines: list[str] = []
    deltas = _collect_node_expectation_deltas(item, items_by_id, baselines_by_key)
    prioritized_deltas = sorted(
        enumerate(deltas),
        key=lambda pair: (
            0
            if (
                pair[1][6] is None
                or pair[1][7] is None
                or abs(pair[1][6]) > 0.05
                or abs(pair[1][7] - pair[1][6]) > 0.05
            )
            else 1,
            pair[0],
        ),
    )
    ordered_deltas = [entry for _, entry in prioritized_deltas]
    for cond, metric, unit, exp_val, act_val, anchor_id, exp_pct, act_pct in ordered_deltas[
        :max_metrics
    ]:
        usuf = f" {unit}" if unit else ""
        exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
        act_txt = f"{format_landmark_number(act_val)}{usuf}"
        if anchor_id is not None and exp_pct is not None and act_pct is not None:
            gap_pp = act_pct - exp_pct
            lines.append(
                f"effect `{cond} / {metric}`: expected {exp_txt} "
                f"({format_improvement_percent(exp_pct)} vs #{anchor_id}) -> "
                f"actual {act_txt} ({format_improvement_percent(act_pct)} vs #{anchor_id}; "
                f"{gap_pp:+.2f} pp vs expected)"
            )
        else:
            diff_txt = format_landmark_number(act_val - exp_val, signed=True)
            lines.append(
                f"effect `{cond} / {metric}`: expected {exp_txt} -> "
                f"actual {act_txt} ({diff_txt}{usuf} vs expected)"
            )
    if len(ordered_deltas) > max_metrics:
        rem = ordered_deltas[max_metrics:]
        held_parity = sum(
            1
            for _, _, _, _, _, _, ep, ap in rem
            if ep is not None and ap is not None and abs(ep) <= 0.05 and abs(ap - ep) <= 0.05
        )
        other_rem = len(rem) - held_parity
        rem_bits: list[str] = []
        if other_rem > 0:
            rem_bits.append(f"+{other_rem} additional moving target(s)")
        if held_parity > 0:
            rem_bits.append(f"{held_parity} parity guardrail(s) held")
        if rem_bits:
            lines.append("effect: " + ", ".join(rem_bits))

    bench_s, load_s, eval_s, wall_s = _resolve_actual_benchmark_span(
        item,
        load_override=load_seconds_override,
        eval_override=active_eval_seconds_override,
    )
    exec_mode = (exec_mode_override or item.execution_mode or "").strip()
    pre_parts: list[str] = []
    if item.expected_duration_seconds is not None:
        pre_parts.append(f"explorer predicted {item.expected_duration_seconds}s")
    if item.estimated_seconds is not None:
        pre_parts.append(f"calibrated estimate {item.estimated_seconds}s")
    if bench_s > 0 and pre_parts:
        detail_bits: list[str] = []
        if exec_mode:
            detail_bits.append(exec_mode)
        if load_s is not None or eval_s is not None:
            detail_bits.append(
                f"load {round(float(load_s or 0.0), 1):g}s + eval {round(float(eval_s or 0.0), 1):g}s"
            )
        if wall_s > bench_s + 30:
            detail_bits.append(f"outer lease {wall_s}s")
        ref_pre = (
            item.expected_duration_seconds
            if item.expected_duration_seconds is not None
            else item.estimated_seconds
        )
        if ref_pre and ref_pre > 0:
            diff_s = bench_s - int(ref_pre)
            diff_pct = round(diff_s / float(ref_pre) * 100.0)
            detail_bits.append(f"{diff_s:+d}s / {diff_pct:+d}%")
        detail_txt = f" ({'; '.join(detail_bits)})" if detail_bits else ""
        lines.append(f"duration: {', '.join(pre_parts)} -> actual {bench_s}s{detail_txt}")
    return lines


def summarize_longitudinal_expectation_calibration(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    *,
    hardware_leases: Sequence[Mapping[str, object]] = (),
    now_epoch: float | None = None,
    active_elapsed_seconds: float | None = None,
) -> str:
    """Summarize longitudinal pre-run vs actual effect and duration trajectories across seats, models, and waves.

    Excludes pure multi-parent synthesis nodes from per-seat and per-model exploration attribution
    so merge combinations cannot inflate single-model exploration win rates. Aggregates both
    `mature` and `retired` (`publish=false`) measured non-merge nodes so `Watchdog` identifies
    seats/models with genuine solo breakthroughs vs habitual over-claiming or physical-modeling
    bias across rounds and spots runaway in-flight benchmark durations at zero extra wake triggers.
    """
    type _CalibrationNodeRecord = tuple[
        float, str, str, str, str, bool, float | None, float | None, int | None, int | None
    ]
    node_records: list[_CalibrationNodeRecord] = []
    for idx, item in enumerate(items):
        eid = (item.exploration_id or "").strip()
        if (
            not eid
            or eid == BASELINE_ID
            or item.reused_from is not None
            or item.status == "rejected"
        ):
            continue
        has_usable = any(
            m.status in ("valid", "reference") and m.value is not None for m in item.measurements
        )
        if not has_usable or item.status == "experimenting":
            continue
        unique_parents = dict.fromkeys(
            raw_p.strip().lstrip("#")
            for raw_p in item.parent_exploration_ids
            if isinstance(raw_p, str) and raw_p.strip().lstrip("#")
        )
        mature_anchor_count = sum(
            1
            for pid in unique_parents
            if pid == BASELINE_ID
            or ((p_item := items_by_id.get(pid)) is not None and p_item.status == "mature")
        )
        is_merge = mature_anchor_count >= 2
        deltas = _collect_node_expectation_deltas(item, items_by_id, baselines_by_key)
        pct_pairs = [
            (ep, ap) for _, _, _, _, _, _, ep, ap in deltas if ep is not None and ap is not None
        ]
        pos_pairs = [(ep, ap) for ep, ap in pct_pairs if ep > 0.05]
        chosen_pairs = pos_pairs if pos_pairs else pct_pairs
        exp_med = float(median(ep for ep, _ in chosen_pairs)) if chosen_pairs else None
        act_med = float(median(ap for _, ap in chosen_pairs)) if chosen_pairs else None
        pre_dur = (
            int(item.expected_duration_seconds)
            if item.expected_duration_seconds is not None
            else (int(item.estimated_seconds) if item.estimated_seconds is not None else None)
        )
        act_dur, _, _, _ = _resolve_actual_benchmark_span(item)
        order_key = (
            float(item.completed_at_seconds)
            if item.completed_at_seconds is not None
            else (
                float(item.measured_at_seconds)
                if item.measured_at_seconds is not None
                else float(item.evaluation_step or idx)
            )
        )
        seat = _normalize_seat_base(item.explorer_name)
        model_label = (item.explorer_model or "").strip()
        node_records.append(
            (
                order_key,
                eid,
                seat,
                model_label,
                item.status,
                is_merge,
                exp_med,
                act_med,
                pre_dur,
                act_dur if act_dur > 0 else None,
            )
        )

    overrun_clauses: list[str] = []
    for row in hardware_leases:
        if bool(row.get("co_lease_standby")):
            continue
        lid = str(row.get("item_id") or "").strip().lstrip("#")
        if not lid:
            continue
        raw_est = row.get("estimated_seconds")
        est_s = (
            int(raw_est)
            if isinstance(raw_est, int | float)
            and not isinstance(raw_est, bool)
            and int(raw_est) > 0
            else None
        )
        l_item = items_by_id.get(lid)
        ref_s = est_s or (
            l_item.expected_duration_seconds
            if l_item is not None and l_item.expected_duration_seconds is not None
            else None
        )
        if ref_s is None or ref_s <= 0:
            continue
        live_s: float | None = None
        raw_el = row.get("started_at_elapsed")
        raw_ep = row.get("started_at_epoch")
        if (
            active_elapsed_seconds is not None
            and isinstance(raw_el, int | float)
            and not isinstance(raw_el, bool)
            and float(raw_el) >= 0.0
        ):
            live_s = max(0.0, float(active_elapsed_seconds) - float(raw_el))
        elif (
            now_epoch is not None
            and isinstance(raw_ep, int | float)
            and not isinstance(raw_ep, bool)
            and float(raw_ep) > 0.0
        ):
            live_s = max(0.0, float(now_epoch) - float(raw_ep))
        if live_s is not None and live_s >= max(float(ref_s) * 1.35, float(ref_s) + 120.0):
            overrun_clauses.append(
                f"`#{lid}` running {round(live_s)}s vs {ref_s}s estimate ({live_s / ref_s:.1f}x)"
            )

    if not node_records and not overrun_clauses:
        return ""

    node_records.sort(key=lambda r: r[0])
    non_merge_records = [rec for rec in node_records if not rec[5]]
    by_seat: dict[str, list[_CalibrationNodeRecord]] = defaultdict(list)
    by_model: dict[str, list[_CalibrationNodeRecord]] = defaultdict(list)
    for rec in non_merge_records:
        by_seat[rec[2]].append(rec)
        if rec[3]:
            by_model[rec[3]].append(rec)

    seat_clauses: list[str] = []
    for seat in sorted(by_seat):
        recs = by_seat[seat]
        mat_n = sum(1 for r in recs if r[4] == "mature")
        ret_n = sum(1 for r in recs if r[4] == "retired")
        eff_recs = [(r[6], r[7]) for r in recs if r[6] is not None and r[7] is not None]
        dur_recs = [(r[8], r[9]) for r in recs if r[8] is not None and r[9] is not None]
        bits = [f"{len(recs)} non-merge ({mat_n} mature, {ret_n} retired)"]
        if eff_recs:
            s_exp = float(median(e for e, _ in eff_recs))
            s_act = float(median(a for _, a in eff_recs))
            over_n = sum(1 for e, a in eff_recs if (e - a) >= 0.75)
            over_tag = f", shortfall >=0.75pp on {over_n}/{len(eff_recs)}" if over_n > 0 else ""
            bits.append(
                f"effect median expected {format_improvement_percent(s_exp)} vs actual "
                f"{format_improvement_percent(s_act)}{over_tag}"
            )
        if dur_recs:
            d_pre = round(float(median(p for p, _ in dur_recs)))
            d_act = round(float(median(a for _, a in dur_recs)))
            bits.append(f"duration median {d_pre}s -> {d_act}s")
        seat_clauses.append(f"`{seat}` [{'; '.join(bits)}]")

    model_clauses: list[str] = []
    if len(by_model) >= 2:
        for model_name in sorted(by_model):
            m_recs = by_model[model_name]
            m_mat = sum(1 for r in m_recs if r[4] == "mature")
            m_acts = [r[7] for r in m_recs if r[7] is not None]
            gain_part = (
                f", median net {format_improvement_percent(float(median(m_acts)))}"
                if m_acts
                else ""
            )
            model_clauses.append(
                f"`{model_name}` ({m_mat}/{len(m_recs)} mature{gain_part})"
            )

    wave_tags: list[str] = []
    for _, eid, _, _, st, is_m, exp_m, act_m, pre_d, act_d in node_records[-5:]:
        w_bits = [f"{st}/merge" if is_m else st]
        if exp_m is not None and act_m is not None:
            w_bits.append(
                f"exp {format_improvement_percent(exp_m)} -> act {format_improvement_percent(act_m)}"
            )
        if pre_d is not None and act_d is not None:
            w_bits.append(f"{pre_d}s->{act_d}s")
        wave_tags.append(f"`#{eid}` ({', '.join(w_bits)})")

    sections: list[str] = []
    if seat_clauses:
        sections.append("by seat (non-merge): " + "; ".join(seat_clauses))
    if model_clauses:
        sections.append("by model (non-merge): " + "; ".join(model_clauses))
    if wave_tags:
        sections.append("recent wave: " + ", ".join(wave_tags))
    if overrun_clauses:
        sections.append("in-flight runtime overrun: " + ", ".join(overrun_clauses))
    return " | ".join(sections)
