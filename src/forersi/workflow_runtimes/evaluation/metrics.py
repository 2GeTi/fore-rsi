# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral baseline, parent, and external-landmark metric comparison primitives.

Owns `(condition, metric, unit, direction)` grouping, `#0` baseline resolution, parent/ancestor
anchor resolution, external landmark gap math (`AnchorGapSummary`, `evaluate_landmark_gaps`),
and concise comparison formatters shared across `workflow_runtimes`, `reporting`, and `ui`.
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

EXPLORATION_MAP_FILENAME = "exploration_map.md"
_WILDCARD_LANDMARK_CONDITIONS: frozenset[str] = frozenset({"", "default", "*"})
_SEAT_ROTATION_RE = re.compile(r"^([a-z0-9_]+-\d+)(?:-(\d+))?$")

__all__ = [
    "BASELINE_ID",
    "EXPLORATION_MAP_FILENAME",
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
    "match_active_landmarks_for_key",
    "relative_improvement_percent",
    "resolve_parent_metric_anchors",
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
        """Format delta and anchor-relative percentage without repeating the anchor label."""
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
        """Format a human-readable anchor comparison clause."""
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
        """Serialize this anchor comparison into JSON-safe primitives."""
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


# ------------------------------------------------------------------
# Core comparison math: grouping, baselines, percentages, formatting
# ------------------------------------------------------------------


def comparison_key(result: ExperimentMetricResult) -> ComparisonKey:
    """Return `(condition, metric, unit, direction)` identifying comparable measurements."""
    return result.condition, result.metric, result.unit, result.direction


def compute_ancestors_map(items: Sequence[ExplorationItem]) -> dict[str, frozenset[str]]:
    """Return `{exploration_id: transitive_ancestor_ids}` across `items`."""
    parents_by_id = {
        item.exploration_id: tuple(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
    }
    ancestors_by_id: dict[str, frozenset[str]] = {}

    def _resolve(node_id: str, visiting: frozenset[str] = frozenset()) -> frozenset[str]:
        if node_id in ancestors_by_id:
            return ancestors_by_id[node_id]
        direct = parents_by_id.get(node_id, ())
        found = set(direct)
        next_visiting = visiting | {node_id}
        for parent_id in direct:
            if parent_id not in next_visiting:
                found.update(_resolve(parent_id, next_visiting))
        resolved = frozenset(found)
        ancestors_by_id[node_id] = resolved
        return resolved

    for node_id in parents_by_id:
        _resolve(node_id)
    return ancestors_by_id


def group_measurements(
    items: list[ExplorationItem],
    *,
    include_stage_history: bool = False,
    current_elapsed_seconds: float | None = None,
) -> tuple[int | None, dict[ComparisonKey, list[Observation]]]:
    """Partition `items`'s measurements by `(condition, metric, unit, direction)`."""
    baseline_index: int | None = None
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


def comparable_groups(
    items: list[ExplorationItem],
    groups: dict[ComparisonKey, list[Observation]],
) -> dict[ComparisonKey, list[Observation]]:
    """Filter `groups` to cross-exploration comparison series, excluding one-off reference metrics."""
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


def comparison_baseline(
    observations: list[Observation],
    baseline_index: int | None,
) -> MeasuredBaseline | None:
    """Resolve the `#0` baseline value for one comparable `observations` series."""
    if baseline_index is None:
        return None
    for status in ("valid", "reference"):
        for row in observations:
            if (
                row.index == baseline_index
                and row.measurement.status == status
                and row.measurement.value is not None
            ):
                return MeasuredBaseline(row.measurement.value, row)
        for row in observations:
            if row.measurement.status == status and BASELINE_ID in row.ancestor_ids:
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
    allowed = ("valid", "reference") if allow_reference else ("valid",)
    if (
        result.status not in allowed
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
    return change / abs(reference_value) * 100.0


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


def format_landmark_number(value: float, *, signed: bool = False) -> str:
    """Format physical metric values and deltas without scientific-notation distortion on integers."""
    if not math.isfinite(value):
        return str(value)
    if abs(value) < 1e-15:
        return "+0" if signed else "0"
    abs_val = abs(value)
    if 1.0 <= abs_val < 1e12 and abs(value - round(value)) < 1e-6:
        rounded_int = round(value)
        return f"{rounded_int:+d}" if signed else f"{rounded_int:d}"
    if 1e-4 <= abs_val < 1e9:
        decimals = 2 if abs_val >= 1000.0 else 5
        text = f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"
        stripped = text.rstrip("0").rstrip(".")
        return stripped if stripped not in ("", "+", "-") else ("+0" if signed else "0")
    return f"{value:+.3e}" if signed else f"{value:.3e}"


# ------------------------------------------------------------------
# External landmark matching and gap math
# ------------------------------------------------------------------


def _match_landmarks_for_key(
    key: ComparisonKey,
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[ReferenceLandmark, ...]:
    """Match external landmarks to `(condition, metric, unit, direction)` structurally."""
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

    wildcard = tuple(
        landmark
        for landmark in compatible
        if landmark.metric.strip().lower() == metric_clean
        and (
            landmark.condition.strip().lower() in _WILDCARD_LANDMARK_CONDITIONS
            or condition_clean in _WILDCARD_LANDMARK_CONDITIONS
        )
    )
    if wildcard:
        return wildcard

    measurement_joined = {
        f"{condition_clean}_{metric_clean}",
        f"{condition_clean}/{metric_clean}",
        f"{condition_clean}.{metric_clean}",
    }
    composite: list[ReferenceLandmark] = []
    for landmark in compatible:
        lc = landmark.condition.strip().lower()
        lm = landmark.metric.strip().lower()
        if not lm:
            continue
        landmark_joined = (
            {f"{lc}_{lm}", f"{lc}/{lm}", f"{lc}.{lm}"}
            if lc and lc not in _WILDCARD_LANDMARK_CONDITIONS
            else set()
        )
        scoped_tail = lc == condition_clean and any(
            metric_clean == f"{condition_clean}{sep}{lm}" for sep in ("/", "_", ".")
        )
        if metric_clean in landmark_joined or lm in measurement_joined or scoped_tail:
            composite.append(landmark)
    return tuple(composite)


def match_active_landmarks_for_key(
    key: ComparisonKey,
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[ReferenceLandmark, ...]:
    """Return unfalsified landmarks matching `key`, requiring floor reproducibility in env."""
    return tuple(
        landmark
        for landmark in _match_landmarks_for_key(key, landmarks)
        if not landmark.falsified_by_checker
        and (
            landmark.kind not in ("oss_floor", "official_reference")
            or landmark.reproducible_in_env is not False
        )
    )


def evaluate_landmark_gaps(
    key: ComparisonKey,
    candidate_value: float | None,
    landmarks: Sequence[ReferenceLandmark],
) -> AnchorGapSummary:
    """Select `strongest_floor` and `strongest_target` on `key` and compute anchor-relative gaps."""
    if not landmarks:
        return AnchorGapSummary(key=key)

    _, _, unit, direction = key
    higher_is_better = direction == "higher"
    matched = match_active_landmarks_for_key(key, landmarks)
    if not matched:
        return AnchorGapSummary(key=key)

    floor_candidates = [lm for lm in matched if lm.kind in ("oss_floor", "official_reference")]
    target_candidates = [
        lm for lm in matched if lm.kind in ("leaderboard_target", "theoretical_bound")
    ]

    def _orient(landmark: ReferenceLandmark) -> float:
        return landmark.value if higher_is_better else -landmark.value

    strongest_floor = max(floor_candidates, key=_orient) if floor_candidates else None
    strongest_target = max(target_candidates, key=_orient) if target_candidates else None

    if candidate_value is None or not math.isfinite(candidate_value):
        return AnchorGapSummary(
            key=key,
            matched_landmarks=matched,
            strongest_floor=strongest_floor,
            strongest_target=strongest_target,
        )

    cval = float(candidate_value)
    vs_floor = (
        _compute_single_anchor_delta(
            anchor=strongest_floor,
            role="floor",
            unit=unit or strongest_floor.unit,
            direction=direction,
            candidate_value=cval,
        )
        if strongest_floor is not None
        else None
    )
    vs_target = (
        _compute_single_anchor_delta(
            anchor=strongest_target,
            role="target",
            unit=unit or strongest_target.unit,
            direction=direction,
            candidate_value=cval,
        )
        if strongest_target is not None
        else None
    )
    all_deltas = tuple(
        _compute_single_anchor_delta(
            anchor=lm,
            role=("floor" if lm.kind in ("oss_floor", "official_reference") else "target"),
            unit=unit or lm.unit,
            direction=direction,
            candidate_value=cval,
        )
        for lm in sorted(matched, key=_orient)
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
    """Return half-ULP decimal rounding tolerance (`0.5 * 10^-d`) for decimal landmark values."""
    if not math.isfinite(value):
        return 1e-12
    abs_val = abs(value)
    base_tol = max(1e-12, abs_val * 1e-9)
    exponent = Decimal(str(abs_val)).normalize().as_tuple().exponent
    decimals = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    return max(base_tol, 0.5 * (10.0**-decimals) + base_tol) if decimals > 0 else base_tol


def _compute_single_anchor_delta(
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


# ------------------------------------------------------------------
# Parent / ancestor anchor resolution and citation token helpers
# ------------------------------------------------------------------


def _select_item_key_measurement(
    candidate: ExplorationItem,
    key: ComparisonKey,
    *,
    allow_reference: bool,
) -> tuple[float, Literal["valid", "reference"], str] | None:
    """Return `(value, status, evidence)` on `candidate` for `key`, preferring `'valid'`."""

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

    def _rank_pair(val: float, st: Literal["valid", "reference"]) -> tuple[int, float]:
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
                evidence=ctrl_ev,
            )
            continue
        direct_item = items_by_id.get(direct_pid)
        if direct_item is None:
            continue
        if (
            direct_hit := _select_item_key_measurement(
                direct_item, key, allow_reference=allow_reference
            )
        ) is not None:
            by_direct[direct_pid] = ParentMetricAnchor(
                direct_parent_id=direct_pid,
                resolved_id=direct_pid,
                value=direct_hit[0],
                status=direct_hit[1],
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
                if (
                    hit := _select_item_key_measurement(
                        anc_item, key, allow_reference=allow_reference
                    )
                ) is not None:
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
                best_anc = max(hop_hits, key=lambda row: _rank_pair(row[1], row[2]))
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
        max(unique_anchors, key=lambda a: _rank_pair(a.value, a.status)) if unique_anchors else None
    )
    return ParentComparisonSummary(
        key=key,
        anchors=unique_anchors,
        by_direct_parent=by_direct,
        strongest_parent=strongest,
    )


def build_reference_match_tokens(raw_reference: str) -> tuple[str, ...]:
    """Derive case-folded identifier tokens (`owner__repo`, `owner/repo`, `repo`) for citation checks."""
    cleaned = raw_reference.strip().strip("/").lower()
    if not cleaned:
        return ()
    for prefix in ("https://", "http://"):
        cleaned = cleaned.removeprefix(prefix)
    for host in ("github.com/", "www.github.com/", "gitlab.com/", "huggingface.co/"):
        cleaned = cleaned.removeprefix(host)
    cleaned = cleaned.removesuffix(".git").strip("/")
    if not cleaned:
        return ()

    tokens: list[str] = [cleaned]
    parts = [segment for segment in cleaned.split("/") if segment]
    if len(parts) >= 2:
        tokens.extend((f"{parts[0]}/{parts[1]}", f"{parts[0]}__{parts[1]}"))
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


def count_nodes_referencing_token(
    nodes: Sequence[ExplorationItem],
    raw_reference: str,
) -> int:
    """Count how many `nodes` cite `raw_reference` (or its normalized `owner/repo` slug)."""
    variants = build_reference_match_tokens(raw_reference)
    if not variants:
        return 0
    count = 0
    for item in nodes:
        haystack = " ".join(
            (
                item.name,
                item.description,
                item.analysis_summary or "",
                item.branch_stop_reason or "",
                *item.external_refs,
            )
        ).lower()
        if any(token in haystack for token in variants):
            count += 1
    return count


# ------------------------------------------------------------------
# Concise parent/expectation comparison formatters
# ------------------------------------------------------------------


def _resolve_primary_anchor(
    item: ExplorationItem,
    key: ComparisonKey,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    *,
    same_run_controls: Sequence[ParentMetricValue] = (),
    allow_reference: bool = False,
) -> tuple[str | None, float | None, str, ParentComparisonSummary]:
    """Return `(anchor_id, anchor_value, anchor_label, parent_summary)` for `item` on `key`."""
    p_sum = resolve_parent_metric_anchors(
        item,
        key,
        items_by_id,
        same_run_controls=same_run_controls,
        allow_reference=allow_reference,
        candidate_is_reference=allow_reference,
    )
    if p_sum.strongest_parent is None and not allow_reference:
        p_sum = resolve_parent_metric_anchors(
            item,
            key,
            items_by_id,
            same_run_controls=same_run_controls,
            allow_reference=True,
            candidate_is_reference=True,
        )
    if (sp := p_sum.strongest_parent) is not None:
        label = (
            f"strongest parent #{sp.resolved_id}"
            if len(p_sum.anchors) > 1
            else (
                f"nearest ancestor #{sp.resolved_id}"
                if sp.is_ancestor_fallback
                else f"parent #{sp.resolved_id}"
            )
        )
        return sp.resolved_id, sp.value, label, p_sum
    if (base := baselines_by_key.get(key)) is not None:
        bid = base.source.exploration_id
        return bid, base.value, f"#{bid}", p_sum
    return None, None, "", p_sum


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
    """Format `item`'s declared `target_metrics.expected_value` deltas vs its strongest parent."""
    del evaluation_mode, include_role_tag, known_ref_conditions, known_valid_conditions
    if not item.exploration_id or item.exploration_id == BASELINE_ID:
        return ""
    targets_with_exp = [tm for tm in item.target_metrics if tm.expected_value is not None]
    if not targets_with_exp:
        return "no numeric `expected_value` declared in `target_metrics`"

    clauses: list[str] = []
    for tm in targets_with_exp[:max_targets]:
        assert tm.expected_value is not None
        exp_val = float(tm.expected_value)
        usuf = f" {tm.unit}" if tm.unit else ""
        _, anchor_val, anchor_lbl, _ = _resolve_primary_anchor(
            item, tm.comparison_key(), items_by_id, baselines_by_key
        )
        exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
        if anchor_val is not None:
            signed_delta = exp_val - anchor_val
            oriented = signed_delta if tm.direction == "higher" else -signed_delta
            pct_txt = (
                f" / {format_improvement_percent(oriented / abs(anchor_val) * 100.0)}"
                if anchor_val != 0
                else ""
            )
            delta_txt = (
                f" ({format_landmark_number(signed_delta, signed=True)}{usuf}{pct_txt} "
                f"vs {anchor_lbl}={format_landmark_number(anchor_val)}{usuf})"
            )
        else:
            delta_txt = " (no measured parent/baseline yet)"
        clauses.append(f"`{tm.condition}/{tm.metric}` expected {exp_txt}{delta_txt}")
    if len(targets_with_exp) > max_targets:
        clauses.append(f"+{len(targets_with_exp) - max_targets} more")
    return "; ".join(clauses)


def format_recorded_measurement_comparisons(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    landmarks: Sequence[ReferenceLandmark] = (),
    *,
    limit: int | None = None,
    include_evidence: bool = False,
) -> tuple[list[str], list[str]]:
    """Format post-run measurements comparing actual values against expected, parents, `#0`, and landmarks."""
    eid = item.exploration_id or ""
    expected_by_pair = {
        (tm.condition.strip().lower(), tm.metric.strip().lower()): float(tm.expected_value)
        for tm in item.target_metrics
        if tm.expected_value is not None
    }
    matched_pairs: set[tuple[str, str]] = set()
    rows: list[str] = []
    shown = item.measurements[:limit] if limit is not None else item.measurements
    for m in shown:
        m_key = comparison_key(m)
        usuf = f" {m.unit}" if m.unit else ""
        val_txt = f"{format_landmark_number(m.value)}{usuf}" if m.value is not None else "null"
        comps: list[str] = []
        pair_low = (m.condition.strip().lower(), m.metric.strip().lower())
        if eid != BASELINE_ID and (exp_val := expected_by_pair.get(pair_low)) is not None:
            matched_pairs.add(pair_low)
            exp_txt = f"{format_landmark_number(exp_val)}{usuf}"
            if m.value is not None:
                diff_exp = format_landmark_number(m.value - exp_val, signed=True)
                pct_exp = relative_improvement_percent(m, exp_val, allow_reference=True)
                pct_txt = f" / {format_improvement_percent(pct_exp)}" if pct_exp is not None else ""
                comps.append(f"expected {exp_txt} (actual vs expected: {diff_exp}{usuf}{pct_txt})")
            else:
                comps.append(f"expected {exp_txt}")
        if eid != BASELINE_ID and m.value is not None and m.status in ("valid", "reference"):
            allow_ref = m.status == "reference"
            p_summary = resolve_parent_metric_anchors(
                item,
                m_key,
                items_by_id,
                same_run_controls=m.parents,
                allow_reference=allow_ref,
                candidate_is_reference=allow_ref,
            )
            if (sp := p_summary.strongest_parent) is not None:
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
                        f"{format_improvement_percent(sp_pct)} ({sp_delta}{usuf}) vs {sp_tag} "
                        f"({format_landmark_number(sp.value)}{usuf})"
                    )
            if (base := baselines_by_key.get(m_key)) is not None and (
                g0 := improvement_percent(m, base, allow_reference=allow_ref)
            ) is not None:
                base_eid = base.source.exploration_id
                cum_tag = (
                    f"#{base_eid} cumulative"
                    if p_summary.strongest_parent is not None and base_eid == BASELINE_ID
                    else f"#{base_eid}"
                )
                comps.append(
                    f"{format_improvement_percent(g0)} vs {cum_tag} "
                    f"({format_landmark_number(base.value)}{usuf})"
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
                comps.append(prefix + delta.format_clause(include_label=True, is_zh=False))
        comp_txt = f" ({'; '.join(comps)})" if comps else ""
        ev_txt = f" (raw evidence: {m.evidence})" if include_evidence else ""
        st_fmt = f"({m.status})" if include_evidence else f"(`{m.status}`)"
        rows.append(f"`{m.condition} / {m.metric}` {st_fmt}: `{val_txt}`{comp_txt}{ev_txt}")

    alignment_notes: list[str] = []
    if eid != BASELINE_ID and item.measurements:
        unmatched = [
            f"`{tm.condition} / {tm.metric}`={format_landmark_number(tm.expected_value)}"
            f"{f' {tm.unit}' if tm.unit else ''}"
            for tm in item.target_metrics
            if tm.expected_value is not None
            and (tm.condition.strip().lower(), tm.metric.strip().lower()) not in matched_pairs
        ]
        if not expected_by_pair:
            alignment_notes.append(
                "pre-run `expected_value` alignment: none declared in `target_metrics`"
            )
        elif unmatched:
            alignment_notes.append(
                "pre-run `expected_value` declared on unmeasured condition(s): "
                + ", ".join(unmatched[:4])
            )
    return rows, alignment_notes


def _collect_node_expectation_deltas(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
) -> list[tuple[str, str, str, float, float, str | None, float | None, float | None]]:
    """Collect `(condition, metric, unit, expected, actual, anchor_id, expected_pct, actual_pct)`."""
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
        m = meas_by_pair.get((tm.condition.strip().lower(), tm.metric.strip().lower()))
        if m is None or m.value is None:
            continue
        anchor_id, anchor_val, _, _ = _resolve_primary_anchor(
            item,
            comparison_key(m),
            items_by_id,
            baselines_by_key,
            same_run_controls=m.parents,
            allow_reference=(m.status == "reference"),
        )
        exp_val, act_val = float(tm.expected_value), float(m.value)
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
    """Format concise pre-run expected vs actual metric and duration lines for one node."""
    del exec_mode_override
    if item.exploration_id == BASELINE_ID:
        return []
    lines: list[str] = []
    deltas = _collect_node_expectation_deltas(item, items_by_id, baselines_by_key)
    for cond, metric, unit, exp_val, act_val, anchor_id, exp_pct, act_pct in deltas[:max_metrics]:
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
    if len(deltas) > max_metrics:
        lines.append(f"effect: +{len(deltas) - max_metrics} additional target(s)")

    load_s = (
        load_seconds_override if load_seconds_override is not None else item.startup_load_seconds
    )
    eval_s = (
        active_eval_seconds_override
        if active_eval_seconds_override is not None
        else item.active_eval_seconds
    )
    span_s = round(max(0.0, float(load_s or 0.0)) + max(0.0, float(eval_s or 0.0)))
    bench_s = span_s if span_s > 0 else item.current_experiment_seconds()
    ref_pre = (
        item.expected_duration_seconds
        if item.expected_duration_seconds is not None
        else item.estimated_seconds
    )
    if bench_s > 0 and ref_pre and ref_pre > 0:
        diff_s = bench_s - int(ref_pre)
        diff_pct = round(diff_s / float(ref_pre) * 100.0)
        lines.append(
            f"duration: expected {ref_pre}s -> actual {bench_s}s ({diff_s:+d}s / {diff_pct:+d}%)"
        )
    return lines


def _normalize_seat_base(member_name: str | None) -> str:
    """Collapse rotated seat names (`explorers/explorer-2-3`) to their canonical seat (`explorer-2`)."""
    raw = (member_name or "").strip().rsplit("/", 1)[-1].strip()
    if not raw:
        return "unattributed"
    match = _SEAT_ROTATION_RE.fullmatch(raw)
    return match.group(1) if match is not None else raw


def summarize_longitudinal_expectation_calibration(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem],
    baselines_by_key: Mapping[ComparisonKey, MeasuredBaseline | None],
    *,
    hardware_leases: Sequence[Mapping[str, object]] = (),
    now_epoch: float | None = None,
    active_elapsed_seconds: float | None = None,
) -> str:
    """Summarize longitudinal pre-run vs actual effect calibration across measured nodes by seat."""
    del hardware_leases, now_epoch, active_elapsed_seconds
    node_records: list[tuple[float, str, str, str, float | None, float | None]] = []
    for idx, item in enumerate(items):
        eid = (item.exploration_id or "").strip()
        if (
            not eid
            or eid == BASELINE_ID
            or item.reused_from is not None
            or item.status in ("rejected", "experimenting")
        ):
            continue
        if not any(
            m.status in ("valid", "reference") and m.value is not None for m in item.measurements
        ):
            continue
        deltas = _collect_node_expectation_deltas(item, items_by_id, baselines_by_key)
        pct_pairs = [
            (ep, ap) for _, _, _, _, _, _, ep, ap in deltas if ep is not None and ap is not None
        ]
        pos_pairs = [(ep, ap) for ep, ap in pct_pairs if ep > 0.05]
        chosen = pos_pairs or pct_pairs
        exp_med = float(median(ep for ep, _ in chosen)) if chosen else None
        act_med = float(median(ap for _, ap in chosen)) if chosen else None
        order_key = (
            float(item.completed_at_seconds)
            if item.completed_at_seconds is not None
            else (
                float(item.measured_at_seconds)
                if item.measured_at_seconds is not None
                else float(item.evaluation_step or idx)
            )
        )
        node_records.append(
            (
                order_key,
                eid,
                _normalize_seat_base(item.explorer_name),
                item.status,
                exp_med,
                act_med,
            )
        )

    if not node_records:
        return ""
    node_records.sort(key=lambda row: row[0])
    by_seat: dict[str, list[tuple[float, str, str, str, float | None, float | None]]] = defaultdict(
        list
    )
    for rec in node_records:
        by_seat[rec[2]].append(rec)

    seat_clauses: list[str] = []
    for seat in sorted(by_seat):
        recs = by_seat[seat]
        mat_n = sum(1 for r in recs if r[3] == "mature")
        ret_n = sum(1 for r in recs if r[3] == "retired")
        eff_recs = [(r[4], r[5]) for r in recs if r[4] is not None and r[5] is not None]
        bits = [f"{len(recs)} measured ({mat_n} mature, {ret_n} retired)"]
        if eff_recs:
            s_exp = float(median(e for e, _ in eff_recs))
            s_act = float(median(a for _, a in eff_recs))
            bits.append(
                f"effect median expected {format_improvement_percent(s_exp)} vs actual "
                f"{format_improvement_percent(s_act)}"
            )
        seat_clauses.append(f"`{seat}` [{'; '.join(bits)}]")

    wave_tags = [
        f"`#{eid}` ({st}"
        + (
            f", exp {format_improvement_percent(exp_m)} -> act {format_improvement_percent(act_m)}"
            if exp_m is not None and act_m is not None
            else ""
        )
        + ")"
        for _, eid, _, st, exp_m, act_m in node_records[-5:]
    ]
    return f"by seat: {'; '.join(seat_clauses)} | recent wave: {', '.join(wave_tags)}"
