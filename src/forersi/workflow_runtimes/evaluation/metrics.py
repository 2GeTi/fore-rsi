# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral baseline, parent, and external-landmark metric comparison primitives.

Owns `(condition, metric, unit, direction)` grouping, `#0` baseline resolution, parent/ancestor
anchor resolution, and external landmark gap math (`AnchorGapSummary`, `evaluate_landmark_gaps`)
shared across `workflow_runtimes`, `reporting`, and `ui`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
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
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "evaluate_landmark_gaps",
    "find_unmatched_active_landmarks",
    "format_improvement_percent",
    "format_landmark_number",
    "group_measurements",
    "improvement_percent",
    "match_active_landmarks_for_key",
    "relative_improvement_percent",
    "resolve_parent_metric_anchors",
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
                    item.status == "mature" and result.status == "valid",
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
        for current_only in (True, False):
            candidates = observations if current_only else reversed(observations)
            for row in candidates:
                if (
                    row.index == baseline_index
                    and (row.stage is None if current_only else row.stage is not None)
                    and row.measurement.status == status
                    and row.measurement.value is not None
                    and math.isfinite(row.measurement.value)
                ):
                    return MeasuredBaseline(row.measurement.value, row)
        for current_only in (True, False):
            for row in observations:
                if (
                    (row.stage is None if current_only else row.stage is not None)
                    and row.measurement.status == status
                    and BASELINE_ID in row.ancestor_ids
                ):
                    for control in row.measurement.parents:
                        if control.exploration_id == BASELINE_ID and math.isfinite(control.value):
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
        or not math.isfinite(result.value)
        or not math.isfinite(reference_value)
        or reference_value == 0
    ):
        return None
    change = (
        result.value - reference_value
        if result.direction == "higher"
        else reference_value - result.value
    )
    pct = change / abs(reference_value) * 100.0
    if not math.isfinite(pct):
        return None
    return pct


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
    """Format a percentage gain cleanly (`+1120%`, `+61.2%`, `0%`) without overflow."""
    if not math.isfinite(gain):
        return "n/a"
    if abs(gain) < 0.005:
        return "0%"
    if abs(gain) >= 1e9:
        return f"{gain:+.2e}%"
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


def find_unmatched_active_landmarks(
    keys: Sequence[ComparisonKey],
    landmarks: Sequence[ReferenceLandmark],
) -> tuple[ReferenceLandmark, ...]:
    """Return active external landmarks not matched by any comparison series in `keys`."""
    if not landmarks:
        return ()
    matched_ids: set[int] = set()
    for key in keys:
        for landmark in match_active_landmarks_for_key(key, landmarks):
            matched_ids.add(id(landmark))
    return tuple(
        landmark
        for landmark in landmarks
        if id(landmark) not in matched_ids
        and not landmark.falsified_by_checker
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
    """Return half-ULP decimal rounding tolerance capped at 0.005% relative so coarse decimals never swallow real gaps."""
    if not math.isfinite(value):
        return 1e-12
    abs_val = abs(value)
    base_tol = max(1e-12, abs_val * 1e-9)
    exponent = Decimal(str(abs_val)).normalize().as_tuple().exponent
    decimals = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    if decimals <= 0 or decimals > 300:
        return base_tol
    half_ulp = 0.5 * (10.0**-decimals) + base_tol
    rel_cap = abs_val * 5e-5
    return max(base_tol, min(half_ulp, rel_cap))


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
    raw_pct = (oriented_gain / denom * 100.0) if denom > 0.0 else None
    relative_pct = raw_pct if (raw_pct is not None and math.isfinite(raw_pct)) else None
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
# Parent / ancestor anchor resolution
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
