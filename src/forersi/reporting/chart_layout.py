# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Series extraction, coordinate scales, and 2D collision-free callout geometry for progress charts.

Separates deterministic series reduction (`select_milestone_chain`, `compute_search_frontier`,
`build_phase_bands`, `resolve_search_coordinates`) and exact renderer-space 2D segment/box
collision solving (`place_milestone_callouts`, `place_search_callouts`) from Matplotlib figure
orchestration in `progress_charts.py`.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.exploration_pool import format_compact_duration

from . import (
    BASELINE_ID,
    MeasuredBaseline,
    Observation,
    format_improvement_percent,
    format_multiplier,
    improvement_percent,
    speedup_multiplier,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.transforms import Bbox

    from forersi.agent_runtimes.usage import SessionUsageSummary
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

type ChartXAxis = Literal["auto", "time", "step", "cost", "calls", "tokens", "compute"]
type ResolvedXAxis = Literal["time", "step", "cost", "calls", "tokens", "compute"]
CONTINUOUS_X_AXES: tuple[ResolvedXAxis, ...] = ("time", "cost", "calls", "tokens", "compute")
type Point2D = tuple[float, float]
type Segment2D = tuple[Point2D, Point2D]

__all__ = [
    "BAND_BLUE_A",
    "BAND_BLUE_B",
    "BAND_DIVIDER",
    "BAND_MINT",
    "CONTINUOUS_X_AXES",
    "FAILED_RED",
    "FONT_SEMIBOLD",
    "FRONTIER_INDIGO",
    "GRID_LIGHT",
    "INK_DARK",
    "INK_MUTED",
    "INK_SLATE",
    "LEADER_GRAY",
    "PAPER_BG",
    "ROADMAP_BLUE",
    "ROADMAP_TEAL",
    "SCREENING_AMBER",
    "SEARCH_GRID",
    "SEARCH_PANEL_BG",
    "VALID_DOT",
    "ChartScale",
    "ChartSessionMeta",
    "ChartXAxis",
    "FrontierJump",
    "MilestoneStop",
    "NodeResourceEntry",
    "ResolvedXAxis",
    "best_valid_candidate",
    "build_chart_scale",
    "build_chart_session_meta",
    "build_phase_bands",
    "build_resource_ledger",
    "choose_continuous_axis_scale",
    "choose_multiplier_tick_step",
    "choose_time_axis_scale",
    "clip_by_visual_units",
    "compute_search_frontier",
    "format_axis_multiplier",
    "format_chart_headline",
    "format_chart_subtitle",
    "format_compact_number",
    "format_compact_token_total",
    "format_compact_usd",
    "format_continuous_axis_endpoints",
    "format_continuous_axis_tick",
    "format_hero_gain_pill",
    "format_milestone_step_tick",
    "format_stop_badge",
    "format_time_tick",
    "has_meaningful_time_axis",
    "infer_fallback_meta",
    "observation_completion_key",
    "place_milestone_callouts",
    "place_search_callouts",
    "resolve_milestone_coordinates",
    "resolve_milestone_seconds",
    "resolve_search_coordinates",
    "select_milestone_chain",
    "select_ring_steps",
    "shorten_item_label",
    "visual_text_units",
]

# Shared publication palette for Milestone Roadmap (`*-milestones.png`) & Search (`*-search.png`)
PAPER_BG = "#ffffff"
INK_DARK = "#0f172a"
INK_SLATE = "#1e293b"
INK_MUTED = "#64748b"
BAND_BLUE_A = "#f0f5fd"
BAND_BLUE_B = "#e7effc"
BAND_MINT = "#ebf7f4"
BAND_DIVIDER = "#d5e0f0"
GRID_LIGHT = "#dde6f3"
ROADMAP_BLUE = "#2563eb"
ROADMAP_TEAL = "#0d8a72"

SEARCH_PANEL_BG = "#fafbfe"
SEARCH_GRID = "#eaedf6"
FRONTIER_INDIGO = "#3b38e6"
VALID_DOT = "#6366f1"
SCREENING_AMBER = "#f59e0b"
FAILED_RED = "#dc2626"
LEADER_GRAY = "#94a3b8"

FONT_SEMIBOLD = 600
MAX_MILESTONE_STOPS = 10
MAX_SEARCH_CALLOUTS = 8


@dataclass(frozen=True)
class NodeResourceEntry:
    """Session-wide completion timing and incremental resource spend for one node or stage."""

    exploration_id: str
    index: int = 0
    stage: int | None = None
    placed: bool = True
    measured_at_seconds: float | None = None
    evaluation_step: int | None = None
    node_duration_seconds: int | None = None
    reused_from: str | None = None
    cost_usd: float = 0.0
    turns: int = 0
    tokens: int = 0
    compute_unit_seconds: int = 0


@dataclass(frozen=True)
class ChartSessionMeta:
    """Session-level metadata enriching chart titles, cumulative axes, phase bands, and footers."""

    condition: str = ""
    metric: str = ""
    unit: str = ""
    is_zh: bool = False
    is_evolving: bool = False
    total_explorations: int = 0
    total_turns: int = 0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    experiment_unit_seconds: int = 0
    active_seconds: float | None = None
    baseline_name: str = ""
    resource_ledger: tuple[NodeResourceEntry, ...] = ()


def build_resource_ledger(
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary | None,
    *,
    include_stage_history: bool = True,
) -> tuple[NodeResourceEntry, ...]:
    """Build session-wide per-node/per-stage timing and resource entries across `items`."""
    entries: list[NodeResourceEntry] = []
    for index, item in enumerate(items):
        eid = item.exploration_id
        if eid is None:
            continue
        node_u = usage.by_node.get(eid) if usage is not None else None
        node_cost = float(node_u.cost_usd) if node_u is not None else 0.0
        node_turns = int(node_u.turns) if node_u is not None else 0
        node_tokens = int(node_u.total_tokens) if node_u is not None else 0
        unit_scale = max(1, item.required_units)
        is_settled = item.status in ("mature", "retired", "rejected")

        if include_stage_history and item.prior_stage_evaluations:
            specs: list[tuple[int | None, bool, float | None, int | None, int | None, int, int]] = []
            for stage_rec in item.prior_stage_evaluations:
                stage_idx = stage_rec.stage - 1
                raw_u = (
                    item.prior_stage_unit_durations[stage_idx]
                    if 0 <= stage_idx < len(item.prior_stage_unit_durations)
                    else 0
                )
                comp_u = (
                    raw_u
                    if raw_u > 0
                    else (
                        stage_rec.duration_seconds * unit_scale
                        if stage_rec.duration_seconds > 0
                        else 0
                    )
                )
                specs.append(
                    (
                        stage_rec.stage,
                        True,
                        stage_rec.measured_at_seconds,
                        stage_rec.evaluation_step,
                        stage_rec.duration_seconds if stage_rec.duration_seconds > 0 else None,
                        max(1, stage_rec.duration_seconds),
                        comp_u,
                    )
                )
            final_placed = bool(
                item.measurements
                or item.experiment_result is not None
                or item.measured_at_seconds is not None
                or is_settled
            )
            latest_dur = item.experiment_duration_seconds or 0
            latest_u = (
                item.experiment_unit_seconds
                if item.experiment_unit_seconds is not None
                else latest_dur * unit_scale
            )
            final_meas = (
                item.measured_at_seconds
                if item.measured_at_seconds is not None
                else item.completed_at_seconds
            )
            specs.append(
                (
                    None,
                    final_placed,
                    final_meas,
                    item.evaluation_step,
                    latest_dur if latest_dur > 0 else item.node_duration_seconds(),
                    max(1, latest_dur),
                    max(0, latest_u),
                )
            )
            total_weight = sum(sp[5] for sp in specs)
            rem_cost = node_cost
            rem_turns = node_turns
            rem_tokens = node_tokens
            for pos, (stg, plc, mat, estep, ndur, wgt, comp_u) in enumerate(specs):
                if pos == len(specs) - 1:
                    c_part, t_part, tok_part = max(0.0, rem_cost), max(0, rem_turns), max(0, rem_tokens)
                else:
                    ratio = wgt / max(1, total_weight)
                    c_part = round(node_cost * ratio, 6)
                    t_part = round(node_turns * ratio)
                    tok_part = round(node_tokens * ratio)
                    rem_cost -= c_part
                    rem_turns -= t_part
                    rem_tokens -= tok_part
                entries.append(
                    NodeResourceEntry(
                        exploration_id=eid,
                        index=index,
                        stage=stg,
                        placed=plc,
                        measured_at_seconds=mat,
                        evaluation_step=estep,
                        node_duration_seconds=ndur,
                        reused_from=item.reused_from,
                        cost_usd=c_part,
                        turns=t_part,
                        tokens=tok_part,
                        compute_unit_seconds=comp_u,
                    )
                )
        else:
            placed = bool(
                item.measurements
                or item.experiment_result is not None
                or item.measured_at_seconds is not None
                or is_settled
            )
            meas_at = (
                item.measured_at_seconds
                if item.measured_at_seconds is not None
                else (item.completed_at_seconds if is_settled else None)
            )
            comp_u = (
                item.total_experiment_unit_seconds()
                if item.total_experiment_seconds() > 0
                else 0
            )
            entries.append(
                NodeResourceEntry(
                    exploration_id=eid,
                    index=index,
                    stage=None,
                    placed=placed,
                    measured_at_seconds=meas_at,
                    evaluation_step=item.evaluation_step,
                    node_duration_seconds=item.node_duration_seconds(),
                    reused_from=item.reused_from,
                    cost_usd=node_cost,
                    turns=node_turns,
                    tokens=node_tokens,
                    compute_unit_seconds=comp_u,
                )
            )
    return tuple(entries)


def build_chart_session_meta(
    *,
    condition: str,
    metric: str,
    unit: str,
    is_zh: bool,
    is_evolving: bool,
    items: Sequence[ExplorationItem] = (),
    usage: SessionUsageSummary | None = None,
    baseline_name: str = "",
    include_stage_history: bool = True,
) -> ChartSessionMeta:
    """Construct `ChartSessionMeta` populated with session-wide telemetry and resource ledger."""
    exp_units = (
        (usage.experiment_unit_seconds or usage.experiment_seconds)
        if usage is not None
        else sum(
            it.total_experiment_unit_seconds()
            for it in items
            if it.total_experiment_seconds() > 0
        )
    )
    return ChartSessionMeta(
        condition=condition,
        metric=metric,
        unit=unit,
        is_zh=is_zh,
        is_evolving=is_evolving,
        total_explorations=len(items),
        total_turns=usage.total.turns if usage is not None else 0,
        total_cost_usd=usage.total.cost_usd if usage is not None else 0.0,
        total_tokens=usage.total.total_tokens if usage is not None else 0,
        experiment_unit_seconds=exp_units,
        active_seconds=usage.active_seconds if usage is not None else None,
        baseline_name=baseline_name,
        resource_ledger=build_resource_ledger(
            items,
            usage,
            include_stage_history=include_stage_history,
        ),
    )


@dataclass(frozen=True)
class ChartScale:
    """Coordinate mapping between raw metric observations and plotted Y values."""

    use_multiplier: bool
    direction: str
    baseline_raw: float | None
    baseline_y: float | None
    unit: str
    y_label: str

    def to_y(self, raw_value: float) -> float:
        """Convert `raw_value` into the plotted Y coordinate (`×` gain when normalized)."""
        if not self.use_multiplier or self.baseline_raw is None or self.baseline_raw <= 0:
            return raw_value
        if self.direction == "higher":
            return raw_value / self.baseline_raw
        return self.baseline_raw / raw_value

    def badge_text(self, raw_value: float) -> str:
        """Format the primary bold badge (`2.55×` or compact raw value) for `raw_value`."""
        if self.use_multiplier:
            return format_multiplier(self.to_y(raw_value))
        return format_compact_number(raw_value)


@dataclass(frozen=True)
class MilestoneStop:
    """One node along the progressive milestone roadmap curve."""

    exploration_id: str
    raw_value: float
    y: float
    label: str
    parent_ids: tuple[str, ...]
    is_baseline: bool = False
    measured_at_seconds: float | None = None
    node_duration_seconds: int | None = None
    reused_from: str | None = None


@dataclass(frozen=True)
class FrontierJump:
    """One frontier-advancing jump along the search history step envelope."""

    exploration_id: str
    x: float
    raw_value: float
    y: float
    gain_delta: float
    label: str
    is_baseline: bool = False
    node_duration_seconds: int | None = None


# ---------------------------------------------------------------------------
# Series extraction, frontier step computation, and span-aware phase bands
# ---------------------------------------------------------------------------


def build_chart_scale(
    direction: str,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> ChartScale:
    """Construct `ChartScale`, preferring `1.00×` speedup normalization when values are positive."""
    numeric_values = [
        row.measurement.value
        for row in observations
        if row.measurement.value is not None
    ]
    can_normalize = (
        baseline is not None
        and baseline.value > 0
        and bool(numeric_values)
        and all(val > 0 for val in numeric_values)
    )
    probe = f"{meta.metric} {meta.unit}".lower()
    if can_normalize:
        assert baseline is not None
        if direction == "higher" and any(
            k in probe
            for k in ("throughput", "tok/s", "tokens/s", "qps", "rps", "tflops", "gb/s")
        ):
            y_label = "端到端吞吐提升倍率" if meta.is_zh else "End-to-end throughput gain"
        elif direction == "lower" and any(
            k in probe for k in ("ms", "sec", "latency", "ttft", "itl", "tpot", "time")
        ):
            y_label = "延迟加速倍率" if meta.is_zh else "Latency speedup"
        else:
            y_label = "相对基线提升倍率" if meta.is_zh else "Performance gain"
        return ChartScale(
            use_multiplier=True,
            direction=direction,
            baseline_raw=baseline.value,
            baseline_y=1.0,
            unit=meta.unit,
            y_label=y_label,
        )

    arrow = "↑" if direction == "higher" else "↓"
    unit_part = f" ({meta.unit})" if meta.unit else ""
    y_label = (
        f"实测数值{unit_part} {arrow}"
        if meta.is_zh
        else f"Measured value{unit_part} {arrow}"
    )
    return ChartScale(
        use_multiplier=False,
        direction=direction,
        baseline_raw=baseline.value if baseline is not None else None,
        baseline_y=baseline.value if baseline is not None else None,
        unit=meta.unit,
        y_label=y_label,
    )


def select_milestone_chain(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
) -> list[MilestoneStop]:
    """Extract a clean, monotonically non-regressing milestone sequence in completion order."""
    valid = sorted(
        (
            row
            for row in observations
            if row.stage is None
            and row.measurement.status == "valid"
            and row.measurement.value is not None
            and row.exploration_id != BASELINE_ID
        ),
        key=observation_completion_key,
    )
    stops: list[MilestoneStop] = []
    current_best_y: float | None = None

    if baseline is not None:
        base_y = scale.to_y(baseline.value)
        base_title = meta.baseline_name or (
            baseline.source.item_name if baseline.source.exploration_id == BASELINE_ID else ""
        )
        if not base_title:
            base_title = "初始基线" if meta.is_zh else "Baseline"
        base_measured_at = (
            baseline.source.measured_at_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else 0.0
        )
        base_dur = (
            baseline.source.node_duration_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else None
        )
        stops.append(
            MilestoneStop(
                exploration_id=BASELINE_ID,
                raw_value=baseline.value,
                y=base_y,
                label=shorten_item_label(base_title, max_units=11.8),
                parent_ids=(),
                is_baseline=True,
                measured_at_seconds=base_measured_at,
                node_duration_seconds=base_dur,
                reused_from=(
                    baseline.source.reused_from
                    if baseline.source.exploration_id == BASELINE_ID
                    else None
                ),
            )
        )
        current_best_y = base_y

    def is_better(cand_y: float, ref_y: float) -> bool:
        if scale.use_multiplier or scale.direction == "higher":
            return cand_y > ref_y + 1e-9
        return cand_y < ref_y - 1e-9

    def is_non_regressing_consolidation(row: Observation, cand_y: float, ref_y: float) -> bool:
        if not row.adopted or len(row.parent_ids) < 2:
            return False
        if scale.use_multiplier or scale.direction == "higher":
            return cand_y >= ref_y * 0.998
        return cand_y <= ref_y * 1.002

    has_adopted_gain = any(
        row.adopted
        and row.measurement.value is not None
        and (current_best_y is None or is_better(scale.to_y(row.measurement.value), current_best_y))
        for row in valid
    )

    flat_streak = 0
    for pos, row in enumerate(valid):
        assert row.measurement.value is not None
        cand_y = scale.to_y(row.measurement.value)
        if current_best_y is None:
            accept = not has_adopted_gain or row.adopted
        elif is_better(cand_y, current_best_y):
            accept = (
                row.adopted
                or not has_adopted_gain
                or all(
                    not is_better(scale.to_y(later.measurement.value), cand_y)
                    and not (later.adopted and abs(scale.to_y(later.measurement.value) - cand_y) <= 1e-6)
                    for later in valid[pos + 1 :]
                    if later.measurement.value is not None
                )
            )
            if accept:
                flat_streak = 0
        elif flat_streak < 2 and is_non_regressing_consolidation(row, cand_y, current_best_y):
            accept = True
            flat_streak += 1
        else:
            accept = False

        if accept:
            if current_best_y is None or is_better(cand_y, current_best_y):
                current_best_y = cand_y
            stops.append(
                MilestoneStop(
                    exploration_id=row.exploration_id,
                    raw_value=row.measurement.value,
                    y=current_best_y,
                    label=shorten_item_label(
                        row.item_name or f"#{row.exploration_id}",
                        max_units=11.8,
                    ),
                    parent_ids=tuple(row.parent_ids),
                    measured_at_seconds=row.measured_at_seconds,
                    node_duration_seconds=row.node_duration_seconds,
                    reused_from=row.reused_from,
                )
            )

    if len(stops) <= MAX_MILESTONE_STOPS:
        return stops

    scored_indices = sorted(
        range(1, len(stops) - 1),
        key=lambda idx: (
            abs(stops[idx].y - stops[idx - 1].y),
            len(stops[idx].parent_ids) > 1,
            idx,
        ),
        reverse=True,
    )
    chosen = sorted({0, len(stops) - 1, *scored_indices[: MAX_MILESTONE_STOPS - 2]})
    return [stops[idx] for idx in chosen]


def compute_search_frontier(
    valid_rows: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    direction: str,
    *,
    x_by_row: dict[int, float],
    baseline_x: float,
    end_x: float,
) -> tuple[list[FrontierJump], list[float], list[float]]:
    """Compute frontier-advancing jumps and `(step_xs, step_ys)` for `*-search.png`."""
    by_x: dict[float, list[tuple[float, float, Observation | None]]] = defaultdict(list)
    if baseline is not None:
        by_x[baseline_x].append((scale.to_y(baseline.value), baseline.value, None))

    for row in sorted(valid_rows, key=observation_completion_key):
        if row.exploration_id == BASELINE_ID or row.measurement.value is None:
            continue
        by_x[x_by_row[id(row)]].append(
            (scale.to_y(row.measurement.value), row.measurement.value, row)
        )

    if not by_x:
        return [], [], []

    maximize = scale.use_multiplier or direction == "higher"
    jumps: list[FrontierJump] = []
    step_xs: list[float] = []
    step_ys: list[float] = []
    best_y: float | None = None

    for x in sorted(by_x):
        candidates = by_x[x]
        top_y, top_raw, top_row = (
            max(candidates, key=lambda item: item[0])
            if maximize
            else min(candidates, key=lambda item: item[0])
        )
        improved = best_y is None or (
            top_y > best_y + 1e-9 if maximize else top_y < best_y - 1e-9
        )
        if improved:
            delta = 0.0 if best_y is None else abs(top_y - best_y)
            best_y = top_y
            step_xs.append(x)
            step_ys.append(best_y)
            if top_row is None:
                base_dur = (
                    baseline.source.node_duration_seconds
                    if baseline is not None and baseline.source.exploration_id == BASELINE_ID
                    else None
                )
                jumps.append(
                    FrontierJump(
                        exploration_id=BASELINE_ID,
                        x=x,
                        raw_value=top_raw,
                        y=top_y,
                        gain_delta=delta,
                        label=(
                            "基线 #0"
                            if scale.y_label and contains_cjk(scale.y_label)
                            else "Baseline #0"
                        ),
                        is_baseline=True,
                        node_duration_seconds=base_dur,
                    )
                )
            else:
                short_name = shorten_item_label(
                    top_row.item_name or f"#{top_row.exploration_id}",
                    max_units=16.0,
                    max_lines=1,
                )
                jumps.append(
                    FrontierJump(
                        exploration_id=top_row.exploration_id,
                        x=x,
                        raw_value=top_raw,
                        y=top_y,
                        gain_delta=delta,
                        label=f"#{top_row.exploration_id} {short_name}",
                        node_duration_seconds=top_row.node_duration_seconds,
                    )
                )

    if step_xs and step_xs[-1] < end_x and best_y is not None:
        step_xs.append(end_x)
        step_ys.append(best_y)
    return jumps, step_xs, step_ys


def select_ring_steps(frontier_steps: Sequence[FrontierJump]) -> list[FrontierJump]:
    """Filter micro-plateaus so hollow rings highlight distinct frontier leaps."""
    non_base = [step for step in frontier_steps if not step.is_baseline]
    if not non_base:
        return list(frontier_steps)
    if len(non_base) <= 3:
        return non_base

    y_start = frontier_steps[0].y
    y_end = frontier_steps[-1].y
    total_gain = max(abs(y_end - y_start), 1e-6)
    min_delta = total_gain * 0.025
    x_total = max(1e-6, float(frontier_steps[-1].x - frontier_steps[0].x))
    min_x_gap = x_total * 0.055

    kept: list[FrontierJump] = []
    for idx, step in enumerate(non_base):
        is_first_or_last = idx in (0, len(non_base) - 1)
        far_enough = not kept or (step.x - kept[-1].x) >= min_x_gap
        if is_first_or_last or step.gain_delta >= min_delta or far_enough:
            kept.append(step)
    return kept


def build_phase_bands(
    stops: Sequence[MilestoneStop],
    xs: Sequence[float],
    meta: ChartSessionMeta,
    *,
    x_left: float,
    tail_boundary: float,
    x_right: float,
) -> list[tuple[float, float, str, str]]:
    """Partition milestone stops into span-checked evolutionary bands plus the delivery/evolving band.

    Guarantees every main band spans at least `21%` of `tail_boundary - x_left` so phase titles
    never crowd or cross vertical dividers when early breakthroughs cluster on a `time` X-axis.
    """
    count = len(stops)
    main_span = max(tail_boundary - x_left, 1e-6)
    min_band_width = main_span * 0.21
    tail_title = (
        ("持续演进" if meta.is_zh else "Evolving")
        if meta.is_evolving
        else ("收敛交付" if meta.is_zh else "Delivered")
    )

    if count >= 6:
        best_pair: tuple[int, int] | None = None
        best_err = float("inf")
        t1_goal = x_left + main_span * 0.31
        t2_goal = x_left + main_span * 0.66
        for s1 in range(1, count - 2):
            b1 = (xs[s1 - 1] + xs[s1]) * 0.5
            if b1 - x_left < min_band_width:
                continue
            for s2 in range(s1 + 1, count):
                b2 = (xs[s2 - 1] + xs[s2]) * 0.5
                if b2 - b1 < min_band_width or tail_boundary - b2 < min_band_width:
                    continue
                err = abs(b1 - t1_goal) + abs(b2 - t2_goal)
                if err < best_err:
                    best_err = err
                    best_pair = (s1, s2)
        if best_pair is not None:
            s1, s2 = best_pair
            b1_end = (xs[s1 - 1] + xs[s1]) * 0.5
            b2_end = (xs[s2 - 1] + xs[s2]) * 0.5
            t1 = "基线与初始验证" if meta.is_zh else "Baseline & bring-up"
            t2 = "并行分支探索与突破" if meta.is_zh else "Parallel branch breakthroughs"
            has_late_synthesis = any(len(stop.parent_ids) >= 2 for stop in stops[s2:])
            t3 = (
                ("多分支合流收敛" if meta.is_zh else "Multi-branch synthesis")
                if has_late_synthesis
                else ("深度迭代收敛" if meta.is_zh else "Deep iterative convergence")
            )
            return [
                (x_left, b1_end, t1, BAND_BLUE_A),
                (b1_end, b2_end, t2, BAND_BLUE_B),
                (b2_end, tail_boundary, t3, BAND_BLUE_A),
                (tail_boundary, x_right, tail_title, BAND_MINT),
            ]

    if count >= 3:
        best_split: int | None = None
        best_err = float("inf")
        mid_goal = x_left + main_span * 0.46
        for split in range(1, count):
            b_mid = (xs[split - 1] + xs[split]) * 0.5
            if b_mid - x_left < min_band_width or tail_boundary - b_mid < min_band_width:
                continue
            err = abs(b_mid - mid_goal)
            if err < best_err:
                best_err = err
                best_split = split
        if best_split is not None:
            b1_end = (xs[best_split - 1] + xs[best_split]) * 0.5
            t1 = "基线与早期突破" if meta.is_zh else "Baseline & early breakthroughs"
            has_synthesis = any(len(stop.parent_ids) >= 2 for stop in stops[best_split:])
            t2 = (
                ("分支演进与多路合流" if meta.is_zh else "Branch breakthroughs & synthesis")
                if has_synthesis
                else ("核心机制突破" if meta.is_zh else "Core mechanism breakthroughs")
            )
            return [
                (x_left, b1_end, t1, BAND_BLUE_A),
                (b1_end, tail_boundary, t2, BAND_BLUE_B),
                (tail_boundary, x_right, tail_title, BAND_MINT),
            ]

    main_title = (
        ("基线与初始验证" if meta.is_zh else "Baseline & bring-up")
        if count <= 2
        else ("端到端演进突破" if meta.is_zh else "End-to-end optimization breakthroughs")
    )
    return [
        (x_left, tail_boundary, main_title, BAND_BLUE_A),
        (tail_boundary, x_right, tail_title, BAND_MINT),
    ]


# ---------------------------------------------------------------------------
# Exact renderer-space 2D non-crossing callout placement solvers
# ---------------------------------------------------------------------------


def place_milestone_callouts(
    axis: Axes,
    renderer: RendererBase,
    xs: Sequence[float],
    ys: Sequence[float],
    stops: Sequence[MilestoneStop],
    scale: ChartScale,
    *,
    tail_end: Point2D | None = None,
    reserved_boxes: Sequence[Bbox] = (),
    is_zh: bool = False,
    include_node_id: bool = False,
) -> None:
    """Attach non-overlapping, curve-normal-fanned two-tier callout cards to `stops`.

    Uses frosted rounded cards and attaches a crisp leader connector whenever a card shifts
    laterally or further than immediate adjacency (`hypot(dx, dy) > 27`), guaranteeing zero
    box overlaps, zero crossed leader lines, and strict containment inside `axes_bbox`.
    """
    from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - axes_bbox.height * 0.115
    safe_bottom = axes_bbox.y0 + axes_bbox.height * 0.035

    node_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys))
    ]
    curve_segments: list[Segment2D] = [
        (node_pixels[i], node_pixels[i + 1]) for i in range(len(node_pixels) - 1)
    ]
    if tail_end is not None and node_pixels:
        tx, ty = axis.transData.transform(tail_end)
        curve_segments.append((node_pixels[-1], (float(tx), float(ty))))

    placed_boxes: list[Bbox] = list(reserved_boxes)
    placed_leaders: list[Segment2D] = []
    ref_lines_y: list[float] = []
    if scale.baseline_y is not None:
        ref_lines_y.append(float(axis.transData.transform((xs[0], scale.baseline_y))[1]))

    def build_milestone_ab(
        x: float,
        y: float,
        badge: str,
        label: str,
        dx: float,
        dy: float,
        align_x: float,
        *,
        is_peak: bool,
    ) -> tuple[AnnotationBbox, tuple[float, float] | None]:
        ha_mode = "left" if align_x < 0.3 else ("right" if align_x > 0.7 else "center")
        packer = VPacker(
            children=[
                TextArea(
                    badge,
                    textprops={
                        "fontsize": 10.6 if is_peak else 10.2,
                        "fontweight": FONT_SEMIBOLD,
                        "color": ROADMAP_BLUE if is_peak else ROADMAP_TEAL,
                        "ha": ha_mode,
                    },
                ),
                TextArea(
                    label,
                    textprops={
                        "fontsize": 8.5,
                        "color": INK_SLATE,
                        "ha": ha_mode,
                        "multialignment": ha_mode,
                    },
                ),
            ],
            align=ha_mode,
            pad=0,
            sep=2.0,
        )
        needs_leader = abs(dx) >= 8.0 or abs(dy) > 27.0
        rel_pos: tuple[float, float] | None = None
        arrow_cfg = None
        if needs_leader:
            rel_x = 0.88 if dx < -8 else (0.12 if dx > 8 else align_x)
            rel_y = 0.08 if dy > 0 else 0.92
            rel_pos = (rel_x, rel_y)
            arrow_cfg = {
                "arrowstyle": "-",
                "color": LEADER_GRAY,
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 5,
                "relpos": rel_pos,
            }
        ab = AnnotationBbox(
            packer,
            (x, y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(align_x, 0.0 if dy > 0 else 1.0),
            frameon=True,
            bboxprops={
                "boxstyle": "round,pad=0.22,rounding_size=0.35",
                "facecolor": "#f5f8ff" if is_peak else PAPER_BG,
                "edgecolor": "#bfdbfe" if is_peak else "#dde6f3",
                "linewidth": 0.95 if is_peak else 0.65,
                "alpha": 0.94,
            },
            arrowprops=arrow_cfg,
            zorder=6.4 if is_peak else 6.0,
        )
        return ab, rel_pos

    y_span = max(max(ys) - min(ys), 1e-6)
    for idx, (x, y, stop) in enumerate(zip(xs, ys, stops)):
        is_peak = idx == len(stops) - 1 and len(stops) > 1
        badge = format_stop_badge(stop, scale, is_zh=is_zh)
        if include_node_id:
            merge_note = ("（合流）" if is_zh else " (merge) ") if len(stop.parent_ids) >= 2 else " "
            prefix = f"#{stop.exploration_id}{merge_note}"
            raw_one_line = " ".join(stop.label.splitlines())
            merged_text = (
                raw_one_line
                if raw_one_line.startswith(f"#{stop.exploration_id}")
                else f"{prefix}{raw_one_line}"
            )
            callout_label = shorten_item_label(merged_text, max_units=13.6)
        else:
            callout_label = stop.label

        pt_px = node_pixels[idx]
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)

        if include_node_id and len(ys) > 1 and ys[1] > ys[0]:
            # Anchor `#0` in the open pocket below `(x0, y0)` when early time stops cluster upward.
            prefer_above = idx % 2 == 1
        else:
            prefer_above = idx % 2 == 0
        if 0 < idx < len(ys) - 1:
            prev_dy = y - ys[idx - 1]
            next_dy = ys[idx + 1] - y
            if prev_dy > 0 and next_dy <= prev_dy * 0.18:
                prefer_above = True
            elif next_dy > prev_dy + y_span * 0.16:
                prefer_above = False

        candidates = build_milestone_offset_candidates(
            prefer_above=prefer_above,
            x_frac=x_frac,
            dense_mode=include_node_id,
        )

        best_choice: tuple[float, float, float] | None = None
        best_bbox: Bbox | None = None
        best_leader: Segment2D | None = None
        best_cost = float("inf")

        for dx, dy, align_x in candidates:
            probe_ab, rel_pos = build_milestone_ab(
                x, y, badge, callout_label, dx, dy, align_x, is_peak=is_peak
            )
            axis.add_artist(probe_ab)
            probe_ab.update_positions(renderer)
            raw_bbox = probe_ab.patch.get_window_extent(renderer)
            padded_bbox = raw_bbox.expanded(1.06, 1.12)
            leader_seg: Segment2D | None = None
            if rel_pos is not None:
                anchor_px = (
                    float(raw_bbox.x0 + rel_pos[0] * raw_bbox.width),
                    float(raw_bbox.y0 + rel_pos[1] * raw_bbox.height),
                )
                leader_seg = (pt_px, anchor_px)

            dist = math.hypot(dx * 0.85, dy)
            side_pen = 0.0 if (dy > 0) == prefer_above else 42.0
            cost = score_callout_candidate(
                raw_bbox,
                padded_bbox,
                pt_px=pt_px,
                leader_seg=leader_seg,
                placed_boxes=placed_boxes,
                placed_leaders=placed_leaders,
                curve_segments=curve_segments,
                node_pixels=node_pixels,
                reference_lines_y=() if stop.is_baseline else ref_lines_y,
                reference_line_penalty=160.0,
                axes_bbox=axes_bbox,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                distance_penalty=dist * 0.14 + side_pen + abs(dx) * 0.05,
            )
            probe_ab.remove()
            if cost < best_cost:
                best_cost = cost
                best_choice = (dx, dy, align_x)
                best_bbox = padded_bbox
                best_leader = leader_seg
                if cost < 12.0:
                    break

        if best_choice is not None and best_bbox is not None:
            final_ab, _ = build_milestone_ab(
                x, y, badge, callout_label, *best_choice, is_peak=is_peak
            )
            axis.add_artist(final_ab)
            placed_boxes.append(best_bbox)
            if best_leader is not None:
                placed_leaders.append(best_leader)


def place_search_callouts(
    axis: Axes,
    renderer: RendererBase,
    frontier_steps: Sequence[FrontierJump],
    step_xs: Sequence[float],
    step_ys: Sequence[float],
    scale: ChartScale,
    *,
    baseline_y: float | None,
    safe_bottom_px: float | None = None,
    reserved_boxes: Sequence[Bbox] = (),
) -> None:
    """Attach non-overlapping, non-crossing leader-line callouts to frontier jumps in `*-search.png`."""
    from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

    non_baseline = [step for step in frontier_steps if not step.is_baseline]
    if not non_baseline:
        return

    pool = list(non_baseline[:-1]) if len(non_baseline) > 1 else list(non_baseline)
    if len(pool) > MAX_SEARCH_CALLOUTS:
        ranked = sorted(pool, key=lambda s: (s.gain_delta, s.x), reverse=True)[:MAX_SEARCH_CALLOUTS]
        selected = sorted(ranked, key=lambda s: s.x)
    else:
        selected = pool

    if not selected:
        return

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 8.0
    safe_bottom = (
        safe_bottom_px
        if safe_bottom_px is not None
        else axes_bbox.y0 + axes_bbox.height * 0.06
    )

    ring_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((step.x, step.y)) for step in frontier_steps)
    ]

    # Build exact orthogonal step-function segments (`where="post"`) in display pixel space.
    curve_segments: list[Segment2D] = []
    for idx in range(len(step_xs) - 1):
        p0 = tuple(axis.transData.transform((step_xs[idx], step_ys[idx])))
        p_mid = tuple(axis.transData.transform((step_xs[idx + 1], step_ys[idx])))
        p1 = tuple(axis.transData.transform((step_xs[idx + 1], step_ys[idx + 1])))
        curve_segments.append(((float(p0[0]), float(p0[1])), (float(p_mid[0]), float(p_mid[1]))))
        if abs(p1[1] - p_mid[1]) > 0.5:
            curve_segments.append(
                ((float(p_mid[0]), float(p_mid[1])), (float(p1[0]), float(p1[1])))
            )

    placed_boxes: list[Bbox] = list(reserved_boxes)
    placed_leaders: list[Segment2D] = []
    ref_lines_y: list[float] = []
    if baseline_y is not None and step_xs:
        ref_lines_y.append(float(axis.transData.transform((step_xs[0], baseline_y))[1]))

    def build_search_ab(
        step: FrontierJump,
        badge: str,
        dx: float,
        dy: float,
        align_x: float,
    ) -> tuple[AnnotationBbox, tuple[float, float]]:
        align_mode = "right" if align_x > 0.65 else "left"
        packer = VPacker(
            children=[
                TextArea(
                    badge,
                    textprops={
                        "fontsize": 10.0,
                        "fontweight": FONT_SEMIBOLD,
                        "color": FRONTIER_INDIGO,
                        "ha": align_mode,
                    },
                ),
                TextArea(
                    step.label,
                    textprops={
                        "fontsize": 8.4,
                        "color": INK_SLATE,
                        "ha": align_mode,
                    },
                ),
            ],
            align=align_mode,
            pad=0,
            sep=1.6,
        )
        rel_x = 0.94 if align_x > 0.65 else (0.06 if align_x < 0.08 else align_x)
        rel_y = 0.12 if dy > 0 else 0.88
        ab = AnnotationBbox(
            packer,
            (step.x, step.y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(align_x, 0.0 if dy > 0 else 1.0),
            frameon=True,
            bboxprops={
                "boxstyle": "round,pad=0.20,rounding_size=0.32",
                "facecolor": PAPER_BG,
                "edgecolor": "#e2e8f0",
                "linewidth": 0.65,
                "alpha": 0.94,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": LEADER_GRAY,
                "lw": 0.95,
                "shrinkA": 0,
                "shrinkB": 5,
                "relpos": (rel_x, rel_y),
            },
            zorder=6.2,
        )
        return ab, (rel_x, rel_y)

    for order_idx, step in enumerate(selected):
        base_badge = scale.badge_text(step.raw_value)
        badge = (
            f"{base_badge} · {format_compact_duration(step.node_duration_seconds)}"
            if step.node_duration_seconds is not None and step.node_duration_seconds > 0
            else base_badge
        )
        px_raw = axis.transData.transform((step.x, step.y))
        pt_px = (float(px_raw[0]), float(px_raw[1]))
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)
        y_frac = (pt_px[1] - safe_bottom) / max(1.0, safe_top - safe_bottom)

        candidates = build_search_offset_candidates(
            order_idx=order_idx,
            x_frac=x_frac,
            y_frac=y_frac,
        )

        best_choice: tuple[float, float, float] | None = None
        best_bbox: Bbox | None = None
        best_leader: Segment2D | None = None
        best_cost = float("inf")

        for dx, dy, align_x in candidates:
            probe_ab, rel_pos = build_search_ab(step, badge, dx, dy, align_x)
            axis.add_artist(probe_ab)
            probe_ab.update_positions(renderer)
            raw_bbox = probe_ab.patch.get_window_extent(renderer)
            padded_bbox = raw_bbox.expanded(1.06, 1.12)
            anchor_px = (
                float(raw_bbox.x0 + rel_pos[0] * raw_bbox.width),
                float(raw_bbox.y0 + rel_pos[1] * raw_bbox.height),
            )
            leader_seg: Segment2D = (pt_px, anchor_px)
            dist = math.hypot(dx, dy)
            cost = score_callout_candidate(
                raw_bbox,
                padded_bbox,
                pt_px=pt_px,
                leader_seg=leader_seg,
                placed_boxes=placed_boxes,
                placed_leaders=placed_leaders,
                curve_segments=curve_segments,
                node_pixels=ring_pixels,
                reference_lines_y=ref_lines_y,
                reference_line_penalty=4200.0,
                axes_bbox=axes_bbox,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                distance_penalty=dist * 0.15,
            )
            probe_ab.remove()
            if cost < best_cost:
                best_cost = cost
                best_choice = (dx, dy, align_x)
                best_bbox = padded_bbox
                best_leader = leader_seg
                if cost < 13.0:
                    break

        # Skip only if every candidate still incurs a severe hard-wall or direct-overlap collision.
        if best_choice is not None and best_bbox is not None and best_cost < 25000.0:
            final_ab, _ = build_search_ab(step, badge, *best_choice)
            axis.add_artist(final_ab)
            placed_boxes.append(best_bbox)
            if best_leader is not None:
                placed_leaders.append(best_leader)


def build_milestone_offset_candidates(
    *,
    prefer_above: bool,
    x_frac: float,
    dense_mode: bool,
) -> list[tuple[float, float, float]]:
    """Build `(dx, dy, align_x)` candidates fanning along vertical and curve-normal directions."""
    signs = (1.0, -1.0) if prefer_above else (-1.0, 1.0)
    near_left = x_frac < 0.14
    near_right = x_frac > 0.84

    out: list[tuple[float, float, float]] = []
    for mag in (20.0, 34.0, 48.0, 66.0, 86.0, 108.0):
        for s in signs:
            if near_left:
                out.append((6.0, s * mag, 0.12))
                out.append((26.0, s * mag, 0.06))
                out.append((0.0, s * mag, 0.35))
            elif near_right:
                out.append((-6.0, s * mag, 0.88))
                out.append((-28.0, s * mag, 0.92))
                out.append((0.0, s * mag, 0.5))
            else:
                out.append((0.0, s * mag, 0.5))
                normal_dx = -26.0 if s > 0 else 26.0
                out.append((normal_dx, s * mag, 0.5))
                if dense_mode or mag >= 34.0:
                    wide_dx = -52.0 if s > 0 else 52.0
                    out.append((wide_dx, s * mag, 0.88 if wide_dx < 0 else 0.12))
                    alt_dx = 28.0 if s > 0 else -28.0
                    out.append((alt_dx, s * mag, 0.5))
    return out


def build_search_offset_candidates(
    *,
    order_idx: int,
    x_frac: float,
    y_frac: float,
) -> list[tuple[float, float, float]]:
    """Build edge-aware, alternating `(dx, dy, align_x)` leader candidates for search callouts."""
    left_edge_pocket = [
        (-4.0, 36.0, 0.22),
        (-12.0, 56.0, 0.16),
        (0.0, 74.0, 0.20),
        (16.0, 30.0, 0.04),
    ]
    upper_left = [
        (-22.0, 26.0, 1.0),
        (-36.0, 44.0, 1.0),
        (-18.0, 60.0, 0.85),
        (-54.0, 64.0, 1.0),
        (-42.0, 84.0, 1.0),
        (-68.0, 34.0, 1.0),
    ]
    lower_right = [
        (28.0, -6.0, 0.0),
        (24.0, -20.0, 0.0),
        (48.0, -8.0, 0.0),
        (32.0, -34.0, 0.0),
        (38.0, -52.0, 0.0),
        (20.0, -58.0, 0.0),
        (56.0, -28.0, 0.0),
        (48.0, -70.0, 0.0),
    ]
    upper_right = [
        (20.0, 28.0, 0.0),
        (34.0, 48.0, 0.0),
        (16.0, 68.0, 0.0),
        (52.0, 36.0, 0.0),
    ]
    lower_left = [
        (-24.0, -26.0, 1.0),
        (-40.0, -46.0, 1.0),
    ]

    if x_frac < 0.22:
        if y_frac < 0.28:
            return [*left_edge_pocket, *lower_right, *upper_right, *upper_left]
        return [*lower_right, *left_edge_pocket, *upper_right, *upper_left]
    if x_frac > 0.80:
        return [*upper_left, *lower_left, *lower_right, *upper_right]
    if order_idx % 2 == 0:
        return [*upper_left, *lower_right, *upper_right, *lower_left]
    return [*lower_right, *upper_left, *upper_right, *lower_left]


def score_callout_candidate(
    raw_bbox: Bbox,
    padded_bbox: Bbox,
    *,
    pt_px: Point2D,
    leader_seg: Segment2D | None,
    placed_boxes: Sequence[Bbox],
    placed_leaders: Sequence[Segment2D],
    curve_segments: Sequence[Segment2D],
    node_pixels: Sequence[Point2D],
    reference_lines_y: Sequence[float],
    reference_line_penalty: float = 1200.0,
    axes_bbox: Bbox,
    safe_top: float,
    safe_bottom: float,
    distance_penalty: float,
) -> float:
    """Evaluate exact 2D geometric cost for a candidate callout box and its leader segment."""
    cost = distance_penalty
    margin_x = 9.0

    # 1. Hard plot-frame wall so callouts never spill into Y-axis labels, headers, or X-ticks.
    if raw_bbox.x0 < axes_bbox.x0 + margin_x:
        cost += 120000.0 + (axes_bbox.x0 + margin_x - raw_bbox.x0) * 200.0
    if raw_bbox.x1 > axes_bbox.x1 - margin_x:
        cost += 120000.0 + (raw_bbox.x1 - (axes_bbox.x1 - margin_x)) * 200.0
    if raw_bbox.y1 > safe_top:
        cost += 110000.0 + (raw_bbox.y1 - safe_top) * 180.0
    if raw_bbox.y0 < safe_bottom:
        cost += 110000.0 + (safe_bottom - raw_bbox.y0) * 180.0

    # 2. Box-to-box overlap against prior callouts and reserved labels (strictly outranks curve touch).
    for prior in placed_boxes:
        if padded_bbox.overlaps(prior):
            ix = max(0.0, min(padded_bbox.x1, prior.x1) - max(padded_bbox.x0, prior.x0))
            iy = max(0.0, min(padded_bbox.y1, prior.y1) - max(padded_bbox.y0, prior.y0))
            cost += 65000.0 + ix * iy * 12.0

    # 3. Leader-to-leader crossing & leader-to-box slicing.
    if leader_seg is not None:
        for prior_seg in placed_leaders:
            if segments_intersect(leader_seg[0], leader_seg[1], prior_seg[0], prior_seg[1]):
                cost += 34000.0
        for prior_box in placed_boxes:
            if segment_intersects_bbox(leader_seg[0], leader_seg[1], prior_box, pad=2.0):
                cost += 28000.0
    for prior_seg in placed_leaders:
        if segment_intersects_bbox(prior_seg[0], prior_seg[1], raw_bbox, pad=2.0):
            cost += 28000.0

    # 4. Trajectory segment & marker clearance (bounded so multi-segment clusters never beat text overlap).
    seg_box_hit = False
    seg_leader_hit = False
    for seg_a, seg_b in curve_segments:
        if not seg_box_hit and segment_intersects_bbox(seg_a, seg_b, raw_bbox, pad=13.5):
            seg_box_hit = True
        if (
            not seg_leader_hit
            and leader_seg is not None
            and math.hypot(seg_a[0] - pt_px[0], seg_a[1] - pt_px[1]) > 5.0
            and math.hypot(seg_b[0] - pt_px[0], seg_b[1] - pt_px[1]) > 5.0
            and segments_intersect(leader_seg[0], leader_seg[1], seg_a, seg_b)
        ):
            seg_leader_hit = True
    if seg_box_hit:
        cost += 3200.0
    if seg_leader_hit:
        cost += 2200.0

    node_hits = sum(
        1
        for nx, ny in node_pixels
        if (raw_bbox.x0 - 13.5) <= nx <= (raw_bbox.x1 + 13.5)
        and (raw_bbox.y0 - 13.5) <= ny <= (raw_bbox.y1 + 13.5)
    )
    if node_hits:
        cost += min(12000.0, node_hits * 6500.0)

    # 5. Keep callout cards from sitting directly across the horizontal `#0` baseline line.
    for ref_y in reference_lines_y:
        if (raw_bbox.y0 - 3.0) <= ref_y <= (raw_bbox.y1 + 3.0):
            cost += reference_line_penalty

    return cost


def segments_intersect(a0: Point2D, a1: Point2D, b0: Point2D, b1: Point2D) -> bool:
    """Return True when finite 2D segments `(a0, a1)` and `(b0, b1)` cross (excluding shared tips)."""
    if (
        max(a0[0], a1[0]) < min(b0[0], b1[0])
        or max(b0[0], b1[0]) < min(a0[0], a1[0])
        or max(a0[1], a1[1]) < min(b0[1], b1[1])
        or max(b0[1], b1[1]) < min(a0[1], a1[1])
    ):
        return False
    for pa in (a0, a1):
        for pb in (b0, b1):
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 2.5:
                return False

    def cross(o: Point2D, p: Point2D, q: Point2D) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = cross(a0, a1, b0)
    d2 = cross(a0, a1, b1)
    d3 = cross(b0, b1, a0)
    d4 = cross(b0, b1, a1)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def segment_intersects_bbox(p0: Point2D, p1: Point2D, bbox: Bbox, *, pad: float = 0.0) -> bool:
    """Return True when 2D segment `(p0, p1)` enters or crosses `bbox` expanded by `pad` pixels."""
    x0 = float(bbox.x0) - pad
    y0 = float(bbox.y0) - pad
    x1 = float(bbox.x1) + pad
    y1 = float(bbox.y1) + pad
    if (
        (p0[0] < x0 and p1[0] < x0)
        or (p0[0] > x1 and p1[0] > x1)
        or (p0[1] < y0 and p1[1] < y0)
        or (p0[1] > y1 and p1[1] > y1)
    ):
        return False
    if (x0 <= p0[0] <= x1 and y0 <= p0[1] <= y1) or (x0 <= p1[0] <= x1 and y0 <= p1[1] <= y1):
        return True
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    for idx in range(4):
        if segments_intersect(p0, p1, corners[idx], corners[(idx + 1) % 4]):
            return True
    return False


# ---------------------------------------------------------------------------
# Coordinate resolvers and publication text/tick formatters
# ---------------------------------------------------------------------------


def has_meaningful_time_axis(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> bool:
    """Return True when non-baseline observations carry positive session elapsed timestamps."""
    candidate_times = [
        row.measured_at_seconds
        for row in observations
        if row.exploration_id != BASELINE_ID and row.measured_at_seconds is not None
    ]
    if not candidate_times:
        return False
    if max(candidate_times) > 0.0:
        return True
    return (meta.active_seconds or 0.0) > 0.0 and len(set(candidate_times)) > 1


def observation_completion_key(row: Observation) -> tuple[int, float, int, int, int]:
    """Sort key ordering evaluations strictly by true completion sequence rather than proposal ID."""
    stage_rank = row.stage if row.stage is not None else 10**6
    if row.exploration_id == BASELINE_ID:
        return (-2, row.measured_at_seconds or 0.0, 0, row.index, stage_rank)
    if row.reused_from is not None and row.measured_at_seconds is None:
        return (-1, 0.0, 0, row.index, stage_rank)
    if row.measured_at_seconds is not None or row.evaluation_step is not None:
        return (
            0,
            row.measured_at_seconds if row.measured_at_seconds is not None else float("inf"),
            row.evaluation_step if row.evaluation_step is not None else 10**9,
            row.index,
            stage_rank,
        )
    return (1, float("inf"), 10**9, row.index, stage_rank)


def entry_completion_key(entry: NodeResourceEntry) -> tuple[int, float, int, int, int]:
    """Order `NodeResourceEntry` events by true completion order matching `observation_completion_key`."""
    stage_rank = entry.stage if entry.stage is not None else 10**6
    if entry.exploration_id == BASELINE_ID:
        return (-2, entry.measured_at_seconds or 0.0, 0, entry.index, stage_rank)
    if entry.reused_from is not None and entry.measured_at_seconds is None:
        return (-1, 0.0, 0, entry.index, stage_rank)
    if entry.measured_at_seconds is not None or entry.evaluation_step is not None:
        return (
            0,
            entry.measured_at_seconds if entry.measured_at_seconds is not None else float("inf"),
            entry.evaluation_step if entry.evaluation_step is not None else 10**9,
            entry.index,
            stage_rank,
        )
    return (1, float("inf"), 10**9, entry.index, stage_rank)


def resolve_continuous_event_ledger(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[dict[tuple[str, int | None], float], float, float, float, str, str]:
    """Resolve `(raw_by_event, base_raw, end_raw, divisor, unit_suffix, axis_label)` for continuous axes."""
    placed_map: dict[tuple[str, int | None], NodeResourceEntry] = {}
    unplaced_entries: list[NodeResourceEntry] = []
    for entry in meta.resource_ledger:
        if entry.placed:
            placed_map[(entry.exploration_id, entry.stage)] = entry
        else:
            unplaced_entries.append(entry)

    for row in sorted(observations, key=observation_completion_key):
        key = (row.exploration_id, row.stage)
        if key not in placed_map:
            placed_map[key] = NodeResourceEntry(
                exploration_id=row.exploration_id,
                index=row.index,
                stage=row.stage,
                placed=True,
                measured_at_seconds=row.measured_at_seconds,
                evaluation_step=row.evaluation_step,
                node_duration_seconds=row.node_duration_seconds,
                reused_from=row.reused_from,
                compute_unit_seconds=row.experiment_unit_seconds or 0,
            )

    ordered_entries = sorted(placed_map.values(), key=entry_completion_key)
    sec_by_key: dict[tuple[str, int | None], float] = {}
    running_sec = 0.0
    for entry in ordered_entries:
        key = (entry.exploration_id, entry.stage)
        if entry.measured_at_seconds is not None:
            sec = max(0.0, float(entry.measured_at_seconds))
            if entry.exploration_id != BASELINE_ID:
                sec = max(running_sec, sec)
            running_sec = max(running_sec, sec)
        elif entry.exploration_id == BASELINE_ID or entry.reused_from is not None:
            sec = 0.0
        else:
            running_sec += max(float(entry.node_duration_seconds or 0), 1.0)
            sec = running_sec
        sec_by_key[key] = sec

    max_sec = max([*sec_by_key.values(), meta.active_seconds or 0.0, 0.0])

    if x_axis == "time":
        raw_by_key = sec_by_key
        base_raw = 0.0
        if baseline is not None and baseline.source.exploration_id == BASELINE_ID:
            base_raw = raw_by_key.get(
                (BASELINE_ID, baseline.source.stage),
                baseline.source.measured_at_seconds or 0.0,
            )
        end_raw = max([*raw_by_key.values(), base_raw, meta.active_seconds or 0.0])
    else:

        def direct_value(item: NodeResourceEntry) -> float:
            if x_axis == "cost":
                return max(0.0, float(item.cost_usd))
            if x_axis == "calls":
                return max(0.0, float(item.turns))
            if x_axis == "tokens":
                return max(0.0, float(item.tokens))
            return max(0.0, float(item.compute_unit_seconds))

        meta_total = {
            "cost": max(0.0, float(meta.total_cost_usd)),
            "calls": max(0.0, float(meta.total_turns)),
            "tokens": max(0.0, float(meta.total_tokens)),
            "compute": max(0.0, float(meta.experiment_unit_seconds)),
        }[x_axis]
        all_direct = sum(direct_value(e) for e in ordered_entries) + sum(
            direct_value(e) for e in unplaced_entries
        )
        session_total = max(meta_total, all_direct)
        overhead = max(0.0, session_total - all_direct)

        raw_by_key = {}
        cum_direct = 0.0
        prev_val = 0.0
        total_count = max(1, len(ordered_entries))
        non_base_count = max(1, sum(1 for e in ordered_entries if e.exploration_id != BASELINE_ID))
        seen_non_base = 0
        for pos, entry in enumerate(ordered_entries):
            key = (entry.exploration_id, entry.stage)
            d_val = direct_value(entry)
            cum_direct += d_val
            is_zero_baseline = (
                entry.exploration_id == BASELINE_ID
                and d_val <= 0.0
                and (entry.reused_from is not None or (entry.measured_at_seconds or 0.0) <= 0.0)
            )
            if is_zero_baseline:
                val = 0.0
            else:
                if entry.exploration_id != BASELINE_ID:
                    seen_non_base += 1
                if max_sec > 0.0:
                    frac = min(1.0, sec_by_key[key] / max_sec)
                elif entry.exploration_id == BASELINE_ID:
                    frac = (pos + 1) / total_count if len(ordered_entries) == 1 else 0.0
                else:
                    frac = seen_non_base / non_base_count
                val = max(prev_val, cum_direct + overhead * frac)
            prev_val = max(prev_val, val)
            raw_by_key[key] = val

        base_raw = 0.0
        if baseline is not None and baseline.source.exploration_id == BASELINE_ID:
            base_raw = raw_by_key.get((BASELINE_ID, baseline.source.stage), 0.0)
        end_raw = max(prev_val, base_raw, session_total)

    unit_suffix, divisor, axis_label = choose_continuous_axis_scale(
        x_axis,
        end_raw,
        is_zh=meta.is_zh,
    )
    return raw_by_key, base_raw, end_raw, divisor, unit_suffix, axis_label


def resolve_search_coordinates(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[dict[int, float], float, float, str, str]:
    """Map every `Observation` to its `time`, `step`, `cost`, `calls`, `tokens`, or `compute` X coordinate."""
    if x_axis in CONTINUOUS_X_AXES:
        raw_by_key, base_raw, end_raw, divisor, unit_suffix, axis_label = (
            resolve_continuous_event_ledger(
                observations,
                baseline,
                meta,
                x_axis=x_axis,
            )
        )
        x_by_row = {
            id(row): raw_by_key.get((row.exploration_id, row.stage), 0.0) / divisor
            for row in observations
        }
        base_x = base_raw / divisor
        end_x = max(max(x_by_row.values(), default=0.0), base_x, end_raw / divisor)
        return x_by_row, base_x, end_x, axis_label, unit_suffix

    ordered = sorted(observations, key=observation_completion_key)
    has_completion_metadata = any(
        row.evaluation_step is not None
        or row.measured_at_seconds is not None
        or row.stage is not None
        for row in observations
    )
    step_by_event: dict[tuple[str, int | None], float] = {}
    next_step = 1
    for row in ordered:
        event_key = (row.exploration_id, row.stage)
        if event_key in step_by_event:
            continue
        if row.exploration_id == BASELINE_ID:
            step_by_event[event_key] = 0.0
        elif has_completion_metadata:
            if row.evaluation_step is not None and row.evaluation_step >= next_step:
                step_val = float(row.evaluation_step)
                next_step = row.evaluation_step + 1
            elif row.reused_from is not None and row.measured_at_seconds is None:
                step_val = 0.0
            else:
                step_val = float(next_step)
                next_step += 1
            step_by_event[event_key] = step_val
        else:
            step_by_event[event_key] = float(row.index)

    x_by_row = {id(row): step_by_event[(row.exploration_id, row.stage)] for row in observations}
    base_x = (
        0.0
        if baseline is None or baseline.source.exploration_id == BASELINE_ID
        else x_by_row.get(id(baseline.source), float(baseline.source.index))
    )
    max_step = max(
        max(x_by_row.values(), default=1.0),
        base_x,
        1.0 if has_completion_metadata else float(max(meta.total_explorations - 1, 1)),
    )
    axis_label = (
        "实验评测步数（按完成顺序）"
        if meta.is_zh
        else "Evaluation step (in completion order)"
    )
    return x_by_row, base_x, max_step, axis_label, ""


def resolve_milestone_coordinates(
    stops: Sequence[MilestoneStop],
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[list[float], float, str, str]:
    """Resolve `(stop_xs, end_x, axis_label, unit_suffix)` along `stops` for any `ResolvedXAxis`."""
    if x_axis == "step":
        xs = [float(idx) for idx in range(len(stops))]
        end_x = float(max(0, len(stops) - 1))
        label = (
            "演进里程碑步序（按实测突破达成顺序）"
            if meta.is_zh
            else "Milestone step (in breakthrough completion order)"
        )
        return xs, end_x, label, ""

    raw_by_key, _, end_raw, divisor, unit_suffix, axis_label = resolve_continuous_event_ledger(
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    xs = []
    running = 0.0
    for stop in stops:
        raw_val = raw_by_key.get((stop.exploration_id, None))
        if raw_val is None and x_axis == "time" and stop.measured_at_seconds is not None:
            raw_val = float(stop.measured_at_seconds)
        scaled = (raw_val / divisor) if raw_val is not None else running
        running = max(running, scaled)
        xs.append(running)
    end_x = max(running, end_raw / divisor)
    return xs, end_x, axis_label, unit_suffix


def resolve_milestone_seconds(stops: Sequence[MilestoneStop]) -> list[float]:
    """Resolve monotonically non-decreasing active-runtime seconds along `stops`."""
    out: list[float] = []
    running = 0.0
    for stop in stops:
        if stop.measured_at_seconds is not None:
            sec = max(running, float(stop.measured_at_seconds))
        elif stop.is_baseline or stop.reused_from:
            sec = running
        else:
            sec = running + float(max(stop.node_duration_seconds or 0, 1))
        running = sec
        out.append(sec)
    return out


def choose_time_axis_scale(max_seconds: float, *, is_zh: bool) -> tuple[str, float, str]:
    """Select `(unit_suffix, divisor, axis_label)` (`s`, `m`, or `h`) for `max_seconds`."""
    if max_seconds < 120.0:
        return ("s", 1.0, "会话累计活跃耗时（秒）" if is_zh else "Active runtime (s)")
    if max_seconds < 7200.0:
        return ("m", 60.0, "会话累计活跃耗时（分钟）" if is_zh else "Active runtime (min)")
    return ("h", 3600.0, "会话累计活跃耗时（小时）" if is_zh else "Active runtime (h)")


def choose_continuous_axis_scale(
    x_axis: ResolvedXAxis,
    max_raw: float,
    *,
    is_zh: bool,
) -> tuple[str, float, str]:
    """Select `(unit_suffix, divisor, axis_label)` for any continuous `ResolvedXAxis`."""
    if x_axis == "time":
        return choose_time_axis_scale(max(max_raw, 1.0), is_zh=is_zh)
    if x_axis == "compute":
        if max_raw < 120.0:
            return (
                "s",
                1.0,
                "累计实验算力耗时（秒）" if is_zh else "Cumulative experiment compute (s)",
            )
        if max_raw < 7200.0:
            return (
                "m",
                60.0,
                "累计实验算力耗时（分钟）" if is_zh else "Cumulative experiment compute (min)",
            )
        return (
            "h",
            3600.0,
            "累计实验算力耗时（小时）" if is_zh else "Cumulative experiment compute (h)",
        )
    if x_axis == "cost":
        return (
            "$",
            1.0,
            "累计估算模型费用（USD）" if is_zh else "Cumulative estimated cost (USD)",
        )
    if x_axis == "calls":
        return (
            "",
            1.0,
            "累计模型与工具调用轮次" if is_zh else "Cumulative tool & LLM calls",
        )
    if max_raw >= 1_000_000_000.0:
        return ("B", 1_000_000_000.0, "累计模型 Token 消耗" if is_zh else "Cumulative LLM tokens")
    if max_raw >= 1_000_000.0:
        return ("M", 1_000_000.0, "累计模型 Token 消耗" if is_zh else "Cumulative LLM tokens")
    if max_raw >= 1_000.0:
        return ("K", 1_000.0, "累计模型 Token 消耗" if is_zh else "Cumulative LLM tokens")
    return ("", 1.0, "累计模型 Token 消耗" if is_zh else "Cumulative LLM tokens")


def format_time_tick(value: float, unit_suffix: str) -> str:
    """Format an X-axis runtime tick (`0m`, `15m`, `1.5h`, `30s`) without negative zero."""
    if abs(value) < 1e-6:
        return f"0{unit_suffix}"
    if value < 0:
        return ""
    if abs(value - round(value)) < 1e-4:
        return f"{round(value)}{unit_suffix}"
    return f"{value:.1f}".rstrip("0").rstrip(".") + unit_suffix


def format_continuous_axis_tick(
    x_axis: ResolvedXAxis,
    value: float,
    unit_suffix: str,
    *,
    max_value: float = 0.0,
) -> str:
    """Format one X-axis tick label on `time`, `cost`, `calls`, `tokens`, or `compute`."""
    if x_axis in ("time", "compute"):
        return format_time_tick(value, unit_suffix)
    if value < -1e-7:
        return ""
    if x_axis == "cost":
        if abs(value) < 1e-7:
            return "$0"
        if max_value < 0.1:
            if abs(value * 100 - round(value * 100)) < 1e-3:
                return f"${value:.2f}"
            return f"${value:.3f}".rstrip("0").rstrip(".")
        if max_value < 10.0:
            if abs(value - round(value)) < 1e-4:
                return f"${round(value)}"
            if abs(value * 10 - round(value * 10)) < 1e-3:
                return f"${value:.1f}"
            return f"${value:.2f}"
        if max_value < 100.0:
            if abs(value - round(value)) < 1e-4:
                return f"${round(value)}"
            return f"${value:.1f}".rstrip("0").rstrip(".")
        if value >= 10_000.0:
            return f"${value / 1000.0:.1f}".rstrip("0").rstrip(".") + "K"
        if abs(value - round(value)) < 1e-3:
            return f"${round(value):,}"
        return f"${value:,.1f}".rstrip("0").rstrip(".")
    if x_axis == "calls":
        if abs(value) < 1e-6:
            return "0"
        if abs(value - round(value)) > 1e-3:
            return ""
        count = round(value)
        if count >= 10_000:
            return f"{count / 1000.0:.1f}".rstrip("0").rstrip(".") + "K"
        return f"{count:,}"
    if abs(value) < 1e-6:
        return "0"
    if abs(value - round(value)) < 1e-4:
        return f"{round(value)}{unit_suffix}"
    return f"{value:.2f}".rstrip("0").rstrip(".") + unit_suffix


def format_compact_usd(amount: float) -> str:
    """Format cumulative USD totals cleanly (`$0.00`, `$0.08`, `$12.40`, `$179.45`, `$1,240`)."""
    if amount <= 0.0:
        return "$0.00"
    if amount < 0.01:
        return f"${amount:.4f}"
    if amount < 1000.0:
        return f"${amount:,.2f}"
    return f"${amount:,.0f}"


def format_compact_token_total(tokens: float) -> str:
    """Format cumulative token totals cleanly (`0`, `850`, `42.5K`, `436.2M`, `1.24B`)."""
    n = max(0, round(tokens))
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B".replace(".00B", "B")
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M".replace(".0M", "M")
    if n >= 1_000:
        return f"{n / 1_000:.1f}K".replace(".0K", "K")
    return str(n)


def format_continuous_axis_endpoints(
    x_axis: ResolvedXAxis,
    end_scaled: float,
    unit_suffix: str,
    *,
    is_zh: bool,
) -> tuple[str, str]:
    """Format `(left_label, right_label)` for compact TUI vector X-axes."""
    if x_axis in ("time", "compute"):
        divisor = {"s": 1.0, "m": 60.0, "h": 3600.0}.get(unit_suffix, 1.0)
        end_secs = max(0, round(end_scaled * divisor))
        right_lbl = format_compact_duration(end_secs) if end_secs > 0 else f"0{unit_suffix or 's'}"
        return (f"0{unit_suffix or 's'}", right_lbl)
    if x_axis == "cost":
        return ("$0", format_compact_usd(end_scaled))
    if x_axis == "calls":
        count = max(0, round(end_scaled))
        suffix = " 次" if is_zh else " calls"
        return ("0", f"{count:,}{suffix}")
    divisor = {"B": 1_000_000_000.0, "M": 1_000_000.0, "K": 1_000.0}.get(unit_suffix, 1.0)
    raw_toks = end_scaled * divisor
    tok_unit = " Token" if is_zh else " tok"
    return ("0", f"{format_compact_token_total(raw_toks)}{tok_unit}")


def format_milestone_step_tick(
    stop: MilestoneStop,
    *,
    show_time: bool,
    is_zh: bool,
) -> str:
    """Format a step-mode milestone tick (`#27 (merge)\\n@1.8h` or `#5\\n@12m`)."""
    merge_tag = ("（合流）" if is_zh else " (merge)") if len(stop.parent_ids) >= 2 else ""
    head = f"#{stop.exploration_id}{merge_tag}"
    if not show_time:
        return head
    if stop.reused_from and not stop.is_baseline:
        sub = "复用" if is_zh else "ref"
        return f"{head}\n{sub}"
    if stop.measured_at_seconds is not None:
        stamp = format_compact_duration(round(stop.measured_at_seconds))
        return f"{head}\n@{stamp}"
    return head


def format_stop_badge(stop: MilestoneStop, scale: ChartScale, *, is_zh: bool) -> str:
    """Format milestone callout Tier-1 badge combining metric gain and per-node duration."""
    base = scale.badge_text(stop.raw_value)
    if stop.node_duration_seconds is not None and stop.node_duration_seconds > 0:
        return f"{base} · {format_compact_duration(stop.node_duration_seconds)}"
    if stop.reused_from and not stop.is_baseline:
        return f"{base} · {'复用' if is_zh else 'ref'}"
    return base


def best_valid_candidate(
    observations: Sequence[Observation],
    direction: str,
) -> Observation | None:
    """Return the best non-baseline valid observation along `direction`, if any."""
    valid_candidates = [
        row
        for row in observations
        if row.measurement.status == "valid"
        and row.measurement.value is not None
        and row.exploration_id != BASELINE_ID
    ]
    if not valid_candidates:
        return None
    return (
        max(valid_candidates, key=lambda r: r.measurement.value or 0.0)
        if direction == "higher"
        else min(valid_candidates, key=lambda r: r.measurement.value or 0.0)
    )


def format_chart_headline(meta: ChartSessionMeta, fallback_title: str, *, kind: str) -> str:
    """Format the top-left bold title for `milestones` or `search` charts."""
    if meta.metric:
        prefix = f"{meta.condition} · {meta.metric}" if meta.condition else meta.metric
        if kind == "milestones":
            return f"{prefix} 端到端优化演进" if meta.is_zh else f"{prefix} optimization milestones"
        return (
            f"{prefix} 全局探索轨迹与最优前沿"
            if meta.is_zh
            else f"{prefix} autonomous search trajectory"
        )
    return fallback_title


def format_chart_subtitle(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    direction: str,
) -> str:
    """Format raw baseline -> best grounding summary under the chart headline."""
    unit_suffix = f" {meta.unit}" if meta.unit else ""
    best_row = best_valid_candidate(observations, direction)

    parts: list[str] = []
    if baseline is not None:
        base_str = f"{format_compact_number(baseline.value)}{unit_suffix}"
        parts.append(f"基线 #0: {base_str}" if meta.is_zh else f"Baseline #0: {base_str}")
    else:
        parts.append("未测量基线 #0" if meta.is_zh else "No measured baseline #0")

    if best_row is not None and best_row.measurement.value is not None:
        best_val = best_row.measurement.value
        best_str = f"{format_compact_number(best_val)}{unit_suffix}"
        gain_tags: list[str] = []
        if (mult := speedup_multiplier(best_row.measurement, baseline)) is not None:
            gain_tags.append(format_multiplier(mult))
        if (pct := improvement_percent(best_row.measurement, baseline)) is not None:
            gain_tags.append(format_improvement_percent(pct))
        tag_str = f" ({', '.join(gain_tags)})" if gain_tags else ""
        parts.append(
            f"当前最优 #{best_row.exploration_id}: {best_str}{tag_str}"
            if meta.is_zh
            else f"Best #{best_row.exploration_id}: {best_str}{tag_str}"
        )
    return "   →   ".join(parts)


def format_hero_gain_pill(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    direction: str,
) -> str | None:
    """Format the top-right hero KPI badge (`峰值提升 3.42× · +242%`) when a positive gain exists."""
    best_row = best_valid_candidate(observations, direction)
    if best_row is None or baseline is None:
        return None
    mult = speedup_multiplier(best_row.measurement, baseline)
    pct = improvement_percent(best_row.measurement, baseline)
    if mult is not None and mult > 1.0005:
        pct_part = f" · {format_improvement_percent(pct)}" if pct is not None else ""
        return (
            f"峰值提升 {format_multiplier(mult)}{pct_part}"
            if meta.is_zh
            else f"Peak {format_multiplier(mult)}{pct_part}"
        )
    if pct is not None and pct > 0.05:
        return (
            f"最优提升 {format_improvement_percent(pct)}"
            if meta.is_zh
            else f"Peak {format_improvement_percent(pct)}"
        )
    return None


def shorten_item_label(
    text: str,
    *,
    max_units: float = 11.8,
    max_lines: int = 2,
) -> str:
    """Format an exploration title into 1-2 balanced lines using visual CJK/ASCII display widths."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if visual_text_units(cleaned) <= max_units:
        return cleaned
    if max_lines <= 1:
        return clip_by_visual_units(cleaned, max_units)

    target = min(max_units, max(4.0, visual_text_units(cleaned) * 0.5))
    separators = ("：", ":", "、", "与", "及", "+", " ", "-", "/")
    best_split: int | None = None
    best_dist = float("inf")
    acc = 0.0
    for idx, ch in enumerate(cleaned):
        acc += char_visual_units(ch)
        if 2 <= idx < len(cleaned) - 2 and ch in separators and acc <= max_units + 0.6:
            dist = abs(acc - target)
            if dist < best_dist:
                best_dist = dist
                best_split = idx + (0 if ch in ("与", "及", "+") else 1)

    if best_split is None:
        total_units = visual_text_units(cleaned)
        split_budget = min(max_units, total_units * 0.54) if total_units <= max_units * 1.85 else max_units
        acc = 0.0
        best_split = len(cleaned)
        for idx, ch in enumerate(cleaned):
            if acc + char_visual_units(ch) > split_budget:
                best_split = max(1, idx)
                break
            acc += char_visual_units(ch)

    first = cleaned[:best_split].rstrip(" 、：:,-—")
    second = cleaned[best_split:].lstrip(" 、：:,-—")
    if visual_text_units(second) > max_units:
        second = clip_by_visual_units(second, max_units)
    return f"{first}\n{second}" if second else first


def char_visual_units(ch: str) -> float:
    """Return approximate visual width in CJK-character units."""
    if ord(ch) > 0x2E7F:
        return 1.0
    if ch in " ilIjtfr.,:;!|'()-/":
        return 0.34
    if "A" <= ch <= "Z":
        return 0.58
    return 0.49


def visual_text_units(text: str) -> float:
    """Return approximate total visual width of `text` in CJK-character units."""
    return sum(char_visual_units(ch) for ch in text)


def clip_by_visual_units(text: str, max_units: float) -> str:
    """Clip `text` cleanly with an ellipsis so its visual width fits within `max_units`."""
    budget = max(1.5, max_units - 0.65)
    acc = 0.0
    out: list[str] = []
    for ch in text:
        w = char_visual_units(ch)
        if acc + w > budget:
            break
        out.append(ch)
        acc += w
    clipped = "".join(out)
    # Prefer breaking at a nearby space or hyphen on Latin phrases rather than mid-syllable.
    last_space = max(clipped.rfind(" "), clipped.rfind("-"))
    if last_space >= max(4, len(clipped) - 5) and clipped[last_space] == " ":
        clipped = clipped[:last_space]
    return clipped.rstrip(" 、：:,-—") + "…"


def choose_multiplier_tick_step(y_span: float, *, target_ticks: int = 6) -> float:
    """Choose a clean `MultipleLocator` step (`0.1`, `0.2`, `0.25`, `0.5`, `1`, `2`, `5`) hitting `1×`."""
    raw = max(0.05, y_span / max(3, target_ticks))
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        if step >= raw * 0.85:
            return step
    return 50.0


def format_axis_multiplier(value: float) -> str:
    """Format Y-axis tick multipliers (`1×`, `1.5×`, `2×`)."""
    if abs(value) < 1e-9:
        return "0×"
    if abs(value - round(value)) < 1e-6:
        return f"{round(value)}×"
    return f"{value:.2f}".rstrip("0").rstrip(".") + "×"


def format_compact_number(value: float) -> str:
    """Format raw metric values cleanly without scientific-notation noise."""
    abs_val = abs(value)
    if abs_val >= 1000:
        return f"{value:,.0f}"
    if abs_val >= 100:
        return f"{value:.1f}"
    if abs_val >= 10:
        return f"{value:.2f}"
    return f"{value:.4g}"


def infer_fallback_meta(title: str, observations: Sequence[Observation]) -> ChartSessionMeta:
    """Build fallback `ChartSessionMeta` when chart entry points are called without `meta`."""
    parts = [part.strip() for part in title.split("·")]
    condition = parts[0] if len(parts) >= 2 else ""
    metric = ""
    unit = ""
    if len(parts) >= 2:
        m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", parts[1])
        if m:
            metric, unit = m.group(1).strip(), m.group(2).strip()
        else:
            metric = parts[1]
    is_zh = contains_cjk(title) or any(contains_cjk(obs.item_name) for obs in observations)
    return ChartSessionMeta(
        condition=condition,
        metric=metric,
        unit=unit,
        is_zh=is_zh,
        total_explorations=len({obs.exploration_id for obs in observations}),
    )
