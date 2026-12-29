# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Series extraction, Y-axis dimension scales, and continuous X-axis coordinates for progress charts.

Owns `ChartScale` across physical raw values (`"raw"`), `#0`-normalized percentage gains
(`"gain_pct"`), and `#0`-normalized improvement multiples (`"multiple"`), plus deterministic series
reduction (`select_milestone_chain`, `compute_search_frontier`, `resolve_milestone_coordinates`,
`resolve_search_coordinates`) consumed by `chart_models.py`, `progress_charts.py`, and `ProgressChartsView`.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.utils.math_text import contains_cjk

from . import (
    BASELINE_ID,
    MeasuredBaseline,
    Observation,
)
from .activity_lanes import SessionActivityTimeline, extract_session_activity_timeline

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from forersi.agent_runtimes.usage.summary import SessionUsageSummary
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

type ChartXAxis = Literal["auto", "time", "step", "cost", "calls", "tokens", "compute"]
type ResolvedXAxis = Literal["time", "step", "cost", "calls", "tokens", "compute"]
type ChartYMode = Literal["raw", "gain_pct", "multiple"]

CONTINUOUS_X_AXES: tuple[ResolvedXAxis, ...] = ("time", "cost", "calls", "tokens", "compute")
CHART_Y_MODES: tuple[ChartYMode, ...] = ("raw", "gain_pct", "multiple")

__all__ = [
    "CHART_Y_MODES",
    "CONTINUOUS_X_AXES",
    "FONT_SEMIBOLD",
    "INK_DARK",
    "INK_MUTED",
    "INK_SLATE",
    "PAPER_BG",
    "VALID_DOT",
    "ChartPalette",
    "ChartScale",
    "ChartSessionMeta",
    "ChartXAxis",
    "ChartYMode",
    "FrontierJump",
    "MilestoneStop",
    "NodeResourceEntry",
    "ResolvedXAxis",
    "axis_chart_palette",
    "build_chart_scale",
    "build_chart_session_meta",
    "build_resource_ledger",
    "chart_palette",
    "choose_continuous_axis_scale",
    "clip_by_visual_units",
    "compute_search_frontier",
    "explain_unsupported_y_mode",
    "format_compact_number",
    "format_mathtext_scientific",
    "format_plain_axis_number",
    "has_meaningful_time_axis",
    "humanize_identifier",
    "infer_fallback_meta",
    "localize_metric_identifier",
    "resolve_effective_y_mode",
    "resolve_milestone_coordinates",
    "resolve_search_coordinates",
    "select_milestone_chain",
    "supported_chart_y_modes",
    "visual_text_units",
]

PAPER_BG = "#ffffff"
INK_DARK = "#0f172a"
INK_SLATE = "#1e293b"
INK_MUTED = "#64748b"
VALID_DOT = "#94a3b8"
FONT_SEMIBOLD = 600

_KNOWN_UPPER_TOKENS: frozenset[str] = frozenset(
    {
        "ai",
        "api",
        "cpu",
        "dqi",
        "fps",
        "gb",
        "gpu",
        "id",
        "io",
        "kb",
        "kv",
        "llm",
        "mb",
        "mla",
        "mlp",
        "moe",
        "ms",
        "p50",
        "p90",
        "p95",
        "p99",
        "qps",
        "ram",
        "rl",
        "rps",
        "rsi",
        "sota",
        "sql",
        "tpot",
        "tps",
        "ttft",
        "usd",
        "vram",
    }
)

_ZH_METRIC_STEMS: dict[str, str] = {
    "output_token_throughput": "输出吞吐量",
    "total_token_throughput": "总吞吐量",
    "input_token_throughput": "输入吞吐量",
    "request_throughput": "请求吞吐量",
    "e2e_latency": "端到端延迟",
    "spec_accept_length": "投机平均接受步长",
    "accept_length": "投机平均接受步长",
    "spec_accept_rate": "投机接受率",
    "accept_rate": "投机接受率",
    "circuit_depth": "线路深度",
    "two_qubit_depth": "双比特门深度",
    "two_qubit_gates": "双比特门数",
    "gate_count": "总门数",
    "cx_count": "CNOT 门数",
    "cnot_count": "CNOT 门数",
    "log_rmse": "对数均方根误差",
    "wall_time": "运行耗时",
    "ttft": "首字延迟 TTFT",
    "itl": "逐字延迟 ITL",
    "tpot": "每词耗时 TPOT",
    "interactivity": "交互速度",
    "rmse": "均方根误差 RMSE",
    "mae": "平均绝对误差 MAE",
    "fidelity": "保真度",
    "runtime": "运行耗时",
    "latency": "延迟",
    "throughput": "吞吐量",
    "speedup": "加速比",
    "accuracy": "准确率",
    "score": "得分",
}

_ZH_STAT_MODIFIERS: dict[str, str] = {
    "mean": "平均",
    "avg": "平均",
    "median": "中位",
    "p50": "中位",
    "min": "最小",
    "max": "最大",
    "total": "总",
    "overall": "综合",
    "peak": "峰值",
    "cv": "交叉验证",
    "holdout": "留出集",
}

_ZH_METRIC_WORDS: dict[str, str] = {
    **{k: v for k, v in _ZH_METRIC_STEMS.items() if "_" not in k and " " not in v},
    **_ZH_STAT_MODIFIERS,
    "output": "输出",
    "input": "输入",
    "token": "Token",
    "tokens": "Token",
    "request": "请求",
    "requests": "请求",
    "time": "耗时",
    "cost": "开销",
    "error": "误差",
    "loss": "损失",
    "depth": "深度",
    "gates": "门数",
    "gate": "门",
    "memory": "内存",
    "vram": "显存",
    "rate": "比率",
    "ratio": "比例",
    "count": "数量",
}


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class ChartPalette:
    """Cohesive light-paper (publication/light TUI) and soft-slate (dark TUI) chart palette."""

    is_dark: bool = False
    canvas_bg: str = "#ffffff"
    ink_dark: str = "#0f172a"
    ink_slate: str = "#1e293b"
    ink_body: str = "#334155"
    ink_secondary: str = "#475569"
    ink_muted: str = "#64748b"
    ink_faint: str = "#94a3b8"
    spine: str = "#64748b"
    divider_spine: str = "#cbd5e1"
    grid: str = "#eaecf0"
    curve_blue: str = "#1668dc"
    curve_glow: str = "#38bdf8"
    peak_ring_cyan: str = "#0ea5e9"
    baseline_coral: str = "#e05263"
    positive_green: str = "#16a34a"
    ref_indigo: str = "#6366f1"
    ref_text: str = "#4f46e5"
    rail_bg: str = "#f1f5f9"
    rail_alt_bg: str = "#e9eff6"
    pause_pill_bg: str = "#f8fafc"
    lease_pill_bg: str = "#f0fdfa"
    lease_pill_text: str = "#0f766e"
    coordinating: str = "#334155"
    intervention_text: str = "#c2410c"


_LIGHT_CHART_PALETTE = ChartPalette()
_DARK_CHART_PALETTE = ChartPalette(
    is_dark=True,
    canvas_bg="#131922",
    ink_dark="#f1f5f9",
    ink_slate="#e2e8f0",
    ink_body="#cbd5e1",
    ink_secondary="#94a3b8",
    ink_muted="#94a3b8",
    ink_faint="#64748b",
    spine="#475569",
    divider_spine="#334155",
    grid="#222d3d",
    curve_blue="#38bdf8",
    curve_glow="#0ea5e9",
    ref_indigo="#818cf8",
    ref_text="#a5b4fc",
    rail_bg="#1a2230",
    rail_alt_bg="#202a3a",
    pause_pill_bg="#1e293b",
    lease_pill_bg="#132f33",
    lease_pill_text="#5eead4",
    coordinating="#64748b",
    intervention_text="#fb923c",
)


def chart_palette(dark_theme: bool = False) -> ChartPalette:
    """Return the soft dark TUI palette when `dark_theme` is `True`, else light publication palette."""
    return _DARK_CHART_PALETTE if dark_theme else _LIGHT_CHART_PALETTE


def axis_chart_palette(axis: Axes) -> ChartPalette:
    """Infer active `ChartPalette` directly from `axis`'s configured canvas background."""
    from matplotlib import colors as mcolors

    r, g, b = mcolors.to_rgb(axis.get_facecolor())
    return (
        _DARK_CHART_PALETTE
        if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.5
        else _LIGHT_CHART_PALETTE
    )


@dataclass(frozen=True, slots=True)
class ChartSessionMeta:
    """Session-level metadata enriching chart titles, cumulative axes, and reference lines."""

    condition: str = ""
    metric: str = ""
    unit: str = ""
    is_zh: bool = False
    dark_theme: bool = False
    total_explorations: int = 0
    total_turns: int = 0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    experiment_unit_seconds: int = 0
    active_seconds: float | None = None
    baseline_name: str = ""
    reference_lines: tuple[tuple[str, float], ...] = ()
    resource_ledger: tuple[NodeResourceEntry, ...] = ()
    activity_timeline: SessionActivityTimeline | None = None


@dataclass(frozen=True, slots=True)
class ChartScale:
    """Single-owner Y-axis coordinate transformer, tick formatter, and badge formatter.

    Owns all coordinate math across `raw` (physical values), `gain_pct` (percentage improvement vs
    `#0`, `#0 = 0%`, upward = better), and `multiple` (improvement ratio vs `#0`, `#0 = 1.00×`,
    `v / v0` for `higher` and `v0 / v` for positive `lower`, upward = better).
    """

    direction: str
    unit: str
    y_label: str
    y_mode: ChartYMode = "raw"
    baseline_raw: float | None = None
    baseline_y: float | None = None

    @property
    def plot_direction(self) -> str:
        """Return visual improvement direction on Y (`'higher'` means upward is better)."""
        return "higher" if self.y_mode in ("gain_pct", "multiple") else self.direction

    def transform(self, raw_value: float | None) -> float | None:
        """Map a physical `raw_value` into active Y coordinates, or `None` when undefined."""
        if raw_value is None or not math.isfinite(raw_value):
            return None
        val = float(raw_value)
        if self.y_mode == "raw":
            return val
        if (
            self.baseline_raw is None
            or not math.isfinite(self.baseline_raw)
            or self.baseline_raw <= 0.0
        ):
            return None
        if self.y_mode == "gain_pct":
            delta = (
                (val - self.baseline_raw)
                if self.direction == "higher"
                else (self.baseline_raw - val)
            )
            return (delta / self.baseline_raw) * 100.0
        if self.direction == "lower":
            if val <= 0.0:
                return None
            return self.baseline_raw / val
        if val < 0.0:
            return None
        return val / self.baseline_raw

    def format_tick(self, y_value: float) -> str:
        """Format one major Y-axis tick label in the active `y_mode` dimension."""
        if not math.isfinite(y_value):
            return ""
        if self.y_mode == "gain_pct":
            if abs(y_value) < 1e-9:
                return "0%"
            if abs(y_value - round(y_value)) < 1e-5:
                return f"{round(y_value):+,d}%"
            return f"{y_value:+,.2f}".rstrip("0").rstrip(".") + "%"
        if self.y_mode == "multiple":
            if abs(y_value) < 1e-9:
                return "0×"
            if abs(y_value) >= 10.0 and abs(y_value - round(y_value)) < 1e-5:
                return f"{round(y_value):,}×"
            if abs(y_value * 10.0 - round(y_value * 10.0)) < 1e-4:
                return f"{y_value:.1f}×"
            return f"{y_value:.2f}".rstrip("0").rstrip(".") + "×"
        return format_plain_axis_number(y_value)

    def badge_text(self, raw_value: float, *, mathtext: bool = True) -> str:
        """Format a point, reference-line, or milestone badge from physical `raw_value`."""
        mapped = self.transform(raw_value)
        if mapped is None:
            return self.raw_badge_text(raw_value, mathtext=mathtext)
        if self.y_mode == "gain_pct":
            if abs(mapped) < 0.005:
                return "0%"
            if abs(mapped) >= 100.0:
                return f"{mapped:+,.0f}%"
            if abs(mapped) >= 10.0:
                return f"{mapped:+.1f}%"
            return f"{mapped:+.2f}".rstrip("0").rstrip(".") + "%"
        if self.y_mode == "multiple":
            if mapped >= 100.0:
                return f"{mapped:,.0f}×"
            if mapped >= 10.0:
                return f"{mapped:.1f}×"
            return f"{mapped:.2f}×"
        return self.raw_badge_text(mapped, mathtext=mathtext)

    def raw_badge_text(self, raw_value: float, *, mathtext: bool = True) -> str:
        """Format physical `raw_value` cleanly without relative `%` or `×` conversion."""
        if mathtext and (abs(raw_value) >= 1_000_000 or (0.0 < abs(raw_value) < 1e-3)):
            return format_mathtext_scientific(raw_value, max_decimals=2)
        return format_compact_number(raw_value)


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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
# Public Y-mode validation, scale builders, and series reduction entry points
# ---------------------------------------------------------------------------


def supported_chart_y_modes(
    direction: str,
    baseline: MeasuredBaseline | None,
    observations: Sequence[Observation] = (),
) -> tuple[ChartYMode, ...]:
    """Return mathematically valid `ChartYMode`s for `(direction, baseline, observations)`.

    `gain_pct` and `multiple` require a strictly positive finite `#0` baseline (`v0 > 0`) so
    negative RL rewards, log-likelihoods, or zero baselines never divide by zero or flip signs.
    `multiple` additionally requires `v > 0` on `lower` series (`v0 / v`) and `v >= 0` on `higher`
    series (`v / v0`) across numeric `valid` and `reference` observations.
    """
    if baseline is None or not math.isfinite(baseline.value) or baseline.value <= 0.0:
        return ("raw",)
    numeric_values = [
        float(obs.measurement.value)
        for obs in observations
        if obs.measurement.status in ("valid", "reference") and obs.measurement.value is not None
    ]
    if any(not math.isfinite(val) for val in numeric_values):
        return ("raw",)
    can_multiple = (
        all(val > 0.0 for val in numeric_values)
        if direction == "lower"
        else all(val >= 0.0 for val in numeric_values)
    )
    return ("raw", "gain_pct", "multiple") if can_multiple else ("raw", "gain_pct")


def resolve_effective_y_mode(
    requested: ChartYMode,
    direction: str,
    baseline: MeasuredBaseline | None,
    observations: Sequence[Observation] = (),
) -> ChartYMode:
    """Return `requested` when mathematically supported on this series, else fall back cleanly."""
    supported = supported_chart_y_modes(direction, baseline, observations)
    if requested in supported:
        return requested
    if requested == "multiple" and "gain_pct" in supported:
        return "gain_pct"
    return "raw"


def explain_unsupported_y_mode(
    direction: str,
    baseline: MeasuredBaseline | None,
    observations: Sequence[Observation] = (),
    *,
    is_zh: bool,
) -> str:
    """Return a concise natural explanation when `gain_pct` or `multiple` is unavailable, else `''`."""
    supported = supported_chart_y_modes(direction, baseline, observations)
    if len(supported) == len(CHART_Y_MODES):
        return ""
    if baseline is None or not math.isfinite(baseline.value):
        return "待 #0 测出后可切换 % / ×" if is_zh else "% / × available once #0 lands"
    if baseline.value == 0.0:
        return "#0 基线为 0，仅支持原始值" if is_zh else "#0 baseline is 0 (raw only)"
    if baseline.value < 0.0:
        return "#0 基线为负值，仅支持原始值" if is_zh else "#0 baseline < 0 (raw only)"
    return "含非正测量值，倍数 × 已禁用" if is_zh else "Non-positive values disable Multiple ×"


def build_chart_scale(
    direction: str,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    y_mode: ChartYMode = "raw",
    observations: Sequence[Observation] = (),
) -> ChartScale:
    """Construct `ChartScale` for `y_mode` with unambiguous directional Y-axis labeling.

    Called by `progress_charts._render_chart_pair` and `ProgressChartsView`. Pure constructor with
    automatic safe fallback to `'raw'` if `y_mode` is unsupported on `(direction, baseline)`.
    """
    effective_mode = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    raw_metric = meta.metric or ("指标" if meta.is_zh else "Metric")
    metric_name = localize_metric_identifier(raw_metric, is_zh=meta.is_zh)
    base_raw = (
        float(baseline.value) if (baseline is not None and math.isfinite(baseline.value)) else None
    )

    if effective_mode == "gain_pct":
        is_pct_unit = meta.unit.strip() == "%"
        if direction == "lower":
            y_label = "较 #0 改善降幅 (%)" if meta.is_zh else "Reduction vs #0 (%)"
        elif is_pct_unit:
            y_label = "较 #0 相对提升 (%)" if meta.is_zh else "Rel. Gain vs #0 (%)"
        else:
            y_label = "较 #0 提升 (%)" if meta.is_zh else "Gain vs #0 (%)"
        return ChartScale(
            direction=direction,
            unit=meta.unit,
            y_label=y_label,
            y_mode="gain_pct",
            baseline_raw=base_raw,
            baseline_y=0.0 if (base_raw is not None and base_raw > 0.0) else None,
        )

    if effective_mode == "multiple":
        if direction == "lower":
            y_label = "较 #0 改善倍数 (#0/当前)" if meta.is_zh else "Multiple vs #0 (#0/val)"
        else:
            y_label = "较 #0 倍数 (×)" if meta.is_zh else "Multiple vs #0 (×)"
        return ChartScale(
            direction=direction,
            unit=meta.unit,
            y_label=y_label,
            y_mode="multiple",
            baseline_raw=base_raw,
            baseline_y=1.0 if (base_raw is not None and base_raw > 0.0) else None,
        )

    show_unit = bool(meta.unit and meta.unit.lower() not in ("ratio", "score", "count"))
    unit_part = f" ({meta.unit})" if show_unit else ""
    return ChartScale(
        direction=direction,
        unit=meta.unit,
        y_label=f"{metric_name}{unit_part}",
        y_mode="raw",
        baseline_raw=base_raw,
        baseline_y=base_raw,
    )


def build_chart_session_meta(
    *,
    condition: str,
    metric: str,
    unit: str,
    is_zh: bool,
    items: Sequence[ExplorationItem] = (),
    usage: SessionUsageSummary | None = None,
    baseline_name: str = "",
    reference_lines: Sequence[tuple[str, float]] = (),
    include_stage_history: bool = True,
    session_directory: Path | None = None,
    outer_session_directory: Path | None = None,
    dark_theme: bool = False,
) -> ChartSessionMeta:
    """Construct `ChartSessionMeta` populated with session-wide telemetry, ledger, and activity lanes.

    Called by `reporting.task_report.render_comparisons` and `ProgressChartsView` to build an
    immutable session metadata snapshot before rendering Matplotlib series.
    """
    exp_units = (
        (usage.experiment_unit_seconds or usage.experiment_seconds)
        if usage is not None
        else sum(
            it.total_experiment_unit_seconds() for it in items if it.total_experiment_seconds() > 0
        )
    )
    active_sec = usage.active_seconds if usage is not None else None
    timeline = (
        extract_session_activity_timeline(
            session_directory,
            items=items,
            usage=usage,
            active_seconds=active_sec,
            outer_session_directory=outer_session_directory,
            is_zh=is_zh,
        )
        if session_directory is not None
        else None
    )
    resolved_active = (
        max(active_sec or 0.0, timeline.end_seconds)
        if (timeline is not None and timeline.end_seconds > 0.0)
        else active_sec
    )
    return ChartSessionMeta(
        condition=condition,
        metric=metric,
        unit=unit,
        is_zh=is_zh,
        dark_theme=dark_theme,
        total_explorations=len(items),
        total_turns=usage.total.turns if usage is not None else 0,
        total_cost_usd=usage.total.cost_usd if usage is not None else 0.0,
        total_tokens=usage.total.total_tokens if usage is not None else 0,
        experiment_unit_seconds=exp_units,
        active_seconds=resolved_active,
        baseline_name=baseline_name,
        reference_lines=tuple((str(lbl), float(val)) for lbl, val in reference_lines),
        resource_ledger=build_resource_ledger(
            items,
            usage,
            include_stage_history=include_stage_history,
        ),
        activity_timeline=timeline if (timeline is not None and timeline.has_lanes) else None,
    )


def infer_fallback_meta(title: str, observations: Sequence[Observation]) -> ChartSessionMeta:
    """Build fallback `ChartSessionMeta` when chart entry points are called without `meta`."""
    parts = [part.strip() for part in title.split("·")]
    condition = parts[0] if len(parts) >= 2 else ""
    metric = ""
    unit = ""
    if len(parts) >= 2:
        match = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", parts[1])
        if match:
            metric, unit = match.group(1).strip(), match.group(2).strip()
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


def has_meaningful_time_axis(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> bool:
    """Return True when the session carries positive active runtime, activity lanes, or node timestamps."""
    _ = baseline
    if meta.activity_timeline is not None and meta.activity_timeline.has_lanes:
        return True
    if (meta.active_seconds or 0.0) > 0.0:
        return True
    candidate_times = [
        row.measured_at_seconds
        for row in observations
        if row.exploration_id != BASELINE_ID and row.measured_at_seconds is not None
    ]
    return bool(candidate_times) and max(candidate_times) > 0.0


def select_milestone_chain(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
) -> list[MilestoneStop]:
    """Extract a clean, monotonically non-regressing milestone sequence mapped via `scale`."""
    _ = baseline_index
    valid = sorted(
        (
            row
            for row in observations
            if row.stage is None
            and row.measurement.status == "valid"
            and row.measurement.value is not None
            and math.isfinite(row.measurement.value)
            and row.exploration_id != BASELINE_ID
        ),
        key=_completion_order_key,
    )
    stops: list[MilestoneStop] = []
    current_best_raw: float | None = None

    if baseline is not None and math.isfinite(baseline.value):
        mapped_base = scale.transform(baseline.value)
        if mapped_base is not None:
            base_title = meta.baseline_name or (
                baseline.source.item_name if baseline.source.exploration_id == BASELINE_ID else ""
            )
            if not base_title:
                base_title = "初始基线" if meta.is_zh else "Baseline"
            clean_base_title = " ".join(base_title.strip().split())
            base_label = (
                clip_by_visual_units(clean_base_title, 16.5)
                if visual_text_units(clean_base_title) > 16.5
                else clean_base_title
            )
            is_root_baseline = baseline.source.exploration_id == BASELINE_ID
            stops.append(
                MilestoneStop(
                    exploration_id=BASELINE_ID,
                    raw_value=float(baseline.value),
                    y=mapped_base,
                    label=base_label,
                    parent_ids=(),
                    is_baseline=True,
                    measured_at_seconds=(
                        baseline.source.measured_at_seconds if is_root_baseline else 0.0
                    ),
                    node_duration_seconds=(
                        baseline.source.node_duration_seconds if is_root_baseline else None
                    ),
                    reused_from=baseline.source.reused_from if is_root_baseline else None,
                )
            )
            current_best_raw = float(baseline.value)

    def is_better(cand_raw: float, ref_raw: float) -> bool:
        if scale.direction == "higher":
            return cand_raw > ref_raw + 1e-9
        return cand_raw < ref_raw - 1e-9

    def is_non_regressing_consolidation(row: Observation, cand_raw: float, ref_raw: float) -> bool:
        if not row.is_mature or len(row.parent_ids) < 2:
            return False
        tol = abs(ref_raw) * 0.002
        if scale.direction == "higher":
            return cand_raw >= ref_raw - tol
        return cand_raw <= ref_raw + tol

    has_mature_gain = any(
        row.is_mature
        and row.measurement.value is not None
        and (current_best_raw is None or is_better(float(row.measurement.value), current_best_raw))
        for row in valid
    )

    flat_streak = 0
    for pos, row in enumerate(valid):
        assert row.measurement.value is not None
        cand_raw = float(row.measurement.value)
        if scale.transform(cand_raw) is None:
            continue
        if current_best_raw is None:
            accept = not has_mature_gain or row.is_mature
        elif is_better(cand_raw, current_best_raw):
            accept = (
                row.is_mature
                or not has_mature_gain
                or all(
                    not is_better(float(later.measurement.value), cand_raw)
                    and not (
                        later.is_mature and abs(float(later.measurement.value) - cand_raw) <= 1e-6
                    )
                    for later in valid[pos + 1 :]
                    if later.measurement.value is not None
                )
            )
            if accept:
                flat_streak = 0
        elif flat_streak < 2 and is_non_regressing_consolidation(row, cand_raw, current_best_raw):
            accept = True
            flat_streak += 1
        else:
            accept = False

        if accept:
            if current_best_raw is None or is_better(cand_raw, current_best_raw):
                current_best_raw = cand_raw
            mapped_best = scale.transform(current_best_raw)
            if mapped_best is None:
                continue
            stops.append(
                MilestoneStop(
                    exploration_id=row.exploration_id,
                    raw_value=cand_raw,
                    y=mapped_best,
                    label=f"节点 #{row.exploration_id}"
                    if meta.is_zh
                    else f"Node #{row.exploration_id}",
                    parent_ids=tuple(row.parent_ids),
                    measured_at_seconds=row.measured_at_seconds,
                    node_duration_seconds=row.node_duration_seconds,
                    reused_from=row.reused_from,
                )
            )

    return stops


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
    """Compute frontier-advancing jumps and `(step_xs, step_ys)` mapped via `scale` for `*-search.png`."""
    by_x: dict[float, list[tuple[float, float, Observation | None]]] = defaultdict(list)
    if baseline is not None and math.isfinite(baseline.value):
        base_y = scale.transform(baseline.value)
        if base_y is not None:
            by_x[baseline_x].append((base_y, float(baseline.value), None))

    for row in sorted(valid_rows, key=_completion_order_key):
        if row.exploration_id == BASELINE_ID or row.measurement.value is None:
            continue
        raw_val = float(row.measurement.value)
        mapped_y = scale.transform(raw_val)
        if mapped_y is not None:
            by_x[x_by_row[id(row)]].append((mapped_y, raw_val, row))

    if not by_x:
        return [], [], []

    _ = direction
    maximize = scale.plot_direction == "higher"
    is_zh_label = bool(scale.y_label and contains_cjk(scale.y_label))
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
        improved = best_y is None or (top_y > best_y + 1e-9 if maximize else top_y < best_y - 1e-9)
        if not improved:
            continue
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
                    label="基线 #0" if is_zh_label else "Baseline #0",
                    is_baseline=True,
                    node_duration_seconds=base_dur,
                )
            )
        else:
            jumps.append(
                FrontierJump(
                    exploration_id=top_row.exploration_id,
                    x=x,
                    raw_value=top_raw,
                    y=top_y,
                    gain_delta=delta,
                    label=f"节点 #{top_row.exploration_id}"
                    if is_zh_label
                    else f"Node #{top_row.exploration_id}",
                    node_duration_seconds=top_row.node_duration_seconds,
                )
            )

    if step_xs and step_xs[-1] < end_x and best_y is not None:
        step_xs.append(end_x)
        step_ys.append(best_y)
    return jumps, step_xs, step_ys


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
        label = "里程碑" if meta.is_zh else "Milestone"
        return xs, end_x, label, ""

    raw_by_key, _, end_raw, divisor, unit_suffix, axis_label = _resolve_continuous_event_ledger(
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
            _resolve_continuous_event_ledger(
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

    ordered = sorted(observations, key=_completion_order_key)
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
    axis_label = "评测步数" if meta.is_zh else "Evaluation Step"
    return x_by_row, base_x, max_step, axis_label, ""


def localize_metric_identifier(raw: str, *, is_zh: bool = False) -> str:
    """Localize `snake_case` benchmark metric names compositionally when `is_zh=True`."""
    stripped = raw.strip()
    if not stripped or not is_zh or contains_cjk(stripped):
        return humanize_identifier(stripped)
    norm = re.sub(r"[\s-]+", "_", stripped.lower()).strip("_")
    for sfx in ("_tok_s", "_tps", "_sec", "_ms", "_s"):
        if norm.endswith(sfx) and len(norm) > len(sfx):
            norm = norm.removesuffix(sfx)
            break
    if exact_stem := _ZH_METRIC_STEMS.get(norm):
        return exact_stem

    tokens = [part for part in norm.split("_") if part and part not in ("ms", "sec")]
    if not tokens:
        return humanize_identifier(stripped)

    modifiers: list[str] = []
    remaining: list[str] = []
    for part in tokens:
        if mod := _ZH_STAT_MODIFIERS.get(part):
            modifiers.append(mod)
        elif re.fullmatch(r"p\d{2,3}", part):
            modifiers.append(part.upper())
        else:
            remaining.append(part)
    rem_key = "_".join(remaining)
    if modifiers and (stem_zh := _ZH_METRIC_STEMS.get(rem_key)):
        return _join_bilingual_tokens([*modifiers, stem_zh])

    mapped: list[str] = []
    translated_any = False
    for part in tokens:
        if zh_w := _ZH_METRIC_WORDS.get(part):
            mapped.append(zh_w)
            translated_any = True
        elif part in _KNOWN_UPPER_TOKENS or re.fullmatch(r"p\d{2,3}", part):
            mapped.append(part.upper())
        else:
            mapped.append(part.capitalize())
    if not translated_any:
        return humanize_identifier(stripped)
    return _join_bilingual_tokens(mapped)


def humanize_identifier(raw: str) -> str:
    """Convert pure lowercase `snake_case` tokens to clean publication Title Case."""
    stripped = raw.strip()
    if (
        not stripped
        or contains_cjk(stripped)
        or "_" not in stripped
        or stripped != stripped.lower()
    ):
        return stripped
    words = [part for part in stripped.split("_") if part]
    if not words:
        return stripped
    return " ".join(
        word.upper() if word in _KNOWN_UPPER_TOKENS else word.capitalize() for word in words
    )


# ---------------------------------------------------------------------------
# Resource ledger, continuous X-axis scaling, and number/width formatters
# ---------------------------------------------------------------------------


def build_resource_ledger(
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary | None,
    *,
    include_stage_history: bool = True,
) -> tuple[NodeResourceEntry, ...]:
    """Build session-wide per-node/per-stage timing and resource entries across `items`."""
    live_elapsed = (
        usage.active_seconds
        if usage is not None and usage.active_seconds is not None and usage.active_seconds > 0
        else None
    )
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

        placed = bool(
            item.measurements
            or item.experiment_result is not None
            or item.measured_at_seconds is not None
            or is_settled
        )
        specs: list[tuple[int | None, bool, float | None, int | None, int | None, int, int]] = []
        if include_stage_history and item.prior_stage_evaluations:
            for stage_rec in item.prior_stage_evaluations:
                comp_u = (
                    stage_rec.duration_seconds * unit_scale if stage_rec.duration_seconds > 0 else 0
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
                    placed,
                    final_meas,
                    item.evaluation_step,
                    latest_dur if latest_dur > 0 else item.node_duration_seconds(live_elapsed),
                    max(1, latest_dur),
                    max(0, latest_u),
                )
            )
        else:
            meas_at = (
                item.measured_at_seconds
                if item.measured_at_seconds is not None
                else (item.completed_at_seconds if is_settled else None)
            )
            comp_u = (
                item.total_experiment_unit_seconds() if item.total_experiment_seconds() > 0 else 0
            )
            specs.append(
                (
                    None,
                    placed,
                    meas_at,
                    item.evaluation_step,
                    item.node_duration_seconds(live_elapsed),
                    1,
                    comp_u,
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
    return tuple(entries)


def choose_continuous_axis_scale(
    x_axis: ResolvedXAxis,
    max_raw: float,
    *,
    is_zh: bool,
) -> tuple[str, float, str]:
    """Select `(unit_suffix, divisor, axis_label)` for any continuous `ResolvedXAxis`."""
    if x_axis in ("time", "compute"):
        stem = (
            ("时间" if is_zh else "Time")
            if x_axis == "time"
            else ("算力耗时" if is_zh else "Compute")
        )
        span = max(max_raw, 1.0) if x_axis == "time" else max_raw
        if span < 120.0:
            return ("s", 1.0, f"{stem} (s)")
        if span < 7200.0:
            return ("m", 60.0, f"{stem} (min)")
        return ("h", 3600.0, f"{stem} (h)")
    if x_axis == "cost":
        return ("$", 1.0, "成本 (USD)" if is_zh else "Cost (USD)")
    if x_axis == "calls":
        return ("", 1.0, "调用次数" if is_zh else "Calls")
    if max_raw >= 1_000_000_000.0:
        return ("B", 1_000_000_000.0, "Tokens (B)")
    if max_raw >= 1_000_000.0:
        return ("M", 1_000_000.0, "Tokens (M)")
    if max_raw >= 1_000.0:
        return ("K", 1_000.0, "Tokens (K)")
    return ("", 1.0, "Tokens")


def visual_text_units(text: str) -> float:
    """Return approximate total visual width of `text` in CJK-character units."""
    return sum(_char_visual_units(ch) for ch in text)


def clip_by_visual_units(text: str, max_units: float) -> str:
    """Clip `text` cleanly with an ellipsis so its visual width fits within `max_units`."""
    budget = max(1.5, max_units - 0.65)
    acc = 0.0
    out: list[str] = []
    for ch in text:
        w = _char_visual_units(ch)
        if acc + w > budget:
            break
        out.append(ch)
        acc += w
    clipped = "".join(out)
    if not contains_cjk(clipped):
        last_space = max(clipped.rfind(" "), clipped.rfind("-"))
        if last_space >= max(4, len(clipped) - 5) and clipped[last_space] == " ":
            clipped = clipped[:last_space]
    return clipped.rstrip(" 、：:,-—") + "…"


def format_mathtext_scientific(value: float, *, max_decimals: int = 2) -> str:
    """Format large (`>= 1e6`) or tiny (`< 1e-3`) values with sans-serif mathtext (`$1.19\\times 10^{12}$`)."""
    if abs(value) < 1e-15:
        return "0"
    exp = math.floor(math.log10(abs(value)))
    mant = value / (10.0**exp)
    if round(abs(mant), max_decimals) >= 10.0:
        mant /= 10.0
        exp += 1
    mant_txt = f"{mant:.{max_decimals}f}".rstrip("0").rstrip(".")
    return f"${mant_txt}\\times 10^{{{exp}}}$"


def format_plain_axis_number(val: float) -> str:
    """Format a clean plain numeric tick without redundant unit suffixes or `1e+13` dumps."""
    if abs(val) < 1e-9:
        return "0"
    if abs(val) >= 1_000_000 or (0.0 < abs(val) < 1e-3):
        return format_mathtext_scientific(val, max_decimals=2)
    if abs(val - round(val)) < 1e-5:
        return f"{round(val):,}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


def format_compact_number(value: float) -> str:
    """Format raw metric values cleanly without 12-digit dumps."""
    if not math.isfinite(value):
        return str(value)
    abs_val = abs(value)
    if abs_val < 1e-15:
        return "0"
    if abs_val >= 1_000_000:
        return f"{value:.3g}"
    if abs_val >= 1000:
        return f"{value:,.0f}"
    if abs_val >= 100:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if abs_val >= 10:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4g}"


def _completion_order_key(
    record: Observation | NodeResourceEntry,
) -> tuple[int, float, int, int, int]:
    """Order `Observation` and `NodeResourceEntry` events strictly by true completion sequence."""
    stage_rank = record.stage if record.stage is not None else 10**6
    if record.exploration_id == BASELINE_ID:
        return (-2, record.measured_at_seconds or 0.0, 0, record.index, stage_rank)
    if record.reused_from is not None and record.measured_at_seconds is None:
        return (-1, 0.0, 0, record.index, stage_rank)
    if record.measured_at_seconds is not None or record.evaluation_step is not None:
        return (
            0,
            record.measured_at_seconds if record.measured_at_seconds is not None else float("inf"),
            record.evaluation_step if record.evaluation_step is not None else 10**9,
            record.index,
            stage_rank,
        )
    return (1, float("inf"), 10**9, record.index, stage_rank)


def _resolve_continuous_event_ledger(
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

    for row in sorted(observations, key=_completion_order_key):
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

    ordered_entries = sorted(placed_map.values(), key=_completion_order_key)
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

    timeline_end = (
        meta.activity_timeline.end_seconds
        if meta.activity_timeline is not None and meta.activity_timeline.has_lanes
        else 0.0
    )
    max_sec = max([*sec_by_key.values(), meta.active_seconds or 0.0, timeline_end, 0.0])

    if x_axis == "time":
        raw_by_key = sec_by_key
        base_raw = 0.0
        if baseline is not None and baseline.source.exploration_id == BASELINE_ID:
            base_raw = raw_by_key.get(
                (BASELINE_ID, baseline.source.stage),
                baseline.source.measured_at_seconds or 0.0,
            )
        end_raw = max([*raw_by_key.values(), base_raw, meta.active_seconds or 0.0, timeline_end])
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


def _join_bilingual_tokens(tokens: Sequence[str]) -> str:
    """Join Chinese and ASCII tokens inserting spaces only across ASCII boundaries."""
    out = ""
    for tok in tokens:
        if not tok:
            continue
        if not out:
            out = tok
        elif out[-1].isascii() or tok[0].isascii():
            out += f" {tok}"
        else:
            out += tok
    return out


def _char_visual_units(ch: str) -> float:
    """Return approximate visual width in CJK-character units."""
    if ord(ch) > 0x2E7F:
        return 1.0
    if ch in " ilIjtfr.,:;!|'()-/":
        return 0.34
    if "A" <= ch <= "Z":
        return 0.58
    return 0.49
