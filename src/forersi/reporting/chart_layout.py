# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-Python series extraction, Y-axis scales, and continuous X-axis coordinates (zero matplotlib #59/#69)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.utils.math_text import contains_cjk

from . import BASELINE_ID, MeasuredBaseline, Observation
from .activity_lanes import SessionActivityTimeline, extract_session_activity_timeline

if TYPE_CHECKING:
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

_UPPER_TOKENS = frozenset(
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
_ZH_STEMS: dict[str, str] = {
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
_ZH_MODS: dict[str, str] = {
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
_ZH_WORDS: dict[str, str] = {
    **{k: v for k, v in _ZH_STEMS.items() if "_" not in k and " " not in v},
    **_ZH_MODS,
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
    is_disqualified: bool = False


@dataclass(frozen=True, slots=True)
class ChartPalette:
    """Cohesive light-paper and soft-slate dark palette shared with the off-process chart worker."""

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
    ref_indigo: str = "#6366f1"
    ref_text: str = "#4f46e5"
    rail_bg: str = "#f1f5f9"
    rail_alt_bg: str = "#e9eff6"
    pause_pill_bg: str = "#f8fafc"
    lease_pill_bg: str = "#f0fdfa"
    lease_pill_text: str = "#0f766e"
    coordinating: str = "#334155"
    intervention_text: str = "#c2410c"


_LIGHT_PALETTE = ChartPalette()
_DARK_PALETTE = ChartPalette(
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
    """Return dark TUI palette when `dark_theme` is `True`, else light publication palette."""
    return _DARK_PALETTE if dark_theme else _LIGHT_PALETTE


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
    """Single-owner Y-axis coordinate transformer, tick formatter, and badge formatter."""

    direction: str
    unit: str
    y_label: str
    y_mode: ChartYMode = "raw"
    baseline_raw: float | None = None
    baseline_y: float | None = None

    @property
    def plot_direction(self) -> str:
        return "higher" if self.y_mode in ("gain_pct", "multiple") else self.direction

    def transform(self, raw_value: float | None) -> float | None:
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
            return (self.baseline_raw / val) if val > 0.0 else None
        return (val / self.baseline_raw) if val >= 0.0 else None

    def format_tick(self, y_value: float) -> str:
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
            return f"{mapped:.1f}×" if mapped >= 10.0 else f"{mapped:.2f}×"
        return self.raw_badge_text(mapped, mathtext=mathtext)

    def raw_badge_text(self, raw_value: float, *, mathtext: bool = True) -> str:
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


def supported_chart_y_modes(
    direction: str, baseline: MeasuredBaseline | None, observations: Sequence[Observation] = ()
) -> tuple[ChartYMode, ...]:
    """Return mathematically valid `ChartYMode`s for `(direction, baseline, observations)`."""
    if baseline is None or not math.isfinite(baseline.value) or baseline.value <= 0.0:
        return ("raw",)
    vals = [
        float(o.measurement.value)
        for o in observations
        if o.measurement.status in ("valid", "reference") and o.measurement.value is not None
    ]
    if any(not math.isfinite(v) for v in vals):
        return ("raw",)
    can_mult = all(v > 0.0 for v in vals) if direction == "lower" else all(v >= 0.0 for v in vals)
    return ("raw", "gain_pct", "multiple") if can_mult else ("raw", "gain_pct")


def resolve_effective_y_mode(
    requested: ChartYMode,
    direction: str,
    baseline: MeasuredBaseline | None,
    observations: Sequence[Observation] = (),
) -> ChartYMode:
    """Return `requested` when supported on this series, else fall back cleanly."""
    supported = supported_chart_y_modes(direction, baseline, observations)
    if requested in supported:
        return requested
    return "gain_pct" if (requested == "multiple" and "gain_pct" in supported) else "raw"


def explain_unsupported_y_mode(
    direction: str,
    baseline: MeasuredBaseline | None,
    observations: Sequence[Observation] = (),
    *,
    is_zh: bool,
) -> str:
    """Return a concise explanation when `gain_pct` or `multiple` is unavailable, else `''`."""
    if len(supported_chart_y_modes(direction, baseline, observations)) == len(CHART_Y_MODES):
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
    """Construct `ChartScale` for `y_mode` with unambiguous directional Y-axis labeling."""
    eff = resolve_effective_y_mode(y_mode, direction, baseline, observations)
    metric_name = localize_metric_identifier(
        meta.metric or ("指标" if meta.is_zh else "Metric"), is_zh=meta.is_zh
    )
    base_raw = (
        float(baseline.value) if (baseline is not None and math.isfinite(baseline.value)) else None
    )
    if eff == "gain_pct":
        if direction == "lower":
            lbl = "较 #0 改善降幅 (%)" if meta.is_zh else "Reduction vs #0 (%)"
        elif meta.unit.strip() == "%":
            lbl = "较 #0 相对提升 (%)" if meta.is_zh else "Rel. Gain vs #0 (%)"
        else:
            lbl = "较 #0 提升 (%)" if meta.is_zh else "Gain vs #0 (%)"
        return ChartScale(
            direction,
            meta.unit,
            lbl,
            "gain_pct",
            base_raw,
            0.0 if (base_raw and base_raw > 0) else None,
        )
    if eff == "multiple":
        lbl = (
            ("较 #0 改善倍数 (#0/当前)" if meta.is_zh else "Multiple vs #0 (#0/val)")
            if direction == "lower"
            else ("较 #0 倍数 (×)" if meta.is_zh else "Multiple vs #0 (×)")
        )
        return ChartScale(
            direction,
            meta.unit,
            lbl,
            "multiple",
            base_raw,
            1.0 if (base_raw and base_raw > 0) else None,
        )
    unit_part = (
        f" ({meta.unit})"
        if (meta.unit and meta.unit.lower() not in ("ratio", "score", "count"))
        else ""
    )
    return ChartScale(direction, meta.unit, f"{metric_name}{unit_part}", "raw", base_raw, base_raw)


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
    """Construct `ChartSessionMeta` populated with telemetry, resource ledger, and activity lanes."""
    exp_units = (
        (usage.experiment_unit_seconds or usage.experiment_seconds)
        if usage is not None
        else sum(
            it.total_experiment_unit_seconds()
            for it in items
            if it.total_experiment_unit_seconds() > 0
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
            items, usage, include_stage_history=include_stage_history
        ),
        activity_timeline=timeline if (timeline is not None and timeline.has_lanes) else None,
    )


def infer_fallback_meta(title: str, observations: Sequence[Observation]) -> ChartSessionMeta:
    parts = [p.strip() for p in title.split("·")]
    cond, metric, unit = (parts[0] if len(parts) >= 2 else ""), "", ""
    if len(parts) >= 2:
        if m := re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", parts[1]):
            metric, unit = m.group(1).strip(), m.group(2).strip()
        else:
            metric = parts[1]
    is_zh = contains_cjk(title) or any(contains_cjk(o.item_name) for o in observations)
    return ChartSessionMeta(
        condition=cond,
        metric=metric,
        unit=unit,
        is_zh=is_zh,
        total_explorations=len({o.exploration_id for o in observations}),
    )


def has_meaningful_time_axis(
    observations: Sequence[Observation], baseline: MeasuredBaseline | None, meta: ChartSessionMeta
) -> bool:
    _ = baseline
    if (meta.activity_timeline is not None and meta.activity_timeline.has_lanes) or (
        meta.active_seconds or 0.0
    ) > 0.0:
        return True
    times = [
        r.measured_at_seconds
        for r in observations
        if r.exploration_id != BASELINE_ID and r.measured_at_seconds is not None
    ]
    return bool(times) and max(times) > 0.0


def _is_disqualified_observation(
    row: Observation,
    disqualified_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """Return `True` when `row` belongs to a `retired`/`rejected` or disqualified node."""
    return bool(getattr(row, "is_disqualified", False)) or row.exploration_id in disqualified_ids


def select_milestone_chain(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
) -> list[MilestoneStop]:
    """Extract a clean, monotonically non-regressing milestone sequence mapped via `scale`."""
    _ = baseline_index
    disqualified_ids = frozenset(
        e.exploration_id for e in meta.resource_ledger if e.is_disqualified
    )
    valid = sorted(
        (
            r
            for r in observations
            if r.stage is None
            and r.measurement.status == "valid"
            and r.measurement.value is not None
            and math.isfinite(r.measurement.value)
            and r.exploration_id != BASELINE_ID
            and not _is_disqualified_observation(r, disqualified_ids)
        ),
        key=_completion_order_key,
    )
    stops: list[MilestoneStop] = []
    best_raw: float | None = None
    if (
        baseline is not None
        and math.isfinite(baseline.value)
        and (by := scale.transform(baseline.value)) is not None
    ):
        raw_title = " ".join(
            (
                meta.baseline_name
                or (
                    baseline.source.item_name
                    if baseline.source.exploration_id == BASELINE_ID
                    else ""
                )
                or ("初始基线" if meta.is_zh else "Baseline")
            ).split()
        )
        blbl = (
            clip_by_visual_units(raw_title, 16.5)
            if visual_text_units(raw_title) > 16.5
            else raw_title
        )
        is_root = baseline.source.exploration_id == BASELINE_ID
        stops.append(
            MilestoneStop(
                BASELINE_ID,
                float(baseline.value),
                by,
                blbl,
                (),
                True,
                baseline.source.measured_at_seconds if is_root else 0.0,
                baseline.source.node_duration_seconds if is_root else None,
                baseline.source.reused_from if is_root else None,
            )
        )
        best_raw = float(baseline.value)

    def _better(a: float, b: float) -> bool:
        return (a > b + 1e-9) if scale.direction == "higher" else (a < b - 1e-9)

    has_adopted_gain = any(
        r.adopted
        and r.measurement.value is not None
        and (best_raw is None or _better(float(r.measurement.value), best_raw))
        for r in valid
    )
    flat_streak = 0
    for pos, row in enumerate(valid):
        assert row.measurement.value is not None
        cand = float(row.measurement.value)
        if scale.transform(cand) is None:
            continue
        if best_raw is None:
            accept = not has_adopted_gain or row.adopted
        elif _better(cand, best_raw):
            accept = (
                row.adopted
                or not has_adopted_gain
                or all(
                    not _better(float(lat.measurement.value), cand)
                    and not (lat.adopted and abs(float(lat.measurement.value) - cand) <= 1e-6)
                    for lat in valid[pos + 1 :]
                    if lat.measurement.value is not None
                )
            )
            if accept:
                flat_streak = 0
        elif (
            flat_streak < 2
            and row.adopted
            and len(row.parent_ids) >= 2
            and (
                (cand >= best_raw - abs(best_raw) * 0.002)
                if scale.direction == "higher"
                else (cand <= best_raw + abs(best_raw) * 0.002)
            )
        ):
            accept, flat_streak = True, flat_streak + 1
        else:
            accept = False
        if accept:
            if best_raw is None or _better(cand, best_raw):
                best_raw = cand
            if (my := scale.transform(best_raw)) is not None:
                stops.append(
                    MilestoneStop(
                        row.exploration_id,
                        cand,
                        my,
                        f"节点 #{row.exploration_id}"
                        if meta.is_zh
                        else f"Node #{row.exploration_id}",
                        tuple(row.parent_ids),
                        False,
                        row.measured_at_seconds,
                        row.node_duration_seconds,
                        row.reused_from,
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
    disqualified_ids: AbstractSet[str] = frozenset(),
) -> tuple[list[FrontierJump], list[float], list[float]]:
    """Compute frontier-advancing jumps and `(step_xs, step_ys)` mapped via `scale`."""
    _ = direction
    by_x: dict[float, list[tuple[float, float, Observation | None]]] = defaultdict(list)
    if (
        baseline is not None
        and math.isfinite(baseline.value)
        and (by := scale.transform(baseline.value)) is not None
    ):
        by_x[baseline_x].append((by, float(baseline.value), None))
    for row in sorted(valid_rows, key=_completion_order_key):
        if (
            row.exploration_id != BASELINE_ID
            and not _is_disqualified_observation(row, disqualified_ids)
            and row.measurement.value is not None
            and (my := scale.transform(float(row.measurement.value))) is not None
        ):
            by_x[x_by_row[id(row)]].append((my, float(row.measurement.value), row))
    if not by_x:
        return [], [], []
    maximize = scale.plot_direction == "higher"
    is_zh = bool(scale.y_label and contains_cjk(scale.y_label))
    jumps: list[FrontierJump] = []
    step_xs: list[float] = []
    step_ys: list[float] = []
    best_y: float | None = None
    for x in sorted(by_x):
        top_y, top_raw, top_row = (max if maximize else min)(by_x[x], key=lambda item: item[0])
        if best_y is not None and not (
            (top_y > best_y + 1e-9) if maximize else (top_y < best_y - 1e-9)
        ):
            continue
        delta = 0.0 if best_y is None else abs(top_y - best_y)
        best_y = top_y
        step_xs.append(x)
        step_ys.append(best_y)
        if top_row is None:
            dur = (
                baseline.source.node_duration_seconds
                if (baseline and baseline.source.exploration_id == BASELINE_ID)
                else None
            )
            jumps.append(
                FrontierJump(
                    BASELINE_ID,
                    x,
                    top_raw,
                    top_y,
                    delta,
                    "基线 #0" if is_zh else "Baseline #0",
                    True,
                    dur,
                )
            )
        else:
            jumps.append(
                FrontierJump(
                    top_row.exploration_id,
                    x,
                    top_raw,
                    top_y,
                    delta,
                    f"节点 #{top_row.exploration_id}"
                    if is_zh
                    else f"Node #{top_row.exploration_id}",
                    False,
                    top_row.node_duration_seconds,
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
    if x_axis == "step":
        return (
            [float(i) for i in range(len(stops))],
            float(max(0, len(stops) - 1)),
            ("里程碑" if meta.is_zh else "Milestone"),
            "",
        )
    raw_by_key, _, end_raw, div, suffix, label = _resolve_continuous_event_ledger(
        observations, baseline, meta, x_axis=x_axis
    )
    xs: list[float] = []
    running = 0.0
    for stop in stops:
        raw_val = raw_by_key.get((stop.exploration_id, None))
        if raw_val is None and x_axis == "time" and stop.measured_at_seconds is not None:
            raw_val = float(stop.measured_at_seconds)
        running = max(running, (raw_val / div) if raw_val is not None else running)
        xs.append(running)
    return xs, max(running, end_raw / div), label, suffix


def resolve_search_coordinates(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[dict[int, float], float, float, str, str]:
    if x_axis in CONTINUOUS_X_AXES:
        raw_by_key, base_raw, end_raw, div, suffix, label = _resolve_continuous_event_ledger(
            observations, baseline, meta, x_axis=x_axis
        )
        x_by_row = {
            id(r): raw_by_key.get((r.exploration_id, r.stage), 0.0) / div for r in observations
        }
        bx = base_raw / div
        return (
            x_by_row,
            bx,
            max(max(x_by_row.values(), default=0.0), bx, end_raw / div),
            label,
            suffix,
        )
    ordered = sorted(observations, key=_completion_order_key)
    has_meta = any(
        r.evaluation_step is not None or r.measured_at_seconds is not None or r.stage is not None
        for r in observations
    )
    step_by_event: dict[tuple[str, int | None], float] = {}
    nxt = 1
    for r in ordered:
        k = (r.exploration_id, r.stage)
        if k in step_by_event:
            continue
        if r.exploration_id == BASELINE_ID:
            step_by_event[k] = 0.0
        elif has_meta:
            if r.evaluation_step is not None and r.evaluation_step >= nxt:
                step_by_event[k], nxt = float(r.evaluation_step), r.evaluation_step + 1
            elif r.reused_from is not None and r.measured_at_seconds is None:
                step_by_event[k] = 0.0
            else:
                step_by_event[k], nxt = float(nxt), nxt + 1
        else:
            step_by_event[k] = float(r.index)
    x_by_row = {id(r): step_by_event[(r.exploration_id, r.stage)] for r in observations}
    bx = (
        0.0
        if (baseline is None or baseline.source.exploration_id == BASELINE_ID)
        else x_by_row.get(id(baseline.source), float(baseline.source.index))
    )
    end_x = max(
        max(x_by_row.values(), default=1.0),
        bx,
        1.0 if has_meta else float(max(meta.total_explorations - 1, 1)),
    )
    return x_by_row, bx, end_x, ("评测步数" if meta.is_zh else "Evaluation Step"), ""


def localize_metric_identifier(raw: str, *, is_zh: bool = False) -> str:
    stripped = raw.strip()
    if not stripped or not is_zh or contains_cjk(stripped):
        return humanize_identifier(stripped)
    norm = re.sub(r"[\s-]+", "_", stripped.lower()).strip("_")
    for sfx in ("_tok_s", "_tps", "_sec", "_ms", "_s"):
        if norm.endswith(sfx) and len(norm) > len(sfx):
            norm = norm.removesuffix(sfx)
            break
    if exact := _ZH_STEMS.get(norm):
        return exact
    tokens = [p for p in norm.split("_") if p and p not in ("ms", "sec")]
    if not tokens:
        return humanize_identifier(stripped)
    mods = [
        _ZH_MODS[p] if p in _ZH_MODS else p.upper()
        for p in tokens
        if p in _ZH_MODS or re.fullmatch(r"p\d{2,3}", p)
    ]
    rem = [p for p in tokens if p not in _ZH_MODS and not re.fullmatch(r"p\d{2,3}", p)]
    if mods and (stem := _ZH_STEMS.get("_".join(rem))):
        return _join_bilingual([*mods, stem])
    mapped: list[str] = []
    any_zh = False
    for p in tokens:
        if zh := _ZH_WORDS.get(p):
            mapped.append(zh)
            any_zh = True
        elif p in _UPPER_TOKENS or re.fullmatch(r"p\d{2,3}", p):
            mapped.append(p.upper())
        else:
            mapped.append(p.capitalize())
    return _join_bilingual(mapped) if any_zh else humanize_identifier(stripped)


def humanize_identifier(raw: str) -> str:
    stripped = raw.strip()
    if (
        not stripped
        or contains_cjk(stripped)
        or "_" not in stripped
        or stripped != stripped.lower()
    ):
        return stripped
    words = [p for p in stripped.split("_") if p]
    return (
        " ".join(w.upper() if w in _UPPER_TOKENS else w.capitalize() for w in words)
        if words
        else stripped
    )


def build_resource_ledger(
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary | None,
    *,
    include_stage_history: bool = True,
) -> tuple[NodeResourceEntry, ...]:
    live_elapsed = (
        usage.active_seconds
        if (usage and usage.active_seconds and usage.active_seconds > 0)
        else None
    )
    entries: list[NodeResourceEntry] = []
    for index, item in enumerate(items):
        if (eid := item.exploration_id) is None:
            continue
        nu = usage.by_node.get(eid) if usage is not None else None
        ncost, nturns, ntoks = (
            (float(nu.cost_usd), int(nu.turns), int(nu.total_tokens)) if nu else (0.0, 0, 0)
        )
        uscale = max(1, item.required_units)
        settled = item.status in ("mature", "reference", "retired", "rejected")
        disqualified = item.status in ("retired", "rejected")
        placed = bool(
            item.measurements
            or item.experiment_result is not None
            or item.measured_at_seconds is not None
            or settled
        )
        specs: list[tuple[int | None, bool, float | None, int | None, int | None, int, int]] = []
        if include_stage_history and item.prior_stage_evaluations:
            for stg in item.prior_stage_evaluations:
                specs.append(
                    (
                        stg.stage,
                        True,
                        stg.measured_at_seconds,
                        stg.evaluation_step,
                        stg.duration_seconds if stg.duration_seconds > 0 else None,
                        max(1, stg.duration_seconds),
                        stg.duration_seconds * uscale if stg.duration_seconds > 0 else 0,
                    )
                )
            ldur = item.experiment_duration_seconds or 0
            lu = (
                item.experiment_unit_seconds
                if item.experiment_unit_seconds is not None
                else ldur * uscale
            )
            specs.append(
                (
                    None,
                    placed,
                    item.measured_at_seconds
                    if item.measured_at_seconds is not None
                    else item.completed_at_seconds,
                    item.evaluation_step,
                    ldur if ldur > 0 else item.node_duration_seconds(live_elapsed),
                    max(1, ldur),
                    max(0, lu),
                )
            )
        else:
            specs.append(
                (
                    None,
                    placed,
                    item.measured_at_seconds
                    if item.measured_at_seconds is not None
                    else (item.completed_at_seconds if settled else None),
                    item.evaluation_step,
                    item.node_duration_seconds(live_elapsed),
                    1,
                    max(0, item.total_experiment_unit_seconds()),
                )
            )
        tot_w = sum(s[5] for s in specs)
        rc, rt, rtk = ncost, nturns, ntoks
        for pos, (stg, plc, mat, estep, ndur, wgt, comp_u) in enumerate(specs):
            if pos == len(specs) - 1:
                cp, tp, tkp = max(0.0, rc), max(0, rt), max(0, rtk)
            else:
                rat = wgt / max(1, tot_w)
                cp, tp, tkp = round(ncost * rat, 6), round(nturns * rat), round(ntoks * rat)
                rc, rt, rtk = rc - cp, rt - tp, rtk - tkp
            entries.append(
                NodeResourceEntry(
                    eid,
                    index,
                    stg,
                    plc,
                    mat,
                    estep,
                    ndur,
                    item.reused_from,
                    cp,
                    tp,
                    tkp,
                    comp_u,
                    is_disqualified=disqualified,
                )
            )
    return tuple(entries)


def choose_continuous_axis_scale(
    x_axis: ResolvedXAxis, max_raw: float, *, is_zh: bool
) -> tuple[str, float, str]:
    if x_axis in ("time", "compute"):
        stem = (
            ("时间" if is_zh else "Time")
            if x_axis == "time"
            else ("算力耗时" if is_zh else "Compute")
        )
        span = max(max_raw, 1.0) if x_axis == "time" else max_raw
        if span < 120.0:
            return ("s", 1.0, f"{stem} (s)")
        return ("m", 60.0, f"{stem} (min)") if span < 7200.0 else ("h", 3600.0, f"{stem} (h)")
    if x_axis == "cost":
        return ("$", 1.0, "成本 (USD)" if is_zh else "Cost (USD)")
    if x_axis == "calls":
        return ("", 1.0, "调用次数" if is_zh else "Calls")
    for thresh, sfx, div in ((1e9, "B", 1e9), (1e6, "M", 1e6), (1e3, "K", 1e3)):
        if max_raw >= thresh:
            return (sfx, div, f"Tokens ({sfx})")
    return ("", 1.0, "Tokens")


def visual_text_units(text: str) -> float:
    return sum(
        (
            1.0
            if ord(ch) > 0x2E7F
            else (0.34 if ch in " ilIjtfr.,:;!|'()-/" else (0.58 if "A" <= ch <= "Z" else 0.49))
        )
        for ch in text
    )


def clip_by_visual_units(text: str, max_units: float) -> str:
    budget, acc, out = max(1.5, max_units - 0.65), 0.0, []
    for ch in text:
        w = (
            1.0
            if ord(ch) > 0x2E7F
            else (0.34 if ch in " ilIjtfr.,:;!|'()-/" else (0.58 if "A" <= ch <= "Z" else 0.49))
        )
        if acc + w > budget:
            break
        out.append(ch)
        acc += w
    clipped = "".join(out)
    if (
        not contains_cjk(clipped)
        and (ls := max(clipped.rfind(" "), clipped.rfind("-"))) >= max(4, len(clipped) - 5)
        and clipped[ls] == " "
    ):
        clipped = clipped[:ls]
    return clipped.rstrip(" 、：:,-—") + "…"


def format_mathtext_scientific(value: float, *, max_decimals: int = 2) -> str:
    if abs(value) < 1e-15:
        return "0"
    exp = math.floor(math.log10(abs(value)))
    mant = value / (10.0**exp)
    if round(abs(mant), max_decimals) >= 10.0:
        mant, exp = mant / 10.0, exp + 1
    return f"${f'{mant:.{max_decimals}f}'.rstrip('0').rstrip('.')}\\times 10^{{{exp}}}$"


def format_plain_axis_number(val: float) -> str:
    if abs(val) < 1e-9:
        return "0"
    if abs(val) >= 1_000_000 or (0.0 < abs(val) < 1e-3):
        return format_mathtext_scientific(val, max_decimals=2)
    return (
        f"{round(val):,}" if abs(val - round(val)) < 1e-5 else f"{val:.2f}".rstrip("0").rstrip(".")
    )


def format_compact_number(value: float) -> str:
    if not math.isfinite(value):
        return str(value)
    a = abs(value)
    if a < 1e-15:
        return "0"
    if a >= 1_000_000:
        return f"{value:.3g}"
    if a >= 1000:
        return f"{value:,.0f}"
    if a >= 100:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".") if a >= 10 else f"{value:.4g}"


def _completion_order_key(rec: Observation | NodeResourceEntry) -> tuple[int, float, int, int, int]:
    sr = rec.stage if rec.stage is not None else 10**6
    if rec.exploration_id == BASELINE_ID:
        return (-2, rec.measured_at_seconds or 0.0, 0, rec.index, sr)
    if rec.reused_from is not None and rec.measured_at_seconds is None:
        return (-1, 0.0, 0, rec.index, sr)
    if rec.measured_at_seconds is not None or rec.evaluation_step is not None:
        return (
            0,
            rec.measured_at_seconds if rec.measured_at_seconds is not None else float("inf"),
            rec.evaluation_step if rec.evaluation_step is not None else 10**9,
            rec.index,
            sr,
        )
    return (1, float("inf"), 10**9, rec.index, sr)


def _resolve_continuous_event_ledger(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[dict[tuple[str, int | None], float], float, float, float, str, str]:
    placed: dict[tuple[str, int | None], NodeResourceEntry] = {}
    unplaced: list[NodeResourceEntry] = []
    for e in meta.resource_ledger:
        (placed.__setitem__((e.exploration_id, e.stage), e) if e.placed else unplaced.append(e))
    for r in sorted(observations, key=_completion_order_key):
        placed.setdefault(
            (r.exploration_id, r.stage),
            NodeResourceEntry(
                r.exploration_id,
                r.index,
                r.stage,
                True,
                r.measured_at_seconds,
                r.evaluation_step,
                r.node_duration_seconds,
                r.reused_from,
                compute_unit_seconds=r.experiment_unit_seconds or 0,
            ),
        )
    ordered = sorted(placed.values(), key=_completion_order_key)
    sec_by_key: dict[tuple[str, int | None], float] = {}
    running_sec = 0.0
    for e in ordered:
        k = (e.exploration_id, e.stage)
        if e.measured_at_seconds is not None:
            sec = (
                max(running_sec, max(0.0, float(e.measured_at_seconds)))
                if e.exploration_id != BASELINE_ID
                else max(0.0, float(e.measured_at_seconds))
            )
            running_sec = max(running_sec, sec)
        elif e.exploration_id == BASELINE_ID or e.reused_from is not None:
            sec = 0.0
        else:
            running_sec += max(float(e.node_duration_seconds or 0), 1.0)
            sec = running_sec
        sec_by_key[k] = sec

    tl_end = (
        meta.activity_timeline.end_seconds
        if (meta.activity_timeline and meta.activity_timeline.has_lanes)
        else 0.0
    )
    max_sec = max([*sec_by_key.values(), meta.active_seconds or 0.0, tl_end, 0.0])

    if x_axis == "time":
        raw_by_key = sec_by_key
        base_raw = (
            raw_by_key.get(
                (BASELINE_ID, baseline.source.stage), baseline.source.measured_at_seconds or 0.0
            )
            if (baseline and baseline.source.exploration_id == BASELINE_ID)
            else 0.0
        )
        end_raw = max([*raw_by_key.values(), base_raw, meta.active_seconds or 0.0, tl_end])
    else:

        def _dv(e: NodeResourceEntry) -> float:
            return max(
                0.0,
                float(
                    {
                        "cost": e.cost_usd,
                        "calls": e.turns,
                        "tokens": e.tokens,
                        "compute": e.compute_unit_seconds,
                    }[x_axis]
                ),
            )

        meta_tot = max(
            0.0,
            float(
                {
                    "cost": meta.total_cost_usd,
                    "calls": meta.total_turns,
                    "tokens": meta.total_tokens,
                    "compute": meta.experiment_unit_seconds,
                }[x_axis]
            ),
        )
        all_d = sum(_dv(e) for e in ordered) + sum(_dv(e) for e in unplaced)
        overhead = max(0.0, max(meta_tot, all_d) - all_d)
        raw_by_key, cum_d, prev_v, seen_nb = {}, 0.0, 0.0, 0
        nb_cnt = max(1, sum(1 for e in ordered if e.exploration_id != BASELINE_ID))
        for pos, e in enumerate(ordered):
            k, dv = (e.exploration_id, e.stage), _dv(e)
            cum_d += dv
            if (
                e.exploration_id == BASELINE_ID
                and dv <= 0.0
                and (e.reused_from is not None or (e.measured_at_seconds or 0.0) <= 0.0)
            ):
                val = 0.0
            else:
                if e.exploration_id != BASELINE_ID:
                    seen_nb += 1
                frac = (
                    min(1.0, sec_by_key[k] / max_sec)
                    if max_sec > 0.0
                    else (
                        ((pos + 1) / max(1, len(ordered)) if len(ordered) == 1 else 0.0)
                        if e.exploration_id == BASELINE_ID
                        else seen_nb / nb_cnt
                    )
                )
                val = max(prev_v, cum_d + overhead * frac)
            prev_v = max(prev_v, val)
            raw_by_key[k] = val
        base_raw = (
            raw_by_key.get((BASELINE_ID, baseline.source.stage), 0.0)
            if (baseline and baseline.source.exploration_id == BASELINE_ID)
            else 0.0
        )
        end_raw = max(prev_v, base_raw, max(meta_tot, all_d))

    suffix, div, label = choose_continuous_axis_scale(x_axis, end_raw, is_zh=meta.is_zh)
    return raw_by_key, base_raw, end_raw, div, suffix, label


def _join_bilingual(tokens: Sequence[str]) -> str:
    out = ""
    for tok in tokens:
        if tok:
            out = (
                tok
                if not out
                else (f"{out} {tok}" if (out[-1].isascii() or tok[0].isascii()) else f"{out}{tok}")
            )
    return out
