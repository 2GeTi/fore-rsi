# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Series extraction, coordinate scales, and 2D collision-free callout geometry for progress charts.

Separates deterministic series reduction (`select_milestone_chain`, `compute_search_frontier`,
`resolve_milestone_coordinates`, `resolve_search_coordinates`) and exact renderer-space 2D
segment/box collision solving (`place_milestone_callouts`, `place_search_callouts`) from Matplotlib
figure orchestration in `progress_charts.py`.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from forersi.utils.text import contains_cjk

from . import (
    BASELINE_ID,
    MeasuredBaseline,
    Observation,
    format_multiplier,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.offsetbox import OffsetBox
    from matplotlib.patheffects import AbstractPathEffect
    from matplotlib.transforms import Bbox

    from forersi.agent_runtimes.usage import SessionUsageSummary
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

type ChartXAxis = Literal["auto", "time", "step", "cost", "calls", "tokens", "compute"]
type ResolvedXAxis = Literal["time", "step", "cost", "calls", "tokens", "compute"]
CONTINUOUS_X_AXES: tuple[ResolvedXAxis, ...] = ("time", "cost", "calls", "tokens", "compute")
type Point2D = tuple[float, float]
type Segment2D = tuple[Point2D, Point2D]

__all__ = [
    "CONTINUOUS_X_AXES",
    "FONT_SEMIBOLD",
    "FRONTIER_INDIGO",
    "INK_DARK",
    "INK_MUTED",
    "INK_SLATE",
    "LEADER_GRAY",
    "PAPER_BG",
    "ROADMAP_BLUE",
    "VALID_DOT",
    "ChartScale",
    "ChartSessionMeta",
    "ChartXAxis",
    "FrontierJump",
    "MilestoneStop",
    "NodeResourceEntry",
    "ResolvedXAxis",
    "abbreviate_mechanism_label",
    "build_chart_scale",
    "build_chart_session_meta",
    "build_resource_ledger",
    "choose_continuous_axis_scale",
    "choose_time_axis_scale",
    "clip_by_visual_units",
    "compute_inflection_weights",
    "compute_search_frontier",
    "format_compact_number",
    "format_mathtext_scientific",
    "format_milestone_step_tick",
    "has_meaningful_time_axis",
    "humanize_identifier",
    "infer_fallback_meta",
    "localize_metric_identifier",
    "observation_completion_key",
    "place_milestone_callouts",
    "place_search_callouts",
    "resolve_milestone_coordinates",
    "resolve_search_coordinates",
    "select_milestone_chain",
    "select_spaced_indices",
    "shorten_item_label",
    "visual_text_units",
]

# Shared publication palette inspired by GLM-4.5, Qwen3, and dots.llm1 technical report figures
PAPER_BG = "#ffffff"
INK_DARK = "#0f172a"
INK_SLATE = "#1e293b"
INK_MUTED = "#64748b"
ROADMAP_BLUE = "#1668dc"
FRONTIER_INDIGO = "#1668dc"
VALID_DOT = "#94a3b8"
LEADER_GRAY = "#94a3b8"

FONT_SEMIBOLD = 600
MAX_ANNOTATED_INTERMEDIATE = 4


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
    reference_lines: tuple[tuple[str, float], ...] = ()
    resource_ledger: tuple[NodeResourceEntry, ...] = ()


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

        if include_stage_history and item.prior_stage_evaluations:
            specs: list[
                tuple[int | None, bool, float | None, int | None, int | None, int, int]
            ] = []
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
                    latest_dur if latest_dur > 0 else item.node_duration_seconds(live_elapsed),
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
                    c_part, t_part, tok_part = (
                        max(0.0, rem_cost),
                        max(0, rem_turns),
                        max(0, rem_tokens),
                    )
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
                item.total_experiment_unit_seconds() if item.total_experiment_seconds() > 0 else 0
            )
            entries.append(
                NodeResourceEntry(
                    exploration_id=eid,
                    index=index,
                    stage=None,
                    placed=placed,
                    measured_at_seconds=meas_at,
                    evaluation_step=item.evaluation_step,
                    node_duration_seconds=item.node_duration_seconds(live_elapsed),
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
    reference_lines: Sequence[tuple[str, float]] = (),
    include_stage_history: bool = True,
) -> ChartSessionMeta:
    """Construct `ChartSessionMeta` populated with session-wide telemetry and resource ledger."""
    exp_units = (
        (usage.experiment_unit_seconds or usage.experiment_seconds)
        if usage is not None
        else sum(
            it.total_experiment_unit_seconds() for it in items if it.total_experiment_seconds() > 0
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
        reference_lines=tuple((str(lbl), float(val)) for lbl, val in reference_lines),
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
        if abs(raw_value) >= 1_000_000 or (0.0 < abs(raw_value) < 1e-3):
            return format_mathtext_scientific(raw_value, max_decimals=2)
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


KNOWN_UPPER_TOKENS: frozenset[str] = frozenset(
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
GENERIC_PLACEHOLDER_RE = re.compile(
    r"^(?:baseline|root|initial|官方基线|初始基线|基线|(?:方案|候选|节点|突破|实验|node|item|candidate|step|trial)\s*#?\d+)$",
    re.IGNORECASE,
)
CJK_CLAUSE_SPLIT_RE = re.compile(r"[与及、+➕/（(：:—]|--")
LATIN_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:and|with|via|using|plus|\+|&|—|--|-)\s+|\s*[(:+]\s*",
    re.IGNORECASE,
)
CJK_HYPE_PREFIX_RE = re.compile(
    r"^(?:极窄|极短|极低|极简|极速|超低|超高|超快|紧凑|全新|高效|深度|全局|自适应|流式|原地)+"
)
CJK_FILLER_SUFFIX_RE = re.compile(
    r"(?:优化方案|电路设计|编译方案|架构设计|综合电路|解码电路|电路|方案|优化|设计|实现|机制|算法)$"
)
LATIN_HYPE_PREFIX_RE = re.compile(
    r"^(?:ultra[-\s]?fast|ultra[-\s]?low|novel|efficient|adaptive|advanced|compact|fast)\s+",
    re.IGNORECASE,
)
LATIN_FILLER_SUFFIX_RE = re.compile(
    r"\s+(?:optimization|implementation|strategy|pipeline|architecture|mechanism|design|circuit)s?$",
    re.IGNORECASE,
)


def abbreviate_mechanism_label(raw_title: str) -> str:
    """Distill a verbose branch title into a crisp 4–8 char CJK or 2–3 word technical shorthand."""
    cleaned = " ".join(raw_title.strip().split())
    cleaned = re.sub(r"^#\d+[\s:：·.-]*", "", cleaned).strip()
    if not cleaned or GENERIC_PLACEHOLDER_RE.match(cleaned):
        return ""

    if contains_cjk(cleaned):
        parts = [p.strip() for p in CJK_CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
        clause = parts[0] if parts and len(parts[0]) >= 3 else cleaned
        trimmed_pre = CJK_HYPE_PREFIX_RE.sub("", clause).strip()
        if len(trimmed_pre) >= 4:
            clause = trimmed_pre
        trimmed_suf = CJK_FILLER_SUFFIX_RE.sub("", clause).strip()
        if len(trimmed_suf) >= 4:
            clause = trimmed_suf
        if GENERIC_PLACEHOLDER_RE.match(clause):
            return ""
        if visual_text_units(clause) > 11.6:
            return clip_by_visual_units(clause, 11.6)
        return clause

    parts = [p.strip() for p in LATIN_CLAUSE_SPLIT_RE.split(cleaned) if p.strip()]
    clause = parts[0] if parts and len(parts[0]) >= 5 else cleaned
    trimmed_pre = LATIN_HYPE_PREFIX_RE.sub("", clause).strip()
    if len(trimmed_pre) >= 5:
        clause = trimmed_pre
    trimmed_suf = LATIN_FILLER_SUFFIX_RE.sub("", clause).strip()
    if len(trimmed_suf) >= 5:
        clause = trimmed_suf
    if GENERIC_PLACEHOLDER_RE.match(clause):
        return ""
    if visual_text_units(clause) > 11.0:
        words = clause.split()
        acc: list[str] = []
        for word in words:
            trial = " ".join([*acc, word])
            if acc and visual_text_units(trial) > 11.0:
                break
            acc.append(word)
        clause = " ".join(acc)
        if visual_text_units(clause) > 11.0:
            clause = clip_by_visual_units(clause, 11.0)
    return clause


ZH_EXACT_METRICS: dict[str, str] = {
    "output_token_throughput": "输出吞吐量",
    "total_token_throughput": "总吞吐量",
    "input_token_throughput": "输入吞吐量",
    "request_throughput": "请求吞吐量",
    "p95_interactivity": "P95 交互速度",
    "interactivity_p95": "P95 交互速度",
    "p99_interactivity": "P99 交互速度",
    "interactivity_p99": "P99 交互速度",
    "mean_interactivity": "平均交互速度",
    "interactivity_mean": "平均交互速度",
    "median_interactivity": "中位交互速度",
    "interactivity_median": "中位交互速度",
    "ttft_mean": "平均首字延迟 TTFT",
    "mean_ttft": "平均首字延迟 TTFT",
    "mean_ttft_ms": "平均首字延迟 TTFT",
    "ttft_median": "中位首字延迟 TTFT",
    "median_ttft": "中位首字延迟 TTFT",
    "p50_ttft": "中位首字延迟 TTFT",
    "ttft_p95": "P95 首字延迟 TTFT",
    "p95_ttft": "P95 首字延迟 TTFT",
    "p95_ttft_ms": "P95 首字延迟 TTFT",
    "ttft_p99": "P99 首字延迟 TTFT",
    "p99_ttft": "P99 首字延迟 TTFT",
    "p99_ttft_ms": "P99 首字延迟 TTFT",
    "itl_mean": "平均逐字延迟 ITL",
    "mean_itl": "平均逐字延迟 ITL",
    "mean_itl_ms": "平均逐字延迟 ITL",
    "itl_median": "中位逐字延迟 ITL",
    "median_itl": "中位逐字延迟 ITL",
    "p50_itl": "中位逐字延迟 ITL",
    "itl_p95": "P95 逐字延迟 ITL",
    "p95_itl": "P95 逐字延迟 ITL",
    "p95_itl_ms": "P95 逐字延迟 ITL",
    "itl_p99": "P99 逐字延迟 ITL",
    "p99_itl": "P99 首字/逐字延迟 ITL",
    "p99_itl_ms": "P99 逐字延迟 ITL",
    "tpot_mean": "平均每词耗时 TPOT",
    "mean_tpot": "平均每词耗时 TPOT",
    "tpot_p95": "P95 每词耗时 TPOT",
    "e2e_latency_mean": "平均端到端延迟",
    "mean_e2e_latency": "平均端到端延迟",
    "e2e_latency_p95": "P95 端到端延迟",
    "p95_e2e_latency": "P95 端到端延迟",
    "overall_score": "综合得分",
    "total_score": "总分",
    "score": "得分",
    "cv_score": "交叉验证得分",
    "holdout_score": "留出集得分",
    "cv_log_rmse": "交叉验证 log-RMSE",
    "holdout_log_rmse": "留出集 log-RMSE",
    "log_rmse": "对数均方根误差",
    "rmse": "均方根误差 RMSE",
    "mae": "平均绝对误差 MAE",
    "accuracy": "准确率",
    "gsm8k_accuracy": "GSM8K 准确率",
    "accept_length": "投机平均接受步长",
    "spec_accept_length": "投机平均接受步长",
    "accept_rate": "投机接受率",
    "spec_accept_rate": "投机接受率",
    "circuit_depth": "线路深度",
    "two_qubit_depth": "双比特门深度",
    "two_qubit_gates": "双比特门数",
    "gate_count": "总门数",
    "cx_count": "CNOT 门数",
    "cnot_count": "CNOT 门数",
    "fidelity": "保真度",
    "wall_time": "运行耗时",
    "runtime": "运行耗时",
    "latency": "延迟",
    "throughput": "吞吐量",
    "speedup": "加速比",
    "peak_memory": "峰值内存",
    "peak_vram": "峰值显存",
}

ZH_METRIC_WORDS: dict[str, str] = {
    "mean": "平均",
    "avg": "平均",
    "median": "中位",
    "min": "最小",
    "max": "最大",
    "total": "总",
    "overall": "综合",
    "output": "输出",
    "input": "输入",
    "token": "Token",
    "tokens": "Token",
    "request": "请求",
    "requests": "请求",
    "throughput": "吞吐量",
    "interactivity": "交互速度",
    "latency": "延迟",
    "time": "耗时",
    "cost": "开销",
    "score": "得分",
    "accuracy": "准确率",
    "error": "误差",
    "loss": "损失",
    "depth": "深度",
    "gates": "门数",
    "gate": "门",
    "fidelity": "保真度",
    "speedup": "加速比",
    "memory": "内存",
    "vram": "显存",
    "rate": "比率",
    "ratio": "比例",
    "count": "数量",
}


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
        word.upper() if word in KNOWN_UPPER_TOKENS else word.capitalize() for word in words
    )


def localize_metric_identifier(raw: str, *, is_zh: bool = False) -> str:
    """Localize common `snake_case` benchmark metric names into crisp Chinese when `is_zh=True`."""
    stripped = raw.strip()
    if not stripped or not is_zh or contains_cjk(stripped):
        return humanize_identifier(stripped)
    norm = re.sub(r"[\s-]+", "_", stripped.lower()).strip("_")
    if exact := ZH_EXACT_METRICS.get(norm):
        return exact
    for sfx in ("_ms", "_sec", "_s", "_tok_s", "_tps"):
        if norm.endswith(sfx) and (trimmed := ZH_EXACT_METRICS.get(norm.removesuffix(sfx))):
            return trimmed
    parts = [p for p in norm.split("_") if p and p not in ("ms", "sec")]
    if not parts:
        return humanize_identifier(stripped)
    mapped: list[str] = []
    translated_any = False
    for part in parts:
        if zh_w := ZH_METRIC_WORDS.get(part):
            mapped.append(zh_w)
            translated_any = True
        elif part in KNOWN_UPPER_TOKENS or re.fullmatch(r"p\d{2}", part):
            mapped.append(part.upper())
        else:
            mapped.append(part.capitalize())
    if not translated_any:
        return humanize_identifier(stripped)
    out = ""
    for tok in mapped:
        if not out:
            out = tok
        elif out[-1].isascii() or tok[0].isascii():
            out += f" {tok}"
        else:
            out += tok
    return out


def format_mathtext_scientific(value: float, *, max_decimals: int = 2) -> str:
    """Format large (`>= 1e6`) or tiny (`< 1e-3`) values with crisp sans-serif mathtext (`$1.19\\times 10^{12}$`)."""
    if abs(value) < 1e-15:
        return "0"
    exp = math.floor(math.log10(abs(value)))
    mant = value / (10.0**exp)
    if round(abs(mant), max_decimals) >= 10.0:
        mant /= 10.0
        exp += 1
    mant_txt = f"{mant:.{max_decimals}f}".rstrip("0").rstrip(".")
    return f"${mant_txt}\\times 10^{{{exp}}}$"


def build_chart_scale(
    direction: str,
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> ChartScale:
    """Construct direct raw-value `ChartScale` labeled cleanly with the metric name and unit."""
    _ = observations
    raw_metric = meta.metric or ("指标" if meta.is_zh else "Metric")
    metric_name = localize_metric_identifier(raw_metric, is_zh=meta.is_zh)
    show_unit = bool(meta.unit and meta.unit.lower() not in ("ratio", "score", "count"))
    unit_part = f" ({meta.unit})" if show_unit else ""
    y_label = f"{metric_name}{unit_part}"
    base_val = baseline.value if baseline is not None else None
    return ChartScale(
        use_multiplier=False,
        direction=direction,
        baseline_raw=base_val,
        baseline_y=base_val,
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
                label=shorten_item_label(base_title, max_units=16.5, max_lines=1),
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
                    and not (
                        later.adopted and abs(scale.to_y(later.measurement.value) - cand_y) <= 1e-6
                    )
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
                    label=abbreviate_mechanism_label(row.item_name or ""),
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
        improved = best_y is None or (top_y > best_y + 1e-9 if maximize else top_y < best_y - 1e-9)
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
                short_name = abbreviate_mechanism_label(top_row.item_name or "")
                jumps.append(
                    FrontierJump(
                        exploration_id=top_row.exploration_id,
                        x=x,
                        raw_value=top_raw,
                        y=top_y,
                        gain_delta=delta,
                        label=short_name,
                        node_duration_seconds=top_row.node_duration_seconds,
                    )
                )

    if step_xs and step_xs[-1] < end_x and best_y is not None:
        step_xs.append(end_x)
        step_ys.append(best_y)
    return jumps, step_xs, step_ys


# ---------------------------------------------------------------------------
# Exact renderer-space 2D non-crossing callout placement solvers
# ---------------------------------------------------------------------------


def compute_inflection_weights(
    ys: Sequence[float],
    *,
    synthesis_flags: Sequence[bool] = (),
) -> list[float]:
    """Score inflection prominence blending linear delta and log-ratio gain across orders of magnitude."""
    n = len(ys)
    if n <= 1:
        return [0.0] * n
    y_span = max(max(ys) - min(ys), 1e-9)
    pos_ys = [y for y in ys if y > 1e-12]
    use_log = len(pos_ys) == n and (max(pos_ys) / min(pos_ys)) >= 2.2
    log_span = math.log(max(pos_ys) / min(pos_ys)) if use_log else 1.0

    weights = [0.0]
    for idx in range(1, n):
        lin_part = abs(ys[idx] - ys[idx - 1]) / y_span
        if use_log:
            log_part = abs(math.log(ys[idx] / ys[idx - 1])) / max(log_span, 1e-9)
            score = 0.45 * lin_part + 0.55 * log_part
        else:
            score = lin_part
        if idx < len(synthesis_flags) and synthesis_flags[idx]:
            score *= 1.22
        weights.append(score)
    return weights


def select_spaced_indices(
    pixels: Sequence[Point2D],
    weights: Sequence[float],
    *,
    include_first: bool,
    max_intermediate: int = MAX_ANNOTATED_INTERMEDIATE,
    min_px_dist: float = 96.0,
    min_dx_px: float = 72.0,
) -> set[int]:
    """Select well-spaced key inflection indices bucketed evenly across horizontal display span."""
    n = len(pixels)
    if n == 0:
        return set()
    chosen: set[int] = {n - 1}
    if include_first:
        chosen.add(0)
    if n <= 2 or max_intermediate <= 0:
        return chosen

    start_i = 1 if include_first else 0
    pool = list(range(start_i, n - 1))
    if not pool:
        return chosen

    def can_add(idx: int) -> bool:
        px, py = pixels[idx]
        return not any(
            abs(px - pixels[c][0]) < min_dx_px
            or math.hypot(px - pixels[c][0], (py - pixels[c][1]) * 1.15) < min_px_dist
            for c in chosen
        )

    x_min = pixels[0][0]
    x_max = max(pixels[-1][0], x_min + 1.0)
    bucket_count = max(1, max_intermediate)
    buckets: list[list[int]] = [[] for _ in range(bucket_count)]
    for idx in pool:
        frac = min(0.9999, max(0.0, (pixels[idx][0] - x_min) / (x_max - x_min)))
        buckets[int(frac * bucket_count)].append(idx)

    added = 0
    # Pass 1: pick the strongest inflection in each horizontal zone across the full run arc.
    for bucket in buckets:
        if added >= max_intermediate or not bucket:
            continue
        for idx in sorted(bucket, key=lambda i: (weights[i], i), reverse=True):
            if can_add(idx):
                chosen.add(idx)
                added += 1
                break

    # Pass 2: fill any remaining budget by global prominence.
    if added < max_intermediate:
        for idx in sorted(pool, key=lambda i: (weights[i], i), reverse=True):
            if added >= max_intermediate:
                break
            if idx not in chosen and can_add(idx):
                chosen.add(idx)
                added += 1
    return chosen


def build_callout_offset_box(
    badge: str,
    note: str,
    *,
    align_x: float,
    is_peak: bool,
    is_baseline: bool,
    accent_color: str,
    text_halo: Sequence[AbstractPathEffect],
) -> OffsetBox:
    """Pack a bold numeric score with an optional quiet 1-line mechanism shorthand below it."""
    from matplotlib.offsetbox import TextArea, VPacker

    ha_mode = "left" if align_x < 0.3 else ("right" if align_x > 0.7 else "center")
    pack_align = "left" if align_x < 0.3 else ("right" if align_x > 0.7 else "center")
    badge_color = INK_MUTED if is_baseline else (accent_color if is_peak else INK_DARK)
    score_area = TextArea(
        badge,
        textprops={
            "fontsize": 10.0 if is_peak else 9.1,
            "fontweight": FONT_SEMIBOLD if not is_baseline else 500,
            "color": badge_color,
            "ha": ha_mode,
            "path_effects": list(text_halo),
        },
    )
    if not note or is_baseline:
        return score_area
    note_area = TextArea(
        note,
        textprops={
            "fontsize": 8.0 if is_peak else 7.7,
            "fontweight": 500 if is_peak else 400,
            "color": accent_color if is_peak else INK_MUTED,
            "ha": ha_mode,
            "path_effects": list(text_halo),
        },
    )
    return VPacker(children=[score_area, note_area], align=pack_align, pad=0.0, sep=1.4)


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
    extra_reference_ys: Sequence[float] = (),
    annotated_indices: set[int] | None = None,
) -> None:
    """Attach sparse, breathable score + mechanism-shorthand callouts to `stops`."""
    import matplotlib.patheffects as pe
    from matplotlib.offsetbox import AnnotationBbox

    text_halo = [pe.withStroke(linewidth=3.0, foreground=PAPER_BG, alpha=0.94)]
    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 4.0
    safe_bottom = axes_bbox.y0 + axes_bbox.height * 0.03

    node_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
    ]
    if annotated_indices is None:
        weights = compute_inflection_weights(
            ys,
            synthesis_flags=[not s.is_baseline and len(s.parent_ids) >= 2 for s in stops],
        )
        annotated_indices = select_spaced_indices(
            node_pixels,
            weights,
            include_first=True,
            max_intermediate=5 if len(stops) <= 6 else MAX_ANNOTATED_INTERMEDIATE,
            min_px_dist=76.0 if len(stops) <= 6 else 118.0,
            min_dx_px=48.0 if len(stops) <= 6 else 108.0,
        )

    curve_segments: list[Segment2D] = [
        (node_pixels[i], node_pixels[i + 1]) for i in range(len(node_pixels) - 1)
    ]
    if tail_end is not None and node_pixels:
        tx, ty = axis.transData.transform(tail_end)
        curve_segments.append((node_pixels[-1], (float(tx), float(ty))))

    placed_boxes: list[Bbox] = list(reserved_boxes)
    placed_leaders: list[Segment2D] = []
    ref_lines_y: list[float] = list(extra_reference_ys)
    if scale.baseline_y is not None:
        ref_lines_y.append(float(axis.transData.transform((xs[0], scale.baseline_y))[1]))

    def build_milestone_ab(
        x: float,
        y: float,
        badge: str,
        note: str,
        dx: float,
        dy: float,
        align_x: float,
        *,
        is_peak: bool,
        is_baseline: bool,
    ) -> tuple[AnnotationBbox, tuple[float, float] | None]:
        area = build_callout_offset_box(
            badge,
            note,
            align_x=align_x,
            is_peak=is_peak,
            is_baseline=is_baseline,
            accent_color=ROADMAP_BLUE,
            text_halo=text_halo,
        )
        needs_leader = math.hypot(dx * 0.8, dy) > 32.0
        rel_pos: tuple[float, float] | None = None
        arrow_cfg = None
        if needs_leader:
            rel_x = 0.88 if dx < -8 else (0.12 if dx > 8 else align_x)
            rel_y = 0.08 if dy > 0 else 0.92
            rel_pos = (rel_x, rel_y)
            arrow_cfg = {
                "arrowstyle": "-",
                "color": LEADER_GRAY,
                "lw": 0.7,
                "shrinkA": 2,
                "shrinkB": 6,
                "relpos": rel_pos,
            }
        ab = AnnotationBbox(
            area,
            (x, y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(align_x, 0.0 if dy > 0 else 1.0),
            frameon=False,
            arrowprops=arrow_cfg,
            zorder=6.4 if is_peak else 6.0,
        )
        return ab, rel_pos

    y_span = max(max(ys) - min(ys), 1e-6)
    active_list = sorted(annotated_indices)
    for rank, idx in enumerate(active_list):
        x, y, stop = xs[idx], ys[idx], stops[idx]
        is_peak = idx == len(stops) - 1 and len(stops) > 1
        badge = scale.badge_text(stop.raw_value)
        note = "" if stop.is_baseline else stop.label

        pt_px = node_pixels[idx]
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)

        if is_peak:
            prefer_above = scale.direction == "higher"
        elif len(ys) > 1 and ys[1] > ys[0]:
            prefer_above = rank % 2 == 1
        else:
            prefer_above = rank % 2 == 0
        if 0 < idx < len(ys) - 1 and not is_peak:
            prev_dy = y - ys[idx - 1]
            next_dy = ys[idx + 1] - y
            if prev_dy > 0 and next_dy <= prev_dy * 0.18:
                prefer_above = True
            elif next_dy > prev_dy + y_span * 0.16:
                prefer_above = False

        candidates = build_milestone_offset_candidates(
            prefer_above=prefer_above,
            x_frac=x_frac,
            dense_mode=True,
            is_peak=is_peak,
        )

        best_choice: tuple[float, float, float] | None = None
        best_bbox: Bbox | None = None
        best_leader: Segment2D | None = None
        best_cost = float("inf")

        for dx, dy, align_x in candidates:
            probe_ab, rel_pos = build_milestone_ab(
                x,
                y,
                badge,
                note,
                dx,
                dy,
                align_x,
                is_peak=is_peak,
                is_baseline=stop.is_baseline,
            )
            axis.add_artist(probe_ab)
            probe_ab.update_positions(renderer)
            raw_bbox = probe_ab.offsetbox.get_window_extent(renderer)
            padded_bbox = raw_bbox.expanded(1.10, 1.18)
            leader_seg: Segment2D | None = None
            if rel_pos is not None:
                anchor_px = (
                    float(raw_bbox.x0 + rel_pos[0] * raw_bbox.width),
                    float(raw_bbox.y0 + rel_pos[1] * raw_bbox.height),
                )
                leader_seg = (pt_px, anchor_px)

            dist = math.hypot(dx * 0.85, dy)
            side_pen = 0.0 if (dy > 0) == prefer_above else 36.0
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
                x,
                y,
                badge,
                note,
                *best_choice,
                is_peak=is_peak,
                is_baseline=stop.is_baseline,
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
    extra_reference_ys: Sequence[float] = (),
    extra_point_pixels: Sequence[Point2D] = (),
) -> None:
    """Attach non-overlapping, non-crossing leader-line callouts to frontier jumps in `*-search.png`."""
    import matplotlib.patheffects as pe
    from matplotlib.offsetbox import AnnotationBbox

    text_halo = [pe.withStroke(linewidth=2.8, foreground=PAPER_BG, alpha=0.92)]

    non_baseline = [step for step in frontier_steps if not step.is_baseline]
    if not non_baseline:
        return

    step_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((s.x, s.y)) for s in non_baseline)
    ]
    all_ys = [
        *([scale.baseline_y] if scale.baseline_y is not None else []),
        *(s.y for s in non_baseline),
    ]
    jump_weights = (
        compute_inflection_weights(all_ys)[1:]
        if len(all_ys) > len(non_baseline)
        else compute_inflection_weights([s.y for s in non_baseline])
    )
    chosen_idx = select_spaced_indices(
        step_pixels,
        jump_weights,
        include_first=False,
        max_intermediate=4 if len(non_baseline) <= 5 else 3,
        min_px_dist=84.0 if len(non_baseline) <= 5 else 124.0,
        min_dx_px=56.0 if len(non_baseline) <= 5 else 112.0,
    )
    selected = [non_baseline[i] for i in sorted(chosen_idx)]
    if not selected:
        return

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 4.0
    safe_bottom = (
        safe_bottom_px if safe_bottom_px is not None else axes_bbox.y0 + axes_bbox.height * 0.06
    )

    ring_pixels: list[Point2D] = [
        *(
            (float(px), float(py))
            for px, py in (axis.transData.transform((step.x, step.y)) for step in frontier_steps)
        ),
        *extra_point_pixels,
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
    ref_lines_y: list[float] = list(extra_reference_ys)
    if baseline_y is not None and step_xs:
        ref_lines_y.append(float(axis.transData.transform((step_xs[0], baseline_y))[1]))

    def build_search_ab(
        step: FrontierJump,
        badge: str,
        dx: float,
        dy: float,
        align_x: float,
        *,
        is_peak: bool,
    ) -> tuple[AnnotationBbox, tuple[float, float] | None]:
        area = build_callout_offset_box(
            badge,
            step.label,
            align_x=align_x,
            is_peak=is_peak,
            is_baseline=False,
            accent_color=FRONTIER_INDIGO,
            text_halo=text_halo,
        )
        rel_x = 0.94 if align_x > 0.65 else (0.06 if align_x < 0.08 else align_x)
        rel_y = 0.12 if dy > 0 else 0.88
        needs_leader = math.hypot(dx * 0.8, dy) > 32.0
        rel_pos = (rel_x, rel_y) if needs_leader else None
        arrow_cfg = (
            {
                "arrowstyle": "-",
                "color": LEADER_GRAY,
                "lw": 0.7,
                "shrinkA": 2,
                "shrinkB": 6,
                "relpos": (rel_x, rel_y),
            }
            if needs_leader
            else None
        )
        ab = AnnotationBbox(
            area,
            (step.x, step.y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(align_x, 0.0 if dy > 0 else 1.0),
            frameon=False,
            arrowprops=arrow_cfg,
            zorder=6.4 if is_peak else 6.2,
        )
        return ab, rel_pos

    peak_id = non_baseline[-1].exploration_id
    for order_idx, step in enumerate(selected):
        is_peak = step.exploration_id == peak_id
        badge = scale.badge_text(step.raw_value)
        px_raw = axis.transData.transform((step.x, step.y))
        pt_px = (float(px_raw[0]), float(px_raw[1]))
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)
        y_frac = (pt_px[1] - safe_bottom) / max(1.0, safe_top - safe_bottom)

        candidates = build_search_offset_candidates(
            order_idx=order_idx,
            x_frac=x_frac,
            y_frac=y_frac,
            is_peak=is_peak,
        )

        best_choice: tuple[float, float, float] | None = None
        best_bbox: Bbox | None = None
        best_leader: Segment2D | None = None
        best_cost = float("inf")

        for dx, dy, align_x in candidates:
            probe_ab, rel_pos = build_search_ab(step, badge, dx, dy, align_x, is_peak=is_peak)
            axis.add_artist(probe_ab)
            probe_ab.update_positions(renderer)
            raw_bbox = probe_ab.offsetbox.get_window_extent(renderer)
            padded_bbox = raw_bbox.expanded(1.10, 1.18)
            leader_seg: Segment2D | None = None
            if rel_pos is not None:
                anchor_px = (
                    float(raw_bbox.x0 + rel_pos[0] * raw_bbox.width),
                    float(raw_bbox.y0 + rel_pos[1] * raw_bbox.height),
                )
                leader_seg = (pt_px, anchor_px)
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
            final_ab, _ = build_search_ab(step, badge, *best_choice, is_peak=is_peak)
            axis.add_artist(final_ab)
            placed_boxes.append(best_bbox)
            if best_leader is not None:
                placed_leaders.append(best_leader)


def build_milestone_offset_candidates(
    *,
    prefer_above: bool,
    x_frac: float,
    dense_mode: bool,
    is_peak: bool = False,
) -> list[tuple[float, float, float]]:
    """Build snug direct-adjacency `(dx, dy, align_x)` candidates before falling back to leaders."""
    signs = (1.0, -1.0) if prefer_above else (-1.0, 1.0)
    near_left = x_frac < 0.14
    near_right = x_frac > 0.80
    mags = (12.0, 18.0, 26.0, 38.0) if is_peak else (9.5, 14.5, 22.0, 34.0, 48.0)

    out: list[tuple[float, float, float]] = []
    for mag in mags:
        for s in signs:
            if near_left:
                out.append((0.0, s * mag, 0.5))
                out.append((7.0, s * mag, 0.15))
                out.append((18.0, s * mag, 0.05))
            elif near_right:
                out.append((-2.0, s * mag, 0.88))
                out.append((-12.0, s * mag, 0.96))
                out.append((0.0, s * mag, 0.5))
            else:
                out.append((0.0, s * mag, 0.5))
                snug_dx = -11.0 if s > 0 else 11.0
                out.append((snug_dx, s * mag, 0.85 if snug_dx < 0 else 0.15))
                if dense_mode or mag >= 22.0:
                    alt_dx = 11.0 if s > 0 else -11.0
                    out.append((alt_dx, s * mag, 0.15 if alt_dx > 0 else 0.85))
                if mag >= 34.0:
                    wide_dx = -36.0 if s > 0 else 36.0
                    out.append((wide_dx, s * mag, 0.90 if wide_dx < 0 else 0.10))
    return out


def build_search_offset_candidates(
    *,
    order_idx: int,
    x_frac: float,
    y_frac: float,
    is_peak: bool = False,
) -> list[tuple[float, float, float]]:
    """Build snug corner-hugging `(dx, dy, align_x)` candidates for Pareto step corners."""
    _ = y_frac
    dy_base = 12.0 if is_peak else 9.0
    upper_left = [
        (-4.0, dy_base, 0.92 if is_peak else 1.0),
        (0.0, dy_base + 1.5, 0.5),
        (-10.0, 5.0, 1.0),
        (-12.0, 18.0, 1.0),
        (-24.0, 32.0, 1.0),
    ]
    lower_right = [
        (9.0, -5.0, 0.0),
        (9.0, -13.0, 0.0),
        (0.0, -12.0, 0.5),
        (16.0, -18.0, 0.0),
        (26.0, -34.0, 0.0),
    ]
    upper_right = [
        (8.0, dy_base, 0.0),
        (14.0, 18.0, 0.0),
        (12.0, 34.0, 0.0),
    ]
    lower_left = [
        (-10.0, -12.0, 1.0),
        (-20.0, -26.0, 1.0),
    ]

    if is_peak:
        if x_frac > 0.72:
            return [*upper_left, *upper_right, *lower_left, *lower_right]
        return [(0.0, dy_base, 0.5), *upper_left, *upper_right, *lower_right]
    if x_frac < 0.20:
        return [(0.0, 10.0, 0.35), *upper_right, *lower_right, *upper_left]
    if x_frac > 0.78:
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
    if leader_seg is not None:
        from matplotlib.transforms import Bbox

        for nx, ny in node_pixels:
            if math.hypot(nx - pt_px[0], ny - pt_px[1]) > 6.0 and segment_intersects_bbox(
                leader_seg[0],
                leader_seg[1],
                Bbox.from_extents(nx - 8.5, ny - 8.5, nx + 8.5, ny + 8.5),
            ):
                cost += 1800.0
                break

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
    return any(segments_intersect(p0, p1, corners[idx], corners[(idx + 1) % 4]) for idx in range(4))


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
    axis_label = "评测步数" if meta.is_zh else "Evaluation Step"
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
        label = "里程碑" if meta.is_zh else "Milestone"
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


def choose_time_axis_scale(max_seconds: float, *, is_zh: bool) -> tuple[str, float, str]:
    """Select `(unit_suffix, divisor, axis_label)` (`s`, `m`, or `h`) for `max_seconds`."""
    if max_seconds < 120.0:
        return ("s", 1.0, "时间 (s)" if is_zh else "Time (s)")
    if max_seconds < 7200.0:
        return ("m", 60.0, "时间 (min)" if is_zh else "Time (min)")
    return ("h", 3600.0, "时间 (h)" if is_zh else "Time (h)")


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
            return ("s", 1.0, "算力耗时 (s)" if is_zh else "Compute (s)")
        if max_raw < 7200.0:
            return ("m", 60.0, "算力耗时 (min)" if is_zh else "Compute (min)")
        return ("h", 3600.0, "算力耗时 (h)" if is_zh else "Compute (h)")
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


def format_milestone_step_tick(
    step_index: int,
) -> str:
    """Format a clean numeric step tick (`0`, `1`, `2`, ...)."""
    return str(step_index)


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
        split_budget = (
            min(max_units, total_units * 0.54) if total_units <= max_units * 1.85 else max_units
        )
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
    # Prefer breaking at a nearby space on pure Latin phrases rather than mid-syllable.
    if not contains_cjk(clipped):
        last_space = max(clipped.rfind(" "), clipped.rfind("-"))
        if last_space >= max(4, len(clipped) - 5) and clipped[last_space] == " ":
            clipped = clipped[:last_space]
    return clipped.rstrip(" 、：:,-—") + "…"


def format_compact_number(value: float) -> str:
    """Format raw metric values cleanly without 12-digit dumps."""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{value:.3g}"
    if abs_val >= 1000:
        return f"{value:,.0f}"
    if abs_val >= 100:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if abs_val >= 10:
        return f"{value:.2f}".rstrip("0").rstrip(".")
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
