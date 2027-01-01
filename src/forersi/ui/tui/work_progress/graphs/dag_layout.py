# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure parent-aligned DAG layout, metric card formatters, and pre-baked `RenderedCard` frames."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from rich.cells import cell_len
from rich.text import Text

from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    format_improvement_percent,
)
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    BakedCometBox,
    bake_comet_box,
    format_left_right_card_line,
    node_midpoint,
    padded_card_line,
)
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    WatchdogAuditNode,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    COLOR_SKY,
    DisplayStatus,
    compact_metric_unit,
)
from forersi.ui.tui.work_progress.session.node_timing import ActiveNodePhase
from forersi.ui.tui.work_progress.session.subworkflows import NodeInnerSession
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "BOX_WIDTH",
    "CANVAS_PAD_X",
    "CANVAS_PAD_Y",
    "CARD_HEIGHT",
    "GUTTER_WIDTH",
    "MAX_BASELINE_CARD_METRIC_ROWS",
    "MAX_CARDS_PER_COLUMN",
    "MAX_CARD_METRIC_ROWS",
    "MAX_ELASTIC_BOX_WIDTH",
    "ROW_GAP",
    "STATUS_GLYPHS",
    "WATCHDOG_BOX_WIDTH",
    "WATCHDOG_CARD_HEIGHT",
    "WATCHDOG_GUTTER_WIDTH",
    "CardMetricRow",
    "GraphNode",
    "ProvisionalNode",
    "RenderedCard",
    "abbreviate_metric_name",
    "bake_node_card",
    "compact_condition_label",
    "filter_distinct_reference_measurements",
    "format_card_delta",
    "format_card_metric",
    "format_compact_metric_row",
    "format_node_sessions_card_row",
    "format_parent_lineage_tag",
    "layout",
    "layout_card_rows",
    "layout_elastic_dag",
    "measure_card_natural_width",
    "merge_branch_rows",
    "nodes_equal",
    "select_card_measurements",
    "wire_selection_id",
    "wrap_card_title",
]

type _PosMap = dict[object, tuple[int, int]]
type _EdgeList = list[tuple[object, object]]
type _LineageMap = dict[tuple[object, object], set[tuple[str, str]]]
type _DagResult = tuple[
    _PosMap, _EdgeList, dict[object, int], dict[str, list[str]], dict[object, int], _LineageMap
]


@dataclass(frozen=True, slots=True)
class ProvisionalNode:
    """View projection of an authoring seat working in a pre-node direction/study step."""

    workgroup: str
    agent: str
    role: str
    step: str
    state: str = "running"
    turn_started_at_seconds: float | None = None
    model: str | None = None
    effort: str | None = None
    specialty: str | None = None
    active_subagents: int = 0
    max_subagents: int | None = None
    prior_agents: tuple[str, ...] = ()
    parent_anchor_ids: tuple[str, ...] = ()


type GraphNode = (
    ExplorationItem
    | ProvisionalNode
    | Path
    | KnowledgeCardNode
    | CheckerVerdictNode
    | WatchdogAuditNode
)

BOX_WIDTH = 38
_INNER_WIDTH = BOX_WIDTH - 4
MAX_ELASTIC_BOX_WIDTH = 56
_SINGLE_LINE_TITLE_MAX = 48
CARD_HEIGHT = 5
MAX_CARD_METRIC_ROWS = 5
MAX_BASELINE_CARD_METRIC_ROWS = 8
MAX_CARDS_PER_COLUMN = 30
_MAX_LAYOUT_SWEEPS = 12
WATCHDOG_BOX_WIDTH = 20
WATCHDOG_CARD_HEIGHT = 3
WATCHDOG_GUTTER_WIDTH = 5
GUTTER_WIDTH = 12
_COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
ROW_GAP = 1
CANVAS_PAD_X = 2
CANVAS_PAD_Y = 1

STATUS_GLYPHS: dict[DisplayStatus, str] = {
    "selecting": "∷",
    "pending_confirmation": "◌",
    "approved": "●",
    "rejected": "✕",
    "exploring": "●",
    "queued_for_experiment": "◷",
    "experimenting": "●",
    "blocked": "!",
    "reference": "◈",
    "retired": "○",
    "mature": "✓",
}

_TRIVIAL_CONDS = frozenset({"", "default", "overall", "all", "main"})
_STAT_TOKS = frozenset({"p50", "p90", "p95", "p99", "p999", "avg", "mean", "median", "min", "max"})
_QUANTILES = frozenset({"p50", "p90", "p95", "p99", "p999"})
_FILLERS = frozenset({"at", "by", "for", "full", "in", "of", "per", "response", "the", "to"})
_WORD_ABBR: dict[str, str] = {
    "accuracy": "acc",
    "average": "avg",
    "bandwidth": "bw",
    "baseline": "base",
    "compilation": "comp",
    "count": "cnt",
    "duration": "time",
    "error": "err",
    "evaluation": "eval",
    "generation": "gen",
    "improvement": "gain",
    "input": "in",
    "interactivity": "inter",
    "iteration": "iter",
    "kernel": "kern",
    "latency": "lat",
    "length": "len",
    "mean": "avg",
    "memory": "mem",
    "milliseconds": "ms",
    "output": "out",
    "percent": "pct",
    "percentage": "pct",
    "probability": "prob",
    "reference": "ref",
    "request": "req",
    "requests": "req",
    "seconds": "s",
    "throughput": "tput",
    "token": "tok",
    "tokens": "tok",
    "validation": "val",
}
_FIT_STEPS = (
    (2, 4, True, True, True),
    (1, 4, True, True, True),
    (2, 4, True, True, False),
    (1, 4, True, True, False),
    (1, 3, True, True, False),
    (1, 3, False, True, False),
    (1, 3, False, False, False),
)
_EXACT_STEMS: dict[tuple[str, ...], tuple[str, str]] = {
    ("ttft",): ("TTFT", "ttft"),
    ("time", "to", "first", "token"): ("TTFT", "ttft"),
    ("itl",): ("ITL", "itl"),
    ("inter", "token", "latency"): ("ITL", "itl"),
    ("tpot",): ("TPOT", "tpot"),
    ("time", "per", "output", "token"): ("TPOT", "tpot"),
    ("accept", "length"): ("接受步长", "acc_len"),
    ("acceptance", "length"): ("接受步长", "acc_len"),
    ("runtime",): ("耗时", "time"),
    ("duration",): ("耗时", "time"),
    ("elapsed",): ("耗时", "time"),
    ("wall", "time"): ("耗时", "time"),
    ("time",): ("耗时", "time"),
}
_LEADING_CJK = frozenset("（《【「『“‘")
_TRAILING_CJK = frozenset("，、。；：！？）》】」』”’…")
_CJK_SPACE_RE = re.compile(
    r"(?<=[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af])\s+(?=[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af])"
)
cell_width = cell_len


@dataclass(frozen=True, slots=True)
class CardMetricRow:
    condition: str
    metric: str
    value: float | None
    unit: str
    delta: str
    anchor_id: str
    baseline_delta: str
    value_style: str
    delta_style: str
    baseline_delta_style: str = "dim"


@dataclass(slots=True)
class RenderedCard:
    node: GraphNode | None
    x: int
    y: int
    height: int
    selected: bool = False
    color: str = "default"
    muted: bool = False
    id_prefix: str = ""
    title: str = ""
    status_label: str = ""
    status_glyph: str = ""
    lineage_tag: str = ""
    lineage_style: str = "dim"
    body_rows: tuple[Text, ...] = ()
    working: bool = False
    width: int = BOX_WIDTH
    mini: bool = False
    header_left: str = ""
    header_right: str = ""
    header_right_style: str = "dim"
    title_lines: tuple[str, ...] = ()
    raw_status_label: str = ""
    status_total_label: str = ""
    display_status: DisplayStatus | None = None
    active_status_for_label: DisplayStatus | None = None
    subphase: str | None = None
    active_phase: ActiveNodePhase | None = None
    timing_display_sig: tuple[object, ...] = ()
    baked: BakedCometBox | None = field(default=None, repr=False)
    painted_tick: int | None = None


def layout(
    items: Sequence[ExplorationItem],
    *,
    body_row_counts: Mapping[str, int] | None = None,
    column_step: int = _COLUMN_STEP,
    card_height: int = CARD_HEIGHT,
    row_gap: int = ROW_GAP,
    max_cards_per_column: int = MAX_CARDS_PER_COLUMN,
) -> _DagResult:
    by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    parents = {k: list(dict.fromkeys(it.parent_exploration_ids)) for k, it in by_id.items()}
    if not parents:
        return {}, [], {}, parents, {}, {}
    counts = {
        k: body_row_counts[k]
        if (body_row_counts and k in body_row_counts)
        else count_default_body_rows(by_id.get(k))
        for k in parents
    }
    return layout_parent_dag(
        parents,
        body_row_counts=counts,
        column_step=column_step,
        card_height=card_height,
        row_gap=row_gap,
        max_cards_per_column=max_cards_per_column,
    )


def _acyclic_topological_order(
    raw_parents: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[str]], list[str]]:
    """Sanitize `raw_parents` and return `(acyclic_parents, topo_order)`, breaking cycles gracefully."""
    parents = {
        k: list(dict.fromkeys(p for p in ps if p and p != k)) for k, ps in raw_parents.items()
    }
    if not parents:
        return {}, []
    try:
        return parents, list(TopologicalSorter(parents).static_order())
    except CycleError:
        pass

    all_nodes = sorted(
        {*parents, *(p for ps in parents.values() for p in ps)},
        key=node_sort_key,
    )
    visit_state: dict[str, int] = {}
    acyclic_parents: dict[str, list[str]] = {k: [] for k in parents}
    stack: list[tuple[str, int]] = []
    for root in all_nodes:
        if visit_state.get(root, 0) != 0:
            continue
        visit_state[root] = 1
        stack.append((root, 0))
        while stack:
            node, idx = stack[-1]
            ps = parents.get(node, ())
            if idx < len(ps):
                stack[-1] = (node, idx + 1)
                par = ps[idx]
                pst = visit_state.get(par, 0)
                if pst == 1:
                    continue
                acyclic_parents.setdefault(node, []).append(par)
                if pst == 0:
                    visit_state[par] = 1
                    stack.append((par, 0))
            else:
                visit_state[node] = 2
                stack.pop()
    return acyclic_parents, list(TopologicalSorter(acyclic_parents).static_order())


def _assign_visual_columns(
    parents: Mapping[str, Sequence[str]],
    topo_order: Sequence[str],
    *,
    max_cards_per_column: int = MAX_CARDS_PER_COLUMN,
) -> tuple[dict[str, int], dict[int, int]]:
    """Map every real card node to its visual column index and per-layer sub-column offset.

    Topological depth layers with at most `max_cards_per_column` real cards occupy one visual
    column; wider layers wrap uniformly into adjacent sub-columns and shift deeper layers right
    so every edge `(parent, child)` strictly satisfies `visual_col[parent] < visual_col[child]`.
    """
    cap = max(1, max_cards_per_column)
    topo_depths: dict[str, int] = {}
    layers: dict[int, list[str]] = defaultdict(list)
    for key in topo_order:
        if key in topo_depths:
            continue
        ps = parents.get(key, ())
        for par in ps:
            if par not in topo_depths:
                topo_depths[par] = 0
                layers[0].append(par)
        d = max((topo_depths.get(p, -1) + 1 for p in ps), default=0)
        topo_depths[key] = d
        layers[d].append(key)

    visual_col: dict[str, int] = {}
    subcol_index: dict[int, int] = {}
    layer_rank: dict[str, float] = {}
    next_col = 0
    for d in sorted(layers):
        nodes = layers[d]
        if d == 0:
            ordered = sorted(nodes, key=node_sort_key)
        else:

            def _layer_sort_key(k: str) -> tuple[float, tuple[int, int, str]]:
                ps = [p for p in parents.get(k, ()) if p in layer_rank]
                avg = (sum(layer_rank[p] for p in ps) / len(ps)) if ps else float("inf")
                return (round(avg, 6), node_sort_key(k))

            ordered = sorted(nodes, key=_layer_sort_key)
        for pos_idx, k in enumerate(ordered):
            layer_rank[k] = float(pos_idx)
        for sub_idx, start in enumerate(range(0, len(ordered), cap)):
            vc = next_col + sub_idx
            subcol_index[vc] = sub_idx
            for k in ordered[start : start + cap]:
                visual_col[k] = vc
        next_col += (len(ordered) + cap - 1) // cap
    return visual_col, subcol_index


def layout_elastic_dag(
    raw_parents: Mapping[str, Sequence[str]],
    *,
    min_box_width: int,
    max_box_width: int,
    gutter_width: int,
    card_height: int,
    row_gap: int,
    measure_natural_width: Callable[[str], int] | None,
    body_row_counts_for_widths: Callable[[Mapping[int, int], Mapping[str, int]], Mapping[str, int]],
    max_cards_per_column: int = MAX_CARDS_PER_COLUMN,
) -> tuple[_PosMap, _EdgeList, dict[object, int], dict[object, int], _LineageMap, dict[int, int]]:
    """Compute variable-width DAG column geometry using wrapped visual columns."""
    if not raw_parents:
        return {}, [], {}, {}, {}, {}
    clean_parents, topo_order = _acyclic_topological_order(raw_parents)
    visual_cols, _ = _assign_visual_columns(
        clean_parents, topo_order, max_cards_per_column=max_cards_per_column
    )
    col_w: dict[int, int] = defaultdict(lambda: min_box_width)
    for key, vc in visual_cols.items():
        w = (
            min_box_width
            if (measure_natural_width is None or min_box_width >= max_box_width)
            else measure_natural_width(key)
        )
        col_w[vc] = max(col_w[vc], w)
    rows = body_row_counts_for_widths(col_w, visual_cols)
    base_pos, edges, heights, _, depths, lineages = layout_parent_dag(
        clean_parents,
        body_row_counts=rows,
        column_step=min_box_width + gutter_width,
        card_height=card_height,
        row_gap=row_gap,
        max_cards_per_column=max_cards_per_column,
    )
    if not base_pos:
        return {}, [], {}, {}, {}, dict(col_w)
    col_x: dict[int, int] = {}
    cx = CANVAS_PAD_X
    for vc in range(max(depths.values()) + 1):
        col_x[vc] = cx
        cx += col_w[vc] + gutter_width
    return (
        {k: (col_x[depths[k]], y) for k, (_, y) in base_pos.items()},
        edges,
        heights,
        depths,
        lineages,
        dict(col_w),
    )


def layout_parent_dag(
    raw_parents: Mapping[str, Sequence[str]],
    *,
    body_row_counts: Mapping[str, int] | None = None,
    column_step: int = _COLUMN_STEP,
    card_height: int = CARD_HEIGHT,
    row_gap: int = ROW_GAP,
    max_cards_per_column: int = MAX_CARDS_PER_COLUMN,
) -> _DagResult:
    """Compute parent-aligned 2D coordinates for a lineage DAG with staggered layer wrapping.

    Pipeline:
        topological layers --> uniform sub-column wrapping (<= max_cards_per_column per column)
                           --> pass-through waypoint insertion & barycenter column ordering
                           --> symmetric weighted Gauss-Seidel PAVA spring minimization
                           --> zero-distortion component skyline compaction (iterative Tarjan SCC)
                           --> slack-bounded waypoint straightening --> canvas-padded coordinates
    """
    parents, topo_order = _acyclic_topological_order(raw_parents)
    if not parents:
        return {}, [], {}, parents, {}, {}

    # Stage 1: Assign visual columns (wrapping layers > max_cards_per_column) and waypoints.
    visual_cols, subcol_index = _assign_visual_columns(
        parents, topo_order, max_cards_per_column=max_cards_per_column
    )
    cols: dict[int, list[object]] = defaultdict(list)
    depths: dict[object, int] = {}
    for key, vc in visual_cols.items():
        depths[key] = vc
        cols[vc].append(key)

    edges: _EdgeList = []
    seen_e: set[tuple[object, object]] = set()
    lineages: _LineageMap = defaultdict(set)
    inc: dict[object, list[object]] = defaultdict(list)
    out: dict[object, list[object]] = defaultdict(list)

    def _add(src: object, dst: object, pid: str, cid: str) -> None:
        if (seg := (src, dst)) not in seen_e:
            seen_e.add(seg)
            edges.append(seg)
            out[src].append(dst)
            inc[dst].append(src)
        lineages[seg].add((pid, cid))

    for child, srcs in parents.items():
        for par in srcs:
            prev: object = par
            for vc in range(depths[par] + 1, depths[child]):
                if (wp := (par, vc)) not in depths:
                    depths[wp] = vc
                    cols[vc].append(wp)
                _add(prev, wp, par, child)
                prev = wp
            _add(prev, child, par, child)

    heights: dict[object, int] = {}
    for k in depths:
        if isinstance(k, tuple):
            heights[k] = 1
        else:
            ind = len(inc.get(k, ()))
            rc = body_row_counts.get(str(k), 0) if body_row_counts is not None else 1
            min_h = max(card_height, (2 if card_height <= 3 else 4) + max(0, rc))
            deg_h = (3 if ind <= 3 else ind + 1) if card_height <= 3 else 2 * (ind // 2) + 3
            heights[k] = max(min_h, deg_h)

    max_d = max(cols)
    stagger = (card_height + row_gap) // 2
    col_floor = {
        vc: (stagger if subcol_index.get(vc, 0) % 2 == 1 else 0) for vc in range(max_d + 1)
    }

    # Stage 2: Order nodes within each visual column by incoming barycenter and subtree weight.
    desc: dict[object, set[object]] = {}
    for d in range(max_d, -1, -1):
        for k in cols[d]:
            reach: set[object] = {k} if isinstance(k, str) else set()
            for ch in out.get(k, ()):
                reach |= desc.get(ch, set())
            desc[k] = reach
    weights = {k: len(ns) for k, ns in desc.items()}

    def _order_ties(grp: list[object], flip: bool) -> list[object]:
        ws = [weights.get(k, 0) for k in grp]
        if len(grp) <= 1 or max(ws, default=0) <= min(ws, default=0):
            return sorted(grp, key=node_sort_key)
        trunks = sorted(
            (k for k in grp if weights.get(k, 0) > 1), key=lambda k: (-weights[k], node_sort_key(k))
        )
        leaves = sorted((k for k in grp if weights.get(k, 0) <= 1), key=node_sort_key)
        mid: list[object] = []
        for i, tr in enumerate(trunks):
            mid.append(tr) if ((i % 2 == 0) != flip) else mid.insert(0, tr)
        sp = (len(leaves) + int(flip)) // 2
        return [*leaves[:sp], *mid, *leaves[sp:]]

    cols[0].sort(key=node_sort_key)
    rank: dict[object, float] = {k: float(i) for i, k in enumerate(cols[0])}
    for d in range(1, max_d + 1):
        ties: dict[float, list[object]] = defaultdict(list)
        for k in cols[d]:
            s = inc.get(k)
            ties[round(sum(rank[x] for x in s) / len(s), 6) if s else float("inf")].append(k)
        cols[d] = [x for b in sorted(ties) for x in _order_ties(ties[b], d % 2 == 1)]
        for i, k in enumerate(cols[d]):
            rank[k] = float(i)

    # Stage 3: Symmetric weighted Gauss-Seidel PAVA minimizing convex quadratic spring energy.
    ys: dict[object, int] = {}
    cur = col_floor[0]
    for k in cols[0]:
        ys[k], cur = cur, cur + heights[k] + row_gap

    def mid_of(node_key: object) -> int:
        return node_midpoint(ys[node_key], heights[node_key])

    def _edge_weight(u: object, v: object) -> float:
        return 2.0 if (isinstance(u, tuple) or isinstance(v, tuple)) else 1.0

    for d in range(1, max_d + 1):
        des: dict[object, float] = {}
        tws: dict[object, float] = {}
        for k in cols[d]:
            if srcs := inc.get(k):
                w_sum = 0.0
                m_sum = 0.0
                for s in srcs:
                    w = _edge_weight(s, k)
                    w_sum += w
                    m_sum += w * mid_of(s)
                des[k] = m_sum / w_sum
                tws[k] = w_sum
        ys.update(
            _place_column_toward_targets(
                cols[d], heights, des, tws, row_gap=row_gap, floor=col_floor[d]
            )
        )

    def _relax_column(d: int) -> None:
        des: dict[object, float] = {}
        tws: dict[object, float] = {}
        for k in cols[d]:
            w_sum = 0.0
            m_sum = 0.0
            for nbr in inc.get(k, ()):
                w = _edge_weight(nbr, k)
                w_sum += w
                m_sum += w * mid_of(nbr)
            for nbr in out.get(k, ()):
                w = _edge_weight(k, nbr)
                w_sum += w
                m_sum += w * mid_of(nbr)
            if w_sum > 0.0:
                des[k] = m_sum / w_sum
                tws[k] = w_sum
        ys.update(
            _place_column_toward_targets(
                cols[d], heights, des, tws, row_gap=row_gap, floor=col_floor[d]
            )
        )

    for _ in range(_MAX_LAYOUT_SWEEPS):
        prev_ys = ys.copy()
        for d in range(max_d, -1, -1):
            _relax_column(d)
        for d in range(1, max_d + 1):
            _relax_column(d)
        if ys == prev_ys:
            break

    # Stage 4: Zero-distortion component skyline compaction eliminating horizontal voids.
    _compact_components(cols, edges, heights, depths, ys, row_gap=row_gap, col_floor=col_floor)

    # Stage 5: Slack-bounded waypoint straightening keeping skip bridges cleanly horizontal.
    for d in range(1, max_d + 1):
        col = cols[d]
        for i, k in enumerate(col):
            if not isinstance(k, tuple):
                continue
            srcs = inc.get(k)
            if not srcs:
                continue
            y_new = mid_of(srcs[0])
            if i > 0:
                prev_k = col[i - 1]
                y_new = max(ys[prev_k] + heights[prev_k] + row_gap, y_new)
            if i + 1 < len(col):
                next_k = col[i + 1]
                y_new = min(ys[next_k] - heights[k] - row_gap, y_new)
            ys[k] = y_new

    shift = CANVAS_PAD_Y - min(ys.values(), default=0)
    pos = {k: (CANVAS_PAD_X + depths[k] * column_step, y + shift) for k, y in ys.items()}
    return pos, edges, heights, parents, depths, lineages


def _place_column_toward_targets(
    col: Sequence[object],
    heights: Mapping[object, int],
    targets: Mapping[object, float],
    target_weights: Mapping[object, float] | None = None,
    *,
    row_gap: int = ROW_GAP,
    floor: int = 0,
) -> dict[object, int]:
    """Place one column via weighted PAVA minimizing quadratic distance to `targets`.

    Unconstrained leading nodes (`m not in targets`) merge tightly above the first anchored
    block; unconstrained middle/trailing nodes stick tightly to their preceding block; an
    entirely unconstrained column starts at `floor` (preserving odd sub-column staggering).
    """
    blocks: list[list[object]] = []
    starts: list[float | None] = []

    def _span(ms: Sequence[object]) -> int:
        return sum(heights[m] for m in ms) + row_gap * (len(ms) - 1)

    def _ideal(ms: Sequence[object]) -> float | None:
        off, w_sum, weighted_sum = 0, 0.0, 0.0
        for m in ms:
            if m in targets:
                w = target_weights.get(m, 1.0) if target_weights is not None else 1.0
                if w > 0.0:
                    w_sum += w
                    weighted_sum += w * (targets[m] - (off + heights[m] // 2))
            off += heights[m] + row_gap
        return (weighted_sum / w_sum) if w_sum > 0.0 else None

    for k in col:
        if k not in targets and blocks:
            blocks[-1].append(k)
            continue
        blocks.append([k])
        starts.append(_ideal(blocks[-1]))
        while len(blocks) >= 2:
            prev_st, cur_st = starts[-2], starts[-1]
            if prev_st is None:
                if cur_st is None:
                    merged = blocks[-2] + blocks[-1]
                    blocks[-2:], starts[-2:] = [merged], [None]
                else:
                    # Pack leading unconstrained roots tightly right above the first anchored block.
                    merged = blocks[-2] + blocks[-1]
                    blocks[-2:], starts[-2:] = [merged], [_ideal(merged)]
                continue
            if cur_st is not None and prev_st + _span(blocks[-2]) + row_gap > cur_st:
                merged = blocks[-2] + blocks[-1]
                blocks[-2:], starts[-2:] = [merged], [_ideal(merged)]
                continue
            break

    ys: dict[object, int] = {}
    prev_bot: int | None = None
    for ms, st in zip(blocks, starts, strict=True):
        anchor = float(floor) if st is None else st
        cur = max(round(anchor), prev_bot + row_gap) if prev_bot is not None else round(anchor)
        for m in ms:
            ys[m] = cur
            cur += heights[m] + row_gap
        prev_bot = cur - row_gap
    return ys


def _compact_components(
    cols: Mapping[int, Sequence[object]],
    edges: Sequence[tuple[object, object]],
    heights: Mapping[object, int],
    depths: Mapping[object, int],
    ys: dict[object, int],
    *,
    row_gap: int,
    col_floor: Mapping[int, int],
) -> None:
    """Slide weakly connected components upward without distorting edges or creating overlaps.

    Builds the column-adjacency precedence graph over weakly connected components, collapses
    any interleaved-component cycles via iterative Tarjan SCC, and slides each SCC upward in
    top-to-bottom topological order by the exact minimum clearance against earlier SCCs.
    """
    if len(ys) <= 1:
        return

    # Stage 1: Partition all cards and waypoints into weakly connected components.
    adj: dict[object, list[object]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    comp_of: dict[object, int] = {}
    comp_members: list[list[object]] = []
    for node in ys:
        if node in comp_of:
            continue
        cid = len(comp_members)
        members: list[object] = []
        queue = [node]
        comp_of[node] = cid
        while queue:
            cur = queue.pop()
            members.append(cur)
            for nbr in adj.get(cur, ()):
                if nbr not in comp_of and nbr in ys:
                    comp_of[nbr] = cid
                    queue.append(nbr)
        comp_members.append(members)

    num_comps = len(comp_members)
    if num_comps <= 1:
        return

    # Stage 2: Build column-adjacency precedence graph (upper component -> lower component).
    col_pred: dict[object, object | None] = {}
    prec_sets: list[set[int]] = [set() for _ in range(num_comps)]
    for col in cols.values():
        prev: object | None = None
        for node in col:
            col_pred[node] = prev
            if prev is not None:
                cp, cc = comp_of[prev], comp_of[node]
                if cp != cc:
                    prec_sets[cp].add(cc)
            prev = node
    prec: list[list[int]] = [sorted(s) for s in prec_sets]

    # Stage 3: Iterative Tarjan SCC; reversing emitted order yields top-to-bottom topo order.
    index_counter = 0
    indices = [-1] * num_comps
    lowlink = [0] * num_comps
    on_stack = [False] * num_comps
    tarjan_stack: list[int] = []
    sccs: list[list[int]] = []

    for start in range(num_comps):
        if indices[start] != -1:
            continue
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, ni = call_stack[-1]
            nbrs = prec[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w] and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent_v = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent_v]:
                        lowlink[parent_v] = lowlink[v]
                if lowlink[v] == indices[v]:
                    scc: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        scc.append(w)
                        if w == v:
                            break
                    sccs.append(scc)

    sccs.reverse()
    scc_of = [0] * num_comps
    for sid, scc in enumerate(sccs):
        for cid in scc:
            scc_of[cid] = sid

    # Stage 4: Slide each SCC upward in top-to-bottom order without distorting internal edges.
    base_top = min(ys[m] - col_floor.get(depths[m], 0) for m in ys)
    for sid, scc in enumerate(sccs):
        members = [m for cid in scc for m in comp_members[cid]]
        min_slack: int | None = None
        for m in members:
            pred = col_pred.get(m)
            if pred is not None and scc_of[comp_of[pred]] != sid:
                slack = ys[m] - (ys[pred] + heights[pred] + row_gap)
                if min_slack is None or slack < min_slack:
                    min_slack = slack
        if min_slack is None:
            min_slack = min(ys[m] - (base_top + col_floor.get(depths[m], 0)) for m in members)
        if min_slack > 0:
            for m in members:
                ys[m] -= min_slack


def merge_branch_rows(target_y: int, target_height: int, count: int) -> list[int]:
    c = node_midpoint(target_y, target_height)
    if count <= 3:
        return {1: [c], 2: [c - 1, c + 1], 3: [c - 1, c, c + 1]}.get(count, [c])
    inner = max(1, target_height - 2)
    s0 = 1 + max(0, (inner - count) // 2)
    return [target_y + min(inner, s0 + i) for i in range(count)]


def _node_id(node: GraphNode | None) -> str | None:
    if isinstance(node, ExplorationItem):
        return f"item:{node.exploration_id}" if node.exploration_id is not None else None
    if isinstance(node, ProvisionalNode):
        pre, seat, _ = parse_member_seat_and_generation(
            node.prior_agents[0] if node.prior_agents else node.agent
        )
        cp = pre.strip().lower()
        return f"prov:{node.workgroup}/{cp}:{seat}" if seat > 0 else f"prov:{node.workgroup}/{cp}"
    if isinstance(node, (KnowledgeCardNode, CheckerVerdictNode)):
        return node.node_key
    if isinstance(node, WatchdogAuditNode):
        return f"wd:{node.report_path}"
    return f"wd:{node}" if isinstance(node, Path) else None


def wire_selection_id(node: GraphNode | None) -> str | None:
    if isinstance(node, ExplorationItem):
        return node.exploration_id
    if isinstance(node, (KnowledgeCardNode, CheckerVerdictNode, WatchdogAuditNode)):
        return node.node_key
    return f"wd:{node.name}" if isinstance(node, Path) else None


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    if left is None or right is None:
        return left is right
    li, ri = _node_id(left), _node_id(right)
    return li == ri if (li is not None and ri is not None) else left == right


def node_sort_key(node: object) -> tuple[int, int, str]:
    if isinstance(node, str):
        bare = node.removeprefix("chk:")
        return (0, int(bare), "") if bare.isdecimal() else (1, 0, node)
    return (2, 0, repr(node))


def _cond_key(cond: str) -> str:
    return cond.strip().lower()


def _lead_metric(
    ms: Sequence[ExperimentMetricResult], baselines: Mapping[ComparisonKey, MeasuredBaseline]
) -> ExperimentMetricResult:
    if not baselines:
        return ms[0]
    b_rk = {k: i for i, k in enumerate(baselines)}
    cm_rk: dict[tuple[str, str], int] = {}
    hm_rk: dict[str, int] = {}
    seen_c: set[str] = set()
    for i, k in enumerate(baselines):
        ck, mk = _cond_key(k[0]), k[1].strip().lower()
        cm_rk.setdefault((ck, mk), i)
        if ck not in seen_c:
            seen_c.add(ck)
            hm_rk.setdefault(mk, i)
    n = len(b_rk)
    return min(
        enumerate(ms),
        key=lambda p: (
            b_rk.get(comparison_key(p[1]), n),
            cm_rk.get((_cond_key(p[1].condition), p[1].metric.strip().lower()), n),
            hm_rk.get(p[1].metric.strip().lower(), n),
            p[0],
        ),
    )[1]


def select_card_measurements(
    measurements: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    *,
    max_rows: int = MAX_CARD_METRIC_ROWS,
) -> list[ExperimentMetricResult]:
    if not measurements or max_rows <= 0:
        return []
    b_rk = {k: i for i, k in enumerate(baselines)}
    c_rk: dict[str, int] = {}
    for i, k in enumerate(baselines):
        c_rk.setdefault(_cond_key(k[0]), i)
    by_c: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    for m in measurements:
        by_c[_cond_key(m.condition)].append(m)
    ord_c = sorted(enumerate(by_c.items()), key=lambda p: (c_rk.get(p[1][0], len(c_rk)), p[0]))

    if len(ord_c) >= 2:
        return [_lead_metric(cms, baselines) for _, (_, cms) in ord_c[:max_rows]]

    ord_ms = [
        m
        for _, m in sorted(
            enumerate(ord_c[0][1][1]),
            key=lambda p: (b_rk.get(comparison_key(p[1]), len(b_rk)), p[0]),
        )
    ]
    return ord_ms[:max_rows]


def _is_cjk(ch: str) -> bool:
    c = ord(ch)
    return (
        0x2E80 <= c <= 0x9FFF
        or 0xF900 <= c <= 0xFAFF
        or 0x3040 <= c <= 0x30FF
        or 0xAC00 <= c <= 0xD7AF
    )


def _norm_title(title: str) -> str:
    col = " ".join(title.split())
    return _CJK_SPACE_RE.sub("", col) if col else ""


def _tokenize_title(clean: str) -> list[tuple[str, bool]]:
    units: list[tuple[str, bool]] = []
    i, n, sp = 0, len(clean), False
    while i < n:
        if clean[i] == " ":
            sp, i = True, i + 1
            continue
        s = i
        while i < n and clean[i] in _LEADING_CJK:
            i += 1
        if i < n:
            if clean[i].isascii() and (clean[i].isalnum() or clean[i] in "_#./+-=:"):
                while (
                    i < n and clean[i].isascii() and (clean[i].isalnum() or clean[i] in "_#./+-=:")
                ):
                    i += 1
            else:
                i += 1
        while i < n and clean[i] in _TRAILING_CJK:
            i += 1
        tok = clean[s:i]
        prev = units[-1][0] if units else ""
        keep = sp and bool(prev) and not (_is_cjk(prev[-1]) and _is_cjk(tok[0]))
        units.append((tok, keep))
        sp = False
    return units


def _join_units(units: Sequence[tuple[str, bool]]) -> str:
    out: list[str] = []
    for i, (tok, sp) in enumerate(units):
        if i and sp and out and not (_is_cjk(out[-1][-1]) and _is_cjk(tok[0])):
            out.append(" ")
        out.append(tok)
    return "".join(out)


def wrap_card_title(title: str, inner_width: int, *, max_lines: int = 2) -> tuple[str, ...]:
    """Wrap `title` naturally across `1..max_lines` lines with CJK kinsoku binding."""
    clean = _norm_title(title)
    if not clean:
        return ("",)
    w = max(8, inner_width)
    if max_lines <= 1 or cell_len(clean) <= w:
        t = Text(clean, no_wrap=True)
        if t.cell_len > w:
            t.truncate(w, overflow="ellipsis")
        return (t.plain,)

    units: list[tuple[str, bool]] = []
    for tok, sp in _tokenize_title(clean):
        if cell_len(tok) <= w:
            units.append((tok, sp))
            continue
        cur, first = "", True
        for ch in tok:
            if cur and cell_len(cur + ch) > w:
                units.append((cur, sp if first else False))
                cur, first = ch, False
            else:
                cur += ch
        if cur:
            units.append((cur, sp if first else False))

    spans, s0, used = [], 0, 0
    for i, (tok, sp) in enumerate(units):
        tw, sep = cell_len(tok), int(i > s0 and sp)
        if i > s0 and used + sep + tw > w:
            spans.append((s0, i))
            s0, used = i, tw
        else:
            used += sep + tw
    spans.append((s0, len(units)))
    if len(spans) == 2:
        (a0, a1), (b0, b1) = spans
        if a1 - a0 >= 2 and cell_len(_join_units(units[b0:b1])) < 4:
            c1, c2 = _join_units(units[a0 : a1 - 1]), _join_units(units[a1 - 1 : b1])
            if cell_len(c2) <= w and cell_len(c1) >= w - 4:
                spans = [(a0, a1 - 1), (a1 - 1, b1)]
    if len(spans) <= max_lines:
        return tuple(_join_units(units[a:b]) for a, b in spans)
    kept = [_join_units(units[a:b]) for a, b in spans[: max_lines - 1]]
    tail = Text(_join_units(units[spans[max_lines - 1][0] :]), no_wrap=True)
    tail.truncate(w, overflow="ellipsis")
    return (*kept, tail.plain)


def measure_card_natural_width(
    *,
    id_prefix: str,
    title: str,
    status_glyph: str,
    status_label: str,
    lineage_tag: str,
    owner_tag: str,
    body_rows: Sequence[Text],
    min_width: int,
    max_width: int,
    header_left: str = "",
) -> int:
    ct = _norm_title(title)
    t_cells = cell_len(f"{id_prefix} {ct}".strip() if id_prefix else ct)
    cap = max(_SINGLE_LINE_TITLE_MAX, _SINGLE_LINE_TITLE_MAX * max_width // MAX_ELASTIC_BOX_WIDTH)
    t_in = min(t_cells, max(max(8, min_width - 4), min(max(8, max_width - 4), cap)))
    s_in = cell_len(f"{status_glyph} {status_label}".strip()) + (
        3 + cell_len(lineage_tag) if lineage_tag else 0
    )
    b_in = max((r.cell_len for r in body_rows), default=0)
    lr = (cell_len(header_left) + 4) if header_left else 0
    rr = (cell_len(owner_tag) + 4) if owner_tag else 0
    rail = (lr + rr + 4) if (lr or rr) else 0
    return min(max_width, max(min_width, t_in + 4, s_in + 4, b_in + 4, rail))


def filter_distinct_reference_measurements(
    valid_rows: Sequence[ExperimentMetricResult], reference_rows: Sequence[ExperimentMetricResult]
) -> list[ExperimentMetricResult]:
    if not valid_rows or not reference_rows:
        return list(reference_rows)

    def _sig(m: ExperimentMetricResult) -> tuple[str, str, str]:
        sc = (m.scope or "").strip().lower()
        return (
            m.metric.strip().lower(),
            format_card_metric(m.value, m.unit),
            "" if sc == "global" else sc,
        )

    vsigs = {_sig(m) for m in valid_rows if m.value is not None}
    return [m for m in reference_rows if m.value is not None and _sig(m) not in vsigs]


def count_default_body_rows(item: ExplorationItem | None) -> int:
    if item is None:
        return 1
    p_ex = int(
        item.started_at_seconds is not None
        or item.total_experiment_seconds() > 0
        or not item.reused_from
    )
    val = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    ref = filter_distinct_reference_measurements(
        val, [m for m in item.measurements if m.status == "reference" and m.value is not None]
    )
    if item.exploration_id == BASELINE_ID:
        vc = len(select_card_measurements(val, {}, max_rows=5)) if val else 0
        pr = [m for m in ref if m.metric in {m.metric for m in val}] if val else ref
        rc = (
            len(
                select_card_measurements(
                    pr or ref,
                    {},
                    max_rows=max(0, MAX_BASELINE_CARD_METRIC_ROWS - vc),
                )
            )
            if ref
            else 0
        )
        return (vc + rc + p_ex) if (vc + rc) else 1
    vc = len(select_card_measurements(val, {})) if val else 0
    if vc >= MAX_CARD_METRIC_ROWS or not ref:
        return (vc + p_ex) if vc else 1
    dr = [m for m in ref if _cond_key(m.condition) not in {_cond_key(m.condition) for m in val}]
    rc = (
        len(
            select_card_measurements(
                dr or ref,
                {},
                max_rows=MAX_CARD_METRIC_ROWS - min(vc, 1),
            )
        )
        if (dr or not val)
        else 0
    )
    tot = min(MAX_CARD_METRIC_ROWS, vc + rc)
    return (tot + p_ex) if tot else 1


def format_parent_lineage_tag(
    parent_ids: Sequence[str], *, max_cells: int, language: UiLanguage
) -> str:
    refs = [f"#{p}" for p in parent_ids if p]
    if not refs:
        return ""
    pre = "源自 " if language == "zh" else "from "
    cands = [
        pre + ", ".join(refs),
        pre + " ".join(refs),
        *(f"{pre}{' '.join(refs[:c])} …" for c in range(len(refs) - 1, 0, -1)),
        " ".join(refs),
    ]
    return next(
        (c for c in cands if cell_len(c) <= max_cells), refs[0] + (" …" if len(refs) > 1 else "")
    )


def compact_condition_label(condition: str) -> str:
    clean = condition.strip()
    if clean.lower() in _TRIVIAL_CONDS:
        return ""
    return clean


def abbreviate_metric_name(metric: str, language: UiLanguage) -> str:
    clean = re.sub(r"\s*[（(][^（）()]*[)）]", "", metric).strip()
    if not clean:
        return ""
    if any("\u4e00" <= ch <= "\u9fff" for ch in clean):
        t = Text("".join(clean.split()), no_wrap=True)
        if t.cell_len > 14:
            t.truncate(14, overflow="ellipsis")
        return t.plain
    raw = [tok for tok in re.split(r"[_/\-\s]+", clean) if tok]
    low = [tok.lower() for tok in raw]
    if len(low) == 3 and low[:2] == ["pass", "at"]:
        return f"pass@{raw[2]}"

    stat, pre_flag, stem = None, False, low
    if len(stem) >= 2 and stem[0] in _STAT_TOKS:
        stat, pre_flag, stem = stem[0], True, stem[1:]
    elif len(stem) >= 2 and stem[-1] in _STAT_TOKS:
        stat, stem = stem[-1], stem[:-1]

    ss = set(stem)
    pair = _EXACT_STEMS.get(tuple(stem))
    if pair is None:
        if "qps" in ss:
            pair = ("QPS", "qps")
        elif "throughput" in ss or "tps" in ss:
            if ss & {"request", "requests", "req"}:
                pair = ("请求吞吐", "req_tput")
            elif ss & {"total", "tot"}:
                pair = ("总吞吐", "tot_tput")
            elif ss & {"prompt", "prefill", "input", "in"}:
                pair = ("预填吞吐", "in_tput")
            elif ss & {"output", "out", "generation", "gen", "decode"}:
                pair = ("输出吞吐", "out_tput")
            else:
                pair = ("吞吐", "tput")
        elif "interactivity" in ss:
            pair = ("交互", "inter" if stat else "interact")
        elif "latency" in ss or "lat" in ss:
            pair = (
                ("内核延迟", "kern_lat")
                if ("kernel" in ss and not stat)
                else (("总延迟", "e2e_lat") if ("e2e" in ss and not stat) else ("延迟", "lat"))
            )
        elif ss & {"bandwidth", "bw"}:
            pair = ("带宽", "mem_bw" if (ss & {"memory", "mem", "hbm"}) else "bw")
        elif ss & {"memory", "vram", "rss"}:
            pair = ("显存" if (ss & {"vram", "gpu", "hbm"}) else "内存", "mem")
        elif ss & {"accuracy", "acc"}:
            pair = ("准确率", "acc")
        elif "speedup" in ss:
            pair = ("加速比", "speedup")

    if pair is not None:
        zh_s, en_s = pair
        if language == "zh":
            if stat is None:
                return zh_s
            cjk = any("\u4e00" <= ch <= "\u9fff" for ch in zh_s)
            sc = zh_s[-2:] if cjk and len(zh_s) > 2 else zh_s
            if stat in _QUANTILES:
                return f"{stat.upper()}{sc}" if cjk else f"{stat.upper()} {zh_s}"
            if stat in ("avg", "mean"):
                return zh_s if (cjk and len(zh_s) > 2) else f"{zh_s}均"
            pre = {"median": "中位", "max": "峰值", "min": "最低"}.get(stat, stat.upper())
            return f"{pre}{sc}" if cjk else f"{pre} {zh_s}"
        if stat is None:
            return en_s
        ns = {"mean": "avg", "median": "p50"}.get(stat, stat)
        return f"{ns}_{en_s}" if (pre_flag and ns in _QUANTILES) else f"{en_s}_{ns}"

    joined = "_".join(raw)
    if len(joined) <= 18:
        return joined
    cand = "_".join([_WORD_ABBR.get(t, t) for t in low if t not in _FILLERS] or low)
    return cand if len(cand) <= 18 else cand[:17] + "…"


def format_card_metric(value: float | None, unit: str, *, sig_figs: int = 4) -> str:
    if value is None:
        return "—"
    u = compact_metric_unit(unit)
    num = (
        f"{round(value)}"
        if (abs(value) >= 100 and (sig_figs <= 3 or value == round(value)))
        else f"{value:.{sig_figs}g}"
    )
    return f"{num} {u}" if u else num


def format_card_delta(direction: str, gain: float) -> str:
    if abs(gain) <= 0.05:
        return "0%"
    if direction == "lower":
        return f"{'↓' if gain > 0 else '↑'}{format_improvement_percent(abs(gain)).lstrip('+')}"
    return format_improvement_percent(gain)


def pad_cells(text: str, width: int, *, right: bool = False) -> str:
    fill = " " * max(0, width - cell_len(text))
    return f"{fill}{text}" if right else f"{text}{fill}"


_MIN_BASELINE_LABEL_WIDTH = 12


def layout_card_rows(
    rows: Sequence[CardMetricRow | Text], *, inner_width: int = _INNER_WIDTH
) -> tuple[Text, ...]:
    mrows = [r for r in rows if isinstance(r, CardMetricRow)]
    if not mrows:
        return tuple(r for r in rows if isinstance(r, Text))
    show_a = any(r.anchor_id not in ("", BASELINE_ID) for r in mrows)
    cw = max(cell_len(r.condition) for r in mrows)
    lbls = [f"{pad_cells(r.condition, cw)} {r.metric}" if cw else r.metric for r in mrows]
    lw, dw, bdw = (
        max(cell_len(x) for x in lbls),
        max(cell_len(r.delta) for r in mrows),
        max(cell_len(r.baseline_delta) for r in mrows),
    )
    bsuf = f" #{BASELINE_ID}"
    min_baseline_lw = min(lw, _MIN_BASELINE_LABEL_WIDTH)

    gap, vals, ancs, fw, bcw = 0, [""], [""], 0, 0
    for gap, sf, wu, wa, wb in _FIT_STEPS:
        vals = [format_card_metric(r.value, r.unit if wu else "", sig_figs=sf) for r in mrows]
        ancs = [f"#{r.anchor_id}" if (wa and show_a and r.anchor_id) else "" for r in mrows]
        aw = max(cell_len(a) for a in ancs)
        bcw = (bdw + cell_len(bsuf)) if (wb and aw and bdw) else 0
        fw = (
            gap
            + max(cell_len(v) for v in vals)
            + (gap + dw if dw else 0)
            + (1 + aw if aw else 0)
            + (gap + bcw if bcw else 0)
        )
        req_lw = min_baseline_lw if (wb and bcw and gap == 1) else lw
        if req_lw + fw <= inner_width:
            break
    vw, aw, lbud = (
        max(cell_len(v) for v in vals),
        max(cell_len(a) for a in ancs),
        max(0, min(lw, inner_width - fw)),
    )

    aligned: list[Text] = []
    for r, lbl, val, anc in zip(mrows, lbls, vals, ancs, strict=True):
        ft = Text(lbl, no_wrap=True)
        ft.truncate(lbud, overflow="ellipsis")
        line = Text(no_wrap=True)
        line.append(pad_cells(ft.plain, lbud), style=r.value_style)
        line.append(" " * gap + pad_cells(val, vw, right=True), style=r.value_style)
        if dw:
            line.append(" " * gap)
            line.append(pad_cells(r.delta, dw, right=True), style=r.delta_style)
        if aw:
            line.append(f" {pad_cells(anc, aw)}", style="dim")
        if bcw and r.baseline_delta:
            line.append(
                " " * gap + pad_cells(r.baseline_delta, bdw, right=True),
                style=r.baseline_delta_style,
            )
            line.append(bsuf, style="dim")
        line.rstrip()
        aligned.append(line)
    it = iter(aligned)
    return tuple(next(it) if isinstance(r, CardMetricRow) else r for r in rows)


def format_compact_metric_row(row: CardMetricRow) -> Text:
    line = Text(
        f"{f'{row.condition} {row.metric}'.strip()} {format_card_metric(row.value, row.unit)}",
        style=row.value_style,
        no_wrap=True,
    )
    if row.delta:
        line.append(f" {row.delta}", style=row.delta_style)
    if row.anchor_id not in ("", BASELINE_ID):
        line.append(f" #{row.anchor_id}", style="dim")
        if row.baseline_delta:
            line.append(f"  {row.baseline_delta}", style=row.baseline_delta_style)
            line.append(f" #{BASELINE_ID}", style="dim")
    return line


def _fit_candidates(cands: Sequence[str], iw: int, suffix: str = "") -> str:
    if hit := next((c for c in cands if cell_len(c) <= iw), None):
        return hit
    fb = cands[-1]
    if suffix and cell_len(suffix) < iw and fb.endswith(suffix):
        if (bud := iw - cell_len(suffix) - 1) >= 2:
            t = Text(fb[: -len(suffix)].rstrip(), no_wrap=True)
            t.truncate(bud, overflow="ellipsis")
            return f"{t.plain} {suffix}"
        return suffix
    return fb


def format_node_sessions_card_row(
    sessions: Sequence[NodeInnerSession], *, language: UiLanguage, inner_width: int = _INNER_WIDTH
) -> Text:
    live = any(s.live for s in sessions)
    st = f"bold {COLOR_SKY}" if live else "dim"
    pre = ("● 任务 " if live else "任务 ") if language == "zh" else ("● run " if live else "run ")
    names = [s.name for s in sessions]
    if len(names) == 1:
        return Text(_fit_candidates((f"{pre}{names[0]} →",), inner_width, "→"), style=st)
    extra = f"+{len(names) - 1} →"
    cands = [
        f"{pre}{', '.join(names)} →",
        *([f"{pre}{names[0]}, {names[1]} +{len(names) - 2} →"] if len(names) >= 3 else []),
        f"{pre}{names[0]} {extra}",
    ]
    return Text(_fit_candidates(cands, inner_width, extra), style=st)


def bake_node_card(card: RenderedCard) -> BakedCometBox:
    if card.mini:
        st = "bold" if card.selected else ("dim" if card.muted else "")
        row = padded_card_line(
            Text(_norm_title(card.title or card.status_label), style=st, no_wrap=True), card.width
        )
        return bake_comet_box(
            width=card.width,
            height=card.height,
            color=card.color,
            selected=card.selected,
            muted=card.muted,
            working=card.working,
            interior_builder=lambda _: [row],
            header_left=card.header_left,
            header_right=card.header_right,
            header_right_style=card.header_right_style,
        )
    p_cells = (cell_len(card.id_prefix) + 1) if card.id_prefix else 0
    titles: Sequence[str] = card.title_lines or (
        wrap_card_title(card.title, max(8, card.width - 4 - p_cells)) if card.title.strip() else ()
    )
    t_rows = [_format_title_row(card, txt, i == 0) for i, txt in enumerate(titles)]
    b_rows = [padded_card_line(r, card.width) for r in card.body_rows]
    return bake_comet_box(
        width=card.width,
        height=card.height,
        color=card.color,
        selected=card.selected,
        muted=card.muted,
        working=card.working,
        interior_builder=lambda sp: [*t_rows, _format_status_row(card, sp), *b_rows],
        header_left=card.header_left,
        header_right=card.header_right,
        header_right_style=card.header_right_style,
    )


def _format_title_row(card: RenderedCard, text: str, show_prefix: bool) -> Text:
    clean, row = _norm_title(text), Text(no_wrap=True)
    if show_prefix and card.id_prefix:
        bs = (
            f"bold {card.color}"
            if (card.color != "default" and (card.selected or not card.muted))
            else ("dim" if card.muted and not card.selected else "bold")
        )
        row.append(card.id_prefix, style=bs)
        if clean:
            row.append(
                " " + clean, style="bold" if card.selected else ("dim" if card.muted else "")
            )
    else:
        ts = (
            "dim"
            if (card.muted and not card.selected)
            else (f"bold {card.color}" if (card.selected and card.color != "default") else "bold")
        )
        row.append(clean, style=ts)
    return padded_card_line(row, card.width)


def _format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    glyph = spinner if spinner is not None else card.status_glyph
    if card.muted and not card.selected:
        st = "dim"
    elif card.color == "default":
        st = "bold" if (card.selected or spinner is not None) else ""
    elif (
        card.selected
        or spinner is not None
        or card.color in (COLOR_GREEN, COLOR_LIME, COLOR_LAVENDER)
    ):
        st = f"bold {card.color}"
    else:
        st = card.color
    head = Text(f"{glyph} {card.status_label}", style=st, no_wrap=True)
    rs = (
        "dim"
        if (card.muted and not card.selected)
        else (
            f"bold {card.lineage_style}"
            if (card.selected and card.lineage_style != "dim")
            else card.lineage_style
        )
    )
    right = Text(card.lineage_tag, style=rs, no_wrap=True) if card.lineage_tag else Text()
    if card.status_total_label:
        tot = Text(
            card.status_total_label,
            style="dim"
            if (card.muted and not card.selected)
            else ("bold" if card.selected else ""),
            no_wrap=True,
        )
        iw = max(8, card.width - 4)
        ml = max(8, iw - min(right.cell_len, max(4, iw - 10)) - 2) if right.plain else iw
        if head.cell_len + 2 + tot.cell_len <= ml:
            left = Text.assemble(head, "  ", tot)
        else:
            if head.cell_len + 1 + tot.cell_len > ml and tot.cell_len + 4 <= ml:
                head.truncate(ml - 1 - tot.cell_len, overflow="ellipsis")
            left = Text.assemble(head, " ", tot)
    else:
        left = head
    return format_left_right_card_line(left=left, right=right, width=card.width)
