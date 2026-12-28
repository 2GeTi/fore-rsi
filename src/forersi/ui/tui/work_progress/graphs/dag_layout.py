# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure parent-aligned DAG layout, metric card formatters, and pre-baked `RenderedCard` frames."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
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
    improvement_percent,
)
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    BakedCometBox,
    bake_comet_box,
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
    "cell_width",
    "compact_condition_label",
    "filter_distinct_reference_measurements",
    "format_card_delta",
    "format_card_metric",
    "format_compact_metric_row",
    "format_node_sessions_card_row",
    "format_parent_lineage_tag",
    "layout",
    "layout_card_rows",
    "layout_parent_dag",
    "measure_card_natural_width",
    "merge_branch_rows",
    "nodes_equal",
    "select_card_measurements",
    "wire_selection_id",
    "wrap_card_title",
]


@dataclass(frozen=True, slots=True)
class ProvisionalNode:
    """Read-only view projection of an authoring seat working in a pre-node direction/study step."""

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
_SINGLE_LINE_TITLE_MAX_CELLS = 48
CARD_HEIGHT = 5
MAX_CARD_METRIC_ROWS = 3
MAX_BASELINE_CARD_METRIC_ROWS = 8
WATCHDOG_BOX_WIDTH = 20
WATCHDOG_CARD_HEIGHT = 3
WATCHDOG_GUTTER_WIDTH = 5
GUTTER_WIDTH = 12
_COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
ROW_GAP = 1
CANVAS_PAD_X = 2
CANVAS_PAD_Y = 1

STATUS_GLYPHS: dict[DisplayStatus, str] = {
    "pending_confirmation": "◌",
    "approved": "●",
    "rejected": "✕",
    "exploring": "●",
    "queued_for_experiment": "◷",
    "experimenting": "●",
    "blocked": "!",
    "retired": "○",
    "mature": "✓",
}

TRIVIAL_CONDITIONS: frozenset[str] = frozenset({"", "default", "overall", "all", "main"})
STAT_TOKENS: frozenset[str] = frozenset(
    {"p50", "p90", "p95", "p99", "p999", "avg", "mean", "median", "min", "max"}
)
QUANTILE_TOKENS: frozenset[str] = frozenset({"p50", "p90", "p95", "p99", "p999"})
FALLBACK_WORD_ABBREVIATIONS: dict[str, str] = {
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
FILLER_METRIC_WORDS: frozenset[str] = frozenset(
    {"at", "by", "for", "full", "in", "of", "per", "response", "the", "to"}
)
# `(column_gap, significant_figures, show_unit, show_anchor, show_baseline)` tried in order until
# rows fit: the trailing cumulative `#0` column folds first so the net parent change always stays.
CARD_ROW_FIT_STEPS: tuple[tuple[int, int, bool, bool, bool], ...] = (
    (2, 4, True, True, True),
    (1, 4, True, True, True),
    (2, 4, True, True, False),
    (1, 4, True, True, False),
    (1, 3, True, True, False),
    (1, 3, False, True, False),
    (1, 3, False, False, False),
)


@dataclass(frozen=True, slots=True)
class CardMetricRow:
    """One measured metric line on an exploration card, styled but not yet column-aligned.

    `delta` is the net change that colors the row (vs the strongest measured parent, else `#0`)
    and `anchor_id` names what it compares against; `baseline_delta` is the cumulative change vs
    `#0`, filled only when `anchor_id` is a non-`#0` parent so `#0` never prints twice.
    `value_style` colors the condition, metric, and value, `delta_style` colors the signed net
    delta, and `baseline_delta_style` colors the cumulative `#0` delta on the same semantic scale.
    """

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
    """Cached geometry, semantic styles, pre-baked frames, and animation state for one card."""

    node: GraphNode | None
    x: int
    y: int
    height: int
    selected: bool
    color: str
    muted: bool
    id_prefix: str
    title: str
    status_label: str
    status_glyph: str
    lineage_tag: str
    lineage_style: str
    body_rows: tuple[Text, ...]
    working: bool
    width: int = BOX_WIDTH
    mini: bool = False
    header_left: str = ""
    header_right: str = ""
    header_right_style: str = ""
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
) -> tuple[
    dict[object, tuple[int, int]],
    list[tuple[object, object]],
    dict[object, int],
    dict[str, list[str]],
    dict[object, int],
    dict[tuple[object, object], set[tuple[str, str]]],
]:
    """Compute `(positions, edges, heights, parents, depths, edge_lineages)` for `ExplorationItem`s."""
    by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    parents: dict[str, list[str]] = {
        item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
    }
    if not parents:
        return {}, [], {}, parents, {}, {}
    resolved_counts = {
        key: (
            body_row_counts[key]
            if body_row_counts is not None and key in body_row_counts
            else count_default_body_rows(by_id.get(key))
        )
        for key in parents
    }
    return layout_parent_dag(
        parents,
        body_row_counts=resolved_counts,
        column_step=column_step,
        card_height=card_height,
        row_gap=row_gap,
    )


def layout_parent_dag(
    raw_parents: Mapping[str, Sequence[str]],
    *,
    body_row_counts: Mapping[str, int] | None = None,
    column_step: int = _COLUMN_STEP,
    card_height: int = CARD_HEIGHT,
    row_gap: int = ROW_GAP,
) -> tuple[
    dict[object, tuple[int, int]],
    list[tuple[object, object]],
    dict[object, int],
    dict[str, list[str]],
    dict[object, int],
    dict[tuple[object, object], set[tuple[str, str]]],
]:
    """Compute `(positions, edges, heights, parents, depths, edge_lineages)` with shared skip trunks.

    Layout pipeline:
        assign topological `depths` & shared `(parent, depth)` skip-level trunk rails
            --> order each column by parent barycenter (minimizing edge crossings)
            --> 3 symmetric forward/backward PAV V-cycles (keeping trunks horizontally centered)
            --> final forward polish pass & normalize `(CANVAS_PAD_X, CANVAS_PAD_Y)`
    """
    parents: dict[str, list[str]] = {
        key: list(dict.fromkeys(p for p in p_list if p and p != key))
        for key, p_list in raw_parents.items()
    }
    if not parents:
        return {}, [], {}, parents, {}, {}

    columns: dict[int, list[object]] = defaultdict(list)
    depths: dict[object, int] = {}
    for key in TopologicalSorter(parents).static_order():
        depth = max((depths.get(parent, -1) + 1 for parent in parents.get(key, ())), default=0)
        depths[key] = depth
        columns[depth].append(key)

    edges: list[tuple[object, object]] = []
    edge_set: set[tuple[object, object]] = set()
    edge_lineages: dict[tuple[object, object], set[tuple[str, str]]] = defaultdict(set)
    incoming_adj: dict[object, list[object]] = defaultdict(list)
    outgoing_adj: dict[object, list[object]] = defaultdict(list)
    for child, sources in parents.items():
        for parent in sources:
            if parent not in depths:
                depths[parent] = 0
                columns[0].append(parent)
            previous: object = parent
            for depth in range(depths[parent] + 1, depths[child]):
                waypoint = (parent, depth)
                if waypoint not in depths:
                    depths[waypoint] = depth
                    columns[depth].append(waypoint)
                segment = (previous, waypoint)
                if segment not in edge_set:
                    edge_set.add(segment)
                    edges.append(segment)
                    outgoing_adj[previous].append(waypoint)
                    incoming_adj[waypoint].append(previous)
                edge_lineages[segment].add((parent, child))
                previous = waypoint
            final_segment = (previous, child)
            if final_segment not in edge_set:
                edge_set.add(final_segment)
                edges.append(final_segment)
                outgoing_adj[previous].append(child)
                incoming_adj[child].append(previous)
            edge_lineages[final_segment].add((parent, child))

    heights: dict[object, int] = {}
    for key in depths:
        if isinstance(key, tuple):
            heights[key] = 1
        else:
            in_deg = len(incoming_adj.get(key, ()))
            row_count = body_row_counts.get(str(key), 0) if body_row_counts is not None else 1
            base_chrome_rows = 2 if card_height <= 3 else 4
            min_card_h = max(card_height, base_chrome_rows + (row_count or 0))
            in_deg_h = (
                (3 if in_deg <= 3 else in_deg + 1) if card_height <= 3 else 2 * (in_deg // 2) + 3
            )
            heights[key] = max(min_card_h, in_deg_h)

    max_depth = max(columns)
    descendant_sets: dict[object, set[object]] = {}
    for depth in range(max_depth, -1, -1):
        for key in columns[depth]:
            reachable: set[object] = {key} if isinstance(key, str) else set()
            for child in outgoing_adj.get(key, ()):
                reachable |= descendant_sets.get(child, set())
            descendant_sets[key] = reachable
    subtree_weights = {key: len(nodes) for key, nodes in descendant_sets.items()}

    def order_barycenter_tie_group(group: list[object], *, flip_parity: bool) -> list[object]:
        weights = [subtree_weights.get(k, 0) for k in group]
        if len(group) <= 1 or max(weights, default=0) <= min(weights, default=0):
            return sorted(group, key=node_sort_key)
        trunks = sorted(
            (k for k in group if subtree_weights.get(k, 0) > 1),
            key=lambda k: (-subtree_weights.get(k, 0), node_sort_key(k)),
        )
        leaves = sorted(
            (k for k in group if subtree_weights.get(k, 0) <= 1),
            key=node_sort_key,
        )
        centered_trunks: list[object] = []
        for idx, trunk in enumerate(trunks):
            if (idx % 2 == 0) != flip_parity:
                centered_trunks.append(trunk)
            else:
                centered_trunks.insert(0, trunk)
        split = (len(leaves) + (1 if flip_parity else 0)) // 2
        return [*leaves[:split], *centered_trunks, *leaves[split:]]

    columns[0].sort(key=node_sort_key)
    order_rank: dict[object, float] = {key: float(idx) for idx, key in enumerate(columns[0])}
    for depth in range(1, max_depth + 1):
        col = columns[depth]
        barycenters = {
            key: (
                round(sum(order_rank[src] for src in incoming_adj[key]) / len(incoming_adj[key]), 6)
                if incoming_adj.get(key)
                else float("inf")
            )
            for key in col
        }
        tie_groups: dict[float, list[object]] = defaultdict(list)
        for key in col:
            tie_groups[barycenters[key]].append(key)
        ordered_col: list[object] = []
        for bary in sorted(tie_groups):
            ordered_col.extend(
                order_barycenter_tie_group(tie_groups[bary], flip_parity=(depth % 2 == 1))
            )
        columns[depth] = ordered_col
        for idx, key in enumerate(ordered_col):
            order_rank[key] = float(idx)

    y_coords: dict[object, int] = {}
    cursor = 0
    for key in columns[0]:
        y_coords[key] = cursor
        cursor += heights[key] + row_gap

    for _cycle in range(3):
        for depth in range(1, max_depth + 1):
            desired = {
                key: sum(node_midpoint(y_coords[src], heights[src]) for src in incoming_adj[key])
                / len(incoming_adj[key])
                for key in columns[depth]
                if incoming_adj.get(key)
            }
            y_coords.update(
                _place_column_toward_targets(columns[depth], heights, desired, row_gap=row_gap)
            )
        for depth in range(max_depth - 1, -1, -1):
            desired_parents: dict[object, float] = {}
            for key in columns[depth]:
                children = outgoing_adj.get(key, ())
                if children:
                    child_mids = [node_midpoint(y_coords[ch], heights[ch]) for ch in children]
                    bbox_mid = (min(child_mids) + max(child_mids)) / 2.0
                    total_w = sum(max(1, subtree_weights.get(ch, 1)) for ch in children)
                    weighted_mid = (
                        sum(
                            node_midpoint(y_coords[ch], heights[ch])
                            * max(1, subtree_weights.get(ch, 1))
                            for ch in children
                        )
                        / total_w
                    )
                    desired_parents[key] = 0.5 * bbox_mid + 0.5 * weighted_mid
                else:
                    desired_parents[key] = float(node_midpoint(y_coords[key], heights[key]))
            y_coords.update(
                _place_column_toward_targets(
                    columns[depth], heights, desired_parents, row_gap=row_gap
                )
            )

    for depth in range(1, max_depth + 1):
        desired_final: dict[object, float] = {}
        for key in columns[depth]:
            sources = incoming_adj.get(key, ())
            children = outgoing_adj.get(key, ())
            if isinstance(key, tuple) and sources:
                src = sources[0]
                desired_final[key] = float(node_midpoint(y_coords[src], heights[src]))
            elif sources and not children:
                desired_final[key] = sum(
                    node_midpoint(y_coords[src], heights[src]) for src in sources
                ) / len(sources)
            else:
                desired_final[key] = float(node_midpoint(y_coords[key], heights[key]))
        y_coords.update(
            _place_column_toward_targets(columns[depth], heights, desired_final, row_gap=row_gap)
        )

    min_y = min(y_coords.values(), default=0)
    shift_y = CANVAS_PAD_Y - min_y
    positions = {
        key: (CANVAS_PAD_X + depths[key] * column_step, y + shift_y) for key, y in y_coords.items()
    }
    return positions, edges, heights, parents, depths, edge_lineages


def _place_column_toward_targets(
    column: Sequence[object],
    heights: dict[object, int],
    desired_centers: dict[object, float],
    *,
    row_gap: int = ROW_GAP,
) -> dict[object, int]:
    """Place `column` items near `desired_centers` without overlap via colliding-block centering."""
    blocks: list[list[object]] = []
    block_starts: list[float] = []

    def block_span(members: Sequence[object]) -> int:
        return sum(heights[m] for m in members) + row_gap * (len(members) - 1)

    def ideal_block_start(members: Sequence[object]) -> float:
        offsets: list[tuple[int, object]] = []
        offset = 0
        for member in members:
            offsets.append((offset, member))
            offset += heights[member] + row_gap
        deltas = [
            desired_centers[member] - (rel_y + heights[member] // 2)
            for rel_y, member in offsets
            if member in desired_centers
        ]
        return sum(deltas) / len(deltas) if deltas else 0.0

    for key in column:
        blocks.append([key])
        block_starts.append(ideal_block_start(blocks[-1]))
        while len(blocks) >= 2:
            prev_end = block_starts[-2] + block_span(blocks[-2]) + row_gap
            if prev_end <= block_starts[-1]:
                break
            merged = blocks[-2] + blocks[-1]
            blocks[-2:] = [merged]
            block_starts[-2:] = [ideal_block_start(merged)]

    ys: dict[object, int] = {}
    prev_bottom: int | None = None
    for members, start in zip(blocks, block_starts, strict=True):
        cursor = round(start)
        if prev_bottom is not None:
            cursor = max(cursor, prev_bottom + row_gap)
        for member in members:
            ys[member] = cursor
            cursor += heights[member] + row_gap
        prev_bottom = cursor - row_gap
    return ys


def merge_branch_rows(target_y: int, target_height: int, count: int) -> list[int]:
    """Return `count` symmetric attachment rows on the merge bus centered around `target_y`'s midpoint."""
    center = node_midpoint(target_y, target_height)
    if count <= 1:
        return [center]
    if count == 2:
        return [center - 1, center + 1]
    if count == 3:
        return [center - 1, center, center + 1]
    interior = max(1, target_height - 2)
    start_offset = 1 + max(0, (interior - count) // 2)
    return [target_y + min(interior, start_offset + idx) for idx in range(count)]


def _graph_node_identity(node: GraphNode | None) -> str | None:
    """Return a canonical identity string across `ExplorationItem`, `ProvisionalNode`, `Path`, and sidecar nodes."""
    if node is None:
        return None
    if isinstance(node, ExplorationItem):
        return f"item:{node.exploration_id}" if node.exploration_id is not None else None
    if isinstance(node, ProvisionalNode):
        root_agent = node.prior_agents[0] if node.prior_agents else node.agent
        prefix, seat, _ = parse_member_seat_and_generation(root_agent)
        clean_prefix = prefix.strip().lower()
        if seat > 0:
            return f"prov:{node.workgroup}/{clean_prefix}:{seat}"
        return f"prov:{node.workgroup}/{clean_prefix}"
    if isinstance(node, (KnowledgeCardNode, CheckerVerdictNode)):
        return node.node_key
    if isinstance(node, WatchdogAuditNode):
        return f"wd:{node.report_path}"
    if isinstance(node, Path):
        return f"wd:{node}"
    return None


def wire_selection_id(node: GraphNode | None) -> str | None:
    """Return the wire-lineage token highlighted when `node` is selected in `ExplorationGraph`."""
    if node is None:
        return None
    if isinstance(node, ExplorationItem):
        return node.exploration_id
    if isinstance(node, (KnowledgeCardNode, CheckerVerdictNode, WatchdogAuditNode)):
        return node.node_key
    if isinstance(node, Path):
        return f"wd:{node.name}"
    return None


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    """Return whether two `GraphNode` values identify the same graph entity."""
    if left is None or right is None:
        return left is right
    left_id = _graph_node_identity(left)
    right_id = _graph_node_identity(right)
    if left_id is not None and right_id is not None:
        return left_id == right_id
    return left == right


def node_sort_key(node: object) -> tuple[int, int, str]:
    """Sort numeric exploration and `chk:<id>` IDs naturally ahead of lexical IDs and waypoints."""
    if isinstance(node, str):
        bare = node.removeprefix("chk:")
        if bare.isdecimal():
            return (0, int(bare), "")
        return (1, 0, node)
    return (2, 0, repr(node))


def _select_lead_measurement(
    measurements: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline] | None = None,
) -> ExperimentMetricResult:
    """Return the condition's primary metric following `#0` `baselines` declaration order."""
    if baselines:
        baseline_rank = {key: idx for idx, key in enumerate(baselines)}
        compact_metric_rank: dict[tuple[str, str], int] = {}
        headline_metric_rank: dict[str, int] = {}
        seen_conditions: set[str] = set()
        for idx, key in enumerate(baselines):
            cond_key = compact_condition_label(key[0]) or key[0]
            metric_low = key[1].strip().lower()
            compact_metric_rank.setdefault((cond_key, metric_low), idx)
            if cond_key not in seen_conditions:
                seen_conditions.add(cond_key)
                headline_metric_rank.setdefault(metric_low, idx)

        def rank_key(pair: tuple[int, ExperimentMetricResult]) -> tuple[int, int, int, int]:
            pos, m = pair
            exact = baseline_rank.get(comparison_key(m), len(baseline_rank))
            cond_k = compact_condition_label(m.condition) or m.condition
            metric_k = m.metric.strip().lower()
            by_cond_metric = compact_metric_rank.get((cond_k, metric_k), len(baseline_rank))
            by_headline = headline_metric_rank.get(metric_k, len(baseline_rank))
            return (exact, by_cond_metric, by_headline, pos)

        return min(enumerate(measurements), key=rank_key)[1]
    return measurements[0]


def select_card_measurements(
    measurements: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    *,
    is_baseline: bool,
    max_rows: int = MAX_CARD_METRIC_ROWS,
    allow_reference: bool = False,
    condition_priority: Mapping[str, tuple[int, int]] | None = None,
) -> list[ExperimentMetricResult]:
    """Select `1..max_rows` card metrics preserving `#0` primary metric order and top movers."""
    if not measurements or max_rows <= 0:
        return []
    baseline_rank = {key: idx for idx, key in enumerate(baselines)}
    condition_rank: dict[str, int] = {}
    for idx, key in enumerate(baselines):
        cond_key = compact_condition_label(key[0]) or key[0]
        condition_rank.setdefault(cond_key, idx)

    by_condition: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    for m in measurements:
        cond_key = compact_condition_label(m.condition) or m.condition
        by_condition[cond_key].append(m)

    ordered_conditions = sorted(
        enumerate(by_condition.items()),
        key=lambda pair: (condition_rank.get(pair[1][0], len(condition_rank)), pair[0]),
    )

    if len(ordered_conditions) >= 2:
        candidates_per_cond: list[tuple[int, float | None, ExperimentMetricResult]] = []
        for cond_order, (_, (_, cond_ms)) in enumerate(ordered_conditions):
            lead = _select_lead_measurement(cond_ms, baselines)
            if is_baseline or not baselines:
                candidates_per_cond.append((cond_order, None, lead))
                continue
            scored = [
                (gain, m)
                for m in cond_ms
                if (
                    gain := improvement_percent(
                        m,
                        baselines.get(comparison_key(m)),
                        allow_reference=allow_reference,
                    )
                )
                is not None
            ]
            if not scored:
                candidates_per_cond.append((cond_order, None, lead))
                continue
            lead_gain = improvement_percent(
                lead,
                baselines.get(comparison_key(lead)),
                allow_reference=allow_reference,
            )
            if lead.value is not None:
                candidates_per_cond.append((cond_order, lead_gain, lead))
            else:
                best_gain, best_m = max(
                    scored,
                    key=lambda pair: (pair[0] > 0.05, abs(pair[0]), pair[0]),
                )
                candidates_per_cond.append((cond_order, best_gain, best_m))

        if is_baseline and len(candidates_per_cond) > max_rows and condition_priority:
            top_base = sorted(
                candidates_per_cond,
                key=lambda entry: (
                    *condition_priority.get(
                        compact_condition_label(entry[2].condition) or entry[2].condition,
                        (0, 0),
                    ),
                    -entry[0],
                ),
                reverse=True,
            )[:max_rows]
            top_base.sort(key=lambda entry: entry[0])
            return [m for _, _, m in top_base]

        if is_baseline or not baselines or len(candidates_per_cond) <= max_rows:
            return [m for _, _, m in candidates_per_cond[:max_rows]]

        moving = [
            entry for entry in candidates_per_cond if entry[1] is not None and abs(entry[1]) > 0.05
        ]
        unscored = [entry for entry in candidates_per_cond if entry[1] is None]
        flat = [
            entry for entry in candidates_per_cond if entry[1] is not None and abs(entry[1]) <= 0.05
        ]
        if len(moving) >= max_rows:
            top_moving = sorted(
                moving,
                key=lambda entry: (
                    (entry[1] or 0.0) > 0.05,
                    abs(entry[1] or 0.0),
                    -entry[0],
                ),
                reverse=True,
            )[:max_rows]
            top_moving.sort(key=lambda entry: entry[0])
            return [m for _, _, m in top_moving]
        picked = [*moving, *unscored, *flat][:max_rows]
        picked.sort(key=lambda entry: entry[0])
        return [m for _, _, m in picked]

    only_group = ordered_conditions[0][1][1]
    canonical_group = sorted(
        enumerate(only_group),
        key=lambda pair: (baseline_rank.get(comparison_key(pair[1]), len(baseline_rank)), pair[0]),
    )
    ordered_ms = [m for _, m in canonical_group]
    lead = ordered_ms[0]
    if is_baseline or not baselines or len(ordered_ms) == 1:
        return ordered_ms[:max_rows]

    scored_single = [
        (gain, m)
        for m in ordered_ms
        if (
            gain := improvement_percent(
                m,
                baselines.get(comparison_key(m)),
                allow_reference=allow_reference,
            )
        )
        is not None
    ]
    if not scored_single:
        return [lead]
    lead_gain_single = improvement_percent(
        lead,
        baselines.get(comparison_key(lead)),
        allow_reference=allow_reference,
    )
    rest = sorted(
        (pair for pair in scored_single if pair[1] is not lead),
        key=lambda pair: (pair[0] > 0.05, abs(pair[0]), pair[0]),
        reverse=True,
    )
    if (
        lead_gain_single is not None
        and abs(lead_gain_single) <= 0.05
        and any(abs(g) > 0.05 for g, _ in rest)
    ):
        ordered = [m for _, m in rest[:max_rows]]
        return ordered
    ordered = [lead]
    for _, m in rest:
        if len(ordered) >= max_rows:
            break
        ordered.append(m)
    return ordered


_LEADING_CJK_PUNCT: frozenset[str] = frozenset("（《【「『“‘")
_TRAILING_CJK_PUNCT: frozenset[str] = frozenset("，、。；：！？）》】」』”’…")
_CJK_ADJACENT_SPACE_RE = re.compile(
    r"(?<=[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af])"
    r"\s+"
    r"(?=[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af])"
)


def _is_cjk_ideograph(ch: str) -> bool:
    """Return whether `ch` is a CJK ideograph, Kana, or Hangul glyph that joins without spaces."""
    code = ord(ch)
    return (
        0x2E80 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _normalize_card_title(title: str) -> str:
    """Collapse title whitespace while joining adjacent CJK glyphs without artificial spaces."""
    collapsed = " ".join(title.split())
    if not collapsed:
        return ""
    return _CJK_ADJACENT_SPACE_RE.sub("", collapsed)


def _is_ascii_title_word_char(ch: str) -> bool:
    """Return whether `ch` belongs to an indivisible ASCII word, number, or `#ID` token."""
    return ch.isascii() and (ch.isalnum() or ch in "_#./+-=:")


def _tokenize_title_units(clean_title: str) -> list[tuple[str, bool]]:
    """Split `clean_title` into `(token, space_before)` units with CJK kinsoku punctuation binding."""
    units: list[tuple[str, bool]] = []
    idx = 0
    n = len(clean_title)
    need_space = False
    while idx < n:
        ch = clean_title[idx]
        if ch == " ":
            need_space = True
            idx += 1
            continue
        start = idx
        while idx < n and clean_title[idx] in _LEADING_CJK_PUNCT:
            idx += 1
        if idx < n:
            if _is_ascii_title_word_char(clean_title[idx]):
                while idx < n and _is_ascii_title_word_char(clean_title[idx]):
                    idx += 1
            else:
                idx += 1
        while idx < n and clean_title[idx] in _TRAILING_CJK_PUNCT:
            idx += 1
        tok = clean_title[start:idx]
        prev_tok = units[-1][0] if units else ""
        keep_space = (
            need_space
            and bool(prev_tok)
            and not (_is_cjk_ideograph(prev_tok[-1]) and _is_cjk_ideograph(tok[0]))
        )
        units.append((tok, keep_space))
        need_space = False
    return units


def _join_title_units(units: Sequence[tuple[str, bool]]) -> str:
    """Rejoin `(token, space_before)` units, keeping spaces strictly on non-CJK word boundaries."""
    parts: list[str] = []
    for idx, (tok, sp) in enumerate(units):
        if (
            idx > 0
            and sp
            and parts
            and not (_is_cjk_ideograph(parts[-1][-1]) and _is_cjk_ideograph(tok[0]))
        ):
            parts.append(" ")
        parts.append(tok)
    return "".join(parts)


def _split_oversized_title_units(
    raw_units: Sequence[tuple[str, bool]],
    inner_width: int,
) -> list[tuple[str, bool]]:
    """Split any single token wider than `inner_width` at full codepoint cell boundaries."""
    units: list[tuple[str, bool]] = []
    for tok, sp in raw_units:
        if cell_width(tok) <= inner_width:
            units.append((tok, sp))
            continue
        cur = ""
        first_chunk = True
        for ch in tok:
            if cur and cell_width(cur + ch) > inner_width:
                units.append((cur, sp if first_chunk else False))
                cur = ch
                first_chunk = False
            else:
                cur += ch
        if cur:
            units.append((cur, sp if first_chunk else False))
    return units


def _pack_title_unit_spans(
    units: Sequence[tuple[str, bool]],
    inner_width: int,
) -> list[tuple[int, int]]:
    """Greedily fill each line up to `inner_width` cells, avoiding a 1-character 2nd-line orphan."""
    if not units:
        return []
    spans: list[tuple[int, int]] = []
    line_start = 0
    line_cells = 0
    for idx, (tok, sp) in enumerate(units):
        tok_cells = cell_width(tok)
        sep_cells = 1 if (idx > line_start and sp) else 0
        if idx > line_start and line_cells + sep_cells + tok_cells > inner_width:
            spans.append((line_start, idx))
            line_start = idx
            line_cells = tok_cells
        else:
            line_cells += sep_cells + tok_cells
    spans.append((line_start, len(units)))

    # Stage: when a 2-line title drops a lone 1-character tail (`< 4` cells) onto line 2, pull one
    # trailing unit from line 1 only if line 1 still fills `inner_width - 4` cells without gap.
    if len(spans) == 2:
        (s0, e0), (s1, e1) = spans
        if e0 - s0 >= 2 and cell_width(_join_title_units(units[s1:e1])) < 4:
            cand_line1 = _join_title_units(units[s0 : e0 - 1])
            cand_line2 = _join_title_units(units[e0 - 1 : e1])
            if cell_width(cand_line2) <= inner_width and cell_width(cand_line1) >= inner_width - 4:
                spans = [(s0, e0 - 1), (e0 - 1, e1)]
    return spans


def wrap_card_title(
    title: str,
    inner_width: int,
    *,
    max_lines: int = 2,
) -> tuple[str, ...]:
    """Wrap `title` naturally across `1..max_lines` full-width lines within `inner_width` cells."""
    clean = _normalize_card_title(title)
    if not clean:
        return ("",)
    safe_inner = max(8, inner_width)
    if max_lines <= 1 or cell_width(clean) <= safe_inner:
        fitted = Text(clean, no_wrap=True)
        if fitted.cell_len > safe_inner:
            fitted.truncate(safe_inner, overflow="ellipsis")
        return (fitted.plain,)
    units = _split_oversized_title_units(_tokenize_title_units(clean), safe_inner)
    spans = _pack_title_unit_spans(units, safe_inner)
    if len(spans) <= max_lines:
        return tuple(_join_title_units(units[s:e]) for s, e in spans)
    kept = [_join_title_units(units[s:e]) for s, e in spans[: max_lines - 1]]
    tail = Text(_join_title_units(units[spans[max_lines - 1][0] :]), no_wrap=True)
    tail.truncate(safe_inner, overflow="ellipsis")
    kept.append(tail.plain)
    return tuple(kept)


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
    """Return the outer card width needed for untruncated rows, clamped to `[min_width, max_width]`."""
    clean_title = _normalize_card_title(title)
    title_label = f"{id_prefix} {clean_title}".strip() if id_prefix else clean_title
    title_cells = cell_width(title_label)
    max_inner = max(8, max_width - 4)
    min_inner = max(8, min_width - 4)
    scaled_title_cap = max(
        _SINGLE_LINE_TITLE_MAX_CELLS,
        _SINGLE_LINE_TITLE_MAX_CELLS * max_width // MAX_ELASTIC_BOX_WIDTH,
    )
    title_cap = max(min_inner, min(max_inner, scaled_title_cap))
    title_inner = min(title_cells, title_cap)

    status_left = cell_width(f"{status_glyph} {status_label}".strip())
    lineage_cells = cell_width(lineage_tag) if lineage_tag else 0
    status_inner = status_left + (3 + lineage_cells if lineage_cells else 0)
    body_inner = max((row.cell_len for row in body_rows), default=0)
    left_rail_cells = (cell_width(header_left) + 4) if header_left else 0
    right_rail_cells = (cell_width(owner_tag) + 4) if owner_tag else 0
    rail_outer = (
        left_rail_cells + right_rail_cells + 4 if (left_rail_cells or right_rail_cells) else 0
    )
    desired_outer = max(
        title_inner + 4,
        status_inner + 4,
        body_inner + 4,
        rail_outer,
    )
    return min(max_width, max(min_width, desired_outer))


def filter_distinct_reference_measurements(
    valid_rows: Sequence[ExperimentMetricResult],
    reference_rows: Sequence[ExperimentMetricResult],
) -> list[ExperimentMetricResult]:
    """Drop `reference` rows duplicating an existing `valid` row's metric, formatted value, and scope.

    Eliminates duplicate 4-blue + 4-orange `#0` rows when a screen calibration produces the exact
    same metric names and formatted numbers as canonical `#0`, while retaining reference rows whose
    formatted value or explicit applicability `scope` genuinely differs from canonical rows.
    """
    if not valid_rows or not reference_rows:
        return list(reference_rows)

    def _norm_scope(raw_scope: str | None) -> str:
        clean = (raw_scope or "").strip().lower()
        return "" if clean == "global" else clean

    valid_sigs = {
        (
            m.metric.strip().lower(),
            format_card_metric(m.value, m.unit),
            _norm_scope(m.scope),
        )
        for m in valid_rows
        if m.value is not None
    }
    return [
        m
        for m in reference_rows
        if m.value is not None
        and (
            m.metric.strip().lower(),
            format_card_metric(m.value, m.unit),
            _norm_scope(m.scope),
        )
        not in valid_sigs
    ]


def count_default_body_rows(item: ExplorationItem | None) -> int:
    """Estimate the number of phase + metric rows for `item` when `layout()` runs standalone."""
    if item is None:
        return 1
    has_phase = bool(
        item.started_at_seconds is not None
        or item.total_experiment_seconds() > 0
        or not item.reused_from
    )
    phase_extra = 1 if has_phase else 0
    valid = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    raw_ref = [m for m in item.measurements if m.status == "reference" and m.value is not None]
    ref = filter_distinct_reference_measurements(valid, raw_ref)
    is_base = item.exploration_id == "0"
    if is_base:
        valid_count = (
            len(select_card_measurements(valid, {}, is_baseline=True, max_rows=5)) if valid else 0
        )
        valid_headline_metrics = {m.metric for m in valid}
        primary_ref = [m for m in ref if m.metric in valid_headline_metrics] if valid else ref
        ref_count = (
            len(
                select_card_measurements(
                    primary_ref or ref,
                    {},
                    is_baseline=True,
                    max_rows=max(0, MAX_BASELINE_CARD_METRIC_ROWS - valid_count),
                    allow_reference=True,
                )
            )
            if ref
            else 0
        )
        total_base = valid_count + ref_count
        return (total_base + phase_extra) if total_base > 0 else 1
    valid_count = len(select_card_measurements(valid, {}, is_baseline=True)) if valid else 0
    if valid_count >= MAX_CARD_METRIC_ROWS or not ref:
        return (valid_count + phase_extra) if valid_count > 0 else 1
    valid_conds = {compact_condition_label(m.condition) or m.condition for m in valid}
    distinct_ref = [
        m for m in ref if (compact_condition_label(m.condition) or m.condition) not in valid_conds
    ]
    ref_count = (
        len(
            select_card_measurements(
                distinct_ref or ref,
                {},
                is_baseline=True,
                max_rows=MAX_CARD_METRIC_ROWS - min(valid_count, 1),
                allow_reference=True,
            )
        )
        if (distinct_ref or not valid)
        else 0
    )
    total = min(MAX_CARD_METRIC_ROWS, valid_count + ref_count)
    return (total + phase_extra) if total > 0 else 1


def format_parent_lineage_tag(
    parent_ids: Sequence[str],
    *,
    max_cells: int,
    language: UiLanguage,
) -> str:
    """Format parent `#ID`s (`源自 #1, #3, #7` / `from #1, #3, #7`) without chopping any ID."""
    refs = [f"#{pid}" for pid in parent_ids if pid]
    if not refs:
        return ""
    prefix = "源自 " if language == "zh" else "from "
    spaced = prefix + ", ".join(refs)
    if Text(spaced, no_wrap=True).cell_len <= max_cells:
        return spaced
    compact = prefix + " ".join(refs)
    if Text(compact, no_wrap=True).cell_len <= max_cells:
        return compact
    for count in range(len(refs) - 1, 0, -1):
        truncated = f"{prefix}{' '.join(refs[:count])} …"
        if Text(truncated, no_wrap=True).cell_len <= max_cells:
            return truncated
    single_prefixed = f"{prefix}{refs[0]}" + (" …" if len(refs) > 1 else "")
    if Text(single_prefixed, no_wrap=True).cell_len <= max_cells:
        return single_prefixed
    bare_joined = " ".join(refs)
    if Text(bare_joined, no_wrap=True).cell_len <= max_cells:
        return bare_joined
    return refs[0] + (" …" if len(refs) > 1 else "")


def compact_condition_label(condition: str) -> str:
    """Extract a concise condition tag (`C=16`, `c32`, `bs=4`) for compact node card footers."""
    cleaned = re.sub(r"\s*[（(][^（）()]*[)）]", "", condition).strip()
    if cleaned.lower() in TRIVIAL_CONDITIONS:
        return ""
    if Text(cleaned).cell_len <= 6 and " " not in cleaned:
        return cleaned
    if kv_match := re.search(r"(?<![A-Za-z0-9])([A-Za-z]{1,4}=\d+)(?![A-Za-z0-9])", cleaned):
        return kv_match.group(1)
    if tag_match := re.search(
        r"(?:^|[-_\s])((?:c|bs|tp|dp|ep|pp|b|n|k)\d+)(?:$|[-_\s])",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return tag_match.group(1)
    first_segment = re.split(r"[-_\s/]+", cleaned)[0]
    fitted = Text(first_segment or cleaned, no_wrap=True)
    if fitted.cell_len > 6:
        fitted.truncate(6, overflow="ellipsis")
    return fitted.plain


def abbreviate_metric_name(metric: str, language: UiLanguage) -> str:
    """Shorten known verbose telemetry names while keeping domain identifiers (`overall_score`) whole."""
    cleaned = re.sub(r"\s*[（(][^（）()]*[)）]", "", metric).strip()
    if not cleaned:
        return ""
    if any("\u4e00" <= ch <= "\u9fff" for ch in cleaned):
        cjk = Text("".join(cleaned.split()), no_wrap=True)
        if cjk.cell_len > 14:
            cjk.truncate(14, overflow="ellipsis")
        return cjk.plain

    raw_tokens = [tok for tok in re.split(r"[_/\-\s]+", cleaned) if tok]
    lower_tokens = [tok.lower() for tok in raw_tokens]
    if len(lower_tokens) == 3 and lower_tokens[:2] == ["pass", "at"]:
        return f"pass@{raw_tokens[2]}"

    stat: str | None = None
    stat_was_prefix = False
    stem_tokens = lower_tokens
    if len(stem_tokens) >= 2 and stem_tokens[0] in STAT_TOKENS:
        stat = stem_tokens[0]
        stat_was_prefix = True
        stem_tokens = stem_tokens[1:]
    elif len(stem_tokens) >= 2 and stem_tokens[-1] in STAT_TOKENS:
        stat = stem_tokens[-1]
        stem_tokens = stem_tokens[:-1]

    stem_set = set(stem_tokens)
    zh_stem: str | None = None
    en_stem: str | None = None

    if "qps" in stem_set:
        zh_stem, en_stem = "QPS", "qps"
    elif "throughput" in stem_set or "tps" in stem_set:
        if stem_set & {"request", "requests", "req"}:
            zh_stem, en_stem = "请求吞吐", "req_tput"
        elif stem_set & {"total", "tot"}:
            zh_stem, en_stem = "总吞吐", "tot_tput"
        elif stem_set & {"prompt", "prefill", "input", "in"}:
            zh_stem, en_stem = "预填吞吐", "in_tput"
        elif stem_set & {"output", "out", "generation", "gen", "decode"}:
            zh_stem, en_stem = "输出吞吐", "out_tput"
        else:
            zh_stem, en_stem = "吞吐", "tput"
    elif "interactivity" in stem_set:
        zh_stem, en_stem = "交互", ("inter" if stat else "interact")
    elif stem_tokens in (["ttft"], ["time", "to", "first", "token"]):
        zh_stem, en_stem = "TTFT", "ttft"
    elif stem_tokens in (["itl"], ["inter", "token", "latency"]):
        zh_stem, en_stem = "ITL", "itl"
    elif stem_tokens in (["tpot"], ["time", "per", "output", "token"]):
        zh_stem, en_stem = "TPOT", "tpot"
    elif "latency" in stem_set or "lat" in stem_set:
        if "kernel" in stem_set and stat is None:
            zh_stem, en_stem = "内核延迟", "kern_lat"
        elif "e2e" in stem_set and stat is None:
            zh_stem, en_stem = "总延迟", "e2e_lat"
        else:
            zh_stem, en_stem = "延迟", "lat"
    elif stem_set & {"bandwidth", "bw"}:
        has_mem = bool(stem_set & {"memory", "mem", "hbm"})
        zh_stem, en_stem = "带宽", ("mem_bw" if has_mem else "bw")
    elif stem_set & {"memory", "vram", "rss"}:
        zh_stem = "显存" if (stem_set & {"vram", "gpu", "hbm"}) else "内存"
        en_stem = "mem"
    elif stem_set & {"accuracy", "acc"}:
        zh_stem, en_stem = "准确率", "acc"
    elif stem_tokens in (["accept", "length"], ["acceptance", "length"]):
        zh_stem, en_stem = "接受步长", "acc_len"
    elif "speedup" in stem_set:
        zh_stem, en_stem = "加速比", "speedup"
    elif stem_tokens in (["runtime"], ["duration"], ["elapsed"], ["wall", "time"], ["time"]):
        zh_stem, en_stem = "耗时", "time"

    if zh_stem is not None and en_stem is not None:
        if language == "zh":
            return combine_zh_metric_stat(zh_stem, stat)
        return combine_en_metric_stat(en_stem, stat, stat_was_prefix=stat_was_prefix)

    joined = "_".join(raw_tokens)
    if len(joined) <= 18:
        return joined
    shortened = [
        FALLBACK_WORD_ABBREVIATIONS.get(tok, tok)
        for tok in lower_tokens
        if tok not in FILLER_METRIC_WORDS
    ]
    candidate = "_".join(shortened or lower_tokens)
    if len(candidate) <= 18:
        return candidate
    return candidate[:17] + "…"


def combine_zh_metric_stat(stem: str, stat: str | None) -> str:
    """Attach a quantile (`P95`) or summary (`均`) qualifier onto a Chinese or acronym `stem`."""
    if stat is None:
        return stem
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in stem)
    short_cjk = stem[-2:] if has_cjk and len(stem) > 2 else stem
    if stat in QUANTILE_TOKENS:
        q = stat.upper()
        return f"{q}{short_cjk}" if has_cjk else f"{q} {stem}"
    if stat in ("avg", "mean"):
        if has_cjk and len(stem) > 2:
            return stem
        return f"{stem}均"
    prefix = {"median": "中位", "max": "峰值", "min": "最低"}.get(stat, stat.upper())
    return f"{prefix}{short_cjk}" if has_cjk else f"{prefix} {stem}"


def combine_en_metric_stat(stem: str, stat: str | None, *, stat_was_prefix: bool) -> str:
    """Attach a quantile or summary `stat` onto an English `stem` (`p95_inter`, `ttft_avg`)."""
    if stat is None:
        return stem
    norm_stat = {"mean": "avg", "median": "p50"}.get(stat, stat)
    if stat_was_prefix and norm_stat in QUANTILE_TOKENS:
        return f"{norm_stat}_{stem}"
    return f"{stem}_{norm_stat}"


def format_card_metric(value: float | None, unit: str, *, sig_figs: int = 4) -> str:
    """Format `(value, unit)` compactly (`1250 tok/s`, `28.4 us`) for node card footers."""
    if value is None:
        return "—"
    compact_unit = compact_metric_unit(unit)
    if abs(value) >= 100 and (sig_figs <= 3 or value == round(value)):
        num = f"{round(value)}"
    else:
        num = f"{value:.{sig_figs}g}"
    return f"{num} {compact_unit}" if compact_unit else num


def format_card_delta(direction: str, gain: float) -> str:
    """Format one signed card delta (`+0.92%`, `↓12.4%` for a faster lower-is-better metric, `0%`)."""
    if abs(gain) <= 0.05:
        return "0%"
    if direction == "lower":
        arrow = "↓" if gain > 0 else "↑"
        return f"{arrow}{format_improvement_percent(abs(gain)).lstrip('+')}"
    return format_improvement_percent(gain)


def layout_card_rows(
    rows: Sequence[CardMetricRow | Text],
    *,
    inner_width: int = _INNER_WIDTH,
) -> tuple[Text, ...]:
    """Align one card's metric rows into `<label>  <value>  <delta> #anchor  <cumulative> #0` columns.

    Called by `ExplorationGraph.card_body_rows` once per card so the 1-3 rows share column
    widths. Anchor IDs appear only when some row compares against a non-`#0` node, and the
    right-aligned cumulative `#0` column only on rows whose anchor is such a parent (other rows
    leave it blank). When rows overflow `inner_width`, columns shrink in readability order
    (`CARD_ROW_FIT_STEPS`: gaps, the cumulative column, significant figures, units, anchors) and
    finally the metric label is ellipsized, so the signed net delta always survives narrow 75%
    cards. Plain stage or status `Text` rows pass through as-is.
    """
    metric_rows = [row for row in rows if isinstance(row, CardMetricRow)]
    if not metric_rows:
        return tuple(row for row in rows if isinstance(row, Text))
    show_anchor = any(row.anchor_id not in ("", BASELINE_ID) for row in metric_rows)
    condition_width = max(cell_width(row.condition) for row in metric_rows)
    labels = [
        f"{pad_cells(row.condition, condition_width)} {row.metric}"
        if condition_width
        else row.metric
        for row in metric_rows
    ]
    label_width = max(cell_width(label) for label in labels)
    delta_width = max(cell_width(row.delta) for row in metric_rows)
    baseline_delta_width = max(cell_width(row.baseline_delta) for row in metric_rows)
    baseline_suffix = f" #{BASELINE_ID}"

    gap, values, anchors, fixed_width, baseline_column_width = 0, [""], [""], 0, 0
    for gap, sig_figs, with_unit, with_anchor, with_baseline in CARD_ROW_FIT_STEPS:
        values = [
            format_card_metric(row.value, row.unit if with_unit else "", sig_figs=sig_figs)
            for row in metric_rows
        ]
        anchors = [
            f"#{row.anchor_id}" if (with_anchor and show_anchor and row.anchor_id) else ""
            for row in metric_rows
        ]
        anchor_width = max(cell_width(anchor) for anchor in anchors)
        baseline_column_width = (
            baseline_delta_width + cell_width(baseline_suffix)
            if with_baseline and anchor_width and baseline_delta_width
            else 0
        )
        fixed_width = (
            gap
            + max(cell_width(value) for value in values)
            + (gap + delta_width if delta_width else 0)
            + (1 + anchor_width if anchor_width else 0)
            + (gap + baseline_column_width if baseline_column_width else 0)
        )
        if label_width + fixed_width <= inner_width:
            break
    value_width = max(cell_width(value) for value in values)
    anchor_width = max(cell_width(anchor) for anchor in anchors)
    label_budget = max(0, min(label_width, inner_width - fixed_width))

    aligned: list[Text] = []
    for row, label, value, anchor in zip(metric_rows, labels, values, anchors, strict=True):
        fitted_label = Text(label, no_wrap=True)
        fitted_label.truncate(label_budget, overflow="ellipsis")
        line = Text(no_wrap=True)
        line.append(pad_cells(fitted_label.plain, label_budget), style=row.value_style)
        line.append(" " * gap + pad_cells(value, value_width, right=True), style=row.value_style)
        if delta_width:
            line.append(" " * gap)
            line.append(pad_cells(row.delta, delta_width, right=True), style=row.delta_style)
        if anchor_width:
            line.append(f" {pad_cells(anchor, anchor_width)}", style="dim")
        if baseline_column_width and row.baseline_delta:
            line.append(
                " " * gap + pad_cells(row.baseline_delta, baseline_delta_width, right=True),
                style=row.baseline_delta_style,
            )
            line.append(baseline_suffix, style="dim")
        line.rstrip()
        aligned.append(line)
    laid_out = iter(aligned)
    return tuple(next(laid_out) if isinstance(row, CardMetricRow) else row for row in rows)


def format_compact_metric_row(row: CardMetricRow) -> Text:
    """Format `row` unaligned (`c32 输出吞吐 2155 tok/s +5.2% #14  +20.8% #0`) for `Overview` lines."""
    line = Text(no_wrap=True)
    label = f"{row.condition} {row.metric}".strip()
    line.append(f"{label} {format_card_metric(row.value, row.unit)}", style=row.value_style)
    if row.delta:
        line.append(f" {row.delta}", style=row.delta_style)
    if row.anchor_id not in ("", BASELINE_ID):
        line.append(f" #{row.anchor_id}", style="dim")
        if row.baseline_delta:
            line.append(f"  {row.baseline_delta}", style=row.baseline_delta_style)
            line.append(f" #{BASELINE_ID}", style="dim")
    return line


def cell_width(text: str) -> int:
    """Return the terminal cell width of `text` (CJK glyphs count as two cells)."""
    return cell_len(text)


def pad_cells(text: str, width: int, *, right: bool = False) -> str:
    """Pad `text` with spaces to `width` terminal cells, right-aligning when `right` is set."""
    fill = " " * max(0, width - cell_width(text))
    return f"{fill}{text}" if right else f"{text}{fill}"


def fit_card_candidates(
    candidates: Sequence[str],
    *,
    inner_width: int = _INNER_WIDTH,
    preserve_suffix: str = "",
) -> str:
    """Return the first candidate fitting within `inner_width`, keeping `preserve_suffix` intact."""
    for candidate in candidates:
        if Text(candidate, no_wrap=True).cell_len <= inner_width:
            return candidate
    fallback = candidates[-1]
    if preserve_suffix:
        suffix_t = Text(preserve_suffix, no_wrap=True)
        if suffix_t.cell_len < inner_width and fallback.endswith(preserve_suffix):
            stem = fallback[: -len(preserve_suffix)].rstrip()
            budget = inner_width - suffix_t.cell_len - 1
            if budget >= 2:
                stem_t = Text(stem, no_wrap=True)
                stem_t.truncate(budget, overflow="ellipsis")
                return f"{stem_t.plain} {preserve_suffix}"
            return preserve_suffix
    return fallback


def format_node_sessions_card_row(
    sessions: Sequence[NodeInnerSession],
    *,
    language: UiLanguage,
    inner_width: int = _INNER_WIDTH,
) -> Text:
    """Format clickable subordinate task sessions (`● 任务 sglang-a100-r9 →`) within `inner_width`."""
    any_live = any(sess.live for sess in sessions)
    style = f"bold {COLOR_SKY}" if any_live else "dim"
    if language == "zh":
        prefix = "● 任务 " if any_live else "任务 "
    else:
        prefix = "● run " if any_live else "run "
    names = [sess.name for sess in sessions]
    if len(names) == 1:
        return Text(
            fit_card_candidates(
                (f"{prefix}{names[0]} →",),
                inner_width=inner_width,
                preserve_suffix="→",
            ),
            style=style,
        )
    extra_one = f"+{len(names) - 1} →"
    candidates: list[str] = [f"{prefix}{', '.join(names)} →"]
    if len(names) >= 3:
        candidates.append(f"{prefix}{names[0]}, {names[1]} +{len(names) - 2} →")
    candidates.append(f"{prefix}{names[0]} {extra_one}")
    return Text(
        fit_card_candidates(
            candidates,
            inner_width=inner_width,
            preserve_suffix=extra_one,
        ),
        style=style,
    )


def bake_node_card(card: RenderedCard) -> BakedCometBox:
    """Pre-bake static and animated frames for an `ExplorationGraph` card with multi-row metrics."""
    if card.mini:
        clean_title = _normalize_card_title(card.title or card.status_label)
        title_style = "bold" if card.selected else ("dim" if card.muted else "")
        mini_row = padded_card_line(Text(clean_title, style=title_style, no_wrap=True), card.width)

        def build_mini_interior(_spinner: str | None) -> list[Text]:
            return [mini_row]

        return bake_comet_box(
            width=card.width,
            height=card.height,
            color=card.color,
            selected=card.selected,
            muted=card.muted,
            working=card.working,
            interior_builder=build_mini_interior,
            header_left=card.header_left,
            header_right=card.header_right,
            header_right_style=card.header_right_style,
        )

    prefix_cells = (cell_width(card.id_prefix) + 1) if card.id_prefix else 0
    if card.title_lines:
        resolved_titles: Sequence[str] = card.title_lines
    elif card.title.strip():
        resolved_titles = wrap_card_title(
            card.title,
            max(8, card.width - 4 - prefix_cells),
        )
    else:
        resolved_titles = ()
    title_rows = [
        format_title_row(card, line_text, show_prefix=(idx == 0))
        for idx, line_text in enumerate(resolved_titles)
    ]
    # Metric rows carry their own semantic colors, so unadopted (`muted`) cards dim only their frame,
    # title, and status line while measured rows still show official/screen and rise/drop at a glance.
    rendered_body = [padded_card_line(row, card.width) for row in card.body_rows]

    def build_interior(spinner: str | None) -> list[Text]:
        return [*title_rows, format_status_row(card, spinner), *rendered_body]

    return bake_comet_box(
        width=card.width,
        height=card.height,
        color=card.color,
        selected=card.selected,
        muted=card.muted,
        working=card.working,
        interior_builder=build_interior,
        header_left=card.header_left,
        header_right=card.header_right,
        header_right_style=card.header_right_style,
    )


def format_title_row(
    card: RenderedCard,
    line_text: str | None = None,
    *,
    show_prefix: bool = True,
) -> Text:
    """Build one left-aligned node title row inside `card.width`."""
    clean_title = _normalize_card_title(card.title if line_text is None else line_text)
    row = Text(no_wrap=True)
    if show_prefix and card.id_prefix:
        badge_style = (
            f"bold {card.color}"
            if card.color != "default" and (card.selected or not card.muted)
            else ("bold" if card.selected else ("dim" if card.muted else "bold"))
        )
        row.append(card.id_prefix, style=badge_style)
        if clean_title:
            title_style = "bold" if card.selected else ("dim" if card.muted else "")
            row.append(" " + clean_title, style=title_style)
    else:
        if card.muted and not card.selected:
            title_style = "dim"
        elif card.selected and card.color != "default":
            title_style = f"bold {card.color}"
        else:
            title_style = "bold"
        row.append(clean_title, style=title_style)
    return padded_card_line(row, card.width)


def format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    """Build row 2 pairing status + total node duration on the left with lineage on the right."""
    glyph = spinner if spinner is not None else card.status_glyph
    if card.muted and not card.selected:
        status_style = "dim"
    elif card.color == "default":
        status_style = "bold" if (card.selected or spinner is not None) else ""
    elif (
        card.selected
        or spinner is not None
        or card.color in (COLOR_GREEN, COLOR_LIME, COLOR_LAVENDER)
    ):
        status_style = f"bold {card.color}"
    else:
        status_style = card.color

    status_head = Text(f"{glyph} {card.status_label}", style=status_style, no_wrap=True)
    tag_style = (
        "dim"
        if (card.muted and not card.selected)
        else (
            f"bold {card.lineage_style}"
            if card.selected and card.lineage_style != "dim"
            else card.lineage_style
        )
    )
    right = Text(card.lineage_tag, style=tag_style, no_wrap=True) if card.lineage_tag else Text()
    inner_width = max(8, card.width - 4)
    min_gap = 2 if card.width <= 36 else 3
    if right.plain:
        max_right = max(4, inner_width - min_gap - 8)
        if right.cell_len > max_right:
            right.truncate(max_right, overflow="ellipsis")
        max_left = max(8, inner_width - right.cell_len - min_gap)
    else:
        max_left = inner_width

    if card.status_total_label:
        total_style = (
            "dim" if (card.muted and not card.selected) else ("bold" if card.selected else "")
        )
        total_text = Text(card.status_total_label, style=total_style, no_wrap=True)
        total_cells = total_text.cell_len
        if status_head.cell_len + 2 + total_cells <= max_left:
            left = Text.assemble(status_head, "  ", total_text)
        elif status_head.cell_len + 1 + total_cells <= max_left:
            left = Text.assemble(status_head, " ", total_text)
        elif total_cells + 4 <= max_left:
            status_head.truncate(max_left - 1 - total_cells, overflow="ellipsis")
            left = Text.assemble(status_head, " ", total_text)
        else:
            left = Text.assemble(status_head, " ", total_text)
            left.truncate(max_left, overflow="ellipsis")
    else:
        left = status_head
        if left.cell_len > max_left:
            left.truncate(max_left, overflow="ellipsis")

    if not right.plain:
        return padded_card_line(left, card.width)

    gap = max(min_gap, inner_width - left.cell_len - right.cell_len)
    combined = Text.assemble(left, " " * gap, right)
    return padded_card_line(combined, card.width)
