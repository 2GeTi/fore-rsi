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

from rich.text import Text

from forersi.config import UiLanguage
from forersi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    format_improvement_percent,
    improvement_percent,
)
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_compact_duration,
)

from .canvas_view import BakedCometBox, bake_comet_box, node_midpoint, padded_card_line
from .i18n import (
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    GainTier,
    compact_metric_unit,
)
from .subworkflow_sessions import NodeInnerSession

__all__ = [
    "BOX_WIDTH",
    "CANVAS_PAD_X",
    "CANVAS_PAD_Y",
    "CARD_HEIGHT",
    "COLUMN_STEP",
    "GUTTER_WIDTH",
    "INNER_WIDTH",
    "MAX_BASELINE_CARD_METRIC_ROWS",
    "MAX_CARD_METRIC_ROWS",
    "MAX_ELASTIC_BOX_WIDTH",
    "ROW_GAP",
    "STATUS_GLYPHS",
    "WATCHDOG_BOX_WIDTH",
    "WATCHDOG_CARD_HEIGHT",
    "WATCHDOG_GUTTER_WIDTH",
    "GraphNode",
    "RenderedCard",
    "abbreviate_metric_name",
    "bake_node_card",
    "compact_condition_label",
    "format_card_metric",
    "format_node_sessions_card_row",
    "format_parent_lineage_tag",
    "format_scored_metric_row",
    "format_status_with_duration",
    "format_unscored_card_footer",
    "layout",
    "measure_card_natural_width",
    "merge_branch_rows",
    "nodes_equal",
    "place_column_toward_targets",
    "select_card_measurements",
    "select_lead_measurement",
]

type GraphNode = ExplorationItem | Path

BOX_WIDTH = 38
INNER_WIDTH = BOX_WIDTH - 4
MAX_ELASTIC_BOX_WIDTH = 54
CARD_HEIGHT = 5
MAX_CARD_METRIC_ROWS = 3
MAX_BASELINE_CARD_METRIC_ROWS = 8
WATCHDOG_BOX_WIDTH = 20
WATCHDOG_CARD_HEIGHT = 3
WATCHDOG_GUTTER_WIDTH = 5
GUTTER_WIDTH = 12
COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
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
    body_rows: tuple[tuple[str, str], ...]
    working: bool
    width: int = BOX_WIDTH
    mini: bool = False
    header_left: str = ""
    header_right: str = ""
    header_right_style: str = ""
    baked: BakedCometBox | None = field(default=None, repr=False)
    painted_tick: int | None = None


def layout(
    items: Sequence[ExplorationItem],
    *,
    body_row_counts: Mapping[str, int] | None = None,
    column_step: int = COLUMN_STEP,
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
    by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    parents: dict[str, list[str]] = {
        item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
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
            row_count = (
                body_row_counts.get(str(key))
                if body_row_counts is not None and str(key) in body_row_counts
                else count_default_body_rows(by_id.get(str(key)))
            )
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
                place_column_toward_targets(columns[depth], heights, desired, row_gap=row_gap)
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
                place_column_toward_targets(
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
            place_column_toward_targets(columns[depth], heights, desired_final, row_gap=row_gap)
        )

    min_y = min(y_coords.values(), default=0)
    shift_y = CANVAS_PAD_Y - min_y
    positions = {
        key: (CANVAS_PAD_X + depths[key] * column_step, y + shift_y) for key, y in y_coords.items()
    }
    return positions, edges, heights, parents, depths, edge_lineages


def place_column_toward_targets(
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


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    """Return whether two `GraphNode` values identify the same exploration ID or report `Path`."""
    if isinstance(left, ExplorationItem) and isinstance(right, ExplorationItem):
        return left.exploration_id == right.exploration_id
    return left == right


def node_sort_key(node: object) -> tuple[int, int, str]:
    """Sort numeric exploration IDs naturally ahead of lexical IDs and pass-through tuples."""
    if isinstance(node, str):
        return (0, int(node), "") if node.isdecimal() else (1, 0, node)
    return (2, 0, repr(node))


def select_lead_measurement(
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
            lead = select_lead_measurement(cond_ms, baselines)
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


def measure_card_natural_width(
    *,
    id_prefix: str,
    title: str,
    status_glyph: str,
    status_label: str,
    lineage_tag: str,
    owner_tag: str,
    body_rows: Sequence[tuple[str, str]],
    min_width: int,
    max_width: int,
) -> int:
    """Return the outer card width needed for untruncated rows, clamped to `[min_width, max_width]`."""
    clean_title = " ".join(title.split())
    title_label = f"{id_prefix} {clean_title}".strip() if id_prefix else clean_title
    title_inner = Text(title_label, no_wrap=True).cell_len
    status_left = Text(f"{status_glyph} {status_label}".strip(), no_wrap=True).cell_len
    lineage_cells = Text(lineage_tag, no_wrap=True).cell_len if lineage_tag else 0
    status_inner = status_left + (2 + lineage_cells if lineage_cells else 0)
    body_inner = max(
        (Text(" ".join(text.split()), no_wrap=True).cell_len for text, _ in body_rows if text),
        default=0,
    )
    owner_outer = (Text(owner_tag, no_wrap=True).cell_len + 6) if owner_tag else 0
    desired_outer = max(
        title_inner + 4,
        status_inner + 4,
        body_inner + 4,
        owner_outer,
    )
    return min(max_width, max(min_width, desired_outer))


def count_default_body_rows(item: ExplorationItem | None) -> int:
    """Estimate the number of metric/stage rows for `item` when `layout()` runs standalone."""
    if item is None:
        return 1
    valid = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    ref = [m for m in item.measurements if m.status == "reference" and m.value is not None]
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
        return total_base if total_base > 0 else 1
    valid_count = len(select_card_measurements(valid, {}, is_baseline=True)) if valid else 0
    if valid_count >= MAX_CARD_METRIC_ROWS or not ref:
        return valid_count if valid_count > 0 else 1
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
    return total if total > 0 else 1


def format_status_with_duration(
    status_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    reused_label: str = "",
    active_seconds: float | None = None,
) -> str:
    """Append total node duration (`· 23m`) or reference-reuse marker onto `status_label`."""
    if item is None:
        return status_label
    node_secs = item.node_duration_seconds(active_seconds)
    if node_secs is not None and node_secs > 0:
        return f"{status_label} · {format_compact_duration(node_secs)}"
    if status == "experimenting" and item.estimated_seconds:
        return f"{status_label} · ~{format_compact_duration(item.estimated_seconds)}"
    if item.reused_from and reused_label:
        return f"{status_label} · {reused_label}"
    return status_label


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
        return f"{q}{short_cjk}" if has_cjk else f"{q}·{stem}"
    if stat in ("avg", "mean"):
        if has_cjk and len(stem) > 2:
            return stem
        return f"{stem}均"
    prefix = {"median": "中位", "max": "峰值", "min": "最低"}.get(stat, stat.upper())
    return f"{prefix}{short_cjk}" if has_cjk else f"{prefix}·{stem}"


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


def format_metric_tag(
    measurement: ExperimentMetricResult,
    *,
    multi_condition: bool,
    language: UiLanguage,
) -> tuple[str, str]:
    """Return `(full_tag, metric_only)` combining compact condition (when needed) and short metric."""
    short_metric = abbreviate_metric_name(measurement.metric, language)
    cond = compact_condition_label(measurement.condition) if multi_condition else ""
    full_tag = f"{cond} {short_metric}".strip() if cond else short_metric
    return full_tag, short_metric


def fit_card_candidates(
    candidates: Sequence[str],
    *,
    inner_width: int = INNER_WIDTH,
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


def _format_card_delta_token(direction: str, gain: float) -> str:
    """Format one signed card percentage token (`+0.92%`, `↓12.4%`, `0%`)."""
    if gain > 0.05:
        return (
            f"↓{format_improvement_percent(abs(gain)).lstrip('+')}"
            if direction == "lower"
            else format_improvement_percent(gain)
        )
    if gain < -0.05:
        return (
            f"↑{format_improvement_percent(abs(gain)).lstrip('+')}"
            if direction == "lower"
            else format_improvement_percent(gain)
        )
    return "0%"


def format_scored_metric_row(
    measurement: ExperimentMetricResult,
    gain: float,
    *,
    tier: GainTier | None = None,
    is_reference: bool = False,
    multi_condition: bool,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
    strongest_parent_id: str | None = None,
    strongest_parent_gain: float | None = None,
    baseline_gain: float | None = None,
) -> tuple[str, str]:
    """Build `<cond> <metric> <value unit> (<change>)` leading with strongest-parent net delta."""
    effective_primary_gain = strongest_parent_gain if strongest_parent_gain is not None else gain
    if is_reference or measurement.status == "reference":
        if effective_primary_gain > 0.05:
            style = f"bold {COLOR_AMBER}"
        elif effective_primary_gain < -0.05:
            style = COLOR_LAVENDER
        else:
            style = COLOR_AMBER
    else:
        resolved_tier: GainTier = (
            tier
            if tier is not None
            else (
                "parent"
                if effective_primary_gain > 0.05
                else ("regressed" if effective_primary_gain < -0.05 else "neutral")
            )
        )
        if resolved_tier == "parent":
            style = f"bold {COLOR_GREEN}"
        elif resolved_tier in ("baseline_only", "parent_only"):
            style = COLOR_LIME
        elif resolved_tier == "regressed":
            style = COLOR_ROSE
        else:
            style = COLOR_GREEN

    primary_tok = _format_card_delta_token(measurement.direction, effective_primary_gain)
    if strongest_parent_id and strongest_parent_gain is not None:
        vs_p = (
            f"较#{strongest_parent_id} {primary_tok}"
            if language == "zh"
            else f"vs #{strongest_parent_id} {primary_tok}"
        )
        change_short = f"({vs_p})"
        if baseline_gain is not None:
            b_tok = _format_card_delta_token(measurement.direction, baseline_gain)
            change_full = f"({vs_p} · #0 {b_tok})"
        else:
            change_full = change_short
    else:
        change_short = f"({primary_tok})"
        change_full = change_short

    full_tag, short_metric = format_metric_tag(
        measurement, multi_condition=multi_condition, language=language
    )
    val_full = format_card_metric(measurement.value, measurement.unit, sig_figs=4)
    val_compact = format_card_metric(measurement.value, measurement.unit, sig_figs=3)
    num_full = format_card_metric(measurement.value, "", sig_figs=4)
    num_compact = format_card_metric(measurement.value, "", sig_figs=3)
    candidates: list[str] = []
    if change_full != change_short:
        candidates.extend(
            (
                f"{full_tag} {val_full} {change_full}",
                f"{full_tag} {val_compact} {change_full}",
                f"{short_metric} {val_compact} {change_full}",
            )
        )
    candidates.extend(
        (
            f"{full_tag} {val_full} {change_short}",
            f"{full_tag} {val_compact} {change_short}",
            f"{full_tag} {val_compact}{change_short}",
            f"{short_metric} {val_compact} {change_short}",
            f"{full_tag} {num_full} {change_short}",
            f"{short_metric} {num_compact} {change_short}",
            f"{full_tag} {change_short}",
            f"{short_metric} {change_short}",
        )
    )
    text = fit_card_candidates(
        tuple(candidates),
        inner_width=inner_width,
        preserve_suffix=change_short,
    )
    return text, style


def format_unscored_card_footer(
    measurement: ExperimentMetricResult,
    *,
    total_count: int,
    multi_condition: bool,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
    parenthesized_tag: str = "",
) -> str:
    """Build a baseline or unscored footer (`C=16 输出吞吐 64.8 tok/s · 12项`) within `inner_width`."""
    full_tag, short_metric = format_metric_tag(
        measurement, multi_condition=multi_condition, language=language
    )
    val_full = format_card_metric(measurement.value, measurement.unit, sig_figs=4)
    val_compact = format_card_metric(measurement.value, measurement.unit, sig_figs=3)
    num_full = format_card_metric(measurement.value, "", sig_figs=4)
    num_compact = format_card_metric(measurement.value, "", sig_figs=3)
    if parenthesized_tag:
        return fit_card_candidates(
            (
                f"{full_tag} {val_full} {parenthesized_tag}",
                f"{full_tag} {val_compact} {parenthesized_tag}",
                f"{full_tag} {val_compact}{parenthesized_tag}",
                f"{short_metric} {val_compact} {parenthesized_tag}",
                f"{full_tag} {num_full} {parenthesized_tag}",
                f"{short_metric} {num_compact} {parenthesized_tag}",
            ),
            inner_width=inner_width,
            preserve_suffix=parenthesized_tag,
        )
    if total_count <= 1:
        return fit_card_candidates(
            (
                f"{full_tag} {val_full}",
                f"{full_tag} {val_compact}",
                f"{short_metric} {val_compact}",
                f"{full_tag} {num_full}",
                f"{short_metric} {num_compact}",
            ),
            inner_width=inner_width,
            preserve_suffix=num_compact,
        )
    more = f"· {total_count}项" if language == "zh" else f"(+{total_count - 1})"
    return fit_card_candidates(
        (
            f"{full_tag} {val_full} {more}",
            f"{full_tag} {val_compact} {more}",
            f"{short_metric} {val_compact} {more}",
            f"{full_tag} {num_full} {more}",
            f"{short_metric} {num_compact} {more}",
            f"{full_tag} {val_compact}",
            f"{short_metric} {num_compact}",
        ),
        inner_width=inner_width,
        preserve_suffix=num_compact,
    )


def format_node_sessions_card_row(
    sessions: Sequence[NodeInnerSession],
    *,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
) -> tuple[str, str]:
    """Format clickable subordinate task sessions (`● 任务 sglang-a100-r9 →`) within `inner_width`."""
    any_live = any(sess.live for sess in sessions)
    style = f"bold {COLOR_SKY}" if any_live else "dim"
    if language == "zh":
        prefix = "● 任务 " if any_live else "任务 "
    else:
        prefix = "● run " if any_live else "run "
    names = [sess.name for sess in sessions]
    if len(names) == 1:
        return (
            fit_card_candidates(
                (f"{prefix}{names[0]} →",),
                inner_width=inner_width,
                preserve_suffix="→",
            ),
            style,
        )
    extra_one = f"+{len(names) - 1} →"
    candidates: list[str] = [f"{prefix}{', '.join(names)} →"]
    if len(names) >= 3:
        candidates.append(f"{prefix}{names[0]}, {names[1]} +{len(names) - 2} →")
    candidates.append(f"{prefix}{names[0]} {extra_one}")
    return (
        fit_card_candidates(
            candidates,
            inner_width=inner_width,
            preserve_suffix=extra_one,
        ),
        style,
    )


def bake_node_card(card: RenderedCard) -> BakedCometBox:
    """Pre-bake static and animated frames for an `ExplorationGraph` card with multi-row metrics."""
    if card.mini:
        clean_title = " ".join((card.title or card.status_label).split())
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

    title_row = format_title_row(card)
    rendered_body = [
        format_body_row(text, style, width=card.width, muted=card.muted, selected=card.selected)
        for text, style in card.body_rows
    ]

    def build_interior(spinner: str | None) -> list[Text]:
        return [title_row, format_status_row(card, spinner), *rendered_body]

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


def format_title_row(card: RenderedCard) -> Text:
    """Build row 1 combining a bold `#ID` badge and the left-aligned node title."""
    clean_title = " ".join(card.title.split())
    row = Text(no_wrap=True)
    if card.id_prefix:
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
        title_style = f"bold {card.color}" if card.selected and card.color != "default" else "bold"
        row.append(clean_title, style=title_style)
    return padded_card_line(row, card.width)


def format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    """Build row 2 pairing the left status indicator with a right-aligned lineage tag."""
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

    left = Text(f"{glyph} {card.status_label}", style=status_style, no_wrap=True)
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
    if not right.plain:
        return padded_card_line(left, card.width)

    inner_width = card.width - 4
    max_left = max(8, inner_width - right.cell_len - 2)
    if left.cell_len > max_left:
        left.truncate(max_left, overflow="ellipsis")
    gap = max(2, inner_width - left.cell_len - right.cell_len)
    combined = Text.assemble(left, " " * gap, right)
    return padded_card_line(combined, card.width)


def format_body_row(text: str, style: str, *, width: int, muted: bool, selected: bool) -> Text:
    """Format one metric or stage line inside an exploration card."""
    row_style = "dim" if (muted and not selected) else style
    return padded_card_line(Text(" ".join(text.split()), style=row_style, no_wrap=True), width)
