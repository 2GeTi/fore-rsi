# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure Textual-free layout and card builders for `sidecar-{knowledge,checker,watchdog}` graphs.

Computes deterministic `SidecarGraphLayout` placements (`RenderedCard`s, swimlane banners, and
canvas bounds) and routes orthogonal wires onto `DagWireGrid` with zero Textual or `WorkProgressApp`
dependencies:
- `_layout_knowledge_graph`: category swimlanes + cycle-safe Section-8 `.md` cross-link wires
  routed through conflict-free interval-colored gutters + runnable `<slug>/` script badges.
- `_layout_checker_graph`: parent-child verification verdict DAG (`Adopted`, `Stepping stone`,
  `Not passed`, `Reviewing`, and `Knowledge verified`) with model pairings and `review_durations.jsonl`
  durations (plus truthful unlinked cards on narrow `375px` panes).
- `_layout_watchdog_graph`: chronological supervision waves with real `#review_number`s,
  intervention action semantics, and `★ Strategic reflection` milestone cards.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from rich.text import Text

from forersi.config import UiLanguage
from forersi.reporting import BASELINE_ID, ComparisonKey, MeasuredBaseline
from forersi.ui.tui.work_progress.graphs.canvas_geometry import (
    ARROWHEAD,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    NARROW_VIEWPORT_THRESHOLD,
    node_midpoint,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    CANVAS_PAD_X,
    CANVAS_PAD_Y,
    ROW_GAP,
    GraphNode,
    RenderedCard,
    cell_width,
    format_parent_lineage_tag,
    layout_card_rows,
    layout_parent_dag,
    measure_card_natural_width,
    nodes_equal,
    wrap_card_title,
)
from forersi.ui.tui.work_progress.graphs.dag_wire_grid import (
    ARROWHEAD_DOWN,
    ARROWHEAD_LEFT,
    DagWireGrid,
)
from forersi.ui.tui.work_progress.graphs.exploration_card_projection import (
    ZoomMetrics,
    build_card_metric_or_stage_rows,
)
from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    SidecarViewProjection,
    WatchdogAuditNode,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    compact_author_badge,
    compact_model_badge,
    localize_knowledge_category,
    translate,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, format_minute_duration

__all__ = [
    "SidecarGraphLayout",
    "build_sidecar_graph_layout",
]


@dataclass(frozen=True, slots=True)
class SidecarGraphLayout:
    """Pure positioned cards, 1-row swimlane banners, and canvas dimensions for a sidecar graph."""

    cards: tuple[RenderedCard, ...] = ()
    banners: tuple[tuple[int, int, int, Text], ...] = ()
    canvas_width: int = 0
    canvas_height: int = 0


def build_sidecar_graph_layout(
    projection: SidecarViewProjection,
    *,
    wires: DagWireGrid,
    selected: GraphNode | None,
    zoom: ZoomMetrics,
    viewport_width: int,
    language: UiLanguage,
    live: bool,
    effective_baselines: Mapping[ComparisonKey, MeasuredBaseline],
    effective_items_by_id: Mapping[str, ExplorationItem],
    inactive_label_for: Callable[[ExplorationItem], str | None],
) -> SidecarGraphLayout:
    """Dispatch `projection` to its family layout builder, writing orthogonal wires onto `wires`."""
    if projection.family == "knowledge":
        return _layout_knowledge_graph(
            projection.knowledge_nodes,
            wires=wires,
            selected=selected,
            zoom=zoom,
            viewport_width=viewport_width,
            language=language,
        )
    if projection.family == "checker":
        return _layout_checker_graph(
            projection.checker_nodes,
            wires=wires,
            selected=selected,
            zoom=zoom,
            viewport_width=viewport_width,
            language=language,
            live=live,
            effective_baselines=effective_baselines,
            effective_items_by_id=effective_items_by_id,
            inactive_label_for=inactive_label_for,
        )
    return _layout_watchdog_graph(
        projection.watchdog_nodes,
        wires=wires,
        selected=selected,
        zoom=zoom,
        viewport_width=viewport_width,
        language=language,
    )


# ----------------------------------------------------------------------
# 1. `sidecar-knowledge-{live,distill,survey}` Knowledge Graph
# ----------------------------------------------------------------------


def _layout_knowledge_graph(
    nodes: Sequence[KnowledgeCardNode],
    *,
    wires: DagWireGrid,
    selected: GraphNode | None,
    zoom: ZoomMetrics,
    viewport_width: int,
    language: UiLanguage,
) -> SidecarGraphLayout:
    """Place 9-section knowledge cards in category swimlanes and route Section-8 cross-links."""
    if not nodes:
        return SidecarGraphLayout()

    by_rel = {n.entry.relative_path: n for n in nodes}
    by_cat: dict[str, list[KnowledgeCardNode]] = defaultdict(list)
    cat_titles: dict[str, str] = {}
    for node in nodes:
        by_cat[node.entry.category].append(node)
        cat_titles.setdefault(node.entry.category, node.entry.category_title)

    cat_net_out: dict[str, int] = defaultdict(int)
    link_neighbors: dict[str, set[str]] = defaultdict(set)
    directed_edges: set[tuple[str, str]] = set()
    for src in nodes:
        for rel_target in src.related_rel_paths:
            if (dst := by_rel.get(rel_target)) is not None and dst.node_key != src.node_key:
                directed_edges.add((src.node_key, dst.node_key))
                link_neighbors[src.node_key].add(dst.node_key)
                link_neighbors[dst.node_key].add(src.node_key)
                if src.entry.category != dst.entry.category:
                    cat_net_out[src.entry.category] += 1
                    cat_net_out[dst.entry.category] -= 1

    ordered_cats = sorted(
        by_cat,
        key=lambda cat_key: (-cat_net_out[cat_key], -len(by_cat[cat_key]), cat_key),
    )
    undirected_count = len({frozenset((u, v)) for u, v in directed_edges})

    is_narrow = 0 < viewport_width < NARROW_VIEWPORT_THRESHOLD
    pad_x = 2 if is_narrow else CANVAS_PAD_X
    if is_narrow or len(ordered_cats) <= 1:
        grid_cols = 1
        est_lanes = min(max(1, undirected_count), 4 if is_narrow else 6) if directed_edges else 0
        bus_margin = (2 + est_lanes) if directed_edges else 0
        col_w = (
            min(46, max(24, (viewport_width or 42) - pad_x - bus_margin - 1))
            if is_narrow
            else min(52, max(38, round(46 * zoom.scale)))
        )
        gutter_w = max(8, 5 + est_lanes)
    else:
        grid_cols = 3 if (len(ordered_cats) >= 6 and viewport_width >= 166) else 2
        est_lanes = min(max(2, undirected_count), 8)
        gutter_w = max(9 if zoom.is_mini else 13, 6 + est_lanes)
        avail = max(76, (viewport_width or 148) - 2 * pad_x - (grid_cols - 1) * gutter_w)
        col_w = max(
            28 if zoom.is_mini else 36,
            min(52, round((avail // grid_cols) * min(1.15, zoom.scale))),
        )

    col_xs = [pad_x + c * (col_w + gutter_w) for c in range(grid_cols)]
    card_col_by_key: dict[str, int] = {}
    card_rect_by_key: dict[str, tuple[int, int, int, int]] = {}
    swimlane_gap_rows: list[int] = []
    cards: list[RenderedCard] = []
    banners: list[tuple[int, int, int, Text]] = []

    num_grid_rows = (len(ordered_cats) + grid_cols - 1) // grid_cols
    cur_y = CANVAS_PAD_Y
    for g_row in range(num_grid_rows):
        row_cats = ordered_cats[g_row * grid_cols : (g_row + 1) * grid_cols]
        row_bottom = cur_y
        for g_col, cat_slug in enumerate(row_cats):
            cx = col_xs[g_col]
            cy = cur_y
            cat_nodes = by_cat[cat_slug]
            cat_label = localize_knowledge_category(cat_titles[cat_slug], language)
            count_tag = (
                f"{len(cat_nodes)} 篇"
                if language == "zh"
                else (
                    f"{len(cat_nodes)} card" if len(cat_nodes) == 1 else f"{len(cat_nodes)} cards"
                )
            )
            banners.append((cx, cy, col_w, _build_swimlane_header(cat_label, count_tag, width=col_w)))
            cy += 1

            for node in cat_nodes:
                card = _build_knowledge_card(
                    node,
                    x=cx,
                    y=cy,
                    width=col_w,
                    link_count=len(link_neighbors.get(node.node_key, ())),
                    selected=nodes_equal(node, selected),
                    zoom=zoom,
                    language=language,
                )
                cards.append(card)
                card_col_by_key[node.node_key] = g_col
                card_rect_by_key[node.node_key] = (cx, cy, col_w, card.height)
                cy += card.height + ROW_GAP

            row_bottom = max(row_bottom, cy - ROW_GAP)

        if g_row + 1 < num_grid_rows:
            swimlane_gap_rows.append(row_bottom + 1)
            cur_y = row_bottom + 3
        else:
            cur_y = row_bottom

    max_wire_x = _route_knowledge_links(
        wires,
        directed_edges=directed_edges,
        card_col_by_key=card_col_by_key,
        card_rect_by_key=card_rect_by_key,
        col_xs=col_xs,
        col_w=col_w,
        gutter_w=gutter_w,
        grid_cols=grid_cols,
        swimlane_gap_rows=swimlane_gap_rows,
    )

    used_cols = min(len(ordered_cats), grid_cols)
    right_edge = max(col_xs[used_cols - 1] + col_w, max_wire_x + 1)
    return SidecarGraphLayout(
        cards=tuple(cards),
        banners=tuple(banners),
        canvas_width=right_edge + (1 if is_narrow else CANVAS_PAD_X),
        canvas_height=cur_y + CANVAS_PAD_Y,
    )


def _build_swimlane_header(title: str, right_tag: str, *, width: int) -> Text:
    """Format a 1-row `◆ Category ─────── N cards` category swimlane banner."""
    left_txt = f"◆ {title} "
    right_txt = f" {right_tag}" if right_tag else ""
    line = Text(no_wrap=True)
    line.append(left_txt, style=f"bold {COLOR_BLUE}")
    rem = max(0, width - cell_width(left_txt) - cell_width(right_txt))
    if rem > 0:
        line.append("─" * rem, style="dim")
    if right_txt:
        line.append(right_txt, style="dim")
    line.truncate(width, overflow="ellipsis", pad=True)
    return line


def _build_knowledge_card(
    node: KnowledgeCardNode,
    *,
    x: int,
    y: int,
    width: int,
    link_count: int,
    selected: bool,
    zoom: ZoomMetrics,
    language: UiLanguage,
) -> RenderedCard:
    """Build a `RenderedCard` for one 9-section `KnowledgeCardNode`."""
    origin_key = {
        "live": "Empirical",
        "distill": "Distilled",
        "survey": "Survey prior",
    }.get(node.origin_kind, "Empirical")
    origin_label = translate(origin_key, language)
    if node.empirical_node_ids:
        ids_txt = ",".join(f"#{nid}" for nid in node.empirical_node_ids[:2])
        header_left = f"{origin_label} {ids_txt}"
    else:
        header_left = origin_label

    if node.script_count > 0:
        header_right = translate("+{count} scripts", language).format(count=node.script_count)
        header_right_style = COLOR_GREEN
    else:
        header_right = node.entry.slug[:14]
        header_right_style = "dim"

    inner_w = max(10, width - 4)
    if zoom.is_mini:
        return RenderedCard(
            node=node,
            x=x,
            y=y,
            height=3,
            selected=selected,
            color=COLOR_BLUE,
            muted=False,
            id_prefix="",
            title=node.entry.title,
            status_label="",
            status_glyph="✓",
            lineage_tag="",
            lineage_style="dim",
            body_rows=(),
            working=False,
            width=width,
            mini=True,
            header_left=header_left,
            header_right=header_right,
            header_right_style=header_right_style,
        )

    title_lines = wrap_card_title(node.entry.title, inner_w, max_lines=2)
    lineage_tag = (
        translate("{count} linked", language).format(count=link_count) if link_count > 0 else ""
    )
    if node.curation_turn > 0:
        full_status = translate("Turn {turn} verified", language).format(turn=node.curation_turn)
        short_status = translate("Verified T{turn}", language).format(turn=node.curation_turn)
        needed = cell_width(f"✓ {full_status}") + (
            cell_width(lineage_tag) + 2 if lineage_tag else 0
        )
        status_label = full_status if needed <= inner_w else short_status
    else:
        status_label = translate("Checker verified", language)

    body_rows: list[Text] = []
    if node.script_names:
        scripts_joined = ", ".join(node.script_names[:2])
        if len(node.script_names) > 2:
            scripts_joined += f" +{len(node.script_names) - 2}"
        script_row = Text(f"⚙ {scripts_joined}", style=COLOR_SKY, no_wrap=True)
        script_row.truncate(inner_w, overflow="ellipsis")
        body_rows.append(script_row)
    if not zoom.is_compact and node.entry.summary:
        clean_sum = " ".join(node.entry.summary.replace("`", "").replace("**", "").split())
        sum_row = Text(clean_sum, style="dim", no_wrap=True)
        sum_row.truncate(inner_w, overflow="ellipsis")
        body_rows.append(sum_row)

    card_h = 2 + len(title_lines) + 1 + len(body_rows)
    return RenderedCard(
        node=node,
        x=x,
        y=y,
        height=card_h,
        selected=selected,
        color=COLOR_BLUE,
        muted=False,
        id_prefix="",
        title=node.entry.title,
        status_label=status_label,
        status_glyph="✓" if node.verified_by_checker else "◆",
        lineage_tag=lineage_tag,
        lineage_style=COLOR_SKY if link_count > 0 else "dim",
        body_rows=tuple(body_rows),
        working=False,
        width=width,
        mini=False,
        header_left=header_left,
        header_right=header_right,
        header_right_style=header_right_style,
        title_lines=title_lines,
    )


def _allocate_interval_lane(
    lanes: list[list[tuple[int, int]]],
    y0: int,
    y1: int,
    *,
    max_lanes: int,
) -> int:
    """Assign a vertical track lane with zero vertical segment overlap when possible."""
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    for idx, intervals in enumerate(lanes):
        if all(hi < existing_lo or lo > existing_hi for existing_lo, existing_hi in intervals):
            intervals.append((lo, hi))
            return idx
    if len(lanes) < max_lanes:
        lanes.append([(lo, hi)])
        return len(lanes) - 1
    best_idx = min(
        range(len(lanes)),
        key=lambda i: sum(1 for e_lo, e_hi in lanes[i] if not (hi < e_lo or lo > e_hi)),
    )
    lanes[best_idx].append((lo, hi))
    return best_idx


def _route_knowledge_links(
    wires: DagWireGrid,
    *,
    directed_edges: set[tuple[str, str]],
    card_col_by_key: dict[str, int],
    card_rect_by_key: dict[str, tuple[int, int, int, int]],
    col_xs: Sequence[int],
    col_w: int,
    gutter_w: int,
    grid_cols: int,
    swimlane_gap_rows: Sequence[int],
) -> int:
    """Route Section-8 relative `.md` cross-links through interval-colored gutters; return `max_x`."""
    if not directed_edges:
        return 0

    undirected_pairs: list[tuple[str, str, bool, bool]] = []
    seen_undirected: set[frozenset[str]] = set()
    for u, v in sorted(directed_edges):
        pair_set = frozenset((u, v))
        if pair_set in seen_undirected or u not in card_rect_by_key or v not in card_rect_by_key:
            continue
        seen_undirected.add(pair_set)
        u_pos = (card_col_by_key[u], card_rect_by_key[u][1], u)
        v_pos = (card_col_by_key[v], card_rect_by_key[v][1], v)
        first, second = (u, v) if u_pos <= v_pos else (v, u)
        undirected_pairs.append(
            (
                first,
                second,
                (first, second) in directed_edges,
                (second, first) in directed_edges,
            )
        )

    port_usage: dict[tuple[str, str], int] = defaultdict(int)
    gutter_lanes: dict[int, list[list[tuple[int, int]]]] = defaultdict(list)
    max_wire_x = 0

    def _allocate_port_y(node_key: str, side: str) -> int:
        _, cy, _, ch = card_rect_by_key[node_key]
        slot = port_usage[node_key, side]
        port_usage[node_key, side] += 1
        mid = node_midpoint(cy, ch)
        offsets = (0, -1, 1, -2, 2)
        chosen = mid + offsets[slot % len(offsets)]
        return max(cy + 1, min(cy + ch - 2, chosen))

    def _connect_segment(
        p0: tuple[int, int],
        p1: tuple[int, int],
        pairs: set[tuple[str, str]],
    ) -> None:
        nonlocal max_wire_x
        x0, y0 = p0
        x1, y1 = p1
        max_wire_x = max(max_wire_x, x0, x1)
        if y0 == y1:
            lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
            for wx in range(lo, hi):
                wires.add_bits(wx, y0, LINE_RIGHT, pairs)
                wires.add_bits(wx + 1, y0, LINE_LEFT, pairs)
        elif x0 == x1:
            step = 1 if y1 > y0 else -1
            out_b = LINE_DOWN if step > 0 else LINE_UP
            in_b = LINE_UP if step > 0 else LINE_DOWN
            for wy in range(y0, y1, step):
                wires.add_bits(x0, wy, out_b, pairs)
                wires.add_bits(x0, wy + step, in_b, pairs)

    def _attach_card_to_track(
        card_x: int,
        card_w: int,
        port_y: int,
        side: str,
        *,
        track_x: int,
        pairs: set[tuple[str, str]],
        has_incoming_arrow: bool,
    ) -> None:
        nonlocal max_wire_x
        if side == "R":
            border_x = card_x + card_w
            if has_incoming_arrow:
                arrow_pos = border_x + 1
                stem_x = arrow_pos + 1
                wires.set_arrow(arrow_pos, port_y, ARROWHEAD_LEFT, pairs)
                # Explicitly set `LINE_LEFT` on `stem_x` so `stem_x == track_x` still forms `╮/╯/┤`.
                wires.add_bits(stem_x, port_y, LINE_LEFT, pairs)
                max_wire_x = max(max_wire_x, arrow_pos, stem_x, track_x)
                if track_x > stem_x:
                    _connect_segment((stem_x, port_y), (track_x, port_y), pairs)
            else:
                wires.add_bits(border_x, port_y, LINE_LEFT, pairs)
                max_wire_x = max(max_wire_x, border_x, track_x)
                _connect_segment((border_x, port_y), (track_x, port_y), pairs)
        else:
            border_x = card_x - 1
            if has_incoming_arrow:
                arrow_pos = card_x - 2
                stem_x = arrow_pos - 1
                wires.set_arrow(arrow_pos, port_y, ARROWHEAD, pairs)
                # Explicitly set `LINE_RIGHT` on `stem_x` so `stem_x == track_x` still forms `╭/╰/├`.
                wires.add_bits(stem_x, port_y, LINE_RIGHT, pairs)
                max_wire_x = max(max_wire_x, arrow_pos, stem_x, track_x)
                if track_x < stem_x:
                    _connect_segment((track_x, port_y), (stem_x, port_y), pairs)
            else:
                wires.add_bits(border_x, port_y, LINE_RIGHT, pairs)
                max_wire_x = max(max_wire_x, border_x, track_x)
                _connect_segment((track_x, port_y), (border_x, port_y), pairs)

    for edge_idx, (k_a, k_b, a_to_b, b_to_a) in enumerate(undirected_pairs):
        pairs: set[tuple[str, str]] = set()
        if a_to_b:
            pairs.add((k_a, k_b))
        if b_to_a:
            pairs.add((k_b, k_a))

        col_a = card_col_by_key[k_a]
        col_b = card_col_by_key[k_b]
        xa, _, wa, _ = card_rect_by_key[k_a]
        xb, _, wb, _ = card_rect_by_key[k_b]

        if grid_cols == 1:
            ya = _allocate_port_y(k_a, "R")
            yb = _allocate_port_y(k_b, "R")
            lane = _allocate_interval_lane(gutter_lanes[0], ya, yb, max_lanes=4)
            track_x = xa + wa + 2 + lane
            _attach_card_to_track(
                xa, wa, ya, "R", track_x=track_x, pairs=pairs, has_incoming_arrow=b_to_a
            )
            _attach_card_to_track(
                xb, wb, yb, "R", track_x=track_x, pairs=pairs, has_incoming_arrow=a_to_b
            )
            if ya != yb:
                wires.add_junction(track_x, ya)
                _connect_segment((track_x, ya), (track_x, yb), pairs)
                wires.add_junction(track_x, yb)
            continue

        if abs(col_b - col_a) <= 1:
            gutter_idx = min(col_a, col_b) if col_a != col_b else (0 if col_a == 0 else col_a - 1)
            bus_left = col_xs[gutter_idx] + col_w
            usable_tracks = max(2, gutter_w - 5)
            side_a = "R" if col_a == gutter_idx else "L"
            side_b = "R" if col_b == gutter_idx else "L"
            ya = _allocate_port_y(k_a, side_a)
            yb = _allocate_port_y(k_b, side_b)
            lane = _allocate_interval_lane(
                gutter_lanes[gutter_idx],
                ya,
                yb,
                max_lanes=usable_tracks,
            )
            track_x = bus_left + 2 + lane

            _attach_card_to_track(
                xa, wa, ya, side_a, track_x=track_x, pairs=pairs, has_incoming_arrow=b_to_a
            )
            _attach_card_to_track(
                xb, wb, yb, side_b, track_x=track_x, pairs=pairs, has_incoming_arrow=a_to_b
            )
            if ya != yb:
                wires.add_junction(track_x, ya)
                _connect_segment((track_x, ya), (track_x, yb), pairs)
                wires.add_junction(track_x, yb)
        elif swimlane_gap_rows:
            ya = _allocate_port_y(k_a, "R")
            yb = _allocate_port_y(k_b, "L")
            gap_y = swimlane_gap_rows[edge_idx % len(swimlane_gap_rows)]
            usable_0 = max(2, gutter_w - 5)
            lane_0 = _allocate_interval_lane(gutter_lanes[0], ya, gap_y, max_lanes=usable_0)
            lane_1 = _allocate_interval_lane(gutter_lanes[1], gap_y, yb, max_lanes=usable_0)
            t0 = col_xs[0] + col_w + 2 + lane_0
            t1 = col_xs[1] + col_w + 2 + lane_1
            _attach_card_to_track(
                xa, wa, ya, "R", track_x=t0, pairs=pairs, has_incoming_arrow=b_to_a
            )
            wires.add_junction(t0, ya)
            _connect_segment((t0, ya), (t0, gap_y), pairs)
            wires.add_junction(t0, gap_y)
            _connect_segment((t0, gap_y), (t1, gap_y), pairs)
            wires.add_junction(t1, gap_y)
            _connect_segment((t1, gap_y), (t1, yb), pairs)
            wires.add_junction(t1, yb)
            _attach_card_to_track(
                xb, wb, yb, "L", track_x=t1, pairs=pairs, has_incoming_arrow=a_to_b
            )

    return max_wire_x


# ----------------------------------------------------------------------
# 2. `sidecar-checker` Verification Verdict Flow Graph
# ----------------------------------------------------------------------


def _layout_checker_graph(
    nodes: Sequence[CheckerVerdictNode],
    *,
    wires: DagWireGrid,
    selected: GraphNode | None,
    zoom: ZoomMetrics,
    viewport_width: int,
    language: UiLanguage,
    live: bool,
    effective_baselines: Mapping[ComparisonKey, MeasuredBaseline],
    effective_items_by_id: Mapping[str, ExplorationItem],
    inactive_label_for: Callable[[ExplorationItem], str | None],
) -> SidecarGraphLayout:
    """Lay out parent-child verification verdict DAG (`Adopted`, `Stepping stone`, `Not passed`, `Reviewing`)."""
    if not nodes:
        return SidecarGraphLayout()

    if 0 < viewport_width < NARROW_VIEWPORT_THRESHOLD:
        return _layout_narrow_checker_stream(
            nodes,
            selected=selected,
            zoom=zoom,
            viewport_width=viewport_width,
            language=language,
            live=live,
            effective_baselines=effective_baselines,
            effective_items_by_id=effective_items_by_id,
            inactive_label_for=inactive_label_for,
        )

    min_box_w = zoom.min_box_width
    max_box_w = zoom.max_box_width
    gutter_w = zoom.gutter_width
    card_h = zoom.card_height
    row_gap = zoom.row_gap

    by_key = {n.node_key: n for n in nodes}
    parents_map = {n.node_key: n.parent_keys for n in nodes}
    _, _, _, _, topo_depths, _ = layout_parent_dag(
        parents_map,
        column_step=zoom.column_step,
        card_height=card_h,
        row_gap=row_gap,
    )

    column_widths: dict[int, int] = defaultdict(lambda: min_box_w)
    for node in nodes:
        spec = _checker_node_visual_spec(
            node,
            live=live,
            language=language,
            max_rail_cells=max_box_w - 12,
        )
        depth = topo_depths.get(node.node_key, 0)
        if zoom.is_mini or min_box_w >= max_box_w:
            column_widths[depth] = max(column_widths[depth], min_box_w)
            continue
        _, glyph, status_lbl, dur_lbl, hdr_left, hdr_right, _, _, _ = spec
        parent_ids = [p.removeprefix("chk:") for p in node.parent_keys if p.startswith("chk:")]
        lineage_tag = (
            format_parent_lineage_tag(parent_ids, max_cells=18, language=language)
            if parent_ids
            else ""
        )
        preview_rows = _checker_card_body_rows(
            node,
            box_width=max_box_w,
            zoom=zoom,
            language=language,
            effective_baselines=effective_baselines,
            effective_items_by_id=effective_items_by_id,
            inactive_label_for=inactive_label_for,
        )
        nat_w = measure_card_natural_width(
            id_prefix="",
            title=node.title,
            status_glyph=glyph,
            status_label=f"{status_lbl}  {dur_lbl}".strip(),
            lineage_tag=lineage_tag,
            owner_tag=hdr_right,
            body_rows=preview_rows,
            min_width=min_box_w,
            max_width=max_box_w,
            header_left=hdr_left,
        )
        column_widths[depth] = max(column_widths[depth], nat_w)

    body_rows_by_key: dict[str, tuple[Text, ...]] = {}
    title_lines_by_key: dict[str, tuple[str, ...]] = {}
    row_counts: dict[str, int] = {}
    for node in nodes:
        col_w = column_widths[topo_depths.get(node.node_key, 0)]
        b_rows = _checker_card_body_rows(
            node,
            box_width=col_w,
            zoom=zoom,
            language=language,
            effective_baselines=effective_baselines,
            effective_items_by_id=effective_items_by_id,
            inactive_label_for=inactive_label_for,
        )
        body_rows_by_key[node.node_key] = b_rows
        if zoom.is_mini:
            t_lines = (node.title,)
            row_counts[node.node_key] = 0
        else:
            t_lines = wrap_card_title(node.title, max(8, col_w - 4), max_lines=2)
            row_counts[node.node_key] = len(b_rows) + max(0, len(t_lines) - 1)
        title_lines_by_key[node.node_key] = t_lines

    base_positions, edges, heights, _, depths, edge_lineages = layout_parent_dag(
        parents_map,
        body_row_counts=row_counts,
        column_step=zoom.column_step,
        card_height=card_h,
        row_gap=row_gap,
    )
    if not base_positions:
        return SidecarGraphLayout()

    max_depth = max(depths.values())
    column_x: dict[int, int] = {}
    cursor_x = CANVAS_PAD_X
    for d in range(max_depth + 1):
        cw = column_widths[d]
        column_x[d] = cursor_x
        cursor_x += cw + gutter_w
    positions = {k: (column_x[depths[k]], y) for k, (_, y) in base_positions.items()}
    wires.draw_routed_dag_wires(
        positions=positions,
        edges=edges,
        heights=heights,
        depths=depths,
        column_widths=column_widths,
        gutter_width=gutter_w,
        edge_lineages=edge_lineages,
        bridge_label_prefix_strip="chk:",
    )

    cards: list[RenderedCard] = []
    for key, (x, y) in positions.items():
        if not isinstance(key, str) or key not in by_key:
            continue
        node = by_key[key]
        cw = column_widths[depths[key]]
        hdr_left_probe = (
            f"#{node.exploration_id}" if node.exploration_id else translate("Knowledge", language)
        )
        cards.append(
            _build_checker_card(
                node,
                x=x,
                y=y,
                width=cw,
                height=heights[key],
                selected=nodes_equal(node, selected),
                zoom=zoom,
                language=language,
                live=live,
                max_rail_cells=max(6, cw - cell_width(hdr_left_probe) - 9),
                lineage_margin=3,
                mini_compact_rails=True,
                body_rows=body_rows_by_key.get(key, ()),
                title_lines=title_lines_by_key.get(key, (node.title,)),
            )
        )

    dag_w = max(
        (x + column_widths[depths[k]] + CANVAS_PAD_X for k, (x, _) in positions.items()),
        default=0,
    )
    dag_h = max((y + heights[k] for k, (_, y) in positions.items()), default=0) + CANVAS_PAD_Y
    return SidecarGraphLayout(cards=tuple(cards), canvas_width=dag_w, canvas_height=dag_h)


def _layout_narrow_checker_stream(
    nodes: Sequence[CheckerVerdictNode],
    *,
    selected: GraphNode | None,
    zoom: ZoomMetrics,
    viewport_width: int,
    language: UiLanguage,
    live: bool,
    effective_baselines: Mapping[ComparisonKey, MeasuredBaseline],
    effective_items_by_id: Mapping[str, ExplorationItem],
    inactive_label_for: Callable[[ExplorationItem], str | None],
) -> SidecarGraphLayout:
    """Stack verdict cards cleanly on narrow (`375px`) viewports without fabricating sibling edges."""
    pad_x = 2
    cw = min(44, max(24, (viewport_width or 42) - 2 * pad_x))
    cur_y = CANVAS_PAD_Y
    cards: list[RenderedCard] = []
    for idx, node in enumerate(nodes):
        if idx > 0:
            cur_y += ROW_GAP
        b_rows = _checker_card_body_rows(
            node,
            box_width=cw,
            zoom=zoom,
            language=language,
            effective_baselines=effective_baselines,
            effective_items_by_id=effective_items_by_id,
            inactive_label_for=inactive_label_for,
        )
        t_lines = (
            (node.title,)
            if zoom.is_mini
            else wrap_card_title(node.title, max(8, cw - 4), max_lines=2)
        )
        h = 3 if zoom.is_mini else (2 + len(t_lines) + 1 + len(b_rows))
        cards.append(
            _build_checker_card(
                node,
                x=pad_x,
                y=cur_y,
                width=cw,
                height=h,
                selected=nodes_equal(node, selected),
                zoom=zoom,
                language=language,
                live=live,
                max_rail_cells=max(6, cw - 14),
                lineage_margin=2,
                mini_compact_rails=False,
                body_rows=b_rows,
                title_lines=t_lines,
            )
        )
        cur_y += h

    return SidecarGraphLayout(
        cards=tuple(cards),
        canvas_width=pad_x * 2 + cw,
        canvas_height=cur_y + CANVAS_PAD_Y,
    )


def _build_checker_card(
    node: CheckerVerdictNode,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    selected: bool,
    zoom: ZoomMetrics,
    language: UiLanguage,
    live: bool,
    max_rail_cells: int,
    lineage_margin: int,
    mini_compact_rails: bool,
    body_rows: tuple[Text, ...],
    title_lines: tuple[str, ...],
) -> RenderedCard:
    """Build one `RenderedCard` for a `CheckerVerdictNode` shared by wide DAG and narrow streams."""
    color, glyph, status_lbl, dur_lbl, hdr_left, hdr_right, hdr_r_style, muted, working = (
        _checker_node_visual_spec(
            node,
            live=live,
            language=language,
            max_rail_cells=max_rail_cells,
        )
    )
    parent_ids = [p.removeprefix("chk:") for p in node.parent_keys if p.startswith("chk:")]
    left_cells = cell_width(f"{glyph} {status_lbl}  {dur_lbl}".strip())
    lineage_tag = (
        format_parent_lineage_tag(
            parent_ids,
            max_cells=max(4, width - 4 - left_cells - lineage_margin),
            language=language,
        )
        if (parent_ids and not zoom.is_mini)
        else ""
    )
    use_mini_rails = zoom.is_mini and mini_compact_rails
    return RenderedCard(
        node=node,
        x=x,
        y=y,
        height=height,
        selected=selected,
        color=color,
        muted=muted,
        id_prefix="",
        title=node.title,
        status_label=status_lbl,
        status_total_label=dur_lbl,
        status_glyph=glyph,
        lineage_tag=lineage_tag,
        lineage_style="dim",
        body_rows=body_rows,
        working=working,
        width=width,
        mini=zoom.is_mini,
        header_left=f"{hdr_left} {glyph}".strip() if use_mini_rails else hdr_left,
        header_right=status_lbl if use_mini_rails else hdr_right,
        header_right_style=hdr_r_style,
        title_lines=title_lines,
    )


def _checker_node_visual_spec(
    node: CheckerVerdictNode,
    *,
    live: bool,
    language: UiLanguage,
    max_rail_cells: int,
) -> tuple[str, str, str, str, str, str, str, bool, bool]:
    """Return `(color, glyph, status_label, duration_label, header_left, header_right, right_style, muted, working)`."""
    eid = node.exploration_id
    is_baseline = eid == BASELINE_ID
    if node.verdict == "knowledge_verified":
        color, glyph, status_key, muted, working = (
            COLOR_BLUE,
            "✓",
            "Knowledge verified",
            False,
            False,
        )
        hdr_left = translate("Knowledge", language)
    elif node.verdict == "reviewing":
        color, glyph, status_key, muted, working = (
            COLOR_SKY,
            "●",
            "Reviewing",
            False,
            live,
        )
        hdr_left = f"#{eid}" if eid else translate("Review", language)
    elif node.verdict == "stepping_stone":
        color, glyph, status_key, muted, working = (
            COLOR_LIME,
            "✓",
            "Stepping stone",
            False,
            False,
        )
        hdr_left = f"#{eid}" if eid else f"#{node.review_number or 1}"
    elif node.verdict == "rejected":
        color, glyph, status_key, muted, working = (
            COLOR_ROSE,
            "○",
            "Not passed",
            True,
            False,
        )
        hdr_left = f"#{eid}" if eid else f"#{node.review_number or 1}"
    else:
        color = "default" if is_baseline else COLOR_GREEN
        glyph = "✓"
        status_key = "Baseline" if is_baseline else "Adopted"
        muted = False
        working = False
        hdr_left = f"#{eid}" if eid else f"#{node.review_number or 1}"

    dur_lbl = (
        format_minute_duration(round(node.review_seconds))
        if (node.review_seconds is not None and node.review_seconds > 0)
        else ""
    )
    a_mdl = compact_model_badge(node.author_model, max_cells=10)
    c_mdl = compact_model_badge(node.checker_model, max_cells=10)
    c_seat = compact_author_badge(node.checker_agent, max_cells=8)
    hdr_right = ""
    if max_rail_cells >= 6:
        candidates: list[str] = []
        if a_mdl and c_mdl and c_seat:
            candidates.append(f"{a_mdl}→{c_mdl}  {c_seat}")
        if a_mdl and c_mdl:
            candidates.append(
                f"{a_mdl} → {c_mdl}" if a_mdl != c_mdl else f"{c_mdl}  {c_seat}".strip()
            )
        if c_seat and c_mdl:
            candidates.append(f"{c_seat}  {c_mdl}")
        if c_seat:
            candidates.append(c_seat)
        for cand in candidates:
            if cand and cell_width(cand) <= max_rail_cells:
                hdr_right = cand
                break
    right_style = COLOR_SKY if (a_mdl and c_mdl and a_mdl != c_mdl) else "dim"
    return (
        color,
        glyph,
        translate(status_key, language),
        dur_lbl,
        hdr_left,
        hdr_right,
        right_style,
        muted,
        working,
    )


def _checker_card_body_rows(
    node: CheckerVerdictNode,
    *,
    box_width: int,
    zoom: ZoomMetrics,
    language: UiLanguage,
    effective_baselines: Mapping[ComparisonKey, MeasuredBaseline],
    effective_items_by_id: Mapping[str, ExplorationItem],
    inactive_label_for: Callable[[ExplorationItem], str | None],
) -> tuple[Text, ...]:
    """Build 1–2 concise attribution and verified-metric body rows for a `CheckerVerdictNode`."""
    if zoom.is_mini:
        return ()
    inner_w = max(10, box_width - 4)
    is_zh = language == "zh"
    rows: list[Text] = []

    if node.verdict == "knowledge_verified":
        txt = (
            f"✓ {node.knowledge_card_count} 篇九小节卡  +{node.knowledge_script_count} 配套脚本"
            if is_zh
            else f"✓ {node.knowledge_card_count} 9-section cards  +{node.knowledge_script_count} scripts"
        )
        row = Text(txt, style=COLOR_SKY, no_wrap=True)
        row.truncate(inner_w, overflow="ellipsis")
        return (row,)

    ag_cap = 7 if inner_w < 38 else 12
    chk_cap = 7 if inner_w < 38 else 10
    a_ag = compact_author_badge(node.author_agent, max_cells=ag_cap)
    c_ag = compact_author_badge(node.checker_agent, max_cells=chk_cap)
    pair_txt = f"{a_ag} → {c_ag}" if (a_ag and c_ag) else (c_ag or a_ag)
    if node.exploration_id == BASELINE_ID:
        scope_txt = "基准真值锚点" if is_zh else "ground-truth anchor"
    elif node.verdict == "adopted":
        n_cond = len(node.adopted_conditions)
        scope_txt = (
            (f"采纳 {n_cond} 工况" if n_cond > 0 else "独立盲审通过")
            if is_zh
            else (f"{n_cond} cond adopted" if n_cond > 0 else "blind review approved")
        )
    elif node.verdict == "stepping_stone":
        scope_txt = (
            "正交机制垫脚石"
            if is_zh
            else ("stepping stone" if inner_w < 38 else "orthogonal stepping stone")
        )
    elif node.verdict == "reviewing":
        scope_txt = "独立盲审中" if is_zh else "blind review active"
    else:
        scope_txt = "盲审未通过" if is_zh else "verdict rejected"

    meta_line = f"{pair_txt}  {scope_txt}".strip()
    meta_row = Text(
        meta_line,
        style=COLOR_SKY if node.verdict == "reviewing" else "dim",
        no_wrap=True,
    )
    meta_row.truncate(inner_w, overflow="ellipsis")
    rows.append(meta_row)

    if not zoom.is_compact:
        if node.item is not None and node.item.measurements:
            metric_rows = layout_card_rows(
                build_card_metric_or_stage_rows(
                    node.item,
                    node.item.status,
                    baselines=effective_baselines,
                    items_by_id=effective_items_by_id,
                    language=language,
                    inactive_label=inactive_label_for(node.item),
                )[:1],
                inner_width=inner_w,
            )
            rows.extend(metric_rows[:1])
        elif node.verdict_reason:
            clean_reason = " ".join(node.verdict_reason.replace("`", "").replace("**", "").split())
            reason_row = Text(clean_reason, style="dim", no_wrap=True)
            reason_row.truncate(inner_w, overflow="ellipsis")
            rows.append(reason_row)
    return tuple(rows)


# ----------------------------------------------------------------------
# 3. `sidecar-watchdog` Supervision & Strategic Reflection Timeline
# ----------------------------------------------------------------------


def _layout_watchdog_graph(
    nodes: Sequence[WatchdogAuditNode],
    *,
    wires: DagWireGrid,
    selected: GraphNode | None,
    zoom: ZoomMetrics,
    viewport_width: int,
    language: UiLanguage,
) -> SidecarGraphLayout:
    """Lay out chronological Watchdog check-ins and `★ Strategic reflection` milestone waves."""
    if not nodes:
        return SidecarGraphLayout()

    is_narrow = 0 < viewport_width < NARROW_VIEWPORT_THRESHOLD

    if is_narrow:
        wd_cols = 1
        box_w = min(44, max(24, (viewport_width or 42) - 2 * CANVAS_PAD_X - 2))
        gutter_w = 0
        wd_x0 = CANVAS_PAD_X
    else:
        box_w = 28 if zoom.is_mini else (34 if zoom.is_compact else max(38, round(40 * zoom.scale)))
        gutter_w = 5 if zoom.is_mini else 6
        wd_x0 = CANVAS_PAD_X + 3
        wd_step = box_w + gutter_w
        usable_w = max(box_w, (viewport_width or 148) - wd_x0 - CANVAS_PAD_X - 3)
        wd_cols = max(2, min(4, (usable_w + gutter_w) // wd_step))

    prepared: list[
        tuple[WatchdogAuditNode, tuple[str, ...], str, str, str, str, str, str, str]
    ] = []
    for node in nodes:
        color, glyph, status_lbl, hdr_right, hdr_r_style, target_tag = _watchdog_node_visual_spec(
            node,
            box_width=box_w,
            is_mini=zoom.is_mini,
            language=language,
        )
        t_lines = (
            (node.headline,)
            if zoom.is_mini
            else wrap_card_title(node.headline, max(8, box_w - 4), max_lines=2)
        )
        prepared.append(
            (
                node,
                t_lines,
                color,
                glyph,
                status_lbl,
                f"#{node.review_number}",
                hdr_right,
                hdr_r_style,
                target_tag,
            )
        )

    num_rows = (len(prepared) + wd_cols - 1) // wd_cols
    cur_y = CANVAS_PAD_Y
    prev_row_wire_y = 0
    prev_row_right_x = 0
    prev_row_bottom = 0
    cards: list[RenderedCard] = []

    for r_idx in range(num_rows):
        row_slice = prepared[r_idx * wd_cols : (r_idx + 1) * wd_cols]
        row_card_h = 3 if zoom.is_mini else max(2 + len(entry[1]) + 1 for entry in row_slice)
        wire_y = node_midpoint(cur_y, row_card_h)

        for c_idx, (
            node,
            t_lines,
            color,
            glyph,
            status_lbl,
            hdr_left,
            hdr_right,
            hdr_r_style,
            target_tag,
        ) in enumerate(row_slice):
            global_idx = r_idx * wd_cols + c_idx
            x = wd_x0 + c_idx * (box_w + gutter_w)
            cards.append(
                RenderedCard(
                    node=node,
                    x=x,
                    y=cur_y,
                    height=row_card_h,
                    selected=nodes_equal(node, selected),
                    color=color,
                    muted=not node.is_intervention and not node.is_reflection,
                    id_prefix="",
                    title=node.headline,
                    status_label=status_lbl,
                    status_glyph=glyph,
                    lineage_tag=target_tag,
                    lineage_style=COLOR_LAVENDER if node.is_reflection else "dim",
                    body_rows=(),
                    working=False,
                    width=box_w,
                    mini=zoom.is_mini,
                    header_left=f"{hdr_left} {glyph}".strip() if zoom.is_mini else hdr_left,
                    header_right=hdr_right,
                    header_right_style=hdr_r_style,
                    title_lines=t_lines,
                )
            )

            if global_idx == 0:
                continue
            prev_node = prepared[global_idx - 1][0]
            pair = {(prev_node.node_key, node.node_key)}

            if wd_cols == 1:
                cx = wd_x0 + box_w // 2
                wires.add_bits(cx, cur_y - 2, LINE_UP | LINE_DOWN, pair)
                wires.set_arrow(cx, cur_y - 1, ARROWHEAD_DOWN, pair)
            elif c_idx > 0:
                prev_end = x - gutter_w
                arrow_x = x - 2
                wires.set_arrow(arrow_x, wire_y, ARROWHEAD, pair)
                wires.draw_routed_edge(
                    (prev_end, wire_y), (arrow_x - 1, wire_y), prev_end + 2, pair
                )
            else:
                wires.draw_wrapped_chain_turn(
                    prev_right_x=prev_row_right_x,
                    prev_wire_y=prev_row_wire_y,
                    gap_y=prev_row_bottom,
                    turn_left_x=wd_x0 - 3,
                    wire_y=wire_y,
                    arrow_x=x - 2,
                    pairs=pair,
                )

        prev_row_wire_y = wire_y
        prev_row_right_x = wd_x0 + (len(row_slice) - 1) * (box_w + gutter_w) + box_w
        prev_row_bottom = cur_y + row_card_h
        cur_y = prev_row_bottom + 2

    used_cols = min(len(prepared), wd_cols)
    wrap_pad = 2 if (wd_cols > 1 and num_rows > 1) else 0
    total_w = wd_x0 + (used_cols - 1) * (box_w + gutter_w) + box_w + wrap_pad + CANVAS_PAD_X
    total_h = max(0, cur_y - 2) + CANVAS_PAD_Y
    return SidecarGraphLayout(cards=tuple(cards), canvas_width=total_w, canvas_height=total_h)


def _watchdog_node_visual_spec(
    node: WatchdogAuditNode,
    *,
    box_width: int,
    is_mini: bool,
    language: UiLanguage,
) -> tuple[str, str, str, str, str, str]:
    """Resolve `(color, glyph, status_label, header_right, header_right_style, target_tag)`."""
    action_map: dict[str, tuple[str, str, str]] = {
        "repair_pool": ("!", "Pool repair", COLOR_ROSE),
        "invalidate": ("!", "Pool repair", COLOR_ROSE),
        "demote": ("!", "Pool repair", COLOR_ROSE),
        "kick_respawn": ("↻", "Seat respawn", COLOR_AMBER),
        "preempt_steer": ("⚡", "Preempt steer", COLOR_BLUE),
        "queue_steer": ("▸", "Step steer", COLOR_SKY),
        "observe": ("✓", "Healthy pulse", COLOR_GREEN),
    }
    glyph, action_key, base_color = action_map.get(
        node.action,
        ("●", "Oversight pulse", COLOR_SKY),
    )
    action_lbl = translate(action_key, language)

    if node.is_reflection:
        color = COLOR_ROSE if base_color == COLOR_ROSE else COLOR_LAVENDER
        glyph = "★"
        refl_lbl = translate("Strategic reflection", language)
        full_refl = f"{refl_lbl}  {action_lbl}"
        short_refl = f"Reflection  {action_lbl}" if language == "en" else full_refl
        status_lbl = (
            refl_lbl
            if (is_mini or box_width < 32)
            else (full_refl if cell_width(full_refl) + 6 <= box_width else short_refl)
        )
        hdr_right = translate("★ Reflection #{cycle}", language).format(
            cycle=node.reflection_cycle or 1
        )
        hdr_r_style = f"bold {COLOR_LAVENDER}"
    else:
        color = base_color
        status_lbl = action_lbl
        hdr_right = compact_author_badge(node.auditor_agent, max_cells=14)
        hdr_r_style = "dim"

    if is_mini:
        return (color, glyph, status_lbl, hdr_right, hdr_r_style, "")

    target_bits: list[str] = [f"#{nid}" for nid in node.target_nodes[:2]]
    if not target_bits and node.target_seats:
        target_bits.append(compact_author_badge(node.target_seats[0], max_cells=11))
    elif node.target_seats and len(target_bits) == 1:
        target_bits.append(compact_author_badge(node.target_seats[0], max_cells=9))

    budget = max(0, box_width - 4 - cell_width(f"{glyph} {status_lbl}") - 3)
    target_tag = ""
    for count in range(len(target_bits), 0, -1):
        cand = " ".join(target_bits[:count])
        if cell_width(cand) <= budget:
            target_tag = cand
            break
    return (color, glyph, status_lbl, hdr_right, hdr_r_style, target_tag)
