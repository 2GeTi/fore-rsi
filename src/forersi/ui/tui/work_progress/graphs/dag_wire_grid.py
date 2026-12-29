# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner 2D orthogonal DAG wire grid, crossings, bridges, and lineage highlighting.

Owns all terminal wire-cell raster buffers shared by `ExplorationGraph` and
`sidecar_graph_layout.py` with zero Textual or `WorkProgressApp` dependencies:
- Directional box-drawing bitmasks (`LINE_LEFT|RIGHT|UP|DOWN`) and junction tracking so
  non-junction perpendicular crossings render as `╪` while true tees/elbows use box glyphs.
- Per-bit `(parent_id, child_id)` lineage attribution so selecting a node highlights only the
  incoming parent (bold blue) and outgoing child (sky) branches passing through shared cells.
- Skip-level `┄ #parent ┄` bridges, multi-parent merge collectors, and wrapped chain U-turns.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from forersi.ui.tui.work_progress.graphs.canvas_geometry import (
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    node_midpoint,
)
from forersi.ui.tui.work_progress.i18n import COLOR_BLUE, COLOR_SKY

__all__ = [
    "ARROWHEAD_DOWN",
    "ARROWHEAD_LEFT",
    "DagWireGrid",
]

ARROWHEAD_LEFT = "◄"
ARROWHEAD_DOWN = "▼"
_SKIP_RAIL_GLYPH = "┄"
_EDGE_STYLE = "dim"

_ARROW_PRIORITY: dict[str, int] = {
    ARROWHEAD: 3,
    ARROWHEAD_LEFT: 2,
    ARROWHEAD_DOWN: 1,
}


def _lineage_style_for(
    pairs: set[tuple[str, str]] | None,
    selected_id: str | None,
) -> str:
    """Return semantic wire style: bold blue for incoming parents, sky for outgoing children."""
    if selected_id and pairs:
        if any(child == selected_id for _, child in pairs):
            return f"bold {COLOR_BLUE}"
        if any(parent == selected_id for parent, _ in pairs):
            return COLOR_SKY
    return _EDGE_STYLE


def _merge_branch_rows(target_y: int, target_height: int, count: int) -> list[int]:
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


class DagWireGrid:
    """Single-owner 2D wire raster grid for DAG, sidecar, and wrapped Watchdog connectors.

    Replaces nine parallel mutable edge containers previously exposed on `ExplorationGraph`,
    maintaining exact directional bitmasks, crossing junctions, arrowheads, skip bridges, and
    row-level lineage indexes for O(dirty_rows) selection invalidation.
    """

    __slots__ = (
        "_arrows",
        "_bridge_cells",
        "_cell_bit_lineages",
        "_cell_lineages",
        "_edge_bits",
        "_junction_cells",
        "_node_wire_rows",
    )

    def __init__(self) -> None:
        """Initialize empty wire raster tables."""
        self._edge_bits: dict[tuple[int, int], int] = {}
        self._junction_cells: set[tuple[int, int]] = set()
        self._bridge_cells: dict[tuple[int, int], str] = {}
        self._arrows: dict[tuple[int, int], str] = {}
        self._cell_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self._cell_bit_lineages: dict[tuple[int, int, int], set[tuple[str, str]]] = defaultdict(set)
        self._node_wire_rows: dict[str, set[int]] = defaultdict(set)

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def wire_rows_for(self, node_id: str) -> frozenset[int]:
        """Return all canvas row indices touched by wires incident to `node_id`."""
        rows = self._node_wire_rows.get(node_id)
        return frozenset(rows) if rows else frozenset()

    def max_x_in_y_band(self, band_top: int, band_bottom: int) -> int:
        """Return the rightmost occupied wire/arrow/bridge column+1 inside `[band_top, band_bottom)`."""
        rightmost = 0
        for (ex, ey), mask in self._edge_bits.items():
            if mask and band_top <= ey < band_bottom and ex + 1 > rightmost:
                rightmost = ex + 1
        for ax, ay in self._arrows:
            if band_top <= ay < band_bottom and ax + 1 > rightmost:
                rightmost = ax + 1
        for bx, by in self._bridge_cells:
            if band_top <= by < band_bottom and bx + 1 > rightmost:
                rightmost = bx + 1
        return rightmost

    def resolve_cell(
        self,
        x: int,
        y: int,
        selected_id: str | None,
    ) -> tuple[str, str | None]:
        """Resolve `(glyph, style)` for canvas cell `(x, y)` with bit-level selection highlights."""
        if (arrow_glyph := self._arrows.get((x, y))) is not None:
            return (
                arrow_glyph,
                _lineage_style_for(self._cell_lineages.get((x, y)), selected_id),
            )
        if (bridge_ch := self._bridge_cells.get((x, y))) is not None:
            return (
                bridge_ch,
                _lineage_style_for(self._cell_lineages.get((x, y)), selected_id),
            )
        total_mask = self._edge_bits.get((x, y), 0)
        if not total_mask:
            return (" ", None)
        if selected_id:
            in_mask = 0
            out_mask = 0
            for bit in (LINE_LEFT, LINE_RIGHT, LINE_UP, LINE_DOWN):
                bit_pairs = self._cell_bit_lineages.get((x, y, bit))
                if not bit_pairs:
                    continue
                if any(child == selected_id for _, child in bit_pairs):
                    in_mask |= bit
                if any(parent == selected_id for parent, _ in bit_pairs):
                    out_mask |= bit
            if in_mask:
                return (BOX_LINE_GLYPHS.get(in_mask, "─"), f"bold {COLOR_BLUE}")
            if out_mask:
                return (BOX_LINE_GLYPHS.get(out_mask, "─"), COLOR_SKY)
        has_h = bool(total_mask & (LINE_LEFT | LINE_RIGHT))
        has_v = bool(total_mask & (LINE_UP | LINE_DOWN))
        if has_h and has_v and (x, y) not in self._junction_cells:
            return (BRIDGE_CROSS_GLYPH, _EDGE_STYLE)
        return (BOX_LINE_GLYPHS.get(total_mask, " "), _EDGE_STYLE)

    # ------------------------------------------------------------------
    # State mutations & wire routing primitives
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset all wire, junction, arrow, bridge, and lineage buffers atomically."""
        self._edge_bits.clear()
        self._junction_cells.clear()
        self._bridge_cells.clear()
        self._arrows.clear()
        self._cell_lineages.clear()
        self._cell_bit_lineages.clear()
        self._node_wire_rows.clear()

    def record_lineages(
        self,
        x: int,
        y: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Bind `(parent_id, child_id)` lineages on `(x, y)` for interactive selection highlights."""
        if not pairs:
            return
        self._cell_lineages[x, y].update(pairs)
        for parent_id, child_id in pairs:
            self._node_wire_rows[parent_id].add(y)
            self._node_wire_rows[child_id].add(y)

    def add_bits(
        self,
        x: int,
        y: int,
        mask: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Record directional box-drawing bits (`LINE_LEFT`/`RIGHT`/`UP`/`DOWN`) and per-bit lineages."""
        self._edge_bits[x, y] = self._edge_bits.get((x, y), 0) | mask
        if pairs:
            for bit in (LINE_LEFT, LINE_RIGHT, LINE_UP, LINE_DOWN):
                if mask & bit:
                    self._cell_bit_lineages[x, y, bit].update(pairs)
            self.record_lineages(x, y, pairs)

    def add_junction(self, x: int, y: int) -> None:
        """Mark `(x, y)` as an intentional corner/tee junction rather than an over-under crossing."""
        self._junction_cells.add((x, y))

    def set_arrow(
        self,
        x: int,
        y: int,
        glyph: str,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Place directional arrowhead `glyph` on `(x, y)` and bind `pairs` lineages."""
        existing = self._arrows.get((x, y))
        if existing is None or _ARROW_PRIORITY.get(glyph, 0) >= _ARROW_PRIORITY.get(existing, 0):
            self._arrows[x, y] = glyph
        self.record_lineages(x, y, pairs)

    def draw_skip_bridge(
        self,
        x0: int,
        y: int,
        parent_id: str,
        pairs: set[tuple[str, str]],
        *,
        box_width: int,
    ) -> None:
        """Draw a `┄┄┄ #parent ┄┄┄` pass-through bridge across a skipped intermediate column."""
        max_tag = max(2, box_width - 6)
        raw_tag = f"#{parent_id}"
        if len(raw_tag) > max_tag:
            raw_tag = raw_tag[: max_tag - 1] + "…"
        tag = f" {raw_tag} "
        left_pad = (box_width - len(tag)) // 2
        right_pad = box_width - len(tag) - left_pad
        bridge = (_SKIP_RAIL_GLYPH * left_pad) + tag + (_SKIP_RAIL_GLYPH * right_pad)
        for offset, ch in enumerate(bridge):
            cx = x0 + offset
            self._bridge_cells[cx, y] = ch
            self.record_lineages(cx, y, pairs)

    def draw_routed_edge(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        mid_x: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Route `(x0, y0) -> (mid_x, y0) -> (mid_x, y1) -> (x1, y1)` tracking junctions vs crossings."""
        x0, y0 = start
        x1, y1 = end
        if x1 < x0:
            return
        if y0 == y1:
            for x in range(x0, x1 + 1):
                self.add_bits(x, y0, LINE_LEFT | LINE_RIGHT, pairs)
            return
        pivot_x = max(x0, min(x1, mid_x))
        self.add_bits(x0, y0, LINE_LEFT, pairs)
        for x in range(x0, pivot_x):
            self.add_bits(x, y0, LINE_RIGHT, pairs)
            self.add_bits(x + 1, y0, LINE_LEFT, pairs)
        self.add_junction(pivot_x, y0)
        step = 1 if y1 > y0 else -1
        out_bit = LINE_DOWN if step > 0 else LINE_UP
        in_bit = LINE_UP if step > 0 else LINE_DOWN
        for y in range(y0, y1, step):
            self.add_bits(pivot_x, y, out_bit, pairs)
            self.add_bits(pivot_x, y + step, in_bit, pairs)
        self.add_junction(pivot_x, y1)
        for x in range(pivot_x, x1):
            self.add_bits(x, y1, LINE_RIGHT, pairs)
            self.add_bits(x + 1, y1, LINE_LEFT, pairs)
        self.add_bits(x1, y1, LINE_RIGHT, pairs)

    def draw_wrapped_chain_turn(
        self,
        *,
        prev_right_x: int,
        prev_wire_y: int,
        gap_y: int,
        turn_left_x: int,
        wire_y: int,
        arrow_x: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Route a wrapped row-end U-turn from `prev_right_x` across `gap_y` into `arrow_x`."""
        turn_right_x = prev_right_x + 1
        self.add_bits(prev_right_x, prev_wire_y, LINE_LEFT | LINE_RIGHT, pairs)
        self.add_bits(turn_right_x, prev_wire_y, LINE_LEFT | LINE_DOWN, pairs)
        self.add_junction(turn_right_x, prev_wire_y)
        for wy in range(prev_wire_y + 1, gap_y):
            self.add_bits(turn_right_x, wy, LINE_UP | LINE_DOWN, pairs)
        self.add_bits(turn_right_x, gap_y, LINE_LEFT | LINE_UP, pairs)
        self.add_junction(turn_right_x, gap_y)
        for wx in range(turn_left_x + 1, turn_right_x):
            self.add_bits(wx, gap_y, LINE_LEFT | LINE_RIGHT, pairs)
        self.add_bits(turn_left_x, gap_y, LINE_RIGHT | LINE_DOWN, pairs)
        self.add_junction(turn_left_x, gap_y)
        for wy in range(gap_y + 1, wire_y):
            self.add_bits(turn_left_x, wy, LINE_UP | LINE_DOWN, pairs)
        self.add_bits(turn_left_x, wire_y, LINE_RIGHT | LINE_UP, pairs)
        self.add_junction(turn_left_x, wire_y)
        for wx in range(turn_left_x + 1, arrow_x):
            self.add_bits(wx, wire_y, LINE_LEFT | LINE_RIGHT, pairs)
        self.set_arrow(arrow_x, wire_y, ARROWHEAD, pairs)

    def draw_routed_dag_wires(
        self,
        *,
        positions: Mapping[object, tuple[int, int]],
        edges: Sequence[tuple[object, object]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        column_widths: Mapping[int, int],
        gutter_width: int,
        edge_lineages: Mapping[tuple[object, object], set[tuple[str, str]]],
        bridge_label_prefix_strip: str = "",
    ) -> None:
        """Route skip-level bridges, staggered column lanes, and incoming merge junctions."""
        incoming: dict[str, list[object]] = defaultdict(list)
        for src, dst in edges:
            if isinstance(dst, str):
                incoming[dst].append(src)
        for srcs in incoming.values():
            srcs.sort(key=lambda s: node_midpoint(positions[s][1], heights[s]))

        col_sources: dict[int, list[object]] = defaultdict(list)
        for src, _ in edges:
            sx = positions[src][0]
            if src not in col_sources[sx]:
                col_sources[sx].append(src)
        source_channels: dict[tuple[int, object], int] = {}
        usable = max(1, gutter_width - 5)
        for sx, grp in col_sources.items():
            ordered = sorted(grp, key=lambda k: node_midpoint(positions[k][1], heights[k]))
            start_lane = max(0, (usable - min(len(ordered), usable)) // 2)
            for idx, s_node in enumerate(ordered):
                source_channels[sx, s_node] = (start_lane + idx) % usable

        waypoint_lineages: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
        for (src, dst), pairs in edge_lineages.items():
            if isinstance(src, tuple):
                waypoint_lineages[src].update(pairs)
            if isinstance(dst, tuple):
                waypoint_lineages[dst].update(pairs)
        for key, (wx, wy) in positions.items():
            if isinstance(key, tuple):
                lbl = str(key[0])
                if bridge_label_prefix_strip:
                    lbl = lbl.removeprefix(bridge_label_prefix_strip)
                self.draw_skip_bridge(
                    wx,
                    wy,
                    lbl,
                    waypoint_lineages.get(key, set()),
                    box_width=column_widths[depths[key]],
                )

        for src, dst in edges:
            if isinstance(dst, str):
                continue
            sx, sy = positions[src]
            tx, ty = positions[dst]
            start_x = sx + column_widths[depths[src]]
            self.draw_routed_edge(
                (start_x, node_midpoint(sy, heights[src])),
                (tx - 1, ty),
                start_x + 1 + source_channels[sx, src],
                edge_lineages.get((src, dst), set()),
            )

        for target, srcs in incoming.items():
            tx, ty = positions[target]
            th = heights[target]
            center_y = node_midpoint(ty, th)
            arrow_x = tx - 2
            if len(srcs) == 1:
                src = srcs[0]
                sx, sy = positions[src]
                start_x = sx + column_widths[depths[src]]
                pairs = edge_lineages.get((src, target), set())
                self.set_arrow(arrow_x, center_y, ARROWHEAD, pairs)
                self.draw_routed_edge(
                    (start_x, node_midpoint(sy, heights[src])),
                    (arrow_x - 1, center_y),
                    start_x + 1 + source_channels[sx, src],
                    pairs,
                )
                continue

            merge_x = tx - 3
            merged_pairs: set[tuple[str, str]] = set()
            for attach_y, src in zip(_merge_branch_rows(ty, th, len(srcs)), srcs, strict=True):
                sx, sy = positions[src]
                start_x = sx + column_widths[depths[src]]
                pairs = edge_lineages.get((src, target), set())
                merged_pairs.update(pairs)
                self.draw_routed_edge(
                    (start_x, node_midpoint(sy, heights[src])),
                    (merge_x - 1, attach_y),
                    start_x + 1 + source_channels[sx, src],
                    pairs,
                )
                self.add_bits(merge_x, attach_y, LINE_LEFT, pairs)
                self.add_junction(merge_x, attach_y)
                if attach_y != center_y:
                    step = 1 if center_y > attach_y else -1
                    out_b = LINE_DOWN if step > 0 else LINE_UP
                    in_b = LINE_UP if step > 0 else LINE_DOWN
                    for wy in range(attach_y, center_y, step):
                        self.add_bits(merge_x, wy, out_b, pairs)
                        self.add_bits(merge_x, wy + step, in_b, pairs)
                self.add_bits(merge_x, center_y, LINE_RIGHT, pairs)
            self.add_junction(merge_x, center_y)
            self.set_arrow(arrow_x, center_y, ARROWHEAD, merged_pairs)
