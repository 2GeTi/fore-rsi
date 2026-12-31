# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG, Watchdog chain, and sidecar canvas unified on `WireGrid` + `layout_elastic_dag`."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Literal

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Offset, Region
from textual.message import Message

from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    comparison_key,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    ARROWHEAD,
    ARROWHEAD_DOWN,
    ARROWHEAD_LEFT,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    BakedCometBox,
    CanvasPanScrollView,
    VirtualizedCardCanvas,
    WireGrid,
    compose_box_and_wire_row,
    format_ruled_banner,
    node_midpoint,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    BOX_WIDTH,
    CANVAS_PAD_X,
    CANVAS_PAD_Y,
    CARD_HEIGHT,
    GUTTER_WIDTH,
    MAX_BASELINE_CARD_METRIC_ROWS,
    MAX_CARD_METRIC_ROWS,
    MAX_ELASTIC_BOX_WIDTH,
    ROW_GAP,
    WATCHDOG_BOX_WIDTH,
    WATCHDOG_CARD_HEIGHT,
    WATCHDOG_GUTTER_WIDTH,
    CardMetricRow,
    GraphNode,
    ProvisionalNode,
    RenderedCard,
    abbreviate_metric_name,
    bake_node_card,
    compact_condition_label,
    filter_distinct_reference_measurements,
    format_card_delta,
    format_card_metric,
    format_compact_metric_row,
    format_node_sessions_card_row,
    format_parent_lineage_tag,
    layout_card_rows,
    layout_elastic_dag,
    measure_card_natural_width,
    merge_branch_rows,
    nodes_equal,
    select_card_measurements,
    wire_selection_id,
    wrap_card_title,
)
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    SidecarViewProjection,
    WatchdogAuditNode,
    extract_watchdog_review_number,
)
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    compact_author_badge,
    compact_model_badge,
    compact_node_owner_badge,
    compact_provisional_owner_badge,
    gain_tier,
    gain_tier_styles,
    localize_knowledge_category,
    measurement_parent_gains,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    NodePhaseTimings,
    format_card_phase_breakdown_row,
    format_card_total_status_parts,
    provisional_timing_signature,
    reserved_card_status_template,
)
from forersi.ui.tui.work_progress.session.team_snapshot import resolve_provisional_visual
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, format_minute_duration

__all__ = ["ExplorationGraph"]

_NARROW_W = 86
_WD_ACTIONS = {
    "repair_pool": ("!", "Pool repair", COLOR_ROSE),
    "invalidate": ("!", "Pool repair", COLOR_ROSE),
    "demote": ("!", "Pool repair", COLOR_ROSE),
    "kick_respawn": ("↻", "Seat respawn", COLOR_AMBER),
    "preempt_steer": ("⚡", "Preempt steer", COLOR_BLUE),
    "queue_steer": ("▸", "Step steer", COLOR_SKY),
    "observe": ("✓", "Healthy pulse", COLOR_GREEN),
}
_COMPACT_LABELS = (
    ("Queued for experiment", "Queued for eval"),
    ("Queued for review", "Review queued"),
    ("Awaiting conclusion", "To conclude"),
    ("Experimenting (", "Eval ("),
    ("Reviewing (", "Review ("),
)


class ExplorationGraph(VirtualizedCardCanvas[RenderedCard]):
    """Virtualized scrollable canvas rendering the exploration DAG, Watchdog chain, and sidecar graphs."""

    class Selected(Message):
        def __init__(self, item: GraphNode) -> None:
            super().__init__()
            self.item = item

    DEFAULT_CSS = "ExplorationGraph { height: 1fr; }"
    BINDINGS: ClassVar[list[BindingType]] = [
        *CanvasPanScrollView.BINDINGS,
        *((k, f"move_node('{k}')", "") for k in ("left", "right", "up", "down")),
        ("enter", "activate_selected", ""),
        ("minus", "app.zoom_graph(-1)", ""),
        ("plus,equals_sign", "app.zoom_graph(1)", ""),
        ("0", "app.zoom_graph(0)", ""),
    ]
    ZOOM_LEVELS = (50, 75, 100, 125, 150)

    def __init__(self) -> None:
        super().__init__()
        self.selected: GraphNode | None = None
        self.zoom_percent = 100
        self.node_regions: dict[Region, GraphNode] = {}
        self.wires = WireGrid()
        self.node_boxes: dict[tuple[int, int], tuple[int, Text]] = {}
        self.initial_viewport_centered = False
        self._last_sidecar: SidecarViewProjection | None = None
        self._last_sidecar_w = -1
        self._last_prov_cap: int | None = None
        self._last_prov_keys: frozenset[str] = frozenset()
        self._body_cache: dict[tuple[object, ...], tuple[Text, ...]] = {}
        self._baked_cache: dict[tuple[object, ...], BakedCometBox] = {}

    def _add_card(self, card: RenderedCard) -> None:
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        if card.node is not None:
            self.node_regions[Region(card.x, card.y, card.width, card.height)] = card.node
        self.paint_card(card)

    def on_resize(self, event: events.Resize) -> None:
        if (
            self._last_sidecar is not None
            and event.size.width > 0
            and abs(event.size.width - self._last_sidecar_w) >= 6
        ):
            self.show_items([], self.selected, (), sidecar_projection=self._last_sidecar)
        elif (
            self.display
            and self.app.initial_redraw_done
            and self.app.active_graph_mode == "exploration"
            and self.app.provisional_nodes
            and self.provisional_viewport_width_cap() != self._last_prov_cap
        ):
            self.app.render_active_upper_graph(selection=self.selected, allow_auto_fallback=False)

    def show_items(
        self,
        items: list[ExplorationItem],
        selected: GraphNode | None = None,
        watchdog_reports: Sequence[Path] = (),
        provisional_nodes: Sequence[ProvisionalNode] = (),
        *,
        sidecar_projection: SidecarViewProjection | None = None,
    ) -> None:
        """Compute parent-aligned DAG or sidecar graph geometry, rasterize wires, and render cards."""
        old_sz = (self.canvas_width, self.canvas_height)
        self._last_sidecar, self._last_sidecar_w, self.selected = (
            sidecar_projection,
            self.viewport_width(0),
            selected,
        )
        self.wires.clear()
        self.node_boxes, self.cards, self.active_nodes, self.node_regions = {}, [], [], {}

        if sidecar_projection is not None:
            if sidecar_projection.family == "knowledge":
                cw, ch = self._render_knowledge(sidecar_projection.knowledge_nodes, selected)
            elif sidecar_projection.family == "checker":
                cw, ch = self._render_checker(sidecar_projection.checker_nodes, selected)
            else:
                cw, ch = self._render_watchdog_sidecar(sidecar_projection.watchdog_nodes, selected)
            self._finish_canvas(cw, ch, old_sz)
            return

        scale, mini, compact = (
            self.zoom_percent / 100,
            self.zoom_percent <= 50,
            self.zoom_percent < 100,
        )
        min_w, max_w = self.box_width, self.max_box_width
        gut_w = 7 if mini else (9 if compact else max(7, round(GUTTER_WIDTH * scale)))
        card_h = 3 if mini else (4 if compact else max(4, round(CARD_HEIGHT * scale)))
        row_gap = 1 if scale <= 1 else max(1, round(ROW_GAP * scale))
        by_id = self.app.items_by_id or {
            it.exploration_id: it for it in items if it.exploration_id is not None
        }
        if len(self._body_cache) > 4096:
            self._body_cache.clear()
        if len(self._baked_cache) > 2048:
            self._baked_cache.clear()

        vis = {k: self.app.node_visual(it) for k, it in by_id.items()}
        statuses = {k: v.status for k, v in vis.items()}
        sel_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        live, now = self.app.show_live_progress, time.time()
        referenced_as_parent = {pid for it in items for pid in it.parent_exploration_ids if pid}
        floating_selecting_ids = [
            it.exploration_id
            for it in items
            if it.exploration_id is not None
            and it.exploration_id != BASELINE_ID
            and it.status == "selecting"
            and not it.direction_committed
            and not it.parent_exploration_ids
            and it.exploration_id not in referenced_as_parent
        ]
        floating_set = set(floating_selecting_ids)
        pgraph = {
            it.exploration_id: list(dict.fromkeys(it.parent_exploration_ids))
            for it in items
            if it.exploration_id is not None and it.exploration_id not in floating_set
        }
        all_k = set(pgraph) | {p for ps in pgraph.values() for p in ps if p} | floating_set

        hdrs = {}
        for k in all_k:
            it, v = by_id.get(k), vis.get(k)
            st, sp = (v.status, v.subphase) if v else (None, None)
            p_st = None if (it and it.branch_stop_reason) else st
            col, gl, rlbl = (
                (v.color, v.glyph, self._compact_lbl(v.label))
                if v
                else ("default", "◦", self.app.tr("External reference"))
            )
            tm = self.app.resolve_item_phase_timings(it, status=st, subphase=sp, now_epoch=now)
            slbl, stot = format_card_total_status_parts(
                rlbl,
                it,
                p_st,
                tm,
                language=self.app.language,
                compact=compact,
                reused_label=self.app.tr("Reused"),
            )
            res = reserved_card_status_template(
                rlbl,
                it,
                p_st,
                tm,
                language=self.app.language,
                compact=compact,
                reused_label=self.app.tr("Reused"),
            )
            hdrs[k] = (st, sp, p_st, col, gl, rlbl, slbl, stot, res, tm)

        body_map: dict[str, tuple[Text, ...]] = {}
        title_map: dict[str, tuple[str, ...]] = {}

        def _measure(k: str) -> int:
            it, h = by_id.get(k), hdrs[k]
            ltag, _ = self._lineage_badge(k, it, h[8], h[4], max_w)
            own = (
                compact_node_owner_badge(self.app, it, max_cells=max(12, max_w - 12)) if it else ""
            )
            return measure_card_natural_width(
                id_prefix="",
                title=it.name if it else "",
                status_glyph=h[4],
                status_label=h[8],
                lineage_tag=ltag,
                owner_tag=own,
                body_rows=self._zoom_body_rows(it, h[0], h[9], max_w),
                min_width=min_w,
                max_width=max_w,
                header_left=f"#{k}",
            )

        def _counts(cw_map: Mapping[int, int], tds: Mapping[str, int]) -> dict[str, int]:
            out: dict[str, int] = {}
            for k, it in by_id.items():
                cw = cw_map.get(tds.get(k, 0), min_w)
                br = self._zoom_body_rows(
                    it, statuses.get(k), hdrs[k][9] if k in hdrs else None, cw
                )
                body_map[k] = br
                tl = (it.name,) if mini else wrap_card_title(it.name, max(8, cw - 4), max_lines=2)
                title_map[k] = tl
                out[k] = 0 if mini else (len(br) + max(0, len(tl) - 1))
            return out

        pos, edges, heights, depths, lineages, col_w = layout_elastic_dag(
            pgraph,
            min_box_width=min_w,
            max_box_width=max_w,
            gutter_width=gut_w,
            card_height=card_h,
            row_gap=row_gap,
            measure_natural_width=None if mini else _measure,
            body_row_counts_for_widths=_counts,
        )
        self._draw_dag_wires(pos, edges, heights, depths, col_w, gut_w, lineages)

        if floating_selecting_ids:
            pos = dict(pos)
            heights = dict(heights)
            depths = dict(depths)
            col_w = dict(col_w)
            float_depth = (max(depths.values()) + 1) if depths else 0
            fcw = (
                min_w
                if mini
                else max(min_w, min(max_w, max(_measure(k) for k in floating_selecting_ids)))
            )
            col_w[float_depth] = fcw
            f_heights: dict[str, int] = {}
            for k in floating_selecting_ids:
                it = by_id.get(k)
                br = self._zoom_body_rows(
                    it, statuses.get(k), hdrs[k][9] if k in hdrs else None, fcw
                )
                body_map[k] = br
                tl = (
                    ("",)
                    if it is None
                    else (
                        (it.name,)
                        if mini
                        else wrap_card_title(it.name, max(8, fcw - 4), max_lines=2)
                    )
                )
                title_map[k] = tl
                extra_rows = 0 if mini else (len(br) + max(0, len(tl) - 1))
                f_heights[k] = card_h + extra_rows
            tot_fh = (
                sum(f_heights[k] for k in floating_selecting_ids)
                + max(0, len(floating_selecting_ids) - 1) * row_gap
            )
            gap = 4 if mini else (5 if compact else max(6, round(7 * scale)))
            fx, sy = self._place_right_of_frontier(
                pos=pos,
                heights=heights,
                depths=depths,
                col_widths=col_w,
                statuses=statuses,
                by_id=by_id,
                total_height=tot_fh,
                row_gap=row_gap,
                gap=gap,
            )
            cy = sy
            for k in floating_selecting_ids:
                pos[k] = (fx, cy)
                heights[k] = f_heights[k]
                depths[k] = float_depth
                cy += f_heights[k] + row_gap

        for k, (x, y) in pos.items():
            if not isinstance(k, str):
                continue
            it, h, cw = by_id.get(k), heights[k], col_w[depths[k]]
            st, sp, p_st, col, gl, rlbl, slbl, stot, res, tm = hdrs[k]
            ltag, lst = self._lineage_badge(k, it, res, gl, cw)
            hl, hr, hrs = f"#{k}", "", "dim"
            if mini:
                hl, hr, hrs = self._mini_rails(k, it, st, rlbl, gl)
            elif it and (bud := cw - cell_len(hl) - 9) >= 5:
                hr = compact_node_owner_badge(self.app, it, max_cells=bud)
            self._add_card(
                RenderedCard(
                    it,
                    x,
                    y,
                    h,
                    selected=(k == sel_id),
                    color=col,
                    muted=st in ("retired", "rejected"),
                    title=it.name if it else "",
                    status_label=slbl,
                    status_glyph=gl,
                    lineage_tag=ltag,
                    lineage_style=lst,
                    body_rows=body_map.get(k, ()),
                    working=bool(vis.get(k) and vis[k].working),
                    width=cw,
                    mini=mini,
                    header_left=hl,
                    header_right=hr,
                    header_right_style=hrs,
                    title_lines=title_map.get(k, (it.name if it else "",)),
                    raw_status_label=rlbl,
                    status_total_label=stot,
                    display_status=st,
                    active_status_for_label=p_st,
                    subphase=sp,
                    active_phase=tm.active_phase,
                    timing_display_sig=tm.display_signature(),
                )
            )

        dag_w = max((x + col_w[depths[k]] + CANVAS_PAD_X for k, (x, _) in pos.items()), default=0)
        dag_b = max((y + heights[k] for k, (_, y) in pos.items()), default=0)
        if provisional_nodes:
            pw, pb = self._render_provisional(
                provisional_nodes,
                selected,
                pos,
                heights,
                depths,
                col_w,
                statuses,
                by_id,
                min_w,
                max_w,
                row_gap,
                scale,
                mini,
                compact,
                live,
                now,
            )
            dag_w, dag_b = max(dag_w, pw), max(dag_b, pb)

        wd_w, tot_h = 0, dag_b + (CANVAS_PAD_Y if dag_b else 0)
        if watchdog_reports:
            wd_w, tot_h = self._render_wd_chain(
                watchdog_reports,
                selected if isinstance(selected, Path) else None,
                dag_w,
                dag_b,
                scale,
                mini,
            )
        self._finish_canvas(max(dag_w, wd_w), tot_h, old_sz)

    def _finish_canvas(self, w: int, h: int, old_sz: tuple[int, int]) -> None:
        self.canvas_width, self.canvas_height = w, h
        self.canvas_rows = [self.build_canvas_row(y) for y in range(h)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(w, h) != old_sz)

    def _render_serpentine(
        self,
        cards: Sequence[RenderedCard],
        *,
        x0: int,
        y0: int,
        cols: int,
        box_w: int,
        gutter_w: int,
        row_heights: Sequence[int] | None = None,
        link_pairs: bool = False,
    ) -> tuple[int, int]:
        """Lay out `cards` in `cols`-wide rows with horizontal arrows and serpentine wrap wires."""
        num_r, cy, prev_wy, prev_r, prev_b = (len(cards) + cols - 1) // cols, y0, 0, 0, 0
        for ri in range(num_r):
            sl = cards[ri * cols : (ri + 1) * cols]
            rh = row_heights[ri] if row_heights is not None else max(c.height for c in sl)
            wy = node_midpoint(cy, rh)
            for ci, c in enumerate(sl):
                gi, x = ri * cols + ci, x0 + ci * (box_w + gutter_w)
                c.x, c.y, c.width, c.height = x, cy, box_w, rh
                self._add_card(c)
                if gi == 0:
                    continue
                pair = None
                if (
                    link_pairs
                    and (p_id := wire_selection_id(cards[gi - 1].node))
                    and (c_id := wire_selection_id(c.node))
                ):
                    pair = {(p_id, c_id)}
                if cols == 1:
                    cx = x0 + box_w // 2
                    self.wires.add_bits((cx, cy - 2), LINE_UP | LINE_DOWN, pairs=pair)
                    self.wires.stamp_arrow((cx, cy - 1), ARROWHEAD_DOWN, pair)
                elif ci > 0:
                    pe, ax = x - gutter_w, x - 2
                    self.wires.stamp_arrow((ax, wy), ARROWHEAD, pair)
                    self.wires.route_edge((pe, wy), (ax - 1, wy), pe + 2, pair)
                else:
                    self.wires.route_serpentine_wrap(
                        right_x=prev_r,
                        from_y=prev_wy,
                        gap_y=prev_b,
                        to_y=wy,
                        turn_right_x=prev_r + 1,
                        turn_left_x=x0 - (3 if link_pairs else 4),
                        arrow_x=x - 2,
                        pairs=pair,
                    )
            prev_wy, prev_r, prev_b = wy, x0 + (len(sl) - 1) * (box_w + gutter_w) + box_w, cy + rh
            cy = prev_b + 2
        used = min(len(cards), cols)
        return (
            x0
            + (used - 1) * (box_w + gutter_w)
            + box_w
            + (2 if cols > 1 and num_r > 1 else 0)
            + CANVAS_PAD_X,
            max(0, cy - 2) + CANVAS_PAD_Y,
        )

    def _render_wd_chain(
        self,
        reports: Sequence[Path],
        sel: Path | None,
        dag_w: int,
        dag_b: int,
        scale: float,
        mini: bool,
    ) -> tuple[int, int]:
        bw, gw, x0 = (
            max(18, round(WATCHDOG_BOX_WIDTH * scale)),
            4 if mini else max(5, round(WATCHDOG_GUTTER_WIDTH * scale)),
            CANVAS_PAD_X + 3,
        )
        step = bw + gw
        span = (
            max(dag_w, x0 + 2 * bw + gw + CANVAS_PAD_X + 2)
            if dag_w > 0
            else max(self.viewport_width(0), x0 + 4 * step - gw + CANVAS_PAD_X + 2)
        )
        cols = max(2, (max(bw, span - x0 - CANVAS_PAD_X - 2) + gw) // step)
        cards = [
            RenderedCard(
                rp,
                0,
                0,
                WATCHDOG_CARD_HEIGHT,
                selected=(rp == sel),
                color=COLOR_SKY,
                title=self.app.tr("Watchdog #{number}").format(
                    number=extract_watchdog_review_number(rp, fallback=i + 1)
                ),
                status_label=self.app.tr("Review #{number}").format(
                    number=extract_watchdog_review_number(rp, fallback=i + 1)
                ),
                status_glyph="✓",
                lineage_tag=self.app.tr("Published"),
                width=bw,
                mini=True,
                header_left="✓",
            )
            for i, rp in enumerate(reports)
        ]
        return self._render_serpentine(
            cards, x0=x0, y0=dag_b + 2 if dag_b else CANVAS_PAD_Y, cols=cols, box_w=bw, gutter_w=gw
        )

    def _render_knowledge(
        self, nodes: Sequence[KnowledgeCardNode], selected: GraphNode | None
    ) -> tuple[int, int]:
        if not nodes:
            return 0, 0
        lang, scale, mini, compact, vw = (
            self.app.language,
            self.zoom_percent / 100,
            self.zoom_percent <= 50,
            self.zoom_percent < 100,
            self.viewport_width(0),
        )
        by_rel = {n.entry.relative_path: n for n in nodes}
        by_cat: dict[str, list[KnowledgeCardNode]] = defaultdict(list)
        titles: dict[str, str] = {}
        net_out: dict[str, int] = defaultdict(int)
        nbrs: dict[str, set[str]] = defaultdict(set)
        edges: set[tuple[str, str]] = set()
        for n in nodes:
            by_cat[n.entry.category].append(n)
            titles.setdefault(n.entry.category, n.entry.category_title)
            for rel in n.related_rel_paths:
                if (dst := by_rel.get(rel)) and dst.node_key != n.node_key:
                    edges.add((n.node_key, dst.node_key))
                    nbrs[n.node_key].add(dst.node_key)
                    nbrs[dst.node_key].add(n.node_key)
                    if n.entry.category != dst.entry.category:
                        net_out[n.entry.category] += 1
                        net_out[dst.entry.category] -= 1

        cats = sorted(by_cat, key=lambda c: (-net_out[c], -len(by_cat[c]), c))
        undir = len({frozenset(e) for e in edges})
        narrow = 0 < vw < _NARROW_W
        px = 2 if narrow else CANVAS_PAD_X
        if narrow or len(cats) <= 1:
            gcols, el = 1, min(max(1, undir), 4 if narrow else 6) if edges else 0
            cw = (
                min(46, max(24, (vw or 42) - px - ((2 + el) if edges else 0) - 1))
                if narrow
                else min(52, max(38, round(46 * scale)))
            )
            gw = max(8, 5 + el)
        else:
            gcols = 3 if (len(cats) >= 6 and vw >= 166) else 2
            gw = max(9 if mini else 13, 6 + min(max(2, undir), 8))
            cw = max(
                28 if mini else 36,
                min(
                    52,
                    round(
                        (max(76, (vw or 148) - 2 * px - (gcols - 1) * gw) // gcols)
                        * min(1.15, scale)
                    ),
                ),
            )

        col_xs = [px + c * (cw + gw) for c in range(gcols)]
        card_col, card_rect, gap_rows = {}, {}, []
        nrows, cy = (len(cats) + gcols - 1) // gcols, CANVAS_PAD_Y
        for gr in range(nrows):
            rbot = cy
            for gc, slug in enumerate(cats[gr * gcols : (gr + 1) * gcols]):
                cx, y, cnodes = col_xs[gc], cy, by_cat[slug]
                tag = (
                    f"{len(cnodes)} 篇"
                    if lang == "zh"
                    else f"{len(cnodes)} {'card' if len(cnodes) == 1 else 'cards'}"
                )
                ban = format_ruled_banner(
                    localize_knowledge_category(titles[slug], lang), width=cw, right_tag=tag
                )
                ban.truncate(cw, overflow="ellipsis", pad=True)
                self.node_boxes[cx, y] = (cw, ban)
                y += 1
                for n in cnodes:
                    card = self._kb_card(
                        n, cx, y, cw, len(nbrs[n.node_key]), nodes_equal(n, selected), mini, compact
                    )
                    self._add_card(card)
                    card_col[n.node_key], card_rect[n.node_key] = gc, (cx, y, cw, card.height)
                    y += card.height + ROW_GAP
                rbot = max(rbot, y - ROW_GAP)
            if gr + 1 < nrows:
                gap_rows.append(rbot + 1)
                cy = rbot + 3
            else:
                cy = rbot
        mwx = self._route_kb_links(edges, card_col, card_rect, col_xs, cw, gw, gcols, gap_rows)
        return max(col_xs[min(len(cats), gcols) - 1] + cw, mwx + 1) + (
            1 if narrow else CANVAS_PAD_X
        ), cy + CANVAS_PAD_Y

    def _kb_card(
        self,
        n: KnowledgeCardNode,
        x: int,
        y: int,
        w: int,
        links: int,
        sel: bool,
        mini: bool,
        compact: bool,
    ) -> RenderedCard:
        orig = self.app.tr(
            {"live": "Empirical", "distill": "Distilled", "survey": "Survey prior"}.get(
                n.origin_kind, "Empirical"
            )
        )
        hl = (
            f"{orig} {','.join(f'#{i}' for i in n.empirical_node_ids[:2])}"
            if n.empirical_node_ids
            else orig
        )
        hr, hrs = (
            (self.app.tr("+{count} scripts").format(count=n.script_count), COLOR_GREEN)
            if n.script_count
            else (n.entry.slug[:14], "dim")
        )
        if mini:
            return RenderedCard(
                n,
                x,
                y,
                3,
                selected=sel,
                color=COLOR_BLUE,
                title=n.entry.title,
                status_glyph="✓",
                width=w,
                mini=True,
                header_left=hl,
                header_right=hr,
                header_right_style=hrs,
            )
        iw = max(10, w - 4)
        tl = wrap_card_title(n.entry.title, iw, max_lines=2)
        lt = self.app.tr("{count} linked").format(count=links) if links else ""
        if n.curation_turn > 0:
            fs, ss = (
                self.app.tr("Turn {turn} verified").format(turn=n.curation_turn),
                self.app.tr("Verified T{turn}").format(turn=n.curation_turn),
            )
            st = fs if (cell_len(f"✓ {fs}") + (cell_len(lt) + 2 if lt else 0)) <= iw else ss
        else:
            st = self.app.tr("Checker verified")
        br: list[Text] = []
        if n.script_names:
            sc = ", ".join(n.script_names[:2]) + (
                f" +{len(n.script_names) - 2}" if len(n.script_names) > 2 else ""
            )
            r = Text(f"⚙ {sc}", style=COLOR_SKY, no_wrap=True)
            r.truncate(iw, overflow="ellipsis")
            br.append(r)
        if not compact and n.entry.summary:
            r = Text(
                " ".join(n.entry.summary.replace("`", "").replace("**", "").split()),
                style="dim",
                no_wrap=True,
            )
            r.truncate(iw, overflow="ellipsis")
            br.append(r)
        return RenderedCard(
            n,
            x,
            y,
            2 + len(tl) + 1 + len(br),
            selected=sel,
            color=COLOR_BLUE,
            title=n.entry.title,
            status_label=st,
            status_glyph="✓" if n.verified_by_checker else "◆",
            lineage_tag=lt,
            lineage_style=COLOR_SKY if links else "dim",
            body_rows=tuple(br),
            width=w,
            header_left=hl,
            header_right=hr,
            header_right_style=hrs,
            title_lines=tl,
        )

    def _route_kb_links(
        self,
        edges: set[tuple[str, str]],
        ccol: dict[str, int],
        crect: dict[str, tuple[int, int, int, int]],
        cxs: Sequence[int],
        cw: int,
        gw: int,
        gcols: int,
        gaps: Sequence[int],
    ) -> int:
        if not edges:
            return 0
        undir, seen = [], set()
        for u, v in sorted(edges):
            if (ps := frozenset((u, v))) in seen or u not in crect or v not in crect:
                continue
            seen.add(ps)
            a, b = (u, v) if (ccol[u], crect[u][1], u) <= (ccol[v], crect[v][1], v) else (v, u)
            undir.append((a, b, (a, b) in edges, (b, a) in edges))
        ports: dict[tuple[str, str], int] = defaultdict(int)
        lanes: dict[int, list[list[tuple[int, int]]]] = defaultdict(list)
        mx = 0

        def _py(nk: str, side: str) -> int:
            _, cy, _, ch = crect[nk]
            s = ports[nk, side]
            ports[nk, side] = s + 1
            return max(cy + 1, min(cy + ch - 2, node_midpoint(cy, ch) + (0, -1, 1, -2, 2)[s % 5]))

        def _lane(gid: int, y0: int, y1: int, cap: int) -> int:
            lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
            ls = lanes[gid]
            for i, ivs in enumerate(ls):
                if all(hi < a or lo > b for a, b in ivs):
                    ivs.append((lo, hi))
                    return i
            if len(ls) < cap:
                ls.append([(lo, hi)])
                return len(ls) - 1
            best = min(
                range(len(ls)), key=lambda i: sum(1 for a, b in ls[i] if not (hi < a or lo > b))
            )
            ls[best].append((lo, hi))
            return best

        def _att(
            cx: int, w: int, py: int, side: str, tx: int, ps: set[tuple[str, str]], arr: bool
        ) -> None:
            nonlocal mx
            if side == "R":
                bx = cx + w
                if arr:
                    self.wires.stamp_arrow((bx + 1, py), ARROWHEAD_LEFT, ps)
                    self.wires.add_bits((bx + 2, py), LINE_LEFT, pairs=ps)
                    if tx > bx + 2:
                        self.wires.connect_segment(
                            bx + 2, py, tx, py, pairs=ps, mark_endpoints=False
                        )
                else:
                    self.wires.add_bits((bx, py), LINE_LEFT, pairs=ps)
                    self.wires.connect_segment(bx, py, tx, py, pairs=ps, mark_endpoints=False)
                mx = max(mx, bx + 2, tx)
            else:
                bx = cx - 1
                if arr:
                    self.wires.stamp_arrow((cx - 2, py), ARROWHEAD, ps)
                    self.wires.add_bits((cx - 3, py), LINE_RIGHT, pairs=ps)
                    if tx < cx - 3:
                        self.wires.connect_segment(
                            tx, py, cx - 3, py, pairs=ps, mark_endpoints=False
                        )
                else:
                    self.wires.add_bits((bx, py), LINE_RIGHT, pairs=ps)
                    self.wires.connect_segment(tx, py, bx, py, pairs=ps, mark_endpoints=False)
                mx = max(mx, bx, tx)

        for idx, (ka, kb, ab, ba) in enumerate(undir):
            ps = ({(ka, kb)} if ab else set()) | ({(kb, ka)} if ba else set())
            ca, cb, (xa, _, wa, _), (xb, _, wb, _) = ccol[ka], ccol[kb], crect[ka], crect[kb]
            if gcols == 1 or abs(cb - ca) <= 1:
                if gcols == 1:
                    gid, sa, sb, cap, bx = 0, "R", "R", 4, xa + wa
                else:
                    gid = min(ca, cb) if ca != cb else (0 if ca == 0 else ca - 1)
                    sa, sb, cap, bx = (
                        ("R" if ca == gid else "L"),
                        ("R" if cb == gid else "L"),
                        max(2, gw - 5),
                        cxs[gid] + cw,
                    )
                ya, yb = _py(ka, sa), _py(kb, sb)
                tx = bx + 2 + _lane(gid, ya, yb, cap)
                _att(xa, wa, ya, sa, tx, ps, ba)
                _att(xb, wb, yb, sb, tx, ps, ab)
                if ya != yb:
                    self.wires.connect_segment(tx, ya, tx, yb, pairs=ps)
            elif gaps:
                ya, yb, gy, cap = _py(ka, "R"), _py(kb, "L"), gaps[idx % len(gaps)], max(2, gw - 5)
                t0, t1 = (
                    cxs[0] + cw + 2 + _lane(0, ya, gy, cap),
                    cxs[1] + cw + 2 + _lane(1, gy, yb, cap),
                )
                _att(xa, wa, ya, "R", t0, ps, ba)
                self.wires.connect_segment(t0, ya, t0, gy, pairs=ps)
                self.wires.connect_segment(t0, gy, t1, gy, pairs=ps)
                self.wires.connect_segment(t1, gy, t1, yb, pairs=ps)
                _att(xb, wb, yb, "L", t1, ps, ab)
                mx = max(mx, t0, t1)
        return mx

    def _chk_spec(
        self, n: CheckerVerdictNode, live: bool, rail_w: int
    ) -> tuple[str, str, str, str, str, str, str, bool, bool]:
        eid, fb = n.exploration_id, n.review_number if n.review_number is not None else 1
        tag = f"#{eid}" if eid else f"#{fb}"
        if n.verdict == "knowledge_verified":
            col, gl, sk, mut, wk, hl = (
                COLOR_BLUE,
                "✓",
                "Knowledge verified",
                False,
                False,
                self.app.tr("Knowledge"),
            )
        elif n.verdict == "reviewing":
            col, gl, sk, mut, wk, hl = (
                COLOR_SKY,
                "●",
                "Reviewing",
                False,
                live,
                f"#{eid}" if eid else self.app.tr("Review"),
            )
        elif n.verdict == "reference":
            col, gl, sk, mut, wk, hl = COLOR_SKY, "◈", "Reference", False, False, tag
        elif n.verdict == "rejected":
            col, gl, sk, mut, wk, hl = COLOR_ROSE, "○", "Not passed", True, False, tag
        else:
            is_b = eid == BASELINE_ID
            col, gl, sk, mut, wk, hl = (
                ("default" if is_b else COLOR_GREEN),
                "✓",
                ("Baseline" if is_b else "Mature"),
                False,
                False,
                tag,
            )
        dur = (
            format_minute_duration(round(n.review_seconds))
            if (n.review_seconds and n.review_seconds > 0)
            else ""
        )
        am, cm, cs = (
            compact_model_badge(n.author_model, max_cells=10),
            compact_model_badge(n.checker_model, max_cells=10),
            compact_author_badge(n.checker_agent, max_cells=8),
        )
        cands = [
            f"{am}→{cm}  {cs}" if (am and cm and cs) else "",
            (f"{am} → {cm}" if am != cm else f"{cm}  {cs}".strip()) if (am and cm) else "",
            f"{cs}  {cm}" if (cs and cm) else "",
            cs,
        ]
        hr = next((c for c in cands if c and cell_len(c) <= rail_w), "") if rail_w >= 6 else ""
        return (
            col,
            gl,
            self.app.tr(sk),
            dur,
            hl,
            hr,
            COLOR_SKY if (am and cm and am != cm) else "dim",
            mut,
            wk,
        )

    def _chk_body(
        self, n: CheckerVerdictNode, bw: int, mini: bool, compact: bool
    ) -> tuple[Text, ...]:
        if mini:
            return ()
        iw, zh = max(10, bw - 4), self.app.language == "zh"
        if n.verdict == "knowledge_verified":
            t = Text(
                f"✓ {n.knowledge_card_count} 篇九小节卡  +{n.knowledge_script_count} 配套脚本"
                if zh
                else f"✓ {n.knowledge_card_count} 9-section cards  +{n.knowledge_script_count} scripts",
                style=COLOR_SKY,
                no_wrap=True,
            )
            t.truncate(iw, overflow="ellipsis")
            return (t,)
        aa, ca = (
            compact_author_badge(n.author_agent, max_cells=7 if iw < 38 else 12),
            compact_author_badge(n.checker_agent, max_cells=7 if iw < 38 else 10),
        )
        pair = f"{aa} → {ca}" if (aa and ca) else (ca or aa)
        scopes = {
            "mature": "独立审查成熟" if zh else "verified mature",
            "reference": "保留参考节点" if zh else "preserved reference",
            "reviewing": "独立审查中" if zh else "blind review active",
            "rejected": "未采纳" if zh else "not adopted",
        }
        sc = (
            ("基准真值锚点" if zh else "ground-truth anchor")
            if n.exploration_id == BASELINE_ID
            else scopes[n.verdict]
        )
        meta = Text(
            f"{pair}  {sc}".strip(),
            style=COLOR_SKY if n.verdict == "reviewing" else "dim",
            no_wrap=True,
        )
        meta.truncate(iw, overflow="ellipsis")
        rows = [meta]
        if not compact:
            if n.item and n.item.measurements:
                rows.extend(
                    layout_card_rows(
                        self._metric_or_stage_rows(n.item, n.item.status, self.app.language)[:1],
                        inner_width=iw,
                    )[:1]
                )
            elif n.verdict_reason:
                r = Text(
                    " ".join(n.verdict_reason.replace("`", "").replace("**", "").split()),
                    style="dim",
                    no_wrap=True,
                )
                r.truncate(iw, overflow="ellipsis")
                rows.append(r)
        return tuple(rows)

    def _render_checker(
        self, nodes: Sequence[CheckerVerdictNode], selected: GraphNode | None
    ) -> tuple[int, int]:
        if not nodes:
            return 0, 0
        vw, scale, mini, compact, live = (
            self.viewport_width(0),
            self.zoom_percent / 100,
            self.zoom_percent <= 50,
            self.zoom_percent < 100,
            self.app.show_live_progress,
        )

        def _card(
            n: CheckerVerdictNode,
            x: int,
            y: int,
            cw: int,
            h: int,
            br: tuple[Text, ...],
            tl: tuple[str, ...],
        ) -> RenderedCard:
            hp = f"#{n.exploration_id}" if n.exploration_id else self.app.tr("Knowledge")
            col, gl, sl, dur, hl, hr, hrs, mut, wk = self._chk_spec(
                n, live, max(6, cw - cell_len(hp) - 9)
            )
            pids = [p.removeprefix("chk:") for p in n.parent_keys if p.startswith("chk:")]
            lt = (
                format_parent_lineage_tag(
                    pids,
                    max_cells=max(4, cw - 4 - cell_len(f"{gl} {sl}  {dur}".strip()) - 3),
                    language=self.app.language,
                )
                if (pids and not mini)
                else ""
            )
            return RenderedCard(
                n,
                x,
                y,
                h,
                selected=nodes_equal(n, selected),
                color=col,
                muted=mut,
                title=n.title,
                status_label=sl,
                status_total_label=dur,
                status_glyph=gl,
                lineage_tag=lt,
                body_rows=br,
                working=wk,
                width=cw,
                mini=mini,
                header_left=f"{hl} {gl}".strip() if mini else hl,
                header_right=sl if mini else hr,
                header_right_style=hrs,
                title_lines=tl,
            )

        if 0 < vw < _NARROW_W:
            cw, cy = min(44, max(24, (vw or 42) - 4)), CANVAS_PAD_Y
            for i, n in enumerate(nodes):
                cy += ROW_GAP if i else 0
                br, tl = (
                    self._chk_body(n, cw, mini, compact),
                    (n.title,) if mini else wrap_card_title(n.title, max(8, cw - 4), max_lines=2),
                )
                h = 3 if mini else (2 + len(tl) + 1 + len(br))
                self._add_card(_card(n, 2, cy, cw, h, br, tl))
                cy += h
            return 4 + cw, cy + CANVAS_PAD_Y

        min_w, max_w = self.box_width, self.max_box_width
        gw = 7 if mini else (9 if compact else max(7, round(GUTTER_WIDTH * scale)))
        ch = 3 if mini else (4 if compact else max(4, round(CARD_HEIGHT * scale)))
        rg = 1 if scale <= 1 else max(1, round(ROW_GAP * scale))
        by_k, bmap, tmap = {n.node_key: n for n in nodes}, {}, {}

        def _meas(nk: str) -> int:
            n = by_k[nk]
            _, gl, sl, dur, hl, hr, _, _, _ = self._chk_spec(n, live, max_w - 12)
            pids = [p.removeprefix("chk:") for p in n.parent_keys if p.startswith("chk:")]
            return measure_card_natural_width(
                id_prefix="",
                title=n.title,
                status_glyph=gl,
                status_label=f"{sl}  {dur}".strip(),
                lineage_tag=format_parent_lineage_tag(
                    pids, max_cells=18, language=self.app.language
                )
                if pids
                else "",
                owner_tag=hr,
                body_rows=self._chk_body(n, max_w, mini, compact),
                min_width=min_w,
                max_width=max_w,
                header_left=hl,
            )

        def _cnts(cws: Mapping[int, int], tds: Mapping[str, int]) -> dict[str, int]:
            out = {}
            for n in nodes:
                cw = cws.get(tds.get(n.node_key, 0), min_w)
                bmap[n.node_key] = self._chk_body(n, cw, mini, compact)
                tmap[n.node_key] = (
                    (n.title,) if mini else wrap_card_title(n.title, max(8, cw - 4), max_lines=2)
                )
                out[n.node_key] = (
                    0 if mini else (len(bmap[n.node_key]) + max(0, len(tmap[n.node_key]) - 1))
                )
            return out

        pos, edges, heights, depths, lineages, cws = layout_elastic_dag(
            {n.node_key: n.parent_keys for n in nodes},
            min_box_width=min_w,
            max_box_width=max_w,
            gutter_width=gw,
            card_height=ch,
            row_gap=rg,
            measure_natural_width=None if mini else _meas,
            body_row_counts_for_widths=_cnts,
        )
        if not pos:
            return 0, 0
        self._draw_dag_wires(pos, edges, heights, depths, cws, gw, lineages, strip_prefix="chk:")
        for k, (x, y) in pos.items():
            if isinstance(k, str) and (n := by_k.get(k)) is not None:
                self._add_card(
                    _card(
                        n,
                        x,
                        y,
                        cws[depths[k]],
                        heights[k],
                        bmap.get(k, ()),
                        tmap.get(k, (n.title,)),
                    )
                )
        return max(x + cws[depths[k]] + CANVAS_PAD_X for k, (x, _) in pos.items()), max(
            y + heights[k] for k, (_, y) in pos.items()
        ) + CANVAS_PAD_Y

    def _render_watchdog_sidecar(
        self, nodes: Sequence[WatchdogAuditNode], selected: GraphNode | None
    ) -> tuple[int, int]:
        if not nodes:
            return 0, 0
        vw, scale, mini, compact = (
            self.viewport_width(0),
            self.zoom_percent / 100,
            self.zoom_percent <= 50,
            self.zoom_percent < 100,
        )
        if 0 < vw < _NARROW_W:
            cols, bw, gw, x0 = (
                1,
                min(44, max(24, (vw or 42) - 2 * CANVAS_PAD_X - 2)),
                0,
                CANVAS_PAD_X,
            )
        else:
            bw, gw, x0 = (
                (28 if mini else (34 if compact else max(38, round(40 * scale)))),
                (5 if mini else 6),
                CANVAS_PAD_X + 3,
            )
            cols = max(2, min(4, (max(bw, (vw or 148) - x0 - CANVAS_PAD_X - 3) + gw) // (bw + gw)))

        cards: list[RenderedCard] = []
        for n in nodes:
            gl, akey, bcol = _WD_ACTIONS.get(n.action, ("●", "Oversight pulse", COLOR_SKY))
            albl = self.app.tr(akey)
            if n.is_reflection:
                col, gl = (COLOR_ROSE if bcol == COLOR_ROSE else COLOR_LAVENDER), "★"
                rl = self.app.tr("Strategic reflection")
                fr = f"{rl}  {albl}"
                sr = f"Reflection  {albl}" if self.app.language == "en" else fr
                sl = rl if (mini or bw < 32) else (fr if cell_len(fr) + 6 <= bw else sr)
                hr, hrs = (
                    self.app.tr("★ Reflection #{cycle}").format(cycle=n.reflection_cycle or 1),
                    f"bold {COLOR_LAVENDER}",
                )
            else:
                col, sl, hr, hrs = (
                    bcol,
                    albl,
                    compact_author_badge(n.auditor_agent, max_cells=14),
                    "dim",
                )
            ttag = ""
            if not mini:
                bits = [f"#{i}" for i in n.target_nodes[:2]]
                if n.target_seats and len(bits) < 2:
                    bits.append(
                        compact_author_badge(n.target_seats[0], max_cells=11 if not bits else 9)
                    )
                bud = max(0, bw - 4 - cell_len(f"{gl} {sl}") - 3)
                ttag = next(
                    (
                        " ".join(bits[:c])
                        for c in range(len(bits), 0, -1)
                        if cell_len(" ".join(bits[:c])) <= bud
                    ),
                    "",
                )
            tl = (n.headline,) if mini else wrap_card_title(n.headline, max(8, bw - 4), max_lines=2)
            hl = f"#{n.review_number}"
            cards.append(
                RenderedCard(
                    n,
                    0,
                    0,
                    3 if mini else 2 + len(tl) + 1,
                    selected=nodes_equal(n, selected),
                    color=col,
                    muted=not n.is_intervention and not n.is_reflection,
                    title=n.headline,
                    status_label=sl,
                    status_glyph=gl,
                    lineage_tag=ttag,
                    lineage_style=COLOR_LAVENDER if n.is_reflection else "dim",
                    width=bw,
                    mini=mini,
                    header_left=f"{hl} {gl}".strip() if mini else hl,
                    header_right=hr,
                    header_right_style=hrs,
                    title_lines=tl,
                )
            )
        return self._render_serpentine(
            cards, x0=x0, y0=CANVAS_PAD_Y, cols=cols, box_w=bw, gutter_w=gw, link_pairs=True
        )

    def provisional_viewport_width_cap(self) -> int | None:
        rw = (
            self.scrollable_content_region.width
            or self.size.width
            or (max(24, self.app.size.width - 5) if self.app.size.width > 0 else 0)
        )
        if rw <= 0:
            return None
        cap = max(24, rw - 2 * CANVAS_PAD_X)
        return cap if cap < self.max_box_width else None

    def _render_provisional(
        self,
        pnodes: Sequence[ProvisionalNode],
        selected: GraphNode | None,
        pos: Mapping[object, tuple[int, int]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        cws: Mapping[int, int],
        statuses: Mapping[str, DisplayStatus],
        by_id: Mapping[str, ExplorationItem],
        min_w: int,
        max_w: int,
        rg: int,
        scale: float,
        mini: bool,
        compact: bool,
        live: bool,
        now: float,
    ) -> tuple[int, int]:
        ph, vcap = 3, self.provisional_viewport_width_cap()
        self._last_prov_cap = vcap
        pmax, pmin = (
            (min(max_w, vcap) if vcap is not None else max_w),
            min(min_w, vcap) if vcap is not None else min_w,
        )
        hl = (
            "New"
            if ((mini or pmax < 34) and self.app.language != "zh")
            else self.app.tr("New node")
        )
        lc, done, pcw, specs = cell_len(hl), self.app.is_completed_session, pmin, []
        for pn in pnodes:
            v = resolve_provisional_visual(
                pn,
                live=live,
                completed=done,
                language=self.app.language,
                mini=mini,
                compact_card=pmax < 38,
            )
            el, has_e = self.app.resolve_provisional_timing(pn, now_epoch=now)
            dur = format_minute_duration(el) if has_e else ""
            parts = []
            if pn.parent_anchor_ids and not mini:
                parts.append(
                    format_parent_lineage_tag(
                        pn.parent_anchor_ids, max_cells=14, language=self.app.language
                    )
                )
            if v.working and pn.active_subagents > 0 and not mini:
                parts.append(
                    self.app.tr("sub {active}/{limit}").format(
                        active=pn.active_subagents, limit=pn.max_subagents
                    )
                    if (pn.max_subagents and pn.max_subagents > 0)
                    else self.app.tr("sub {active}").format(active=pn.active_subagents)
                )
            sub = "  ".join(p for p in parts if p)
            if not mini and pmin < pmax:
                rd = (dur if cell_len(dur) > 6 else "9h 59m") if v.working else dur
                pcw = max(
                    pcw,
                    measure_card_natural_width(
                        id_prefix="",
                        title="",
                        status_glyph=v.glyph,
                        status_label=f"{v.card_label}  {rd}".strip(),
                        lineage_tag=sub,
                        owner_tag=compact_provisional_owner_badge(
                            pn.agent, pn.model, max_cells=max(6, pmax - lc - 9)
                        ),
                        body_rows=(),
                        min_width=pmin,
                        max_width=pmax,
                        header_left=hl,
                    ),
                )
            specs.append((pn, v, dur, sub, provisional_timing_signature(el, has_elapsed=has_e)))

        gap = 4 if mini else (5 if compact else max(6, round(7 * scale)))
        exp_p = [pid for pn, *_ in specs for pid in pn.parent_anchor_ids]
        th = len(specs) * ph + max(0, len(specs) - 1) * rg
        px, sy = self._place_right_of_frontier(
            pos=pos,
            heights=heights,
            depths=depths,
            col_widths=cws,
            statuses=statuses,
            by_id=by_id,
            total_height=th,
            row_gap=rg,
            gap=gap,
            explicit_parent_ids=exp_p,
        )

        rb, cy = max(6, pcw - lc - 9), sy
        for pn, v, dur, sub, tsig in specs:
            self._add_card(
                RenderedCard(
                    pn,
                    px,
                    cy,
                    ph,
                    selected=nodes_equal(pn, selected),
                    color=v.color,
                    status_label=v.card_label,
                    status_glyph=v.glyph,
                    lineage_tag=sub,
                    working=v.working,
                    width=pcw,
                    header_left=hl,
                    header_right=compact_provisional_owner_badge(pn.agent, pn.model, max_cells=rb),
                    raw_status_label=v.card_label,
                    status_total_label=dur,
                    timing_display_sig=tsig,
                )
            )
            cy += ph + rg

        ckeys = frozenset(f"{p.workgroup}/{p.agent}" for p, *_ in specs)
        added, self._last_prov_keys = bool(ckeys - self._last_prov_keys), ckeys
        pright = px + pcw + CANVAS_PAD_X
        if (
            live
            and added
            and self.initial_viewport_centered
            and (vw := self.scrollable_content_region.width or self.size.width) > 0
            and pright > int(self.scroll_offset.x) + vw
        ):
            tx = max(0.0, float(pright - vw))
            self.call_after_refresh(
                lambda tx=tx: self.scroll_to(
                    x=min(float(self.max_scroll_x), tx),
                    y=float(self.scroll_offset.y),
                    animate=False,
                    immediate=True,
                )
            )
        return pright, cy - rg if specs else 0

    def update_selection(self, selected: GraphNode | None) -> None:
        old_id, new_id = wire_selection_id(self.selected), wire_selection_id(selected)
        self.selected = selected
        dirty: set[int] = set()
        if old_id != new_id:
            dirty.update(
                self.wires.node_rows.get(old_id, ()) if old_id else (),
                self.wires.node_rows.get(new_id, ()) if new_id else (),
            )
        for c in self.cards:
            want = c.node is not None and nodes_equal(c.node, selected)
            if c.selected != want:
                c.selected, c.baked = want, None
                self.paint_card(c)
                dirty.update(range(c.y, c.y + c.height))
        if dirty:
            for ry in dirty:
                self.invalidate_canvas_rows(ry, ry + 1)
            self.refresh()

    def tick_live_durations(self, *, now_epoch: float | None = None) -> None:
        if not self.cards or not self.app.show_live_progress:
            return
        now, compact, (top, bot) = (
            time.time() if now_epoch is None else now_epoch,
            self.zoom_percent < 100,
            self.visible_doc_range(),
        )
        d0, d1 = bot, -1

        def _repaint(c: RenderedCard) -> None:
            nonlocal d0, d1
            c.baked = None
            self.paint_card(c)
            self.invalidate_canvas_rows(c.y, c.y + c.height)
            if c.y + c.height > top and c.y < bot:
                d0, d1 = min(d0, max(top, c.y)), max(d1, min(bot, c.y + c.height))

        for c in self.cards:
            if isinstance(c.node, ProvisionalNode):
                if c.working:
                    el, he = self.app.resolve_provisional_timing(c.node, now_epoch=now)
                    if (
                        ps := provisional_timing_signature(el, has_elapsed=he)
                    ) != c.timing_display_sig:
                        c.timing_display_sig = ps
                        if (nd := format_minute_duration(el) if he else "") != c.status_total_label:
                            c.status_total_label = nd
                            _repaint(c)
            elif c.active_phase is not None and not c.mini and isinstance(c.node, ExplorationItem):
                tm = self.app.resolve_item_phase_timings(
                    c.node, status=c.display_status, subphase=c.subphase, now_epoch=now
                )
                if (ns := tm.display_signature()) != c.timing_display_sig:
                    c.timing_display_sig, c.active_phase = ns, tm.active_phase
                    nst, ntot = format_card_total_status_parts(
                        c.raw_status_label,
                        c.node,
                        c.active_status_for_label,
                        tm,
                        language=self.app.language,
                        compact=compact,
                        reused_label=self.app.tr("Reused"),
                    )
                    nrows = self._zoom_body_rows(c.node, c.display_status, tm, c.width)[
                        : max(0, c.height - 3 - max(1, len(c.title_lines)))
                    ]
                    if (
                        nst != c.status_label
                        or ntot != c.status_total_label
                        or tuple(r.markup for r in nrows) != tuple(r.markup for r in c.body_rows)
                    ):
                        c.status_label, c.status_total_label, c.body_rows = nst, ntot, nrows
                        _repaint(c)
        if d1 > d0 and self.display and self.is_mounted:
            self.refresh(
                Region(
                    0,
                    max(0, d0 + self.vertical_pad_offset() - int(self.scroll_offset.y)),
                    self.size.width,
                    d1 - d0,
                )
            )

    def paint_card(self, card: RenderedCard) -> None:
        if card.baked is None:
            k = (
                card.id_prefix,
                card.title,
                card.status_label,
                card.status_total_label,
                card.status_glyph,
                card.lineage_tag,
                card.lineage_style,
                card.color,
                card.muted,
                card.selected,
                card.working,
                card.width,
                card.height,
                card.mini,
                card.header_left,
                card.header_right,
                card.header_right_style,
                card.title_lines,
                tuple(r.markup for r in card.body_rows),
            )
            if (b := self._baked_cache.get(k)) is None:
                b = bake_node_card(card)
                self._baked_cache[k] = b
            card.baked = b
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for off, ln in enumerate(card.baked.frame(tick)):
            self.node_boxes[card.x, card.y + off] = (card.width, ln)

    def _draw_dag_wires(
        self,
        pos: Mapping[object, tuple[int, int]],
        edges: Sequence[tuple[object, object]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        cws: Mapping[int, int],
        gut_w: int,
        lineages: Mapping[tuple[object, object], set[tuple[str, str]]],
        *,
        strip_prefix: str = "",
    ) -> None:
        inc: dict[str, list[object]] = defaultdict(list)
        csrcs: dict[int, list[object]] = defaultdict(list)
        for s, d in edges:
            if isinstance(d, str):
                inc[d].append(s)
            if s not in csrcs[pos[s][0]]:
                csrcs[pos[s][0]].append(s)
        usable, chs = max(1, gut_w - 5), {}
        for sx, grp in csrcs.items():
            ordered = sorted(grp, key=lambda k: node_midpoint(pos[k][1], heights[k]))
            sl = max(0, (usable - min(len(ordered), usable)) // 2)
            for i, sn in enumerate(ordered):
                chs[sx, sn] = (sl + i) % usable
        wp_lin: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
        for (s, d), ps in lineages.items():
            if isinstance(s, tuple):
                wp_lin[s].update(ps)
            if isinstance(d, tuple):
                wp_lin[d].update(ps)
        for k, (wx, wy) in pos.items():
            if isinstance(k, tuple):
                lbl = str(k[0]).removeprefix(strip_prefix) if strip_prefix else str(k[0])
                self.wires.stamp_skip_bridge(wx, wy, lbl, cws[depths[k]], wp_lin.get(k))
        for s, d in edges:
            if not isinstance(d, str):
                (sx, sy), (tx, ty) = pos[s], pos[d]
                sx0 = sx + cws[depths[s]]
                self.wires.route_edge(
                    (sx0, node_midpoint(sy, heights[s])),
                    (tx - 1, ty),
                    sx0 + 1 + chs[sx, s],
                    lineages.get((s, d)),
                )
        for tgt, srcs in inc.items():
            srcs.sort(key=lambda s: node_midpoint(pos[s][1], heights[s]))
            (tx, ty), th = pos[tgt], heights[tgt]
            cy, ax = node_midpoint(ty, th), tx - 2
            if len(srcs) == 1:
                s = srcs[0]
                sx, sy = pos[s]
                sx0, ps = sx + cws[depths[s]], lineages.get((s, tgt))
                self.wires.stamp_arrow((ax, cy), ARROWHEAD, ps)
                self.wires.route_edge(
                    (sx0, node_midpoint(sy, heights[s])), (ax - 1, cy), sx0 + 1 + chs[sx, s], ps
                )
                continue
            mx, mps = tx - 3, set()
            for ay, s in zip(merge_branch_rows(ty, th, len(srcs)), srcs, strict=True):
                sx, sy = pos[s]
                sx0, ps = sx + cws[depths[s]], lineages.get((s, tgt))
                if ps:
                    mps.update(ps)
                self.wires.route_edge(
                    (sx0, node_midpoint(sy, heights[s])), (mx - 1, ay), sx0 + 1 + chs[sx, s], ps
                )
                self.wires.add_bits((mx, ay), LINE_LEFT, junction=True, pairs=ps)
                if ay != cy:
                    self.wires.connect_segment(mx, ay, mx, cy, pairs=ps, mark_endpoints=False)
                self.wires.add_bits((mx, cy), LINE_RIGHT, pairs=ps)
            self.wires.junctions.add((mx, cy))
            self.wires.stamp_arrow((ax, cy), ARROWHEAD, mps)

    def build_canvas_row(self, y: int) -> Text:
        sid = wire_selection_id(self.selected)
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.node_boxes,
            lambda cx, cy: self.wires.resolve_cell(cx, cy, selected_id=sid),
        )

    def _compact_lbl(self, raw: str) -> str:
        if self.app.language == "zh" or self.zoom_percent >= 100:
            return raw
        for full, short in _COMPACT_LABELS:
            if raw.startswith(full):
                return short + raw.removeprefix(full)
        return raw

    def _lineage_badge(
        self, key: str, item: ExplorationItem | None, slbl: str, gl: str, bw: int
    ) -> tuple[str, str]:
        if self.zoom_percent <= 50:
            return "", "dim"
        if key == BASELINE_ID:
            return self.app.tr("Baseline"), "dim"
        if not item or not item.parent_exploration_ids:
            return "", "dim"
        lc = cell_len(f"{gl} {slbl}".strip())
        if self.zoom_percent < 100:
            if len(item.parent_exploration_ids) <= 1 or (bud := bw - 4 - lc - 2) < 4:
                return "", "dim"
            ps = [f"#{p}" for p in item.parent_exploration_ids if p]
            cands = (" ".join(ps[:3]) if len(ps) <= 3 else f"{ps[0]} {ps[1]} …", f"{ps[0]} …")
            return next(((c, "dim") for c in cands if cell_len(c) <= bud), ("", "dim"))
        return format_parent_lineage_tag(
            item.parent_exploration_ids,
            max_cells=max(4, bw - 4 - lc - 3),
            language=self.app.language,
        ), "dim"

    def _zoom_body_rows(
        self,
        item: ExplorationItem | None,
        st: DisplayStatus | None,
        tm: NodePhaseTimings | None,
        bw: int,
    ) -> tuple[Text, ...]:
        if self.zoom_percent <= 50 or item is None:
            return ()
        rtm = self.app.resolve_item_phase_timings(item, status=st) if tm is None else tm
        if self.zoom_percent < 100:
            iw = max(12, bw - 4)
            if item.exploration_id and (
                sess := self.app.node_inner_sessions.get(item.exploration_id, ())
            ):
                return (
                    format_node_sessions_card_row(sess, language=self.app.language, inner_width=iw),
                )
            if mr := layout_card_rows(
                self._metric_or_stage_rows(item, st, self.app.language), inner_width=iw
            ):
                return mr[:1]
            pr = format_card_phase_breakdown_row(
                rtm,
                status=st,
                language=self.app.language,
                inner_width=iw,
                muted=st in ("retired", "rejected"),
            )
            return (pr,) if pr else ()
        return self._card_body_rows(item, st, rtm, bw)

    def _mini_rails(
        self, key: str, item: ExplorationItem | None, st: DisplayStatus | None, slbl: str, gl: str
    ) -> tuple[str, str, str]:
        left = f"#{key} {gl}".strip()
        if item is None:
            return left, "", "dim"
        if key == BASELINE_ID:
            return left, self.app.tr("Baseline"), "dim"
        by_id = self.app.items_by_id or {
            it.exploration_id: it for it in self.app.items if it.exploration_id is not None
        }
        for sn in ("valid", "reference"):
            if ms := [m for m in item.measurements if m.status == sn and m.value is not None]:
                lead = select_card_measurements(
                    ms,
                    self.app.baselines,
                    max_rows=1,
                )[0]
                row, _ = self._metric_row(item, lead, by_id, False, self.app.language)
                return (
                    (left, row.delta, row.delta_style)
                    if row.delta
                    else (
                        left,
                        format_card_metric(row.value, row.unit, sig_figs=3),
                        row.value_style,
                    )
                )
        if any(m.status == "failed" for m in item.measurements):
            return left, self.app.tr("Failed"), COLOR_ROSE
        if len(ps := item.parent_exploration_ids) >= 2:
            return left, " ".join(f"#{p}" for p in ps[:2]) if len(ps) <= 2 else f"#{ps[0]} …", "dim"
        return (
            (left, slbl, "dim")
            if (st in ACTIVE_STATUSES or st == "queued_for_experiment")
            else (left, "", "dim")
        )

    def card_footer(self, item: ExplorationItem | None, status: DisplayStatus | None) -> Text:
        """Return a 1-line summary joining the card's colored metric or stage rows for `Overview`."""
        out = Text(no_wrap=True)
        if item is None:
            return out
        for r in self._metric_or_stage_rows(item, status, self.app.language):
            p = format_compact_metric_row(r) if isinstance(r, CardMetricRow) else r
            if p.plain:
                if out.plain:
                    out.append("   ")
                out.append_text(p)
        return out

    def _card_body_rows(
        self, item: ExplorationItem, st: DisplayStatus | None, tm: NodePhaseTimings, bw: int
    ) -> tuple[Text, ...]:
        lang, iw = self.app.language, max(12, bw - 4)
        sess = (
            self.app.node_inner_sessions.get(item.exploration_id, ()) if item.exploration_id else ()
        )
        ck = (
            item.exploration_id,
            item.status,
            item.branch_stop_reason,
            item.cleanup_pending,
            item.estimated_seconds,
            tuple(item.parent_exploration_ids),
            tuple(
                (
                    m.condition,
                    m.metric,
                    m.value,
                    m.unit,
                    m.direction,
                    m.status,
                    tuple((p.exploration_id, p.value) for p in m.parents),
                )
                for m in item.measurements
            ),
            st,
            bw,
            lang,
            self.app.show_live_progress,
            tm.display_signature(),
            sess,
            tuple(
                (k, b.value, b.source.exploration_id) for k, b in sorted(self.app.baselines.items())
            ),
            len(self.app.items) if item.exploration_id == BASELINE_ID else 0,
        )
        if (hit := self._body_cache.get(ck)) is not None:
            return hit
        rows: list[Text] = []
        if sess:
            rows.append(format_node_sessions_card_row(sess, language=lang, inner_width=iw))
        if pr := format_card_phase_breakdown_row(
            tm, status=st, language=lang, inner_width=iw, muted=st in ("retired", "rejected")
        ):
            rows.append(pr)
        rows.extend(layout_card_rows(self._metric_or_stage_rows(item, st, lang), inner_width=iw))
        res = tuple(rows)
        self._body_cache[ck] = res
        return res

    def _metric_row(
        self,
        item: ExplorationItem,
        m: ExperimentMetricResult,
        by_id: Mapping[str, ExplorationItem],
        multi_c: bool,
        lang: UiLanguage,
    ) -> tuple[CardMetricRow, float | None]:
        is_ref, key = m.status == "reference", comparison_key(m)
        cond = (m.scope.strip() if (m.scope and m.scope.strip().lower() != "global") else "") or (
            compact_condition_label(m.condition) if multi_c else ""
        )
        pg = bg = None
        anc, bases = "", self.app.effective_baselines
        if item.exploration_id != BASELINE_ID:
            bg = improvement_percent(m, bases.get(key), allow_reference=is_ref)
            sp = resolve_parent_metric_anchors(
                item,
                key,
                by_id,
                same_run_controls=m.parents,
                allow_reference=is_ref,
                candidate_is_reference=is_ref,
            ).strongest_parent
            pg0 = (
                relative_improvement_percent(m, sp.value, allow_reference=is_ref)
                if sp is not None
                else None
            )
            if sp is not None and pg0 is not None:
                pg, anc = pg0, sp.resolved_id
            elif bg is not None:
                pg, anc = bg, BASELINE_ID
            elif fb := measurement_parent_gains(
                item, m, baselines=bases, items_by_id=by_id, allow_reference=is_ref
            ):
                pg = min(fb)
        vs, ds = gain_tier_styles(gain_tier(pg, bg), is_reference=is_ref)
        show_b = bg is not None and anc not in ("", BASELINE_ID)
        bs = (
            gain_tier_styles(gain_tier(bg, bg), is_reference=is_ref)[1]
            .removeprefix("bold ")
            .strip()
            if show_b
            else "dim"
        )
        return CardMetricRow(
            cond,
            abbreviate_metric_name(m.metric, lang),
            m.value,
            m.unit,
            format_card_delta(m.direction, pg) if pg is not None else "",
            anc,
            format_card_delta(m.direction, bg) if (show_b and bg is not None) else "",
            vs,
            ds,
            bs,
        ), pg

    def _metric_or_stage_rows(
        self, item: ExplorationItem, st: DisplayStatus | None, lang: UiLanguage
    ) -> tuple[CardMetricRow | Text, ...]:
        val = [m for m in item.measurements if m.status == "valid" and m.value is not None]
        ref = filter_distinct_reference_measurements(
            val, [m for m in item.measurements if m.status == "reference" and m.value is not None]
        )
        fail_n, is_b, bases = (
            sum(1 for m in item.measurements if m.status == "failed"),
            item.exploration_id == BASELINE_ID,
            self.app.effective_baselines,
        )
        if val or ref:
            by_id = self.app.effective_items_by_id or {
                it.exploration_id: it for it in self.app.items if it.exploration_id is not None
            }
            conds = {compact_condition_label(k[0]) for k in bases if k[0].strip()} | {
                compact_condition_label(m.condition)
                for m in item.measurements
                if m.condition.strip()
            }
            multi_c = len(conds - {""}) > 1
            c_rk: dict[str, int] = {}
            for i, k in enumerate(bases):
                c_rk.setdefault(compact_condition_label(k[0]) or k[0], i)
            if is_b:
                out: list[CardMetricRow | Text] = [
                    self._metric_row(item, m, by_id, multi_c, lang)[0]
                    for m in (
                        select_card_measurements(
                            val,
                            bases,
                            max_rows=5,
                        )
                        if val
                        else ()
                    )
                ]
                if ref and len(out) < MAX_BASELINE_CARD_METRIC_ROWS:
                    pr = [m for m in ref if m.metric in {m.metric for m in val}]
                    out.extend(
                        self._metric_row(item, m, by_id, multi_c, lang)[0]
                        for m in select_card_measurements(
                            pr or ref,
                            bases,
                            max_rows=MAX_BASELINE_CARD_METRIC_ROWS - len(out),
                        )
                    )
                return tuple(out)

            entries: list[tuple[tuple[int, int], CardMetricRow]] = []
            seq = 0
            for m in select_card_measurements(val, bases) if val else ():
                row, _ = self._metric_row(item, m, by_id, multi_c, lang)
                entries.append(
                    (
                        (
                            c_rk.get(
                                compact_condition_label(m.condition) or m.condition, len(c_rk)
                            ),
                            seq,
                        ),
                        row,
                    )
                )
                seq += 1
            if ref and len(entries) < MAX_CARD_METRIC_ROWS:
                vc = {compact_condition_label(m.condition) or m.condition for m in val}
                cr = (
                    [
                        m
                        for m in ref
                        if (compact_condition_label(m.condition) or m.condition) not in vc
                    ]
                    if val
                    else ref
                )
                rb = MAX_CARD_METRIC_ROWS - len(entries)
                if cr and rb > 0:
                    for m in select_card_measurements(cr, bases, max_rows=rb):
                        entries.append(
                            (
                                (
                                    c_rk.get(
                                        compact_condition_label(m.condition) or m.condition,
                                        len(c_rk),
                                    ),
                                    seq,
                                ),
                                self._metric_row(item, m, by_id, multi_c, lang)[0],
                            )
                        )
                        seq += 1
            return tuple(r for _, r in sorted(entries[:MAX_CARD_METRIC_ROWS], key=lambda p: p[0]))

        if fail_n:
            if st in ("pending_confirmation", "approved", "exploring", "selecting"):
                return (Text(self.app.tr("Revising for retry"), style=COLOR_BLUE),)
            if is_b and st == "mature":
                return (
                    Text(self.app.tr("Default config OOM (see child control)"), style=COLOR_AMBER),
                )
            return (
                Text(
                    self.app.tr(
                        "Baseline failed ({count})" if is_b else "Evaluation failed ({count})"
                    ).format(count=fail_n),
                    style=COLOR_ROSE,
                ),
            )
        return (
            (Text(self.app.tr("Stopped"), style="dim"),)
            if (item.branch_stop_reason and not self.app.node_visual(item).inactive_label)
            else ()
        )

    @property
    def box_width(self) -> int:
        return (
            26
            if self.zoom_percent == 50
            else (36 if self.zoom_percent == 75 else BOX_WIDTH * self.zoom_percent // 100)
        )

    @property
    def max_box_width(self) -> int:
        return (
            self.box_width
            if self.zoom_percent < 100
            else MAX_ELASTIC_BOX_WIDTH * self.zoom_percent // 100
        )

    def change_zoom(self, step: int) -> bool:
        lvls = self.ZOOM_LEVELS
        cur = lvls.index(self.zoom_percent)
        nxt = max(0, min(len(lvls) - 1, cur + step)) if step else lvls.index(100)
        if nxt == cur:
            return False
        self.zoom_percent = lvls[nxt]
        return True

    def selected_region(self) -> Region | None:
        return next(
            (r for r, n in self.node_regions.items() if nodes_equal(n, self.selected)), None
        )

    def reveal_selection(self) -> None:
        if (r := self.selected_region()) is not None:
            self.scroll_to_region(r, animate=False, immediate=True)

    def center_initial_viewport(self) -> None:
        if self.initial_viewport_centered or not self.node_regions:
            return
        vh, vw = (
            self.scrollable_content_region.height or self.size.height,
            self.scrollable_content_region.width or self.size.width,
        )
        if vh <= 0:
            return
        pr = (
            next(
                (
                    r
                    for r, n in self.node_regions.items()
                    if isinstance(n, ProvisionalNode)
                    or (
                        isinstance(n, ExplorationItem)
                        and n.exploration_id != BASELINE_ID
                        and n.status == "selecting"
                        and not n.direction_committed
                    )
                ),
                None,
            )
            if self.app.show_live_progress
            else None
        )
        tgt = pr or next(
            (
                r
                for r, n in self.node_regions.items()
                if isinstance(n, (ExplorationItem, CheckerVerdictNode))
                and n.exploration_id == BASELINE_ID
            ),
            self.selected_region(),
        )
        if tgt is None:
            return
        self.initial_viewport_centered = True
        ty = max(0.0, min(float(self.max_scroll_y), float(tgt.y + tgt.height // 2 - vh // 2)))
        if pr is not None and vw > 0:
            re = pr.x + pr.width + CANVAS_PAD_X
            tx = 0.0 if re <= vw else max(0.0, min(float(self.max_scroll_x), float(re - vw)))
        else:
            tx = (
                0.0
                if tgt.x <= CANVAS_PAD_X + 2
                else max(0.0, min(float(self.max_scroll_x), float(tgt.x - CANVAS_PAD_X)))
            )
        self.scroll_to(x=tx, y=ty, animate=False, immediate=True)

    def action_move_node(self, direction: str) -> None:
        if not self.node_regions:
            return
        if (cur := self.selected_region()) is None:
            tgt = next(iter(self.node_regions))
        else:
            cx, cy = cur.x + cur.width // 2, node_midpoint(cur.y, cur.height)
            choices = []
            for r in self.node_regions:
                dx, dy = (r.x + r.width // 2) - cx, node_midpoint(r.y, r.height) - cy
                fwd, side = {
                    "right": (dx, dy),
                    "left": (-dx, dy),
                    "down": (dy, dx),
                    "up": (-dy, dx),
                }[direction]
                if fwd > 0:
                    choices.append((fwd + abs(side), abs(side), r.y, r.x, r))
            if not choices:
                return
            tgt = min(choices, key=lambda c: c[:4])[4]
        self.scroll_to_region(tgt, animate=False)
        self.post_message(self.Selected(self.node_regions[tgt]))

    def _place_right_of_frontier(
        self,
        *,
        pos: Mapping[object, tuple[int, int]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        col_widths: Mapping[int, int],
        statuses: Mapping[str, DisplayStatus],
        by_id: Mapping[str, ExplorationItem],
        total_height: int,
        row_gap: int,
        gap: int,
        explicit_parent_ids: Sequence[str] = (),
    ) -> tuple[int, int]:
        """Place floating or provisional cards to the right of the deepest frontier without wire overlap."""
        if not pos:
            return (CANVAS_PAD_X, CANVAS_PAD_Y)
        explicit_anchors = [pid for pid in explicit_parent_ids if pid in pos]
        active_anchors = [
            key
            for key in pos
            if isinstance(key, str)
            and (
                statuses.get(key) in ACTIVE_STATUSES or statuses.get(key) == "queued_for_experiment"
            )
            and not (by_id.get(key) and by_id[key].branch_stop_reason)
        ]
        mature_anchors = [
            key
            for key in pos
            if isinstance(key, str) and statuses.get(key) in ("mature", "reference")
        ]
        anchor_pool = (
            explicit_anchors
            or active_anchors
            or mature_anchors
            or [key for key in pos if isinstance(key, str)]
        )
        deepest = max((depths[key] for key in anchor_pool), default=0)
        anchors = [key for key in anchor_pool if depths[key] == deepest]
        midpoints = [node_midpoint(pos[key][1], heights[key]) for key in anchors] or [CANVAS_PAD_Y]
        start_y = max(CANVAS_PAD_Y, round(sum(midpoints) / len(midpoints)) - total_height // 2)
        band_top, band_bottom = start_y - row_gap, start_y + total_height + row_gap
        edge_x = max(
            (pos[key][0] + col_widths[depths[key]] for key in anchors), default=CANVAS_PAD_X
        )
        for key, (kx, ky) in pos.items():
            if ky < band_bottom and ky + heights[key] > band_top:
                edge_x = max(edge_x, kx + col_widths[depths[key]])
        for cell_x, cell_y in (
            *(coord for coord, mask in self.wires.bits.items() if mask),
            *self.wires.arrows,
            *self.wires.bridges,
        ):
            if band_top <= cell_y < band_bottom:
                edge_x = max(edge_x, cell_x + 1)
        return (edge_x + gap, start_y)

    async def toggle_node_detail_tab(self, exploration_id: str) -> None:
        nxt: Literal["experiment", "proposal-tab"] = (
            "experiment"
            if (self.app.details_visible and self.app.details.tab == "proposal-tab")
            else "proposal-tab"
        )
        await self.app.action_jump_to_node(exploration_id, nxt)

    async def action_activate_selected(self) -> None:
        n = self.selected
        if isinstance(n, ProvisionalNode):
            await self.app.action_activate_team_member(
                n.workgroup, n.agent, prior_agents=n.prior_agents
            )
        elif isinstance(n, ExplorationItem) and n.exploration_id:
            if sess := self.app.node_inner_sessions.get(n.exploration_id, ()):
                await self.app.action_open_inner_session(
                    sess[0].name, from_node_id=n.exploration_id
                )
            elif not await self.app.focus_active_item_terminal(n):
                await self.toggle_node_detail_tab(n.exploration_id)
        elif isinstance(n, CheckerVerdictNode) and n.exploration_id:
            await self.toggle_node_detail_tab(n.exploration_id)
        elif n is not None:
            self.post_message(self.Selected(n))

    async def on_click(self, event: events.Click) -> None:
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        pt = Offset(*self.click_doc_point(event))
        for reg, n in self.node_regions.items():
            if not reg.contains_point(pt):
                continue
            if isinstance(n, CheckerVerdictNode) and n.exploration_id and event.chain >= 2:
                await self.toggle_node_detail_tab(n.exploration_id)
            elif isinstance(n, ProvisionalNode):
                if not nodes_equal(self.selected, n):
                    await self.app.select_node(n)
                if event.chain >= 2:
                    await self.app.action_activate_team_member(
                        n.workgroup, n.agent, prior_agents=n.prior_agents
                    )
            elif isinstance(n, ExplorationItem) and n.exploration_id:
                sess = self.app.node_inner_sessions.get(n.exploration_id, ())
                mc = next(
                    (
                        c
                        for c in self.cards
                        if isinstance(c.node, ExplorationItem)
                        and c.node.exploration_id == n.exploration_id
                    ),
                    None,
                )
                tc = max(1, len(mc.title_lines)) if mc is not None else 1
                if sess and (
                    (self.zoom_percent >= 100 and (pt.y - reg.y) == tc + 2) or event.chain >= 2
                ):
                    await self.app.action_open_inner_session(
                        sess[0].name, from_node_id=n.exploration_id
                    )
                elif event.chain >= 2:
                    if not nodes_equal(self.selected, n):
                        await self.app.select_node(n)
                    if not await self.app.focus_active_item_terminal(n):
                        await self.toggle_node_detail_tab(n.exploration_id)
                else:
                    self.post_message(self.Selected(n))
            else:
                self.post_message(self.Selected(n))
            return
