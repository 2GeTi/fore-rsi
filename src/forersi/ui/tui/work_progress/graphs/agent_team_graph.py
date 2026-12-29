# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-agnostic Agent Team topology canvas and Coordinator refresh confirmation modal.

`AgentTeamGraph` renders pre-computed `AgentTeamSnapshot` domain snapshots (from `team_snapshot.py`,
`team_layout.py`, and `sidecar_graphs.py`) onto `VirtualizedCardCanvas` with O(1) pre-baked comet
animations:
- Consolidates rotated shift lineages (`explorer-1..explorer-1-7`) into one incumbent logical seat
  card with a restrained shift badge (`第7棒` / `G7`) and accumulated delivery/review counts.
- Orders stage pools vertically by cross-pool `#ID` collaboration affinity and routes labeled `#ID`
  orthogonal bus wires across adjacent and pass-through stage columns without card collisions.
- Renders upstream/downstream `TeamContextCard` columns for `sidecar-{knowledge,checker,watchdog}`
  and stacks pools into a clean single-column layout on narrow (`< 86`-column / `375px`) viewports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from rich.cells import cell_len
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.geometry import Offset, Region
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from forersi.agent_runtimes.base_runtime import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.usage.store import (
    infer_role_name,
    parse_member_seat_and_generation,
)
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    BakedCometBox,
    VirtualizedCardCanvas,
    bake_comet_box,
    compose_box_and_wire_row,
    format_left_right_card_line,
    node_midpoint,
    padded_card_line,
)
from forersi.ui.tui.work_progress.graphs.team_layout import (
    layout_pool_columns,
    order_stage_columns_by_affinity,
    partition_team_workgroups,
    route_bus_wire,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    COLOR_SLATE,
    format_compact_account_handle,
    format_model_effort_badge,
)
from forersi.ui.tui.work_progress.session.node_projection import has_current_round_evaluation
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    count_working_members,
    effective_member_state,
    humanize_custom_step,
)
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import TeamContextCard

__all__ = [
    "AgentTeamGraph",
    "CoordinatorRefreshModal",
]

_TEAM_PAD_X = 2
_TEAM_PAD_Y = 0
_HEADER_ROWS = 1
_TEAM_CARD_HEIGHT = 4
_PENDING_BOX_HEIGHT = 3
_TEAM_ROW_GAP = 1
_NARROW_STACK_THRESHOLD = 86


@dataclass(frozen=True, slots=True)
class _TeamColumnSpec:
    """Geometry and content specification for one horizontal `AgentTeamGraph` column."""

    kind: str  # "control" | "stage" | "context"
    key: str
    width: int
    members: tuple[AgentMemberSnapshot, ...] = ()
    aux_groups: tuple[tuple[str, list[AgentMemberSnapshot]], ...] = ()
    context_cards: tuple[TeamContextCard, ...] = ()


@dataclass(slots=True)
class TeamPlacedCard:
    """Positioned team or context card holding its pre-baked `BakedCometBox`."""

    x: int
    y: int
    width: int
    height: int
    working: bool
    baked: BakedCometBox
    member: AgentMemberSnapshot | None = None
    context_card: TeamContextCard | None = None
    painted_tick: int | None = field(default=None, repr=False)


class AgentTeamGraph(VirtualizedCardCanvas[TeamPlacedCard]):
    """Virtualized multi-pool canvas rendering any workflow, meta-workflow, or sidecar team."""

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; }
    """

    def __init__(self) -> None:
        """Initialize team wire buffers, wire labels, and snapshot state."""
        super().__init__()
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.edge_h_cells: dict[tuple[int, int], int] = {}
        self.edge_v_cells: dict[tuple[int, int], int] = {}
        self.arrows_right: set[tuple[int, int]] = set()
        self.wire_label_cells: dict[tuple[int, int], tuple[str, str]] = {}
        self.oversight_tick_cells: dict[tuple[int, int], tuple[str, str]] = {}
        self.member_regions: dict[Region, AgentMemberSnapshot] = {}
        self.context_regions: dict[Region, TeamContextCard] = {}
        self.snapshot: AgentTeamSnapshot = AgentTeamSnapshot()
        self._multi_account_active: bool = False
        self._account_peer_labels: tuple[str, ...] = ()
        self._last_live = False
        self._last_completed = False
        self._last_standby_live = False
        self._last_width_bucket = -1
        self._last_layout_width = -1

    def _viewport_width(self) -> int:
        """Return current usable horizontal terminal cells (`0` before layout settles)."""
        if self.scrollable_content_region.width > 0:
            return self.scrollable_content_region.width
        if self.size.width > 0:
            return max(0, self.size.width - 1)
        app_w = getattr(self.app.size, "width", 0)
        # Subtract `#graphs` horizontal padding (`0 2` = 4 cells) and 1-cell vertical scrollbar.
        return max(0, app_w - 5) if app_w > 0 else 0

    @staticmethod
    def _width_bucket(view_w: int) -> int:
        """Classify `view_w` into responsive layout tiers (`0`: narrow, `1`: compact, `2`: medium, `3`: wide)."""
        if 0 < view_w < _NARROW_STACK_THRESHOLD:
            return 0
        if 0 < view_w < 148:
            return 1
        if 0 < view_w < 176:
            return 2
        return 3

    def _reflow_if_needed(self, width: int) -> None:
        """Reflow columns when crossing responsive breakpoints or changing usable multi-column width."""
        if not (
            self.snapshot.members
            or self.snapshot.context_cards
            or self.snapshot.pending_explorer_slots > 0
        ):
            return
        bucket = self._width_bucket(width)
        needs_fit = (
            width > 0
            and width != self._last_layout_width
            and (
                bucket != self._last_width_bucket
                or self.canvas_width > width
                or width < 176
                or self._last_layout_width < 176
            )
        )
        if bucket != self._last_width_bucket or needs_fit:
            self.show_team(
                self.snapshot,
                live=self._last_live,
                completed=self._last_completed,
                standby_live=self._last_standby_live,
            )

    def on_show(self) -> None:
        """Refit multi-column widths against the settled viewport as soon as the Team tab shows."""
        self._reflow_if_needed(self._viewport_width())

    def on_resize(self, event: events.Resize) -> None:
        """Reflow columns when crossing responsive width breakpoints (`375px` vs `1440px`)."""
        self._reflow_if_needed(self._viewport_width() or max(0, event.size.width - 1))

    def show_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        live: bool,
        completed: bool = False,
        standby_live: bool = False,
    ) -> None:
        """Partition pools into responsive columns, bake consolidated seat cards, and route `#ID` wires."""
        old_size = (self.canvas_width, self.canvas_height)
        self.snapshot = snapshot
        non_terminal_members = [m for m in snapshot.members if m.state not in TERMINAL_PANE_STATES]
        profile_source = non_terminal_members if non_terminal_members else snapshot.members
        distinct_profiles = {m.account_profile for m in profile_source if m.account_profile}
        self._multi_account_active = len(distinct_profiles) >= 2 or any(
            pool.enabled_count >= 2 or len({pid for _, pid in pool.seat_bindings if pid}) >= 2
            for pool in snapshot.oauth_pools
        )
        self._account_peer_labels = (
            _collect_snapshot_account_peer_labels(snapshot) if self._multi_account_active else ()
        )
        self._last_live = live
        self._last_completed = completed
        self._last_standby_live = standby_live
        view_w = self._viewport_width()
        self._last_width_bucket = self._width_bucket(view_w)
        self._last_layout_width = view_w
        self.box_lines = {}
        self.edge_h_cells = {}
        self.edge_v_cells = {}
        self.arrows_right = set()
        self.wire_label_cells = {}
        self.oversight_tick_cells = {}
        self.cards = []
        self.active_nodes = []
        self.member_regions = {}
        self.context_regions = {}
        self.header_row = None

        if (
            not snapshot.members
            and not snapshot.context_cards
            and snapshot.pending_explorer_slots <= 0
        ):
            self.canvas_width = 0
            self.canvas_height = 0
            self.canvas_rows = []
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=old_size != (0, 0))
            return

        global_members, non_global_groups = partition_team_workgroups(
            snapshot.members,
            include_pending_explorers=(live and snapshot.pending_explorer_slots > 0),
        )
        col0_aux_groups, raw_stage_columns = layout_pool_columns(
            non_global_groups,
            control_pools=frozenset(snapshot.control_pools),
            active_links=snapshot.active_links,
        )
        stage_columns = order_stage_columns_by_affinity(
            raw_stage_columns,
            snapshot=snapshot,
            live=live,
        )
        upstream_ctx = tuple(c for c in snapshot.context_cards if c.column == "upstream")
        downstream_ctx = tuple(c for c in snapshot.context_cards if c.column == "downstream")

        if self._last_width_bucket == 0:
            self._render_narrow_stacked_team(
                snapshot,
                global_members=global_members,
                col0_aux_groups=col0_aux_groups,
                stage_columns=stage_columns,
                upstream_ctx=upstream_ctx,
                downstream_ctx=downstream_ctx,
                view_w=view_w,
                live=live,
                completed=completed,
                standby_live=standby_live,
                old_size=old_size,
            )
            return

        is_compact = self._last_width_bucket == 1
        total_col_count = (
            (1 if upstream_ctx else 0)
            + (1 if (global_members or col0_aux_groups) else 0)
            + len(stage_columns)
            + (1 if downstream_ctx else 0)
        )
        is_four_col_medium = self._last_width_bucket == 2 and total_col_count >= 4
        pad_x = 0 if (is_four_col_medium or (is_compact and total_col_count >= 4)) else _TEAM_PAD_X
        ctrl_w = 27 if is_compact else (30 if is_four_col_medium else 32)
        author_w = 34 if is_compact else (39 if is_four_col_medium else 41)
        exp_stage_w = 31 if is_compact else (39 if is_four_col_medium else 47)
        stage_w = 28 if is_compact else (30 if is_four_col_medium else 31)
        ctx_w = 32 if is_compact else (42 if total_col_count <= 2 else 39)
        bus_w = 5 if (is_compact or is_four_col_medium) else (7 if total_col_count >= 4 else 8)
        ctrl_gap = 2 if is_compact else (3 if total_col_count >= 4 else 4)

        columns: list[_TeamColumnSpec] = []
        if upstream_ctx:
            columns.append(
                _TeamColumnSpec(
                    kind="context",
                    key=upstream_ctx[0].group_title,
                    width=ctx_w,
                    context_cards=upstream_ctx,
                )
            )
        if global_members or col0_aux_groups:
            ctrl_title = "Control & oversight" if col0_aux_groups else "Control"
            columns.append(
                _TeamColumnSpec(
                    kind="control",
                    key=ctrl_title,
                    width=ctrl_w,
                    members=tuple(global_members),
                    aux_groups=tuple(col0_aux_groups),
                )
            )
        for s_idx, (col_wg, col_members) in enumerate(stage_columns):
            is_resource_col = col_wg == "experimenters" or any(
                bool(m.leased_units or m.monitoring_gpu) for m in col_members
            )
            if s_idx == 0 and col_wg not in ("experimenters", "checkers"):
                w = author_w
            elif is_resource_col:
                w = exp_stage_w
            else:
                w = stage_w
            columns.append(
                _TeamColumnSpec(
                    kind="stage",
                    key=col_wg,
                    width=w,
                    members=tuple(col_members),
                )
            )
        if downstream_ctx:
            columns.append(
                _TeamColumnSpec(
                    kind="context",
                    key=downstream_ctx[0].group_title,
                    width=ctx_w,
                    context_cards=downstream_ctx,
                )
            )

        if view_w > 0 and len(columns) >= 4:
            gaps_total = 2 * pad_x + sum(
                (ctrl_gap if columns[i - 1].kind == "control" else bus_w)
                for i in range(1, len(columns))
            )
            excess = (sum(c.width for c in columns) + gaps_total) - view_w
            if excess > 0 and ctrl_gap > 2:
                ctrl_gap = 2
                excess -= 1
            if excess > 0:
                widths = [c.width for c in columns]
                mins = [
                    26
                    if c.kind == "control"
                    else (33 if idx == 1 else (31 if c.key == "experimenters" else 26))
                    for idx, c in enumerate(columns)
                ]
                while excess > 0:
                    shrunk = False
                    for idx in (2, 1, 0, len(columns) - 1):
                        if idx < len(widths) and widths[idx] > mins[idx] and excess > 0:
                            widths[idx] -= 1
                            excess -= 1
                            shrunk = True
                    if not shrunk:
                        break
                columns = [
                    _TeamColumnSpec(
                        kind=c.kind,
                        key=c.key,
                        width=w_adj,
                        members=c.members,
                        aux_groups=c.aux_groups,
                        context_cards=c.context_cards,
                    )
                    for c, w_adj in zip(columns, widths, strict=True)
                ]

        author_by_item = dict(snapshot.experiment_authors)
        reports_by_agent = dict(snapshot.reports_by_agent)
        pool_queues_map: dict[str, tuple[str, ...]] = dict(snapshot.pool_queues)
        if snapshot.queued_experiment_ids:
            prefixed_exp = tuple(f"#{qid}" for qid in snapshot.queued_experiment_ids)
            existing_q = pool_queues_map.get("experimenters", ())
            pool_queues_map["experimenters"] = tuple(dict.fromkeys((*existing_q, *prefixed_exp)))

        cards_top_y = _TEAM_PAD_Y + _HEADER_ROWS
        header_row = Text(" " * pad_x, no_wrap=True)
        cur_x = pad_x

        col_x_by_idx: list[int] = []
        col_bottom_by_idx: list[int] = []
        col_mids_by_idx: list[list[int]] = []
        col_active_mids_by_idx: list[list[int]] = []
        col_mid_by_agent: list[dict[str, int]] = []
        col_mid_by_item: list[dict[str, list[int]]] = []
        aux_oversight_mids: list[int] = []

        for col_idx, spec in enumerate(columns):
            if col_idx > 0:
                prev_spec = columns[col_idx - 1]
                gap_w = ctrl_gap if prev_spec.kind == "control" else bus_w
                cur_x += prev_spec.width + gap_w
                header_row.append(" " * gap_w)

            col_x_by_idx.append(cur_x)
            col_y = cards_top_y
            mids: list[int] = []
            active_mids: list[int] = []
            mid_by_ag: dict[str, int] = {}
            mid_by_it: dict[str, list[int]] = {}

            if spec.kind == "control":
                hdr_cell = Text(self.app.tr(spec.key), style="bold dim", no_wrap=True)
                hdr_cell.truncate(spec.width, overflow="ellipsis", pad=True)
                header_row.append_text(hdr_cell)

                for entry_member in spec.members:
                    card = self.build_control_column_card(
                        entry_member,
                        x=cur_x,
                        y=col_y,
                        width=spec.width,
                        live=live,
                        completed=completed,
                        standby_live=standby_live,
                        review_count=reports_by_agent.get(entry_member.agent, 0),
                        in_aux_pool=False,
                    )
                    self.place_card(card)
                    mids.append(node_midpoint(col_y, card.height))
                    col_y += card.height + _TEAM_ROW_GAP

                for aux_wg, aux_members in spec.aux_groups:
                    busy_aux = count_working_members(aux_members, live=live, completed=completed)
                    aux_hdr = self.format_pool_column_header(
                        aux_wg,
                        aux_members,
                        busy_count=busy_aux,
                        width=spec.width,
                        live=live,
                        explorer_slots=None,
                        ready_conclusion_ids=(),
                        queued_tokens=pool_queues_map.get(aux_wg, ()) if live else (),
                    )
                    self.box_lines[cur_x, col_y] = (spec.width, aux_hdr)
                    col_y += 1
                    for aux_member in aux_members:
                        fallback_reviews = (
                            snapshot.watchdog_review_count
                            if (aux_wg == "watchdogs" and len(aux_members) == 1)
                            else 0
                        )
                        aux_card = self.build_control_column_card(
                            aux_member,
                            x=cur_x,
                            y=col_y,
                            width=spec.width,
                            live=live,
                            completed=completed,
                            review_count=reports_by_agent.get(aux_member.agent, fallback_reviews),
                            in_aux_pool=True,
                        )
                        self.place_card(aux_card)
                        aux_mid = node_midpoint(col_y, aux_card.height)
                        mids.append(aux_mid)
                        aux_oversight_mids.append(aux_mid)
                        col_y += aux_card.height + _TEAM_ROW_GAP

            elif spec.kind == "context":
                hdr_cell = Text(self.app.tr(spec.key), style="bold dim", no_wrap=True)
                hdr_cell.truncate(spec.width, overflow="ellipsis", pad=True)
                header_row.append_text(hdr_cell)
                for ctx_card in spec.context_cards:
                    placed_ctx = self.build_context_card(
                        ctx_card, x=cur_x, y=col_y, width=spec.width
                    )
                    self.place_card(placed_ctx)
                    mid_y = node_midpoint(col_y, placed_ctx.height)
                    mids.append(mid_y)
                    if ctx_card.working or ctx_card.item_ids:
                        active_mids.append(mid_y)
                    for cid in ctx_card.item_ids:
                        mid_by_it.setdefault(cid, []).append(mid_y)
                    col_y += placed_ctx.height + _TEAM_ROW_GAP

            else:
                col_busy = 0
                for member in spec.members:
                    card, tracked_ids = self.build_column_member_card(
                        member,
                        x=cur_x,
                        y=col_y,
                        width=spec.width,
                        live=live,
                        completed=completed,
                        queued_experiment_ids=snapshot.queued_experiment_ids,
                        review_count=reports_by_agent.get(member.agent, 0),
                    )
                    if card.working or (
                        live
                        and (
                            effective_member_state(member.state, live=live, completed=completed)
                            == "waiting"
                            or (member.monitoring_gpu and bool(member.item_ids))
                        )
                    ):
                        col_busy += 1
                    self.place_card(card)
                    mid_y = node_midpoint(col_y, card.height)
                    mids.append(mid_y)
                    if card.working or tracked_ids:
                        active_mids.append(mid_y)
                    if not tracked_ids:
                        mid_by_ag[member.agent] = mid_y
                        for prior_ag in member.prior_agents:
                            mid_by_ag.setdefault(prior_ag, mid_y)
                    for tid in tracked_ids:
                        mid_by_it.setdefault(tid, []).append(mid_y)
                    col_y += card.height + _TEAM_ROW_GAP

                if live and mids:
                    for q_tok in pool_queues_map.get(spec.key, ()):
                        bare_qid = str(q_tok).lstrip("#").strip()
                        if bare_qid and bare_qid.isdecimal() and bare_qid not in mid_by_it:
                            mid_by_it[bare_qid] = [mids[0]]

                if spec.key == "explorers" and live and snapshot.pending_explorer_slots > 0:
                    self.paint_pending_slots_box(
                        cur_x, col_y, spec.width, snapshot.pending_explorer_slots
                    )
                    col_y += _PENDING_BOX_HEIGHT + _TEAM_ROW_GAP

                hdr_cell = self.format_pool_column_header(
                    spec.key,
                    spec.members,
                    busy_count=col_busy,
                    width=spec.width,
                    live=live,
                    explorer_slots=snapshot.explorer_slots if spec.key == "explorers" else None,
                    ready_conclusion_ids=(
                        snapshot.pending_conclusion_ids
                        if (live and spec.key == "explorers")
                        else ()
                    ),
                    queued_tokens=pool_queues_map.get(spec.key, ()) if live else (),
                )
                header_row.append_text(hdr_cell)

            col_bottom_by_idx.append(max(cards_top_y, col_y - _TEAM_ROW_GAP))
            col_mids_by_idx.append(mids)
            col_active_mids_by_idx.append(active_mids)
            col_mid_by_agent.append(mid_by_ag)
            col_mid_by_item.append(mid_by_it)

        # Subtle oversight ticks coupling Column 0 (`watchdog-*`, `knowledge-*`) to Column 1.
        if (
            len(columns) >= 2
            and columns[0].kind == "control"
            and aux_oversight_mids
            and col_bottom_by_idx[1] > cards_top_y
        ):
            tick_x0 = col_x_by_idx[0] + columns[0].width
            tick_x1 = col_x_by_idx[1] - 1
            max_target_y = col_bottom_by_idx[1] - 1
            for o_mid in aux_oversight_mids:
                if o_mid <= max_target_y and tick_x1 > tick_x0:
                    for tx in range(tick_x0, tick_x1):
                        self.oversight_tick_cells[tx, o_mid] = ("┄", "dim")
                    self.oversight_tick_cells[tick_x1, o_mid] = ("▹", "dim")

        # Route stage & sidecar collaboration wires (adjacent buses + non-colliding pass-throughs).
        for dst_idx in range(1, len(columns)):
            dst_spec = columns[dst_idx]
            prev_spec = columns[dst_idx - 1]
            if prev_spec.kind == "control":
                continue

            bus_x0 = col_x_by_idx[dst_idx - 1] + prev_spec.width
            arrow_x = col_x_by_idx[dst_idx] - 2
            usable_tracks = max(1, bus_w - 3)
            adjacent_links: list[tuple[int, int, str]] = []
            seen_adj: set[tuple[int, int]] = set()

            if prev_spec.kind == "context" or dst_spec.kind == "context":
                src_mids = col_active_mids_by_idx[dst_idx - 1] or col_mids_by_idx[dst_idx - 1]
                dst_mids = col_active_mids_by_idx[dst_idx] or col_mids_by_idx[dst_idx]
                shared_label = ""
                for eid, s_ys in col_mid_by_item[dst_idx - 1].items():
                    if eid in col_mid_by_item[dst_idx]:
                        shared_label = f"#{eid}"
                        for sy in s_ys:
                            for dy in col_mid_by_item[dst_idx][eid]:
                                if (sy, dy) not in seen_adj:
                                    seen_adj.add((sy, dy))
                                    adjacent_links.append((sy, dy, shared_label))
                if not adjacent_links and src_mids and dst_mids:
                    if len(src_mids) == 1:
                        for dy in dst_mids:
                            adjacent_links.append((src_mids[0], dy, ""))
                    elif len(dst_mids) == 1:
                        for sy in src_mids:
                            adjacent_links.append((sy, dst_mids[0], ""))
                    else:
                        for sy, dy in zip(src_mids, dst_mids, strict=False):
                            adjacent_links.append((sy, dy, ""))

            elif live:
                for eid, dst_ys in col_mid_by_item[dst_idx].items():
                    src_ys = list(col_mid_by_item[dst_idx - 1].get(eid, ()))
                    if (
                        not src_ys
                        and (author := author_by_item.get(eid))
                        and (a_mid := col_mid_by_agent[dst_idx - 1].get(author)) is not None
                    ):
                        src_ys = [a_mid]
                    for sy in src_ys:
                        for dy in dst_ys:
                            if (sy, dy) not in seen_adj:
                                seen_adj.add((sy, dy))
                                adjacent_links.append((sy, dy, f"#{eid}"))

                # Pass-through wires for 2-hop handoffs (e.g. `explorers -> checkers` skipping `experimenters`).
                if dst_idx >= 2 and columns[dst_idx - 2].kind == "stage":
                    origin_idx = dst_idx - 2
                    mid_idx = dst_idx - 1
                    mid_col_x = col_x_by_idx[mid_idx]
                    mid_col_w = columns[mid_idx].width
                    mid_bottom = col_bottom_by_idx[mid_idx]
                    bus0_x0 = col_x_by_idx[origin_idx] + columns[origin_idx].width
                    usable_tracks_0 = max(1, (mid_col_x - bus0_x0) - 3)
                    used_pass_ys: set[int] = set()
                    pass_idx = 0
                    for eid, dst_ys in col_mid_by_item[dst_idx].items():
                        if eid in col_mid_by_item[mid_idx]:
                            continue
                        origin_ys = list(col_mid_by_item[origin_idx].get(eid, ()))
                        if (
                            not origin_ys
                            and (author := author_by_item.get(eid))
                            and (a_mid := col_mid_by_agent[origin_idx].get(author)) is not None
                        ):
                            origin_ys = [a_mid]
                        for sy in origin_ys:
                            for dy in dst_ys:
                                if sy > mid_bottom and sy not in used_pass_ys:
                                    pass_y = sy
                                else:
                                    pass_y = mid_bottom + 1
                                    while pass_y in used_pass_ys:
                                        pass_y += 1
                                used_pass_ys.add(pass_y)
                                pivot_0 = bus0_x0 + 1 + (pass_idx % usable_tracks_0)
                                pivot_1 = bus_x0 + 1 + (pass_idx % usable_tracks)
                                pass_idx += 1
                                route_bus_wire(
                                    self.edge_h_cells,
                                    self.edge_v_cells,
                                    (bus0_x0, sy),
                                    (mid_col_x - 1, pass_y),
                                    pivot_0,
                                )
                                for px in range(mid_col_x, mid_col_x + mid_col_w):
                                    self.edge_h_cells[px, pass_y] = (
                                        self.edge_h_cells.get((px, pass_y), 0)
                                        | LINE_LEFT
                                        | LINE_RIGHT
                                    )
                                self._stamp_wire_label(
                                    mid_col_x + (mid_col_w // 2),
                                    pass_y,
                                    f"#{eid}",
                                    min_x=mid_col_x + 1,
                                    max_x=mid_col_x + mid_col_w - 2,
                                )
                                self.arrows_right.add((arrow_x, dy))
                                route_bus_wire(
                                    self.edge_h_cells,
                                    self.edge_v_cells,
                                    (bus_x0, pass_y),
                                    (arrow_x - 1, dy),
                                    pivot_1,
                                )

                if (
                    not adjacent_links
                    and col_mids_by_idx[dst_idx - 1]
                    and col_mids_by_idx[dst_idx]
                    and (col_active_mids_by_idx[dst_idx] or col_active_mids_by_idx[dst_idx - 1])
                    and (
                        (prev_spec.key, dst_spec.key) in snapshot.active_links
                        or (dst_spec.key, prev_spec.key) in snapshot.active_links
                    )
                ):
                    for dy in col_active_mids_by_idx[dst_idx] or col_mids_by_idx[dst_idx][:1]:
                        pair = (col_mids_by_idx[dst_idx - 1][0], dy)
                        if pair not in seen_adj:
                            seen_adj.add(pair)
                            adjacent_links.append((pair[0], pair[1], ""))

            for link_idx, (src_y, dst_y, wire_tag) in enumerate(adjacent_links):
                pivot_x = bus_x0 + 1 + (link_idx % usable_tracks)
                self.arrows_right.add((arrow_x, dst_y))
                route_bus_wire(
                    self.edge_h_cells,
                    self.edge_v_cells,
                    (bus_x0, src_y),
                    (arrow_x - 1, dst_y),
                    pivot_x,
                )
                if wire_tag and src_y == dst_y and bus_w >= len(wire_tag) + 3:
                    self._stamp_wire_label(
                        bus_x0 + (bus_w - 1) // 2,
                        dst_y,
                        wire_tag,
                        min_x=bus_x0 + 1,
                        max_x=arrow_x - 1,
                    )

        self.header_row = header_row
        self._finalize_team_canvas(old_size=old_size, pad_x=pad_x)

    def _render_narrow_stacked_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        global_members: Sequence[AgentMemberSnapshot],
        col0_aux_groups: Sequence[tuple[str, list[AgentMemberSnapshot]]],
        stage_columns: Sequence[tuple[str, list[AgentMemberSnapshot]]],
        upstream_ctx: Sequence[TeamContextCard],
        downstream_ctx: Sequence[TeamContextCard],
        view_w: int,
        live: bool,
        completed: bool,
        standby_live: bool,
        old_size: tuple[int, int],
    ) -> None:
        """Stack pools cleanly into one unclipped responsive column on narrow (`375px`) viewports."""
        pad_x = 1
        usable_w = max(24, (view_w or 42) - 5)
        card_w = min(42, max(24, usable_w - 2 * pad_x))
        reports_by_agent = dict(snapshot.reports_by_agent)
        pool_queues_map: dict[str, tuple[str, ...]] = dict(snapshot.pool_queues)
        if snapshot.queued_experiment_ids:
            prefixed_exp = tuple(f"#{qid}" for qid in snapshot.queued_experiment_ids)
            existing_q = pool_queues_map.get("experimenters", ())
            pool_queues_map["experimenters"] = tuple(dict.fromkeys((*existing_q, *prefixed_exp)))

        cur_y = _TEAM_PAD_Y

        def _put_section_header(label_text: Text) -> None:
            nonlocal cur_y
            hdr = label_text.copy()
            hdr.truncate(card_w, overflow="ellipsis", pad=True)
            self.box_lines[pad_x, cur_y] = (card_w, hdr)
            cur_y += 1

        if upstream_ctx:
            _put_section_header(Text(self.app.tr(upstream_ctx[0].group_title), style="bold dim"))
            for ctx_c in upstream_ctx:
                placed = self.build_context_card(ctx_c, x=pad_x, y=cur_y, width=card_w)
                self.place_card(placed)
                cur_y += placed.height + _TEAM_ROW_GAP

        if global_members or col0_aux_groups:
            ctrl_key = "Control & oversight" if col0_aux_groups else "Control"
            _put_section_header(Text(self.app.tr(ctrl_key), style="bold dim"))
            for entry_m in global_members:
                card = self.build_control_column_card(
                    entry_m,
                    x=pad_x,
                    y=cur_y,
                    width=card_w,
                    live=live,
                    completed=completed,
                    standby_live=standby_live,
                    review_count=reports_by_agent.get(entry_m.agent, 0),
                    in_aux_pool=False,
                )
                self.place_card(card)
                cur_y += card.height + _TEAM_ROW_GAP
            for aux_wg, aux_ms in col0_aux_groups:
                busy_aux = count_working_members(aux_ms, live=live, completed=completed)
                aux_hdr = self.format_pool_column_header(
                    aux_wg,
                    aux_ms,
                    busy_count=busy_aux,
                    width=card_w,
                    live=live,
                    explorer_slots=None,
                    ready_conclusion_ids=(),
                    queued_tokens=pool_queues_map.get(aux_wg, ()) if live else (),
                )
                self.box_lines[pad_x, cur_y] = (card_w, aux_hdr)
                cur_y += 1
                for aux_m in aux_ms:
                    fb_rev = (
                        snapshot.watchdog_review_count
                        if (aux_wg == "watchdogs" and len(aux_ms) == 1)
                        else 0
                    )
                    aux_card = self.build_control_column_card(
                        aux_m,
                        x=pad_x,
                        y=cur_y,
                        width=card_w,
                        live=live,
                        completed=completed,
                        review_count=reports_by_agent.get(aux_m.agent, fb_rev),
                        in_aux_pool=True,
                    )
                    self.place_card(aux_card)
                    cur_y += aux_card.height + _TEAM_ROW_GAP

        for col_wg, col_ms in stage_columns:
            col_busy = count_working_members(col_ms, live=live, completed=completed)
            _put_section_header(
                self.format_pool_column_header(
                    col_wg,
                    col_ms,
                    busy_count=col_busy,
                    width=card_w,
                    live=live,
                    explorer_slots=snapshot.explorer_slots if col_wg == "explorers" else None,
                    ready_conclusion_ids=(
                        snapshot.pending_conclusion_ids if (live and col_wg == "explorers") else ()
                    ),
                    queued_tokens=pool_queues_map.get(col_wg, ()) if live else (),
                )
            )
            for member in col_ms:
                card, _ = self.build_column_member_card(
                    member,
                    x=pad_x,
                    y=cur_y,
                    width=card_w,
                    live=live,
                    completed=completed,
                    queued_experiment_ids=snapshot.queued_experiment_ids,
                    review_count=reports_by_agent.get(member.agent, 0),
                )
                self.place_card(card)
                cur_y += card.height + _TEAM_ROW_GAP
            if col_wg == "explorers" and live and snapshot.pending_explorer_slots > 0:
                self.paint_pending_slots_box(pad_x, cur_y, card_w, snapshot.pending_explorer_slots)
                cur_y += _PENDING_BOX_HEIGHT + _TEAM_ROW_GAP

        if downstream_ctx:
            _put_section_header(Text(self.app.tr(downstream_ctx[0].group_title), style="bold dim"))
            for ctx_c in downstream_ctx:
                placed = self.build_context_card(ctx_c, x=pad_x, y=cur_y, width=card_w)
                self.place_card(placed)
                cur_y += placed.height + _TEAM_ROW_GAP

        self._finalize_team_canvas(old_size=old_size, pad_x=pad_x)

    def _finalize_team_canvas(
        self,
        *,
        old_size: tuple[int, int],
        pad_x: int = _TEAM_PAD_X,
    ) -> None:
        """Compute final canvas bounds, compose `canvas_rows`, and flush `VirtualizedCardCanvas`."""
        max_right = max(
            (x + w for (x, _), (w, _) in self.box_lines.items()),
            default=0,
        )
        if self.header_row is not None:
            max_right = max(max_right, self.header_row.cell_len)
        max_wire_y = max(
            (
                *(y + 1 for _, y in self.edge_h_cells),
                *(y + 1 for _, y in self.edge_v_cells),
            ),
            default=0,
        )
        max_bottom = max(
            max((y + 1 for _, y in self.box_lines), default=0),
            max_wire_y,
        )
        self.canvas_width = (max_right + pad_x) if max_right else 0
        self.canvas_height = max_bottom
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def _stamp_wire_label(
        self,
        center_x: int,
        y: int,
        label: str,
        *,
        min_x: int,
        max_x: int,
    ) -> None:
        """Overlay a compact `#ID` token onto a straight horizontal bus wire segment."""
        clean = label.strip()
        if not clean or len(clean) > (max_x - min_x + 1):
            return
        start_x = max(min_x, min(max_x - len(clean) + 1, center_x - len(clean) // 2))
        for offset, ch in enumerate(clean):
            self.wire_label_cells[start_x + offset, y] = (ch, f"bold {COLOR_SKY}")

    def format_pool_name(
        self,
        workgroup: str,
        members: Sequence[AgentMemberSnapshot],
    ) -> str:
        """Derive a clean localized pool title for any built-in or custom workgroup/role."""
        builtin_titles = {
            "explorers": "Exploration pool",
            "experimenters": "Experiment pool",
            "checkers": "Review pool",
            "watchdogs": "Oversight pool",
            "knowledge": "Knowledge pool",
        }
        if key := builtin_titles.get(workgroup):
            return self.app.tr(key)
        role_raw = (
            members[0].role
            if members and members[0].role
            else infer_role_name(workgroup.rstrip("s"), {})
        )
        role_label = self.app.tr(role_raw)
        if self.app.language == "zh":
            sep = " " if role_label.isascii() else ""
            return f"{role_label}{sep}池"
        return f"{role_label} pool"

    def format_pool_column_header(
        self,
        workgroup: str,
        members: Sequence[AgentMemberSnapshot],
        *,
        busy_count: int,
        width: int,
        live: bool = True,
        explorer_slots: tuple[int, int | str] | None,
        ready_conclusion_ids: tuple[str, ...],
        queued_tokens: tuple[str, ...],
    ) -> Text:
        """Build a column header cell showing true logical seat load, slots, and queued items."""
        pool_name = self.format_pool_name(workgroup, members)
        if explorer_slots is not None:
            active_s, quota_s = explorer_slots
            quota_txt = "∞" if quota_s == "unlimited" else str(quota_s)
            if not live:
                shown_active = 0
            elif isinstance(quota_s, int):
                shown_active = min(quota_s, max(busy_count, active_s))
            else:
                shown_active = max(busy_count, active_s)
            base_title = f"{pool_name} {shown_active}/{quota_txt}"
        elif members:
            base_title = f"{pool_name} {busy_count}/{len(members)}"
        else:
            base_title = pool_name

        slot_txt = ""
        slot_style = "dim"
        if workgroup == "experimenters":
            res_snap = getattr(self.app, "resource_telemetry", None)
            if res_snap is not None and res_snap.configured_count > 0:
                busy_slots = res_snap.in_use_count if live else 0
                slot_txt = (
                    self.app.tr("Slots {busy}/{online} ({total})").format(
                        busy=busy_slots,
                        online=res_snap.online_count,
                        total=res_snap.configured_count,
                    )
                    if res_snap.configured_count != res_snap.online_count
                    else self.app.tr("Slots {busy}/{online}").format(
                        busy=busy_slots,
                        online=res_snap.online_count,
                    )
                )
                slot_style = COLOR_GREEN if busy_slots > 0 else "dim"

        cell = Text(base_title, style="bold dim", no_wrap=True)
        reserved_slot_w = (2 + cell_len(slot_txt)) if slot_txt else 0
        if ready_conclusion_ids:
            r_str = ", ".join(f"#{rid}" for rid in ready_conclusion_ids[:2])
            if len(ready_conclusion_ids) > 2:
                r_str += f" +{len(ready_conclusion_ids) - 2}"
            cell.append(f"  {self.app.tr('To conclude')} {r_str}", style=COLOR_SKY)
        if queued_tokens:
            q_full_lbl = self.app.tr(
                "Queued for review"
                if workgroup == "checkers"
                else ("Queued for experiment" if workgroup == "experimenters" else "Queued")
            )
            q_lbl = self.app.tr("Queued")
            q_two = ", ".join(str(tok) for tok in queued_tokens[:2]) + (
                f" +{len(queued_tokens) - 2}" if len(queued_tokens) > 2 else ""
            )
            q_one = str(queued_tokens[0]) + (
                f" +{len(queued_tokens) - 1}" if len(queued_tokens) > 1 else ""
            )
            q_candidates = list(
                dict.fromkeys(
                    (
                        f"  {q_full_lbl} {q_two}",
                        f"  {q_lbl} {q_two}",
                        f"  {q_full_lbl} {q_one}",
                        f"  {q_lbl} {q_one}",
                        f"  {q_lbl} {len(queued_tokens)}",
                        f" {q_lbl} {q_one}",
                    )
                )
            )
            avail_q_w = max(0, width - cell.cell_len - reserved_slot_w)
            chosen_q = next(
                (cand for cand in q_candidates if cell_len(cand) <= avail_q_w),
                "",
            )
            if chosen_q:
                cell.append(chosen_q, style=COLOR_AMBER)
        if slot_txt:
            sep = "  " if cell.cell_len + 2 + cell_len(slot_txt) <= width else " "
            cell.append(f"{sep}{slot_txt}", style=slot_style)
        cell.truncate(width, overflow="ellipsis", pad=True)
        return cell

    def _resolve_logical_seat_parts(self, member: AgentMemberSnapshot) -> tuple[str, str]:
        """Return `(base_seat_name, shift_tag)` for consolidated multi-generation seats."""
        if member.agent == AUTO_EVAL_AGENT_NAME:
            return (self.app.tr("0-token eval"), "")
        if member.generation <= 1:
            return (member.agent, "")
        prefix, seat, _ = parse_member_seat_and_generation(member.agent)
        if member.agent == f"{prefix}-{member.generation}" and not member.prior_agents:
            base_name = member.agent
        elif seat == 0 or member.agent == f"{prefix}-{member.generation}":
            base_name = prefix
        else:
            base_name = f"{prefix}-{seat}"
        shift_tag = (
            self.app.tr("Shift {gen}").format(gen=member.generation)
            if self.app.language == "zh"
            else f"G{member.generation}"
        )
        return (base_name, shift_tag)

    def build_context_card(
        self,
        ctx_card: TeamContextCard,
        *,
        x: int,
        y: int,
        width: int,
    ) -> TeamPlacedCard:
        """Bake a 4-row clickable upstream/downstream `TeamContextCard` for sidecar team topologies."""
        title_style = "dim" if ctx_card.muted else "bold"
        status_style = (
            "dim"
            if ctx_card.muted
            else (
                f"bold {ctx_card.color}"
                if (ctx_card.working and ctx_card.color != "default")
                else (ctx_card.color if ctx_card.color != "default" else "")
            )
        )
        top_line = padded_card_line(Text(ctx_card.title, style=title_style, no_wrap=True), width)
        header_r = (
            f"{ctx_card.header_right} ↗".strip() if ctx_card.click_action else ctx_card.header_right
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and ctx_card.working) else ctx_card.status_glyph
            status_row = padded_card_line(
                Text(f"{glyph} {ctx_card.status_text}", style=status_style, no_wrap=True),
                width,
            )
            return [top_line, status_row]

        baked = bake_comet_box(
            width=width,
            height=_TEAM_CARD_HEIGHT,
            color=ctx_card.color,
            selected=False,
            muted=ctx_card.muted,
            working=ctx_card.working,
            interior_builder=build_interior,
            header_left=ctx_card.header_left,
            header_right=header_r,
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=_TEAM_CARD_HEIGHT,
            working=ctx_card.working,
            baked=baked,
            context_card=ctx_card,
        )

    def build_column_member_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        queued_experiment_ids: tuple[str, ...],
        review_count: int = 0,
    ) -> tuple[TeamPlacedCard, tuple[str, ...]]:
        """Build a stage-pool member card driven by member capabilities rather than hardcoded roles."""
        if member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters":
            card = self.build_experimenter_card(
                member,
                x=x,
                y=y,
                width=width,
                live=live,
                completed=completed,
            )
            return card, member.item_ids

        return self.build_pool_worker_card(
            member,
            x=x,
            y=y,
            width=width,
            live=live,
            completed=completed,
            queued_ids=queued_experiment_ids,
            review_count=review_count,
        )

    def bake_team_member_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        color: str,
        muted: bool,
        working: bool,
        eff_state: str,
        top_line: Text,
        status_text: str,
        status_style: str,
        status_right: str = "",
    ) -> TeamPlacedCard:
        """Bake a 4-row team member card with `model ↗` rail badge and live spinner/comet state."""
        model_tag = format_model_effort_badge(
            member.model,
            member.effort,
            max_cells=max(8, width - 5),
        )
        base_glyph = (
            "!"
            if member.step == "cleanup_unconfirmed"
            else {
                "failed": "✕",
                "auth_required": "!",
                "quota_exhausted": "!",
                "paused": "‖",
                "retired": "○",
                "completed": "✓",
            }.get(eff_state, "○")
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            left_status = Text(f"{glyph} {status_text}", style=status_style, no_wrap=True)
            if status_right and left_status.cell_len + cell_len(status_right) + 3 <= max(
                8, width - 4
            ):
                status_row = format_left_right_card_line(
                    left=left_status,
                    right=Text(status_right, style="dim", no_wrap=True),
                    width=width,
                )
            else:
                status_row = padded_card_line(left_status, width)
            return [top_line, status_row]

        if member.agent == AUTO_EVAL_AGENT_NAME:
            if self.app.language == "zh":
                header_right = "0-token ↗" if member.item_ids else "0-token"
            else:
                header_right = "↗" if member.item_ids else ""
        else:
            header_right = f"{model_tag} ↗" if model_tag else "↗"

        baked = bake_comet_box(
            width=width,
            height=_TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left="",
            header_right=header_right,
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=_TEAM_CARD_HEIGHT,
            working=working,
            baked=baked,
            member=member,
        )

    @staticmethod
    def _resolve_member_card_visual(
        eff_state: str,
        *,
        live: bool,
        working: bool,
        active_color: str | None,
        is_sleeping: bool,
        ready_color: str = "default",
        bold_idle_name: bool = True,
        alert_override: bool = False,
        color_status_when_idle: bool = True,
    ) -> tuple[str, bool, str, str]:
        """Resolve `(border_color, muted, name_style, status_style)` uniformly across all member cards."""
        is_alert = eff_state in ("auth_required", "quota_exhausted") or alert_override
        if eff_state == "failed":
            color, muted = COLOR_ROSE, False
        elif is_alert:
            color, muted = COLOR_AMBER, False
        elif active_color is not None:
            color, muted = active_color, False
        elif is_sleeping:
            color, muted = COLOR_LAVENDER, False
        elif eff_state == "paused":
            color, muted = COLOR_SLATE, False
        elif eff_state == "ready" and live:
            color, muted = ready_color, False
        else:
            color, muted = "default", True

        name_style = (
            "dim"
            if muted
            else ("bold" if (working or (bold_idle_name and eff_state != "paused")) else "")
        )
        if muted:
            status_style = "dim"
        elif eff_state == "paused":
            status_style = COLOR_SLATE
        elif (working or is_alert) and color != "default":
            status_style = f"bold {color}"
        elif color_status_when_idle and color != "default":
            status_style = color
        else:
            status_style = ""
        return (color, muted, name_style, status_style)

    def build_control_column_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        standby_live: bool = False,
        review_count: int = 0,
        in_aux_pool: bool = False,
    ) -> TeamPlacedCard:
        """Build a 4-row Column 0 entry or auxiliary oversight/knowledge card."""
        is_entry = not in_aux_pool and member.workgroup == "global"
        entry_live = live or (
            standby_live and is_entry and member.state in ("ready", "running", "queued")
        )
        eff_state = effective_member_state(member.state, live=entry_live, completed=completed)
        working = entry_live and eff_state in ("running", "queued")
        is_waiting = entry_live and eff_state == "waiting"
        is_sleeping = entry_live and eff_state == "sleeping"
        refresh_due = (
            entry_live
            and is_entry
            and member.rotation_recommended
            and not working
            and eff_state not in ({"auth_required"} | PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
        )
        role_color = (
            COLOR_LAVENDER
            if is_entry
            else (
                COLOR_SKY
                if (not in_aux_pool or member.workgroup == "watchdogs")
                else (COLOR_BLUE if member.workgroup == "knowledge" else COLOR_AMBER)
            )
        )
        color, muted, name_style, status_style = self._resolve_member_card_visual(
            eff_state,
            live=entry_live,
            working=working,
            active_color=(
                role_color if (entry_live and (is_entry or working or is_waiting)) else None
            ),
            is_sleeping=is_sleeping,
            alert_override=refresh_due,
            color_status_when_idle=(not in_aux_pool or is_waiting or is_sleeping),
        )
        probe_left = self._format_member_name_cell(
            member,
            name_style=name_style,
            width=width,
            right_width=0,
            muted=muted,
        )
        inner_budget = max(8, width - 4)
        right_top = Text(no_wrap=True)
        if in_aux_pool and (working or is_waiting) and member.item_ids:
            right_top.append(
                " ".join(f"#{eid}" for eid in member.item_ids[:2]),
                style=f"bold {role_color}",
            )
        elif (
            in_aux_pool
            and member.workgroup == "watchdogs"
            and (review_count or member.delivered_count)
        ):
            cnt = max(review_count, member.delivered_count)
            full_rep = self.app.tr("{count} reports").format(count=cnt)
            short_rep = self.app.tr("{count} checks").format(count=cnt)
            chosen_rep = (
                full_rep
                if probe_left.cell_len + cell_len(full_rep) + 2 <= inner_budget
                else short_rep
            )
            right_top.append(chosen_rep, style="dim")
        elif in_aux_pool and member.workgroup == "knowledge" and member.delivered_count > 0:
            right_top.append(
                self.app.tr("{count} cards").format(count=member.delivered_count),
                style="dim",
            )

        deferred_top_stat = ""
        if (
            not (in_aux_pool and (working or is_waiting) and member.item_ids)
            and right_top.plain
            and probe_left.cell_len + right_top.cell_len + 2 > inner_budget
        ):
            deferred_top_stat = right_top.plain
            right_top = Text(no_wrap=True)

        left_name = self._format_member_name_cell(
            member,
            name_style=name_style,
            width=width,
            right_width=right_top.cell_len,
            muted=muted,
        )
        top_line = (
            format_left_right_card_line(left=left_name, right=right_top, width=width)
            if right_top.plain
            else padded_card_line(left_name, width)
        )
        status_right = ""
        if refresh_due:
            if member.compaction_events >= 1:
                status_text = self.app.tr("Compacted {count}x (press R to refresh)").format(
                    count=member.compaction_events
                )
            else:
                status_text = self.app.tr("Context ceiling reached (press R to refresh)")
        else:
            status_text = self.describe_member_activity(member, eff_state, completed=completed)
            if member.oversight_note and eff_state not in ("auth_required", "quota_exhausted"):
                if not working:
                    status_text = f"{status_text}  {member.oversight_note}"
                else:
                    status_right = member.oversight_note
            elif deferred_top_stat and eff_state not in ("auth_required", "quota_exhausted"):
                status_right = deferred_top_stat
            elif (
                review_count > 0
                and not working
                and not right_top.plain
                and eff_state not in ("auth_required", "quota_exhausted")
            ):
                status_right = self.app.tr("{count} reviews").format(count=review_count)
        return self.bake_team_member_card(
            member,
            x=x,
            y=y,
            width=width,
            color=color,
            muted=muted,
            working=working,
            eff_state=eff_state,
            top_line=top_line,
            status_text=status_text,
            status_style=status_style,
            status_right=status_right,
        )

    def build_pool_worker_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        queued_ids: tuple[str, ...],
        review_count: int = 0,
    ) -> tuple[TeamPlacedCard, tuple[str, ...]]:
        """Build a stage worker card showing logical seat/shift, `#ID` + parent lineage, and deliveries."""
        ex_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and ex_state in ("running", "queued")
        item_id = member.item_id
        awaiting_exp = live and member.slot_stage == "await_experiment" and item_id is not None
        awaiting_review = live and member.slot_stage == "blind_check" and item_id is not None
        awaiting_closeout = live and member.slot_stage == "await_closeout"
        monitoring_inner = (
            live
            and (
                member.workgroup == "supervisors"
                or member.role == "Supervisor"
                or member.slot_stage == "sleep_monitor_inner"
            )
            and ex_state in ("waiting", "sleeping")
            and item_id is not None
        )
        awaiting_conclusion = (
            live and not working and item_id is not None and self._item_awaiting_conclusion(item_id)
        )
        is_waiting = live and (
            ex_state == "waiting"
            or awaiting_exp
            or awaiting_review
            or awaiting_closeout
            or monitoring_inner
            or awaiting_conclusion
        )
        is_sleeping = live and ex_state == "sleeping" and not is_waiting
        is_queued = awaiting_exp and item_id in queued_ids
        active_color = (
            COLOR_BLUE
            if working
            else (COLOR_AMBER if is_queued else (COLOR_SKY if is_waiting else None))
        )
        color, muted, name_style, status_style = self._resolve_member_card_visual(
            ex_state,
            live=live,
            working=working,
            active_color=active_color,
            is_sleeping=is_sleeping,
            bold_idle_name=False,
        )
        probe_left = self._format_member_name_cell(
            member,
            name_style=name_style,
            width=width,
            right_width=0,
            muted=muted,
        )
        badge_style = (
            COLOR_AMBER
            if is_queued
            else (
                COLOR_SKY
                if is_waiting
                else (
                    COLOR_SLATE
                    if ex_state == "paused"
                    else ("dim" if muted else f"bold {COLOR_BLUE}")
                )
            )
        )

        inner_budget = max(12, width - 4)
        right_chip = Text(no_wrap=True)
        if member.item_ids:
            right_chip.append(" ".join(f"#{eid}" for eid in member.item_ids[:2]), style=badge_style)
            if member.parent_anchor_ids and member.workgroup == "explorers":
                p_list = ",".join(f"#{pid}" for pid in member.parent_anchor_ids[:2])
                if len(member.parent_anchor_ids) > 2:
                    p_list += "…"
                p_tag = f" 源自 {p_list}" if self.app.language == "zh" else f" from {p_list}"
                if probe_left.cell_len + right_chip.cell_len + cell_len(p_tag) + 2 <= inner_budget:
                    right_chip.append(p_tag, style="dim")
        elif member.workgroup == "watchdogs" and (review_count > 0 or member.delivered_count > 0):
            cnt = max(review_count, member.delivered_count)
            full_rep = self.app.tr("{count} reports").format(count=cnt)
            short_rep = self.app.tr("{count} checks").format(count=cnt)
            chosen_rep = (
                full_rep
                if probe_left.cell_len + cell_len(full_rep) + 2 <= inner_budget
                else short_rep
            )
            right_chip.append(chosen_rep, style="dim")
        elif member.workgroup == "knowledge" and member.delivered_count > 0:
            right_chip.append(
                self.app.tr("{count} cards").format(count=member.delivered_count),
                style="dim",
            )
        elif member.workgroup == "checkers" and member.delivered_count > 0:
            right_chip.append(
                self.app.tr("{count} reviewed").format(count=member.delivered_count),
                style="dim",
            )
        elif member.delivered_count > 0:
            right_chip.append(
                self.app.tr("{count} delivered").format(count=member.delivered_count),
                style="dim",
            )

        ex_label = self.describe_member_activity(
            member,
            ex_state,
            queued_ids=queued_ids,
            completed=completed,
        )
        status_right = ""
        if member.oversight_note and not working and not is_waiting:
            status_right = member.oversight_note
        elif review_count > 0 and not working and not is_waiting and not right_chip.plain:
            status_right = self.app.tr("{count} reviews").format(count=review_count)
        elif member.item_ids and member.delivered_count > 0:
            status_right = (
                self.app.tr("{count} reviewed").format(count=member.delivered_count)
                if member.workgroup == "checkers"
                else (
                    self.app.tr("{count} cards").format(count=member.delivered_count)
                    if member.workgroup == "knowledge"
                    else self.app.tr("{count} done").format(count=member.delivered_count)
                )
            )

        if (
            not member.item_ids
            and right_chip.plain
            and not status_right
            and probe_left.cell_len + right_chip.cell_len + 2 > inner_budget
        ):
            status_right = right_chip.plain
            right_chip = Text(no_wrap=True)

        top_line = format_left_right_card_line(
            left=self._format_member_name_cell(
                member,
                name_style=name_style,
                width=width,
                right_width=right_chip.cell_len,
                muted=muted,
            ),
            right=right_chip,
            width=width,
        )
        wire_ids = (
            member.item_ids
            if (working or is_waiting or (member.workgroup != "explorers" and member.item_ids))
            else ()
        )
        return (
            self.bake_team_member_card(
                member,
                x=x,
                y=y,
                width=width,
                color=color,
                muted=muted,
                working=working,
                eff_state=ex_state,
                top_line=top_line,
                status_text=ex_label,
                status_style=status_style,
                status_right=status_right,
            ),
            wire_ids,
        )

    def build_experimenter_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
    ) -> TeamPlacedCard:
        """Build a resource-leasing worker card showing logical shift, compute lease, and `#ID` runs."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        active_ids = member.item_ids
        working = live and eff_state in ("running", "queued")
        is_waiting = (
            live
            and not working
            and (eff_state == "waiting" or (member.monitoring_gpu and bool(active_ids)))
        )
        is_sleeping = live and not working and not is_waiting and eff_state == "sleeping"
        cleanup_alert = member.step == "cleanup_unconfirmed" and not completed
        color, muted, name_style, status_style = self._resolve_member_card_visual(
            eff_state,
            live=live,
            working=working,
            active_color=COLOR_SKY
            if (live and (working or member.leased_units or is_waiting))
            else None,
            is_sleeping=is_sleeping,
            ready_color=COLOR_GREEN,
            alert_override=cleanup_alert,
        )
        is_paused = eff_state == "paused" and not cleanup_alert
        probe_left = self._format_member_name_cell(
            member,
            name_style=name_style,
            width=width,
            right_width=0,
            muted=muted,
        )
        item_badge = " ".join(f"#{eid}" for eid in active_ids)
        units_str = ", ".join(member.leased_units)
        if units_str and cell_len(units_str) > 12:
            units_str = units_str[:11].rstrip("_-") + "…"
        accent_color = COLOR_AMBER if cleanup_alert else COLOR_SKY
        chip_color = "dim" if muted else (COLOR_SLATE if is_paused else accent_color)
        badge_color = "dim" if muted else (COLOR_SLATE if is_paused else f"bold {accent_color}")
        inner_budget = max(12, width - 4)
        right_chip = Text(no_wrap=True)
        units_on_top = bool(
            units_str
            and probe_left.cell_len
            + cell_len(units_str)
            + cell_len(item_badge)
            + (4 if item_badge else 2)
            <= inner_budget
        )
        if units_on_top:
            right_chip.append(units_str, style=chip_color)
        if right_chip.plain and item_badge:
            right_chip.append("  ", style="dim")
        if item_badge:
            right_chip.append(item_badge, style=badge_color)

        top_line = format_left_right_card_line(
            left=self._format_member_name_cell(
                member,
                name_style=name_style,
                width=width,
                right_width=right_chip.cell_len,
                muted=muted,
            ),
            right=right_chip,
            width=width,
        )
        exp_status = self.describe_member_activity(member, eff_state, completed=completed)
        status_right = (
            (
                self.app.tr("1 eval")
                if member.delivered_count == 1
                else self.app.tr("{count} evals").format(count=member.delivered_count)
            )
            if member.delivered_count > 0
            else ""
        )
        if units_str and not units_on_top:
            cand_status = f"{exp_status} ({units_str})"
            if (
                2 + cell_len(cand_status) + (cell_len(status_right) + 3 if status_right else 0)
                <= inner_budget
            ):
                exp_status = cand_status
        return self.bake_team_member_card(
            member,
            x=x,
            y=y,
            width=width,
            color=color,
            muted=muted,
            working=working,
            eff_state=eff_state,
            top_line=top_line,
            status_text=exp_status,
            status_style=status_style,
            status_right=status_right,
        )

    def _format_member_name_cell(
        self,
        member: AgentMemberSnapshot,
        *,
        name_style: str,
        width: int,
        right_width: int = 0,
        muted: bool = False,
    ) -> Text:
        """Render base seat name, shift badge (`第N棒`/`GN`), unit-labeled steps, and `@account` chip."""
        inner_w = max(8, width - 4)
        eff_right_w = (
            min(right_width, max(4, inner_w - max(8, inner_w // 2) - 1)) if right_width > 0 else 0
        )
        avail = inner_w if eff_right_w <= 0 else max(6, inner_w - eff_right_w - 1)
        base_name, shift_tag = self._resolve_logical_seat_parts(member)
        min_name_w = _min_member_name_budget(base_name)
        full_name_w = cell_len(base_name)
        shift_w = (1 + cell_len(shift_tag)) if shift_tag else 0
        show_shift = bool(shift_tag) and (avail - shift_w >= min_name_w)
        rem_after_shift = avail - (shift_w if show_shift else 0)

        steps_str = _format_team_member_steps_badge(
            member.tool_calls,
            language=self.app.language,
            max_cells=rem_after_shift - full_name_w - 1,
        )
        steps_w = (1 + cell_len(steps_str)) if steps_str else 0
        show_steps = bool(steps_str)
        rem_w = rem_after_shift - steps_w

        raw_acct = (
            member.account_label.strip()
            if (self._multi_account_active and member.account_label)
            else ""
        )
        shown_chip = ""
        if raw_acct:
            full_handle = format_compact_account_handle(
                raw_acct,
                max_cells=max(24, rem_w),
                peer_labels=self._account_peer_labels,
            )
            min_chip_budget = 6
            if full_handle and full_name_w + 1 + cell_len(full_handle) <= rem_w:
                shown_name = base_name
                shown_chip = full_handle
            elif full_name_w + 1 + min_chip_budget <= rem_w:
                shown_name = base_name
                shown_chip = format_compact_account_handle(
                    raw_acct,
                    max_cells=rem_w - full_name_w - 1,
                    peer_labels=self._account_peer_labels,
                )
            elif min_name_w + 1 + min_chip_budget <= rem_w:
                preferred_chip_w = min(
                    cell_len(full_handle) if full_handle else 10,
                    max(min_chip_budget, 9),
                )
                name_budget = max(min_name_w, rem_w - 1 - preferred_chip_w)
                shown_name = _truncate_member_name_preserving_seat(base_name, name_budget)
                shown_name_w = Text(shown_name, no_wrap=True).cell_len
                shown_chip = format_compact_account_handle(
                    raw_acct,
                    max_cells=rem_w - shown_name_w - 1,
                    peer_labels=self._account_peer_labels,
                )
            else:
                shown_name = _truncate_member_name_preserving_seat(base_name, rem_w)
        else:
            shown_name = _truncate_member_name_preserving_seat(base_name, rem_w)

        name_cell = Text(shown_name, style=name_style, no_wrap=True)
        if show_shift:
            extra_pad = (
                "  "
                if (
                    name_cell.cell_len
                    + 2
                    + cell_len(shift_tag)
                    + steps_w
                    + (1 + cell_len(shown_chip) if shown_chip else 0)
                    <= avail
                )
                else " "
            )
            name_cell.append(f"{extra_pad}{shift_tag}", style="dim")
        if show_steps:
            name_cell.append(f" {steps_str}", style="dim")
        if shown_chip:
            acct_style = "dim" if muted else COLOR_SKY
            name_cell.append(f" {shown_chip}", style=acct_style)
        return name_cell

    def paint_pending_slots_box(self, x: int, y: int, width: int, count: int) -> None:
        """Render a compact 3-row dashed card for pending explorer pool slots."""
        title = self.app.tr("Pending explorers (×{count})").format(count=count)
        sub = self.app.tr("Starts once baseline #0 is registered")
        lbl_t = Text(f"┄ {title} ", no_wrap=True)
        inner_top_w = max(0, width - 2)
        if lbl_t.cell_len > inner_top_w:
            lbl_t.truncate(inner_top_w, overflow="ellipsis")
        fill = max(0, inner_top_w - lbl_t.cell_len)
        top = Text("╭" + lbl_t.plain + ("┄" * fill) + "╮", style="dim", no_wrap=True)
        mid = Text.assemble(
            ("┆", "dim"),
            padded_card_line(Text(f"◌ {sub}", style="dim", no_wrap=True), width),
            ("┆", "dim"),
        )
        bot = Text("╰" + "┄" * (width - 2) + "╯", style="dim", no_wrap=True)
        for idx, line in enumerate((top, mid, bot)):
            self.box_lines[x, y + idx] = (width, line)

    def place_card(self, card: TeamPlacedCard) -> None:
        """Register `card` and rasterize its pre-baked lines into `self.box_lines`."""
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        region = Region(card.x, card.y, card.width, card.height)
        if card.member is not None:
            self.member_regions[region] = card.member
        elif card.context_card is not None:
            self.context_regions[region] = card.context_card
        self.paint_card(card)

    async def on_click(self, event: events.Click) -> None:
        """Focus the clicked member's terminal pane or dispatch a clicked `TeamContextCard`."""
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        point = Offset(
            event.x + int(self.scroll_offset.x),
            event.y + int(self.scroll_offset.y) - self.vertical_pad_offset(),
        )
        for region, member in self.member_regions.items():
            if region.contains_point(point):
                fallback_item = member.item_ids[0] if member.item_ids else ""
                await self.app.action_activate_team_member(
                    member.workgroup,
                    member.agent,
                    fallback_item,
                    member.subworkflow_name,
                    member.prior_agents,
                )
                return
        for region, ctx_card in self.context_regions.items():
            if region.contains_point(point) and ctx_card.click_action:
                await self.app.activate_team_context_action(ctx_card.click_action)
                return

    def paint_card(self, card: TeamPlacedCard) -> None:
        """Write `card`'s O(1) pre-baked lines for `self.anim_tick` into `self.box_lines`."""
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(card.baked.frame(tick)):
            self.box_lines[card.x, card.y + offset] = (card.width, line)

    def describe_member_activity(
        self,
        member: AgentMemberSnapshot,
        eff_state: str,
        *,
        queued_ids: tuple[str, ...] = (),
        completed: bool = False,
    ) -> str:
        """Translate `(role, eff_state, step, slot_stage, item_ids)` into a concise status label."""
        step = member.step or ""
        active_ids = member.item_ids
        item_tag = ", ".join(f"#{eid}" for eid in active_ids) if active_ids else ""
        if eff_state == "running":
            study_label = (
                self.app.tr("Preparing cluster & runbook…")
                if member.workgroup == "experimenters"
                else (
                    self.app.tr("Auditing codebase & eval rules…")
                    if member.workgroup == "watchdogs"
                    else self.app.tr("Studying framework…")
                )
            )
            implement_label = (
                self.app.tr("Implementing {item}…").format(item=item_tag)
                if item_tag
                else self.app.tr("Implementing…")
            )
            blind_check_label = (
                self.app.tr("Auditing {item} publication…").format(item=item_tag)
                if item_tag
                else self.app.tr("Auditing publication batch…")
            )
            step_map = {
                "parse_task": self.app.tr("Parsing task…"),
                "handle_team_inbox": self.app.tr("Handling escalation…"),
                "resume_guidance": self.app.tr("Confirming resume plan…"),
                "study_framework": study_label,
                "study_primary": study_label,
                "study_environment": study_label,
                "prepare_baseline": self.app.tr("Preparing #0 baseline…"),
                "bootstrap_baseline": self.app.tr("Preparing #0 baseline…"),
                "check_reference_adoption": self.app.tr("Reviewing reference adoption…"),
                "adopt_reference": self.app.tr("Reviewing reference adoption…"),
                "select_direction": self.app.tr("Selecting direction…"),
                "scope_and_design": self.app.tr("Scoping design…"),
                "exploration": implement_label,
                "implement_and_probe": implement_label,
                "implement_slice_and_verify": implement_label,
                "run_experiment": (
                    self.app.tr("Running {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Running experiment…")
                ),
                "check_experiments": (
                    self.app.tr("Running {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Checking running experiments…")
                ),
                "conclude_exploration": (
                    self.app.tr("Concluding {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Analyzing results…")
                ),
                "settle_turn": (
                    self.app.tr("Concluding {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Analyzing results…")
                ),
                "check_publication": blind_check_label,
                "check_knowledge": self.app.tr("Verifying knowledge cards…"),
                "blind_check": blind_check_label,
                "pass1_blind_technical_review": blind_check_label,
                "pass2_craft_and_verdict": blind_check_label,
                "curate_batch": self.app.tr("Curating knowledge…"),
                "curate_knowledge": self.app.tr("Curating knowledge…"),
                "distill_reference": self.app.tr("Distilling reference knowledge…"),
                "survey_and_screen": self.app.tr("Surveying primary sources…"),
                "author_knowledge": self.app.tr("Authoring knowledge cards…"),
                "watchdog_review": (
                    self.app.tr("Inspecting target session…")
                    if self.snapshot.context_cards
                    else self.app.tr("Cross-branch review…")
                ),
                "check_workflow": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing workflow…")
                ),
                "rsi_checker_pass1": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing workflow…")
                ),
                "rsi_checker_pass2": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing workflow…")
                ),
                "review_workflow": self.app.tr("Cross-branch review…"),
                "diagnose_inner": self.app.tr("Diagnosing inner run…"),
                "evolve_or_observe": (
                    self.app.tr("Supervising {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Evolving workflow…")
                ),
                "supervise_workflow": (
                    self.app.tr("Supervising {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Supervising inner run…")
                ),
            }
            label = step_map.get(step) or (
                humanize_custom_step(step, item_tag) if step else self.app.tr("Running…")
            )
            if member.active_subagents > 0:
                sub_note = (
                    self.app.tr("sub {active}/{limit}").format(
                        active=member.active_subagents,
                        limit=member.max_subagents,
                    )
                    if member.max_subagents is not None and member.max_subagents > 0
                    else self.app.tr("sub {active}").format(active=member.active_subagents)
                )
                return f"{label} ({sub_note})"
            return label

        if member.step == "cleanup_unconfirmed" and not completed:
            return self.app.tr("Experiment cleanup unconfirmed")
        if eff_state == "auth_required":
            if member.workgroup == "global" and self.snapshot.auth_required_harnesses:
                return self.app.tr("Sign in required ({harnesses})").format(
                    harnesses=", ".join(self.snapshot.auth_required_harnesses)
                )
            return self.app.tr("Sign in required")

        if eff_state == "quota_exhausted":
            return self.app.tr("Awaiting quota")

        if eff_state not in PAUSED_PANE_STATES:
            if member.slot_stage == "await_closeout":
                if item_tag:
                    return self.app.tr("Waiting on {item} closeout").format(item=item_tag)
                return self.app.tr("Awaiting closeout")
            if member.slot_stage == "await_experiment" and item_tag:
                if member.item_id in queued_ids:
                    return self.app.tr("{item} queued for experiment").format(item=item_tag)
                if member.item_id is not None and self._item_awaiting_conclusion(member.item_id):
                    return self.app.tr("{item} awaiting conclusion").format(item=item_tag)
                return self.app.tr("Waiting on {item} experiment").format(item=item_tag)
            if (member.slot_stage == "blind_check" or member.step == "blind_check") and item_tag:
                checker_active = member.item_id is not None and any(
                    (m.workgroup == "checkers" or m.role == "Checker")
                    and m.state == "running"
                    and member.item_id in m.item_ids
                    for m in self.snapshot.members
                )
                if checker_active:
                    return self.app.tr("Waiting on {item} review").format(item=item_tag)
                return self.app.tr("{item} queued for review").format(item=item_tag)
            if (
                member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters"
            ) and item_tag:
                return self.app.tr("Monitoring {item}").format(item=item_tag)
            if (
                member.workgroup == "supervisors"
                or member.role == "Supervisor"
                or member.slot_stage == "sleep_monitor_inner"
            ) and eff_state in ("waiting", "sleeping"):
                if item_tag:
                    return self.app.tr("Monitoring {item} inner run").format(item=item_tag)
                return self.app.tr("Monitoring inner run")
            if (
                member.slot_stage == "await_instruction"
                or (
                    (member.workgroup == "maintainers" or member.role == "Maintainer")
                    and eff_state == "sleeping"
                )
            ) and eff_state in ("waiting", "sleeping"):
                if item_tag:
                    return self.app.tr("{item} awaiting instruction").format(item=item_tag)
                return self.app.tr("Awaiting instruction")
            if eff_state in ("waiting", "queued", "sleeping"):
                if item_tag and member.item_id is not None:
                    if self._item_awaiting_conclusion(member.item_id):
                        return self.app.tr("{item} awaiting conclusion").format(item=item_tag)
                    bound_it = self.app.effective_items_by_id.get(member.item_id)
                    if bound_it is not None:
                        if bound_it.status in ("queued_for_experiment", "experimenting"):
                            return self.app.tr("Awaiting {item} eval").format(item=item_tag)
                        if bound_it.status == "pending_confirmation":
                            return self.app.tr("Awaiting {item} review").format(item=item_tag)
                    if (
                        eff_state == "queued"
                        or member.workgroup == "explorers"
                        or member.role == "Explorer"
                    ):
                        return self.app.tr("{item} awaiting slot").format(item=item_tag)
                if member.workgroup == "experimenters" or member.role == "Experimenter":
                    if queued_ids:
                        first_q = next(iter(queued_ids))
                        return self.app.tr("Awaiting {item} eval").format(item=f"#{first_q}")
                    return self.app.tr("Awaiting experiment queue")
                if member.workgroup == "checkers" or member.role == "Checker":
                    ck_q = next(
                        (qs for wg, qs in self.snapshot.pool_queues if wg == "checkers"),
                        (),
                    )
                    if ck_q:
                        first_ck = str(ck_q[0]).strip()
                        tag_ck = first_ck if first_ck.startswith("#") else f"#{first_ck}"
                        return self.app.tr("Awaiting {item} review").format(item=tag_ck)
                    return self.app.tr("Awaiting review queue")
                if member.workgroup == "watchdogs" or member.role == "Watchdog":
                    return self.app.tr("Oversight standby")
                if member.workgroup == "knowledge" or member.role == "Knowledge":
                    return self.app.tr("Awaiting curation batch")
                if eff_state != "sleeping":
                    return self.app.tr("Awaiting slot")

        if eff_state == "retired" and completed:
            return self.app.tr("Finished")
        state_labels = {
            "ready": "Ready",
            "queued": "Awaiting slot",
            "auth_required": "Sign in required",
            "quota_exhausted": "Awaiting quota",
            "waiting": "Awaiting slot",
            "sleeping": "Idle",
            "pausing": "Pausing",
            "paused": "Paused",
            "retired": "Retired",
            "completed": "Completed",
            "failed": "Failed",
        }
        return self.app.tr(state_labels.get(eff_state, eff_state.capitalize()))

    def _item_awaiting_conclusion(self, item_id: str) -> bool:
        """Return `True` when `item_id` finished evaluation and awaits authoring conclusion."""
        if item_id in self.snapshot.pending_conclusion_ids:
            return True
        bound_item = self.app.effective_items_by_id.get(item_id)
        return bool(
            bound_item is not None
            and bound_item.status in ("exploring", "approved")
            and not bound_item.branch_stop_reason
            and has_current_round_evaluation(bound_item)
        )

    def vertical_pad_offset(self) -> int:
        """Keep top header anchored cleanly with a 0 or centered offset on tall viewports."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height + 1 and self.canvas_height > 0:
            return min(1, (view_h - self.canvas_height) // 2)
        return 0

    def resolve_wire_cell(self, x: int, y: int) -> tuple[str, str | None]:
        """Return `(glyph, style)` for team bus wire, `#ID` tag, or oversight tick cell `(x, y)`."""
        if (lbl_entry := self.wire_label_cells.get((x, y))) is not None:
            return lbl_entry
        if (x, y) in self.arrows_right:
            return ARROWHEAD, f"bold {COLOR_SKY}"
        h_mask = self.edge_h_cells.get((x, y), 0)
        v_mask = self.edge_v_cells.get((x, y), 0)
        if h_mask == (LINE_LEFT | LINE_RIGHT) and v_mask == (LINE_UP | LINE_DOWN):
            return BRIDGE_CROSS_GLYPH, COLOR_SKY
        if mask := (h_mask | v_mask):
            return BOX_LINE_GLYPHS.get(mask, " "), COLOR_SKY
        if (tick_entry := self.oversight_tick_cells.get((x, y))) is not None:
            return tick_entry
        return " ", None

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across zone headers, boxes, and live `#ID` wires."""
        if y == _TEAM_PAD_Y and self.header_row is not None:
            hdr = self.header_row.copy()
            hdr.truncate(self.canvas_width, overflow="ellipsis", pad=True)
            return hdr
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.box_lines,
            self.resolve_wire_cell,
        )


class CoordinatorRefreshModal(ModalScreen[bool]):
    """Lightweight user-confirmation dialog for in-place lossless `Coordinator` session refresh."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
        Binding("enter,r", "confirm", show=False),
    ]

    CSS = """
    CoordinatorRefreshModal {
        align: center middle;
        background: $background 78%;
        #coord-refresh-dialog {
            width: 72;
            max-width: 94%;
            height: auto;
            background: $background;
            color: $text;
            border: round #c27803;
            padding: 1 2;
        }
        #coord-refresh-title {
            text-style: bold;
            margin-bottom: 1;
        }
        #coord-refresh-body {
            margin-bottom: 1;
        }
        #coord-refresh-actions {
            height: 1;
            align-horizontal: right;
        }
        #coord-refresh-actions > Button {
            height: 1;
            min-height: 1;
            width: auto;
            min-width: 0;
            margin-left: 1;
            padding: 0;
            border: none !important;
            tint: transparent;
            text-style: bold;
        }
        #coord-refresh-confirm {
            padding: 0 1;
            background: #2563eb !important;
            color: #ffffff !important;
        }
        #coord-refresh-confirm:hover, #coord-refresh-confirm:focus {
            background: #1d4ed8 !important;
            color: #ffffff !important;
        }
        #coord-refresh-cancel {
            background: $background !important;
            color: $text-muted !important;
        }
        #coord-refresh-cancel:hover, #coord-refresh-cancel:focus {
            background: $background !important;
            color: $text !important;
        }
    }
    """

    def __init__(
        self,
        *,
        title_text: str,
        body_text: str,
        confirm_label: str,
        cancel_label: str,
    ) -> None:
        """Bind localized dialog strings for operator confirmation."""
        super().__init__()
        self.title_text = title_text
        self.body_text = body_text
        self.confirm_label = confirm_label
        self.cancel_label = cancel_label

    def compose(self) -> ComposeResult:
        """Compose title, Class-1 carry-over explanation, and Confirm / Cancel buttons."""
        cancel_clean = self.cancel_label.strip()
        if not (cancel_clean.startswith("[") and cancel_clean.endswith("]")):
            cancel_clean = f"[{cancel_clean}]"
        with Vertical(id="coord-refresh-dialog"):
            yield Static(self.title_text, id="coord-refresh-title")
            yield Static(self.body_text, id="coord-refresh-body")
            with Horizontal(id="coord-refresh-actions"):
                yield Button(Text(cancel_clean), id="coord-refresh-cancel")
                yield Button(Text(self.confirm_label.strip()), id="coord-refresh-confirm")

    @on(Button.Pressed, "#coord-refresh-confirm")
    def action_confirm(self) -> None:
        """Confirm lossless in-place Coordinator rotation."""
        self.dismiss(True)

    @on(Button.Pressed, "#coord-refresh-cancel")
    def action_cancel(self) -> None:
        """Cancel Coordinator rotation without touching the live terminal pane."""
        self.dismiss(False)


def _format_team_member_steps_badge(
    tool_calls: int,
    *,
    language: str,
    max_cells: int,
) -> str:
    """Format a non-zero team-card step badge with units (`63 步` / `63 steps`) when width permits."""
    steps = max(0, int(tool_calls))
    if steps <= 0 or max_cells <= 0:
        return ""
    candidates = (
        (f"{steps} 步", f"{steps}步")
        if language == "zh"
        else (("1 step",) if steps == 1 else (f"{steps} steps",))
    )
    for cand in candidates:
        if cell_len(cand) <= max_cells:
            return cand
    return ""


def _min_member_name_budget(agent_name: str) -> int:
    """Return the minimum cell width required to keep `agent_name`'s seat suffix readable."""
    head, _, _ = parse_member_seat_and_generation(agent_name)
    if agent_name.startswith(f"{head}-") and len(head) < len(agent_name):
        tail = agent_name[len(head) :]
        first_head_w = max(1, Text(head[:1], no_wrap=True).cell_len)
        return Text(tail, no_wrap=True).cell_len + first_head_w + 1
    return 4


def _truncate_member_name_preserving_seat(agent_name: str, max_width: int) -> str:
    """Shorten a numbered seat label (`experimenter-1-10` -> `ex…-1-10`) keeping its seat suffix."""
    full_text = Text(agent_name, no_wrap=True)
    if full_text.cell_len <= max_width:
        return agent_name
    head, _, _ = parse_member_seat_and_generation(agent_name)
    if agent_name.startswith(f"{head}-") and len(head) < len(agent_name):
        tail = agent_name[len(head) :]
        tail_w = Text(tail, no_wrap=True).cell_len
        if max_width >= tail_w + 2:
            head_text = Text(head, no_wrap=True)
            head_text.truncate(max_width - tail_w, overflow="ellipsis")
            if head_text.plain and head_text.plain != "…":
                return f"{head_text.plain}{tail}"
    full_text.truncate(max_width, overflow="ellipsis")
    return full_text.plain


def _collect_snapshot_account_peer_labels(snapshot: AgentTeamSnapshot) -> tuple[str, ...]:
    """Collect all distinct account labels across enabled OAuth pools, pins, and team seats."""
    labels: list[str] = []
    seen: set[str] = set()
    for pool in snapshot.oauth_pools:
        id_to_lbl: dict[str, str] = {}
        for pid, lbl in pool.enabled_profiles:
            clean = str(lbl or "").strip()
            if pid and clean:
                id_to_lbl[str(pid).strip()] = clean
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                labels.append(clean)
        for _, assigned_pid in pool.assignments:
            cand = id_to_lbl.get(str(assigned_pid or "").strip()) or str(assigned_pid or "").strip()
            if cand and cand.lower() not in seen:
                seen.add(cand.lower())
                labels.append(cand)
    for member in snapshot.members:
        clean = str(member.account_label or "").strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            labels.append(clean)
    return tuple(labels)
