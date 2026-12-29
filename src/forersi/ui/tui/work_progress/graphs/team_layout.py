# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure team topology layout, responsive column sizing, `#ID` affinity ordering, and wire routing.

Computes deterministic, widget-free 2D geometry (`TeamCanvasLayout`) and semantic orthogonal bus
wires (`TeamWireGrid`) directly from `AgentTeamSnapshot` with zero Textual, Rich, or i18n
dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.pane_state import resolve_inactive_member_state
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.ui.tui.work_progress.graphs.canvas_geometry import (
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    NARROW_VIEWPORT_THRESHOLD,
    char_cell_width,
    display_cell_width,
    node_midpoint,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import TeamContextCard
    from forersi.ui.tui.work_progress.session.team_snapshot import (
        AgentMemberSnapshot,
        AgentTeamSnapshot,
    )

__all__ = [
    "TEAM_CARD_HEIGHT",
    "TEAM_PAD_Y",
    "PendingSlotsBox",
    "TeamCanvasLayout",
    "TeamCardSlot",
    "TeamContextSlot",
    "TeamHeaderSlot",
    "TeamMemberActivityFlags",
    "TeamMemberSlot",
    "TeamWireGrid",
    "WireCellKind",
    "classify_team_width_bucket",
    "compute_team_layout",
    "layout_pool_columns",
    "order_stage_columns_by_affinity",
    "partition_team_workgroups",
    "route_bus_wire",
]

TEAM_PAD_Y = 0
TEAM_CARD_HEIGHT = 4
_TEAM_PAD_X = 2
_TEAM_HEADER_ROWS = 1
_PENDING_BOX_HEIGHT = 3
_TEAM_ROW_GAP = 1

type HeaderKind = Literal["title", "pool"]
type MemberSlotKind = Literal["control", "experimenter", "worker"]
type WireCellKind = Literal["label", "arrow", "wire", "oversight_tick"]


@dataclass(frozen=True, slots=True)
class TeamMemberActivityFlags:
    """Normalized display state flags shared by layout wire tracking and card rendering."""

    eff_state: str
    working: bool
    is_waiting: bool
    is_sleeping: bool
    is_queued: bool = False
    entry_live: bool = False


@dataclass(frozen=True, slots=True)
class TeamHeaderSlot:
    """Positioned 1-row column or stacked-section header specification."""

    x: int
    y: int
    width: int
    kind: HeaderKind
    workgroup: str = ""
    title_key: str = ""
    members: tuple[AgentMemberSnapshot, ...] = ()
    busy_count: int = 0
    explorer_slots: tuple[int, int | str] | None = None
    ready_conclusion_ids: tuple[str, ...] = ()
    queued_tokens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TeamContextSlot:
    """Positioned sidecar upstream/downstream `TeamContextCard` slot."""

    x: int
    y: int
    width: int
    card: TeamContextCard


@dataclass(frozen=True, slots=True)
class TeamMemberSlot:
    """Positioned team member card slot carrying its non-null member and activity flags."""

    x: int
    y: int
    width: int
    kind: MemberSlotKind
    member: AgentMemberSnapshot
    flags: TeamMemberActivityFlags
    in_aux_pool: bool = False
    review_count: int = 0


type TeamCardSlot = TeamMemberSlot | TeamContextSlot


@dataclass(frozen=True, slots=True)
class PendingSlotsBox:
    """Positioned 3-row dashed placeholder box for unstarted explorer pool slots."""

    x: int
    y: int
    width: int
    count: int


@dataclass(frozen=True, slots=True)
class TeamWireGrid:
    """Immutable rasterized orthogonal wire, arrowhead, `#ID` label, and oversight tick grid."""

    h_cells: Mapping[tuple[int, int], int] = field(default_factory=dict)
    v_cells: Mapping[tuple[int, int], int] = field(default_factory=dict)
    arrows_right: frozenset[tuple[int, int]] = frozenset()
    wire_labels: Mapping[tuple[int, int], str] = field(default_factory=dict)
    oversight_ticks: Mapping[tuple[int, int], str] = field(default_factory=dict)

    @property
    def max_y(self) -> int:
        """Return one past the lowest row touched by any routed horizontal or vertical wire."""
        return max((*(y + 1 for _, y in self.h_cells), *(y + 1 for _, y in self.v_cells)), default=0)

    def resolve_cell(self, x: int, y: int) -> tuple[str, WireCellKind | None]:
        """Return `(glyph, kind)` for wire cell `(x, y)` with label > arrow > wire > tick priority."""
        if (label_char := self.wire_labels.get((x, y))) is not None:
            return label_char, "label"
        if (x, y) in self.arrows_right:
            return ARROWHEAD, "arrow"
        h_mask = self.h_cells.get((x, y), 0)
        v_mask = self.v_cells.get((x, y), 0)
        if h_mask == (LINE_LEFT | LINE_RIGHT) and v_mask == (LINE_UP | LINE_DOWN):
            return BRIDGE_CROSS_GLYPH, "wire"
        if mask := (h_mask | v_mask):
            return BOX_LINE_GLYPHS.get(mask, " "), "wire"
        if (tick_glyph := self.oversight_ticks.get((x, y))) is not None:
            return tick_glyph, "oversight_tick"
        return " ", None


@dataclass(frozen=True, slots=True)
class TeamCanvasLayout:
    """Complete widget-free 2D team topology layout ready for O(1) card baking and row rendering."""

    width: int = 0
    height: int = 0
    pad_x: int = _TEAM_PAD_X
    top_headers: tuple[TeamHeaderSlot, ...] = ()
    inline_headers: tuple[TeamHeaderSlot, ...] = ()
    card_slots: tuple[TeamCardSlot, ...] = ()
    pending_box: PendingSlotsBox | None = None
    wires: TeamWireGrid = field(default_factory=TeamWireGrid)


@dataclass(frozen=True, slots=True)
class _TeamColumnSpec:
    """Geometry and content specification for one logical team column."""

    kind: Literal["control", "stage", "context"]
    key: str
    width: int
    members: tuple[AgentMemberSnapshot, ...] = ()
    aux_groups: tuple[tuple[str, list[AgentMemberSnapshot]], ...] = ()
    context_cards: tuple[TeamContextCard, ...] = ()


@dataclass(slots=True)
class _ColumnWireAnchors:
    """Per-column vertical midpoint indexes collected during placement for wire routing."""

    x: int
    bottom_y: int
    mids: list[int]
    active_mids: list[int]
    mid_by_agent: dict[str, int]
    mid_by_item: dict[str, list[int]]


def classify_team_width_bucket(view_width: int) -> int:
    """Classify `view_width` into responsive layout tiers (`0`: narrow, `1`: compact, `2`: medium, `3`: wide)."""
    if 0 < view_width < NARROW_VIEWPORT_THRESHOLD:
        return 0
    if 0 < view_width < 148:
        return 1
    if 0 < view_width < 176:
        return 2
    return 3


def compute_team_layout(
    snapshot: AgentTeamSnapshot,
    *,
    view_width: int,
    live: bool,
    completed: bool = False,
    standby_live: bool = False,
    concluding_item_ids: frozenset[str] = frozenset(),
) -> TeamCanvasLayout:
    """Compute responsive multi-column or narrow-stacked team card placement and orthogonal wires.

    Called by `AgentTeamGraph.show_team` on snapshot refresh or viewport resize.

    Layout pipeline:
        partition_team_workgroups --> layout_pool_columns --> order_stage_columns_by_affinity
          --> _plan_column_specs (narrow 1-col stack or responsive 4-col squeezed columns)
          --> unified column placement loop (headers, cards, pending box, wire anchors)
          +-- multi-column --> _route_team_wires (oversight ticks, adjacent & 2-hop pass-through)
          +-> measure exact (canvas_width, canvas_height)
    """
    width_bucket = classify_team_width_bucket(view_width)
    is_narrow = width_bucket == 0
    if (
        not snapshot.members
        and not snapshot.context_cards
        and snapshot.pending_explorer_slots <= 0
    ):
        return TeamCanvasLayout()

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
    pool_queues_map = _merge_pool_queues(snapshot)
    reports_by_agent = dict(snapshot.reports_by_agent)

    columns, pad_x, ctrl_gap, bus_w = _plan_column_specs(
        global_members=global_members,
        col0_aux_groups=col0_aux_groups,
        stage_columns=stage_columns,
        upstream_ctx=upstream_ctx,
        downstream_ctx=downstream_ctx,
        view_width=view_width,
        width_bucket=width_bucket,
    )

    cards_top_y = TEAM_PAD_Y + _TEAM_HEADER_ROWS
    cur_x = pad_x
    stacked_y = TEAM_PAD_Y
    top_headers: list[TeamHeaderSlot] = []
    inline_headers: list[TeamHeaderSlot] = []
    card_slots: list[TeamCardSlot] = []
    pending_box: PendingSlotsBox | None = None
    col_anchors: list[_ColumnWireAnchors] = []
    aux_oversight_mids: list[int] = []

    for col_idx, spec in enumerate(columns):
        if is_narrow:
            col_x = pad_x
            col_y = stacked_y
        else:
            if col_idx > 0:
                prev_spec = columns[col_idx - 1]
                cur_x += prev_spec.width + (ctrl_gap if prev_spec.kind == "control" else bus_w)
            col_x = cur_x
            col_y = cards_top_y

        mids: list[int] = []
        active_mids: list[int] = []
        mid_by_agent: dict[str, int] = {}
        mid_by_item: dict[str, list[int]] = {}

        if spec.kind == "control":
            hdr = TeamHeaderSlot(
                x=col_x,
                y=col_y if is_narrow else TEAM_PAD_Y,
                width=spec.width,
                kind="title",
                title_key=spec.key,
            )
            (inline_headers if is_narrow else top_headers).append(hdr)
            if is_narrow:
                col_y += 1

            for entry_member in spec.members:
                flags = _classify_member_activity_flags(
                    entry_member,
                    kind="control",
                    live=live,
                    completed=completed,
                    standby_live=standby_live,
                )
                card_slots.append(
                    TeamMemberSlot(
                        x=col_x,
                        y=col_y,
                        width=spec.width,
                        kind="control",
                        member=entry_member,
                        flags=flags,
                        review_count=reports_by_agent.get(entry_member.agent, 0),
                    )
                )
                mids.append(node_midpoint(col_y, TEAM_CARD_HEIGHT))
                col_y += TEAM_CARD_HEIGHT + _TEAM_ROW_GAP

            for aux_wg, aux_members in spec.aux_groups:
                inline_headers.append(
                    TeamHeaderSlot(
                        x=col_x,
                        y=col_y,
                        width=spec.width,
                        kind="pool",
                        workgroup=aux_wg,
                        members=tuple(aux_members),
                        busy_count=_count_working_members(aux_members, live=live, completed=completed),
                        queued_tokens=pool_queues_map.get(aux_wg, ()) if live else (),
                    )
                )
                col_y += 1
                fallback_rev = (
                    snapshot.watchdog_review_count
                    if (aux_wg == "watchdogs" and len(aux_members) == 1)
                    else 0
                )
                for aux_member in aux_members:
                    flags = _classify_member_activity_flags(
                        aux_member,
                        kind="control",
                        live=live,
                        completed=completed,
                        in_aux_pool=True,
                    )
                    card_slots.append(
                        TeamMemberSlot(
                            x=col_x,
                            y=col_y,
                            width=spec.width,
                            kind="control",
                            member=aux_member,
                            flags=flags,
                            in_aux_pool=True,
                            review_count=reports_by_agent.get(aux_member.agent, fallback_rev),
                        )
                    )
                    aux_mid = node_midpoint(col_y, TEAM_CARD_HEIGHT)
                    mids.append(aux_mid)
                    aux_oversight_mids.append(aux_mid)
                    col_y += TEAM_CARD_HEIGHT + _TEAM_ROW_GAP

        elif spec.kind == "context":
            hdr = TeamHeaderSlot(
                x=col_x,
                y=col_y if is_narrow else TEAM_PAD_Y,
                width=spec.width,
                kind="title",
                title_key=spec.key,
            )
            (inline_headers if is_narrow else top_headers).append(hdr)
            if is_narrow:
                col_y += 1
            for ctx_card in spec.context_cards:
                card_slots.append(TeamContextSlot(x=col_x, y=col_y, width=spec.width, card=ctx_card))
                mid_y = node_midpoint(col_y, TEAM_CARD_HEIGHT)
                mids.append(mid_y)
                if ctx_card.working or ctx_card.item_ids:
                    active_mids.append(mid_y)
                for cid in ctx_card.item_ids:
                    mid_by_item.setdefault(cid, []).append(mid_y)
                col_y += TEAM_CARD_HEIGHT + _TEAM_ROW_GAP

        else:
            col_hdr = TeamHeaderSlot(
                x=col_x,
                y=col_y if is_narrow else TEAM_PAD_Y,
                width=spec.width,
                kind="pool",
                workgroup=spec.key,
                members=spec.members,
                busy_count=_count_working_members(spec.members, live=live, completed=completed),
                explorer_slots=snapshot.explorer_slots if spec.key == "explorers" else None,
                ready_conclusion_ids=(
                    snapshot.pending_conclusion_ids if (live and spec.key == "explorers") else ()
                ),
                queued_tokens=pool_queues_map.get(spec.key, ()) if live else (),
            )
            (inline_headers if is_narrow else top_headers).append(col_hdr)
            if is_narrow:
                col_y += 1

            for member in spec.members:
                is_exp = _is_resource_stage_member(member)
                flags = _classify_member_activity_flags(
                    member,
                    kind="experimenter" if is_exp else "worker",
                    live=live,
                    completed=completed,
                    queued_ids=snapshot.queued_experiment_ids,
                    concluding_item_ids=concluding_item_ids,
                )
                tracked_ids = (
                    member.item_ids
                    if (
                        is_exp
                        or flags.working
                        or flags.is_waiting
                        or (member.workgroup != "explorers" and bool(member.item_ids))
                    )
                    else ()
                )
                card_slots.append(
                    TeamMemberSlot(
                        x=col_x,
                        y=col_y,
                        width=spec.width,
                        kind="experimenter" if is_exp else "worker",
                        member=member,
                        flags=flags,
                        review_count=reports_by_agent.get(member.agent, 0),
                    )
                )
                mid_y = node_midpoint(col_y, TEAM_CARD_HEIGHT)
                mids.append(mid_y)
                if flags.working or tracked_ids:
                    active_mids.append(mid_y)
                if not tracked_ids:
                    mid_by_agent[member.agent] = mid_y
                    for prior_ag in member.prior_agents:
                        mid_by_agent.setdefault(prior_ag, mid_y)
                for tid in tracked_ids:
                    mid_by_item.setdefault(tid, []).append(mid_y)
                col_y += TEAM_CARD_HEIGHT + _TEAM_ROW_GAP

            if not is_narrow and live and mids:
                for q_tok in pool_queues_map.get(spec.key, ()):
                    bare_qid = str(q_tok).lstrip("#").strip()
                    if bare_qid and bare_qid.isdecimal() and bare_qid not in mid_by_item:
                        mid_by_item[bare_qid] = [mids[0]]

            if spec.key == "explorers" and live and snapshot.pending_explorer_slots > 0:
                pending_box = PendingSlotsBox(
                    x=col_x,
                    y=col_y,
                    width=spec.width,
                    count=snapshot.pending_explorer_slots,
                )
                col_y += _PENDING_BOX_HEIGHT + _TEAM_ROW_GAP

        if is_narrow:
            stacked_y = col_y
        else:
            col_anchors.append(
                _ColumnWireAnchors(
                    x=col_x,
                    bottom_y=max(cards_top_y, col_y - _TEAM_ROW_GAP),
                    mids=mids,
                    active_mids=active_mids,
                    mid_by_agent=mid_by_agent,
                    mid_by_item=mid_by_item,
                )
            )

    wires = (
        TeamWireGrid()
        if is_narrow
        else _route_team_wires(
            columns=columns,
            col_anchors=col_anchors,
            aux_oversight_mids=aux_oversight_mids,
            cards_top_y=cards_top_y,
            bus_w=bus_w,
            snapshot=snapshot,
            live=live,
        )
    )
    width, height = _measure_layout_bounds(
        top_headers=top_headers,
        inline_headers=inline_headers,
        card_slots=card_slots,
        pending_box=pending_box,
        wires=wires,
        pad_x=pad_x,
    )
    return TeamCanvasLayout(
        width=width,
        height=height,
        pad_x=pad_x,
        top_headers=tuple(top_headers),
        inline_headers=tuple(inline_headers),
        card_slots=tuple(card_slots),
        pending_box=pending_box,
        wires=wires,
    )


def partition_team_workgroups(
    members: Sequence[AgentMemberSnapshot],
    *,
    include_pending_explorers: bool,
) -> tuple[list[AgentMemberSnapshot], list[tuple[str, list[AgentMemberSnapshot]]]]:
    """Group `members` into `global` entry members and ordered non-global workgroup pools."""
    global_members = sorted(
        (m for m in members if m.workgroup == "global"),
        key=lambda m: _member_number_key(m.agent),
    )
    grouped: dict[str, list[AgentMemberSnapshot]] = {}
    for member in members:
        if member.workgroup == "global":
            continue
        grouped.setdefault(member.workgroup, []).append(member)

    if not grouped and not include_pending_explorers and len({m.role for m in global_members}) > 1:
        entry_role = global_members[0].role
        kept_global = [m for m in global_members if m.role == entry_role]
        for member in global_members:
            if member.role != entry_role:
                role_low = member.role.lower()
                wg_key = "knowledge" if role_low == "knowledge" else f"{role_low}s"
                grouped.setdefault(wg_key, []).append(member)
        global_members = kept_global

    if include_pending_explorers and "explorers" not in grouped:
        grouped["explorers"] = []

    non_global_groups = [
        (wg, sorted(wg_members, key=lambda m: _member_number_key(m.agent)))
        for wg, wg_members in grouped.items()
    ]
    return global_members, non_global_groups


def layout_pool_columns(
    non_global_groups: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    *,
    control_pools: frozenset[str],
    active_links: Sequence[tuple[str, str]],
) -> tuple[
    list[tuple[str, list[AgentMemberSnapshot]]],
    list[tuple[str, list[AgentMemberSnapshot]]],
]:
    """Partition workgroups into Column 0 oversight sub-pools and `1..M` horizontal stage columns.

    `watchdogs` and `knowledge` sit in Column 0 (`Control & oversight`) alongside `Coordinator`,
    while `checkers` renders as the right-hand verification stage column (`explorers ->
    experimenters -> checkers`) whenever upstream authoring/experiment stages are present so
    cross-pool blind-review `#ID` handoffs draw clean left-to-right wires.
    """
    if not non_global_groups:
        return [], []

    group_names = {wg for wg, _ in non_global_groups}
    has_primary_stages = bool(group_names - {"watchdogs", "knowledge", "checkers"})
    effective_ctrl = set(control_pools) | (
        {"watchdogs", "knowledge"} if len(non_global_groups) >= 2 and has_primary_stages else set()
    )
    if has_primary_stages:
        effective_ctrl.discard("checkers")

    aux_order = {"watchdogs": 0, "knowledge": 1, "checkers": 2}
    aux_groups = sorted(
        ((wg, ms) for wg, ms in non_global_groups if wg in effective_ctrl),
        key=lambda pair: (aux_order.get(pair[0], 9), pair[0]),
    )
    stage_raw = [(wg, ms) for wg, ms in non_global_groups if wg not in effective_ctrl]
    if not stage_raw:
        return [], list(non_global_groups)

    by_name = dict(stage_raw)
    ordered_names: list[str] = []
    if "explorers" in by_name:
        ordered_names.append("explorers")
    for src, dst in active_links:
        if src in by_name and src not in ordered_names and src != "checkers":
            ordered_names.append(src)
        if dst in by_name and dst not in ordered_names and dst not in ("experimenters", "checkers"):
            ordered_names.append(dst)
    for wg, _ in stage_raw:
        if wg not in ("experimenters", "checkers") and wg not in ordered_names:
            ordered_names.append(wg)
    if "experimenters" in by_name and "experimenters" not in ordered_names:
        ordered_names.append("experimenters")
    if "checkers" in by_name and "checkers" not in ordered_names:
        ordered_names.append("checkers")

    return aux_groups, [(wg, by_name[wg]) for wg in ordered_names]


def order_stage_columns_by_affinity(
    stage_columns: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    *,
    snapshot: AgentTeamSnapshot,
    live: bool,
) -> list[tuple[str, list[AgentMemberSnapshot]]]:
    """Order all stage columns bidirectionally by cross-pool `#ID` affinity and parent trunk.

    Works across any built-in or custom multi-stage workflow (`explorers -> experimenters ->
    checkers`, `designers -> verifiers -> checkers`, `supervisors`, etc.):
    1. Pre-orders downstream execution/verification columns so active or resource-holding seats
       surface first, indexing active and queued `#ID` ranks across every downstream stage.
    2. Orders upstream authoring/stage columns so seats collaborating on active or queued
       downstream `#ID`s sit at aligned top rows, clustering remaining active seats by parent `#ID`.
    3. Forward-aligns each downstream column (`1..M-1`) vertically with the settled upstream row
       positions of its in-flight `#ID`s so cross-column bus wires run straight without crossings.
    """
    if not live or not stage_columns:
        return [(wg, list(ms)) for wg, ms in stage_columns]

    cols: list[tuple[str, list[AgentMemberSnapshot]]] = [(wg, list(ms)) for wg, ms in stage_columns]
    if len(cols) == 1:
        only_wg, only_ms = cols[0]
        only_ms.sort(
            key=lambda m: (
                0
                if (m.item_ids or m.leased_units or m.state in ("running", "queued", "waiting"))
                else 1,
                -m.delivered_count,
                _member_number_key(m.agent),
            )
        )
        return [(only_wg, only_ms)]

    def _numeric_id(raw_id: str | None) -> int:
        return int(raw_id) if (raw_id is not None and raw_id.isdecimal()) else -1

    pool_queues_by_wg: dict[str, list[str]] = {
        wg_k: [str(tok).lstrip("#").strip() for tok in q_toks if str(tok).lstrip("#").strip()]
        for wg_k, q_toks in snapshot.pool_queues
    }
    if snapshot.queued_experiment_ids:
        exp_q = pool_queues_by_wg.setdefault("experimenters", [])
        for qid in snapshot.queued_experiment_ids:
            if qid not in exp_q:
                exp_q.append(qid)
    conclude_set = set(snapshot.pending_conclusion_ids)
    author_by_item = dict(snapshot.experiment_authors)

    # Pass 1: Pre-sort downstream columns (`1..M-1`) by live work & collect `#ID` target ranks.
    active_rank_by_col: list[dict[str, int]] = [{} for _ in cols]
    queue_rank_by_col: list[dict[str, int]] = [{} for _ in cols]
    for col_idx in range(1, len(cols)):
        col_wg, col_ms = cols[col_idx]
        col_ms.sort(
            key=lambda m: (
                0
                if (
                    m.item_ids
                    and (
                        m.state in ("running", "queued", "waiting")
                        or m.leased_units
                        or m.monitoring_gpu
                    )
                )
                else (1 if (m.leased_units or m.state in ("running", "queued")) else 2),
                -m.delivered_count,
                _member_number_key(m.agent),
            )
        )
        for row_idx, member in enumerate(col_ms):
            if (
                member.state in ("running", "queued", "waiting")
                or member.leased_units
                or member.monitoring_gpu
            ):
                for eid in member.item_ids:
                    active_rank_by_col[col_idx].setdefault(eid, row_idx)
        for q_idx, qid in enumerate(pool_queues_by_wg.get(col_wg, ())):
            queue_rank_by_col[col_idx].setdefault(qid, q_idx)

    # Pass 2: Sort Column 0 (and any upstream authoring pool) against downstream active/queued `#ID`s.
    def _upstream_affinity_key(
        member: AgentMemberSnapshot,
    ) -> tuple[int, int, int, int, tuple[int, int, str]]:
        m_ids = member.item_ids
        lead_id = member.item_id
        for dist_idx in range(1, len(cols)):
            act_map = active_rank_by_col[dist_idx]
            for eid in m_ids:
                if eid in act_map:
                    tier = 0 if dist_idx == 1 else 2
                    return (
                        tier,
                        dist_idx,
                        act_map[eid],
                        -_numeric_id(eid),
                        _member_number_key(member.agent),
                    )
        for eid in m_ids:
            if eid in queue_rank_by_col[1]:
                return (
                    1,
                    1,
                    queue_rank_by_col[1][eid],
                    -_numeric_id(eid),
                    _member_number_key(member.agent),
                )
        for dist_idx in range(2, len(cols)):
            q_map = queue_rank_by_col[dist_idx]
            for eid in m_ids:
                if eid in q_map:
                    return (
                        2,
                        dist_idx,
                        100 + q_map[eid],
                        -_numeric_id(eid),
                        _member_number_key(member.agent),
                    )
        if member.slot_stage == "blind_check" and lead_id:
            return (2, len(cols), 199, -_numeric_id(lead_id), _member_number_key(member.agent))
        if (lead_id and lead_id in conclude_set) or member.step == "conclude_exploration":
            return (3, 0, 0, -_numeric_id(lead_id), _member_number_key(member.agent))
        if member.slot_stage == "await_experiment" and lead_id:
            return (1, 1, 199, -_numeric_id(lead_id), _member_number_key(member.agent))
        if lead_id is not None:
            lead_parent = max((_numeric_id(pid) for pid in member.parent_anchor_ids), default=-1)
            return (4, 0, -lead_parent, -_numeric_id(lead_id), _member_number_key(member.agent))
        if member.state in ("running", "queued"):
            return (5, 0, 0, 0, _member_number_key(member.agent))
        return (6, 0, 0, 0, _member_number_key(member.agent))

    cols[0][1].sort(key=_upstream_affinity_key)

    # Pass 3: Forward-align downstream stage columns (`1..M-1`) to settled upstream `#ID` row order.
    upstream_row_by_item: dict[str, int] = {}
    upstream_row_by_agent: dict[str, int] = {}

    def _record_column_positions(col_members: Sequence[AgentMemberSnapshot]) -> None:
        for r_idx, m in enumerate(col_members):
            upstream_row_by_agent.setdefault(m.agent, r_idx)
            for p_ag in m.prior_agents:
                upstream_row_by_agent.setdefault(p_ag, r_idx)
            for eid in m.item_ids:
                upstream_row_by_item.setdefault(eid, r_idx)
        for eid, author in author_by_item.items():
            if eid not in upstream_row_by_item and author in upstream_row_by_agent:
                upstream_row_by_item[eid] = upstream_row_by_agent[author]

    _record_column_positions(cols[0][1])

    for col_idx in range(1, len(cols)):
        _, col_ms = cols[col_idx]

        def _downstream_align_key(
            member: AgentMemberSnapshot,
        ) -> tuple[int, int, int, tuple[int, int, str]]:
            is_busy = (
                member.state in ("running", "queued", "waiting")
                or bool(member.leased_units)
                or member.monitoring_gpu
            )
            if is_busy and member.item_ids:
                matched_rows = [
                    upstream_row_by_item[eid]
                    for eid in member.item_ids
                    if eid in upstream_row_by_item
                ]
                anchor_row = min(matched_rows) if matched_rows else 999
                return (0, anchor_row, -member.delivered_count, _member_number_key(member.agent))
            if is_busy:
                return (1, 999, -member.delivered_count, _member_number_key(member.agent))
            return (2, 999, -member.delivered_count, _member_number_key(member.agent))

        col_ms.sort(key=_downstream_align_key)
        _record_column_positions(col_ms)

    return cols


def route_bus_wire(
    h_cells: dict[tuple[int, int], int],
    v_cells: dict[tuple[int, int], int],
    start: tuple[int, int],
    end: tuple[int, int],
    pivot_x: int,
) -> None:
    """Route a crossing-aware orthogonal connector across a stage column bus."""
    x0, y0 = start
    x1, y1 = end
    if x1 < x0:
        return
    if y0 == y1:
        for x in range(x0, x1 + 1):
            h_cells[x, y0] = h_cells.get((x, y0), 0) | LINE_LEFT | LINE_RIGHT
        return
    px = max(x0, min(x1, pivot_x))
    h_cells[x0, y0] = h_cells.get((x0, y0), 0) | LINE_LEFT
    for x in range(x0, px):
        h_cells[x, y0] = h_cells.get((x, y0), 0) | LINE_RIGHT
        h_cells[x + 1, y0] = h_cells.get((x + 1, y0), 0) | LINE_LEFT
    step = 1 if y1 > y0 else -1
    out_bit = LINE_DOWN if step > 0 else LINE_UP
    in_bit = LINE_UP if step > 0 else LINE_DOWN
    for y in range(y0, y1, step):
        v_cells[px, y] = v_cells.get((px, y), 0) | out_bit
        v_cells[px, y + step] = v_cells.get((px, y + step), 0) | in_bit
    for x in range(px, x1):
        h_cells[x, y1] = h_cells.get((x, y1), 0) | LINE_RIGHT
        h_cells[x + 1, y1] = h_cells.get((x + 1, y1), 0) | LINE_LEFT
    h_cells[x1, y1] = h_cells.get((x1, y1), 0) | LINE_RIGHT


def _effective_member_state(raw_state: str, *, live: bool, completed: bool) -> str:
    """Resolve member state across live, paused, and completed runs without UI imports."""
    return raw_state if live else resolve_inactive_member_state(raw_state, completed=completed)


def _count_working_members(
    members: Sequence[AgentMemberSnapshot],
    *,
    live: bool,
    completed: bool,
) -> int:
    """Count actively running, queued, or resource-waiting members in `members`."""
    if not live:
        return 0
    return sum(
        1
        for m in members
        if _effective_member_state(m.state, live=live, completed=completed)
        in ("running", "queued", "waiting")
        or (m.monitoring_gpu and bool(m.item_ids))
    )


def _member_number_key(name: str) -> tuple[int, int, str]:
    """Sort `explorer-9`, `explorer-9-2`, `explorer-10` by `(seat, generation, prefix)`."""
    prefix, seat, generation = parse_member_seat_and_generation(name)
    return (seat, generation, prefix)


def _is_resource_stage_member(member: AgentMemberSnapshot) -> bool:
    """Return `True` when `member` should render as a compute-leasing experimenter card."""
    return bool(member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters")


def _classify_member_activity_flags(
    member: AgentMemberSnapshot,
    *,
    kind: MemberSlotKind,
    live: bool,
    completed: bool,
    standby_live: bool = False,
    in_aux_pool: bool = False,
    queued_ids: Sequence[str] = (),
    concluding_item_ids: frozenset[str] = frozenset(),
) -> TeamMemberActivityFlags:
    """Classify effective state and live activity flags consistently for layout and card rendering."""
    if kind == "control":
        is_entry = not in_aux_pool and member.workgroup == "global"
        entry_live = live or (
            standby_live and is_entry and member.state in ("ready", "running", "queued")
        )
        eff_state = _effective_member_state(member.state, live=entry_live, completed=completed)
        return TeamMemberActivityFlags(
            eff_state=eff_state,
            working=entry_live and eff_state in ("running", "queued"),
            is_waiting=entry_live and eff_state == "waiting",
            is_sleeping=entry_live and eff_state == "sleeping",
            entry_live=entry_live,
        )

    eff_state = _effective_member_state(member.state, live=live, completed=completed)
    working = live and eff_state in ("running", "queued")

    if kind == "experimenter":
        is_waiting = (
            live
            and not working
            and (eff_state == "waiting" or (member.monitoring_gpu and bool(member.item_ids)))
        )
        return TeamMemberActivityFlags(
            eff_state=eff_state,
            working=working,
            is_waiting=is_waiting,
            is_sleeping=live and not working and not is_waiting and eff_state == "sleeping",
        )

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
        and eff_state in ("waiting", "sleeping")
        and item_id is not None
    )
    awaiting_conclusion = (
        live and not working and item_id is not None and item_id in concluding_item_ids
    )
    is_waiting = live and (
        eff_state == "waiting"
        or awaiting_exp
        or awaiting_review
        or awaiting_closeout
        or monitoring_inner
        or awaiting_conclusion
    )
    return TeamMemberActivityFlags(
        eff_state=eff_state,
        working=working,
        is_waiting=is_waiting,
        is_sleeping=live and eff_state == "sleeping" and not is_waiting,
        is_queued=awaiting_exp and item_id in queued_ids,
    )


def _merge_pool_queues(snapshot: AgentTeamSnapshot) -> dict[str, tuple[str, ...]]:
    """Combine `snapshot.pool_queues` with `#`-prefixed `queued_experiment_ids` without duplicates."""
    pool_queues_map: dict[str, tuple[str, ...]] = dict(snapshot.pool_queues)
    if snapshot.queued_experiment_ids:
        prefixed_exp = tuple(f"#{qid}" for qid in snapshot.queued_experiment_ids)
        existing_q = pool_queues_map.get("experimenters", ())
        pool_queues_map["experimenters"] = tuple(dict.fromkeys((*existing_q, *prefixed_exp)))
    return pool_queues_map


def _plan_column_specs(
    *,
    global_members: Sequence[AgentMemberSnapshot],
    col0_aux_groups: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    stage_columns: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    upstream_ctx: tuple[TeamContextCard, ...],
    downstream_ctx: tuple[TeamContextCard, ...],
    view_width: int,
    width_bucket: int,
) -> tuple[list[_TeamColumnSpec], int, int, int]:
    """Build ordered column specs, margins, and adaptive column widths for narrow or multi-column views."""
    is_narrow = width_bucket == 0
    is_compact = width_bucket == 1
    total_col_count = (
        (1 if upstream_ctx else 0)
        + (1 if (global_members or col0_aux_groups) else 0)
        + len(stage_columns)
        + (1 if downstream_ctx else 0)
    )
    if is_narrow:
        pad_x = 1
        card_w = min(42, max(24, max(24, (view_width or 42) - 5) - 2 * pad_x))
        ctrl_w = author_w = exp_stage_w = stage_w = ctx_w = card_w
        ctrl_gap = bus_w = 0
    else:
        is_four_col_medium = width_bucket == 2 and total_col_count >= 4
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
            _TeamColumnSpec("context", upstream_ctx[0].group_title, ctx_w, context_cards=upstream_ctx)
        )
    if global_members or col0_aux_groups:
        ctrl_title = "Control & oversight" if col0_aux_groups else "Control"
        columns.append(
            _TeamColumnSpec(
                "control",
                ctrl_title,
                ctrl_w,
                members=tuple(global_members),
                aux_groups=tuple(col0_aux_groups),
            )
        )
    for stage_idx, (col_wg, col_members) in enumerate(stage_columns):
        is_resource_col = col_wg == "experimenters" or any(
            bool(m.leased_units or m.monitoring_gpu) for m in col_members
        )
        col_w = (
            author_w
            if (stage_idx == 0 and col_wg not in ("experimenters", "checkers"))
            else (exp_stage_w if is_resource_col else stage_w)
        )
        columns.append(_TeamColumnSpec("stage", col_wg, col_w, members=tuple(col_members)))
    if downstream_ctx:
        columns.append(
            _TeamColumnSpec(
                "context", downstream_ctx[0].group_title, ctx_w, context_cards=downstream_ctx
            )
        )

    if not is_narrow and view_width > 0 and len(columns) >= 4:
        gaps_total = 2 * pad_x + sum(
            (ctrl_gap if columns[i - 1].kind == "control" else bus_w)
            for i in range(1, len(columns))
        )
        excess = (sum(c.width for c in columns) + gaps_total) - view_width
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
                    c.kind,
                    c.key,
                    w_adj,
                    members=c.members,
                    aux_groups=c.aux_groups,
                    context_cards=c.context_cards,
                )
                for c, w_adj in zip(columns, widths, strict=True)
            ]

    return columns, pad_x, ctrl_gap, bus_w


def _route_team_wires(
    *,
    columns: Sequence[_TeamColumnSpec],
    col_anchors: Sequence[_ColumnWireAnchors],
    aux_oversight_mids: Sequence[int],
    cards_top_y: int,
    bus_w: int,
    snapshot: AgentTeamSnapshot,
    live: bool,
) -> TeamWireGrid:
    """Route oversight ticks, adjacent `#ID` bus wires, and 2-hop non-colliding pass-throughs."""
    edge_h_cells: dict[tuple[int, int], int] = {}
    edge_v_cells: dict[tuple[int, int], int] = {}
    arrows_right: set[tuple[int, int]] = set()
    wire_labels: dict[tuple[int, int], str] = {}
    oversight_ticks: dict[tuple[int, int], str] = {}
    author_by_item = dict(snapshot.experiment_authors)

    # Subtle oversight ticks coupling Column 0 (`watchdog-*`, `knowledge-*`) to Column 1.
    if (
        len(columns) >= 2
        and columns[0].kind == "control"
        and aux_oversight_mids
        and col_anchors[1].bottom_y > cards_top_y
    ):
        tick_x0 = col_anchors[0].x + columns[0].width
        tick_x1 = col_anchors[1].x - 1
        max_target_y = col_anchors[1].bottom_y - 1
        for o_mid in aux_oversight_mids:
            if o_mid <= max_target_y and tick_x1 > tick_x0:
                for tx in range(tick_x0, tick_x1):
                    oversight_ticks[tx, o_mid] = "┄"
                oversight_ticks[tick_x1, o_mid] = "▹"

    for dst_idx in range(1, len(columns)):
        dst_spec = columns[dst_idx]
        prev_spec = columns[dst_idx - 1]
        if prev_spec.kind == "control":
            continue

        prev_anchor = col_anchors[dst_idx - 1]
        dst_anchor = col_anchors[dst_idx]
        bus_x0 = prev_anchor.x + prev_spec.width
        arrow_x = dst_anchor.x - 2
        usable_tracks = max(1, bus_w - 3)
        adjacent_links: list[tuple[int, int, str]] = []
        seen_adj: set[tuple[int, int]] = set()

        if prev_spec.kind == "context" or dst_spec.kind == "context":
            src_mids = prev_anchor.active_mids or prev_anchor.mids
            dst_mids = dst_anchor.active_mids or dst_anchor.mids
            for eid, s_ys in prev_anchor.mid_by_item.items():
                if eid in dst_anchor.mid_by_item:
                    for sy in s_ys:
                        for dy in dst_anchor.mid_by_item[eid]:
                            if (sy, dy) not in seen_adj:
                                seen_adj.add((sy, dy))
                                adjacent_links.append((sy, dy, f"#{eid}"))
            if not adjacent_links and src_mids and dst_mids:
                if len(src_mids) == 1:
                    adjacent_links.extend((src_mids[0], dy, "") for dy in dst_mids)
                elif len(dst_mids) == 1:
                    adjacent_links.extend((sy, dst_mids[0], "") for sy in src_mids)
                else:
                    adjacent_links.extend(
                        (sy, dy, "") for sy, dy in zip(src_mids, dst_mids, strict=False)
                    )

        elif live:
            for eid, dst_ys in dst_anchor.mid_by_item.items():
                src_ys = list(prev_anchor.mid_by_item.get(eid, ()))
                if (
                    not src_ys
                    and (author := author_by_item.get(eid))
                    and (a_mid := prev_anchor.mid_by_agent.get(author)) is not None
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
                origin_anchor = col_anchors[origin_idx]
                mid_anchor = col_anchors[mid_idx]
                mid_col_x = mid_anchor.x
                mid_col_w = columns[mid_idx].width
                mid_bottom = mid_anchor.bottom_y
                bus0_x0 = origin_anchor.x + columns[origin_idx].width
                usable_tracks_0 = max(1, (mid_col_x - bus0_x0) - 3)
                used_pass_ys: set[int] = set()
                pass_idx = 0
                for eid, dst_ys in dst_anchor.mid_by_item.items():
                    if eid in mid_anchor.mid_by_item:
                        continue
                    origin_ys = list(origin_anchor.mid_by_item.get(eid, ()))
                    if (
                        not origin_ys
                        and (author := author_by_item.get(eid))
                        and (a_mid := origin_anchor.mid_by_agent.get(author)) is not None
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
                                edge_h_cells,
                                edge_v_cells,
                                (bus0_x0, sy),
                                (mid_col_x - 1, pass_y),
                                pivot_0,
                            )
                            for px in range(mid_col_x, mid_col_x + mid_col_w):
                                edge_h_cells[px, pass_y] = (
                                    edge_h_cells.get((px, pass_y), 0) | LINE_LEFT | LINE_RIGHT
                                )
                            _stamp_wire_label(
                                wire_labels,
                                mid_col_x + (mid_col_w // 2),
                                pass_y,
                                f"#{eid}",
                                min_x=mid_col_x + 1,
                                max_x=mid_col_x + mid_col_w - 2,
                            )
                            arrows_right.add((arrow_x, dy))
                            route_bus_wire(
                                edge_h_cells,
                                edge_v_cells,
                                (bus_x0, pass_y),
                                (arrow_x - 1, dy),
                                pivot_1,
                            )

            if (
                not adjacent_links
                and prev_anchor.mids
                and dst_anchor.mids
                and (dst_anchor.active_mids or prev_anchor.active_mids)
                and (
                    (prev_spec.key, dst_spec.key) in snapshot.active_links
                    or (dst_spec.key, prev_spec.key) in snapshot.active_links
                )
            ):
                for dy in dst_anchor.active_mids or dst_anchor.mids[:1]:
                    pair = (prev_anchor.mids[0], dy)
                    if pair not in seen_adj:
                        seen_adj.add(pair)
                        adjacent_links.append((pair[0], pair[1], ""))

        for link_idx, (src_y, dst_y, wire_tag) in enumerate(adjacent_links):
            pivot_x = bus_x0 + 1 + (link_idx % usable_tracks)
            arrows_right.add((arrow_x, dst_y))
            route_bus_wire(
                edge_h_cells,
                edge_v_cells,
                (bus_x0, src_y),
                (arrow_x - 1, dst_y),
                pivot_x,
            )
            if wire_tag and src_y == dst_y and bus_w >= display_cell_width(wire_tag) + 3:
                _stamp_wire_label(
                    wire_labels,
                    bus_x0 + (bus_w - 1) // 2,
                    dst_y,
                    wire_tag,
                    min_x=bus_x0 + 1,
                    max_x=arrow_x - 1,
                )

    return TeamWireGrid(
        h_cells=edge_h_cells,
        v_cells=edge_v_cells,
        arrows_right=frozenset(arrows_right),
        wire_labels=wire_labels,
        oversight_ticks=oversight_ticks,
    )


def _stamp_wire_label(
    wire_labels: dict[tuple[int, int], str],
    center_x: int,
    y: int,
    label: str,
    *,
    min_x: int,
    max_x: int,
) -> None:
    """Overlay a compact `#ID` token onto a straight horizontal bus wire segment."""
    clean = label.strip()
    label_w = display_cell_width(clean)
    if not clean or label_w > (max_x - min_x + 1):
        return
    cursor_x = max(min_x, min(max_x - label_w + 1, center_x - label_w // 2))
    for ch in clean:
        ch_w = char_cell_width(ch)
        if ch_w <= 0:
            continue
        wire_labels[cursor_x, y] = ch
        for extra in range(1, ch_w):
            wire_labels[cursor_x + extra, y] = ""
        cursor_x += ch_w


def _measure_layout_bounds(
    *,
    top_headers: Sequence[TeamHeaderSlot],
    inline_headers: Sequence[TeamHeaderSlot],
    card_slots: Sequence[TeamCardSlot],
    pending_box: PendingSlotsBox | None,
    wires: TeamWireGrid,
    pad_x: int,
) -> tuple[int, int]:
    """Compute final `(canvas_width, canvas_height)` across placed headers, cards, and wires."""
    right_edges = [
        *(hdr.x + hdr.width for hdr in top_headers),
        *(hdr.x + hdr.width for hdr in inline_headers),
        *(slot.x + slot.width for slot in card_slots),
    ]
    bottom_edges = [
        *(hdr.y + 1 for hdr in top_headers),
        *(hdr.y + 1 for hdr in inline_headers),
        *(slot.y + TEAM_CARD_HEIGHT for slot in card_slots),
        wires.max_y,
    ]
    if pending_box is not None:
        right_edges.append(pending_box.x + pending_box.width)
        bottom_edges.append(pending_box.y + _PENDING_BOX_HEIGHT)

    max_right = max(right_edges, default=0)
    return ((max_right + pad_x) if max_right else 0, max(bottom_edges, default=0))
