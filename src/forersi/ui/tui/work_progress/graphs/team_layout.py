# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Multi-column team workgroup partitioning, `#ID` affinity ordering, and bus-wire routing."""

from __future__ import annotations

from collections.abc import Sequence

from forersi.ui.tui.work_progress.graphs.canvas_view import (
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    member_number_key,
)

__all__ = [
    "layout_pool_columns",
    "order_stage_columns_by_affinity",
    "partition_team_workgroups",
    "route_bus_wire",
]


def partition_team_workgroups(
    members: Sequence[AgentMemberSnapshot],
    *,
    include_pending_explorers: bool,
) -> tuple[list[AgentMemberSnapshot], list[tuple[str, list[AgentMemberSnapshot]]]]:
    """Group `members` into `global` entry members and ordered non-global workgroup pools."""
    global_members = sorted(
        (m for m in members if m.workgroup == "global"),
        key=lambda m: member_number_key(m.agent),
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
        (wg, sorted(wg_members, key=lambda m: member_number_key(m.agent)))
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
                member_number_key(m.agent),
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
                member_number_key(m.agent),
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
        # Tier 0: `#ID` actively running on an immediate or downstream stage column.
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
                        member_number_key(member.agent),
                    )
        # Tier 1: `#ID` queued for immediate downstream column (`col 1`).
        for eid in m_ids:
            if eid in queue_rank_by_col[1]:
                return (
                    1,
                    1,
                    queue_rank_by_col[1][eid],
                    -_numeric_id(eid),
                    member_number_key(member.agent),
                )
        # Tier 2: `#ID` queued for a further downstream stage (e.g. `checkers`) or in `blind_check`.
        for dist_idx in range(2, len(cols)):
            q_map = queue_rank_by_col[dist_idx]
            for eid in m_ids:
                if eid in q_map:
                    return (
                        2,
                        dist_idx,
                        100 + q_map[eid],
                        -_numeric_id(eid),
                        member_number_key(member.agent),
                    )
        if member.slot_stage == "blind_check" and lead_id:
            return (2, len(cols), 199, -_numeric_id(lead_id), member_number_key(member.agent))
        if (lead_id and lead_id in conclude_set) or member.step == "conclude_exploration":
            return (3, 0, 0, -_numeric_id(lead_id), member_number_key(member.agent))
        if member.slot_stage == "await_experiment" and lead_id:
            return (1, 1, 199, -_numeric_id(lead_id), member_number_key(member.agent))
        if lead_id is not None:
            lead_parent = max((_numeric_id(pid) for pid in member.parent_anchor_ids), default=-1)
            return (4, 0, -lead_parent, -_numeric_id(lead_id), member_number_key(member.agent))
        if member.state in ("running", "queued"):
            return (5, 0, 0, 0, member_number_key(member.agent))
        return (6, 0, 0, 0, member_number_key(member.agent))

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
                return (0, anchor_row, -member.delivered_count, member_number_key(member.agent))
            if is_busy:
                return (1, 999, -member.delivered_count, member_number_key(member.agent))
            return (2, 999, -member.delivered_count, member_number_key(member.agent))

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
