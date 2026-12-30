# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-agnostic Agent Team topology canvas on `WireGrid` and Coordinator refresh modal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

from forersi.agent_runtimes.base_runtime import PAUSED_PANE_STATES, TERMINAL_PANE_STATES
from forersi.agent_runtimes.usage.store import infer_role_name, parse_member_seat_and_generation
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    LINE_LEFT,
    LINE_RIGHT,
    BakedCometBox,
    VirtualizedCardCanvas,
    WireGrid,
    bake_comet_box,
    compose_box_and_wire_row,
    format_left_right_card_line,
    node_midpoint,
    padded_card_line,
    wrap_framed_box,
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
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    count_working_members,
    effective_member_state,
    has_current_round_evaluation,
    humanize_custom_step,
    layout_pool_columns,
    order_stage_columns_by_affinity,
    partition_team_workgroups,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import TeamContextCard

__all__ = ["AgentTeamGraph", "CoordinatorRefreshModal"]

_PAD_X, _PAD_Y, _CARD_H, _PENDING_H, _ROW_GAP, _NARROW_W = 2, 0, 4, 3, 1, 86
_POOL_TITLES = {
    "explorers": "Exploration pool",
    "experimenters": "Experiment pool",
    "checkers": "Review pool",
    "watchdogs": "Oversight pool",
    "knowledge": "Knowledge pool",
}
_RUNNING_STEPS = {
    "parse_task": "Parsing task…",
    "handle_team_inbox": "Handling escalation…",
    "arbitrate_escalation": "Handling escalation…",
    "review_checkpoint": "Reviewing checkpoint…",
    "verify_closeout": "Verifying closeout…",
    "resume_guidance": "Confirming resume plan…",
    "prepare_baseline": "Preparing #0 baseline…",
    "bootstrap_baseline": "Preparing #0 baseline…",
    "check_reference_adoption": "Reviewing reference adoption…",
    "adopt_reference": "Reviewing reference adoption…",
    "select_direction": "Selecting direction…",
    "reflect": "Reflecting…",
    "scope_and_design": "Scoping design…",
    "check_knowledge": "Verifying knowledge cards…",
    "curate_batch": "Curating knowledge…",
    "curate_knowledge": "Curating knowledge…",
    "distill_reference": "Distilling reference knowledge…",
    "survey_and_screen": "Surveying primary sources…",
    "author_knowledge": "Authoring knowledge cards…",
    "review_workflow": "Cross-branch review…",
    "supervise": "Supervising inner run…",
    "diagnose_inner": "Diagnosing inner run…",
}
_STATIC_STATES = {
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


@dataclass(frozen=True, slots=True)
class _TeamColumnSpec:
    kind: str  # "control" | "stage" | "context"
    key: str
    width: int
    members: tuple[AgentMemberSnapshot, ...] = ()
    aux_groups: tuple[tuple[str, list[AgentMemberSnapshot]], ...] = ()
    context_cards: tuple[TeamContextCard, ...] = ()


@dataclass(slots=True)
class TeamPlacedCard:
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

    DEFAULT_CSS = "AgentTeamGraph { height: 1fr; }"

    def __init__(self) -> None:
        super().__init__()
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.wires = WireGrid()
        self.member_regions: dict[Region, AgentMemberSnapshot] = {}
        self.context_regions: dict[Region, TeamContextCard] = {}
        self.snapshot = AgentTeamSnapshot()
        self._multi_acct = False
        self._acct_peers: tuple[str, ...] = ()
        self._last_live = self._last_done = self._last_standby = False
        self._last_bucket = -1

    @staticmethod
    def _bucket(w: int) -> int:
        return 0 if 0 < w < _NARROW_W else (1 if 0 < w < 148 else 2)

    def on_resize(self, event: events.Resize) -> None:
        if self._bucket(event.size.width) != self._last_bucket and (
            self.snapshot.members
            or self.snapshot.context_cards
            or self.snapshot.pending_explorer_slots > 0
        ):
            self.show_team(
                self.snapshot,
                live=self._last_live,
                completed=self._last_done,
                standby_live=self._last_standby,
            )

    def show_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        live: bool,
        completed: bool = False,
        standby_live: bool = False,
    ) -> None:
        """Partition pools into responsive columns, bake seat cards, and route `#ID` wires."""
        old_sz = (self.canvas_width, self.canvas_height)
        self.snapshot = snapshot
        src = [
            m for m in snapshot.members if m.state not in TERMINAL_PANE_STATES
        ] or snapshot.members
        self._multi_acct = len({m.account_profile for m in src if m.account_profile}) >= 2 or any(
            p.enabled_count >= 2
            or len({pid for _, pid in p.seat_bindings if pid is not None and str(pid)}) >= 2
            for p in snapshot.oauth_pools
        )
        self._acct_peers = _collect_account_peers(snapshot) if self._multi_acct else ()
        self._last_live, self._last_done, self._last_standby = live, completed, standby_live
        vw = self.viewport_width(0)
        self._last_bucket = self._bucket(vw)
        self.box_lines, self.cards, self.active_nodes = {}, [], []
        self.member_regions, self.context_regions, self.header_row = {}, {}, None
        self.wires.clear()

        if (
            not snapshot.members
            and not snapshot.context_cards
            and snapshot.pending_explorer_slots <= 0
        ):
            self.canvas_width = self.canvas_height = 0
            self.canvas_rows = []
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=old_sz != (0, 0))
            return

        globals_m, non_g = partition_team_workgroups(
            snapshot.members, include_pending_explorers=live and snapshot.pending_explorer_slots > 0
        )
        aux_g, raw_st = layout_pool_columns(
            non_g,
            control_pools=frozenset(snapshot.control_pools),
            active_links=snapshot.active_links,
        )
        stages = order_stage_columns_by_affinity(raw_st, snapshot=snapshot, live=live)
        up_ctx = tuple(c for c in snapshot.context_cards if c.column == "upstream")
        down_ctx = tuple(c for c in snapshot.context_cards if c.column == "downstream")
        queues = dict(snapshot.pool_queues)
        if snapshot.queued_experiment_ids:
            queues["experimenters"] = tuple(
                dict.fromkeys(
                    (
                        *queues.get("experimenters", ()),
                        *(f"#{q}" for q in snapshot.queued_experiment_ids),
                    )
                )
            )
        reports = dict(snapshot.reports_by_agent)

        narrow, compact = self._last_bucket == 0, self._last_bucket == 1
        n_cols = (
            int(bool(up_ctx)) + int(bool(globals_m or aux_g)) + len(stages) + int(bool(down_ctx))
        )
        four_med = not narrow and not compact and n_cols >= 4 and 0 < vw < 168
        card_w = min(42, max(24, max(24, (vw or 42) - 5) - 2)) if narrow else 0
        ctrl_w = card_w or (27 if compact else 32)
        auth_w = card_w or (34 if compact else (39 if four_med else 41))
        exp_w = card_w or (31 if compact else (41 if four_med else 47))
        stg_w = card_w or (29 if compact else 31)
        ctx_w = card_w or (32 if compact else (42 if n_cols <= 2 else 39))
        bus_w = 6 if (compact or four_med) else (7 if n_cols >= 4 else 8)
        ctrl_gap = 3 if (compact or n_cols >= 4) else 4

        cols: list[_TeamColumnSpec] = []
        if up_ctx:
            cols.append(
                _TeamColumnSpec("context", up_ctx[0].group_title, ctx_w, context_cards=up_ctx)
            )
        if globals_m or aux_g:
            cols.append(
                _TeamColumnSpec(
                    "control",
                    "Control & oversight" if aux_g else "Control",
                    ctrl_w,
                    tuple(globals_m),
                    tuple(aux_g),
                )
            )
        for idx, (wg, ms) in enumerate(stages):
            is_res = wg == "experimenters" or any(m.leased_units or m.monitoring_gpu for m in ms)
            w = (
                auth_w
                if (idx == 0 and wg not in ("experimenters", "checkers"))
                else (exp_w if is_res else stg_w)
            )
            cols.append(_TeamColumnSpec("stage", wg, w, tuple(ms)))
        if down_ctx:
            cols.append(
                _TeamColumnSpec("context", down_ctx[0].group_title, ctx_w, context_cards=down_ctx)
            )

        if four_med and len(cols) >= 4:
            gaps = 2 * _PAD_X + sum(
                ctrl_gap if cols[i - 1].kind == "control" else bus_w for i in range(1, len(cols))
            )
            ex = sum(c.width for c in cols) + gaps - vw
            if ex > 0:
                ws = [c.width for c in cols]
                mins = [
                    29
                    if c.kind == "control"
                    else (36 if i == 1 else (34 if c.key == "experimenters" else 29))
                    for i, c in enumerate(cols)
                ]
                while ex > 0:
                    shrunk = False
                    for i in (1, 0, len(cols) - 1, 2):
                        if i < len(ws) and ws[i] > mins[i] and ex > 0:
                            ws[i], ex, shrunk = ws[i] - 1, ex - 1, True
                    if not shrunk:
                        break
                cols = [
                    _TeamColumnSpec(c.kind, c.key, w, c.members, c.aux_groups, c.context_cards)
                    for c, w in zip(cols, ws, strict=True)
                ]

        if narrow:
            cy = _PAD_Y
            for sp in cols:
                hdr = self._spec_header(sp, queues, live=live, completed=completed)
                hdr.truncate(sp.width, overflow="ellipsis", pad=True)
                self.box_lines[1, cy] = (sp.width, hdr)
                cy, _, _, _, _, _ = self._place_spec(
                    sp,
                    1,
                    cy + 1,
                    queues,
                    reports,
                    live=live,
                    completed=completed,
                    standby=standby_live,
                )
            self._finalize(old_sz, pad_x=1)
            return

        top_y = _PAD_Y + 1
        hdr_row = Text(" " * _PAD_X, no_wrap=True)
        cx = _PAD_X
        col_x, col_bot, col_mids, col_act, col_ag, col_it, aux_mids = [], [], [], [], [], [], []
        for idx, sp in enumerate(cols):
            if idx:
                gw = ctrl_gap if cols[idx - 1].kind == "control" else bus_w
                cx += cols[idx - 1].width + gw
                hdr_row.append(" " * gw)
            col_x.append(cx)
            cy, mids, acts, amids, mag, mit = self._place_spec(
                sp, cx, top_y, queues, reports, live=live, completed=completed, standby=standby_live
            )
            hdr = self._spec_header(sp, queues, live=live, completed=completed)
            hdr.truncate(sp.width, overflow="ellipsis", pad=True)
            hdr_row.append_text(hdr)
            col_bot.append(max(top_y, cy - _ROW_GAP))
            col_mids.append(mids)
            col_act.append(acts)
            col_ag.append(mag)
            col_it.append(mit)
            aux_mids.extend(amids)

        if len(cols) >= 2 and cols[0].kind == "control" and aux_mids and col_bot[1] > top_y:
            tx0, tx1 = col_x[0] + cols[0].width, col_x[1] - 1
            for om in aux_mids:
                if om <= col_bot[1] - 1 and tx1 > tx0:
                    for tx in range(tx0, tx1):
                        self.wires.labels[tx, om] = ("┄", "dim")
                    self.wires.labels[tx1, om] = ("▹", "dim")

        self._route_buses(
            cols, col_x, col_bot, col_mids, col_act, col_ag, col_it, bus_w=bus_w, live=live
        )
        self.header_row = hdr_row
        self._finalize(old_sz)

    def _spec_header(
        self,
        sp: _TeamColumnSpec,
        queues: Mapping[str, tuple[str, ...]],
        *,
        live: bool,
        completed: bool,
    ) -> Text:
        if sp.kind != "stage":
            return Text(self.app.tr(sp.key), style="bold dim", no_wrap=True)
        busy = sum(
            1
            for m in sp.members
            if live
            and (
                effective_member_state(m.state, live=live, completed=completed)
                in ("running", "queued", "waiting")
                or (m.monitoring_gpu and bool(m.item_ids))
            )
        )
        return self.format_pool_column_header(
            sp.key,
            sp.members,
            busy_count=busy,
            width=sp.width,
            live=live,
            explorer_slots=self.snapshot.explorer_slots if sp.key == "explorers" else None,
            ready_conclusion_ids=self.snapshot.pending_conclusion_ids
            if (live and sp.key == "explorers")
            else (),
            queued_tokens=queues.get(sp.key, ()) if live else (),
        )

    def _place_spec(
        self,
        sp: _TeamColumnSpec,
        x: int,
        y: int,
        queues: Mapping[str, tuple[str, ...]],
        reports: Mapping[str, int],
        *,
        live: bool,
        completed: bool,
        standby: bool,
    ) -> tuple[int, list[int], list[int], list[int], dict[str, int], dict[str, list[int]]]:
        mids, acts, aux_mids = [], [], []
        mag: dict[str, int] = {}
        mit: dict[str, list[int]] = {}
        if sp.kind == "context":
            for c in sp.context_cards:
                card = self._build_context_card(c, x, y, sp.width)
                self._place_card(card)
                my = node_midpoint(y, card.height)
                mids.append(my)
                if c.working or c.item_ids:
                    acts.append(my)
                for cid in c.item_ids:
                    mit.setdefault(cid, []).append(my)
                y += card.height + _ROW_GAP
            return y, mids, acts, aux_mids, mag, mit

        if sp.kind == "control":
            for m in sp.members:
                card = self._build_member_card(
                    m,
                    x,
                    y,
                    sp.width,
                    live=live,
                    completed=completed,
                    standby=standby,
                    reviews=reports.get(m.agent, 0),
                    mode="control",
                )
                self._place_card(card)
                mids.append(node_midpoint(y, card.height))
                y += card.height + _ROW_GAP
            for awg, ams in sp.aux_groups:
                hdr = self.format_pool_column_header(
                    awg,
                    ams,
                    busy_count=count_working_members(ams, live=live, completed=completed),
                    width=sp.width,
                    live=live,
                    explorer_slots=None,
                    ready_conclusion_ids=(),
                    queued_tokens=queues.get(awg, ()) if live else (),
                )
                self.box_lines[x, y] = (sp.width, hdr)
                y += 1
                for am in ams:
                    fb = (
                        self.snapshot.watchdog_review_count
                        if (awg == "watchdogs" and len(ams) == 1)
                        else 0
                    )
                    card = self._build_member_card(
                        am,
                        x,
                        y,
                        sp.width,
                        live=live,
                        completed=completed,
                        reviews=reports.get(am.agent, fb),
                        mode="aux",
                    )
                    self._place_card(card)
                    my = node_midpoint(y, card.height)
                    mids.append(my)
                    aux_mids.append(my)
                    y += card.height + _ROW_GAP
            return y, mids, acts, aux_mids, mag, mit

        for m in sp.members:
            is_exp = bool(m.leased_units or m.monitoring_gpu or m.workgroup == "experimenters")
            card, tracked = self._build_stage_member(
                m,
                x,
                y,
                sp.width,
                live=live,
                completed=completed,
                is_exp=is_exp,
                reviews=reports.get(m.agent, 0),
            )
            self._place_card(card)
            my = node_midpoint(y, card.height)
            mids.append(my)
            if card.working or tracked:
                acts.append(my)
            if not tracked:
                mag[m.agent] = my
                for pr in m.prior_agents:
                    mag.setdefault(pr, my)
            for tid in tracked:
                mit.setdefault(tid, []).append(my)
            y += card.height + _ROW_GAP

        if live and mids:
            for q in queues.get(sp.key, ()):
                if (bare := str(q).lstrip("#").strip()) and bare.isdecimal() and bare not in mit:
                    mit[bare] = [mids[0]]
        if sp.key == "explorers" and live and self.snapshot.pending_explorer_slots > 0:
            title = self.app.tr("Pending explorers (×{count})").format(
                count=self.snapshot.pending_explorer_slots
            )
            sub = padded_card_line(
                Text(
                    f"◌ {self.app.tr('Starts once baseline #0 is registered')}",
                    style="dim",
                    no_wrap=True,
                ),
                sp.width,
            )
            for i, ln in enumerate(
                wrap_framed_box(
                    [sub],
                    width=sp.width,
                    title=Text(title, style="dim", no_wrap=True),
                    border_style="dim",
                    glyphs="╭╮╰╯┄┆",
                    pad_body=False,
                )
            ):
                self.box_lines[x, y + i] = (sp.width, ln)
            y += _PENDING_H + _ROW_GAP
        return y, mids, acts, aux_mids, mag, mit

    def _route_buses(
        self,
        cols: Sequence[_TeamColumnSpec],
        col_x: Sequence[int],
        col_bot: Sequence[int],
        col_mids: Sequence[list[int]],
        col_act: Sequence[list[int]],
        col_ag: Sequence[dict[str, int]],
        col_it: Sequence[dict[str, list[int]]],
        *,
        bus_w: int,
        live: bool,
    ) -> None:
        authors = dict(self.snapshot.experiment_authors)
        for di in range(1, len(cols)):
            dst, prev = cols[di], cols[di - 1]
            if prev.kind == "control":
                continue
            bx0, ax, usable = col_x[di - 1] + prev.width, col_x[di] - 2, max(1, bus_w - 3)
            links: list[tuple[int, int, str]] = []
            seen: set[tuple[int, int]] = set()

            def _src_ys(ci: int, eid: str) -> list[int]:
                ys = list(col_it[ci].get(eid, ()))
                if not ys and (a := authors.get(eid)) and (am := col_ag[ci].get(a)) is not None:
                    return [am]
                return ys

            if prev.kind == "context" or dst.kind == "context":
                for eid, sys_ in col_it[di - 1].items():
                    for dy in col_it[di].get(eid, ()):
                        for sy in sys_:
                            if (sy, dy) not in seen:
                                seen.add((sy, dy))
                                links.append((sy, dy, f"#{eid}"))
                if not links:
                    sm, dm = col_act[di - 1] or col_mids[di - 1], col_act[di] or col_mids[di]
                    if sm and dm:
                        fb = (
                            [(sm[0], d) for d in dm]
                            if len(sm) == 1
                            else (
                                [(s, dm[0]) for s in sm]
                                if len(dm) == 1
                                else list(zip(sm, dm, strict=False))
                            )
                        )
                        links.extend((s, d, "") for s, d in fb)
            elif live:
                for eid, dys in col_it[di].items():
                    for sy in _src_ys(di - 1, eid):
                        for dy in dys:
                            if (sy, dy) not in seen:
                                seen.add((sy, dy))
                                links.append((sy, dy, f"#{eid}"))
                if di >= 2 and cols[di - 2].kind == "stage":
                    oi, mi = di - 2, di - 1
                    mx, mw, mb, b0 = (
                        col_x[mi],
                        cols[mi].width,
                        col_bot[mi],
                        col_x[oi] + cols[oi].width,
                    )
                    u0, used_py, pi = max(1, (mx - b0) - 3), set(), 0
                    for eid, dys in col_it[di].items():
                        if eid in col_it[mi]:
                            continue
                        for sy in _src_ys(oi, eid):
                            for dy in dys:
                                py = (
                                    sy
                                    if (sy > mb and sy not in used_py)
                                    else next(
                                        y for y in range(mb + 1, mb + 200) if y not in used_py
                                    )
                                )
                                used_py.add(py)
                                self.wires.route_edge((b0, sy), (mx - 1, py), b0 + 1 + (pi % u0))
                                for px in range(mx, mx + mw):
                                    self.wires.add_bits((px, py), LINE_LEFT | LINE_RIGHT)
                                self.wires.stamp_label(
                                    mx + mw // 2, py, f"#{eid}", min_x=mx + 1, max_x=mx + mw - 2
                                )
                                self.wires.stamp_arrow((ax, dy))
                                self.wires.route_edge(
                                    (bx0, py), (ax - 1, dy), bx0 + 1 + (pi % usable)
                                )
                                pi += 1
                if (
                    not links
                    and col_mids[di - 1]
                    and col_mids[di]
                    and (col_act[di] or col_act[di - 1])
                    and (
                        (prev.key, dst.key) in self.snapshot.active_links
                        or (dst.key, prev.key) in self.snapshot.active_links
                    )
                ):
                    links.extend(
                        (col_mids[di - 1][0], dy, "") for dy in (col_act[di] or col_mids[di][:1])
                    )

            for li, (sy, dy, tag) in enumerate(links):
                self.wires.stamp_arrow((ax, dy))
                self.wires.route_edge((bx0, sy), (ax - 1, dy), bx0 + 1 + (li % usable))
                if tag and sy == dy and bus_w >= len(tag) + 3:
                    self.wires.stamp_label(
                        bx0 + (bus_w - 1) // 2, dy, tag, min_x=bx0 + 1, max_x=ax - 1
                    )

    def _finalize(self, old_sz: tuple[int, int], *, pad_x: int = _PAD_X) -> None:
        mr = max((x + w for (x, _), (w, _) in self.box_lines.items()), default=0)
        if self.header_row is not None:
            mr = max(mr, self.header_row.cell_len)
        mb = max(
            max((y + 1 for _, y in self.box_lines), default=0),
            max((y + 1 for _, y in self.wires.bits), default=0),
        )
        self.canvas_width, self.canvas_height = (mr + pad_x) if mr else 0, mb
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_sz)

    def format_pool_name(self, workgroup: str, members: Sequence[AgentMemberSnapshot]) -> str:
        if key := _POOL_TITLES.get(workgroup):
            return self.app.tr(key)
        raw = (
            members[0].role
            if (members and members[0].role)
            else infer_role_name(workgroup.rstrip("s"), {})
        )
        lbl = self.app.tr(raw)
        return (
            f"{lbl}{' ' if lbl.isascii() else ''}池" if self.app.language == "zh" else f"{lbl} pool"
        )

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
        pname = self.format_pool_name(workgroup, members)
        if explorer_slots is not None:
            act_s, q_s = explorer_slots
            shown = (
                0
                if not live
                else (
                    min(q_s, max(busy_count, act_s))
                    if isinstance(q_s, int)
                    else max(busy_count, act_s)
                )
            )
            base = f"{pname} {shown}/{'∞' if q_s == 'unlimited' else q_s}"
        else:
            base = f"{pname} {busy_count}/{len(members)}" if members else pname

        slot_txt, slot_st = "", "dim"
        if (
            workgroup == "experimenters"
            and (res := getattr(self.app, "resource_telemetry", None))
            and res.configured_count > 0
        ):
            bs = res.in_use_count if live else 0
            tpl = (
                "Slots {busy}/{online} ({total})"
                if res.configured_count != res.online_count
                else "Slots {busy}/{online}"
            )
            slot_txt, slot_st = (
                self.app.tr(tpl).format(
                    busy=bs, online=res.online_count, total=res.configured_count
                ),
                (COLOR_GREEN if bs else "dim"),
            )

        cell = Text(base, style="bold dim", no_wrap=True)
        if ready_conclusion_ids:
            rs = ", ".join(f"#{r}" for r in ready_conclusion_ids[:2]) + (
                f" +{len(ready_conclusion_ids) - 2}" if len(ready_conclusion_ids) > 2 else ""
            )
            cell.append(f"  {self.app.tr('To conclude')} {rs}", style=COLOR_SKY)
        if queued_tokens:
            qf = self.app.tr(
                "Queued for review"
                if workgroup == "checkers"
                else ("Queued for experiment" if workgroup == "experimenters" else "Queued")
            )
            ql = self.app.tr("Queued")
            q2 = ", ".join(str(t) for t in queued_tokens[:2]) + (
                f" +{len(queued_tokens) - 2}" if len(queued_tokens) > 2 else ""
            )
            q1 = str(queued_tokens[0]) + (
                f" +{len(queued_tokens) - 1}" if len(queued_tokens) > 1 else ""
            )
            av = max(0, width - cell.cell_len - ((2 + cell_len(slot_txt)) if slot_txt else 0))
            if pick := next(
                (
                    c
                    for c in (
                        f"  {qf} {q2}",
                        f"  {ql} {q2}",
                        f"  {qf} {q1}",
                        f"  {ql} {q1}",
                        f"  {ql} {len(queued_tokens)}",
                    )
                    if cell_len(c) <= av
                ),
                "",
            ):
                cell.append(pick, style=COLOR_AMBER)
        if slot_txt:
            cell.append(
                f"{'  ' if cell.cell_len + 2 + cell_len(slot_txt) <= width else ' '}{slot_txt}",
                style=slot_st,
            )
        cell.truncate(width, overflow="ellipsis", pad=True)
        return cell

    def _build_context_card(
        self, ctx: TeamContextCard, x: int, y: int, width: int
    ) -> TeamPlacedCard:
        st = (
            "dim"
            if ctx.muted
            else (
                f"bold {ctx.color}"
                if (ctx.working and ctx.color != "default")
                else (ctx.color if ctx.color != "default" else "")
            )
        )
        top = padded_card_line(
            Text(ctx.title, style="dim" if ctx.muted else "bold", no_wrap=True), width
        )
        hr = f"{ctx.header_right} ↗".strip() if ctx.click_action else ctx.header_right
        baked = bake_comet_box(
            width=width,
            height=_CARD_H,
            color=ctx.color,
            selected=False,
            muted=ctx.muted,
            working=ctx.working,
            interior_builder=lambda sp: [
                top,
                padded_card_line(
                    Text(
                        f"{sp if (sp and ctx.working) else ctx.status_glyph} {ctx.status_text}",
                        style=st,
                        no_wrap=True,
                    ),
                    width,
                ),
            ],
            header_left=ctx.header_left,
            header_right=hr,
            header_right_style="dim",
        )
        return TeamPlacedCard(x, y, width, _CARD_H, ctx.working, baked, context_card=ctx)

    def _bake_member(
        self,
        m: AgentMemberSnapshot,
        x: int,
        y: int,
        width: int,
        *,
        color: str,
        muted: bool,
        working: bool,
        eff: str,
        top_line: Text,
        status_txt: str,
        status_st: str,
        status_right: str = "",
    ) -> TeamPlacedCard:
        mtag = format_model_effort_badge(m.model, m.effort, max_cells=max(6, width - 7))
        bg = {
            "failed": "✕",
            "auth_required": "!",
            "quota_exhausted": "!",
            "paused": "‖",
            "retired": "○",
            "completed": "✓",
        }.get(eff, "○")
        hr = f"{mtag} ↗" if mtag else "↗"

        def _inner(sp: str | None) -> list[Text]:
            ls = Text(
                f"{sp if (sp and working) else bg} {status_txt}", style=status_st, no_wrap=True
            )
            r2 = (
                format_left_right_card_line(
                    left=ls, right=Text(status_right, style="dim", no_wrap=True), width=width
                )
                if (status_right and ls.cell_len + cell_len(status_right) + 3 <= max(8, width - 4))
                else padded_card_line(ls, width)
            )
            return [top_line, r2]

        baked = bake_comet_box(
            width=width,
            height=_CARD_H,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=_inner,
            header_right=hr,
            header_right_style="dim",
        )
        return TeamPlacedCard(x, y, width, _CARD_H, working, baked, member=m)

    @staticmethod
    def _visual(
        eff: str,
        *,
        live: bool,
        working: bool,
        act_col: str | None,
        sleep: bool,
        ready_col: str = "default",
        bold_idle: bool = True,
        alert: bool = False,
        col_idle: bool = True,
    ) -> tuple[str, bool, str, str]:
        is_al = eff in ("auth_required", "quota_exhausted") or alert
        if eff == "failed":
            col, mut = COLOR_ROSE, False
        elif is_al:
            col, mut = COLOR_AMBER, False
        elif act_col is not None:
            col, mut = act_col, False
        elif sleep:
            col, mut = COLOR_LAVENDER, False
        elif eff == "paused":
            col, mut = COLOR_SLATE, False
        elif eff == "ready" and live:
            col, mut = ready_col, False
        else:
            col, mut = "default", True
        nst = "dim" if mut else ("bold" if (working or (bold_idle and eff != "paused")) else "")
        sst = (
            "dim"
            if mut
            else (
                COLOR_SLATE
                if eff == "paused"
                else (
                    f"bold {col}"
                    if ((working or is_al) and col != "default")
                    else (col if (col_idle and col != "default") else "")
                )
            )
        )
        return col, mut, nst, sst

    def _build_member_card(
        self,
        m: AgentMemberSnapshot,
        x: int,
        y: int,
        width: int,
        *,
        live: bool,
        completed: bool,
        standby: bool = False,
        reviews: int = 0,
        mode: str = "control",
    ) -> TeamPlacedCard:
        is_entry = mode == "control" and m.workgroup == "global"
        e_live = live or (standby and is_entry and m.state in ("ready", "running", "queued"))
        eff = effective_member_state(m.state, live=e_live, completed=completed)
        working, wait, sleep = (
            e_live and eff in ("running", "queued"),
            e_live and eff == "waiting",
            e_live and eff == "sleeping",
        )
        ref_due = (
            e_live
            and is_entry
            and m.rotation_recommended
            and not working
            and eff not in ({"auth_required"} | PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
        )
        rcol = (
            COLOR_LAVENDER
            if is_entry
            else (
                COLOR_SKY
                if (mode == "control" or m.workgroup == "watchdogs")
                else (COLOR_BLUE if m.workgroup == "knowledge" else COLOR_AMBER)
            )
        )
        col, mut, nst, sst = self._visual(
            eff,
            live=e_live,
            working=working,
            act_col=rcol if (e_live and (is_entry or working or wait)) else None,
            sleep=sleep,
            alert=ref_due,
            col_idle=(mode == "control" or wait or sleep),
        )
        probe = self._name_cell(m, nst, width, muted=mut)
        ib, rt = max(8, width - 4), Text(no_wrap=True)
        if mode == "aux" and (working or wait) and m.item_ids:
            rt.append(" ".join(f"#{e}" for e in m.item_ids[:2]), style=f"bold {rcol}")
        elif (
            mode == "aux"
            and m.workgroup == "watchdogs"
            and (cnt := max(reviews, m.delivered_count))
        ):
            fr, sr = (
                self.app.tr("{count} reports").format(count=cnt),
                self.app.tr("{count} checks").format(count=cnt),
            )
            rt.append(fr if probe.cell_len + cell_len(fr) + 2 <= ib else sr, style="dim")
        elif mode == "aux" and m.workgroup == "knowledge" and m.delivered_count > 0:
            rt.append(self.app.tr("{count} cards").format(count=m.delivered_count), style="dim")
        deferred = ""
        if (
            not (mode == "aux" and (working or wait) and m.item_ids)
            and rt.plain
            and probe.cell_len + rt.cell_len + 2 > ib
        ):
            deferred, rt = rt.plain, Text(no_wrap=True)
        top = (
            format_left_right_card_line(
                left=self._name_cell(m, nst, width, rt.cell_len, mut), right=rt, width=width
            )
            if rt.plain
            else padded_card_line(self._name_cell(m, nst, width, muted=mut), width)
        )
        sr = ""
        if ref_due:
            st = (
                self.app.tr("Compacted {count}x (press R to refresh)").format(
                    count=m.compaction_events
                )
                if m.compaction_events >= 1
                else self.app.tr("Context ceiling reached (press R to refresh)")
            )
        else:
            st = self.describe_member_activity(m, eff, completed=completed)
            if eff not in ("auth_required", "quota_exhausted"):
                if m.oversight_note:
                    st, sr = (
                        (f"{st}  {m.oversight_note}", "") if not working else (st, m.oversight_note)
                    )
                elif deferred:
                    sr = deferred
                elif reviews > 0 and not working and not rt.plain:
                    sr = self.app.tr("{count} reviews").format(count=reviews)
        return self._bake_member(
            m,
            x,
            y,
            width,
            color=col,
            muted=mut,
            working=working,
            eff=eff,
            top_line=top,
            status_txt=st,
            status_st=sst,
            status_right=sr,
        )

    def _build_stage_member(
        self,
        m: AgentMemberSnapshot,
        x: int,
        y: int,
        width: int,
        *,
        live: bool,
        completed: bool,
        is_exp: bool,
        reviews: int = 0,
    ) -> tuple[TeamPlacedCard, tuple[str, ...]]:
        eff = effective_member_state(m.state, live=live, completed=completed)
        working, qids, ib = (
            live and eff in ("running", "queued"),
            self.snapshot.queued_experiment_ids,
            max(12, width - 4),
        )
        if is_exp:
            wait = (
                live
                and not working
                and (eff == "waiting" or (m.monitoring_gpu and bool(m.item_ids)))
            )
            col, mut, nst, sst = self._visual(
                eff,
                live=live,
                working=working,
                act_col=COLOR_SKY if (live and (working or m.leased_units or wait)) else None,
                sleep=live and not working and not wait and eff == "sleeping",
                ready_col=COLOR_GREEN,
            )
            probe = self._name_cell(m, nst, width, muted=mut)
            item_b, u_str = " ".join(f"#{e}" for e in m.item_ids), ", ".join(m.leased_units)
            u_str = u_str[:11].rstrip("_-") + "…" if cell_len(u_str) > 12 else u_str
            is_paused = eff == "paused"
            cc, bc = (
                ("dim" if mut else (COLOR_SLATE if is_paused else COLOR_SKY)),
                ("dim" if mut else (COLOR_SLATE if is_paused else f"bold {COLOR_SKY}")),
            )
            rc, u_top = (
                Text(no_wrap=True),
                bool(
                    u_str
                    and probe.cell_len + cell_len(u_str) + cell_len(item_b) + (4 if item_b else 2)
                    <= ib
                ),
            )
            if u_top:
                rc.append(u_str, style=cc)
            if rc.plain and item_b:
                rc.append("  ", style="dim")
            if item_b:
                rc.append(item_b, style=bc)
            top = format_left_right_card_line(
                left=self._name_cell(m, nst, width, rc.cell_len, mut), right=rc, width=width
            )
            st = self.describe_member_activity(m, eff, completed=completed)
            sr = (
                (
                    self.app.tr("1 eval")
                    if m.delivered_count == 1
                    else self.app.tr("{count} evals").format(count=m.delivered_count)
                )
                if m.delivered_count > 0
                else ""
            )
            if (
                u_str
                and not u_top
                and 2 + cell_len(cnd := f"{st} ({u_str})") + (cell_len(sr) + 3 if sr else 0) <= ib
            ):
                st = cnd
            return self._bake_member(
                m,
                x,
                y,
                width,
                color=col,
                muted=mut,
                working=working,
                eff=eff,
                top_line=top,
                status_txt=st,
                status_st=sst,
                status_right=sr,
            ), m.item_ids

        iid = m.item_id
        aw_exp = live and m.slot_stage == "await_experiment" and iid is not None
        wait = live and (
            eff == "waiting"
            or aw_exp
            or (m.slot_stage == "blind_check" and iid is not None)
            or m.slot_stage == "await_closeout"
            or (
                (
                    m.workgroup == "supervisors"
                    or m.role == "Supervisor"
                    or m.slot_stage == "sleep_monitor_inner"
                )
                and eff in ("waiting", "sleeping")
                and iid is not None
            )
            or (not working and iid is not None and self._awaiting_conclusion(iid))
        )
        is_q = aw_exp and iid in qids
        act = COLOR_BLUE if working else (COLOR_AMBER if is_q else (COLOR_SKY if wait else None))
        col, mut, nst, sst = self._visual(
            eff,
            live=live,
            working=working,
            act_col=act,
            sleep=live and eff == "sleeping" and not wait,
            bold_idle=False,
        )
        probe = self._name_cell(m, nst, width, muted=mut)
        bst = (
            COLOR_AMBER
            if is_q
            else (
                COLOR_SKY
                if wait
                else (COLOR_SLATE if eff == "paused" else ("dim" if mut else f"bold {COLOR_BLUE}"))
            )
        )
        rc = Text(no_wrap=True)
        if m.item_ids:
            rc.append(" ".join(f"#{e}" for e in m.item_ids[:2]), style=bst)
            if m.parent_anchor_ids and m.workgroup == "explorers":
                pl = ",".join(f"#{p}" for p in m.parent_anchor_ids[:2]) + (
                    "…" if len(m.parent_anchor_ids) > 2 else ""
                )
                pt = f" 源自 {pl}" if self.app.language == "zh" else f" from {pl}"
                if probe.cell_len + rc.cell_len + cell_len(pt) + 2 <= ib:
                    rc.append(pt, style="dim")
        elif m.workgroup == "watchdogs" and (cnt := max(reviews, m.delivered_count)):
            fr, sr_t = (
                self.app.tr("{count} reports").format(count=cnt),
                self.app.tr("{count} checks").format(count=cnt),
            )
            rc.append(fr if probe.cell_len + cell_len(fr) + 2 <= ib else sr_t, style="dim")
        elif m.delivered_count > 0:
            tpl = (
                "{count} cards"
                if m.workgroup == "knowledge"
                else ("{count} reviewed" if m.workgroup == "checkers" else "{count} delivered")
            )
            rc.append(self.app.tr(tpl).format(count=m.delivered_count), style="dim")

        sr = ""
        if m.oversight_note and not working and not wait:
            sr = m.oversight_note
        elif reviews > 0 and not working and not wait and not rc.plain:
            sr = self.app.tr("{count} reviews").format(count=reviews)
        elif m.item_ids and m.delivered_count > 0:
            tpl = (
                "{count} reviewed"
                if m.workgroup == "checkers"
                else ("{count} cards" if m.workgroup == "knowledge" else "{count} done")
            )
            sr = self.app.tr(tpl).format(count=m.delivered_count)
        if not m.item_ids and rc.plain and not sr and probe.cell_len + rc.cell_len + 2 > ib:
            sr, rc = rc.plain, Text(no_wrap=True)

        top = format_left_right_card_line(
            left=self._name_cell(m, nst, width, rc.cell_len, mut), right=rc, width=width
        )
        wids = (
            m.item_ids if (working or wait or (m.workgroup != "explorers" and m.item_ids)) else ()
        )
        return self._bake_member(
            m,
            x,
            y,
            width,
            color=col,
            muted=mut,
            working=working,
            eff=eff,
            top_line=top,
            status_txt=self.describe_member_activity(m, eff, queued_ids=qids, completed=completed),
            status_st=sst,
            status_right=sr,
        ), wids

    def _name_cell(
        self,
        m: AgentMemberSnapshot,
        name_style: str,
        width: int,
        right_w: int = 0,
        muted: bool = False,
    ) -> Text:
        iw = max(8, width - 4)
        er = min(right_w, max(4, iw - max(8, iw // 2) - 2)) if right_w > 0 else 0
        av = iw if er <= 0 else max(6, iw - er - 2)
        if m.generation <= 1:
            base, shift = m.agent, ""
        else:
            pre, seat, _ = parse_member_seat_and_generation(m.agent)
            base = (
                m.agent
                if (m.agent == f"{pre}-{m.generation}" and not m.prior_agents)
                else (pre if (seat == 0 or m.agent == f"{pre}-{m.generation}") else f"{pre}-{seat}")
            )
            shift = (
                self.app.tr("Shift {gen}").format(gen=m.generation)
                if self.app.language == "zh"
                else f"G{m.generation}"
            )

        mw = _min_name_budget(base)
        fw = cell_len(base)
        show_sh = bool(shift) and (av - 1 - cell_len(shift) >= mw)
        rem_s = av - (1 + cell_len(shift) if show_sh else 0)
        steps = _format_team_member_steps_badge(
            m.tool_calls,
            language=self.app.language,
            max_cells=rem_s - fw - 1,
        )
        steps_w = (1 + cell_len(steps)) if steps else 0
        show_st = bool(steps)
        rem = rem_s - steps_w

        acct = m.account_label.strip() if (self._multi_acct and m.account_label) else ""
        chip = ""
        if acct:
            fh = format_compact_account_handle(
                acct, max_cells=max(24, rem), peer_labels=self._acct_peers
            )
            if fh and fw + 1 + cell_len(fh) <= rem:
                shown, chip = base, fh
            elif fw + 7 <= rem:
                shown, chip = (
                    base,
                    format_compact_account_handle(
                        acct, max_cells=rem - fw - 1, peer_labels=self._acct_peers
                    ),
                )
            elif mw + 7 <= rem:
                shown = _trunc_name(base, max(mw, rem - 1 - min(cell_len(fh) if fh else 10, 9)))
                chip = format_compact_account_handle(
                    acct, max_cells=rem - cell_len(shown) - 1, peer_labels=self._acct_peers
                )
            else:
                shown = _trunc_name(base, rem)
        else:
            shown = _trunc_name(base, rem)

        cell = Text(shown, style=name_style, no_wrap=True)
        if show_sh:
            pad = (
                "  "
                if (
                    cell.cell_len
                    + 2
                    + cell_len(shift)
                    + steps_w
                    + (1 + cell_len(chip) if chip else 0)
                    <= av
                )
                else " "
            )
            cell.append(f"{pad}{shift}", style="dim")
        if show_st:
            cell.append(f" {steps}", style="dim")
        if chip:
            cell.append(f" {chip}", style="dim" if muted else COLOR_SKY)
        return cell

    def _place_card(self, card: TeamPlacedCard) -> None:
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        reg = Region(card.x, card.y, card.width, card.height)
        if card.member is not None:
            self.member_regions[reg] = card.member
        elif card.context_card is not None:
            self.context_regions[reg] = card.context_card
        self.paint_card(card)

    async def on_click(self, event: events.Click) -> None:
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        pt = Offset(*self.click_doc_point(event))
        for reg, m in self.member_regions.items():
            if reg.contains_point(pt):
                await self.app.action_activate_team_member(
                    m.workgroup,
                    m.agent,
                    m.item_ids[0] if m.item_ids else "",
                    m.subworkflow_name,
                    m.prior_agents,
                )
                return
        for reg, ctx in self.context_regions.items():
            if reg.contains_point(pt) and ctx.click_action:
                await self.app.activate_team_context_action(ctx.click_action)
                return

    def paint_card(self, card: TeamPlacedCard) -> None:
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for off, ln in enumerate(card.baked.frame(tick)):
            self.box_lines[card.x, card.y + off] = (card.width, ln)

    def describe_member_activity(
        self,
        member: AgentMemberSnapshot,
        eff_state: str,
        *,
        queued_ids: tuple[str, ...] = (),
        completed: bool = False,
    ) -> str:
        """Translate `(role, eff_state, step, slot_stage, item_ids)` into a concise status label."""
        step, tr = member.step or "", self.app.tr
        it_tag = ", ".join(f"#{e}" for e in member.item_ids)
        if eff_state == "running":
            if step in _RUNNING_STEPS:
                lbl = tr(_RUNNING_STEPS[step])
            elif step in ("study", "study_framework", "study_primary", "study_environment"):
                lbl = tr(
                    "Preparing eval environment…"
                    if member.workgroup == "experimenters"
                    else (
                        "Auditing codebase & eval rules…"
                        if member.workgroup == "watchdogs"
                        else "Studying framework…"
                    )
                )
            elif step in (
                "work",
                "exploration",
                "implement_and_probe",
                "implement_slice_and_verify",
            ):
                lbl = (
                    tr("Implementing {item}…").format(item=it_tag)
                    if it_tag
                    else tr("Implementing…")
                )
            elif step in ("run_experiment", "check_experiments"):
                lbl = (
                    tr("Running {item}…").format(item=it_tag)
                    if it_tag
                    else tr(
                        "Running experiment…"
                        if step == "run_experiment"
                        else "Checking running experiments…"
                    )
                )
            elif step in ("conclude_exploration", "settle_turn"):
                lbl = (
                    tr("Concluding {item}…").format(item=it_tag)
                    if it_tag
                    else tr("Analyzing results…")
                )
            elif step in (
                "check_publication",
                "blind_check",
                "pass1_blind_technical_review",
                "pass2_craft_and_verdict",
                "check_workflow",
                "rsi_checker_pass1",
                "rsi_checker_pass2",
            ):
                lbl = (
                    tr("Auditing {item} publication…").format(item=it_tag)
                    if it_tag
                    else tr(
                        "Auditing workflow…"
                        if step == "check_workflow"
                        else "Auditing publication batch…"
                    )
                )
            elif step == "watchdog_review":
                lbl = tr(
                    "Inspecting target session…"
                    if self.snapshot.context_cards
                    else "Cross-branch review…"
                )
            elif step in ("evolve_or_observe", "supervise_workflow"):
                lbl = (
                    tr("Supervising {item}…").format(item=it_tag)
                    if it_tag
                    else tr(
                        "Evolving workflow…"
                        if step == "evolve_or_observe"
                        else "Supervising inner run…"
                    )
                )
            else:
                lbl = humanize_custom_step(step, it_tag) if step else tr("Running…")
            if member.active_subagents > 0:
                sub = (
                    tr("sub {active}/{limit}").format(
                        active=member.active_subagents, limit=member.max_subagents
                    )
                    if (member.max_subagents and member.max_subagents > 0)
                    else tr("sub {active}").format(active=member.active_subagents)
                )
                return f"{lbl} ({sub})"
            return lbl

        if eff_state == "auth_required":
            return (
                tr("Sign in required ({harnesses})").format(
                    harnesses=", ".join(self.snapshot.auth_required_harnesses)
                )
                if (member.workgroup == "global" and self.snapshot.auth_required_harnesses)
                else tr("Sign in required")
            )
        if eff_state == "quota_exhausted":
            return tr("Awaiting quota")

        if eff_state not in PAUSED_PANE_STATES:
            st = member.slot_stage
            if st == "await_closeout":
                return (
                    tr("Waiting on {item} closeout").format(item=it_tag)
                    if it_tag
                    else tr("Awaiting closeout")
                )
            if st == "await_experiment" and it_tag:
                if member.item_id in queued_ids:
                    return tr("{item} queued for experiment").format(item=it_tag)
                if member.item_id is not None and self._awaiting_conclusion(member.item_id):
                    return tr("{item} awaiting conclusion").format(item=it_tag)
                return tr("Waiting on {item} experiment").format(item=it_tag)
            if (st == "blind_check" or step == "blind_check") and it_tag:
                act_c = member.item_id is not None and any(
                    (m.workgroup == "checkers" or m.role == "Checker")
                    and m.state == "running"
                    and member.item_id in m.item_ids
                    for m in self.snapshot.members
                )
                return tr(
                    "Waiting on {item} review" if act_c else "{item} queued for review"
                ).format(item=it_tag)
            if (
                member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters"
            ) and it_tag:
                return tr("Monitoring {item}").format(item=it_tag)
            if (
                member.workgroup == "supervisors"
                or member.role == "Supervisor"
                or st == "sleep_monitor_inner"
            ) and eff_state in ("waiting", "sleeping"):
                return (
                    tr("Monitoring {item} inner run").format(item=it_tag)
                    if it_tag
                    else tr("Monitoring inner run")
                )
            if (
                st == "await_instruction"
                or (
                    (member.workgroup == "maintainers" or member.role == "Maintainer")
                    and eff_state == "sleeping"
                )
            ) and eff_state in ("waiting", "sleeping"):
                return (
                    tr("{item} awaiting instruction").format(item=it_tag)
                    if it_tag
                    else tr("Awaiting instruction")
                )
            if eff_state in ("waiting", "queued", "sleeping"):
                if it_tag and member.item_id is not None:
                    if self._awaiting_conclusion(member.item_id):
                        return tr("{item} awaiting conclusion").format(item=it_tag)
                    if (bi := self.app.effective_items_by_id.get(member.item_id)) is not None:
                        if bi.status in ("queued_for_experiment", "experimenting"):
                            return tr("Awaiting {item} eval").format(item=it_tag)
                        if bi.status == "pending_confirmation":
                            return tr("Awaiting {item} review").format(item=it_tag)
                    if (
                        eff_state == "queued"
                        or member.workgroup == "explorers"
                        or member.role == "Explorer"
                    ):
                        return tr("{item} awaiting slot").format(item=it_tag)
                if member.workgroup == "experimenters" or member.role == "Experimenter":
                    return (
                        tr("Awaiting {item} eval").format(item=f"#{queued_ids[0]}")
                        if queued_ids
                        else tr("Awaiting experiment queue")
                    )
                if member.workgroup == "checkers" or member.role == "Checker":
                    if ck_q := next(
                        (qs for wg, qs in self.snapshot.pool_queues if wg == "checkers"), ()
                    ):
                        tok = str(ck_q[0]).strip()
                        return tr("Awaiting {item} review").format(
                            item=tok if tok.startswith("#") else f"#{tok}"
                        )
                    return tr("Awaiting review queue")
                if member.workgroup == "watchdogs" or member.role == "Watchdog":
                    return tr("Oversight standby")
                if member.workgroup == "knowledge" or member.role == "Knowledge":
                    return tr("Awaiting curation batch")
                if eff_state != "sleeping":
                    return tr("Awaiting slot")
        return (
            tr("Finished")
            if (eff_state == "retired" and completed)
            else tr(_STATIC_STATES.get(eff_state, eff_state.capitalize()))
        )

    def _awaiting_conclusion(self, item_id: str) -> bool:
        if item_id in self.snapshot.pending_conclusion_ids:
            return True
        bi = self.app.effective_items_by_id.get(item_id)
        return bool(
            bi
            and bi.status in ("selecting", "exploring", "approved")
            and not bi.branch_stop_reason
            and has_current_round_evaluation(bi)
        )

    def vertical_pad_offset(self) -> int:
        vh = self.scrollable_content_region.height
        return (
            min(1, (vh - self.canvas_height) // 2)
            if (vh > self.canvas_height + 1 and self.canvas_height > 0)
            else 0
        )

    def build_canvas_row(self, y: int) -> Text:
        if y == _PAD_Y and self.header_row is not None:
            hdr = self.header_row.copy()
            hdr.truncate(self.canvas_width, overflow="ellipsis", pad=True)
            return hdr
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.box_lines,
            lambda cx, cy: self.wires.resolve_cell(
                cx, cy, base_style=COLOR_SKY, arrow_style=f"bold {COLOR_SKY}"
            ),
        )


class CoordinatorRefreshModal(ModalScreen[bool]):
    """Lightweight user-confirmation dialog for in-place lossless `Coordinator` session refresh."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", show=False),
        Binding("enter,r", "confirm", show=False),
    ]
    CSS = """
    CoordinatorRefreshModal {
        align: center middle; background: $background 78%;
        #coord-refresh-dialog { width: 72; max-width: 94%; height: auto; background: $background; color: $text; border: round #c27803; padding: 1 2; }
        #coord-refresh-title { text-style: bold; margin-bottom: 1; }
        #coord-refresh-body { margin-bottom: 1; }
        #coord-refresh-actions { height: 1; align-horizontal: right; }
        #coord-refresh-actions > Button { height: 1; min-height: 1; width: auto; min-width: 0; margin-left: 1; padding: 0; border: none !important; tint: transparent; text-style: bold; }
        #coord-refresh-confirm { padding: 0 1; background: #2563eb !important; color: #ffffff !important; }
        #coord-refresh-confirm:hover, #coord-refresh-confirm:focus { background: #1d4ed8 !important; color: #ffffff !important; }
        #coord-refresh-cancel { background: $background !important; color: $text-muted !important; }
        #coord-refresh-cancel:hover, #coord-refresh-cancel:focus { background: $background !important; color: $text !important; }
    }
    """

    def __init__(
        self, *, title_text: str, body_text: str, confirm_label: str, cancel_label: str
    ) -> None:
        super().__init__()
        self.title_text, self.body_text = title_text, body_text
        self.confirm_label, self.cancel_label = confirm_label, cancel_label

    def compose(self) -> ComposeResult:
        c = self.cancel_label.strip()
        cancel = c if (c.startswith("[") and c.endswith("]")) else f"[{c}]"
        with Vertical(id="coord-refresh-dialog"):
            yield Static(self.title_text, id="coord-refresh-title")
            yield Static(self.body_text, id="coord-refresh-body")
            with Horizontal(id="coord-refresh-actions"):
                yield Button(Text(cancel), id="coord-refresh-cancel")
                yield Button(Text(self.confirm_label.strip()), id="coord-refresh-confirm")

    @on(Button.Pressed, "#coord-refresh-confirm")
    def action_confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#coord-refresh-cancel")
    def action_cancel(self) -> None:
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


def _min_name_budget(name: str) -> int:
    head = parse_member_seat_and_generation(name)[0]
    return (
        (cell_len(name[len(head) :]) + max(1, cell_len(head[:1])) + 1)
        if (name.startswith(f"{head}-") and len(head) < len(name))
        else 4
    )


def _trunc_name(name: str, max_w: int) -> str:
    if cell_len(name) <= max_w:
        return name
    head = parse_member_seat_and_generation(name)[0]
    if (
        name.startswith(f"{head}-")
        and len(head) < len(name)
        and max_w >= cell_len(tail := name[len(head) :]) + 2
    ):
        ht = Text(head, no_wrap=True)
        ht.truncate(max_w - cell_len(tail), overflow="ellipsis")
        if ht.plain and ht.plain != "…":
            return f"{ht.plain}{tail}"
    ft = Text(name, no_wrap=True)
    ft.truncate(max_w, overflow="ellipsis")
    return ft.plain


def _collect_account_peers(snapshot: AgentTeamSnapshot) -> tuple[str, ...]:
    out, seen = [], set()

    def _add(raw: object) -> None:
        clean = "" if raw is None else str(raw).strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)

    for pool in snapshot.oauth_pools:
        by_id = {}
        for pid, lbl in pool.enabled_profiles:
            clean = "" if lbl is None else str(lbl).strip()
            if pid is not None and str(pid).strip() and clean:
                by_id[str(pid).strip()] = clean
            _add(clean)
        for _, apid in pool.assignments:
            ps = "" if apid is None else str(apid).strip()
            _add(by_id.get(ps) or ps)
    for m in snapshot.members:
        _add(m.account_label)
    return tuple(out)
