# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-agnostic 3-zone Agent Team topology canvas and Coordinator refresh confirmation modal.

`AgentTeamGraph` renders pre-computed `AgentTeamSnapshot` domain snapshots (from `team_snapshot.py`)
onto `VirtualizedCardCanvas` with O(1) pre-baked comet animations:
- Column 0 (`Control` / `Control & oversight`): `global` entry agent(s) plus auxiliary oversight or
  review sub-pools when three or more non-global pools are active.
- Columns `1..M`: horizontal role pools connected by orthogonal collaboration wires across `BUS_WIDTH`
  buses whenever two pools share an active `#ID` node or publish an `active_links` handoff.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

from rich.cells import cell_len, chop_cells
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.geometry import Offset, Region
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from forersi.agent_runtimes.usage_store import (
    infer_role_name,
    parse_member_seat_and_generation,
)

from .canvas_view import (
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
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    COLOR_SLATE,
    format_model_effort_badge,
)
from .resource_status import read_resource_telemetry
from .team_snapshot import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    QuotaNoticeSnapshot,
    build_agent_team_snapshot,
    count_working_members,
    effective_member_state,
    humanize_custom_step,
    layout_pool_columns,
    partition_team_workgroups,
    route_bus_wire,
)

__all__ = [
    "AgentMemberSnapshot",
    "AgentTeamGraph",
    "AgentTeamSnapshot",
    "CoordinatorRefreshModal",
    "QuotaNoticeSnapshot",
    "build_agent_team_snapshot",
]

TEAM_PAD_X = 2
TEAM_PAD_Y = 0
HEADER_ROWS = 1

CTRL_X = TEAM_PAD_X
CTRL_WIDTH = 32
WG_X = CTRL_X + CTRL_WIDTH + 3
WG_WIDTH = 40
BUS_X0 = WG_X + WG_WIDTH
BUS_WIDTH = 7
EXP_WIDTH = 40

TEAM_CARD_HEIGHT = 4
PENDING_BOX_HEIGHT = 3
TEAM_ROW_GAP = 1


@dataclass(slots=True)
class TeamPlacedCard:
    """Positioned team card holding its pre-baked static or animated `BakedCometBox`."""

    x: int
    y: int
    width: int
    height: int
    working: bool
    baked: BakedCometBox
    member: AgentMemberSnapshot | None = None
    painted_tick: int | None = field(default=None, repr=False)


class AgentTeamGraph(VirtualizedCardCanvas[TeamPlacedCard]):
    """Virtualized multi-pool canvas rendering any workflow or meta-workflow team topology."""

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; }
    """

    def __init__(self) -> None:
        """Initialize team wire buffers and snapshot state above `VirtualizedCardCanvas`."""
        super().__init__()
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.edge_h_cells: dict[tuple[int, int], int] = {}
        self.edge_v_cells: dict[tuple[int, int], int] = {}
        self.arrows_right: set[tuple[int, int]] = set()
        self.member_regions: dict[Region, AgentMemberSnapshot] = {}
        self.snapshot: AgentTeamSnapshot = AgentTeamSnapshot()
        self._multi_account_active: bool = False
        self._account_chip_by_key: dict[tuple[str, str], str] = {}

    def show_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        live: bool,
        completed: bool = False,
        standby_live: bool = False,
    ) -> None:
        """Partition pools data-driven into columns, bake cards, route collaboration wires, and flush."""
        old_size = (self.canvas_width, self.canvas_height)
        self.snapshot = snapshot
        distinct_profiles = {
            m.account_profile
            for m in snapshot.members
            if m.account_profile and m.state not in TERMINAL_PANE_STATES
        }
        self._multi_account_active = len(distinct_profiles) >= 2
        self._account_chip_by_key = (
            _build_account_chip_map(snapshot.members) if self._multi_account_active else {}
        )
        self.box_lines = {}
        self.edge_h_cells = {}
        self.edge_v_cells = {}
        self.arrows_right = set()
        self.cards = []
        self.active_nodes = []
        self.member_regions = {}
        self.header_row = None

        if not snapshot.members and snapshot.pending_explorer_slots <= 0:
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
        col0_aux_groups, stage_columns = layout_pool_columns(
            non_global_groups,
            control_pools=frozenset(snapshot.control_pools),
            active_links=snapshot.active_links,
        )

        author_by_item = dict(snapshot.experiment_authors)
        reports_by_agent = dict(snapshot.reports_by_agent)
        pool_queues_map: dict[str, tuple[str, ...]] = dict(snapshot.pool_queues)
        if snapshot.queued_experiment_ids:
            prefixed_exp = tuple(f"#{qid}" for qid in snapshot.queued_experiment_ids)
            existing_q = pool_queues_map.get("experimenters", ())
            pool_queues_map["experimenters"] = tuple(dict.fromkeys((*existing_q, *prefixed_exp)))

        ctrl_title_key = "Control & oversight" if col0_aux_groups else "Control"
        cards_top_y = TEAM_PAD_Y + HEADER_ROWS

        ctrl_y = cards_top_y
        for entry_member in global_members:
            card = self.build_control_column_card(
                entry_member,
                x=CTRL_X,
                y=ctrl_y,
                width=CTRL_WIDTH,
                live=live,
                completed=completed,
                standby_live=standby_live,
                review_count=reports_by_agent.get(entry_member.agent, 0),
                in_aux_pool=False,
            )
            self.place_card(card)
            ctrl_y += card.height + TEAM_ROW_GAP

        for aux_wg, aux_members in col0_aux_groups:
            busy_aux = count_working_members(aux_members, live=live, completed=completed)
            aux_title = self.format_pool_name(aux_wg, aux_members)
            aux_hdr = Text(
                f"{aux_title} {busy_aux}/{len(aux_members)}",
                style="bold dim",
                no_wrap=True,
            )
            aux_hdr.truncate(CTRL_WIDTH, overflow="ellipsis", pad=True)
            self.box_lines[CTRL_X, ctrl_y] = (CTRL_WIDTH, aux_hdr)
            ctrl_y += 1
            for aux_member in aux_members:
                fallback_reviews = (
                    snapshot.watchdog_review_count
                    if (aux_wg == "watchdogs" and len(aux_members) == 1)
                    else 0
                )
                aux_card = self.build_control_column_card(
                    aux_member,
                    x=CTRL_X,
                    y=ctrl_y,
                    width=CTRL_WIDTH,
                    live=live,
                    completed=completed,
                    review_count=reports_by_agent.get(aux_member.agent, fallback_reviews),
                    in_aux_pool=True,
                )
                self.place_card(aux_card)
                ctrl_y += aux_card.height + TEAM_ROW_GAP

        stage_headers: list[Text] = []
        prev_wg: str | None = None
        prev_bus_x0 = 0
        prev_mid_by_agent: dict[str, int] = {}
        prev_mid_by_item: dict[str, list[int]] = {}
        prev_all_mids: list[int] = []
        prev_has_working = False
        cur_col_x = WG_X

        for stage_idx, (col_wg, col_members) in enumerate(stage_columns):
            col_w = WG_WIDTH if stage_idx == 0 else EXP_WIDTH
            col_y = cards_top_y
            col_busy = 0
            cur_mid_by_agent: dict[str, int] = {}
            cur_mid_by_item: dict[str, list[int]] = {}
            cur_all_mids: list[int] = []
            cur_active_mids: list[int] = []
            bus_links: list[tuple[int, int]] = []
            seen_pairs: set[tuple[int, int]] = set()

            for member in col_members:
                card, tracked_ids = self.build_column_member_card(
                    member,
                    x=cur_col_x,
                    y=col_y,
                    width=col_w,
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
                cur_all_mids.append(mid_y)
                if card.working or tracked_ids:
                    cur_active_mids.append(mid_y)
                cur_mid_by_agent[member.agent] = mid_y
                for tid in tracked_ids:
                    cur_mid_by_item.setdefault(tid, []).append(mid_y)

                if stage_idx > 0 and live and tracked_ids:
                    for eid in tracked_ids:
                        src_mids = prev_mid_by_item.get(eid)
                        if (
                            not src_mids
                            and (author := author_by_item.get(eid))
                            and (author_mid := prev_mid_by_agent.get(author)) is not None
                        ):
                            src_mids = [author_mid]
                        for src_mid in src_mids or ():
                            pair = (src_mid, mid_y)
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                bus_links.append(pair)
                col_y += card.height + TEAM_ROW_GAP

            if col_wg == "explorers" and live and snapshot.pending_explorer_slots > 0:
                self.paint_pending_slots_box(
                    cur_col_x, col_y, col_w, snapshot.pending_explorer_slots
                )
                col_y += PENDING_BOX_HEIGHT + TEAM_ROW_GAP

            if (
                stage_idx > 0
                and live
                and not bus_links
                and prev_wg is not None
                and prev_all_mids
                and cur_all_mids
                and (cur_active_mids or prev_has_working)
                and (
                    (prev_wg, col_wg) in snapshot.active_links
                    or (col_wg, prev_wg) in snapshot.active_links
                )
            ):
                for dst_mid in cur_active_mids or cur_all_mids[:1]:
                    pair = (prev_all_mids[0], dst_mid)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        bus_links.append(pair)

            if stage_idx > 0 and bus_links:
                usable_tracks = max(1, BUS_WIDTH - 3)
                arrow_x = cur_col_x - 2
                for link_idx, (src_y, dst_y) in enumerate(bus_links):
                    pivot_x = prev_bus_x0 + 1 + (link_idx % usable_tracks)
                    self.arrows_right.add((arrow_x, dst_y))
                    route_bus_wire(
                        self.edge_h_cells,
                        self.edge_v_cells,
                        (prev_bus_x0, src_y),
                        (arrow_x - 1, dst_y),
                        pivot_x,
                    )

            stage_headers.append(
                self.format_pool_column_header(
                    col_wg,
                    col_members,
                    busy_count=col_busy,
                    width=col_w,
                    explorer_slots=snapshot.explorer_slots if col_wg == "explorers" else None,
                    ready_conclusion_ids=(
                        snapshot.pending_conclusion_ids if (live and col_wg == "explorers") else ()
                    ),
                    queued_tokens=pool_queues_map.get(col_wg, ()) if live else (),
                )
            )
            prev_wg = col_wg
            prev_bus_x0 = cur_col_x + col_w
            prev_mid_by_agent = cur_mid_by_agent
            prev_mid_by_item = cur_mid_by_item
            prev_all_mids = cur_all_mids
            prev_has_working = col_busy > 0
            cur_col_x = prev_bus_x0 + BUS_WIDTH

        self.header_row = self.build_zone_header_row(
            ctrl_title_key=ctrl_title_key,
            stage_headers=stage_headers,
        )

        max_right = max(
            (x + w for (x, _), (w, _) in self.box_lines.items()),
            default=0,
        )
        if self.header_row is not None:
            max_right = max(max_right, self.header_row.cell_len)
        max_bottom = max((y + 1 for _, y in self.box_lines), default=0)
        self.canvas_width = (max_right + TEAM_PAD_X) if max_right else 0
        self.canvas_height = max_bottom
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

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
        explorer_slots: tuple[int, int | str] | None,
        ready_conclusion_ids: tuple[str, ...],
        queued_tokens: tuple[str, ...],
    ) -> Text:
        """Build a column header cell showing pool title, active utilization, and queued items."""
        pool_name = self.format_pool_name(workgroup, members)
        if explorer_slots is not None:
            active_s, quota_s = explorer_slots
            quota_txt = "∞" if quota_s == "unlimited" else str(quota_s)
            base_title = f"{pool_name} {active_s}/{quota_txt}"
        elif members:
            base_title = f"{pool_name} {busy_count}/{len(members)}"
        else:
            base_title = pool_name

        cell = Text(base_title, style="bold dim", no_wrap=True)
        if ready_conclusion_ids:
            r_str = ", ".join(f"#{rid}" for rid in ready_conclusion_ids[:2])
            if len(ready_conclusion_ids) > 2:
                r_str += "…"
            cell.append(f"  {self.app.tr('To conclude')} {r_str}", style=COLOR_SKY)
        if queued_tokens:
            q_str = ", ".join(str(tok) for tok in queued_tokens[:2])
            if len(queued_tokens) > 2:
                q_str += "…"
            cell.append(f"  {self.app.tr('Queued')} {q_str}", style=COLOR_AMBER)
        if workgroup == "experimenters":
            res_snap = getattr(self.app, "resource_telemetry", None) or read_resource_telemetry(
                self.app.session_directory,
                self.app.items,
            )
            if res_snap.configured_count > 0:
                slot_txt = (
                    self.app.tr("Slots {busy}/{online} ({total})").format(
                        busy=res_snap.in_use_count,
                        online=res_snap.online_count,
                        total=res_snap.configured_count,
                    )
                    if res_snap.configured_count != res_snap.online_count
                    else self.app.tr("Slots {busy}/{online}").format(
                        busy=res_snap.in_use_count,
                        online=res_snap.online_count,
                    )
                )
                slot_style = COLOR_GREEN if res_snap.in_use_count > 0 else "dim"
                cell.append(f"  {slot_txt}", style=slot_style)
        cell.truncate(width, overflow="ellipsis", pad=True)
        return cell

    def build_zone_header_row(
        self,
        *,
        ctrl_title_key: str,
        stage_headers: Sequence[Text],
    ) -> Text:
        """Render row 0 titling Column 0 and all `1..M` stage pool columns."""
        row = Text(" " * CTRL_X, no_wrap=True)
        ctrl_cell = Text(self.app.tr(ctrl_title_key), style="bold dim", no_wrap=True)
        ctrl_cell.truncate(CTRL_WIDTH, overflow="ellipsis", pad=True)
        row.append_text(ctrl_cell)
        row.append(" " * max(1, WG_X - CTRL_X - CTRL_WIDTH))

        for idx, stage_hdr in enumerate(stage_headers):
            if idx > 0:
                row.append(" " * BUS_WIDTH)
            row.append_text(stage_hdr)
        return row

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
        """Build a Column 1/2 member card driven by member capabilities rather than hardcoded roles."""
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
    ) -> TeamPlacedCard:
        """Bake a 4-row team member card with `model ↗` rail badge and live spinner/comet state."""
        model_tag = format_model_effort_badge(
            member.model,
            member.effort,
            max_cells=max(8, width - 5),
        )
        base_glyph = {
            "failed": "✕",
            "auth_required": "!",
            "quota_exhausted": "!",
            "paused": "‖",
            "retired": "·",
            "completed": "✓",
        }.get(eff_state, "○")

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            status_row = padded_card_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width,
            )
            return [top_line, status_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_right=f"{model_tag} ↗" if model_tag else "↗",
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x,
            y=y,
            width=width,
            height=TEAM_CARD_HEIGHT,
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
        """Build a 4-row Column 0 entry or auxiliary oversight/review card."""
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
                COLOR_SKY if (not in_aux_pool or member.workgroup == "watchdogs") else COLOR_AMBER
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
        item_badge = (
            " ".join(f"#{eid}" for eid in member.item_ids)
            if (in_aux_pool and (working or is_waiting))
            else ""
        )
        right_badge = Text(item_badge, style=f"bold {role_color}", no_wrap=True)
        left_name = self._format_member_name_cell(
            member,
            name_style=name_style,
            width=width,
            right_width=right_badge.cell_len if in_aux_pool else 0,
        )
        top_line = (
            format_left_right_card_line(
                left=left_name,
                right=right_badge,
                width=width,
            )
            if in_aux_pool
            else padded_card_line(left_name, width)
        )
        if refresh_due:
            status_text = self.app.tr("Compacted {count}x (press R to refresh)").format(
                count=max(2, member.compaction_events)
            )
        else:
            status_text = self.describe_member_activity(member, eff_state)
            if (
                review_count > 0
                and not working
                and eff_state not in ("auth_required", "quota_exhausted")
            ):
                reviews_note = self.app.tr("{count} reviews").format(count=review_count)
                status_text = f"{status_text}  {reviews_note}"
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
        """Build a general pool worker card showing model, `#ID` badge, step, and optional review count."""
        ex_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and ex_state in ("running", "queued")
        item_id = member.item_id
        awaiting_exp = live and member.slot_stage == "await_experiment" and item_id is not None
        awaiting_review = live and member.slot_stage == "blind_check" and item_id is not None
        is_waiting = live and (ex_state == "waiting" or awaiting_exp or awaiting_review)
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
        item_badge = " ".join(f"#{eid}" for eid in member.item_ids[:2]) if member.item_ids else ""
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
        ex_label = self.describe_member_activity(member, ex_state, queued_ids=queued_ids)
        if review_count > 0 and not working and not is_waiting:
            ex_label = f"{ex_label}  {self.app.tr('{count} reviews').format(count=review_count)}"
        right_badge = Text(item_badge, style=badge_style, no_wrap=True)
        top_line = format_left_right_card_line(
            left=self._format_member_name_cell(
                member,
                name_style=name_style,
                width=width,
                right_width=right_badge.cell_len,
            ),
            right=right_badge,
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
        """Build a resource-leasing worker card showing model, compute leases, and active `#ID` runs."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        active_ids = member.item_ids
        working = live and eff_state in ("running", "queued")
        is_waiting = (
            live
            and not working
            and (eff_state == "waiting" or (member.monitoring_gpu and bool(active_ids)))
        )
        is_sleeping = live and not working and not is_waiting and eff_state == "sleeping"
        color, muted, name_style, status_style = self._resolve_member_card_visual(
            eff_state,
            live=live,
            working=working,
            active_color=COLOR_SKY
            if (live and (working or member.leased_units or is_waiting))
            else None,
            is_sleeping=is_sleeping,
            ready_color=COLOR_GREEN,
        )
        is_paused = eff_state == "paused"
        item_badge = " ".join(f"#{eid}" for eid in active_ids)
        units_str = ", ".join(member.leased_units)
        chip_color = "dim" if muted else (COLOR_SLATE if is_paused else COLOR_SKY)
        badge_color = "dim" if muted else (COLOR_SLATE if is_paused else f"bold {COLOR_SKY}")
        right_chip = Text(no_wrap=True)
        if units_str:
            right_chip.append(units_str, style=chip_color)
        if units_str and item_badge:
            right_chip.append("  ", style="dim")
        if item_badge:
            right_chip.append(item_badge, style=badge_color)

        top_line = format_left_right_card_line(
            left=self._format_member_name_cell(
                member,
                name_style=name_style,
                width=width,
                right_width=right_chip.cell_len,
            ),
            right=right_chip,
            width=width,
        )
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
            status_text=self.describe_member_activity(member, eff_state),
            status_style=status_style,
        )

    def _format_member_name_cell(
        self,
        member: AgentMemberSnapshot,
        *,
        name_style: str,
        width: int,
        right_width: int = 0,
    ) -> Text:
        """Render `member.agent`, live `tool_calls` step count, and `@account` chip within card budget."""
        inner_w = max(8, width - 4)
        eff_right_w = (
            min(right_width, max(4, inner_w - max(8, inner_w // 2) - 2)) if right_width > 0 else 0
        )
        avail = inner_w if eff_right_w <= 0 else max(6, inner_w - eff_right_w - 2)
        min_name_w = _min_member_name_budget(member.agent)
        steps_str = str(member.tool_calls) if member.tool_calls > 0 else ""
        show_steps = bool(steps_str) and (avail - 1 - len(steps_str) >= min_name_w)
        rem_w = avail - (1 + len(steps_str) if show_steps else 0)

        short_acct = ""
        if self._multi_account_active and member.account_label:
            raw_acct = member.account_label.strip()
            if raw_acct:
                chip_key = (member.account_profile or raw_acct, raw_acct)
                short_acct = self._account_chip_by_key.get(chip_key) or _format_single_account_chip(
                    raw_acct
                )

        shown_chip = ""
        if short_acct:
            full_name_w = Text(member.agent, no_wrap=True).cell_len
            full_chip_total = 2 + cell_len(short_acct)
            min_chip_total = 2 + _min_account_chip_cells(short_acct)
            if full_name_w + full_chip_total <= rem_w:
                shown_name = member.agent
                shown_chip = short_acct
            elif full_name_w + min_chip_total <= rem_w:
                shown_name = member.agent
                shown_chip = _fit_account_chip_to_budget(short_acct, rem_w - full_name_w - 2)
            elif min_name_w + min_chip_total <= rem_w:
                preferred_chip_total = min(full_chip_total, max(min_chip_total, 7))
                name_budget = max(min_name_w, rem_w - preferred_chip_total)
                shown_name = _truncate_member_name_preserving_seat(member.agent, name_budget)
                shown_name_w = Text(shown_name, no_wrap=True).cell_len
                shown_chip = _fit_account_chip_to_budget(short_acct, rem_w - shown_name_w - 2)
            else:
                shown_name = _truncate_member_name_preserving_seat(member.agent, rem_w)
        else:
            shown_name = _truncate_member_name_preserving_seat(member.agent, rem_w)

        name_cell = Text(shown_name, style=name_style, no_wrap=True)
        if show_steps:
            name_cell.append(f" {steps_str}", style="dim")
        if shown_chip:
            name_cell.append(f" @{shown_chip}", style="dim")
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
        if card.member is not None:
            self.member_regions[Region(card.x, card.y, card.width, card.height)] = card.member
        self.paint_card(card)

    async def on_click(self, event: events.Click) -> None:
        """Focus the clicked team member's terminal pane (or jump to its active node)."""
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
                )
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
                "check_reference_adoption": self.app.tr("Reviewing reference adoption…"),
                "adopt_reference": self.app.tr("Reviewing reference adoption…"),
                "select_direction": self.app.tr("Selecting direction…"),
                "exploration": implement_label,
                "implement_and_probe": implement_label,
                "run_experiment": (
                    self.app.tr("Running {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Running experiment…")
                ),
                "check_experiments": self.app.tr("Checking running experiments…"),
                "conclude_exploration": (
                    self.app.tr("Concluding {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Analyzing results…")
                ),
                "check_publication": blind_check_label,
                "check_knowledge": blind_check_label,
                "blind_check": blind_check_label,
                "curate_batch": self.app.tr("Curating knowledge…"),
                "distill_reference": self.app.tr("Distilling reference knowledge…"),
                "survey_and_screen": self.app.tr("Surveying primary sources…"),
                "author_knowledge": self.app.tr("Authoring knowledge cards…"),
                "check_workflow": (
                    self.app.tr("Auditing {item} publication…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing workflow…")
                ),
                "review_workflow": self.app.tr("Cross-branch review…"),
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

        if eff_state == "auth_required":
            if member.workgroup == "global" and self.snapshot.auth_required_harnesses:
                return self.app.tr("Sign in required ({harnesses})").format(
                    harnesses=", ".join(self.snapshot.auth_required_harnesses)
                )
            return self.app.tr("Sign in required")

        if eff_state not in PAUSED_PANE_STATES:
            if member.slot_stage == "await_experiment" and item_tag:
                if member.item_id in queued_ids:
                    return self.app.tr("Queued {item}").format(item=item_tag)
                return self.app.tr("Waiting on {item} experiment").format(item=item_tag)
            if member.slot_stage == "blind_check" and item_tag:
                return self.app.tr("Waiting on {item} review").format(item=item_tag)
            if (
                member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters"
            ) and item_tag:
                return self.app.tr("Monitoring {item}").format(item=item_tag)
            if member.workgroup == "supervisors" and eff_state == "waiting":
                if item_tag:
                    return self.app.tr("Monitoring {item}").format(item=item_tag)
                return self.app.tr("Monitoring inner run")

        state_labels = {
            "ready": "Ready",
            "queued": "Queued",
            "auth_required": "Sign in required",
            "quota_exhausted": "Quota exhausted",
            "waiting": "Waiting",
            "sleeping": "Idle",
            "paused": "Paused",
            "retired": "Retired",
            "failed": "Failed",
        }
        return self.app.tr(state_labels.get(eff_state, eff_state.capitalize()))

    def vertical_pad_offset(self) -> int:
        """Keep top header anchored cleanly with a 0 or centered offset on tall viewports."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height + 1 and self.canvas_height > 0:
            return min(1, (view_h - self.canvas_height) // 2)
        return 0

    def resolve_wire_cell(self, x: int, y: int) -> tuple[str, str | None]:
        """Return `(glyph, style)` for team bus wire cell `(x, y)`."""
        if (x, y) in self.arrows_right:
            return ARROWHEAD, f"bold {COLOR_SKY}"
        h_mask = self.edge_h_cells.get((x, y), 0)
        v_mask = self.edge_v_cells.get((x, y), 0)
        if h_mask == (LINE_LEFT | LINE_RIGHT) and v_mask == (LINE_UP | LINE_DOWN):
            return BRIDGE_CROSS_GLYPH, COLOR_SKY
        if mask := (h_mask | v_mask):
            return BOX_LINE_GLYPHS.get(mask, " "), COLOR_SKY
        return " ", None

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across zone headers, boxes, and live `#ID` wires."""
        if y == TEAM_PAD_Y and self.header_row is not None:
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


def _min_account_chip_cells(chip: str) -> int:
    """Return the minimum cell width needed to keep `chip`'s disambiguating tail readable."""
    chip_w = cell_len(chip)
    if chip_w <= 2:
        return max(1, chip_w)
    for sep in (":", "-"):
        if sep in chip:
            _, tail = chip.rsplit(sep, 1)
            if tail:
                return min(chip_w, cell_len(tail) + 2)
    return min(chip_w, 3)


def _longest_common_prefix_len(strings: Sequence[str]) -> int:
    """Return the character length of the common prefix shared across `strings`."""
    if not strings:
        return 0
    first = strings[0]
    limit = min(len(s) for s in strings)
    idx = 0
    while idx < limit and all(s[idx] == first[idx] for s in strings[1:]):
        idx += 1
    return idx


_CHIP_STRIP_CHARS = " \t._-+:/\\()[]{}（）【】"
_BRACKET_OPEN_RE = re.compile(r"[\(\[\{（【]")
_LEADING_BRACKET_RE = re.compile(r"^[\(\[\{（【]([^\)\]\}）】]*)[\)\]\}）】]\s*(.+)$")
_CHIP_WHITESPACE_OR_BRACKET_RE = re.compile(r"[\s\(\)\[\]\{\}（）【】]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")


def _chop_display_cells(text: str, max_cells: int) -> str:
    """Slice `text` to at most `max_cells` terminal columns without splitting wide CJK characters."""
    if max_cells <= 0 or not text:
        return ""
    if cell_len(text) <= max_cells:
        return text
    chunks = chop_cells(text, width=max_cells)
    return chunks[0] if chunks else ""


def _trim_chip_punctuation(text: str) -> str:
    """Strip dangling leading or trailing separators and bracket characters left by slicing."""
    return text.strip(_CHIP_STRIP_CHARS)


def _sanitize_chip_atom(text: str) -> str:
    """Collapse internal whitespace or bracket runs to `-` and trim boundary punctuation."""
    collapsed = _CHIP_WHITESPACE_OR_BRACKET_RE.sub("-", text.strip())
    collapsed = _MULTI_HYPHEN_RE.sub("-", collapsed)
    return _trim_chip_punctuation(collapsed)


def _split_account_label_parts(raw_label: str) -> tuple[str, str, str]:
    """Split a non-`API ` account label into bracket-free `(stem, domain, note)` components."""
    main = raw_label.strip()
    notes: list[str] = []
    while leading := _LEADING_BRACKET_RE.match(main):
        lead_note, rest = leading.group(1).strip(), leading.group(2).strip()
        if not rest:
            break
        if lead_note:
            notes.append(lead_note)
        main = rest
    if bracket_match := _BRACKET_OPEN_RE.search(main):
        before = main[: bracket_match.start()].strip()
        after = main[bracket_match.start() :].strip()
        if before:
            main = before
            if after:
                notes.append(after)
        else:
            main = _CHIP_WHITESPACE_OR_BRACKET_RE.sub("", after)
    if "@" in main:
        local_part, domain_part = main.split("@", 1)
        stem = _sanitize_chip_atom(local_part)
        domain = _sanitize_chip_atom(domain_part)
    else:
        stem = _sanitize_chip_atom(main)
        domain = ""
    note = _sanitize_chip_atom("-".join(notes))
    if not stem:
        stem = _sanitize_chip_atom(raw_label) or "acct"
    return (stem, domain, note)


def _compose_head_tail_chip(
    stem: str,
    tail: str,
    *,
    max_cells: int,
    max_tail_cells: int = 4,
) -> str:
    """Combine `stem` prefix and `tail` disambiguator within `max_cells` terminal columns."""
    clean_tail = _trim_chip_punctuation(
        _chop_display_cells(
            _sanitize_chip_atom(tail),
            min(max_tail_cells, max(1, max_cells - 3)),
        )
    )
    if not clean_tail:
        chopped = _chop_display_cells(stem, max_cells)
        return _trim_chip_punctuation(chopped) or chopped
    head_budget = max(2, max_cells - 1 - cell_len(clean_tail))
    head = _trim_chip_punctuation(_chop_display_cells(stem, head_budget))
    return f"{head}-{clean_tail}" if head else clean_tail


def _fit_account_chip_to_budget(chip: str, max_cells: int) -> str:
    """Fit `chip` into `max_cells` columns while preserving any `-tail` or `:tail` disambiguator."""
    if max_cells <= 0 or not chip:
        return ""
    if cell_len(chip) <= max_cells:
        return chip
    for sep in (":", "-"):
        if sep in chip:
            head, tail = chip.rsplit(sep, 1)
            tail_w = cell_len(tail)
            if tail and tail_w + 2 <= max_cells:
                head_trimmed = _trim_chip_punctuation(
                    _chop_display_cells(head, max_cells - 1 - tail_w)
                )
                if head_trimmed:
                    return f"{head_trimmed}{sep}{tail}"
            if tail and tail_w <= max_cells:
                return tail
    chopped = _chop_display_cells(chip, max_cells)
    return _trim_chip_punctuation(chopped) or chopped


def _format_single_account_chip(raw_label: str, *, max_cells: int = 9) -> str:
    """Format one account or API-key label within `max_cells` terminal columns."""
    cleaned = raw_label.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("API "):
        key_body = _sanitize_chip_atom(cleaned.removeprefix("API ").strip())
        if cell_len(key_body) <= max_cells:
            return key_body
        if ":" in key_body:
            prov, tail = key_body.split(":", 1)
            short_tail = tail[-4:] if len(tail) >= 4 else tail
            prov_budget = max(2, max_cells - 1 - cell_len(short_tail))
            prov_head = _trim_chip_punctuation(_chop_display_cells(prov, prov_budget))
            return f"{prov_head}:{short_tail}" if prov_head else short_tail
        return _trim_chip_punctuation(_chop_display_cells(key_body, max_cells))
    stem, _, _ = _split_account_label_parts(cleaned)
    chopped = _chop_display_cells(stem, max_cells)
    return _trim_chip_punctuation(chopped) or chopped


def _lcp_non_digit_boundary(items: Sequence[str]) -> int:
    """Return the common case-insensitive prefix length of `items`, backing off split numbers."""
    lcp = _longest_common_prefix_len([item.lower() for item in items])
    while lcp > 0 and items[0][lcp - 1].isdigit():
        lcp -= 1
    return lcp


def _build_account_chip_map(
    members: Sequence[AgentMemberSnapshot],
    *,
    max_cells: int = 9,
) -> dict[tuple[str, str], str]:
    """Compute collision-free `@account` short chips across concurrent multi-account team cards."""
    chips: dict[tuple[str, str], str] = {}
    email_entries: dict[tuple[str, str], tuple[str, str, str]] = {}
    for member in members:
        raw_label = (member.account_label or "").strip()
        if not raw_label:
            continue
        key = (member.account_profile or raw_label, raw_label)
        if key in chips:
            continue
        chips[key] = _format_single_account_chip(raw_label, max_cells=max_cells)
        if not raw_label.startswith("API "):
            email_entries[key] = _split_account_label_parts(raw_label)

    for _ in range(max(2, len(email_entries))):
        by_chip: dict[str, list[tuple[str, str]]] = {}
        for key in email_entries:
            if cur := chips.get(key, ""):
                by_chip.setdefault(cur.lower(), []).append(key)
        progressed = False
        for group_keys in by_chip.values():
            if len(group_keys) < 2:
                continue
            stems = [email_entries[k][0] for k in group_keys]
            domains = [email_entries[k][1] for k in group_keys]
            notes = [email_entries[k][2] for k in group_keys]
            pids = [_sanitize_chip_atom(k[0].removeprefix("acct-")) for k in group_keys]
            dom_stems = [d.split(".", 1)[0] for d in domains]
            target_doms = dom_stems if len({d.lower() for d in dom_stems}) > 1 else domains

            candidates: list[tuple[list[str], int]] = []
            if len({s.lower() for s in stems}) > 1:
                lcp = _lcp_non_digit_boundary(stems)
                candidates.append(([s[lcp:] for s in stems], 4))
            if len({d.lower() for d in target_doms}) > 1:
                dom_lcp = _lcp_non_digit_boundary(target_doms)
                candidates.append(([d[dom_lcp:] for d in target_doms], 3))
            if len({n.lower() for n in notes}) > 1:
                non_empty = [n for n in notes if n]
                note_lcp = _lcp_non_digit_boundary(non_empty) if len(non_empty) >= 2 else 0
                candidates.append(([n[note_lcp:] if n else "" for n in notes], 3))
            if len({p.lower() for p in pids}) > 1:
                pid_lcp = _lcp_non_digit_boundary(pids)
                candidates.append(([p[pid_lcp:] for p in pids], 3))

            for tails, tail_budget in candidates:
                proposed = {
                    k: _compose_head_tail_chip(
                        email_entries[k][0],
                        tail,
                        max_cells=max_cells,
                        max_tail_cells=tail_budget,
                    )
                    for k, tail in zip(group_keys, tails, strict=True)
                }
                if len({val.lower() for val in proposed.values()}) > 1:
                    chips.update(proposed)
                    progressed = True
                    break
        if not progressed:
            break

    final_groups: dict[str, list[tuple[str, str]]] = {}
    for key, val in chips.items():
        if val:
            final_groups.setdefault(val.lower(), []).append(key)
    for group_keys in final_groups.values():
        if len(group_keys) < 2:
            continue
        for idx, key in enumerate(group_keys, start=1):
            base_stem = email_entries[key][0] if key in email_entries else chips[key]
            chips[key] = _compose_head_tail_chip(
                base_stem,
                str(idx),
                max_cells=max_cells,
                max_tail_cells=3,
            )
    return chips
