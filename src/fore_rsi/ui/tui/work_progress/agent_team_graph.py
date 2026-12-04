# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Virtualized 3-zone Agent Team topology canvas with pre-baked O(1) comet animations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.geometry import Region, Size
from textual.scroll_view import ScrollView
from textual.strip import Strip
from textual.timer import Timer

from .exploration_graph import (
    ANIMATION_INTERVAL_SECONDS,
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    BakedCometBox,
    CanvasSurfaceProxy,
    bake_comet_box,
    node_midpoint,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "AgentMemberSnapshot",
    "AgentTeamGraph",
    "AgentTeamSnapshot",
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
EXP_X = BUS_X0 + BUS_WIDTH
EXP_WIDTH = 34

TEAM_CARD_HEIGHT = 4
PENDING_BOX_HEIGHT = 3
TEAM_ROW_GAP = 1


@dataclass(frozen=True, slots=True)
class AgentMemberSnapshot:
    """Immutable view of one live or checkpointed workflow agent for `AgentTeamGraph`."""

    workgroup: str
    agent: str
    role: str
    state: str
    step: str | None = None
    model: str | None = None
    effort: str | None = None
    item_id: str | None = None
    item_ids: tuple[str, ...] = ()
    group_stage: str | None = None
    leased_units: tuple[str, ...] = ()
    monitoring_gpu: bool = False
    active_subagents: int = 0
    max_subagents: int | None = None


@dataclass(frozen=True, slots=True)
class AgentTeamSnapshot:
    """Complete team topology snapshot combining `agent_states.json`, `checkpoint.json`, and pool."""

    members: tuple[AgentMemberSnapshot, ...] = ()
    pending_explorer_slots: int = 0
    explorer_slots: tuple[int, int | str] | None = None
    queued_experiment_ids: tuple[str, ...] = ()
    watchdog_review_count: int = 0


@dataclass(slots=True)
class TeamPlacedCard:
    """Positioned 3-zone team card holding its pre-baked static or animated `BakedCometBox`."""

    x: int
    y: int
    width: int
    height: int
    working: bool
    baked: BakedCometBox
    painted_tick: int | None = field(default=None, repr=False)


class AgentTeamGraph(ScrollView):
    """Virtualized 3-zone canvas rendering ForeRSI's Control, Exploration Workgroups, and Experiment Pool.

    Zones fit side-by-side inside a standard 120-col pane without horizontal scrolling:
        Zone 0 (`Control & oversight`, x=2, w=32)  : `coordinator`, `watchdog-1`, & shared `Review pool`
        Zone 1 (`Exploration groups`, x=37, w=40)  : `workgroup-k` cards (`explorer-k`, or paired `+ checker-k`)
        Bus    (`x=77..82`, w=6)                   : live `#ID` wires for actively running experiments
        Zone 2 (`Experiment pool`, x=83, w=35)     : resident `experimenter-1..M` workers & GPU leases

    Uses `ScrollView` line virtualization (`render_line`), cached per-row `Strip`s, pre-baked
    `BakedCometBox` frames, and viewport culling so animation ticks run in O(visible_rows).
    """

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; }
    """

    def __init__(self) -> None:
        """Initialize empty canvas buffers, Strip cache, and paused animation timer."""
        super().__init__()
        self.canvas_surface = CanvasSurfaceProxy(self)
        self.canvas_width = 0
        self.canvas_height = 0
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.edge_h_cells: dict[tuple[int, int], int] = {}
        self.edge_v_cells: dict[tuple[int, int], int] = {}
        self.arrows_right: set[tuple[int, int]] = set()
        self.cards: list[TeamPlacedCard] = []
        self.active_nodes: list[TeamPlacedCard] = []
        self.canvas_rows: list[Text] = []
        self.row_strips: list[Strip | None] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active cards are visible."""
        super().on_mount()
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    def show_team(
        self,
        snapshot: AgentTeamSnapshot,
        *,
        live: bool,
        completed: bool = False,
    ) -> None:
        """Lay out the 3 zones, pre-bake card frames, route live `#ID` experiment wires, and flush."""
        old_size = (self.canvas_width, self.canvas_height)
        self.box_lines = {}
        self.edge_h_cells = {}
        self.edge_v_cells = {}
        self.arrows_right = set()
        self.cards = []
        self.active_nodes = []
        self.header_row = None

        if not snapshot.members and snapshot.pending_explorer_slots <= 0:
            self.canvas_width = 0
            self.canvas_height = 0
            self.canvas_rows = []
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=old_size != (0, 0))
            return

        coordinators = [m for m in snapshot.members if m.role == "Coordinator"]
        watchdogs = sorted(
            (m for m in snapshot.members if m.role == "Watchdog"),
            key=lambda m: member_number_key(m.agent),
        )
        pool_checkers = sorted(
            (m for m in snapshot.members if m.role == "Checker" and m.workgroup == "checkers"),
            key=lambda m: member_number_key(m.agent),
        )
        experimenters = sorted(
            (m for m in snapshot.members if m.role == "Experimenter"),
            key=lambda m: member_number_key(m.agent),
        )
        workgroups: dict[str, dict[str, AgentMemberSnapshot]] = {}
        for m in snapshot.members:
            if m.role == "Explorer" or (m.role == "Checker" and m.workgroup != "checkers"):
                workgroups.setdefault(m.workgroup, {})[m.role] = m
        ordered_wg_names = sorted(workgroups, key=member_number_key)

        shared_model = resolve_uniform_model_tag(snapshot.members)
        ctrl_title = Text(self.app.tr("Control & oversight"))
        if ctrl_title.cell_len + Text(shared_model).cell_len + 3 > CTRL_WIDTH + 2:
            shared_model = ""
        cards_top_y = TEAM_PAD_Y + HEADER_ROWS

        # Zone 0: Control & oversight (`coordinator` + `watchdog-N`) and shared `Review pool` (`checkers`).
        ctrl_y = cards_top_y
        for coord in coordinators:
            card = self.build_singleton_card(
                coord,
                x=CTRL_X,
                y=ctrl_y,
                width=CTRL_WIDTH,
                live=live,
                completed=completed,
                shared_model=shared_model,
                watchdog_reviews=snapshot.watchdog_review_count,
            )
            self.place_card(card)
            ctrl_y += card.height + TEAM_ROW_GAP

        for wd in watchdogs:
            card = self.build_singleton_card(
                wd,
                x=CTRL_X,
                y=ctrl_y,
                width=CTRL_WIDTH,
                live=live,
                completed=completed,
                shared_model=shared_model,
                watchdog_reviews=snapshot.watchdog_review_count,
            )
            self.place_card(card)
            ctrl_y += card.height + TEAM_ROW_GAP

        if pool_checkers:
            busy_ck_count = sum(
                1
                for ck in pool_checkers
                if live
                and effective_member_state(ck.state, live=live, completed=completed)
                in ("running", "queued")
            )
            ck_hdr = Text(
                f"{self.app.tr('Review pool')} {busy_ck_count}/{len(pool_checkers)}",
                style="bold dim",
                no_wrap=True,
            )
            ck_hdr.truncate(CTRL_WIDTH, overflow="ellipsis", pad=True)
            self.box_lines[CTRL_X, ctrl_y] = (CTRL_WIDTH, ck_hdr)
            ctrl_y += 1
            for ck_member in pool_checkers:
                ck_card = self.build_checker_card(
                    ck_member,
                    x=CTRL_X,
                    y=ctrl_y,
                    width=CTRL_WIDTH,
                    live=live,
                    completed=completed,
                    shared_model=shared_model,
                )
                self.place_card(ck_card)
                ctrl_y += ck_card.height + TEAM_ROW_GAP

        # Zone 1: Exploration workgroups (`explorer-k`, or legacy paired `explorer-k` + `checker-k`).
        wg_y = cards_top_y
        wg_mid_by_item: dict[str, list[int]] = {}
        for wg_name in ordered_wg_names:
            pair = workgroups[wg_name]
            wg_card, wg_item_id = self.build_workgroup_card(
                wg_name,
                pair.get("Explorer"),
                pair.get("Checker"),
                x=WG_X,
                y=wg_y,
                width=WG_WIDTH,
                live=live,
                completed=completed,
                queued_ids=snapshot.queued_experiment_ids,
                shared_model=shared_model,
            )
            self.place_card(wg_card)
            if wg_item_id is not None:
                wg_mid_by_item.setdefault(wg_item_id, []).append(node_midpoint(wg_y, wg_card.height))
            wg_y += wg_card.height + TEAM_ROW_GAP

        if live and snapshot.pending_explorer_slots > 0:
            self.paint_pending_slots_box(WG_X, wg_y, WG_WIDTH, snapshot.pending_explorer_slots)
            wg_y += PENDING_BOX_HEIGHT + TEAM_ROW_GAP

        # Zone 2: Resident Experiment pool (`experimenter-1..M`) + live `#ID` experiment connectors.
        exp_y = cards_top_y
        live_links: list[tuple[int, int]] = []
        busy_exp_count = 0
        for exp_member in experimenters:
            exp_card = self.build_experimenter_card(
                exp_member,
                x=EXP_X,
                y=exp_y,
                width=EXP_WIDTH,
                live=live,
                completed=completed,
                shared_model=shared_model,
            )
            if exp_card.working:
                busy_exp_count += 1
            self.place_card(exp_card)
            exp_mid = node_midpoint(exp_y, exp_card.height)
            active_exp_ids = exp_member.item_ids or (
                (exp_member.item_id,) if exp_member.item_id is not None else ()
            )
            if live and active_exp_ids:
                for eid in active_exp_ids:
                    for src_mid in wg_mid_by_item.get(eid, ()):
                        live_links.append((src_mid, exp_mid))
            exp_y += exp_card.height + TEAM_ROW_GAP

        # Route clean per-experiment wires across the 6-col bus (`BUS_X0 .. EXP_X - 1`).
        usable_tracks = max(1, BUS_WIDTH - 3)
        for idx, (src_y, dst_y) in enumerate(live_links):
            pivot_x = BUS_X0 + 1 + (idx % usable_tracks)
            arrow_x = EXP_X - 2
            self.arrows_right.add((arrow_x, dst_y))
            route_bus_wire(
                self.edge_h_cells,
                self.edge_v_cells,
                (BUS_X0, src_y),
                (arrow_x - 1, dst_y),
                pivot_x,
            )

        has_wg_col = bool(ordered_wg_names or (live and snapshot.pending_explorer_slots > 0))
        has_exp_col = bool(experimenters)
        self.header_row = self.build_zone_header_row(
            shared_model=shared_model,
            wg_count=len(ordered_wg_names),
            explorer_slots=snapshot.explorer_slots,
            has_wg_col=has_wg_col,
            exp_busy=busy_exp_count,
            exp_total=len(experimenters),
            queued_ids=snapshot.queued_experiment_ids if live else (),
            has_exp_col=has_exp_col,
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

    def build_zone_header_row(
        self,
        *,
        shared_model: str,
        wg_count: int,
        explorer_slots: tuple[int, int | str] | None,
        has_wg_col: bool,
        exp_busy: int,
        exp_total: int,
        queued_ids: tuple[str, ...],
        has_exp_col: bool,
    ) -> Text:
        """Render row 0 titling the 3 functional zones with live utilization counts."""
        row = Text(" " * CTRL_X, no_wrap=True)

        ctrl_title = self.app.tr("Control & oversight")
        ctrl_cell = Text(ctrl_title, style="bold dim", no_wrap=True)
        if shared_model:
            ctrl_cell.append(f" · {shared_model}", style="dim")
        ctrl_cell.truncate(WG_X - CTRL_X - 1, overflow="ellipsis", pad=True)
        row.append_text(ctrl_cell)
        row.append(" ")

        if has_wg_col:
            if explorer_slots is not None:
                active_s, quota_s = explorer_slots
                quota_txt = "∞" if quota_s == "unlimited" else str(quota_s)
                wg_title = f"{self.app.tr('Exploration groups')} {active_s}/{quota_txt}"
            else:
                wg_title = f"{self.app.tr('Exploration groups')} ({wg_count})"
            wg_cell = Text(wg_title, style="bold dim", no_wrap=True)
            wg_cell.truncate(WG_WIDTH, overflow="ellipsis", pad=True)
            row.append_text(wg_cell)
            if has_exp_col:
                row.append(" " * BUS_WIDTH)

        if has_exp_col:
            exp_title = f"{self.app.tr('Experiment pool')} {exp_busy}/{exp_total}"
            exp_cell = Text(exp_title, style="bold dim", no_wrap=True)
            if queued_ids:
                q_str = ", ".join(f"#{qid}" for qid in queued_ids[:2])
                if len(queued_ids) > 2:
                    q_str += "…"
                exp_cell.append(
                    f" · {self.app.tr('Queued')} {q_str}",
                    style=COLOR_AMBER,
                )
            exp_cell.truncate(EXP_WIDTH, overflow="ellipsis")
            row.append_text(exp_cell)
        return row

    def build_singleton_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        shared_model: str,
        watchdog_reviews: int,
    ) -> TeamPlacedCard:
        """Build a four-row Coordinator or Watchdog card with its model in the border."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and eff_state in ("running", "queued")
        color = (
            COLOR_ROSE
            if eff_state == "failed"
            else (
                COLOR_LAVENDER
                if member.role == "Coordinator"
                else (COLOR_SKY if working else "default")
            )
        )
        muted = eff_state in ("paused", "sleeping") and not working
        group_badge = self.localize_group_badge(member.workgroup)
        member_model = format_member_model(member)
        model_badge = Text(member_model if member_model != shared_model else "", no_wrap=True)
        # Reserve the corners, badge spacing, and two cells for a clipped group label.
        model_badge.truncate(width - 7, overflow="ellipsis")

        name_line = padded_box_line(
            Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        if member.role == "Watchdog" and watchdog_reviews > 0 and not working:
            reviews_note = self.app.tr("{count} reviews").format(count=watchdog_reviews)
            status_text = f"{status_text} · {reviews_note}"

        base_glyph = "✕" if eff_state == "failed" else "○"
        status_style = (
            "dim"
            if muted
            else (f"bold {color}" if working and color != "default" else (color if color != "default" else ""))
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [name_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left=group_badge,
            header_right=model_badge.plain,
            header_right_style="dim",
        )
        return TeamPlacedCard(
            x=x, y=y, width=width, height=TEAM_CARD_HEIGHT, working=working, baked=baked
        )

    def build_checker_card(
        self,
        member: AgentMemberSnapshot,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        shared_model: str,
    ) -> TeamPlacedCard:
        """Build a 4-row shared `checker-k` card in Zone 0's `Review pool`."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        working = live and eff_state in ("running", "queued")
        color = (
            COLOR_ROSE
            if eff_state == "failed"
            else (COLOR_AMBER if working else "default")
        )
        muted = eff_state in ("paused", "sleeping") and not working
        group_badge = self.localize_group_badge(member.workgroup)
        item_badge = f"#{member.item_id}" if (working and member.item_id is not None) else ""
        member_model = format_member_model(member)
        model_tag = member_model if (member_model and member_model != shared_model) else ""

        top_line = format_left_right_box_line(
            left=Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            right=Text(model_tag, style="dim", no_wrap=True),
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        base_glyph = "✕" if eff_state == "failed" else "○"
        status_style = (
            "dim"
            if muted
            else (f"bold {COLOR_AMBER}" if working else "")
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [top_line, s_row]

        baked = bake_comet_box(
            width=width,
            height=TEAM_CARD_HEIGHT,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left=group_badge,
            header_right=item_badge,
            header_right_style=f"bold {COLOR_AMBER}",
        )
        return TeamPlacedCard(
            x=x, y=y, width=width, height=TEAM_CARD_HEIGHT, working=working, baked=baked
        )

    def build_workgroup_card(
        self,
        wg_name: str,
        explorer: AgentMemberSnapshot | None,
        checker: AgentMemberSnapshot | None,
        *,
        x: int,
        y: int,
        width: int,
        live: bool,
        completed: bool,
        queued_ids: tuple[str, ...],
        shared_model: str = "",
    ) -> tuple[TeamPlacedCard, str | None]:
        """Build a `workgroup-k` card (`explorer-k`, or legacy paired `explorer-k` + `checker-k`)."""
        ex_state = (
            effective_member_state(explorer.state, live=live, completed=completed)
            if explorer is not None
            else "sleeping"
        )
        ck_state = (
            effective_member_state(checker.state, live=live, completed=completed)
            if checker is not None
            else "sleeping"
        )
        ex_working = live and explorer is not None and ex_state in ("running", "queued")
        ck_working = live and checker is not None and ck_state in ("running", "queued")
        working = ex_working or ck_working

        item_id = (
            (explorer.item_id if explorer and explorer.item_id is not None else None)
            or (checker.item_id if checker and checker.item_id is not None else None)
        )
        stage = (explorer.group_stage if explorer else None) or (
            checker.group_stage if checker else None
        )
        awaiting_exp = live and stage == "await_experiment" and item_id is not None
        is_queued = awaiting_exp and item_id in queued_ids

        if "failed" in (ex_state, ck_state):
            color, muted = COLOR_ROSE, False
        elif ex_working:
            color, muted = COLOR_BLUE, False
        elif ck_working or is_queued:
            color, muted = COLOR_AMBER, False
        elif awaiting_exp:
            color, muted = COLOR_SKY, False
        elif "ready" in (ex_state, ck_state) and live:
            color, muted = "default", False
        else:
            color, muted = "default", True

        wg_title = self.localize_group_badge(wg_name)
        item_badge = f"#{item_id}" if item_id is not None else ""
        badge_style = COLOR_SKY if awaiting_exp and not is_queued else (COLOR_AMBER if is_queued else f"bold {COLOR_BLUE}")

        ex_label = (
            self.describe_member_activity(explorer, ex_state, queued_ids=queued_ids)
            if explorer is not None
            else "—"
        )
        ex_name = explorer.agent if explorer is not None else "explorer"
        ex_model = format_member_model(explorer) if explorer is not None else ""
        ex_model_tag = ex_model if (ex_model and ex_model != shared_model) else ""

        if checker is None and explorer is not None:
            height = TEAM_CARD_HEIGHT
            top_line = format_left_right_box_line(
                left=Text(
                    ex_name,
                    style="bold" if ex_working else ("dim" if (muted and not awaiting_exp) else ""),
                    no_wrap=True,
                ),
                right=Text(ex_model_tag, style="dim", no_wrap=True),
                width=width,
            )
            base_ex_glyph = "✕" if ex_state == "failed" else "○"
            ex_status_style = (
                f"bold {COLOR_BLUE}"
                if ex_working
                else (COLOR_SKY if awaiting_exp else ("dim" if muted else ""))
            )

            def build_interior(spinner: str | None) -> list[Text]:
                glyph = spinner if (spinner is not None and ex_working) else base_ex_glyph
                s_row = padded_box_line(
                    Text(f"{glyph} {ex_label}", style=ex_status_style, no_wrap=True),
                    width=width,
                )
                return [top_line, s_row]
        else:
            ck_label = (
                self.describe_member_activity(checker, ck_state, queued_ids=queued_ids)
                if checker is not None
                else "—"
            )
            ck_name = checker.agent if checker is not None else "checker"
            ex_model_rows = member_model_rows(explorer, shared_model, width)
            ck_model_rows = member_model_rows(checker, shared_model, width)
            height = TEAM_CARD_HEIGHT + len(ex_model_rows) + len(ck_model_rows)

            def build_interior(spinner: str | None) -> list[Text]:
                ex_glyph = spinner if (spinner is not None and ex_working) else ("✕" if ex_state == "failed" else "○")
                ck_glyph = spinner if (spinner is not None and ck_working) else ("✕" if ck_state == "failed" else "○")
                r1 = format_paired_member_row(
                    glyph=ex_glyph,
                    name=ex_name,
                    status=ex_label,
                    active=ex_working,
                    highlight_color=COLOR_BLUE if ex_working else (COLOR_SKY if awaiting_exp else None),
                    muted=muted and not awaiting_exp,
                    width=width,
                )
                r2 = format_paired_member_row(
                    glyph=ck_glyph,
                    name=ck_name,
                    status=ck_label,
                    active=ck_working,
                    highlight_color=COLOR_AMBER if ck_working else None,
                    muted=muted or not ck_working,
                    width=width,
                )
                return [r1, *ex_model_rows, r2, *ck_model_rows]

        baked = bake_comet_box(
            width=width,
            height=height,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left=wg_title,
            header_right=item_badge,
            header_right_style=badge_style,
        )
        return (
            TeamPlacedCard(
                x=x, y=y, width=width, height=height, working=working, baked=baked
            ),
            item_id if awaiting_exp else None,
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
        shared_model: str,
    ) -> TeamPlacedCard:
        """Build an Experimenter card showing its model, compute leases, and active runs."""
        eff_state = effective_member_state(member.state, live=live, completed=completed)
        active_ids = member.item_ids or ((member.item_id,) if member.item_id is not None else ())
        turn_active = live and eff_state in ("running", "queued")
        gpu_active = live and member.monitoring_gpu and bool(active_ids)
        working = turn_active or gpu_active

        if eff_state == "failed":
            color, muted = COLOR_ROSE, False
        elif working or member.leased_units:
            color, muted = COLOR_SKY, False
        elif eff_state == "ready" and live:
            color, muted = COLOR_GREEN, False
        else:
            color, muted = "default", True

        group_badge = self.localize_group_badge(member.workgroup)
        item_badge = " ".join(f"#{eid}" for eid in active_ids)
        units_str = ", ".join(member.leased_units)
        model_rows = member_model_rows(member, shared_model, width)
        height = TEAM_CARD_HEIGHT + len(model_rows)

        top_line = format_left_right_box_line(
            left=Text(member.agent, style="dim" if muted else "bold", no_wrap=True),
            right=Text(units_str, style=COLOR_SKY if member.leased_units else "dim", no_wrap=True),
            width=width,
        )
        status_text = self.describe_member_activity(member, eff_state)
        base_glyph = "✕" if eff_state == "failed" else "○"
        status_style = (
            "dim"
            if muted
            else (f"bold {COLOR_SKY}" if working else (COLOR_GREEN if color == COLOR_GREEN else ""))
        )

        def build_interior(spinner: str | None) -> list[Text]:
            glyph = spinner if (spinner is not None and working) else base_glyph
            s_row = padded_box_line(
                Text(f"{glyph} {status_text}", style=status_style, no_wrap=True),
                width=width,
            )
            return [top_line, s_row, *model_rows]

        baked = bake_comet_box(
            width=width,
            height=height,
            color=color,
            selected=False,
            muted=muted,
            working=working,
            interior_builder=build_interior,
            header_left=group_badge,
            header_right=item_badge,
            header_right_style=f"bold {COLOR_SKY}",
        )
        return TeamPlacedCard(
            x=x, y=y, width=width, height=height, working=working, baked=baked
        )

    def paint_pending_slots_box(self, x: int, y: int, width: int, count: int) -> None:
        """Render a compact 3-row dashed card for staggered pending workgroup slots."""
        title = self.app.tr("Pending groups (×{count})").format(count=count)
        sub = self.app.tr("Forks once current direction settles")
        lbl = f"┄ {title} "
        fill = max(0, width - 2 - Text(lbl).cell_len)
        top = Text("╭" + lbl + ("┄" * fill) + "╮", style="dim", no_wrap=True)
        mid = Text.assemble(
            ("┆", "dim"),
            padded_box_line(Text(f"◌ {sub}", style="dim", no_wrap=True), width=width),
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
        self.paint_card(card)

    def paint_card(self, card: TeamPlacedCard) -> None:
        """Write `card`'s O(1) pre-baked lines for `self.anim_tick` into `self.box_lines`."""
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(card.baked.frame(tick)):
            self.box_lines[card.x, card.y + offset] = (card.width, line)

    def localize_group_badge(self, workgroup: str) -> str:
        """Return localized sidebar group name (`全局`, `巡查`, `实验组`, `工作组-N`)."""
        if self.app.language != "zh":
            return workgroup
        if workgroup == "global":
            return "全局"
        if workgroup == "watchdog":
            return "巡查"
        if workgroup == "checkers":
            return "审核池"
        if workgroup == "experiments":
            return "实验组"
        if workgroup.startswith("workgroup-"):
            return f"工作组-{workgroup.removeprefix('workgroup-')}"
        return workgroup

    def describe_member_activity(
        self,
        member: AgentMemberSnapshot,
        eff_state: str,
        *,
        queued_ids: tuple[str, ...] = (),
    ) -> str:
        """Translate `(role, eff_state, step, group_stage, item_id)` into a concise status label."""
        step = member.step or ""
        active_ids = member.item_ids or ((member.item_id,) if member.item_id is not None else ())
        item_tag = ", ".join(f"#{eid}" for eid in active_ids) if active_ids else ""
        if eff_state == "running":
            step_map = {
                "parse_task": self.app.tr("Parsing task…"),
                "handle_team_inbox": self.app.tr("Handling escalation…"),
                "study_framework": (
                    self.app.tr("Preparing cluster & runbook…")
                    if member.role == "Experimenter"
                    else (
                        self.app.tr("Auditing codebase & eval rules…")
                        if member.role == "Watchdog"
                        else self.app.tr("Studying framework…")
                    )
                ),
                "prepare_baseline": self.app.tr("Preparing #0 baseline…"),
                "check_reference_adoption": self.app.tr("Reviewing reference adoption…"),
                "select_direction": self.app.tr("Selecting direction…"),
                "find_next_exploration": self.app.tr("Selecting direction…"),
                "check_direction": self.app.tr("Reviewing direction…"),
                "exploration": (
                    self.app.tr("Implementing {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Implementing…")
                ),
                "explore": (
                    self.app.tr("Implementing {item}…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Implementing…")
                ),
                "check_exploration": (
                    self.app.tr("Reviewing {item} code & spec…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Reviewing code & spec…")
                ),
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
                "check_progress": (
                    self.app.tr("Auditing {item} conclusion…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Auditing conclusion…")
                ),
                "check_finish": (
                    self.app.tr("Reviewing {item} finish…").format(item=item_tag)
                    if item_tag
                    else self.app.tr("Reviewing finish…")
                ),
                "review_workflow": self.app.tr("Cross-branch review…"),
            }
            label = step_map.get(step, self.app.tr("Running…"))
            if member.active_subagents > 0:
                sub_note = (
                    self.app.tr("sub {active}/{limit}").format(
                        active=member.active_subagents,
                        limit=member.max_subagents,
                    )
                    if member.max_subagents is not None and member.max_subagents > 0
                    else self.app.tr("sub {active}").format(active=member.active_subagents)
                )
                return f"{label} · {sub_note}"
            return label

        if eff_state != "paused":
            if member.role == "Explorer" and member.group_stage == "await_experiment" and item_tag:
                if member.item_id in queued_ids:
                    return self.app.tr("Queued {item} for experiment").format(item=item_tag)
                return self.app.tr("Waiting on {item} experiment").format(item=item_tag)
            if member.role == "Experimenter" and item_tag:
                if member.monitoring_gpu:
                    return self.app.tr("Running {item}…").format(item=item_tag)
                return self.app.tr("Monitoring {item}").format(item=item_tag)

        state_labels = {
            "ready": "Ready",
            "queued": "Queued",
            "sleeping": "Idle",
            "paused": "Paused",
            "retired": "Finished",
            "failed": "Failed",
        }
        return self.app.tr(state_labels.get(eff_state, eff_state.capitalize()))

    # ------------------------------------------------------------------
    # Virtualized ScrollView rendering & viewport-culled 11 FPS animation
    # ------------------------------------------------------------------

    def sync_animation_timer(self) -> None:
        """Run the periodic animation timer only while visible and at least one card is active."""
        if self.anim_timer is None:
            return
        if self.active_nodes and self.display:
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def vertical_pad_offset(self) -> int:
        """Keep top header anchored cleanly with a 0 or centered offset on tall viewports."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height + 1 and self.canvas_height > 0:
            return min(1, (view_h - self.canvas_height) // 2)
        return 0

    def visible_doc_range(self) -> tuple[int, int]:
        """Return `[doc_top, doc_bottom)` currently visible inside the scroll viewport."""
        view_h = max(1, self.scrollable_content_region.height or self.size.height)
        v_pad = self.vertical_pad_offset()
        doc_top = max(0, int(self.scroll_offset.y) - v_pad)
        doc_bottom = min(self.canvas_height, doc_top + view_h + 1)
        return doc_top, doc_bottom

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Sync any newly scrolled-into-view active cards to `self.anim_tick` before drawing."""
        if self.active_nodes and round(old_value) != round(new_value):
            doc_top, doc_bottom = self.visible_doc_range()
            for card in self.active_nodes:
                if (
                    card.working
                    and card.painted_tick != self.anim_tick
                    and card.y + card.height > doc_top
                    and card.y < doc_bottom
                ):
                    self.paint_card(card)
                    for row_y in range(max(0, card.y), min(len(self.canvas_rows), card.y + card.height)):
                        self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                        if row_y < len(self.row_strips):
                            self.row_strips[row_y] = None
        super().watch_scroll_y(old_value, new_value)

    def advance_animation(self) -> None:
        """Advance pre-baked comets and spinners ONLY on cards overlapping the visible viewport."""
        if not self.active_nodes or not self.display:
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        if not self.app.show_live_progress:
            for card in self.active_nodes:
                card.working = False
                self.paint_card(card)
                for row_y in range(max(0, card.y), min(len(self.canvas_rows), card.y + card.height)):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            self.active_nodes.clear()
            self.sync_animation_timer()
            self.refresh()
            return

        self.anim_tick += 1
        doc_top, doc_bottom = self.visible_doc_range()
        dirty_min: int | None = None
        dirty_max = -1
        for card in self.active_nodes:
            if card.y + card.height <= doc_top or card.y >= doc_bottom:
                continue
            self.paint_card(card)
            r0 = max(doc_top, card.y)
            r1 = min(doc_bottom, card.y + card.height)
            for row_y in range(r0, r1):
                if 0 <= row_y < len(self.canvas_rows):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            if dirty_min is None or r0 < dirty_min:
                dirty_min = r0
            dirty_max = max(dirty_max, r1)
        if dirty_min is not None and dirty_max > dirty_min:
            v_pad = self.vertical_pad_offset()
            screen_y = dirty_min + v_pad - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, screen_y), self.size.width, dirty_max - dirty_min))

    def render_line(self, y: int) -> Strip:
        """Render visible viewport row `y` from cached `Strip`s in O(1)."""
        view_w = self.scrollable_content_region.width
        if view_w <= 0 or not self.canvas_rows:
            return Strip.blank(max(0, view_w), self.rich_style)
        scroll_x, scroll_y = self.scroll_offset
        doc_y = scroll_y + y - self.vertical_pad_offset()
        if doc_y < 0 or doc_y >= self.canvas_height:
            return Strip.blank(view_w, self.rich_style)
        strip = self.row_strips[doc_y]
        if strip is None:
            segments = list(self.canvas_rows[doc_y].render(self.app.console))
            strip = Strip(segments, self.canvas_width)
            self.row_strips[doc_y] = strip
        cropped = strip.crop(scroll_x, scroll_x + view_w)
        if cropped.cell_length < view_w:
            cropped = cropped.extend_cell_length(view_w, self.rich_style)
        return cropped.apply_style(self.rich_style)

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across zone headers, boxes, and live `#ID` wires."""
        if y == TEAM_PAD_Y and self.header_row is not None:
            hdr = self.header_row.copy()
            hdr.truncate(self.canvas_width, overflow="ellipsis", pad=True)
            return hdr
        row = Text(no_wrap=True)
        run_chars: list[str] = []
        run_style: str | None = None
        x = 0
        while x < self.canvas_width:
            box_entry = self.box_lines.get((x, y))
            if box_entry is not None:
                box_w, box_line = box_entry
                if run_chars:
                    row.append("".join(run_chars), style=run_style)
                    run_chars.clear()
                    run_style = None
                row.append_text(box_line)
                x += box_w
                continue
            if (x, y) in self.arrows_right:
                char, style = ARROWHEAD, f"bold {COLOR_SKY}"
            else:
                h_mask = self.edge_h_cells.get((x, y), 0)
                v_mask = self.edge_v_cells.get((x, y), 0)
                if h_mask == (LINE_LEFT | LINE_RIGHT) and v_mask == (LINE_UP | LINE_DOWN):
                    char, style = BRIDGE_CROSS_GLYPH, COLOR_SKY
                elif mask := (h_mask | v_mask):
                    char, style = BOX_LINE_GLYPHS.get(mask, " "), COLOR_SKY
                else:
                    char, style = " ", None
            if style != run_style and run_chars:
                row.append("".join(run_chars), style=run_style)
                run_chars.clear()
            run_style = style
            run_chars.append(char)
            x += 1
        if run_chars:
            row.append("".join(run_chars), style=run_style)
        return row

    def flush_canvas(self, *, layout_changed: bool) -> None:
        """Reset cached `Strip`s and update `virtual_size` when canvas dimensions change."""
        self.row_strips = [None] * len(self.canvas_rows)
        if layout_changed or self.virtual_size != Size(self.canvas_width, self.canvas_height):
            self.virtual_size = Size(self.canvas_width, self.canvas_height)
        self.refresh()


def build_agent_team_snapshot(
    raw_states: Mapping[str, Any] | None,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    items: Sequence["ExplorationItem"] = (),
    explorer_slots: tuple[int, int | str] | None = None,
    watchdog_review_count: int = 0,
) -> AgentTeamSnapshot:
    """Merge live `agent_states.json`, `checkpoint.json`, and active pool experiment items."""
    group_meta: dict[str, tuple[str | None, str | None]] = {}
    experimenter_items: dict[str, list[str]] = {}
    experimenter_units: dict[str, list[str]] = {}
    pending_slots = 0
    saved_members: dict[tuple[str, str], tuple[str, str]] = {}

    if isinstance(raw_checkpoint, Mapping):
        if coord_name := raw_checkpoint.get("coordinator_name"):
            saved_members["global", str(coord_name)] = ("Coordinator", "paused")
        if isinstance(wd := raw_checkpoint.get("watchdog"), list) and len(wd) >= 2:
            saved_members[str(wd[0]), str(wd[1])] = ("Watchdog", "paused")
        if isinstance(ck_pool := raw_checkpoint.get("checker_pool_agents"), list):
            for ck_name in ck_pool:
                if ck_name:
                    saved_members["checkers", str(ck_name)] = ("Checker", "paused")
        if isinstance(exp_groups := raw_checkpoint.get("experimenter_groups"), list):
            for entry in exp_groups:
                if isinstance(entry, Mapping):
                    wg = str(entry.get("workgroup_name") or "experiments")
                    ag = str(entry.get("experimenter_name") or "")
                    if ag:
                        saved_members[wg, ag] = ("Experimenter", "paused")
        if isinstance(expl_groups := raw_checkpoint.get("exploration_groups"), list):
            for entry in expl_groups:
                if not isinstance(entry, Mapping):
                    continue
                wg = str(entry.get("workgroup_name") or "")
                stage = str(entry.get("stage") or "") or None
                item_id = str(entry["item_id"]) if entry.get("item_id") is not None else None
                if wg:
                    group_meta[wg] = (stage, item_id)
                if ex := str(entry.get("explorer_name") or ""):
                    saved_members[wg, ex] = ("Explorer", "paused")
                if ck := str(entry.get("checker_name") or ""):
                    saved_members[wg, ck] = ("Checker", "paused")
        if isinstance(runs := raw_checkpoint.get("interrupted_runs"), Mapping):
            for item_id_key, run_val in runs.items():
                if not isinstance(run_val, Mapping):
                    continue
                owner = str(run_val.get("owner") or "")
                agent_name = owner.rpartition("/")[2] or owner
                if not agent_name:
                    continue
                eid_str = str(item_id_key)
                id_bucket = experimenter_items.setdefault(agent_name, [])
                if eid_str not in id_bucket:
                    id_bucket.append(eid_str)
                raw_units = run_val.get("units")
                if isinstance(raw_units, list):
                    unit_bucket = experimenter_units.setdefault(agent_name, [])
                    for u in raw_units:
                        if u and str(u) not in unit_bucket:
                            unit_bucket.append(str(u))

    queued_ids: list[str] = []
    checker_pending_items: dict[str, tuple[tuple[int, int | str], str]] = {}
    checker_active_items: dict[str, tuple[tuple[int, int | str], str]] = {}
    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        if item.status == "queued_for_experiment":
            queued_ids.append(eid)
        elif item.status == "experimenting":
            if item.experimenter_name:
                id_bucket = experimenter_items.setdefault(item.experimenter_name, [])
                if eid not in id_bucket:
                    id_bucket.append(eid)
            if item.workgroup_name and group_meta.get(item.workgroup_name, (None, None))[1] is None:
                group_meta[item.workgroup_name] = ("await_experiment", eid)
        elif item.checker_name and item.status in ("pending_confirmation", "approved", "exploring"):
            recency_key: tuple[int, int | str] = (1, int(eid)) if eid.isdecimal() else (0, eid)
            target_map = (
                checker_pending_items
                if item.status == "pending_confirmation"
                else checker_active_items
            )
            prior = target_map.get(item.checker_name)
            if prior is None or recency_key > prior[0]:
                target_map[item.checker_name] = (recency_key, eid)

    def resolve_exp_leases(agent_name: str) -> tuple[str | None, tuple[str, ...], tuple[str, ...], bool]:
        ids = tuple(
            sorted(
                experimenter_items.get(agent_name, ()),
                key=lambda k: (0, int(k)) if k.isdecimal() else (1, k),
            )
        )
        units = tuple(experimenter_units.get(agent_name, ()))
        return (ids[0] if ids else None, ids, units, bool(ids))

    members: list[AgentMemberSnapshot] = []
    seen: set[tuple[str, str]] = set()
    raw_list: Sequence[Any] = (
        raw_states.get("members", ())
        if isinstance(raw_states, Mapping) and isinstance(raw_states.get("members"), list)
        else ()
    )
    for raw in raw_list:
        if not isinstance(raw, Mapping):
            continue
        wg = str(raw.get("workgroup") or "")
        ag = str(raw.get("agent") or "")
        role = str(raw.get("role") or "")
        state = str(raw.get("state") or "ready")
        if not wg or not ag or not role:
            continue
        seen.add((wg, ag))
        stage, wg_item_id = group_meta.get(wg, (None, None))
        exp_item_id, exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
        step_name = str(raw["step"]) if raw.get("step") else None
        if role == "Experimenter":
            item_id = exp_item_id
        elif role == "Checker" and wg == "checkers":
            live_item_id = str(raw["item_id"]) if raw.get("item_id") is not None else None
            if state not in ("running", "queued") or step_name == "check_reference_adoption":
                item_id = None
            elif live_item_id is not None:
                item_id = live_item_id
            elif step_name in ("check_exploration", "check_progress", "check_finish"):
                ck_match = checker_active_items.get(ag) or checker_pending_items.get(ag)
                item_id = ck_match[1] if ck_match is not None else None
            else:
                ck_match = checker_pending_items.get(ag) or checker_active_items.get(ag)
                item_id = ck_match[1] if ck_match is not None else None
        else:
            item_id = wg_item_id
        members.append(
            AgentMemberSnapshot(
                workgroup=wg,
                agent=ag,
                role=role,
                state=state,
                step=step_name,
                model=str(raw["model"]) if raw.get("model") else None,
                effort=str(raw["effort"]) if raw.get("effort") else None,
                item_id=item_id,
                item_ids=exp_item_ids if role == "Experimenter" else (),
                group_stage=stage,
                leased_units=units if role == "Experimenter" else (),
                monitoring_gpu=monitoring_gpu if role == "Experimenter" else False,
                active_subagents=(
                    max(0, int(raw["active_subagents"]))
                    if isinstance(raw.get("active_subagents"), int)
                    else 0
                ),
                max_subagents=(
                    int(raw["max_subagents"])
                    if isinstance(raw.get("max_subagents"), int)
                    else None
                ),
            )
        )

    if saved_members:
        live_default = "sleeping" if members else None
        for (wg, ag), (role, fallback_state) in saved_members.items():
            if (wg, ag) in seen:
                continue
            stage, wg_item_id = group_meta.get(wg, (None, None))
            exp_item_id, exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
            members.append(
                AgentMemberSnapshot(
                    workgroup=wg,
                    agent=ag,
                    role=role,
                    state=live_default or fallback_state,
                    item_id=exp_item_id if role == "Experimenter" else wg_item_id,
                    item_ids=exp_item_ids if role == "Experimenter" else (),
                    group_stage=stage,
                    leased_units=units if role == "Experimenter" else (),
                    monitoring_gpu=monitoring_gpu if role == "Experimenter" else False,
                )
            )

    if explorer_slots is not None and isinstance(explorer_slots[1], int):
        active_wgs = {
            m.workgroup
            for m in members
            if m.role in ("Explorer", "Checker")
            and m.workgroup != "checkers"
            and m.state != "retired"
        }
        pending_slots = max(0, explorer_slots[1] - len(active_wgs))

    return AgentTeamSnapshot(
        members=tuple(members),
        pending_explorer_slots=pending_slots,
        explorer_slots=explorer_slots,
        queued_experiment_ids=tuple(queued_ids),
        watchdog_review_count=watchdog_review_count,
    )


def effective_member_state(raw_state: str, *, live: bool, completed: bool) -> str:
    """Prevent non-running sessions from showing resident members as `retired` (`Finished`)."""
    if live:
        return raw_state
    if raw_state == "failed":
        return "failed"
    if completed and raw_state == "retired":
        return "retired"
    return "paused"


def resolve_uniform_model_tag(members: Sequence[AgentMemberSnapshot]) -> str:
    """Return `model · effort` when all configured members share one setting, else `""`."""
    tags = {tag for m in members if (tag := format_member_model(m))}
    return next(iter(tags)) if len(tags) == 1 else ""


def member_model_rows(
    member: AgentMemberSnapshot | None, shared_model: str, width: int
) -> list[Text]:
    """Provide the member's model row when the zone header does not display it."""
    tag = format_member_model(member) if member is not None else ""
    if tag and tag != shared_model:
        return [padded_box_line(Text(f"  {tag}", style="dim"), width=width)]
    return []


def format_member_model(member: AgentMemberSnapshot) -> str:
    """Format `model · effort` compactly for `member`."""
    parts = [p for p in (member.model, member.effort) if p]
    return " · ".join(parts)


def padded_box_line(content: Text, *, width: int) -> Text:
    """Truncate or right-pad `content` to `width - 4` inner cells with 1-space inner margins."""
    inner_w = max(4, width - 4)
    fitted = content.copy()
    fitted.no_wrap = True
    fitted.truncate(inner_w, overflow="ellipsis", pad=True)
    return Text.assemble(" ", fitted, " ")


def format_left_right_box_line(*, left: Text, right: Text, width: int) -> Text:
    """Pair `left` and right-aligned `right` inside `width - 4` inner cells."""
    inner_w = max(8, width - 4)
    if not right.plain:
        return padded_box_line(left, width=width)
    r_copy = right.copy()
    r_copy.truncate(max(4, inner_w // 2), overflow="ellipsis")
    l_copy = left.copy()
    max_left = max(6, inner_w - r_copy.cell_len - 1)
    if l_copy.cell_len > max_left:
        l_copy.truncate(max_left, overflow="ellipsis")
    gap = max(1, inner_w - l_copy.cell_len - r_copy.cell_len)
    return padded_box_line(Text.assemble(l_copy, " " * gap, r_copy), width=width)


def format_paired_member_row(
    *,
    glyph: str,
    name: str,
    status: str,
    active: bool,
    highlight_color: str | None,
    muted: bool,
    width: int,
) -> Text:
    """Format `{glyph} {name}  {status}` inside a unified 40-col `workgroup-k` card."""
    row = Text(no_wrap=True)
    glyph_style = (
        f"bold {highlight_color}"
        if active and highlight_color
        else ("dim" if muted else (highlight_color or ""))
    )
    name_style = "bold" if active else ("dim" if muted else "")
    status_style = (
        f"bold {highlight_color}"
        if active and highlight_color
        else (highlight_color if highlight_color and not muted else "dim")
    )
    row.append(f"{glyph} ", style=glyph_style)
    row.append(name, style=name_style)
    row.append("  ")
    row.append(status, style=status_style)
    return padded_box_line(row, width=width)


def member_number_key(name: str) -> tuple[int, str]:
    """Sort `workgroup-2` / `explorer-2` numerically by trailing `-<N>` suffix."""
    head, sep, tail = name.rpartition("-")
    if sep and tail.isdecimal():
        return (int(tail), head)
    return (0, name)


def route_bus_wire(
    h_cells: dict[tuple[int, int], int],
    v_cells: dict[tuple[int, int], int],
    start: tuple[int, int],
    end: tuple[int, int],
    pivot_x: int,
) -> None:
    """Route a crossing-aware orthogonal connector across the Zone 1 -> Zone 2 experiment bus."""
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
