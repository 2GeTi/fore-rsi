# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live Agent Team topology canvas showing initialization, Explorer-Checker loops, and Experimenters."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.containers import ScrollableContainer
from textual.timer import Timer
from textual.widgets import Static

from .exploration_graph import (
    ANIMATION_INTERVAL_SECONDS,
    BOX_LINE_GLYPHS,
    BOX_WIDTH,
    CARD_HEIGHT,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    RenderedCard,
    build_node_box,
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
)

__all__ = [
    "AgentMemberSnapshot",
    "AgentTeamGraph",
    "AgentTeamSnapshot",
    "build_agent_team_snapshot",
]

TEAM_GUTTER = 8
TEAM_COL_STEP = BOX_WIDTH + TEAM_GUTTER
TEAM_ROW_GAP = 1
TEAM_PAD_X = 2
TEAM_PAD_Y = 1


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
    group_stage: str | None = None
    leased_units: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentTeamSnapshot:
    """Complete team topology snapshot combining `agent_states.json` and `checkpoint.json`."""

    members: tuple[AgentMemberSnapshot, ...] = ()
    pending_explorer_slots: int = 0
    watchdog_review_count: int = 0


class AgentTeamGraph(ScrollableContainer):
    """Interactive scrollable canvas rendering the live ForeRSI Agent Team topology.

    Mounted alongside `ExplorationGraph` inside `WorkProgressApp` under `#graph-tabs`.
    Arranges roles left-to-right along the real execution pipeline:
        Col 0 (`global` / `watchdog`)
            --> Col 1 (`Explorer`) <==> Col 2 (`Checker`) per `workgroup-N` (+ pending fork slots)
            --> Col 3 (`experiments`: `experimenter-1..M`)
    Reuses `build_node_box` comet border animations for actively running turns (`state == "running"`).
    """

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; align: left middle; }
    AgentTeamGraph > Static { width: auto; height: auto; }
    """

    def __init__(self) -> None:
        """Initialize empty canvas buffers and paused animation timer."""
        super().__init__()
        self.canvas_surface = Static()
        self.canvas_width = 0
        self.canvas_height = 0
        self.edge_cells: dict[tuple[int, int], int] = {}
        self.arrows_right: set[tuple[int, int]] = set()
        self.arrows_left: set[tuple[int, int]] = set()
        self.node_boxes: dict[tuple[int, int], Text] = {}
        self.cards: list[RenderedCard] = []
        self.active_nodes: list[RenderedCard] = []
        self.canvas_rows: list[Text] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def compose(self):
        """Mount the single `Static` surface displaying the rendered `Text` canvas."""
        yield self.canvas_surface

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active agents are visible."""
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    def show_team(self, snapshot: AgentTeamSnapshot, *, live: bool) -> None:
        """Lay out role columns, connect closed-loop wires, and render agent cards."""
        old_size = (self.canvas_width, self.canvas_height)
        self.edge_cells = {}
        self.arrows_right = set()
        self.arrows_left = set()
        self.node_boxes = {}
        self.cards = []
        self.active_nodes = []

        coordinators = [m for m in snapshot.members if m.role == "Coordinator"]
        watchdogs = [m for m in snapshot.members if m.role == "Watchdog"]
        experimenters = sorted(
            (m for m in snapshot.members if m.role == "Experimenter"),
            key=lambda m: member_number_key(m.agent),
        )

        workgroups: dict[str, dict[str, AgentMemberSnapshot]] = {}
        for m in snapshot.members:
            if m.role in ("Explorer", "Checker"):
                workgroups.setdefault(m.workgroup, {})[m.role] = m
        ordered_wg_names = sorted(workgroups, key=member_number_key)

        if not snapshot.members and snapshot.pending_explorer_slots <= 0:
            self.canvas_width = 0
            self.canvas_height = 0
            self.canvas_rows = []
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=old_size != (0, 0))
            return

        col0_x = TEAM_PAD_X
        col1_x = TEAM_PAD_X + TEAM_COL_STEP
        col2_x = TEAM_PAD_X + 2 * TEAM_COL_STEP
        col3_x = TEAM_PAD_X + 3 * TEAM_COL_STEP

        # Stage 1: Place Column 0 (`coordinator` & `watchdog`).
        col0_cursor = TEAM_PAD_Y
        coord_mid_y: int | None = None
        for coord in coordinators:
            card = self.build_member_card(
                coord, col0_x, col0_cursor, live=live, watchdog_reviews=snapshot.watchdog_review_count
            )
            self.place_card(card)
            if coord_mid_y is None:
                coord_mid_y = node_midpoint(col0_cursor, CARD_HEIGHT)
            col0_cursor += CARD_HEIGHT + TEAM_ROW_GAP

        for wd in watchdogs:
            card = self.build_member_card(
                wd, col0_x, col0_cursor, live=live, watchdog_reviews=snapshot.watchdog_review_count
            )
            self.place_card(card)
            col0_cursor += CARD_HEIGHT + TEAM_ROW_GAP

        # Stage 2: Place Columns 1 & 2 (`Explorer <==> Checker` pairs per workgroup + pending slots).
        wg_cursor = TEAM_PAD_Y
        explorer_mids: list[int] = []
        checker_right_mids: list[int] = []
        has_checker_col = any("Checker" in workgroups[wg] for wg in ordered_wg_names)
        for wg_name in ordered_wg_names:
            pair = workgroups[wg_name]
            explorer = pair.get("Explorer")
            checker = pair.get("Checker")
            row_mid = node_midpoint(wg_cursor, CARD_HEIGHT)
            if explorer is not None:
                exp_card = self.build_member_card(explorer, col1_x, wg_cursor, live=live)
                self.place_card(exp_card)
                explorer_mids.append(row_mid)
            if checker is not None:
                chk_card = self.build_member_card(checker, col2_x, wg_cursor, live=live)
                self.place_card(chk_card)
                checker_right_mids.append(row_mid)
                if explorer is not None:
                    self.draw_closed_loop_pair(col1_x + BOX_WIDTH, col2_x - 1, row_mid)
            elif explorer is not None:
                checker_right_mids.append(row_mid)
            wg_cursor += CARD_HEIGHT + TEAM_ROW_GAP

        if live and snapshot.pending_explorer_slots > 0:
            self.paint_pending_slots_box(col1_x, wg_cursor, snapshot.pending_explorer_slots)
            explorer_mids.append(node_midpoint(wg_cursor, 4))
            wg_cursor += 4 + TEAM_ROW_GAP

        # Connect `coordinator` --> each workgroup row in Column 1.
        if coord_mid_y is not None and explorer_mids:
            pivot_x = col0_x + BOX_WIDTH + 3
            for target_mid in explorer_mids:
                arrow_x = col1_x - 2
                self.arrows_right.add((arrow_x, target_mid))
                draw_wire(self.edge_cells, (col0_x + BOX_WIDTH, coord_mid_y), (arrow_x - 1, target_mid), pivot_x)

        # Stage 3: Place Column 3 (`experiments`: `experimenter-1..M`) and connect pipeline feed.
        exp_col_x = col3_x if has_checker_col else col2_x
        exp_cursor = TEAM_PAD_Y
        experimenter_mids: list[int] = []
        for exp_member in experimenters:
            card = self.build_member_card(exp_member, exp_col_x, exp_cursor, live=live)
            self.place_card(card)
            experimenter_mids.append(node_midpoint(exp_cursor, CARD_HEIGHT))
            exp_cursor += CARD_HEIGHT + TEAM_ROW_GAP

        if experimenter_mids:
            feed_sources: list[tuple[int, int]] = []
            if checker_right_mids:
                start_x = (col2_x if has_checker_col else col1_x) + BOX_WIDTH
                feed_sources = [(start_x, mid) for mid in checker_right_mids]
            elif coord_mid_y is not None:
                feed_sources = [(col0_x + BOX_WIDTH, coord_mid_y)]
            if feed_sources:
                pivot_x = exp_col_x - 5
                for target_mid in experimenter_mids:
                    arrow_x = exp_col_x - 2
                    self.arrows_right.add((arrow_x, target_mid))
                    for src_pt in feed_sources:
                        draw_wire(self.edge_cells, src_pt, (arrow_x - 1, target_mid), pivot_x)

        max_right = max((x + BOX_WIDTH for x, _ in self.node_boxes), default=0)
        max_bottom = max((y + 1 for _, y in self.node_boxes), default=0)
        self.canvas_width = (max_right + TEAM_PAD_X) if max_right else 0
        self.canvas_height = (max_bottom + TEAM_PAD_Y) if max_bottom else 0
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def place_card(self, card: RenderedCard) -> None:
        """Register `card` and rasterize its box lines into `self.node_boxes`."""
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        self.paint_card(card)

    def paint_card(self, card: RenderedCard) -> None:
        """Rasterize `card` into `self.node_boxes` using shared `build_node_box`."""
        lines = build_node_box(card, self.anim_tick if card.working else None)
        for offset, line in enumerate(lines):
            self.node_boxes[card.x, card.y + offset] = line

    def paint_pending_slots_box(self, x: int, y: int, count: int) -> None:
        """Render a 4-row dashed placeholder card explaining staggered direction selection."""
        title = self.app.tr("Pending groups (×{count})").format(count=count)
        sub = self.app.tr("Forks once current direction settles")
        border = "dim"
        top = Text("╭" + "┄" * (BOX_WIDTH - 2) + "╮", style=border)
        r1 = Text.assemble(("┆", border), padded_card_line(Text(f"◌ {title}", style="dim")), ("┆", border))
        r2 = Text.assemble(("┆", border), padded_card_line(Text(sub, style="dim")), ("┆", border))
        bot = Text("╰" + "┄" * (BOX_WIDTH - 2) + "╯", style=border)
        for idx, line in enumerate((top, r1, r2, bot)):
            self.node_boxes[x, y + idx] = line

    def draw_closed_loop_pair(self, x0: int, x1: int, mid_y: int) -> None:
        """Draw bidirectional review & feedback arrows (`───►` / `◄───`) between Explorer and Checker."""
        top_y = mid_y - 1
        bot_y = mid_y + 1
        arrow_r = x1 - 1
        arrow_l = x0 + 1
        self.arrows_right.add((arrow_r, top_y))
        for x in range(x0, arrow_r):
            self.edge_cells[x, top_y] = self.edge_cells.get((x, top_y), 0) | LINE_LEFT | LINE_RIGHT
        self.arrows_left.add((arrow_l, bot_y))
        for x in range(arrow_l + 1, x1 + 1):
            self.edge_cells[x, bot_y] = self.edge_cells.get((x, bot_y), 0) | LINE_LEFT | LINE_RIGHT

    def build_member_card(
        self,
        member: AgentMemberSnapshot,
        x: int,
        y: int,
        *,
        live: bool,
        watchdog_reviews: int = 0,
    ) -> RenderedCard:
        """Build a 5-row `RenderedCard` describing `member`'s live state, step, and model."""
        working = live and member.state in ("running", "queued")
        color = member_card_color(member)
        muted = member.state in ("retired", "paused")
        glyph = "●" if working else ("✕" if member.state == "failed" else "○")
        group_badge = self.localize_group_badge(member.workgroup)
        status_label = self.describe_member_activity(member)
        footer_text, footer_style = self.describe_member_footer(
            member, watchdog_reviews=watchdog_reviews
        )
        return RenderedCard(
            node=None,
            x=x,
            y=y,
            height=CARD_HEIGHT,
            selected=False,
            color=color,
            muted=muted,
            id_prefix="",
            title=member.agent,
            status_label=status_label,
            status_glyph=glyph,
            lineage_tag=group_badge,
            lineage_style="dim",
            footer_text=footer_text,
            footer_style=footer_style,
            working=working,
        )

    def localize_group_badge(self, workgroup: str) -> str:
        """Return localized sidebar group name (`全局`, `巡查`, `实验组`, `工作组-N`)."""
        if self.app.language != "zh":
            return workgroup
        if workgroup == "global":
            return "全局"
        if workgroup == "watchdog":
            return "巡查"
        if workgroup == "experiments":
            return "实验组"
        if workgroup.startswith("workgroup-"):
            return f"工作组-{workgroup.removeprefix('workgroup-')}"
        return workgroup

    def describe_member_activity(self, member: AgentMemberSnapshot) -> str:
        """Translate `(role, state, step, group_stage, item_id)` into a crisp 1-line status."""
        step = member.step or ""
        item_tag = f"#{member.item_id}" if member.item_id is not None else ""
        if member.state == "running":
            step_map = {
                "parse_task": self.app.tr("Parsing task…"),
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
                "find_next_exploration": self.app.tr("Selecting new direction…"),
                "check_direction": self.app.tr("Reviewing direction…"),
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
                "review_workflow": self.app.tr("Cross-branch review…"),
            }
            if step in step_map:
                return step_map[step]
            return self.app.tr("Running…")

        if member.role == "Explorer" and member.group_stage == "await_experiment" and item_tag:
            return self.app.tr("Waiting on {item} experiment").format(item=item_tag)
        if member.role == "Experimenter" and item_tag:
            return self.app.tr("Monitoring {item}").format(item=item_tag)

        state_labels = {
            "ready": "Ready",
            "queued": "Queued",
            "sleeping": "Idle",
            "paused": "Paused",
            "retired": "Finished",
            "failed": "Failed",
        }
        return self.app.tr(state_labels.get(member.state, member.state.capitalize()))

    def describe_member_footer(
        self,
        member: AgentMemberSnapshot,
        *,
        watchdog_reviews: int = 0,
    ) -> tuple[str, str]:
        """Build row 3 showing leased units, target `#ID`, Watchdog count, or `model · effort`."""
        if member.leased_units:
            units = ", ".join(member.leased_units)
            prefix = f"#{member.item_id} · " if member.item_id is not None else ""
            return (f"{prefix}{units}", COLOR_SKY)
        if member.role == "Watchdog" and watchdog_reviews > 0:
            return (
                self.app.tr("{count} reviews published").format(count=watchdog_reviews),
                COLOR_SKY,
            )
        model_parts = [p for p in (member.model, member.effort) if p]
        if model_parts:
            return (" · ".join(model_parts), "dim")
        if member.item_id is not None:
            return (self.app.tr("Active on #{item}").format(item=member.item_id), "dim")
        return (member.role, "dim")

    def sync_animation_timer(self) -> None:
        """Run the periodic animation timer only while visible and at least one agent is active."""
        if self.anim_timer is None:
            return
        if self.active_nodes and self.display:
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def advance_animation(self) -> None:
        """Advance comet borders on active agent cards in place without recomputing layout."""
        if not self.active_nodes or not self.display:
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        dirty_rows: set[int] = set()
        if not self.app.show_live_progress:
            for card in self.active_nodes:
                card.working = False
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
            self.active_nodes.clear()
            self.sync_animation_timer()
        else:
            self.anim_tick += 1
            for card in self.active_nodes:
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
        for row_y in dirty_rows:
            if 0 <= row_y < len(self.canvas_rows):
                self.canvas_rows[row_y] = self.build_canvas_row(row_y)
        self.flush_canvas(layout_changed=False)

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across agent cards and connector wires."""
        row = Text(no_wrap=True)
        run_chars: list[str] = []
        run_style: str | None = None
        x = 0
        while x < self.canvas_width:
            box_line = self.node_boxes.get((x, y))
            if box_line is not None:
                if run_chars:
                    row.append("".join(run_chars), style=run_style)
                    run_chars.clear()
                    run_style = None
                row.append_text(box_line)
                x += BOX_WIDTH
                continue
            if (x, y) in self.arrows_right:
                char, style = "►", "dim"
            elif (x, y) in self.arrows_left:
                char, style = "◄", "dim"
            elif mask := self.edge_cells.get((x, y), 0):
                char, style = BOX_LINE_GLYPHS.get(mask, " "), "dim"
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
        """Update `self.canvas_surface` with joined `self.canvas_rows`."""
        drawing = (
            Text("\n", no_wrap=True).join(self.canvas_rows)
            if self.canvas_rows
            else Text(no_wrap=True)
        )
        self.canvas_surface.update(drawing, layout=layout_changed)


def build_agent_team_snapshot(
    raw_states: Mapping[str, Any] | None,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    watchdog_review_count: int = 0,
) -> AgentTeamSnapshot:
    """Merge live `agent_states.json` with `checkpoint.json` workgroup stages and GPU leases."""
    group_meta: dict[str, tuple[str | None, str | None]] = {}
    experimenter_leases: dict[str, tuple[str | None, tuple[str, ...]]] = {}
    pending_slots = 0
    saved_members: dict[tuple[str, str], tuple[str, str]] = {}

    if isinstance(raw_checkpoint, Mapping):
        raw_new = raw_checkpoint.get("new_slot_searches")
        raw_rep = raw_checkpoint.get("replacement_searches")
        pending_slots = (int(raw_new) if isinstance(raw_new, int) and raw_new > 0 else 0) + (
            int(raw_rep) if isinstance(raw_rep, int) and raw_rep > 0 else 0
        )
        if coord_name := raw_checkpoint.get("coordinator_name"):
            saved_members["global", str(coord_name)] = ("Coordinator", "paused")
        if isinstance(wd := raw_checkpoint.get("watchdog"), list) and len(wd) >= 2:
            saved_members[str(wd[0]), str(wd[1])] = ("Watchdog", "paused")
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
                raw_units = run_val.get("units")
                units = (
                    tuple(str(u) for u in raw_units if u)
                    if isinstance(raw_units, list)
                    else ()
                )
                if agent_name:
                    experimenter_leases[agent_name] = (str(item_id_key), units)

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
        exp_item_id, units = experimenter_leases.get(ag, (None, ()))
        item_id = exp_item_id if role == "Experimenter" else wg_item_id
        members.append(
            AgentMemberSnapshot(
                workgroup=wg,
                agent=ag,
                role=role,
                state=state,
                step=str(raw["step"]) if raw.get("step") else None,
                model=str(raw["model"]) if raw.get("model") else None,
                effort=str(raw["effort"]) if raw.get("effort") else None,
                item_id=item_id,
                group_stage=stage,
                leased_units=units,
            )
        )

    if saved_members:
        live_default = "sleeping" if members else None
        for (wg, ag), (role, fallback_state) in saved_members.items():
            if (wg, ag) in seen:
                continue
            stage, wg_item_id = group_meta.get(wg, (None, None))
            exp_item_id, units = experimenter_leases.get(ag, (None, ()))
            members.append(
                AgentMemberSnapshot(
                    workgroup=wg,
                    agent=ag,
                    role=role,
                    state=live_default or fallback_state,
                    item_id=exp_item_id if role == "Experimenter" else wg_item_id,
                    group_stage=stage,
                    leased_units=units,
                )
            )

    return AgentTeamSnapshot(
        members=tuple(members),
        pending_explorer_slots=pending_slots,
        watchdog_review_count=watchdog_review_count,
    )


def member_card_color(member: AgentMemberSnapshot) -> str:
    """Select semantic border/accent color by role and live state."""
    if member.state == "failed":
        return COLOR_ROSE
    if member.role == "Coordinator":
        return COLOR_LAVENDER
    if member.role == "Watchdog":
        return COLOR_SKY
    if member.role == "Experimenter":
        return COLOR_SKY if (member.state == "running" or member.leased_units) else COLOR_GREEN
    if member.role == "Checker":
        return COLOR_AMBER if member.state == "running" else "default"
    return COLOR_BLUE


def member_number_key(name: str) -> tuple[int, str]:
    """Sort `workgroup-2` / `explorer-2` numerically by trailing `-<N>` suffix."""
    head, sep, tail = name.rpartition("-")
    if sep and tail.isdecimal():
        return (int(tail), head)
    return (0, name)


def draw_wire(
    cells: dict[tuple[int, int], int],
    start: tuple[int, int],
    end: tuple[int, int],
    mid_x: int,
) -> None:
    """Route an orthogonal connector `(x0, y0) -> (mid_x, y0) -> (mid_x, y1) -> (x1, y1)`."""
    x0, y0 = start
    x1, y1 = end
    if x1 < x0:
        return
    if y0 == y1:
        for x in range(x0, x1 + 1):
            cells[x, y0] = cells.get((x, y0), 0) | LINE_LEFT | LINE_RIGHT
        return
    pivot_x = max(x0, min(x1, mid_x))
    cells[x0, y0] = cells.get((x0, y0), 0) | LINE_LEFT
    for x in range(x0, pivot_x):
        cells[x, y0] = cells.get((x, y0), 0) | LINE_RIGHT
        cells[x + 1, y0] = cells.get((x + 1, y0), 0) | LINE_LEFT
    step = 1 if y1 > y0 else -1
    out_bit = LINE_DOWN if step > 0 else LINE_UP
    in_bit = LINE_UP if step > 0 else LINE_DOWN
    for y in range(y0, y1, step):
        cells[pivot_x, y] = cells.get((pivot_x, y), 0) | out_bit
        cells[pivot_x, y + step] = cells.get((pivot_x, y + step), 0) | in_bit
    for x in range(pivot_x, x1):
        cells[x, y1] = cells.get((x, y1), 0) | LINE_RIGHT
        cells[x + 1, y1] = cells.get((x + 1, y1), 0) | LINE_LEFT
    cells[x1, y1] = cells.get((x1, y1), 0) | LINE_RIGHT
