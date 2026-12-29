# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-agnostic Agent Team topology canvas widget over `VirtualizedCardCanvas`.

Owns only the Textual canvas lifecycle, viewport resize reflow, O(1) pre-baked animation ticks,
and click hit-testing. Pure geometry and wire routing live in `team_layout.py`; pure card baking,
header formatting, and localized member status labels live in `team_cards.py`.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from rich.text import Text
from textual import events
from textual.geometry import Offset, Region

from forersi.ui.tui.work_progress.graphs.canvas_view import (
    VirtualizedCardCanvas,
    compose_box_and_wire_row,
)
from forersi.ui.tui.work_progress.graphs.team_cards import (
    TeamPlacedCard,
    bake_team_card,
    build_team_card_context,
    build_top_header_row,
    format_team_header,
    render_pending_slots_box,
    resolve_team_wire_cell,
)
from forersi.ui.tui.work_progress.graphs.team_layout import (
    TEAM_PAD_Y,
    TeamWireGrid,
    classify_team_width_bucket,
    compute_team_layout,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import TeamContextCard

__all__ = [
    "AgentTeamGraph",
]


class AgentTeamGraph(VirtualizedCardCanvas[TeamPlacedCard]):
    """Virtualized multi-pool canvas rendering any workflow, meta-workflow, or sidecar team."""

    DEFAULT_CSS = """
    AgentTeamGraph { height: 1fr; }
    """

    def __init__(self) -> None:
        """Initialize read-only snapshot state, placed card regions, and wire grid."""
        super().__init__()
        self.snapshot: AgentTeamSnapshot = AgentTeamSnapshot()
        self.header_row: Text | None = None
        self.box_lines: dict[tuple[int, int], tuple[int, Text]] = {}
        self.member_regions: dict[Region, AgentMemberSnapshot] = {}
        self.context_regions: dict[Region, TeamContextCard] = {}
        self._wires: TeamWireGrid = TeamWireGrid()
        self._last_live = False
        self._last_completed = False
        self._last_standby_live = False
        self._last_width_bucket = -1
        self._last_layout_width = -1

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
        """Compute responsive layout, bake consolidated seat cards, and flush the Strip canvas.

        Render pipeline:
            build_team_card_context --> compute_team_layout (pure geometry & TeamWireGrid)
                                    --> bake_team_card / format_team_header / pending box
                                    --> build_canvas_row --> sync_animation_timer --> flush_canvas
        """
        old_size = (self.canvas_width, self.canvas_height)
        self.snapshot = snapshot
        self._last_live = live
        self._last_completed = completed
        self._last_standby_live = standby_live

        view_w = self._viewport_width()
        self._last_width_bucket = classify_team_width_bucket(view_w)
        self._last_layout_width = view_w

        self.header_row = None
        self.box_lines = {}
        self.cards = []
        self.active_nodes = []
        self.member_regions = {}
        self.context_regions = {}
        self._wires = TeamWireGrid()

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

        render_ctx = build_team_card_context(
            snapshot,
            language=self.app.language,
            live=live,
            completed=completed,
            effective_items_by_id=self.app.effective_items_by_id,
            resource_telemetry=getattr(self.app, "resource_telemetry", None),
        )
        layout = compute_team_layout(
            snapshot,
            view_width=view_w,
            live=live,
            completed=completed,
            standby_live=standby_live,
            concluding_item_ids=render_ctx.concluding_item_ids,
        )
        self._wires = layout.wires
        self.header_row = build_top_header_row(
            layout,
            language=render_ctx.language,
            live=live,
            resource_telemetry=render_ctx.resource_telemetry,
        )
        for inline_hdr in layout.inline_headers:
            hdr_text = format_team_header(
                inline_hdr,
                language=render_ctx.language,
                live=live,
                resource_telemetry=render_ctx.resource_telemetry,
            )
            self.box_lines[inline_hdr.x, inline_hdr.y] = (inline_hdr.width, hdr_text)

        for slot in layout.card_slots:
            self._place_card(bake_team_card(slot, render_ctx))

        if layout.pending_box is not None:
            for offset, line in enumerate(
                render_pending_slots_box(layout.pending_box, language=render_ctx.language)
            ):
                self.box_lines[layout.pending_box.x, layout.pending_box.y + offset] = (
                    layout.pending_box.width,
                    line,
                )

        self.canvas_width = layout.width
        self.canvas_height = layout.height
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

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

    def vertical_pad_offset(self) -> int:
        """Keep top header anchored cleanly with a 0 or centered offset on tall viewports."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height + 1 and self.canvas_height > 0:
            return min(1, (view_h - self.canvas_height) // 2)
        return 0

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across zone headers, cards, and live `#ID` wires."""
        if y == TEAM_PAD_Y and self.header_row is not None:
            hdr = self.header_row.copy()
            hdr.truncate(self.canvas_width, overflow="ellipsis", pad=True)
            return hdr
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.box_lines,
            partial(resolve_team_wire_cell, self._wires),
        )

    def _viewport_width(self) -> int:
        """Return current usable horizontal terminal cells (`0` before layout settles)."""
        if self.scrollable_content_region.width > 0:
            return self.scrollable_content_region.width
        if self.size.width > 0:
            return max(0, self.size.width - 1)
        app_w = getattr(self.app.size, "width", 0)
        # Subtract `#graphs` horizontal padding (`0 2` = 4 cells) and 1-cell vertical scrollbar.
        return max(0, app_w - 5) if app_w > 0 else 0

    def _reflow_if_needed(self, width: int) -> None:
        """Reflow columns when crossing responsive breakpoints or changing usable multi-column width."""
        if not (
            self.snapshot.members
            or self.snapshot.context_cards
            or self.snapshot.pending_explorer_slots > 0
        ):
            return
        bucket = classify_team_width_bucket(width)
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

    def _place_card(self, card: TeamPlacedCard) -> None:
        """Register `card` in hit-test regions and rasterize its pre-baked lines into `self.box_lines`."""
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        region = Region(card.x, card.y, card.width, card.height)
        if card.member is not None:
            self.member_regions[region] = card.member
        elif card.context_card is not None:
            self.context_regions[region] = card.context_card
        self.paint_card(card)
