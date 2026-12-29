# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure team card baking, pool header formatting, and localized member activity labels.

Decouples all Rich `Text` card rendering and status copy from `AgentTeamGraph`'s Textual widget
lifecycle so `Overview` and `Agent Team` share one pure presentation layer over `AgentTeamSnapshot`
without cross-widget reach-ins or stale snapshot drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rich.cells import cell_len
from rich.text import Text

from forersi.agent_runtimes.pane_state import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.usage.store import (
    infer_role_name,
    parse_member_seat_and_generation,
)
from forersi.config import UiLanguage
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    BakedCometBox,
    bake_comet_box,
    format_left_right_card_line,
    padded_card_line,
    truncate_cells,
)
from forersi.ui.tui.work_progress.graphs.team_layout import (
    TEAM_CARD_HEIGHT,
    PendingSlotsBox,
    TeamCanvasLayout,
    TeamCardSlot,
    TeamContextSlot,
    TeamHeaderSlot,
    TeamMemberSlot,
    TeamWireGrid,
    WireCellKind,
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
    translate,
)
from forersi.ui.tui.work_progress.session.node_projection import has_current_round_evaluation
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentMemberSnapshot,
    AgentTeamSnapshot,
    humanize_custom_step,
)
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import TeamContextCard
    from forersi.ui.tui.work_progress.session.resource_status import ResourceTelemetrySnapshot
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "TeamCardRenderContext",
    "TeamPlacedCard",
    "bake_team_card",
    "build_team_card_context",
    "build_top_header_row",
    "describe_member_activity",
    "format_team_header",
    "render_pending_slots_box",
    "resolve_team_wire_cell",
]

_WIRE_CELL_STYLES: Mapping[WireCellKind, str] = {
    "label": f"bold {COLOR_SKY}",
    "arrow": f"bold {COLOR_SKY}",
    "wire": COLOR_SKY,
    "oversight_tick": "dim",
}

_BUILTIN_POOL_TITLES: Mapping[str, str] = {
    "explorers": "Exploration pool",
    "experimenters": "Experiment pool",
    "checkers": "Review pool",
    "watchdogs": "Oversight pool",
    "knowledge": "Knowledge pool",
}

_STATIC_RUNNING_STEP_KEYS: Mapping[str, str] = {
    "parse_task": "Parsing task…",
    "handle_team_inbox": "Handling escalation…",
    "resume_guidance": "Confirming resume plan…",
    "prepare_baseline": "Preparing #0 baseline…",
    "bootstrap_baseline": "Preparing #0 baseline…",
    "check_reference_adoption": "Reviewing reference adoption…",
    "adopt_reference": "Reviewing reference adoption…",
    "select_direction": "Selecting direction…",
    "scope_and_design": "Scoping design…",
    "check_knowledge": "Verifying knowledge cards…",
    "curate_batch": "Curating knowledge…",
    "curate_knowledge": "Curating knowledge…",
    "distill_reference": "Distilling reference knowledge…",
    "survey_and_screen": "Surveying primary sources…",
    "author_knowledge": "Authoring knowledge cards…",
    "review_workflow": "Cross-branch review…",
    "diagnose_inner": "Diagnosing inner run…",
}

_ITEMIZED_RUNNING_STEP_KEYS: Mapping[str, tuple[str, str]] = {
    "exploration": ("Implementing {item}…", "Implementing…"),
    "implement_and_probe": ("Implementing {item}…", "Implementing…"),
    "implement_slice_and_verify": ("Implementing {item}…", "Implementing…"),
    "check_publication": ("Auditing {item} publication…", "Auditing publication batch…"),
    "blind_check": ("Auditing {item} publication…", "Auditing publication batch…"),
    "pass1_blind_technical_review": ("Auditing {item} publication…", "Auditing publication batch…"),
    "pass2_craft_and_verdict": ("Auditing {item} publication…", "Auditing publication batch…"),
    "run_experiment": ("Running {item}…", "Running experiment…"),
    "check_experiments": ("Running {item}…", "Checking running experiments…"),
    "conclude_exploration": ("Concluding {item}…", "Analyzing results…"),
    "settle_turn": ("Concluding {item}…", "Analyzing results…"),
    "check_workflow": ("Auditing {item} publication…", "Auditing workflow…"),
    "rsi_checker_pass1": ("Auditing {item} publication…", "Auditing workflow…"),
    "rsi_checker_pass2": ("Auditing {item} publication…", "Auditing workflow…"),
    "evolve_or_observe": ("Supervising {item}…", "Evolving workflow…"),
    "supervise_workflow": ("Supervising {item}…", "Supervising inner run…"),
}

_STATE_LABELS: Mapping[str, str] = {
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
class TeamCardRenderContext:
    """Immutable per-refresh rendering context shared across all cards in one `AgentTeamGraph` pass."""

    snapshot: AgentTeamSnapshot
    language: UiLanguage
    live: bool
    completed: bool
    multi_account_active: bool
    account_peer_labels: tuple[str, ...]
    concluding_item_ids: frozenset[str]
    effective_items_by_id: Mapping[str, ExplorationItem] = field(default_factory=dict)
    resource_telemetry: ResourceTelemetrySnapshot | None = None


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


def build_team_card_context(
    snapshot: AgentTeamSnapshot,
    *,
    language: UiLanguage,
    live: bool,
    completed: bool = False,
    effective_items_by_id: Mapping[str, ExplorationItem] | None = None,
    resource_telemetry: ResourceTelemetrySnapshot | None = None,
) -> TeamCardRenderContext:
    """Derive multi-account attribution, concluding-item set, and telemetry for one render pass."""
    non_terminal = [m for m in snapshot.members if m.state not in TERMINAL_PANE_STATES]
    profile_source = non_terminal if non_terminal else snapshot.members
    distinct_profiles = {m.account_profile for m in profile_source if m.account_profile}
    multi_account_active = len(distinct_profiles) >= 2 or any(
        pool.enabled_count >= 2 or len({pid for _, pid in pool.seat_bindings if pid}) >= 2
        for pool in snapshot.oauth_pools
    )
    items_map = effective_items_by_id or {}
    return TeamCardRenderContext(
        snapshot=snapshot,
        language=language,
        live=live,
        completed=completed,
        multi_account_active=multi_account_active,
        account_peer_labels=_collect_snapshot_account_peer_labels(snapshot)
        if multi_account_active
        else (),
        concluding_item_ids=_resolve_concluding_item_ids(snapshot, items_map),
        effective_items_by_id=items_map,
        resource_telemetry=resource_telemetry,
    )


def format_team_header(
    header: TeamHeaderSlot,
    *,
    language: UiLanguage,
    live: bool,
    resource_telemetry: ResourceTelemetrySnapshot | None = None,
) -> Text:
    """Render one column or inline section header padded to exact `header.width` terminal cells."""
    if header.kind == "title":
        cell = Text(translate(header.title_key, language), style="bold dim", no_wrap=True)
        cell.truncate(header.width, overflow="ellipsis", pad=True)
        return cell

    pool_name = _format_pool_name(header.workgroup, header.members, language=language)
    if header.explorer_slots is not None:
        active_s, quota_s = header.explorer_slots
        quota_txt = "∞" if quota_s == "unlimited" else str(quota_s)
        if not live:
            shown_active = 0
        elif isinstance(quota_s, int):
            shown_active = min(quota_s, max(header.busy_count, active_s))
        else:
            shown_active = max(header.busy_count, active_s)
        base_title = f"{pool_name} {shown_active}/{quota_txt}"
    elif header.members:
        base_title = f"{pool_name} {header.busy_count}/{len(header.members)}"
    else:
        base_title = pool_name

    slot_txt = ""
    slot_style = "dim"
    if (
        header.workgroup == "experimenters"
        and resource_telemetry is not None
        and resource_telemetry.configured_count > 0
    ):
        busy_slots = resource_telemetry.in_use_count if live else 0
        slot_fmt = (
            "Slots {busy}/{online} ({total})"
            if resource_telemetry.configured_count != resource_telemetry.online_count
            else "Slots {busy}/{online}"
        )
        slot_txt = translate(slot_fmt, language).format(
            busy=busy_slots,
            online=resource_telemetry.online_count,
            total=resource_telemetry.configured_count,
        )
        slot_style = COLOR_GREEN if busy_slots > 0 else "dim"

    cell = Text(base_title, style="bold dim", no_wrap=True)
    reserved_slot_w = (2 + cell_len(slot_txt)) if slot_txt else 0
    if header.ready_conclusion_ids:
        ready_str = ", ".join(f"#{rid}" for rid in header.ready_conclusion_ids[:2])
        if len(header.ready_conclusion_ids) > 2:
            ready_str += f" +{len(header.ready_conclusion_ids) - 2}"
        cell.append(f"  {translate('To conclude', language)} {ready_str}", style=COLOR_SKY)
    if header.queued_tokens:
        q_full_lbl = translate(
            "Queued for review"
            if header.workgroup == "checkers"
            else ("Queued for experiment" if header.workgroup == "experimenters" else "Queued"),
            language,
        )
        q_lbl = translate("Queued", language)
        q_two = ", ".join(str(tok) for tok in header.queued_tokens[:2]) + (
            f" +{len(header.queued_tokens) - 2}" if len(header.queued_tokens) > 2 else ""
        )
        q_one = str(header.queued_tokens[0]) + (
            f" +{len(header.queued_tokens) - 1}" if len(header.queued_tokens) > 1 else ""
        )
        q_candidates = dict.fromkeys(
            (
                f"  {q_full_lbl} {q_two}",
                f"  {q_lbl} {q_two}",
                f"  {q_full_lbl} {q_one}",
                f"  {q_lbl} {q_one}",
                f"  {q_lbl} {len(header.queued_tokens)}",
                f" {q_lbl} {q_one}",
            )
        )
        avail_q_w = max(0, header.width - cell.cell_len - reserved_slot_w)
        if chosen_q := next((cand for cand in q_candidates if cell_len(cand) <= avail_q_w), ""):
            cell.append(chosen_q, style=COLOR_AMBER)
    if slot_txt:
        sep = "  " if cell.cell_len + 2 + cell_len(slot_txt) <= header.width else " "
        cell.append(f"{sep}{slot_txt}", style=slot_style)
    cell.truncate(header.width, overflow="ellipsis", pad=True)
    return cell


def build_top_header_row(
    layout: TeamCanvasLayout,
    *,
    language: UiLanguage,
    live: bool,
    resource_telemetry: ResourceTelemetrySnapshot | None = None,
) -> Text | None:
    """Assemble the single multi-column top header row across `layout.top_headers`, or `None` when stacked."""
    if not layout.top_headers:
        return None
    row = Text(" " * layout.pad_x, no_wrap=True)
    cursor_x = layout.pad_x
    for header in layout.top_headers:
        if header.x > cursor_x:
            row.append(" " * (header.x - cursor_x))
        row.append_text(
            format_team_header(
                header,
                language=language,
                live=live,
                resource_telemetry=resource_telemetry,
            )
        )
        cursor_x = header.x + header.width
    return row


def bake_team_card(slot: TeamCardSlot, context: TeamCardRenderContext) -> TeamPlacedCard:
    """Bake one positioned `TeamCardSlot` into an O(1) animated `TeamPlacedCard`."""
    if isinstance(slot, TeamContextSlot):
        return _build_context_card(slot.card, x=slot.x, y=slot.y, width=slot.width)
    if slot.kind == "control":
        return _build_control_column_card(slot, context)
    if slot.kind == "experimenter":
        return _build_experimenter_card(slot, context)
    return _build_pool_worker_card(slot, context)


def resolve_team_wire_cell(wires: TeamWireGrid, x: int, y: int) -> tuple[str, str | None]:
    """Map pure semantic `wires.resolve_cell(x, y)` cells onto Rich styles for `AgentTeamGraph`."""
    glyph, kind = wires.resolve_cell(x, y)
    return glyph, (_WIRE_CELL_STYLES[kind] if kind is not None else None)


def render_pending_slots_box(
    box: PendingSlotsBox,
    *,
    language: UiLanguage,
) -> tuple[Text, Text, Text]:
    """Render the 3-row dashed placeholder card for pending explorer pool slots."""
    title = translate("Pending explorers (×{count})", language).format(count=box.count)
    sub = translate("Starts once baseline #0 is registered", language)
    lbl_t = Text(f"┄ {title} ", no_wrap=True)
    inner_top_w = max(0, box.width - 2)
    if lbl_t.cell_len > inner_top_w:
        lbl_t.truncate(inner_top_w, overflow="ellipsis")
    top = Text(
        "╭" + lbl_t.plain + ("┄" * max(0, inner_top_w - lbl_t.cell_len)) + "╮",
        style="dim",
        no_wrap=True,
    )
    mid = Text.assemble(
        ("┆", "dim"),
        padded_card_line(Text(f"◌ {sub}", style="dim", no_wrap=True), box.width),
        ("┆", "dim"),
    )
    bot = Text("╰" + "┄" * (box.width - 2) + "╯", style="dim", no_wrap=True)
    return (top, mid, bot)


def describe_member_activity(
    member: AgentMemberSnapshot,
    eff_state: str,
    *,
    snapshot: AgentTeamSnapshot,
    language: UiLanguage,
    effective_items_by_id: Mapping[str, ExplorationItem] | None = None,
    concluding_item_ids: frozenset[str] | None = None,
    queued_ids: Sequence[str] = (),
    completed: bool = False,
) -> str:
    """Translate `(role, eff_state, step, slot_stage, item_ids)` into a concise localized status label.

    Pure presentation helper shared by `AgentTeamGraph` cards and `Overview` pre-node activity rows
    so both views read the same current `AgentTeamSnapshot` without cross-widget reach-ins.
    """
    step = member.step or ""
    item_tag = ", ".join(f"#{eid}" for eid in member.item_ids) if member.item_ids else ""

    if eff_state == "running":
        label = _describe_running_step(
            member, step=step, item_tag=item_tag, snapshot=snapshot, language=language
        )
        if member.active_subagents > 0:
            sub_note = (
                translate("sub {active}/{limit}", language).format(
                    active=member.active_subagents,
                    limit=member.max_subagents,
                )
                if member.max_subagents is not None and member.max_subagents > 0
                else translate("sub {active}", language).format(active=member.active_subagents)
            )
            return f"{label} ({sub_note})"
        return label

    if member.step == "cleanup_unconfirmed" and not completed:
        return translate("Experiment cleanup unconfirmed", language)
    if eff_state == "auth_required":
        if member.workgroup == "global" and snapshot.auth_required_harnesses:
            return translate("Sign in required ({harnesses})", language).format(
                harnesses=", ".join(snapshot.auth_required_harnesses)
            )
        return translate("Sign in required", language)
    if eff_state == "quota_exhausted":
        return translate("Awaiting quota", language)

    if eff_state not in PAUSED_PANE_STATES:
        concluding = (
            concluding_item_ids
            if concluding_item_ids is not None
            else _resolve_concluding_item_ids(snapshot, effective_items_by_id)
        )
        if member.slot_stage == "await_closeout":
            return (
                translate("Waiting on {item} closeout", language).format(item=item_tag)
                if item_tag
                else translate("Awaiting closeout", language)
            )
        if member.slot_stage == "await_experiment" and item_tag:
            if member.item_id in queued_ids:
                return translate("{item} queued for experiment", language).format(item=item_tag)
            if member.item_id is not None and member.item_id in concluding:
                return translate("{item} awaiting conclusion", language).format(item=item_tag)
            return translate("Waiting on {item} experiment", language).format(item=item_tag)
        if (member.slot_stage == "blind_check" or member.step == "blind_check") and item_tag:
            checker_active = member.item_id is not None and any(
                (m.workgroup == "checkers" or m.role == "Checker")
                and m.state == "running"
                and member.item_id in m.item_ids
                for m in snapshot.members
            )
            key = "Waiting on {item} review" if checker_active else "{item} queued for review"
            return translate(key, language).format(item=item_tag)
        if (
            member.leased_units or member.monitoring_gpu or member.workgroup == "experimenters"
        ) and item_tag:
            return translate("Monitoring {item}", language).format(item=item_tag)
        if (
            member.workgroup == "supervisors"
            or member.role == "Supervisor"
            or member.slot_stage == "sleep_monitor_inner"
        ) and eff_state in ("waiting", "sleeping"):
            return (
                translate("Monitoring {item} inner run", language).format(item=item_tag)
                if item_tag
                else translate("Monitoring inner run", language)
            )
        if (
            member.slot_stage == "await_instruction"
            or (
                (member.workgroup == "maintainers" or member.role == "Maintainer")
                and eff_state == "sleeping"
            )
        ) and eff_state in ("waiting", "sleeping"):
            return (
                translate("{item} awaiting instruction", language).format(item=item_tag)
                if item_tag
                else translate("Awaiting instruction", language)
            )
        if eff_state in ("waiting", "queued", "sleeping"):
            if item_tag and member.item_id is not None:
                if member.item_id in concluding:
                    return translate("{item} awaiting conclusion", language).format(item=item_tag)
                if effective_items_by_id and (
                    bound_item := effective_items_by_id.get(member.item_id)
                ) is not None:
                    if bound_item.status in ("queued_for_experiment", "experimenting"):
                        return translate("Awaiting {item} eval", language).format(item=item_tag)
                    if bound_item.status == "pending_confirmation":
                        return translate("Awaiting {item} review", language).format(item=item_tag)
                if (
                    eff_state == "queued"
                    or member.workgroup == "explorers"
                    or member.role == "Explorer"
                ):
                    return translate("{item} awaiting slot", language).format(item=item_tag)
            if member.workgroup == "experimenters" or member.role == "Experimenter":
                if queued_ids:
                    return translate("Awaiting {item} eval", language).format(
                        item=f"#{next(iter(queued_ids))}"
                    )
                return translate("Awaiting experiment queue", language)
            if member.workgroup == "checkers" or member.role == "Checker":
                ck_q = next((qs for wg, qs in snapshot.pool_queues if wg == "checkers"), ())
                if ck_q:
                    first_ck = str(ck_q[0]).strip()
                    tag_ck = first_ck if first_ck.startswith("#") else f"#{first_ck}"
                    return translate("Awaiting {item} review", language).format(item=tag_ck)
                return translate("Awaiting review queue", language)
            if member.workgroup == "watchdogs" or member.role == "Watchdog":
                return translate("Oversight standby", language)
            if member.workgroup == "knowledge" or member.role == "Knowledge":
                return translate("Awaiting curation batch", language)
            if eff_state != "sleeping":
                return translate("Awaiting slot", language)

    if eff_state == "retired" and completed:
        return translate("Finished", language)
    return translate(_STATE_LABELS.get(eff_state, eff_state.capitalize()), language)


# -------------------------------------------------------------------------
# Internal card builders, visual resolution, and badge formatters
# -------------------------------------------------------------------------


def _resolve_concluding_item_ids(
    snapshot: AgentTeamSnapshot,
    effective_items_by_id: Mapping[str, ExplorationItem] | None = None,
) -> frozenset[str]:
    """Return all item IDs that finished evaluation and currently await authoring conclusion."""
    concluding = set(snapshot.pending_conclusion_ids)
    if effective_items_by_id:
        for item_id, item in effective_items_by_id.items():
            if (
                item.status in ("exploring", "approved")
                and not item.branch_stop_reason
                and has_current_round_evaluation(item)
            ):
                concluding.add(item_id)
    return frozenset(concluding)


def _format_pool_name(
    workgroup: str,
    members: Sequence[AgentMemberSnapshot],
    *,
    language: UiLanguage,
) -> str:
    """Derive a clean localized pool title for any built-in or custom workgroup/role."""
    if key := _BUILTIN_POOL_TITLES.get(workgroup):
        return translate(key, language)
    role_raw = (
        members[0].role
        if members and members[0].role
        else infer_role_name(workgroup.rstrip("s"), {})
    )
    role_label = translate(role_raw, language)
    if language == "zh":
        return f"{role_label}{' ' if role_label.isascii() else ''}池"
    return f"{role_label} pool"


def _describe_running_step(
    member: AgentMemberSnapshot,
    *,
    step: str,
    item_tag: str,
    snapshot: AgentTeamSnapshot,
    language: UiLanguage,
) -> str:
    """Resolve the active-step verb phrase when a member is in `running` state."""
    if static_key := _STATIC_RUNNING_STEP_KEYS.get(step):
        return translate(static_key, language)
    if itemized := _ITEMIZED_RUNNING_STEP_KEYS.get(step):
        with_item_key, fallback_key = itemized
        return (
            translate(with_item_key, language).format(item=item_tag)
            if item_tag
            else translate(fallback_key, language)
        )
    if step in ("study_framework", "study_primary", "study_environment"):
        if member.workgroup == "experimenters":
            return translate("Preparing cluster & runbook…", language)
        if member.workgroup == "watchdogs":
            return translate("Auditing codebase & eval rules…", language)
        return translate("Studying framework…", language)
    if step == "watchdog_review":
        return translate(
            "Inspecting target session…" if snapshot.context_cards else "Cross-branch review…",
            language,
        )
    return humanize_custom_step(step, item_tag) if step else translate("Running…", language)


def _build_context_card(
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
        height=TEAM_CARD_HEIGHT,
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
        height=TEAM_CARD_HEIGHT,
        working=ctx_card.working,
        baked=baked,
        context_card=ctx_card,
    )


def _build_control_column_card(
    slot: TeamMemberSlot,
    context: TeamCardRenderContext,
) -> TeamPlacedCard:
    """Build a 4-row Column 0 entry or auxiliary oversight/knowledge card."""
    member = slot.member
    in_aux_pool = slot.in_aux_pool
    is_entry = not in_aux_pool and member.workgroup == "global"
    flags = slot.flags
    refresh_due = (
        flags.entry_live
        and is_entry
        and member.rotation_recommended
        and not flags.working
        and flags.eff_state not in ({"auth_required"} | PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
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
    color, muted, name_style, status_style = _resolve_member_card_visual(
        flags.eff_state,
        live=flags.entry_live,
        working=flags.working,
        active_color=(
            role_color
            if (flags.entry_live and (is_entry or flags.working or flags.is_waiting))
            else None
        ),
        is_sleeping=flags.is_sleeping,
        alert_override=refresh_due,
        color_status_when_idle=(not in_aux_pool or flags.is_waiting or flags.is_sleeping),
    )
    probe_left = _format_member_name_cell(
        member, context=context, name_style=name_style, width=slot.width, muted=muted
    )
    inner_budget = max(8, slot.width - 4)
    right_top = Text(no_wrap=True)
    has_aux_items = bool(in_aux_pool and (flags.working or flags.is_waiting) and member.item_ids)
    if has_aux_items:
        right_top.append(
            " ".join(f"#{eid}" for eid in member.item_ids[:2]),
            style=f"bold {role_color}",
        )
    elif in_aux_pool and (
        badge := _format_role_delivery_badge(
            member,
            review_count=slot.review_count,
            probe_left_w=probe_left.cell_len,
            inner_budget=inner_budget,
            language=context.language,
            aux_only=True,
        )
    ):
        right_top.append(badge, style="dim")

    deferred_top_stat = ""
    if not has_aux_items and right_top.plain and probe_left.cell_len + right_top.cell_len + 2 > inner_budget:
        deferred_top_stat = right_top.plain
        right_top = Text(no_wrap=True)

    status_right = ""
    if refresh_due:
        status_text = (
            translate("Compacted {count}x (press R to refresh)", context.language).format(
                count=member.compaction_events
            )
            if member.compaction_events >= 1
            else translate("Context ceiling reached (press R to refresh)", context.language)
        )
    else:
        status_text = describe_member_activity(
            member,
            flags.eff_state,
            snapshot=context.snapshot,
            language=context.language,
            effective_items_by_id=context.effective_items_by_id,
            concluding_item_ids=context.concluding_item_ids,
            completed=context.completed,
        )
        if flags.eff_state not in ("auth_required", "quota_exhausted"):
            if member.oversight_note:
                if not flags.working:
                    status_text = f"{status_text}  {member.oversight_note}"
                else:
                    status_right = member.oversight_note
            elif deferred_top_stat:
                status_right = deferred_top_stat
            elif slot.review_count > 0 and not flags.working and not right_top.plain:
                status_right = translate("{count} reviews", context.language).format(
                    count=slot.review_count
                )

    return _finalize_member_card(
        slot,
        context=context,
        color=color,
        muted=muted,
        working=flags.working,
        eff_state=flags.eff_state,
        name_style=name_style,
        probe_left=probe_left,
        right_top=right_top,
        status_text=status_text,
        status_style=status_style,
        status_right=status_right,
    )


def _build_pool_worker_card(
    slot: TeamMemberSlot,
    context: TeamCardRenderContext,
) -> TeamPlacedCard:
    """Build a stage worker card showing logical seat/shift, `#ID` + parent lineage, and deliveries."""
    member = slot.member
    flags = slot.flags
    active_color = (
        COLOR_BLUE
        if flags.working
        else (COLOR_AMBER if flags.is_queued else (COLOR_SKY if flags.is_waiting else None))
    )
    color, muted, name_style, status_style = _resolve_member_card_visual(
        flags.eff_state,
        live=context.live,
        working=flags.working,
        active_color=active_color,
        is_sleeping=flags.is_sleeping,
        bold_idle_name=False,
    )
    probe_left = _format_member_name_cell(
        member, context=context, name_style=name_style, width=slot.width, muted=muted
    )
    badge_style = (
        COLOR_AMBER
        if flags.is_queued
        else (
            COLOR_SKY
            if flags.is_waiting
            else (
                COLOR_SLATE
                if flags.eff_state == "paused"
                else ("dim" if muted else f"bold {COLOR_BLUE}")
            )
        )
    )

    inner_budget = max(12, slot.width - 4)
    right_top = Text(no_wrap=True)
    if member.item_ids:
        right_top.append(" ".join(f"#{eid}" for eid in member.item_ids[:2]), style=badge_style)
        if member.parent_anchor_ids and member.workgroup == "explorers":
            p_list = ",".join(f"#{pid}" for pid in member.parent_anchor_ids[:2])
            if len(member.parent_anchor_ids) > 2:
                p_list += "…"
            p_tag = f" 源自 {p_list}" if context.language == "zh" else f" from {p_list}"
            if probe_left.cell_len + right_top.cell_len + cell_len(p_tag) + 2 <= inner_budget:
                right_top.append(p_tag, style="dim")
    elif badge := _format_role_delivery_badge(
        member,
        review_count=slot.review_count,
        probe_left_w=probe_left.cell_len,
        inner_budget=inner_budget,
        language=context.language,
        aux_only=False,
    ):
        right_top.append(badge, style="dim")

    status_text = describe_member_activity(
        member,
        flags.eff_state,
        snapshot=context.snapshot,
        language=context.language,
        effective_items_by_id=context.effective_items_by_id,
        concluding_item_ids=context.concluding_item_ids,
        queued_ids=context.snapshot.queued_experiment_ids,
        completed=context.completed,
    )
    status_right = ""
    if member.oversight_note and not flags.working and not flags.is_waiting:
        status_right = member.oversight_note
    elif slot.review_count > 0 and not flags.working and not flags.is_waiting and not right_top.plain:
        status_right = translate("{count} reviews", context.language).format(count=slot.review_count)
    elif member.item_ids and member.delivered_count > 0:
        done_key = (
            "{count} reviewed"
            if member.workgroup == "checkers"
            else ("{count} cards" if member.workgroup == "knowledge" else "{count} done")
        )
        status_right = translate(done_key, context.language).format(count=member.delivered_count)

    if (
        not member.item_ids
        and right_top.plain
        and not status_right
        and probe_left.cell_len + right_top.cell_len + 2 > inner_budget
    ):
        status_right = right_top.plain
        right_top = Text(no_wrap=True)

    return _finalize_member_card(
        slot,
        context=context,
        color=color,
        muted=muted,
        working=flags.working,
        eff_state=flags.eff_state,
        name_style=name_style,
        probe_left=probe_left,
        right_top=right_top,
        status_text=status_text,
        status_style=status_style,
        status_right=status_right,
    )


def _build_experimenter_card(
    slot: TeamMemberSlot,
    context: TeamCardRenderContext,
) -> TeamPlacedCard:
    """Build a resource-leasing worker card showing logical shift, compute lease, and `#ID` runs."""
    member = slot.member
    flags = slot.flags
    cleanup_alert = member.step == "cleanup_unconfirmed" and not context.completed
    color, muted, name_style, status_style = _resolve_member_card_visual(
        flags.eff_state,
        live=context.live,
        working=flags.working,
        active_color=(
            COLOR_SKY
            if (context.live and (flags.working or member.leased_units or flags.is_waiting))
            else None
        ),
        is_sleeping=flags.is_sleeping,
        ready_color=COLOR_GREEN,
        alert_override=cleanup_alert,
    )
    is_paused = flags.eff_state == "paused" and not cleanup_alert
    probe_left = _format_member_name_cell(
        member, context=context, name_style=name_style, width=slot.width, muted=muted
    )
    item_badge = " ".join(f"#{eid}" for eid in member.item_ids)
    units_str = truncate_cells(", ".join(member.leased_units), 12, strip_trailing="_-, ")
    accent_color = COLOR_AMBER if cleanup_alert else COLOR_SKY
    chip_color = "dim" if muted else (COLOR_SLATE if is_paused else accent_color)
    badge_color = "dim" if muted else (COLOR_SLATE if is_paused else f"bold {accent_color}")
    inner_budget = max(12, slot.width - 4)
    right_top = Text(no_wrap=True)
    units_on_top = bool(
        units_str
        and probe_left.cell_len + cell_len(units_str) + cell_len(item_badge) + (4 if item_badge else 2)
        <= inner_budget
    )
    if units_on_top:
        right_top.append(units_str, style=chip_color)
    if right_top.plain and item_badge:
        right_top.append("  ", style="dim")
    if item_badge:
        right_top.append(item_badge, style=badge_color)

    exp_status = describe_member_activity(
        member,
        flags.eff_state,
        snapshot=context.snapshot,
        language=context.language,
        effective_items_by_id=context.effective_items_by_id,
        concluding_item_ids=context.concluding_item_ids,
        completed=context.completed,
    )
    status_right = (
        (
            translate("1 eval", context.language)
            if member.delivered_count == 1
            else translate("{count} evals", context.language).format(count=member.delivered_count)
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

    return _finalize_member_card(
        slot,
        context=context,
        color=color,
        muted=muted,
        working=flags.working,
        eff_state=flags.eff_state,
        name_style=name_style,
        probe_left=probe_left,
        right_top=right_top,
        status_text=exp_status,
        status_style=status_style,
        status_right=status_right,
    )


def _finalize_member_card(
    slot: TeamMemberSlot,
    *,
    context: TeamCardRenderContext,
    color: str,
    muted: bool,
    working: bool,
    eff_state: str,
    name_style: str,
    probe_left: Text,
    right_top: Text,
    status_text: str,
    status_style: str,
    status_right: str = "",
) -> TeamPlacedCard:
    """Assemble top line + status line and bake the 4-row animated `BakedCometBox` card."""
    member = slot.member
    if right_top.plain:
        left_name = _format_member_name_cell(
            member,
            context=context,
            name_style=name_style,
            width=slot.width,
            right_width=right_top.cell_len,
            muted=muted,
        )
        top_line = format_left_right_card_line(left=left_name, right=right_top, width=slot.width)
    else:
        top_line = padded_card_line(probe_left, slot.width)

    model_tag = format_model_effort_badge(
        member.model,
        member.effort,
        max_cells=max(4, slot.width - 7),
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
            8, slot.width - 4
        ):
            status_row = format_left_right_card_line(
                left=left_status,
                right=Text(status_right, style="dim", no_wrap=True),
                width=slot.width,
            )
        else:
            status_row = padded_card_line(left_status, slot.width)
        return [top_line, status_row]

    if member.agent == AUTO_EVAL_AGENT_NAME:
        if context.language == "zh":
            header_right = "0-token ↗" if member.item_ids else "0-token"
        else:
            header_right = "↗" if member.item_ids else ""
    else:
        header_right = f"{model_tag} ↗" if model_tag else "↗"

    baked = bake_comet_box(
        width=slot.width,
        height=TEAM_CARD_HEIGHT,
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
        x=slot.x,
        y=slot.y,
        width=slot.width,
        height=TEAM_CARD_HEIGHT,
        working=working,
        baked=baked,
        member=member,
    )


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


def _format_role_delivery_badge(
    member: AgentMemberSnapshot,
    *,
    review_count: int,
    probe_left_w: int,
    inner_budget: int,
    language: UiLanguage,
    aux_only: bool,
) -> str:
    """Format compact right-top delivery count for watchdogs, knowledge, checkers, and general workers."""
    if member.workgroup == "watchdogs" and (review_count > 0 or member.delivered_count > 0):
        cnt = max(review_count, member.delivered_count)
        full_rep = translate("{count} reports", language).format(count=cnt)
        short_rep = translate("{count} checks", language).format(count=cnt)
        return full_rep if probe_left_w + cell_len(full_rep) + 2 <= inner_budget else short_rep
    if member.workgroup == "knowledge" and member.delivered_count > 0:
        return translate("{count} cards", language).format(count=member.delivered_count)
    if aux_only:
        return ""
    if member.workgroup == "checkers" and member.delivered_count > 0:
        return translate("{count} reviewed", language).format(count=member.delivered_count)
    if member.delivered_count > 0:
        return translate("{count} delivered", language).format(count=member.delivered_count)
    return ""


def _resolve_logical_seat_parts(
    member: AgentMemberSnapshot,
    *,
    language: UiLanguage,
) -> tuple[str, str]:
    """Return `(base_seat_name, shift_tag)` for consolidated multi-generation seats."""
    if member.agent == AUTO_EVAL_AGENT_NAME:
        return (translate("0-token eval", language), "")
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
        translate("Shift {gen}", language).format(gen=member.generation)
        if language == "zh"
        else f"G{member.generation}"
    )
    return (base_name, shift_tag)


def _format_member_name_cell(
    member: AgentMemberSnapshot,
    *,
    context: TeamCardRenderContext,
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
    base_name, shift_tag = _resolve_logical_seat_parts(member, language=context.language)
    min_name_w = _min_member_name_budget(base_name)
    full_name_w = cell_len(base_name)
    shift_w = (1 + cell_len(shift_tag)) if shift_tag else 0
    show_shift = bool(shift_tag) and (avail - shift_w >= min_name_w)
    rem_after_shift = avail - (shift_w if show_shift else 0)

    steps_str = _format_team_member_steps_badge(
        member.tool_calls,
        language=context.language,
        max_cells=rem_after_shift - full_name_w - 1,
    )
    steps_w = (1 + cell_len(steps_str)) if steps_str else 0
    rem_w = rem_after_shift - steps_w

    raw_acct = (
        member.account_label.strip()
        if (context.multi_account_active and member.account_label)
        else ""
    )
    shown_chip = ""
    if raw_acct:
        full_handle = format_compact_account_handle(
            raw_acct,
            max_cells=max(24, rem_w),
            peer_labels=context.account_peer_labels,
        )
        min_chip_budget = 6
        if full_handle and full_name_w + 1 + cell_len(full_handle) <= rem_w:
            shown_name, shown_chip = base_name, full_handle
        elif full_name_w + 1 + min_chip_budget <= rem_w:
            shown_name = base_name
            shown_chip = format_compact_account_handle(
                raw_acct,
                max_cells=rem_w - full_name_w - 1,
                peer_labels=context.account_peer_labels,
            )
        elif min_name_w + 1 + min_chip_budget <= rem_w:
            preferred_chip_w = min(
                cell_len(full_handle) if full_handle else 10, max(min_chip_budget, 9)
            )
            shown_name = _truncate_member_name_preserving_seat(
                base_name, max(min_name_w, rem_w - 1 - preferred_chip_w)
            )
            shown_chip = format_compact_account_handle(
                raw_acct,
                max_cells=rem_w - cell_len(shown_name) - 1,
                peer_labels=context.account_peer_labels,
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
    if steps_str:
        name_cell.append(f" {steps_str}", style="dim")
    if shown_chip:
        name_cell.append(f" {shown_chip}", style="dim" if muted else COLOR_SKY)
    return name_cell


def _format_team_member_steps_badge(
    tool_calls: int,
    *,
    language: UiLanguage,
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
    return next((cand for cand in candidates if cell_len(cand) <= max_cells), "")


def _min_member_name_budget(agent_name: str) -> int:
    """Return the minimum cell width required to keep `agent_name`'s seat suffix readable."""
    head, _, _ = parse_member_seat_and_generation(agent_name)
    if agent_name.startswith(f"{head}-") and len(head) < len(agent_name):
        tail = agent_name[len(head) :]
        return cell_len(tail) + max(1, cell_len(head[:1])) + 1
    return 4


def _truncate_member_name_preserving_seat(agent_name: str, max_width: int) -> str:
    """Shorten a numbered seat label (`experimenter-1-10` -> `ex…-1-10`) keeping its seat suffix."""
    if cell_len(agent_name) <= max_width:
        return agent_name
    head, _, _ = parse_member_seat_and_generation(agent_name)
    if agent_name.startswith(f"{head}-") and len(head) < len(agent_name):
        tail = agent_name[len(head) :]
        tail_w = cell_len(tail)
        if max_width >= tail_w + 2:
            short_head = truncate_cells(head, max_width - tail_w)
            if short_head and short_head != "…":
                return f"{short_head}{tail}"
    return truncate_cells(agent_name, max_width)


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
