# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner read-only node visual status, waiting sub-phase, and provisional card projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from forersi.agent_runtimes.base_runtime import TERMINAL_PANE_STATES
from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage
from forersi.reporting import ComparisonKey, MeasuredBaseline
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_SKY,
    COLOR_SLATE,
    STATUS_STYLES,
    DisplayStatus,
    LiveItemSubphase,
    provisional_step_label,
    resolve_node_display_color,
    translate,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    SessionPhaseTimingContext,
    is_co_lease_standby_node,
    minute_display_bucket,
    provisional_timing_signature,
    resolve_node_phase_timings,
    resolve_provisional_elapsed_seconds,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    PASSIVE_MEMBER_STEPS,
    POST_NODE_STEPS,
    SETTLED_ITEM_STATUSES,
    AgentTeamSnapshot,
    effective_member_state,
    member_number_key,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, SessionProgress

__all__ = [
    "NodeStatusProjection",
    "NodeVisualState",
    "ProvisionalNode",
    "build_active_nodes_timing_signature",
    "build_node_status_projection",
    "has_current_round_evaluation",
    "item_matches_provisional_seat",
    "resolve_provisional_visual",
]

_STATUS_GLYPHS: dict[DisplayStatus, str] = {
    "pending_confirmation": "◌",
    "approved": "●",
    "rejected": "✕",
    "exploring": "●",
    "queued_for_experiment": "◷",
    "experimenting": "●",
    "blocked": "!",
    "retired": "○",
    "mature": "✓",
}

_SUBPHASE_LABEL_KEYS: dict[LiveItemSubphase, str] = {
    "reviewing": "Reviewing",
    "queued_for_review": "Queued for review",
    "awaiting_conclusion": "Awaiting conclusion",
    "awaiting_closeout": "Awaiting closeout",
    "monitoring_inner": "Monitoring inner run",
    "awaiting_instruction": "Awaiting instruction",
    "awaiting_quota": "Awaiting quota",
    "awaiting_auth": "Sign in required",
    "awaiting_slot": "Awaiting slot",
}


@dataclass(frozen=True, slots=True)
class ProvisionalNode:
    """Read-only view projection of an authoring seat working in a pre-node direction/study step."""

    workgroup: str
    agent: str
    role: str
    step: str
    state: str = "running"
    turn_started_at_seconds: float | None = None
    model: str | None = None
    effort: str | None = None
    specialty: str | None = None
    active_subagents: int = 0
    max_subagents: int | None = None
    prior_agents: tuple[str, ...] = ()
    parent_anchor_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NodeVisualState:
    """Single-owner visual projection for one `ExplorationItem` across DAG, tabs, and Overview."""

    status: DisplayStatus
    subphase: LiveItemSubphase | None
    glyph: str
    color: str
    label: str
    phase_label: str
    inactive_label: str | None
    blocker: str | None
    working: bool


@dataclass(frozen=True, slots=True)
class _ProvisionalVisualState:
    """Single-owner visual projection for one pre-node `ProvisionalNode` across DAG and Proposal."""

    eff_state: str
    glyph: str
    color: str
    card_label: str
    detail_label: str
    working: bool


@dataclass(frozen=True, slots=True)
class NodeStatusProjection:
    """Immutable per-snapshot cache of `provisional_nodes` and per-`#ID` `NodeVisualState`s."""

    provisional_nodes: tuple[ProvisionalNode, ...] = ()
    by_id: tuple[tuple[str, NodeVisualState], ...] = ()
    live: bool = False
    completed: bool = False
    terminal_stopped: bool = False
    language: UiLanguage = "en"

    def status_map(self) -> dict[str, NodeVisualState]:
        """Return a `{exploration_id: NodeVisualState}` lookup map for batch callers."""
        return dict(self.by_id)

    def status_label_for_key(self, status: DisplayStatus) -> str:
        """Return localized phase text for a summary bucket (`Overview` status counts)."""
        phase = translate(STATUS_STYLES[status][0], self.language)
        if status in ACTIVE_STATUSES or status == "queued_for_experiment":
            if self.completed or self.terminal_stopped:
                return translate("{phase} ({state})", self.language).format(
                    phase=phase,
                    state=translate("Stopped", self.language),
                )
            if not self.live:
                return translate("{phase} ({state})", self.language).format(
                    phase=phase,
                    state=translate("Paused", self.language),
                )
        return phase

    def visual_for(
        self,
        item: ExplorationItem,
        *,
        team_snapshot: AgentTeamSnapshot | None = None,
        phase_timing_context: SessionPhaseTimingContext | None = None,
        session_progress: SessionProgress | None = None,
        baselines: Mapping[ComparisonKey, MeasuredBaseline] | None = None,
        items_by_id: Mapping[str, ExplorationItem] | None = None,
    ) -> NodeVisualState:
        """Return cached `NodeVisualState` for `item` in O(1), computing on the fly only if unindexed."""
        if item.exploration_id is not None:
            for eid, vis in self.by_id:
                if eid == item.exploration_id:
                    return vis
        return _resolve_item_visual_state(
            item,
            team_snapshot=team_snapshot or AgentTeamSnapshot(),
            phase_timing_context=phase_timing_context or SessionPhaseTimingContext(),
            session_progress=session_progress or SessionProgress(),
            baselines=baselines or {},
            items_by_id=items_by_id or {},
            live=self.live,
            completed=self.completed,
            terminal_stopped=self.terminal_stopped,
            language=self.language,
        )


def build_node_status_projection(
    items: Sequence[ExplorationItem],
    *,
    team_snapshot: AgentTeamSnapshot,
    phase_timing_context: SessionPhaseTimingContext,
    session_progress: SessionProgress,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    live: bool,
    completed: bool,
    terminal_stopped: bool,
    language: UiLanguage,
) -> NodeStatusProjection:
    """Compute immutable `NodeStatusProjection` (`provisional_nodes` + per-`#ID` visuals) once per snapshot."""
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    provisional = _project_provisional_nodes(
        team_snapshot,
        items,
        phase_timing_context=phase_timing_context,
        live=live,
        completed=completed,
    )
    visuals: list[tuple[str, NodeVisualState]] = []
    for item in items:
        if item.exploration_id is None:
            continue
        vis = _resolve_item_visual_state(
            item,
            team_snapshot=team_snapshot,
            phase_timing_context=phase_timing_context,
            session_progress=session_progress,
            baselines=baselines,
            items_by_id=items_by_id,
            live=live,
            completed=completed,
            terminal_stopped=terminal_stopped,
            language=language,
        )
        visuals.append((item.exploration_id, vis))
    return NodeStatusProjection(
        provisional_nodes=provisional,
        by_id=tuple(visuals),
        live=live,
        completed=completed,
        terminal_stopped=terminal_stopped,
        language=language,
    )


def build_active_nodes_timing_signature(
    items: Sequence[ExplorationItem],
    node_projection: NodeStatusProjection,
    *,
    phase_timing_context: SessionPhaseTimingContext,
    show_live_progress: bool,
    live_active_seconds: float | None,
    now_epoch: float,
    include_minutes: bool,
) -> tuple[tuple[object, ...], ...]:
    """Build deduplicated UI render signatures across unsettled `ExplorationItem`s and `provisional_nodes`."""
    vis_map = node_projection.status_map()
    entries: list[tuple[object, ...]] = []
    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        vis = vis_map.get(eid) or node_projection.visual_for(
            item,
            phase_timing_context=phase_timing_context,
        )
        if item.status in SETTLED_ITEM_STATUSES and vis.subphase is None:
            continue
        timings = resolve_node_phase_timings(
            item,
            status=vis.status,
            subphase=vis.subphase,
            inactive=bool(vis.inactive_label),
            show_live_progress=show_live_progress,
            live_active_seconds=live_active_seconds,
            now_epoch=now_epoch,
            context=phase_timing_context,
        )
        if include_minutes:
            entries.append((eid, vis.status, vis.subphase, timings.display_signature()))
        else:
            entries.append(
                (
                    eid,
                    vis.status,
                    vis.subphase,
                    timings.active_phase,
                    timings.co_lease_standby,
                    (
                        minute_display_bucket(timings.estimated_experiment_seconds)
                        if timings.estimated_experiment_seconds is not None
                        else None
                    ),
                )
            )
    for pnode in node_projection.provisional_nodes:
        if include_minutes:
            el_s, has_el = resolve_provisional_elapsed_seconds(
                pnode.turn_started_at_seconds,
                workgroup=pnode.workgroup,
                agent=pnode.agent,
                step=pnode.step,
                show_live_progress=show_live_progress,
                live_active_seconds=live_active_seconds,
                context=phase_timing_context,
            )
            entries.append(
                (
                    "provisional",
                    pnode.workgroup,
                    pnode.agent,
                    pnode.step,
                    pnode.state,
                    provisional_timing_signature(el_s, has_elapsed=has_el),
                )
            )
        else:
            entries.append(
                (
                    "provisional",
                    pnode.workgroup,
                    pnode.agent,
                    pnode.role,
                    pnode.step,
                    pnode.state,
                    pnode.model,
                    pnode.effort,
                    pnode.active_subagents,
                    pnode.max_subagents,
                    pnode.prior_agents,
                    pnode.turn_started_at_seconds is not None,
                )
            )
    return tuple(entries)


def resolve_provisional_visual(
    node: ProvisionalNode,
    *,
    live: bool,
    completed: bool,
    language: UiLanguage,
    mini: bool = False,
    compact_card: bool = False,
) -> _ProvisionalVisualState:
    """Resolve `(eff_state, glyph, color, card_label, detail_label, working)` for `node`."""
    eff_state = effective_member_state(node.state, live=live, completed=completed)
    working = live and eff_state == "running"
    card_phase = provisional_step_label(
        node.step,
        language,
        mini=mini or compact_card,
    )
    full_phase = provisional_step_label(node.step, language, mini=False)
    if working:
        return _ProvisionalVisualState(
            eff_state=eff_state,
            glyph="∷",
            color=COLOR_BLUE,
            card_label=card_phase,
            detail_label=full_phase,
            working=True,
        )
    if live and eff_state == "queued":
        wait_lbl = translate("Awaiting slot", language)
        return _ProvisionalVisualState(
            eff_state=eff_state,
            glyph="◷",
            color=COLOR_AMBER,
            card_label=wait_lbl,
            detail_label=f"{full_phase}  {wait_lbl}",
            working=False,
        )
    if eff_state == "quota_exhausted":
        wait_lbl = translate("Awaiting quota", language)
        return _ProvisionalVisualState(
            eff_state=eff_state,
            glyph="!",
            color=COLOR_AMBER,
            card_label=wait_lbl,
            detail_label=f"{full_phase}  {wait_lbl}",
            working=False,
        )
    if eff_state == "auth_required":
        wait_lbl = translate("Sign in required", language)
        return _ProvisionalVisualState(
            eff_state=eff_state,
            glyph="!",
            color=COLOR_AMBER,
            card_label=wait_lbl,
            detail_label=f"{full_phase}  {wait_lbl}",
            working=False,
        )
    paused_lbl = translate("Paused", language)
    return _ProvisionalVisualState(
        eff_state=eff_state,
        glyph="‖",
        color=COLOR_SLATE,
        card_label=translate("{phase} ({state})", language).format(
            phase=card_phase,
            state=paused_lbl,
        ),
        detail_label=translate("{phase} ({state})", language).format(
            phase=full_phase,
            state=paused_lbl,
        ),
        working=False,
    )


def has_current_round_evaluation(item: ExplorationItem) -> bool:
    """Return `True` when `item` holds settled current-round evaluation outputs awaiting conclusion."""
    return bool(item.experiment_result or item.measurements or item.measured_at_seconds is not None)


def item_matches_provisional_seat(
    item: ExplorationItem,
    *,
    workgroup: str,
    agent: str,
    prefix: str,
    seat: int,
) -> bool:
    """Return `True` when `item` was authored by `(workgroup, agent)` or its rotated seat number."""
    wg_hint, bare_author = split_member_reference(item.explorer_name)
    if not bare_author:
        return False
    item_wg = item.workgroup_name or wg_hint or ""
    if item_wg and workgroup and item_wg != workgroup:
        return False
    if bare_author == agent:
        return True
    cand_prefix, cand_seat, _ = parse_member_seat_and_generation(bare_author)
    if seat > 0:
        return cand_prefix.lower() == prefix and cand_seat == seat
    return cand_prefix.lower() == prefix and bool(workgroup)


def _resolve_item_visual_state(
    item: ExplorationItem,
    *,
    team_snapshot: AgentTeamSnapshot,
    phase_timing_context: SessionPhaseTimingContext,
    session_progress: SessionProgress,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    live: bool,
    completed: bool,
    terminal_stopped: bool,
    language: UiLanguage,
) -> NodeVisualState:
    """Resolve `(status, subphase, glyph, color, label, phase_label, working)` for `item`."""
    blocker = _resolve_item_blocker(
        item,
        session_progress=session_progress,
        live=live,
        language=language,
    )
    status = _resolve_display_status(
        item,
        blocker=blocker,
        team_snapshot=team_snapshot,
        phase_timing_context=phase_timing_context,
        live=live,
        completed=completed,
    )
    subphase = _resolve_live_item_subphase(
        item,
        status,
        team_snapshot=team_snapshot,
        phase_timing_context=phase_timing_context,
        live=live,
        completed=completed,
        terminal_stopped=terminal_stopped,
    )
    inactive_label: str | None = None
    if status in ACTIVE_STATUSES or status == "queued_for_experiment" or subphase is not None:
        if item.branch_stop_reason or completed or terminal_stopped:
            inactive_label = translate("Stopped", language)
        elif not live:
            inactive_label = translate("Paused", language)

    if subphase == "reviewing":
        color = COLOR_SKY
        glyph = _STATUS_GLYPHS.get("experimenting", "●")
    elif subphase in (
        "queued_for_review",
        "awaiting_conclusion",
        "awaiting_closeout",
        "monitoring_inner",
        "awaiting_instruction",
    ):
        color = COLOR_SKY
        glyph = "◌"
    elif subphase in ("awaiting_quota", "awaiting_auth"):
        color = COLOR_AMBER
        glyph = "!"
    elif subphase == "awaiting_slot":
        color = COLOR_AMBER
        glyph = _STATUS_GLYPHS.get("queued_for_experiment", "◷")
    else:
        color = resolve_node_display_color(
            item,
            status,
            baselines=baselines,
            items_by_id=items_by_id,
        )
        glyph = _STATUS_GLYPHS.get(status, "◦")

    phase_label = (
        translate(_SUBPHASE_LABEL_KEYS[subphase], language)
        if subphase is not None
        else translate(STATUS_STYLES[status][0], language)
    )
    if inactive_label and subphase not in ("awaiting_quota", "awaiting_auth"):
        label = translate("{phase} ({state})", language).format(
            phase=phase_label,
            state=inactive_label,
        )
    else:
        label = phase_label

    working = (
        live
        and not item.branch_stop_reason
        and (
            subphase == "reviewing"
            or (status in ("exploring", "approved", "experimenting") and subphase is None)
        )
    )
    return NodeVisualState(
        status=status,
        subphase=subphase,
        glyph=glyph,
        color=color,
        label=label,
        phase_label=phase_label,
        inactive_label=inactive_label,
        blocker=blocker,
        working=working,
    )


def _resolve_item_blocker(
    item: ExplorationItem,
    *,
    session_progress: SessionProgress,
    live: bool,
    language: UiLanguage,
) -> str | None:
    """Return a localized explanation when `item` has unconfirmed cleanup or failed allocation."""
    if item.cleanup_pending:
        next_step = (
            "Verify cleanup and notify the Coordinator."
            if live and not item.branch_stop_reason
            else "Check that jobs stopped and resources were released."
        )
        return (
            f"{translate('Experiment cleanup is unconfirmed.', language)} "
            f"{translate(next_step, language)}"
        )
    if (
        item.status == "queued_for_experiment"
        and live
        and item.exploration_id in session_progress.blocked_experiments
    ):
        return translate(
            "Resource allocation failed. Ask the Coordinator to resubmit the task to retry.",
            language,
        )
    return None


def _resolve_display_status(
    item: ExplorationItem,
    *,
    blocker: str | None,
    team_snapshot: AgentTeamSnapshot,
    phase_timing_context: SessionPhaseTimingContext,
    live: bool,
    completed: bool,
) -> DisplayStatus:
    """Resolve `DisplayStatus` accounting for blockers, co-lease standby, and experiment queues."""
    if blocker:
        return "blocked"
    if (
        item.status == "experimenting"
        and (live or bool(phase_timing_context.active_leases_by_node))
        and is_co_lease_standby_node(item, phase_timing_context)
    ):
        return "queued_for_experiment"
    if (
        item.status == "exploring"
        and not completed
        and item.exploration_id
        and not item.branch_stop_reason
        and item.exploration_id in team_snapshot.queued_experiment_ids
    ):
        return "queued_for_experiment"
    return item.status


def _resolve_live_item_subphase(
    item: ExplorationItem,
    status: DisplayStatus,
    *,
    team_snapshot: AgentTeamSnapshot,
    phase_timing_context: SessionPhaseTimingContext,
    live: bool,
    completed: bool,
    terminal_stopped: bool,
) -> LiveItemSubphase | None:
    """Resolve explicit waiting/review/credential sub-phases across live and paused sessions."""
    if not item.exploration_id or item.branch_stop_reason or completed or terminal_stopped:
        return None
    eid = item.exploration_id

    if status == "pending_confirmation":
        checker_members = [
            m for m in team_snapshot.members if m.workgroup == "checkers" or m.role == "Checker"
        ]
        if live:
            has_live_review_turn = any(
                ph == "reviewing"
                for ph, _ in phase_timing_context.live_turn_starts_by_node.get(eid, ())
            )
            if has_live_review_turn or any(
                m.state == "running" and eid in m.item_ids for m in checker_members
            ):
                return "reviewing"
        if checker_members and not any(m.state == "running" for m in checker_members):
            bound_chk = [m for m in checker_members if eid in m.item_ids]
            alert_pool = (
                bound_chk
                if bound_chk
                else (
                    checker_members
                    if not any(
                        m.item_ids
                        for m in checker_members
                        if m.state in ("quota_exhausted", "auth_required")
                    )
                    else []
                )
            )
            if any(m.state == "quota_exhausted" for m in alert_pool):
                return "awaiting_quota"
            if any(m.state == "auth_required" for m in alert_pool):
                return "awaiting_auth"
        return "queued_for_review" if live else None

    if eid == team_snapshot.pending_closeout_candidate_id:
        coord_members = [
            m for m in team_snapshot.members if m.workgroup == "global" or m.role == "Coordinator"
        ]
        if any(m.state == "quota_exhausted" for m in coord_members):
            return "awaiting_quota"
        if any(m.state == "auth_required" for m in coord_members):
            return "awaiting_auth"
        return "awaiting_closeout"

    bound_members = [m for m in team_snapshot.members if eid in m.item_ids]
    is_unleased_rsi_observing = (
        status == "experimenting"
        and eid == team_snapshot.observing_candidate_id
        and eid not in phase_timing_context.active_leases_by_node
    )
    if status == "experimenting" and not is_unleased_rsi_observing:
        lease = phase_timing_context.active_leases_by_node.get(eid)
        if lease is not None and lease.pid_running:
            return None
        exp_members = [
            m for m in bound_members if m.workgroup == "experimenters" or m.role == "Experimenter"
        ]
        if exp_members and not any(m.state == "running" for m in exp_members):
            if any(m.state == "quota_exhausted" for m in exp_members):
                return "awaiting_quota"
            if any(m.state == "auth_required" for m in exp_members):
                return "awaiting_auth"
        return None

    if live and status in ("exploring", "approved", "mature"):
        has_live_review_turn = any(
            ph == "reviewing"
            for ph, _ in phase_timing_context.live_turn_starts_by_node.get(eid, ())
        )
        if has_live_review_turn or any(
            (m.workgroup == "checkers" or m.role == "Checker") and m.state == "running"
            for m in bound_members
        ):
            return "reviewing"
        if any(m.slot_stage == "blind_check" or m.step == "blind_check" for m in bound_members):
            checker_members = [
                m for m in team_snapshot.members if m.workgroup == "checkers" or m.role == "Checker"
            ]
            if checker_members and not any(m.state == "running" for m in checker_members):
                bound_chk = [m for m in checker_members if eid in m.item_ids]
                alert_pool = bound_chk or [
                    m
                    for m in checker_members
                    if not m.item_ids and m.state in ("quota_exhausted", "auth_required")
                ]
                if any(m.state == "quota_exhausted" for m in alert_pool):
                    return "awaiting_quota"
                if any(m.state == "auth_required" for m in alert_pool):
                    return "awaiting_auth"
            return "queued_for_review"

    if status not in ("exploring", "approved") and not is_unleased_rsi_observing:
        return None
    authoring_members = [
        m
        for m in bound_members
        if m.workgroup not in ("experimenters", "checkers")
        and m.role not in ("Experimenter", "Checker")
    ]
    if not authoring_members and not item.reused_from and item.explorer_name:
        wg_hint, bare_author = split_member_reference(item.explorer_name)
        expected_wg = item.workgroup_name or wg_hint or ""
        authoring_members = [
            m
            for m in team_snapshot.members
            if (m.agent == bare_author or bare_author in m.prior_agents)
            and (not expected_wg or m.workgroup == expected_wg)
            and not m.item_ids
            and m.state not in TERMINAL_PANE_STATES
        ]
    if live and any(
        m.state == "running" and (m.step or "") not in PASSIVE_MEMBER_STEPS
        for m in authoring_members
    ):
        return None
    if any(m.state == "quota_exhausted" for m in authoring_members):
        return "awaiting_quota"
    if any(m.state == "auth_required" for m in authoring_members):
        return "awaiting_auth"
    if any(m.slot_stage == "await_closeout" for m in authoring_members):
        return "awaiting_closeout"
    is_rsi_observing = eid == team_snapshot.observing_candidate_id or any(
        (
            m.workgroup == "supervisors"
            or m.role == "Supervisor"
            or m.slot_stage == "sleep_monitor_inner"
        )
        and (m.state in ("waiting", "sleeping") if live else m.slot_stage == "sleep_monitor_inner")
        for m in authoring_members
    )
    if is_rsi_observing and (
        live
        or not any(
            m.slot_stage in ("diagnose_inner", "evolve_or_observe", "bootstrap_baseline")
            for m in authoring_members
        )
    ):
        return "monitoring_inner"
    if has_current_round_evaluation(item) or eid in team_snapshot.pending_conclusion_ids:
        return "awaiting_conclusion"
    if any(
        m.slot_stage == "await_instruction"
        or (
            live
            and (m.workgroup == "maintainers" or m.role == "Maintainer")
            and m.state == "sleeping"
        )
        for m in authoring_members
    ):
        return "awaiting_instruction"
    if not live:
        return None
    if any(
        m.state == "queued"
        or (
            (m.workgroup == "explorers" or m.role == "Explorer")
            and m.state in ("waiting", "sleeping")
        )
        for m in authoring_members
    ):
        return "awaiting_slot"
    return None


def _project_provisional_nodes(
    team_snapshot: AgentTeamSnapshot,
    items: Sequence[ExplorationItem],
    *,
    phase_timing_context: SessionPhaseTimingContext | None = None,
    live: bool,
    completed: bool,
) -> tuple[ProvisionalNode, ...]:
    """Project in-flight pre-node authoring seats from `team_snapshot` without touching SQLite."""
    if completed or team_snapshot.context_cards:
        return ()
    authored_order = {wg: idx for idx, wg in enumerate(team_snapshot.authored_workgroups)}
    if not authored_order:
        return ()

    settled_ids: set[str] = set()
    unsettled_agents: set[tuple[str, str]] = set()
    unsettled_seats: set[tuple[str, str, int]] = set()
    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        if item.branch_stop_reason or item.status in SETTLED_ITEM_STATUSES:
            settled_ids.add(eid)
            continue
        if item.reused_from:
            continue
        wg_hint, bare_author = split_member_reference(item.explorer_name)
        item_wg = item.workgroup_name or wg_hint or ""
        if bare_author:
            unsettled_agents.add((item_wg, bare_author))
            unsettled_agents.add(("", bare_author))
            prefix, seat_num, _ = parse_member_seat_and_generation(bare_author)
            if seat_num > 0:
                unsettled_seats.add((item_wg, prefix.lower(), seat_num))
                unsettled_seats.add(("", prefix.lower(), seat_num))

    has_items = bool(items)
    candidates: list[tuple[tuple[int, tuple[int, int, str]], ProvisionalNode]] = []
    for member in team_snapshot.members:
        wg_rank = authored_order.get(member.workgroup)
        if wg_rank is None:
            continue
        if any(cid not in settled_ids for cid in member.item_ids):
            continue
        if (
            (member.workgroup, member.agent) in unsettled_agents
            or ("", member.agent) in unsettled_agents
            or any(
                (member.workgroup, p_ag) in unsettled_agents or ("", p_ag) in unsettled_agents
                for p_ag in member.prior_agents
            )
        ):
            continue
        m_prefix, m_seat, _ = parse_member_seat_and_generation(member.agent)
        if m_seat > 0 and (
            (member.workgroup, m_prefix.lower(), m_seat) in unsettled_seats
            or ("", m_prefix.lower(), m_seat) in unsettled_seats
        ):
            continue

        raw_step = (member.step or member.slot_stage or "").strip()
        step_low = raw_step.lower()
        if step_low in POST_NODE_STEPS:
            continue

        if live:
            eff_state = effective_member_state(member.state, live=True, completed=False)
            if eff_state in ("running", "queued", "auth_required", "quota_exhausted"):
                resolved_step = raw_step or _default_prenode_step(
                    member.workgroup, has_items=has_items
                )
            else:
                continue
        else:
            if (
                member.state in ("sleeping", "waiting", "ready")
                or member.state in TERMINAL_PANE_STATES
            ):
                continue
            if member.state in ("auth_required", "quota_exhausted", "running", "queued"):
                resolved_step = raw_step or _default_prenode_step(
                    member.workgroup, has_items=has_items
                )
            elif member.state == "paused" and raw_step:
                has_inflight_cycle = (
                    member.turn_started_at_seconds is not None
                    or member.workgroup in ("supervisors", "maintainers")
                    or (
                        phase_timing_context is not None
                        and resolve_provisional_elapsed_seconds(
                            member.turn_started_at_seconds,
                            workgroup=member.workgroup,
                            agent=member.agent,
                            step=raw_step,
                            show_live_progress=False,
                            live_active_seconds=phase_timing_context.saved_elapsed,
                            context=phase_timing_context,
                        )[1]
                    )
                )
                if not has_inflight_cycle:
                    continue
                resolved_step = raw_step
            else:
                continue

        candidates.append(
            (
                (wg_rank, member_number_key(member.agent)),
                ProvisionalNode(
                    workgroup=member.workgroup,
                    agent=member.agent,
                    role=member.role,
                    step=resolved_step,
                    state=member.state,
                    turn_started_at_seconds=member.turn_started_at_seconds,
                    model=member.model,
                    effort=member.effort,
                    specialty=member.specialty,
                    active_subagents=member.active_subagents,
                    max_subagents=member.max_subagents,
                    prior_agents=member.prior_agents,
                    parent_anchor_ids=member.parent_anchor_ids,
                ),
            )
        )
    candidates.sort(key=lambda pair: pair[0])
    return tuple(node for _, node in candidates)


def _default_prenode_step(workgroup: str, *, has_items: bool) -> str:
    """Return the workflow-appropriate fallback pre-node step name for `workgroup`."""
    if workgroup == "supervisors":
        return "bootstrap_baseline" if not has_items else "diagnose_inner"
    if workgroup == "maintainers":
        return "scope_and_design"
    return "prepare_baseline" if not has_items else "select_direction"
