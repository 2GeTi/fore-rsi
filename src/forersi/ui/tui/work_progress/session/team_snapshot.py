# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only Agent Team snapshot, logical seat consolidation, and node visual projection."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from forersi.agent_runtimes.account_profiles import (
    match_seat_assignment,
    normalize_member_base_seat,
)
from forersi.agent_runtimes.base_runtime import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
    resolve_inactive_member_state,
)
from forersi.agent_runtimes.usage.store import (
    infer_role_name,
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage
from forersi.reporting import BASELINE_ID, ComparisonKey, MeasuredBaseline
from forersi.ui.tui.work_progress import i18n as _i18n
from forersi.ui.tui.work_progress.graphs.dag_layout import STATUS_GLYPHS, ProvisionalNode
from forersi.ui.tui.work_progress.session import node_timing as _nt
from forersi.ui.tui.work_progress.session.subworkflows import clean_node_id as _clean_id
from forersi.ui.tui.work_progress.session.subworkflows import parse_strict_int as _strict_int
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, SessionProgress
from forersi.workflow_runtimes.handoffs.roster import reconcile_checkpoint_seat_rosters

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
        CompanionSidecarBundle,
        TeamContextCard,
    )

__all__ = [
    "AgentMemberSnapshot",
    "AgentTeamSnapshot",
    "NodeStatusProjection",
    "NodeVisualState",
    "OAuthPoolFamilySnapshot",
    "OAuthPoolSummarySnapshot",
    "QuotaNoticeSnapshot",
    "build_active_nodes_timing_signature",
    "build_agent_team_snapshot",
    "build_node_status_projection",
    "count_working_members",
    "effective_member_state",
    "format_oauth_pool_family_counts",
    "has_current_round_evaluation",
    "humanize_custom_step",
    "item_matches_provisional_seat",
    "layout_pool_columns",
    "order_stage_columns_by_affinity",
    "partition_team_workgroups",
    "resolve_provisional_visual",
]

_REPORT_RE = re.compile(r"^(.+)-review-\d+\.md$")
_SETTLED = frozenset({"mature", "reference", "retired", "rejected"})
_PASSIVE_STEPS = frozenset(
    {
        "await_experiment",
        "blind_check",
        "sleep_monitor_inner",
        "await_queue",
        "await_closeout",
        "await_instruction",
    }
)
_POST_NODE_STEPS = _PASSIVE_STEPS | frozenset(
    {
        "work",
        "settle_turn",
        "conclude_exploration",
        "implement_and_probe",
        "exploration",
        "run_experiment",
        "check_experiments",
        "check_publication",
        "check_workflow",
        "rsi_checker_pass1",
        "rsi_checker_pass2",
        "pass1_blind_technical_review",
        "pass2_craft_and_verdict",
    }
)
_SUBPHASE_KEYS: dict[_i18n.LiveItemSubphase, str] = {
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
_COMPACT_FAM = {
    "Gemini": "Gem",
    "Claude": "Cla",
    "Claude Sonnet": "Son",
    "Claude Opus": "Opu",
    "Claude Haiku": "Hai",
    "Codex": "Cdx",
    "Codex Spark": "Spk",
    "Google Ultra": "Ult",
    "Google Pro": "GPro",
    "Google Flash": "GFla",
    "OpenRouter": "OR",
    "DeepSeek": "DS",
    "Moonshot": "Kimi",
}


def _as_list(m: Mapping[str, Any], key: str) -> list[Any]:
    return v if isinstance(v := m.get(key), list) else []


def _append_uniq(dst: list[str], val: str) -> None:
    if val and val not in dst:
        dst.append(val)


@dataclass(frozen=True, slots=True)
class AgentMemberSnapshot:
    workgroup: str
    agent: str
    role: str
    state: str
    step: str | None = None
    turn_started_at_seconds: float | None = None
    model: str | None = None
    effort: str | None = None
    specialty: str | None = None
    item_ids: tuple[str, ...] = ()
    slot_stage: str | None = None
    leased_units: tuple[str, ...] = ()
    monitoring_gpu: bool = False
    active_subagents: int = 0
    max_subagents: int | None = None
    tool_calls: int = 0
    compaction_events: int = 0
    rotation_recommended: bool = False
    account_profile: str | None = None
    account_label: str | None = None
    generation: int = 1
    prior_agents: tuple[str, ...] = ()
    delivered_count: int = 0
    parent_anchor_ids: tuple[str, ...] = ()
    subworkflow_name: str = ""
    oversight_note: str = ""

    @property
    def item_id(self) -> str | None:
        return self.item_ids[0] if self.item_ids else None


@dataclass(frozen=True, slots=True)
class QuotaNoticeSnapshot:
    harness: str
    whole_harness: bool = False
    models: tuple[str, ...] = ()
    reset_hint: str | None = None
    active_fallbacks: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class OAuthPoolFamilySnapshot:
    family: str
    enabled_count: int = 0
    healthy_count: int = 0
    cooling_count: int = 0
    earliest_reset_eta: str | None = None


@dataclass(frozen=True, slots=True)
class OAuthPoolSummarySnapshot:
    harness: str
    restrict_profiles: bool = False
    enabled_count: int = 0
    total_saved_count: int = 0
    healthy_count: int = 0
    cooling_count: int = 0
    earliest_reset_eta: str | None = None
    enabled_profiles: tuple[tuple[str, str], ...] = ()
    assignments: tuple[tuple[str, str], ...] = ()
    seat_bindings: tuple[tuple[str, str], ...] = ()
    family_pools: tuple[OAuthPoolFamilySnapshot, ...] = ()

    @property
    def has_starved_family(self) -> bool:
        return self.enabled_count > 0 and (
            self.healthy_count <= 0 or any(fp.healthy_count <= 0 for fp in self.family_pools)
        )


def format_oauth_pool_family_counts(
    pool: OAuthPoolSummarySnapshot, *, compact: bool = False
) -> str:
    if len(pool.family_pools) < 2:
        return f"{pool.healthy_count}/{pool.enabled_count}"
    if compact:
        return " ".join(
            f"{_COMPACT_FAM.get(f.family, f.family[:3])}:{f.healthy_count}/{f.enabled_count}"
            for f in pool.family_pools
        )
    return ", ".join(f"{f.family} {f.healthy_count}/{f.enabled_count}" for f in pool.family_pools)


@dataclass(frozen=True, slots=True)
class AgentTeamSnapshot:
    members: tuple[AgentMemberSnapshot, ...] = ()
    pending_explorer_slots: int = 0
    explorer_slots: tuple[int, int | str] | None = None
    queued_experiment_ids: tuple[str, ...] = ()
    pending_conclusion_ids: tuple[str, ...] = ()
    experiment_authors: tuple[tuple[str, str], ...] = ()
    watchdog_review_count: int = 0
    reports_by_agent: tuple[tuple[str, int], ...] = ()
    control_pools: tuple[str, ...] = ()
    pool_queues: tuple[tuple[str, tuple[str, ...]], ...] = ()
    active_links: tuple[tuple[str, str], ...] = ()
    auth_required_harnesses: tuple[str, ...] = ()
    quota_notices: tuple[QuotaNoticeSnapshot, ...] = ()
    context_cards: tuple[TeamContextCard, ...] = ()
    oauth_pools: tuple[OAuthPoolSummarySnapshot, ...] = ()
    authored_workgroups: tuple[str, ...] = ()
    observing_candidate_id: str | None = None
    pending_closeout_candidate_id: str | None = None


def _record_lease(
    owner_raw: str,
    lid: str,
    raw_units: object,
    *,
    skip_active: bool,
    exp_items: dict[str, list[str]],
    exp_units: dict[str, list[str]],
) -> None:
    ag = split_member_reference(owner_raw)[1] or owner_raw.strip()
    if not ag:
        return
    if lid and not skip_active:
        _append_uniq(exp_items.setdefault(ag, []), lid)
    if isinstance(raw_units, list):
        b = exp_units.setdefault(ag, [])
        for u in raw_units:
            if u is not None and not isinstance(u, bool) and (us := str(u).strip()):
                _append_uniq(b, us)


def build_agent_team_snapshot(
    raw_states: Mapping[str, Any] | None,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    items: Sequence[ExplorationItem] = (),
    explorer_slots: tuple[int, int | str] | None = None,
    watchdog_review_count: int = 0,
    report_names: Sequence[str] = (),
    phase_timing_context: _nt.SessionPhaseTimingContext | None = None,
    fallback_tool_calls: Mapping[tuple[str, str], int] | None = None,
    discovered_saved_members: Mapping[tuple[str, str], tuple[str, str]] | None = None,
    role_quota_caps: Mapping[str, int | None] | None = None,
    companion_bundle: CompanionSidecarBundle | None = None,
    context_cards: Sequence[TeamContextCard] = (),
    extra_state_maps: Sequence[Mapping[str, Any]] = (),
) -> AgentTeamSnapshot:
    """Build a consolidated, read-only `AgentTeamSnapshot` from states, checkpoints, and sidecars.

    Called by `SessionReadModel._poll_team` off the UI event loop. Reconciles live member states,
    checkpoint seat rosters, experiment leases, queued work, companion sidecar pools, and OAuth
    bindings into one immutable snapshot with logical seats collapsed across generations.
    """
    standby_ids = (
        {
            it.exploration_id
            for it in items
            if it.exploration_id is not None
            and _nt.is_co_lease_standby_node(it, phase_timing_context)
        }
        if phase_timing_context is not None
        else set()
    )
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    slot_meta: dict[str, tuple[str | None, str | None]] = {}
    exp_items: dict[str, list[str]] = {}
    exp_units: dict[str, list[str]] = {}
    exp_checkins: set[str] = set()
    pend_conc: list[str] = []
    saved = dict(discovered_saved_members or {})
    fb_steps = fallback_tool_calls or {}
    ckpt_items: dict[str, str] = {}
    p_queues: dict[str, list[str]] = {}
    links: list[tuple[str, str]] = []
    ctrl_pools, auth_wgs, raw_qids = [], [], []
    resolved_slots, select_anchors = explorer_slots, {}

    if isinstance(raw_states, Mapping):
        if isinstance(raw_anchors := raw_states.get("select_direction_anchors"), Mapping):
            select_anchors = {
                str(k).strip(): parent_id
                for k, v in raw_anchors.items()
                if str(k or "").strip() and (parent_id := _clean_id(v))
            }
        if resolved_slots is None and len(raw_slots := _as_list(raw_states, "explorer_slots")) == 2:
            active_slots, quota_slots = (
                _strict_int(raw_slots[0]),
                ("unlimited" if raw_slots[1] == "unlimited" else _strict_int(raw_slots[1])),
            )
            if active_slots is not None and quota_slots is not None:
                resolved_slots = (max(0, active_slots), quota_slots)
        for q in _as_list(raw_states, "queued_experiment_ids"):
            _append_uniq(raw_qids, _clean_id(q))
        for dst, key in ((auth_wgs, "authored_workgroups"), (ctrl_pools, "control_pools")):
            for wg in _as_list(raw_states, key):
                if isinstance(wg, str):
                    _append_uniq(dst, wg.strip())
        if isinstance(raw_queues := raw_states.get("pool_queues"), Mapping):
            for workgroup_key, queue_list in raw_queues.items():
                if (
                    isinstance(workgroup_key, str)
                    and isinstance(queue_list, list)
                    and (
                        tokens := [
                            str(x).strip() for x in queue_list if x is not None and str(x).strip()
                        ]
                    )
                ):
                    p_queues[workgroup_key] = tokens
        for c in _as_list(raw_states, "pending_conclusion_ids"):
            _append_uniq(pend_conc, _clean_id(c))
        for link in _as_list(raw_states, "active_links"):
            if isinstance(link, Mapping):
                src_wg = str(link.get("from_workgroup") or "").strip()
                dst_wg = str(link.get("to_workgroup") or "").strip()
                if src_wg and dst_wg and (src_wg, dst_wg) not in links:
                    links.append((src_wg, dst_wg))
    by_id, r_slots, sel_anchors = items_by_id, resolved_slots, select_anchors

    wg_by_pfx = {
        "coordinator": "global",
        "watchdog": "watchdogs",
        "checker": "checkers",
        "explorer": "explorers",
        "experimenter": "experimenters",
        "knowledge": "knowledge",
    }
    raw_list = _as_list(raw_states, "members") if isinstance(raw_states, Mapping) else []
    raw_m_states, live_chk_cids, rec_pairs = {}, [], set()
    for rm in raw_list:
        if not isinstance(rm, Mapping):
            continue
        mw, ma = str(rm.get("workgroup") or "").strip(), str(rm.get("agent") or "").strip()
        if mw and ma:
            rec_pairs.add((mw, ma))
            if pf := parse_member_seat_and_generation(ma)[0]:
                wg_by_pfx[pf] = mw
        if ma and rm.get("state"):
            raw_m_states[ma] = str(rm["state"])
        if mw == "checkers" or rm.get("role") == "Checker":
            for rcid in _as_list(rm, "item_ids"):
                _append_uniq(live_chk_cids, _clean_id(rcid))

    act_ck, ret_ck = (
        reconcile_checkpoint_seat_rosters(
            raw_checkpoint,
            discovered_pairs=tuple(discovered_saved_members or ()),
            recorded_state_pairs=rec_pairs,
            role_quota_caps=role_quota_caps,
            synthesize_from_counters=not discovered_saved_members,
        )
        if isinstance(raw_checkpoint, Mapping)
        else (set(), set())
    )
    for rp in ret_ck:
        if rp in saved:
            if raw_list:
                saved.pop(rp, None)
            else:
                saved[rp] = (saved[rp][0], "retired")

    settled = {
        it.exploration_id
        for it in items
        if it.exploration_id is not None and (it.status in _SETTLED or bool(it.branch_stop_reason))
    }
    obs_cid, close_cid = None, None
    if isinstance(raw_checkpoint, Mapping):
        obs_cid, close_cid = _ingest_ckpt(
            raw_checkpoint,
            items,
            settled,
            standby_ids,
            act_ck,
            ret_ck,
            wg_by_pfx,
            raw_m_states,
            live_chk_cids,
            saved,
            slot_meta,
            ckpt_items,
            p_queues,
            pend_conc,
            exp_items,
            exp_units,
            exp_checkins,
        )

    q_ids, act_exp, exp_no_ev = [], set(), set()
    exp_authors: dict[str, str] = {}
    if isinstance(raw_states, Mapping) and isinstance(
        ra := raw_states.get("experiment_authors"), Mapping
    ):
        for rk, rv in ra.items():
            if (ek := _clean_id(rk)) and rv is not None and str(rv).strip():
                exp_authors[ek] = split_member_reference(str(rv))[1] or str(rv).strip()
    chk_active: dict[str, tuple[int, str]] = {}
    deliv_ex: dict[str, int] = defaultdict(int)
    deliv_ev: dict[str, int] = defaultdict(int)
    deliv_ck: dict[str, int] = defaultdict(int)

    for it in items:
        if (eid := it.exploration_id) is None:
            continue
        bex, bev, bck = (
            split_member_reference(it.explorer_name)[1],
            split_member_reference(it.experimenter_name)[1],
            split_member_reference(it.checker_name)[1],
        )
        if bex:
            exp_authors[eid] = bex
            if eid != BASELINE_ID and it.status in (
                "queued_for_experiment",
                "experimenting",
                "pending_confirmation",
                "mature",
                "reference",
                "retired",
                "rejected",
            ):
                deliv_ex[bex] += 1
        if bev and (it.measurements or it.status in _SETTLED):
            deliv_ev[bev] += 1
        if bck and it.status in _SETTLED:
            deliv_ck[bck] += 1
        if it.status == "pending_confirmation" and not it.branch_stop_reason:
            _append_uniq(p_queues.setdefault("checkers", []), f"#{eid}")
            if bck and (cand := (int(eid) if eid.isdecimal() else -1, eid)) > chk_active.get(
                bck, (-2, "")
            ):
                chk_active[bck] = cand
            if bex and bex not in slot_meta:
                slot_meta[bex] = ("blind_check", eid)
        elif it.status == "queued_for_experiment" or eid in standby_ids:
            _append_uniq(q_ids, eid)
            if bex and (
                bex not in slot_meta or (eid == BASELINE_ID and slot_meta[bex] == (None, None))
            ):
                slot_meta[bex] = ("await_experiment", eid)
        elif it.status == "experimenting":
            act_exp.add(eid)
            if bev:
                _append_uniq(exp_items.setdefault(bev, []), eid)
            if bex and (bex not in slot_meta or slot_meta[bex] == (None, None)):
                slot_meta[bex] = ("await_experiment", eid)
        elif (
            it.status in ("exploring", "selecting")
            and not it.branch_stop_reason
            and not has_current_round_evaluation(it)
        ):
            exp_no_ev.add(eid)
        if (
            bck
            and it.status in ("exploring", "mature")
            and (cand := (int(eid) if eid.isdecimal() else -1, eid)) > chk_active.get(bck, (-2, ""))
        ):
            chk_active[bck] = cand
    for q in raw_qids:
        if q not in act_exp:
            _append_uniq(q_ids, q)

    comp_notes = dict(companion_bundle.workgroup_notes) if companion_bundle else {}
    comp_deliv = dict(companion_bundle.workgroup_deliveries) if companion_bundle else {}
    live_chk_ids: set[str] = set()
    if companion_bundle:
        for cag, cnt in companion_bundle.checker_reviews_by_agent:
            deliv_ck[cag] = max(deliv_ck[cag], cnt)
        for _, cids in companion_bundle.active_checker_items_by_agent:
            live_chk_ids.update(cids)

    rep_by_ag: dict[str, int] = defaultdict(int)
    for fn in report_names:
        if m := _REPORT_RE.match(fn):
            rep_by_ag[m.group(1)] += 1

    auth_h, q_notices, oauth_p, raw_src = _parse_pools_and_members(
        raw_states, companion_bundle, extra_state_maps
    )

    def _leases(ag: str) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        pf, s, _ = parse_member_seat_and_generation(ag)
        base = f"{pf}-{s}" if (pf and s > 0) else ""
        keys = (ag, base) if (base and base != ag) else (ag,)
        raw_ids: list[str] = []
        raw_units: list[str] = []
        has_checkin = False
        for k in keys:
            for cid in exp_items.get(k, ()):
                _append_uniq(raw_ids, cid)
            for u in exp_units.get(k, ()):
                _append_uniq(raw_units, u)
            if k in exp_checkins:
                has_checkin = True
        ids = tuple(sorted(raw_ids, key=lambda k: (0, int(k)) if k.isdecimal() else (1, k)))
        return ids, tuple(raw_units), bool(ids) or has_checkin

    any_live = any(
        str(e.get("state") or "ready") not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
        for s, e, _ in raw_src
        if not s and e.get("workgroup") and e.get("agent")
    )
    all_term = bool(raw_list) and all(
        str(e.get("state") or "") in TERMINAL_PANE_STATES
        for e in raw_list
        if isinstance(e, Mapping) and e.get("workgroup") and e.get("agent")
    )

    seen: set[tuple[str, str]] = set()
    uncons: list[tuple[AgentMemberSnapshot, bool]] = []
    for sub_n, raw, from_sc in raw_src:
        wg, ag, role = (
            str(raw.get("workgroup") or ""),
            str(raw.get("agent") or ""),
            str(raw.get("role") or ""),
        )
        if from_sc and (wg == "global" or role == "Coordinator" or (wg, ag) in seen):
            continue
        state = str(raw.get("state") or "ready")
        if (
            state == "auth_required"
            and isinstance(raw.get("harness"), str)
            and raw["harness"].strip()
        ):
            auth_h.add(raw["harness"].strip())
        if not wg or not ag or not role or (wg, ag) in seen:
            continue
        if (
            not sub_n
            and state == "retired"
            and not all_term
            and (wg, ag) in act_ck
            and (wg, ag) not in ret_ck
        ):
            state = "sleeping" if any_live else "paused"
        elif (
            not sub_n and not any_live and not all_term and (wg, ag) in ret_ck and state != "failed"
        ):
            state = "retired"
        seen.add((wg, ag))

        stage, slot_iid = slot_meta.get(ag, (None, None))
        eids, units, mon_gpu = _leases(ag)
        step = str(raw["step"]) if raw.get("step") else None
        lids = tuple(c for x in _as_list(raw, "item_ids") if (c := _clean_id(x)))

        if wg == "experimenters" or units:
            mids = eids or lids
        elif wg == "checkers":
            if state not in ("running", "queued") or step in (
                "check_reference_adoption",
                "check_knowledge",
            ):
                mids = ()
            elif lids:
                mids = tuple(
                    n
                    for n in lids
                    if (it := by_id.get(n)) is None or it.status not in ("retired", "rejected")
                )
                live_chk_ids.update(mids)
            else:
                ckm = chk_active.get(ag)
                mids = (ckm[1],) if ckm else ()
                live_chk_ids.update(mids)
        else:
            sl = (step or stage or "").strip().lower()
            if sl and sl not in _POST_NODE_STEPS:
                fl = tuple(n for n in lids if n not in settled or n == obs_cid)
                rfb = slot_iid or ckpt_items.get(ag)
                fb_c = None if (rfb in settled and rfb != obs_cid) else rfb
                mids = fl if lids else (eids or ((fb_c,) if fb_c is not None else ()))
            else:
                fb_c = slot_iid or ckpt_items.get(ag)
                mids = lids or eids or ((fb_c,) if fb_c is not None else ())
            if slot_iid is not None and mids and slot_iid not in mids:
                stage = step if step in ("await_experiment", "blind_check") else None
            if stage is None and state == "waiting" and mids:
                li = by_id.get(mids[0])
                if mids[0] in live_chk_ids or (li and li.status == "pending_confirmation"):
                    stage = "blind_check"
                elif mids[0] in q_ids or (
                    li and li.status in ("queued_for_experiment", "experimenting")
                ):
                    stage = "await_experiment"

        is_res = wg == "experimenters" or bool(units)
        if state == "ready" and wg != "global" and role != "Coordinator" and step:
            state = "running"
        rtc = _strict_int(raw.get("tool_calls"))
        tc = max(0, rtc) if rtc is not None else max(0, int(fb_steps.get((wg, ag), 0)))
        if tc == 0 and (wg, ag) in fb_steps:
            tc = max(0, int(fb_steps[wg, ag]))
        rts = raw.get("turn_started_at_seconds")
        tstart = (
            float(rts)
            if isinstance(rts, int | float) and not isinstance(rts, bool) and float(rts) >= 0.0
            else None
        )
        ap = (
            str(raw["account_profile"]).strip()
            if isinstance(raw.get("account_profile"), str) and raw["account_profile"].strip()
            else None
        )
        al = (
            str(raw["account_label"]).strip()
            if isinstance(raw.get("account_label"), str) and raw["account_label"].strip()
            else None
        )
        uncons.append(
            (
                AgentMemberSnapshot(
                    wg,
                    ag,
                    role,
                    state,
                    step,
                    tstart,
                    str(raw["model"]) if raw.get("model") else None,
                    str(raw["effort"]) if raw.get("effort") else None,
                    (raw["specialty"].strip() or None)
                    if isinstance(raw.get("specialty"), str)
                    else None,
                    mids,
                    stage,
                    units if is_res else (),
                    mon_gpu if is_res else False,
                    max(0, _strict_int(raw.get("active_subagents")) or 0),
                    _strict_int(raw.get("max_subagents")),
                    tc,
                    max(0, _strict_int(raw.get("compaction_events")) or 0),
                    bool(raw.get("rotation_recommended")),
                    ap,
                    al,
                    subworkflow_name=sub_n,
                ),
                True,
            )
        )

    if saved:
        has_lm = any(e.state not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES) for e, _ in uncons)
        wg_mods: dict[str, set[tuple[str | None, str | None]]] = defaultdict(set)
        for e, _ in uncons:
            if e.model:
                wg_mods[e.workgroup].add((e.model, e.effort))
        wg_uni = {k: next(iter(v)) for k, v in wg_mods.items() if len(v) == 1}
        for (wg, ag), (role, fbst) in saved.items():
            if (wg, ag) in seen:
                continue
            stage, siid = slot_meta.get(ag, (None, None))
            eids, units, mon = _leases(ag)
            fbc = siid or ckpt_items.get(ag)
            sids, is_res = (
                eids or ((fbc,) if fbc is not None else ()),
                wg == "experimenters" or bool(units),
            )
            im, ie = wg_uni.get(wg, (None, None))
            stv = (
                (
                    "waiting"
                    if (
                        eids
                        or (
                            siid is not None
                            and stage in ("await_experiment", "blind_check", "await_closeout")
                        )
                    )
                    else "sleeping"
                )
                if has_lm
                else fbst
            )
            acct = _saved_acct(wg, ag, oauth_p)
            uncons.append(
                (
                    AgentMemberSnapshot(
                        wg,
                        ag,
                        role,
                        stv,
                        model=im,
                        effort=ie,
                        item_ids=sids,
                        slot_stage=stage,
                        leased_units=units if is_res else (),
                        monitoring_gpu=mon if is_res else False,
                        tool_calls=max(0, int(fb_steps.get((wg, ag), 0))),
                        account_profile=acct[0] if acct else None,
                        account_label=acct[1] if acct else None,
                    ),
                    False,
                )
            )

    members, alias, cons_rep = _consolidate(
        uncons,
        by_id,
        sel_anchors,
        deliv_ex,
        deliv_ev,
        deliv_ck,
        rep_by_ag,
        watchdog_review_count,
        comp_notes,
        comp_deliv,
    )
    norm_auth = {eid: alias.get(a, a) for eid, a in exp_authors.items()}
    if not auth_wgs and not context_cards:
        if isinstance(raw_checkpoint, Mapping):
            for k, w in (
                ("explorer_pool_slots", "explorers"),
                ("supervisor_name", "supervisors"),
                ("maintainer_name", "maintainers"),
            ):
                if (k in raw_checkpoint) if k == "explorer_pool_slots" else raw_checkpoint.get(k):
                    auth_wgs.append(w)
        if not auth_wgs:
            cs = set(ctrl_pools)
            auth_wgs.extend(
                w
                for w in ("explorers", "supervisors", "maintainers")
                if w not in cs and any(m.workgroup == w for m in members)
            )

    for m in members:
        if m.state not in ("running", "queued") and (
            m.slot_stage == "await_experiment" or m.step == "await_experiment"
        ):
            for cid in m.item_ids:
                if cid in exp_no_ev:
                    _append_uniq(q_ids, cid)
    if "checkers" in p_queues:
        act_c = {
            f"#{c.lstrip('#')}"
            for m in members
            if (m.workgroup == "checkers" or m.role == "Checker") and m.state == "running"
            for c in m.item_ids
            if c
        }
        if act_c:
            rem_c = [t for t in p_queues["checkers"] if t not in act_c]
            if rem_c:
                p_queues["checkers"] = rem_c
            else:
                p_queues.pop("checkers", None)
    if (
        any(m.workgroup == "explorers" for m in members)
        and any(m.workgroup == "checkers" for m in members)
        and ("explorers", "checkers") not in links
    ):
        links.append(("explorers", "checkers"))

    pend_slots = 0
    if r_slots is not None and isinstance(r_slots[1], int) and not isinstance(r_slots[1], bool):
        pend_slots = max(
            0,
            r_slots[1]
            - len(
                {m.agent for m in members if m.workgroup == "explorers" and m.state != "retired"}
            ),
        )
    return AgentTeamSnapshot(
        tuple(members),
        pend_slots,
        r_slots,
        tuple(q_ids),
        tuple(pend_conc),
        tuple(norm_auth.items()),
        watchdog_review_count,
        tuple(cons_rep.items()),
        tuple(ctrl_pools),
        tuple((w, tuple(qs)) for w, qs in p_queues.items() if qs),
        tuple(links),
        tuple(sorted(auth_h)),
        tuple(q_notices),
        tuple(context_cards),
        tuple(oauth_p),
        tuple(auth_wgs),
        obs_cid,
        close_cid,
    )


def _ingest_ckpt(
    ck: Mapping[str, Any],
    items: Sequence[ExplorationItem],
    settled: set[str],
    standby: set[str],
    act_ck: set[tuple[str, str]],
    ret_ck: set[tuple[str, str]],
    wg_pfx: Mapping[str, str],
    raw_mst: Mapping[str, str],
    live_chk: Sequence[str],
    saved: dict[tuple[str, str], tuple[str, str]],
    slot_meta: dict[str, tuple[str | None, str | None]],
    ckpt_items: dict[str, str],
    p_queues: dict[str, list[str]],
    pend_conc: list[str],
    exp_items: dict[str, list[str]],
    exp_units: dict[str, list[str]],
    exp_checkins: set[str],
) -> tuple[str | None, str | None]:
    p_conf = [
        i.exploration_id
        for i in items
        if i.exploration_id and i.status == "pending_confirmation" and not i.branch_stop_reason
    ]
    mat_nb = [
        i.exploration_id
        for i in items
        if i.exploration_id
        and i.exploration_id != "0"
        and i.status == "mature"
        and not i.branch_stop_reason
    ]
    has_z = any(i.exploration_id == "0" for i in items)
    r_blind = _clean_id(ck.get("blind_check_candidate_id")) or None
    c_due = bool(ck.get("pending_closeout_due") or ck.get("pending_closeout_hook_due"))
    close_cid = (_clean_id(ck.get("pending_closeout_candidate_id")) or None) if c_due else None
    obs_c = o if (o := _clean_id(ck.get("observing_candidate_id"))) and o not in settled else None
    mnt_c = m if (m := _clean_id(ck.get("active_candidate_id"))) and m not in settled else None

    for wg_c, ag_c in sorted(act_ck, key=lambda p: (p[0], _mkey(p[1]))):
        pf = parse_member_seat_and_generation(ag_c)[0]
        rwg = wg_pfx.get(pf, wg_c) if wg_c == f"{pf}s" else wg_c
        rtitle = infer_role_name(f"{rwg}/{ag_c}", {})
        saved[rwg, ag_c] = (rtitle, "paused")
        if rtitle not in ("Supervisor", "Maintainer"):
            continue
        is_s, lead = rtitle == "Supervisor", obs_c if rtitle == "Supervisor" else mnt_c
        rst = str(ck.get("current_stage") or "").strip()
        sl, has_cy = (
            rst.lower(),
            isinstance(ck.get("pending_cycle_state"), Mapping)
            and bool(ck.get("pending_cycle_state")),
        )
        if c_due:
            if close_cid:
                ckpt_items.setdefault(ag_c, close_cid)
            slot_meta.setdefault(ag_c, ("await_closeout", close_cid))
        elif sl == "blind_check":
            bc = (
                r_blind
                or (live_chk[0] if live_chk else None)
                or lead
                or (p_conf[0] if p_conf else None)
                or (mat_nb[-1] if mat_nb else None)
                or ("0" if has_z else None)
            )
            if bc:
                ckpt_items.setdefault(ag_c, bc)
            slot_meta.setdefault(ag_c, ("blind_check", bc))
        elif is_s and (sl == "sleep_monitor_inner" or lead):
            if lead:
                ckpt_items.setdefault(ag_c, lead)
            slot_meta.setdefault(
                ag_c,
                ("sleep_monitor_inner" if (sl == "sleep_monitor_inner" or not rst) else rst, lead),
            )
        elif not is_s and (sl == "await_instruction" or lead):
            if lead:
                ckpt_items.setdefault(ag_c, lead)
            eff = (
                "await_instruction"
                if (sl == "await_instruction" or (not has_cy and sl == "settle_turn"))
                else (rst or None)
            )
            slot_meta.setdefault(ag_c, (eff, lead))
        elif rst and (
            is_s or (has_cy and sl not in ("settle_turn", "blind_check", "await_instruction"))
        ):
            slot_meta.setdefault(ag_c, (rst, None))
        elif raw_mst.get(ag_c) in ("quota_exhausted", "auth_required"):
            fb = (
                "supervise"
                if is_s
                else (
                    rst
                    if (rst and sl not in ("settle_turn", "blind_check", "await_instruction"))
                    else "work"
                )
            )
            slot_meta.setdefault(ag_c, (fb, None))

    for k, v in ck.items():
        if not (k.endswith("_orders") and isinstance(v, list)):
            continue
        for o in v:
            if not isinstance(o, Mapping):
                continue
            oid, ost = str(o.get("order_id") or "").strip(), str(o.get("status") or "")
            twg = next(
                (
                    "knowledge" if s == "knowledge" else f"{s}s"
                    for fk in o
                    if fk.startswith("assigned_") and (s := fk.removeprefix("assigned_"))
                ),
                None,
            ) or next(
                (w for w, _ in saved if w not in ("global", "supervisors", "watchdogs")), None
            )
            if ost in ("pending", "rework_requested") and oid and twg:
                _append_uniq(p_queues.setdefault(twg, []), oid)
            elif ost == "in_progress" and (ocid := _clean_id(o.get("candidate_id"))):
                for fk, fv in o.items():
                    if fk.startswith("assigned_") and isinstance(fv, str) and fv.strip():
                        ckpt_items[split_member_reference(fv)[1] or fv.strip()] = ocid

    for e in _as_list(ck, "explorer_pool_slots"):
        if not isinstance(e, Mapping) or not (ex := str(e.get("explorer_name") or "")):
            continue
        aw = _clean_id(e.get("awaiting_experiment_id")) or None
        iid = aw if aw is not None else (_clean_id(e.get("item_id")) or None)
        if e.get("dormant") is True and iid is None:
            continue
        stg = (
            "await_experiment"
            if aw is not None
            else (str(e.get("step_state") or e.get("stage") or "") or None)
        )
        slot_meta[ex] = (stg, iid)
        if ("explorers", ex) not in ret_ck:
            saved["explorers", ex] = ("Explorer", "paused")

    for r in _as_list(ck, "pending_conclusion_items"):
        _append_uniq(pend_conc, _clean_id(r))
    for rp in _as_list(ck, "pending_baseline_publications"):
        if isinstance(rp, Mapping):
            _append_uniq(pend_conc, _clean_id(rp.get("item_id")))
    if isinstance(claims := ck.get("experimenter_claims"), Mapping):
        for raw_seat, raw_cids in claims.items():
            if not isinstance(raw_cids, list):
                continue
            seat_str = str(raw_seat or "").strip()
            ag_seat = split_member_reference(seat_str)[1] or seat_str
            has_live_claim = False
            for raw_cid in raw_cids:
                if (cid := _clean_id(raw_cid)) and cid not in settled:
                    has_live_claim = True
                    _record_lease(
                        seat_str,
                        cid,
                        None,
                        skip_active=cid in standby,
                        exp_items=exp_items,
                        exp_units=exp_units,
                    )
            if has_live_claim and ag_seat and ("experimenters", ag_seat) not in ret_ck:
                saved.setdefault(("experimenters", ag_seat), ("Experimenter", "paused"))
    if isinstance(checkins := ck.get("experimenter_checkins"), Mapping):
        for raw_seat, raw_note in checkins.items():
            if not isinstance(raw_note, str) or not raw_note.strip():
                continue
            seat_str = str(raw_seat or "").strip()
            ag_seat = split_member_reference(seat_str)[1] or seat_str
            if ag_seat:
                exp_checkins.add(ag_seat)
                if ("experimenters", ag_seat) not in ret_ck:
                    saved.setdefault(("experimenters", ag_seat), ("Experimenter", "paused"))
    if isinstance(runs := ck.get("interrupted_runs"), Mapping):
        for ik, rv in runs.items():
            if isinstance(rv, Mapping) and (es := _clean_id(ik)):
                _record_lease(
                    str(rv.get("owner") or ""),
                    es,
                    rv.get("units"),
                    skip_active=es in standby,
                    exp_items=exp_items,
                    exp_units=exp_units,
                )
    return obs_c, close_cid


def _parse_pools_and_members(
    raw_states: Mapping[str, Any] | None,
    cb: CompanionSidecarBundle | None,
    extra: Sequence[Mapping[str, Any]],
) -> tuple[
    set[str],
    list[QuotaNoticeSnapshot],
    list[OAuthPoolSummarySnapshot],
    list[tuple[str, Mapping[str, Any], bool]],
]:
    auth_h: set[str] = set()
    q_not: list[QuotaNoticeSnapshot] = []
    pools: list[OAuthPoolSummarySnapshot] = []
    srcs: list[tuple[str, Mapping[str, Any], bool]] = []
    if isinstance(raw_states, Mapping):
        auth_h.update(
            h.strip()
            for h in _as_list(raw_states, "auth_required_harnesses")
            if isinstance(h, str) and h.strip()
        )
        for q in _as_list(raw_states, "quota_notices"):
            if isinstance(q, Mapping) and q.get("harness"):
                q_not.append(
                    QuotaNoticeSnapshot(
                        str(q["harness"]).strip(),
                        bool(q.get("whole_harness")),
                        tuple(str(m) for m in _as_list(q, "models") if m),
                        str(q["reset_hint"]).strip() if q.get("reset_hint") else None,
                        tuple(str(f) for f in _as_list(q, "active_fallbacks") if f),
                        str(q.get("reason") or ""),
                    )
                )
        rp = raw_states.get("oauth_pools")
        pitems = (
            sorted((k, v) for k, v in rp.items() if isinstance(k, str) and isinstance(v, Mapping))
            if isinstance(rp, Mapping)
            else (
                [
                    (str(e["harness"]), e)
                    for e in rp
                    if isinstance(e, Mapping) and isinstance(e.get("harness"), str)
                ]
                if isinstance(rp, list)
                else []
            )
        )
        for hk, p in pitems:
            eprofs = tuple(
                (str(e["profile_id"]).strip(), str(e.get("label") or e["profile_id"]).strip())
                for e in _as_list(p, "enabled_profiles")
                if isinstance(e, Mapping)
                and e.get("profile_id") is not None
                and str(e.get("profile_id")).strip()
            )
            sb = (
                tuple(
                    (str(k).strip().lower(), str(v).strip())
                    for k, v in sorted(p["seat_bindings"].items())
                    if str(k).strip() and v is not None and str(v).strip()
                )
                if isinstance(p.get("seat_bindings"), Mapping)
                else ()
            )
            asg = (
                tuple(
                    (str(k).strip().lower(), str(v).strip())
                    for k, v in sorted(p["assignments"].items())
                    if str(k).strip() and v is not None and str(v).strip()
                )
                if isinstance(p.get("assignments"), Mapping)
                else ()
            )
            epc = ec if (ec := _strict_int(p.get("enabled_count"))) is not None else len(eprofs)
            hlc = hc if (hc := _strict_int(p.get("healthy_count"))) is not None else epc
            totc, clc = _strict_int(p.get("total_saved_count")), _strict_int(p.get("cooling_count"))
            eta = p.get("earliest_reset_eta")
            fps = []
            for fp in _as_list(p, "family_pools"):
                if isinstance(fp, Mapping) and fp.get("family"):
                    fe = x if (x := _strict_int(fp.get("enabled_count"))) is not None else epc
                    fh = x if (x := _strict_int(fp.get("healthy_count"))) is not None else fe
                    fc, feta = _strict_int(fp.get("cooling_count")), fp.get("earliest_reset_eta")
                    fps.append(
                        OAuthPoolFamilySnapshot(
                            str(fp["family"]).strip(),
                            fe,
                            fh,
                            fc if fc is not None else max(0, fe - fh),
                            feta.strip() if isinstance(feta, str) and feta.strip() else None,
                        )
                    )
            pools.append(
                OAuthPoolSummarySnapshot(
                    hk.strip(),
                    bool(p.get("restrict_profiles")),
                    epc,
                    totc if totc is not None else epc,
                    hlc,
                    clc if clc is not None else max(0, epc - hlc),
                    eta.strip() if isinstance(eta, str) and eta.strip() else None,
                    eprofs,
                    asg,
                    sb,
                    tuple(fps),
                )
            )
        srcs.extend(
            ("", e, False) for e in _as_list(raw_states, "members") if isinstance(e, Mapping)
        )
    if cb is not None:
        srcs.extend((sn, e, True) for sn, e in cb.raw_members if isinstance(e, Mapping))
    for ex in extra:
        if isinstance(ex, Mapping):
            auth_h.update(
                h.strip()
                for h in _as_list(ex, "auth_required_harnesses")
                if isinstance(h, str) and h.strip()
            )
            srcs.extend(("", e, True) for e in _as_list(ex, "members") if isinstance(e, Mapping))
    return auth_h, q_not, pools, srcs


def _consolidate(
    entries: Sequence[tuple[AgentMemberSnapshot, bool]],
    by_id: Mapping[str, ExplorationItem],
    sel_anchors: Mapping[str, str],
    deliv_ex: Mapping[str, int],
    deliv_ev: Mapping[str, int],
    deliv_ck: Mapping[str, int],
    rep_by_ag: Mapping[str, int],
    wd_cnt: int,
    comp_notes: Mapping[str, str],
    comp_deliv: Mapping[str, int],
) -> tuple[list[AgentMemberSnapshot], dict[str, str], dict[str, int]]:
    if not entries:
        return ([], {}, dict(rep_by_ag))
    parsed = [parse_member_seat_and_generation(m.agent) for m, _ in entries]
    has0 = {(m.workgroup, p) for (m, _), (p, s, _) in zip(entries, parsed, strict=True) if s == 0}
    has1 = {(m.workgroup, p) for (m, _), (p, s, _) in zip(entries, parsed, strict=True) if s == 1}
    buckets: dict[tuple[str, str, int], list[tuple[AgentMemberSnapshot, bool, int]]] = defaultdict(
        list
    )
    for (m, live), (pf, s, g) in zip(entries, parsed, strict=True):
        ls, eg = (
            (0, s)
            if (s >= 2 and g == 1 and (m.workgroup, pf) in has0 and (m.workgroup, pf) not in has1)
            else (s, g)
        )
        buckets[m.workgroup, pf, ls].append((m, live, eg))
    wg_live = {
        w for (w, _, _), grp in buckets.items() if any(m.state != "retired" for m, _, _ in grp)
    }
    wg_cnt: dict[str, int] = defaultdict(int)
    for w, _, _ in buckets:
        wg_cnt[w] += 1
    out, alias, reps = [], {}, dict(rep_by_ag)
    for (wg, _, _), grp in buckets.items():
        if wg in wg_live and all(m.state == "retired" for m, _, _ in grp):
            continue
        inc = max(grp, key=lambda t: (t[0].state != "retired", t[1], t[2], bool(t[0].item_ids)))[0]
        dist = list(
            dict.fromkeys(t[0].agent for t in sorted(grp, key=lambda t: (t[2], t[0].agent)))
        )
        priors = tuple(a for a in dist if a != inc.agent)
        for a in dist:
            alias[a] = inc.agent
        names = (inc.agent, *priors)
        srep = sum(rep_by_ag.get(a, 0) for a in names)
        if wg == "watchdogs" and srep == 0 and wg_cnt[wg] == 1:
            srep = max(wd_cnt, comp_deliv.get("watchdogs", 0))
        if srep > 0:
            reps[inc.agent] = srep
        deliv = (
            srep
            if wg == "watchdogs"
            else (
                sum(deliv_ck.get(a, 0) for a in names)
                if wg == "checkers"
                else (
                    sum(deliv_ev.get(a, 0) for a in names)
                    if wg == "experimenters"
                    else (
                        comp_deliv.get("knowledge", 0)
                        if wg == "knowledge"
                        else sum(deliv_ex.get(a, 0) for a in names)
                    )
                )
            )
        )
        panch: tuple[str, ...] = ()
        if inc.item_id and (ait := by_id.get(inc.item_id)):
            panch = tuple(dict.fromkeys(p for p in ait.parent_exploration_ids if p))
        elif anc := sel_anchors.get(inc.agent):
            panch = (anc,)
        steps: dict[str, int] = {}
        for m, _, _ in grp:
            steps[m.agent] = max(steps.get(m.agent, 0), max(0, int(m.tool_calls)))
        out.append(
            replace(
                inc,
                model=inc.model or next((m.model for m, _, _ in reversed(grp) if m.model), None),
                effort=inc.effort
                or next((m.effort for m, _, _ in reversed(grp) if m.effort), None),
                account_profile=inc.account_profile
                or next(
                    (m.account_profile for m, _, _ in reversed(grp) if m.account_profile), None
                ),
                account_label=inc.account_label
                or next((m.account_label for m, _, _ in reversed(grp) if m.account_label), None),
                tool_calls=sum(steps.values()),
                generation=max(max(t[2] for t in grp), len(dist)),
                prior_agents=priors,
                delivered_count=deliv,
                parent_anchor_ids=panch,
                oversight_note=comp_notes.get(wg, ""),
            )
        )
    return out, alias, reps


def _saved_acct(
    wg: str, ag: str, pools: Sequence[OAuthPoolSummarySnapshot]
) -> tuple[str, str] | None:
    if not pools:
        return None
    cg, ca, ba, bf = normalize_member_base_seat(wg, ag)
    for p in pools:
        lbls, bnd = dict(p.enabled_profiles), dict(p.seat_bindings)
        for k in (f"{cg}/{ca}" if cg else ca, bf, ca, ba):
            if k and (pid := bnd.get(k)):
                return (pid, lbls.get(pid, pid))
        if asg := match_seat_assignment(
            dict(p.assignments), clean_group=cg, clean_agent=ca, base_agent=ba, base_full_seat=bf
        ):
            return (asg, lbls.get(asg, asg))
    return None


def partition_team_workgroups(
    members: Sequence[AgentMemberSnapshot], *, include_pending_explorers: bool
) -> tuple[list[AgentMemberSnapshot], list[tuple[str, list[AgentMemberSnapshot]]]]:
    gm = sorted((m for m in members if m.workgroup == "global"), key=lambda m: _mkey(m.agent))
    grp: dict[str, list[AgentMemberSnapshot]] = defaultdict(list)
    for m in members:
        if m.workgroup != "global":
            grp[m.workgroup].append(m)
    if not grp and not include_pending_explorers and len({m.role for m in gm}) > 1:
        er = gm[0].role
        for m in gm:
            if m.role != er:
                grp["knowledge" if m.role.lower() == "knowledge" else f"{m.role.lower()}s"].append(
                    m
                )
        gm = [m for m in gm if m.role == er]
    if include_pending_explorers and "explorers" not in grp:
        grp["explorers"] = []
    return gm, [(w, sorted(ms, key=lambda m: _mkey(m.agent))) for w, ms in grp.items()]


def layout_pool_columns(
    non_global_groups: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    *,
    control_pools: frozenset[str],
    active_links: Sequence[tuple[str, str]],
) -> tuple[
    list[tuple[str, list[AgentMemberSnapshot]]], list[tuple[str, list[AgentMemberSnapshot]]]
]:
    if not non_global_groups:
        return [], []
    names = {w for w, _ in non_global_groups}
    has_p = bool(names - {"watchdogs", "knowledge", "checkers"})
    ec = set(control_pools) | (
        {"watchdogs", "knowledge"} if len(non_global_groups) >= 2 and has_p else set()
    )
    if has_p:
        ec.discard("checkers")
    aux_o = {"watchdogs": 0, "knowledge": 1, "checkers": 2}
    aux = sorted(
        ((w, ms) for w, ms in non_global_groups if w in ec),
        key=lambda p: (aux_o.get(p[0], 9), p[0]),
    )
    sraw = [(w, ms) for w, ms in non_global_groups if w not in ec]
    if not sraw:
        return [], list(non_global_groups)
    bn = dict(sraw)
    ord_w = ["explorers"] if "explorers" in bn else []
    for s, d in active_links:
        if s in bn and s not in ord_w and s != "checkers":
            ord_w.append(s)
        if d in bn and d not in ord_w and d not in ("experimenters", "checkers"):
            ord_w.append(d)
    ord_w.extend(w for w, _ in sraw if w not in ("experimenters", "checkers") and w not in ord_w)
    ord_w.extend(t for t in ("experimenters", "checkers") if t in bn and t not in ord_w)
    return aux, [(w, bn[w]) for w in ord_w]


def order_stage_columns_by_affinity(
    stage_columns: Sequence[tuple[str, list[AgentMemberSnapshot]]],
    *,
    snapshot: AgentTeamSnapshot,
    live: bool,
) -> list[tuple[str, list[AgentMemberSnapshot]]]:
    cols = [(w, list(ms)) for w, ms in stage_columns]
    if not live or not cols:
        return cols
    if len(cols) == 1:
        cols[0][1].sort(
            key=lambda m: (
                0
                if (m.item_ids or m.leased_units or m.state in ("running", "queued", "waiting"))
                else 1,
                -m.delivered_count,
                _mkey(m.agent),
            )
        )
        return cols

    def _num(raw_id: str | None) -> int:
        return int(raw_id) if (raw_id and raw_id.isdecimal()) else -1

    pq = {w: [c for t in ts if (c := _clean_id(t))] for w, ts in snapshot.pool_queues}
    for q in snapshot.queued_experiment_ids:
        _append_uniq(pq.setdefault("experimenters", []), q)
    cset, auth_by = set(snapshot.pending_conclusion_ids), dict(snapshot.experiment_authors)
    arank: list[dict[str, int]] = [{} for _ in cols]
    qrank: list[dict[str, int]] = [{} for _ in cols]
    for ci in range(1, len(cols)):
        cw, cms = cols[ci]
        cms.sort(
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
                _mkey(m.agent),
            )
        )
        for ri, m in enumerate(cms):
            if m.state in ("running", "queued", "waiting") or m.leased_units or m.monitoring_gpu:
                for eid in m.item_ids:
                    arank[ci].setdefault(eid, ri)
        for qi, qid in enumerate(pq.get(cw, ())):
            qrank[ci].setdefault(qid, qi)

    def _up(m: AgentMemberSnapshot) -> tuple[int, int, int, int, tuple[int, int, str]]:
        ld = m.item_id
        for di in range(1, len(cols)):
            for e in m.item_ids:
                if e in arank[di]:
                    return (0 if di == 1 else 2, di, arank[di][e], -_num(e), _mkey(m.agent))
        for e in m.item_ids:
            if e in qrank[1]:
                return (1, 1, qrank[1][e], -_num(e), _mkey(m.agent))
        for di in range(2, len(cols)):
            for e in m.item_ids:
                if e in qrank[di]:
                    return (2, di, 100 + qrank[di][e], -_num(e), _mkey(m.agent))
        if m.slot_stage == "blind_check" and ld:
            return (2, len(cols), 199, -_num(ld), _mkey(m.agent))
        if (ld and ld in cset) or m.step == "conclude_exploration":
            return (3, 0, 0, -_num(ld), _mkey(m.agent))
        if m.slot_stage == "await_experiment" and ld:
            return (1, 1, 199, -_num(ld), _mkey(m.agent))
        if ld is not None:
            return (
                4,
                0,
                -max((_num(p) for p in m.parent_anchor_ids), default=-1),
                -_num(ld),
                _mkey(m.agent),
            )
        return (5 if m.state in ("running", "queued") else 6, 0, 0, 0, _mkey(m.agent))

    cols[0][1].sort(key=_up)
    up_item, up_ag = {}, {}

    def _rec(ms: Sequence[AgentMemberSnapshot]) -> None:
        for ri, m in enumerate(ms):
            for a in (m.agent, *m.prior_agents):
                up_ag.setdefault(a, ri)
            for e in m.item_ids:
                up_item.setdefault(e, ri)
        for e, a in auth_by.items():
            if e not in up_item and a in up_ag:
                up_item[e] = up_ag[a]

    _rec(cols[0][1])
    for ci in range(1, len(cols)):
        cols[ci][1].sort(
            key=lambda m: (
                (
                    0,
                    min((up_item[e] for e in m.item_ids if e in up_item), default=999),
                    -m.delivered_count,
                    _mkey(m.agent),
                )
                if (
                    (
                        m.state in ("running", "queued", "waiting")
                        or m.leased_units
                        or m.monitoring_gpu
                    )
                    and m.item_ids
                )
                else (
                    1
                    if (
                        m.state in ("running", "queued", "waiting")
                        or m.leased_units
                        or m.monitoring_gpu
                    )
                    else 2,
                    999,
                    -m.delivered_count,
                    _mkey(m.agent),
                )
            )
        )
        _rec(cols[ci][1])
    return cols


def count_working_members(
    members: Sequence[AgentMemberSnapshot], *, live: bool, completed: bool
) -> int:
    if not live:
        return 0
    return sum(
        effective_member_state(m.state, live=live, completed=completed)
        in ("running", "queued", "waiting")
        or (m.monitoring_gpu and bool(m.item_ids))
        for m in members
    )


def effective_member_state(raw_state: str, *, live: bool, completed: bool) -> str:
    return raw_state if live else resolve_inactive_member_state(raw_state, completed=completed)


def humanize_custom_step(step: str, item_tag: str) -> str:
    c = (
        " ".join(w for w in step.strip().replace("-", "_").split("_") if w).capitalize()
        or "Running"
    )
    return f"{c} {item_tag}…" if item_tag else f"{c}…"


def _mkey(name: str) -> tuple[int, int, str]:
    pf, s, g = parse_member_seat_and_generation(name)
    return (s, g, pf)


@dataclass(frozen=True, slots=True)
class NodeVisualState:
    status: _i18n.DisplayStatus
    subphase: _i18n.LiveItemSubphase | None
    glyph: str
    color: str
    label: str
    phase_label: str
    inactive_label: str | None
    blocker: str | None
    working: bool


@dataclass(frozen=True, slots=True)
class _ProvisionalVisualState:
    eff_state: str
    glyph: str
    color: str
    card_label: str
    detail_label: str
    working: bool


@dataclass(frozen=True, slots=True)
class NodeStatusProjection:
    provisional_nodes: tuple[ProvisionalNode, ...] = ()
    by_id: tuple[tuple[str, NodeVisualState], ...] = ()
    live: bool = False
    completed: bool = False
    terminal_stopped: bool = False
    language: UiLanguage = "en"

    def status_map(self) -> dict[str, NodeVisualState]:
        return dict(self.by_id)

    def status_label_for_key(self, status: _i18n.DisplayStatus) -> str:
        ph = _i18n.translate(_i18n.STATUS_STYLES[status][0], self.language)
        if status in _i18n.ACTIVE_STATUSES or status == "queued_for_experiment":
            st = (
                "Stopped"
                if (self.completed or self.terminal_stopped)
                else ("Paused" if not self.live else "")
            )
            if st:
                return _i18n.translate("{phase} ({state})", self.language).format(
                    phase=ph, state=_i18n.translate(st, self.language)
                )
        return ph

    def visual_for(
        self,
        item: ExplorationItem,
        *,
        team_snapshot: AgentTeamSnapshot | None = None,
        phase_timing_context: _nt.SessionPhaseTimingContext | None = None,
        session_progress: SessionProgress | None = None,
        baselines: Mapping[ComparisonKey, MeasuredBaseline] | None = None,
        items_by_id: Mapping[str, ExplorationItem] | None = None,
    ) -> NodeVisualState:
        if item.exploration_id is not None:
            for eid, vis in self.by_id:
                if eid == item.exploration_id:
                    return vis
        return _item_visual(
            item,
            team_snapshot or AgentTeamSnapshot(),
            phase_timing_context or _nt.SessionPhaseTimingContext(),
            session_progress or SessionProgress(),
            baselines or {},
            items_by_id or {},
            self.live,
            self.completed,
            self.terminal_stopped,
            self.language,
        )


def has_current_round_evaluation(item: ExplorationItem) -> bool:
    return bool(item.experiment_result or item.measurements or item.measured_at_seconds is not None)


def item_matches_provisional_seat(
    item: ExplorationItem, *, workgroup: str, agent: str, prefix: str, seat: int
) -> bool:
    wh, bare = split_member_reference(item.explorer_name)
    if not bare:
        return False
    iwg = item.workgroup_name or wh or ""
    if iwg and workgroup and iwg != workgroup:
        return False
    if bare == agent:
        return True
    cp, cs, _ = parse_member_seat_and_generation(bare)
    return (
        (cp.lower() == prefix and cs == seat)
        if seat > 0
        else (cp.lower() == prefix and bool(workgroup))
    )


def _item_visual(
    item: ExplorationItem,
    team: AgentTeamSnapshot,
    tctx: _nt.SessionPhaseTimingContext,
    prog: SessionProgress,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    by_id: Mapping[str, ExplorationItem],
    live: bool,
    done: bool,
    term_stop: bool,
    lang: UiLanguage,
) -> NodeVisualState:
    def tr(key: str) -> str:
        return _i18n.translate(key, lang)

    blocker = None
    if item.cleanup_pending:
        nxt = (
            "Verify cleanup and notify the Coordinator."
            if (live and not item.branch_stop_reason)
            else "Check that jobs stopped and resources were released."
        )
        blocker = f"{tr('Experiment cleanup is unconfirmed.')} {tr(nxt)}"
    elif (
        item.status == "queued_for_experiment"
        and live
        and item.exploration_id in prog.blocked_experiments
    ):
        blocker = tr(
            "Resource allocation failed. Ask the Coordinator to resubmit the task to retry."
        )

    if blocker:
        st: _i18n.DisplayStatus = "blocked"
    elif (
        item.status == "experimenting"
        and (live or bool(tctx.active_leases_by_node))
        and _nt.is_co_lease_standby_node(item, tctx)
    ) or (
        item.status in ("exploring", "selecting")
        and not done
        and item.exploration_id
        and not item.branch_stop_reason
        and item.exploration_id in team.queued_experiment_ids
    ):
        st = "queued_for_experiment"
    else:
        st = item.status

    sp = _subphase(item, st, team, tctx, live, done, term_stop)
    inact = None
    if st in _i18n.ACTIVE_STATUSES or st == "queued_for_experiment" or sp is not None:
        inact = (
            tr("Stopped")
            if (item.branch_stop_reason or done or term_stop)
            else (tr("Paused") if not live else None)
        )

    if sp == "reviewing":
        col, gl = _i18n.COLOR_SKY, STATUS_GLYPHS.get("experimenting", "●")
    elif sp in (
        "queued_for_review",
        "awaiting_conclusion",
        "awaiting_closeout",
        "monitoring_inner",
        "awaiting_instruction",
    ):
        col, gl = _i18n.COLOR_SKY, "◌"
    elif sp in ("awaiting_quota", "awaiting_auth"):
        col, gl = _i18n.COLOR_AMBER, "!"
    elif sp == "awaiting_slot":
        col, gl = _i18n.COLOR_AMBER, STATUS_GLYPHS.get("queued_for_experiment", "◷")
    else:
        col, gl = (
            _i18n.resolve_node_display_color(item, st, baselines=baselines, items_by_id=by_id),
            STATUS_GLYPHS.get(st, "◦"),
        )

    if sp:
        ph_lbl = tr(_SUBPHASE_KEYS[sp])
    elif st == "selecting":
        live_step = _selecting_live_step(item, team)
        ph_lbl = (
            _i18n.provisional_step_label(live_step, lang, mini=False)
            if live_step
            else tr(_i18n.STATUS_STYLES[st][0])
        )
    else:
        ph_lbl = tr(_i18n.STATUS_STYLES[st][0])
    lbl = (
        tr("{phase} ({state})").format(phase=ph_lbl, state=inact)
        if (inact and sp not in ("awaiting_quota", "awaiting_auth"))
        else ph_lbl
    )
    wrk = (
        live
        and not item.branch_stop_reason
        and (
            sp == "reviewing"
            or (st in ("selecting", "exploring", "approved", "experimenting") and sp is None)
        )
    )
    return NodeVisualState(st, sp, gl, col, lbl, ph_lbl, inact, blocker, wrk)


def _selecting_live_step(item: ExplorationItem, team: AgentTeamSnapshot) -> str | None:
    """Return the bound Explorer's live cognitive step (`study`, `reflect`, `select_direction`) for a `selecting` node."""
    eid = item.exploration_id
    if not eid:
        return None
    for m in team.members:
        if m.workgroup in ("experimenters", "checkers") or m.role in ("Experimenter", "Checker"):
            continue
        if eid in m.item_ids:
            step = (m.step or m.slot_stage or "").strip().lower()
            if step in ("study", "reflect", "select_direction"):
                return step
    if item.explorer_name:
        wh, bare = split_member_reference(item.explorer_name)
        ewg = item.workgroup_name or wh or ""
        for m in team.members:
            if (m.agent == bare or bare in m.prior_agents) and (not ewg or m.workgroup == ewg):
                step = (m.step or m.slot_stage or "").strip().lower()
                if step in ("study", "reflect", "select_direction"):
                    return step
    return None


def _alert_sp(ms: Sequence[AgentMemberSnapshot]) -> _i18n.LiveItemSubphase | None:
    if any(m.state == "quota_exhausted" for m in ms):
        return "awaiting_quota"
    return "awaiting_auth" if any(m.state == "auth_required" for m in ms) else None


def _subphase(
    item: ExplorationItem,
    st: _i18n.DisplayStatus,
    team: AgentTeamSnapshot,
    tctx: _nt.SessionPhaseTimingContext,
    live: bool,
    done: bool,
    term_stop: bool,
) -> _i18n.LiveItemSubphase | None:
    if item.exploration_id is None or item.branch_stop_reason or done or term_stop:
        return None
    eid = item.exploration_id
    chks = [m for m in team.members if m.workgroup == "checkers" or m.role == "Checker"]
    if st == "pending_confirmation":
        if live and (
            any(p == "reviewing" for p, _ in tctx.live_turn_starts_by_node.get(eid, ()))
            or any(m.state == "running" and eid in m.item_ids for m in chks)
        ):
            return "reviewing"
        if chks and not any(m.state == "running" for m in chks):
            pool = [m for m in chks if eid in m.item_ids] or (
                chks
                if not any(
                    m.item_ids for m in chks if m.state in ("quota_exhausted", "auth_required")
                )
                else []
            )
            if al := _alert_sp(pool):
                return al
        return "queued_for_review" if live else None
    if eid == team.pending_closeout_candidate_id:
        return (
            _alert_sp(
                [m for m in team.members if m.workgroup == "global" or m.role == "Coordinator"]
            )
            or "awaiting_closeout"
        )
    bound = [m for m in team.members if eid in m.item_ids]
    unleased_obs = (
        st == "experimenting"
        and eid == team.observing_candidate_id
        and eid not in tctx.active_leases_by_node
    )
    if st == "experimenting" and not unleased_obs:
        exps = [m for m in bound if m.workgroup == "experimenters" or m.role == "Experimenter"]
        return _alert_sp(exps) if (exps and not any(m.state == "running" for m in exps)) else None
    if live and st in ("selecting", "exploring", "approved", "mature"):
        if any(p == "reviewing" for p, _ in tctx.live_turn_starts_by_node.get(eid, ())) or any(
            (m.workgroup == "checkers" or m.role == "Checker") and m.state == "running"
            for m in bound
        ):
            return "reviewing"
        if any(m.slot_stage == "blind_check" or m.step == "blind_check" for m in bound):
            if (
                chks
                and not any(m.state == "running" for m in chks)
                and (
                    al := _alert_sp(
                        [m for m in chks if eid in m.item_ids]
                        or [
                            m
                            for m in chks
                            if not m.item_ids and m.state in ("quota_exhausted", "auth_required")
                        ]
                    )
                )
            ):
                return al
            return "queued_for_review"
    if st not in ("selecting", "exploring", "approved") and not unleased_obs:
        return None
    auths = [
        m
        for m in bound
        if m.workgroup not in ("experimenters", "checkers")
        and m.role not in ("Experimenter", "Checker")
    ]
    if not auths and not item.reused_from and item.explorer_name:
        wh, bare = split_member_reference(item.explorer_name)
        ewg = item.workgroup_name or wh or ""
        auths = [
            m
            for m in team.members
            if (m.agent == bare or bare in m.prior_agents)
            and (not ewg or m.workgroup == ewg)
            and not m.item_ids
            and m.state not in TERMINAL_PANE_STATES
        ]
    if live and any(m.state == "running" and (m.step or "") not in _PASSIVE_STEPS for m in auths):
        return None
    if al := _alert_sp(auths):
        return al
    if any(m.slot_stage == "await_closeout" for m in auths):
        return "awaiting_closeout"
    rsi_obs = eid == team.observing_candidate_id or any(
        (
            m.workgroup == "supervisors"
            or m.role == "Supervisor"
            or m.slot_stage == "sleep_monitor_inner"
        )
        and (m.state in ("waiting", "sleeping") if live else m.slot_stage == "sleep_monitor_inner")
        for m in auths
    )
    if rsi_obs and (
        live
        or not any(
            m.slot_stage
            in ("supervise", "diagnose_inner", "evolve_or_observe", "bootstrap_baseline")
            for m in auths
        )
    ):
        return "monitoring_inner"
    if has_current_round_evaluation(item) or eid in team.pending_conclusion_ids:
        return "awaiting_conclusion"
    if any(
        m.slot_stage == "await_instruction"
        or (
            live
            and (m.workgroup == "maintainers" or m.role == "Maintainer")
            and m.state == "sleeping"
        )
        for m in auths
    ):
        return "awaiting_instruction"
    if live and any(
        m.state == "queued"
        or (
            (m.workgroup == "explorers" or m.role == "Explorer")
            and m.state in ("waiting", "sleeping")
        )
        for m in auths
    ):
        return "awaiting_slot"
    return None


def resolve_provisional_visual(
    node: ProvisionalNode,
    *,
    live: bool,
    completed: bool,
    language: UiLanguage,
    mini: bool = False,
    compact_card: bool = False,
) -> _ProvisionalVisualState:
    eff = effective_member_state(node.state, live=live, completed=completed)
    cp = _i18n.provisional_step_label(node.step, language, mini=mini or compact_card)
    fp = _i18n.provisional_step_label(node.step, language, mini=False)
    if live and eff == "running":
        return _ProvisionalVisualState(eff, "∷", _i18n.COLOR_BLUE, cp, fp, True)
    wmap = {
        "queued": ("◷", "Awaiting slot") if live else None,
        "quota_exhausted": ("!", "Awaiting quota"),
        "auth_required": ("!", "Sign in required"),
    }
    if (sp := wmap.get(eff)) is not None:
        wl = _i18n.translate(sp[1], language)
        return _ProvisionalVisualState(eff, sp[0], _i18n.COLOR_AMBER, wl, f"{fp}  {wl}", False)
    p, fmt = _i18n.translate("Paused", language), _i18n.translate("{phase} ({state})", language)
    return _ProvisionalVisualState(
        eff,
        "‖",
        _i18n.COLOR_SLATE,
        fmt.format(phase=cp, state=p),
        fmt.format(phase=fp, state=p),
        False,
    )


def _provisional_nodes(
    team: AgentTeamSnapshot,
    items: Sequence[ExplorationItem],
    tctx: _nt.SessionPhaseTimingContext | None,
    live: bool,
    done: bool,
) -> tuple[ProvisionalNode, ...]:
    if done or team.context_cards or not team.authored_workgroups:
        return ()
    aord = {w: i for i, w in enumerate(team.authored_workgroups)}
    settled, uns_ag, uns_seat = set(), set(), set()
    for it in items:
        if it.exploration_id is None:
            continue
        if it.branch_stop_reason or it.status in _SETTLED:
            settled.add(it.exploration_id)
        elif not it.reused_from and (bare := split_member_reference(it.explorer_name)[1]):
            iwg = it.workgroup_name or split_member_reference(it.explorer_name)[0] or ""
            uns_ag.update(((iwg, bare), ("", bare)))
            pf, sn, _ = parse_member_seat_and_generation(bare)
            if sn > 0:
                uns_seat.update(((iwg, pf.lower(), sn), ("", pf.lower(), sn)))
    cands = []
    for m in team.members:
        if m.workgroup == "explorers" or m.role == "Explorer":
            continue
        if (wr := aord.get(m.workgroup)) is None or any(c not in settled for c in m.item_ids):
            continue
        if any((m.workgroup, a) in uns_ag or ("", a) in uns_ag for a in (m.agent, *m.prior_agents)):
            continue
        mp, ms, _ = parse_member_seat_and_generation(m.agent)
        if ms > 0 and (
            (m.workgroup, mp.lower(), ms) in uns_seat or ("", mp.lower(), ms) in uns_seat
        ):
            continue
        rs = (m.step or m.slot_stage or "").strip()
        if rs.lower() in _POST_NODE_STEPS:
            continue
        fb = (
            "supervise"
            if m.workgroup == "supervisors"
            else (
                "work"
                if m.workgroup == "maintainers"
                else ("study" if not items else "select_direction")
            )
        )
        if live:
            if effective_member_state(m.state, live=True, completed=False) not in (
                "running",
                "queued",
                "auth_required",
                "quota_exhausted",
            ):
                continue
            step = rs or fb
        elif m.state in ("auth_required", "quota_exhausted", "running", "queued"):
            step = rs or fb
        elif (
            m.state == "paused"
            and rs
            and (
                m.turn_started_at_seconds is not None
                or m.workgroup in ("supervisors", "maintainers")
                or (
                    tctx is not None
                    and _nt.resolve_provisional_elapsed_seconds(
                        m.turn_started_at_seconds,
                        workgroup=m.workgroup,
                        agent=m.agent,
                        step=rs,
                        show_live_progress=False,
                        live_active_seconds=tctx.saved_elapsed,
                        context=tctx,
                    )[1]
                )
            )
        ):
            step = rs
        else:
            continue
        cands.append(
            (
                (wr, _mkey(m.agent)),
                ProvisionalNode(
                    m.workgroup,
                    m.agent,
                    m.role,
                    step,
                    m.state,
                    m.turn_started_at_seconds,
                    m.model,
                    m.effort,
                    m.specialty,
                    m.active_subagents,
                    m.max_subagents,
                    m.prior_agents,
                    m.parent_anchor_ids,
                ),
            )
        )
    cands.sort(key=lambda p: p[0])
    return tuple(n for _, n in cands)


def build_node_status_projection(
    items: Sequence[ExplorationItem],
    *,
    team_snapshot: AgentTeamSnapshot,
    phase_timing_context: _nt.SessionPhaseTimingContext,
    session_progress: SessionProgress,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    live: bool,
    completed: bool,
    terminal_stopped: bool,
    language: UiLanguage,
) -> NodeStatusProjection:
    by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    prov = _provisional_nodes(team_snapshot, items, phase_timing_context, live, completed)
    vis = tuple(
        (
            it.exploration_id,
            _item_visual(
                it,
                team_snapshot,
                phase_timing_context,
                session_progress,
                baselines,
                by_id,
                live,
                completed,
                terminal_stopped,
                language,
            ),
        )
        for it in items
        if it.exploration_id is not None
    )
    return NodeStatusProjection(prov, vis, live, completed, terminal_stopped, language)


def build_active_nodes_timing_signature(
    items: Sequence[ExplorationItem],
    node_projection: NodeStatusProjection,
    *,
    phase_timing_context: _nt.SessionPhaseTimingContext,
    show_live_progress: bool,
    live_active_seconds: float | None,
    now_epoch: float,
    include_minutes: bool,
) -> tuple[tuple[object, ...], ...]:
    vmap = node_projection.status_map()
    out: list[tuple[object, ...]] = []
    for it in items:
        if (eid := it.exploration_id) is None:
            continue
        v = vmap.get(eid) or node_projection.visual_for(
            it, phase_timing_context=phase_timing_context
        )
        if it.status in _SETTLED and v.subphase is None:
            continue
        t = _nt.resolve_node_phase_timings(
            it,
            status=v.status,
            subphase=v.subphase,
            inactive=bool(v.inactive_label),
            show_live_progress=show_live_progress,
            live_active_seconds=live_active_seconds,
            now_epoch=now_epoch,
            context=phase_timing_context,
        )
        est = t.estimated_experiment_seconds
        out.append(
            (eid, v.status, v.subphase, t.display_signature())
            if include_minutes
            else (
                eid,
                v.status,
                v.subphase,
                t.active_phase,
                t.co_lease_standby,
                _nt.minute_display_bucket(est) if est is not None else None,
            )
        )
    for pn in node_projection.provisional_nodes:
        if include_minutes:
            es, he = _nt.resolve_provisional_elapsed_seconds(
                pn.turn_started_at_seconds,
                workgroup=pn.workgroup,
                agent=pn.agent,
                step=pn.step,
                show_live_progress=show_live_progress,
                live_active_seconds=live_active_seconds,
                context=phase_timing_context,
            )
            out.append(
                (
                    "provisional",
                    pn.workgroup,
                    pn.agent,
                    pn.step,
                    pn.state,
                    _nt.provisional_timing_signature(es, has_elapsed=he),
                )
            )
        else:
            out.append(
                (
                    "provisional",
                    pn.workgroup,
                    pn.agent,
                    pn.role,
                    pn.step,
                    pn.state,
                    pn.model,
                    pn.effort,
                    pn.active_subagents,
                    pn.max_subagents,
                    pn.prior_agents,
                    pn.turn_started_at_seconds is not None,
                )
            )
    return tuple(out)
