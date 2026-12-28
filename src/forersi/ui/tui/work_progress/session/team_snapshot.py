# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only Agent Team snapshot, logical seat consolidation, and affinity layout model."""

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
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import STATUS_GLYPHS, ProvisionalNode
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
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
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
    "route_bus_wire",
]

_REPORT_STEM_RE = re.compile(r"^(.+)-review-\d+\.md$")
_SETTLED_ITEM_STATUSES: frozenset[str] = frozenset({"mature", "retired", "rejected"})
_PASSIVE_MEMBER_STEPS: frozenset[str] = frozenset(
    {
        "await_experiment",
        "blind_check",
        "sleep_monitor_inner",
        "await_queue",
        "await_closeout",
        "await_instruction",
    }
)
_POST_NODE_STEPS: frozenset[str] = _PASSIVE_MEMBER_STEPS | frozenset(
    {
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
class AgentMemberSnapshot:
    """Immutable view of one consolidated logical workflow seat for `AgentTeamGraph`."""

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
        """Return the primary active `#ID` node for single-item callers, or `None`."""
        return self.item_ids[0] if self.item_ids else None


@dataclass(frozen=True, slots=True)
class QuotaNoticeSnapshot:
    """Live partial or full harness/model quota depletion and active failover target summary."""

    harness: str
    whole_harness: bool = False
    models: tuple[str, ...] = ()
    reset_hint: str | None = None
    active_fallbacks: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class OAuthPoolFamilySnapshot:
    """Read-only per-family availability inside a mixed-model session OAuth pool."""

    family: str
    enabled_count: int = 0
    healthy_count: int = 0
    cooling_count: int = 0
    earliest_reset_eta: str | None = None


@dataclass(frozen=True, slots=True)
class OAuthPoolSummarySnapshot:
    """Read-only summary of one backend's enabled multi-OAuth pool and active seat bindings."""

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
        """Return `True` when any active model family in an enabled pool has `0` healthy accounts."""
        return self.enabled_count > 0 and (
            self.healthy_count <= 0 or any(fp.healthy_count <= 0 for fp in self.family_pools)
        )


def format_oauth_pool_family_counts(
    pool: OAuthPoolSummarySnapshot,
    *,
    compact: bool = False,
) -> str:
    """Format `<healthy>/<enabled>` or `Gemini 11/11, Claude 4/11` when mixed families are active."""
    if len(pool.family_pools) >= 2:
        if compact:
            short_names = {
                "Gemini": "Gem",
                "Gemini Flash": "Flash",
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
            return " ".join(
                f"{short_names.get(fp.family, fp.family[:3])}:{fp.healthy_count}/{fp.enabled_count}"
                for fp in pool.family_pools
            )
        return ", ".join(
            f"{fp.family} {fp.healthy_count}/{fp.enabled_count}" for fp in pool.family_pools
        )
    return f"{pool.healthy_count}/{pool.enabled_count}"


@dataclass(frozen=True, slots=True)
class AgentTeamSnapshot:
    """Workflow-neutral team topology snapshot combining `agent_states.json`, checkpoint, and pool."""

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


def build_agent_team_snapshot(
    raw_states: Mapping[str, Any] | None,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    items: Sequence[ExplorationItem] = (),
    explorer_slots: tuple[int, int | str] | None = None,
    watchdog_review_count: int = 0,
    report_names: Sequence[str] = (),
    phase_timing_context: SessionPhaseTimingContext | None = None,
    fallback_tool_calls: Mapping[tuple[str, str], int] | None = None,
    discovered_saved_members: Mapping[tuple[str, str], tuple[str, str]] | None = None,
    role_quota_caps: Mapping[str, int | None] | None = None,
    companion_bundle: CompanionSidecarBundle | None = None,
    context_cards: Sequence[TeamContextCard] = (),
    extra_state_maps: Sequence[Mapping[str, Any]] = (),
) -> AgentTeamSnapshot:
    """Merge live `agent_states.json`, `checkpoint.json`, companion sidecars, and pool items."""
    standby_ids = (
        {
            it.exploration_id
            for it in items
            if it.exploration_id and is_co_lease_standby_node(it, phase_timing_context)
        }
        if phase_timing_context is not None
        else set()
    )
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
    slot_meta: dict[str, tuple[str | None, str | None]] = {}
    experimenter_items: dict[str, list[str]] = {}
    experimenter_units: dict[str, list[str]] = {}
    interrupted_by_experimenter: dict[str, list[str]] = {}
    deterministic_contract_active = False
    deterministic_fault_reason: str | None = None
    pending_conclusion_ids: list[str] = []
    pending_slots = 0
    saved_members: dict[tuple[str, str], tuple[str, str]] = (
        dict(discovered_saved_members) if discovered_saved_members else {}
    )
    fallback_steps = fallback_tool_calls or {}
    checkpoint_agent_items: dict[str, str] = {}
    pool_queues: dict[str, list[str]] = {}
    active_links: list[tuple[str, str]] = []
    control_pools: list[str] = []
    authored_workgroups: list[str] = []

    resolved_explorer_slots = explorer_slots
    raw_queued_ids: list[str] = []
    select_direction_anchors: dict[str, str] = {}
    if isinstance(raw_states, Mapping):
        if isinstance(raw_sda := raw_states.get("select_direction_anchors"), Mapping):
            for raw_ag, raw_pid in raw_sda.items():
                ag_k = str(raw_ag or "").strip()
                pid_v = str(raw_pid or "").strip().lstrip("#")
                if ag_k and pid_v:
                    select_direction_anchors[ag_k] = pid_v
        if (
            resolved_explorer_slots is None
            and isinstance(raw_es := raw_states.get("explorer_slots"), list)
            and len(raw_es) == 2
            and isinstance(raw_es[0], int)
        ):
            raw_q = raw_es[1]
            if raw_q == "unlimited" or isinstance(raw_q, int):
                resolved_explorer_slots = (max(0, raw_es[0]), raw_q)
        if isinstance(raw_qe := raw_states.get("queued_experiment_ids"), list):
            for raw_qid in raw_qe:
                qid_str = str(raw_qid).strip().lstrip("#")
                if qid_str and qid_str not in raw_queued_ids:
                    raw_queued_ids.append(qid_str)
        if isinstance(raw_authored := raw_states.get("authored_workgroups"), list):
            for wg_item in raw_authored:
                if (
                    isinstance(wg_item, str)
                    and wg_item.strip()
                    and wg_item.strip() not in authored_workgroups
                ):
                    authored_workgroups.append(wg_item.strip())
        if isinstance(raw_ctrl := raw_states.get("control_pools"), list):
            for wg_item in raw_ctrl:
                if (
                    isinstance(wg_item, str)
                    and wg_item.strip()
                    and wg_item.strip() not in control_pools
                ):
                    control_pools.append(wg_item.strip())
        if isinstance(raw_pq := raw_states.get("pool_queues"), Mapping):
            for wg_key, q_list in raw_pq.items():
                if isinstance(wg_key, str) and isinstance(q_list, list):
                    tokens = [str(x).strip() for x in q_list if str(x).strip()]
                    if tokens:
                        pool_queues[wg_key] = tokens
        if isinstance(raw_pc := raw_states.get("pending_conclusion_ids"), list):
            for raw_cid in raw_pc:
                cid_str = str(raw_cid).strip().lstrip("#")
                if cid_str and cid_str not in pending_conclusion_ids:
                    pending_conclusion_ids.append(cid_str)
        if isinstance(raw_links := raw_states.get("active_links"), list):
            for link in raw_links:
                if isinstance(link, Mapping):
                    src = str(link.get("from_workgroup") or "").strip()
                    dst = str(link.get("to_workgroup") or "").strip()
                    if src and dst and (src, dst) not in active_links:
                        active_links.append((src, dst))
        if raw_states.get("deterministic_contract_active") is True:
            deterministic_contract_active = True
        if (
            isinstance(raw_df := raw_states.get("deterministic_fault_reason"), str)
            and raw_df.strip()
        ):
            deterministic_fault_reason = raw_df.strip()
        if isinstance(raw_leases := raw_states.get("hardware_leases"), list):
            for lease in raw_leases:
                if not isinstance(lease, Mapping):
                    continue
                owner = str(lease.get("owner") or "")
                _, bare_owner = split_member_reference(owner)
                agent_name = bare_owner or owner.strip()
                if not agent_name:
                    continue
                lid = str(lease.get("item_id") or "").strip()
                if bool(lease.get("interrupted")) and lid:
                    int_bucket = interrupted_by_experimenter.setdefault(agent_name, [])
                    if lid not in int_bucket:
                        int_bucket.append(lid)
                if lid and lid not in standby_ids and not bool(lease.get("co_lease_standby")):
                    id_bucket = experimenter_items.setdefault(agent_name, [])
                    if lid not in id_bucket:
                        id_bucket.append(lid)
                if isinstance(raw_u := lease.get("units"), list):
                    u_bucket = experimenter_units.setdefault(agent_name, [])
                    for u in raw_u:
                        if u and str(u) not in u_bucket:
                            u_bucket.append(str(u))

    known_wg_by_prefix: dict[str, str] = {
        "coordinator": "global",
        "watchdog": "watchdogs",
        "checker": "checkers",
        "explorer": "explorers",
        "experimenter": "experimenters",
        "knowledge": "knowledge",
    }
    if isinstance(raw_states, Mapping) and isinstance(
        pre_members := raw_states.get("members"), list
    ):
        for raw_m in pre_members:
            if isinstance(raw_m, Mapping):
                m_wg = str(raw_m.get("workgroup") or "").strip()
                m_ag = str(raw_m.get("agent") or "").strip()
                if m_wg and m_ag:
                    m_prefix, _, _ = parse_member_seat_and_generation(m_ag)
                    if m_prefix:
                        known_wg_by_prefix[m_prefix] = m_wg

    raw_list: Sequence[Any] = (
        raw_states.get("members", ())
        if isinstance(raw_states, Mapping) and isinstance(raw_states.get("members"), list)
        else ()
    )
    recorded_state_pairs = {
        (str(entry.get("workgroup") or "").strip(), str(entry.get("agent") or "").strip())
        for entry in raw_list
        if isinstance(entry, Mapping)
        and str(entry.get("workgroup") or "").strip()
        and str(entry.get("agent") or "").strip()
    }
    active_ckpt_pairs, retired_ckpt_pairs = (
        reconcile_checkpoint_seat_rosters(
            raw_checkpoint,
            discovered_pairs=tuple(discovered_saved_members or ()),
            recorded_state_pairs=recorded_state_pairs,
            role_quota_caps=role_quota_caps,
            synthesize_from_counters=(not discovered_saved_members),
        )
        if isinstance(raw_checkpoint, Mapping)
        else (set(), set())
    )
    if retired_ckpt_pairs:
        for ret_pair in retired_ckpt_pairs:
            if ret_pair in saved_members:
                if raw_list:
                    saved_members.pop(ret_pair, None)
                else:
                    saved_members[ret_pair] = (saved_members[ret_pair][0], "retired")
    observing_cid: str | None = None
    active_maint_cid: str | None = None
    closeout_cid: str | None = None
    settled_item_ids: set[str] = {
        item.exploration_id
        for item in items
        if item.exploration_id is not None
        and (item.status in _SETTLED_ITEM_STATUSES or bool(item.branch_stop_reason))
    }
    raw_member_states: dict[str, str] = {}
    live_checker_cids: list[str] = []
    if isinstance(raw_states, Mapping) and isinstance(raw_states.get("members"), list):
        for raw_m in raw_states["members"]:
            if not isinstance(raw_m, Mapping):
                continue
            if raw_m.get("agent") and raw_m.get("state"):
                raw_member_states[str(raw_m["agent"])] = str(raw_m["state"])
            if (
                raw_m.get("workgroup") == "checkers" or raw_m.get("role") == "Checker"
            ) and isinstance(raw_m.get("item_ids"), list):
                for raw_cid in raw_m["item_ids"]:
                    if raw_cid is not None and str(raw_cid).strip():
                        cid_clean = str(raw_cid).strip().lstrip("#")
                        if cid_clean and cid_clean not in live_checker_cids:
                            live_checker_cids.append(cid_clean)
    pending_confirm_ids = tuple(
        item.exploration_id
        for item in items
        if item.exploration_id is not None
        and item.status == "pending_confirmation"
        and not item.branch_stop_reason
    )
    mature_non_base_ids = tuple(
        item.exploration_id
        for item in items
        if item.exploration_id is not None
        and item.exploration_id != "0"
        and item.status == "mature"
        and not item.branch_stop_reason
    )
    has_baseline_zero = any(it.exploration_id == "0" for it in items)
    if isinstance(raw_checkpoint, Mapping):
        raw_blind_cid = (
            str(raw_checkpoint.get("blind_check_candidate_id") or "").strip().lstrip("#") or None
        )
        closeout_due = bool(
            raw_checkpoint.get("pending_closeout_due")
            or raw_checkpoint.get("pending_closeout_hook_due")
        )
        raw_closeout_cid = (
            str(raw_checkpoint.get("pending_closeout_candidate_id") or "").strip().lstrip("#")
            or None
        )
        if closeout_due:
            closeout_cid = raw_closeout_cid
        if (obs_raw := raw_checkpoint.get("observing_candidate_id")) and (
            str(obs_raw) not in settled_item_ids
        ):
            observing_cid = str(obs_raw)
        if (maint_cid_raw := raw_checkpoint.get("active_candidate_id")) and (
            str(maint_cid_raw) not in settled_item_ids
        ):
            active_maint_cid = str(maint_cid_raw)
        for wg_clean, ag_clean in sorted(
            active_ckpt_pairs,
            key=lambda pair: (pair[0], _member_number_key(pair[1])),
        ):
            ag_prefix, _, _ = parse_member_seat_and_generation(ag_clean)
            resolved_wg = (
                known_wg_by_prefix.get(ag_prefix, wg_clean)
                if wg_clean == f"{ag_prefix}s"
                else wg_clean
            )
            role_title = infer_role_name(f"{resolved_wg}/{ag_clean}", {})
            saved_members[resolved_wg, ag_clean] = (role_title, "paused")
            if role_title in ("Supervisor", "Maintainer"):
                is_sup = role_title == "Supervisor"
                lead_cid = observing_cid if is_sup else active_maint_cid
                raw_lead_stage = str(raw_checkpoint.get("current_stage") or "").strip()
                lead_stage_low = raw_lead_stage.lower()
                has_pending_cycle = bool(
                    isinstance(raw_cycle := raw_checkpoint.get("pending_cycle_state"), Mapping)
                    and raw_cycle
                )
                if closeout_due:
                    if closeout_cid:
                        checkpoint_agent_items.setdefault(ag_clean, closeout_cid)
                    slot_meta.setdefault(ag_clean, ("await_closeout", closeout_cid))
                elif lead_stage_low == "blind_check":
                    blind_cid = (
                        raw_blind_cid
                        or (live_checker_cids[0] if live_checker_cids else None)
                        or lead_cid
                        or (pending_confirm_ids[0] if pending_confirm_ids else None)
                        or (mature_non_base_ids[-1] if mature_non_base_ids else None)
                        or ("0" if has_baseline_zero else None)
                    )
                    if blind_cid:
                        checkpoint_agent_items.setdefault(ag_clean, blind_cid)
                    slot_meta.setdefault(ag_clean, ("blind_check", blind_cid))
                elif is_sup and (lead_stage_low == "sleep_monitor_inner" or lead_cid):
                    if lead_cid:
                        checkpoint_agent_items.setdefault(ag_clean, lead_cid)
                    eff_stage = (
                        "sleep_monitor_inner"
                        if (lead_stage_low == "sleep_monitor_inner" or not raw_lead_stage)
                        else raw_lead_stage
                    )
                    slot_meta.setdefault(ag_clean, (eff_stage, lead_cid))
                elif not is_sup and (lead_stage_low == "await_instruction" or lead_cid):
                    if lead_cid:
                        checkpoint_agent_items.setdefault(ag_clean, lead_cid)
                    eff_stage = (
                        "await_instruction"
                        if (
                            lead_stage_low == "await_instruction"
                            or (not has_pending_cycle and lead_stage_low == "settle_turn")
                        )
                        else (raw_lead_stage or None)
                    )
                    slot_meta.setdefault(ag_clean, (eff_stage, lead_cid))
                elif raw_lead_stage and (
                    is_sup
                    or (
                        has_pending_cycle
                        and lead_stage_low
                        not in ("settle_turn", "blind_check", "await_instruction")
                    )
                ):
                    slot_meta.setdefault(ag_clean, (raw_lead_stage, None))
                elif raw_member_states.get(ag_clean) in ("quota_exhausted", "auth_required"):
                    fb_stage = (
                        ("bootstrap_baseline" if not items else "diagnose_inner")
                        if is_sup
                        else (
                            raw_lead_stage
                            if raw_lead_stage
                            and lead_stage_low
                            not in ("settle_turn", "blind_check", "await_instruction")
                            else "scope_and_design"
                        )
                    )
                    slot_meta.setdefault(ag_clean, (fb_stage, None))
        for ck_key, ck_val in raw_checkpoint.items():
            if ck_key.endswith("_orders") and isinstance(ck_val, list):
                for order in ck_val:
                    if not isinstance(order, Mapping):
                        continue
                    oid = str(order.get("order_id") or "").strip()
                    ostatus = str(order.get("status") or "")
                    target_wg = _infer_order_workgroup(order, saved_members)
                    if ostatus in ("pending", "rework_requested") and oid and target_wg:
                        bucket = pool_queues.setdefault(target_wg, [])
                        if oid not in bucket:
                            bucket.append(oid)
                    elif ostatus == "in_progress":
                        ocid = str(order.get("candidate_id") or "").strip()
                        for field_k, field_v in order.items():
                            if (
                                field_k.startswith("assigned_")
                                and isinstance(field_v, str)
                                and field_v.strip()
                                and ocid
                            ):
                                _, bare_assigned = split_member_reference(field_v)
                                checkpoint_agent_items[bare_assigned or field_v.strip()] = ocid

        if isinstance(expl_slots := raw_checkpoint.get("explorer_pool_slots"), list):
            for entry in expl_slots:
                if not isinstance(entry, Mapping):
                    continue
                ex = str(entry.get("explorer_name") or "")
                if not ex:
                    continue
                is_dormant_entry = entry.get("dormant") is True
                is_parked_entry = entry.get("no_viable_direction_parked") is True
                awaiting_id = (
                    str(entry["awaiting_experiment_id"])
                    if entry.get("awaiting_experiment_id") is not None
                    else None
                )
                raw_stage = str(entry.get("step_state") or entry.get("stage") or "") or None
                stage = "await_experiment" if awaiting_id is not None else raw_stage
                item_id = (
                    awaiting_id
                    if awaiting_id is not None
                    else (str(entry["item_id"]) if entry.get("item_id") is not None else None)
                )
                if is_dormant_entry and item_id is None:
                    continue
                slot_meta[ex] = (None if (is_parked_entry and item_id is None) else stage, item_id)
                if (not is_dormant_entry or item_id is not None) and (
                    "explorers",
                    ex,
                ) not in retired_ckpt_pairs:
                    saved_members["explorers", ex] = ("Explorer", "paused")
        if isinstance(ready_list := raw_checkpoint.get("pending_conclusion_items"), list):
            for raw_id in ready_list:
                if raw_id is not None and str(raw_id) and str(raw_id) not in pending_conclusion_ids:
                    pending_conclusion_ids.append(str(raw_id))
        if isinstance(deferred_pubs := raw_checkpoint.get("pending_baseline_publications"), list):
            for raw_pub in deferred_pubs:
                if isinstance(raw_pub, Mapping):
                    pub_id = raw_pub.get("item_id")
                    if (
                        pub_id is not None
                        and str(pub_id)
                        and str(pub_id) not in pending_conclusion_ids
                    ):
                        pending_conclusion_ids.append(str(pub_id))
        if isinstance(det_ckpt := raw_checkpoint.get("deterministic_scheduler"), Mapping):
            if det_ckpt.get("contract") is not None:
                deterministic_contract_active = True
            if (
                deterministic_fault_reason is None
                and isinstance(ck_df := det_ckpt.get("fault_reason"), str)
                and ck_df.strip()
            ):
                deterministic_fault_reason = ck_df.strip()
        if isinstance(runs := raw_checkpoint.get("interrupted_runs"), Mapping):
            for item_id_key, run_val in runs.items():
                if not isinstance(run_val, Mapping):
                    continue
                owner = str(run_val.get("owner") or "")
                agent_name = owner.rpartition("/")[2] or owner
                if not agent_name:
                    continue
                eid_str = str(item_id_key)
                if bool(run_val.get("interrupted")) and eid_str:
                    int_bucket = interrupted_by_experimenter.setdefault(agent_name, [])
                    if eid_str not in int_bucket:
                        int_bucket.append(eid_str)
                if eid_str not in standby_ids:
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
    actively_running_exp_ids: set[str] = set()
    exploring_without_eval_ids: set[str] = set()
    experiment_authors: dict[str, str] = {}
    checker_active_items: dict[str, tuple[int, str]] = {}
    authored_deliveries_by_agent: dict[str, int] = defaultdict(int)
    measured_by_experimenter: dict[str, int] = defaultdict(int)
    reviewed_by_checker: dict[str, int] = defaultdict(int)

    if isinstance(raw_states, Mapping) and isinstance(
        raw_authors := raw_states.get("experiment_authors"), Mapping
    ):
        for raw_eid, raw_ag in raw_authors.items():
            if raw_eid and raw_ag:
                _, bare_ag = split_member_reference(str(raw_ag))
                experiment_authors[str(raw_eid)] = bare_ag or str(raw_ag).strip()

    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        _, bare_explorer = split_member_reference(item.explorer_name)
        _, bare_experimenter = split_member_reference(item.experimenter_name)
        _, bare_checker = split_member_reference(item.checker_name)
        if bare_explorer:
            experiment_authors[eid] = bare_explorer
            if eid != BASELINE_ID and item.status in (
                "queued_for_experiment",
                "experimenting",
                "pending_confirmation",
                "mature",
                "retired",
                "rejected",
            ):
                authored_deliveries_by_agent[bare_explorer] += 1
        if bare_experimenter and (
            item.measurements or item.status in ("mature", "retired", "rejected")
        ):
            measured_by_experimenter[bare_experimenter] += 1
        if bare_checker and item.status in ("mature", "retired", "rejected"):
            reviewed_by_checker[bare_checker] += 1

        if item.status == "pending_confirmation" and not item.branch_stop_reason:
            chk_token = f"#{eid}"
            chk_bucket = pool_queues.setdefault("checkers", [])
            if chk_token not in chk_bucket:
                chk_bucket.append(chk_token)
            if bare_checker:
                cand = (int(eid) if eid.isdecimal() else -1, eid)
                prior = checker_active_items.get(bare_checker)
                if prior is None or cand > prior:
                    checker_active_items[bare_checker] = cand
            if bare_explorer and bare_explorer not in slot_meta:
                slot_meta[bare_explorer] = ("blind_check", eid)
        elif item.status == "queued_for_experiment" or eid in standby_ids:
            if eid not in queued_ids:
                queued_ids.append(eid)
            if bare_explorer and (
                bare_explorer not in slot_meta
                or (eid == BASELINE_ID and slot_meta.get(bare_explorer) == (None, None))
            ):
                slot_meta[bare_explorer] = ("await_experiment", eid)
        elif item.status == "experimenting":
            actively_running_exp_ids.add(eid)
            if bare_experimenter:
                id_bucket = experimenter_items.setdefault(bare_experimenter, [])
                if eid not in id_bucket:
                    id_bucket.append(eid)
            if bare_explorer and (
                bare_explorer not in slot_meta or slot_meta.get(bare_explorer) == (None, None)
            ):
                slot_meta[bare_explorer] = ("await_experiment", eid)
        elif (
            item.status == "exploring"
            and not item.branch_stop_reason
            and not item.experiment_result
            and not item.measurements
            and item.measured_at_seconds is None
        ):
            exploring_without_eval_ids.add(eid)
        if bare_checker and item.status in ("exploring", "mature"):
            cand = (int(eid) if eid.isdecimal() else -1, eid)
            prior = checker_active_items.get(bare_checker)
            if prior is None or cand > prior:
                checker_active_items[bare_checker] = cand
    for qid in raw_queued_ids:
        if qid not in actively_running_exp_ids and qid not in queued_ids:
            queued_ids.append(qid)

    companion_notes: dict[str, str] = {}
    companion_wg_deliveries: dict[str, int] = {}
    live_checker_item_ids: set[str] = set()
    if companion_bundle is not None:
        companion_notes = dict(companion_bundle.workgroup_notes)
        companion_wg_deliveries = dict(companion_bundle.workgroup_deliveries)
        for chk_ag, cnt in companion_bundle.checker_reviews_by_agent:
            reviewed_by_checker[chk_ag] = max(reviewed_by_checker[chk_ag], cnt)
        for _, c_ids in companion_bundle.active_checker_items_by_agent:
            live_checker_item_ids.update(c_ids)

    reports_by_agent: dict[str, int] = {}
    for fname in report_names:
        if match := _REPORT_STEM_RE.match(fname):
            ag_stem = match.group(1)
            reports_by_agent[ag_stem] = reports_by_agent.get(ag_stem, 0) + 1

    def resolve_exp_leases(agent_name: str) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
        ids = tuple(
            sorted(
                experimenter_items.get(agent_name, ()),
                key=lambda k: (0, int(k)) if k.isdecimal() else (1, k),
            )
        )
        units = tuple(experimenter_units.get(agent_name, ()))
        return (ids, units, bool(ids))

    raw_members_with_source: list[tuple[str, Mapping[str, Any], bool]] = []
    seen: set[tuple[str, str]] = set()
    auth_harnesses: set[str] = set()
    quota_notices: list[QuotaNoticeSnapshot] = []
    oauth_pools: list[OAuthPoolSummarySnapshot] = []
    if isinstance(raw_states, Mapping):
        if isinstance(raw_states.get("auth_required_harnesses"), list):
            for raw_h in raw_states["auth_required_harnesses"]:
                if isinstance(raw_h, str) and raw_h.strip():
                    auth_harnesses.add(raw_h.strip())
        if isinstance(raw_states.get("quota_notices"), list):
            for raw_qn in raw_states["quota_notices"]:
                if isinstance(raw_qn, Mapping) and raw_qn.get("harness"):
                    raw_models = raw_qn.get("models")
                    raw_fb = raw_qn.get("active_fallbacks")
                    quota_notices.append(
                        QuotaNoticeSnapshot(
                            harness=str(raw_qn["harness"]).strip(),
                            whole_harness=bool(raw_qn.get("whole_harness")),
                            models=(
                                tuple(str(m) for m in raw_models if m)
                                if isinstance(raw_models, list)
                                else ()
                            ),
                            reset_hint=(
                                str(raw_qn["reset_hint"]).strip()
                                if raw_qn.get("reset_hint")
                                else None
                            ),
                            active_fallbacks=(
                                tuple(str(f) for f in raw_fb if f)
                                if isinstance(raw_fb, list)
                                else ()
                            ),
                            reason=str(raw_qn.get("reason") or ""),
                        )
                    )
        raw_pools = raw_states.get("oauth_pools")
        pool_items: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(raw_pools, Mapping):
            for hk_raw, p_entry in sorted(raw_pools.items()):
                if isinstance(hk_raw, str) and isinstance(p_entry, Mapping):
                    pool_items.append((hk_raw, p_entry))
        elif isinstance(raw_pools, list):
            for p_entry in raw_pools:
                if isinstance(p_entry, Mapping) and isinstance(p_entry.get("harness"), str):
                    pool_items.append((str(p_entry["harness"]), p_entry))
        for hk_raw, p_entry in pool_items:
            enabled_profs: list[tuple[str, str]] = []
            if isinstance(raw_ep := p_entry.get("enabled_profiles"), list):
                for ep in raw_ep:
                    if isinstance(ep, Mapping) and ep.get("profile_id"):
                        pid_s = str(ep["profile_id"]).strip()
                        lbl_s = str(ep.get("label") or pid_s).strip()
                        enabled_profs.append((pid_s, lbl_s))
            raw_sb = p_entry.get("seat_bindings")
            sb_pairs = (
                tuple(
                    (str(k).strip().lower(), str(v).strip())
                    for k, v in sorted(raw_sb.items())
                    if str(k).strip() and str(v).strip()
                )
                if isinstance(raw_sb, Mapping)
                else ()
            )
            raw_as = p_entry.get("assignments")
            as_pairs = (
                tuple(
                    (str(k).strip().lower(), str(v).strip())
                    for k, v in sorted(raw_as.items())
                    if str(k).strip() and str(v).strip()
                )
                if isinstance(raw_as, Mapping)
                else ()
            )
            ep_count = (
                int(p_entry["enabled_count"])
                if isinstance(p_entry.get("enabled_count"), int)
                else len(enabled_profs)
            )
            tot_count = (
                int(p_entry["total_saved_count"])
                if isinstance(p_entry.get("total_saved_count"), int)
                else ep_count
            )
            healthy_c = (
                int(p_entry["healthy_count"])
                if isinstance(p_entry.get("healthy_count"), int)
                else ep_count
            )
            cooling_c = (
                int(p_entry["cooling_count"])
                if isinstance(p_entry.get("cooling_count"), int)
                else max(0, ep_count - healthy_c)
            )
            eta_raw = p_entry.get("earliest_reset_eta")
            family_snaps: list[OAuthPoolFamilySnapshot] = []
            if isinstance(raw_fps := p_entry.get("family_pools"), list):
                for fp_entry in raw_fps:
                    if isinstance(fp_entry, Mapping) and fp_entry.get("family"):
                        fp_en = (
                            int(fp_entry["enabled_count"])
                            if isinstance(fp_entry.get("enabled_count"), int)
                            else ep_count
                        )
                        fp_hl = (
                            int(fp_entry["healthy_count"])
                            if isinstance(fp_entry.get("healthy_count"), int)
                            else fp_en
                        )
                        fp_cl = (
                            int(fp_entry["cooling_count"])
                            if isinstance(fp_entry.get("cooling_count"), int)
                            else max(0, fp_en - fp_hl)
                        )
                        fp_eta = fp_entry.get("earliest_reset_eta")
                        family_snaps.append(
                            OAuthPoolFamilySnapshot(
                                family=str(fp_entry["family"]).strip(),
                                enabled_count=fp_en,
                                healthy_count=fp_hl,
                                cooling_count=fp_cl,
                                earliest_reset_eta=(
                                    str(fp_eta).strip()
                                    if isinstance(fp_eta, str) and fp_eta.strip()
                                    else None
                                ),
                            )
                        )
            oauth_pools.append(
                OAuthPoolSummarySnapshot(
                    harness=hk_raw.strip(),
                    restrict_profiles=bool(p_entry.get("restrict_profiles")),
                    enabled_count=ep_count,
                    total_saved_count=tot_count,
                    healthy_count=healthy_c,
                    cooling_count=cooling_c,
                    earliest_reset_eta=(
                        str(eta_raw).strip()
                        if isinstance(eta_raw, str) and eta_raw.strip()
                        else None
                    ),
                    enabled_profiles=tuple(enabled_profs),
                    assignments=as_pairs,
                    seat_bindings=sb_pairs,
                    family_pools=tuple(family_snaps),
                )
            )
        if isinstance(own_list := raw_states.get("members"), list):
            for raw_entry in own_list:
                if isinstance(raw_entry, Mapping):
                    raw_members_with_source.append(("", raw_entry, False))

    if companion_bundle is not None:
        for sub_name, raw_entry in companion_bundle.raw_members:
            if isinstance(raw_entry, Mapping):
                raw_members_with_source.append((sub_name, raw_entry, True))
    for extra_map in extra_state_maps:
        if isinstance(extra_map, Mapping):
            if isinstance(extra_map.get("auth_required_harnesses"), list):
                for raw_h in extra_map["auth_required_harnesses"]:
                    if isinstance(raw_h, str) and raw_h.strip():
                        auth_harnesses.add(raw_h.strip())
            if isinstance(extra_map.get("members"), list):
                for raw_entry in extra_map["members"]:
                    if isinstance(raw_entry, Mapping):
                        raw_members_with_source.append(("", raw_entry, True))

    any_live_raw_state = any(
        str(entry.get("state") or "ready") not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
        for sub_src, entry, _ in raw_members_with_source
        if not sub_src and entry.get("workgroup") and entry.get("agent")
    )
    all_raw_terminal = bool(raw_list) and all(
        str(entry.get("state") or "") in TERMINAL_PANE_STATES
        for entry in raw_list
        if isinstance(entry, Mapping) and entry.get("workgroup") and entry.get("agent")
    )
    unconsolidated: list[tuple[AgentMemberSnapshot, bool]] = []
    for sub_name, raw, from_sidecar in raw_members_with_source:
        wg = str(raw.get("workgroup") or "")
        ag = str(raw.get("agent") or "")
        role = str(raw.get("role") or "")
        if from_sidecar and (wg == "global" or role == "Coordinator" or (wg, ag) in seen):
            continue
        state = str(raw.get("state") or "ready")
        if (
            state == "auth_required"
            and isinstance(raw.get("harness"), str)
            and raw["harness"].strip()
        ):
            auth_harnesses.add(raw["harness"].strip())
        if not wg or not ag or not role or (wg, ag) in seen:
            continue
        if (
            not sub_name
            and state == "retired"
            and not all_raw_terminal
            and (wg, ag) in active_ckpt_pairs
            and (wg, ag) not in retired_ckpt_pairs
        ):
            state = "sleeping" if any_live_raw_state else "paused"
        elif (
            not sub_name
            and not any_live_raw_state
            and not all_raw_terminal
            and (wg, ag) in retired_ckpt_pairs
            and state != "failed"
        ):
            state = "retired"
        seen.add((wg, ag))
        stage, slot_item_id = slot_meta.get(ag, (None, None))
        exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
        step_name = str(raw["step"]) if raw.get("step") else None
        raw_ids = raw.get("item_ids")
        live_item_ids = (
            tuple(str(nid) for nid in raw_ids if nid is not None and str(nid))
            if isinstance(raw_ids, list)
            else ()
        )
        if wg == "experimenters" or units:
            member_item_ids = exp_item_ids or live_item_ids
        elif wg == "checkers":
            if state not in ("running", "queued") or step_name in (
                "check_reference_adoption",
                "check_knowledge",
            ):
                member_item_ids = ()
            elif live_item_ids:
                active_live_ids = tuple(
                    nid
                    for nid in live_item_ids
                    if (it := items_by_id.get(nid)) is None
                    or it.status not in ("retired", "rejected")
                )
                member_item_ids = active_live_ids
                live_checker_item_ids.update(active_live_ids)
            else:
                ck_match = checker_active_items.get(ag)
                member_item_ids = (ck_match[1],) if ck_match is not None else ()
                live_checker_item_ids.update(member_item_ids)
        else:
            step_low = (step_name or stage or "").strip().lower()
            is_prenode_author_step = bool(step_low and step_low not in _POST_NODE_STEPS)
            filtered_live_ids = (
                tuple(
                    nid
                    for nid in live_item_ids
                    if nid not in settled_item_ids or nid == observing_cid
                )
                if is_prenode_author_step
                else live_item_ids
            )
            raw_fallback_cid = slot_item_id or checkpoint_agent_items.get(ag)
            fallback_cid = (
                None
                if (
                    is_prenode_author_step
                    and raw_fallback_cid in settled_item_ids
                    and raw_fallback_cid != observing_cid
                )
                else raw_fallback_cid
            )
            member_item_ids = (
                filtered_live_ids
                or exp_item_ids
                or ((fallback_cid,) if fallback_cid is not None else ())
            )
            if slot_item_id is not None and member_item_ids and slot_item_id not in member_item_ids:
                stage = step_name if step_name in ("await_experiment", "blind_check") else None
            if stage is None and state == "waiting" and member_item_ids:
                lead_id = member_item_ids[0]
                lead_item = items_by_id.get(lead_id)
                if lead_id in live_checker_item_ids or (
                    lead_item is not None and lead_item.status == "pending_confirmation"
                ):
                    stage = "blind_check"
                elif lead_id in queued_ids or (
                    lead_item is not None
                    and lead_item.status in ("queued_for_experiment", "experimenting")
                ):
                    stage = "await_experiment"

        is_resource_pool = wg == "experimenters" or bool(units)
        if state == "ready" and wg != "global" and role != "Coordinator" and step_name:
            state = "running"
        raw_tc = raw.get("tool_calls")
        has_recorded_tc = isinstance(raw_tc, int) and not isinstance(raw_tc, bool)
        member_tool_calls = (
            max(0, int(raw_tc)) if has_recorded_tc else max(0, int(fallback_steps.get((wg, ag), 0)))
        )
        if member_tool_calls == 0 and (wg, ag) in fallback_steps:
            member_tool_calls = max(0, int(fallback_steps[wg, ag]))
        raw_turn_start = raw.get("turn_started_at_seconds")
        turn_started = (
            float(raw_turn_start)
            if (
                isinstance(raw_turn_start, int | float)
                and not isinstance(raw_turn_start, bool)
                and float(raw_turn_start) >= 0.0
            )
            else None
        )
        raw_specialty = raw.get("specialty")
        specialty = raw_specialty.strip() or None if isinstance(raw_specialty, str) else None
        unconsolidated.append(
            (
                AgentMemberSnapshot(
                    workgroup=wg,
                    agent=ag,
                    role=role,
                    state=state,
                    step=step_name,
                    turn_started_at_seconds=turn_started,
                    model=str(raw["model"]) if raw.get("model") else None,
                    effort=str(raw["effort"]) if raw.get("effort") else None,
                    specialty=specialty,
                    item_ids=member_item_ids,
                    slot_stage=stage,
                    leased_units=units if is_resource_pool else (),
                    monitoring_gpu=monitoring_gpu if is_resource_pool else False,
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
                    tool_calls=member_tool_calls,
                    compaction_events=(
                        max(0, int(raw["compaction_events"]))
                        if isinstance(raw.get("compaction_events"), int)
                        else 0
                    ),
                    rotation_recommended=bool(raw.get("rotation_recommended")),
                    account_profile=(
                        str(raw["account_profile"]).strip()
                        if isinstance(raw.get("account_profile"), str)
                        and str(raw["account_profile"]).strip()
                        else None
                    ),
                    account_label=(
                        str(raw["account_label"]).strip()
                        if isinstance(raw.get("account_label"), str)
                        and str(raw["account_label"]).strip()
                        else None
                    ),
                    subworkflow_name=sub_name,
                ),
                True,
            )
        )

    if saved_members:
        has_live_member = any(
            existing.state not in (PAUSED_PANE_STATES | TERMINAL_PANE_STATES)
            for existing, _ in unconsolidated
        )
        live_default = "sleeping" if has_live_member else None
        wg_uniform_models: dict[str, tuple[str | None, str | None]] = {}
        by_wg_models: dict[str, set[tuple[str | None, str | None]]] = {}
        for existing, _ in unconsolidated:
            if existing.model:
                by_wg_models.setdefault(existing.workgroup, set()).add(
                    (existing.model, existing.effort)
                )
        for wg_key, pairs in by_wg_models.items():
            if len(pairs) == 1:
                wg_uniform_models[wg_key] = next(iter(pairs))
        for (wg, ag), (role, fallback_state) in saved_members.items():
            if (wg, ag) in seen:
                continue
            stage, slot_item_id = slot_meta.get(ag, (None, None))
            exp_item_ids, units, monitoring_gpu = resolve_exp_leases(ag)
            fallback_cid = slot_item_id or checkpoint_agent_items.get(ag)
            saved_item_ids = exp_item_ids or ((fallback_cid,) if fallback_cid is not None else ())
            is_resource_pool = wg == "experimenters" or bool(units)
            inherited_model, inherited_effort = wg_uniform_models.get(wg, (None, None))
            live_member_state = (
                (
                    "waiting"
                    if (
                        bool(exp_item_ids)
                        or (
                            slot_item_id is not None
                            and stage in ("await_experiment", "blind_check", "await_closeout")
                        )
                    )
                    else "sleeping"
                )
                if live_default is not None
                else fallback_state
            )
            resolved_saved_acct = _resolve_saved_member_account(wg, ag, oauth_pools)
            unconsolidated.append(
                (
                    AgentMemberSnapshot(
                        workgroup=wg,
                        agent=ag,
                        role=role,
                        state=live_member_state,
                        model=inherited_model,
                        effort=inherited_effort,
                        item_ids=saved_item_ids,
                        slot_stage=stage,
                        leased_units=units if is_resource_pool else (),
                        monitoring_gpu=monitoring_gpu if is_resource_pool else False,
                        tool_calls=max(0, int(fallback_steps.get((wg, ag), 0))),
                        account_profile=(
                            resolved_saved_acct[0] if resolved_saved_acct is not None else None
                        ),
                        account_label=(
                            resolved_saved_acct[1] if resolved_saved_acct is not None else None
                        ),
                    ),
                    False,
                )
            )

    auto_item_ids, auto_units, auto_monitoring = resolve_exp_leases(AUTO_EVAL_AGENT_NAME)
    auto_interrupted = tuple(interrupted_by_experimenter.get(AUTO_EVAL_AGENT_NAME, ()))
    auto_measured = measured_by_experimenter.get(AUTO_EVAL_AGENT_NAME, 0)
    if ("experimenters", AUTO_EVAL_AGENT_NAME) not in seen and (
        deterministic_contract_active
        or bool(auto_item_ids)
        or bool(auto_units)
        or bool(auto_interrupted)
        or auto_measured > 0
    ):
        seen.add(("experimenters", AUTO_EVAL_AGENT_NAME))
        has_live_members = any(
            is_live and existing.state not in ("paused", "retired", "completed")
            for existing, is_live in unconsolidated
        )
        auto_interrupted_set = set(auto_interrupted)
        auto_running_ids = tuple(eid for eid in auto_item_ids if eid not in auto_interrupted_set)
        if not has_live_members and not isinstance(raw_states, Mapping):
            auto_state = "paused"
            auto_step: str | None = "cleanup_unconfirmed" if auto_interrupted else None
        elif auto_running_ids:
            auto_state = "running" if has_live_members else "paused"
            auto_step = "run_experiment"
        elif auto_interrupted:
            auto_state = "waiting" if has_live_members else "paused"
            auto_step = "cleanup_unconfirmed"
        elif deterministic_fault_reason:
            auto_state = "paused"
            auto_step = None
        else:
            auto_state = "sleeping" if has_live_members else "paused"
            auto_step = None
        unconsolidated.append(
            (
                AgentMemberSnapshot(
                    workgroup="experimenters",
                    agent=AUTO_EVAL_AGENT_NAME,
                    role="Experimenter",
                    state=auto_state,
                    step=auto_step,
                    item_ids=auto_item_ids,
                    leased_units=auto_units,
                    monitoring_gpu=auto_monitoring or bool(auto_units),
                ),
                has_live_members,
            )
        )

    members, seat_alias_map, consolidated_reports = _consolidate_logical_seats(
        unconsolidated,
        items_by_id=items_by_id,
        select_direction_anchors=select_direction_anchors,
        authored_deliveries_by_agent=authored_deliveries_by_agent,
        measured_by_experimenter=measured_by_experimenter,
        reviewed_by_checker=reviewed_by_checker,
        reports_by_agent=reports_by_agent,
        watchdog_review_count=watchdog_review_count,
        companion_notes=companion_notes,
        companion_wg_deliveries=companion_wg_deliveries,
    )

    normalized_authors = {
        eid: seat_alias_map.get(author, author) for eid, author in experiment_authors.items()
    }

    if not authored_workgroups and not context_cards:
        if isinstance(raw_checkpoint, Mapping):
            if "explorer_pool_slots" in raw_checkpoint:
                authored_workgroups.append("explorers")
            if raw_checkpoint.get("supervisor_name"):
                authored_workgroups.append("supervisors")
            if raw_checkpoint.get("maintainer_name"):
                authored_workgroups.append("maintainers")
        if not authored_workgroups:
            ctrl_set = set(control_pools)
            for candidate_wg in ("explorers", "supervisors", "maintainers"):
                if candidate_wg not in ctrl_set and any(
                    m.workgroup == candidate_wg for m in members
                ):
                    authored_workgroups.append(candidate_wg)

    for m in members:
        if (
            m.state not in ("running", "queued")
            and (m.slot_stage == "await_experiment" or m.step == "await_experiment")
            and (
                for_await_ids := [
                    cid
                    for cid in m.item_ids
                    if cid in exploring_without_eval_ids and cid not in queued_ids
                ]
            )
        ):
            queued_ids.extend(for_await_ids)

    if "checkers" in pool_queues:
        active_checker_tokens = {
            f"#{cid.lstrip('#')}"
            for m in members
            if (m.workgroup == "checkers" or m.role == "Checker") and m.state == "running"
            for cid in m.item_ids
            if cid
        }
        if active_checker_tokens:
            remaining_chk = [t for t in pool_queues["checkers"] if t not in active_checker_tokens]
            if remaining_chk:
                pool_queues["checkers"] = remaining_chk
            else:
                pool_queues.pop("checkers", None)

    if (
        any(m.workgroup == "explorers" for m in members)
        and any(m.workgroup == "checkers" for m in members)
        and ("explorers", "checkers") not in active_links
    ):
        active_links.append(("explorers", "checkers"))

    if resolved_explorer_slots is not None and isinstance(resolved_explorer_slots[1], int):
        active_explorers = {
            m.agent for m in members if m.workgroup == "explorers" and m.state != "retired"
        }
        pending_slots = max(0, resolved_explorer_slots[1] - len(active_explorers))

    return AgentTeamSnapshot(
        members=tuple(members),
        pending_explorer_slots=pending_slots,
        explorer_slots=resolved_explorer_slots,
        queued_experiment_ids=tuple(queued_ids),
        pending_conclusion_ids=tuple(pending_conclusion_ids),
        experiment_authors=tuple(normalized_authors.items()),
        watchdog_review_count=watchdog_review_count,
        reports_by_agent=tuple(consolidated_reports.items()),
        control_pools=tuple(control_pools),
        pool_queues=tuple((wg, tuple(qs)) for wg, qs in pool_queues.items() if qs),
        active_links=tuple(active_links),
        auth_required_harnesses=tuple(sorted(auth_harnesses)),
        quota_notices=tuple(quota_notices),
        context_cards=tuple(context_cards),
        oauth_pools=tuple(oauth_pools),
        authored_workgroups=tuple(authored_workgroups),
        observing_candidate_id=observing_cid,
        pending_closeout_candidate_id=closeout_cid,
    )


def _consolidate_logical_seats(
    entries: Sequence[tuple[AgentMemberSnapshot, bool]],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    select_direction_anchors: Mapping[str, str],
    authored_deliveries_by_agent: Mapping[str, int],
    measured_by_experimenter: Mapping[str, int],
    reviewed_by_checker: Mapping[str, int],
    reports_by_agent: Mapping[str, int],
    watchdog_review_count: int,
    companion_notes: Mapping[str, str],
    companion_wg_deliveries: Mapping[str, int],
) -> tuple[list[AgentMemberSnapshot], dict[str, str], dict[str, int]]:
    """Fold shift lineages (`explorer-1..explorer-1-7`, `coordinator..coordinator-2`) into 1 card/seat."""
    if not entries:
        return ([], {}, dict(reports_by_agent))

    parsed_by_idx: list[tuple[str, int, int]] = [
        parse_member_seat_and_generation(member.agent) for member, _ in entries
    ]
    has_seat_zero: set[tuple[str, str]] = set()
    has_seat_one: set[tuple[str, str]] = set()
    for (member, _), (prefix, seat, _) in zip(entries, parsed_by_idx, strict=True):
        if seat == 0:
            has_seat_zero.add((member.workgroup, prefix))
        elif seat == 1:
            has_seat_one.add((member.workgroup, prefix))

    buckets: dict[tuple[str, str, int], list[tuple[AgentMemberSnapshot, bool, int]]] = {}
    for (member, is_live_rec), (prefix, seat, gen) in zip(entries, parsed_by_idx, strict=True):
        key_pair = (member.workgroup, prefix)
        if seat >= 2 and gen == 1 and key_pair in has_seat_zero and key_pair not in has_seat_one:
            logical_seat, effective_gen = 0, seat
        else:
            logical_seat, effective_gen = seat, gen
        buckets.setdefault((member.workgroup, prefix, logical_seat), []).append(
            (member, is_live_rec, effective_gen)
        )

    wg_has_non_retired: dict[str, bool] = {}
    for (wg, _, _), group in buckets.items():
        if any(m.state != "retired" for m, _, _ in group):
            wg_has_non_retired[wg] = True

    consolidated: list[AgentMemberSnapshot] = []
    alias_map: dict[str, str] = {}
    consolidated_reports = dict(reports_by_agent)
    wg_seat_counts: dict[str, int] = defaultdict(int)
    for wg, _, _ in buckets:
        wg_seat_counts[wg] += 1

    for (wg, _, _), group in buckets.items():
        if wg_has_non_retired.get(wg, False) and all(m.state == "retired" for m, _, _ in group):
            continue
        incumbent, _, _ = max(
            group,
            key=lambda triple: (
                triple[0].state != "retired",
                triple[1],
                triple[2],
                bool(triple[0].item_ids),
            ),
        )
        ordered_shifts = [
            triple[0].agent for triple in sorted(group, key=lambda t: (t[2], t[0].agent))
        ]
        distinct_agents = list(dict.fromkeys(ordered_shifts))
        max_gen = max(
            max(triple[2] for triple in group),
            len(distinct_agents),
        )
        prior_agents = tuple(ag for ag in distinct_agents if ag != incumbent.agent)
        for ag in distinct_agents:
            alias_map[ag] = incumbent.agent

        all_shift_names = (incumbent.agent, *prior_agents)
        seat_reports = sum(reports_by_agent.get(ag, 0) for ag in all_shift_names)
        if wg == "watchdogs" and seat_reports == 0 and wg_seat_counts[wg] == 1:
            seat_reports = max(watchdog_review_count, companion_wg_deliveries.get("watchdogs", 0))
        if seat_reports > 0:
            consolidated_reports[incumbent.agent] = seat_reports

        if wg == "watchdogs":
            delivered = seat_reports
        elif wg == "checkers":
            delivered = sum(reviewed_by_checker.get(ag, 0) for ag in all_shift_names)
        elif wg == "experimenters":
            delivered = sum(measured_by_experimenter.get(ag, 0) for ag in all_shift_names)
        elif wg == "knowledge":
            delivered = companion_wg_deliveries.get("knowledge", 0)
        else:
            delivered = sum(authored_deliveries_by_agent.get(ag, 0) for ag in all_shift_names)

        parent_anchors: tuple[str, ...] = ()
        if incumbent.item_id and (active_item := items_by_id.get(incumbent.item_id)) is not None:
            parent_anchors = tuple(
                dict.fromkeys(pid for pid in active_item.parent_exploration_ids if pid)
            )
        elif anchor_pid := select_direction_anchors.get(incumbent.agent):
            parent_anchors = (anchor_pid,)

        inherited_model = incumbent.model or next(
            (m.model for m, _, _ in reversed(group) if m.model),
            None,
        )
        inherited_effort = incumbent.effort or next(
            (m.effort for m, _, _ in reversed(group) if m.effort),
            None,
        )
        inherited_acct_profile = incumbent.account_profile or next(
            (m.account_profile for m, _, _ in reversed(group) if m.account_profile),
            None,
        )
        inherited_acct_label = incumbent.account_label or next(
            (m.account_label for m, _, _ in reversed(group) if m.account_label),
            None,
        )
        steps_by_shift: dict[str, int] = {}
        for m, _, _ in group:
            steps_by_shift[m.agent] = max(
                steps_by_shift.get(m.agent, 0),
                max(0, int(m.tool_calls)),
            )
        accumulated_steps = sum(steps_by_shift.values())
        consolidated.append(
            replace(
                incumbent,
                model=inherited_model,
                effort=inherited_effort,
                account_profile=inherited_acct_profile,
                account_label=inherited_acct_label,
                tool_calls=accumulated_steps,
                generation=max_gen,
                prior_agents=prior_agents,
                delivered_count=delivered,
                parent_anchor_ids=parent_anchors,
                oversight_note=companion_notes.get(wg, ""),
            )
        )

    return (consolidated, alias_map, consolidated_reports)


def _resolve_saved_member_account(
    workgroup: str,
    agent: str,
    oauth_pools: Sequence[OAuthPoolSummarySnapshot],
) -> tuple[str, str] | None:
    """Resolve `(profile_id, label)` for a checkpointed member from `oauth_pools` when available."""
    if not oauth_pools:
        return None
    clean_group, clean_agent, base_agent, base_full_seat = normalize_member_base_seat(
        workgroup, agent
    )
    for pool in oauth_pools:
        labels = dict(pool.enabled_profiles)
        bindings = dict(pool.seat_bindings)
        for key in (
            f"{clean_group}/{clean_agent}" if clean_group else clean_agent,
            base_full_seat,
            clean_agent,
            base_agent,
        ):
            if key and (pid := bindings.get(key)):
                return (pid, labels.get(pid, pid))
        if assigned := match_seat_assignment(
            dict(pool.assignments),
            clean_group=clean_group,
            clean_agent=clean_agent,
            base_agent=base_agent,
            base_full_seat=base_full_seat,
        ):
            return (assigned, labels.get(assigned, assigned))
    return None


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
                        _member_number_key(member.agent),
                    )
        # Tier 1: `#ID` queued for immediate downstream column (`col 1`).
        for eid in m_ids:
            if eid in queue_rank_by_col[1]:
                return (
                    1,
                    1,
                    queue_rank_by_col[1][eid],
                    -_numeric_id(eid),
                    _member_number_key(member.agent),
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


def count_working_members(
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
        if effective_member_state(m.state, live=live, completed=completed)
        in ("running", "queued", "waiting")
        or (m.monitoring_gpu and bool(m.item_ids))
    )


def effective_member_state(raw_state: str, *, live: bool, completed: bool) -> str:
    """Resolve member state across live, paused (preserving quota/auth & retired slots), and completed runs."""
    return raw_state if live else resolve_inactive_member_state(raw_state, completed=completed)


def humanize_custom_step(step: str, item_tag: str) -> str:
    """Format an arbitrary custom workflow step identifier (`synthesize_code` -> `Synthesize code…`)."""
    words = step.strip().replace("-", "_").split("_")
    cleaned = " ".join(w for w in words if w).capitalize() or "Running"
    return f"{cleaned} {item_tag}…" if item_tag else f"{cleaned}…"


def _infer_order_workgroup(
    order: Mapping[str, Any],
    saved_members: Mapping[tuple[str, str], tuple[str, str]],
) -> str | None:
    """Infer which workgroup owns a checkpointed `*_orders` entry without hardcoded role names."""
    for field_key in order:
        if field_key.startswith("assigned_"):
            role_stem = field_key.removeprefix("assigned_")
            if role_stem:
                return "knowledge" if role_stem == "knowledge" else f"{role_stem}s"
    non_global = [wg for wg, _ in saved_members if wg not in ("global", "supervisors", "watchdogs")]
    return non_global[0] if non_global else None


def _member_number_key(name: str) -> tuple[int, int, str]:
    """Sort `explorer-9`, `explorer-9-2`, `explorer-10` by `(seat, generation, prefix)`."""
    prefix, seat, generation = parse_member_seat_and_generation(name)
    return (seat, generation, prefix)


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


# -------------------------------------------------------------------------
# Single-owner node status, waiting-subphase, and provisional card projection
# -------------------------------------------------------------------------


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
        m.state == "running" and (m.step or "") not in _PASSIVE_MEMBER_STEPS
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
        glyph = STATUS_GLYPHS.get("experimenting", "●")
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
        glyph = STATUS_GLYPHS.get("queued_for_experiment", "◷")
    else:
        color = resolve_node_display_color(
            item,
            status,
            baselines=baselines,
            items_by_id=items_by_id,
        )
        glyph = STATUS_GLYPHS.get(status, "◦")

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


def _default_prenode_step(workgroup: str, *, has_items: bool) -> str:
    """Return the workflow-appropriate fallback pre-node step name for `workgroup`."""
    if workgroup == "supervisors":
        return "bootstrap_baseline" if not has_items else "diagnose_inner"
    if workgroup == "maintainers":
        return "scope_and_design"
    return "prepare_baseline" if not has_items else "select_direction"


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
        if item.branch_stop_reason or item.status in _SETTLED_ITEM_STATUSES:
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
        if step_low in _POST_NODE_STEPS:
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
                (wg_rank, _member_number_key(member.agent)),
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
        if item.status in _SETTLED_ITEM_STATUSES and vis.subphase is None:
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
