# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only Agent Team snapshot, pool column partitioning, and wire-bus routing model."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forersi.agent_runtimes.base_runtime import (
    PAUSED_PANE_STATES,
    TERMINAL_PANE_STATES,
    resolve_inactive_member_state,
)
from forersi.agent_runtimes.usage_store import (
    infer_role_name,
    parse_member_seat_and_generation,
    split_member_reference,
)

from .canvas_view import LINE_DOWN, LINE_LEFT, LINE_RIGHT, LINE_UP
from .node_timing import SessionPhaseTimingContext, is_co_lease_standby_node

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "PAUSED_PANE_STATES",
    "TERMINAL_PANE_STATES",
    "AgentMemberSnapshot",
    "AgentTeamSnapshot",
    "QuotaNoticeSnapshot",
    "build_agent_team_snapshot",
    "count_working_members",
    "effective_member_state",
    "humanize_custom_step",
    "infer_order_workgroup",
    "layout_pool_columns",
    "member_number_key",
    "partition_team_workgroups",
    "route_bus_wire",
]

REPORT_STEM_RE = re.compile(r"^(.+)-review-\d+\.md$")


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
class AgentTeamSnapshot:
    """Workflow-neutral team topology snapshot combining `agent_states.json`, checkpoint, and pool."""

    members: tuple[AgentMemberSnapshot, ...] = ()
    pending_explorer_slots: int = 0
    explorer_slots: tuple[int, int | str] | None = None
    queued_experiment_ids: tuple[str, ...] = ()
    pending_conclusion_ids: tuple[str, ...] = ()
    experiment_authors: tuple[tuple[str, str], ...] = ()
    authored_workgroups: tuple[str, ...] = ()
    watchdog_review_count: int = 0
    reports_by_agent: tuple[tuple[str, int], ...] = ()
    control_pools: tuple[str, ...] = ()
    pool_queues: tuple[tuple[str, tuple[str, ...]], ...] = ()
    active_links: tuple[tuple[str, str], ...] = ()
    auth_required_harnesses: tuple[str, ...] = ()
    quota_notices: tuple[QuotaNoticeSnapshot, ...] = ()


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
) -> AgentTeamSnapshot:
    """Merge live `agent_states.json`, `checkpoint.json`, reports, and pool items generically."""
    standby_ids = (
        {
            it.exploration_id
            for it in items
            if it.exploration_id and is_co_lease_standby_node(it, phase_timing_context)
        }
        if phase_timing_context is not None
        else set()
    )
    slot_meta: dict[str, tuple[str | None, str | None]] = {}
    experimenter_items: dict[str, list[str]] = {}
    experimenter_units: dict[str, list[str]] = {}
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

    if isinstance(raw_states, Mapping):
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
        if isinstance(raw_links := raw_states.get("active_links"), list):
            for link in raw_links:
                if isinstance(link, Mapping):
                    src = str(link.get("from_workgroup") or "").strip()
                    dst = str(link.get("to_workgroup") or "").strip()
                    if src and dst and (src, dst) not in active_links:
                        active_links.append((src, dst))

    observing_cid: str | None = None
    if isinstance(raw_checkpoint, Mapping):
        if obs_raw := raw_checkpoint.get("observing_candidate_id"):
            observing_cid = str(obs_raw)
        for ck_key, ck_val in raw_checkpoint.items():
            if ck_key.endswith("_name") and isinstance(ck_val, str) and ck_val.strip():
                role_stem = ck_key.removesuffix("_name")
                wg_hint, bare_ag = split_member_reference(ck_val)
                ag_name = bare_ag or ck_val.strip()
                wg_name = wg_hint or (
                    "global"
                    if role_stem == "coordinator"
                    else ("knowledge" if role_stem == "knowledge" else f"{role_stem}s")
                )
                role_title = infer_role_name(role_stem, {})
                saved_members[wg_name, ag_name] = (role_title, "paused")
                if observing_cid and role_stem == "supervisor":
                    checkpoint_agent_items.setdefault(ag_name, observing_cid)
            elif ck_key.endswith("_pool_agents"):
                role_stem = ck_key.removesuffix("_pool_agents")
                wg_name = "knowledge" if role_stem == "knowledge" else f"{role_stem}s"
                role_title = infer_role_name(role_stem, {})
                names = (
                    list(ck_val.keys())
                    if isinstance(ck_val, Mapping)
                    else (ck_val if isinstance(ck_val, list) else [])
                )
                for raw_ag in names:
                    if raw_ag and str(raw_ag).strip():
                        saved_members[wg_name, str(raw_ag).strip()] = (role_title, "paused")
            elif ck_key.endswith("_orders") and isinstance(ck_val, list):
                for order in ck_val:
                    if not isinstance(order, Mapping):
                        continue
                    oid = str(order.get("order_id") or "").strip()
                    ostatus = str(order.get("status") or "")
                    target_wg = infer_order_workgroup(order, saved_members)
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
                slot_meta[ex] = (stage, item_id)
                if not is_dormant_entry or item_id is not None:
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
        if isinstance(runs := raw_checkpoint.get("interrupted_runs"), Mapping):
            for item_id_key, run_val in runs.items():
                if not isinstance(run_val, Mapping):
                    continue
                owner = str(run_val.get("owner") or "")
                agent_name = owner.rpartition("/")[2] or owner
                if not agent_name:
                    continue
                eid_str = str(item_id_key)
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
    experiment_authors: dict[str, str] = {}
    authored_workgroups: list[str] = []
    checker_active_items: dict[str, tuple[int, str]] = {}
    for item in items:
        eid = item.exploration_id
        if eid is None:
            continue
        if item.workgroup_name and item.workgroup_name not in authored_workgroups:
            authored_workgroups.append(item.workgroup_name)
        _, bare_explorer = split_member_reference(item.explorer_name)
        _, bare_experimenter = split_member_reference(item.experimenter_name)
        _, bare_checker = split_member_reference(item.checker_name)
        if bare_explorer:
            experiment_authors[eid] = bare_explorer
        if item.status == "queued_for_experiment" or eid in standby_ids:
            queued_ids.append(eid)
            if (
                eid == "0"
                and bare_explorer
                and slot_meta.get(bare_explorer, (None, None))[1] is None
            ):
                slot_meta[bare_explorer] = ("await_experiment", eid)
        elif item.status == "experimenting":
            if bare_experimenter:
                id_bucket = experimenter_items.setdefault(bare_experimenter, [])
                if eid not in id_bucket:
                    id_bucket.append(eid)
            if (
                eid == "0"
                and bare_explorer
                and slot_meta.get(bare_explorer, (None, None))[1] is None
            ):
                slot_meta[bare_explorer] = ("await_experiment", eid)
        elif bare_checker and item.status in ("exploring", "mature"):
            cand = (int(eid) if eid.isdecimal() else -1, eid)
            prior = checker_active_items.get(bare_checker)
            if prior is None or cand > prior:
                checker_active_items[bare_checker] = cand

    reports_by_agent: dict[str, int] = {}
    for fname in report_names:
        if match := REPORT_STEM_RE.match(fname):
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

    members: list[AgentMemberSnapshot] = []
    seen: set[tuple[str, str]] = set()
    auth_harnesses: set[str] = set()
    quota_notices: list[QuotaNoticeSnapshot] = []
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
        if (
            state == "auth_required"
            and isinstance(raw.get("harness"), str)
            and raw["harness"].strip()
        ):
            auth_harnesses.add(raw["harness"].strip())
        if not wg or not ag or not role:
            continue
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
            if state not in ("running", "queued") or step_name == "check_reference_adoption":
                member_item_ids = ()
            elif live_item_ids:
                member_item_ids = live_item_ids
            else:
                ck_match = checker_active_items.get(ag)
                member_item_ids = (ck_match[1],) if ck_match is not None else ()
        else:
            fallback_cid = slot_item_id or checkpoint_agent_items.get(ag)
            member_item_ids = (
                live_item_ids
                or exp_item_ids
                or ((fallback_cid,) if fallback_cid is not None else ())
            )
        is_resource_pool = wg == "experimenters" or bool(units)
        if state == "ready" and wg != "global" and role != "Coordinator" and step_name:
            state = "running"
        raw_tc = raw.get("tool_calls")
        has_recorded_tc = isinstance(raw_tc, int) and not isinstance(raw_tc, bool)
        member_tool_calls = (
            max(0, int(raw_tc)) if has_recorded_tc else max(0, int(fallback_steps.get((wg, ag), 0)))
        )
        if member_tool_calls == 0 and (wg, ag) in fallback_steps:
            member_tool_calls = max(0, int(fallback_steps[(wg, ag)]))
        members.append(
            AgentMemberSnapshot(
                workgroup=wg,
                agent=ag,
                role=role,
                state=state,
                step=step_name,
                model=str(raw["model"]) if raw.get("model") else None,
                effort=str(raw["effort"]) if raw.get("effort") else None,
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
                    int(raw["max_subagents"]) if isinstance(raw.get("max_subagents"), int) else None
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
            )
        )

    if saved_members:
        live_default = "sleeping" if members else None
        wg_uniform_models: dict[str, tuple[str | None, str | None]] = {}
        by_wg_models: dict[str, set[tuple[str | None, str | None]]] = {}
        for existing in members:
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
                            and stage in ("await_experiment", "blind_check")
                        )
                    )
                    else "sleeping"
                )
                if live_default is not None
                else fallback_state
            )
            members.append(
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
                )
            )

    if explorer_slots is not None and isinstance(explorer_slots[1], int):
        active_explorers = {
            m.agent for m in members if m.workgroup == "explorers" and m.state != "retired"
        }
        pending_slots = max(0, explorer_slots[1] - len(active_explorers))

    return AgentTeamSnapshot(
        members=tuple(members),
        pending_explorer_slots=pending_slots,
        explorer_slots=explorer_slots,
        queued_experiment_ids=tuple(queued_ids),
        pending_conclusion_ids=tuple(pending_conclusion_ids),
        experiment_authors=tuple(experiment_authors.items()),
        authored_workgroups=tuple(authored_workgroups),
        watchdog_review_count=watchdog_review_count,
        reports_by_agent=tuple(reports_by_agent.items()),
        control_pools=tuple(control_pools),
        pool_queues=tuple((wg, tuple(qs)) for wg, qs in pool_queues.items() if qs),
        active_links=tuple(active_links),
        auth_required_harnesses=tuple(sorted(auth_harnesses)),
        quota_notices=tuple(quota_notices),
    )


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
    """Partition workgroups into Column 0 control sub-pools and `1..M` horizontal stage columns."""
    if not non_global_groups:
        return [], []

    default_ctrl = control_pools | (
        {"watchdogs", "checkers", "knowledge"} if len(non_global_groups) >= 3 else set()
    )
    aux_groups = [(wg, ms) for wg, ms in non_global_groups if wg in default_ctrl]
    stage_raw = [(wg, ms) for wg, ms in non_global_groups if wg not in default_ctrl]
    if not stage_raw:
        return [], list(non_global_groups)

    by_name = dict(stage_raw)
    ordered_names: list[str] = []
    if "explorers" in by_name:
        ordered_names.append("explorers")
    for src, dst in active_links:
        if src in by_name and src not in ordered_names:
            ordered_names.append(src)
        if dst in by_name and dst not in ordered_names:
            ordered_names.append(dst)
    for wg, _ in stage_raw:
        if wg != "experimenters" and wg not in ordered_names:
            ordered_names.append(wg)
    if "experimenters" in by_name and "experimenters" not in ordered_names:
        ordered_names.append("experimenters")

    return aux_groups, [(wg, by_name[wg]) for wg in ordered_names]


def count_working_members(
    members: Sequence[AgentMemberSnapshot],
    *,
    live: bool,
    completed: bool,
) -> int:
    """Count actively running or queued members in `members`."""
    if not live:
        return 0
    return sum(
        1
        for m in members
        if effective_member_state(m.state, live=live, completed=completed) in ("running", "queued")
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


def infer_order_workgroup(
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


def member_number_key(name: str) -> tuple[int, int, str]:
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
    """Route a crossing-aware orthogonal connector across the Column 1 -> Column 2 bus."""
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
