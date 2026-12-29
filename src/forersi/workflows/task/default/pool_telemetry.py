# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure read-only pool projections, pace telemetry, and comparison catalog summaries for `TaskDefaultWorkflow`.

Every function in this module is strictly read-only (zero SQLite writes, zero checkpoint mutations,
zero sidecar wakeups) and computes derived projections consumed by:
  - `Work progress` TUI (`team_graph_metadata`, sidebar wait targets, saved member seat projections)
  - Role Jinja2 prompt contexts (`pace_telemetry` with physical-unit deduplication, `comparison_catalog_summary`)
  - `monitoring/member_snapshot.py` & `monitoring/sidebar_panes.py` (`resolve_saved_member_agent_config`)
"""

from __future__ import annotations

import math
import sqlite3
from contextlib import suppress
from typing import TYPE_CHECKING

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import AgentConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.metrics import evaluate_landmark_gaps
from forersi.workflow_runtimes.exploration_pool import canonical_valid_conditions
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks
from forersi.workflow_runtimes.handoffs.roster import MAX_ON_DEMAND_PARALLEL_CHECKERS
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.team_queueing import (
    TeamQueueingSnapshot,
    collect_team_queueing_snapshot,
)
from forersi.workflow_runtimes.types import AgentState

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EXPLORERS_WORKGROUP_NAME
from .deterministic_scheduler import is_deterministic_lease
from .lease_teardown import is_pid_alive
from .state_machine import ExperimenterStep, ExplorerSlot, ExplorerStep

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "build_comparison_catalog_summary",
    "build_pace_telemetry",
    "build_team_graph_metadata",
    "evaluate_team_ratio_imbalance",
    "iter_active_saved_member_specs",
    "resolve_saved_member_agent_config",
    "resolve_sidebar_wait_target",
]

_EXPLORER_ROLE_NAME = "Explorer"
_EXPERIMENTER_ROLE_NAME = "Experimenter"


def iter_active_saved_member_specs(
    workflow: TaskDefaultWorkflow,
) -> list[tuple[str, str, str, str, str | None, tuple[str, ...]]]:
    """Collect `(workgroup, agent_name, role_name, live_state, step, item_ids)` across active slots."""
    specs: list[tuple[str, str, str, str, str | None, tuple[str, ...]]] = []
    seen: set[tuple[str, str]] = set()
    desired_exp_slots = (
        workflow.explorers.desired_active_slots() if workflow.task.current_task is not None else 0
    )

    def add_explorer_spec(
        explorer_name: str,
        step_val: str | None,
        is_waiting: bool,
        active_id: str | None,
    ) -> None:
        pair = (EXPLORERS_WORKGROUP_NAME, explorer_name)
        if not explorer_name or pair in seen:
            return
        seen.add(pair)
        specs.append(
            (
                EXPLORERS_WORKGROUP_NAME,
                explorer_name,
                _EXPLORER_ROLE_NAME,
                "waiting" if is_waiting else "sleeping",
                step_val if is_waiting else None,
                (active_id,) if active_id else (),
            )
        )

    if workflow.explorers.slots:
        for slot in tuple(workflow.explorers.slots):
            if slot.agent is not None:
                if slot.agent.state in (AgentState.RETIRED, AgentState.FAILED):
                    continue
                explorer_name = slot.agent.agent_name
            else:
                if not (
                    bool(slot.saved_agent_name)
                    or slot.active_item_id is not None
                    or slot.slot_index < desired_exp_slots
                    or workflow.explorers.primary_study_owner_slot == slot.slot_index
                    or workflow.explorers.baseline_claim_owner_slot == slot.slot_index
                ):
                    continue
                explorer_name = workflow.explorers.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                )
            add_explorer_spec(
                explorer_name,
                str(slot.state),
                slot.is_waiting_externally,
                slot.active_item_id,
            )
    else:
        saved_slots = list(workflow.checkpoint.explorer_pool_slots)
        for idx, saved in enumerate(saved_slots):
            if saved.dormant and saved.item_id is None and idx >= desired_exp_slots:
                continue
            add_explorer_spec(
                workflow.explorers.resolve_slot_seat_name(idx, saved.explorer_name),
                saved.step_state,
                ExplorerSlot.is_checkpoint_waiting_externally(saved.step_state, saved.item_id),
                saved.item_id,
            )
        for idx in range(len(saved_slots), desired_exp_slots):
            add_explorer_spec(workflow.explorers.resolve_slot_seat_name(idx), None, False, None)

    if workflow.has_team_experimenter() or bool(workflow.experiments.active_leases):
        exp_names = workflow.experiments.seats.active_slot_agent_names() or list(
            workflow.checkpoint.experimenter_pool_agents
        )
        desired_exp = max(1, workflow.experiments.desired_worker_count())
        for idx, exp_name in enumerate(exp_names):
            if not exp_name:
                continue
            pair = (EXPERIMENTERS_WORKGROUP_NAME, exp_name)
            if pair in seen:
                continue
            seen.add(pair)
            if workflow.experiments.active_leases:
                owned_ids = tuple(
                    workflow.experiments.owned_lease_ids_for_worker(
                        idx,
                        None,
                        desired_workers=desired_exp,
                    )
                )
            else:
                owned_ids = tuple(
                    eid
                    for eid, saved_run in workflow.checkpoint.interrupted_runs.items()
                    if (saved_run.owner or "") == exp_name or (idx == 0 and not saved_run.owner)
                )
            is_waiting = bool(owned_ids)
            specs.append(
                (
                    EXPERIMENTERS_WORKGROUP_NAME,
                    exp_name,
                    _EXPERIMENTER_ROLE_NAME,
                    "waiting" if is_waiting else "sleeping",
                    ExperimenterStep.CHECK_EXPERIMENTS.value if is_waiting else None,
                    owned_ids,
                )
            )
    return specs


def resolve_saved_member_agent_config(
    workflow: TaskDefaultWorkflow,
    base_cfg: AgentConfig | None,
    role_name: str,
    agent_name: str,
    *,
    preferred_harness: str | None = None,
) -> AgentConfig | None:
    """Resolve atomic `(harness, model, effort)` for unspawned slot/worker seats and retired members."""
    if preferred_harness is not None or role_name not in (
        _EXPLORER_ROLE_NAME,
        _EXPERIMENTER_ROLE_NAME,
    ):
        return base_cfg
    is_explorer = role_name == _EXPLORER_ROLE_NAME
    role_cls = workflow.agent_roles.get(role_name)
    role_quotas = workflow.agent_scheduler.quotas.get(role_cls, {}) if role_cls is not None else {}
    first_healthy = next(
        (
            s
            for s, lim in tuple(role_quotas.items())
            if lim != 0 and not workflow.agent_scheduler.is_pair_exhausted(s[0], s[1])
        ),
        None,
    )
    if not is_explorer:
        if first_healthy is None:
            return base_cfg
        return AgentConfig(
            harness=first_healthy[0],
            model=first_healthy[1],
            effort=first_healthy[2],
            max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
            auto_compact_tokens=workflow.agent_scheduler.auto_compact_tokens,
            specialty=base_cfg.specialty if base_cfg is not None else "",
            skills=base_cfg.skills if base_cfg is not None else (),
            knowledge=base_cfg.knowledge if base_cfg is not None else (),
        )
    slot = next(
        (
            s
            for s in tuple(workflow.explorers.slots)
            if workflow.explorers.resolve_slot_seat_name(s.slot_index, s.saved_agent_name)
            == agent_name
        ),
        None,
    )
    if slot is None and not any(s[1] is not None for s in tuple(role_quotas)):
        return base_cfg
    pref = slot.preferred_settings if slot is not None else None
    if pref is None and slot is not None and slot.active_item_id:
        with suppress(FileNotFoundError):
            if m := workflow.exploration_pool.get(slot.active_item_id).explorer_model:
                pref = next(
                    (s for s, lim in tuple(role_quotas.items()) if lim != 0 and s[1] == m),
                    None,
                )
    if pref is None and base_cfg is not None:
        pref = (canonical_harness_name(base_cfg.harness), base_cfg.model, base_cfg.effort)
    chosen = (
        pref
        if (
            pref is not None
            and role_quotas.get(pref, 0) != 0
            and not workflow.agent_scheduler.is_pair_exhausted(pref[0], pref[1])
        )
        else (first_healthy or pref)
    )
    if chosen is None or chosen[1] is None:
        return base_cfg
    prof = slot.preferred_profile if slot is not None else None
    return AgentConfig(
        harness=chosen[0],
        model=chosen[1],
        effort=chosen[2],
        max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
        auto_compact_tokens=workflow.agent_scheduler.auto_compact_tokens,
        specialty=prof[0] if prof is not None else (base_cfg.specialty if base_cfg else ""),
        skills=prof[1] if prof is not None else (base_cfg.skills if base_cfg else ()),
        knowledge=prof[2] if prof is not None else (base_cfg.knowledge if base_cfg else ()),
    )


def build_team_graph_metadata(workflow: TaskDefaultWorkflow) -> dict[str, object]:
    """Build live topology, slot scaling, and hardware queues for `Work progress -> Agent team`."""
    items = workflow.exploration_pool.list()
    queued_ids = [
        it.exploration_id
        for it in items
        if it.exploration_id and it.status == "queued_for_experiment"
    ]
    running_explorer_item_ids = {
        slot.active_item_id
        for slot in workflow.explorers.slots
        if slot.active_item_id and slot.agent is not None and slot.agent.state == AgentState.RUNNING
    }
    pending_conclusions = [
        it.exploration_id
        for it in items
        if it.exploration_id
        and it.status == "exploring"
        and (
            bool(it.experiment_result)
            or bool(it.measurements)
            or it.measured_at_seconds is not None
        )
        and it.exploration_id not in running_explorer_item_ids
    ]
    pending_reviews = [
        f"#{it.exploration_id}"
        for it in items
        if it.exploration_id and it.status == "pending_confirmation"
    ]
    authors = {
        it.exploration_id: it.explorer_name
        for it in items
        if it.exploration_id and it.explorer_name
    }
    desired = workflow.explorers.desired_active_slots() if workflow.task.current_task else 0
    max_auth = workflow.authorized_explorer_slots() if workflow.task.current_task else 0
    active_explorers = sum(
        1
        for s in workflow.explorers.slots
        if s.agent is not None and s.agent.state == AgentState.RUNNING
    )
    hardware_leases = [
        {
            "item_id": eid,
            "owner": (
                f"{EXPERIMENTERS_WORKGROUP_NAME}/{lease.owner}"
                if lease.owner and "/" not in lease.owner
                else lease.owner
            ),
            "units": list(lease.units),
            "pid": lease.pid,
            "pid_running": bool(lease.pid is not None and is_pid_alive(lease.pid)),
            "interrupted": bool(lease.interrupted),
            "evaluation_mode": lease.evaluation_mode,
            "execution_mode": lease.execution_mode,
            "started_at_epoch": (
                round(lease.started_at_epoch, 3)
                if lease.started_at_epoch is not None and lease.started_at_epoch > 0.0
                else None
            ),
            "started_at_elapsed": (
                round(lease.started_at_elapsed, 3)
                if lease.started_at_elapsed is not None and lease.started_at_elapsed >= 0.0
                else None
            ),
            "estimated_seconds": lease.estimated_seconds,
            "live_target_seconds": lease.live_target_seconds,
            "experiment_commands": list(lease.experiment_commands),
            "shared_pipeline": bool(lease.shared_pipeline),
            "co_lease_standby": bool(lease.co_lease_standby),
            "is_inline_fast_screen": bool(lease.is_inline_fast_screen),
        }
        for eid, lease in tuple(workflow.experiments.active_leases.items())
    ]
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id}
    ordered_queued_ids = workflow.experiments.ordered_queued_ids()
    ordered_queued_experiments: list[dict[str, object]] = []
    for eid in ordered_queued_ids:
        q_item = items_by_id.get(eid)
        if q_item is None:
            continue
        mode = workflow.experiments.queued_modes.get(eid, "full")
        tier_rank = workflow.experiments.queue_priority_tier(eid, q_item)
        tier_label = (
            "baseline"
            if tier_rank == 0
            else (
                "screen_verified_full"
                if tier_rank == 1
                else ("screen" if tier_rank == 2 else "unscreened_full")
            )
        )
        q_since = workflow.experiments.queued_since_epoch.get(eid)
        q_since_el = workflow.experiments.queued_since_elapsed.get(eid)
        ordered_queued_experiments.append(
            {
                "item_id": eid,
                "evaluation_mode": mode,
                "tier": tier_label,
                "required_units": max(1, int(q_item.required_units)),
                "deferred": eid in workflow.experiments.deferred_until_queue_change,
                "queued_at_epoch": round(q_since, 3) if q_since else None,
                "queued_at_elapsed": round(q_since_el, 3) if q_since_el is not None else None,
            }
        )
    busy_epoch = workflow.experiments.last_hardware_busy_epoch
    last_busy = round(busy_epoch, 3) if (busy_epoch is not None and busy_epoch > 0.0) else None
    busy_elapsed = workflow.experiments.last_hardware_busy_elapsed
    last_busy_elapsed = (
        round(busy_elapsed, 3) if (busy_elapsed is not None and busy_elapsed >= 0.0) else None
    )
    node_queued = {
        eid: round(sec, 3)
        for eid, sec in tuple(workflow.experiments.node_queued_seconds.items())
        if sec > 0.0
    }
    select_direction_anchors = {
        (
            slot.agent.agent_name
            if slot.agent is not None
            else workflow.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        ): (slot.scratch_parent_id or slot.continuation_parent_id)
        for slot in tuple(workflow.explorers.slots)
        if slot.active_item_id is None
        and slot.state == ExplorerStep.SELECT_DIRECTION
        and not slot.no_viable_direction_parked
        and (slot.scratch_parent_id or slot.continuation_parent_id)
    }
    meta: dict[str, object] = {
        "explorer_slots": [active_explorers, max_auth],
        "pending_explorer_slots": max(0, desired - len(workflow.explorers.slots)),
        "queued_experiment_ids": queued_ids,
        "ordered_queued_experiments": ordered_queued_experiments,
        "node_queued_seconds": node_queued,
        "pending_conclusion_ids": pending_conclusions,
        "experiment_authors": authors,
        "select_direction_anchors": {k: v for k, v in select_direction_anchors.items() if k and v},
        "hardware_leases": hardware_leases,
        "experiment_resource_units": len(workflow.experiments.resource_units),
        "free_experiment_units": len(workflow.experiments.free_units()),
        "last_hardware_busy_epoch": last_busy,
        "last_hardware_busy_elapsed": last_busy_elapsed,
        "authored_workgroups": [EXPLORERS_WORKGROUP_NAME],
        "deterministic_contract_active": workflow.experiments.deterministic.contract is not None,
        "deterministic_fault_reason": workflow.experiments.deterministic.fault_reason,
        "control_pools": ["watchdogs", "checkers", "knowledge"],
    }
    if pending_reviews:
        meta["pool_queues"] = {"checkers": pending_reviews}
    return meta


def build_pace_telemetry(workflow: TaskDefaultWorkflow) -> dict[str, object] | None:
    """Return O(1) session budgets, runtime, physical-unit deduplicated leases, and spend telemetry."""
    rev = workflow.task.current_task
    if rev is None:
        return None
    eff = resolve_effective_session_budget_and_usage(
        workflow.session_directory,
        own_usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    budgets = eff.budgets
    combined = eff.combined_usage.total
    leased_count = len(
        {unit for lease in workflow.experiments.active_leases.values() for unit in lease.units}
    )
    return {
        "elapsed_seconds": round(eff.effective_elapsed_seconds, 1),
        "time_budget_seconds": budgets.time_budget,
        "used_tokens": combined.total_tokens if eff.is_coupled else workflow.task.used_tokens,
        "token_budget": budgets.token_budget,
        "used_cost_usd": round(
            combined.cost_usd if eff.is_coupled else workflow.task.used_cost_usd,
            4,
        ),
        "cost_budget_usd": budgets.cost_budget,
        "experiment_units_total": len(workflow.experiments.resource_units),
        "experiment_units_leased": leased_count,
        "experiment_queue_depth": len(workflow.experiments.fifo_queue),
        "desired_active_explorers": workflow.explorers.desired_active_slots(),
    }


def build_comparison_catalog_summary(
    workflow: TaskDefaultWorkflow,
    *,
    max_inline_series: int = 16,
) -> list[dict[str, object]]:
    """Build compact `#0` baseline, frontier, and external reference-frame rows for role prompts."""
    items = workflow.exploration_pool.list()
    if not items:
        return []
    landmarks = read_reference_landmarks(workflow.session_directory)
    baseline_settled = any(
        it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in items
    )
    primary_pairs: set[tuple[str, str]] = set()
    mature_valid_conds: set[str] = set()
    canonical_conds_by_id: dict[str, set[str]] = {}
    checker_rejected_ids: set[str] = set()
    for it in items:
        if it.exploration_id is not None:
            canonical_conds_by_id[it.exploration_id] = set(
                canonical_valid_conditions(it.measurements)
            )
            if it.status == "rejected" or (it.status == "retired" and it.checker_name is not None):
                checker_rejected_ids.add(it.exploration_id)
        if it.status in ("exploring", "queued_for_experiment", "experimenting", "mature"):
            for tm in it.target_metrics:
                primary_pairs.add((tm.condition, tm.metric))
        if it.status == "mature":
            mature_valid_conds.update(canonical_valid_conditions(it.measurements))

    baseline_idx, groups = group_measurements(items, include_stage_history=False)
    groups = comparable_groups(items, groups)
    ranked: list[tuple[tuple[int, int, int], dict[str, object]]] = []
    mature_cond_seen: dict[str, int] = {}
    for idx, (key, obs_list) in enumerate(groups.items()):
        base = comparison_baseline(obs_list, baseline_idx)
        is_scoped_only_series = bool(obs_list) and all(
            bool(o.measurement.scope) and o.measurement.scope.strip().lower() != "global"
            for o in obs_list
            if o.measurement.value is not None
        )
        valid_only = [
            o
            for o in obs_list
            if o.is_mature
            and o.measurement.status == "valid"
            and o.measurement.value is not None
            and (
                is_scoped_only_series
                or (
                    o.measurement.condition in canonical_conds_by_id.get(o.exploration_id, ())
                    and (
                        not o.measurement.scope
                        or o.measurement.scope.strip().lower() == "global"
                    )
                )
            )
        ]
        baseline_valid = [
            o
            for o in obs_list
            if o.exploration_id == BASELINE_ID
            and o.exploration_id not in checker_rejected_ids
            and o.measurement.status == "valid"
            and o.measurement.value is not None
            and (
                is_scoped_only_series
                or (
                    o.measurement.condition in canonical_conds_by_id.get(o.exploration_id, ())
                    and (
                        not o.measurement.scope
                        or o.measurement.scope.strip().lower() == "global"
                    )
                )
            )
        ]
        mature_or_base_ref = [
            o
            for o in obs_list
            if (o.is_mature or o.exploration_id == BASELINE_ID)
            and o.exploration_id not in checker_rejected_ids
            and o.measurement.status == "reference"
            and o.measurement.value is not None
        ]
        cand_obs = valid_only or baseline_valid or mature_or_base_ref
        if not cand_obs:
            continue
        condition, metric, unit, direction = key
        higher = direction == "higher"
        best = max(
            cand_obs,
            key=lambda o: (
                float(o.measurement.value or 0.0) if higher else -float(o.measurement.value or 0.0)
            ),
        )
        best_val = float(best.measurement.value or 0.0)
        best_is_reference = best.measurement.status == "reference"
        best_pending_confirmation = (
            not best_is_reference and not best.is_mature and best.exploration_id == BASELINE_ID
        )
        row: dict[str, object] = {
            "condition": condition,
            "metric": metric,
            "unit": unit,
            "direction": direction,
            "baseline_value": base.value if base is not None else None,
            "baseline_settled": baseline_settled,
            "best_value": best.measurement.value,
            "best_item_id": best.exploration_id,
            "best_is_reference": best_is_reference,
            "best_pending_confirmation": best_pending_confirmation,
        }
        gaps = evaluate_landmark_gaps(key, best_val, landmarks)
        if gaps.matched_landmarks:
            row["landmarks"] = [lm.to_dict() for lm in gaps.matched_landmarks]
        if gaps.strongest_floor is not None:
            row["strongest_floor"] = gaps.strongest_floor.to_dict()
            row["best_vs_floor_pct"] = (
                round(gaps.vs_floor.relative_vs_anchor_pct, 2)
                if gaps.vs_floor is not None and gaps.vs_floor.relative_vs_anchor_pct is not None
                else None
            )
        if gaps.strongest_target is not None:
            row["strongest_target"] = gaps.strongest_target.to_dict()
            row["best_vs_target_pct"] = (
                round(gaps.vs_target.relative_vs_anchor_pct, 2)
                if gaps.vs_target is not None and gaps.vs_target.relative_vs_anchor_pct is not None
                else None
            )
        is_mature_valid_lead = False
        if condition in mature_valid_conds and mature_cond_seen.get(condition, 0) < 2:
            mature_cond_seen[condition] = mature_cond_seen.get(condition, 0) + 1
            is_mature_valid_lead = True
        if gaps.matched_landmarks or (condition, metric) in primary_pairs or is_mature_valid_lead:
            tier = 0
        elif base is not None:
            tier = 1
        else:
            tier = 2
        advanced_rank = 0 if best.exploration_id != BASELINE_ID else 1
        ranked.append(((tier, advanced_rank, idx), row))

    if max_inline_series > 0 and len(ranked) > max_inline_series:
        tier0_n = sum(1 for (t, _, _), _ in ranked if t == 0)
        keep_n = max(max_inline_series, tier0_n)
        if len(ranked) > keep_n:
            selected = sorted(ranked, key=lambda r: r[0])[:keep_n]
            selected.sort(key=lambda r: r[0][2])
            catalog = [r for _, r in selected]
            catalog.append(
                {
                    "omitted_diagnostic_series": len(ranked) - len(selected),
                    "frontier_brief_path": str(workflow.frontier_brief_path),
                }
            )
            return catalog
    return [r for _, r in ranked]


def resolve_sidebar_wait_target(
    workflow: TaskDefaultWorkflow,
    agent: BaseAgent,
    eff_state: str,
) -> str | None:
    """Resolve specific node/stage wait target tokens (`eval:#12`, `review:#12`, `slot`, `eval`, `review`).

    Returns `None` when `agent` does not match a `TaskDefaultWorkflow`-specific wait target so
    `TaskDefaultWorkflow.effective_sidebar_wait_target` can fall through to `super()`.
    """
    if workflow.shutting_down or workflow.standby:
        return ""
    if eff_state not in ("waiting", "queued", "sleeping"):
        return ""
    for slot in tuple(workflow.explorers.slots):
        if slot.agent is agent:
            nid = slot.active_item_id
            if slot.state == ExplorerStep.AWAIT_EXPERIMENT and nid:
                return f"eval:#{nid}"
            if slot.state == ExplorerStep.BLIND_CHECK and nid:
                return f"review:#{nid}"
            if eff_state == "queued":
                return "slot"
            break
    if agent.role_name == _EXPERIMENTER_ROLE_NAME and eff_state in ("waiting", "queued"):
        if workflow.experiments.fifo_queue:
            return f"eval:#{workflow.experiments.fifo_queue[0]}"
        if workflow.experiments.active_leases:
            first_eid = next(iter(workflow.experiments.active_leases))
            return f"eval:#{first_eid}"
        return "eval"
    if agent.role_name == "Checker" and eff_state in ("waiting", "queued"):
        with suppress(OSError, sqlite3.Error):
            for it in workflow.exploration_pool.list():
                if it.exploration_id and it.status == "pending_confirmation":
                    return f"review:#{it.exploration_id}"
        return "review"
    return None


def evaluate_team_ratio_imbalance(
    workflow: TaskDefaultWorkflow,
    *,
    snapshot: TeamQueueingSnapshot | None = None,
) -> tuple[str, TeamQueueingSnapshot] | None:
    """Evaluate sustained physical supply-demand imbalance under physical-cycle hysteresis.

    Returns `(reason_summary, snapshot)` only when an actionable team-ratio imbalance holds
    outside cooldown (or an active blind-review burst needs parallel `Checker` seats), else `None`.
    """
    if (
        workflow.task.current_task is None
        or workflow.should_stop_execution()
        or workflow.has_pending_closeout_request()
    ):
        return None
    snap = snapshot or collect_team_queueing_snapshot(
        workflow.session_directory,
        items=workflow.exploration_pool.list(),
        usage=workflow.cached_usage_summary,
        active_seconds=workflow.task.elapsed_seconds,
    )
    # Immediate exemption: active blind-review burst exceeding current Checker capacity.
    if (
        snap.pending_check_count > max(1, snap.checker_quota)
        and snap.checker_quota < MAX_ON_DEMAND_PARALLEL_CHECKERS
    ):
        return (
            f"Blind-review backlog (`pending_check_count={snap.pending_check_count}` > "
            f"`Checker quota={snap.checker_quota}`); consider scaling `Checker` up to clear "
            "queued reviews in parallel (idle Checker seats return to 0-token sleep automatically).",
            snap,
        )

    elapsed_now = float(workflow.task.elapsed_seconds)
    last_anchor = max(
        float(workflow.checkpoint.last_team_ratio_rebalance_elapsed or 0.0),
        float(workflow.checkpoint.last_team_ratio_review_elapsed or 0.0),
    )
    if last_anchor > 0.0 and (elapsed_now - last_anchor) < snap.physical_cycle_seconds:
        return None

    reasons: list[str] = []
    # 1. Eval-bound queue saturation + Explorer starvation.
    if (
        snap.explorer_quota > 1
        and snap.total_units > 0
        and (
            snap.queued_for_experiment >= max(2, math.ceil(1.5 * snap.total_units))
            or (snap.free_units == 0 and snap.queued_for_experiment >= snap.total_units)
        )
        and snap.explorer_idle_wait_ratio >= 0.5
    ):
        ratio_txt = (
            f", t_explore/t_eval={snap.explore_to_eval_ratio:.2f}"
            if snap.explore_to_eval_ratio is not None
            else ""
        )
        reasons.append(
            f"eval-bound queue saturation (`queued={snap.queued_for_experiment}`, "
            f"`free_units={snap.free_units}/{snap.total_units}`, "
            f"`explorer_wait_share={snap.explorer_idle_wait_ratio * 100.0:.0f}%`{ratio_txt})"
        )

    # 2. Surplus zero-turn Experimenter seats exceeding physical unit count (never nagging
    # multi-unit clusters to collapse Experimenter to 1 while 0-token waves run).
    has_llm_leases = any(
        not is_deterministic_lease(lease) for lease in workflow.experiments.active_leases.values()
    )
    if (
        snap.deterministic_contract_active
        and snap.experimenter_quota > max(1, snap.total_units)
        and snap.experimenter_zero_turn_seats > 0
        and not has_llm_leases
    ):
        reasons.append(
            f"0-token `DeterministicEvalContract` is active with `Experimenter quota={snap.experimenter_quota}` "
            f"exceeding `total_units={snap.total_units}` "
            f"(`experimenter_zero_turn_seats={snap.experimenter_zero_turn_seats}`)"
        )

    # 3. Explore-bound hardware starvation (idle units, empty queue, headroom or surplus Experimenters).
    worker_cap = workflow.checkpoint.authorized_worker_concurrency_cap
    can_grow_explorers = snap.experimenter_quota > 1 or (
        worker_cap is not None and (snap.explorer_quota + snap.experimenter_quota) < worker_cap
    )
    if (
        workflow.checkpoint.baseline_settled
        and snap.total_units > 0
        and snap.free_units == snap.total_units
        and snap.queued_for_experiment == 0
        and snap.idle_hardware_empty_queue_seconds >= max(snap.t_explore_seconds or 0.0, 120.0)
        and can_grow_explorers
    ):
        reasons.append(
            f"explore-bound hardware idleness (`{snap.free_units}/{snap.total_units}` units free "
            f"for `{snap.idle_hardware_empty_queue_seconds}s` with 0 queued runs)"
        )

    if not reasons:
        return None
    return (
        "Sustained team supply-demand imbalance detected ("
        + "; ".join(reasons)
        + "). Inspect `Team queueing & supply-demand ledger` and call `rebalance_team_quotas` "
        "if adjusting `Explorer / Experimenter / Checker` quotas improves throughput or cost efficiency.",
        snap,
    )
