# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Dimensionless physical queueing & supply-demand telemetry for adaptive team ratios.

Single owner of `TeamQueueingSnapshot`, `compute_team_queueing_snapshot`, and
`collect_team_queueing_snapshot`. Reads primary session stores (or preloaded
`status_header` inputs) without depending on `status_header.py`.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes import exploration_pool as pool_mod
from forersi.workflow_runtimes.evaluation.metrics import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    task_state,
)
from forersi.workflow_runtimes.monitoring import budget_pacing as spend_mod
from forersi.workflow_runtimes.monitoring.activity_log import read_activity_records
from forersi.workflow_runtimes.monitoring.activity_pulse import load_agent_states_payload

__all__ = [
    "TeamQueueingSnapshot",
    "collect_team_queueing_snapshot",
    "compute_team_queueing_snapshot",
]


@dataclass(frozen=True, slots=True)
class TeamQueueingSnapshot:
    """Continuous dimensionless physical supply-demand snapshot for adaptive team-ratio decisions."""

    explorer_quota: int
    experimenter_quota: int
    checker_quota: int
    explorer_active_seats: int
    explorer_waiting_seats: int
    explorer_idle_wait_ratio: float
    experimenter_zero_turn_seats: int
    total_units: int
    free_units: int
    leased_units: int
    hardware_utilization_pct: float
    cumulative_hardware_utilization_pct: float
    queued_for_experiment: int
    queued_to_free_units_ratio: float
    queued_to_total_units_ratio: float
    oldest_queued_wait_seconds: int
    idle_hardware_empty_queue_seconds: int
    pending_check_count: int
    deterministic_contract_active: bool
    deterministic_fault_reason: str | None
    t_explore_seconds: float | None
    t_eval_seconds: float | None
    t_exp_llm_seconds: float | None
    t_check_seconds: float | None
    explore_to_eval_ratio: float | None
    queue_admit_rate: float | None
    explorer_to_hardware_pressure: float | None
    checker_pressure: float
    physical_cycle_seconds: float

    def format_ledger_line(self) -> str:
        """Render one concise, prose-free Screen-1 supply-demand ratio line."""
        det_tag = (
            f"faulted ({self.deterministic_fault_reason[:60]})"
            if self.deterministic_fault_reason
            else ("active" if self.deterministic_contract_active else "off")
        )
        timing_bits: list[str] = []
        if self.t_explore_seconds is not None:
            timing_bits.append(f"t_explore={round(self.t_explore_seconds)}s")
        if self.t_eval_seconds is not None:
            timing_bits.append(f"t_eval={round(self.t_eval_seconds)}s")
        if self.explore_to_eval_ratio is not None:
            timing_bits.append(f"t_explore/t_eval={self.explore_to_eval_ratio:.2f}")
        if self.t_check_seconds is not None:
            timing_bits.append(f"t_check={round(self.t_check_seconds)}s")
        if self.t_exp_llm_seconds is not None and not self.deterministic_contract_active:
            timing_bits.append(f"t_exp_llm={round(self.t_exp_llm_seconds)}s")
        timing_clause = ", ".join(timing_bits) if timing_bits else "stage timings pending #0"

        pressure_bits: list[str] = []
        if self.queue_admit_rate is not None:
            pressure_bits.append(f"queue_admit_rate={self.queue_admit_rate:.2f}")
        if self.explorer_to_hardware_pressure is not None:
            pressure_bits.append(f"supply/hw_demand={self.explorer_to_hardware_pressure:.2f}x")
        pressure_tail = f"; {', '.join(pressure_bits)}" if pressure_bits else ""

        cum_tail = (
            f", cum {self.cumulative_hardware_utilization_pct:.0f}%"
            if abs(self.cumulative_hardware_utilization_pct - self.hardware_utilization_pct) >= 1.0
            else ""
        )
        hw_clause = (
            f"hw_util={self.hardware_utilization_pct:.0f}% "
            f"({self.leased_units}/{self.total_units} leased{cum_tail}, "
            f"queued={self.queued_for_experiment}, free_units={self.free_units}, "
            f"queued/free={self.queued_to_free_units_ratio:.2f}, "
            f"queued/units={self.queued_to_total_units_ratio:.2f})"
            if self.total_units > 0
            else f"queued={self.queued_for_experiment} (no hardware units)"
        )
        exp_zero_tail = (
            f", experimenter_zero_turn_seats={self.experimenter_zero_turn_seats}"
            if self.experimenter_zero_turn_seats > 0
            else ""
        )
        return (
            f"- Team queueing & supply-demand ledger: quotas E={self.explorer_quota} / "
            f"V={self.experimenter_quota} / C={self.checker_quota} "
            f"(0-token contract={det_tag}{exp_zero_tail}); "
            f"{timing_clause}{pressure_tail}; {hw_clause}; "
            f"explorer_wait_share={self.explorer_idle_wait_ratio * 100.0:.0f}% "
            f"({self.explorer_waiting_seats} waiting/{self.explorer_active_seats} running); "
            f"pending_checks={self.pending_check_count} "
            f"(checker_pressure={self.checker_pressure:.2f}x); "
            f"physical_cycle={round(self.physical_cycle_seconds)}s."
        )


def collect_team_queueing_snapshot(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
) -> TeamQueueingSnapshot:
    """Collect continuous dimensionless physical supply-demand ratios from primary session stores."""
    resolved = session_directory.expanduser().resolve()
    res_items: tuple[ExplorationItem, ...] = tuple(items) if items is not None else ()
    if (
        items is None
        and (resolved / pool_mod.EXPLORATIONS_DIR_NAME / pool_mod.EXPLORATION_DB_FILENAME).is_file()
    ):
        with suppress(OSError, sqlite3.Error, ValueError):
            pool = ExplorationPool(resolved, read_only=True)
            loaded_items, _ = pool.read_progress()
            res_items = tuple(loaded_items)

    res_usage = usage or spend_mod.collect_richer_session_usage(resolved, items=res_items)
    own_elapsed = (
        max(0.0, float(active_seconds))
        if active_seconds is not None
        else float(res_usage.active_seconds or _read_persisted_elapsed_seconds(resolved) or 0.0)
    )

    agent_states: dict[str, Mapping[str, object]] = {}
    hardware_leases: list[Mapping[str, object]] = []
    ordered_queued: list[Mapping[str, object]] = []
    exp_res_units = 0
    free_exp_units: int | None = None
    last_hw_busy_epoch: float | None = None
    last_hw_busy_elapsed: float | None = None
    if (payload := load_agent_states_payload(resolved)) is not None:
        if isinstance(hl := payload.get("hardware_leases"), list):
            hardware_leases = [row for row in hl if isinstance(row, Mapping)]
        if isinstance(oq := payload.get("ordered_queued_experiments"), list):
            ordered_queued = [row for row in oq if isinstance(row, Mapping)]
        if "experiment_resource_units" in payload:
            exp_res_units = max(0, _coerce_int(payload.get("experiment_resource_units")))
        if isinstance(raw_free := payload.get("free_experiment_units"), int) and not isinstance(
            raw_free, bool
        ):
            free_exp_units = max(0, raw_free)
        if (
            isinstance(raw_lhb := payload.get("last_hardware_busy_epoch"), int | float)
            and not isinstance(raw_lhb, bool)
            and float(raw_lhb) > 0.0
        ):
            last_hw_busy_epoch = float(raw_lhb)
        if (
            isinstance(raw_lhbe := payload.get("last_hardware_busy_elapsed"), int | float)
            and not isinstance(raw_lhbe, bool)
            and float(raw_lhbe) >= 0.0
        ):
            last_hw_busy_elapsed = float(raw_lhbe)
        if isinstance(members := payload.get("members"), list):
            for entry in members:
                if isinstance(entry, Mapping):
                    wg = str(entry.get("workgroup") or "").strip()
                    ag = str(entry.get("agent") or "").strip()
                    if wg and ag:
                        agent_states[f"{wg}/{ag}"] = entry

    _, latest_rev = task_state.read_latest_task_revision_with_number(resolved)
    raw_sub = (
        latest_rev.get("task_submission", latest_rev) if isinstance(latest_rev, Mapping) else None
    )
    task_submission = raw_sub if isinstance(raw_sub, Mapping) else None
    if (
        exp_res_units == 0
        and isinstance(task_submission, Mapping)
        and isinstance(cons := task_submission.get("constraints"), Mapping)
        and isinstance(res_m := cons.get("resources"), Mapping)
        and isinstance(er := res_m.get("experiment_resources"), Mapping)
        and isinstance(units_map := er.get("units"), Mapping)
    ):
        exp_res_units = len(units_map)

    checkpoint_data = spend_mod.read_checkpoint_json(resolved)
    q_stats = _compute_queue_stats(
        items=res_items,
        hardware_leases=hardware_leases,
        ordered_queued=ordered_queued,
        experiment_resource_units=exp_res_units,
        free_experiment_units=free_exp_units,
        own_elapsed=own_elapsed,
        last_hw_busy_elapsed=last_hw_busy_elapsed,
        last_hw_busy_epoch=last_hw_busy_epoch,
    )
    uses_eval_pool = bool(
        exp_res_units > 0
        or _extract_configured_role_quota(task_submission, "Experimenter") > 0
        or any(it.measurements or it.prior_stage_evaluations for it in res_items)
    )
    return compute_team_queueing_snapshot(
        session_dir=resolved,
        items=res_items,
        usage=res_usage,
        agent_states=agent_states,
        task_submission=task_submission,
        checkpoint_data=checkpoint_data,
        hardware_leases=hardware_leases,
        q_stats=q_stats,
        elapsed_seconds=own_elapsed,
        uses_eval_pool=uses_eval_pool,
    )


def compute_team_queueing_snapshot(
    *,
    session_dir: Path,
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary,
    agent_states: Mapping[str, Mapping[str, object]],
    task_submission: Mapping[str, object] | None,
    checkpoint_data: Mapping[str, object],
    hardware_leases: Sequence[Mapping[str, object]],
    q_stats: Mapping[str, int],
    elapsed_seconds: float,
    uses_eval_pool: bool,
    cum_hw_util_pct: float | None = None,
) -> TeamQueueingSnapshot:
    """Compute dimensionless physical supply-demand ratios from structured telemetry inputs."""
    live_explorers = [
        e
        for e in agent_states.values()
        if str(e.get("role") or "") == "Explorer"
        and str(e.get("state") or "") not in ("retired", "failed")
    ]
    live_experimenters = [
        e
        for e in agent_states.values()
        if str(e.get("role") or "") == "Experimenter"
        and str(e.get("state") or "") not in ("retired", "failed")
    ]
    live_checkers = [
        e
        for e in agent_states.values()
        if str(e.get("role") or "") == "Checker"
        and str(e.get("state") or "") not in ("retired", "failed")
    ]

    explorer_quota = _extract_configured_role_quota(
        task_submission, "Explorer", fallback_count=len(live_explorers)
    )
    experimenter_quota = _extract_configured_role_quota(
        task_submission, "Experimenter", fallback_count=len(live_experimenters)
    )
    checker_quota = max(
        1 if (task_submission is None or uses_eval_pool) else 0,
        _extract_configured_role_quota(
            task_submission, "Checker", fallback_count=len(live_checkers) or 1
        ),
    )

    explorer_active_seats = sum(
        1 for e in live_explorers if str(e.get("state") or "") == "running"
    )
    explorer_waiting_seats = sum(
        1
        for e in live_explorers
        if str(e.get("state") or "") in ("waiting", "sleeping", "queued")
        or str(e.get("step") or "").strip().lower() in ("await_experiment", "blind_check")
    )

    det_sched = (
        checkpoint_data.get("deterministic_scheduler")
        if isinstance(checkpoint_data, Mapping)
        else None
    )
    det_fault = (
        str(det_sched.get("fault_reason") or "").strip() or None
        if isinstance(det_sched, Mapping)
        else None
    )
    det_active = bool(
        isinstance(det_sched, Mapping)
        and isinstance(det_sched.get("contract"), Mapping)
        and det_fault is None
    )

    activity_records = read_activity_records(session_dir)
    step_durs: dict[str, list[float]] = {}
    exp_llm_durs: list[float] = []
    checker_act_durs: list[float] = []
    explorer_total_active_s = 0.0
    active_experimenter_agents: set[str] = set()
    for rec in activity_records:
        span = max(0.0, rec.end_seconds - rec.start_seconds)
        if span <= 0.0:
            continue
        role_low = rec.role.strip().lower()
        step_low = rec.step.strip().lower()
        if role_low == "explorer":
            explorer_total_active_s += span
            if step_low in ("select_direction", "implement_and_probe", "conclude_exploration"):
                step_durs.setdefault(step_low, []).append(span)
        elif role_low == "experimenter":
            active_experimenter_agents.add(rec.agent)
            if step_low in ("run_experiment", "check_experiments"):
                exp_llm_durs.append(span)
        elif role_low == "checker":
            checker_act_durs.append(span)

    # Credit currently in-flight running Explorer turns not yet flushed to `activity.jsonl`.
    elapsed_s = max(0.0, float(elapsed_seconds))
    for e in live_explorers:
        if str(e.get("state") or "") != "running":
            continue
        raw_started = e.get("turn_started_at_seconds")
        if (
            isinstance(raw_started, int | float)
            and not isinstance(raw_started, bool)
            and elapsed_s >= float(raw_started)
        ):
            explorer_total_active_s += elapsed_s - float(raw_started)

    for member_usage in usage.members:
        if (member_usage.usage.turns > 0 or member_usage.usage.total_tokens > 0) and (
            member_usage.role.strip().lower() == "experimenter"
            or member_usage.workgroup.strip().lower() == "experimenters"
        ):
            active_experimenter_agents.add(member_usage.agent)

    experimenter_zero_turn_seats = (
        max(0, experimenter_quota - len(active_experimenter_agents))
        if experimenter_quota > 0
        else 0
    )

    t_explore_parts = [
        float(median(step_durs[st][-12:]))
        for st in ("select_direction", "implement_and_probe", "conclude_exploration")
        if step_durs.get(st)
    ]
    t_explore_s: float | None = round(sum(t_explore_parts), 1) if t_explore_parts else None
    if t_explore_s is None:
        fallback_exp_durs = [
            max(1.0, float(tot) - float(it.total_experiment_seconds()))
            for it in items
            if it.exploration_id != BASELINE_ID
            and it.reused_from is None
            and it.status in ("mature", "retired")
            and (tot := it.node_duration_seconds(usage.active_seconds)) is not None
            and tot > 0
        ]
        if fallback_exp_durs:
            t_explore_s = round(float(median(fallback_exp_durs[-12:])), 1)

    settled_eval_durs = [
        float(exp_s)
        for it in items
        if it.reused_from is None and (exp_s := it.total_experiment_seconds()) > 0
    ]
    t_eval_s: float | None = (
        round(float(median(settled_eval_durs[-12:])), 1) if settled_eval_durs else None
    )
    if t_eval_s is None:
        now_ep = time.time()
        inflight_targets: list[float] = []
        lease_sources: list[Mapping[str, object]] = list(hardware_leases)
        if not lease_sources and isinstance(
            raw_ir := checkpoint_data.get("interrupted_runs"), Mapping
        ):
            lease_sources = [v for v in raw_ir.values() if isinstance(v, Mapping)]
        for lrow in lease_sources:
            if bool(lrow.get("co_lease_standby")) or bool(lrow.get("interrupted")):
                continue
            live_el = 0.0
            st_ep = lrow.get("started_at_epoch")
            if (
                isinstance(st_ep, int | float)
                and not isinstance(st_ep, bool)
                and 0.0 < float(st_ep) < now_ep
            ):
                live_el = now_ep - float(st_ep)
            target_s = 0.0
            for key_name in ("live_target_seconds", "estimated_seconds"):
                raw_val = lrow.get(key_name)
                if (
                    isinstance(raw_val, int | float)
                    and not isinstance(raw_val, bool)
                    and float(raw_val) > 0.0
                ):
                    target_s = max(target_s, float(raw_val))
            eff_lease_s = max(live_el, target_s)
            if eff_lease_s > 0.0:
                inflight_targets.append(eff_lease_s)
        if inflight_targets:
            t_eval_s = round(float(median(inflight_targets)), 1)
    if t_eval_s is None:
        declared_durs = [
            float(it.expected_duration_seconds)
            for it in items
            if it.reused_from is None
            and it.expected_duration_seconds is not None
            and it.expected_duration_seconds > 0
        ]
        if declared_durs:
            t_eval_s = round(float(median(declared_durs[-12:])), 1)

    t_exp_llm_s: float | None = (
        0.0
        if det_active
        else (round(float(median(exp_llm_durs[-12:])), 1) if exp_llm_durs else None)
    )
    review_durs = _read_checker_review_durations(session_dir) or checker_act_durs
    t_check_s: float | None = round(float(median(review_durs[-12:])), 1) if review_durs else None

    explore_to_eval_ratio = (
        round(t_explore_s / t_eval_s, 3)
        if (t_explore_s is not None and t_eval_s is not None and t_eval_s > 0.0)
        else None
    )

    non_base_empirical = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID
        and it.reused_from is None
        and it.status
        in ("queued_for_experiment", "experimenting", "pending_confirmation", "mature", "retired")
    ]
    entered_hw = sum(
        1
        for it in non_base_empirical
        if it.status in ("queued_for_experiment", "experimenting")
        or bool(it.measurements)
        or bool(it.prior_stage_evaluations)
    )
    queue_admit_rate = (
        round(entered_hw / len(non_base_empirical), 3) if non_base_empirical else None
    )

    total_units = max(0, int(q_stats.get("total_units") or 0))
    free_units = max(0, int(q_stats.get("free_units") or 0))
    leased_units = max(0, total_units - free_units)
    queued_n = max(0, int(q_stats.get("non_deferred_queued_nodes") or 0))
    queued_to_free = round(queued_n / max(1, free_units), 2)
    queued_to_total = (
        round(queued_n / max(1, total_units), 2) if total_units > 0 else float(queued_n)
    )

    live_hw_util_pct = round((leased_units / total_units * 100.0), 1) if total_units > 0 else 0.0
    if cum_hw_util_pct is None:
        now_ep_hw = time.time()
        live_unit_secs = 0.0
        for lrow in hardware_leases:
            if bool(lrow.get("co_lease_standby")) or bool(lrow.get("interrupted")):
                continue
            u_cnt = len(raw_u) if isinstance(raw_u := lrow.get("units"), list) and raw_u else 1
            st_ep = lrow.get("started_at_epoch")
            if (
                isinstance(st_ep, int | float)
                and not isinstance(st_ep, bool)
                and 0.0 < float(st_ep) < now_ep_hw
            ):
                live_unit_secs += (now_ep_hw - float(st_ep)) * u_cnt
        total_unit_secs = float(usage.experiment_unit_seconds or 0) + live_unit_secs
        cum_hw_util_pct = (
            min(100.0, round(total_unit_secs / (elapsed_s * total_units) * 100.0, 1))
            if (total_units > 0 and elapsed_s >= 1.0)
            else 0.0
        )
    else:
        cum_hw_util_pct = round(float(cum_hw_util_pct), 1)

    req_units_list = [
        max(1, int(it.required_units or 1))
        for it in non_base_empirical
        if it.status in ("queued_for_experiment", "experimenting")
        or bool(it.measurements)
        or bool(it.prior_stage_evaluations)
    ]
    avg_units = (sum(req_units_list) / len(req_units_list)) if req_units_list else 1.0
    explorer_to_hw_pressure: float | None = None
    if (
        explorer_quota > 0
        and total_units > 0
        and t_explore_s is not None
        and t_explore_s > 0.0
        and t_eval_s is not None
        and t_eval_s > 0.0
    ):
        eff_pq = max(0.1, queue_admit_rate) if queue_admit_rate is not None else 1.0
        supply_rate = eff_pq * explorer_quota / t_explore_s
        hw_demand_rate = total_units / (avg_units * t_eval_s)
        if hw_demand_rate > 0.0:
            explorer_to_hw_pressure = round(supply_rate / hw_demand_rate, 2)

    live_wait_ratio = (
        explorer_waiting_seats / max(1, len(live_explorers)) if live_explorers else 0.0
    )
    hist_idle_ratio = (
        max(0.0, min(1.0, 1.0 - (explorer_total_active_s / (elapsed_s * explorer_quota))))
        if (elapsed_s >= 30.0 and explorer_quota > 0 and explorer_total_active_s > 0.0)
        else 0.0
    )
    # When live Explorer states report active execution, rely on live wait share so
    # earlier startup or warmup idle gaps never false-flag a 100%-busy team as idle.
    if live_explorers and explorer_active_seats > 0 and explorer_waiting_seats == 0:
        explorer_idle_wait_ratio = 0.0
    elif live_explorers and (explorer_active_seats > 0 or explorer_waiting_seats > 0):
        explorer_idle_wait_ratio = round(live_wait_ratio, 3)
    else:
        explorer_idle_wait_ratio = round(max(live_wait_ratio, hist_idle_ratio), 3)

    pending_node_ids = {
        it.exploration_id
        for it in items
        if it.exploration_id and it.status == "pending_confirmation"
    }
    for e in live_explorers:
        if str(e.get("step") or "").strip().lower() == "blind_check":
            raw_ids = e.get("item_ids")
            if isinstance(raw_ids, list) and raw_ids:
                for rid in raw_ids:
                    if clean_id := str(rid).strip():
                        pending_node_ids.add(clean_id)
            else:
                pending_node_ids.add(f"slot:{e.get('agent', '')}")
    pending_check_count = len(pending_node_ids) + _count_pending_knowledge_reviews(session_dir)
    checker_pressure = round(pending_check_count / max(1, checker_quota), 2)
    physical_cycle_s = max(t_explore_s or 0.0, t_eval_s or 0.0, 60.0)

    return TeamQueueingSnapshot(
        explorer_quota=explorer_quota,
        experimenter_quota=experimenter_quota,
        checker_quota=checker_quota,
        explorer_active_seats=explorer_active_seats,
        explorer_waiting_seats=explorer_waiting_seats,
        explorer_idle_wait_ratio=explorer_idle_wait_ratio,
        experimenter_zero_turn_seats=experimenter_zero_turn_seats,
        total_units=total_units,
        free_units=free_units,
        leased_units=leased_units,
        hardware_utilization_pct=live_hw_util_pct,
        cumulative_hardware_utilization_pct=cum_hw_util_pct,
        queued_for_experiment=queued_n,
        queued_to_free_units_ratio=queued_to_free,
        queued_to_total_units_ratio=queued_to_total,
        oldest_queued_wait_seconds=max(0, int(q_stats.get("oldest_wait_seconds") or 0)),
        idle_hardware_empty_queue_seconds=max(
            0, int(q_stats.get("idle_empty_queue_seconds") or 0)
        ),
        pending_check_count=pending_check_count,
        deterministic_contract_active=det_active,
        deterministic_fault_reason=det_fault,
        t_explore_seconds=t_explore_s,
        t_eval_seconds=t_eval_s,
        t_exp_llm_seconds=t_exp_llm_s,
        t_check_seconds=t_check_s,
        explore_to_eval_ratio=explore_to_eval_ratio,
        queue_admit_rate=queue_admit_rate,
        explorer_to_hardware_pressure=explorer_to_hw_pressure,
        checker_pressure=checker_pressure,
        physical_cycle_seconds=round(physical_cycle_s, 1),
    )


def _extract_configured_role_quota(
    task_submission: Mapping[str, object] | None,
    role_name: str,
    *,
    fallback_count: int = 0,
) -> int:
    """Read integer configured quota for `role_name` from `task_submission.agent_team.roles`."""
    if isinstance(task_submission, Mapping):
        team = task_submission.get("agent_team")
        roles = team.get("roles") if isinstance(team, Mapping) else None
        raw_allocs = roles.get(role_name) if isinstance(roles, Mapping) else None
        if isinstance(raw_allocs, Sequence) and not isinstance(raw_allocs, str | bytes):
            total = 0
            for alloc in raw_allocs:
                if not isinstance(alloc, Mapping):
                    continue
                raw_q = alloc.get("quota")
                if raw_q == "unlimited":
                    return max(fallback_count, 4)
                if isinstance(raw_q, int) and not isinstance(raw_q, bool) and raw_q > 0:
                    total += raw_q
            return total
    return max(0, fallback_count)


def _read_checker_review_durations(session_dir: Path) -> list[float]:
    """Read completed blind-review durations from `subworkflows/sidecar-checker/.../review_durations.jsonl`."""
    durations: list[float] = []
    review_log = (
        session_dir
        / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        / "sidecar-checker"
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "review_durations.jsonl"
    )
    if not review_log.is_file():
        return durations
    with suppress(OSError, UnicodeError):
        for raw_line in review_log.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            with suppress(ValueError):
                obj = json.loads(stripped)
                if isinstance(obj, Mapping):
                    raw_s = obj.get("elapsed_seconds")
                    if (
                        isinstance(raw_s, int | float)
                        and not isinstance(raw_s, bool)
                        and float(raw_s) > 0.0
                    ):
                        durations.append(float(raw_s))
    return durations


def _count_pending_knowledge_reviews(session_dir: Path) -> int:
    """Count staged knowledge review manifests awaiting blind `Checker` verification."""
    manifest = (
        session_dir
        / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        / "sidecar-knowledge-live"
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "pending_review"
        / "manifest.json"
    )
    if not manifest.is_file():
        return 0
    obj = read_json_object(manifest)
    if obj is None:
        return 1
    raw_items = obj.get("items") or obj.get("articles") or obj.get("pending")
    if isinstance(raw_items, list) and raw_items:
        return len(raw_items)
    return 1


def _compute_queue_stats(
    *,
    items: Sequence[ExplorationItem],
    hardware_leases: Sequence[Mapping[str, object]],
    ordered_queued: Sequence[Mapping[str, object]],
    experiment_resource_units: int,
    free_experiment_units: int | None,
    own_elapsed: float,
    last_hw_busy_elapsed: float | None,
    last_hw_busy_epoch: float | None,
) -> dict[str, int]:
    """Compute lightweight queue and hardware-unit statistics for standalone snapshot calls."""
    now = time.time()
    standby_lease_ids = {
        iid
        for row in hardware_leases
        if bool(row.get("co_lease_standby")) and (iid := str(row.get("item_id") or "").strip())
    }
    experimenting_ids: list[str] = []
    queued_by_id: dict[str, ExplorationItem] = {}
    for it in items:
        if it.exploration_id and it.status == "experimenting":
            if it.exploration_id not in standby_lease_ids:
                experimenting_ids.append(it.exploration_id)
        elif it.exploration_id and it.status == "queued_for_experiment":
            queued_by_id[it.exploration_id] = it

    leased_units = {
        str(u).strip()
        for row in hardware_leases
        if isinstance(raw_u := row.get("units"), list)
        for u in raw_u
        if str(u).strip()
    }
    total_units = max(experiment_resource_units, len(leased_units))
    free_units = (
        min(total_units, free_experiment_units)
        if free_experiment_units is not None and total_units > 0
        else max(0, total_units - len(leased_units))
    )

    non_def_waits: list[int] = []
    non_def_count = 0
    seen_q: set[str] = set()
    for row in ordered_queued:
        qid = str(row.get("item_id") or "").strip()
        if not qid or qid not in queued_by_id or qid in seen_q:
            continue
        seen_q.add(qid)
        if bool(row.get("deferred")):
            continue
        non_def_count += 1
        qat = row.get("queued_at_epoch")
        if isinstance(qat, int | float) and not isinstance(qat, bool) and float(qat) > 0.0:
            non_def_waits.append(max(0, round(now - float(qat))))
    for qid, q_it in queued_by_id.items():
        if qid in seen_q:
            continue
        non_def_count += 1
        if q_it.started_at_seconds is not None and own_elapsed >= float(q_it.started_at_seconds):
            non_def_waits.append(max(0, round(own_elapsed - float(q_it.started_at_seconds))))

    idle_empty_q_s = 0
    if (
        non_def_count == 0
        and total_units > 0
        and free_units > 0
        and not leased_units
        and not experimenting_ids
    ):
        if last_hw_busy_elapsed is not None:
            idle_empty_q_s = max(0, round(own_elapsed - last_hw_busy_elapsed))
        elif last_hw_busy_epoch is not None:
            idle_empty_q_s = max(0, round(now - last_hw_busy_epoch))
        else:
            own_measured_ends = [
                float(it.completed_at_seconds)
                for it in items
                if it.reused_from is None
                and it.completed_at_seconds is not None
                and (it.measurements or it.prior_stage_evaluations)
            ]
            if own_measured_ends:
                idle_empty_q_s = max(0, round(own_elapsed - max(own_measured_ends)))
            else:
                idle_empty_q_s = max(0, round(own_elapsed))

    return {
        "total_units": total_units,
        "free_units": free_units,
        "non_deferred_queued_nodes": non_def_count,
        "oldest_wait_seconds": max(non_def_waits, default=0),
        "idle_empty_queue_seconds": idle_empty_q_s,
    }


def _read_persisted_elapsed_seconds(session_dir: Path) -> float:
    """Read `<session>/runtime/task/elapsed.json` without instantiating a mutable `Task` clock."""
    elapsed_path = (
        session_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / task_state.TASK_DIR_NAME
        / task_state.TASK_ELAPSED_FILENAME
    )
    obj = read_json_object(elapsed_path)
    if obj is None:
        return 0.0
    raw_val = obj.get("elapsed_seconds")
    if isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
        return max(0.0, float(raw_val))
    return 0.0


def _coerce_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int | float):
        return int(raw)
    return int(raw.strip()) if isinstance(raw, str) and raw.strip().lstrip("-").isdigit() else 0
