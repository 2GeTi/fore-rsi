# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-idle-token anomaly monitor, throughput circuit breakers, and adaptive horizon derivation."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    has_local_probe_disproof,
    is_unprobed_draft_retirement,
    item_settlement_order_key,
    resolve_item_knowledge_refs,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import CHECKPOINT_FILENAME
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import (
    LeadCheckerPoolWorkflow,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_latest_task_revision,
    resolve_effective_watchdog_interval_seconds,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SHARED_DIR_NAME
from forersi.workflow_runtimes.monitoring.activity_pulse import (
    MemberInFlightPulse,
    read_agent_state_rows,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    compute_proportional_pacing,
    resolve_effective_session_budget_and_usage,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    derive_session_checkin_horizon_seconds,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    collect_session_telemetry_metrics,
)
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.state_graph import discover_workflow_state_graphs
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.reclamation import (
    DEFAULT_CRITICAL_DISK_FREE_GIB,
    inspect_workspace_disk_waterline,
    reclaim_retired_workspaces,
)

from .checkpoint import (
    build_inflight_criteria,
    member_matches_policy_list,
    normalize_watchdog_member_key,
)
from .tools import resolve_target_workflow_definition

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

WATCHDOG_CAUSAL_RESET_FILENAME = ".watchdog-causal-reset"
MAX_WATCHDOG_CHECKIN_SECONDS = 1800
ANOMALY_POLL_SECONDS = 0.4
_IDLE_QUEUE_LAUNCH_GRACE_SECONDS = 90

__all__ = [
    "ANOMALY_POLL_SECONDS",
    "MAX_WATCHDOG_CHECKIN_SECONDS",
    "WATCHDOG_CAUSAL_RESET_FILENAME",
    "cap_watchdog_checkin_horizon",
    "derive_watchdog_checkin_horizon_seconds",
    "resolve_edit_exempt_target_roles",
    "resolve_target_reset_origin_steps",
    "wait_for_watchdog_anomaly",
]


async def wait_for_watchdog_anomaly(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> tuple[list[str], tuple[MemberInFlightPulse, ...]]:
    """Sleep at 0 LLM tokens until a causal milestone, hard pulse anomaly, or scheduled check-in.

    Called by `run_watchdog_loop` between audit turns. Coalesces routine quiet-window pulses while
    keeping Priority-0 evaluation-queue, idle-unit, pool-blocker, and operator events unbuffered:

        seed InFlightPulseMonitor baseline --> poll every `ANOMALY_POLL_SECONDS` (or wake on Event)
            +-- [quiet window active] --> buffer routine intent/single-park/single-settle pulses
            +-- [Priority-0 circuit breaker or scheduled horizon due] --> flush deferred & return
            +-> [workflow stopping] --> return `([], ())`
    """
    parent = workflow.attached_parent
    pulse_monitor = workflow.target_monitor.pulse_monitor
    session_key = str(target_dir.resolve())
    initial_pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
    pulse_monitor.seed_baseline(session_key, initial_pulses)
    seeded_inner_keys: set[str] = set()
    if (initial_inner_dir := workflow.resolve_managed_inner_session_dir(target_dir)) is not None:
        inner_key = str(initial_inner_dir.resolve())
        inner_init_pulses = await asyncio.to_thread(pulse_monitor.sample_session, initial_inner_dir)
        pulse_monitor.seed_baseline(inner_key, inner_init_pulses)
        seeded_inner_keys.add(inner_key)
    target_reset_origins = (
        await asyncio.to_thread(resolve_target_reset_origin_steps, workflow, target_dir)
        if parent is None
        else frozenset()
    )

    while (
        not workflow.shutting_down
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None:
            await workflow.sync_from_attached_parent()
            if (
                workflow.shutting_down
                or workflow.attached_close_event.is_set()
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
                or parent.shutting_down
                or parent.stop_requested.is_set()
                or parent.task.should_stop
            ):
                return [], ()

        now_wall = time.time()
        ckpt = workflow.checkpoint
        policy = ckpt.wake_policy
        if ckpt.quiet_until_epoch is not None and now_wall >= ckpt.quiet_until_epoch:
            ckpt.quiet_until_epoch = None
        in_quiet_window = ckpt.quiet_until_epoch is not None and now_wall < ckpt.quiet_until_epoch

        reasons: list[str] = []
        incoming_explicit = list(ckpt.pending_wake_reasons)
        ckpt.pending_wake_reasons.clear()
        urgent_explicit = set(ckpt.pending_urgent_wake_reasons)
        ckpt.pending_urgent_wake_reasons.clear()

        if parent is not None:
            if callable(consume_urgent := getattr(parent, "consume_watchdog_urgent_reasons", None)):
                urgent_explicit.update(consume_urgent())
            if callable(consume_fn := getattr(parent, "consume_watchdog_wake_reasons", None)):
                incoming_explicit.extend(consume_fn())

        pulses = await asyncio.to_thread(pulse_monitor.sample_session, target_dir)
        state_rows = read_agent_state_rows(target_dir)
        items: list[ExplorationItem] = []
        target_blocker = ""
        if (target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
            with suppress(OSError, ValueError, sqlite3.Error):
                items, target_progress = ExplorationPool(target_dir, read_only=True).read_progress()
                target_blocker = (target_progress.experiment_blocker or "").strip()

        for explicit_reason in incoming_explicit:
            cleaned = explicit_reason.strip()
            if not cleaned:
                continue
            is_urgent = cleaned in urgent_explicit or "all_explorer_slots_parked" in cleaned
            if cleaned in ("operator_intent_updated", "task_revision_updated"):
                if is_urgent or (policy.wake_on_intent_update and not in_quiet_window):
                    reasons.append(cleaned)
                elif cleaned not in ckpt.deferred_wake_reasons:
                    ckpt.deferred_wake_reasons.append(cleaned)
            elif cleaned.startswith("explorer_reported_no_viable_direction(") and not is_urgent:
                parked_member = _extract_parked_member(cleaned)
                if parked_member and member_matches_policy_list(
                    parked_member, policy.focus_members
                ):
                    reasons.append(cleaned)
                elif in_quiet_window or _should_buffer_single_slot_park(
                    target_dir,
                    state_rows=state_rows,
                    pulses=pulses,
                    items=items,
                    deferred_reasons=ckpt.deferred_wake_reasons,
                    incoming_member=parked_member,
                ):
                    _coalesce_deferred_park_reason(
                        ckpt.deferred_wake_reasons,
                        cleaned,
                        parked_member=parked_member,
                    )
                else:
                    reasons.append(cleaned)
            else:
                reasons.append(cleaned)

        if not in_quiet_window:
            if policy.wake_on_intent_update:
                for intent_reason in ("operator_intent_updated", "task_revision_updated"):
                    if intent_reason in ckpt.deferred_wake_reasons:
                        ckpt.deferred_wake_reasons.remove(intent_reason)
                        reasons.append(intent_reason)
            buffered_parks = [
                r
                for r in ckpt.deferred_wake_reasons
                if r.startswith("explorer_reported_no_viable_direction(")
            ]
            if buffered_parks and not _should_buffer_single_slot_park(
                target_dir,
                state_rows=state_rows,
                pulses=pulses,
                items=items,
                deferred_reasons=ckpt.deferred_wake_reasons,
                incoming_member="",
            ):
                for r in buffered_parks:
                    ckpt.deferred_wake_reasons.remove(r)
                    reasons.append(r)

        if ckpt.pending_feedback and not any(
            r in ("operator_steering", "coordinator_followup_direction") for r in reasons
        ):
            reasons.append("operator_steering")
        if (
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        ).is_file():
            reasons.append("outer_rsi_causal_watchdog_reset")

        inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
        exempt_roles = resolve_edit_exempt_target_roles(
            workflow,
            target_dir=target_dir,
            inner_dir=inner_dir,
        )
        effective_criteria = build_inflight_criteria(policy)
        suppressed_members = ckpt.resolve_suppressed_routine_members(
            pulses,
            in_quiet_window=in_quiet_window,
        )
        q_metrics: Mapping[str, int | float | str] | None = None
        if items or pulses:
            q_metrics = await asyncio.to_thread(
                collect_session_telemetry_metrics,
                target_dir,
                pulses=pulses,
                items=items,
            )
        pacing = _pacing_from_telemetry_metrics(q_metrics)
        baseline_settled_now = bool(
            ckpt.seen_baseline_settled
            or any(
                it.exploration_id == BASELINE_ID and it.status in ("mature", "retired")
                for it in items
            )
        )
        cold_start_baseline = _is_cold_start_baseline(parent, target_dir)
        pre_baseline_cold_start = bool(
            cold_start_baseline and not baseline_settled_now and inner_dir is None
        )
        if pre_baseline_cold_start:
            # During initial `#0` bring-up, mute routine churn/unprobed-write pulse wakeups so cold
            # start reaches `#0` uninterrupted; Priority-0 hard tool-error streaks, idle-units-with-
            # queue, pool blockers, disk watermarks, and operator steering remain fully active.
            suppressed_members = frozenset(
                {
                    *suppressed_members,
                    *(
                        p.member
                        for p in pulses
                        if not member_matches_policy_list(p.member, policy.focus_members)
                    ),
                }
            )
        target_foundation_ready = bool(
            baseline_settled_now
            or ckpt.seen_target_profile_ready
            or (target_dir / SHARED_DIR_NAME / "target_profile.md").is_file()
        )
        reasons.extend(
            pulse_monitor.evaluate_wakeup_signals(
                session_key,
                pulses,
                criteria=effective_criteria,
                exempt_edit_roles=exempt_roles,
                suppress_routine_members=suppressed_members,
                idle_eval_units=_resolve_idle_eval_units(
                    q_metrics, foundation_ready=target_foundation_ready
                ),
            )
        )

        zero_probe_tokens = int(policy.high_spend_zero_probe_tokens)
        stall_threshold = max(1, int(policy.frontier_stall_threshold))
        for pulse in pulses:
            role_name = (pulse.role or "").strip()
            if (
                role_name.lower() == "coordinator"
                or pulse.member.endswith("/coordinator")
                or (role_name and role_name in exempt_roles)
            ):
                continue
            tx_key = (pulse.member, pulse.transcript_path or "")
            if pulse.exec_calls > 0:
                workflow.alerted_zero_probe_keys.discard(tx_key)
            elif (
                zero_probe_tokens > 0
                and pulse.member not in suppressed_members
                and pulse.write_calls >= 4
                and pulse.active_tokens >= zero_probe_tokens
                and tx_key not in workflow.alerted_zero_probe_keys
            ):
                workflow.alerted_zero_probe_keys.add(tx_key)
                reasons.append(
                    f"inflight_zero_probe_high_spend({pulse.member},tokens={pulse.active_tokens},writes={pulse.write_calls})"
                )

        # Stage: Priority-0 evaluation throughput, idle-unit, & structural imbalance circuit breakers (never muted).
        if q_metrics is not None:
            active_leases_count = 0
            if parent is not None:
                parent_leases = getattr(
                    getattr(parent, "experiments", None), "active_leases", None
                )
                if isinstance(parent_leases, Mapping):
                    active_leases_count = len(parent_leases)
            watchdog_own_cost = (
                float(workflow.cached_usage_summary.total.cost_usd)
                if parent is not None and workflow.cached_usage_summary is not None
                else 0.0
            )
            eff_budget_snap = await asyncio.to_thread(
                resolve_effective_session_budget_and_usage,
                target_dir,
            )
            cost_budget_usd = eff_budget_snap.budgets.cost_budget
            reasons.extend(
                _evaluate_queue_circuit_breakers(
                    ckpt=ckpt,
                    q_metrics=q_metrics,
                    pulses=pulses,
                    state_rows=state_rows,
                    pacing=pacing,
                    baseline_settled=baseline_settled_now,
                    active_leases_count=active_leases_count,
                    watchdog_own_cost_usd=watchdog_own_cost,
                    cost_budget_usd=cost_budget_usd,
                )
            )
            disk_severity = str(q_metrics.get("disk_waterline") or "ok")
            raw_free_gib = q_metrics.get("disk_free_gib")
            free_gib = (
                float(raw_free_gib)
                if isinstance(raw_free_gib, int | float) and not isinstance(raw_free_gib, bool)
                else -1.0
            )
            if disk_severity == "ok":
                ckpt.seen_low_disk_free_gib_watermark = None
            elif free_gib >= 0.0 and (
                ckpt.seen_low_disk_free_gib_watermark is None
                or free_gib <= ckpt.seen_low_disk_free_gib_watermark - 1.0
                or (
                    disk_severity == "critical"
                    and ckpt.seen_low_disk_free_gib_watermark >= DEFAULT_CRITICAL_DISK_FREE_GIB
                )
            ):
                reclaimed_ids: list[str] = []
                if parent is not None and hasattr(parent, "exploration_pool"):
                    reclaimed_ids = await asyncio.to_thread(
                        reclaim_retired_workspaces,
                        parent.exploration_pool,
                        parent.workspaces_directory,
                        protected_parent_ids=parent.live_protected_workspace_ids(),
                        shared_cache=parent.shared_cache,
                    )
                    refreshed_disk = await asyncio.to_thread(
                        inspect_workspace_disk_waterline,
                        target_dir,
                    )
                    if refreshed_disk is not None:
                        disk_severity = refreshed_disk.severity
                        free_gib = refreshed_disk.free_gib
                if disk_severity in ("low", "critical"):
                    ckpt.seen_low_disk_free_gib_watermark = free_gib
                    reasons.append(
                        f"low_host_disk_space(free_gib={free_gib:.2f},severity={disk_severity},"
                        f"reclaimed={len(reclaimed_ids)})"
                    )
                else:
                    ckpt.seen_low_disk_free_gib_watermark = None

        # Stage: Cold-start foundation milestones coalesced into `#0` settlement.
        shared_dir = target_dir / SHARED_DIR_NAME
        if not ckpt.seen_target_profile_ready and (shared_dir / "target_profile.md").is_file():
            ckpt.seen_target_profile_ready = True
            if "cold_start_target_profile_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_target_profile_ready")
        if (
            not ckpt.seen_experiment_runbook_ready
            and (shared_dir / "experiment_runbook.md").is_file()
        ):
            ckpt.seen_experiment_runbook_ready = True
            if "cold_start_experiment_runbook_ready" not in ckpt.deferred_wake_reasons:
                ckpt.deferred_wake_reasons.append("cold_start_experiment_runbook_ready")

        if not ckpt.seen_baseline_settled and baseline_settled_now:
            ckpt.seen_baseline_settled = True
            if cold_start_baseline:
                reasons.append("baseline_settled")

        # Stage: Target pool settlements, local-probe counter-evidence flushes, and anomaly streaks.
        newly_settled_candidates: list[ExplorationItem] = []
        if items:
            target_slots = read_active_explorer_slot_count(target_dir)
            hardware_settled_candidates = [
                it
                for _, it in sorted(
                    enumerate(items),
                    key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
                )
                if it.exploration_id
                and it.exploration_id != BASELINE_ID
                and it.status in ("mature", "retired", "rejected")
                and (inner_dir is not None or not is_unprobed_draft_retirement(it))
            ]
            newly_settled_candidates = ckpt.unseen_settled_candidates(hardware_settled_candidates)
            settled_delta = len(newly_settled_candidates)
            probe_counter_evidence = [
                it
                for it in newly_settled_candidates
                if has_local_probe_disproof(it)
                and (
                    any(is_disproved for _, is_disproved in resolve_item_knowledge_refs(it))
                    or "knowledge/" in it.causal_notes
                    or "target_profile" in it.causal_notes
                )
            ]
            if (
                probe_counter_evidence
                and parent is not None
                and resolve_exploration_cadence_policy(target_dir).knowledge_curation_interval > 0
            ):
                flush_fn = getattr(parent, "request_knowledge_curation_flush", None)
                if callable(flush_fn):
                    flush_fn(
                        reason="local_probe_disproof_counter_evidence",
                        flush_unsettled_batch=True,
                    )
            base_batch = (
                max(policy.settle_batch_size, 2)
                if ckpt.horizon_mode != "tight"
                and ((target_slots >= 3 and ckpt.initial_checkin_done) or target_slots >= 6)
                else max(1, policy.settle_batch_size)
            )
            effective_batch = (
                min(6, max(base_batch, round(base_batch * pacing.overhead_dilation)))
                if pacing is not None
                and ckpt.horizon_mode != "tight"
                and pacing.overhead_dilation > 1.15
                else base_batch
            )
            if (
                settled_delta >= effective_batch
                and (not in_quiet_window or ckpt.horizon_mode == "tight")
            ) or probe_counter_evidence:
                ckpt.record_seen_settled_candidates(newly_settled_candidates)
                settled_tags = ",".join(
                    f"#{it.exploration_id}:{it.status}"
                    for it in newly_settled_candidates
                    if it.exploration_id
                )
                reasons.append(f"candidate_nodes_settled({settled_tags})")
                newly_settled_candidates = []

        allow_routine_streaks = not in_quiet_window or ckpt.horizon_mode == "tight"
        reasons.extend(
            ckpt.evaluate_pool_anomaly_streaks(
                target_dir,
                items,
                blocker=target_blocker,
                stall_step=stall_threshold,
                base_stall_floor=stall_threshold,
                check_closed_door=(inner_dir is None),
                allow_routine_streaks=allow_routine_streaks,
                inner=False,
            )
        )

        # Stage: Layer-2 (`rsi-default`) managed inner session supervision.
        inner_has_own_watchdog = False
        if inner_dir is not None:
            inner_wd_snap = workflow.target_monitor.snapshot(
                str(inner_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / "sidecar-watchdog")
            )
            inner_wd_state = inner_wd_snap.state if (inner_wd_snap and inner_wd_snap.exists) else ""
            inner_has_own_watchdog = inner_wd_state == WorkflowState.RUNNING.value
            inner_live = (inner_snap := workflow.target_monitor.snapshot(str(inner_dir))) and (
                inner_snap.state == WorkflowState.RUNNING.value
            )
            if (
                inner_live
                and inner_wd_state
                not in ("", WorkflowState.RUNNING.value, WorkflowState.COMPLETED.value)
                and ckpt.seen_inner_watchdog_stopped_state != inner_wd_state
            ):
                ckpt.seen_inner_watchdog_stopped_state = inner_wd_state
                reasons.append(f"inner_session({inner_dir.name}): inner_watchdog_{inner_wd_state}")
            elif inner_has_own_watchdog:
                ckpt.seen_inner_watchdog_stopped_state = ""

            inner_items: list[ExplorationItem] = []
            inner_blocker = ""
            has_inner_pool = (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
            if has_inner_pool:
                with suppress(OSError, ValueError, sqlite3.Error):
                    inner_items, inner_progress = ExplorationPool(
                        inner_dir, read_only=True
                    ).read_progress()
                    inner_blocker = (inner_progress.experiment_blocker or "").strip()

            if not inner_has_own_watchdog:
                inner_key = str(inner_dir.resolve())
                inner_pulses = await asyncio.to_thread(pulse_monitor.sample_session, inner_dir)
                if inner_key not in seeded_inner_keys:
                    pulse_monitor.seed_baseline(inner_key, inner_pulses)
                    seeded_inner_keys.add(inner_key)
                else:
                    inner_q_metrics: Mapping[str, int | float | str] | None = None
                    if inner_items:
                        inner_q_metrics = await asyncio.to_thread(
                            collect_session_telemetry_metrics,
                            inner_dir,
                            pulses=inner_pulses,
                            items=inner_items,
                        )
                    inner_foundation_ready = bool(
                        (inner_dir / SHARED_DIR_NAME / "target_profile.md").is_file()
                        or any(
                            it.exploration_id == BASELINE_ID and it.status in ("mature", "retired")
                            for it in inner_items
                        )
                    )
                    inner_suppressed = ckpt.resolve_suppressed_routine_members(
                        inner_pulses,
                        in_quiet_window=in_quiet_window,
                    )
                    reasons.extend(
                        f"inner_session({inner_dir.name}): {sig}"
                        for sig in pulse_monitor.evaluate_wakeup_signals(
                            inner_key,
                            inner_pulses,
                            criteria=effective_criteria,
                            suppress_routine_members=inner_suppressed,
                            idle_eval_units=_resolve_idle_eval_units(
                                inner_q_metrics, foundation_ready=inner_foundation_ready
                            ),
                        )
                    )

            if has_inner_pool:
                reasons.extend(
                    ckpt.evaluate_pool_anomaly_streaks(
                        inner_dir,
                        inner_items,
                        blocker=inner_blocker,
                        stall_step=stall_threshold * 2
                        if inner_has_own_watchdog
                        else stall_threshold,
                        base_stall_floor=stall_threshold,
                        zero_hw_multiplier=2 if inner_has_own_watchdog else 1,
                        allow_routine_streaks=allow_routine_streaks,
                        inner=True,
                    )
                )

        # Stage: Dynamic adaptive check-in horizon.
        if (
            inner_has_own_watchdog
            and parent is None
            and (target_snap := workflow.target_monitor.snapshot(str(target_dir))) is not None
        ):
            turn_delta = target_snap.settled_worker_turns - ckpt.seen_target_settled_turns
            at_cycle_boundary = (
                target_snap.live_running_worker_agents == 0
                or (
                    bool(target_reset_origins)
                    and bool(target_snap.active_worker_steps)
                    and set(target_snap.active_worker_steps) <= target_reset_origins
                )
                or (not target_reset_origins and turn_delta >= stall_threshold)
            )
            if turn_delta > 0 and at_cycle_boundary:
                ckpt.seen_target_settled_turns = target_snap.settled_worker_turns
                reasons.append(f"outer_session_turn_settled(turns=+{turn_delta})")
            elif reasons:
                ckpt.seen_target_settled_turns = max(
                    ckpt.seen_target_settled_turns, target_snap.settled_worker_turns
                )

        has_active_pool_items = any(
            it.status in ("exploring", "queued_for_experiment", "experimenting") for it in items
        )
        has_live_non_coord_pulses = any(
            p.state in ("running", "queued")
            and (p.role or "").lower() != "coordinator"
            and not p.member.endswith("/coordinator")
            for p in pulses
        )
        outer_bootstrap_in_flight = bool(
            getattr(parent, "inner_bootstrap_in_progress", False)
            or (
                not cold_start_baseline
                and inner_dir is None
                and not has_active_pool_items
                and not has_live_non_coord_pulses
            )
        )
        outer_dormant_with_guarded_inner = bool(
            outer_bootstrap_in_flight
            or (
                inner_dir is not None
                and inner_has_own_watchdog
                and not has_active_pool_items
                and not has_live_non_coord_pulses
            )
        )
        if outer_dormant_with_guarded_inner:
            ckpt.next_check_at_epoch = None
        elif ckpt.next_check_at_epoch is None:
            derived_horizon = cap_watchdog_checkin_horizon(
                workflow,
                target_dir,
                derive_watchdog_checkin_horizon_seconds(
                    workflow,
                    target_dir,
                    inner_dir=inner_dir if inner_has_own_watchdog else None,
                    pacing=pacing,
                ),
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
                pacing=pacing,
                pre_baseline_cold_start=pre_baseline_cold_start,
            )
            if derived_horizon is not None and derived_horizon > 0:
                ckpt.next_check_after_seconds = derived_horizon
                ckpt.next_check_at_epoch = now_wall + float(derived_horizon)
        else:
            horizon_cap = _resolve_watchdog_horizon_cap_seconds(
                workflow,
                target_dir,
                pacing=pacing,
                inner_dir=inner_dir,
                pre_baseline_cold_start=pre_baseline_cold_start,
            )
            max_due = now_wall + float(horizon_cap)
            if ckpt.next_check_at_epoch > max_due and _has_live_workers_or_experiments(
                workflow,
                target_dir,
                pulses=pulses,
                has_active_items=has_active_pool_items,
                inner_dir=inner_dir,
            ):
                ckpt.next_check_after_seconds = horizon_cap
                ckpt.next_check_at_epoch = max_due
        if (
            not outer_dormant_with_guarded_inner
            and ckpt.next_check_at_epoch is not None
            and now_wall >= ckpt.next_check_at_epoch
            and (not in_quiet_window or ckpt.horizon_mode == "tight")
        ):
            ckpt.next_check_at_epoch = None
            reasons.append("scheduled_adaptive_checkin")

        if reasons:
            if urgent_explicit:
                ckpt.pending_urgent_wake_reasons = sorted(urgent_explicit & set(reasons))
            if newly_settled_candidates:
                ckpt.record_seen_settled_candidates(newly_settled_candidates)
                if settled_tags := ",".join(
                    f"#{it.exploration_id}:{it.status}"
                    for it in newly_settled_candidates
                    if it.exploration_id
                ):
                    reasons.append(f"candidate_nodes_settled({settled_tags})")
            if ckpt.deferred_wake_reasons:
                reasons.extend(ckpt.deferred_wake_reasons)
                ckpt.deferred_wake_reasons.clear()
            return list(dict.fromkeys(reasons)), pulses

        if parent is None:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return ["standalone_reference_inspection"], pulses

        wait_events = [
            workflow.attached_close_event.wait(),
            workflow.stop_requested.wait(),
            workflow.operator_interrupt.wait(),
        ]
        if parent is not None:
            wait_events.append(parent.agent_scheduler.quota_changed.wait())
            if isinstance(parent_wake := getattr(parent, "watchdog_wake", None), asyncio.Event):
                wait_events.append(parent_wake.wait())
        with suppress(TimeoutError):
            await asyncio.wait_for(
                workflow.wait_for_first_signal(*wait_events),
                timeout=ANOMALY_POLL_SECONDS,
            )
            workflow.operator_interrupt.clear()
    return [], ()


def _read_explicit_watchdog_interval_override(
    payload: Mapping[str, object] | None,
) -> int | None:
    """Return user-pinned `agent_team.watchdog_interval_seconds` when explicitly set != default."""
    if not isinstance(payload, Mapping):
        return None
    sub = payload.get("task_submission", payload)
    team = sub.get("agent_team") if isinstance(sub, Mapping) else None
    if not isinstance(team, Mapping) or "watchdog_interval_seconds" not in team:
        return None
    raw_val = team.get("watchdog_interval_seconds")
    if (
        isinstance(raw_val, int | float)
        and not isinstance(raw_val, bool)
        and math.isfinite(float(raw_val))
        and float(raw_val) > 0.0
    ):
        pinned = max(1, round(float(raw_val)))
        if pinned != MAX_WATCHDOG_CHECKIN_SECONDS:
            return pinned
    return None


def _resolve_watchdog_horizon_cap_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    pacing: ProportionalPacingSnapshot | None = None,
    inner_dir: Path | None = None,
    pre_baseline_cold_start: bool = False,
) -> int:
    """Resolve the physical upper-bound Watchdog check-in interval preserving `overhead_dilation`."""
    payload: Mapping[str, object] | None = None
    parent = workflow.attached_parent
    parent_rev = parent.task.current_task if parent is not None else None
    if parent_rev is not None:
        payload = parent_rev.task_submission.model_dump(mode="json")
    elif workflow.task.current_task is not None:
        payload = workflow.task.current_task.task_submission.model_dump(mode="json")
    if payload is None:
        payload = read_latest_task_revision(target_dir)

    eff_pacing = pacing or resolve_session_proportional_pacing(
        target_dir,
        companion_session_directory=inner_dir,
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )
    explicit_override = _read_explicit_watchdog_interval_override(payload)
    if explicit_override is not None:
        resolved = resolve_effective_watchdog_interval_seconds(
            payload,
            session_directory=target_dir,
            default=MAX_WATCHDOG_CHECKIN_SECONDS,
        )
        if resolved is None or resolved <= 0:
            cap = MAX_WATCHDOG_CHECKIN_SECONDS
        else:
            base_cap = min(MAX_WATCHDOG_CHECKIN_SECONDS, max(60, int(resolved)))
            if eff_pacing.overhead_dilation > 1.0:
                dilated = round(base_cap * eff_pacing.overhead_dilation)
                dilation_ceiling = max(base_cap, eff_pacing.watchdog_fallback_seconds)
                if eff_pacing.time_budget_seconds is not None:
                    dilation_ceiling = max(
                        dilation_ceiling,
                        min(
                            MAX_WATCHDOG_CHECKIN_SECONDS,
                            round(eff_pacing.time_budget_seconds * 0.75),
                        ),
                    )
                cap = min(MAX_WATCHDOG_CHECKIN_SECONDS, min(dilation_ceiling, dilated))
            else:
                cap = base_cap
        if pre_baseline_cold_start:
            cap = max(cap, eff_pacing.cold_start_stall_seconds)
        return max(60, int(cap))

    cap = eff_pacing.watchdog_fallback_seconds
    if pre_baseline_cold_start:
        cap = max(cap, eff_pacing.cold_start_stall_seconds)
    return max(60, int(cap))


def _pacing_from_telemetry_metrics(
    q_metrics: Mapping[str, int | float | str] | None,
) -> ProportionalPacingSnapshot | None:
    """Derive `ProportionalPacingSnapshot` in O(1) directly from `collect_session_telemetry_metrics`."""
    if q_metrics is None:
        return None
    raw_tb = float(q_metrics.get("time_budget_seconds") or 0.0)
    raw_eval_p50 = float(q_metrics.get("eval_duration_p50_sec") or 0.0)
    raw_node_p50 = float(q_metrics.get("node_duration_p50_sec") or 0.0)
    raw_full_node_p50 = float(q_metrics.get("full_eval_node_duration_p50_sec") or 0.0)
    effective_node_p50 = raw_full_node_p50 if raw_full_node_p50 > 0.0 else raw_node_p50
    return compute_proportional_pacing(
        time_budget_seconds=(raw_tb if raw_tb > 0.0 else None),
        elapsed_seconds=float(q_metrics.get("elapsed_seconds") or 0.0),
        total_tokens=int(q_metrics.get("combined_tokens") or q_metrics.get("total_tokens") or 0),
        worker_share=float(q_metrics.get("worker_share_pct") or 0.0) / 100.0,
        oversight_share=float(q_metrics.get("oversight_share_pct") or 0.0) / 100.0,
        knowledge_share=float(q_metrics.get("knowledge_share_pct") or 0.0) / 100.0,
        is_coupled_rsi=bool(int(q_metrics.get("is_coupled_rsi") or 0)),
        eval_duration_p50_seconds=(raw_eval_p50 if raw_eval_p50 > 0.0 else None),
        node_duration_p50_seconds=(effective_node_p50 if effective_node_p50 > 0.0 else None),
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )


def derive_watchdog_checkin_horizon_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    inner_dir: Path | None = None,
    fallback_elapsed_seconds: float = 0.0,
    pacing: ProportionalPacingSnapshot | None = None,
) -> int | None:
    """Derive a bounded fallback check-in interval respecting physical task timescale and overhead share."""
    ckpt = workflow.checkpoint
    eff_pacing = pacing or resolve_session_proportional_pacing(
        target_dir,
        active_seconds=fallback_elapsed_seconds or None,
        companion_session_directory=inner_dir,
        configured_watchdog_default=MAX_WATCHDOG_CHECKIN_SECONDS,
    )
    pre_baseline = not ckpt.initial_checkin_done and not ckpt.seen_baseline_settled
    effective_cap = _resolve_watchdog_horizon_cap_seconds(
        workflow,
        target_dir,
        pacing=eff_pacing,
        inner_dir=inner_dir,
        pre_baseline_cold_start=pre_baseline,
    )
    if pre_baseline:
        return effective_cap

    dilation = 1.0 if ckpt.horizon_mode == "tight" else eff_pacing.overhead_dilation
    mode = ckpt.horizon_mode
    base_mode_floor = 60 if mode == "tight" else (600 if mode == "relaxed" else 300)
    mode_floor = min(base_mode_floor, max(30, effective_cap // 2))
    raw_quiet = int(ckpt.wake_policy.min_quiet_seconds)
    effective_quiet = (
        min(raw_quiet, max(45, effective_cap // 2))
        if effective_cap < 300
        else min(raw_quiet, effective_cap)
    )
    quiet_floor = max(mode_floor, round(effective_quiet * dilation))

    live_estimates: list[int] = []
    if workflow.attached_parent is not None:
        active_leases = getattr(
            getattr(workflow.attached_parent, "experiments", None), "active_leases", None
        )
        if isinstance(active_leases, Mapping):
            for lease in active_leases.values():
                est = getattr(lease, "estimated_seconds", None)
                chk = getattr(lease, "check_after_seconds", None)
                if isinstance(est, int | float) and not isinstance(est, bool) and int(est) > 0:
                    live_estimates.append(int(est))
                elif isinstance(chk, int | float) and not isinstance(chk, bool) and int(chk) > 0:
                    live_estimates.append(round(float(chk)))
    snap = workflow.target_monitor.snapshot(str(target_dir))
    if inner_dir is not None:
        inner_base = derive_session_checkin_horizon_seconds(
            workflow.target_monitor.snapshot(str(inner_dir)),
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        if inner_base is not None and inner_base > 0:
            return min(effective_cap, max(round(inner_base * 2 * dilation), quiet_floor))
        outer_base = derive_session_checkin_horizon_seconds(
            snap,
            active_estimated_seconds=live_estimates,
            fallback_elapsed_seconds=fallback_elapsed_seconds,
        )
        return (
            min(effective_cap, max(round(outer_base * 2 * dilation), quiet_floor))
            if outer_base is not None
            else None
        )
    raw_derived = derive_session_checkin_horizon_seconds(
        snap,
        active_estimated_seconds=live_estimates,
        fallback_elapsed_seconds=fallback_elapsed_seconds,
    )
    return (
        min(effective_cap, max(round(float(raw_derived) * dilation), quiet_floor))
        if raw_derived is not None and raw_derived > 0
        else None
    )


def cap_watchdog_checkin_horizon(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    raw_seconds: int | None,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
    pacing: ProportionalPacingSnapshot | None = None,
    pre_baseline_cold_start: bool = False,
) -> int | None:
    """Enforce the calibrated task Watchdog horizon cap whenever live workers or experiments run."""
    if raw_seconds is None or raw_seconds <= 0:
        return None
    capped = int(raw_seconds)
    horizon_cap = _resolve_watchdog_horizon_cap_seconds(
        workflow,
        target_dir,
        pacing=pacing,
        inner_dir=inner_dir,
        pre_baseline_cold_start=pre_baseline_cold_start,
    )
    if capped > horizon_cap and _has_live_workers_or_experiments(
        workflow,
        target_dir,
        pulses=pulses,
        has_active_items=has_active_items,
        inner_dir=inner_dir,
    ):
        return horizon_cap
    return capped


def resolve_target_reset_origin_steps(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path | None,
) -> frozenset[str]:
    """Return cached declared `StateGraph.reset_origins` step names for `target_dir`."""
    if target_dir is None or not target_dir.is_dir():
        return frozenset()
    resolved_target = target_dir.resolve()
    cached = workflow.cached_target_reset_origins
    if cached is not None and cached[0] == resolved_target:
        return cached[1]
    target_definition = resolve_target_workflow_definition(workflow, resolved_target)
    origins: frozenset[str] = frozenset()
    if target_definition is not None:
        target_cls = (
            target_definition if isinstance(target_definition, type) else type(target_definition)
        )
        if issubclass(target_cls, BaseWorkflow):
            module_file = inspect.getsourcefile(target_cls)
            pkg_dir = Path(module_file).resolve().parent if module_file else None
            origins = frozenset(
                str(origin)
                for graph in discover_workflow_state_graphs(target_cls, pkg_dir)
                for origin in graph.reset_origins
            )
    workflow.cached_target_reset_origins = (resolved_target, origins)
    return origins


def resolve_edit_exempt_target_roles(
    workflow: SidecarWatchdogWorkflow,
    *,
    target_dir: Path,
    inner_dir: Path | None,
) -> frozenset[str]:
    """Resolve workflow-draft authoring roles exempt from fast-worker unprobed-edit thresholds."""
    target_definition = resolve_target_workflow_definition(workflow, target_dir)
    if target_definition is None:
        return frozenset()
    if isinstance(
        explicit := getattr(target_definition, "watchdog_edit_exempt_role_names", None),
        frozenset | set,
    ):
        return frozenset(str(role) for role in explicit)
    target_cls = (
        target_definition if isinstance(target_definition, type) else type(target_definition)
    )
    is_meta_supervisor = (
        inner_dir is not None
        or hasattr(target_definition, "inner_monitor")
        or callable(getattr(target_definition, "combined_spend_telemetry", None))
    )
    if is_meta_supervisor and issubclass(target_cls, LeadCheckerPoolWorkflow):
        lead_role_name = getattr(getattr(target_cls, "lead_role_cls", None), "role_name", None)
        if isinstance(lead_role_name, str) and lead_role_name.strip():
            return frozenset({lead_role_name.strip()})
    return frozenset()


def _is_cold_start_baseline(parent: object, target_dir: Path) -> bool:
    """Return whether `#0` was cold-start authored/evaluated rather than pre-seeded from a known workflow."""
    parent_ckpt = getattr(parent, "checkpoint", None)
    if isinstance(raw_attr := getattr(parent_ckpt, "cold_start_baseline", None), bool):
        return raw_attr
    ckpt_file = (
        target_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )
    if ckpt_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and isinstance(
                disk_val := payload.get("cold_start_baseline"), bool
            ):
                return disk_val
    return True


def _evaluate_queue_circuit_breakers(
    *,
    ckpt: object,
    q_metrics: Mapping[str, int | float | str],
    pulses: Sequence[MemberInFlightPulse],
    state_rows: Sequence[Mapping[str, object]],
    pacing: ProportionalPacingSnapshot | None = None,
    baseline_settled: bool = False,
    active_leases_count: int = 0,
    watchdog_own_cost_usd: float = 0.0,
    cost_budget_usd: float | None = None,
) -> list[str]:
    """Check Priority-0 idle-hardware-with-queue, sustained idle-empty-queue, and queue-backlog circuit breakers."""
    from .checkpoint import SidecarWatchdogCheckpoint

    assert isinstance(ckpt, SidecarWatchdogCheckpoint)
    reasons: list[str] = []
    non_def_q = int(q_metrics.get("non_deferred_queued_nodes") or 0)
    tier1_q = int(q_metrics.get("tier1_screen_verified_full_queued_nodes") or 0)
    free_u = int(q_metrics.get("free_experiment_units") or 0)
    idle_gap_s = int(q_metrics.get("idle_units_with_queue_seconds") or 0)
    idle_empty_q_s = int(q_metrics.get("idle_hardware_empty_queue_seconds") or 0)
    oldest_q_s = int(q_metrics.get("oldest_queued_wait_seconds") or 0)
    exp_launching = any(
        (p.role or "") == "Experimenter"
        and p.state == "running"
        and (p.step or "") in ("run_experiment", "check_experiments", "study_environment")
        and not p.idle_leased_units
        for p in pulses
    )
    if non_def_q > 0 and free_u > 0:
        if (
            idle_gap_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS
            and (not exp_launching or idle_gap_s >= _IDLE_QUEUE_LAUNCH_GRACE_SECONDS * 3)
            and (
                ckpt.seen_idle_queue_gap_watermark == 0
                or idle_gap_s >= ckpt.seen_idle_queue_gap_watermark + 180
            )
        ):
            ckpt.seen_idle_queue_gap_watermark = idle_gap_s
            ckpt.unsnooze_role_members(pulses, "Experimenter")
            reasons.append(
                f"idle_units_with_queued_experiments("
                f"queued={non_def_q},free_units={free_u},idle_seconds={idle_gap_s})"
            )
    else:
        ckpt.seen_idle_queue_gap_watermark = 0

    exp_seats = max(
        1,
        sum(
            1
            for r in state_rows
            if r.get("role") == "Experimenter"
            and str(r.get("state") or "").lower() not in ("retired", "failed")
        ),
    )
    backlog_threshold = max(4, exp_seats * 3)
    if (non_def_q >= backlog_threshold and oldest_q_s >= 180) or (
        tier1_q > 0 and oldest_q_s >= 300
    ):
        if (
            ckpt.seen_queue_backlog_watermark == 0
            or non_def_q >= ckpt.seen_queue_backlog_watermark + 2
        ):
            ckpt.seen_queue_backlog_watermark = max(non_def_q, backlog_threshold)
            ckpt.unsnooze_role_members(pulses, "Experimenter")
            reasons.append(
                f"experiment_queue_backlog_pressure("
                f"queued={non_def_q},tier1_full={tier1_q},oldest_wait_s={oldest_q_s})"
            )
    elif non_def_q <= 1:
        ckpt.seen_queue_backlog_watermark = 0

    uses_eval = bool(int(q_metrics.get("uses_eval_pool") or 0))
    if uses_eval:
        elapsed_s = int(q_metrics.get("elapsed_seconds") or 0)
        formal_evals = int(q_metrics.get("formal_evaluations") or 0)
        tot_cost = float(q_metrics.get("total_cost_usd") or 0.0)
        is_coupled_rsi = bool(int(q_metrics.get("is_coupled_rsi") or 0))
        oversight_cost = (
            float(q_metrics.get("oversight_cost_usd") or 0.0) if not is_coupled_rsi else 0.0
        )
        excluded_self_cost = max(0.0, float(watchdog_own_cost_usd), oversight_cost)
        non_watchdog_cost = max(0.0, tot_cost - excluded_self_cost)
        off_pct = float(q_metrics.get("off_node_spend_share_pct") or 0.0)
        hw_idle_pct = float(q_metrics.get("eval_hardware_idle_pct") or 0.0)
        total_u = int(q_metrics.get("experiment_resource_units") or 0)
        eff_active_leases = max(
            0,
            int(active_leases_count),
            int(q_metrics.get("experimenting_nodes") or 0),
        )
        dilation = max(1.0, pacing.overhead_dilation) if pacing is not None else 1.0
        stall_window_s = max(180, pacing.cold_start_stall_seconds) if pacing is not None else 900
        if cost_budget_usd is not None and cost_budget_usd > 0.0:
            raw_step = min(cost_budget_usd * 0.15, math.sqrt(cost_budget_usd) * 1.2)
            spend_step: float | None = min(
                cost_budget_usd * 0.50,
                max(0.01, raw_step * dilation),
            )
        else:
            spend_step = None
        if formal_evals == 0 and eff_active_leases == 0:
            dilated_stall_s = max(180, round(stall_window_s * dilation))
            time_bucket = elapsed_s // dilated_stall_s
            spend_bucket = int(non_watchdog_cost // spend_step) if spend_step is not None else 0
            zero_bucket = max(spend_bucket, time_bucket)
            if zero_bucket >= 1 and zero_bucket > ckpt.seen_zero_eval_burn_watermark:
                ckpt.seen_zero_eval_burn_watermark = zero_bucket
                reasons.append(
                    f"zero_eval_burn_imbalance(formal_evals=0,cost=${non_watchdog_cost:.2f},elapsed={elapsed_s}s)"
                )
        elif formal_evals > 0:
            ckpt.seen_zero_eval_burn_watermark = 0

        imb_window_s = max(300, round(stall_window_s * dilation))
        imb_spend_bucket = (
            int(non_watchdog_cost // spend_step) if spend_step is not None else 0
        )
        imb_bucket = imb_spend_bucket + (elapsed_s // imb_window_s)
        has_nonzero_imbalance_spend = (
            non_watchdog_cost >= spend_step if spend_step is not None else non_watchdog_cost > 0.0
        )
        if (
            eff_active_leases == 0
            and elapsed_s >= imb_window_s
            and has_nonzero_imbalance_spend
            and off_pct >= 75.0
            and (total_u == 0 or hw_idle_pct > 90.0)
            and imb_bucket > ckpt.seen_off_node_imbalance_watermark
        ):
            ckpt.seen_off_node_imbalance_watermark = imb_bucket
            reasons.append(
                f"off_node_idle_hardware_imbalance(off_node={off_pct:.0f}%,"
                f"hw_idle={hw_idle_pct:.0f}%,cost=${non_watchdog_cost:.2f})"
            )

        active_explorers = [
            p
            for p in pulses
            if (p.role or "") == "Explorer"
            and p.state == "running"
            and (p.step or "").strip().lower() in ("implement_and_probe", "select_direction")
        ]
        unsnoozed_explorers = [
            p
            for p in active_explorers
            if not _is_member_step_snoozed(ckpt, p)
        ]
        if (
            baseline_settled
            and total_u > 0
            and free_u >= total_u
            and non_def_q == 0
            and unsnoozed_explorers
        ):
            est_cycle = pacing.estimated_node_cycle_seconds if pacing is not None else 180.0
            dilation = pacing.overhead_dilation if pacing is not None else 1.0
            h_scale = pacing.horizon_scale if pacing is not None else 1.0
            rem_time = pacing.remaining_time_seconds if pacing is not None else None
            tb = pacing.time_budget_seconds if pacing is not None else None
            min_actionable_rem = max(45.0, min(120.0, est_cycle * 0.45))
            has_time_to_act = rem_time is None or rem_time >= min_actionable_rem
            if tb is not None and rem_time is not None:
                horizon_grace = tb * (0.14 + 0.04 * h_scale)
                cycle_grace = est_cycle * 1.5
                base_grace = min(max(horizon_grace, cycle_grace), rem_time * 0.55)
                grace_s = max(90, round(min(base_grace * dilation, rem_time * 0.70)))
            else:
                grace_s = max(600, round(est_cycle * 1.5 * dilation))
            raw_own_elapsed = q_metrics.get("own_elapsed_seconds")
            own_elapsed_s = (
                int(raw_own_elapsed)
                if isinstance(raw_own_elapsed, int | float)
                and not isinstance(raw_own_elapsed, bool)
                and int(raw_own_elapsed) >= 0
                else elapsed_s
            )
            max_step_age = max(
                (
                    max(0, round(own_elapsed_s - float(p.turn_started_at_seconds)))
                    for p in unsnoozed_explorers
                    if p.turn_started_at_seconds is not None
                ),
                default=0,
            )
            prev_checkin_elapsed = ckpt.last_checkin_metrics.get(
                "own_elapsed_seconds",
                ckpt.last_checkin_metrics.get("elapsed_seconds"),
            )
            if (
                ckpt.checkin_history
                and isinstance(prev_checkin_elapsed, int | float)
                and not isinstance(prev_checkin_elapsed, bool)
            ):
                since_last_checkin = max(0.0, float(own_elapsed_s) - float(prev_checkin_elapsed))
            elif ckpt.checkin_history and ckpt.checkin_history[-1].wall_epoch > 0.0:
                since_last_checkin = max(0.0, time.time() - ckpt.checkin_history[-1].wall_epoch)
            else:
                since_last_checkin = float(grace_s)
            min_step_age = min(grace_s, max(90, round(grace_s * 0.45)))
            min_checkin_gap = max(60.0, round(grace_s * 0.55))
            stride_s = max(150, round(grace_s * max(1.0, dilation)))
            if (
                has_time_to_act
                and idle_empty_q_s >= grace_s
                and max_step_age >= min_step_age
                and since_last_checkin >= min_checkin_gap
                and (
                    ckpt.seen_idle_empty_hw_watermark == 0
                    or idle_empty_q_s >= ckpt.seen_idle_empty_hw_watermark + stride_s
                )
            ):
                ckpt.seen_idle_empty_hw_watermark = idle_empty_q_s
                rem_clause = f",remaining={int(rem_time)}s" if rem_time is not None else ""
                reasons.append(
                    f"idle_hardware_empty_queue_explorer_grind("
                    f"free_units={free_u}/{total_u},idle_seconds={idle_empty_q_s},"
                    f"max_explorer_step_s={max_step_age}{rem_clause})"
                )
        else:
            ckpt.seen_idle_empty_hw_watermark = 0
    return reasons


def _is_member_step_snoozed(
    ckpt: object,
    pulse: MemberInFlightPulse,
) -> bool:
    """Return whether `pulse` is explicitly step-snoozed on its current `(step, item_ids)` anchor."""
    from .checkpoint import SidecarWatchdogCheckpoint

    assert isinstance(ckpt, SidecarWatchdogCheckpoint)
    if not ckpt.snoozed_member_steps:
        return False
    cur_anchor = ((pulse.step or "").strip().lower(), list(pulse.item_ids))
    short = pulse.member.rsplit("/", 1)[-1]
    snooze_key = (
        pulse.member
        if pulse.member in ckpt.snoozed_member_steps
        else (short if short in ckpt.snoozed_member_steps else None)
    )
    return snooze_key is not None and ckpt.snoozed_member_steps[snooze_key] == cur_anchor


def _resolve_idle_eval_units(
    q_metrics: Mapping[str, int | float | str] | None,
    *,
    foundation_ready: bool,
) -> tuple[int, int]:
    """Return `(free_units, total_units)` when evaluation foundation is ready and queue is empty."""
    if q_metrics is None or not foundation_ready:
        return (0, 0)
    non_def_q = int(q_metrics.get("non_deferred_queued_nodes") or 0)
    total_u = int(q_metrics.get("experiment_resource_units") or 0)
    free_u = int(q_metrics.get("free_experiment_units") or 0)
    if non_def_q > 0 or total_u <= 0 or free_u <= 0:
        return (0, 0)
    return (free_u, total_u)


def _has_live_workers_or_experiments(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
    *,
    pulses: Sequence[MemberInFlightPulse] = (),
    has_active_items: bool | None = None,
    inner_dir: Path | None = None,
) -> bool:
    """Return whether non-Coordinator workers or queued/running experiments are active."""
    if has_active_items or any(
        (p.role or "").strip().lower() != "coordinator" and p.member != "global/coordinator"
        for p in pulses
    ):
        return True
    if workflow.attached_parent is not None:
        active_leases = getattr(
            getattr(workflow.attached_parent, "experiments", None), "active_leases", None
        )
        if isinstance(active_leases, Mapping) and active_leases:
            return True
    for candidate_dir in (inner_dir,) if has_active_items is not None else (target_dir, inner_dir):
        if candidate_dir is not None and candidate_dir.is_dir():
            snap = workflow.target_monitor.snapshot(str(candidate_dir))
            if snap is not None and (
                snap.live_running_worker_agents > 0
                or snap.experimenting_items > 0
                or snap.queued_items > 0
            ):
                return True
    return False


def _extract_parked_member(reason: str) -> str:
    """Extract `member=<workgroup>/<agent>` from `explorer_reported_no_viable_direction(...)`."""
    idx = reason.find("member=")
    if idx < 0:
        return ""
    tail = reason[idx + len("member=") :]
    end = min((pos for sep in (",", ")", ";") if (pos := tail.find(sep)) >= 0), default=len(tail))
    return normalize_watchdog_member_key(tail[:end])


def _coalesce_deferred_park_reason(
    deferred_reasons: list[str],
    new_reason: str,
    *,
    parked_member: str,
) -> None:
    """Coalesce repeated non-urgent `explorer_reported_no_viable_direction` entries per seat."""
    if parked_member:
        deferred_reasons[:] = [
            existing
            for existing in deferred_reasons
            if not (
                existing.startswith("explorer_reported_no_viable_direction(")
                and _extract_parked_member(existing) == parked_member
            )
        ]
    if new_reason not in deferred_reasons:
        deferred_reasons.append(new_reason)


def _should_buffer_single_slot_park(
    target_dir: Path,
    *,
    state_rows: Sequence[Mapping[str, object]],
    pulses: Sequence[MemberInFlightPulse],
    items: Sequence[ExplorationItem],
    deferred_reasons: Sequence[str],
    incoming_member: str,
) -> bool:
    """Return `True` when a non-urgent single-seat park occurs while peer seats/experiments remain active."""
    explorer_rows = [
        r
        for r in state_rows
        if r.get("role") == "Explorer"
        and str(r.get("state") or "").lower() not in ("retired", "failed")
    ]
    total_slots = max(len(explorer_rows), read_active_explorer_slot_count(target_dir))
    if total_slots <= 1:
        return False
    parked_members = {
        m
        for r in deferred_reasons
        if r.startswith("explorer_reported_no_viable_direction(")
        and (m := _extract_parked_member(r))
    }
    if incoming_member:
        parked_members.add(incoming_member)
    if len(parked_members) * 2 >= total_slots:
        return False
    return any(
        it.status in ("exploring", "queued_for_experiment", "experimenting") for it in items
    ) or any(
        p.member not in parked_members
        and (p.role or "") in ("Explorer", "Experimenter")
        and p.state == "running"
        for p in pulses
    )
