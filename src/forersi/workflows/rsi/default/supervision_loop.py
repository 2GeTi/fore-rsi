# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `RSI_STATE_GRAPH` evolution loop and spend-isolated 2-pass blind `Checker`.

Owns the `RsiStep` state graph, outer `Supervisor` sleep/diagnose/evolve orchestration, and fresh
zero-history 2-pass blind `Checker` verification (with zero USD spend leakage in Pass 2). Inner
session bootstrap and lifecycle live in `inner_sessions.py`; wake filtering, stagnation detection,
and first-lap `.workflow-switch` rollback recovery live in `inner_telemetry.py`.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    clean_checker_followup_notes,
    merge_checker_followup_into_causal_notes,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import effective_quota_auto_resume_enabled
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import resolve_session_proportional_pacing
from forersi.workflow_runtimes.monitoring.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
    count_settled_nodes_for_workflow_source,
    matches_workflow_source,
    normalize_workflow_source_targets,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.status_header import (
    build_checker_header,
    build_status_header,
)
from forersi.workflow_runtimes.runtime.loader import load_workflow_class_from_directory
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls, StateGraph, StepSpec
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflows.rsi.change_ledger import compute_directory_overlay_ledger

from .candidate_overlay import (
    resolve_open_checker_followup_notes,
    supervisor_principle_file_paths,
)
from .checkpoint import DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, InnerSleepBaseline
from .inner_bootstrap import (
    bootstrap_managed_inner_session_zero_token,
    build_inner_launch_defaults,
    build_inner_primary_paths,
)
from .inner_sessions import resolve_active_inner_dir
from .inner_telemetry import (
    compute_first_lap_slot_summary,
    derive_inner_verification_horizon_seconds,
    evaluate_inner_process_imbalance_wakeups,
    filter_macro_outer_wake_reasons,
    read_inner_full_evaluation_summary,
    read_inner_graduation_bytes,
    read_inner_kick_counts,
    read_inner_stagnation_watermarks,
    read_settled_non_baseline_count,
    recover_first_lap_switch_on_inner_fault,
    resolve_inner_active_workflow_info,
    revert_inner_workflow_if_active,
    sanitize_inner_context_for_blind_checker,
)
from .tools import (
    CheckerAgent,
    EvidenceAndDynamicsReview,
    SupervisionTurnDecision,
    SupervisorAgent,
    WorkflowCheckDecision,
)

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "RSI_STATE_GRAPH",
    "RsiStep",
    "can_complete_single_step_observation",
    "run_supervision_subflow",
]


_SUPPRESSED_POLL_BACKOFF_SECONDS: tuple[float, ...] = (2.5, 5.0, 15.0, 30.0)
_RESUME_STARTUP_GRACE_SECONDS = 15.0
_RESUME_STARTUP_MAX_WAIT_SECONDS = 30.0


class RsiStep(StrEnum):
    """Explicit small-step cognitive states for Workflow-layer `RsiDefaultWorkflow`."""

    BOOTSTRAP_BASELINE = "bootstrap_baseline"
    SLEEP_MONITOR_INNER = "sleep_monitor_inner"
    DIAGNOSE_INNER = "diagnose_inner"
    EVOLVE_OR_OBSERVE = "evolve_or_observe"
    BLIND_CHECK = "blind_check"


RSI_STATE_GRAPH: StateGraph[RsiStep] = StateGraph(
    "rsi-default/supervisor",
    (
        StepSpec(
            state=RsiStep.BOOTSTRAP_BASELINE,
            purpose="Register #0 workflow baseline and attach or launch the monitored inner task session.",
            template="supervisor/supervise.j2",
            exit_tools=frozenset({"submit_supervision_turn"}),
            allowed_next=frozenset({RsiStep.SLEEP_MONITOR_INNER, RsiStep.BLIND_CHECK}),
        ),
        StepSpec(
            state=RsiStep.SLEEP_MONITOR_INNER,
            purpose="Sleep at 0 LLM tokens until SessionMonitor fires a macro wave or structural inner inflection.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset({RsiStep.DIAGNOSE_INNER}),
        ),
        StepSpec(
            state=RsiStep.DIAGNOSE_INNER,
            purpose="Inspect the natural situational briefing and primary inner corpus, candidate source, and raw artifacts to observe in 1 step or scope workflow evolution.",
            template="supervisor/inspect_and_diagnose.j2",
            exit_tools=frozenset({"submit_evidence_and_dynamics_review"}),
            allowed_next=frozenset({RsiStep.SLEEP_MONITOR_INNER, RsiStep.EVOLVE_OR_OBSERVE}),
        ),
        StepSpec(
            state=RsiStep.EVOLVE_OR_OBSERVE,
            purpose="Observe healthy inner run or author delta-only workflow candidate and stage .workflow-switch.",
            template="supervisor/decide_turn.j2",
            exit_tools=frozenset({"submit_supervision_turn"}),
            allowed_next=frozenset(
                {
                    RsiStep.SLEEP_MONITOR_INNER,
                    RsiStep.DIAGNOSE_INNER,
                    RsiStep.BLIND_CHECK,
                }
            ),
        ),
        StepSpec(
            state=RsiStep.BLIND_CHECK,
            purpose="2-pass fresh cross-family blind Checker audit of candidate workflow craft and inner primary evidence.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset({RsiStep.SLEEP_MONITOR_INNER, RsiStep.DIAGNOSE_INNER}),
        ),
    ),
    reset_origins=frozenset({RsiStep.BOOTSTRAP_BASELINE, RsiStep.DIAGNOSE_INNER}),
)


# ------------------------------------------------------------------
# Primary state-driven supervision loop and 2-pass blind Checker
# ------------------------------------------------------------------


async def run_supervision_subflow(
    workflow: RsiDefaultWorkflow,
    workspace_id: str,
    *,
    resumed_inner_sessions: Sequence[str] = (),
) -> bool:
    """Drive `RsiDefaultWorkflow` across `RSI_STATE_GRAPH` with zero-token cold start and lazy macro wakeups.

    Called by `RsiDefaultWorkflow.run_lead_subflow`. Returns `True` when a verified whole-task stop
    condition or explicit session finalization settles cleanly, and `False` on pause/shutdown.

    Supervision loop:
        [direct co-evolution] --> 0-token `#0` seed + pre-seeded inner launch --> SLEEP_MONITOR_INNER
        [offline `--reference` / cold-start custom workflow] --> BOOTSTRAP_BASELINE (`Supervisor`)
            --> SLEEP_MONITOR_INNER (0-token sleep; wakes on `upstream_graduation.md`, repeated
                structural hitting-walls, overlay fault/horizon, inner exit, or full settled wave)
                +-- [first-lap overlay fault] --> `<1ms` `.workflow-switch` auto-rollback to stable
                +-> DIAGNOSE_INNER (primary corpus/source/artifacts -> submit_evidence_and_dynamics_review)
                    +-- requires_workflow_change=False & no pending candidate/stop --> SLEEP_MONITOR_INNER
                    +-> EVOLVE_OR_OBSERVE (create_workflow_candidate / switch_inner_workflow / settle)
                            +-- observe / retire_candidate --> SLEEP_MONITOR_INNER | DIAGNOSE_INNER
                            +-> promote_candidate / finish --> 2-pass spend-isolated BLIND_CHECK
                                                                   +-- approved --> mature + L3 graduation
                                                                   +-> rejected --> kick/rework -> DIAGNOSE_INNER
    """
    if await bootstrap_managed_inner_session_zero_token(workflow):
        workflow.checkpoint.pending_wake_reasons.clear()
        workflow.mark_prenode_cycle_settled()
        workflow.save_checkpoint()
        state = RsiStep.SLEEP_MONITOR_INNER
    elif (
        not workflow.exploration_pool.is_empty()
        and (workflow.has_live_running_inner_session() or bool(resumed_inner_sessions))
        and not workflow.checkpoint.pending_wake_reasons
        and not workflow.checkpoint.pending_feedback
        and not workflow.checkpoint.pending_closeout_due
    ):
        state = RsiStep.SLEEP_MONITOR_INNER
    else:
        has_bound_inner = bool(
            workflow.checkpoint.active_inner_session or workflow.checkpoint.managed_inner_sessions
        )
        state = (
            RsiStep.BOOTSTRAP_BASELINE
            if (workflow.exploration_pool.is_empty() or not has_bound_inner)
            else RsiStep.DIAGNOSE_INNER
        )

    initial_inner_dir = resolve_active_inner_dir(workflow)
    last_reviewed_kicks = read_inner_kick_counts(initial_inner_dir)
    last_reviewed_overlay_settled = (
        await asyncio.to_thread(
            count_settled_nodes_for_workflow_source,
            initial_inner_dir,
            workflow.checkpoint.first_lap_hypothesis.switched_workflow_dir,
        )
        if workflow.checkpoint.first_lap_hypothesis is not None
        else 0
    )
    pending_resumed_inners = {ref.strip() for ref in resumed_inner_sessions if ref and ref.strip()}
    wake_reasons = _drain_pending_outer_wake_reasons(workflow, ("initial_supervision_entry",))
    feedback: str | None = workflow.checkpoint.pending_feedback
    workflow.checkpoint.pending_feedback = None
    if feedback is not None:
        workflow.save_checkpoint()

    if workflow.checkpoint.pending_closeout_due:
        approved_resumed, resumed_feedback = await workflow.await_coordinator_closeout_verdict(
            candidate_id=workflow.checkpoint.pending_closeout_candidate_id,
            stop_condition=workflow.checkpoint.pending_closeout_stop_condition,
            evidence=workflow.checkpoint.pending_closeout_evidence or "Resumed RSI closeout audit.",
            summary=workflow.describe_pending_closeout_request(),
        )
        if approved_resumed:
            return True
        feedback = resumed_feedback
        workflow.checkpoint.pending_feedback = None
        wake_reasons = _drain_pending_outer_wake_reasons(
            workflow,
            ("coordinator_closeout_rejected",),
        )
        state = RsiStep.DIAGNOSE_INNER

    while (
        not workflow.shutting_down
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        rev = workflow.task.current_task
        assert rev is not None

        if state == RsiStep.SLEEP_MONITOR_INNER:
            if workflow.has_pending_lead_wakeup():
                workflow.operator_interrupt.clear()
                wake_reasons = _drain_pending_outer_wake_reasons(workflow, ("operator_steering",))
                feedback = workflow.checkpoint.pending_feedback
                workflow.checkpoint.pending_feedback = None
                RSI_STATE_GRAPH.validate_transition(state, RsiStep.DIAGNOSE_INNER)
                state = RsiStep.DIAGNOSE_INNER
                workflow.checkpoint.current_stage = state.value
                workflow.save_checkpoint()
                continue

            workflow.checkpoint.current_stage = RsiStep.SLEEP_MONITOR_INNER.value
            workflow.save_checkpoint()
            workflow.operator_interrupt.clear()
            workflow.publish_agent_states()
            await sync_workflow_sidebar_panes(workflow)
            sleep_inner_dir = resolve_active_inner_dir(workflow)
            pre_sleep_snap = (
                await workflow.inner_monitor.snapshot_async(
                    workflow.checkpoint.active_inner_session
                )
                if workflow.checkpoint.active_inner_session
                else None
            )
            outer_pacing = await asyncio.to_thread(
                resolve_session_proportional_pacing,
                workflow.session_directory,
                active_seconds=workflow.task.elapsed_seconds,
                node_duration_p50_seconds=(
                    pre_sleep_snap.settled_node_p50_seconds
                    if pre_sleep_snap is not None and pre_sleep_snap.settled_node_p50_seconds > 0
                    else None
                ),
                companion_session_directory=sleep_inner_dir,
            )
            pacing_refreshed_at = monotonic()
            has_pending_overlay_observation = (
                workflow.checkpoint.first_lap_hypothesis is not None
                or bool(workflow.checkpoint.observing_candidate_id)
            )
            inner_healthy_running = (
                pre_sleep_snap is not None and pre_sleep_snap.state == WorkflowState.RUNNING.value
            )
            active_ref = (workflow.checkpoint.active_inner_session or "").strip()
            active_snap_name = pre_sleep_snap.session_name if pre_sleep_snap is not None else ""
            inner_resume_starting = bool(
                pre_sleep_snap is not None
                and pre_sleep_snap.state == WorkflowState.STOPPED.value
                and pending_resumed_inners
                and (
                    (active_ref and active_ref in pending_resumed_inners)
                    or (active_snap_name and active_snap_name in pending_resumed_inners)
                )
            )
            pending_resumed_inners.clear()

            last_review_elapsed = workflow.checkpoint.last_review_completed_elapsed_seconds
            sleep_anchor_dirty = False
            if workflow.checkpoint.sleep_started_elapsed_seconds is None:
                if last_review_elapsed is not None:
                    workflow.checkpoint.sleep_started_elapsed_seconds = last_review_elapsed
                elif workflow.checkpoint.supervisor_review_number == 0:
                    workflow.checkpoint.sleep_started_elapsed_seconds = 0.0
                else:
                    workflow.checkpoint.sleep_started_elapsed_seconds = round(
                        float(workflow.task.elapsed_seconds), 3
                    )
                sleep_anchor_dirty = True
            current_settled_entry = read_settled_non_baseline_count(sleep_inner_dir)
            if workflow.checkpoint.last_stagnation_settled_count > current_settled_entry:
                workflow.checkpoint.last_stagnation_settled_count = current_settled_entry
                sleep_anchor_dirty = True
            if sleep_anchor_dirty:
                workflow.save_checkpoint()

            elapsed_since_last_review = (
                max(0.0, float(workflow.task.elapsed_seconds) - float(last_review_elapsed))
                if last_review_elapsed is not None
                else None
            )
            sleep_anchor_elapsed = (
                last_review_elapsed
                if last_review_elapsed is not None
                else workflow.checkpoint.sleep_started_elapsed_seconds
            )
            elapsed_for_horizon = (
                max(0.0, float(workflow.task.elapsed_seconds) - float(sleep_anchor_elapsed))
                if sleep_anchor_elapsed is not None
                else 0.0
            )
            in_outer_cooldown = (
                elapsed_since_last_review is not None
                and elapsed_since_last_review < outer_pacing.outer_min_review_gap_seconds
            )
            cur_grad_bytes = read_inner_graduation_bytes(sleep_inner_dir)
            if (
                cur_grad_bytes > workflow.checkpoint.last_reviewed_graduation_bytes
                and not in_outer_cooldown
                and not has_pending_overlay_observation
            ):
                wake_reasons = ["inner_upstream_graduation_updated"]
                feedback = workflow.checkpoint.pending_feedback
                workflow.checkpoint.pending_feedback = None
                workflow.save_checkpoint()
                RSI_STATE_GRAPH.validate_transition(state, RsiStep.DIAGNOSE_INNER)
                state = RsiStep.DIAGNOSE_INNER
                continue

            p50_sec = (
                pre_sleep_snap.settled_node_p50_seconds
                if pre_sleep_snap is not None and pre_sleep_snap.settled_node_p50_seconds > 0
                else None
            )
            default_wave = workflow.default_outer_wave_events(
                sleep_inner_dir,
                node_duration_p50_seconds=p50_sec,
            )
            configured_wave = workflow.checkpoint.wake_after_inner_events
            if configured_wave is None or (
                p50_sec is not None
                and configured_wave == DEFAULT_OUTER_WAKE_EVENTS
                and default_wave < DEFAULT_OUTER_WAKE_EVENTS
            ):
                macro_wave_target = default_wave
            else:
                macro_wave_target = max(MIN_OUTER_WAKE_EVENTS, configured_wave)
            configured_check_sec = int(workflow.checkpoint.next_check_after_seconds or 0)
            stopped_cap = float(max(30, min(configured_check_sec or 300, 300)))
            active_hyp_for_horizon = workflow.checkpoint.first_lap_hypothesis
            explicit_verif_horizon = (
                int(active_hyp_for_horizon.verification_horizon_sec)
                if active_hyp_for_horizon is not None
                and active_hyp_for_horizon.verification_horizon_sec is not None
                and active_hyp_for_horizon.verification_horizon_sec > 0
                else 0
            )
            if has_pending_overlay_observation:
                desired_verif = (
                    configured_check_sec
                    or explicit_verif_horizon
                    or outer_pacing.outer_verification_horizon_seconds
                )
                normal_horizon_sec: float | None = float(
                    max(
                        round(outer_pacing.outer_min_review_gap_seconds),
                        desired_verif,
                    )
                )
            elif configured_check_sec > 0:
                normal_horizon_sec = outer_pacing.resolve_outer_check_horizon_seconds(
                    configured_check_sec
                )
            else:
                normal_horizon_sec = None

            sleep_baselines: dict[str, SessionSnapshot] = {}
            (
                pre_sleep_settled,
                last_reviewed_kicks,
                last_reviewed_overlay_settled,
            ) = await _sync_sleep_baselines(
                workflow,
                sleep_baselines=sleep_baselines,
                active_snap=pre_sleep_snap,
                sleep_inner_dir=sleep_inner_dir,
                last_reviewed_kicks=last_reviewed_kicks,
                last_reviewed_overlay_settled=last_reviewed_overlay_settled,
                prune_stale=True,
            )
            cooldown_remaining = (
                max(0.0, outer_pacing.outer_min_review_gap_seconds - elapsed_since_last_review)
                if elapsed_since_last_review is not None
                else 0.0
            )
            sleep_started_monotonic = monotonic()
            if inner_healthy_running or inner_resume_starting:
                if normal_horizon_sec is None:
                    sleep_deadline: float | None = None
                else:
                    remaining_horizon = max(0.0, normal_horizon_sec - elapsed_for_horizon)
                    if in_outer_cooldown:
                        remaining_horizon = max(remaining_horizon, cooldown_remaining)
                    if inner_resume_starting:
                        remaining_horizon = max(remaining_horizon, _RESUME_STARTUP_GRACE_SECONDS)
                    sleep_deadline = sleep_started_monotonic + remaining_horizon
            else:
                due_horizon = normal_horizon_sec if normal_horizon_sec is not None else stopped_cap
                remaining_horizon = min(stopped_cap, max(0.0, due_horizon - elapsed_for_horizon))
                if in_outer_cooldown:
                    remaining_horizon = max(remaining_horizon, cooldown_remaining)
                sleep_deadline = sleep_started_monotonic + remaining_horizon

            macro_reasons: list[str] = []
            suppressed_backoff_index = 0
            while not macro_reasons:
                cur_snap = (
                    await workflow.inner_monitor.snapshot_async(
                        workflow.checkpoint.active_inner_session
                    )
                    if workflow.checkpoint.active_inner_session
                    else None
                )
                sleep_inner_dir = resolve_active_inner_dir(workflow)
                (
                    pre_sleep_settled,
                    last_reviewed_kicks,
                    last_reviewed_overlay_settled,
                ) = await _sync_sleep_baselines(
                    workflow,
                    sleep_baselines=sleep_baselines,
                    active_snap=cur_snap,
                    sleep_inner_dir=sleep_inner_dir,
                    last_reviewed_kicks=last_reviewed_kicks,
                    last_reviewed_overlay_settled=last_reviewed_overlay_settled,
                    prune_stale=False,
                )
                active_hyp = workflow.checkpoint.first_lap_hypothesis
                if monotonic() - pacing_refreshed_at >= 60.0:
                    outer_pacing = await asyncio.to_thread(
                        resolve_session_proportional_pacing,
                        workflow.session_directory,
                        active_seconds=workflow.task.elapsed_seconds,
                        node_duration_p50_seconds=(
                            cur_snap.settled_node_p50_seconds
                            if cur_snap is not None and cur_snap.settled_node_p50_seconds > 0
                            else None
                        ),
                        companion_session_directory=sleep_inner_dir,
                    )
                    pacing_refreshed_at = monotonic()
                last_review_elapsed = workflow.checkpoint.last_review_completed_elapsed_seconds
                cooldown_remaining_now = (
                    max(
                        0.0,
                        outer_pacing.outer_min_review_gap_seconds
                        - max(
                            0.0, float(workflow.task.elapsed_seconds) - float(last_review_elapsed)
                        ),
                    )
                    if last_review_elapsed is not None
                    else 0.0
                )
                in_cooldown_now = cooldown_remaining_now > 0.0

                if inner_resume_starting:
                    elapsed_now_for_horizon = (
                        max(0.0, float(workflow.task.elapsed_seconds) - float(sleep_anchor_elapsed))
                        if sleep_anchor_elapsed is not None
                        else 0.0
                    )
                    if cur_snap is not None and cur_snap.state == WorkflowState.RUNNING.value:
                        inner_resume_starting = False
                        if normal_horizon_sec is None:
                            sleep_deadline = None
                        else:
                            rem_live = max(0.0, normal_horizon_sec - elapsed_now_for_horizon)
                            if in_cooldown_now:
                                rem_live = max(rem_live, cooldown_remaining_now)
                            sleep_deadline = monotonic() + rem_live
                    elif monotonic() - sleep_started_monotonic >= _RESUME_STARTUP_MAX_WAIT_SECONDS:
                        inner_resume_starting = False
                        due_horizon = (
                            normal_horizon_sec if normal_horizon_sec is not None else stopped_cap
                        )
                        rem_stopped = min(
                            stopped_cap, max(0.0, due_horizon - elapsed_now_for_horizon)
                        )
                        if in_cooldown_now:
                            rem_stopped = max(rem_stopped, cooldown_remaining_now)
                        sleep_deadline = monotonic() + rem_stopped

                remaining_seconds: float | None = None
                deadline_due = False
                if sleep_deadline is not None:
                    remaining_seconds = sleep_deadline - monotonic()
                    if remaining_seconds <= 0.5:
                        if (
                            cur_snap is not None
                            and cur_snap.state == WorkflowState.RUNNING.value
                            and not cur_snap.baseline_settled
                            and not has_pending_overlay_observation
                            and workflow.task.elapsed_seconds
                            < float(outer_pacing.cold_start_stall_seconds)
                        ):
                            sleep_deadline = monotonic() + max(
                                60.0,
                                float(outer_pacing.cold_start_stall_seconds)
                                - workflow.task.elapsed_seconds,
                            )
                            continue
                        if in_cooldown_now:
                            sleep_deadline = monotonic() + cooldown_remaining_now
                            remaining_seconds = cooldown_remaining_now
                        else:
                            deadline_due = True

                poll_window = (
                    0.2
                    if deadline_due
                    else (min(remaining_seconds, 30.0) if remaining_seconds is not None else 30.0)
                )
                _, raw_reasons = await workflow.inner_monitor.wait_for_wakeup(
                    workflow.checkpoint.active_inner_session,
                    extra_session_refs=workflow.checkpoint.managed_inner_sessions,
                    baselines=sleep_baselines,
                    timeout_seconds=poll_window,
                    wake_after_events=macro_wave_target,
                    min_routine_interval_seconds=cooldown_remaining_now,
                    wake_on_upstream_graduation=(
                        not in_cooldown_now and not has_pending_overlay_observation
                    ),
                    wake_on_stagnation_streaks=True,
                    wake_on_mature_settlement=not has_pending_overlay_observation,
                    stall_threshold=macro_wave_target,
                    wake_on_watchdog_reports=False,
                    wake_on_inflight_pulses=False,
                    include_stage_delta=False,
                    overlay_workflow_dir=(
                        active_hyp.switched_workflow_dir if active_hyp is not None else None
                    ),
                    overlay_settled_baseline=(
                        last_reviewed_overlay_settled if active_hyp is not None else None
                    ),
                    interrupt_event=workflow.operator_interrupt,
                    on_poll=workflow.refresh_combined_budget_usage_async,
                )
                if (
                    workflow.shutting_down
                    or workflow.stop_requested.is_set()
                    or workflow.task.should_stop
                ):
                    return False
                if workflow.operator_interrupt.is_set():
                    workflow.operator_interrupt.clear()
                suppressed_non_timeout_reasons = bool(
                    raw_reasons and raw_reasons != ["scheduled_check_window"]
                )
                if (
                    raw_reasons == ["scheduled_check_window"]
                    and not deadline_due
                    and (sleep_deadline is None or monotonic() < sleep_deadline - 0.5)
                ):
                    raw_reasons = []
                if any("inner_session_stopped" in r for r in raw_reasons):
                    await workflow.refresh_combined_budget_usage_async(force=True)
                    if (
                        workflow.shutting_down
                        or workflow.stop_requested.is_set()
                        or workflow.task.should_stop
                    ):
                        return False
                resolved_raw_reasons = _drain_pending_outer_wake_reasons(workflow, raw_reasons)
                sleep_inner_dir = resolve_active_inner_dir(workflow)
                spend_snapshot = workflow.combined_spend_telemetry()
                (
                    imbalance_reasons,
                    next_zero_eval_bucket,
                    next_imbalance_bucket,
                    next_det_fault_reason,
                    next_stalled_queue_bucket,
                ) = await asyncio.to_thread(
                    evaluate_inner_process_imbalance_wakeups,
                    workflow,
                    sleep_inner_dir,
                    pacing=outer_pacing,
                    spend_telemetry=spend_snapshot,
                    last_zero_eval_burn_bucket=workflow.checkpoint.last_zero_eval_burn_bucket,
                    last_process_imbalance_bucket=workflow.checkpoint.last_process_imbalance_bucket,
                    last_deterministic_fault_reason=(
                        workflow.checkpoint.last_inner_deterministic_fault_reason
                    ),
                    last_stalled_queue_bucket=workflow.checkpoint.last_inner_stalled_queue_bucket,
                )
                if imbalance_reasons:
                    resolved_raw_reasons = list(
                        dict.fromkeys([*resolved_raw_reasons, *imbalance_reasons])
                    )
                if deadline_due and "scheduled_check_window" not in resolved_raw_reasons:
                    resolved_raw_reasons.append("scheduled_check_window")
                post_wait_review_elapsed = (
                    workflow.checkpoint.last_review_completed_elapsed_seconds
                )
                in_cooldown_after_wait = (
                    post_wait_review_elapsed is not None
                    and max(
                        0.0,
                        float(workflow.task.elapsed_seconds) - float(post_wait_review_elapsed),
                    )
                    < outer_pacing.outer_min_review_gap_seconds
                )
                (
                    macro_reasons,
                    next_stagnation_settled_count,
                    next_self_retire_watermark,
                ) = filter_macro_outer_wake_reasons(
                    resolved_raw_reasons,
                    workflow=workflow,
                    inner_dir=sleep_inner_dir,
                    pre_sleep_settled=pre_sleep_settled,
                    last_reviewed_kicks=last_reviewed_kicks,
                    last_stagnation_settled_count=workflow.checkpoint.last_stagnation_settled_count,
                    last_self_retire_escalation_watermark=(
                        workflow.checkpoint.last_self_retire_escalation_watermark
                    ),
                    in_outer_cooldown=in_cooldown_after_wait,
                )
                watermarks_changed = False
                if (
                    next_stagnation_settled_count
                    != workflow.checkpoint.last_stagnation_settled_count
                ):
                    workflow.checkpoint.last_stagnation_settled_count = (
                        next_stagnation_settled_count
                    )
                    watermarks_changed = True
                if (
                    next_self_retire_watermark
                    != workflow.checkpoint.last_self_retire_escalation_watermark
                ):
                    workflow.checkpoint.last_self_retire_escalation_watermark = (
                        next_self_retire_watermark
                    )
                    watermarks_changed = True
                if next_zero_eval_bucket == 0:
                    if workflow.checkpoint.last_zero_eval_burn_bucket != 0:
                        workflow.checkpoint.last_zero_eval_burn_bucket = 0
                        watermarks_changed = True
                elif (
                    next_zero_eval_bucket is not None
                    and workflow.checkpoint.last_zero_eval_burn_bucket != next_zero_eval_bucket
                    and any(r.startswith("inner_zero_eval_burn(") for r in macro_reasons)
                ):
                    workflow.checkpoint.last_zero_eval_burn_bucket = next_zero_eval_bucket
                    watermarks_changed = True
                if (
                    next_imbalance_bucket is not None
                    and workflow.checkpoint.last_process_imbalance_bucket != next_imbalance_bucket
                    and any(r.startswith("inner_process_imbalance(") for r in macro_reasons)
                ):
                    workflow.checkpoint.last_process_imbalance_bucket = next_imbalance_bucket
                    watermarks_changed = True
                if (
                    next_det_fault_reason is not None
                    and workflow.checkpoint.last_inner_deterministic_fault_reason
                    != next_det_fault_reason
                    and (
                        next_det_fault_reason == ""
                        or any(r.startswith("inner_deterministic_eval_fault(") for r in macro_reasons)
                    )
                ):
                    workflow.checkpoint.last_inner_deterministic_fault_reason = next_det_fault_reason
                    watermarks_changed = True
                if (
                    next_stalled_queue_bucket is not None
                    and workflow.checkpoint.last_inner_stalled_queue_bucket
                    != next_stalled_queue_bucket
                    and (
                        next_stalled_queue_bucket == 0
                        or any(r.startswith("inner_stalled_experiment_queue(") for r in macro_reasons)
                    )
                ):
                    workflow.checkpoint.last_inner_stalled_queue_bucket = next_stalled_queue_bucket
                    watermarks_changed = True
                if watermarks_changed and not macro_reasons:
                    workflow.save_checkpoint()
                if not macro_reasons and suppressed_non_timeout_reasons:
                    backoff_sec = _SUPPRESSED_POLL_BACKOFF_SECONDS[
                        min(suppressed_backoff_index, len(_SUPPRESSED_POLL_BACKOFF_SECONDS) - 1)
                    ]
                    suppressed_backoff_index += 1
                    pace_sleep = (
                        min(backoff_sec, max(0.2, sleep_deadline - monotonic()))
                        if sleep_deadline is not None
                        else backoff_sec
                    )
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            workflow.wait_for_first_signal(
                                workflow.operator_interrupt.wait(),
                                workflow.stop_requested.wait(),
                                workflow.task.wait_for_stop(),
                            ),
                            timeout=pace_sleep,
                        )
                elif not suppressed_non_timeout_reasons:
                    suppressed_backoff_index = 0

            woken_inner_dir = resolve_active_inner_dir(workflow)
            last_reviewed_kicks = read_inner_kick_counts(woken_inner_dir)
            wake_reasons = macro_reasons
            rollback_notice = await recover_first_lap_switch_on_inner_fault(
                workflow,
                woken_inner_dir,
                wake_reasons,
            )
            if rollback_notice:
                await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
            pending_fb = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = None
            feedback = "\n\n".join(part for part in (rollback_notice, pending_fb) if part) or None
            RSI_STATE_GRAPH.validate_transition(state, RsiStep.DIAGNOSE_INNER)
            state = RsiStep.DIAGNOSE_INNER
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            continue

        if workflow.checkpoint.pending_wake_reasons:
            wake_reasons = _drain_pending_outer_wake_reasons(workflow, wake_reasons)
            workflow.save_checkpoint()

        supervisor = await workflow.ensure_lead_member(workspace_id)
        supervisor.refresh_system_prompt()
        inner_dir = resolve_active_inner_dir(workflow)
        pulses = (
            await workflow.inner_monitor.sample_inflight_pulses_async(
                workflow.checkpoint.active_inner_session
            )
            if workflow.checkpoint.active_inner_session
            else ()
        )
        first_lap_summary = compute_first_lap_slot_summary(
            inner_dir, workflow.checkpoint.first_lap_hypothesis
        )
        rsi_principle_paths = [
            operator_intent_file_path(workflow.session_directory),
            *supervisor_principle_file_paths(),
        ]
        inner_header = (
            await asyncio.to_thread(
                build_status_header,
                inner_dir,
                pulses=pulses,
                wake_reasons=wake_reasons,
                first_lap_summary=first_lap_summary,
                principle_reanchor_paths=[str(p) for p in rsi_principle_paths],
            )
            if inner_dir is not None
            else ""
        )
        user_hdr = workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": supervisor.workgroup.workgroup_name,
                "viewer_member": supervisor.get_full_name(),
            },
        )
        output_root = workflow.session_directory.parent.resolve()
        inner_snap = (
            await workflow.inner_monitor.snapshot_async(workflow.checkpoint.active_inner_session)
            if workflow.checkpoint.active_inner_session
            else None
        )
        coord_transcript_paths: list[str] = []
        if inner_dir is not None:
            from forersi.workflow_runtimes.exploration_pool.operator_intent import (
                coordinator_transcript_paths,
            )

            coord_transcript_paths = list(coordinator_transcript_paths(inner_dir))
        intent_path = operator_intent_file_path(workflow.session_directory)
        _, inner_full_eval_durations = read_inner_full_evaluation_summary(inner_dir)
        register_reanchor_due = supervisor.reanchor_due
        compacted_now = supervisor.compaction_reanchor_due
        refresh_reason_stage1 = supervisor.principles_refresh_reason(state.value)
        is_diagnose_cycle = state != RsiStep.BOOTSTRAP_BASELINE
        next_review_num = (
            workflow.checkpoint.supervisor_review_number + 1
            if is_diagnose_cycle
            else workflow.checkpoint.supervisor_review_number
        )
        active_cadence = workflow.effective_exploration_policy(inner_dir)
        base_refl_interval = active_cadence.watchdog_reflection_interval
        diag_pacing = await asyncio.to_thread(
            resolve_session_proportional_pacing,
            workflow.session_directory,
            active_seconds=workflow.task.elapsed_seconds,
            companion_session_directory=inner_dir,
        )
        refl_interval = (
            max(base_refl_interval, round(base_refl_interval * diag_pacing.outer_overhead_dilation))
            if base_refl_interval > 0 and diag_pacing.outer_overhead_dilation > 1.2
            else base_refl_interval
        )
        is_owner_reflection_turn = (
            is_diagnose_cycle
            and refl_interval > 0
            and next_review_num > 0
            and next_review_num % refl_interval == 0
        )
        reflection_cycle_number = (
            next_review_num // refl_interval if is_owner_reflection_turn else 0
        )
        launch_defaults = await asyncio.to_thread(build_inner_launch_defaults, workflow)
        active_wf_label, active_wf_item = await asyncio.to_thread(
            resolve_inner_active_workflow_info, workflow, inner_dir, inner_snap
        )
        active_wf_followups = await asyncio.to_thread(
            resolve_open_checker_followup_notes,
            workflow,
            active_item=active_wf_item,
        )
        common_ctx: dict[str, Any] = {
            "revision": rev.revision_number,
            "supervisor_review_number": next_review_num,
            "watchdog_reflection_interval": refl_interval,
            "is_owner_reflection_turn": is_owner_reflection_turn,
            "reflection_cycle_number": reflection_cycle_number,
            "task_file": rev.revision_file_path.resolve(),
            "output_directory": output_root,
            "active_inner_session": workflow.checkpoint.active_inner_session,
            "active_inner_workflow_label": active_wf_label,
            "active_workflow_followup_notes": active_wf_followups,
            "managed_inner_sessions": workflow.checkpoint.managed_inner_sessions,
            "auto_resume_on_quota_reset": bool(
                workflow.config.auto_resume_on_quota_reset
                or effective_quota_auto_resume_enabled(workflow.session_directory)
            ),
            "inner_launch_defaults": launch_defaults,
            "inner_primary_paths": build_inner_primary_paths(inner_dir),
            "inner_full_eval_durations": inner_full_eval_durations,
            "observing_candidate_id": workflow.checkpoint.observing_candidate_id,
            "first_lap_hypothesis": first_lap_summary,
            "compaction_reanchor_due": compacted_now,
            "principles_refresh_due": refresh_reason_stage1 is not None,
            "principles_refresh_reason": refresh_reason_stage1 or "",
            "principle_reanchor_paths": rsi_principle_paths,
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "pool_items": workflow.exploration_pool.list(),
            "spend_telemetry": workflow.combined_spend_telemetry(),
            "budget_status": workflow.combined_spend_telemetry(),
            "workspaces_directory": workflow.workspaces_directory.resolve(),
            "stop_conditions": list(rev.task_submission.constraints.stop_conditions),
            "inner_snapshot": inner_snap.to_dict() if inner_snap is not None else None,
            "coordinator_transcript_paths": coord_transcript_paths,
            "operator_intent_path": intent_path,
            "operator_intent_exists": intent_path.is_file(),
            "inner_telemetry_header": inner_header,
        }

        try:
            if state == RsiStep.BOOTSTRAP_BASELINE:
                workflow.checkpoint.current_stage = RsiStep.BOOTSTRAP_BASELINE.value
                workflow.save_checkpoint()
                supervisor.pending_turn_decision = None
                body = workflow.render_role_prompt(
                    "supervisor/supervise.j2",
                    {
                        **common_ctx,
                        "create_tool": "create_workflow_candidate",
                        "tool": "submit_supervision_turn",
                    },
                )
                bootstrap_prompt = await asyncio.to_thread(
                    append_rsi_working_register,
                    merge_prompts([user_hdr, body]),
                    workflow=workflow,
                    supervisor=supervisor,
                    step_label=RsiStep.BOOTSTRAP_BASELINE.value,
                    inner_dir=inner_dir,
                    compaction_reanchor_due=register_reanchor_due,
                    feedback=feedback,
                )
                ok_boot = await supervisor.request_submission(
                    bootstrap_prompt,
                    RSI_STATE_GRAPH.get(RsiStep.BOOTSTRAP_BASELINE).expected_tool_calls(),
                    retry_prompt=(
                        "Your visible analysis is already in context: register `#0` via "
                        "`create_workflow_candidate` if not yet created and call "
                        "`submit_supervision_turn` directly now without repeating your prose."
                    ),
                )
                decision = supervisor.pending_turn_decision
                if not ok_boot or decision is None:
                    raise AgentStepSubmissionError(
                        f"{supervisor.get_full_name()} did not call `submit_supervision_turn` in `{RsiStep.BOOTSTRAP_BASELINE}`.",
                        agent=supervisor,
                        step=RsiStep.BOOTSTRAP_BASELINE.value,
                    )
            else:
                workflow.checkpoint.current_stage = RsiStep.DIAGNOSE_INNER.value
                workflow.save_checkpoint()
                supervisor.current_review = None
                s1_body = workflow.render_role_prompt(
                    "supervisor/inspect_and_diagnose.j2",
                    {
                        **common_ctx,
                        "step_tool": "submit_evidence_and_dynamics_review",
                    },
                )
                s1_prompt = await asyncio.to_thread(
                    append_rsi_working_register,
                    merge_prompts([user_hdr, s1_body]),
                    workflow=workflow,
                    supervisor=supervisor,
                    step_label=RsiStep.DIAGNOSE_INNER.value,
                    inner_dir=inner_dir,
                    compaction_reanchor_due=register_reanchor_due,
                    feedback=feedback,
                )
                ok_s1 = await supervisor.request_submission(
                    s1_prompt,
                    RSI_STATE_GRAPH.get(RsiStep.DIAGNOSE_INNER).expected_tool_calls(),
                    retry_prompt=(
                        "Your visible diagnosis is already in context: call "
                        "`submit_evidence_and_dynamics_review` directly now without repeating "
                        "your prose."
                    ),
                )
                review = supervisor.current_review
                if not ok_s1 or review is None:
                    raise AgentStepSubmissionError(
                        f"{supervisor.get_full_name()} did not call `submit_evidence_and_dynamics_review` in `{RsiStep.DIAGNOSE_INNER}`.",
                        agent=supervisor,
                        step=RsiStep.DIAGNOSE_INNER.value,
                    )
                workflow.checkpoint.last_reviewed_graduation_bytes = read_inner_graduation_bytes(
                    inner_dir
                )
                (
                    workflow.checkpoint.last_stagnation_settled_count,
                    workflow.checkpoint.last_self_retire_escalation_watermark,
                ) = await asyncio.to_thread(read_inner_stagnation_watermarks, inner_dir)
                last_reviewed_kicks = read_inner_kick_counts(inner_dir)
                last_reviewed_overlay_settled = (
                    await asyncio.to_thread(
                        count_settled_nodes_for_workflow_source,
                        inner_dir,
                        workflow.checkpoint.first_lap_hypothesis.switched_workflow_dir,
                    )
                    if workflow.checkpoint.first_lap_hypothesis is not None
                    else 0
                )
                if can_complete_single_step_observation(
                    workflow,
                    supervisor,
                    review,
                    inner_dir=inner_dir,
                    inner_snap=inner_snap,
                ):
                    _clear_settled_or_baseline_active_candidate(workflow, supervisor)
                    workflow.checkpoint.supervisor_review_number = next_review_num
                    if review.next_check_after_seconds is not None:
                        workflow.checkpoint.next_check_after_seconds = (
                            review.next_check_after_seconds
                        )
                    elif workflow.checkpoint.first_lap_hypothesis is None:
                        workflow.checkpoint.next_check_after_seconds = (
                            await asyncio.to_thread(
                                derive_inner_verification_horizon_seconds, workflow, inner_dir
                            )
                            or diag_pacing.outer_verification_horizon_seconds
                        )
                    workflow.checkpoint.wake_after_inner_events = review.wake_after_inner_events
                    _mark_review_sleep_boundary(workflow)
                    feedback = None
                    RSI_STATE_GRAPH.validate_transition(
                        RsiStep.DIAGNOSE_INNER, RsiStep.SLEEP_MONITOR_INNER
                    )
                    state = RsiStep.SLEEP_MONITOR_INNER
                    workflow.mark_prenode_cycle_settled()
                    workflow.checkpoint.current_stage = state.value
                    workflow.save_checkpoint()
                    await workflow.rotate_lead_if_needed(
                        supervisor,
                        allow_active_worktree_relay=True,
                        relay_briefing=build_supervisor_observe_briefing(
                            workflow, inner_dir=inner_dir
                        ),
                    )
                    continue

                RSI_STATE_GRAPH.validate_transition(
                    RsiStep.DIAGNOSE_INNER, RsiStep.EVOLVE_OR_OBSERVE
                )
                state = RsiStep.EVOLVE_OR_OBSERVE
                workflow.checkpoint.current_stage = state.value
                workflow.save_checkpoint()

                supervisor.pending_turn_decision = None
                register_stage2 = supervisor.reanchor_due
                compacted_stage2 = supervisor.compaction_reanchor_due
                refresh_stage2 = supervisor.principles_refresh_reason(
                    RsiStep.EVOLVE_OR_OBSERVE.value
                )
                s2_ctx = {
                    **common_ctx,
                    "compaction_reanchor_due": compacted_stage2,
                    "principles_refresh_due": refresh_stage2 is not None,
                    "principles_refresh_reason": refresh_stage2 or "",
                }
                s2_body = workflow.render_role_prompt(
                    "supervisor/decide_turn.j2",
                    {
                        **s2_ctx,
                        "review": supervisor.current_review,
                        "step1_review": supervisor.current_review,
                        "review_path": workflow.shared_directory / "latest_rsi_review.md",
                        "requires_workflow_change": bool(
                            supervisor.current_review
                            and supervisor.current_review.requires_workflow_change
                        ),
                        "create_tool": "create_workflow_candidate",
                        "tool": "submit_supervision_turn",
                    },
                )
                s2_prompt = await asyncio.to_thread(
                    append_rsi_working_register,
                    s2_body,
                    workflow=workflow,
                    supervisor=supervisor,
                    step_label=RsiStep.EVOLVE_OR_OBSERVE.value,
                    inner_dir=inner_dir,
                    compaction_reanchor_due=register_stage2,
                    feedback=feedback,
                )
                ok_s2 = await supervisor.request_submission(
                    s2_prompt,
                    ExpectedToolCalls(
                        step="evolve_or_observe",
                        tools=frozenset({"submit_supervision_turn"}),
                    ),
                    retry_prompt=(
                        "Your visible analysis is already in context: call "
                        "`submit_supervision_turn` directly now without repeating your prose."
                    ),
                )
                decision = supervisor.pending_turn_decision
                if not ok_s2 or decision is None:
                    raise AgentStepSubmissionError(
                        f"{supervisor.get_full_name()} did not call `submit_supervision_turn` in `{RsiStep.EVOLVE_OR_OBSERVE}`.",
                        agent=supervisor,
                        step=RsiStep.EVOLVE_OR_OBSERVE.value,
                    )
        except AgentKickedTurnError:
            has_bound_inner = bool(
                workflow.checkpoint.active_inner_session
                or workflow.checkpoint.managed_inner_sessions
            )
            state = (
                RsiStep.BOOTSTRAP_BASELINE
                if (workflow.exploration_pool.is_empty() or not has_bound_inner)
                else RsiStep.DIAGNOSE_INNER
            )
            workflow.checkpoint.current_stage = state.value
            wake_reasons = _drain_pending_outer_wake_reasons(
                workflow,
                ("supervisor_kicked_respawn",),
            )
            feedback = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = None
            workflow.mark_prenode_cycle_settled()
            workflow.save_checkpoint()
            continue
        except AgentQuotaExhaustedError as quota_error:
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(SupervisorAgent,),
            ):
                has_bound_inner = bool(
                    workflow.checkpoint.active_inner_session
                    or workflow.checkpoint.managed_inner_sessions
                )
                state = (
                    RsiStep.BOOTSTRAP_BASELINE
                    if (workflow.exploration_pool.is_empty() or not has_bound_inner)
                    else RsiStep.DIAGNOSE_INNER
                )
                workflow.checkpoint.current_stage = state.value
                wake_reasons = ["quota_failover_retry"]
                workflow.save_checkpoint()
                continue
            raise
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                supervisor,
                workflow_stopping=(
                    workflow.shutting_down
                    or workflow.stop_requested.is_set()
                    or workflow.task.should_stop
                ),
            ):
                if supervisor.agent_name in supervisor.workgroup.agents:
                    await supervisor.workgroup.discard_member(supervisor)
                continue
            raise

        if is_diagnose_cycle:
            workflow.checkpoint.supervisor_review_number = next_review_num
        workflow.checkpoint.wake_after_inner_events = decision.wake_after_inner_events
        if decision.first_lap_hypothesis is not None:
            workflow.checkpoint.first_lap_hypothesis = decision.first_lap_hypothesis
            last_reviewed_overlay_settled = await asyncio.to_thread(
                count_settled_nodes_for_workflow_source,
                inner_dir,
                decision.first_lap_hypothesis.switched_workflow_dir,
            )
        prior_observing_cid = workflow.checkpoint.observing_candidate_id
        if decision.observing_candidate_id is not None:
            workflow.checkpoint.observing_candidate_id = decision.observing_candidate_id
        active_hyp = workflow.checkpoint.first_lap_hypothesis
        if decision.next_check_after_seconds is not None:
            workflow.checkpoint.next_check_after_seconds = decision.next_check_after_seconds
        elif active_hyp is not None and decision.action == "observe":
            effective_horizon = (
                active_hyp.verification_horizon_sec
                if active_hyp.verification_horizon_sec is not None
                else await asyncio.to_thread(
                    derive_inner_verification_horizon_seconds, workflow, inner_dir
                )
            )
            if effective_horizon is not None:
                workflow.checkpoint.next_check_after_seconds = effective_horizon
        elif workflow.checkpoint.next_check_after_seconds <= 0:
            workflow.checkpoint.next_check_after_seconds = (
                await asyncio.to_thread(
                    derive_inner_verification_horizon_seconds, workflow, inner_dir
                )
                or diag_pacing.outer_verification_horizon_seconds
            )
        if decision.action == "retire_candidate":
            workflow.checkpoint.first_lap_hypothesis = None
            last_reviewed_overlay_settled = 0
            if decision.observing_candidate_id is None:
                workflow.checkpoint.observing_candidate_id = None

        workflow.checkpoint.last_reviewed_graduation_bytes = max(
            workflow.checkpoint.last_reviewed_graduation_bytes,
            read_inner_graduation_bytes(inner_dir),
        )
        (
            workflow.checkpoint.last_stagnation_settled_count,
            workflow.checkpoint.last_self_retire_escalation_watermark,
        ) = await asyncio.to_thread(read_inner_stagnation_watermarks, inner_dir)
        if decision.action == "observe":
            _clear_settled_or_baseline_active_candidate(workflow, supervisor)
            if active_hyp is not None:
                last_reviewed_overlay_settled = await asyncio.to_thread(
                    count_settled_nodes_for_workflow_source,
                    inner_dir,
                    active_hyp.switched_workflow_dir,
                )
            _mark_review_sleep_boundary(workflow)
            feedback = None
            RSI_STATE_GRAPH.validate_transition(state, RsiStep.SLEEP_MONITOR_INNER)
            state = RsiStep.SLEEP_MONITOR_INNER
            workflow.mark_prenode_cycle_settled()
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            await workflow.rotate_lead_if_needed(
                supervisor,
                allow_active_worktree_relay=True,
                relay_briefing=build_supervisor_observe_briefing(workflow, inner_dir=inner_dir),
            )
            continue

        if decision.action == "retire_candidate":
            cid = (
                (
                    decision.candidate_id
                    or supervisor.active_candidate_id
                    or prior_observing_cid
                    or ""
                )
                .strip()
                .lstrip("#")
            )
            if cid and cid != BASELINE_ID:
                # Roll back & wait for live inner confirmation BEFORE marking `retired`,
                # so the background workspace reclaimer never deletes an active inner overlay.
                await asyncio.to_thread(
                    revert_inner_workflow_if_active,
                    workflow,
                    inner_dir,
                    cid,
                    reason=decision.analysis_summary or "Retired by Supervisor",
                )
                workflow.exploration_pool.update(
                    cid,
                    status="retired",
                    branch_stop_reason=decision.analysis_summary or "Retired by Supervisor",
                    analysis_summary=decision.analysis_summary,
                )
                if workflow.checkpoint.observing_candidate_id == cid:
                    workflow.checkpoint.observing_candidate_id = None
                workflow.reconcile_upstream_host_gaps(
                    invalidated_candidate_id=cid,
                    flush_handoff=False,
                )
                await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
                workflow.notify_knowledge_curation_progress()
            supervisor.active_candidate_id = None
            next_s = (
                RsiStep.DIAGNOSE_INNER
                if decision.continue_immediately
                else RsiStep.SLEEP_MONITOR_INNER
            )
            if next_s == RsiStep.SLEEP_MONITOR_INNER:
                _mark_review_sleep_boundary(workflow)
            RSI_STATE_GRAPH.validate_transition(state, next_s)
            state = next_s
            workflow.mark_prenode_cycle_settled()
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            await workflow.rotate_lead_if_needed(supervisor)
            continue

        cid = (
            (
                decision.candidate_id
                or supervisor.active_candidate_id
                or workflow.checkpoint.observing_candidate_id
                or ""
            )
            .strip()
            .lstrip("#")
        ) or None
        if cid is None and decision.action == "finish":
            mature_cands = [
                it.exploration_id
                for it in workflow.exploration_pool.list()
                if it.exploration_id is not None
                and it.exploration_id != BASELINE_ID
                and it.status == "mature"
                and not it.branch_stop_reason
            ]
            cid = mature_cands[-1] if mature_cands else None
        if cid is not None and decision.candidate_id != cid:
            decision = decision.model_copy(update={"candidate_id": cid})
        prior_cand_status: str | None = None
        if cid:
            with suppress(FileNotFoundError):
                existing_cand = workflow.exploration_pool.get(cid)
                if (
                    existing_cand.status in ACTIVE_EXPLORATION_STATUSES
                    and existing_cand.status != "pending_confirmation"
                ):
                    prior_cand_status = existing_cand.status
                    workflow.exploration_pool.update(cid, status="pending_confirmation")

        RSI_STATE_GRAPH.validate_transition(state, RsiStep.BLIND_CHECK)
        state = RsiStep.BLIND_CHECK
        target_blind_cid = cid or BASELINE_ID
        workflow.mark_prenode_cycle_settled()
        workflow.checkpoint.current_stage = state.value
        workflow.checkpoint.blind_check_candidate_id = target_blind_cid
        workflow.save_checkpoint()
        supervisor.awaiting_blind_check = True
        supervisor.blind_check_candidate_id = target_blind_cid
        workflow.publish_agent_states()
        try:
            checker, verdict = await run_blind_rsi_checker(workflow, workspace_id, decision)
        except BaseException:
            if cid and prior_cand_status is not None:
                with suppress(FileNotFoundError):
                    if workflow.exploration_pool.get(cid).status == "pending_confirmation":
                        workflow.exploration_pool.update(cid, status=prior_cand_status)
            raise
        finally:
            workflow.checkpoint.blind_check_candidate_id = None
            workflow.save_checkpoint()
            supervisor.awaiting_blind_check = False
            supervisor.blind_check_candidate_id = None
            workflow.publish_agent_states()

        if cid and cid != BASELINE_ID:
            latest_cand = None
            with suppress(FileNotFoundError):
                latest_cand = workflow.exploration_pool.get(cid)
            if latest_cand is None or latest_cand.status == "retired":
                workflow.checkpoint.first_lap_hypothesis = None
                last_reviewed_overlay_settled = 0
                if workflow.checkpoint.observing_candidate_id == cid:
                    workflow.checkpoint.observing_candidate_id = None
                if supervisor.active_candidate_id == cid:
                    supervisor.active_candidate_id = None
                await asyncio.to_thread(
                    revert_inner_workflow_if_active,
                    workflow,
                    inner_dir,
                    cid,
                    reason="Candidate retired out-of-band during blind review",
                )
                await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
                wake_reasons = ["candidate_retired_during_blind_check"]
                feedback = (
                    f"Workflow candidate `#{cid}` was retired out-of-band during blind review; "
                    "discarding the stale blind verdict."
                )
                RSI_STATE_GRAPH.validate_transition(RsiStep.BLIND_CHECK, RsiStep.DIAGNOSE_INNER)
                state = RsiStep.DIAGNOSE_INNER
                workflow.checkpoint.current_stage = state.value
                workflow.save_checkpoint()
                continue

        if verdict.falsified_host_gaps:
            workflow.reconcile_upstream_host_gaps(
                resolved_or_falsified_locs=verdict.falsified_host_gaps,
                flush_handoff=False,
            )

        if verdict.approved:
            workflow.checkpoint.first_lap_hypothesis = None
            last_reviewed_overlay_settled = 0
            if (
                decision.observing_candidate_id is None
                or workflow.checkpoint.observing_candidate_id == cid
            ):
                workflow.checkpoint.observing_candidate_id = None
            followup_notes = clean_checker_followup_notes(verdict.followup_notes)
            followup_clause = (
                f" Follow-up notes: {'; '.join(followup_notes)}" if followup_notes else ""
            )
            if cid:
                cand_item = workflow.exploration_pool.get(cid)
                workflow.exploration_pool.update(
                    cid,
                    status="mature",
                    analysis_summary=decision.analysis_summary or verdict.reason,
                    experiment_summary=decision.experiment_summary,
                    measurements=decision.measurements or cand_item.measurements,
                    checker_name=checker.get_full_name(),
                    checker_model=checker.agent_runtime.agent_config.model,
                    **(
                        {
                            "causal_notes": merge_checker_followup_into_causal_notes(
                                cand_item.causal_notes, followup_notes
                            )
                        }
                        if followup_notes
                        else {}
                    ),
                )
            supervisor.active_candidate_id = None
            workflow.notify_knowledge_curation_progress()
            await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
            is_rsi_closeout = bool(
                verdict.confirmed_stop_condition
                or decision.finalize_session
                or decision.action == "finish"
            )
            if is_rsi_closeout:
                if (
                    workflow._has_unprocessed_outer_empirical_nodes()
                    or workflow.knowledge_live_sidecar.subworkflow is not None
                ):
                    await workflow.knowledge_live_sidecar.flush_tail_before_closeout()
                stop_cond_txt = (
                    verdict.confirmed_stop_condition or decision.confirmed_stop_condition
                )
                (
                    approved_closeout,
                    closeout_feedback,
                ) = await workflow.await_coordinator_closeout_verdict(
                    candidate_id=cid,
                    stop_condition=stop_cond_txt,
                    evidence=verdict.reason,
                    summary=(
                        f"Blind RSI Checker approved closeout on candidate `#{cid or '0'}`"
                        + (f" (`{stop_cond_txt}`)" if stop_cond_txt else "")
                        + f": {verdict.reason}{followup_clause}"
                    ),
                )
                if approved_closeout:
                    workflow.checkpoint.current_stage = None
                    workflow.save_checkpoint()
                    return True
                feedback = closeout_feedback
                workflow.checkpoint.pending_feedback = None
                RSI_STATE_GRAPH.validate_transition(RsiStep.BLIND_CHECK, RsiStep.DIAGNOSE_INNER)
                state = RsiStep.DIAGNOSE_INNER
                workflow.checkpoint.current_stage = state.value
                workflow.save_checkpoint()
                continue
            if workflow.is_resident_coordinator_enabled():
                workflow.emit_coordinator_event(
                    kind="checkpoint_review",
                    source="rsi-blind-checker",
                    candidate_id=cid,
                    coalesce_key="stage_checkpoint",
                    summary=(
                        f"Promoted workflow candidate `#{cid or '0'}` to `mature`: "
                        f"{verdict.reason}{followup_clause}"
                    ),
                )
            feedback = None
            _mark_review_sleep_boundary(workflow)
            RSI_STATE_GRAPH.validate_transition(RsiStep.BLIND_CHECK, RsiStep.SLEEP_MONITOR_INNER)
            state = RsiStep.SLEEP_MONITOR_INNER
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            await workflow.rotate_lead_if_needed(supervisor)
            continue

        if cid and cid != BASELINE_ID and verdict.rejection_kind == "premise_or_bloat":
            # Stage & confirm inner rollback BEFORE setting `status="retired"` so the background
            # workspace reclaimer never deletes `<outer>/workspaces/<cid>-*` while inner is active.
            await asyncio.to_thread(
                revert_inner_workflow_if_active,
                workflow,
                inner_dir,
                cid,
                reason=f"Blind RSI Checker premise/bloat rejection: {verdict.reason}",
            )
            workflow.checkpoint.first_lap_hypothesis = None
            last_reviewed_overlay_settled = 0
            if (
                decision.observing_candidate_id is None
                or workflow.checkpoint.observing_candidate_id == cid
            ):
                workflow.checkpoint.observing_candidate_id = None
            workflow.record_checker_directional_rejection(cid, verdict.reason)
            cand_item = workflow.exploration_pool.get(cid)
            workflow.exploration_pool.update(
                cid,
                status="retired",
                branch_stop_reason=f"Blind RSI Checker rejected: {verdict.reason}",
                checker_name=checker.get_full_name(),
                checker_model=checker.agent_runtime.agent_config.model,
            )
            workflow.reconcile_upstream_host_gaps(
                invalidated_candidate_id=cid,
                flush_handoff=False,
            )
            await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
            supervisor.active_candidate_id = None
            workflow.notify_knowledge_curation_progress()
            await supervisor.kick_and_respawn(
                KickDirective(
                    reason=f"RSI Checker Option-A rejection on #{cid}: {verdict.reason[:180]}",
                    sender=checker.get_full_name(),
                    briefing=Turn1Briefing(
                        kind="kick",
                        attribution_categories=("stochastic_worker_drift",),
                        clarified_stage_goal=(
                            "Re-read `workflow_runtimes/standards/` and `docs/code-style.md` plus inner "
                            "`shared/target_profile.md`, `knowledge/`, candidate business source "
                            "files, and raw `artifacts/` in full from a blank sheet, and author a "
                            "minimal, task-agnostic delta-only workflow overlay."
                        ),
                        applicable_principles=(
                            "Never inspect `git diff` hunks alone or trust self-authored `0 fail / PASS` checks: read complete inner candidate source modules, `shared/target_profile.md`, `knowledge/`, and raw training/experiment `artifacts/` plus complete target workflow `.py` files, upstream/downstream runtime call chains, full rendered `.j2` prompt cross-sections outside `git diff`, and `workflow_runtimes/standards/` + `docs/code-style.md` in full.",
                            "Work macro-to-micro from zero-based necessity: delete dead wrappers or obsolete rules instead of stacking dead thresholds or single-symptom regex patches, and reconcile every workflow evolution against the prior strongest version across stability, knowledge compounding, and real frontier output.",
                            "Store only delta files in candidate overlays while subtracting superseded prose in the same edit, with zero hardcoded task answers or trivial plumbing micromanagement.",
                        ),
                        verified_code_and_env_facts=tuple(
                            VerifiedFact(
                                source=str(p), fact="Primary principle standard (re-read in full)."
                            )
                            for p in supervisor_principle_file_paths()
                        ),
                        observed_defect_phenomena=(verdict.reason[:400],),
                        falsified_dead_ends=(
                            DeadEndAutopsy(
                                attempted_route=f"#{cid} ({cand_item.name})",
                                physical_falsification=verdict.reason,
                            ),
                        ),
                    ),
                )
            )
            feedback = None
        else:
            if cid and prior_cand_status is not None:
                with suppress(FileNotFoundError):
                    if workflow.exploration_pool.get(cid).status == "pending_confirmation":
                        workflow.exploration_pool.update(
                            cid,
                            status=prior_cand_status,
                            checker_name=checker.get_full_name(),
                            checker_model=checker.agent_runtime.agent_config.model,
                        )
            if verdict.falsified_host_gaps:
                await asyncio.to_thread(workflow.write_upstream_graduation_handoff)
            feedback = f"Blind RSI Checker requested fixes: {verdict.reason}"

        wake_reasons = ["checker_rework_requested"]
        RSI_STATE_GRAPH.validate_transition(RsiStep.BLIND_CHECK, RsiStep.DIAGNOSE_INNER)
        state = RsiStep.DIAGNOSE_INNER
        workflow.checkpoint.current_stage = state.value
        workflow.save_checkpoint()
    return False


async def run_blind_rsi_checker(
    workflow: RsiDefaultWorkflow,
    workspace_id: str,
    decision: SupervisionTurnDecision,
) -> tuple[CheckerAgent, WorkflowCheckDecision]:
    """Execute fresh-context 2-pass cross-family blind `Checker` verification with zero USD leakage.

    Uses `build_checker_header(inner_dir)` (spend-free), omits `spend_telemetry`, and strips all
    USD cost/budget keys from `inner_context` before rendering Pass 2 so blind review evaluates
    strictly on primary code, templates, and raw inner `artifacts/`.
    """
    rev = workflow.task.current_task
    assert rev is not None
    cid = decision.candidate_id
    candidate = workflow.exploration_pool.get(cid) if cid else None
    cand_dir = (
        Path(candidate.code_workspace_path).resolve()
        if (
            candidate
            and candidate.code_workspace_path
            and Path(candidate.code_workspace_path).is_dir()
        )
        else None
    )
    base_dir = workflow.baseline_workspace_path()
    inherited_prompt_dirs: list[str] = []
    if cand_dir is not None:
        with suppress(Exception):
            loaded_cand_cls = await asyncio.to_thread(load_workflow_class_from_directory, cand_dir)
            seen_dirs: set[Path] = set()
            for raw_prompt_dir in getattr(loaded_cand_cls, "prompts_dirs", ()):
                resolved_p = Path(raw_prompt_dir).resolve()
                if resolved_p in seen_dirs or resolved_p.is_relative_to(cand_dir):
                    continue
                seen_dirs.add(resolved_p)
                inherited_prompt_dirs.append(str(resolved_p))
    ledger_headline = "Objective change ledger: session finish review"
    if cand_dir is not None and base_dir is not None and cand_dir != base_dir:
        ledger = await asyncio.to_thread(
            compute_directory_overlay_ledger,
            cand_dir,
            base_dir,
            effective_j2_delta_bytes=None,
        )
        ledger_headline = ledger.format_headline()

    inner_dir = resolve_active_inner_dir(workflow)
    inner_header = (
        await asyncio.to_thread(build_checker_header, inner_dir)
        if inner_dir is not None
        else "No active inner task session is present on disk yet."
    )
    output_root = workflow.session_directory.parent.resolve()
    raw_inner_ctx = (
        build_monitored_session_context(output_root, str(inner_dir))
        or {"session_directory": str(inner_dir)}
        if inner_dir is not None
        else {}
    )
    blind_inner_ctx = sanitize_inner_context_for_blind_checker(raw_inner_ctx)

    async def invoke(checker: CheckerAgent) -> WorkflowCheckDecision:
        await checker.reset_conversation()
        checker.pending_pass1 = None
        checker.pending_pass2 = None
        checker.audit_candidate_dir = cand_dir
        checker.active_candidate_id = cid or BASELINE_ID
        workflow.publish_agent_states()
        try:
            p1_body = workflow.render_role_prompt(
                "checker/pass1_code_and_craft.j2",
                {
                    "change_ledger_headline": ledger_headline,
                    "revision": rev.revision_number,
                    "task_file": rev.revision_file_path.resolve(),
                    "is_finish": decision.action == "finish",
                    "candidate": candidate,
                    "baseline_path": base_dir,
                    "inherited_prompt_directories": inherited_prompt_dirs,
                    "operator_intent_path": operator_intent_file_path(workflow.session_directory),
                    "principle_paths": resolve_principle_paths(
                        ("code_review", "code_style", "oversight")
                    ),
                    "pool_items": workflow.exploration_pool.list(),
                    "step_tool": "submit_workflow_code_and_craft_audit",
                },
            )
            ok_p1 = await checker.request_submission(
                p1_body,
                checker.pass1_tools,
                retry_prompt=(
                    "Your visible Pass-1 analysis is already in context: call "
                    "`submit_workflow_code_and_craft_audit` directly now without repeating prior "
                    "checks or prose."
                ),
            )
            if not ok_p1 or checker.pending_pass1 is None:
                raise AgentStepSubmissionError(
                    "RSI Checker did not call `submit_workflow_code_and_craft_audit`.",
                    agent=checker,
                    step=checker.pass1_tools.step,
                )

            p2_body = workflow.render_role_prompt(
                "checker/pass2_evidence_and_verdict.j2",
                {
                    "inner_telemetry_header": inner_header,
                    "revision": rev.revision_number,
                    "task_file": rev.revision_file_path.resolve(),
                    "is_finish": decision.action == "finish",
                    "candidate": candidate,
                    "pass1": checker.pending_pass1,
                    "active_inner_session": workflow.checkpoint.active_inner_session,
                    "output_directory": workflow.session_directory.parent.resolve(),
                    "managed_inner_sessions": workflow.checkpoint.managed_inner_sessions,
                    "candidate_inner_sessions": workflow.checkpoint.candidate_inner_sessions,
                    "inner_context": blind_inner_ctx,
                    "stop_conditions": list(rev.task_submission.constraints.stop_conditions),
                    "confirmed_stop_condition": decision.confirmed_stop_condition,
                    "step_tool": "submit_workflow_check",
                    "tool": "submit_workflow_check",
                },
            )
            ok_p2 = await checker.request_submission(
                p2_body,
                checker.pass2_tools,
                retry_prompt=(
                    "Your visible Pass-2 analysis is already in context: call "
                    "`submit_workflow_check` directly now without repeating prior checks or prose."
                ),
            )
            if not ok_p2 or checker.pending_pass2 is None:
                raise AgentStepSubmissionError(
                    "RSI Checker did not call `submit_workflow_check`.",
                    agent=checker,
                    step=checker.pass2_tools.step,
                )
            return checker.pending_pass2
        finally:
            checker.active_candidate_id = None
            workflow.publish_agent_states()

    return await workflow.run_resilient_checker_turn(workspace_id, invoke)


# ------------------------------------------------------------------
# Single-step observation check, briefings, and working register
# ------------------------------------------------------------------


def _mark_review_sleep_boundary(workflow: RsiDefaultWorkflow) -> None:
    """Record review completion elapsed watermark and clear stale sleep baselines for the next cycle."""
    now_elapsed = round(float(workflow.task.elapsed_seconds), 3)
    workflow.checkpoint.last_review_completed_elapsed_seconds = now_elapsed
    workflow.checkpoint.sleep_started_elapsed_seconds = now_elapsed
    workflow.checkpoint.last_review_sleep_baselines.clear()


async def _sync_sleep_baselines(
    workflow: RsiDefaultWorkflow,
    *,
    sleep_baselines: dict[str, SessionSnapshot],
    active_snap: SessionSnapshot | None,
    sleep_inner_dir: Path | None,
    last_reviewed_kicks: dict[str, int],
    last_reviewed_overlay_settled: int,
    prune_stale: bool = False,
) -> tuple[int, dict[str, int], int]:
    """Align or seed durable `InnerSleepBaseline` watermarks across active and managed inner sessions.

    Shared by both `SLEEP_MONITOR_INNER` entry and in-loop discovery so `sleep_baselines`,
    `pre_sleep_settled`, `last_reviewed_kicks`, `last_reviewed_overlay_settled`, and running-state
    promotions stay in one single-owner path.
    """
    active_ref = (workflow.checkpoint.active_inner_session or "").strip()
    tracked_refs: list[str] = []
    if active_ref:
        tracked_refs.append(active_ref)
    for managed_ref in workflow.checkpoint.managed_inner_sessions:
        clean_ref = (managed_ref or "").strip()
        if clean_ref and clean_ref not in tracked_refs:
            tracked_refs.append(clean_ref)

    saved_baselines = workflow.checkpoint.last_review_sleep_baselines
    baselines_changed = False
    if prune_stale:
        for stale_ref in [ref for ref in saved_baselines if ref not in tracked_refs]:
            saved_baselines.pop(stale_ref, None)
            baselines_changed = True

    active_hyp = workflow.checkpoint.first_lap_hypothesis
    active_hyp_dir = active_hyp.switched_workflow_dir.strip() if active_hyp is not None else ""
    active_hyp_targets = normalize_workflow_source_targets(active_hyp_dir) if active_hyp_dir else frozenset()
    active_overlay_settled_now: int | None = None

    for ref in tracked_refs:
        live_snap = active_snap if (ref == active_ref and active_snap is not None) else None
        if ref in sleep_baselines:
            if (
                live_snap is not None
                and sleep_baselines[ref].state != WorkflowState.RUNNING.value
            ):
                saved_existing = saved_baselines.get(ref)
                if live_snap.state == WorkflowState.RUNNING.value:
                    sleep_baselines[ref] = replace(
                        sleep_baselines[ref], state=WorkflowState.RUNNING.value
                    )
                    if (
                        saved_existing is not None
                        and saved_existing.state != WorkflowState.RUNNING.value
                    ):
                        saved_existing.state = WorkflowState.RUNNING.value
                        baselines_changed = True
                elif (
                    saved_existing is not None
                    and saved_existing.state == WorkflowState.RUNNING.value
                    and live_snap.state
                    in (WorkflowState.FAILED.value, WorkflowState.COMPLETED.value)
                ):
                    sleep_baselines[ref] = replace(
                        sleep_baselines[ref], state=WorkflowState.RUNNING.value
                    )
            continue

        if live_snap is None:
            live_snap = await workflow.inner_monitor.snapshot_async(ref)
        if live_snap is None:
            continue

        ref_dir = (
            Path(live_snap.session_directory)
            if live_snap.exists
            else (sleep_inner_dir if ref == active_ref else None)
        )
        ref_kicks_now = read_inner_kick_counts(ref_dir)
        if ref == active_ref and active_hyp_dir and active_overlay_settled_now is None:
            active_overlay_settled_now = await asyncio.to_thread(
                count_settled_nodes_for_workflow_source,
                ref_dir,
                active_hyp_dir,
            )

        saved_watermark = saved_baselines.get(ref)
        if saved_watermark is not None:
            sleep_baselines[ref] = saved_watermark.align_snapshot(live_snap)
            if saved_watermark.kick_counts is None:
                saved_watermark.kick_counts = {
                    member: max(0, int(count))
                    for member, count in ref_kicks_now.items()
                    if str(member).strip() and int(count) > 0
                }
                baselines_changed = True
            if ref == active_ref:
                last_reviewed_kicks = {
                    member: min(count, ref_kicks_now.get(member, 0))
                    for member, count in saved_watermark.kick_counts.items()
                    if min(count, ref_kicks_now.get(member, 0)) > 0
                }
                if active_hyp_dir and active_overlay_settled_now is not None:
                    if (
                        saved_watermark.overlay_workflow_dir
                        and saved_watermark.overlay_settled_items is not None
                        and matches_workflow_source(
                            saved_watermark.overlay_workflow_dir,
                            active_hyp_targets,
                        )
                    ):
                        last_reviewed_overlay_settled = min(
                            saved_watermark.overlay_settled_items,
                            active_overlay_settled_now,
                        )
                    else:
                        last_reviewed_overlay_settled = 0
                        saved_watermark.overlay_workflow_dir = active_hyp_dir
                        saved_watermark.overlay_settled_items = 0
                        baselines_changed = True
        else:
            sleep_baselines[ref] = live_snap
            saved_baselines[ref] = InnerSleepBaseline.from_snapshot(
                live_snap,
                kick_counts=ref_kicks_now,
                overlay_workflow_dir=active_hyp_dir if (ref == active_ref and active_hyp_dir) else None,
                overlay_settled_items=(
                    active_overlay_settled_now if (ref == active_ref and active_hyp_dir) else None
                ),
            )
            baselines_changed = True
            if ref == active_ref:
                last_reviewed_kicks = dict(ref_kicks_now)
                if active_overlay_settled_now is not None:
                    last_reviewed_overlay_settled = active_overlay_settled_now

    if baselines_changed:
        workflow.save_checkpoint()

    active_baseline_snap = sleep_baselines.get(active_ref) if active_ref else None
    pre_sleep_settled = (
        active_baseline_snap.hardware_settled_items
        if active_baseline_snap is not None
        else (
            active_snap.hardware_settled_items
            if active_snap is not None
            else read_settled_non_baseline_count(sleep_inner_dir)
        )
    )
    return pre_sleep_settled, last_reviewed_kicks, last_reviewed_overlay_settled


def _drain_pending_outer_wake_reasons(
    workflow: RsiDefaultWorkflow,
    base_reasons: Sequence[str],
) -> list[str]:
    """Drain `workflow.checkpoint.pending_wake_reasons` and replace generic `operator_or_stop_signal` tokens."""
    queued = [r.strip() for r in workflow.checkpoint.pending_wake_reasons if r and r.strip()]
    workflow.checkpoint.pending_wake_reasons.clear()
    if not queued:
        return list(dict.fromkeys(r for r in base_reasons if r))
    merged: list[str] = []
    replaced_signal = False
    for reason in base_reasons:
        if reason == "operator_or_stop_signal":
            merged.extend(queued)
            replaced_signal = True
        elif reason:
            merged.append(reason)
    if not replaced_signal:
        merged.extend(queued)
    return list(dict.fromkeys(merged))


def _clear_settled_or_baseline_active_candidate(
    workflow: RsiDefaultWorkflow,
    supervisor: SupervisorAgent,
) -> None:
    """Clear `supervisor.active_candidate_id` before `SLEEP_MONITOR_INNER` when `#0` or settled."""
    cid = supervisor.active_candidate_id
    if not cid:
        return
    if cid == BASELINE_ID:
        supervisor.active_candidate_id = None
        return
    with suppress(FileNotFoundError, OSError, sqlite3.Error, ValueError):
        item = workflow.exploration_pool.get(cid)
        if item.status not in ACTIVE_EXPLORATION_STATUSES or item.branch_stop_reason:
            supervisor.active_candidate_id = None


def can_complete_single_step_observation(
    workflow: RsiDefaultWorkflow,
    supervisor: SupervisorAgent,
    review: EvidenceAndDynamicsReview,
    *,
    inner_dir: Path | None,
    inner_snap: SessionSnapshot | None,
) -> bool:
    """Return `True` when `DIAGNOSE_INNER` can transition directly to `SLEEP_MONITOR_INNER` in 1 LLM call.

    Permits single-step return to 0-token sleep during an active overlay observation window when
    Step 1 determines no workflow edit or settlement is due yet (`requires_workflow_change=False`
    and `ready_to_settle_candidate_or_finish=False`), preventing forced Step-2 churn or premature
    promotion nudges.
    """
    _ = workflow, supervisor
    if review.requires_workflow_change or review.ready_to_settle_candidate_or_finish:
        return False
    if inner_snap is not None and inner_snap.state == WorkflowState.COMPLETED.value:
        return False
    return not (inner_dir is not None and read_task_stop(inner_dir) is not None)


def build_supervisor_observe_briefing(
    workflow: RsiDefaultWorkflow,
    *,
    inner_dir: Path | None,
) -> Turn1Briefing:
    """Build a clean-boundary Turn-1 briefing preserving active overlays, principles, and primary inner paths."""
    facts: list[VerifiedFact] = []
    if inner_dir is not None:
        facts.append(
            VerifiedFact(
                source=str(inner_dir),
                fact=(
                    f"Monitored inner session `{workflow.checkpoint.active_inner_session or inner_dir.name}`; "
                    f"read `{inner_dir / 'shared' / 'target_profile.md'}`, "
                    f"`{inner_dir / 'knowledge'}` (`index.md`, 9-section `<category>/<slug>.md` cards, and `<category>/<slug>/` companion files), "
                    f"`{inner_dir / 'shared' / 'reference_landmarks.json'}`, "
                    f"`{inner_dir / 'workspaces'}`, and `{inner_dir / 'explorations'}` raw `artifacts/` directly."
                ),
            )
        )
    outer_intent_file = operator_intent_file_path(workflow.session_directory)
    if outer_intent_file.is_file():
        facts.append(
            VerifiedFact(
                source=str(outer_intent_file.resolve()),
                fact="Complete outer task requirements & constraints (`shared/operator_intent.md`).",
            )
        )
    if inner_dir is not None:
        inner_intent = operator_intent_file_path(inner_dir)
        if inner_intent.is_file():
            facts.append(
                VerifiedFact(
                    source=str(inner_intent.resolve()),
                    fact="Complete inner session task requirements & active notes (`shared/operator_intent.md`).",
                )
            )
    for principle_path in supervisor_principle_file_paths():
        facts.append(
            VerifiedFact(
                source=str(principle_path),
                fact="Primary workflow principle & code-style standard (re-read in full on Turn 1 and periodically).",
            )
        )
    obs_id = workflow.checkpoint.observing_candidate_id
    if obs_id:
        with suppress(FileNotFoundError):
            cand = workflow.exploration_pool.get(obs_id)
            if cand.code_workspace_path:
                facts.append(
                    VerifiedFact(
                        source=str(cand.code_workspace_path),
                        fact=f"In-flight observing workflow candidate `#{obs_id}` (`{cand.name}`).",
                    )
                )
    latest_review = (workflow.shared_directory / "latest_rsi_review.md").resolve()
    if latest_review.is_file():
        facts.append(
            VerifiedFact(
                source=str(latest_review),
                fact="Latest outer principle & primary-evidence review ledger.",
            )
        )
    hyp = workflow.checkpoint.first_lap_hypothesis
    invariants = [
        TURN1_DISK_VERIFICATION_CONTRACT,
        "Keep every user requirement from outer/inner `shared/operator_intent.md` active across turns, track solved bottlenecks versus open floor or convergence gaps, and inspect full-module source, full rendered `.j2` prompts, and raw `artifacts/` outputs beyond `git diff`.",
    ]
    if open_followups := resolve_open_checker_followup_notes(
        workflow, active_item=resolve_inner_active_workflow_info(workflow, inner_dir)[1]
    ):
        invariants.append(open_followups)
    if hyp is not None:
        invariants.append(
            f"Active First-Lap Hypothesis on `{hyp.switched_workflow_dir}`: "
            f"mechanism=`{hyp.target_mechanism}`, expected_delta=`{hyp.expected_observable_delta}`, "
            f"falsification_signal=`{hyp.falsification_signal}`. Do not prematurely roll back "
            "this candidate without primary inner falsification evidence."
        )
    return Turn1Briefing(
        kind="boundary",
        clarified_stage_goal=(
            "Resume Workflow-layer inner session supervision from a clean observation boundary, "
            "re-reading primary principles and raw inner corpus/source/artifacts in full."
        ),
        applicable_principles=(
            "Never inspect `git diff` hunks alone or trust self-authored `0 fail / PASS` checks: read complete inner `shared/target_profile.md`, `knowledge/`, `shared/reference_landmarks.json`, complete candidate business source modules, and raw experiment/training `artifacts/` directly, plus complete target workflow `.py` files, upstream/downstream runtime call chains, and full rendered `.j2` prompts outside `git diff`.",
            "Re-read `workflow_runtimes/standards/` and `docs/code-style.md` in full at stage transitions, periodic check-ins, and post-compaction recovery, speaking user intent and governing principles aloud in plain words.",
            "Keep workflow overlays minimal, task-agnostic, and delta-only, studying official tutorials and primary source when hitting unfamiliar mechanisms instead of stacking dead thresholds or regex patches, and reconciling stability, knowledge compounding, and real frontier output against the prior strongest workflow.",
        ),
        verified_code_and_env_facts=tuple(facts),
        invariants_and_acceptance=tuple(invariants),
    )


def append_rsi_working_register(
    raw_prompt: str,
    *,
    workflow: RsiDefaultWorkflow,
    supervisor: SupervisorAgent,
    step_label: str,
    inner_dir: Path | None,
    compaction_reanchor_due: bool,
    feedback: str | None,
) -> str:
    """Append the Workflow-layer live working register as a plain closing note to `Supervisor` step prompts."""
    active_cand_ws: Path | None = None
    active_cand_touched: list[Path] = []
    cand_id = supervisor.active_candidate_id or workflow.checkpoint.observing_candidate_id
    authoring_overlay = bool(
        supervisor.active_candidate_id or step_label == RsiStep.EVOLVE_OR_OBSERVE.value
    )
    if cand_id:
        with suppress(FileNotFoundError):
            reg_cand = workflow.exploration_pool.get(cand_id)
            if reg_cand.code_workspace_path and Path(reg_cand.code_workspace_path).is_dir():
                active_cand_ws = Path(reg_cand.code_workspace_path).resolve()
                if authoring_overlay:
                    active_cand_touched = [
                        p
                        for p in active_cand_ws.rglob("*")
                        if p.is_file() and p.suffix in {".py", ".j2", ".md"}
                    ][:24]

    rsi_dyn_rows: list[str] = [
        (
            f"- Monitored inner session: `{workflow.checkpoint.active_inner_session or 'none'}` "
            f"(`{inner_dir}`)"
            if inner_dir is not None
            else "- Monitored inner session: `none`"
        ),
        f"- Active/observing workflow candidate: `{cand_id or 'none'}`",
    ]
    return append_working_register_reminder(
        raw_prompt,
        workflow.session_directory,
        active_step=step_label,
        active_member=supervisor.get_full_name(),
        compaction_events=supervisor.observed_compaction_events,
        compaction_reanchor_due=compaction_reanchor_due,
        latest_steers=[feedback] if feedback else (),
        dynamic_sections=(("Workflow-Layer Supervision State", rsi_dyn_rows),),
        touched_paths=active_cand_touched,
        active_workspace=active_cand_ws,
        default_topics=("oversight", "eval", "code_style"),
        items=()
        if step_label == RsiStep.DIAGNOSE_INNER.value
        else tuple(workflow.exploration_pool.list()),
    )
