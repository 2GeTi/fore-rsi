# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `RSI_STATE_GRAPH` evolution loop with natural situational briefings and zero `settled==0` lock."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sqlite3
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import export_session_account_profile_specs
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.host import HOST_STARTUP_TIMEOUT_SECONDS
from forersi.sessions.manager import (
    find_terminal_session,
    read_session_bindings,
    stop_workflow_and_terminal,
    unbind_session_storage,
)
from forersi.utils.paths import remove_directory_tree
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.prompt_renderer import merge_prompts
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
    compute_settled_since_primary_advance,
    is_unprobed_draft_retirement,
    item_settlement_order_key,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    operator_intent_file_path,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_reference_landmarks,
    read_task_stop,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    read_kick_respawn_counts,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    detached_recovery_process_env,
    effective_quota_auto_resume_enabled,
)
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    REFERENCE_LANDMARKS_FILENAME,
    TARGET_PROFILE_FILENAME,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ProportionalPacingSnapshot,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
    count_settled_candidates_behind_external_reference,
    count_settled_nodes_for_workflow_source,
    matches_workflow_source,
    normalize_workflow_source_targets,
    read_active_explorer_slot_count,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.status_header import build_status_header
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls, StateGraph, StepSpec
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflows.rsi.change_ledger import compute_directory_overlay_ledger

from .checkpoint import MIN_OUTER_WAKE_EVENTS, FirstLapHypothesis
from .tools import (
    CheckerAgent,
    EvidenceAndDynamicsReview,
    SupervisionTurnDecision,
    SupervisorAgent,
    WorkflowCheckDecision,
    derive_inner_verification_horizon_seconds,
    read_inner_full_evaluation_summary,
    seed_baseline_workflow_candidate,
    stage_managed_inner_session_files,
    supervisor_principle_file_paths,
)

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

__all__ = [
    "RSI_STATE_GRAPH",
    "RsiStep",
    "bootstrap_managed_inner_session_zero_token",
    "build_inner_launch_defaults",
    "build_inner_primary_paths",
    "can_complete_single_step_observation",
    "compute_first_lap_slot_summary",
    "detect_inner_frontier_or_gap_stagnation",
    "run_supervision_subflow",
]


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


async def run_supervision_subflow(workflow: RsiDefaultWorkflow, workspace_id: str) -> bool:
    """Drive `RsiDefaultWorkflow` across `RSI_STATE_GRAPH` with zero-token cold start and lazy macro wakeups.

    Called by `RsiDefaultWorkflow.run_lead_subflow`. Returns `True` when a verified whole-task stop
    condition or explicit session finalization settles cleanly, and `False` on pause/shutdown.

    Supervision loop:
        [direct co-evolution] --> 0-token `#0` seed + pre-seeded inner launch --> SLEEP_MONITOR_INNER
        [offline `--reference` / cold-start custom workflow] --> BOOTSTRAP_BASELINE (`Supervisor`)
            --> SLEEP_MONITOR_INNER (0-token sleep; wakes only on `upstream_graduation.md`, repeated
                structural hitting-walls, overlay horizon, inner exit, or full settled wave)
                --> DIAGNOSE_INNER (primary corpus/source/artifacts -> submit_evidence_and_dynamics_review)
                    +-- requires_workflow_change=False & no pending candidate/stop --> SLEEP_MONITOR_INNER (1-step observe)
                    +-> EVOLVE_OR_OBSERVE (create_workflow_candidate / switch_inner_workflow / settle)
                            +-- observe / retire_candidate --> SLEEP_MONITOR_INNER | DIAGNOSE_INNER
                            +-> promote_candidate / finish --> 2-pass BLIND_CHECK
                                                                   +-- approved --> mature + graduation handoff
                                                                   +-> rejected --> kick/rework -> DIAGNOSE_INNER
    """
    if await bootstrap_managed_inner_session_zero_token(workflow):
        workflow.checkpoint.pending_wake_reasons.clear()
        workflow.mark_prenode_cycle_settled()
        workflow.save_checkpoint()
        state = RsiStep.SLEEP_MONITOR_INNER
    elif (
        not workflow.exploration_pool.is_empty()
        and workflow.has_live_running_inner_session()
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
    last_stagnation_settled_count = 0
    last_self_retire_escalation_watermark = 0
    last_review_completed_monotonic = 0.0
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
                wake_reasons = _drain_pending_outer_wake_reasons(
                    workflow,
                    ("operator_steering",),
                )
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
            in_outer_cooldown = (
                last_review_completed_monotonic > 0.0
                and (monotonic() - last_review_completed_monotonic)
                < outer_pacing.outer_min_review_gap_seconds
            )
            cur_grad_bytes = _read_inner_graduation_bytes(sleep_inner_dir)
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

            macro_wave_target = max(
                workflow.default_outer_wave_events(sleep_inner_dir),
                workflow.checkpoint.wake_after_inner_events,
            )
            pre_sleep_settled = (
                pre_sleep_snap.hardware_settled_items
                if pre_sleep_snap is not None
                else read_settled_non_baseline_count(sleep_inner_dir)
            )
            configured_check_sec = int(workflow.checkpoint.next_check_after_seconds or 0)
            if not inner_healthy_running:
                horizon_sec: float | None = float(max(30, min(configured_check_sec or 300, 300)))
            elif has_pending_overlay_observation:
                horizon_sec = float(
                    max(
                        outer_pacing.outer_verification_horizon_seconds,
                        configured_check_sec or outer_pacing.outer_verification_horizon_seconds,
                    )
                )
            elif configured_check_sec > 0:
                horizon_sec = float(
                    max(
                        round(outer_pacing.outer_min_review_gap_seconds),
                        round(configured_check_sec * outer_pacing.outer_overhead_dilation),
                    )
                )
            else:
                horizon_sec = None
            sleep_deadline = monotonic() + horizon_sec if horizon_sec is not None else None
            macro_reasons: list[str] = []
            while not macro_reasons:
                remaining_seconds: float | None = None
                if sleep_deadline is not None:
                    remaining_seconds = sleep_deadline - monotonic()
                    if remaining_seconds <= 0.5:
                        cur_check_snap = (
                            await workflow.inner_monitor.snapshot_async(
                                workflow.checkpoint.active_inner_session
                            )
                            if workflow.checkpoint.active_inner_session
                            else None
                        )
                        if (
                            cur_check_snap is not None
                            and cur_check_snap.state == WorkflowState.RUNNING.value
                            and not cur_check_snap.baseline_settled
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
                        macro_reasons = ["scheduled_check_window"]
                        break
                poll_window = (
                    min(remaining_seconds, 30.0) if remaining_seconds is not None else 30.0
                )
                cur_snap = (
                    await workflow.inner_monitor.snapshot_async(
                        workflow.checkpoint.active_inner_session
                    )
                    if workflow.checkpoint.active_inner_session
                    else None
                )
                elapsed_progress = (
                    max(0, cur_snap.hardware_settled_items - pre_sleep_settled)
                    if cur_snap is not None
                    else max(
                        0, read_settled_non_baseline_count(sleep_inner_dir) - pre_sleep_settled
                    )
                )
                remaining_wave = max(1, macro_wave_target - elapsed_progress)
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
                in_cooldown_now = (
                    last_review_completed_monotonic > 0.0
                    and (monotonic() - last_review_completed_monotonic)
                    < outer_pacing.outer_min_review_gap_seconds
                )
                _, raw_reasons = await workflow.inner_monitor.wait_for_wakeup(
                    workflow.checkpoint.active_inner_session,
                    extra_session_refs=workflow.checkpoint.managed_inner_sessions,
                    timeout_seconds=poll_window,
                    wake_after_events=remaining_wave,
                    wake_on_upstream_graduation=(
                        not in_cooldown_now and not has_pending_overlay_observation
                    ),
                    wake_on_stagnation_streaks=True,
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
                    on_poll=workflow.refresh_combined_budget_usage,
                )
                if (
                    workflow.shutting_down
                    or workflow.stop_requested.is_set()
                    or workflow.task.should_stop
                ):
                    return False
                if workflow.operator_interrupt.is_set():
                    workflow.operator_interrupt.clear()
                if raw_reasons == ["scheduled_check_window"] and (
                    sleep_deadline is None or monotonic() < sleep_deadline - 0.5
                ):
                    raw_reasons = []
                resolved_raw_reasons = _drain_pending_outer_wake_reasons(workflow, raw_reasons)
                sleep_inner_dir = resolve_active_inner_dir(workflow)
                spend_snapshot = workflow.combined_spend_telemetry()
                (
                    imbalance_reasons,
                    next_zero_eval_bucket,
                    next_imbalance_bucket,
                ) = await asyncio.to_thread(
                    evaluate_inner_process_imbalance_wakeups,
                    workflow,
                    sleep_inner_dir,
                    pacing=outer_pacing,
                    spend_telemetry=spend_snapshot,
                    last_zero_eval_burn_bucket=workflow.checkpoint.last_zero_eval_burn_bucket,
                    last_process_imbalance_bucket=workflow.checkpoint.last_process_imbalance_bucket,
                )
                if imbalance_reasons:
                    resolved_raw_reasons = list(
                        dict.fromkeys([*resolved_raw_reasons, *imbalance_reasons])
                    )
                (
                    macro_reasons,
                    last_stagnation_settled_count,
                    last_self_retire_escalation_watermark,
                ) = filter_macro_outer_wake_reasons(
                    resolved_raw_reasons,
                    workflow=workflow,
                    inner_dir=sleep_inner_dir,
                    pre_sleep_settled=pre_sleep_settled,
                    last_reviewed_kicks=last_reviewed_kicks,
                    last_stagnation_settled_count=last_stagnation_settled_count,
                    last_self_retire_escalation_watermark=last_self_retire_escalation_watermark,
                    in_outer_cooldown=in_cooldown_now,
                )
                # Commit circuit-breaker watermarks strictly on the event loop: reset zero-eval
                # bucket once formal evals succeed, and advance firing buckets only when accepted.
                if next_zero_eval_bucket == 0:
                    workflow.checkpoint.last_zero_eval_burn_bucket = 0
                elif next_zero_eval_bucket is not None and any(
                    r.startswith("inner_zero_eval_burn(") for r in macro_reasons
                ):
                    workflow.checkpoint.last_zero_eval_burn_bucket = next_zero_eval_bucket
                if next_imbalance_bucket is not None and any(
                    r.startswith("inner_process_imbalance(") for r in macro_reasons
                ):
                    workflow.checkpoint.last_process_imbalance_bucket = next_imbalance_bucket
            last_reviewed_kicks = read_inner_kick_counts(resolve_active_inner_dir(workflow))
            wake_reasons = macro_reasons
            feedback = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = None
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
            else (
                "No active inner task session is bound on disk yet. Once you launch and attach "
                "one via `attach_inner_session`, its live on-disk metrics, code footprint, and "
                "node artifacts will appear right here."
            )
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
        inner_ctx = (
            build_monitored_session_context(output_root, str(inner_dir))
            or {"session_directory": str(inner_dir)}
            if inner_dir is not None
            else {}
        )
        intent_path = operator_intent_file_path(workflow.session_directory)
        _, inner_full_eval_durations = read_inner_full_evaluation_summary(inner_dir)
        register_reanchor_due = supervisor.reanchor_due
        compacted_now = supervisor.compaction_reanchor_due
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
        common_ctx: dict[str, Any] = {
            "revision": rev.revision_number,
            "supervisor_review_number": next_review_num,
            "watchdog_reflection_interval": refl_interval,
            "is_owner_reflection_turn": is_owner_reflection_turn,
            "reflection_cycle_number": reflection_cycle_number,
            "task_file": rev.revision_file_path.resolve(),
            "output_directory": output_root,
            "active_inner_session": workflow.checkpoint.active_inner_session,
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
            "principle_reanchor_paths": rsi_principle_paths,
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "pool_items": workflow.exploration_pool.list(),
            "spend_telemetry": workflow.combined_spend_telemetry(),
            "budget_status": workflow.combined_spend_telemetry(),
            "workspaces_directory": workflow.workspaces_directory.resolve(),
            "stop_conditions": list(rev.task_submission.constraints.stop_conditions),
            "inner_snapshot": inner_snap.to_dict() if inner_snap is not None else None,
            "inner_context": inner_ctx,
            "coordinator_transcript_paths": (
                list(raw_coord_tx)
                if isinstance(
                    raw_coord_tx := inner_ctx.get("coordinator_transcript_paths"),
                    list,
                )
                else []
            ),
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
                    wake_reasons=wake_reasons,
                    first_lap_summary=first_lap_summary,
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
                # Stage 1: DIAGNOSE_INNER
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
                    wake_reasons=wake_reasons,
                    first_lap_summary=first_lap_summary,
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
                workflow.checkpoint.last_reviewed_graduation_bytes = _read_inner_graduation_bytes(
                    inner_dir
                )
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
                    workflow.checkpoint.next_check_after_seconds = review.next_check_after_seconds
                    workflow.checkpoint.wake_after_inner_events = review.wake_after_inner_events
                    last_review_completed_monotonic = monotonic()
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

                # Stage 2: EVOLVE_OR_OBSERVE
                supervisor.pending_turn_decision = None
                register_stage2 = supervisor.reanchor_due
                compacted_stage2 = supervisor.compaction_reanchor_due
                s2_ctx = {
                    **common_ctx,
                    "compaction_reanchor_due": compacted_stage2,
                }
                s2_body = workflow.render_role_prompt(
                    "supervisor/decide_turn.j2",
                    {
                        **s2_ctx,
                        "review": supervisor.current_review,
                        "step1_review": supervisor.current_review,
                        "review_path": resolve_session_brief_path(
                            workflow.session_directory, "latest_rsi_review.md"
                        ),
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
                    wake_reasons=wake_reasons,
                    first_lap_summary=first_lap_summary,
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
        workflow.checkpoint.next_check_after_seconds = decision.next_check_after_seconds
        workflow.checkpoint.wake_after_inner_events = decision.wake_after_inner_events
        if decision.first_lap_hypothesis is not None:
            workflow.checkpoint.first_lap_hypothesis = decision.first_lap_hypothesis
            last_reviewed_overlay_settled = await asyncio.to_thread(
                count_settled_nodes_for_workflow_source,
                inner_dir,
                decision.first_lap_hypothesis.switched_workflow_dir,
            )
        if decision.observing_candidate_id is not None:
            workflow.checkpoint.observing_candidate_id = decision.observing_candidate_id
        active_hyp = workflow.checkpoint.first_lap_hypothesis
        if active_hyp is not None and decision.action == "observe":
            effective_horizon = (
                active_hyp.verification_horizon_sec
                if active_hyp.verification_horizon_sec is not None
                else derive_inner_verification_horizon_seconds(workflow, inner_dir)
            )
            if effective_horizon is not None:
                workflow.checkpoint.next_check_after_seconds = min(
                    workflow.checkpoint.next_check_after_seconds,
                    effective_horizon,
                )
        elif decision.action == "retire_candidate":
            workflow.checkpoint.first_lap_hypothesis = None
            last_reviewed_overlay_settled = 0
            if decision.observing_candidate_id is None:
                workflow.checkpoint.observing_candidate_id = None

        workflow.checkpoint.last_reviewed_graduation_bytes = max(
            workflow.checkpoint.last_reviewed_graduation_bytes,
            _read_inner_graduation_bytes(inner_dir),
        )
        if decision.action == "observe":
            _clear_settled_or_baseline_active_candidate(workflow, supervisor)
            if active_hyp is not None:
                last_reviewed_overlay_settled = await asyncio.to_thread(
                    count_settled_nodes_for_workflow_source,
                    inner_dir,
                    active_hyp.switched_workflow_dir,
                )
            last_review_completed_monotonic = monotonic()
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
                (decision.candidate_id or supervisor.active_candidate_id or "").strip().lstrip("#")
            )
            if cid and cid != BASELINE_ID:
                workflow.exploration_pool.update(
                    cid,
                    status="retired",
                    branch_stop_reason=decision.analysis_summary or "Retired by Supervisor",
                    analysis_summary=decision.analysis_summary,
                )
                if workflow.checkpoint.observing_candidate_id == cid:
                    workflow.checkpoint.observing_candidate_id = None
                workflow.notify_knowledge_curation_progress()
            supervisor.active_candidate_id = None
            next_s = (
                RsiStep.DIAGNOSE_INNER
                if decision.continue_immediately
                else RsiStep.SLEEP_MONITOR_INNER
            )
            if next_s == RsiStep.SLEEP_MONITOR_INNER:
                last_review_completed_monotonic = monotonic()
            RSI_STATE_GRAPH.validate_transition(state, next_s)
            state = next_s
            workflow.mark_prenode_cycle_settled()
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            await workflow.rotate_lead_if_needed(supervisor)
            continue

        # Stage: `promote_candidate` or `finish` -> 2-pass blind `Checker` verification.
        # Keep `observing_candidate_id` and `first_lap_hypothesis` bound until `BLIND_CHECK`
        # either approves promotion or retires the candidate on `premise_or_bloat`, so a
        # `local_defect` rework turn retains accurate live-candidate observation state.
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

        if verdict.approved:
            workflow.checkpoint.first_lap_hypothesis = None
            last_reviewed_overlay_settled = 0
            if (
                decision.observing_candidate_id is None
                or workflow.checkpoint.observing_candidate_id == cid
            ):
                workflow.checkpoint.observing_candidate_id = None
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
                        + f": {verdict.reason}"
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
                    summary=f"Promoted workflow candidate `#{cid or '0'}` to `mature`: {verdict.reason}",
                )
            feedback = None
            last_review_completed_monotonic = monotonic()
            RSI_STATE_GRAPH.validate_transition(RsiStep.BLIND_CHECK, RsiStep.SLEEP_MONITOR_INNER)
            state = RsiStep.SLEEP_MONITOR_INNER
            workflow.checkpoint.current_stage = state.value
            workflow.save_checkpoint()
            await workflow.rotate_lead_if_needed(supervisor)
            continue

        if cid and cid != BASELINE_ID and verdict.rejection_kind == "premise_or_bloat":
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
                            "Never inspect `git diff` hunks alone: read complete inner candidate source modules, `shared/target_profile.md`, `knowledge/`, and raw training/experiment `artifacts/` plus complete target workflow `.py` files, upstream/downstream runtime call chains, full rendered `.j2` prompt cross-sections outside `git diff`, and `workflow_runtimes/standards/` + `docs/code-style.md` in full; never judge from diff snippets, `record.md`, `watchdog` digests, or runtime status counters.",
                            "Anchor workflow edits on real progress per unit time and compute cost: stand on strongest external floors, verify real behavior distributions, and drive full training convergence to target while upholding code/doc style standards.",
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
    """Execute fresh-context 2-pass cross-family blind `Checker` verification."""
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
        await asyncio.to_thread(build_status_header, inner_dir)
        if inner_dir is not None
        else "No active inner task session is present on disk yet."
    )
    output_root = workflow.session_directory.parent.resolve()
    inner_ctx = (
        build_monitored_session_context(output_root, str(inner_dir))
        or {"session_directory": str(inner_dir)}
        if inner_dir is not None
        else {}
    )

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
                    "spend_telemetry": workflow.combined_spend_telemetry(),
                    "inner_context": inner_ctx,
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
# Zero-token cold-start inner bootstrap and macro-wave filter helpers
# ------------------------------------------------------------------


def _read_inner_graduation_bytes(inner_dir: Path | None) -> int:
    """Return byte length of `<inner>/shared/upstream_graduation.md`, or `0` when absent."""
    if inner_dir is None:
        return 0
    grad_file = inner_dir / "shared" / "upstream_graduation.md"
    if not grad_file.is_file():
        return 0
    with suppress(OSError):
        return max(0, int(grad_file.stat().st_size))
    return 0


def _should_auto_bootstrap_managed_inner(workflow: RsiDefaultWorkflow) -> bool:
    """Return `True` when `rsi-default` should deterministically seed `#0` and launch `<inner>` at 0 tokens."""
    if (
        not workflow.exploration_pool.is_empty()
        or workflow.checkpoint.active_inner_session
        or workflow.checkpoint.managed_inner_sessions
        or workflow.checkpoint.pending_closeout_due
    ):
        return False
    if workflow.checkpoint.auto_launch_inner_session is False:
        return False
    if workflow.task.current_task is None:
        return False
    if workflow.checkpoint.auto_launch_inner_session is True:
        return True
    if (
        workflow.checkpoint.staged_inner_workflow
        or workflow.checkpoint.staged_inner_roles
        or workflow.checkpoint.staged_inner_task_file
    ):
        return True
    return not bool(workflow.reference_sessions)


def _allocate_unused_inner_session_name(workflow: RsiDefaultWorkflow) -> str:
    """Choose an unused `<outer_session>-inner` session name under `output_root` and `sessions.sqlite3`."""
    output_root = workflow.session_directory.parent.resolve()
    base_name = f"{workflow.session_directory.name}-inner"
    bound_names: set[str] = set()
    with suppress(OSError, sqlite3.Error):
        bound_names = set(read_session_bindings())

    candidate = base_name
    suffix = 2
    while (output_root / candidate).exists() or candidate in bound_names:
        candidate = f"{base_name}-{suffix}"
        suffix += 1
    return candidate


def _inspect_inner_bootstrap_record_state(inner_dir: Path) -> Literal["pending", "live", "failed"]:
    """Inspect `<inner>/runtime/workflow.json` during 0-token detached bootstrap startup."""
    record = WorkflowRunner.read_workflow_session(inner_dir)
    if not isinstance(record, Mapping):
        return "pending"
    state = str(record.get("state") or "").strip().lower()
    if state == WorkflowState.RUNNING.value or bool(record.get("standby_live")):
        return "live"
    if state in (
        WorkflowState.STOPPED.value,
        WorkflowState.INTERRUPTED.value,
        WorkflowState.COMPLETED.value,
        "failed",
    ):
        return "failed"
    return "pending"


async def _reap_bootstrap_subprocess(proc: asyncio.subprocess.Process | None) -> None:
    """Terminate and wait for an unfinished detached launcher child without leaking zombies or pipes."""
    if proc is None:
        return
    if proc.returncode is None:
        with suppress(ProcessLookupError, OSError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except TimeoutError:
            with suppress(ProcessLookupError, OSError):
                proc.kill()
            with suppress(ProcessLookupError, OSError):
                await proc.wait()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            with suppress(Exception):
                await asyncio.wait_for(stream.read(), timeout=0.2)


async def _rollback_failed_inner_bootstrap(
    workflow: RsiDefaultWorkflow,
    *,
    inner_name: str,
    inner_dir: Path,
    ws0_dir: Path | None,
) -> None:
    """Clean half-started terminal/storage bindings, `<inner>`, and unlaunched `#0` on bootstrap failure."""
    output_root = workflow.session_directory.parent.resolve()
    terminal_session: dict[str, object] | None = None
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        terminal_session = await find_terminal_session(inner_name)
    with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        await stop_workflow_and_terminal(
            inner_name,
            output_root,
            terminal_session,
            best_effort=True,
            allow_relocated_record=True,
        )
    if terminal_session is not None:
        with suppress(ImportError, OSError, subprocess.SubprocessError, ValueError, RuntimeError):
            await run_terminal(["session", "delete", "--", inner_name], capture_output=True)
    with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
        unbind_session_storage(inner_name, output_root)

    if workflow.checkpoint.active_inner_session == inner_name:
        workflow.checkpoint.active_inner_session = None
    while inner_name in workflow.checkpoint.managed_inner_sessions:
        workflow.checkpoint.managed_inner_sessions.remove(inner_name)
    for cid, sess_list in list(workflow.checkpoint.candidate_inner_sessions.items()):
        while inner_name in sess_list:
            sess_list.remove(inner_name)
        if not sess_list:
            workflow.checkpoint.candidate_inner_sessions.pop(cid, None)

    if inner_dir.is_dir():
        with suppress(OSError):
            remove_directory_tree(inner_dir, ignore_errors=True)

    baseline_ws = ws0_dir
    if baseline_ws is None:
        with suppress(FileNotFoundError):
            base_item = workflow.exploration_pool.get(BASELINE_ID)
            if base_item.code_workspace_path:
                baseline_ws = Path(base_item.code_workspace_path).resolve()
    if (
        workflow.exploration_pool.remove_unsettled_baseline(allow_settled_bootstrap=True)
        and baseline_ws is not None
        and baseline_ws.is_dir()
    ):
        with suppress(OSError):
            remove_directory_tree(baseline_ws, ignore_errors=True)
    workflow.save_checkpoint()


async def bootstrap_managed_inner_session_zero_token(workflow: RsiDefaultWorkflow) -> bool:
    """Seed `#0` and spawn a pre-seeded detached inner Task-layer session at 0 outer `Supervisor` LLM tokens.

    Bootstrap flow:
        verify `_should_auto_bootstrap_managed_inner` & pre-authenticated CLI harness
            --> seed `#0` (`status='mature'` delta-only overlay of resolved Task-layer workflow)
            --> stage `<outer>-inner` (`parent_outer_session.json`, validated/snapshotted `revision_1.json`,
                `shared/operator_intent.md`, snapshotted skills & knowledge; `register_managed=False`)
            --> spawn `python -m forersi run --detach --session <inner> --workflow <#0_dir> ...`
                from `workflow.working_directory`
            --> wait up to `HOST_STARTUP_TIMEOUT_SECONDS` (`60s`) for `<inner>/runtime/workflow.json`
                to report `RUNNING` (or `standby_live`)
            --> bind `<inner>` on outer checkpoint, sync sidebar panes, & enter `SLEEP_MONITOR_INNER`
        [any staging or launch failure] --> reap child, stop/delete half-started terminal & storage binding,
            remove `<inner>` & unlaunched `#0`, and fall back cleanly to `BOOTSTRAP_BASELINE`
    """
    if not _should_auto_bootstrap_managed_inner(workflow):
        return False

    workflow.inner_bootstrap_in_progress = True
    try:
        return await _bootstrap_managed_inner_session_zero_token_locked(workflow)
    finally:
        workflow.inner_bootstrap_in_progress = False


async def _bootstrap_managed_inner_session_zero_token_locked(
    workflow: RsiDefaultWorkflow,
) -> bool:
    """Execute zero-token `#0` seeding and detached inner launch while `inner_bootstrap_in_progress` is active."""
    harness = canonical_harness_name(
        workflow.config.harness or workflow.default_agent_config.harness
    )
    entry_model = workflow.config.entry_model
    entry_effort = workflow.config.entry_effort
    try:
        runtime_cls = get_agent_runtime_class(harness)
        if not await runtime_cls.can_open_standby(
            model=entry_model,
            session_dir=workflow.session_directory,
        ):
            return False
    except Exception:
        return False

    source_workflow = (
        workflow.checkpoint.staged_inner_workflow
        or _resolve_bootstrap_inner_workflow_target(workflow)
    )
    inner_name = _allocate_unused_inner_session_name(workflow)
    output_root = workflow.session_directory.parent.resolve()
    inner_dir = (output_root / inner_name).resolve()
    ws0_dir: Path | None = None

    try:
        seeded = await seed_baseline_workflow_candidate(
            workflow,
            source_workflow=source_workflow,
            actor_name="host-bootstrap",
            actor_model=entry_model,
        )
        ws0_dir = Path(str(seeded["workspace_path"])).resolve()
        staged = await stage_managed_inner_session_files(
            workflow,
            inner_name,
            candidate_id=BASELINE_ID,
            inner_task_file=workflow.checkpoint.staged_inner_task_file,
            fallback_harness=harness,
            fallback_model=entry_model,
            fallback_effort=entry_effort,
            target_workflow_spec=source_workflow,
            register_managed=False,
        )
    except Exception as error:
        logger.warning(
            "Zero-token outer RSI pre-staging fell back to BOOTSTRAP_BASELINE on {}: {}",
            workflow.session_directory.name,
            error,
        )
        await _rollback_failed_inner_bootstrap(
            workflow,
            inner_name=inner_name,
            inner_dir=inner_dir,
            ws0_dir=ws0_dir,
        )
        return False

    cmd: list[str] = [
        sys.executable,
        "-m",
        "forersi",
        "run",
        "--detach",
        "--session",
        inner_name,
        "--workflow",
        str(ws0_dir),
        "--output-dir",
        str(output_root),
        "--cache-dir",
        str(workflow.cache_directory.resolve()),
        "--harness",
        harness,
    ]
    if entry_model:
        cmd.extend(["--model", entry_model])
    if entry_effort:
        cmd.extend(["--effort", str(entry_effort)])
    if workflow.config.elastic_slots:
        cmd.append("--elastic-slots")
    if workflow.config.auto_resume_on_quota_reset or effective_quota_auto_resume_enabled(
        workflow.session_directory
    ):
        cmd.append("--auto-resume-on-quota-reset")

    distinct_inner_task = staged.get("inner_task_file")
    if isinstance(distinct_inner_task, str) and Path(distinct_inner_task).is_file():
        cmd.extend(["--task", distinct_inner_task])
    elif workflow.config.task is not None and workflow.config.task.is_file():
        cmd.extend(["--task", str(workflow.config.task.resolve())])

    for skill in workflow.session_skills:
        cmd.extend(["--skill", str(skill.directory)])
    for kb in workflow.session_knowledge:
        if kb.slug != "workflows" and kb.name != "workflows":
            cmd.extend(["--knowledge", str(kb.directory)])
    for profile_spec in export_session_account_profile_specs(
        workflow.session_directory,
        fallback_specs=workflow.config.account_profiles,
    ):
        cmd.extend(["--account-profile", profile_spec])
    for ref in workflow.reference_sessions:
        rec = WorkflowRunner.read_workflow_session(ref.directory)
        if WorkflowRunner.infer_saved_workflow_name(ref.directory, rec) != workflow.workflow_name:
            cmd.extend(["--reference", str(ref.directory.resolve())])

    launch_ok = False
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(workflow.working_directory),
            env=detached_recovery_process_env(),
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        deadline = monotonic() + HOST_STARTUP_TIMEOUT_SECONDS
        while monotonic() < deadline:
            if (
                workflow.shutting_down
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
            ):
                break
            rec_state = _inspect_inner_bootstrap_record_state(inner_dir)
            if rec_state == "live":
                launch_ok = True
                break
            if rec_state == "failed":
                break
            if proc.returncode is not None:
                break
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.2)
                break
            except TimeoutError:
                pass
        if not launch_ok and _inspect_inner_bootstrap_record_state(inner_dir) == "live":
            launch_ok = True
        if launch_ok and proc is not None and proc.returncode is None:
            with suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
    except Exception as error:
        logger.warning(
            "Zero-token detached inner session launch failed on {} ({}); falling back to Supervisor bootstrap.",
            workflow.session_directory.name,
            error,
        )
    finally:
        if not launch_ok:
            await _reap_bootstrap_subprocess(proc)

    if not launch_ok:
        await _rollback_failed_inner_bootstrap(
            workflow,
            inner_name=inner_name,
            inner_dir=inner_dir,
            ws0_dir=ws0_dir,
        )
        return False

    workflow.register_managed_inner_session(inner_name, make_active=True)
    workflow.record_candidate_inner_session(BASELINE_ID, inner_name, register_managed=True)
    workflow.sync_outer_operator_intent_to_inner(inner_dir)
    workflow.checkpoint.last_reviewed_graduation_bytes = _read_inner_graduation_bytes(inner_dir)
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    await sync_workflow_sidebar_panes(workflow)
    return True


def build_inner_launch_defaults(workflow: RsiDefaultWorkflow) -> dict[str, object]:
    """Build exact host CLI inheritance defaults for launching a managed inner Task-layer session."""
    output_dir = str(workflow.session_directory.parent.resolve())
    cache_dir = str(workflow.cache_directory.resolve())
    harness = str(workflow.config.harness or workflow.default_agent_config.harness)
    entry_model = workflow.config.entry_model
    entry_effort = workflow.config.entry_effort
    elastic_slots = bool(workflow.config.elastic_slots)
    auto_resume = bool(
        workflow.config.auto_resume_on_quota_reset
        or effective_quota_auto_resume_enabled(workflow.session_directory)
    )
    baseline_ws = workflow.baseline_workspace_path()
    workflow_target = (
        str(baseline_ws)
        if baseline_ws is not None
        else _resolve_bootstrap_inner_workflow_target(workflow)
    )
    cli_tokens: list[str] = [
        "--workflow",
        workflow_target,
        "--output-dir",
        output_dir,
        "--cache-dir",
        cache_dir,
        "--harness",
        harness,
    ]
    if entry_model:
        cli_tokens.extend(["--model", entry_model])
    if entry_effort:
        cli_tokens.extend(["--effort", str(entry_effort)])
    if elastic_slots:
        cli_tokens.append("--elastic-slots")
    if auto_resume:
        cli_tokens.append("--auto-resume-on-quota-reset")
    skill_paths = [str(skill.directory) for skill in workflow.session_skills]
    for skill_path in skill_paths:
        cli_tokens.extend(["--skill", skill_path])
    extra_outer_kbs = [
        kb for kb in workflow.session_knowledge if kb.slug != "workflows" and kb.name != "workflows"
    ]
    kb_paths = [str(kb.directory) for kb in extra_outer_kbs]
    for kb_path in kb_paths:
        cli_tokens.extend(["--knowledge", kb_path])
    account_profile_specs = export_session_account_profile_specs(
        workflow.session_directory,
        fallback_specs=workflow.config.account_profiles,
    )
    for profile_spec in account_profile_specs:
        cli_tokens.extend(["--account-profile", profile_spec])
    defaults: dict[str, object] = {
        "workflow": workflow_target,
        "output_dir": output_dir,
        "cache_dir": cache_dir,
        "harness": harness,
        "entry_model": entry_model,
        "entry_effort": entry_effort,
        "elastic_slots": elastic_slots,
        "auto_resume_on_quota_reset": auto_resume,
        "cli_flags": " ".join(shlex.quote(token) for token in cli_tokens),
    }
    if skill_paths:
        defaults["skills"] = [skill.slug for skill in workflow.session_skills]
    if kb_paths:
        defaults["knowledge"] = [kb.slug for kb in extra_outer_kbs]
    if account_profile_specs:
        defaults["account_profiles"] = list(account_profile_specs)
    return defaults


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


def _resolve_bootstrap_inner_workflow_target(workflow: RsiDefaultWorkflow) -> str:
    """Resolve the inner Task-layer `--workflow` target before `#0` is registered on disk."""
    text_chunks: list[str] = []
    if workflow.config.task is not None and workflow.config.task.is_file():
        with suppress(OSError):
            text_chunks.append(workflow.config.task.read_text(encoding="utf-8", errors="replace"))
    intent_path = operator_intent_file_path(workflow.session_directory)
    if intent_path.is_file():
        with suppress(OSError):
            text_chunks.append(intent_path.read_text(encoding="utf-8", errors="replace"))
    if (rev := workflow.task.current_task) is not None:
        text_chunks.append(rev.task_submission.goal)
        text_chunks.extend(rev.task_submission.task_comments)

    ref_specs: list[str] = []
    for ref in workflow.reference_sessions:
        with suppress(OSError, ValueError):
            rec = WorkflowRunner.read_workflow_session(ref.directory)
            if isinstance(rec, Mapping):
                raw_spec = str(rec.get("workflow_spec") or "").strip()
                if raw_spec:
                    ref_specs.append(raw_spec)
            inferred = WorkflowRunner.infer_saved_workflow_name(ref.directory, rec)
            if inferred and inferred not in ref_specs:
                ref_specs.append(inferred)

    resolved = workflow.resolve_coupled_inner_workflow_spec(
        task_text="\n".join(chunk for chunk in text_chunks if chunk),
        reference_workflow_specs=tuple(ref_specs),
    )
    return resolved or WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK


def build_inner_primary_paths(inner_dir: Path | None) -> dict[str, object] | None:
    """Resolve primary inner session brief files, `knowledge/`, and source directories (with legacy `shared/` fallback)."""
    if inner_dir is None:
        return None
    operator_intent = resolve_session_brief_path(inner_dir, OPERATOR_INTENT_FILENAME)
    target_profile = resolve_session_brief_path(inner_dir, TARGET_PROFILE_FILENAME)
    knowledge_index = (inner_dir / "knowledge" / "index.md").resolve()
    reference_landmarks = resolve_session_brief_path(inner_dir, REFERENCE_LANDMARKS_FILENAME)
    experiment_runbook = resolve_session_brief_path(inner_dir, "experiment_runbook.md")
    return {
        "session_directory": str(inner_dir.resolve()),
        "operator_intent_path": str(operator_intent),
        "operator_intent_exists": operator_intent.is_file(),
        "target_profile_path": str(target_profile),
        "target_profile_exists": target_profile.is_file(),
        "knowledge_index_path": str(knowledge_index),
        "knowledge_index_exists": knowledge_index.is_file(),
        "reference_landmarks_path": str(reference_landmarks),
        "reference_landmarks_exists": reference_landmarks.is_file(),
        "experiment_runbook_path": str(experiment_runbook),
        "experiment_runbook_exists": experiment_runbook.is_file(),
        "workspaces_directory": str((inner_dir / "workspaces").resolve()),
        "explorations_directory": str((inner_dir / EXPLORATIONS_DIR_NAME).resolve()),
    }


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
    """Return `True` when `DIAGNOSE_INNER` can transition directly to `SLEEP_MONITOR_INNER` in 1 LLM call."""
    if review.requires_workflow_change or review.ready_to_settle_candidate_or_finish:
        return False
    if workflow.checkpoint.observing_candidate_id:
        return False
    if supervisor.active_candidate_id and supervisor.active_candidate_id != BASELINE_ID:
        return False
    if any(
        item.exploration_id != BASELINE_ID and item.status in ACTIVE_EXPLORATION_STATUSES
        for item in workflow.exploration_pool.list()
    ):
        return False
    if inner_snap is not None and inner_snap.state == WorkflowState.COMPLETED.value:
        return False
    return not (inner_dir is not None and read_task_stop(inner_dir) is not None)


def read_inner_kick_counts(inner_dir: Path | None) -> dict[str, int]:
    """Read per-member `kick_respawn` counts from `<inner>/runtime/workflow`."""
    if inner_dir is None or not inner_dir.is_dir():
        return {}
    wf_runtime = (
        inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    )
    return dict(read_kick_respawn_counts(wf_runtime))


def read_settled_non_baseline_count(inner_dir: Path | None) -> int:
    """Return the count of substantive settled (`mature`, `retired`, `rejected`) non-`#0` nodes in `inner_dir`."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return 0
    with suppress(OSError, sqlite3.Error, ValueError):
        return sum(
            1
            for item in ExplorationPool(inner_dir, read_only=True).list()
            if item.exploration_id != BASELINE_ID
            and item.reused_from is None
            and item.status in ("mature", "retired", "rejected")
            and not is_unprobed_draft_retirement(item)
        )
    return 0


def has_settled_node_on_active_overlay(
    inner_dir: Path | None,
    hypothesis: FirstLapHypothesis,
) -> bool:
    """Return `True` once at least one node executing on `hypothesis.switched_workflow_dir` settles."""
    target_dir = hypothesis.switched_workflow_dir.strip()
    if not target_dir:
        return True
    return count_settled_nodes_for_workflow_source(inner_dir, target_dir) > 0


def detect_inner_frontier_or_gap_stagnation(inner_dir: Path | None) -> str | None:
    """Detect inner hardware-evaluated frontier stagnation, sub-floor micro-tweak plateaus, or local self-retire streaks."""
    if (
        inner_dir is None
        or not (inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        return None
    with suppress(OSError, sqlite3.Error, ValueError):
        pool = ExplorationPool(inner_dir, read_only=True)
        items = pool.list()
        hardware_settled = [
            item
            for _, item in sorted(
                enumerate(items),
                key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
            )
            if item.exploration_id != BASELINE_ID
            and item.reused_from is None
            and item.status in ("mature", "retired", "rejected")
            and not is_unprobed_draft_retirement(item)
        ]
        landmarks = read_reference_landmarks(inner_dir)
        if len(hardware_settled) >= MIN_OUTER_WAKE_EVENTS:
            trailing = hardware_settled[-MIN_OUTER_WAKE_EVENTS:]
            if all(item.status != "mature" or not item.adopted_conditions for item in trailing):
                return (
                    f"inner_frontier_stagnation(trailing_hardware_settled_unadopted="
                    f"{[it.exploration_id for it in trailing]})"
                )
            stagnant_since_advance = compute_settled_since_primary_advance(
                items,
                landmarks=landmarks,
            )
            if stagnant_since_advance >= MIN_OUTER_WAKE_EVENTS:
                return (
                    f"inner_landmark_gap_stagnation(settled_since_primary_advance="
                    f"{stagnant_since_advance},recent={[it.exploration_id for it in trailing]})"
                )
            ref_lag = count_settled_candidates_behind_external_reference(inner_dir, items)
            if ref_lag >= MIN_OUTER_WAKE_EVENTS:
                return f"inner_landmark_gap_stagnation(settled_behind_reference={ref_lag})"

        active_slots = read_active_explorer_slot_count(inner_dir)
        self_retire_streak = measure_self_retire_escalation(
            items, active_explorer_slots=active_slots
        )
        if self_retire_streak:
            return (
                f"inner_local_self_retire_stagnation(streak={self_retire_streak},"
                f"slots={active_slots})"
            )
    return None


def evaluate_inner_process_imbalance_wakeups(
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    *,
    pacing: ProportionalPacingSnapshot | None = None,
    spend_telemetry: Mapping[str, object] | None = None,
    last_zero_eval_burn_bucket: int | None = None,
    last_process_imbalance_bucket: int | None = None,
) -> tuple[list[str], int | None, int | None]:
    """Read-only check for genuine inner stalls on `inner_dir` without mutating checkpoint state.

    Returns `(triggers, next_zero_eval_burn_bucket, next_process_imbalance_bucket)` so the event
    loop commits bucket watermarks strictly after `filter_macro_outer_wake_reasons` accepts them.
    """
    if inner_dir is None or not inner_dir.is_dir():
        return [], None, None
    rec = WorkflowRunner.read_workflow_session(inner_dir)
    if not isinstance(rec, Mapping) or rec.get("state") != WorkflowState.RUNNING.value:
        return [], None, None

    from forersi.workflow_runtimes.monitoring.status_header import collect_session_telemetry_metrics

    try:
        metrics = collect_session_telemetry_metrics(inner_dir)
    except Exception:
        return [], None, None

    uses_eval = bool(int(metrics.get("uses_eval_pool") or 0))
    if not uses_eval:
        return [], None, None

    elapsed_s = int(metrics.get("elapsed_seconds") or 0)
    formal_evals = int(metrics.get("formal_evaluations") or 0)
    inner_cost = float(metrics.get("total_cost_usd") or 0.0)
    off_node_pct = float(metrics.get("off_node_spend_share_pct") or 0.0)
    hw_idle_pct = float(metrics.get("eval_hardware_idle_pct") or 0.0)
    total_units = int(metrics.get("experiment_resource_units") or 0)

    eff_pacing = pacing or resolve_session_proportional_pacing(
        workflow.session_directory,
        active_seconds=workflow.task.elapsed_seconds,
        companion_session_directory=inner_dir,
    )
    spend = spend_telemetry if spend_telemetry is not None else workflow.combined_spend_telemetry()
    raw_cap = spend.get("cost_budget_usd") if isinstance(spend, Mapping) else None
    cost_cap = (
        float(raw_cap)
        if isinstance(raw_cap, int | float)
        and not isinstance(raw_cap, bool)
        and float(raw_cap) > 0.0
        else 65.0
    )
    spend_ratio = inner_cost / max(1.0, cost_cap)
    window_sec = max(240, eff_pacing.cold_start_stall_seconds)

    prior_zero_bucket = (
        last_zero_eval_burn_bucket
        if last_zero_eval_burn_bucket is not None
        else workflow.checkpoint.last_zero_eval_burn_bucket
    )
    prior_imbalance_bucket = (
        last_process_imbalance_bucket
        if last_process_imbalance_bucket is not None
        else workflow.checkpoint.last_process_imbalance_bucket
    )

    triggers: list[str] = []
    next_zero_bucket: int | None = None
    if formal_evals == 0:
        spend_bucket = int(spend_ratio // 0.12)
        time_bucket = elapsed_s // window_sec
        zero_bucket = max(spend_bucket, time_bucket)
        if zero_bucket >= 1 and zero_bucket > prior_zero_bucket:
            next_zero_bucket = zero_bucket
            triggers.append(
                f"inner_zero_eval_burn(formal_evals=0,inner_cost=${inner_cost:.2f},"
                f"spend_ratio={spend_ratio:.0%},elapsed={elapsed_s}s)"
            )
    else:
        next_zero_bucket = 0

    # Never let outer oversight's own spend share wake outer Supervisor in a positive feedback loop;
    # trigger process-imbalance wakeups strictly on genuine inner execution/hardware stalls, with
    # `imbalance_window` smoothly dilated by `outer_overhead_dilation` (never hard-muted).
    imbalance_window = max(300, round(window_sec * eff_pacing.outer_overhead_dilation))
    imbalance_bucket = int(spend_ratio // 0.15) + (elapsed_s // imbalance_window)
    high_hw_idle = total_units > 0 and hw_idle_pct > 90.0 and elapsed_s >= imbalance_window
    high_inner_off_node_stall = off_node_pct >= 78.0 and (formal_evals == 0 or high_hw_idle)
    next_imbalance_bucket: int | None = None
    if (
        elapsed_s >= imbalance_window
        and (inner_cost >= 4.0 or spend_ratio >= 0.10)
        and (high_inner_off_node_stall or high_hw_idle)
        and imbalance_bucket > prior_imbalance_bucket
    ):
        next_imbalance_bucket = imbalance_bucket
        triggers.append(
            f"inner_process_imbalance(off_node={off_node_pct:.0f}%,"
            f"hw_idle={hw_idle_pct:.0f}%,"
            f"formal_evals={formal_evals},inner_cost=${inner_cost:.2f})"
        )
    return triggers, next_zero_bucket, next_imbalance_bucket


_IMMEDIATE_OUTER_WAKE_PREFIXES: tuple[str, ...] = (
    "overlay_rolled_back",
    "overlay_rejected",
    "overlay_progress_advanced",
    "inner_session_",
    "inner_experiment_team_blocked",
    "inner_zero_eval_burn",
    "operator_",
    "coordinator_",
    "supervisor_kicked_respawn",
    "checker_rework_requested",
)


def _is_immediate_outer_wake_reason(reason: str) -> bool:
    """Return `True` for hard inner faults, operator steers, or post-switch overlay progress."""
    bare = reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
    return bare.startswith(_IMMEDIATE_OUTER_WAKE_PREFIXES)


def filter_macro_outer_wake_reasons(
    raw_reasons: Sequence[str],
    *,
    workflow: RsiDefaultWorkflow,
    inner_dir: Path | None,
    pre_sleep_settled: int,
    last_reviewed_kicks: Mapping[str, int],
    last_stagnation_settled_count: int,
    last_self_retire_escalation_watermark: int = 0,
    in_outer_cooldown: bool = False,
) -> tuple[list[str], int, int]:
    """Filter raw `SessionMonitor` signals down to macro Workflow-layer wave or structural inflections."""
    macro: list[str] = []
    current_kicks = read_inner_kick_counts(inner_dir)
    kick_delta_since_review = sum(
        max(0, count - int(last_reviewed_kicks.get(member, 0)))
        for member, count in current_kicks.items()
    )
    repeated_member_kick = any(
        count >= 2 and count > int(last_reviewed_kicks.get(member, 0))
        for member, count in current_kicks.items()
    )

    current_settled = read_settled_non_baseline_count(inner_dir)
    wave_target = workflow.default_outer_wave_events(inner_dir)
    active_hyp = workflow.checkpoint.first_lap_hypothesis
    observing_overlay = bool(active_hyp is not None or workflow.checkpoint.observing_candidate_id)

    for reason in raw_reasons:
        bare = reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
        if bare == "baseline_settled":
            continue
        if bare == "inner_upstream_graduation_updated":
            if not in_outer_cooldown and not observing_overlay:
                macro.append(reason)
            continue
        if bare.startswith("inner_kick_respawn_published"):
            if (kick_delta_since_review >= 2 or repeated_member_kick) and not in_outer_cooldown:
                macro.append(f"repeated_inner_kick_respawns(delta=+{kick_delta_since_review})")
            continue
        if bare.startswith("overlay_progress_advanced"):
            macro.append(reason)
            continue
        if bare.startswith("inner_progress_advanced"):
            if active_hyp is not None and has_settled_node_on_active_overlay(inner_dir, active_hyp):
                macro.append(reason)
                continue
            if current_settled - pre_sleep_settled >= wave_target and not in_outer_cooldown:
                macro.append(reason)
            continue
        if bare == "inner_watchdog_intervention_published":
            continue
        if in_outer_cooldown and not _is_immediate_outer_wake_reason(reason):
            continue
        macro.append(reason)

    if (
        not in_outer_cooldown
        and not observing_overlay
        and _read_inner_graduation_bytes(inner_dir)
        > workflow.checkpoint.last_reviewed_graduation_bytes
        and "inner_upstream_graduation_updated" not in macro
    ):
        macro.append("inner_upstream_graduation_updated")

    stagnation_wave_step = max(MIN_OUTER_WAKE_EVENTS, wave_target)
    next_stagnation_count = last_stagnation_settled_count
    next_self_retire_watermark = last_self_retire_escalation_watermark
    stagnation_due = (
        not in_outer_cooldown
        and current_settled >= last_stagnation_settled_count + stagnation_wave_step
    )
    if not in_outer_cooldown and inner_dir is not None:
        db_file = inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_file.is_file():
            with suppress(OSError, sqlite3.Error, ValueError):
                inner_items = ExplorationPool(inner_dir, read_only=True).list()
                inner_slots = max(1, read_active_explorer_slot_count(inner_dir))
                self_retire_streak = measure_self_retire_escalation(
                    inner_items,
                    active_explorer_slots=inner_slots,
                )
                if self_retire_streak == 0:
                    next_self_retire_watermark = 0
                elif (
                    next_self_retire_watermark == 0
                    or self_retire_streak >= next_self_retire_watermark + max(2, inner_slots)
                ):
                    next_self_retire_watermark = self_retire_streak
                    stagnation_due = True
    if stagnation_due and (stagnation := detect_inner_frontier_or_gap_stagnation(inner_dir)):
        next_stagnation_count = current_settled
        if stagnation not in macro:
            macro.append(stagnation)
    return macro, next_stagnation_count, next_self_retire_watermark


def compute_first_lap_slot_summary(
    inner_dir: Path | None,
    hypothesis: FirstLapHypothesis | None,
) -> dict[str, object] | None:
    """Summarize active vs legacy workflow slot transition counts for an active `FirstLapHypothesis`."""
    if hypothesis is None:
        return None
    active_dir = hypothesis.switched_workflow_dir.strip()
    on_active = 0
    on_legacy = 0
    if inner_dir is not None and inner_dir.is_dir():
        active_wf_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / "active_workflow.json"
        if active_wf_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                raw_aw = json.loads(active_wf_file.read_text(encoding="utf-8"))
                if isinstance(raw_aw, dict) and raw_aw.get("workflow_dir"):
                    active_dir = str(raw_aw["workflow_dir"]).strip() or active_dir
        items_by_id = {}
        db_file = inner_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if db_file.is_file():
            with suppress(OSError, ValueError, sqlite3.Error):
                items_by_id = {
                    it.exploration_id: it
                    for it in ExplorationPool(inner_dir, read_only=True).list()
                    if it.exploration_id
                }
        active_targets = normalize_workflow_source_targets(active_dir)
        states_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        if states_file.is_file():
            with suppress(OSError, json.JSONDecodeError):
                raw_states = json.loads(states_file.read_text(encoding="utf-8"))
                members = raw_states.get("members") if isinstance(raw_states, dict) else None
                if isinstance(members, list):
                    for entry in members:
                        if not isinstance(entry, dict) or entry.get("role") != "Explorer":
                            continue
                        item_ids = entry.get("item_ids") or []
                        if not item_ids:
                            on_active += 1
                            continue
                        item = items_by_id.get(str(item_ids[0]))
                        if item is not None and matches_workflow_source(
                            item.workflow_source,
                            active_targets,
                        ):
                            on_active += 1
                        else:
                            on_legacy += 1
    return {
        "switched_workflow_dir": active_dir,
        "target_mechanism": hypothesis.target_mechanism,
        "expected_observable_delta": hypothesis.expected_observable_delta,
        "falsification_signal": hypothesis.falsification_signal,
        "verification_horizon_sec": hypothesis.verification_horizon_sec,
        "switched_at_elapsed": hypothesis.switched_at_elapsed,
        "slots_on_active_workflow": on_active,
        "slots_pinned_to_legacy_workflow": on_legacy,
    }


def resolve_active_inner_dir(workflow: RsiDefaultWorkflow) -> Path | None:
    """Resolve the explicitly bound managed inner session directory on disk (never read-only `--reference`)."""
    if workflow.checkpoint.active_inner_session:
        _, _, target = resolve_monitored_session_target(
            workflow.session_directory.parent.resolve(),
            workflow.checkpoint.active_inner_session,
        )
        resolved_target = target.resolve()
        if (
            resolved_target.is_dir()
            and resolved_target != workflow.session_directory.resolve()
            and resolved_target not in workflow.reference_session_directories()
        ):
            return resolved_target
    return None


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
                fact="Primary workflow principle & code-style standard (re-read in full on Turn 1 and after compaction).",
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
    latest_review = resolve_session_brief_path(workflow.session_directory, "latest_rsi_review.md")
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
        "Keep every user requirement from outer/inner `operator_intent.md` active across turns, track solved bottlenecks versus open floor or convergence gaps, and inspect full-module source, full rendered `.j2` prompts, and raw `artifacts/` outputs beyond `git diff`.",
    ]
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
            "Never inspect `git diff` hunks alone: read complete inner `shared/target_profile.md`, `knowledge/`, `shared/reference_landmarks.json`, complete candidate business source modules, and raw experiment/training `artifacts/` directly, plus complete target workflow `.py` files, upstream/downstream runtime call chains, and full rendered `.j2` prompts outside `git diff`.",
            "Re-read `workflow_runtimes/standards/` and `docs/code-style.md` in full at stage transitions and post-compaction recovery, citing concrete primary evidence in diagnoses and handoffs.",
            "Keep workflow overlays minimal, task-agnostic, and delta-only, targeting exploration guidance, behavioral probes, training convergence to target, and blind-review mechanisms.",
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
    wake_reasons: Sequence[str],
    first_lap_summary: dict[str, object] | None,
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
        f"- Wake reasons: {list(wake_reasons)}",
        f"- Active/observing workflow candidate: `{cand_id or 'none'}`",
        "- Full-source & raw-artifact discipline (never inspect `git diff` hunks alone): re-read `workflow_runtimes/standards/` and `docs/code-style.md` in full at stage transitions and post-compaction recovery alongside complete inner `shared/target_profile.md` and `knowledge/`, complete candidate business source files, raw training/experiment `artifacts/`, complete target workflow `.py` modules + runtime call chains, and full rendered `.j2` prompts outside `git diff`.",
    ]
    if first_lap_summary is not None:
        rsi_dyn_rows.append(
            f"- Active First-Lap Hypothesis: `{first_lap_summary['target_mechanism']}` | "
            f"expected_delta=`{first_lap_summary['expected_observable_delta']}` | "
            f"slots_active={first_lap_summary['slots_on_active_workflow']}, "
            f"slots_legacy={first_lap_summary['slots_pinned_to_legacy_workflow']}"
        )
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
        items=tuple(workflow.exploration_pool.list()),
    )
