# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous KV-cached `AuditorAgent` supervision loop, periodic owner reflection, and execution."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts, summarize_wake_reasons_compact
from forersi.workflow_runtimes.exploration_pool import (
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    is_unprobed_draft_retirement,
)
from forersi.workflow_runtimes.exploration_pool.cycle_checkpoint import has_active_role_quota
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.handoffs.briefing import (
    DeadEndAutopsy,
    Turn1Briefing,
    VerifiedFact,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.register import (
    append_working_register_reminder,
    archive_and_clear_seat_scratchpad,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.monitoring.activity_pulse import (
    MemberInFlightPulse,
    read_agent_state_rows,
    read_pool_items_safe,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import resolve_session_proportional_pacing
from forersi.workflow_runtimes.monitoring.status_header import build_status_header
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    collect_session_telemetry_metrics,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.diff_collector import compute_session_tree_review_digest

from .checkpoint import (
    capture_applied_interventions,
    compute_pool_anomaly_streaks,
    format_active_wake_policy_summary,
    format_watchdog_self_utilization_telemetry,
    merge_pending_interventions,
    read_pending_agent_inboxes,
    reconcile_pending_interventions,
)
from .tools import (
    AuditorAgent,
    WatchdogDecision,
    resolve_target_task_declaration_path,
)
from .wakeup_monitor import (
    WATCHDOG_CAUSAL_RESET_FILENAME,
    cap_watchdog_checkin_horizon,
    compute_idle_empty_hardware_grace_seconds,
    derive_watchdog_checkin_horizon_seconds,
    wait_for_watchdog_anomaly,
)

if TYPE_CHECKING:
    from .workflow import SidecarWatchdogWorkflow

__all__ = [
    "apply_watchdog_decision",
    "maybe_rotate_watchdog_causally",
    "run_watchdog_loop",
]


async def run_watchdog_loop(workflow: SidecarWatchdogWorkflow, workspace_id: str) -> None:
    """Drive the zero-idle-token continuous `AuditorAgent` two-gear supervision loop.

    Called by `SidecarWatchdogWorkflow.run_lead_subflow`. Separates lean incremental circuit-breaker
    check-ins (`1..N-1`) from periodic full-owner strategic reflections (`review_number % N == 0`,
    default `N=5`, `0` disables) while maintaining causal accountability and 4D quota/context handoffs:

        sync_from_attached_parent() --> wait_for_watchdog_anomaly() (0-token sleep)
            --> ensure_lead_member() + maybe_rotate_watchdog_causally()
            --> compute `is_owner_reflection_turn` & `watchdog_self_telemetry`
            --> render `auditor/review.j2` (+ `auditor/owner_reflection.j2` every N-th wakeup)
            --> request_submission(submit_watchdog_audit)
                +-- [fault/abort] --> rollback pre-wait watermarks or isolate conversation fault
                +-> apply_watchdog_decision() + record `checkin_history` + persist quiet horizon
    """
    standalone_one_shot = workflow.attached_parent is None
    while (
        not workflow.shutting_down
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        await workflow.sync_from_attached_parent()
        target_dir = workflow.resolve_target_session_dir()
        if target_dir is None or not target_dir.is_dir():
            return

        pre_wait_watermarks = workflow.checkpoint.snapshot_watermarks()
        pre_wait_zero_probe_keys = set(workflow.alerted_zero_probe_keys)
        if standalone_one_shot:
            rec = read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            if not target_live:
                pulses = await asyncio.to_thread(
                    workflow.target_monitor.pulse_monitor.sample_session,
                    target_dir,
                )
                wake_reasons = ["standalone_forensic_audit"]
            else:
                wake_reasons, pulses = await wait_for_watchdog_anomaly(workflow, target_dir)
        else:
            wake_reasons, pulses = await wait_for_watchdog_anomaly(workflow, target_dir)

        if not wake_reasons or workflow.shutting_down:
            return
        if workflow.attached_parent is not None:
            await workflow.sync_from_attached_parent()
            if (
                workflow.shutting_down
                or workflow.attached_close_event.is_set()
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
                or not has_active_role_quota(workflow, AuditorAgent)
            ):
                return

        rev_num = workflow.checkpoint.review_number + 1
        decision_applied = False
        suppress_watermark_rollback = False
        dispatched_feedback: str | None = None
        try:
            auditor = await workflow.ensure_lead_member(workspace_id)
            auditor = await maybe_rotate_watchdog_causally(
                workflow,
                auditor,
                target_dir,
                workspace_id=workspace_id,
            )
            dispatched_feedback = workflow.checkpoint.pending_feedback
            if dispatched_feedback:
                auditor.add_to_inbox(
                    dispatched_feedback,
                    sender="coordinator",
                    coalesce_key="operator_steering",
                )
            prior_expectation = (
                {
                    "expected_delta_evidence": workflow.checkpoint.expected_delta_evidence,
                    "prior_due_reason": workflow.checkpoint.prior_due_reason,
                    "last_checkin_metrics": workflow.checkpoint.last_checkin_metrics,
                }
                if workflow.checkpoint.initial_checkin_done
                and workflow.checkpoint.last_checkin_metrics
                else None
            )
            inner_target_dir = workflow.resolve_managed_inner_session_dir(target_dir)
            intent_path = operator_intent_file_path(target_dir)
            intent_exists = intent_path.is_file()
            local_intent_candidate = operator_intent_file_path(workflow.session_directory)
            local_intent_path = (
                local_intent_candidate
                if (
                    workflow.session_directory.resolve() != target_dir.resolve()
                    and local_intent_candidate.is_file()
                )
                else None
            )
            raw_task_decl_path = resolve_target_task_declaration_path(target_dir) or (
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
            )
            inner_intent_paths: list[str] = []
            if inner_target_dir is not None:
                inner_intent = operator_intent_file_path(inner_target_dir)
                if inner_intent.is_file():
                    inner_intent_paths.append(str(inner_intent))
                elif (
                    inner_decl := resolve_target_task_declaration_path(inner_target_dir)
                ) is not None:
                    inner_intent_paths.append(str(inner_decl))
            standards = [
                str(p) for p in resolve_principle_paths(("oversight", "eval", "code_style"))
            ]
            reanchor_paths = [
                str(intent_path if intent_exists else raw_task_decl_path),
                *([str(local_intent_path)] if local_intent_path is not None else []),
                *inner_intent_paths,
                *standards,
            ]

            def load_target_snapshot(
                session_root: Path = target_dir,
                inner_root: Path | None = inner_target_dir,
            ) -> tuple[list[dict[str, object]], list[ExplorationItem], list[ExplorationItem]]:
                return (
                    read_agent_state_rows(session_root),
                    read_pool_items_safe(session_root),
                    read_pool_items_safe(inner_root) if inner_root is not None else [],
                )

            target_state_rows, target_items, inner_items_reviewed = await asyncio.to_thread(
                load_target_snapshot
            )
            pre_pending_inboxes = (
                read_pending_agent_inboxes(target_dir, parent_workflow=workflow.attached_parent)
                if workflow.attached_parent is not None
                else await asyncio.to_thread(read_pending_agent_inboxes, target_dir)
            )
            header_lead_ws = _resolve_lead_workspace(target_items)
            intervention_followups, still_open_interventions = reconcile_pending_interventions(
                workflow.checkpoint.pending_interventions,
                pulses=pulses,
                agent_state_rows=target_state_rows,
                items=target_items,
                pending_agent_inboxes=pre_pending_inboxes,
                current_review_number=rev_num,
            )
            landed_interventions = max(
                0, len(intervention_followups) - len(still_open_interventions)
            )
            current_tree_digest, current_file_digests = await asyncio.to_thread(
                compute_session_tree_review_digest,
                target_dir,
                workspace_path=header_lead_ws,
            )
            prior_file_digests = workflow.checkpoint.last_reviewed_file_digests
            changed_since = sorted(
                k for k, d in current_file_digests.items() if prior_file_digests.get(k) != d
            )
            deleted_since = sorted(
                f"{k} (removed)" for k in prior_file_digests if k not in current_file_digests
            )
            review_tree_delta = {
                "tree_digest": current_tree_digest,
                "prior_tree_digest": workflow.checkpoint.last_reviewed_tree_digest,
                "changed_files": [*changed_since, *deleted_since],
                "unchanged_count": max(0, len(current_file_digests) - len(changed_since)),
            }

            base_reflection_interval = workflow.effective_watchdog_reflection_interval(
                target_dir,
                inner_dir=inner_target_dir,
            )
            turn_pacing = await asyncio.to_thread(
                resolve_session_proportional_pacing,
                target_dir,
                companion_session_directory=inner_target_dir,
            )
            # `overhead_dilation` already throttles how frequently Watchdog wakes up; avoid
            # double-penalizing strategic reflection by dilating `reflection_interval` again.
            reflection_interval = base_reflection_interval
            prior_reflection_count = max(
                workflow.checkpoint.reflection_count,
                sum(1 for sample in workflow.checkpoint.checkin_history if sample.is_reflection),
            )
            last_reflection_review_number = max(
                workflow.checkpoint.last_reflection_review_number,
                max(
                    (
                        sample.review_number
                        for sample in workflow.checkpoint.checkin_history
                        if sample.is_reflection
                    ),
                    default=0,
                ),
            )
            periodic_reflection_due = bool(
                reflection_interval > 0
                and rev_num - last_reflection_review_number >= reflection_interval
            )
            mid_horizon_reflection_due = bool(
                reflection_interval > 0
                and prior_reflection_count == 0
                and rev_num >= 2
                and turn_pacing.time_budget_seconds is not None
                and turn_pacing.remaining_time_ratio <= 0.55
            )
            is_owner_reflection_turn = (
                reflection_interval > 0
                and rev_num > 0
                and (periodic_reflection_due or mid_horizon_reflection_due)
            )
            reflection_cycle_number = (
                (prior_reflection_count + 1) if is_owner_reflection_turn else 0
            )
            next_reflection_in = (
                max(1, reflection_interval - (rev_num - last_reflection_review_number))
                if reflection_interval > 0 and not is_owner_reflection_turn
                else 0
            )
            next_reflection_review_number = (
                rev_num + next_reflection_in if next_reflection_in > 0 else 0
            )
            effective_wake_reasons = (
                [
                    f"periodic_owner_strategic_reflection(cycle={reflection_cycle_number},interval={reflection_interval})",
                    *wake_reasons,
                ]
                if is_owner_reflection_turn
                else list(wake_reasons)
            )

            compacted_now = auditor.compaction_reanchor_due
            principles_refresh_reason = auditor.principles_refresh_reason(auditor.audit_tools.step)
            register_reanchor_due = auditor.reanchor_due
            has_continuous_watchdog_context = bool(
                workflow.checkpoint.initial_checkin_done
                and auditor.agent_runtime.has_saved_conversation()
                and not register_reanchor_due
                and not compacted_now
                and not standalone_one_shot
            )
            incremental_watchdog_turn = bool(
                has_continuous_watchdog_context and not is_owner_reflection_turn
            )
            incremental_settled_skip = (
                tuple(workflow.checkpoint.seen_reviewed_settled_ids)
                if has_continuous_watchdog_context
                else ()
            )
            header = await asyncio.to_thread(
                build_status_header,
                target_dir,
                pulses=pulses,
                wake_reasons=effective_wake_reasons,
                prior_expectation=prior_expectation,
                principle_reanchor_paths=reanchor_paths,
                review_tree_delta=review_tree_delta,
                already_reviewed_settled_ids=incremental_settled_skip,
                incremental_watchdog_turn=incremental_watchdog_turn,
            )
            inner_telemetry_header = ""
            if inner_target_dir is not None:
                inner_pulses = await asyncio.to_thread(
                    workflow.target_monitor.pulse_monitor.sample_session,
                    inner_target_dir,
                )
                inner_telemetry_header = await asyncio.to_thread(
                    build_status_header,
                    inner_target_dir,
                    pulses=inner_pulses,
                    companion_session_directory=target_dir,
                )
            combined_spend: Mapping[str, object] | None = None
            parent_spend_fn = getattr(workflow.attached_parent, "combined_spend_telemetry", None)
            if callable(parent_spend_fn):
                with suppress(Exception):
                    if isinstance(raw_parent_spend := parent_spend_fn(), Mapping):
                        combined_spend = dict(raw_parent_spend)

            watchdog_self_telemetry = await asyncio.to_thread(
                format_watchdog_self_utilization_telemetry,
                workflow.checkpoint,
                target_dir=target_dir,
                sidecar_dir=workflow.session_directory,
                inner_dir=inner_target_dir,
                review_number=rev_num,
                reflection_interval=reflection_interval,
                detailed=is_owner_reflection_turn,
                landed_intervention_count=landed_interventions,
                open_intervention_count=len(still_open_interventions),
            )
            active_policy_txt = format_active_wake_policy_summary(
                workflow.checkpoint.wake_policy,
                snoozed_member_steps=workflow.checkpoint.snoozed_member_steps,
            )
            review_body = workflow.render_role_prompt(
                "auditor/review.j2",
                {
                    "review_number": rev_num,
                    "standalone_readonly_mode": standalone_one_shot,
                    "target_session_directory": target_dir,
                    "inner_session_directory": inner_target_dir,
                    "inner_telemetry_header": inner_telemetry_header,
                    "combined_spend_telemetry": combined_spend,
                    "operator_intent_path": intent_path,
                    "operator_intent_exists": intent_exists,
                    "local_operator_intent_path": local_intent_path,
                    "raw_task_declaration_path": raw_task_decl_path,
                    "wake_reasons": effective_wake_reasons,
                    "prior_expectation": prior_expectation,
                    "intervention_followups": intervention_followups,
                    "principle_paths": standards,
                    "principle_reanchor_paths": reanchor_paths,
                    "compaction_reanchor_due": compacted_now,
                    "principles_refresh_due": principles_refresh_reason is not None,
                    "principles_refresh_reason": principles_refresh_reason or "",
                    "telemetry_header": header,
                    "watchdog_self_telemetry": watchdog_self_telemetry,
                    "watchdog_reflection_interval": reflection_interval,
                    "is_owner_reflection_turn": is_owner_reflection_turn,
                    "reflection_cycle_number": reflection_cycle_number,
                    "next_reflection_in": next_reflection_in,
                    "next_reflection_review_number": next_reflection_review_number,
                    "active_wake_policy_summary": active_policy_txt,
                },
            )
            user_hdr = workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": auditor.workgroup.workgroup_name,
                    "viewer_member": auditor.get_full_name(),
                },
            )
            mode_tag = (
                f"Full-Owner Strategic Reflection #{reflection_cycle_number}"
                if is_owner_reflection_turn
                else "Incremental circuit-breaker check-in"
            )
            compact_wake_tag = summarize_wake_reasons_compact(effective_wake_reasons, empty="initial")
            watchdog_register_lines = [
                f"- Target session: `{target_dir}`"
                + (f" | Managed inner session: `{inner_target_dir}`" if inner_target_dir else ""),
                f"- Check-in `#{rev_num}` ({mode_tag}) | Trigger: {compact_wake_tag}",
                f"- Active wake policy: {active_policy_txt or 'default'}",
            ]
            if workflow.checkpoint.expected_delta_evidence:
                watchdog_register_lines.append(
                    f"- Prior expected physical delta: {workflow.checkpoint.expected_delta_evidence}"
                )
            if workflow.checkpoint.last_heartbeat_summary:
                watchdog_register_lines.append(
                    f"- Last check-in summary: {workflow.checkpoint.last_heartbeat_summary}"
                )
            watchdog_register_lines.extend(f"- {line}" for line in intervention_followups)
            outbound_prompt = append_working_register_reminder(
                merge_prompts([user_hdr, review_body]),
                workflow.session_directory,
                target_session_directory=target_dir,
                active_step="watchdog_review",
                active_member=auditor.get_full_name(),
                compaction_events=auditor.observed_compaction_events,
                compaction_reanchor_due=register_reanchor_due,
                dynamic_sections=(
                    (
                        "Watchdog Continuity, Wake Policy & Intervention Follow-Through",
                        watchdog_register_lines,
                    ),
                ),
                active_workspace=header_lead_ws,
                default_topics=("oversight", "eval", "code_style"),
                items=target_items,
            )
            auditor.pending_decision = None
            try:
                ok = await auditor.request_submission(
                    outbound_prompt,
                    auditor.audit_tools,
                    retry_prompt=(
                        "Your visible check-in analysis is already in context: call "
                        "`submit_watchdog_audit` directly now without repeating your prose."
                    ),
                )
                if not ok or auditor.pending_decision is None:
                    raise AgentStepSubmissionError(
                        f"{auditor.get_full_name()} did not call `submit_watchdog_audit`.",
                        agent=auditor,
                        step=auditor.audit_tools.step,
                    )
            except AgentKickedTurnError:
                continue
            except AgentQuotaExhaustedError as quota_error:
                if await workflow.failover_exhausted_agent(
                    quota_error,
                    required_roles=(AuditorAgent,),
                ):
                    continue
                raise
            except AgentTurnError as turn_err:
                if not is_conversation_local_turn_fault(
                    turn_err,
                    model_verified=auditor.ensure_model_verified_from_history(),
                    include_exhausted_transient=True,
                ):
                    raise
                await isolate_local_worker_fault(auditor, reason=f"watchdog_review: {turn_err}")
                if standalone_one_shot:
                    raise
                suppress_watermark_rollback = True
                cooldown_sec = int(
                    max(
                        60.0,
                        float(
                            derive_watchdog_checkin_horizon_seconds(
                                workflow,
                                target_dir,
                                inner_dir=inner_target_dir,
                            )
                            or 120.0
                        ),
                    )
                )
                now_wall = time.time()
                workflow.checkpoint.next_check_after_seconds = cooldown_sec
                workflow.checkpoint.next_check_at_epoch = now_wall + float(cooldown_sec)
                workflow.checkpoint.quiet_until_epoch = now_wall + float(min(60, cooldown_sec))
                workflow.save_checkpoint()
                continue
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    auditor,
                    workflow_stopping=(
                        workflow.shutting_down
                        or workflow.stop_requested.is_set()
                        or workflow.task.should_stop
                    ),
                ):
                    if auditor.agent_name in auditor.workgroup.agents:
                        await auditor.workgroup.discard_member(auditor)
                    continue
                raise

            decision = auditor.pending_decision
            applied_meta = await apply_watchdog_decision(
                workflow,
                auditor,
                decision,
                target_dir=target_dir,
                inner_dir=inner_target_dir,
                pulses=pulses,
                review_number=rev_num,
            )
            # Resample live post-turn state so intervention baselines, telemetry, step-snooze
            # anchors, and anomaly watermarks reflect current reality rather than stale pre-turn state.
            post_pulses = await asyncio.to_thread(
                workflow.target_monitor.pulse_monitor.sample_session,
                target_dir,
            )
            post_state_rows, post_items, post_inner_items = await asyncio.to_thread(
                load_target_snapshot
            )
            workflow.checkpoint.review_number = rev_num
            workflow.checkpoint.last_heartbeat_summary = (
                decision.summary.strip()[:240]
                if decision.summary.strip()
                else f"Check-in #{rev_num} (`{decision.action}`, quiet; trigger: {summarize_wake_reasons_compact(wake_reasons)[:140]})"
            )
            new_interventions = capture_applied_interventions(
                action=decision.action,
                steers=decision.steers_map(),
                queued_steers=decision.queued_steers_map(),
                kick_target_member=decision.kick_target_member,
                summary=decision.summary,
                invalidate_node_ids=decision.invalidate_node_ids,
                demote_mature_node_ids=decision.demote_mature_node_ids,
                role_quotas=decision.role_quotas_map(),
                intent_ambiguity_notice=decision.intent_ambiguity_notice,
                pulses=post_pulses,
                agent_state_rows=post_state_rows,
                review_number=rev_num,
            )
            workflow.checkpoint.pending_interventions = merge_pending_interventions(
                still_open_interventions,
                new_interventions,
            )
            decision_applied = True
            if dispatched_feedback and workflow.checkpoint.pending_feedback:
                current_fb = workflow.checkpoint.pending_feedback.strip()
                clean_disp = dispatched_feedback.strip()
                if current_fb == clean_disp:
                    workflow.checkpoint.pending_feedback = None
                elif current_fb.startswith(clean_disp):
                    workflow.checkpoint.pending_feedback = (
                        current_fb[len(clean_disp) :].strip() or None
                    )

            if decision.wake_policy is not None:
                workflow.checkpoint.wake_policy = decision.wake_policy
            workflow.checkpoint.horizon_mode = decision.horizon_mode
            active_policy = workflow.checkpoint.wake_policy

            metrics_now = await asyncio.to_thread(
                collect_session_telemetry_metrics,
                target_dir,
                pulses=post_pulses,
                items=post_items,
            )
            post_pacing = await asyncio.to_thread(
                resolve_session_proportional_pacing,
                target_dir,
                active_seconds=float(metrics_now.get("elapsed_seconds") or 0.0) or None,
                companion_session_directory=inner_target_dir,
            )
            idle_empty_q_s = int(metrics_now.get("idle_hardware_empty_queue_seconds") or 0)
            total_u = int(metrics_now.get("experiment_resource_units") or 0)
            free_u = int(metrics_now.get("free_experiment_units") or 0)
            non_def_q = int(metrics_now.get("non_deferred_queued_nodes") or 0)
            baseline_settled_post = bool(
                workflow.checkpoint.seen_baseline_settled
                or any(
                    it.exploration_id == BASELINE_ID and it.status in ("mature", "retired")
                    for it in post_items
                )
            )
            hardware_all_idle_empty_queue = (
                baseline_settled_post and total_u > 0 and free_u >= total_u and non_def_q == 0
            )
            if not hardware_all_idle_empty_queue:
                workflow.checkpoint.seen_idle_empty_hw_watermark = 0
            else:
                idle_grace_s, _ = compute_idle_empty_hardware_grace_seconds(
                    metrics_now,
                    post_pacing,
                )
                prior_wm = workflow.checkpoint.seen_idle_empty_hw_watermark
                if idle_empty_q_s >= idle_grace_s or (
                    prior_wm > 0 and idle_empty_q_s >= prior_wm
                ):
                    workflow.checkpoint.seen_idle_empty_hw_watermark = idle_empty_q_s
                else:
                    workflow.checkpoint.seen_idle_empty_hw_watermark = 0
            if decision.next_check_after_seconds is not None:
                raw_horizon: int | None = (
                    max(
                        int(decision.next_check_after_seconds), int(active_policy.min_quiet_seconds)
                    )
                    if decision.horizon_mode != "tight" and active_policy.min_quiet_seconds > 0
                    else int(decision.next_check_after_seconds)
                )
            else:
                raw_horizon = derive_watchdog_checkin_horizon_seconds(
                    workflow,
                    target_dir,
                    inner_dir=inner_target_dir,
                    fallback_elapsed_seconds=float(metrics_now.get("elapsed_seconds") or 0.0),
                    pacing=post_pacing,
                )
            has_active_work = any(
                int(metrics_now.get(k) or 0) > 0
                for k in ("exploring_nodes", "queued_for_experiment_nodes", "experimenting_nodes")
            )
            resolved_horizon = cap_watchdog_checkin_horizon(
                workflow,
                target_dir,
                raw_horizon,
                pulses=post_pulses,
                has_active_items=has_active_work,
                inner_dir=inner_target_dir,
                pacing=post_pacing,
            )
            now_wall = time.time()
            effective_quiet_sec = (
                round(
                    float(active_policy.min_quiet_seconds)
                    * (1.0 if decision.horizon_mode == "tight" else post_pacing.overhead_dilation)
                )
                if active_policy.min_quiet_seconds > 0
                else 0
            )
            if (
                post_pacing.remaining_time_seconds is not None
                and post_pacing.remaining_time_seconds > 90.0
                and effective_quiet_sec > 0
            ):
                effective_quiet_sec = min(
                    effective_quiet_sec,
                    max(45, round(post_pacing.remaining_time_seconds * 0.35)),
                )
            if resolved_horizon is not None and resolved_horizon > 0 and effective_quiet_sec > 0:
                effective_quiet_sec = min(effective_quiet_sec, resolved_horizon)
            workflow.checkpoint.quiet_until_epoch = (
                now_wall + float(effective_quiet_sec) if effective_quiet_sec > 0 else None
            )
            intervened_targets = [
                *(list(decision.steers_map()) if decision.action == "preempt_steer" else []),
                *([decision.kick_target_member] if decision.kick_target_member else []),
            ]
            workflow.checkpoint.update_snoozed_member_steps(
                next_policy=decision.wake_policy,
                pulses=post_pulses,
                intervened_targets=intervened_targets,
            )
            workflow.checkpoint.next_check_after_seconds = resolved_horizon
            workflow.checkpoint.next_check_at_epoch = (
                now_wall + float(resolved_horizon)
                if resolved_horizon is not None and resolved_horizon > 0
                else None
            )
            workflow.checkpoint.expected_delta_evidence = decision.expected_delta_evidence.strip()
            workflow.checkpoint.last_checkin_metrics = metrics_now
            workflow.checkpoint.initial_checkin_done = True
            workflow.checkpoint.prior_due_reason = summarize_wake_reasons_compact(
                effective_wake_reasons, empty="initial"
            )
            workflow.checkpoint.last_reviewed_tree_digest = current_tree_digest
            workflow.checkpoint.last_reviewed_file_digests = current_file_digests
            settled_seen = set(workflow.checkpoint.seen_reviewed_settled_ids)
            reviewed_settled_candidates: list[ExplorationItem] = []
            for it in target_items:
                eid = (it.exploration_id or "").strip()
                if eid and it.status in SETTLED_EXPLORATION_STATUSES:
                    if eid not in settled_seen:
                        workflow.checkpoint.seen_reviewed_settled_ids.append(eid)
                        settled_seen.add(eid)
                    if eid != BASELINE_ID and (
                        inner_target_dir is not None or not is_unprobed_draft_retirement(it)
                    ):
                        reviewed_settled_candidates.append(it)
            if reviewed_settled_candidates:
                workflow.checkpoint.record_seen_settled_candidates(reviewed_settled_candidates)
            stall_floor = max(1, int(active_policy.frontier_stall_threshold))
            watermark_target_items = (
                post_items if decision.action == "repair_pool" else target_items
            )
            watermark_inner_items = (
                post_inner_items if decision.action == "repair_pool" else inner_items_reviewed
            )
            target_streaks = (
                await asyncio.to_thread(
                    compute_pool_anomaly_streaks,
                    target_dir,
                    watermark_target_items,
                )
                if watermark_target_items
                else None
            )
            workflow.checkpoint.sync_pool_anomaly_watermarks(
                target_dir,
                watermark_target_items,
                stall_step=stall_floor,
                base_stall_floor=stall_floor,
                check_closed_door=(inner_target_dir is None),
                inner=False,
                precomputed_streaks=target_streaks,
            )
            if inner_target_dir is not None:
                inner_wd_snap = workflow.target_monitor.snapshot(
                    str(inner_target_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME / "sidecar-watchdog")
                )
                inner_has_wd = bool(
                    inner_wd_snap
                    and inner_wd_snap.exists
                    and inner_wd_snap.state == WorkflowState.RUNNING.value
                )
                inner_zero_hw_mult = 2 if inner_has_wd else 1
                inner_streaks = (
                    await asyncio.to_thread(
                        compute_pool_anomaly_streaks,
                        inner_target_dir,
                        watermark_inner_items,
                        zero_hw_multiplier=inner_zero_hw_mult,
                    )
                    if watermark_inner_items
                    else None
                )
                workflow.checkpoint.sync_pool_anomaly_watermarks(
                    inner_target_dir,
                    watermark_inner_items,
                    stall_step=stall_floor * 2 if inner_has_wd else stall_floor,
                    base_stall_floor=stall_floor,
                    zero_hw_multiplier=inner_zero_hw_mult,
                    check_closed_door=True,
                    inner=True,
                    precomputed_streaks=inner_streaks,
                )
            workflow.checkpoint.record_checkin_sample(
                review_number=rev_num,
                wall_epoch=now_wall,
                action=decision.action,
                is_reflection=is_owner_reflection_turn,
                is_intervention=bool(applied_meta.get("is_intervention")),
                report_published=bool(applied_meta.get("report_published")),
                horizon_mode=decision.horizon_mode,
                horizon_seconds=resolved_horizon,
                wake_reasons=wake_reasons,
            )
            workflow.save_checkpoint()
            if is_owner_reflection_turn:
                await asyncio.to_thread(
                    archive_and_clear_seat_scratchpad,
                    workflow.session_directory,
                    auditor.get_full_name(),
                    reason=f"owner_reflection_cycle_{reflection_cycle_number}",
                    archive_prefix="reflection",
                )
            await workflow.rotate_lead_if_needed(
                auditor,
                allow_active_worktree_relay=True,
            )
        finally:
            if not decision_applied and not suppress_watermark_rollback:
                workflow.checkpoint.restore_watermarks(pre_wait_watermarks)
                workflow.alerted_zero_probe_keys = pre_wait_zero_probe_keys
                if wake_reasons:
                    workflow.checkpoint.pending_wake_reasons = list(
                        dict.fromkeys([*wake_reasons, *workflow.checkpoint.pending_wake_reasons])
                    )
                workflow.save_checkpoint()

        if standalone_one_shot:
            rec = read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return


async def maybe_rotate_watchdog_causally(
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
    target_dir: Path,
    *,
    workspace_id: str | None = None,
) -> AuditorAgent:
    """Rotate `AuditorAgent` strictly on missed-interception accountability, RSI reset, or context degradation."""
    parent = workflow.attached_parent
    faults: list[DeadEndAutopsy] = []
    reset_reasons: list[str] = []

    if parent is not None and callable(
        consume_faults := getattr(parent, "consume_watchdog_accountability_faults", None)
    ):
        for node_id, rejection_reason in consume_faults(workflow.checkpoint.observed_node_ids):
            reset_reasons.append(f"missed_interception_on_node_#{node_id}")
            faults.append(
                DeadEndAutopsy(
                    attempted_route=f"Previous Watchdog passed in-flight node #{node_id} via `observe`.",
                    physical_falsification=f"Blind Checker rejected #{node_id} for directional/bloat defect: {rejection_reason}",
                )
            )

    reset_marker = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
    if reset_marker.is_file():
        note = ""
        with suppress(OSError):
            note = reset_marker.read_text(encoding="utf-8", errors="replace").strip()
            reset_marker.unlink(missing_ok=True)
        reset_reasons.append("rsi_supervisor_watchdog_replacement")
        if note:
            faults.append(
                DeadEndAutopsy(
                    attempted_route="Previous Watchdog oversight posture flagged by outer RSI Supervisor.",
                    physical_falsification=note,
                )
            )

    if reset_reasons:
        workflow.checkpoint.reset_for_causal_replacement()
        joined_reasons = ", ".join(reset_reasons)
        archive_and_clear_seat_scratchpad(
            workflow.session_directory,
            auditor.get_full_name(),
            reason=joined_reasons,
        )
        await auditor.reset_conversation(preserve_heritage=False)
        principle_facts = tuple(
            VerifiedFact(
                source=str(path),
                fact="Primary cross-layer principle and code/doc guide; re-read directly on Turn 1.",
            )
            for path in resolve_principle_paths(("oversight", "eval", "code_style"))
        )
        briefing = Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Re-read `workflow_runtimes/standards/` and `shared/operator_intent.md`, inspect modified "
                "workspace modules and call chains in full, and open raw `artifacts/` and execution "
                "logs directly before every audit verdict."
            ),
            applicable_principles=(
                "Never stop at `git diff` snippets, `numstat` counters, or `record.md` narratives: read modified core workspace source files and their upstream/downstream call chains in full, inspect `shared/` behavioral probes, and open raw `artifacts/` outputs (including `1440px`/`375px` screenshots on visual tasks) and execution logs directly.",
                "Separate lean incremental circuit-breaker check-ins (snoozing verified healthy turns into `normal` quiet posture with `summary=''`) from periodic full-owner strategic reflections that confront #1 unclosed sinks, evaluation turnaround economics, and Watchdog's own spend share; cross-check `Checker`-approved `mature` nodes (recalibrating flawed or bug-inflated nodes via `repair_pool`) and uphold universal falsifiable skepticism across all `knowledge/` cards, `<category>/<slug>/` companion scripts, `SKILL.md` playbooks, papers, and vendor/OSS repositories.",
                "Judge work strictly by net gain over each candidate's own strongest parent and remaining primary bottlenecks per unit compute cost while protecting unified `mature` retention of verified orthogonal wins, fair multi-unit batch co-leasing, and `<5s` JSON settlement.",
                "Focus structural oversight on subsystem net simplicity, official target-framework idioms, single-owner deep modules (preserving `git log` physical safeguards and synchronized reader-facing docs), real end-to-end verification, and positive causal `Turn1Briefing` handoffs without surface syntax policing or local code-patch recipes.",
            ),
            observed_defect_phenomena=tuple(reset_reasons),
            verified_code_and_env_facts=principle_facts,
            falsified_dead_ends=tuple(faults),
            invariants_and_acceptance=(
                "Cite verified firsthand workspace source and raw `artifacts/` paths plus explicit plain-language causal principles before settling each check-in.",
            ),
        )
        write_pending_turn1_briefing(
            workflow.workflow_runtime_directory,
            auditor.get_full_name(),
            kind="kick",
            reason=", ".join(reset_reasons),
            role=auditor.role_name,
            planned=True,
            briefing=briefing,
        )
        return auditor

    if await workflow.rotate_lead_if_needed(auditor, allow_active_worktree_relay=True):
        resolved_ws = (
            workspace_id
            if workspace_id is not None
            else (workflow.active_workspace_id or auditor.agent_runtime.workspace_id or "")
        )
        return await workflow.ensure_lead_member(resolved_ws)
    return auditor


async def apply_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    auditor: AuditorAgent,
    decision: WatchdogDecision,
    *,
    target_dir: Path,
    inner_dir: Path | None = None,
    pulses: Sequence[MemberInFlightPulse],
    review_number: int,
) -> dict[str, object]:
    """Execute `WatchdogDecision` against the target session and selectively publish `WatchdogReports`."""
    parent = workflow.attached_parent
    cleaned_summary = decision.summary.strip()
    cleaned_check = decision.corruption_self_and_peer_check.strip()
    cleaned_ambiguity = (decision.intent_ambiguity_notice or "").strip()
    cleaned_graduation = (decision.upstream_graduation_note or "").strip()

    report_lines: list[str] = []
    applied_meta: dict[str, object] = {
        "action": decision.action,
        "is_intervention": False,
        "report_published": False,
    }

    if cleaned_ambiguity and parent is not None:
        parent.notify_intent_ambiguity(cleaned_ambiguity, source=auditor.get_full_name())
        report_lines.append(f"- Escalation to Coordinator: {cleaned_ambiguity}")

    if cleaned_graduation and parent is not None:
        async_record_fn = getattr(parent, "record_upstream_graduation_note_async", None)
        if callable(async_record_fn):
            grad_path = await async_record_fn(
                cleaned_graduation,
                source=auditor.get_full_name(),
                review_number=review_number,
                inspected_paths=decision.inspected_paths,
            )
        else:
            grad_path = await asyncio.to_thread(
                parent.record_upstream_graduation_note,
                cleaned_graduation,
                source=auditor.get_full_name(),
                review_number=review_number,
                inspected_paths=decision.inspected_paths,
            )
        applied_meta["upstream_graduation_path"] = str(grad_path)
        report_lines.append(f"- Upstream graduation recorded (`{grad_path}`): {cleaned_graduation}")

    applied_policy: dict[str, int] = {}
    if (
        parent is not None
        and any(
            v is not None
            for v in (
                decision.max_inflight_syntheses,
                decision.min_non_merge_nodes_between_syntheses,
                decision.impasse_restudy_streak,
                decision.knowledge_curation_interval,
                decision.watchdog_reflection_interval,
            )
        )
        and callable(policy_hook := getattr(parent, "apply_watchdog_exploration_policy", None))
    ):
        parent_applied = policy_hook(
            max_inflight_syntheses=decision.max_inflight_syntheses,
            min_non_merge_nodes_between_syntheses=decision.min_non_merge_nodes_between_syntheses,
            impasse_restudy_streak=decision.impasse_restudy_streak,
            knowledge_curation_interval=decision.knowledge_curation_interval,
            watchdog_reflection_interval=decision.watchdog_reflection_interval,
        )
        if isinstance(parent_applied, Mapping):
            applied_policy.update(parent_applied)
    if (
        decision.watchdog_reflection_interval is not None
        and "watchdog_reflection_interval" not in applied_policy
    ):
        applied_policy["watchdog_reflection_interval"] = (
            workflow.apply_local_reflection_interval_override(
                decision.watchdog_reflection_interval,
                target_dir=target_dir,
                inner_dir=inner_dir,
            )
        )
    if applied_policy:
        applied_meta["exploration_policy"] = applied_policy
        report_lines.append(f"- Exploration cadence policy updated: {applied_policy}")

    flushed_knowledge = False
    if (
        parent is not None
        and (decision.flush_knowledge_curation or bool(decision.knowledge_scout_focus))
        and callable(flush_hook := getattr(parent, "request_knowledge_curation_flush", None))
    ):
        flush_hook(
            reason=f"watchdog_review_{review_number}",
            scout_focus=decision.knowledge_scout_focus,
            flush_unsettled_batch=decision.flush_knowledge_curation,
        )
        flushed_knowledge = decision.flush_knowledge_curation
        if decision.flush_knowledge_curation:
            applied_meta["knowledge_curation_flushed"] = True
            report_lines.append("- Triggered immediate `sidecar-knowledge-live` curation flush.")
        if decision.knowledge_scout_focus:
            applied_meta["knowledge_scout_focus"] = decision.knowledge_scout_focus
            report_lines.append(
                f"- Requested non-blocking `sidecar-knowledge-live` blind-spot scout: {decision.knowledge_scout_focus}"
            )

    steer_hook = getattr(parent, "execute_watchdog_steers", None) if parent is not None else None
    steers_by_member = decision.steers_map()
    queued_steers_by_member = decision.queued_steers_map()
    role_quotas_by_role = decision.role_quotas_map()
    queued_payload = {
        **(steers_by_member if decision.action == "queue_steer" else {}),
        **queued_steers_by_member,
    }

    if decision.action == "observe":
        for eid in (eid for p in pulses for eid in p.item_ids if eid and eid != BASELINE_ID):
            if eid not in workflow.checkpoint.observed_node_ids:
                workflow.checkpoint.observed_node_ids.append(eid)

    elif decision.action == "preempt_steer" and callable(steer_hook):
        applied_meta["steered_members"] = await steer_hook(
            steers_by_member,
            sender=auditor.get_full_name(),
            preempt=True,
        )
        report_lines.extend(
            f"- Preempt-steered `{target_member}`: {steer_text}"
            for target_member, steer_text in steers_by_member.items()
        )

    elif decision.action == "kick_respawn" and parent is not None:
        assert decision.kick_target_member is not None and decision.kick_briefing is not None
        kicked_ok = False
        if callable(kick_hook := getattr(parent, "execute_watchdog_kick", None)):
            kicked_ok = await kick_hook(
                decision.kick_target_member,
                briefing=decision.kick_briefing,
                reason=cleaned_summary,
                requires_restudy=decision.kick_requires_restudy,
                preserve_node=(decision.kick_disposition == "preserve_node"),
                sender=auditor.get_full_name(),
            )
        applied_meta["kicked_member"] = decision.kick_target_member
        applied_meta["kick_disposition"] = decision.kick_disposition
        applied_meta["kick_applied"] = kicked_ok
        report_lines.append(
            f"- Direct `<1s` `kick_and_respawn` on `{decision.kick_target_member}` "
            f"(applied={kicked_ok}, disposition={decision.kick_disposition}, "
            f"reset_to={'STUDY_PRIMARY' if decision.kick_requires_restudy else 'SELECT_DIRECTION'})"
        )

    elif (
        decision.action == "repair_pool"
        and parent is not None
        and callable(repair_hook := getattr(parent, "execute_watchdog_pool_repair", None))
    ):
        repaired = await repair_hook(
            invalidate_node_ids=decision.invalidate_node_ids,
            demote_mature_node_ids=decision.demote_mature_node_ids,
            role_quotas=role_quotas_by_role,
            reason=cleaned_summary,
        )
        applied_meta["pool_repair"] = repaired
        report_lines.append(f"- Pool integrity repair: {repaired}")

    if queued_payload and callable(steer_hook):
        applied_meta["queued_steered_members"] = await steer_hook(
            queued_payload,
            sender=auditor.get_full_name(),
            preempt=False,
        )
        report_lines.extend(
            f"- Queued step-boundary note for `{target_member}`: {steer_text}"
            for target_member, steer_text in queued_payload.items()
        )

    is_intervention = (
        decision.action != "observe"
        or bool(queued_payload)
        or bool(cleaned_ambiguity)
        or bool(cleaned_graduation)
        or bool(applied_policy)
        or flushed_knowledge
        or bool(decision.knowledge_scout_focus)
    )
    applied_meta["is_intervention"] = is_intervention
    if not (parent is None or is_intervention or bool(cleaned_summary) or bool(cleaned_check)):
        return applied_meta

    def publish_report_sync() -> Path:
        report_root = target_dir if parent is not None else workflow.session_directory
        reports = WatchdogReports(report_root)
        report_num = reports.next_available_review_number(auditor.agent_name, review_number)
        draft_path = reports.start_review(auditor.agent_name, report_num)
        header_lines = [f"# Watchdog Review #{report_num} (`{decision.action}`)", ""]
        if cleaned_summary:
            header_lines.append(f"- Diagnosis: {cleaned_summary}")
        if cleaned_check:
            header_lines.append(f"- Self & peer check: {cleaned_check}")
        header_lines.append(
            "- Inspected primary files: " + ", ".join(f"`{p}`" for p in decision.inspected_paths)
        )
        if decision.stated_principles:
            header_lines.append("- Applied principles:")
            header_lines.extend(f"  - {p}" for p in decision.stated_principles)
        header_lines.extend(report_lines)
        write_private_text(draft_path, "\n".join(header_lines) + "\n")
        return reports.publish(
            draft_path,
            draft_path,
            is_intervention=is_intervention,
        )

    published_path = await asyncio.to_thread(publish_report_sync)
    applied_meta["report_published"] = True
    applied_meta["report_path"] = str(published_path)
    return applied_meta


def _resolve_lead_workspace(items: Sequence[ExplorationItem]) -> Path | None:
    """Resolve the active or latest `mature` candidate workspace directory (or `#0` fallback)."""
    lead_candidate = next(
        (
            it
            for it in reversed(items)
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "exploring", "queued_for_experiment", "experimenting")
            and it.code_workspace_path
            and Path(it.code_workspace_path).is_dir()
        ),
        next((it for it in items if it.exploration_id == BASELINE_ID), None),
    )
    return (
        Path(lead_candidate.code_workspace_path)
        if lead_candidate is not None and lead_candidate.code_workspace_path
        else None
    )
