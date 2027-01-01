# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous KV-cached `Watchdog` patrol loop, `#0` opening reality check, and action execution."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger
from pydantic import ValidationError

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.coordinator_agent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool import (
    SETTLED_EXPLORATION_STATUSES,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_latest_task_revision,
    resolve_effective_time_budget,
)
from forersi.workflow_runtimes.handoffs.briefing import DeadEndAutopsy, Turn1Briefing, VerifiedFact
from forersi.workflow_runtimes.handoffs.history import session_transcript_text_views_directory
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
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    collect_richer_session_usage,
    compute_oversight_spend_breakdown,
    compute_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    SessionSnapshot,
    capture_session_snapshot,
    format_session_snapshot,
    read_agent_state_rows,
    read_pool_items_safe,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import format_direct_speaker_note
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .checkpoint import (
    DEFAULT_PATROL_INTERVAL_SECONDS,
    MAX_BACKOFF_PATROL_INTERVAL_SECONDS,
    MAX_PATROL_INTERVAL_SECONDS,
    MIN_PATROL_INTERVAL_SECONDS,
    WATCHDOG_CAUSAL_RESET_FILENAME,
    InvalidatedNodeBackup,
    SidecarWatchdogCheckpoint,
    WatchdogInterventionRecord,
    compute_adaptive_patrol_interval_seconds,
    format_watchdog_self_telemetry,
    reconcile_pending_interventions,
    snapshot_activity_counts,
)
from .tools import WatchdogAgent, WatchdogDecision, resolve_target_task_declaration_path

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

    from .workflow import SidecarWatchdogWorkflow

__all__ = [
    "consume_cross_process_watchdog_inbox",
    "run_watchdog_loop",
]

_WATCHDOG_INBOX_FILENAME = "watchdog_inbox.jsonl"
_OPENING_POLL_SECONDS = 3.0


def _is_baseline_settled_lightweight(target_dir: Path) -> bool:
    """WAL-token-cached O(1) check for `#0` first result without scanning usage or reports."""
    for item in read_pool_items_safe(target_dir):
        if item.exploration_id != BASELINE_ID:
            continue
        return (
            item.status in SETTLED_EXPLORATION_STATUSES
            or item.has_clean_experiment_result()
            or any(m.status == "valid" and m.value is not None for m in item.measurements)
        )
    return False


def _resolve_watchdog_patrol_pacing(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> tuple[int, float]:
    """Derive `(proportional_default_seconds, overhead_dilation)` from budget, spend share, and team config."""
    parent = workflow.attached_parent
    time_budget: float | None = None
    elapsed_seconds = 0.0
    is_rsi_outer = False
    configured_default = DEFAULT_PATROL_INTERVAL_SECONDS
    if parent is not None:
        is_rsi_outer = getattr(parent, "workflow_name", "") == "rsi-default"
        if (parent_rev := parent.task.current_task) is not None:
            time_budget = parent_rev.task_submission.constraints.time_budget
            raw_wd_interval = parent_rev.task_submission.agent_team.watchdog_interval_seconds
            if raw_wd_interval is not None:
                configured_default = int(raw_wd_interval)
        elapsed_seconds = float(parent.task.elapsed_seconds)
    else:
        raw_rev = read_latest_task_revision(target_dir)
        if isinstance(raw_rev, dict):
            raw_team = raw_rev.get("agent_team")
            if isinstance(raw_team, dict):
                raw_wd_interval = raw_team.get("watchdog_interval_seconds")
                if (
                    isinstance(raw_wd_interval, int)
                    and not isinstance(raw_wd_interval, bool)
                    and raw_wd_interval > 0
                ):
                    configured_default = raw_wd_interval
    if time_budget is None:
        time_budget = resolve_effective_time_budget(target_dir)
    usage = collect_richer_session_usage(target_dir)
    if (
        parent is not None
        and parent.cached_usage_summary is not None
        and parent.cached_usage_summary.total.total_tokens > usage.total.total_tokens
    ):
        usage = parent.cached_usage_summary
    inner_dir = workflow.resolve_managed_inner_session_dir(target_dir)
    breakdown = compute_oversight_spend_breakdown(
        target_dir,
        usage,
        companion_session_directory=inner_dir,
    )
    pacing = compute_proportional_pacing(
        time_budget_seconds=time_budget,
        elapsed_seconds=elapsed_seconds,
        total_tokens=breakdown.total_usage.total_tokens,
        worker_share=breakdown.worker_share_pct / 100.0,
        oversight_share=breakdown.oversight_share_pct / 100.0,
        knowledge_share=breakdown.knowledge_share_pct / 100.0,
        is_coupled_rsi=is_rsi_outer,
        configured_watchdog_default=configured_default,
    )
    ceiling = max(MAX_PATROL_INTERVAL_SECONDS, configured_default)
    default_interval = max(
        MIN_PATROL_INTERVAL_SECONDS,
        min(ceiling, int(pacing.watchdog_fallback_seconds)),
    )
    return default_interval, max(1.0, float(pacing.overhead_dilation))


def _default_patrol_interval_seconds(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> int:
    """Derive continuous proportional patrol interval from the target session's budget, spend share, and team config."""
    return _resolve_watchdog_patrol_pacing(workflow, target_dir)[0]


async def _wait_for_watchdog_patrol(
    workflow: SidecarWatchdogWorkflow,
    target_dir: Path,
) -> list[str]:
    """Sleep at 0 LLM tokens until `#0` opening reality check, scheduled patrol, or explicit signal.

    `#0` opening reality check wakes immediately on `#0`'s first settled result via WAL-token-cached
    SQLite checks, while NEVER blocking Phase-2 scheduled patrol if `#0` stalls or the target
    workflow (`rsi-default`, `forersi-maintain`) has no `#0` exploration baseline.
    """
    parent = workflow.attached_parent
    ckpt = workflow.checkpoint
    expects_baseline = bool(getattr(parent, "owns_exploration_pool", True)) if parent else True
    default_patrol = await asyncio.to_thread(_default_patrol_interval_seconds, workflow, target_dir)
    if ckpt.next_check_at_epoch is None:
        ckpt.next_check_at_epoch = time.time() + float(
            ckpt.next_check_after_seconds or default_patrol
        )

    while (
        not workflow.shutting_down
        and not workflow.attached_close_event.is_set()
        and not workflow.stop_requested.is_set()
        and not workflow.task.should_stop
    ):
        if parent is not None:
            prev_synced_rev = workflow.synced_parent_revision
            await workflow.sync_from_attached_parent()
            if workflow.synced_parent_revision != prev_synced_rev:
                new_default_patrol = await asyncio.to_thread(
                    _default_patrol_interval_seconds,
                    workflow,
                    target_dir,
                )
                if new_default_patrol < default_patrol or (
                    ckpt.next_check_after_seconds > new_default_patrol
                ):
                    ckpt.next_check_after_seconds = min(
                        ckpt.next_check_after_seconds or new_default_patrol,
                        new_default_patrol,
                    )
                default_patrol = new_default_patrol
            if (
                workflow.shutting_down
                or workflow.attached_close_event.is_set()
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
                or parent.shutting_down
                or parent.stop_requested.is_set()
                or parent.task.should_stop
            ):
                return []

        fault_until = ckpt.fault_backoff_until_epoch
        if fault_until is not None:
            now_fault = time.time()
            fault_remaining = fault_until - now_fault
            if fault_remaining > 120.0:
                fault_until = now_fault + 120.0
                ckpt.fault_backoff_until_epoch = fault_until
                fault_remaining = 120.0
            if fault_remaining > 0.0:
                await _sleep_until_signal(
                    workflow,
                    timeout=min(fault_remaining, 15.0),
                    include_wake_signals=False,
                )
                continue
            ckpt.fault_backoff_until_epoch = None

        workflow.operator_interrupt.clear()
        reasons: list[str] = list(ckpt.pending_wake_reasons)
        ckpt.pending_wake_reasons.clear()
        if ckpt.pending_feedback and "operator_steering" not in reasons:
            reasons.append("operator_steering")
        if parent is not None:
            if callable(consume_fn := getattr(parent, "consume_watchdog_wake_reasons", None)):
                reasons.extend(consume_fn())
            if callable(consume_urgent := getattr(parent, "consume_watchdog_urgent_reasons", None)):
                for urgent_reason in consume_urgent():
                    if urgent_reason not in reasons:
                        reasons.append(urgent_reason)
        if reasons:
            return list(dict.fromkeys(reasons))

        # Phase 1 (non-blocking): wake immediately on `#0` first result without starving patrol timer.
        inner_dir_for_baseline = workflow.resolve_managed_inner_session_dir(target_dir)
        is_rsi_outer = (
            getattr(parent, "workflow_name", "") == "rsi-default"
            or inner_dir_for_baseline is not None
        )
        baseline_check_dir = inner_dir_for_baseline if is_rsi_outer else target_dir
        if (
            expects_baseline
            and not ckpt.opening_reality_check_done
            and baseline_check_dir is not None
            and await asyncio.to_thread(_is_baseline_settled_lightweight, baseline_check_dir)
        ):
            return ["opening_reality_check_#0"]

        # Phase 2: Gentle scheduled patrol at 0 idle tokens (always active even if `#0` is pending).
        now = time.time()
        max_interval = float(ckpt.next_check_after_seconds or default_patrol)
        due_at = ckpt.next_check_at_epoch
        if due_at is None or (due_at - now) > max_interval:
            due_at = now + max_interval
            ckpt.next_check_at_epoch = due_at
        remaining = due_at - now
        if remaining <= 0.0:
            return ["scheduled_patrol"]
        poll_cap = (
            _OPENING_POLL_SECONDS
            if (expects_baseline and not ckpt.opening_reality_check_done)
            else 15.0
        )
        await _sleep_until_signal(workflow, timeout=min(remaining, poll_cap))
    return []


async def _sleep_until_signal(
    workflow: SidecarWatchdogWorkflow,
    *,
    timeout: float,
    include_wake_signals: bool = True,
) -> None:
    """Block cleanly until `timeout`, operator/inbox interrupt, parent wake event, or stop signal."""
    waiters = [
        workflow.stop_requested.wait(),
        workflow.attached_close_event.wait(),
        workflow.task.wait_for_stop(),
    ]
    if include_wake_signals:
        waiters.append(workflow.operator_interrupt.wait())
    parent = workflow.attached_parent
    if parent is not None:
        waiters.append(parent.stop_requested.wait())
        waiters.append(parent.task.wait_for_stop())
        if include_wake_signals and hasattr(parent, "watchdog_wake"):
            waiters.append(parent.watchdog_wake.wait())
    with suppress(TimeoutError):
        await asyncio.wait_for(workflow.wait_for_first_signal(*waiters), timeout=max(0.1, timeout))


def _update_activity_and_detect_spike(
    ckpt: SidecarWatchdogCheckpoint,
    *,
    snapshot: SessionSnapshot,
    inner_snapshot: SessionSnapshot | None,
) -> bool:
    """Record current activity watermarks and return `True` on a new settled/submitted spike."""
    outer_settled, outer_submitted = snapshot_activity_counts(snapshot)
    prev_outer_settled = ckpt.last_activity_settled_count
    prev_outer_submitted = ckpt.last_activity_submitted_count
    ckpt.last_activity_settled_count = outer_settled
    ckpt.last_activity_submitted_count = outer_submitted

    spike = False
    if prev_outer_settled is not None and prev_outer_submitted is not None:
        delta_outer_settled = max(0, outer_settled - prev_outer_settled)
        delta_outer_submitted = max(0, outer_submitted - prev_outer_submitted)
        outer_threshold = 1 if inner_snapshot is not None else 2
        if delta_outer_settled >= outer_threshold or delta_outer_submitted >= outer_threshold:
            spike = True

    if inner_snapshot is not None:
        inner_settled, inner_submitted = snapshot_activity_counts(inner_snapshot)
        prev_inner_settled = ckpt.last_inner_activity_settled_count
        prev_inner_submitted = ckpt.last_inner_activity_submitted_count
        ckpt.last_inner_activity_settled_count = inner_settled
        ckpt.last_inner_activity_submitted_count = inner_submitted
        if prev_inner_settled is not None and prev_inner_submitted is not None:
            delta_inner_settled = max(0, inner_settled - prev_inner_settled)
            delta_inner_submitted = max(0, inner_submitted - prev_inner_submitted)
            if delta_inner_settled >= 2 or delta_inner_submitted >= 2:
                spike = True
        elif inner_settled > 0 or inner_submitted > 0:
            spike = True

    return spike


async def run_watchdog_loop(workflow: SidecarWatchdogWorkflow, workspace_id: str) -> None:
    """Drive the continuous KV-cached `Watchdog` patrol loop with periodic strategic self-audit.

    Lifecycle:
        _wait_for_watchdog_patrol() (0-token sleep until `#0` first result, timer, or urgent wake)
            --> ensure_lead_member() + check causal reset / lossless 2x512K-55% shift rotation
            --> capture single read-only SQLite `SessionSnapshot` (1-2 KB factual index)
            --> render `watchdog/review.j2` (+ `watchdog/owner_reflection.j2` every N-th check-in)
            --> request_submission(`submit_watchdog_audit`)
            --> _apply_watchdog_decision() + schedule gentle next patrol
    """
    standalone_one_shot = workflow.attached_parent is None
    rapid_retry_streak = 0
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

        if standalone_one_shot:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            target_live = isinstance(rec, dict) and rec.get("state") == WorkflowState.RUNNING.value
            wake_reasons = (
                await _wait_for_watchdog_patrol(workflow, target_dir)
                if target_live
                else ["standalone_forensic_audit"]
            )
        else:
            wake_reasons = await _wait_for_watchdog_patrol(workflow, target_dir)

        if not wake_reasons or workflow.shutting_down:
            return
        if workflow.attached_parent is not None:
            await workflow.sync_from_attached_parent()
            if (
                workflow.shutting_down
                or workflow.attached_close_event.is_set()
                or workflow.stop_requested.is_set()
                or workflow.task.should_stop
                or not workflow._has_active_role_quota(WatchdogAgent)
            ):
                return

        rev_num = workflow.checkpoint.review_number + 1
        is_opening_check = (
            not workflow.checkpoint.opening_reality_check_done
            and "opening_reality_check_#0" in wake_reasons
        )
        try:
            watchdog = await workflow.ensure_lead_member(workspace_id)
            watchdog = await _maybe_rotate_or_reset_watchdog(
                workflow,
                watchdog,
                target_dir,
                workspace_id=workspace_id,
            )
            dispatched_feedback = workflow.checkpoint.pending_feedback
            had_unread_inbox = bool(watchdog.inbox)
            if dispatched_feedback:
                watchdog.add_to_inbox(
                    format_direct_speaker_note("coordinator", dispatched_feedback),
                    sender="coordinator",
                    coalesce_key="operator_steering",
                )

            inner_target_dir = workflow.resolve_managed_inner_session_dir(target_dir)
            watchdog.sync_accessible_directories()
            text_view_dir = session_transcript_text_views_directory(workflow.session_directory)
            snapshot = await asyncio.to_thread(capture_session_snapshot, target_dir)
            snapshot_brief = await asyncio.to_thread(
                format_session_snapshot,
                snapshot,
                include_spend=True,
                transcript_text_view_dir=text_view_dir,
            )
            inner_snap: SessionSnapshot | None = None
            inner_brief = ""
            if inner_target_dir is not None:
                inner_snap = await asyncio.to_thread(capture_session_snapshot, inner_target_dir)
                inner_brief = await asyncio.to_thread(
                    format_session_snapshot,
                    inner_snap,
                    include_spend=True,
                    transcript_text_view_dir=text_view_dir,
                )

            followups, still_open = reconcile_pending_interventions(
                workflow.checkpoint.pending_interventions,
                snapshot=snapshot,
                inner_snapshot=inner_snap,
            )
            reflection_interval = workflow.effective_watchdog_reflection_interval(
                target_dir,
                inner_dir=inner_target_dir,
            )
            is_reflection = bool(
                reflection_interval > 0
                and rev_num > 1
                and (rev_num - workflow.checkpoint.last_reflection_review_number)
                >= reflection_interval
            )
            reflection_cycle = (workflow.checkpoint.reflection_count + 1) if is_reflection else 0

            self_telemetry = await asyncio.to_thread(
                format_watchdog_self_telemetry,
                workflow.checkpoint,
                target_dir=target_dir,
                sidecar_dir=workflow.session_directory,
                inner_dir=inner_target_dir,
                review_number=rev_num,
                reflection_interval=reflection_interval,
            )
            intent_path = operator_intent_file_path(target_dir)
            raw_decl_path = resolve_target_task_declaration_path(target_dir) or (
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "revision_1.json"
            )
            standards = [
                str(p) for p in resolve_principle_paths(("oversight", "eval", "code_style"))
            ]
            review_body = workflow.render_role_prompt(
                "watchdog/review.j2",
                {
                    "review_number": rev_num,
                    "is_opening_check": is_opening_check,
                    "is_reflection": is_reflection,
                    "reflection_cycle": reflection_cycle,
                    "reflection_interval": reflection_interval,
                    "standalone_readonly_mode": standalone_one_shot,
                    "target_session_directory": target_dir,
                    "inner_session_directory": inner_target_dir,
                    "snapshot_brief": snapshot_brief,
                    "inner_snapshot_brief": inner_brief,
                    "eval_workers_dir": snapshot.eval_workers_dir
                    or (inner_snap.eval_workers_dir if inner_snap is not None else None),
                    "private_eval_dir": snapshot.private_eval_dir
                    or (inner_snap.private_eval_dir if inner_snap is not None else None),
                    "checker_review_history_dir": snapshot.checker_review_history_dir
                    or (inner_snap.checker_review_history_dir if inner_snap is not None else None),
                    "session_knowledge_dir": snapshot.session_knowledge_dir
                    or (inner_snap.session_knowledge_dir if inner_snap is not None else None),
                    "watchdog_self_telemetry": self_telemetry,
                    "operator_intent_path": intent_path,
                    "operator_intent_exists": intent_path.is_file(),
                    "raw_task_declaration_path": raw_decl_path,
                    "wake_reasons": wake_reasons,
                    "intervention_followups": followups,
                    "reversible_invalidations": [
                        (f"{rec.layer}:#{rec.node_id}" if inner_target_dir is not None else nid)
                        for nid, rec in workflow.checkpoint.invalidated_nodes.items()
                        if not rec.restored
                    ],
                    "principle_paths": standards,
                    "compaction_reanchor_due": watchdog.compaction_reanchor_due,
                },
            )
            user_hdr = workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": watchdog.workgroup.workgroup_name,
                    "viewer_member": watchdog.get_full_name(),
                },
            )
            outbound_prompt = append_working_register_reminder(
                merge_prompts([user_hdr, review_body]),
                workflow.session_directory,
                target_session_directory=target_dir,
                active_step="watchdog_review",
                active_member=watchdog.get_full_name(),
                compaction_events=watchdog.observed_compaction_events,
                compaction_reanchor_due=watchdog.reanchor_due,
                default_topics=("oversight", "eval", "code_style"),
            )

            watchdog.pending_decision = None
            try:
                ok = await watchdog.request_submission(
                    outbound_prompt,
                    watchdog.audit_tools,
                    retry_prompt=(
                        "Your oversight findings are already in context: call "
                        "`submit_watchdog_audit` directly now."
                    ),
                )
                if not ok or watchdog.pending_decision is None:
                    raise AgentStepSubmissionError(
                        f"{watchdog.get_full_name()} did not call `submit_watchdog_audit`.",
                        agent=watchdog,
                        step=watchdog.audit_tools.step,
                    )
            except AgentKickedTurnError:
                rapid_retry_streak += 1
                if rapid_retry_streak >= 2:
                    await _sleep_until_signal(
                        workflow,
                        timeout=min(5.0, 2.0 * (rapid_retry_streak - 1)),
                        include_wake_signals=False,
                    )
                continue
            except AgentQuotaExhaustedError as quota_error:
                if await workflow.failover_exhausted_agent(
                    quota_error,
                    required_roles=(WatchdogAgent,),
                ):
                    continue
                raise
            except AgentTurnError as turn_err:
                if not is_conversation_local_turn_fault(
                    turn_err,
                    model_verified=watchdog.ensure_model_verified_from_history(),
                    include_exhausted_transient=True,
                ):
                    raise
                await isolate_local_worker_fault(watchdog, reason=f"watchdog_review: {turn_err}")
                if standalone_one_shot:
                    raise
                cooldown_until = time.time() + 120.0
                workflow.checkpoint.next_check_at_epoch = cooldown_until
                workflow.checkpoint.fault_backoff_until_epoch = cooldown_until
                workflow.save_checkpoint()
                continue
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    watchdog,
                    workflow_stopping=(
                        workflow.shutting_down
                        or workflow.stop_requested.is_set()
                        or workflow.task.should_stop
                    ),
                ):
                    if watchdog.agent_name in watchdog.workgroup.agents:
                        await watchdog.workgroup.discard_member(watchdog)
                    rapid_retry_streak += 1
                    await _sleep_until_signal(
                        workflow,
                        timeout=min(5.0, 2.0 * rapid_retry_streak),
                        include_wake_signals=False,
                    )
                    continue
                raise

            rapid_retry_streak = 0
            decision = watchdog.pending_decision
            new_interventions, report_published = await _apply_watchdog_decision(
                workflow,
                watchdog,
                decision,
                target_dir=target_dir,
                snapshot=snapshot,
                review_number=rev_num,
                inner_target_dir=inner_target_dir,
                inner_snapshot=inner_snap,
            )

            now_wall = time.time()
            proportional_default, overhead_dilation = await asyncio.to_thread(
                _resolve_watchdog_patrol_pacing,
                workflow,
                target_dir,
            )
            requested_interval = decision.next_check_after_seconds or proportional_default
            if (
                decision.next_check_after_seconds is not None
                and not decision.has_intervention
                and not is_opening_check
                and overhead_dilation >= 1.15
            ):
                requested_interval = round(requested_interval * overhead_dilation)
            base_ceiling = max(
                MAX_PATROL_INTERVAL_SECONDS,
                proportional_default,
                MAX_BACKOFF_PATROL_INTERVAL_SECONDS if overhead_dilation >= 1.15 else 0,
            )
            base_interval = max(
                MIN_PATROL_INTERVAL_SECONDS,
                min(base_ceiling, requested_interval),
            )
            ckpt = workflow.checkpoint
            activity_spike = _update_activity_and_detect_spike(
                ckpt,
                snapshot=snapshot,
                inner_snapshot=inner_snap,
            )
            had_non_scheduled_wake = any(reason != "scheduled_patrol" for reason in wake_reasons)
            should_reset_backoff = (
                decision.has_intervention
                or had_non_scheduled_wake
                or bool(dispatched_feedback)
                or had_unread_inbox
                or activity_spike
            )
            if should_reset_backoff:
                ckpt.consecutive_clean_patrols = 0
            else:
                ckpt.consecutive_clean_patrols += 1
            next_interval = compute_adaptive_patrol_interval_seconds(
                base_interval,
                consecutive_clean_patrols=ckpt.consecutive_clean_patrols,
            )
            ckpt.review_number = rev_num
            is_rsi_outer = (
                getattr(workflow.attached_parent, "workflow_name", "") == "rsi-default"
                or snapshot.workflow_spec == "rsi-default"
                or inner_target_dir is not None
            )
            if is_opening_check or (
                inner_snap.baseline_settled
                if is_rsi_outer and inner_snap is not None
                else (not is_rsi_outer and snapshot.baseline_settled)
            ):
                ckpt.opening_reality_check_done = True
            ckpt.next_check_after_seconds = next_interval
            ckpt.next_check_at_epoch = now_wall + float(next_interval)
            ckpt.fault_backoff_until_epoch = None
            ckpt.last_summary = decision.summary.strip()[:240]
            ckpt.pending_interventions = [*still_open, *new_interventions][-8:]
            for node in snapshot.nodes:
                if (
                    node.exploration_id != BASELINE_ID
                    and node.exploration_id not in ckpt.observed_node_ids
                ):
                    ckpt.observed_node_ids.append(node.exploration_id)
            if dispatched_feedback and ckpt.pending_feedback == dispatched_feedback:
                ckpt.pending_feedback = None
            ckpt.record_checkin(
                review_number=rev_num,
                wall_epoch=now_wall,
                is_reflection=is_reflection,
                had_intervention=decision.has_intervention,
                report_published=report_published,
                next_check_seconds=next_interval,
                wake_reasons=wake_reasons,
            )
            workflow.save_checkpoint()
            cleaned_pause = (decision.pause_session_reason or "").strip()
            if cleaned_pause and workflow.attached_parent is not None:
                workflow.attached_parent.request_operator_stop(
                    cleaned_pause,
                    finish_task=False,
                    source="watchdog",
                )
                return
            await workflow.rotate_lead_if_needed(watchdog, allow_active_worktree_relay=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if standalone_one_shot:
                raise
            logger.opt(exception=True).warning(
                "Watchdog check-in #{} fault isolated ({}); cooling down 60s without affecting parent.",
                rev_num,
                exc,
            )
            cooldown_until = time.time() + 60.0
            workflow.checkpoint.next_check_at_epoch = cooldown_until
            workflow.checkpoint.fault_backoff_until_epoch = cooldown_until
            workflow.save_checkpoint()

        if standalone_one_shot:
            rec = WorkflowRunner.read_workflow_session(target_dir)
            if not isinstance(rec, dict) or rec.get("state") != WorkflowState.RUNNING.value:
                return


async def _maybe_rotate_or_reset_watchdog(
    workflow: SidecarWatchdogWorkflow,
    watchdog: WatchdogAgent,
    target_dir: Path,
    *,
    workspace_id: str,
) -> WatchdogAgent:
    """Apply outer causal reset if requested, or unified lossless 2x512K-55% shift rotation."""
    reset_marker = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
    if reset_marker.is_file():
        note = ""
        with suppress(OSError):
            note = reset_marker.read_text(encoding="utf-8", errors="replace").strip()
            reset_marker.unlink(missing_ok=True)
        workflow.checkpoint.reset_for_causal_replacement()
        archive_and_clear_seat_scratchpad(
            workflow.session_directory,
            watchdog.get_full_name(),
            reason="causal_watchdog_reset",
        )
        await watchdog.reset_conversation(preserve_heritage=False)
        if note:
            watchdog.add_to_inbox(
                format_direct_speaker_note("supervisor", note),
                sender="supervisor",
                coalesce_key="causal_reset",
            )
        return watchdog

    if await workflow.rotate_lead_if_needed(watchdog, allow_active_worktree_relay=True):
        return await workflow.ensure_lead_member(workspace_id)
    return watchdog


async def _apply_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    watchdog: WatchdogAgent,
    decision: WatchdogDecision,
    *,
    target_dir: Path,
    snapshot: SessionSnapshot,
    review_number: int,
    inner_target_dir: Path | None = None,
    inner_snapshot: SessionSnapshot | None = None,
) -> tuple[list[WatchdogInterventionRecord], bool]:
    """Execute `WatchdogDecision` actions cleanly across outer and managed inner sessions."""
    parent = workflow.attached_parent
    resolved_inner_dir = inner_target_dir or workflow.resolve_managed_inner_session_dir(target_dir)
    outer_members = {m.member: m for m in snapshot.members}
    inner_members = {m.member: m for m in inner_snapshot.members} if inner_snapshot else {}
    interventions: list[WatchdogInterventionRecord] = []
    report_lines: list[str] = []

    # 1. Direct natural human messages to any seat (independent high-priority Watchdog channel).
    for idx, msg_entry in enumerate(decision.messages, start=1):
        plain_text = format_direct_speaker_note(watchdog.get_full_name(), msg_entry.message)
        effective_layer = msg_entry.layer or (
            "inner"
            if (
                resolved_inner_dir is not None
                and _target_belongs_to_inner_session(resolved_inner_dir, msg_entry.target)
                and msg_entry.target not in outer_members
            )
            else "outer"
        )
        delivered = await _deliver_watchdog_message(
            workflow,
            target=msg_entry.target,
            message=plain_text,
            urgent=msg_entry.urgent,
            sender=watchdog.get_full_name(),
            coalesce_key=f"watchdog:{review_number}:{idx}",
            layer=msg_entry.layer,
            inner_dir=resolved_inner_dir,
        )
        m_snap = (
            inner_members.get(msg_entry.target)
            if effective_layer == "inner"
            else (outer_members.get(msg_entry.target) or inner_members.get(msg_entry.target))
        )
        interventions.append(
            WatchdogInterventionRecord(
                review_number=review_number,
                kind="urgent_message" if msg_entry.urgent else "message",
                target=msg_entry.target,
                summary=plain_text[:140],
                layer="inner" if effective_layer == "inner" else "outer",
                baseline_step=m_snap.step if m_snap is not None else "",
                baseline_tool_calls=m_snap.tool_calls if m_snap is not None else 0,
                baseline_turn_started_at=m_snap.turn_started_at_seconds if m_snap else None,
            )
        )
        mode_lbl = "urgent interrupt" if msg_entry.urgent else "queued note"
        report_lines.append(
            f"- Sent {mode_lbl} to `{msg_entry.target}` (delivered={delivered}): {plain_text}"
        )

    # 2. Reversible invalidation of cheating / fake-artifact nodes with firsthand evidence.
    if decision.invalidate_nodes and parent is not None:
        now_iso = datetime.now(UTC).isoformat()
        outer_ids: list[str] = []
        outer_reasons: list[str] = []
        inner_ids: list[str] = []
        inner_reasons: list[str] = []
        outer_pool = getattr(parent, "exploration_pool", None)
        inner_pool_ro = (
            ExplorationPool(resolved_inner_dir, read_only=True)
            if resolved_inner_dir is not None and resolved_inner_dir.is_dir()
            else None
        )
        for entry in decision.invalidate_nodes:
            nid = entry.node_id.strip().lstrip("#")
            if not nid or nid == BASELINE_ID:
                continue
            target_layer = (
                "inner" if (entry.layer == "inner" and resolved_inner_dir is not None) else "outer"
            )
            source_pool = inner_pool_ro if target_layer == "inner" else outer_pool
            backup_key = f"{target_layer}:{nid}" if resolved_inner_dir is not None else nid
            if source_pool is None:
                logger.warning(
                    "Skipping Watchdog invalidation of {}:{} because its pool is unavailable for reversible backup.",
                    target_layer,
                    nid,
                )
                report_lines.append(
                    f"- Skipped invalidating {target_layer}:#{nid} (reversible backup unavailable): {entry.evidence}"
                )
                continue
            try:
                item = source_pool.get(nid, viewer="watchdog")
                workflow.checkpoint.invalidated_nodes[backup_key] = InvalidatedNodeBackup(
                    node_id=nid,
                    layer=target_layer,
                    review_number=review_number,
                    timestamp_utc=now_iso,
                    evidence=entry.evidence,
                    inspected_paths=list(decision.inspected_paths),
                    prior_status=item.status,
                    prior_measurements=[m.model_dump(mode="json") for m in item.measurements],
                    prior_experiment_results=[
                        r.model_dump(mode="json") for r in item.experiment_results
                    ],
                    prior_experiment_result=item.experiment_result,
                    prior_analysis_summary=item.analysis_summary,
                    prior_causal_notes=item.causal_notes,
                    prior_experiment_summary=item.experiment_summary,
                    prior_reusable_contributions=list(item.reusable_contributions),
                    prior_prior_stage_evaluations=[
                        stage.model_dump(mode="json") for stage in item.prior_stage_evaluations
                    ],
                    prior_checker_conclusion=item.checker_conclusion,
                    prior_verified_workspace_fingerprint=item.verified_workspace_fingerprint,
                    prior_branch_stop_reason=item.branch_stop_reason,
                    prior_completed_at_seconds=item.completed_at_seconds,
                )
            except (OSError, sqlite3.Error, ValueError) as backup_err:
                logger.warning(
                    "Aborting Watchdog invalidation of {}:{} because reversible backup capture failed: {}",
                    target_layer,
                    nid,
                    backup_err,
                )
                report_lines.append(
                    f"- Aborted invalidating {target_layer}:#{nid} (reversible backup capture failed: {backup_err})"
                )
                continue
            if target_layer == "inner":
                inner_ids.append(nid)
                inner_reasons.append(f"inner:#{nid}: {entry.evidence}")
            else:
                outer_ids.append(nid)
                outer_reasons.append(f"#{nid}: {entry.evidence}")
            interventions.append(
                WatchdogInterventionRecord(
                    review_number=review_number,
                    kind="invalidate",
                    target=f"{target_layer}:#{nid}"
                    if resolved_inner_dir is not None
                    else f"#{nid}",
                    summary=entry.evidence[:140],
                    layer=target_layer,
                )
            )
        if outer_ids:
            reason_text = "; ".join(outer_reasons)
            repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
            if callable(repair_hook):
                await repair_hook(
                    invalidate_node_ids=outer_ids,
                    demote_mature_node_ids=outer_ids,
                    role_quotas={},
                    reason=reason_text,
                )
            elif outer_pool is not None:
                for nid in outer_ids:
                    with suppress(OSError, sqlite3.Error, ValueError):
                        outer_pool.invalidate_measurements(nid, reason_text, retire=True)
            report_lines.append(f"- Invalidated nodes (reversible backup saved): {reason_text}")
        if inner_ids and resolved_inner_dir is not None:
            reason_text = "; ".join(inner_reasons)
            inner_rec = WorkflowRunner.read_workflow_session(resolved_inner_dir)
            inner_running = (
                isinstance(inner_rec, dict)
                and str(inner_rec.get("state") or "").strip().lower() == WorkflowState.RUNNING.value
            )
            if inner_running:
                await asyncio.to_thread(
                    _enqueue_cross_process_watchdog_action,
                    resolved_inner_dir,
                    {
                        "action": "invalidate_nodes",
                        "sender": watchdog.get_full_name(),
                        "node_ids": inner_ids,
                        "reason": reason_text,
                    },
                )
            else:
                inner_pool_rw = ExplorationPool(resolved_inner_dir)
                for nid in inner_ids:
                    with suppress(OSError, sqlite3.Error, ValueError):
                        inner_pool_rw.invalidate_measurements(nid, reason_text, retire=True)
            report_lines.append(
                f"- Invalidated inner nodes (reversible backup saved): {reason_text}"
            )

    # 3. Reversible restoration of any falsely invalidated node.
    if decision.restore_node_ids and parent is not None:
        outer_pool = getattr(parent, "exploration_pool", None)
        for backup_key in decision.restore_node_ids:
            backup = workflow.checkpoint.invalidated_nodes.get(backup_key)
            if backup is None or backup.restored:
                continue
            if backup.layer == "inner" and resolved_inner_dir is not None:
                inner_rec = WorkflowRunner.read_workflow_session(resolved_inner_dir)
                inner_running = (
                    isinstance(inner_rec, dict)
                    and str(inner_rec.get("state") or "").strip().lower()
                    == WorkflowState.RUNNING.value
                )
                if inner_running:
                    await asyncio.to_thread(
                        _enqueue_cross_process_watchdog_action,
                        resolved_inner_dir,
                        {
                            "action": "restore_node",
                            "sender": watchdog.get_full_name(),
                            "backup": backup.model_dump(mode="json"),
                        },
                    )
                    restored_ok = True
                else:
                    restored_ok = await asyncio.to_thread(
                        _restore_node_in_pool,
                        ExplorationPool(resolved_inner_dir),
                        backup,
                    )
                if restored_ok:
                    backup.restored = True
                    report_lines.append(
                        f"- Restored inner node `#{backup.node_id}` to prior status `{backup.prior_status}`."
                    )
            elif outer_pool is not None:
                restored_ok = await asyncio.to_thread(_restore_node_in_pool, outer_pool, backup)
                if restored_ok:
                    backup.restored = True
                    report_lines.append(
                        f"- Restored node `#{backup.node_id}` to prior status `{backup.prior_status}`."
                    )

    # 4. Restart stuck or wedged seats cleanly.
    if decision.restart_seats and parent is not None:
        kick_hook = getattr(parent, "execute_watchdog_kick", None)
        for restart in decision.restart_seats:
            briefing = Turn1Briefing(
                kind="kick",
                attribution_categories=("stochastic_worker_drift",),
                clarified_stage_goal=restart.reason,
                applicable_principles=(
                    "Verify firsthand code and raw outputs directly before acting.",
                ),
                observed_defect_phenomena=(restart.reason,),
                verified_code_and_env_facts=tuple(
                    VerifiedFact(source=p, fact="Inspected on disk by Watchdog.")
                    for p in decision.inspected_paths[:4]
                ),
                falsified_dead_ends=(
                    DeadEndAutopsy(
                        attempted_route=f"Prior stuck turn on {restart.target}",
                        physical_falsification=restart.reason,
                    ),
                ),
                invariants_and_acceptance=(
                    "Resume cleanly from verified on-disk state without repeating the stuck loop.",
                ),
            )
            restarted_ok = False
            is_inner_restart = resolved_inner_dir is not None and (
                restart.layer == "inner"
                or (
                    restart.layer is None
                    and _target_belongs_to_inner_session(resolved_inner_dir, restart.target)
                    and restart.target not in outer_members
                )
            )
            if is_inner_restart and resolved_inner_dir is not None:
                await asyncio.to_thread(
                    _enqueue_cross_process_watchdog_action,
                    resolved_inner_dir,
                    {
                        "action": "kick",
                        "sender": watchdog.get_full_name(),
                        "target": restart.target,
                        "reason": restart.reason,
                        "preserve_node": restart.preserve_node,
                        "requires_restudy": restart.requires_restudy,
                        "briefing": briefing.model_dump(mode="json"),
                    },
                )
                restarted_ok = True
            elif callable(kick_hook):
                restarted_ok = await kick_hook(
                    restart.target,
                    briefing=briefing,
                    reason=restart.reason,
                    requires_restudy=restart.requires_restudy,
                    preserve_node=restart.preserve_node,
                    sender=watchdog.get_full_name(),
                )
                if (
                    not restarted_ok
                    and resolved_inner_dir is not None
                    and restart.layer != "outer"
                    and _target_belongs_to_inner_session(resolved_inner_dir, restart.target)
                ):
                    await asyncio.to_thread(
                        _enqueue_cross_process_watchdog_action,
                        resolved_inner_dir,
                        {
                            "action": "kick",
                            "sender": watchdog.get_full_name(),
                            "target": restart.target,
                            "reason": restart.reason,
                            "preserve_node": restart.preserve_node,
                            "requires_restudy": restart.requires_restudy,
                            "briefing": briefing.model_dump(mode="json"),
                        },
                    )
                    restarted_ok = True
                    is_inner_restart = True
            restart_layer = "inner" if is_inner_restart else "outer"
            m_snap = (
                inner_members.get(restart.target)
                if restart_layer == "inner"
                else (outer_members.get(restart.target) or inner_members.get(restart.target))
            )
            interventions.append(
                WatchdogInterventionRecord(
                    review_number=review_number,
                    kind="restart",
                    target=restart.target,
                    summary=restart.reason[:140],
                    layer="inner" if is_inner_restart else "outer",
                    baseline_step=m_snap.step if m_snap is not None else "",
                    baseline_tool_calls=m_snap.tool_calls if m_snap is not None else 0,
                    baseline_turn_started_at=m_snap.turn_started_at_seconds if m_snap else None,
                )
            )
            report_lines.append(
                f"- Restarted `{restart.target}` (applied={restarted_ok}, "
                f"preserve_node={restart.preserve_node}): {restart.reason}"
            )

    # 5. Adjust role quotas / halt low-ROI sidecars.
    if decision.role_quotas and parent is not None:
        outer_quotas: dict[str, int | str] = {}
        inner_quotas: dict[str, int | str] = {}
        for entry in decision.role_quotas:
            if resolved_inner_dir is not None and (
                entry.layer == "inner"
                or (entry.layer is None and entry.role in ("Explorer", "Experimenter", "Knowledge"))
            ):
                inner_quotas[entry.role] = entry.quota
            else:
                outer_quotas[entry.role] = entry.quota
        quota_reason = decision.summary.strip() or "Watchdog role quota adjustment"
        if outer_quotas:
            repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
            if callable(repair_hook):
                await repair_hook(
                    invalidate_node_ids=(),
                    demote_mature_node_ids=(),
                    role_quotas=outer_quotas,
                    reason=quota_reason,
                )
            report_lines.append(f"- Adjusted role quotas: {outer_quotas}")
        if inner_quotas and resolved_inner_dir is not None:
            await asyncio.to_thread(
                _enqueue_cross_process_watchdog_action,
                resolved_inner_dir,
                {
                    "action": "role_quotas",
                    "sender": watchdog.get_full_name(),
                    "role_quotas": inner_quotas,
                    "reason": quota_reason,
                },
            )
            report_lines.append(f"- Adjusted inner role quotas: {inner_quotas}")

    # 5b. Dynamically tune Explorer SELECT_DIRECTION concurrency (default 2) when requested.
    if decision.max_concurrent_direction_selections is not None and parent is not None:
        new_dir_cap = int(decision.max_concurrent_direction_selections)
        if resolved_inner_dir is not None:
            await asyncio.to_thread(
                _enqueue_cross_process_watchdog_action,
                resolved_inner_dir,
                {
                    "action": "direction_concurrency",
                    "sender": watchdog.get_full_name(),
                    "max_concurrent_direction_selections": new_dir_cap,
                },
            )
            report_lines.append(
                f"- Queued inner `max_concurrent_direction_selections={new_dir_cap}`."
            )
        else:
            cadence_hook = getattr(parent, "apply_watchdog_exploration_policy", None)
            if callable(cadence_hook):
                cadence_hook(max_concurrent_direction_selections=new_dir_cap)
                report_lines.append(
                    f"- Updated `max_concurrent_direction_selections={new_dir_cap}`."
                )

    # 6. Record verified platform issues into `<session>/upstream_issues.md`.
    cleaned_grad = (decision.upstream_graduation_note or "").strip()
    if cleaned_grad and parent is not None:
        grad_path = await asyncio.to_thread(
            parent.record_upstream_graduation_note,
            cleaned_grad,
            source=watchdog.get_full_name(),
            review_number=review_number,
            inspected_paths=decision.inspected_paths,
        )
        report_lines.append(f"- Recorded platform gap in `{grad_path}`: {cleaned_grad}")

    # 7. Record pause note in the Watchdog report before `run_watchdog_loop` saves checkpoint & pauses parent.
    cleaned_pause = (decision.pause_session_reason or "").strip()
    if cleaned_pause and parent is not None:
        report_lines.append(f"- Paused session for human review: {cleaned_pause}")

    # Never write routine peace-day reports when healthy and silent.
    cleaned_summary = decision.summary.strip()
    should_publish = bool(parent is None or decision.has_intervention or cleaned_summary)
    if not should_publish:
        return interventions, False

    def _publish_report_sync() -> Path:
        report_root = target_dir if parent is not None else workflow.session_directory
        reports = WatchdogReports(report_root)
        report_num = reports.next_available_review_number(watchdog.agent_name, review_number)
        draft_path = reports.start_review(watchdog.agent_name, report_num)
        lines = [f"# Review #{report_num}", ""]
        if cleaned_summary:
            lines.append(cleaned_summary)
            lines.append("")
        lines.append(
            "Inspected primary files: " + ", ".join(f"`{p}`" for p in decision.inspected_paths)
        )
        if report_lines:
            lines.append("")
            lines.extend(report_lines)
        write_private_text(draft_path, "\n".join(lines).rstrip() + "\n")
        return reports.publish(
            draft_path,
            draft_path,
            is_intervention=decision.has_intervention,
        )

    await asyncio.to_thread(_publish_report_sync)
    return interventions, True


async def _deliver_watchdog_message_on_workflow(
    parent: TaskPoolWorkflow,
    *,
    target: str,
    message: str,
    urgent: bool,
    sender: str,
    coalesce_key: str,
) -> bool:
    """Deliver a shell-free Watchdog message onto `parent` (live, dormant, or unstarted sidecar)."""
    plain_text = format_direct_speaker_note(sender, message)
    if not plain_text:
        return False
    short = target.rsplit("/", 1)[-1].strip().lower()
    if short == "coordinator" or target.lower() == "global/coordinator":
        if parent.coordinator is not None and not parent.coordinator.agent_runtime.closed:
            if (
                urgent
                and parent.coordinator.state == AgentState.RUNNING
                and await parent.coordinator.preempt_and_steer(plain_text, sender=sender)
            ):
                return True
            effective_key = coalesce_key or "watchdog_message"
            if parent.is_resident_coordinator_enabled():
                parent.emit_coordinator_event(
                    kind="escalation_request",
                    source=sender,
                    coalesce_key=effective_key,
                    summary=plain_text,
                )
            else:
                parent.coordinator.deliver_inbox_message(
                    plain_text,
                    sender=sender,
                    coalesce_key=effective_key,
                )
            return True
        parent.notify_intent_ambiguity(plain_text, source=sender)
        return True

    # Knowledge live sidecar always routes through `enqueue_watchdog_note` so `wake_event` and
    # `pending_wake_reasons` are set even when `knowledge-1` is already warm and sleeping.
    wg_prefix, _, _ = target.partition("/")
    kb_sidecar = getattr(parent, "knowledge_live_sidecar", None)
    kb_wf = getattr(kb_sidecar, "subworkflow", None) if kb_sidecar is not None else None
    if wg_prefix == "knowledge" or short.startswith("knowledge"):
        enqueue_fn = getattr(kb_sidecar, "enqueue_watchdog_note", None)
        if callable(enqueue_fn):
            return bool(await enqueue_fn(plain_text, urgent=urgent, sender=sender))
        if kb_wf is not None and callable(wake_fn := getattr(kb_wf, "wake_lead_member", None)):
            await wake_fn("watchdog_guidance", plain_text, steer=urgent, sender=sender)
            return True

    # Direct search across parent workgroups and running attached sidecars (Checker, Knowledge).
    search_workflows = [parent]
    for sub_attr in ("checker_sidecar", "knowledge_live_sidecar"):
        sidecar = getattr(parent, sub_attr, None)
        sub_wf = getattr(sidecar, "subworkflow", None) if sidecar is not None else None
        if sub_wf is not None:
            search_workflows.append(sub_wf)

    matched_agent: BaseAgent | None = None
    matched_owner = parent
    for owner in search_workflows:
        for wg in tuple(owner.workgroups.values()):
            if owner is parent and wg.workgroup_name == "checkers":
                continue
            for member in tuple(wg.agents.values()):
                if member.agent_runtime.closed or member.state in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                ):
                    continue
                if owner is parent and member.role_name == "Checker":
                    continue
                if member.get_full_name() == target or member.agent_name == target:
                    matched_agent = member
                    matched_owner = owner
                    break
            if matched_agent is not None:
                break
        if matched_agent is not None:
            break

    if matched_agent is not None:
        if matched_owner is kb_wf and callable(
            enqueue_fn := getattr(kb_sidecar, "enqueue_watchdog_note", None)
        ):
            return bool(await enqueue_fn(plain_text, urgent=urgent, sender=sender))
        if (
            urgent
            and matched_agent.state == AgentState.RUNNING
            and await matched_agent.preempt_and_steer(plain_text, sender=sender)
        ):
            return True
        delivered = await matched_owner.deliver_agent_notice(
            matched_agent,
            plain_text,
            sender=sender,
            steer=False,
            coalesce_key=coalesce_key,
            recipient=matched_agent.get_full_name(),
        )
        if delivered:
            matched_owner.notify_team_message_received(
                direct=True,
                urgent=urgent,
                target=matched_agent.get_full_name(),
            )
            if callable(notify_int := getattr(matched_owner, "notify_operator_interrupt", None)):
                notify_int()
        return delivered

    # Idle, unstarted, or reclaimed Checker sidecar: wake live or buffer until startup.
    if wg_prefix == "checkers" or short.startswith("checker"):
        checker_sidecar = getattr(parent, "checker_sidecar", None)
        enqueue_fn = getattr(checker_sidecar, "enqueue_watchdog_note", None)
        if callable(enqueue_fn):
            return bool(await enqueue_fn(plain_text, urgent=urgent, sender=sender))
        checker_wf = getattr(checker_sidecar, "subworkflow", None) if checker_sidecar else None
        if checker_wf is not None and callable(
            wake_fn := getattr(checker_wf, "wake_lead_member", None)
        ):
            await wake_fn("watchdog_guidance", plain_text, steer=urgent, sender=sender)
            return True

    # Fallback to parent's saved/uninstantiated seat steering hook.
    steer_hook = getattr(parent, "execute_watchdog_steers", None)
    if callable(steer_hook):
        delivered = await steer_hook({target: plain_text}, sender=sender, preempt=urgent)
        if delivered:
            return True
    return False


def _target_belongs_to_inner_session(inner_dir: Path, target: str) -> bool:
    """Return `True` when `target` matches a live/known seat or inner worker role in `inner_dir`."""
    cleaned = target.strip()
    if not cleaned:
        return False
    low = cleaned.lower()
    if low.startswith(("supervisors/", "watchdogs/")):
        return False
    for row in read_agent_state_rows(inner_dir, include_subworkflows=True):
        wg = str(row.get("workgroup") or "").strip()
        ag = str(row.get("agent") or "").strip()
        full = str(row.get("member") or (f"{wg}/{ag}" if wg and ag else ag)).strip()
        if cleaned in (full, ag):
            return True
    wg_prefix = low.partition("/")[0]
    short = low.rsplit("/", 1)[-1]
    return wg_prefix in ("explorers", "experimenters", "checkers", "knowledge") or short.startswith(
        ("explorer", "experimenter", "checker", "knowledge")
    )


def _enqueue_cross_process_watchdog_action(inner_dir: Path, payload: dict[str, object]) -> None:
    """Atomically append one structured Watchdog action row to `<inner>/runtime/workflow/watchdog_inbox.jsonl`."""
    inbox_path = (
        inner_dir
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / _WATCHDOG_INBOX_FILENAME
    )
    inbox_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    row = {"timestamp_utc": datetime.now(UTC).isoformat(), **payload}
    encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(inbox_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, encoded)
    finally:
        os.close(fd)


async def consume_cross_process_watchdog_inbox(parent: TaskPoolWorkflow) -> int:
    """Atomically claim and execute messages, kicks, pool repairs, restores, and quotas from outer `Watchdog`."""
    inbox_path = (
        parent.session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / _WATCHDOG_INBOX_FILENAME
    )
    if not inbox_path.is_file():
        return 0
    processing_path = inbox_path.with_name(
        f"{_WATCHDOG_INBOX_FILENAME}.processing.{os.getpid()}.{time.time_ns()}"
    )
    try:
        os.replace(inbox_path, processing_path)
    except FileNotFoundError:
        return 0
    except OSError as exc:
        logger.warning("Failed to claim cross-process watchdog inbox {}: {}", inbox_path, exc)
        return 0

    try:
        raw_text = await asyncio.to_thread(
            processing_path.read_text,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        logger.warning("Failed to read claimed watchdog inbox {}: {}", processing_path, exc)
        return 0

    lines = raw_text.splitlines()
    processed_count = 0
    delivered_count = 0
    try:
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                processed_count = idx
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                processed_count = idx
                continue
            if not isinstance(payload, dict):
                processed_count = idx
                continue
            if await _execute_cross_process_watchdog_action(parent, payload, idx=idx):
                delivered_count += 1
            processed_count = idx
    except BaseException:
        remaining_lines = [ln for ln in lines[processed_count:] if ln.strip()]
        if remaining_lines:
            encoded = ("\n".join(remaining_lines) + "\n").encode("utf-8")
            requeued = False
            with suppress(OSError):
                inbox_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(inbox_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    os.write(fd, encoded)
                    requeued = True
                finally:
                    os.close(fd)
            if requeued:
                with suppress(OSError):
                    processing_path.unlink(missing_ok=True)
            else:
                with suppress(OSError):
                    write_private_text(processing_path, "\n".join(remaining_lines) + "\n")
        else:
            with suppress(OSError):
                processing_path.unlink(missing_ok=True)
        raise
    with suppress(OSError):
        processing_path.unlink(missing_ok=True)
    return delivered_count


async def _execute_cross_process_watchdog_action(
    parent: TaskPoolWorkflow,
    payload: dict[str, object],
    *,
    idx: int,
) -> bool:
    """Execute one parsed cross-process Watchdog inbox row and return whether it took effect."""
    action = str(payload.get("action") or "message").strip().lower()
    sender = str(payload.get("sender") or "watchdogs/watchdog-1").strip()

    if action == "kick":
        target = str(payload.get("target") or "").strip()
        reason = str(payload.get("reason") or "Watchdog requested clean restart").strip()
        raw_briefing = payload.get("briefing")
        kick_hook = getattr(parent, "execute_watchdog_kick", None)
        if not target or not callable(kick_hook):
            return False
        try:
            briefing = (
                Turn1Briefing.model_validate(raw_briefing)
                if isinstance(raw_briefing, dict)
                else Turn1Briefing(
                    kind="kick",
                    attribution_categories=("stochastic_worker_drift",),
                    clarified_stage_goal=reason,
                )
            )
            return bool(
                await kick_hook(
                    target,
                    briefing=briefing,
                    reason=reason,
                    requires_restudy=bool(payload.get("requires_restudy", False)),
                    preserve_node=bool(payload.get("preserve_node", True)),
                    sender=sender,
                )
            )
        except (ValidationError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
            logger.opt(exception=True).warning(
                "Cross-process Watchdog kick for `{}` failed: {}", target, exc
            )
            return False

    if action == "invalidate_nodes":
        raw_ids = payload.get("node_ids")
        node_ids = (
            [str(nid).strip().lstrip("#") for nid in raw_ids if str(nid).strip().lstrip("#")]
            if isinstance(raw_ids, list)
            else []
        )
        reason = str(payload.get("reason") or "Watchdog node invalidation").strip()
        repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
        if not node_ids or not callable(repair_hook):
            return False
        try:
            await repair_hook(
                invalidate_node_ids=node_ids,
                demote_mature_node_ids=node_ids,
                role_quotas={},
                reason=reason,
            )
            return True
        except (ValidationError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
            logger.opt(exception=True).warning(
                "Cross-process Watchdog invalidation {} failed: {}", node_ids, exc
            )
            return False

    if action == "restore_node":
        raw_backup = payload.get("backup")
        pool = getattr(parent, "exploration_pool", None)
        if not isinstance(raw_backup, dict) or pool is None:
            return False
        try:
            backup = InvalidatedNodeBackup.model_validate(raw_backup)
            if await asyncio.to_thread(_restore_node_in_pool, pool, backup):
                parent.request_report_refresh()
                if callable(save_fn := getattr(parent, "save_checkpoint", None)):
                    save_fn()
                return True
        except (ValidationError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
            logger.opt(exception=True).warning("Cross-process Watchdog restore failed: {}", exc)
        return False

    if action == "direction_concurrency":
        raw_cap = payload.get("max_concurrent_direction_selections")
        cadence_hook = getattr(parent, "apply_watchdog_exploration_policy", None)
        if (
            isinstance(raw_cap, int)
            and not isinstance(raw_cap, bool)
            and raw_cap >= 1
            and callable(cadence_hook)
        ):
            try:
                cadence_hook(max_concurrent_direction_selections=raw_cap)
                return True
            except (ValidationError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
                logger.opt(exception=True).warning(
                    "Cross-process Watchdog direction_concurrency={} failed: {}",
                    raw_cap,
                    exc,
                )
        return False

    if action == "role_quotas":
        raw_quotas = payload.get("role_quotas")
        repair_hook = getattr(parent, "execute_watchdog_pool_repair", None)
        if not isinstance(raw_quotas, dict) or not raw_quotas or not callable(repair_hook):
            return False
        reason = str(payload.get("reason") or "Watchdog role quota adjustment").strip()
        try:
            await repair_hook(
                invalidate_node_ids=(),
                demote_mature_node_ids=(),
                role_quotas=raw_quotas,
                reason=reason,
            )
            return True
        except (ValidationError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
            logger.opt(exception=True).warning(
                "Cross-process Watchdog role_quotas {} failed: {}", raw_quotas, exc
            )
            return False

    target = str(payload.get("target") or "").strip()
    msg = str(payload.get("message") or "").strip()
    if not target or not msg:
        return False
    urgent = bool(payload.get("urgent", False))
    coalesce_key = (
        str(payload.get("coalesce_key") or "").strip()
        or f"watchdog:cross_process:{time.time_ns()}:{idx}"
    )
    ok = await _deliver_watchdog_message_on_workflow(
        parent,
        target=target,
        message=msg,
        urgent=urgent,
        sender=sender,
        coalesce_key=coalesce_key,
    )
    if not ok:
        logger.warning(
            "Cross-process Watchdog message for `{}` on {} could not match an active seat.",
            target,
            parent.session_directory,
        )
    return ok


async def _deliver_watchdog_message(
    workflow: SidecarWatchdogWorkflow,
    *,
    target: str,
    message: str,
    urgent: bool,
    sender: str,
    coalesce_key: str,
    layer: str | None = None,
    inner_dir: Path | None = None,
) -> bool:
    """Deliver a shell-free direct message to any live, dormant, unstarted, or inner-layer seat."""
    parent = workflow.attached_parent
    if parent is None:
        return False

    resolved_inner = inner_dir or workflow.resolve_managed_inner_session_dir()
    if layer == "inner" and resolved_inner is not None and resolved_inner.is_dir():
        await asyncio.to_thread(
            _enqueue_cross_process_watchdog_action,
            resolved_inner,
            {
                "action": "message",
                "sender": sender,
                "target": target,
                "message": message,
                "urgent": urgent,
                "coalesce_key": coalesce_key,
            },
        )
        return True

    if await _deliver_watchdog_message_on_workflow(
        parent,
        target=target,
        message=message,
        urgent=urgent,
        sender=sender,
        coalesce_key=coalesce_key,
    ):
        return True

    # Cross-process delivery to a managed inner session under two-layer `rsi-default`.
    if (
        layer != "outer"
        and resolved_inner is not None
        and resolved_inner.is_dir()
        and _target_belongs_to_inner_session(resolved_inner, target)
    ):
        await asyncio.to_thread(
            _enqueue_cross_process_watchdog_action,
            resolved_inner,
            {
                "action": "message",
                "sender": sender,
                "target": target,
                "message": message,
                "urgent": urgent,
                "coalesce_key": coalesce_key,
            },
        )
        return True
    return False


def _restore_node_in_pool(pool: object, backup: InvalidatedNodeBackup) -> bool:
    """Delegate node restoration to single-owner `ExplorationPool.restore_node_snapshot`."""
    restore_fn = getattr(pool, "restore_node_snapshot", None)
    if not callable(restore_fn):
        return False
    try:
        return bool(
            restore_fn(
                backup.node_id,
                status=backup.prior_status,
                measurements=backup.prior_measurements,
                experiment_results=backup.prior_experiment_results,
                experiment_result=backup.prior_experiment_result,
                analysis_summary=backup.prior_analysis_summary,
                causal_notes=backup.prior_causal_notes,
                experiment_summary=backup.prior_experiment_summary,
                reusable_contributions=backup.prior_reusable_contributions,
                prior_stage_evaluations=backup.prior_prior_stage_evaluations,
                checker_conclusion=backup.prior_checker_conclusion,
                verified_workspace_fingerprint=backup.prior_verified_workspace_fingerprint,
                branch_stop_reason=backup.prior_branch_stop_reason,
                completed_at_seconds=backup.prior_completed_at_seconds,
                reason=f"Reversed Watchdog invalidation from check-in #{backup.review_number}.",
            )
        )
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        logger.opt(exception=True).warning("Failed to restore node #{}: {}", backup.node_id, exc)
        return False
