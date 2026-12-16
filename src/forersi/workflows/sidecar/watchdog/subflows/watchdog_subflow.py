# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Auditor` + blind `Checker` loop for `SidecarWatchdogWorkflow`."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from loguru import logger

from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.knowledge_trees import (
    KnowledgeTreeDiff,
    diff_knowledge_trees,
    mirror_knowledge_tree,
)
from forersi.workflow_runtimes.session_monitor import capture_session_snapshot
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task_pool_workflow import BaseCoordinatorAgent
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

from ..agents.auditor import AuditorAgent, WatchdogAuditDecision
from ..agents.auditor.tools import valid_target_knowledge_compare_base
from ..agents.checker import CheckerAgent, InterventionCheckDecision

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import SidecarWatchdogWorkflow

__all__ = [
    "IDLE_SLOT_STARVATION_SECONDS",
    "INITIAL_WAVE_WATCHDOG_SECONDS",
    "MIN_WATCHDOG_COOLDOWN_SECONDS",
    "WAVE_ONE_WATCHDOG_SECONDS",
    "apply_verified_intervention",
    "publish_target_watchdog_report",
    "run_watchdog_sidecar_subflow",
    "target_pool_audit_signature",
    "wait_for_next_watchdog_trigger",
]

MIN_WATCHDOG_COOLDOWN_SECONDS = 180.0
INITIAL_WAVE_WATCHDOG_SECONDS = 900.0
WAVE_ONE_WATCHDOG_SECONDS = 1200.0
IDLE_SLOT_STARVATION_SECONDS = 1200.0


async def run_watchdog_sidecar_subflow(
    workflow: SidecarWatchdogWorkflow,
    workspace_id: str,
) -> None:
    """Drive zero-idle-token wakeups, 4-step `Auditor` reviews, and blind-checked interventions.

    Oversight loop:
        `wait_for_next_watchdog_trigger` (zero LLM tokens on zero-change ticks)
            --> `auditor.run_audit_turn` (Step 1 evidence -> Step 2 dynamics -> [Step 3 excavation] -> Step 4 action)
            --> `execute_watchdog_decision`:
                  +-- `action='observe'`   --> publish `<target>/watchdog/` report + deliver `nudges` / `requested_directions`
                  +-- `action='intervene'` --> blind `Checker.review_intervention`:
                                                 +-- `approved=True`  --> `apply_verified_intervention`
                                                 +-- `approved=False` --> immediate `Auditor` rework
    """
    transient_failures = 0
    immediate_reasons: tuple[str, ...] = ()
    last_review_monotonic: float | None = None
    initial_parent = workflow.attached_parent
    last_audited_signature: tuple[tuple[object, ...], ...] | None = None
    if initial_parent is not None:
        if getattr(initial_parent, "watchdog_audit_in_progress", False):
            request_review_hook = getattr(initial_parent, "request_watchdog_review", None)
            if callable(request_review_hook):
                request_review_hook("resuming interrupted watchdog review")
        if getattr(initial_parent, "watchdog_last_review_elapsed_seconds", None) is None:
            initial_parent.__dict__["watchdog_last_review_elapsed_seconds"] = (
                initial_parent.task.elapsed_seconds
            )
            initial_parent.save_checkpoint()
        last_audited_signature = target_pool_audit_signature(initial_parent.exploration_pool)

    while not workflow.shutting_down and not workflow.task.should_stop:
        parent = workflow.attached_parent
        if parent is not None and (parent.shutting_down or parent.task.should_stop):
            return

        target_dir = workflow.resolve_target_session_dir()
        if target_dir is None:
            workflow.report_outcome = "Attach a target session via `--reference <session>` to run standalone `sidecar-watchdog`."
            return

        if immediate_reasons:
            wake_reasons = immediate_reasons
            immediate_reasons = ()
        else:
            wake_reasons = await wait_for_next_watchdog_trigger(
                workflow,
                target_dir=target_dir,
                last_review_monotonic=last_review_monotonic,
                last_audited_signature=last_audited_signature,
            )
            if not wake_reasons or workflow.shutting_down or workflow.task.should_stop:
                return
            if parent is not None and (parent.shutting_down or parent.task.should_stop):
                return

        revision = workflow.task.current_task
        if revision is None:
            return
        if parent is not None:
            await workflow.sync_from_attached_parent()

        queued = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()

        target_snapshot = capture_session_snapshot(target_dir.parent, target_dir.name)
        if parent is not None:
            if hasattr(parent, "watchdog_next_interval_seconds"):
                parent.__dict__["watchdog_next_interval_seconds"] = None
            if hasattr(parent, "watchdog_wake_settled_target"):
                parent.__dict__["watchdog_wake_settled_target"] = None
            exploration_subflow = getattr(parent, "exploration", None)
            if exploration_subflow is not None and hasattr(
                exploration_subflow, "settled_since_watchdog"
            ):
                exploration_subflow.settled_since_watchdog = 0
            if hasattr(parent, "watchdog_audit_in_progress"):
                parent.__dict__["watchdog_audit_in_progress"] = True
            parent.save_checkpoint()
        cycle_completed = False
        try:
            auditor = await workflow.ensure_auditor_member(workspace_id)
            decision, draft_report_path, target_context = await auditor.run_audit_turn(
                revision,
                target_session_dir=target_dir,
                wake_reasons=wake_reasons,
                target_snapshot=target_snapshot,
                feedback=feedback,
            )
            transient_failures = 0
            tree_diff = auditor.last_validated_diff
            if decision.next_review_after_seconds is not None:
                workflow.checkpoint.next_review_after_seconds = decision.next_review_after_seconds
            workflow.checkpoint.wake_after_settled_nodes = decision.wake_after_settled_nodes

            immediate_reasons = await execute_watchdog_decision(
                workflow,
                revision=workflow.task.current_task or revision,
                auditor=auditor,
                target_dir=target_dir,
                draft_report_path=draft_report_path,
                decision=decision,
                tree_diff=tree_diff,
                target_context=target_context,
                workspace_id=workspace_id,
            )
            workflow.checkpoint.review_number = max(
                workflow.checkpoint.review_number,
                auditor.review_number,
            )
            workflow.checkpoint.pending_cycle_state.clear()
            workflow.save_checkpoint()
            cycle_completed = True
            last_review_monotonic = monotonic()
            if parent is not None:
                last_audited_signature = target_pool_audit_signature(parent.exploration_pool)
                if hasattr(parent, "watchdog_foundation_audited"):
                    parent.__dict__["watchdog_foundation_audited"] = True
                if hasattr(parent, "watchdog_last_review_elapsed_seconds"):
                    parent.__dict__["watchdog_last_review_elapsed_seconds"] = (
                        parent.task.elapsed_seconds
                    )
                configure_wakeup = getattr(parent, "configure_watchdog_wakeup", None)
                if callable(configure_wakeup):
                    configure_wakeup(
                        next_review_after_seconds=decision.next_review_after_seconds,
                        wake_after_settled_nodes=decision.wake_after_settled_nodes,
                    )
        except AgentTransientTurnError as transient_error:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Watchdog sidecar turn interrupted by transient error ({}/{}); retrying in 15s: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(15.0)
            immediate_reasons = wake_reasons
            continue
        except AgentQuotaExhaustedError as quota_error:
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else AuditorAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(exhausted_role,),
            ):
                immediate_reasons = ("quota_failover_retry",)
                continue
            if parent is not None:
                logger.warning(
                    "Watchdog sidecar paused after model quota exhaustion (exploration continues): {}",
                    quota_error,
                )
                workflow.report_outcome = str(quota_error)
                return
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            return
        finally:
            if not cycle_completed and feedback:
                workflow.checkpoint.pending_feedback = (
                    "\n\n".join(
                        part for part in (feedback, workflow.checkpoint.pending_feedback) if part
                    )
                    or None
                )
                workflow.save_checkpoint()
            if parent is not None and hasattr(parent, "watchdog_audit_in_progress"):
                parent.__dict__["watchdog_audit_in_progress"] = False

        workflow.save_checkpoint()
        workflow.request_report_refresh()


async def wait_for_next_watchdog_trigger(
    workflow: SidecarWatchdogWorkflow,
    *,
    target_dir: Path,
    last_review_monotonic: float | None,
    last_audited_signature: tuple[tuple[object, ...], ...] | None = None,
) -> tuple[str, ...]:
    """Sleep at zero idle LLM tokens until an attached parent event, settled-node target, or active delta fires."""
    parent = workflow.attached_parent
    if parent is None:
        if last_review_monotonic is None:
            return ("initial_audit",)
        snapshot, reasons = await workflow.target_monitor.wait_for_wakeup(
            str(target_dir),
            timeout_seconds=float(max(300, workflow.checkpoint.next_review_after_seconds)),
            wake_after_events=max(1, workflow.checkpoint.wake_after_settled_nodes or 4),
            wake_on_watchdog_reports=False,
            interrupt_event=workflow.operator_interrupt,
        )
        if (
            snapshot is not None
            and snapshot.state in ("completed", "failed")
            and not workflow.operator_interrupt.is_set()
            and last_review_monotonic is not None
            and "inner_session_completed" not in reasons
        ):
            return ()
        return tuple(reasons)

    # Companion mode attached to a live `TaskDefaultWorkflow` / `TaskInferenceWorkflow`.
    fallback_started_at = monotonic()
    fallback_base_elapsed = max(
        parent.task.elapsed_seconds,
        float(getattr(parent, "watchdog_last_review_elapsed_seconds", None) or 0.0),
    )
    if getattr(parent, "watchdog_last_review_elapsed_seconds", None) is None:
        parent.__dict__["watchdog_last_review_elapsed_seconds"] = fallback_base_elapsed
        parent.save_checkpoint()
    baseline_signature = (
        last_audited_signature
        if last_audited_signature is not None
        else target_pool_audit_signature(parent.exploration_pool)
    )

    while not (
        parent.shutting_down
        or parent.task.should_stop
        or workflow.shutting_down
        or workflow.task.should_stop
    ):
        initial_reference_event = getattr(parent, "initial_reference_resolved", None)
        if (
            isinstance(initial_reference_event, asyncio.Event)
            and not initial_reference_event.is_set()
        ):
            await workflow.wait_for_first_signal(
                initial_reference_event.wait(),
                parent.stop_requested.wait(),
                parent.task.wait_for_stop(),
                workflow.stop_requested.wait(),
            )
        if parent.shutting_down or parent.task.should_stop or workflow.shutting_down:
            return ()

        effective_interval_hook = getattr(parent, "effective_watchdog_interval_seconds", None)
        parent_revision = parent.task.current_task
        base_interval = (
            float(
                effective_interval_hook(
                    parent_revision.task_submission.agent_team.watchdog_interval_seconds,
                    time_budget=parent_revision.task_submission.constraints.time_budget,
                )
            )
            if callable(effective_interval_hook) and parent_revision is not None
            else float(workflow.checkpoint.next_review_after_seconds)
        )
        override_wait = getattr(parent, "watchdog_next_interval_seconds", None)
        scheduled_wait = float(override_wait if override_wait is not None else base_interval)
        if override_wait is None and scheduled_wait > 0:
            settled_non_baseline = sum(
                1
                for item in parent.exploration_pool.list()
                if item.exploration_id != "0" and item.status in ("mature", "retired")
            )
            if last_review_monotonic is None:
                scheduled_wait = min(scheduled_wait, INITIAL_WAVE_WATCHDOG_SECONDS)
            elif settled_non_baseline < 2:
                scheduled_wait = min(scheduled_wait, WAVE_ONE_WATCHDOG_SECONDS)
        if scheduled_wait <= 0:
            await workflow.wait_for_first_signal(
                parent.stop_requested.wait(),
                parent.task.wait_for_stop(),
                workflow.operator_interrupt.wait(),
                workflow.stop_requested.wait(),
            )
            return ("operator_interrupt",) if workflow.operator_interrupt.is_set() else ()

        min_cooldown = min(
            scheduled_wait,
            min(600.0, scheduled_wait / 2.0)
            if last_review_monotonic is not None
            else min(MIN_WATCHDOG_COOLDOWN_SECONDS, scheduled_wait / 3.0),
        )
        if last_review_monotonic is not None and not workflow.operator_interrupt.is_set():
            elapsed_since = monotonic() - last_review_monotonic
            if elapsed_since < min_cooldown:
                await workflow.wait_for_first_signal(
                    asyncio.sleep(min_cooldown - elapsed_since),
                    parent.stop_requested.wait(),
                    parent.task.wait_for_stop(),
                    workflow.operator_interrupt.wait(),
                    workflow.stop_requested.wait(),
                )
        if parent.shutting_down or parent.task.should_stop or workflow.shutting_down:
            return ()
        if workflow.operator_interrupt.is_set():
            return ("operator_interrupt",)

        parent_wake = getattr(parent, "watchdog_wake", None)
        consume_reasons = getattr(parent, "consume_watchdog_wake_reasons", None)
        if (
            isinstance(parent_wake, asyncio.Event)
            and parent_wake.is_set()
            and callable(consume_reasons)
        ):
            drained = tuple(consume_reasons())
            if drained:
                return drained

        sleep_started_at = monotonic()
        sleep_seconds = max(0.005, scheduled_wait)
        task_changed = parent.task.changed
        quota_changed = parent.agent_scheduler.quota_changed
        waitables = [
            asyncio.sleep(sleep_seconds),
            parent.stop_requested.wait(),
            parent.task.wait_for_stop(),
            workflow.operator_interrupt.wait(),
            workflow.stop_requested.wait(),
            task_changed.wait(),
            quota_changed.wait(),
        ]
        if isinstance(parent_wake, asyncio.Event):
            waitables.append(parent_wake.wait())
        await workflow.wait_for_first_signal(*waitables)
        if parent.shutting_down or parent.task.should_stop or workflow.shutting_down:
            return ()
        if workflow.operator_interrupt.is_set():
            return ("operator_interrupt",)
        if (
            isinstance(parent_wake, asyncio.Event)
            and parent_wake.is_set()
            and callable(consume_reasons)
        ):
            drained = tuple(consume_reasons())
            if drained:
                return drained
        if monotonic() - sleep_started_at + 1e-4 < sleep_seconds:
            await workflow.sync_from_attached_parent()
            continue

        # Timer tick with no explicit anomaly/milestone event: skip LLM invocation when zero
        # exploration nodes changed status or measurements unless active workers or leased units
        # have gone unchanged past `stall_horizon`.
        current_signature = target_pool_audit_signature(parent.exploration_pool)
        if current_signature != baseline_signature:
            return (f"scheduled_interval_{int(scheduled_wait)}s",)

        elapsed_now = (
            parent.task.elapsed_seconds
            if parent.task.active_since is not None
            else fallback_base_elapsed + max(0.0, monotonic() - fallback_started_at)
        )
        raw_last_elapsed = getattr(parent, "watchdog_last_review_elapsed_seconds", None)
        last_actual_elapsed = elapsed_now if raw_last_elapsed is None else float(raw_last_elapsed)
        elapsed_since_actual_review = max(0.0, elapsed_now - last_actual_elapsed)
        experiment_subflow = getattr(parent, "experiments", None)
        has_leased_units = experiment_subflow is not None and any(
            entry.leased_units for entry in experiment_subflow.entries.values()
        )
        has_running_workers = any(
            member.state == AgentState.RUNNING
            for member in tuple(parent.agent_scheduler.active_agents)
            if not isinstance(member, BaseCoordinatorAgent)
        )
        stall_horizon = max(1800.0, base_interval * 2.0)
        if (
            has_running_workers
            and not has_leased_units
            and elapsed_since_actual_review >= IDLE_SLOT_STARVATION_SECONDS
        ):
            return (
                "Compute slots sat idle while active Explorers ran with zero exploration-pool state changes — "
                "inspect live worker transcripts, sub-goal diversity, and fast screen dispatch.",
            )
        if (
            has_leased_units or has_running_workers
        ) and elapsed_since_actual_review >= stall_horizon:
            return (
                "Long stall horizon elapsed while workers or leased experiments remained active "
                "with zero exploration-pool state changes — inspect live worker transcripts and "
                "host processes for silent script hangs or stalls.",
            )

    return ()


async def execute_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    *,
    revision: TaskRevision,
    auditor: AuditorAgent,
    target_dir: Path,
    draft_report_path: Path,
    decision: WatchdogAuditDecision,
    tree_diff: KnowledgeTreeDiff | None,
    target_context: dict[str, object],
    workspace_id: str,
) -> tuple[str, ...]:
    """Commit a direct `'observe'` pulse or run blind `Checker` verification on `'intervene'`.

    Settlement flow:
        `decision.action`:
          +-- `observe` ----> publish report + deliver nudges/directions without waking `Checker`
          +-- `intervene` --> blind `Checker` audit -> apply verified invalidations/quotas/directions or revert KB
    """
    if decision.action == "observe":
        published_report, published_sequence = publish_target_watchdog_report(
            target_dir=target_dir,
            auditor_name=auditor.agent_name,
            review_number=auditor.review_number,
            draft_report_path=draft_report_path,
        )
        deliver_requested_directions_to_target(
            workflow,
            decision.requested_directions,
        )
        await deliver_nudges_to_target(
            workflow,
            auditor=auditor,
            revision=revision,
            target_dir=target_dir,
            published_report=published_report,
            published_sequence=published_sequence,
            nudges=decision.nudges,
        )
        return ()

    # High-impact `action == "intervene"` MUST pass blind `Checker` verification first.
    staged_kb_dir: Path | None = None
    target_kb_dir = (target_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
    staged_candidate = None
    prior_candidate_status = "exploring"
    if decision.staged_knowledge_candidate_id:
        staged_candidate = workflow.exploration_pool.get(decision.staged_knowledge_candidate_id)
        prior_candidate_status = (
            staged_candidate.status
            if staged_candidate.status != "pending_confirmation"
            else "exploring"
        )
        staged_kb_dir = workflow.item_knowledge_dir(staged_candidate)
        if tree_diff is None and staged_kb_dir is not None:
            compare_base = valid_target_knowledge_compare_base(target_kb_dir)
            tree_diff = diff_knowledge_trees(compare_base, staged_kb_dir)
        workflow.exploration_pool.update(
            decision.staged_knowledge_candidate_id,
            status="pending_confirmation",
            experiment_summary=tree_diff.compact_badge() if tree_diff else None,
            analysis_summary=decision.summary,
        )

    try:
        checker, verdict = await workflow.run_resilient_checker_turn(
            workspace_id,
            lambda active_checker: active_checker.review_intervention(
                revision=revision,
                target_session_dir=target_dir,
                draft_report_path=draft_report_path,
                decision=decision,
                staged_kb_dir=staged_kb_dir,
                target_kb_dir=target_kb_dir,
                tree_diff=tree_diff,
                target_context=target_context,
            ),
            retry_delay_seconds=15.0,
        )
    except BaseException:
        if staged_candidate is not None and staged_candidate.exploration_id is not None:
            workflow.exploration_pool.update(
                staged_candidate.exploration_id,
                status=prior_candidate_status,
            )
        raise
    assert isinstance(verdict, InterventionCheckDecision)
    if not verdict.approved:
        if staged_candidate is not None and staged_candidate.exploration_id is not None:
            workflow.exploration_pool.append_record(
                staged_candidate.exploration_id,
                f"## Checker Rejected Intervention (`{checker.agent_name}`)\n\n{verdict.summary}",
            )
            workflow.exploration_pool.update(staged_candidate.exploration_id, status="exploring")
        workflow.checkpoint.pending_feedback = (
            f"Checker rejected intervention review #{auditor.review_number}:\n{verdict.summary}\n"
            "Revise the intervention against primary evidence or submit `action='observe'` if no "
            "high-impact mutation is warranted."
        )
        return ("checker_rework_intervention",)

    await apply_verified_intervention(
        workflow,
        revision=revision,
        auditor=auditor,
        checker=checker,
        verdict=verdict,
        target_dir=target_dir,
        draft_report_path=draft_report_path,
        decision=decision,
        staged_kb_dir=staged_kb_dir,
        target_kb_dir=target_kb_dir,
    )
    return ()


async def apply_verified_intervention(
    workflow: SidecarWatchdogWorkflow,
    *,
    revision: TaskRevision,
    auditor: AuditorAgent,
    checker: CheckerAgent,
    verdict: InterventionCheckDecision,
    target_dir: Path,
    draft_report_path: Path,
    decision: WatchdogAuditDecision,
    staged_kb_dir: Path | None,
    target_kb_dir: Path,
) -> None:
    """Atomically apply a `Checker`-approved intervention onto `<target_session>` and `attached_parent`."""
    published_report, published_sequence = publish_target_watchdog_report(
        target_dir=target_dir,
        auditor_name=auditor.agent_name,
        review_number=auditor.review_number,
        draft_report_path=draft_report_path,
        checker_note=f"\n\n---\nVerified by `{checker.agent_name}`: {verdict.summary}\n",
    )

    if decision.staged_knowledge_candidate_id and staged_kb_dir is not None:
        mirror_knowledge_tree(staged_kb_dir, target_kb_dir)
        mirror_knowledge_tree(
            staged_kb_dir,
            workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME,
        )
        checker_model, _ = checker.agent_runtime.model_selection()
        workflow.exploration_pool.update(
            decision.staged_knowledge_candidate_id,
            status="mature",
            analysis_summary=decision.summary,
            checker_name=checker.agent_name,
            checker_model=checker_model,
        )
        workflow.exploration_pool.append_record(
            decision.staged_knowledge_candidate_id,
            f"## Checker Approved & Mirrored (`{checker.agent_name}`)\n\n"
            f"Mirrored verified knowledge tree to `{target_kb_dir}`.\n\n{verdict.summary}",
        )
        if workflow.checkpoint.active_candidate_id == decision.staged_knowledge_candidate_id:
            workflow.checkpoint.active_candidate_id = None

    parent = workflow.attached_parent
    if parent is not None:
        target_pool = parent.exploration_pool
    elif (target_dir / "explorations" / "lineage.sqlite3").is_file():
        target_pool = ExplorationPool(target_dir)
    else:
        target_pool = None

    if target_pool is not None:
        for invalidation in decision.invalidate_measurements:
            prior_status: str | None = None
            with suppress(FileNotFoundError, KeyError):
                prior_status = target_pool.get(invalidation.exploration_item_id).status
            affected = target_pool.invalidate_measurements(
                invalidation.exploration_item_id,
                invalidation.reason,
                conditions=invalidation.conditions,
            )
            if affected and parent is not None:
                after_status = target_pool.get(invalidation.exploration_item_id).status
                if prior_status == "mature" and after_status == "retired":
                    demote_hook = getattr(parent, "broadcast_demoted_node_notice", None)
                    if callable(demote_hook):
                        demote_hook(invalidation.exploration_item_id, invalidation.reason)

    if parent is not None:
        experiment_subflow = getattr(parent, "experiments", None)
        if experiment_subflow is not None:
            for cancel in decision.cancel_queued_experiments:
                experiment_subflow.cancel_queued_experiment(
                    cancel.exploration_item_id,
                    cancel.reason,
                )

        if (
            decision.role_quotas
            or decision.role_allocations
            or decision.experiment_resource_units is not None
        ):
            rebalance_hook = getattr(parent, "apply_watchdog_rebalance", None)
            if callable(rebalance_hook):
                with suppress(ValueError):
                    await rebalance_hook(
                        reviewed_revision=parent.task.current_task,
                        role_quotas=decision.role_quotas,
                        role_allocations=decision.role_allocations,
                        experiment_resource_units=decision.experiment_resource_units,
                    )

        deliver_requested_directions_to_target(
            workflow,
            decision.requested_directions,
        )
        parent.request_report_refresh()

    await deliver_nudges_to_target(
        workflow,
        auditor=auditor,
        revision=revision,
        target_dir=target_dir,
        published_report=published_report,
        published_sequence=published_sequence,
        nudges=decision.nudges,
    )


def deliver_requested_directions_to_target(
    workflow: SidecarWatchdogWorkflow,
    requested_directions: list[str],
) -> None:
    """Enqueue non-duplicate `requested_directions` onto `attached_parent.exploration` and wake slots."""
    if not requested_directions:
        return
    parent = workflow.attached_parent
    if parent is None:
        return
    exploration_subflow = getattr(parent, "exploration", None)
    if exploration_subflow is None:
        return
    for direction in requested_directions:
        if direction not in exploration_subflow.requested_directions:
            exploration_subflow.requested_directions.append(direction)
    exploration_subflow.clear_idle_search_states()
    exploration_subflow.wake_dispatcher()


def publish_target_watchdog_report(
    *,
    target_dir: Path,
    auditor_name: str,
    review_number: int,
    draft_report_path: Path,
    checker_note: str = "",
) -> tuple[Path, int]:
    """Publish `<sidecar>/watchdog/<agent>-review-<n>.md` into `<target_session>/watchdog/` and `published.json`."""
    target_reports = WatchdogReports(target_dir)
    published_set = set(target_reports.published_names())
    sequence_number = max(review_number, len(published_set) + 1)
    while f"{auditor_name}-review-{sequence_number}.md" in published_set:
        sequence_number += 1
    destination_path = target_reports.start_review(auditor_name, sequence_number)
    if draft_report_path.is_file():
        body = draft_report_path.read_text(encoding="utf-8", errors="replace").rstrip()
        write_private_text(destination_path, f"{body}{checker_note}\n")
    else:
        write_private_text(
            destination_path, f"# Watchdog Review #{sequence_number}{checker_note}\n"
        )
    return target_reports.publish(destination_path, destination_path), sequence_number


async def deliver_nudges_to_target(
    workflow: SidecarWatchdogWorkflow,
    *,
    auditor: AuditorAgent,
    revision: TaskRevision,
    target_dir: Path,
    published_report: Path,
    published_sequence: int,
    nudges: dict[str, str],
) -> None:
    """Deliver peer `nudges` natively when companion-attached, or persist to `shared/messages/` standalone."""
    if not nudges:
        return
    parent = workflow.attached_parent
    if parent is not None:
        deliver_hook = getattr(parent, "deliver_watchdog_nudges", None)
        if callable(deliver_hook):
            await deliver_hook(
                reviewed_revision=parent.task.current_task,
                review_number=published_sequence,
                report_path=published_report,
                nudges=nudges,
                sender_label=f"sidecar-watchdog/{auditor.agent_name}",
            )
        return

    target_docs = SharedDocs(target_dir)
    for target_member, text in nudges.items():
        with suppress(OSError, ValueError):
            target_docs.append_message(
                sender=f"sidecar-watchdog/{auditor.agent_name}",
                scope="member",
                audience=target_member,
                message=f"[Watchdog #{published_sequence} (`{published_report}`)]\n{text}",
            )
    _ = revision


def target_pool_audit_signature(pool: ExplorationPool) -> tuple[tuple[object, ...], ...]:
    """Capture node statuses and measurement counts so Watchdog report refreshes never self-wake."""
    return tuple(
        (
            item.exploration_id,
            item.status,
            len(item.measurements),
            item.cleanup_pending,
        )
        for item in pool.list()
    )
