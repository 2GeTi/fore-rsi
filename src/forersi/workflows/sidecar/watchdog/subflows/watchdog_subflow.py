# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Auditor` + blind `Checker` loop for `SidecarWatchdogWorkflow`."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting.task_report import write_task_report
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME, KnowledgeBase
from forersi.workflow_runtimes.knowledge_trees import mirror_knowledge_tree
from forersi.workflow_runtimes.session_monitor import capture_session_snapshot
from forersi.workflow_runtimes.session_snapshots import snapshot_external_baseline_workspace
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task import Task
from forersi.workflow_runtimes.task_pool_workflow import BaseCoordinatorAgent
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint

from ..agents.auditor import AuditorAgent, WatchdogAuditDecision
from ..agents.auditor.audit_marker import (
    clear_watchdog_audit_active_marker,
    reconcile_watchdog_audit_marker,
    write_watchdog_audit_active_marker,
)
from ..agents.auditor.baseline_snapshot import (
    collect_auditor_head_reset_roots,
    detect_changed_target_mutable_files,
    rollback_orphaned_watchdog_baseline,
    rollback_uncommitted_watchdog_mutations,
)
from ..agents.auditor.baseline_store import (
    TargetMutableSnapshot,
    clear_pending_watchdog_baseline,
    normalize_rollback_path,
    resolve_watchdog_target_path,
)
from ..agents.auditor.rollback_engine import rollback_unapproved_watchdog_edits
from ..agents.auditor.tools import target_knowledge_was_modified
from ..agents.checker import CheckerAgent, InterventionCheckDecision
from ..checkpoint import load_watchdog_checkpoint

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

    from ..workflow import SidecarWatchdogWorkflow

__all__ = [
    "run_watchdog_sidecar_subflow",
]

MIN_WATCHDOG_COOLDOWN_SECONDS = 180.0
INITIAL_WAVE_WATCHDOG_SECONDS = 900.0
WAVE_ONE_WATCHDOG_SECONDS = 1200.0
IDLE_SLOT_STARVATION_SECONDS = 1200.0


async def run_watchdog_sidecar_subflow(
    workflow: SidecarWatchdogWorkflow,
    workspace_id: str,
) -> None:
    """Drive zero-idle-token wakeups, 5-step `Auditor` reviews, and blind-checked interventions.

    Oversight loop:
        `wait_for_next_watchdog_trigger` (zero LLM tokens on zero-change ticks)
            --> `auditor.run_audit_turn` (Step 1 contract/evidence -> Step 2 SOTA/ceiling -> Step 3 dynamics
                                          -> [Step 4 excavation] -> Step 5 action)
            --> `execute_watchdog_decision`:
                  +-- `action='observe'`   --> publish `<target>/watchdog/` report + deliver `nudges` / `requested_directions`
                  +-- `action='intervene'` --> blind `Checker.review_intervention`:
                                                 +-- `approved=True`  --> `apply_verified_intervention`
                                                 +-- `approved=False` --> immediate `Auditor` rework
    """
    transient_failures = 0
    immediate_reasons: tuple[str, ...] = ()
    last_review_monotonic: float | None = None
    last_audited_signature = prepare_watchdog_subflow_startup(workflow)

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
        elif workflow.checkpoint.pending_wake_reasons:
            wake_reasons = tuple(dict.fromkeys(workflow.checkpoint.pending_wake_reasons))
            workflow.checkpoint.pending_wake_reasons.clear()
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
        mark_parent_watchdog_audit_started(parent)
        write_watchdog_audit_active_marker(
            target_dir,
            sidecar_session_dir=workflow.session_directory,
        )
        cycle_completed = False
        active_auditor: AuditorAgent | None = None
        try:
            auditor = await workflow.ensure_auditor_member(workspace_id)
            active_auditor = auditor
            decision, draft_report_path, target_context = await auditor.run_audit_turn(
                revision,
                target_session_dir=target_dir,
                wake_reasons=wake_reasons,
                target_snapshot=target_snapshot,
                feedback=feedback,
            )
            transient_failures = 0
            immediate_reasons = await execute_watchdog_decision(
                workflow,
                revision=workflow.task.current_task or revision,
                auditor=auditor,
                target_dir=target_dir,
                draft_report_path=draft_report_path,
                decision=decision,
                target_context=target_context,
                workspace_id=workspace_id,
            )
            workflow.checkpoint.review_number = max(
                workflow.checkpoint.review_number,
                auditor.review_number,
            )
            workflow.checkpoint.pending_cycle_state.clear()
            if immediate_reasons:
                # Blind `Checker` bounced the intervention: persist rework trigger durably without
                # applying the rejected decision's wakeup schedule or marking the audit settled.
                for reason in immediate_reasons:
                    if reason not in workflow.checkpoint.pending_wake_reasons:
                        workflow.checkpoint.pending_wake_reasons.append(reason)
                workflow.save_checkpoint()
                cycle_completed = True
            else:
                if decision.next_review_after_seconds is not None:
                    workflow.checkpoint.next_review_after_seconds = (
                        decision.next_review_after_seconds
                    )
                workflow.checkpoint.wake_after_settled_nodes = decision.wake_after_settled_nodes
                workflow.save_checkpoint()
                cycle_completed = True
                last_review_monotonic = monotonic()
                if parent is not None:
                    last_audited_signature = record_parent_watchdog_audit_completed(
                        parent, decision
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
            finalize_watchdog_cycle_cleanup(
                workflow,
                target_dir=target_dir,
                active_auditor=active_auditor,
                cycle_completed=cycle_completed,
                feedback=feedback,
                wake_reasons=wake_reasons,
                parent=parent,
            )

        workflow.save_checkpoint()
        workflow.request_report_refresh()


async def execute_watchdog_decision(
    workflow: SidecarWatchdogWorkflow,
    *,
    revision: TaskRevision,
    auditor: AuditorAgent,
    target_dir: Path,
    draft_report_path: Path,
    decision: WatchdogAuditDecision,
    target_context: dict[str, object],
    workspace_id: str,
) -> tuple[str, ...]:
    """Commit a direct `'observe'` pulse or run blind `Checker` verification on `'intervene'`.

    Settlement flow:
        `decision.action`:
          +-- `observe` ----> publish report + deliver nudges/directions without waking `Checker`
          +-- `intervene` --> blind `Checker` audit -> apply verified interventions or bounce `Auditor` rework
    """
    if decision.action == "observe":
        auditor.clear_turn_mutable_snapshot()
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

    # High-impact `action == "intervene"` (including direct file modifications) MUST pass blind `Checker`.
    target_knowledge_base_dir = (target_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
    try:
        checker, verdict = await workflow.run_resilient_checker_turn(
            workspace_id,
            lambda active_checker: active_checker.review_intervention(
                revision=revision,
                target_session_dir=target_dir,
                draft_report_path=draft_report_path,
                decision=decision,
                target_knowledge_base_dir=target_knowledge_base_dir,
                target_context=target_context,
            ),
            retry_delay_seconds=15.0,
        )
    except BaseException:
        if decision.modified_paths:
            attributed_changes = detect_changed_target_mutable_files(
                auditor.pre_turn_mutable_snapshot,
                target_dir,
                workflow=workflow,
                auditor=auditor,
            )
            allowed_head_reset_roots = collect_auditor_head_reset_roots(
                auditor.pre_turn_mutable_snapshot,
                target_dir,
                workflow=workflow,
                auditor=auditor,
            )
            baseline_snapshot = auditor.pre_turn_mutable_snapshot
            rolled_back = rollback_unapproved_watchdog_edits(
                baseline_snapshot,
                (*attributed_changes, *decision.modified_paths),
                target_dir,
                allowed_concurrent_paths=attributed_changes,
                allowed_head_reset_roots=allowed_head_reset_roots,
            )
            unreverted = find_unreverted_modified_paths(
                decision.modified_paths,
                rolled_back,
                target_dir=target_dir,
                baseline_snapshot=baseline_snapshot,
            )
            clear_pending_watchdog_baseline(workflow.session_directory)
            auditor.clear_turn_mutable_snapshot()
            if rolled_back or unreverted:
                notice_parts: list[str] = [
                    f"Blind Checker verification for review #{auditor.review_number} was interrupted."
                ]
                if rolled_back:
                    notice_parts.append(
                        f"Auto-rolled back uncommitted snapshotted edits ({rolled_back}); "
                        "re-apply verified repairs in Step 5 if still needed."
                    )
                if unreverted:
                    notice_parts.append(
                        "Un-reverted declared paths outside automatic rollback coverage remain on disk "
                        f"({unreverted}): manually revert them before submitting `action='observe'`, "
                        "or repair and re-submit them under `action='intervene'`."
                    )
                notice = " ".join(notice_parts)
                workflow.checkpoint.pending_feedback = (
                    "\n\n".join(
                        part for part in (notice, workflow.checkpoint.pending_feedback) if part
                    )
                    or None
                )
                workflow.save_checkpoint()
        raise
    assert isinstance(verdict, InterventionCheckDecision)
    if not verdict.approved:
        attributed_changes = detect_changed_target_mutable_files(
            auditor.pre_turn_mutable_snapshot,
            target_dir,
            workflow=workflow,
            auditor=auditor,
        )
        allowed_head_reset_roots = collect_auditor_head_reset_roots(
            auditor.pre_turn_mutable_snapshot,
            target_dir,
            workflow=workflow,
            auditor=auditor,
        )
        baseline_snapshot = auditor.pre_turn_mutable_snapshot
        rolled_back = rollback_unapproved_watchdog_edits(
            baseline_snapshot,
            (*attributed_changes, *decision.modified_paths),
            target_dir,
            allowed_concurrent_paths=attributed_changes,
            allowed_head_reset_roots=allowed_head_reset_roots,
        )
        unreverted = find_unreverted_modified_paths(
            decision.modified_paths,
            rolled_back,
            target_dir=target_dir,
            baseline_snapshot=baseline_snapshot,
        )
        clear_pending_watchdog_baseline(workflow.session_directory)
        auditor.clear_turn_mutable_snapshot()
        modified_hint = (
            f" (rolled back unapproved edits on disk: {rolled_back})" if rolled_back else ""
        )
        unreverted_block = (
            f"\nUn-reverted declared paths outside automatic rollback coverage remain on disk ({unreverted}): "
            "manually revert them before submitting `action='observe'`, or repair and re-submit them "
            "under `action='intervene'`."
            if unreverted
            else ""
        )
        workflow.checkpoint.pending_feedback = (
            f"Checker rejected intervention review #{auditor.review_number}{modified_hint}:\n"
            f"{verdict.summary}{unreverted_block}\n"
            "Verify against primary evidence and re-apply corrected repairs in Step 5 or submit "
            "`action='observe'`."
        )
        return ("checker_rework_intervention",)

    auditor.clear_turn_mutable_snapshot()
    await apply_verified_intervention(
        workflow,
        revision=revision,
        auditor=auditor,
        checker=checker,
        verdict=verdict,
        target_dir=target_dir,
        draft_report_path=draft_report_path,
        decision=decision,
        target_knowledge_base_dir=target_knowledge_base_dir,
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
    target_knowledge_base_dir: Path,
) -> None:
    """Atomically finalize a `Checker`-approved intervention onto `<target_session>` and `attached_parent`."""
    published_report, published_sequence = publish_target_watchdog_report(
        target_dir=target_dir,
        auditor_name=auditor.agent_name,
        review_number=auditor.review_number,
        draft_report_path=draft_report_path,
        checker_note=f"\n\n---\nVerified by `{checker.agent_name}`: {verdict.summary}\n",
    )

    knowledge_base_modified = target_knowledge_was_modified(
        decision.modified_paths,
        target_knowledge_base_dir,
    )
    if (
        knowledge_base_modified
        and target_knowledge_base_dir.is_dir()
        and any(target_knowledge_base_dir.iterdir())
        and workflow.session_directory.resolve() != target_dir.resolve()
    ):
        with suppress(OSError, ValueError):
            mirror_knowledge_tree(
                target_knowledge_base_dir,
                workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME,
            )

    target_report_dirty = bool(knowledge_base_modified or decision.modified_paths)
    parent = workflow.attached_parent
    if parent is not None:
        target_pool = parent.exploration_pool
    elif (target_dir / "explorations" / "lineage.sqlite3").is_file():
        target_pool = ExplorationPool(target_dir)
    else:
        target_pool = None

    if target_pool is not None and decision.modified_paths:
        refresh_external_baseline_snapshot_if_modified(
            target_dir,
            target_pool,
            decision.modified_paths,
        )

    if target_pool is not None:
        demoted_broadcast_ids: set[str] = set()
        for demotion in decision.demote_mature_nodes:
            if target_pool.demote_mature_item(demotion.exploration_item_id, demotion.reason):
                target_report_dirty = True
                demoted_broadcast_ids.add(demotion.exploration_item_id)
                if parent is not None:
                    demote_hook = getattr(parent, "broadcast_demoted_node_notice", None)
                    if callable(demote_hook):
                        demote_hook(
                            demotion.exploration_item_id,
                            demotion.reason,
                            cause="watchdog_demotion",
                        )

        for invalidation in decision.invalidate_measurements:
            prior_status: str | None = None
            with suppress(FileNotFoundError, KeyError):
                prior_status = target_pool.get(invalidation.exploration_item_id).status
            affected = target_pool.invalidate_measurements(
                invalidation.exploration_item_id,
                invalidation.reason,
                conditions=invalidation.conditions,
            )
            if affected:
                target_report_dirty = True
            if (
                affected
                and parent is not None
                and invalidation.exploration_item_id not in demoted_broadcast_ids
            ):
                after_status = target_pool.get(invalidation.exploration_item_id).status
                if prior_status == "mature" and after_status == "retired":
                    demote_hook = getattr(parent, "broadcast_demoted_node_notice", None)
                    if callable(demote_hook):
                        demote_hook(invalidation.exploration_item_id, invalidation.reason)

        if decision.modified_paths:
            reconciled_ids = reconcile_verified_workspace_fingerprints(
                target_pool,
                target_dir=target_dir,
                modified_paths=decision.modified_paths,
                excluded_ids=demoted_broadcast_ids
                | {spec.exploration_item_id for spec in decision.invalidate_measurements},
            )
            if reconciled_ids:
                target_report_dirty = True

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
    elif target_report_dirty and target_pool is not None:
        await asyncio.to_thread(refresh_standalone_target_report, target_dir, target_pool)

    await deliver_nudges_to_target(
        workflow,
        auditor=auditor,
        revision=revision,
        target_dir=target_dir,
        published_report=published_report,
        published_sequence=published_sequence,
        nudges=decision.nudges,
    )


async def wait_for_next_watchdog_trigger(
    workflow: SidecarWatchdogWorkflow,
    *,
    target_dir: Path,
    last_review_monotonic: float | None,
    last_audited_signature: tuple[tuple[object, ...], ...] | None = None,
) -> tuple[str, ...]:
    """Sleep at zero idle LLM tokens until an attached parent event, settled-node target, or active delta fires."""
    parent = workflow.attached_parent
    if workflow.shutting_down or workflow.task.should_stop:
        return ()
    if parent is not None and (parent.shutting_down or parent.task.should_stop):
        return ()
    if workflow.checkpoint.pending_wake_reasons:
        return tuple(dict.fromkeys(workflow.checkpoint.pending_wake_reasons))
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

        base_interval, scheduled_wait = compute_companion_watchdog_wait_seconds(
            workflow,
            parent=parent,
            last_review_monotonic=last_review_monotonic,
        )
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
        waitables = [
            asyncio.sleep(sleep_seconds),
            parent.stop_requested.wait(),
            parent.task.wait_for_stop(),
            workflow.operator_interrupt.wait(),
            workflow.stop_requested.wait(),
            parent.task.changed.wait(),
            parent.agent_scheduler.quota_changed.wait(),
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
        if target_pool_audit_signature(parent.exploration_pool) != baseline_signature:
            return (f"scheduled_interval_{int(scheduled_wait)}s",)

        stall_reason = check_companion_watchdog_stall_wakeup(
            parent,
            base_interval=base_interval,
            fallback_started_at=fallback_started_at,
            fallback_base_elapsed=fallback_base_elapsed,
        )
        if stall_reason is not None:
            return (stall_reason,)

    return ()


def prepare_watchdog_subflow_startup(
    workflow: SidecarWatchdogWorkflow,
) -> tuple[tuple[object, ...], ...] | None:
    """Roll back crash-orphaned edits on startup and capture the initial parent pool signature."""
    initial_parent = workflow.attached_parent
    startup_target = workflow.resolve_target_session_dir()
    if startup_target is not None:
        orphan_rolled_back = rollback_orphaned_watchdog_baseline(
            workflow.session_directory,
            startup_target,
            workflow=workflow,
        )
        audit_live, marker_sidecar_dir = reconcile_watchdog_audit_marker(startup_target)
        if not audit_live or marker_sidecar_dir == workflow.session_directory.resolve():
            clear_watchdog_audit_active_marker(startup_target)
        if orphan_rolled_back:
            persisted_feedback = load_watchdog_checkpoint(
                workflow.session_directory
            ).pending_feedback
            if persisted_feedback:
                workflow.checkpoint.pending_feedback = persisted_feedback
    if initial_parent is None:
        return None
    if getattr(initial_parent, "watchdog_resume_interrupted_audit", False) or getattr(
        initial_parent, "watchdog_audit_in_progress", False
    ):
        if hasattr(initial_parent, "watchdog_resume_interrupted_audit"):
            initial_parent.__dict__["watchdog_resume_interrupted_audit"] = False
        request_review_hook = getattr(initial_parent, "request_watchdog_review", None)
        if callable(request_review_hook):
            request_review_hook("resuming interrupted watchdog review")
        initial_parent.save_checkpoint()
    if getattr(initial_parent, "watchdog_last_review_elapsed_seconds", None) is None:
        initial_parent.__dict__["watchdog_last_review_elapsed_seconds"] = (
            initial_parent.task.elapsed_seconds
        )
        initial_parent.save_checkpoint()
    return target_pool_audit_signature(initial_parent.exploration_pool)


def mark_parent_watchdog_audit_started(parent: TaskPoolWorkflow | None) -> None:
    """Clear pending parent wakeup counters and mark `watchdog_audit_in_progress=True`."""
    if parent is None:
        return
    if hasattr(parent, "watchdog_next_interval_seconds"):
        parent.__dict__["watchdog_next_interval_seconds"] = None
    if hasattr(parent, "watchdog_wake_settled_target"):
        parent.__dict__["watchdog_wake_settled_target"] = None
    exploration_subflow = getattr(parent, "exploration", None)
    if exploration_subflow is not None and hasattr(exploration_subflow, "settled_since_watchdog"):
        exploration_subflow.settled_since_watchdog = 0
    if hasattr(parent, "watchdog_resume_interrupted_audit"):
        parent.__dict__["watchdog_resume_interrupted_audit"] = False
    if hasattr(parent, "watchdog_audit_in_progress"):
        parent.__dict__["watchdog_audit_in_progress"] = True
    save_hook = getattr(parent, "save_checkpoint", None)
    if callable(save_hook):
        save_hook()


def record_parent_watchdog_audit_completed(
    parent: TaskPoolWorkflow,
    decision: WatchdogAuditDecision,
) -> tuple[tuple[object, ...], ...]:
    """Update parent Watchdog audit timestamps and wakeup overrides after a settled cycle."""
    last_audited_signature = target_pool_audit_signature(parent.exploration_pool)
    if hasattr(parent, "watchdog_foundation_audited"):
        parent.__dict__["watchdog_foundation_audited"] = True
    if hasattr(parent, "watchdog_last_review_elapsed_seconds"):
        parent.__dict__["watchdog_last_review_elapsed_seconds"] = parent.task.elapsed_seconds
    configure_wakeup = getattr(parent, "configure_watchdog_wakeup", None)
    if callable(configure_wakeup):
        configure_wakeup(
            next_review_after_seconds=decision.next_review_after_seconds,
            wake_after_settled_nodes=decision.wake_after_settled_nodes,
        )
    return last_audited_signature


def finalize_watchdog_cycle_cleanup(
    workflow: SidecarWatchdogWorkflow,
    *,
    target_dir: Path,
    active_auditor: AuditorAgent | None,
    cycle_completed: bool,
    feedback: str | None,
    wake_reasons: tuple[str, ...] = (),
    parent: TaskPoolWorkflow | None,
) -> None:
    """Roll back uncommitted edits after an interrupted cycle and release owned audit markers."""
    if not cycle_completed:
        rolled_back = rollback_uncommitted_watchdog_mutations(
            workflow,
            target_dir,
            auditor=active_auditor,
        )
        review_label = (
            active_auditor.review_number
            if active_auditor is not None
            else workflow.checkpoint.review_number + 1
        )
        rollback_notice = (
            f"Previous Watchdog review #{review_label} was interrupted before settlement "
            f"and its uncommitted disk edits were rolled back ({rolled_back}); re-apply "
            "verified repairs in Step 5 if still needed."
            if rolled_back
            else None
        )
        if feedback or rollback_notice:
            workflow.checkpoint.pending_feedback = (
                "\n\n".join(
                    part
                    for part in (
                        feedback,
                        rollback_notice,
                        workflow.checkpoint.pending_feedback,
                    )
                    if part
                )
                or None
            )
        preserved_reasons = wake_reasons or ("resuming interrupted watchdog review",)
        for reason in preserved_reasons:
            if reason not in workflow.checkpoint.pending_wake_reasons:
                workflow.checkpoint.pending_wake_reasons.append(reason)
        workflow.save_checkpoint()
    audit_live, marker_sidecar_dir = reconcile_watchdog_audit_marker(target_dir)
    if not audit_live or marker_sidecar_dir == workflow.session_directory.resolve():
        clear_watchdog_audit_active_marker(target_dir)
    if parent is not None:
        if hasattr(parent, "watchdog_resume_interrupted_audit"):
            parent.__dict__["watchdog_resume_interrupted_audit"] = not cycle_completed
        if hasattr(parent, "watchdog_audit_in_progress"):
            parent.__dict__["watchdog_audit_in_progress"] = False
        save_hook = getattr(parent, "save_checkpoint", None)
        if callable(save_hook):
            save_hook()


def compute_companion_watchdog_wait_seconds(
    workflow: SidecarWatchdogWorkflow,
    *,
    parent: TaskPoolWorkflow,
    last_review_monotonic: float | None,
) -> tuple[float, float]:
    """Compute `(base_interval, scheduled_wait)` for the next companion Watchdog tick."""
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
    return base_interval, scheduled_wait


def check_companion_watchdog_stall_wakeup(
    parent: TaskPoolWorkflow,
    *,
    base_interval: float,
    fallback_started_at: float,
    fallback_base_elapsed: float,
) -> str | None:
    """Return a stall wakeup reason when active workers or leased units make zero pool progress."""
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
            "Execution slots remained idle while active Explorers ran with zero exploration-pool state changes: "
            "inspect live worker transcripts to verify whether Explorers are making genuine deep "
            "algorithmic/mathematical progress (protect deep work without rushing) or stalled on "
            "environment friction, missing sub-objective coverage, or duplicate collisions."
        )
    if (has_leased_units or has_running_workers) and elapsed_since_actual_review >= stall_horizon:
        return (
            "Long stall horizon elapsed while workers or leased experiments remained active "
            "with zero exploration-pool state changes: inspect live worker transcripts and "
            "host processes for silent script hangs or stalls."
        )
    return None


def deliver_requested_directions_to_target(
    workflow: SidecarWatchdogWorkflow,
    requested_directions: list[str],
) -> None:
    """Prioritize fresh Watchdog Brain `requested_directions` at the front of `attached_parent.exploration`."""
    if not requested_directions:
        return
    parent = workflow.attached_parent
    if parent is None:
        return
    exploration_subflow = getattr(parent, "exploration", None)
    if exploration_subflow is None:
        return
    for direction in reversed(requested_directions):
        if direction in exploration_subflow.requested_directions:
            exploration_subflow.requested_directions.remove(direction)
        exploration_subflow.requested_directions.appendleft(direction)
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
    for raw_member, text in nudges.items():
        target_member = raw_member.strip().strip("'\"`").strip()
        if not target_member or not text.strip():
            continue
        with suppress(OSError, ValueError):
            target_docs.append_message(
                sender=f"sidecar-watchdog/{auditor.agent_name}",
                scope="member",
                audience=target_member,
                message=f"[Watchdog #{published_sequence} (`{published_report}`)]\n{text}",
            )
    _ = revision


def reconcile_verified_workspace_fingerprints(
    target_pool: ExplorationPool,
    *,
    modified_paths: list[str],
    excluded_ids: set[str],
    target_dir: Path | None = None,
) -> list[str]:
    """Refresh stored deliverable fingerprints on un-invalidated nodes repaired by `Checker`-approved edits."""
    effective_target = target_dir if target_dir is not None else target_pool.workspace
    resolved_modified = [
        resolve_watchdog_target_path(raw_path, target_dir=effective_target)
        for raw_path in modified_paths
        if raw_path.strip()
    ]
    if not resolved_modified:
        return []
    reconciled: list[str] = []
    for item in target_pool.list():
        item_id = item.exploration_id
        if not item_id or item_id in excluded_ids or not item.code_workspace_path:
            continue
        if not item.submitted_workspace_fingerprint and not item.verified_workspace_fingerprint:
            continue
        workspace_path = Path(item.code_workspace_path).expanduser().resolve()
        if not workspace_path.is_dir():
            continue
        if not any(
            modified == workspace_path or modified.is_relative_to(workspace_path)
            for modified in resolved_modified
        ):
            continue
        new_fingerprint = compute_workspace_fingerprint(workspace_path)
        if not new_fingerprint:
            continue
        updates: dict[str, object] = {}
        if (
            item.submitted_workspace_fingerprint
            and item.submitted_workspace_fingerprint != new_fingerprint
        ):
            updates["submitted_workspace_fingerprint"] = new_fingerprint
        if (
            item.verified_workspace_fingerprint
            and item.verified_workspace_fingerprint != new_fingerprint
        ):
            updates["verified_workspace_fingerprint"] = new_fingerprint
        if updates:
            target_pool.update(item_id, changes=updates)
            reconciled.append(item_id)
    return reconciled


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


def refresh_external_baseline_snapshot_if_modified(
    target_dir: Path,
    target_pool: ExplorationPool,
    modified_paths: Sequence[str],
) -> None:
    """Refresh `workspaces/0-portable` when approved Watchdog edits modify an external `#0` checkout."""
    resolved_target = target_dir.expanduser().resolve()
    try:
        baseline_item = target_pool.get("0")
    except (FileNotFoundError, KeyError, ValueError):
        return
    if not baseline_item.code_workspace_path:
        return
    baseline_workspace = Path(baseline_item.code_workspace_path).expanduser().resolve()
    if not baseline_workspace.is_dir() or baseline_workspace.is_relative_to(resolved_target):
        return
    for raw_path in modified_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved_candidate = resolve_watchdog_target_path(cleaned, target_dir=resolved_target)
        if resolved_candidate == baseline_workspace or resolved_candidate.is_relative_to(
            baseline_workspace
        ):
            with suppress(OSError):
                snapshot_external_baseline_workspace(resolved_target, force=True)
            return


def find_unreverted_modified_paths(
    declared_modified_paths: Sequence[str],
    rolled_back_paths: Sequence[str],
    *,
    target_dir: Path,
    baseline_snapshot: TargetMutableSnapshot | None = None,
) -> list[str]:
    """Return declared `modified_paths` not covered by `rolled_back_paths` (e.g., external files)."""
    resolved_target = target_dir.expanduser().resolve()
    rolled_resolved = [
        normalize_rollback_path(Path(raw_rolled))
        for raw_rolled in rolled_back_paths
        if raw_rolled and raw_rolled.strip()
    ]
    snapshotted_digests = baseline_snapshot.digests if baseline_snapshot is not None else {}
    unreverted: list[str] = []
    seen: set[str] = set()
    for raw_declared in declared_modified_paths:
        cleaned = raw_declared.strip()
        if not cleaned:
            continue
        declared_path = resolve_watchdog_target_path(cleaned, target_dir=resolved_target)
        covered = any(
            declared_path == rolled
            or declared_path.is_relative_to(rolled)
            or rolled.is_relative_to(declared_path)
            for rolled in rolled_resolved
        )
        if covered:
            continue
        declared_text = str(declared_path)
        if (
            declared_path.is_relative_to(resolved_target)
            and not declared_path.exists()
            and not declared_path.is_symlink()
            and declared_text not in snapshotted_digests
        ):
            continue
        if declared_text not in seen:
            seen.add(declared_text)
            unreverted.append(declared_text)
    return unreverted


def refresh_standalone_target_report(target_dir: Path, target_pool: ExplorationPool) -> None:
    """Regenerate `<target_dir>/report.md` and `frontier_brief.md` after standalone interventions."""
    target_task = Task(target_dir, auto_start_clock=False)
    current_revision = target_task.current_task
    goal = (
        current_revision.task_submission.goal
        if current_revision is not None
        else f"Session {target_dir.name}"
    )
    outcome = target_task.stop_reason
    with suppress(OSError, RuntimeError, ValueError):
        write_task_report(
            target_pool,
            goal,
            outcome=outcome,
            knowledge_base=KnowledgeBase(target_dir),
        )
