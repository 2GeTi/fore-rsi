# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Reactive zero-idle-token `Supervisor` + lazy `Checker` subflow for `RsiDefaultWorkflow`."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.checker_challenge import format_challenge_injection
from forersi.workflow_runtimes.session_monitor import SessionSnapshot
from forersi.workflow_runtimes.task_pool_workflow import append_decision_ledger_entry
from forersi.workflow_runtimes.workspace_patches import (
    archive_retired_workspace,
    reclaim_retired_workspaces,
)

from ..agents.checker import CheckerAgent
from ..agents.checker.tools import WorkflowCheckDecision
from ..agents.supervisor import SupervisionTurnDecision, SupervisorAgent
from ..agents.supervisor.tools import (
    EvidenceAndDynamicsReview,
    reset_candidate_overlay_to_parent,
    resolve_parent_workspace_path,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import RsiDefaultWorkflow

__all__ = [
    "advance_stagnant_observe_state",
    "evaluate_rsi_stage_machine",
    "execute_supervision_decision",
    "resolve_rsi_finish_candidate_id",
    "resolve_supervision_wait_bounds",
    "run_resilient_checker_audit",
    "run_supervision_subflow",
    "settlement_reserve_seconds",
]


async def run_supervision_subflow(workflow: RsiDefaultWorkflow, workspace_id: str) -> bool:
    """Drive reactive 2-step `Supervisor` turns, lazy blind `Checker` reviews, and zero-token inner waits.

    Flow: `supervisor.run_supervision_turn` (Step 1 inspect -> [pre-edit challenge] -> Step 2 decide)
      --> `execute_supervision_decision` (`observe` | `retire` | 2-pass `Checker` `promote` / `finish`)
      +-- `premise_or_bloat`: archive patch, reset branch/switch, and rotate `Supervisor` conversation.
    """
    wake_reasons: tuple[str, ...] = (
        ("session_resumed",) if workflow.resume else ("initial_bootstrap",)
    )
    transient_failures = 0
    pre_deadline_woken = False
    consecutive_stagnant_observes = 0
    last_observe_session: str | None = None
    last_observe_settled_items: int | None = None
    last_observe_mature_items: int | None = None
    last_observe_stage_progress: tuple[int, int] | None = None
    last_observe_in_flight: tuple[int, int, int] | None = None
    early_event_exemptions = 0
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break

        time_budget = revision.task_submission.constraints.time_budget
        if (
            not pre_deadline_woken
            and time_budget is not None
            and time_budget > 0
            and (float(time_budget) - workflow.task.elapsed_seconds)
            <= settlement_reserve_seconds(float(time_budget)) * 1.05
        ):
            pre_deadline_woken = True
            if "initial_bootstrap" not in wake_reasons:
                wake_reasons = tuple(
                    dict.fromkeys((*wake_reasons, "approaching_outer_time_budget"))
                )

        supervisor = await workflow.ensure_supervisor_member(workspace_id)
        workflow.sync_inner_session_candidate_bindings()
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        queued_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued_reasons:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued_reasons)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()
        cycle_completed = False

        async def run_pre_edit_design_challenge(
            review: EvidenceAndDynamicsReview,
            plan_artifact_path: Path,
            *,
            current_supervisor=supervisor,
            current_revision=revision,
        ) -> str | None:
            _ = review
            transcripts = tuple(current_supervisor.agent_runtime.conversation_files())

            async def invoke_design_challenge(checker_agent: CheckerAgent):
                with checker_agent.share_pre_binding_active_work(
                    current_supervisor,
                    bound_candidate_id=current_supervisor.active_candidate_id,
                ):
                    return await checker_agent.challenge_design(
                        current_revision,
                        target_member=current_supervisor.get_full_name(),
                        trigger_reason=(
                            "Pre-edit RSI workflow design check before modifying candidate files"
                        ),
                        transcript_paths=transcripts,
                        artifact_paths=(plan_artifact_path,),
                    )

            active_checker, challenge = await workflow.run_resilient_checker_turn(
                workspace_id,
                invoke_design_challenge,
                retry_delay_seconds=20.0,
            )
            return format_challenge_injection(
                challenge,
                challenger_label=active_checker.agent_name,
            )

        try:
            decision = await supervisor.run_supervision_turn(
                revision,
                wake_reasons=wake_reasons,
                inner_snapshot=inner_snapshot,
                feedback=feedback,
                pre_edit_challenge=run_pre_edit_design_challenge,
            )
            transient_failures = 0
            workflow.checkpoint.supervisor_review_number = supervisor.review_number
            workflow.checkpoint.next_check_after_seconds = decision.next_check_after_seconds
            workflow.checkpoint.wake_after_inner_events = decision.wake_after_inner_events
            if decision.active_inner_session:
                workflow.register_managed_inner_session(
                    decision.active_inner_session, make_active=True
                )
            workflow.sync_inner_session_candidate_bindings()
            workflow.save_checkpoint()
            workflow.request_report_refresh()

            latest_revision = workflow.task.current_task or revision
            finished, immediate_reasons = await execute_supervision_decision(
                workflow,
                latest_revision,
                decision,
                workspace_id=workspace_id,
                supervisor=supervisor,
            )
            cycle_completed = True
            workflow.save_checkpoint()
            post_snapshot = workflow.inner_monitor.snapshot(
                workflow.checkpoint.active_inner_session
            )
            evolved_this_turn = bool(getattr(supervisor, "last_turn_evolved", False))
            prev_session = last_observe_session
            prev_settled = last_observe_settled_items
            prev_mature = last_observe_mature_items
            prev_stage_progress = last_observe_stage_progress
            active_inner_session = workflow.checkpoint.active_inner_session
            (
                consecutive_stagnant_observes,
                last_observe_session,
                last_observe_settled_items,
                last_observe_mature_items,
            ) = advance_stagnant_observe_state(
                action=decision.action,
                evolved_this_turn=evolved_this_turn,
                active_inner_session=active_inner_session,
                post_snapshot=post_snapshot,
                consecutive_stagnant_observes=consecutive_stagnant_observes,
                last_observe_session=last_observe_session,
                last_observe_settled_items=last_observe_settled_items,
                last_observe_mature_items=last_observe_mature_items,
                wake_reasons=wake_reasons,
                last_observe_stage_progress=last_observe_stage_progress,
                last_observe_in_flight=last_observe_in_flight,
                allow_early_event_exemption=(early_event_exemptions < 1),
            )
            scheduled_window_wakeup = not wake_reasons or any(
                reason == "scheduled_check_window" or reason.endswith("scheduled_check_window")
                for reason in wake_reasons
            )
            session_changed = active_inner_session != prev_session
            initial_baseline_anchor = prev_settled is None or prev_mature is None
            progressed_this_turn = (
                not session_changed
                and post_snapshot is not None
                and post_snapshot.baseline_settled
                and (
                    (prev_settled is not None and post_snapshot.settled_items > prev_settled)
                    or (prev_mature is not None and post_snapshot.mature_items > prev_mature)
                    or (
                        prev_stage_progress is not None
                        and (
                            post_snapshot.stage_evaluations_count > prev_stage_progress[0]
                            or post_snapshot.completed_stages_count > prev_stage_progress[1]
                        )
                    )
                )
            )
            if (
                session_changed
                or initial_baseline_anchor
                or decision.action != "observe"
                or evolved_this_turn
                or post_snapshot is None
                or not post_snapshot.baseline_settled
                or progressed_this_turn
            ):
                last_observe_in_flight = None
                early_event_exemptions = 0
            elif scheduled_window_wakeup:
                last_observe_in_flight = (
                    post_snapshot.experimenting_items,
                    post_snapshot.queued_items,
                    post_snapshot.failed_attempts,
                )
                early_event_exemptions = 0
            else:
                early_event_exemptions += 1
            last_observe_stage_progress = (
                (
                    post_snapshot.stage_evaluations_count,
                    post_snapshot.completed_stages_count,
                )
                if post_snapshot is not None and post_snapshot.baseline_settled
                else None
            )
            post_settled = post_snapshot.settled_items if post_snapshot is not None else 0
            post_mature = post_snapshot.mature_items if post_snapshot is not None else 0

            stagnant_triggered = consecutive_stagnant_observes >= 2
            if not finished and (decision.action == "retire_candidate" or stagnant_triggered):
                challenge_reason = (
                    f"Post-retirement premise check after retiring candidate #{decision.candidate_id}"
                    if decision.action == "retire_candidate"
                    else (
                        "Two consecutive stagnant observe cycles without inner frontier progress "
                        f"(settled_items={post_settled}, mature_items={post_mature})"
                    )
                )
                challenge_artifacts: list[Path] = []
                if decision.action == "retire_candidate" and decision.candidate_id:
                    with suppress(FileNotFoundError):
                        retired_item = workflow.exploration_pool.get(decision.candidate_id)
                        item_dir = workflow.exploration_pool.item_directory(
                            decision.candidate_id, retired_item.name
                        )
                        for rel_file in (retired_item.exploration_record_path, "workspace.patch"):
                            candidate_artifact = item_dir / rel_file
                            if candidate_artifact.is_file():
                                challenge_artifacts.append(candidate_artifact)
                state_card_file = (
                    workflow.session_directory
                    / workflow.config.RUNTIME_DIR_NAME
                    / workflow.config.WORKFLOW_RUNTIME_DIR_NAME
                    / "cycle_state_card.md"
                )
                if state_card_file.is_file():
                    challenge_artifacts.append(state_card_file)
                if stagnant_triggered:
                    # Reset unconditionally so a 0-question Checker approval does not re-trigger
                    # on every subsequent observe cycle.
                    consecutive_stagnant_observes = 0
                    last_observe_in_flight = None
                    early_event_exemptions = 0
                challenge_note: str | None = None
                try:
                    challenge_note = await maybe_run_rsi_lifecycle_challenge(
                        workflow,
                        latest_revision,
                        supervisor=supervisor,
                        workspace_id=workspace_id,
                        trigger_reason=challenge_reason,
                        artifact_paths=tuple(challenge_artifacts),
                    )
                except (AgentTransientTurnError, AgentQuotaExhaustedError) as challenge_error:
                    logger.warning(
                        "Skipping optional post-settlement RSI lifecycle challenge after {}: {}",
                        type(challenge_error).__name__,
                        challenge_error,
                    )
                if challenge_note:
                    existing_feedback = str(
                        getattr(workflow.checkpoint, "pending_feedback", "") or ""
                    ).strip()
                    workflow.checkpoint.pending_feedback = (
                        f"{existing_feedback}\n\n{challenge_note}"
                        if existing_feedback
                        else challenge_note
                    )
        except AgentTransientTurnError as transient_error:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Supervisor turn interrupted by transient error (recovery {}/{}); retrying in 30s on existing session: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(30.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else SupervisorAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(exhausted_role,)
            ):
                wake_reasons = ("quota_failover_retry",)
                continue
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            return False
        finally:
            if not cycle_completed and feedback:
                workflow.checkpoint.pending_feedback = (
                    "\n\n".join(
                        part for part in (feedback, workflow.checkpoint.pending_feedback) if part
                    )
                    or None
                )
                workflow.save_checkpoint()

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return True
        await workflow.rotate_lead_if_needed(supervisor, next_reasons=immediate_reasons)
        if immediate_reasons:
            wake_reasons = immediate_reasons
            continue
        if workflow.operator_interrupt.is_set() or workflow.checkpoint.pending_wake_reasons:
            wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or ("operator_steering",)
            workflow.checkpoint.pending_wake_reasons.clear()
            continue

        timeout_seconds, min_routine_seconds = resolve_supervision_wait_bounds(
            workflow,
            latest_revision,
            requested_seconds=decision.next_check_after_seconds,
            pre_deadline_woken=pre_deadline_woken,
        )
        _, next_reasons = await workflow.inner_monitor.wait_for_wakeup(
            workflow.checkpoint.active_inner_session,
            extra_session_refs=tuple(workflow.checkpoint.managed_inner_sessions),
            timeout_seconds=timeout_seconds,
            wake_after_events=decision.wake_after_inner_events,
            min_routine_interval_seconds=min_routine_seconds,
            interrupt_event=workflow.operator_interrupt,
            on_poll=workflow.refresh_combined_budget_usage,
        )
        extra_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        workflow.checkpoint.pending_wake_reasons.clear()
        wake_reasons = tuple(dict.fromkeys((*extra_reasons, *next_reasons))) or (
            "scheduled_check_window",
        )
    return True


async def execute_supervision_decision(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    decision: SupervisionTurnDecision,
    *,
    workspace_id: str = "rsi-workspace",
    supervisor: SupervisorAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Execute `Supervisor` retirements and independent `Checker`-gated promotions or session completion."""
    if decision.action == "observe":
        return False, ()

    supervisor_name = supervisor.agent_name if supervisor is not None else "supervisor"
    supervisor_model = (
        supervisor.agent_runtime.agent_config.model if supervisor is not None else None
    )

    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        workflow.sync_candidate_inner_active_work(decision.candidate_id)
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="retired",
            checker_name=supervisor_name,
            checker_model=supervisor_model,
            experiment_result="failed",
            experiment_summary=decision.experiment_summary or "Retired workflow candidate.",
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            record_entry=f"\n## Retired by Supervisor\n\n{decision.analysis_summary}\n",
        )
        append_decision_ledger_entry(
            workflow.session_directory,
            candidate_id=decision.candidate_id,
            title=candidate.name,
            outcome="retired",
            rationale=decision.analysis_summary or "Retired falsified workflow candidate.",
        )
        parent_base = resolve_parent_workspace_path(workflow, candidate)
        rollback_candidate_inner_switches(workflow, decision.candidate_id, parent_base)
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        if supervisor is not None and supervisor.active_candidate_id == decision.candidate_id:
            supervisor.active_candidate_id = None
        reclaim_retired_workspaces(
            workflow.exploration_pool,
            workflow.workspaces_directory,
            shared_cache=workflow.shared_cache,
        )
        workflow.write_upstream_graduation_handoff()
        if decision.continue_immediately:
            return False, ("candidate_retired_continue",)
        return False, ()

    if decision.action == "promote_candidate":
        assert decision.candidate_id is not None
        workflow.sync_candidate_inner_active_work(decision.candidate_id)
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        prior_status = candidate.status
        parent_base = resolve_parent_workspace_path(workflow, candidate)
        archived_patch_path: Path | None = None
        if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
            candidate_directory = workflow.exploration_pool.item_directory(
                decision.candidate_id,
                candidate.name,
            )
            archived_patch_path = candidate_directory / "workspace.patch"
            archive_retired_workspace(
                Path(candidate.code_workspace_path),
                archived_patch_path,
                base_checkout=parent_base,
            )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="pending_confirmation",
        )
        try:
            active_checker, verdict = await run_resilient_checker_audit(
                workflow,
                revision,
                decision=decision,
                candidate_id=decision.candidate_id,
                workspace_id=workspace_id,
                checker=checker,
            )
        except BaseException:
            restored = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else (prior_status if prior_status != "pending_confirmation" else "exploring")
            )
            workflow.exploration_pool.update(decision.candidate_id, status=restored)
            raise

        checker_name = active_checker.agent_name
        checker_model = active_checker.agent_runtime.agent_config.model
        if not verdict.approved:
            if verdict.rejection_kind == "premise_or_bloat":
                reset_candidate_overlay_to_parent(workflow, candidate)
                rollback_candidate_inner_switches(workflow, decision.candidate_id, parent_base)
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
                    workflow.checkpoint.observing_candidate_id = None
                if (
                    supervisor is not None
                    and supervisor.active_candidate_id == decision.candidate_id
                ):
                    supervisor.active_candidate_id = None
                workflow.checkpoint.pending_cycle_state.clear()
                workflow.exploration_pool.update(
                    decision.candidate_id,
                    status="exploring",
                    checker_name=checker_name,
                    checker_model=checker_model,
                    record_entry=(
                        "\n## Independent Checker Audit (PREMISE/BLOAT RESET)\n\n"
                        "Archived patch to `workspace.patch`, reset candidate overlay to parent baseline, "
                        f"and rotated `Supervisor` conversation.\n\n{verdict.reason}\n"
                    ),
                )
                workflow.write_upstream_graduation_handoff()
                if supervisor is not None:
                    await supervisor.reset_conversation()
                reason_lines = [
                    line.rstrip() for line in verdict.reason.strip().splitlines() if line.strip()
                ][:16]
                patch_hint = (
                    f" (`{archived_patch_path}`)"
                    if archived_patch_path is not None and archived_patch_path.is_file()
                    else ""
                )
                notice = (
                    f"[Checker premise/bloat reset for #{decision.candidate_id}] "
                    f"Archived rejected diff{patch_hint}, reset candidate directory to parent baseline, "
                    "and rotated to a clean conversation. Re-derive from blank-slate causal evidence:\n"
                    + "\n".join(reason_lines)
                )
                workflow.checkpoint.pending_feedback = notice
                return False, ("checker_premise_reset_requested",)

            restored_status = (
                "experimenting"
                if workflow.checkpoint.observing_candidate_id == decision.candidate_id
                else "exploring"
            )
            workflow.exploration_pool.update(
                decision.candidate_id,
                status=restored_status,
                checker_name=checker_name,
                checker_model=checker_model,
                record_entry=(
                    f"\n## Independent Checker Audit (REWORK REQUESTED)\n\n{verdict.reason}\n"
                ),
            )
            workflow.write_upstream_graduation_handoff()
            notice = (
                f"[Checker rejected mature promotion for #{decision.candidate_id}] {verdict.reason}"
            )
            previous_feedback = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = (
                f"{previous_feedback}\n\n{notice}" if previous_feedback else notice
            )
            return False, ("checker_rework_requested",)

        settled_measurements = (
            list(decision.measurements) if decision.measurements else list(candidate.measurements)
        )
        adopted_conditions = list(
            dict.fromkeys(
                measurement.condition
                for measurement in settled_measurements
                if measurement.status == "valid"
            )
        )
        followup_block = ""
        if verdict.followup_notes:
            notes = "\n".join(f"- {note}" for note in verdict.followup_notes if note.strip())
            if notes:
                followup_block = f"\n\n### Non-Blocking Follow-up Notes\n\n{notes}"
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            experimenter_name=candidate.experimenter_name or supervisor_name,
            experimenter_model=candidate.experimenter_model or supervisor_model,
            checker_name=checker_name,
            checker_model=checker_model,
            experiment_result="succeeded",
            experiment_summary=(
                decision.experiment_summary or "Empirically verified mature workflow directory."
            ),
            analysis_summary=decision.analysis_summary,
            measurements=settled_measurements,
            adopted_conditions=adopted_conditions,
            record_entry=(
                f"\n## Independent Checker Audit (APPROVED — MATURE)\n\n"
                f"{verdict.reason}{followup_block}\n\n"
                f"### Supervisor Settlement Summary\n\n"
                f"{decision.analysis_summary}\n"
            ),
        )
        append_decision_ledger_entry(
            workflow.session_directory,
            candidate_id=decision.candidate_id,
            title=candidate.name,
            outcome="promoted",
            rationale=decision.analysis_summary or "Promoted verified workflow candidate.",
            invariant_note=verdict.reason,
        )
        workflow.write_upstream_graduation_handoff()
        if workflow.checkpoint.observing_candidate_id == decision.candidate_id:
            workflow.checkpoint.observing_candidate_id = None
        if supervisor is not None and supervisor.active_candidate_id == decision.candidate_id:
            supervisor.active_candidate_id = None
        if verdict.confirmed_stop_condition or decision.finalize_session:
            stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
            if stop_condition:
                workflow.task.confirm_stop_condition(
                    revision,
                    stop_condition,
                    verdict.reason,
                )
            return True, ()
        if decision.continue_immediately:
            return False, ("candidate_promoted_continue",)
        return False, ()

    finish_candidate_id = resolve_rsi_finish_candidate_id(workflow, decision.candidate_id)
    _, verdict = await run_resilient_checker_audit(
        workflow,
        revision,
        decision=decision,
        candidate_id=finish_candidate_id,
        workspace_id=workspace_id,
        checker=checker,
    )

    if not verdict.approved:
        notice = f"[Checker rejected session finish] {verdict.reason}"
        previous_feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = (
            f"{previous_feedback}\n\n{notice}" if previous_feedback else notice
        )
        return False, ("checker_finish_rejected",)

    workflow.write_upstream_graduation_handoff()
    stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    if stop_condition:
        workflow.task.confirm_stop_condition(
            revision,
            stop_condition,
            verdict.reason,
        )
    return True, ()


def rollback_candidate_inner_switches(
    workflow: RsiDefaultWorkflow,
    candidate_id: str,
    fallback_directory: Path | None,
) -> None:
    """Restore `<inner>/runtime/.workflow-switch` to `fallback_directory` (or `#0`) across sessions running `candidate_id`."""
    target_directory = (
        fallback_directory
        if fallback_directory is not None and (fallback_directory / "workflow.py").is_file()
        else workflow.baseline_workspace_path()
    )
    has_runnable_target = (
        target_directory is not None and (target_directory / "workflow.py").is_file()
    )
    candidate_item = None
    with suppress(FileNotFoundError):
        candidate_item = workflow.exploration_pool.get(candidate_id)
    candidate_workspace = (
        Path(candidate_item.code_workspace_path).resolve()
        if candidate_item is not None and candidate_item.code_workspace_path
        else None
    )
    session_refs = tuple(
        dict.fromkeys(
            ref
            for ref in (
                workflow.checkpoint.active_inner_session or "",
                *workflow.checkpoint.managed_inner_sessions,
                *workflow.checkpoint.candidate_inner_sessions.get(candidate_id, ()),
            )
            if ref and ref.strip()
        )
    )
    for session_ref in session_refs:
        inner_snap = workflow.inner_monitor.snapshot(session_ref)
        if inner_snap is None or not inner_snap.exists:
            continue
        inner_runtime_dir = (
            Path(inner_snap.session_directory).resolve() / workflow.config.RUNTIME_DIR_NAME
        )
        switch_file = inner_runtime_dir / ".workflow-switch"
        pending_switch_matches = False
        if switch_file.is_file() and candidate_workspace is not None:
            with suppress(OSError):
                raw_switch = switch_file.read_text(encoding="utf-8", errors="replace").strip()
                if raw_switch and Path(raw_switch).expanduser().resolve() == candidate_workspace:
                    pending_switch_matches = True
        was_deployed = (
            pending_switch_matches
            or (
                workflow.checkpoint.observing_candidate_id == candidate_id
                and session_ref == workflow.checkpoint.active_inner_session
            )
            or workflow.active_candidate_id_for_inner_snapshot(inner_snap) == candidate_id
        )
        if was_deployed and inner_runtime_dir.is_dir():
            if has_runnable_target and target_directory is not None:
                write_private_text(switch_file, f"{target_directory.resolve()}\n", newline="\n")
            elif pending_switch_matches:
                switch_file.unlink(missing_ok=True)


def resolve_rsi_finish_candidate_id(
    workflow: RsiDefaultWorkflow,
    requested_candidate_id: str | None,
) -> str | None:
    """Resolve the `mature` candidate ID audited by `Checker` on `action='finish'`."""
    if requested_candidate_id and requested_candidate_id.strip():
        cleaned_id = requested_candidate_id.strip().lstrip("#")
        with suppress(FileNotFoundError):
            chosen = workflow.exploration_pool.get(cleaned_id)
            if chosen.status == "mature":
                return chosen.exploration_id
    mature_items = [
        pool_item
        for pool_item in workflow.exploration_pool.list()
        if pool_item.exploration_id is not None and pool_item.status == "mature"
    ]
    mature_derived = [pool_item for pool_item in mature_items if pool_item.exploration_id != "0"]
    if mature_derived:
        return mature_derived[-1].exploration_id
    return mature_items[-1].exploration_id if mature_items else None


async def maybe_run_rsi_lifecycle_challenge(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    supervisor: SupervisorAgent,
    workspace_id: str,
    trigger_reason: str,
    artifact_paths: tuple[Path, ...] = (),
    checker: CheckerAgent | None = None,
) -> str | None:
    """Run a brief Mode-A Socratic `Checker` challenge on retirement or stagnant observe streaks."""
    transcripts = tuple(supervisor.agent_runtime.conversation_files())
    bound_observed_id = workflow.checkpoint.observing_candidate_id

    async def invoke_lifecycle_challenge(checker_agent: CheckerAgent):
        with checker_agent.share_pre_binding_active_work(
            supervisor,
            bound_candidate_id=bound_observed_id,
        ):
            return await checker_agent.challenge_design(
                revision,
                target_member=supervisor.get_full_name(),
                trigger_reason=trigger_reason,
                transcript_paths=transcripts,
                artifact_paths=artifact_paths,
            )

    active_checker, challenge = await workflow.run_resilient_checker_turn(
        workspace_id,
        invoke_lifecycle_challenge,
        explicit_checker=checker,
        retry_delay_seconds=20.0,
    )
    return format_challenge_injection(
        challenge,
        challenger_label=active_checker.agent_name,
    )


async def run_resilient_checker_audit(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    decision: SupervisionTurnDecision,
    candidate_id: str | None,
    workspace_id: str,
    checker: CheckerAgent | None = None,
) -> tuple[CheckerAgent, WorkflowCheckDecision]:
    """Run `Checker.review_workflow_submission` with in-place transient backoff and quota failover."""

    async def invoke(active_checker: CheckerAgent) -> WorkflowCheckDecision:
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        candidate_item = (
            workflow.exploration_pool.get(candidate_id) if candidate_id is not None else None
        )
        return await active_checker.review_workflow_submission(
            revision,
            decision=decision,
            candidate=candidate_item,
            inner_snapshot=inner_snapshot,
        )

    return await workflow.run_resilient_checker_turn(
        workspace_id,
        invoke,
        explicit_checker=checker,
        retry_delay_seconds=30.0,
    )


def settlement_reserve_seconds(time_budget: float) -> float:
    """Return the pre-expiry outer reserve window (`30s..1500s`) for final `Checker`-audited promotion."""
    return min(1500.0, max(30.0, min(180.0, time_budget * 0.25), time_budget * 0.12))


def evaluate_rsi_stage_machine(
    workflow: RsiDefaultWorkflow,
    inner_snapshot: object | None,
    inner_context: dict[str, object] | None,
    *,
    pre_deadline_woken: bool = False,
) -> dict[str, object]:
    """Compute advisory factual inner-session health, maturity, and stagnation signals for `Supervisor`."""
    snapshot = inner_snapshot if isinstance(inner_snapshot, SessionSnapshot) else None
    context = inner_context or {}
    pool_items = workflow.exploration_pool.list()

    anomalies: list[str] = []
    if snapshot is not None and snapshot.exists:
        if snapshot.active_workflow_status in ("rejected", "rolled_back"):
            anomalies.append(
                f"overlay_{snapshot.active_workflow_status}: {snapshot.active_workflow_error or 'fault'}"
            )
        if snapshot.experiment_blocker:
            anomalies.append(f"inner_experiment_blocker: {snapshot.experiment_blocker}")
        if snapshot.state == "stopped" and snapshot.stop_reason:
            anomalies.append(f"inner_session_stopped: {snapshot.stop_reason}")
    resets = context.get("stateful_role_resets")
    if isinstance(resets, dict) and resets:
        anomalies.append(f"stateful_role_resets={resets}")
    disk_free_gib = context.get("disk_free_gib")
    if isinstance(disk_free_gib, int | float) and float(disk_free_gib) < 8.0:
        anomalies.append(f"low_disk_free_gib={disk_free_gib}")

    raw_usage = context.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    unit_utilization = usage.get("time_weighted_unit_utilization")
    raw_nodes = context.get("nodes_summary")
    nodes = raw_nodes if isinstance(raw_nodes, list) else []

    mature_ids: set[str] = set()
    referenced_parents: set[str] = set()
    for node_row in nodes:
        if not isinstance(node_row, dict):
            continue
        node_id = str(node_row.get("id") or "")
        if node_row.get("status") == "mature" and node_id:
            mature_ids.add(node_id)
        for parent_id in node_row.get("parents") or ():
            referenced_parents.add(str(parent_id))
    unmerged_mature_leaves = sorted(
        mature_id
        for mature_id in mature_ids
        if mature_id != "0" and mature_id not in referenced_parents
    )
    raw_catalog = context.get("metric_progress")
    if not isinstance(raw_catalog, list):
        raw_catalog = context.get("comparison_catalog")
    catalog = raw_catalog if isinstance(raw_catalog, list) else []
    has_quantitative_catalog = bool(catalog and isinstance(catalog[0], dict))
    primary_settled_since_best = 0
    if has_quantitative_catalog and isinstance(catalog[0], dict):
        raw_since = catalog[0].get("settled_since_best")
        if isinstance(raw_since, int):
            primary_settled_since_best = raw_since

    observing_candidate_id = workflow.checkpoint.observing_candidate_id
    observed_item = (
        next((item for item in pool_items if item.exploration_id == observing_candidate_id), None)
        if observing_candidate_id and observing_candidate_id != "0"
        else None
    )
    baseline_dir = workflow.baseline_workspace_path()
    retired_workspaces = {
        Path(item.code_workspace_path).resolve()
        for item in pool_items
        if item.status == "retired" and item.code_workspace_path
    }
    active_workflow_directory: Path | None = None
    if observed_item is not None and observed_item.code_workspace_path:
        with suppress(OSError):
            active_workflow_directory = Path(observed_item.code_workspace_path).resolve()
    elif snapshot is not None:
        if snapshot.exists:
            switch_file = (
                Path(snapshot.session_directory).resolve()
                / workflow.config.RUNTIME_DIR_NAME
                / ".workflow-switch"
            )
            if switch_file.is_file():
                with suppress(OSError):
                    raw_switch = switch_file.read_text(encoding="utf-8", errors="replace").strip()
                    if raw_switch and Path(raw_switch).expanduser().is_dir():
                        active_workflow_directory = Path(raw_switch).expanduser().resolve()
        if active_workflow_directory is None:
            raw_snap_wf_dir = (
                snapshot.active_workflow_dir
                if snapshot.active_workflow_status == "active"
                else snapshot.active_workflow_fallback_dir
            )
            if raw_snap_wf_dir:
                with suppress(OSError):
                    active_workflow_directory = Path(raw_snap_wf_dir).resolve()
        if active_workflow_directory in retired_workspaces:
            active_workflow_directory = baseline_dir

    workspaces_root = workflow.workspaces_directory.resolve()
    is_observing_baseline = observed_item is None and (
        active_workflow_directory is None or active_workflow_directory == baseline_dir
    )

    def matches_active_workflow(node_row: dict[str, object]) -> bool:
        raw_source = str(node_row.get("workflow_source") or "").strip()
        if active_workflow_directory is None:
            return True
        if raw_source:
            with suppress(OSError):
                source_path = Path(raw_source).resolve()
                if (
                    source_path == active_workflow_directory
                    or source_path.parent == active_workflow_directory
                ):
                    return True
                if is_observing_baseline and source_path.is_relative_to(workspaces_root):
                    return False
        return is_observing_baseline

    active_workflow_rows = [
        node_row
        for node_row in nodes
        if isinstance(node_row, dict)
        and str(node_row.get("id") or "") != "0"
        and not node_row.get("reused_from")
        and node_row.get("status") in ("mature", "retired")
        and matches_active_workflow(node_row)
    ]
    session_settled_non_baseline = sum(
        1
        for node_row in nodes
        if isinstance(node_row, dict)
        and str(node_row.get("id") or "") != "0"
        and not node_row.get("reused_from")
        and node_row.get("status") in ("mature", "retired", "rejected")
    )
    current_session_settled = (
        session_settled_non_baseline
        if nodes
        else (
            max(0, snapshot.settled_items - snapshot.reused_settled_items)
            if snapshot is not None
            else 0
        )
    )
    settled_non_baseline = (
        len(active_workflow_rows)
        if nodes
        else (current_session_settled if is_observing_baseline else 0)
    )
    mature_on_active_workflow = sum(
        1 for node_row in active_workflow_rows if node_row.get("status") == "mature"
    )
    if has_quantitative_catalog:
        stagnating_on_current_workflow = settled_non_baseline >= 3 and (
            primary_settled_since_best >= 3 or len(mature_ids - {"0"}) == 0
        )
    else:
        trailing_retired_streak = 0
        for node_row in reversed(active_workflow_rows):
            if node_row.get("status") == "retired":
                trailing_retired_streak += 1
            else:
                break
        stagnating_on_current_workflow = settled_non_baseline >= 3 and (
            mature_on_active_workflow == 0 or trailing_retired_streak >= 3
        )

    unsettled_outer_ids = [
        item.exploration_id
        for item in pool_items
        if item.exploration_id is not None and item.status in ("exploring", "experimenting")
    ]
    milestone_ready = bool(
        observing_candidate_id
        and observing_candidate_id in unsettled_outer_ids
        and snapshot is not None
        and snapshot.exists
        and settled_non_baseline >= 1
        and not stagnating_on_current_workflow
    )

    if anomalies:
        stage = "anomaly_repair"
        objective = "Resolve the detected blocking fault in one clean owning-module fix before advancing other goals."
    elif pre_deadline_woken:
        stage = "settlement"
        objective = "Settle verified workflow candidates to `mature` via `promote_candidate` and conclude cleanly before budget expiry."
    elif not pool_items or (
        snapshot is not None and snapshot.exists and not snapshot.baseline_settled
    ):
        stage = "bootstrap_baseline"
        objective = "Initialize `#0`, verify full-workload inner `#0` evaluation accuracy and minute-0 live setup."
    elif snapshot is not None and snapshot.exists and current_session_settled < 3:
        stage = "velocity_and_screening"
        objective = (
            "Observe the active inner workflow until at least 1 non-baseline node settles before hot-switching."
            if settled_non_baseline < 1
            else "Compress evaluation turnaround via reusable `shared/` fast-screening funnels and align role quotas with execution capacity."
        )
    elif (
        stagnating_on_current_workflow
        or len(unmerged_mature_leaves) >= 2
        or len(mature_ids - {"0"}) == 0
    ):
        stage = "ambition_and_synthesis"
        objective = (
            "Break inner stagnation: eliminate local-tweak risk aversion by enabling two-step "
            "`mature` stepping-stone decomposition (`adopted_conditions=[]`), unblock multi-parent "
            "`mature` synthesis into one verified trunk, and drive substantive gains toward the task's true ceiling."
        )
    else:
        stage = "deliverable_and_ux_polish"
        objective = "Verify human-facing deliverables, reports, charts, `knowledge_base/`, and recovery flows firsthand while primary outcomes continue advancing, and promote verified workflow candidates."

    if milestone_ready and stage not in ("anomaly_repair", "bootstrap_baseline", "settlement"):
        objective = (
            f"{objective} Bank active candidate `#{observing_candidate_id}` into `mature` via `promote_candidate` "
            "(`continue_immediately=true` when branching the next stage) once its outcome or research-dynamics gain is verified."
        )

    return {
        "stage": stage,
        "prior_stage": workflow.checkpoint.current_stage,
        "focus_objective": objective,
        "anomalies": anomalies,
        "unmerged_mature_leaves": unmerged_mature_leaves,
        "unsettled_outer_candidates": unsettled_outer_ids,
        "ready_for_milestone_promotion": milestone_ready,
        "active_workflow_maturity_met": bool(settled_non_baseline >= 1 or anomalies),
        "settled_on_active_workflow": settled_non_baseline,
        "mature_on_active_workflow": mature_on_active_workflow,
        "stagnating_on_current_workflow": stagnating_on_current_workflow,
        "has_quantitative_catalog": has_quantitative_catalog,
        "primary_settled_since_best": primary_settled_since_best,
        "unit_utilization": unit_utilization,
        "disk_free_gib": disk_free_gib,
    }


def resolve_supervision_wait_bounds(
    workflow: RsiDefaultWorkflow,
    revision: TaskRevision,
    *,
    requested_seconds: int,
    pre_deadline_woken: bool = False,
) -> tuple[float, float]:
    """Compute `(timeout_seconds, min_routine_interval_seconds)` honoring `Supervisor` schedule and reserve window."""
    timeout_seconds = max(10.0, float(requested_seconds))
    min_routine_seconds = 15.0
    if workflow.checkpoint.active_inner_session and timeout_seconds > 900.0:
        inner_snapshot = workflow.inner_monitor.snapshot(workflow.checkpoint.active_inner_session)
        if (
            inner_snapshot is not None
            and inner_snapshot.exists
            and inner_snapshot.state == "running"
            and (inner_snapshot.settled_items - inner_snapshot.reused_settled_items) < 2
        ):
            timeout_seconds = min(timeout_seconds, 900.0)
    time_budget = revision.task_submission.constraints.time_budget
    if time_budget is not None and time_budget > 0:
        remaining = max(0.0, float(time_budget) - workflow.task.elapsed_seconds)
        reserve = settlement_reserve_seconds(float(time_budget))
        if not pre_deadline_woken and remaining > reserve:
            timeout_seconds = min(timeout_seconds, max(10.0, remaining - reserve))
        elif 0.0 < remaining <= max(1200.0, reserve):
            timeout_seconds = min(timeout_seconds, max(20.0, remaining * 0.5))
            min_routine_seconds = min(min_routine_seconds, max(10.0, remaining * 0.1))

    return timeout_seconds, min(min_routine_seconds, timeout_seconds)


def advance_stagnant_observe_state(
    *,
    action: str,
    evolved_this_turn: bool,
    active_inner_session: str | None,
    post_snapshot: SessionSnapshot | None,
    consecutive_stagnant_observes: int,
    last_observe_session: str | None,
    last_observe_settled_items: int | None,
    last_observe_mature_items: int | None,
    wake_reasons: Sequence[str] = (),
    last_observe_stage_progress: tuple[int, int] | None = None,
    last_observe_in_flight: tuple[int, int, int] | None = None,
    allow_early_event_exemption: bool = True,
) -> tuple[int, str | None, int | None, int | None]:
    """Advance pure-observe stagnation counter after `execute_supervision_decision` using `post_snapshot`."""
    if (
        action != "observe"
        or evolved_this_turn
        or post_snapshot is None
        or not post_snapshot.baseline_settled
    ):
        if post_snapshot is not None and post_snapshot.baseline_settled:
            return 0, active_inner_session, post_snapshot.settled_items, post_snapshot.mature_items
        return 0, active_inner_session, None, None

    stage_advanced = last_observe_stage_progress is not None and (
        post_snapshot.stage_evaluations_count > last_observe_stage_progress[0]
        or post_snapshot.completed_stages_count > last_observe_stage_progress[1]
    )
    if (
        active_inner_session != last_observe_session
        or last_observe_settled_items is None
        or last_observe_mature_items is None
        or post_snapshot.settled_items > last_observe_settled_items
        or post_snapshot.mature_items > last_observe_mature_items
        or stage_advanced
    ):
        return 0, active_inner_session, post_snapshot.settled_items, post_snapshot.mature_items

    # Do not count intermediate non-timeout wakeups (such as Watchdog report notifications before
    # the scheduled observation window elapses) or healthy queued/running inner evaluations as
    # stagnant observe cycles.
    bare_reasons = [
        reason.split("] ", 1)[-1] if reason.startswith("[") and "] " in reason else reason
        for reason in wake_reasons
    ]
    scheduled_wakeup = not bare_reasons or "scheduled_check_window" in bare_reasons
    fault_or_failure_wakeup = (
        post_snapshot.state != "running"
        or bool(post_snapshot.experiment_blocker)
        or any(
            reason == "inner_experiment_team_blocked"
            or reason.startswith(("overlay_", "inner_session_", "inner_progress_advanced"))
            for reason in bare_reasons
        )
    )
    benign_early_event_wakeup = (
        allow_early_event_exemption and not scheduled_wakeup and not fault_or_failure_wakeup
    )
    evaluations_in_flight = not fault_or_failure_wakeup and (
        post_snapshot.experimenting_items > 0 or post_snapshot.queued_items > 0
    )
    in_flight_active_or_first_window = last_observe_in_flight is None or (
        post_snapshot.failed_attempts <= last_observe_in_flight[2]
        and (
            (last_observe_in_flight[0] == 0 and post_snapshot.experimenting_items > 0)
            or (
                post_snapshot.experimenting_items + post_snapshot.queued_items
                < last_observe_in_flight[0] + last_observe_in_flight[1]
            )
        )
    )
    if benign_early_event_wakeup or (evaluations_in_flight and in_flight_active_or_first_window):
        return (
            consecutive_stagnant_observes,
            active_inner_session,
            post_snapshot.settled_items,
            post_snapshot.mature_items,
        )

    return (
        consecutive_stagnant_observes + 1,
        active_inner_session,
        post_snapshot.settled_items,
        post_snapshot.mature_items,
    )
