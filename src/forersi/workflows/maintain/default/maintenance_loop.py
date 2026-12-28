# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `MAINTAIN_STATE_GRAPH` execution loop, clean slice relay, and 2-pass blind `Checker`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import (
    coordinator_transcript_paths,
    operator_intent_digest,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    check_boundary_rotation_due,
    retire_agent_onto_successor_seat,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.register import (
    append_working_register_reminder,
    archive_and_clear_seat_scratchpad,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.monitoring.host_pulse import compute_touched_file_line_deltas
from forersi.workflow_runtimes.workflow_check.hygiene import find_stray_build_artifacts
from forersi.workflow_runtimes.workspaces.patches import archive_retired_workspace
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    remove_provisioned_workspace,
)

from .state_machine import (
    MAINTAIN_STATE_GRAPH,
    MaintainStep,
    build_maintain_blind_check_header,
    build_slice_relay_turn1_briefing,
    load_planned_slices,
    scan_orphan_new_files,
)
from .tools import (
    BlindTechnicalReview,
    CheckerAgent,
    MaintainerAgent,
    MaintenanceCheckDecision,
    MaintenanceTurnDecision,
    PlannedMaintenanceSlice,
    ScopeAndDesignPlan,
    SliceExecutionReport,
    build_maintain_shared_context,
    commit_maintenance_turn,
    create_maintenance_candidate,
    validate_blind_technical_review,
    validate_maintenance_check,
    validate_scope_and_design_plan,
    validate_slice_execution,
)
from .worktree import (
    compute_candidate_change_ledger,
    discover_git_changed_paths,
    refresh_maintenance_codebase_hotspots,
    reset_maintenance_worktree_to_base,
    resolve_active_maintainer_worktree,
    resolve_parent_worktree_path,
    resolve_worktree_base_revision,
)

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "execute_maintenance_decision",
    "resolve_finish_target_candidate",
    "run_blind_check_passes",
    "run_maintainer_graph_cycle",
    "run_maintenance_subflow",
]


# ------------------------------------------------------------------
# Primary state-driven maintenance loop and stage drivers
# ------------------------------------------------------------------


async def run_maintenance_subflow(
    workflow: ForersiMaintainWorkflow,
    workspace_id: str,
) -> None:
    """Drive `MAINTAIN_STATE_GRAPH`, same-worktree clean slice relay, and 2-pass blind `Checker`.

    Called by `ForersiMaintainWorkflow.run_lead_subflow`. Persists `checkpoint.json`, `working_register.md`,
    and `report.md` across every step, preserves pending operator feedback if interrupted mid-cycle,
    and fails over `Maintainer` or `Checker` onto backup quota on `AgentQuotaExhaustedError`:

        SCOPE_AND_DESIGN (freeze slices & route tradeoffs)
            --> IMPLEMENT_SLICE_AND_VERIFY (per-slice <3s probes in isolated Git worktree)
                +-- [next_slice + context rotation due] --> Turn-1 clean slice relay on same worktree
                +-> [ready_to_settle] --> SETTLE_TURN
                                              +-- promote_candidate / finish --> 2-pass BLIND_CHECK
                                              |       +-- approved --> mature / confirm stop
                                              |       +-- premise_or_bloat --> archive diff & hard-reset
                                              |       +-> local_defect --> rework feedback
                                              +-> retire_candidate / continue_iteration
    """
    wake_reasons: tuple[str, ...] = ("session_resumed",) if workflow.resume else ("initial_intake",)
    transient_failures = 0
    if workflow.checkpoint.pending_closeout_due:
        approved_resumed, _ = await workflow.await_coordinator_closeout_verdict(
            candidate_id=workflow.checkpoint.pending_closeout_candidate_id,
            stop_condition=workflow.checkpoint.pending_closeout_stop_condition,
            evidence=workflow.checkpoint.pending_closeout_evidence
            or "Resumed maintenance closeout audit.",
            summary=workflow.describe_pending_closeout_request(),
        )
        if approved_resumed:
            return
        wake_reasons = ("coordinator_closeout_rejected",)
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break
        maintainer = await workflow.ensure_lead_member(workspace_id)
        if not (workflow.shared_directory / "codebase_hotspots.md").is_file():
            await asyncio.to_thread(
                refresh_maintenance_codebase_hotspots,
                workflow,
                maintainer,
            )
        queued = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()
        completed_turn = False
        try:
            decision, relay_exec = await run_maintainer_graph_cycle(
                maintainer,
                revision,
                wake_reasons=wake_reasons,
                feedback=feedback,
            )
            transient_failures = 0
            if relay_exec is not None:
                workflow.save_checkpoint()
                workflow.request_report_refresh()
                briefing = build_slice_relay_turn1_briefing(
                    workflow,
                    candidate_id=relay_exec.candidate_id,
                    worktree_path=resolve_active_maintainer_worktree(maintainer),
                    summary_of_evidence=relay_exec.summary_of_evidence,
                    active_member=maintainer.get_full_name(),
                )
                workflow.checkpoint.slice_relay_count += 1
                workflow.save_checkpoint()
                relay_reason = (
                    f"clean_slice_relay(completed={len(workflow.checkpoint.completed_slice_ids)},"
                    f"compactions={maintainer.observed_compaction_events})"
                )
                await workflow.rotate_lead_if_needed(
                    maintainer,
                    next_reasons=("slice_checkpoint_relay",),
                    allow_active_worktree_relay=True,
                    force_relay=True,
                    relay_reason=relay_reason,
                    relay_briefing=briefing,
                )
                completed_turn = True
                wake_reasons = ("slice_checkpoint_relay",)
                continue
            workflow.checkpoint.review_number = max(
                workflow.checkpoint.review_number,
                maintainer.review_number,
            )
            workflow.save_checkpoint()
            workflow.request_report_refresh()
            finished, next_reasons = await execute_maintenance_decision(
                workflow,
                workflow.task.current_task or revision,
                decision,
                workspace_id=workspace_id,
                maintainer=maintainer,
            )
            completed_turn = True
        except AgentKickedTurnError:
            workflow.mark_prenode_cycle_settled()
            workflow.save_checkpoint()
            wake_reasons = ("watchdog_kick_respawn",)
            continue
        except AgentTransientTurnError as transient_error:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            if maintainer.state == AgentState.FAILED or maintainer.agent_runtime.closed:
                await _replace_maintainer_onto_successor_seat(
                    workflow,
                    maintainer,
                    reason=f"Transient turn fault on {maintainer.get_full_name()}: {transient_error}",
                )
            logger.warning(
                "Maintainer cycle transient error ({}/{}); retrying in 20s: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(20.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            role_cls = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else MaintainerAgent
            )
            active_cid = maintainer.active_candidate_id or workflow.checkpoint.active_candidate_id
            active_wt = resolve_active_maintainer_worktree(maintainer) if active_cid else None
            prior_label = maintainer.get_full_name()
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(role_cls,),
            ):
                if (
                    role_cls is MaintainerAgent
                    and active_cid
                    and active_wt is not None
                    and workflow.saved_lead_agent_name
                ):
                    successor_full = (
                        f"{workflow.lead_workgroup_name}/{workflow.saved_lead_agent_name}"
                    )
                    write_pending_turn1_briefing(
                        workflow.workflow_runtime_directory,
                        successor_full,
                        kind="boundary",
                        reason=f"Quota failover from {prior_label}: {quota_error}",
                        role=MaintainerAgent.role_name,
                        slot_reserved=True,
                        briefing=build_slice_relay_turn1_briefing(
                            workflow,
                            candidate_id=active_cid,
                            worktree_path=active_wt,
                            summary_of_evidence=(
                                f"Quota failover from `{prior_label}`; continue frozen slices on "
                                f"preserved worktree `{active_wt}`."
                            ),
                            active_member=prior_label,
                        ),
                    )
                    workflow.save_checkpoint()
                wake_reasons = ("quota_failover_retry",)
                continue
            raise
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                maintainer,
                workflow_stopping=(
                    workflow.shutting_down
                    or workflow.stop_requested.is_set()
                    or workflow.task.should_stop
                ),
            ):
                if maintainer.agent_name in maintainer.workgroup.agents:
                    await maintainer.workgroup.discard_member(maintainer)
                continue
            raise
        finally:
            if not completed_turn and feedback:
                merged_feedback = "\n\n".join(
                    part for part in (feedback, workflow.checkpoint.pending_feedback) if part
                )
                workflow.checkpoint.pending_feedback = merged_feedback or None
                workflow.save_checkpoint()

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return
        active_wt_now = resolve_active_maintainer_worktree(maintainer)
        can_relay_continue = (
            "continue_iteration" in next_reasons
            and bool(maintainer.active_candidate_id)
            and not find_stray_build_artifacts(active_wt_now)
        )
        cont_briefing = (
            build_slice_relay_turn1_briefing(
                workflow,
                candidate_id=maintainer.active_candidate_id or "1",
                worktree_path=active_wt_now,
                summary_of_evidence=decision.analysis_summary,
                active_member=maintainer.get_full_name(),
            )
            if can_relay_continue
            else None
        )
        await workflow.rotate_lead_if_needed(
            maintainer,
            next_reasons=next_reasons,
            allow_active_worktree_relay=can_relay_continue,
            relay_briefing=cont_briefing,
        )
        if next_reasons:
            wake_reasons = next_reasons
            continue
        if not workflow.has_pending_lead_wakeup(maintainer):
            workflow.checkpoint.current_stage = "await_instruction"
            workflow.save_checkpoint()
            workflow.publish_agent_states()
            await workflow.wait_for_first_signal(
                workflow.operator_interrupt.wait(),
                workflow.stop_requested.wait(),
                workflow.task.wait_for_stop(),
            )
        wake_reasons = tuple(workflow.checkpoint.pending_wake_reasons) or ("operator_steering",)
        workflow.checkpoint.pending_wake_reasons.clear()


async def run_maintainer_graph_cycle(
    maintainer: MaintainerAgent,
    revision: TaskRevision,
    *,
    wake_reasons: tuple[str, ...],
    feedback: str | None = None,
) -> tuple[MaintenanceTurnDecision, SliceExecutionReport | None]:
    """Drive `SCOPE_AND_DESIGN` -> `IMPLEMENT_SLICE_AND_VERIFY` (or relay) -> `SETTLE_TURN`."""
    maintainer.refresh_system_prompt()
    workflow = maintainer.workflow
    repo_root = Path(workflow.checkpoint.repository_root or str(Path.cwd())).resolve()
    intent_path, grad_paths, principle_paths = build_maintain_shared_context(workflow, repo_root)
    started_steering_rev = int(workflow.checkpoint.steering_revision)
    cycle = workflow.start_resumable_cycle(
        maintainer,
        revision_number=int(revision.revision_number),
        cycle_signature=[
            int(revision.revision_number),
            feedback or "",
            operator_intent_digest(intent_path),
            started_steering_rev,
        ],
        next_review_number=maintainer.reports.next_available_review_number(
            maintainer.agent_name,
            workflow.checkpoint.review_number + 1,
        ),
    )
    maintainer.review_number = cycle.review_number
    maintainer.review_path = cycle.review_path
    maintainer.active_candidate_id = workflow.checkpoint.active_candidate_id
    maintainer.current_plan = None
    maintainer.current_execution = None
    await workflow.ensure_fresh_report()

    s1_spec = MAINTAIN_STATE_GRAPH.get(MaintainStep.SCOPE_AND_DESIGN)
    assert s1_spec.template is not None
    compacted_stage1 = maintainer.compaction_reanchor_due
    stage1_ctx: dict[str, object] = {
        "revision": revision.revision_number,
        "task_file": revision.revision_file_path.resolve(),
        "operator_intent_path": intent_path,
        "operator_intent_exists": intent_path.is_file(),
        "coordinator_transcript_paths": coordinator_transcript_paths(workflow.session_directory),
        "wake_reasons": wake_reasons,
        "feedback": feedback,
        "repository_root": str(repo_root),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
        "pool_items": workflow.exploration_pool.list(),
        "workspaces_directory": workflow.workspaces_directory,
        "review_path": maintainer.review_path,
        "reference_sessions": workflow.reference_sessions,
        "graduation_paths": grad_paths,
        "principle_paths": principle_paths,
        "principle_reanchor_paths": [str(p) for p in principle_paths],
        "compaction_reanchor_due": compacted_stage1,
        "shared_directory": workflow.shared_directory,
        "step_tool": ScopeAndDesignPlan.tool_name,
    }

    def sync_restored_execution(item: SliceExecutionReport) -> None:
        maintainer.active_candidate_id = item.candidate_id

    try:
        with maintainer.track_cycle_active_work():
            workflow.checkpoint.current_stage = MaintainStep.SCOPE_AND_DESIGN.value
            workflow.save_checkpoint()
            plan = await cycle.run_step(
                "plan",
                ScopeAndDesignPlan,
                template=s1_spec.template,
                context=stage1_ctx,
                step=MaintainStep.SCOPE_AND_DESIGN.value,
                validate=lambda item: asyncio.to_thread(
                    validate_scope_and_design_plan,
                    maintainer,
                    item,
                ),
                on_restored=lambda item: validate_scope_and_design_plan(
                    maintainer,
                    item,
                    is_restored=True,
                ),
                prompt_tail_builder=lambda raw_prompt: asyncio.to_thread(
                    attach_maintain_register_tail,
                    maintainer,
                    raw_prompt,
                    repo_root=repo_root,
                    step_name=MaintainStep.SCOPE_AND_DESIGN.value,
                    feedback=feedback,
                    planned=load_planned_slices(workflow),
                    completed=workflow.checkpoint.completed_slice_ids,
                ),
                retry_prompt=(
                    "Your visible design analysis is already in context: call "
                    f"`{ScopeAndDesignPlan.tool_name}` directly now without repeating your prose."
                ),
            )
            maintainer.current_plan = plan
            await workflow.ensure_watchdog_for_major_evolve(plan)
            plan_path = (
                workflow.workflow_runtime_directory / f"plan_cycle_{maintainer.review_number}.json"
            )
            plan_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(
                plan_path,
                json.dumps(plan.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            )
            frozen_slice_ids = [slice_item.slice_id for slice_item in plan.planned_slices]
            cycle.write_state_card(
                [
                    f"# Infrastructure-Layer Cycle #{maintainer.review_number} State Card",
                    f"- Mode: `{plan.mode}` | Scope: `{plan.scope}` | Repo: `{plan.repository_root}`",
                    f"- Plan artifact: `{plan_path}` | Frozen slices: {frozen_slice_ids}",
                ]
            )

            if plan.requires_new_worktree_execution:
                MAINTAIN_STATE_GRAPH.validate_transition(
                    MaintainStep.SCOPE_AND_DESIGN,
                    MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
                )
                workflow.checkpoint.current_stage = MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value
                workflow.save_checkpoint()
                s2_spec = MAINTAIN_STATE_GRAPH.get(MaintainStep.IMPLEMENT_SLICE_AND_VERIFY)
                assert s2_spec.template is not None
                while True:
                    planned_slices = load_planned_slices(workflow)
                    completed_ids = list(workflow.checkpoint.completed_slice_ids)
                    remaining_slices = [
                        slice_item
                        for slice_item in planned_slices
                        if slice_item.slice_id not in completed_ids
                    ]
                    active_worktree_str = (
                        str(resolve_active_maintainer_worktree(maintainer))
                        if maintainer.active_candidate_id
                        else None
                    )
                    prior_defects = (
                        maintainer.current_execution.unresolved_defects
                        if maintainer.current_execution is not None
                        else ()
                    )
                    prior_touched = (
                        maintainer.current_execution.touched_or_reviewed_files
                        if maintainer.current_execution is not None
                        else ()
                    )
                    compacted_exec = maintainer.compaction_reanchor_due
                    execution = await cycle.run_step(
                        "execution",
                        SliceExecutionReport,
                        template=s2_spec.template,
                        step=MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value,
                        context={
                            "mode": plan.mode,
                            "scope": plan.scope,
                            "repository_root": plan.repository_root,
                            "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
                            "active_candidate_id": maintainer.active_candidate_id,
                            "active_worktree_path": active_worktree_str,
                            "plan_artifact_path": str(plan_path),
                            "operator_intent_path": (
                                str(intent_path) if intent_path.is_file() else None
                            ),
                            "planned_slices": planned_slices,
                            "completed_slice_ids": completed_ids,
                            "remaining_slices": remaining_slices,
                            "superseded_paths_to_delete": plan.superseded_paths_to_delete,
                            "verification_plan": plan.verification_plan,
                            "feedback": feedback,
                            "principle_paths": principle_paths,
                            "principle_reanchor_paths": [str(p) for p in principle_paths],
                            "compaction_reanchor_due": compacted_exec,
                            "create_tool": create_maintenance_candidate.__name__,
                            "step_tool": SliceExecutionReport.tool_name,
                        },
                        validate=lambda item: asyncio.to_thread(
                            validate_slice_execution,
                            maintainer,
                            item,
                        ),
                        on_restored=sync_restored_execution,
                        prompt_tail_builder=lambda raw_prompt, ps=planned_slices, ci=completed_ids, pd=prior_defects, pt=prior_touched: (
                            asyncio.to_thread(
                                attach_maintain_register_tail,
                                maintainer,
                                raw_prompt,
                                repo_root=repo_root,
                                step_name=MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value,
                                feedback=feedback,
                                planned=ps,
                                completed=ci,
                                defects=pd,
                                touched=pt,
                            )
                        ),
                        retry_prompt=(
                            "Your visible slice analysis is already in context: finish any pending "
                            f"check and call `{SliceExecutionReport.tool_name}` directly now "
                            "without repeating your prose."
                        ),
                    )
                    maintainer.current_execution = execution
                    cycle.write_state_card(
                        [
                            f"# Infrastructure-Layer Cycle #{maintainer.review_number} State Card",
                            (
                                f"- Candidate: `#{execution.candidate_id}` | "
                                f"completed_slices={workflow.checkpoint.completed_slice_ids} | "
                                f"verified={execution.local_verification_passed}"
                            ),
                            f"- Touched files: {execution.touched_or_reviewed_files[:6]}",
                        ],
                        carryover_items=execution.unresolved_defects,
                    )
                    if execution.action == "next_slice":
                        MAINTAIN_STATE_GRAPH.validate_transition(
                            MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
                            MaintainStep.IMPLEMENT_SLICE_AND_VERIFY,
                        )
                        latest_planned = load_planned_slices(workflow)
                        still_remaining = [
                            s
                            for s in latest_planned
                            if s.slice_id not in workflow.checkpoint.completed_slice_ids
                        ]
                        rotation_reason = check_boundary_rotation_due(maintainer)
                        if (
                            rotation_reason is not None
                            and still_remaining
                            and not execution.unresolved_defects
                        ):
                            await asyncio.to_thread(
                                attach_maintain_register_tail,
                                maintainer,
                                "",
                                repo_root=repo_root,
                                step_name=MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value,
                                feedback=feedback,
                                planned=latest_planned,
                                completed=workflow.checkpoint.completed_slice_ids,
                                defects=execution.unresolved_defects,
                                touched=execution.touched_or_reviewed_files,
                            )
                            cycle.saved_cycle.pop("execution", None)
                            workflow.persist_cycle_step(
                                cycle.saved_cycle,
                                expected_steering_revision=started_steering_rev,
                            )
                            relay_decision = MaintenanceTurnDecision(
                                action="continue_iteration",
                                candidate_id=execution.candidate_id,
                                analysis_summary=execution.summary_of_evidence,
                            )
                            return relay_decision, execution
                        cycle.saved_cycle.pop("execution", None)
                        workflow.persist_cycle_step(
                            cycle.saved_cycle,
                            expected_steering_revision=started_steering_rev,
                        )
                        continue
                    break

            from_step = (
                MaintainStep.IMPLEMENT_SLICE_AND_VERIFY
                if plan.requires_new_worktree_execution
                else MaintainStep.SCOPE_AND_DESIGN
            )
            MAINTAIN_STATE_GRAPH.validate_transition(from_step, MaintainStep.SETTLE_TURN)
            workflow.checkpoint.current_stage = MaintainStep.SETTLE_TURN.value
            workflow.save_checkpoint()
            s3_spec = MAINTAIN_STATE_GRAPH.get(MaintainStep.SETTLE_TURN)
            assert s3_spec.template is not None
            planned_slices_final = load_planned_slices(workflow)
            planned_ids = [slice_item.slice_id for slice_item in planned_slices_final]
            completed_ids = list(workflow.checkpoint.completed_slice_ids)
            remaining_ids = [sid for sid in planned_ids if sid not in completed_ids]
            latest_exec = maintainer.current_execution
            final_defects = latest_exec.unresolved_defects if latest_exec is not None else []
            final_touched = latest_exec.touched_or_reviewed_files if latest_exec is not None else []
            compacted_settle = maintainer.compaction_reanchor_due
            decision = await cycle.run_step(
                None,
                MaintenanceTurnDecision,
                template=s3_spec.template,
                step=MaintainStep.SETTLE_TURN.value,
                context={
                    "mode": plan.mode,
                    "scope": plan.scope,
                    "active_candidate_id": (
                        latest_exec.candidate_id
                        if latest_exec is not None
                        else maintainer.active_candidate_id
                    ),
                    "active_worktree_path": str(resolve_active_maintainer_worktree(maintainer)),
                    "local_verification_passed": (
                        latest_exec.local_verification_passed if latest_exec is not None else None
                    ),
                    "completed_slice_ids": completed_ids,
                    "remaining_slice_ids": remaining_ids,
                    "unresolved_defects": final_defects,
                    "review_path": maintainer.review_path,
                    "pool_items": workflow.exploration_pool.list(),
                    "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                    "principle_reanchor_paths": [str(p) for p in principle_paths],
                    "compaction_reanchor_due": compacted_settle,
                    "tool": MaintenanceTurnDecision.tool_name,
                },
                validate=lambda item: asyncio.to_thread(
                    commit_maintenance_turn,
                    maintainer,
                    item,
                ),
                prompt_tail_builder=lambda raw_prompt: asyncio.to_thread(
                    attach_maintain_register_tail,
                    maintainer,
                    raw_prompt,
                    repo_root=repo_root,
                    step_name=MaintainStep.SETTLE_TURN.value,
                    feedback=feedback,
                    planned=planned_slices_final,
                    completed=completed_ids,
                    defects=final_defects,
                    touched=final_touched,
                ),
                retry_prompt=(
                    "Your visible settlement analysis is already in context: call "
                    f"`{MaintenanceTurnDecision.tool_name}` directly now without repeating your "
                    "prose."
                ),
            )
            workflow.checkpoint.pending_cycle_state.clear()
            workflow.mark_prenode_cycle_settled()
            return decision, None
    finally:
        maintainer.current_plan = None
        maintainer.current_execution = None


async def execute_maintenance_decision(
    workflow: ForersiMaintainWorkflow,
    revision: TaskRevision,
    decision: MaintenanceTurnDecision,
    *,
    workspace_id: str = "forersi-maintain-workspace",
    maintainer: MaintainerAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Apply `Maintainer` decision and run 2-pass blind `Checker` verification on promotion/finish."""
    if decision.action == "continue_iteration":
        return False, ("continue_iteration",)
    maintainer_name = maintainer.agent_name if maintainer is not None else "maintainer"
    maintainer_model = (
        maintainer.agent_runtime.agent_config.model if maintainer is not None else None
    )
    base_repo = (
        Path(workflow.checkpoint.repository_root)
        if (
            workflow.checkpoint.repository_root
            and Path(workflow.checkpoint.repository_root).is_dir()
        )
        else None
    )

    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        cand = workflow.exploration_pool.get(decision.candidate_id)
        retired_fp: str | None = None
        if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
            worktree_path = Path(cand.code_workspace_path)
            retired_fp = await asyncio.to_thread(compute_workspace_fingerprint, worktree_path)
            patch_target = (
                workflow.exploration_pool.item_directory(decision.candidate_id, cand.name)
                / "workspace.patch"
            )
            parent_checkout = (
                await asyncio.to_thread(resolve_parent_worktree_path, workflow, worktree_path, cand)
                or base_repo
            )
            await asyncio.to_thread(
                archive_retired_workspace,
                worktree_path,
                patch_target,
                base_checkout=parent_checkout,
            )
            await asyncio.to_thread(remove_provisioned_workspace, worktree_path, base_repo)
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="retired",
            verified_workspace_fingerprint=retired_fp or cand.verified_workspace_fingerprint,
            checker_name=maintainer_name,
            checker_model=maintainer_model,
            experiment_result="failed",
            experiment_summary=decision.experiment_summary or "Retired repository candidate.",
            analysis_summary=decision.analysis_summary,
            record_entry=f"\n## Retired by Maintainer\n\n{decision.analysis_summary}\n",
        )
        if workflow.checkpoint.active_candidate_id == decision.candidate_id:
            workflow.checkpoint.active_candidate_id = None
        if maintainer is not None and maintainer.active_candidate_id == decision.candidate_id:
            maintainer.active_candidate_id = None
        await asyncio.to_thread(
            refresh_maintenance_codebase_hotspots,
            workflow,
            maintainer,
        )
        workflow.notify_knowledge_curation_progress()
        return False, ("candidate_retired_continue",)

    if decision.action == "promote_candidate":
        assert decision.candidate_id is not None
        cand = workflow.exploration_pool.get(decision.candidate_id)
        prior_status = cand.status
        worktree_path = (
            Path(cand.code_workspace_path)
            if cand.code_workspace_path
            else (base_repo or workflow.session_directory)
        )
        parent_wt = await asyncio.to_thread(
            resolve_parent_worktree_path,
            workflow,
            worktree_path,
            cand,
        )
        patch_path: Path | None = None
        if cand.code_workspace_path and worktree_path.is_dir():
            patch_path = (
                workflow.exploration_pool.item_directory(decision.candidate_id, cand.name)
                / "workspace.patch"
            )
            await asyncio.to_thread(
                archive_retired_workspace,
                worktree_path,
                patch_path,
                base_checkout=parent_wt or base_repo,
            )
        workflow.exploration_pool.update(decision.candidate_id, status="pending_confirmation")
        prior_stage = workflow.checkpoint.current_stage
        workflow.checkpoint.current_stage = MaintainStep.BLIND_CHECK.value
        workflow.checkpoint.blind_check_candidate_id = decision.candidate_id
        workflow.save_checkpoint()
        if maintainer is not None:
            maintainer.awaiting_blind_check = True
            maintainer.blind_check_candidate_id = decision.candidate_id
        workflow.publish_agent_states()
        try:
            active_checker, verdict = await workflow.run_resilient_checker_turn(
                workspace_id,
                lambda ch: run_blind_check_passes(
                    ch,
                    revision,
                    decision=decision,
                    candidate=cand,
                ),
                explicit_checker=checker,
                retry_delay_seconds=20.0,
            )
        except BaseException:
            # Stage: restore prior status before propagating cancellation or fault.
            fallback_status = (
                prior_status if prior_status != "pending_confirmation" else "exploring"
            )
            workflow.exploration_pool.update(decision.candidate_id, status=fallback_status)
            raise
        finally:
            workflow.checkpoint.blind_check_candidate_id = None
            workflow.checkpoint.current_stage = prior_stage
            workflow.save_checkpoint()
            if maintainer is not None:
                maintainer.awaiting_blind_check = False
                maintainer.blind_check_candidate_id = None
            workflow.publish_agent_states()

        checker_name = active_checker.agent_name
        checker_model = active_checker.agent_runtime.agent_config.model
        if not verdict.approved:
            workflow.checkpoint.zero_code_disproofs.pop(decision.candidate_id, None)
            if verdict.rejection_kind == "premise_or_bloat":
                workflow.record_checker_directional_rejection(
                    decision.candidate_id,
                    verdict.reason,
                )
                if cand.code_workspace_path and worktree_path.is_dir():
                    resolved_wt = worktree_path.resolve()
                    base_rev = await asyncio.to_thread(
                        resolve_worktree_base_revision,
                        workflow,
                        resolved_wt,
                        cand,
                    )
                    await asyncio.to_thread(
                        reset_maintenance_worktree_to_base,
                        resolved_wt,
                        parent_base=parent_wt,
                        git_base=base_rev,
                    )
                    await asyncio.to_thread(
                        refresh_maintenance_codebase_hotspots,
                        workflow,
                        maintainer,
                    )
                workflow.checkpoint.pending_cycle_state.clear()
                workflow.checkpoint.completed_slice_ids.clear()
                workflow.exploration_pool.update(
                    decision.candidate_id,
                    status="exploring",
                    checker_name=checker_name,
                    checker_model=checker_model,
                    record_entry=(
                        "\n## Blind Checker Review (PREMISE/BLOAT RESET)\n\n"
                        "Archived rejected diff, hard-reset candidate worktree, and rotated "
                        f"`Maintainer`.\n\n{verdict.reason}\n"
                    ),
                )
                if maintainer is not None:
                    archive_and_clear_seat_scratchpad(
                        workflow.session_directory,
                        maintainer.get_full_name(),
                        reason=f"Blind Checker premise/bloat reset on #{decision.candidate_id}",
                    )
                    await maintainer.reset_conversation(preserve_heritage=False)
                reason_lines = [
                    line.rstrip() for line in verdict.reason.strip().splitlines() if line.strip()
                ][:16]
                patch_hint = f" (`{patch_path}`)" if patch_path and patch_path.is_file() else ""
                workflow.checkpoint.pending_feedback = (
                    f"Blind review found a premise or bloat issue on #{decision.candidate_id}, so "
                    f"I archived the rejected diff{patch_hint}, reset the worktree, and cleared the "
                    "prior conversation. Please re-derive from blank-slate primary evidence:\n"
                    + "\n".join(reason_lines)
                )
                return False, ("checker_premise_reset_requested",)

            workflow.exploration_pool.update(
                decision.candidate_id,
                status="exploring",
                checker_name=checker_name,
                checker_model=checker_model,
                record_entry=f"\n## Blind Checker Review (REWORK REQUESTED)\n\n{verdict.reason}\n",
            )
            notice = (
                f"Blind review asked for rework on #{decision.candidate_id} before promotion: "
                f"{verdict.reason}"
            )
            workflow.checkpoint.pending_feedback = (
                f"{workflow.checkpoint.pending_feedback}\n\n{notice}"
                if workflow.checkpoint.pending_feedback
                else notice
            )
            return False, ("checker_rework_requested",)

        notes_md = (
            "\n\n### Non-Blocking Follow-up Notes\n\n"
            + "\n".join(f"- {note}" for note in verdict.followup_notes)
            if verdict.followup_notes
            else ""
        )
        verified_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, worktree_path)
            if cand.code_workspace_path and worktree_path.is_dir()
            else cand.verified_workspace_fingerprint
        )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            verified_workspace_fingerprint=verified_fp,
            experimenter_name=maintainer_name,
            experimenter_model=maintainer_model,
            checker_name=checker_name,
            checker_model=checker_model,
            experiment_result="succeeded",
            experiment_summary=decision.experiment_summary or "Verified ForeRSI milestone.",
            analysis_summary=decision.analysis_summary,
            record_entry=(
                f"\n## Blind Checker Review (APPROVED)\n\n{verdict.reason}{notes_md}\n\n"
                f"### Maintainer Summary\n\n{decision.analysis_summary}\n"
            ),
        )
        if workflow.checkpoint.active_candidate_id == decision.candidate_id:
            workflow.checkpoint.active_candidate_id = None
        if maintainer is not None and maintainer.active_candidate_id == decision.candidate_id:
            maintainer.active_candidate_id = None
        await asyncio.to_thread(
            refresh_maintenance_codebase_hotspots,
            workflow,
            maintainer,
        )
        workflow.notify_knowledge_curation_progress()
        stop_cond = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
        if stop_cond or decision.finalize_session:
            await workflow.knowledge_live_sidecar.flush_tail_before_closeout()
            approved_closeout, _ = await workflow.await_coordinator_closeout_verdict(
                candidate_id=decision.candidate_id,
                stop_condition=stop_cond,
                evidence=verdict.reason,
                summary=(
                    f"Blind maintenance Checker approved closeout on candidate `#{decision.candidate_id}`"
                    + (f" (`{stop_cond}`)" if stop_cond else "")
                    + f": {verdict.reason}"
                ),
            )
            if approved_closeout:
                return True, ()
            return False, ("coordinator_closeout_rejected",)
        if workflow.is_resident_coordinator_enabled() and not workflow.watchdog_sidecar_running:
            workflow.emit_coordinator_event(
                kind="checkpoint_review",
                source="maintain-blind-checker",
                candidate_id=decision.candidate_id,
                coalesce_key="stage_checkpoint",
                summary=(
                    f"Promoted maintenance candidate `#{decision.candidate_id}` to `mature`: "
                    f"{verdict.reason}"
                ),
            )
        return False, ("candidate_promoted_continue",)

    target_candidate = resolve_finish_target_candidate(workflow, decision.candidate_id)
    finish_blind_cid = (
        target_candidate.exploration_id
        if target_candidate is not None
        else (
            (decision.candidate_id or "").strip().lstrip("#")
            or (BASELINE_ID if not workflow.exploration_pool.is_empty() else None)
        )
    )
    prior_stage = workflow.checkpoint.current_stage
    workflow.checkpoint.current_stage = MaintainStep.BLIND_CHECK.value
    workflow.checkpoint.blind_check_candidate_id = finish_blind_cid
    workflow.save_checkpoint()
    if maintainer is not None:
        maintainer.awaiting_blind_check = True
        maintainer.blind_check_candidate_id = finish_blind_cid
    workflow.publish_agent_states()
    try:
        _, verdict = await workflow.run_resilient_checker_turn(
            workspace_id,
            lambda ch: run_blind_check_passes(
                ch,
                revision,
                decision=decision,
                candidate=target_candidate,
            ),
            explicit_checker=checker,
            retry_delay_seconds=20.0,
        )
    finally:
        workflow.checkpoint.blind_check_candidate_id = None
        workflow.checkpoint.current_stage = prior_stage
        workflow.save_checkpoint()
        if maintainer is not None:
            maintainer.awaiting_blind_check = False
            maintainer.blind_check_candidate_id = None
        workflow.publish_agent_states()
    if not verdict.approved:
        notice = f"Blind review did not approve finishing the session yet: {verdict.reason}"
        workflow.checkpoint.pending_feedback = (
            f"{workflow.checkpoint.pending_feedback}\n\n{notice}"
            if workflow.checkpoint.pending_feedback
            else notice
        )
        return False, ("checker_finish_rejected",)
    stop_cond = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    finish_cid = (
        target_candidate.exploration_id if target_candidate is not None else decision.candidate_id
    )
    await workflow.knowledge_live_sidecar.flush_tail_before_closeout()
    approved_closeout, _ = await workflow.await_coordinator_closeout_verdict(
        candidate_id=finish_cid,
        stop_condition=stop_cond,
        evidence=verdict.reason,
        summary=(
            "Blind maintenance Checker approved final session closeout"
            + (f" on `#{finish_cid}`" if finish_cid else "")
            + (f" (`{stop_cond}`)" if stop_cond else "")
            + f": {verdict.reason}"
        ),
    )
    if approved_closeout:
        return True, ()
    return False, ("coordinator_closeout_rejected",)


async def run_blind_check_passes(
    checker: CheckerAgent,
    revision: TaskRevision,
    *,
    decision: MaintenanceTurnDecision,
    candidate: ExplorationItem | None,
) -> MaintenanceCheckDecision:
    """Execute a fresh-context zero-poisoning 2-pass blind review (`Pass 1` + `Pass 2`)."""
    workflow = checker.workflow
    await checker.reset_conversation()
    checker.active_candidate_id = (
        candidate.exploration_id
        if candidate is not None
        else workflow.checkpoint.blind_check_candidate_id
    )
    workflow.publish_agent_states()
    try:
        active_mode = workflow.checkpoint.active_mode
        cand_wt = (
            Path(candidate.code_workspace_path).resolve()
            if (
                candidate is not None
                and candidate.code_workspace_path
                and Path(candidate.code_workspace_path).is_dir()
            )
            else None
        )
        repo_root = Path(workflow.checkpoint.repository_root or str(Path.cwd())).resolve()
        audit_base = cand_wt or repo_root
        intent_path, grad_paths, principle_paths = build_maintain_shared_context(
            workflow,
            audit_base,
        )
        base_rev, _, ledger = await asyncio.to_thread(
            compute_candidate_change_ledger,
            workflow,
            audit_base,
            candidate,
        )
        orphans = (
            await asyncio.to_thread(scan_orphan_new_files, audit_base, git_base=base_rev)
            if active_mode == "evolve"
            else []
        )
        zero_code = bool(active_mode == "evolve" and not ledger.has_code_or_doc_changes)
        disproof = (
            workflow.checkpoint.zero_code_disproofs.get(candidate.exploration_id)
            if candidate is not None and candidate.exploration_id
            else None
        )
        blind_header = await asyncio.to_thread(
            build_maintain_blind_check_header,
            workflow,
            change_ledger_headline=ledger.format_headline(),
            candidate=candidate,
            orphan_new_files=orphans,
        )
        common_ctx: dict[str, object] = {
            "change_ledger_headline": ledger.format_headline(),
            "is_zero_code_closure": zero_code,
            "zero_code_disproof": disproof,
            "maintenance_mode": active_mode,
            "candidate": candidate,
            "repository_root": str(repo_root),
            "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
            "confirmed_stop_condition": decision.confirmed_stop_condition,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
        }
        effective_report_path: str | None = decision.report_path
        if effective_report_path is None and active_mode in ("audit", "review_pr"):
            maintainer_reports = await asyncio.to_thread(workflow.published_maintainer_reports)
            if maintainer_reports:
                effective_report_path = str(maintainer_reports[-1].resolve())
        pass1_ctx: dict[str, object] = {
            **common_ctx,
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": intent_path if intent_path.is_file() else None,
            "graduation_paths": grad_paths,
            "coordinator_transcript_paths": coordinator_transcript_paths(
                workflow.session_directory
            ),
            "principle_paths": principle_paths,
            "is_finish": decision.action == "finish",
            "report_path": (
                effective_report_path if active_mode in ("audit", "review_pr") else None
            ),
            "orphan_new_files": orphans,
            "planned_slices": workflow.checkpoint.planned_slices,
            "completed_slice_ids": workflow.checkpoint.completed_slice_ids,
            "external_primary_references": workflow.checkpoint.external_primary_references,
            "readonly_prototype_path": workflow.checkpoint.readonly_prototype_path,
            "step_tool": BlindTechnicalReview.tool_name,
        }
        user_header = workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": checker.workgroup.workgroup_name,
                "viewer_member": checker.get_full_name(),
                "include_shared_messages": False,
            },
        )
        pass1_prompt = merge_prompts(
            [
                blind_header,
                workflow.render_role_prompt("checker/pass1_technical.j2", pass1_ctx),
                user_header,
            ]
        )
        pass1 = await checker.ask(
            pass1_prompt,
            BlindTechnicalReview,
            step="pass1_blind_technical_review",
            validate=lambda item: asyncio.to_thread(
                validate_blind_technical_review,
                workflow,
                item,
                base_directory=audit_base,
            ),
            retry_prompt=(
                "Your visible Pass-1 analysis is already in context: address any validation item "
                f"above and call `{BlindTechnicalReview.tool_name}` directly now without "
                "repeating prior reads or prose."
            ),
        )
        pass2_ctx: dict[str, object] = {
            **common_ctx,
            "pass1_blocking_defects": pass1.blocking_defects,
            "pass1_followup_notes": pass1.followup_notes,
            "step_tool": MaintenanceCheckDecision.tool_name,
        }
        return await checker.ask(
            workflow.render_role_prompt("checker/pass2_verdict.j2", pass2_ctx),
            MaintenanceCheckDecision,
            step="pass2_craft_and_verdict",
            validate=lambda item: asyncio.to_thread(
                validate_maintenance_check,
                workflow,
                item,
                pass1=pass1,
                base_directory=audit_base,
                inspected_paths=pass1.complete_modules_read,
                is_zero_code_closure=zero_code,
            ),
            retry_prompt=(
                "Your visible Pass-2 analysis is already in context: address any validation item "
                f"above and call `{MaintenanceCheckDecision.tool_name}` directly now without "
                "repeating prior checks or prose."
            ),
        )
    finally:
        checker.active_candidate_id = None
        workflow.publish_agent_states()


# ------------------------------------------------------------------
# Read-only candidate resolution, working register, and line-footprint helpers
# ------------------------------------------------------------------


async def _replace_maintainer_onto_successor_seat(
    workflow: ForersiMaintainWorkflow,
    maintainer: MaintainerAgent,
    *,
    reason: str,
) -> str:
    """Retire a faulted `Maintainer` onto its generational seat successor (`maintainer-1-2`) with Turn-1 handoff."""
    prior_full = maintainer.get_full_name()
    active_cid = maintainer.active_candidate_id or workflow.checkpoint.active_candidate_id
    active_wt = resolve_active_maintainer_worktree(maintainer) if active_cid else None
    workgroup = maintainer.workgroup
    relay_briefing = (
        build_slice_relay_turn1_briefing(
            workflow,
            candidate_id=active_cid,
            worktree_path=active_wt,
            summary_of_evidence=(
                f"Recovered after fault on `{prior_full}`; continue frozen slices on "
                f"preserved worktree `{active_wt}`."
            ),
            active_member=prior_full,
        )
        if active_cid and active_wt is not None
        else None
    )
    successor_name = await retire_agent_onto_successor_seat(
        maintainer,
        reason=reason,
        briefing=relay_briefing,
        planned=False,
    )
    workflow.set_saved_lead_agent_name(successor_name)
    workgroup.saved_agent_names[MaintainerAgent.role_name] = successor_name
    workflow.save_checkpoint()
    workflow.publish_agent_states()
    return successor_name


def resolve_finish_target_candidate(
    workflow: ForersiMaintainWorkflow,
    requested_candidate_id: str | None,
) -> ExplorationItem | None:
    """Resolve the `mature` derived candidate worktree audited by `Checker` on `action='finish'`."""
    if requested_candidate_id:
        clean_id = requested_candidate_id.strip().lstrip("#")
        if clean_id and clean_id != BASELINE_ID:
            with suppress(FileNotFoundError):
                chosen = workflow.exploration_pool.get(clean_id)
                if chosen.status == "mature":
                    return chosen
    mature_candidates = [
        item
        for item in workflow.exploration_pool.list()
        if item.exploration_id != BASELINE_ID and item.status == "mature"
    ]
    return mature_candidates[-1] if mature_candidates else None


def attach_maintain_register_tail(
    maintainer: MaintainerAgent,
    step_prompt: str,
    *,
    repo_root: Path,
    step_name: str,
    feedback: str | None = None,
    planned: Sequence[PlannedMaintenanceSlice] = (),
    completed: Sequence[str] = (),
    defects: Sequence[str] = (),
    touched: Sequence[str | Path] = (),
) -> str:
    """Update `working_register.md` in place and append the live working register reminder to `step_prompt`."""
    workflow = maintainer.workflow
    active_wt = (
        resolve_active_maintainer_worktree(maintainer)
        if maintainer.active_candidate_id
        else repo_root
    )
    effective_touched: list[str | Path] = list(touched)
    base_rev = (
        resolve_worktree_base_revision(workflow, active_wt)
        if active_wt.is_dir() and (active_wt / ".git").exists()
        else None
    )
    if not effective_touched and active_wt.is_dir() and (active_wt / ".git").exists():
        parent_wt = resolve_parent_worktree_path(workflow, active_wt)
        effective_touched = list(
            discover_git_changed_paths(
                active_wt,
                git_base=base_rev,
                parent_directory=parent_wt,
            )
        )
    planned_target_paths = [mod for slice_item in planned for mod in slice_item.target_modules]
    footprint_rows = compute_maintain_module_footprint_rows(
        active_wt,
        base_rev=base_rev,
        planned_slices=planned,
        touched_paths=effective_touched,
    )
    steers = [feedback] if feedback else []
    return append_working_register_reminder(
        step_prompt,
        workflow.session_directory,
        active_step=step_name,
        active_member=maintainer.get_full_name(),
        compaction_events=maintainer.observed_compaction_events,
        compaction_reanchor_due=(
            maintainer.reanchor_due or step_name == MaintainStep.SETTLE_TURN.value
        ),
        latest_steers=steers,
        dynamic_sections=build_maintain_register_sections(
            workflow,
            maintainer,
            planned_slices=planned,
            completed_slice_ids=completed,
            unresolved_defects=defects,
            footprint_rows=footprint_rows,
        ),
        touched_paths=effective_touched,
        planned_paths=planned_target_paths,
        active_workspace=active_wt,
        repository_root=repo_root,
        default_topics=("code_style", "code_review"),
    )


def build_maintain_register_sections(
    workflow: ForersiMaintainWorkflow,
    maintainer: MaintainerAgent,
    *,
    planned_slices: Sequence[PlannedMaintenanceSlice],
    completed_slice_ids: Sequence[str],
    unresolved_defects: Sequence[str] = (),
    footprint_rows: Sequence[str] = (),
) -> list[tuple[str, list[str]]]:
    """Build non-compressed frozen-slice and worktree status sections for `working_register.md`."""
    sections: list[tuple[str, list[str]]] = []
    state_rows: list[str] = [
        f"- Active mode: `{workflow.checkpoint.active_mode}` | scope: `{workflow.checkpoint.active_scope}`",
        f"- Active candidate: `{maintainer.active_candidate_id or 'none'}` | remote PR actions authorized: `{workflow.checkpoint.allow_remote_pr_actions}`",
    ]
    if maintainer.active_candidate_id:
        active_wt = resolve_active_maintainer_worktree(maintainer)
        state_rows.append(f"- Active worktree checkout: `{active_wt}`")
    sections.append(("Active Maintenance Worktree & Exclusive Scope", state_rows))

    if planned_slices:
        completed_set = set(completed_slice_ids)
        slice_rows: list[str] = []
        for item in planned_slices:
            marker = "DONE" if item.slice_id in completed_set else "PENDING"
            modules = ", ".join(f"`{mod}`" for mod in item.target_modules)
            slice_rows.append(
                f"- [{marker}] `{item.slice_id}` ({item.expected_net_direction}): "
                f"modules={modules} | fast probe: `{item.fast_probe_command}`"
            )
        sections.append(("Frozen Maintenance Slices & Fast Probes", slice_rows))

    if footprint_rows:
        sections.append(
            (
                "Touched & Planned Module Line-Count Footprint (Base -> Current)",
                list(footprint_rows),
            )
        )

    clean_defects = [defect.strip() for defect in unresolved_defects if defect and defect.strip()]
    if clean_defects:
        sections.append(
            (
                "Unresolved Slice Defects / Carryover Pitfalls",
                [f"- {defect}" for defect in clean_defects],
            )
        )
    return sections


def compute_maintain_module_footprint_rows(
    worktree_root: Path,
    *,
    base_rev: str | None,
    planned_slices: Sequence[PlannedMaintenanceSlice],
    touched_paths: Sequence[str | Path],
) -> list[str]:
    """Build objective `base_lines -> current_lines (+delta)` footprint rows with zero magic thresholds."""
    if not worktree_root.is_dir():
        return []
    candidate_rels: set[str] = set()
    for slice_item in planned_slices:
        for mod in slice_item.target_modules:
            cleaned = mod.strip().lstrip("./")
            if cleaned and (worktree_root / cleaned).is_file():
                candidate_rels.add(cleaned)
    for raw_p in touched_paths:
        p = Path(raw_p)
        resolved = p if p.is_absolute() else (worktree_root / p)
        if resolved.is_file():
            with suppress(ValueError):
                candidate_rels.add(
                    resolved.resolve().relative_to(worktree_root.resolve()).as_posix()
                )

    if not candidate_rels:
        src_root = worktree_root / "src"
        if not src_root.is_dir():
            return []
        sized: list[tuple[int, str]] = []
        for py_file in src_root.rglob("*.py"):
            with suppress(OSError, ValueError):
                lines_now = py_file.read_bytes().count(b"\n")
                rel = py_file.resolve().relative_to(worktree_root.resolve()).as_posix()
                sized.append((lines_now, rel))
        sized.sort(reverse=True)
        return [
            f"- `{rel}`: `{lines_now}` lines (repository largest modules reference)"
            for lines_now, rel in sized[:8]
        ]

    rev = (base_rev or "HEAD").strip() or "HEAD"
    deltas = compute_touched_file_line_deltas(
        worktree_root,
        diff_target=rev,
        changed_rel_paths=sorted(candidate_rels),
    )
    rows: list[str] = []
    for rel, base_lines, cur_lines, state_tag in deltas[:16]:
        delta = cur_lines - base_lines
        if state_tag == "new":
            rows.append(f"- `{rel}`: `0 -> {cur_lines}` lines (`+{cur_lines}` new)")
        elif state_tag == "deleted":
            rows.append(f"- `{rel}`: `{base_lines} -> 0` lines (`{delta}` deleted)")
        else:
            rows.append(f"- `{rel}`: `{base_lines} -> {cur_lines}` lines (`{delta:+d}`)")
    return rows
