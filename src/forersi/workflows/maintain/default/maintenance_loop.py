# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative `MAINTAIN_STATE_GRAPH` main execution loop and clean slice-relay driver.

Owns the outer maintenance subflow loop (`run_maintenance_subflow`), single-cycle stage progression
(`run_maintainer_graph_cycle`), and fault-recovery seat rotation. Post-settlement decision execution,
2-pass blind `Checker` verification, and working-register projection live in `blind_check.py`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.base_agent import AgentState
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
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.workflow_check.hygiene import find_stray_build_artifacts

from .blind_check import (
    attach_maintain_register_tail,
    execute_maintenance_decision,
)
from .state_machine import (
    MAINTAIN_STATE_GRAPH,
    MaintainStep,
    build_slice_relay_turn1_briefing,
    load_planned_slices,
)
from .tools import (
    CheckerAgent,
    MaintainerAgent,
    create_maintenance_candidate,
)
from .validators import (
    MaintenanceTurnDecision,
    ScopeAndDesignPlan,
    SliceExecutionReport,
    build_maintain_shared_context,
    commit_maintenance_turn,
    validate_scope_and_design_plan,
    validate_slice_execution,
)
from .worktree import (
    refresh_maintenance_codebase_hotspots,
    resolve_active_maintainer_worktree,
)

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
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
    """Drive `SCOPE_AND_DESIGN` -> `IMPLEMENT_SLICE_AND_VERIFY` (or relay) -> `SETTLE_TURN`.

    Called by `run_maintenance_subflow`. Persists cycle step checkpoints and frozen plan files so
    pauses or crashes resume cleanly without repeating finished stages; clears ephemeral plan and
    execution pointers on exit.
    """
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
    refresh_stage1 = maintainer.principles_refresh_reason(MaintainStep.SCOPE_AND_DESIGN.value)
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
        "principles_refresh_due": refresh_stage1 is not None,
        "principles_refresh_reason": refresh_stage1 or "",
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
                    refresh_exec = maintainer.principles_refresh_reason(
                        MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value
                    )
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
                            "principles_refresh_due": refresh_exec is not None,
                            "principles_refresh_reason": refresh_exec or "",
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
            refresh_settle = maintainer.principles_refresh_reason(MaintainStep.SETTLE_TURN.value)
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
                    "principles_refresh_due": refresh_settle is not None,
                    "principles_refresh_reason": refresh_settle or "",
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
