# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pass blind `Checker` orchestration, decision settlement, and working-register projection for `forersi-maintain`.

Separates post-settlement candidate promotion/retirement, zero-context 2-pass blind verification,
and working-register line-footprint projection from the main `MAINTAIN_STATE_GRAPH` driver loop in
`maintenance_loop.py`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    coordinator_transcript_paths,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.handoffs.register import (
    append_working_register_reminder,
    archive_and_clear_seat_scratchpad,
)
from forersi.workflow_runtimes.monitoring.host_pulse import compute_touched_file_line_deltas
from forersi.workflow_runtimes.workspaces.patches import archive_retired_workspace
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    remove_provisioned_workspace,
)

from .state_machine import (
    MaintainStep,
    build_maintain_blind_check_header,
    scan_orphan_new_files,
)
from .tools import (
    CheckerAgent,
    MaintainerAgent,
)
from .validators import (
    BlindTechnicalReview,
    MaintenanceCheckDecision,
    MaintenanceTurnDecision,
    PlannedMaintenanceSlice,
    build_maintain_shared_context,
    validate_blind_technical_review,
    validate_maintenance_check,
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
    "attach_maintain_register_tail",
    "build_maintain_register_sections",
    "compute_maintain_module_footprint_rows",
    "execute_maintenance_decision",
    "resolve_finish_target_candidate",
    "run_blind_check_passes",
]


# ------------------------------------------------------------------
# Post-settlement decision execution and 2-pass blind Checker
# ------------------------------------------------------------------


async def execute_maintenance_decision(
    workflow: ForersiMaintainWorkflow,
    revision: TaskRevision,
    decision: MaintenanceTurnDecision,
    *,
    workspace_id: str = "forersi-maintain-workspace",
    maintainer: MaintainerAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Apply `Maintainer` decision and run 2-pass blind `Checker` verification on promotion/finish.

    Called by `run_maintenance_subflow` after Stage-3 `SETTLE_TURN` completes. Returns
    `(session_finished, next_wake_reasons)` and preserves prior candidate status on interruption.

    Decision settlement flow:
        continue_iteration --> return (False, ("continue_iteration",))
        retire_candidate   --> archive patch + remove worktree + status="retired"
        promote_candidate  --> archive patch + pending_confirmation --> 2-pass BLIND_CHECK
                                 +-- approved          --> status="mature" (+ closeout check)
                                 +-- premise_or_bloat  --> reset worktree + reset Maintainer
                                 +-> local_defect      --> status="exploring" + rework feedback
        finish             --> 2-pass BLIND_CHECK on mature target or audit report
                                 +-- approved --> Coordinator closeout verification
                                 +-> rejected --> rework feedback
    """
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
        pre_check_fp: str | None = None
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
            pre_check_fp = await asyncio.to_thread(compute_workspace_fingerprint, worktree_path)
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
            # Stage: restore prior status before propagating cancellation or fault without
            # resurrecting a candidate that was retired out-of-band.
            fallback_status = (
                prior_status if prior_status != "pending_confirmation" else "exploring"
            )
            with suppress(FileNotFoundError):
                if workflow.exploration_pool.get(decision.candidate_id).status == "pending_confirmation":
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

        latest_cand: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            latest_cand = workflow.exploration_pool.get(decision.candidate_id)
        if latest_cand is None or latest_cand.status == "retired":
            return False, ("candidate_retired_during_blind_check",)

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
        post_check_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, worktree_path)
            if cand.code_workspace_path and worktree_path.is_dir()
            else cand.verified_workspace_fingerprint
        )
        if pre_check_fp is not None and post_check_fp != pre_check_fp:
            drift_notice = (
                f"Candidate #{decision.candidate_id} worktree fingerprint changed during blind "
                f"review (`{pre_check_fp}` -> `{post_check_fp}`); promotion blocked until the "
                "worktree is stabilized and re-verified cleanly."
            )
            workflow.exploration_pool.update(
                decision.candidate_id,
                status="exploring",
                checker_name=checker_name,
                checker_model=checker_model,
                record_entry=f"\n## Blind Checker Review (FINGERPRINT DRIFT BLOCKED)\n\n{drift_notice}\n",
            )
            workflow.checkpoint.pending_feedback = (
                f"{workflow.checkpoint.pending_feedback}\n\n{drift_notice}"
                if workflow.checkpoint.pending_feedback
                else drift_notice
            )
            return False, ("worktree_fingerprint_drifted_during_blind_check",)
        verified_fp = post_check_fp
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
    target_wt: Path | None = (
        Path(target_candidate.code_workspace_path).resolve()
        if (
            target_candidate is not None
            and target_candidate.code_workspace_path
            and Path(target_candidate.code_workspace_path).is_dir()
        )
        else None
    )
    pre_finish_fp: str | None = None
    if target_candidate is not None and target_wt is not None:
        pre_finish_fp = await asyncio.to_thread(compute_workspace_fingerprint, target_wt)
        if (
            target_candidate.verified_workspace_fingerprint
            and pre_finish_fp != target_candidate.verified_workspace_fingerprint
        ):
            drift_notice = (
                f"Mature candidate #{target_candidate.exploration_id} worktree drifted on disk "
                f"after promotion (`{target_candidate.verified_workspace_fingerprint}` -> "
                f"`{pre_finish_fp}`); finish blocked until the worktree is re-verified."
            )
            workflow.checkpoint.pending_feedback = (
                f"{workflow.checkpoint.pending_feedback}\n\n{drift_notice}"
                if workflow.checkpoint.pending_feedback
                else drift_notice
            )
            return False, ("mature_worktree_fingerprint_drifted",)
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
    if pre_finish_fp is not None and target_wt is not None:
        post_finish_fp = await asyncio.to_thread(compute_workspace_fingerprint, target_wt)
        if post_finish_fp != pre_finish_fp:
            drift_notice = (
                f"Candidate #{finish_blind_cid} worktree fingerprint changed during closeout "
                f"blind review (`{pre_finish_fp}` -> `{post_finish_fp}`); finish blocked."
            )
            workflow.checkpoint.pending_feedback = (
                f"{workflow.checkpoint.pending_feedback}\n\n{drift_notice}"
                if workflow.checkpoint.pending_feedback
                else drift_notice
            )
            return False, ("worktree_fingerprint_drifted_during_blind_check",)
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
    """Execute a fresh-context zero-poisoning 2-pass blind review (`Pass 1` + `Pass 2`).

    Called by `execute_maintenance_decision` via `workflow.run_resilient_checker_turn`. Resets
    `checker` to zero prior history, withholds author prose in `evolve` mode, and guarantees
    `checker.active_candidate_id` is cleared on exit.
    """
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
