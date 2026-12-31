# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative 2-state `MAINTAIN_STATE_GRAPH` loop and tamper-checked zero-history blind `Checker`."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.coordinator_agent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint

from .tools import (
    CheckerAgent,
    MaintainerAgent,
    MaintenanceCheckDecision,
    MaintenanceTurnDecision,
    commit_maintenance_turn,
    create_maintenance_candidate,
    validate_maintenance_check,
)
from .worktree import (
    archive_and_retire_candidate,
    compute_candidate_change_ledger,
    discover_upstream_issues_paths,
    reset_maintenance_worktree_to_base,
    resolve_parent_worktree_path,
    resolve_worktree_base_revision,
)

if TYPE_CHECKING:
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "MAINTAIN_STATE_GRAPH",
    "MaintainStep",
    "execute_maintenance_decision",
    "run_blind_check",
    "run_maintenance_subflow",
]


class MaintainStep(StrEnum):
    """Minimal 2-state maintenance graph: isolated worktree execution and tamper-proof blind review."""

    WORK = "work"
    BLIND_CHECK = "blind_check"


MAINTAIN_STATE_GRAPH: StateGraph[MaintainStep] = StateGraph(
    "forersi-maintain/maintainer",
    (
        StepSpec(
            MaintainStep.WORK,
            "Verify upstream_issues.md firsthand, implement Pass-0 net-subtractive fix in isolated Git worktree, run verify_local.py, and submit turn.",
            "maintainer/work.j2",
            frozenset({MaintenanceTurnDecision.tool_name}),
            frozenset({MaintainStep.WORK, MaintainStep.BLIND_CHECK}),
        ),
        StepSpec(
            MaintainStep.BLIND_CHECK,
            "Zero-history blind Checker audit verifying pre/post worktree git fingerprint.",
            None,
            frozenset(),
            frozenset({MaintainStep.WORK}),
        ),
    ),
    reset_origins=frozenset({MaintainStep.WORK}),
)


def _shared_prompt_ctx(
    workflow: ForersiMaintainWorkflow, revision: TaskRevision, *, principle_root: Path
) -> dict[str, object]:
    repo_root = Path(workflow.checkpoint.repository_root or str(Path.cwd())).resolve()
    return {
        "revision": revision.revision_number,
        "task_file": revision.revision_file_path.resolve(),
        "operator_intent_path": operator_intent_file_path(workflow.session_directory),
        "upstream_issues_paths": [
            str(p) for p in discover_upstream_issues_paths(workflow, repo_root)
        ],
        "principle_paths": [
            str(p)
            for p in resolve_principle_paths(
                ("code_style", "doc_style", "code_review"), repository_root=principle_root
            )
        ],
        "repository_root": str(repo_root),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
        "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
    }


async def run_maintenance_subflow(workflow: ForersiMaintainWorkflow, workspace_id: str) -> None:
    """Drive `MAINTAIN_STATE_GRAPH`: verify `upstream_issues.md` -> isolated worktree -> `verify_local.py` -> blind `Checker`."""
    wake_reasons: tuple[str, ...] = ("session_resumed",) if workflow.resume else ("initial_intake",)
    transient_failures = 0
    if workflow.checkpoint.pending_closeout_due:
        approved, _ = await workflow.await_coordinator_closeout_verdict(
            candidate_id=workflow.checkpoint.pending_closeout_candidate_id,
            stop_condition=workflow.checkpoint.pending_closeout_stop_condition,
            evidence=workflow.checkpoint.pending_closeout_evidence
            or "Resumed maintenance closeout.",
            summary=workflow.describe_pending_closeout_request(),
        )
        if approved:
            return
        wake_reasons = ("coordinator_closeout_rejected",)

    while not (workflow.shutting_down or workflow.task.should_stop) and (
        revision := workflow.task.current_task
    ):
        maintainer = await workflow.ensure_lead_member(workspace_id)
        if maintainer.active_candidate_id != workflow.checkpoint.active_candidate_id:
            maintainer.active_candidate_id = workflow.checkpoint.active_candidate_id
        if queued := tuple(workflow.checkpoint.pending_wake_reasons):
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback, workflow.checkpoint.pending_feedback = workflow.checkpoint.pending_feedback, None
        workflow.operator_interrupt.clear()
        completed_turn = False
        try:
            maintainer.refresh_system_prompt()
            repo_root = Path(workflow.checkpoint.repository_root or str(Path.cwd())).resolve()
            workflow.checkpoint.current_stage = MaintainStep.WORK.value
            workflow.save_checkpoint()
            ctx = {
                **_shared_prompt_ctx(workflow, revision, principle_root=repo_root),
                "active_candidate_id": maintainer.active_candidate_id,
                "pool_items": workflow.exploration_pool.list(),
                "workspaces_directory": workflow.workspaces_directory,
                "wake_reasons": wake_reasons,
                "feedback": feedback,
                "compaction_reanchor_due": maintainer.compaction_reanchor_due,
                "create_tool": create_maintenance_candidate.__name__,
                "tool": MaintenanceTurnDecision.tool_name,
            }
            user_hdr = workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": maintainer.workgroup.workgroup_name,
                    "viewer_member": maintainer.get_full_name(),
                },
            )
            decision = await maintainer.ask(
                merge_prompts([user_hdr, workflow.render_role_prompt("maintainer/work.j2", ctx)]),
                MaintenanceTurnDecision,
                step=MaintainStep.WORK.value,
                validate=lambda item, m=maintainer: asyncio.to_thread(
                    commit_maintenance_turn, m, item
                ),
                retry_prompt=f"Call `{MaintenanceTurnDecision.tool_name}` directly now.",
            )
            workflow.checkpoint.review_number += 1
            workflow.save_checkpoint()
            workflow.request_report_refresh()
            finished, next_reasons = await execute_maintenance_decision(
                workflow,
                workflow.task.current_task or revision,
                decision,
                workspace_id=workspace_id,
                maintainer=maintainer,
            )
            transient_failures = 0
            completed_turn = True
        except AgentKickedTurnError:
            workflow.save_checkpoint()
            wake_reasons = ("watchdog_kick_respawn",)
            continue
        except AgentTransientTurnError as err:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Maintenance cycle transient error ({}/{}): {}",
                transient_failures,
                workflow.config.max_attempts,
                err,
            )
            await asyncio.sleep(10.0)
            continue
        except AgentQuotaExhaustedError as quota_err:
            role_cls = (
                CheckerAgent if isinstance(quota_err.agent, CheckerAgent) else MaintainerAgent
            )
            if await workflow.failover_exhausted_agent(quota_err, required_roles=(role_cls,)):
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
                workflow.checkpoint.pending_feedback = (
                    f"{feedback}\n\n{workflow.checkpoint.pending_feedback}"
                    if workflow.checkpoint.pending_feedback
                    else feedback
                )
                workflow.save_checkpoint()

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return
        await workflow.rotate_lead_if_needed(maintainer, next_reasons=next_reasons)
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


async def execute_maintenance_decision(
    workflow: ForersiMaintainWorkflow,
    revision: TaskRevision,
    decision: MaintenanceTurnDecision,
    *,
    workspace_id: str = "forersi-maintain-workspace",
    maintainer: MaintainerAgent | None = None,
    checker: CheckerAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Apply `Maintainer` decision and run tamper-checked zero-history blind `Checker` on promote/finish."""
    if decision.action == "continue_iteration":
        return False, ("continue_iteration",)
    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        await archive_and_retire_candidate(
            workflow,
            decision.candidate_id,
            reason=decision.analysis_summary,
            experiment_summary=decision.experiment_summary,
            maintainer=maintainer,
        )
        return False, ("candidate_retired_continue",)

    target_cid = decision.candidate_id
    if not target_cid and decision.action == "finish":
        mature = [
            it
            for it in workflow.exploration_pool.list()
            if it.exploration_id != BASELINE_ID and it.status == "mature"
        ]
        target_cid = mature[-1].exploration_id if mature else None
    assert target_cid is not None
    cand = workflow.exploration_pool.get(target_cid)
    prior_status = cand.status
    base_repo = (
        Path(workflow.checkpoint.repository_root)
        if workflow.checkpoint.repository_root
        and Path(workflow.checkpoint.repository_root).is_dir()
        else None
    )
    wt_path = (
        Path(cand.code_workspace_path).resolve()
        if cand.code_workspace_path
        else (base_repo or workflow.session_directory)
    )

    if decision.action == "promote_candidate":
        workflow.exploration_pool.update(target_cid, status="pending_confirmation")
    workflow.checkpoint.current_stage, workflow.checkpoint.blind_check_candidate_id = (
        MaintainStep.BLIND_CHECK.value,
        target_cid,
    )
    workflow.save_checkpoint()
    if maintainer is not None:
        maintainer.awaiting_blind_check, maintainer.blind_check_candidate_id = True, target_cid
    workflow.publish_agent_states()
    active_checker: CheckerAgent | None = None
    after_fp: str | None = None
    try:
        before_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, wt_path)
            if wt_path.is_dir()
            else None
        )
        if (
            decision.action == "finish"
            and cand.verified_workspace_fingerprint
            and before_fp != cand.verified_workspace_fingerprint
        ):
            verdict = MaintenanceCheckDecision(
                inspected_files=[str(wt_path)],
                approved=False,
                rejection_kind="premise_or_bloat",
                reason=(
                    f"Worktree git fingerprint changed after promotion "
                    f"(`verified={cand.verified_workspace_fingerprint}` -> `current={before_fp}`); "
                    "re-promote a clean verified candidate before calling `finish`."
                ),
            )
        else:
            active_checker, verdict = await workflow.run_resilient_checker_turn(
                workspace_id,
                lambda ch: run_blind_check(ch, revision, decision=decision, candidate=cand),
                explicit_checker=checker,
                retry_delay_seconds=10.0,
            )
            after_fp = (
                await asyncio.to_thread(compute_workspace_fingerprint, wt_path)
                if wt_path.is_dir()
                else None
            )
            if before_fp is not None and after_fp != before_fp:
                verdict = MaintenanceCheckDecision(
                    inspected_files=[str(wt_path)],
                    approved=False,
                    rejection_kind="premise_or_bloat",
                    reason=f"Worktree git fingerprint mutated during blind review (`before={before_fp}` -> `after={after_fp}`); rejecting unreviewed edits.",
                )
    except BaseException:
        if decision.action == "promote_candidate":
            with suppress(FileNotFoundError):
                if workflow.exploration_pool.get(target_cid).status == "pending_confirmation":
                    workflow.exploration_pool.update(
                        target_cid,
                        status=prior_status
                        if prior_status != "pending_confirmation"
                        else "exploring",
                    )
        raise
    finally:
        workflow.checkpoint.blind_check_candidate_id, workflow.checkpoint.current_stage = (
            None,
            MaintainStep.WORK.value,
        )
        workflow.save_checkpoint()
        if maintainer is not None:
            maintainer.awaiting_blind_check, maintainer.blind_check_candidate_id = False, None
        workflow.publish_agent_states()

    current_cand: ExplorationItem | None = None
    with suppress(FileNotFoundError):
        current_cand = workflow.exploration_pool.get(target_cid)
    if current_cand is None or current_cand.status == "retired":
        if workflow.checkpoint.active_candidate_id == target_cid:
            workflow.checkpoint.active_candidate_id = None
        if maintainer is not None and maintainer.active_candidate_id == target_cid:
            maintainer.active_candidate_id = None
        workflow.checkpoint.pending_feedback = (
            f"Candidate #{target_cid} was retired during blind review; start a fresh candidate."
        )
        return False, ("candidate_retired_continue",)

    if not verdict.approved:
        if decision.action == "promote_candidate":
            if (
                verdict.rejection_kind == "premise_or_bloat"
                and cand.code_workspace_path
                and wt_path.is_dir()
            ):
                parent_wt = await asyncio.to_thread(
                    resolve_parent_worktree_path, workflow, wt_path, cand
                )
                base_rev = await asyncio.to_thread(
                    resolve_worktree_base_revision, workflow, wt_path, cand
                )
                await asyncio.to_thread(
                    reset_maintenance_worktree_to_base,
                    wt_path,
                    parent_base=parent_wt,
                    git_base=base_rev,
                )
            assert active_checker is not None
            workflow.exploration_pool.update(
                target_cid,
                status="exploring",
                checker_name=active_checker.agent_name,
                checker_model=active_checker.agent_runtime.agent_config.model,
                checker_conclusion=verdict.reason,
                record_entry=f"\n## Blind Checker Review (REJECTED: {verdict.rejection_kind})\n\n{verdict.reason}\n",
            )
        workflow.checkpoint.pending_feedback = (
            f"Blind Checker rejected #{target_cid}: {verdict.reason}"
        )
        return False, ("checker_rework_requested",)

    if decision.action == "promote_candidate":
        assert active_checker is not None
        workflow.exploration_pool.update(
            target_cid,
            status="mature",
            verified_workspace_fingerprint=after_fp,
            checker_name=active_checker.agent_name,
            checker_model=active_checker.agent_runtime.agent_config.model,
            checker_conclusion=verdict.reason,
            experiment_result="succeeded",
            experiment_summary=decision.experiment_summary or "Verified maintenance milestone.",
            analysis_summary=decision.analysis_summary,
            record_entry=f"\n## Blind Checker Review (APPROVED)\n\n{verdict.reason}\n",
        )
        if workflow.checkpoint.active_candidate_id == target_cid:
            workflow.checkpoint.active_candidate_id = None
        if maintainer is not None and maintainer.active_candidate_id == target_cid:
            maintainer.active_candidate_id = None

    stop_cond = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    if stop_cond or decision.finalize_session or decision.action == "finish":
        approved_closeout, _ = await workflow.await_coordinator_closeout_verdict(
            candidate_id=target_cid,
            stop_condition=stop_cond,
            evidence=verdict.reason,
            summary=f"Blind Checker approved closeout on #{target_cid}: {verdict.reason}",
        )
        return (True, ()) if approved_closeout else (False, ("coordinator_closeout_rejected",))
    return False, ("candidate_promoted_continue",)


async def run_blind_check(
    checker: CheckerAgent,
    revision: TaskRevision,
    *,
    decision: MaintenanceTurnDecision,
    candidate: ExplorationItem,
) -> MaintenanceCheckDecision:
    """Execute one fresh zero-history blind review with First-Screen Physical Inversion."""
    workflow = checker.workflow
    await checker.reset_conversation()
    checker.active_candidate_id = candidate.exploration_id
    workflow.publish_agent_states()
    try:
        repo_root = Path(workflow.checkpoint.repository_root or str(Path.cwd())).resolve()
        audit_base = (
            Path(candidate.code_workspace_path).resolve()
            if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir()
            else repo_root
        )
        _, _, ledger = await asyncio.to_thread(
            compute_candidate_change_ledger, workflow, audit_base, candidate
        )
        author_claim_path: Path | None = None
        cleaned_summary = (decision.analysis_summary or "").strip()
        cleaned_stop_claim = (decision.confirmed_stop_condition or "").strip()
        if cleaned_summary or cleaned_stop_claim:
            claim_dir = workflow.workflow_runtime_directory / "checker_claims"
            claim_slug = (
                f"candidate_{candidate.exploration_id}"
                if decision.action != "finish"
                else "finish_signoff"
            )
            author_claim_path = (claim_dir / f"{claim_slug}.md").resolve()
            claim_sections = [
                f"# Author Unverified Claims ({claim_slug})",
                "",
                "Inspect the candidate worktree, complete modules, and verification evidence "
                "BEFORE opening this file.",
            ]
            if cleaned_stop_claim:
                claim_sections.extend(["", f"Claimed stop condition: `{cleaned_stop_claim}`"])
            if cleaned_summary:
                claim_sections.extend(["", cleaned_summary])
            await asyncio.to_thread(
                write_private_text, author_claim_path, "\n".join(claim_sections) + "\n"
            )
        ctx = {
            **_shared_prompt_ctx(workflow, revision, principle_root=audit_base),
            "change_ledger_headline": ledger.format_headline(),
            "candidate": candidate,
            "worktree_path": str(audit_base),
            "is_finish": decision.action == "finish",
            "author_claim_path": author_claim_path,
            "tool": MaintenanceCheckDecision.tool_name,
        }
        return await checker.ask(
            workflow.render_role_prompt("checker/review.j2", ctx),
            MaintenanceCheckDecision,
            step=MaintainStep.BLIND_CHECK.value,
            validate=lambda item: asyncio.to_thread(
                validate_maintenance_check, workflow, item, base_directory=audit_base
            ),
            retry_prompt=f"Call `{MaintenanceCheckDecision.tool_name}` directly now.",
        )
    finally:
        checker.active_candidate_id = None
        workflow.publish_agent_states()
