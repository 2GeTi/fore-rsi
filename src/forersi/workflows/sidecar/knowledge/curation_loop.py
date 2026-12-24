# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous `Curator` + blind `Checker` orchestration loop for `SidecarKnowledgeWorkflow`."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
from forersi.workflow_runtimes.knowledge_trees import (
    KnowledgeTreeDiff,
    diff_knowledge_trees,
    mirror_knowledge_tree,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
)
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint
from forersi.workflow_runtimes.workspace_reclamation import reclaim_retired_workspaces

from .tools import (
    CheckerAgent,
    CurationTurnDecision,
    CuratorAgent,
    effective_sync_target_dir,
    resolve_parent_knowledge_dir,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from .workflow import SidecarKnowledgeWorkflow

__all__ = [
    "execute_curation_decision",
    "run_curation_subflow",
]


async def run_curation_subflow(workflow: SidecarKnowledgeWorkflow, workspace_id: str) -> None:
    """Drive continuous `Curator` turns, blind `Checker` audits, and formal knowledge mirroring.

    Called by `SidecarKnowledgeWorkflow.run_lead_subflow`. Preserves pending feedback across
    transient errors or quota failovers, pausing resumably if all configured models exhaust:

        ensure_lead_member() + drain queued steering/wake reasons
            --> curator.run_curation_turn() (`curator/curate.j2`)
            --> execute_curation_decision():
                +-- continue_curation --> continue in warm Curator session (or clean boundary relay)
                +-- retire_batch      --> archive patch + mark retired + reclaim checkout
                +-- promote_batch     --> blind Checker.review_curation_submission():
                |                             +-- approved --> mature + mirror <session>/knowledge_base/
                |                             +-> rejected --> rework feedback
                +-> finish            --> holistic Checker audit --> mirror sync_target_dir + stop
    """
    wake_reasons: tuple[str, ...] = (
        ("session_resumed",) if workflow.resume else ("initial_bootstrap",)
    )
    transient_failures = 0
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break

        curator = await workflow.ensure_lead_member(workspace_id)
        queued_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued_reasons:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued_reasons)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()

        try:
            decision = await curator.run_curation_turn(
                revision,
                wake_reasons=wake_reasons,
                feedback=feedback,
            )
            transient_failures = 0
            tree_diff = curator.last_validated_diff
            workflow.save_checkpoint()
            workflow.request_report_refresh()

            latest_rev = workflow.task.current_task or revision
            finished, next_reasons = await execute_curation_decision(
                workflow,
                latest_rev,
                decision,
                tree_diff=tree_diff,
                workspace_id=workspace_id,
                curator=curator,
            )
        except AgentTransientTurnError as transient_error:
            workflow.checkpoint.pending_feedback = feedback
            transient_failures += 1
            workflow.save_checkpoint()
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Curator turn interrupted by transient error (recovery {}/{}); retrying in 15s on existing session: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(15.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            workflow.checkpoint.pending_feedback = feedback
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else CuratorAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error, required_roles=(exhausted_role,)
            ):
                wake_reasons = ("quota_failover_retry",)
                continue
            workflow.stop_reason = str(quota_error)
            workflow.operator_pause_reason = workflow.stop_reason
            workflow.report_outcome = workflow.stop_reason
            workflow.save_checkpoint()
            return
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                curator,
                workflow_stopping=(
                    workflow.shutting_down
                    or workflow.stop_requested.is_set()
                    or workflow.task.should_stop
                ),
            ):
                if curator.agent_name in curator.workgroup.agents:
                    await curator.workgroup.discard_member(curator)
                continue
            raise

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return
        await workflow.rotate_lead_if_needed(
            curator,
            next_reasons=next_reasons,
            allow_active_worktree_relay=("continue_curation" in next_reasons),
        )
        wake_reasons = next_reasons


async def execute_curation_decision(
    workflow: SidecarKnowledgeWorkflow,
    revision: TaskRevision,
    decision: CurationTurnDecision,
    *,
    tree_diff: KnowledgeTreeDiff | None,
    workspace_id: str,
    curator: CuratorAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Dispatch `decision` across batch continuation, retirement, promotion, or final completion."""
    if decision.action == "continue_curation":
        if workflow.checkpoint.active_candidate_id:
            workflow.checkpoint.active_candidate_continue_turns += 1
        else:
            workflow.checkpoint.active_candidate_continue_turns = 0
        return False, ("continue_curation",)
    workflow.checkpoint.active_candidate_continue_turns = 0
    if decision.action == "retire_batch":
        return await asyncio.to_thread(retire_curation_batch, workflow, decision, curator=curator)
    if decision.action == "promote_batch":
        return await promote_curation_batch(
            workflow,
            revision,
            decision,
            tree_diff=tree_diff,
            workspace_id=workspace_id,
            curator=curator,
        )
    return await finish_curation_session(workflow, revision, decision, workspace_id=workspace_id)


async def promote_curation_batch(
    workflow: SidecarKnowledgeWorkflow,
    revision: TaskRevision,
    decision: CurationTurnDecision,
    *,
    tree_diff: KnowledgeTreeDiff | None,
    workspace_id: str,
    curator: CuratorAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Run blind `Checker` verification on `decision.candidate_id` and mirror approved entries."""
    assert decision.candidate_id is not None
    pool = workflow.exploration_pool
    cand = pool.get(decision.candidate_id)
    kb_dir = workflow.item_knowledge_dir(cand)
    assert kb_dir is not None
    resolved_diff = tree_diff or await asyncio.to_thread(
        diff_knowledge_trees,
        resolve_parent_knowledge_dir(workflow, cand),
        kb_dir,
    )
    badge = resolved_diff.compact_badge()
    pool.update(
        decision.candidate_id,
        status="pending_confirmation",
        experiment_summary=badge,
        analysis_summary=decision.analysis_summary,
    )
    pool.append_record(
        decision.candidate_id,
        "## Batch Submitted for Independent Verification\n\n"
        + "\n".join(resolved_diff.to_markdown_lines())
        + f"\n\n{decision.analysis_summary}",
    )
    workflow.request_report_refresh()

    latest_candidate = pool.get(decision.candidate_id)
    active_checker, verdict = await workflow.run_resilient_checker_turn(
        workspace_id,
        lambda ch: ch.review_curation_submission(
            revision,
            decision=decision,
            candidate=latest_candidate,
            tree_diff=resolved_diff,
        ),
        retry_delay_seconds=15.0,
    )
    checker_name = active_checker.agent_name
    checker_model, _ = active_checker.agent_runtime.model_selection()
    if not verdict.approved:
        pool.append_record(
            decision.candidate_id,
            f"## Checker Rework Requested (`{checker_name}`)\n\n{verdict.summary}",
        )
        pool.update(
            decision.candidate_id,
            status="exploring",
            experiment_summary=badge,
        )
        workflow.checkpoint.active_candidate_id = decision.candidate_id
        workflow.checkpoint.pending_feedback = (
            f"Checker rejected batch #{decision.candidate_id} promotion:\n{verdict.summary}"
        )
        return False, (f"checker_rework_batch_{decision.candidate_id}",)

    await asyncio.to_thread(
        mirror_knowledge_tree,
        kb_dir,
        workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME,
    )
    workflow.request_report_refresh()

    sync_note = ""
    sync_target = effective_sync_target_dir(workflow, decision)
    if decision.sync_target_dir is not None:
        workflow.checkpoint.sync_target_dir = sync_target
    if sync_target:
        target_path = Path(sync_target).resolve()
        await asyncio.to_thread(mirror_knowledge_tree, kb_dir, target_path)
        sync_note = f"\n\nSynced verified knowledge tree to `{target_path}`."

    verified_fp = (
        await asyncio.to_thread(compute_workspace_fingerprint, Path(cand.code_workspace_path))
        if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir()
        else cand.verified_workspace_fingerprint
    )
    pool.append_record(
        decision.candidate_id,
        f"## Checker Approved (`{checker_name}`)\n\n{verdict.summary}{sync_note}",
    )
    pool.update(
        decision.candidate_id,
        status="mature",
        verified_workspace_fingerprint=verified_fp,
        experiment_summary=badge,
        analysis_summary=decision.analysis_summary,
        checker_name=checker_name,
        checker_model=checker_model,
    )
    if workflow.checkpoint.active_candidate_id == decision.candidate_id:
        workflow.checkpoint.active_candidate_id = None
    if curator is not None and curator.active_candidate_id == decision.candidate_id:
        curator.active_candidate_id = None
    return False, (f"batch_{decision.candidate_id}_promoted",)


async def finish_curation_session(
    workflow: SidecarKnowledgeWorkflow,
    revision: TaskRevision,
    decision: CurationTurnDecision,
    *,
    workspace_id: str,
) -> tuple[bool, tuple[str, ...]]:
    """Run holistic `Checker` audit on the final tree, mirror `sync_target_dir`, and finish."""
    pool = workflow.exploration_pool
    latest_mature = workflow.latest_mature_item()
    latest_kb = workflow.item_knowledge_dir(latest_mature) if latest_mature is not None else None
    baseline = workflow.baseline_item()
    base_kb = workflow.item_knowledge_dir(baseline) if baseline is not None else None
    overall_diff = (
        await asyncio.to_thread(diff_knowledge_trees, base_kb, latest_kb)
        if latest_kb is not None and latest_kb.is_dir()
        else None
    )
    active_checker, verdict = await workflow.run_resilient_checker_turn(
        workspace_id,
        lambda ch: ch.review_curation_submission(
            revision,
            decision=decision,
            candidate=latest_mature,
            tree_diff=overall_diff,
        ),
        retry_delay_seconds=15.0,
    )
    checker_name = active_checker.agent_name
    if not verdict.approved:
        if latest_mature is not None and latest_mature.exploration_id is not None:
            pool.append_record(
                latest_mature.exploration_id,
                f"## Final Completion Audit Rework (`{checker_name}`)\n\n{verdict.summary}",
            )
        workflow.checkpoint.pending_feedback = (
            f"Checker rejected final session completion:\n{verdict.summary}"
        )
        return False, ("checker_rework_finish",)

    sync_target = effective_sync_target_dir(workflow, decision)
    if decision.sync_target_dir is not None:
        workflow.checkpoint.sync_target_dir = sync_target
    if latest_kb is not None and latest_kb.is_dir():
        await asyncio.to_thread(
            mirror_knowledge_tree,
            latest_kb,
            workflow.session_directory / KNOWLEDGE_BASE_DIR_NAME,
        )
        workflow.request_report_refresh()
        if sync_target:
            target_path = Path(sync_target).resolve()
            await asyncio.to_thread(mirror_knowledge_tree, latest_kb, target_path)
            if latest_mature is not None and latest_mature.exploration_id is not None:
                pool.append_record(
                    latest_mature.exploration_id,
                    f"## Formal Knowledge Sync (`{checker_name}`)\n\n"
                    f"Mirrored verified knowledge tree (`{latest_kb}`) to `{target_path}`.\n\n"
                    f"{verdict.summary}",
                )

    if verdict.confirmed_stop_condition:
        workflow.task.confirm_stop_condition(
            revision,
            verdict.confirmed_stop_condition,
            verdict.summary,
        )
    workflow.report_outcome = decision.analysis_summary
    return True, ()


def retire_curation_batch(
    workflow: SidecarKnowledgeWorkflow,
    decision: CurationTurnDecision,
    *,
    curator: CuratorAgent | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Archive `decision.candidate_id`'s workspace diff, mark it `'retired'`, and reclaim disk."""
    assert decision.candidate_id is not None
    pool = workflow.exploration_pool
    cand = pool.get(decision.candidate_id)
    parent_kb = resolve_parent_knowledge_dir(workflow, cand)
    parent_ws = parent_kb.parent if parent_kb is not None else None
    retired_fp: str | None = None
    if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
        ws_path = Path(cand.code_workspace_path)
        retired_fp = compute_workspace_fingerprint(ws_path)
        cand_dir = pool.item_directory(decision.candidate_id, cand.name)
        archive_retired_workspace(
            ws_path,
            cand_dir / "workspace.patch",
            base_checkout=parent_ws,
        )
    pool.append_record(
        decision.candidate_id,
        f"## Batch Retired\n\n{decision.analysis_summary}",
    )
    pool.update(
        decision.candidate_id,
        status="retired",
        verified_workspace_fingerprint=retired_fp or cand.verified_workspace_fingerprint,
        analysis_summary=decision.analysis_summary,
        branch_stop_reason=decision.analysis_summary,
    )
    if workflow.checkpoint.active_candidate_id == decision.candidate_id:
        workflow.checkpoint.active_candidate_id = None
    if curator is not None and curator.active_candidate_id == decision.candidate_id:
        curator.active_candidate_id = None
    reclaim_retired_workspaces(pool, workflow.workspaces_directory)
    return False, (f"batch_{decision.candidate_id}_retired",)
