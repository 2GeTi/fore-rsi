# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Multi-step `Maintainer` + 4-pass blind `Checker` subflow for `ForersiMaintainWorkflow`."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace

from ..agents.checker import CheckerAgent, MaintenanceCheckDecision
from ..agents.maintainer import MaintainerAgent, MaintenanceTurnDecision

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ..workflow import ForersiMaintainWorkflow

__all__ = [
    "execute_maintenance_decision",
    "resolve_candidate_base_checkout",
    "resolve_finish_target_candidate",
    "run_blind_maintenance_checker",
    "run_maintenance_subflow",
]


async def run_maintenance_subflow(workflow: ForersiMaintainWorkflow, workspace_id: str) -> None:
    """Drive 7-step `Maintainer` cycles, 4-pass blind `Checker` reviews, and worktree cleanup.

    Maintenance loop:
        `ensure_maintainer_member`
            --> `maintainer.run_maintenance_cycle` (Step 1 -> [Step 2] -> Step 3 -> [Steps 4–6] -> Step 7)
            --> `execute_maintenance_decision`:
                  +-- `continue_iteration` --> next cycle immediately with accumulated context
                  +-- `retire_candidate`   --> archive `workspace.patch` + remove Git worktree + continue
                  +-- `promote_candidate`  --> 4-pass blind `Checker.review_maintenance_submission`:
                  |                              +-- `approved=True`  --> settle `mature` (`finalize_session` -> `COMPLETED`, else continue)
                  |                              +-- `approved=False` --> immediate `Maintainer` rework
                  +-- `finish`             --> 4-pass blind `Checker.review_maintenance_submission` on `mature` worktree:
                                                 +-- `approved=True`  --> `COMPLETED`
                                                 +-- `approved=False` --> immediate `Maintainer` rework
    """
    wake_reasons: tuple[str, ...] = ("session_resumed",) if workflow.resume else ("initial_intake",)
    transient_failures = 0
    while not workflow.shutting_down and not workflow.task.should_stop:
        revision = workflow.task.current_task
        if revision is None:
            break
        maintainer = await workflow.ensure_maintainer_member(workspace_id)
        queued_reasons = tuple(workflow.checkpoint.pending_wake_reasons)
        if queued_reasons:
            wake_reasons = tuple(dict.fromkeys((*wake_reasons, *queued_reasons)))
            workflow.checkpoint.pending_wake_reasons.clear()
        feedback = workflow.checkpoint.pending_feedback
        workflow.checkpoint.pending_feedback = None
        workflow.operator_interrupt.clear()
        cycle_completed = False

        try:
            decision = await maintainer.run_maintenance_cycle(
                revision,
                wake_reasons=wake_reasons,
                feedback=feedback,
            )
            transient_failures = 0
            workflow.checkpoint.review_number = maintainer.review_number
            workflow.save_checkpoint()
            workflow.request_report_refresh()

            latest_revision = workflow.task.current_task or revision
            finished, next_reasons = await execute_maintenance_decision(
                workflow,
                latest_revision,
                decision,
                workspace_id=workspace_id,
                maintainer=maintainer,
            )
            cycle_completed = True
        except AgentTransientTurnError as transient_error:
            transient_failures += 1
            if transient_failures >= workflow.config.max_attempts:
                raise
            logger.warning(
                "Maintainer cycle interrupted by transient error ({}/{}); retrying in 20s: {}",
                transient_failures,
                workflow.config.max_attempts,
                transient_error,
            )
            await asyncio.sleep(20.0)
            continue
        except AgentQuotaExhaustedError as quota_error:
            exhausted_role = (
                CheckerAgent if isinstance(quota_error.agent, CheckerAgent) else MaintainerAgent
            )
            if await workflow.failover_exhausted_agent(
                quota_error,
                required_roles=(exhausted_role,),
            ):
                wake_reasons = ("quota_failover_retry",)
                continue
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

        workflow.save_checkpoint()
        workflow.request_report_refresh()
        if finished or workflow.shutting_down or workflow.task.should_stop:
            return
        if next_reasons:
            wake_reasons = next_reasons
            continue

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
    """Apply `Maintainer` decision and run 4-pass blind `Checker` verification on promotions/finish.

    Settlement flow:
        `decision.action`:
          +-- `continue_iteration` --> return `(False, ("continue_iteration",))`
          +-- `retire_candidate` ----> archive & reclaim worktree -> mark `retired`
          +-- `promote_candidate` ---> `pending_confirmation` -> 4-pass `Checker` -> `mature` or rework
          +-- `finish` --------------> 4-pass `Checker` on target `mature` candidate -> conclude or rework
    """
    if decision.action == "continue_iteration":
        return False, ("continue_iteration",)

    maintainer_name = maintainer.agent_name if maintainer is not None else "maintainer"
    maintainer_model = (
        maintainer.agent_runtime.agent_config.model if maintainer is not None else None
    )

    base_repository_checkout = (
        Path(workflow.checkpoint.repository_root)
        if workflow.checkpoint.repository_root
        and Path(workflow.checkpoint.repository_root).is_dir()
        else None
    )

    if decision.action == "retire_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
            candidate_directory = workflow.exploration_pool.item_directory(
                decision.candidate_id,
                candidate.name,
            )
            parent_base = resolve_candidate_base_checkout(
                workflow, candidate.parent_exploration_ids, base_repository_checkout
            )
            archive_retired_workspace(
                Path(candidate.code_workspace_path),
                candidate_directory / "workspace.patch",
                base_checkout=parent_base,
            )
            remove_provisioned_workspace(
                Path(candidate.code_workspace_path),
                base_repository_checkout,
            )
        workflow.exploration_pool.update(
            decision.candidate_id,
            status="retired",
            checker_name=maintainer_name,
            checker_model=maintainer_model,
            experiment_result="failed",
            experiment_summary=decision.experiment_summary or "Retired repository candidate.",
            analysis_summary=decision.analysis_summary,
            record_entry=f"\n## Retired by Maintainer\n\n{decision.analysis_summary}\n",
        )
        if workflow.checkpoint.active_candidate_id == decision.candidate_id:
            workflow.checkpoint.active_candidate_id = None
        return False, ("candidate_retired_continue",)

    if decision.action == "promote_candidate":
        assert decision.candidate_id is not None
        candidate = workflow.exploration_pool.get(decision.candidate_id)
        prior_status = candidate.status
        if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
            candidate_directory = workflow.exploration_pool.item_directory(
                decision.candidate_id,
                candidate.name,
            )
            parent_base = resolve_candidate_base_checkout(
                workflow, candidate.parent_exploration_ids, base_repository_checkout
            )
            archive_retired_workspace(
                Path(candidate.code_workspace_path),
                candidate_directory / "workspace.patch",
                base_checkout=parent_base,
            )
        workflow.exploration_pool.update(decision.candidate_id, status="pending_confirmation")
        try:
            active_checker, verdict = await run_blind_maintenance_checker(
                workflow,
                revision,
                decision=decision,
                candidate=candidate,
                workspace_id=workspace_id,
                checker=checker,
            )
        except BaseException:
            restored = prior_status if prior_status != "pending_confirmation" else "exploring"
            workflow.exploration_pool.update(decision.candidate_id, status=restored)
            raise

        checker_name = active_checker.agent_name
        checker_model = active_checker.agent_runtime.agent_config.model
        if not verdict.approved:
            workflow.exploration_pool.update(
                decision.candidate_id,
                status="exploring",
                checker_name=checker_name,
                checker_model=checker_model,
                record_entry=(
                    f"\n## Four-Pass Blind Checker Review (REWORK REQUESTED)\n\n{verdict.reason}\n"
                ),
            )
            notice = f"[Checker requested rework on #{decision.candidate_id}] {verdict.reason}"
            previous_feedback = workflow.checkpoint.pending_feedback
            workflow.checkpoint.pending_feedback = (
                f"{previous_feedback}\n\n{notice}" if previous_feedback else notice
            )
            return False, ("checker_rework_requested",)

        workflow.exploration_pool.update(
            decision.candidate_id,
            status="mature",
            experimenter_name=maintainer_name,
            experimenter_model=maintainer_model,
            checker_name=checker_name,
            checker_model=checker_model,
            experiment_result="succeeded",
            experiment_summary=decision.experiment_summary
            or "Verified ForeRSI repository milestone.",
            analysis_summary=decision.analysis_summary,
            record_entry=(
                f"\n## Four-Pass Blind Checker Review (APPROVED)\n\n"
                f"{verdict.reason}\n\n### Maintainer Summary\n\n{decision.analysis_summary}\n"
            ),
        )
        if workflow.checkpoint.active_candidate_id == decision.candidate_id:
            workflow.checkpoint.active_candidate_id = None
        if maintainer is not None and maintainer.active_candidate_id == decision.candidate_id:
            maintainer.active_candidate_id = None
        stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
        if stop_condition:
            workflow.task.confirm_stop_condition(
                revision,
                stop_condition,
                verdict.reason,
            )
            return True, ()
        if decision.finalize_session:
            return True, ()
        return False, ("candidate_promoted_continue",)

    finish_candidate = resolve_finish_target_candidate(workflow, decision.candidate_id)
    _, verdict = await run_blind_maintenance_checker(
        workflow,
        revision,
        decision=decision,
        candidate=finish_candidate,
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

    stop_condition = verdict.confirmed_stop_condition or decision.confirmed_stop_condition
    if stop_condition:
        workflow.task.confirm_stop_condition(revision, stop_condition, verdict.reason)
    return True, ()


async def run_blind_maintenance_checker(
    workflow: ForersiMaintainWorkflow,
    revision: TaskRevision,
    *,
    decision: MaintenanceTurnDecision,
    candidate: ExplorationItem | None,
    workspace_id: str,
    checker: CheckerAgent | None = None,
) -> tuple[CheckerAgent, MaintenanceCheckDecision]:
    """Run `CheckerAgent.review_maintenance_submission` with transient retry and quota failover."""
    return await workflow.run_resilient_checker_turn(
        workspace_id,
        lambda active_checker: active_checker.review_maintenance_submission(
            revision,
            decision=decision,
            candidate=candidate,
        ),
        explicit_checker=checker,
        retry_delay_seconds=20.0,
    )


def resolve_finish_target_candidate(
    workflow: ForersiMaintainWorkflow,
    requested_candidate_id: str | None,
) -> ExplorationItem | None:
    """Resolve the `mature` derived candidate worktree audited by `Checker` on `action='finish'`."""
    if requested_candidate_id and requested_candidate_id.strip():
        cleaned_id = requested_candidate_id.strip().lstrip("#")
        if cleaned_id != BASELINE_ID:
            with suppress(FileNotFoundError):
                chosen = workflow.exploration_pool.get(cleaned_id)
                if chosen.status == "mature":
                    return chosen
    mature_derived = [
        pool_item
        for pool_item in workflow.exploration_pool.list()
        if pool_item.exploration_id != BASELINE_ID and pool_item.status == "mature"
    ]
    return mature_derived[-1] if mature_derived else None


def resolve_candidate_base_checkout(
    workflow: ForersiMaintainWorkflow,
    parent_ids: list[str],
    fallback_repository: Path | None,
) -> Path | None:
    """Resolve the direct parent checkout directory used to compute `workspace.patch` diffs."""
    for parent_id in parent_ids:
        with suppress(FileNotFoundError):
            parent_item = workflow.exploration_pool.get(parent_id)
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                return Path(parent_item.code_workspace_path).resolve()
    return fallback_repository
