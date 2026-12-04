# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers and review verdict types for `CheckerAgent`.

MCP tool docstrings (`submit_direction_check`, `submit_exploration_check`,
`submit_progress_check`, `submit_finish_check`) are exposed directly to the Checker LLM;
checkout reservation and staged task-stop invariants are documented in `#` comments.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from fore_rsi.workflow_runtimes.types import RequiredText

from ...checkpoint import EvaluationMode, QueuePriority
from ..explorer.tools import release_empty_checkout

if TYPE_CHECKING:
    from .agent import CheckerAgent


ExplorationCheckResult = Literal[
    "continue_exploration",
    "approve",
    "conclude_item",
    "retire_workgroup",
]


class ExplorationCheck(TypedDict):
    """Structured implementation review verdict returned by `CheckerAgent.review_exploration`."""

    result: ExplorationCheckResult
    reason: str
    made_progress: bool
    priority: QueuePriority | None
    evaluation_mode: EvaluationMode | None


class ProgressCheck(TypedDict):
    """Structured node-exit review verdict returned by `CheckerAgent.review_progress`."""

    approved: bool
    made_progress: bool
    reason: str


class FinishCheck(TypedDict):
    """Structured branch-finish review verdict returned by `CheckerAgent.review_finish`."""

    approved: bool
    made_progress: bool
    reason: str
    attempts_used: int


class TaskStopConfirmation(BaseModel):
    """Evidence-backed confirmation of a declared whole-task stop condition."""

    condition: RequiredText
    reason: RequiredText


async def submit_direction_check(
    approved: bool,
    reason: RequiredText,
    exploration_id: RequiredText | None = None,
    *,
    checker: "CheckerAgent",
) -> dict[str, object]:
    """Record approval or rejection on an exploration item assigned for direction review.

    Pass `exploration_id` explicitly when reviewing a batch of proposals in the same turn (it may
    be omitted when reviewing a single item). Explain why the approach and its starting point fit
    the task; for a rejection, give a concise, actionable reason (such as why a stronger proposal
    in the same batch already covers this mechanism and where to pivot instead).
    """
    checker.require_tool_submission(submit_direction_check.__name__, allow_multiple=True)
    if (stop_reason := checker.workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    exploration_item_id = checker.resolve_direction_review_id(exploration_id)
    exploration_pool = checker.workflow.exploration_pool
    verdict = "approved" if approved else "rejected"
    checkout = exploration_pool.get(exploration_item_id).code_workspace_path

    # Stage 1: Ensure the reserved checkout directory exists on approval; clear and release it on rejection.
    if approved:
        assert checkout is not None
        try:
            Path(checkout).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ToolError(f"Cannot reserve the proposed checkout {checkout}: {error}") from error
    exploration_pool.update(
        exploration_item_id,
        status=verdict,
        code_workspace_path=checkout if approved else None,
        analysis_summary=None if approved else reason,
        record_entry=f"\n**Direction {verdict}:** {reason}\n",
    )
    if not approved:
        release_empty_checkout(checkout, checker.workflow.workspaces_directory)
    checker.record_direction_decision(exploration_item_id, approved, reason)
    return {
        "submitted": True,
        "exploration_id": exploration_item_id,
        "remaining_ids": list(checker.unsettled_direction_ids()),
    }


async def submit_exploration_check(
    result: ExplorationCheckResult,
    reason: RequiredText,
    *,
    made_progress: bool = False,
    priority: QueuePriority | None = None,
    evaluation_mode: EvaluationMode | None = None,
    task_stop: TaskStopConfirmation | None = None,
    checker: "CheckerAgent",
) -> dict[str, bool]:
    """Review the completed work and the Explorer's decision to request or omit a measurement.

    Use approve when the work advances the proposal—whether running an experiment_spec, completing an
    unmeasured architectural/refactoring milestone, or iterating across multi-stage engineering on the
    same node. Approval dispatches the submitted experiment_spec, if any (optionally tagging queue
    `evaluation_mode` as `"screen"` for a fast targeted `reference` slice or `"full"` for full task
    evaluation, and `priority` in `"high"|"normal"|"low"` without guessing seconds); otherwise the
    item goes to conclusion (from which it can finalize or advance via advance_experiment).
    Use continue_exploration for a fixable implementation or pre-flight gap on this step, naming the change needed in reason.
    Use conclude_item strictly to break a genuine dead loop when repeated attempts spin on an already-falsified
    mechanism, blind-tune noise without causal basis, or repeat an unfixable blocker—sending the item directly
    to finalization so the workgroup can conclude from existing evidence and move on.
    Use retire_workgroup when no further work by this workgroup is justified at all. Its reason becomes
    the item's conclusion in the task report; set made_progress if the item delivered something new,
    and optionally confirm a declared whole-task stop condition via task_stop.
    """
    checker.require_tool_submission(submit_exploration_check.__name__)
    # Stage `task_stop` only on terminal `retire_workgroup` reviews; `approve` defers stop checks to conclusion.
    if task_stop is not None:
        if result != "retire_workgroup":
            raise ToolError("Only a final implementation review (retire_workgroup) can confirm task_stop here.")
        checker.submit_task_stop(task_stop)
    checker.exploration_check = {
        "result": result,
        "reason": reason,
        "made_progress": made_progress,
        "priority": priority,
        "evaluation_mode": evaluation_mode,
    }
    return {"submitted": True}


async def submit_progress_check(
    made_progress: bool,
    reason: RequiredText,
    task_stop: TaskStopConfirmation | None = None,
    *,
    approved: bool = True,
    checker: "CheckerAgent",
) -> dict[str, bool]:
    """Review whether this node is ready to finalize (`approved`) and whether it added new progress.

    Set `approved=False` (`made_progress=False`) if the Explorer is abandoning or closing this node
    prematurely—for example finalizing baseline `#0` over a fixable launch/memory/cache configuration
    issue without establishing a runnable baseline, or dropping a sound prototype after a fixable
    implementation defect or secondary bottleneck that warrants in-node continuation—and explain what
    to iterate in `reason`.
    When `approved=True`, set `made_progress=True` for a verified `mature` implementation (including a
    clean zero-metric-delta architectural foundation or structural refactor ready for child branches),
    new diagnostic evidence, or a rigorously attributed negative bound; set `made_progress=False` when
    repeating earlier work without new insight, and include `task_stop` only when `valid` evidence meets
    an exact whole-task stop condition.
    """
    checker.require_tool_submission(submit_progress_check.__name__)
    if not approved and task_stop is not None:
        raise ToolError("Cannot confirm task_stop while rejecting node finalization (approved=False).")
    if task_stop is not None:
        checker.submit_task_stop(task_stop)
    checker.progress_check = ProgressCheck(
        approved=approved,
        made_progress=made_progress,
        reason=reason,
    )
    return {"submitted": True}


async def submit_finish_check(
    approved: bool,
    reason: RequiredText,
    task_stop: TaskStopConfirmation | None = None,
    *,
    made_progress: bool = False,
    checker: "CheckerAgent",
) -> dict[str, bool]:
    """Approve or reject the request to finish this workgroup based on the reviewed evidence.

    Explain why stopping is justified or identify the unresolved question. On approval, separately
    set made_progress if this item added a usable implementation or finding, citing the evidence. Include
    task_stop only when evidence meets an exact stop condition for the whole task.
    """
    checker.require_tool_submission(submit_finish_check.__name__)
    if task_stop is not None:
        checker.submit_task_stop(task_stop)
    # Record `attempt_number` so `ExplorationSubflow.conclude_item` deducts consumed retries from the group budget.
    assert checker.step_tool_calls is not None
    checker.finish_check = FinishCheck(
        approved=approved,
        made_progress=made_progress,
        reason=reason,
        attempts_used=checker.step_tool_calls.attempt_number,
    )
    return {"submitted": True}


async def submit_reference_check(
    approved: bool,
    reason: RequiredText,
    *,
    checker: "CheckerAgent",
) -> dict[str, bool]:
    """Approve or reject the Explorer's `--reference` node/knowledge adoption plan.

    Approve only when every proposed pool node (`#0` and selected `mature` frontier branches) was
    measured under task constraints, hardware limits, and evaluation protocols strictly compatible
    with the current task, and the selected nodes form a concise starting frontier. Reject with a
    concrete actionable reason if constraints changed or if the node selection needs adjustment.
    """
    checker.require_tool_submission(submit_reference_check.__name__)
    if (stop_reason := checker.workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    checker.reference_check = approved, reason
    return {"submitted": True}
