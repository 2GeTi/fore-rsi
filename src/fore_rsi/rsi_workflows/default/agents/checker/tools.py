# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Accept the Checker's decision for the review requested in its current turn."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import CheckerAgent


ExplorationCheckResult = Literal["continue_exploration", "approve", "retire_workgroup"]


class ExplorationCheck(TypedDict):
    """Decision and feedback returned to an Explorer after reviewing work on an item."""

    result: ExplorationCheckResult
    reason: str
    made_progress: bool


class FinishCheck(TypedDict):
    """A branch's finish verdict, independent progress finding and consumed review attempts."""

    approved: bool
    made_progress: bool
    reason: str
    attempts_used: int


class TaskStopConfirmation(BaseModel):
    """A recommendation to stop the whole task, independent of the branch decision."""

    condition: RequiredText
    reason: RequiredText


async def submit_direction_check(approved: bool, reason: RequiredText, *, checker: "CheckerAgent") -> dict[str, bool]:
    """Record approval or rejection on the exploration item assigned for direction review.

    Explain why the approach and its starting point fit the task. For a rejection, give a
    concise reason that readers can understand and the Explorer can act on when choosing again.
    """
    checker.require_tool_submission(submit_direction_check.__name__)
    if (stop_reason := checker.workflow.task.stop_reason) is not None:
        raise ToolError(stop_reason)
    exploration_pool = checker.workflow.exploration_pool
    assert checker.current_review is not None
    _, exploration_item_id = checker.current_review
    verdict = "approved" if approved else "rejected"
    checkout = None  # A rejected proposal gives up its unimplemented workspace.
    if approved:
        # Before releasing the selection lock, give the reservation a physical identity.
        # Peers then see the same directory through any filesystem alias, even before sources are copied.
        checkout = exploration_pool.get(exploration_item_id).code_workspace_path
        assert checkout is not None
        try:
            Path(checkout).mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ToolError(f"Cannot reserve the proposed checkout {checkout}: {error}") from error
    exploration_pool.append_record(exploration_item_id, f"\n**Direction {verdict}:** {reason}\n")
    exploration_pool.update(
        exploration_item_id, status=verdict, code_workspace_path=checkout, analysis_summary=None if approved else reason,
    )
    checker.direction_check = approved, reason
    return {"submitted": True}


async def submit_exploration_check(
    result: ExplorationCheckResult, reason: RequiredText, *, made_progress: bool = False,
    task_stop: TaskStopConfirmation | None = None, checker: "CheckerAgent",
) -> dict[str, bool]:
    """Review the completed work and the Explorer's decision to request or omit a measurement.

    Use approve when the work meets the proposal and the evidence supports the next step.
    Approval dispatches the submitted experiment commands, if any; otherwise the item goes straight to its conclusion.
    Use continue_exploration for a fixable problem, naming the change needed in reason.
    Use retire_workgroup when further work on the direction is not justified. Its reason becomes
    the item's conclusion in the task report. On retirement, set made_progress if the item
    delivered something new, including evidence ruling out the direction. Cite it in reason.
    A retirement may also confirm a declared whole-task stop condition via task_stop.
    """
    checker.require_tool_submission(submit_exploration_check.__name__)
    if task_stop is not None:
        if result != "retire_workgroup":
            raise ToolError("Only a final implementation review (retire_workgroup) can confirm task_stop here.")
        checker.submit_task_stop(task_stop)
    checker.exploration_check = {"result": result, "reason": reason, "made_progress": made_progress}
    return {"submitted": True}


async def submit_progress_check(
    made_progress: bool, reason: RequiredText, task_stop: TaskStopConfirmation | None = None, *, checker: "CheckerAgent",
) -> dict[str, bool]:
    """Assess what this completed item added before the branch starts another round.

    Cite a usable implementation, new evidence or an eliminated hypothesis. If the outcome
    merely repeats earlier work, report false and identify what remains unchanged. Include
    task_stop only when evidence meets an exact stop condition for the whole task.
    """
    checker.require_tool_submission(submit_progress_check.__name__)
    if task_stop is not None:
        checker.submit_task_stop(task_stop)
    checker.progress_check = made_progress, reason
    return {"submitted": True}


async def submit_finish_check(
    approved: bool, reason: RequiredText, task_stop: TaskStopConfirmation | None = None,
    *, made_progress: bool = False, checker: "CheckerAgent",
) -> dict[str, bool]:
    """Approve or reject the request to finish this workgroup based on the reviewed evidence.

    Explain why stopping is justified or identify the unresolved question. On approval, separately
    set made_progress if this item added a usable implementation or finding, citing the evidence. Include
    task_stop only when evidence meets an exact stop condition for the whole task.
    """
    checker.require_tool_submission(submit_finish_check.__name__)
    if task_stop is not None:
        checker.submit_task_stop(task_stop)
    assert checker.step_tool_calls is not None  # Bound to this review by require_tool_submission.
    checker.finish_check = FinishCheck(approved=approved, made_progress=made_progress, reason=reason,
                                       attempts_used=checker.step_tool_calls.attempt_number)
    return {"submitted": True}
