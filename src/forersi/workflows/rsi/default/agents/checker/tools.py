# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent `Checker` verdict schema and validation for `RsiDefaultWorkflow`."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = [
    "WorkflowCheckDecision",
    "validate_workflow_check",
]


class WorkflowCheckDecision(BaseModel):
    """Commit `Checker`'s independent verdict on a `mature` workflow promotion or `finish` request.

    Inspect complete candidate workflow files, untouched upstream callers and downstream consumers,
    symmetric execution/resume paths, and raw inner-session `ExplorationPool` + `artifacts/`
    evidence before approving:
    - `approved=True`: promotes the verified candidate workflow directory to `mature` (or confirms
      session completion on `finish`), optionally confirming a declared `confirmed_stop_condition`.
    - `approved=False`: rejects promotion or premature completion and returns actionable rework or
      verification instructions to `Supervisor`.
    """

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_check"

    approved: bool = Field(
        description="True when candidate code, callers, forward timeline logic, and inner evidence all hold; False to request rework."
    )
    reason: RequiredText = Field(
        description="Concrete code-and-evidence justification or actionable rework instructions."
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact declared string from `constraints.stop_conditions` when `approved=True` satisfies one.",
    )


def validate_workflow_check(
    workflow: RsiDefaultWorkflow,
    decision: WorkflowCheckDecision,
) -> WorkflowCheckDecision:
    """Validate `confirmed_stop_condition` against the active task revision's declared stop conditions."""
    clean_stop = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if not decision.approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = workflow.task.current_task
        declared = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared)}."
            )
    return decision.model_copy(
        update={
            "reason": decision.reason.strip(),
            "confirmed_stop_condition": clean_stop,
        }
    )
