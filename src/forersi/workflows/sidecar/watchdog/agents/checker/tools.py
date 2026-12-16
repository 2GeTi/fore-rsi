# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schema and deterministic check for `SidecarWatchdogWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.types import RequiredText

__all__ = [
    "InterventionCheckDecision",
    "validate_intervention_check",
]


class InterventionCheckDecision(BaseModel):
    """Submit the blind verification verdict for a high-impact `Auditor` intervention."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_intervention_check"

    approved: bool = Field(
        description=(
            "True only when every proposed knowledge-base edit, measurement invalidation, queued "
            "experiment cancellation, quota/resource rebalance, and direction request is backed by "
            "primary transcripts, raw artifacts, and execution/queue telemetry without overstated "
            "impossibility walls or unverified premature pruning."
        )
    )
    summary: RequiredText = Field(
        description=(
            "Primary evidence verified, false-positive check, and concrete fixes required when "
            "`approved=False`."
        )
    )


def validate_intervention_check(
    *,
    staged_kb_dir: Path | None,
    decision: InterventionCheckDecision,
) -> InterventionCheckDecision:
    """Ensure `Checker` never approves a malformed staged `knowledge_base/` directory."""
    if decision.approved and staged_kb_dir is not None:
        if not staged_kb_dir.is_dir():
            raise ToolError(f"Staged `knowledge_base/` directory is missing: {staged_kb_dir}")
        try:
            validate_knowledge_tree(staged_kb_dir, source="session")
        except ValueError as error:
            raise ToolError(
                f"Cannot approve invalid staged `knowledge_base/` at {staged_kb_dir}: {error}"
            ) from error
    return decision
