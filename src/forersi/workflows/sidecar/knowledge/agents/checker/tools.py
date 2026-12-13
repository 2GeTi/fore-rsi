# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schema and deterministic tree check for `SidecarKnowledgeWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.types import RequiredText

__all__ = [
    "KnowledgeCheckDecision",
    "validate_knowledge_check",
]


class KnowledgeCheckDecision(BaseModel):
    """Submit the independent audit verdict for a knowledge batch promotion or session finish."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_knowledge_check"

    approved: bool = Field(
        description=(
            "True only when every added/updated entry is backed by primary code, paper, or empirical "
            "evidence, free of single-incident noise or duplicate bloat, and `knowledge_base/` is valid."
        )
    )
    summary: RequiredText = Field(
        description=(
            "Audit findings: primary sources verified, signal-to-noise assessment, and concrete fixes "
            "required when `approved=False`."
        )
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description=(
            "Exact string from `constraints.stop_conditions` verified by Checker when approving "
            "`action='finish'`, or None."
        ),
    )


def validate_knowledge_check(
    *,
    candidate_kb_dir: Path | None,
    allowed_stop_conditions: tuple[str, ...] = (),
    is_finish: bool = False,
    decision: KnowledgeCheckDecision,
) -> KnowledgeCheckDecision:
    """Ensure `Checker` never approves a malformed `knowledge_base/` or unverified `stop_condition`."""
    if decision.confirmed_stop_condition:
        if not decision.approved:
            raise ToolError("Omit `confirmed_stop_condition` when `approved=False`.")
        if not is_finish:
            raise ToolError(
                "`confirmed_stop_condition` is only valid when auditing `action='finish'`."
            )
        if decision.confirmed_stop_condition not in allowed_stop_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` must match one of {allowed_stop_conditions!r} or be omitted."
            )
    if decision.approved:
        if candidate_kb_dir is None or not candidate_kb_dir.is_dir():
            raise ToolError("Cannot approve: candidate `knowledge_base/` directory is missing.")
        try:
            validate_knowledge_tree(candidate_kb_dir, source="builtin")
        except ValueError as error:
            raise ToolError(
                f"Cannot approve invalid `knowledge_base/` at {candidate_kb_dir}: {error}"
            ) from error
    return decision
