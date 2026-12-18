# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schema and deterministic tree check for `SidecarKnowledgeWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

import re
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

BOLD_MARKDOWN_RE = re.compile(r"\*\*[^*\n]+\*\*")
INLINE_CODE_SPAN_RE = re.compile(r"`[^`]*`")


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
        validate_clean_knowledge_markdown(candidate_kb_dir)
    return decision


def validate_clean_knowledge_markdown(knowledge_base_dir: Path) -> None:
    """Reject `**bold**` Markdown emphasis inside curated knowledge articles."""
    for md_file in sorted(knowledge_base_dir.rglob("*.md")):
        if not md_file.is_file():
            continue
        in_fence = False
        for line_no, raw_line in enumerate(
            md_file.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            stripped = raw_line.strip()
            if stripped.startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            plain = INLINE_CODE_SPAN_RE.sub("", raw_line)
            if BOLD_MARKDOWN_RE.search(plain):
                rel = md_file.relative_to(knowledge_base_dir).as_posix()
                raise ToolError(
                    f"Curated knowledge article `{rel}:{line_no}` uses `**bold**` emphasis; "
                    "keep entries plain-text and bold-free before approval."
                )
