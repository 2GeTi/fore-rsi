# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured submission schema and deterministic check for `SidecarWatchdogWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

from ..auditor.baseline_store import resolve_watchdog_target_path
from ..auditor.tools import validate_clean_session_knowledge_tree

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
            "True only when every direct file modification (`modified_paths`), knowledge-base edit, "
            "measurement invalidation, tainted mature-node demotion, queued experiment cancellation, "
            "quota/resource rebalance, and direction request is backed by primary transcripts, raw "
            "artifacts, checkouts, and execution/queue telemetry without broken scripts, overstated "
            "impossibility walls, or premature pruning."
        )
    )
    inspected_primary_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Primary target transcripts, `lineage.sqlite3`, raw `artifacts/`, `shared/` harnesses, "
            "candidate checkouts, or modified `knowledge_base/` files inspected firsthand."
        ),
    )
    summary: RequiredText = Field(
        description=(
            "Primary evidence verified, false-positive check, and concrete fixes required when "
            "`approved=False`."
        )
    )


def validate_intervention_check(
    *,
    target_knowledge_base_dir: Path | None = None,
    decision: InterventionCheckDecision,
    target_dir: Path | None = None,
    require_primary_inspection: bool = False,
) -> InterventionCheckDecision:
    """Enforce primary-file inspection and buzzword/bold-free valid `knowledge_base/` edits."""
    verified_paths: list[str] = []
    preferred_roots = (target_knowledge_base_dir,) if target_knowledge_base_dir is not None else ()
    for raw_path in decision.inspected_primary_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = resolve_watchdog_target_path(
            cleaned,
            target_dir=target_dir,
            preferred_roots=preferred_roots,
        )
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))

    if require_primary_inspection:
        if not verified_paths:
            raise ToolError(
                "Blind intervention verification requires reading actual primary target or modified "
                "files on disk; list existing paths in `inspected_primary_paths`."
            )
        if not filter_non_report_primary_paths(verified_paths):
            raise ToolError(
                "`inspected_primary_paths` lists only derived summary reports (`report.md`, "
                "`frontier_brief.md`, `record.md`, `experiment_report.md`, or `watchdog/` drafts). "
                "Inspect underlying `runtime/harnesses/` transcripts, `lineage.sqlite3`, raw "
                "`artifacts/`, `shared/` harnesses, candidate workspaces, or `knowledge_base/` files directly."
            )

    if decision.approved and target_knowledge_base_dir is not None:
        if not target_knowledge_base_dir.is_dir():
            raise ToolError(f"`knowledge_base/` directory is missing: {target_knowledge_base_dir}")
        if any(target_knowledge_base_dir.iterdir()):
            validate_clean_session_knowledge_tree(target_knowledge_base_dir)

    return decision.model_copy(
        update={
            "inspected_primary_paths": verified_paths
            or [path.strip() for path in decision.inspected_primary_paths if path and path.strip()],
        }
    )
