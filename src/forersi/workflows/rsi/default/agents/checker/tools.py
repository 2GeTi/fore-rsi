# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pass independent `Checker` schemas and validators for `RsiDefaultWorkflow`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = [
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "validate_workflow_check",
    "validate_workflow_code_and_craft_audit",
]

type RsiRejectionKind = Literal["premise_or_bloat", "local_defect"]


class WorkflowCodeAndCraftAudit(BaseModel):
    """Pass-1 blind check of candidate workflow diff ledger, delta-only layout, and task-agnostic craft."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_code_and_craft_audit"

    inspected_candidate_files: list[str] = Field(default_factory=list)
    verification_commands_run: list[str] = Field(default_factory=list)
    blank_slate_and_three_way_split_clean: bool
    optimization_task_agnostic_and_craft_clean: bool
    code_and_prompt_findings: RequiredText
    code_and_prompt_defects: list[str] = Field(default_factory=list)


class WorkflowCheckDecision(BaseModel):
    """Pass-2 inner-evidence check and final blind `Checker` verdict."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_check"

    inspected_inner_records: list[str] = Field(default_factory=list)
    evaluation_workload_parity_verified: bool = True
    substantive_velocity_and_synthesis_verified: bool = True
    evidence_and_dynamics_defects: list[str] = Field(default_factory=list)
    approved: bool
    rejection_kind: RsiRejectionKind | None = None
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


def validate_workflow_code_and_craft_audit(
    workflow: RsiDefaultWorkflow,
    audit: WorkflowCodeAndCraftAudit,
    *,
    candidate_directory: Path | None = None,
) -> WorkflowCodeAndCraftAudit:
    """Require Pass 1 to read real candidate files on disk and verify mechanical hygiene."""
    bases = [
        base_dir
        for base_dir in (
            candidate_directory,
            workflow.baseline_workspace_path(),
            workflow.session_directory,
        )
        if base_dir is not None and base_dir.exists()
    ]
    if candidate_directory is not None or workflow.baseline_workspace_path() is not None:
        verified_files = resolve_existing_checker_paths(
            audit.inspected_candidate_files, base_directories=bases
        )
        if not verified_files or not filter_non_report_primary_paths(verified_files):
            raise ToolError(
                "Pass 1 requires reading actual candidate `.py`, `.j2`, or `knowledge_base/` files on disk."
            )
    else:
        verified_files = [
            path.strip() for path in audit.inspected_candidate_files if path and path.strip()
        ]
    cleaned_commands = [
        cmd.strip() for cmd in audit.verification_commands_run if cmd and cmd.strip()
    ]
    if not cleaned_commands:
        raise ToolError(
            "Run Bash load, template-render, and lint checks in `verification_commands_run`."
        )
    cleaned_defects = [
        defect.strip() for defect in audit.code_and_prompt_defects if defect and defect.strip()
    ]
    if (
        candidate_directory is not None
        and candidate_directory.is_dir()
        and (
            audit.blank_slate_and_three_way_split_clean
            or audit.optimization_task_agnostic_and_craft_clean
        )
        and not cleaned_defects
    ):
        report = check_workflow_hygiene(candidate_directory, knowledge_source="builtin")
        if report.violations:
            raise ToolError(
                f"Mechanical hygiene violations in `{candidate_directory}`: {list(report.violations)}"
            )
    return audit.model_copy(
        update={
            "inspected_candidate_files": verified_files,
            "verification_commands_run": cleaned_commands,
            "code_and_prompt_defects": cleaned_defects,
        }
    )


def validate_workflow_check(
    workflow: RsiDefaultWorkflow,
    decision: WorkflowCheckDecision,
    *,
    pass1: WorkflowCodeAndCraftAudit | None = None,
    has_inner_records: bool = False,
    inner_session_directory: Path | None = None,
) -> WorkflowCheckDecision:
    """Validate Pass-2 primary inner-record inspection, cross-pass consistency, and `rejection_kind`."""
    bases = [
        b
        for b in (
            inner_session_directory,
            workflow.session_directory.parent,
            workflow.session_directory,
        )
        if b is not None and b.exists()
    ]
    verified_records = resolve_existing_checker_paths(
        decision.inspected_inner_records, base_directories=bases
    )
    if has_inner_records and not verified_records:
        raise ToolError(
            "Inner session records exist on disk, but `inspected_inner_records` is empty."
        )
    if verified_records and not filter_non_report_primary_paths(verified_records):
        raise ToolError(
            "`inspected_inner_records` lists only derived summary reports; inspect raw transcripts, `lineage.sqlite3`, or `artifacts/`."
        )

    cleaned_defects = [d.strip() for d in decision.evidence_and_dynamics_defects if d and d.strip()]
    if decision.approved:
        failed: list[str] = []
        defects: list[str] = list(cleaned_defects)
        if pass1 is not None:
            if not pass1.blank_slate_and_three_way_split_clean:
                failed.append("blank_slate_and_three_way_split_clean=False")
            if not pass1.optimization_task_agnostic_and_craft_clean:
                failed.append("optimization_task_agnostic_and_craft_clean=False")
            defects.extend(pass1.code_and_prompt_defects)
        if not decision.evaluation_workload_parity_verified:
            failed.append("evaluation_workload_parity_verified=False")
        if not decision.substantive_velocity_and_synthesis_verified:
            failed.append("substantive_velocity_and_synthesis_verified=False")
        if failed or defects:
            raise ToolError(
                f"Cannot approve while checks failed or defects remain ({failed}, {defects})."
            )
        resolved_rejection: RsiRejectionKind | None = None
    elif pass1 is not None and not pass1.blank_slate_and_three_way_split_clean:
        resolved_rejection = "premise_or_bloat"
    else:
        resolved_rejection = decision.rejection_kind or "local_defect"

    clean_stop = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if not decision.approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = workflow.task.current_task
        declared = revision.task_submission.constraints.stop_conditions if revision else ()
        if clean_stop not in declared:
            raise ToolError(f"`confirmed_stop_condition` {clean_stop!r} not in {list(declared)}.")

    return decision.model_copy(
        update={
            "inspected_inner_records": verified_records
            or [p.strip() for p in decision.inspected_inner_records if p and p.strip()],
            "evidence_and_dynamics_defects": cleaned_defects,
            "rejection_kind": resolved_rejection,
            "reason": decision.reason.strip(),
            "followup_notes": [
                note.strip() for note in decision.followup_notes if note and note.strip()
            ],
            "confirmed_stop_condition": clean_stop,
        }
    )


def resolve_existing_checker_paths(
    raw_paths: list[str],
    *,
    base_directories: Sequence[Path] = (),
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths` checked against `base_directories`."""
    verified: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if candidate_path.is_absolute():
            if candidate_path.exists():
                verified.append(str(candidate_path.resolve()))
            continue
        matched = next(
            (
                base_dir / candidate_path
                for base_dir in base_directories
                if (base_dir / candidate_path).exists()
            ),
            None,
        )
        if matched is not None:
            verified.append(str(matched.resolve()))
        elif candidate_path.exists():
            verified.append(str(candidate_path.resolve()))
    return list(dict.fromkeys(verified))
