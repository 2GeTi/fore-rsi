# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Three-pass independent `Checker` schemas and deterministic validators for `RsiDefaultWorkflow`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = [
    "InnerEvidenceAndDynamicsAudit",
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "validate_inner_evidence_and_dynamics_audit",
    "validate_workflow_check",
    "validate_workflow_code_and_craft_audit",
]


class WorkflowCodeAndCraftAudit(BaseModel):
    """Pass-1 blind audit of candidate workflow Python/prompt code, three-way split, and task-agnostic craft."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_code_and_craft_audit"

    inspected_candidate_files: list[str] = Field(
        default_factory=list,
        description="Complete candidate `.py`, `.j2`, `knowledge_base/`, or inherited prompt files read on disk.",
    )
    verification_commands_run: list[str] = Field(
        default_factory=list,
        description="Actual Bash commands run to verify standalone workflow loading, template rendering, and lints.",
    )
    blank_slate_and_three_way_split_clean: bool = Field(
        description=(
            "True when candidate code enforces the three-way ownership split, preserves continuous working-role "
            "conversations without resets, keeps MCP tools minimal, and works identically standalone and via hot-switch."
        )
    )
    optimization_task_agnostic_and_craft_clean: bool = Field(
        description=(
            "True when general-workflow changes hold across inference, design, and Kaggle without single-task bias, "
            "and contain zero `_foo` helpers, shims, single-incident prompt walls, or AI buzzwords."
        )
    )
    code_and_prompt_findings: RequiredText = Field(
        description="Concrete Pass-1 findings across candidate architecture, symmetric paths, and code/prompt craft."
    )
    code_and_prompt_defects: list[str] = Field(
        default_factory=list,
        description="Every concrete architectural, load/hot-switch, task-bias, `_foo`, or prompt defect uncovered in Pass 1 (`[]` only when zero defects exist).",
    )


class InnerEvidenceAndDynamicsAudit(BaseModel):
    """Pass-2 blind audit of raw inner-session primary records, workload parity, and substantive research velocity."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_inner_evidence_and_dynamics_audit"

    inspected_inner_records: list[str] = Field(
        default_factory=list,
        description=(
            "Underlying primary inner records inspected firsthand on disk (`runtime/harnesses/` "
            "transcripts, raw `artifacts/`, `lineage.sqlite3`, `shared/` scripts, or candidate "
            "workspaces/patches—never `report.md`, `frontier_brief.md`, or `record.md` alone)."
        ),
    )
    evaluation_workload_parity_verified: bool = Field(
        description=(
            "True when `#0` and candidate evaluations satisfy 100% workload or deliverable completion parity "
            "without premature timeouts, survivorship bias, or uninvalidated truncated runs (vacuously True "
            "when authoring a cold-start workflow before an inner run has executed)."
        )
    )
    substantive_velocity_and_synthesis_verified: bool = Field(
        description=(
            "True when inner dynamics demonstrate genuine frontier/behavioral/deliverable progress (or a verified cold-start/foundation "
            "milestone) rather than crash-free slot utilization over shallow local or cosmetic micro-tweaks, unmerged component wins, or abandoned fixable failures."
        )
    )
    inner_evidence_findings: RequiredText = Field(
        description="Concrete Pass-2 findings across inner evaluation accuracy, synthesis, velocity, and token/compute/disk economy."
    )
    evidence_and_dynamics_defects: list[str] = Field(
        default_factory=list,
        description="Every concrete evaluation-accuracy, stagnation, unmerged-win, fixable-failure, or deliverable defect uncovered in Pass 2 (`[]` only when zero defects exist).",
    )


class WorkflowCheckDecision(BaseModel):
    """Pass-3 final `Checker` verdict synthesizing Pass-1 workflow craft and Pass-2 inner empirical evidence."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_check"

    approved: bool = Field(
        description="True only when Pass 1 and Pass 2 both passed with zero defects; False to request rework."
    )
    reason: RequiredText = Field(
        description="Concrete code-and-evidence justification or actionable rework instructions synthesizing Passes 1 and 2."
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact declared string from `constraints.stop_conditions` when `approved=True` satisfies one.",
    )


def resolve_existing_checker_paths(
    raw_paths: list[str],
    *,
    base_directories: Sequence[Path] = (),
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths` checked against `base_directories`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if candidate_path.is_absolute():
            if candidate_path.exists():
                verified_paths.append(str(candidate_path.resolve()))
            continue
        matched = False
        for base_directory in base_directories:
            resolved_candidate = base_directory / candidate_path
            if resolved_candidate.exists():
                verified_paths.append(str(resolved_candidate.resolve()))
                matched = True
                break
        if not matched and candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return list(dict.fromkeys(verified_paths))


def validate_workflow_code_and_craft_audit(
    workflow: RsiDefaultWorkflow,
    audit: WorkflowCodeAndCraftAudit,
    *,
    candidate_directory: Path | None = None,
) -> WorkflowCodeAndCraftAudit:
    """Require Pass 1 to read real candidate files on disk and run standalone/lint checks in Bash."""
    search_bases: list[Path] = []
    for maybe_base in (
        candidate_directory,
        workflow.baseline_workspace_path(),
        workflow.session_directory,
    ):
        if maybe_base is not None and maybe_base.exists() and maybe_base not in search_bases:
            search_bases.append(maybe_base)
    if candidate_directory is not None or workflow.baseline_workspace_path() is not None:
        verified_files = resolve_existing_checker_paths(
            audit.inspected_candidate_files,
            base_directories=search_bases,
        )
        if not verified_files:
            raise ToolError(
                "Pass 1 requires reading actual candidate `.py`, `.j2`, or `knowledge_base/` files on disk; "
                "pass existing file paths in `inspected_candidate_files`."
            )
        if not filter_non_report_primary_paths(verified_files):
            raise ToolError(
                "`inspected_candidate_files` lists only derived summary reports (`record.md` / `report.md`); "
                "read the actual candidate `.py`, `.j2`, or `knowledge_base/` files directly."
            )
    else:
        verified_files = [
            path.strip() for path in audit.inspected_candidate_files if path and path.strip()
        ]
    cleaned_commands = [
        command.strip()
        for command in audit.verification_commands_run
        if command and command.strip()
    ]
    if not cleaned_commands:
        raise ToolError(
            "Run concrete Bash load, template-render, and lint checks on the candidate workflow in Pass 1 "
            "and record them in `verification_commands_run`."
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
        report = audit_fore_rsi_craft(candidate_directory)
        if report.hard_violations:
            raise ToolError(
                f"Deterministic `craft_audit` detected hard violations in `{candidate_directory}` "
                f"({list(report.hard_violations)}); mark the failing cleanliness flag `False` "
                "and list them in `code_and_prompt_defects`."
            )
    return audit.model_copy(
        update={
            "inspected_candidate_files": verified_files,
            "verification_commands_run": cleaned_commands,
            "code_and_prompt_defects": cleaned_defects,
        }
    )


def validate_inner_evidence_and_dynamics_audit(
    workflow: RsiDefaultWorkflow,
    audit: InnerEvidenceAndDynamicsAudit,
    *,
    has_inner_records: bool,
    inner_session_directory: Path | None = None,
) -> InnerEvidenceAndDynamicsAudit:
    """Require Pass 2 to inspect real inner transcripts, artifacts, or pool databases when inner records exist."""
    search_bases: list[Path] = []
    for maybe_base in (
        inner_session_directory,
        workflow.session_directory.parent,
        workflow.session_directory,
    ):
        if maybe_base is not None and maybe_base.exists() and maybe_base not in search_bases:
            search_bases.append(maybe_base)
    verified_records = resolve_existing_checker_paths(
        audit.inspected_inner_records,
        base_directories=search_bases,
    )
    if has_inner_records and not verified_records:
        raise ToolError(
            "Inner session records exist on disk, but `inspected_inner_records` has no existing paths; "
            "read raw inner transcripts, `artifacts/`, `lineage.sqlite3`, or deliverables firsthand."
        )
    if verified_records and not filter_non_report_primary_paths(verified_records):
        raise ToolError(
            "`inspected_inner_records` lists only derived summary reports (`report.md`, "
            "`frontier_brief.md`, `record.md`, `experiment_report.md`, or `watchdog/` digests). "
            "Inspect underlying `runtime/harnesses/` transcripts, `lineage.sqlite3`, raw `artifacts/`, "
            "`shared/` harnesses, or candidate workspaces/patches directly."
        )
    cleaned_defects = [
        defect.strip()
        for defect in audit.evidence_and_dynamics_defects
        if defect and defect.strip()
    ]
    return audit.model_copy(
        update={
            "inspected_inner_records": verified_records
            or [path.strip() for path in audit.inspected_inner_records if path and path.strip()],
            "evidence_and_dynamics_defects": cleaned_defects,
        }
    )


def validate_workflow_check(
    workflow: RsiDefaultWorkflow,
    decision: WorkflowCheckDecision,
    *,
    pass1: WorkflowCodeAndCraftAudit | None = None,
    pass2: InnerEvidenceAndDynamicsAudit | None = None,
) -> WorkflowCheckDecision:
    """Enforce cross-pass zero-defect invariants and validate `confirmed_stop_condition`."""
    if decision.approved:
        failed_gates: list[str] = []
        accumulated_defects: list[str] = []
        if pass1 is not None:
            if not pass1.blank_slate_and_three_way_split_clean:
                failed_gates.append("Pass 1 `blank_slate_and_three_way_split_clean=False`")
            if not pass1.optimization_task_agnostic_and_craft_clean:
                failed_gates.append("Pass 1 `optimization_task_agnostic_and_craft_clean=False`")
            accumulated_defects.extend(pass1.code_and_prompt_defects)
        if pass2 is not None:
            if not pass2.evaluation_workload_parity_verified:
                failed_gates.append("Pass 2 `evaluation_workload_parity_verified=False`")
            if not pass2.substantive_velocity_and_synthesis_verified:
                failed_gates.append("Pass 2 `substantive_velocity_and_synthesis_verified=False`")
            accumulated_defects.extend(pass2.evidence_and_dynamics_defects)
        if failed_gates or accumulated_defects:
            raise ToolError(
                "Cannot approve (`approved=True`) when Pass 1 or Pass 2 failed gates or recorded defects "
                f"(failed_gates={failed_gates}, defects={accumulated_defects}). Set `approved=False` and "
                "return actionable rework instructions to `Supervisor`."
            )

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
