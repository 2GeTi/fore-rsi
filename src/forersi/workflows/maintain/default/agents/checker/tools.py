# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Two-pass zero-poisoning blind review schemas and validators for `ForersiMaintainWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import is_git_working_tree_dirty
from forersi.workflows.rsi.change_ledger import collect_git_worktree_files, run_git_query

from ..maintainer.tools import (
    enforce_evolve_worktree_cleanliness,
    resolve_parent_worktree_path,
    resolve_worktree_base_revision,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = [
    "BlindTechnicalReview",
    "MaintenanceCheckDecision",
    "validate_blind_technical_review",
    "validate_maintenance_check",
]

type MaintenanceRejectionKind = Literal["premise_or_bloat", "local_defect"]


class BlindTechnicalReview(BaseModel):
    """Pass-1 zero-poisoning blind review: Pass-0 premise, reconstruction, probe, and architecture."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_blind_technical_review"

    premise_and_scope_sound: bool
    zero_ceremony_ux: bool = True
    independent_reconstruction: RequiredText
    adversarial_probe_attempted: RequiredText
    complete_modules_read: list[str] = Field(default_factory=list)
    historical_and_symmetry_verified: bool
    blank_slate_and_agnostic_verified: bool
    blocking_defects: list[str] = Field(default_factory=list)
    followup_notes: list[str] = Field(default_factory=list)


class MaintenanceCheckDecision(BaseModel):
    """Pass-2 final blind verdict covering code quality, bilingual docs, local checks, and PR auth."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_check"

    approved: bool
    checks_executed: list[str] = Field(default_factory=list)
    code_style_and_docs_clean: bool = True
    local_verification_passed: bool = True
    blocking_defects: list[str] = Field(default_factory=list)
    rejection_kind: MaintenanceRejectionKind | None = None
    followup_notes: list[str] = Field(default_factory=list)
    reason: RequiredText
    confirmed_stop_condition: str | None = None


def validate_blind_technical_review(
    workflow: ForersiMaintainWorkflow,
    review: BlindTechnicalReview,
    *,
    base_directory: Path | None = None,
) -> BlindTechnicalReview:
    """Require Pass 1 to read complete modified/owning modules on disk."""
    verified_paths = resolve_existing_audit_paths(
        review.complete_modules_read, base_directory=base_directory
    )
    if not verified_paths or not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "Pass 1 requires reading actual worktree source modules, templates, or docs in `complete_modules_read`."
        )
    if (
        workflow.checkpoint.active_mode == "evolve"
        and base_directory is not None
        and (base_directory / ".git").exists()
    ):
        base_revision = resolve_worktree_base_revision(workflow, base_directory)
        parent_worktree = resolve_parent_worktree_path(workflow, base_directory)
        changed = {
            str(path.resolve())
            for path in discover_git_changed_paths(
                base_directory, git_base=base_revision, parent_directory=parent_worktree
            )
            if path.suffix in {".py", ".rs", ".j2", ".md"}
        }
        if changed and not (set(verified_paths) & changed):
            raise ToolError(
                f"`complete_modules_read` omits all modified files in the candidate diff ({sorted(changed)[:5]})."
            )
    return review.model_copy(
        update={
            "complete_modules_read": verified_paths,
            "blocking_defects": [i.strip() for i in review.blocking_defects if i and i.strip()],
            "followup_notes": [i.strip() for i in review.followup_notes if i and i.strip()],
        }
    )


def validate_maintenance_check(
    workflow: ForersiMaintainWorkflow,
    decision: MaintenanceCheckDecision,
    *,
    pass1: BlindTechnicalReview | None = None,
    base_directory: Path | None = None,
    inspected_paths: Sequence[str] = (),
    is_zero_code_closure: bool = False,
) -> MaintenanceCheckDecision:
    """Enforce zero blocking defects, clean worktree, mechanical hygiene, `rejection_kind`, and zero-code verification."""
    cleaned_checks = [c.strip() for c in decision.checks_executed if c and c.strip()]
    cleaned_blocking = [i.strip() for i in decision.blocking_defects if i and i.strip()]
    cleaned_followups = [i.strip() for i in decision.followup_notes if i and i.strip()]

    if decision.approved:
        enforce_wt = workflow.checkpoint.active_mode == "evolve"
        failed: list[str] = []
        blocking: list[str] = list(cleaned_blocking)
        if pass1 is not None:
            if not pass1.premise_and_scope_sound:
                failed.append("premise_and_scope_sound=False")
            if enforce_wt:
                for flag_name in (
                    "zero_ceremony_ux",
                    "historical_and_symmetry_verified",
                    "blank_slate_and_agnostic_verified",
                ):
                    if not getattr(pass1, flag_name):
                        failed.append(f"{flag_name}=False")
            blocking.extend(pass1.blocking_defects)
        if enforce_wt:
            if not decision.code_style_and_docs_clean:
                failed.append("code_style_and_docs_clean=False")
            if not decision.local_verification_passed:
                failed.append("local_verification_passed=False")
            if is_zero_code_closure and not cleaned_checks:
                raise ToolError(
                    "Approving a zero-code closure in `evolve` mode requires running reproduction or log checks in `checks_executed`."
                )
        if failed or blocking:
            raise ToolError(
                f"Cannot approve (`approved=True`) while failed checks or blocking defects exist ({failed}, {blocking})."
            )
        if enforce_wt and base_directory is not None:
            enforce_evolve_worktree_cleanliness(
                base_directory, target_paths=inspected_paths or None, expected_deleted=()
            )
        resolved_rejection: MaintenanceRejectionKind | None = None
    elif pass1 is not None and (
        not pass1.premise_and_scope_sound
        or not pass1.zero_ceremony_ux
        or not pass1.blank_slate_and_agnostic_verified
    ):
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
            "checks_executed": cleaned_checks,
            "blocking_defects": cleaned_blocking,
            "rejection_kind": resolved_rejection,
            "followup_notes": cleaned_followups,
            "reason": decision.reason.strip(),
            "confirmed_stop_condition": clean_stop,
        }
    )


def discover_git_changed_paths(
    root_directory: Path,
    git_base: str | None = None,
    *,
    parent_directory: Path | None = None,
) -> list[Path]:
    """Return existing modified, added, or untracked files under `root_directory` via `git`."""
    resolved_root = root_directory.expanduser().resolve()
    if (
        parent_directory is not None
        and parent_directory.is_dir()
        and (resolved_parent := parent_directory.expanduser().resolve()) != resolved_root
        and (resolved_parent / ".git").exists()
        and is_git_working_tree_dirty(resolved_parent)
    ):
        parent_map = collect_git_worktree_files(resolved_parent)
        candidate_map = collect_git_worktree_files(resolved_root)
        return sorted(
            (resolved_root / relative_path).resolve()
            for relative_path in (set(parent_map) | set(candidate_map))
            if parent_map.get(relative_path) != candidate_map.get(relative_path)
            and (resolved_root / relative_path).is_file()
        )
    discovered: set[Path] = set()
    commands = ([["diff", "--name-only", git_base]] if git_base else []) + [
        ["diff", "--name-only", "HEAD"],
        ["ls-files", "--others", "--exclude-standard"],
    ]
    for args in commands:
        for line in run_git_query(resolved_root, args).splitlines():
            if (
                line.strip()
                and (candidate_path := (resolved_root / line.strip()).resolve()).is_file()
            ):
                discovered.add(candidate_path)
    return sorted(discovered)


def resolve_existing_audit_paths(
    raw_paths: list[str],
    *,
    base_directory: Path | None = None,
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths`."""
    verified: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        resolved = (
            candidate_path
            if candidate_path.is_absolute() or base_directory is None
            else base_directory / candidate_path
        )
        if resolved.exists():
            verified.append(str(resolved.resolve()))
    return verified
