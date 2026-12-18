# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Four-pass full-module blind review schemas and deterministic cross-pass validators for `ForersiMaintainWorkflow`'s `CheckerAgent`."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflows.maintain.craft_audit import (
    audit_fore_rsi_craft,
    discover_git_changed_paths,
    find_stray_build_artifacts,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = [
    "MaintenanceCheckDecision",
    "Pass1FunctionalReview",
    "Pass2ArchitectureAndAgnosticismReview",
    "Pass3CraftUiAndDocsReview",
    "validate_maintenance_check",
    "validate_pass1_functional_review",
    "validate_pass2_architecture_review",
    "validate_pass3_craft_and_docs_review",
]


class Pass1FunctionalReview(BaseModel):
    """Pass-1 blind review: motivation & premise gate, full-module reads, failure paths, and symmetric sibling surfaces."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_pass1_functional_review"

    premise_and_motivation_sound: bool = Field(
        description=(
            "True when (in `evolve` mode) the problem is real, reachable, synthesizes complementary `--reference` wins, "
            "and is solved at the single owning boundary, or (in `audit`/`review_pr` mode) `Maintainer` evaluated the target's motivation, trajectories, and root causes accurately."
        )
    )
    zero_ceremony_ux_and_crash_safe_state: bool = Field(
        default=True,
        description=(
            "True when no gratuitous CLI subcommands, flags, or bundle formats (`export`/`import`/`--archive`) "
            "were added where existing commands + continuously self-contained crash-safe live on-disk state "
            "+ natural name/path inputs suffice."
        ),
    )
    complete_modules_read: list[str] = Field(
        default_factory=list,
        description="Complete owning and caller/callee files read end to end on disk (never diff-only).",
    )
    symmetric_paths_verified: bool = Field(
        description=(
            "True when (in `evolve` mode) all sibling lifecycles, live/dormant views, horizontal/vertical controls, 4 harnesses, "
            "3 OSes, packaging manifests, and EN/ZH surfaces hold, or (in `audit`/`review_pr` mode) `Maintainer`'s report audited all symmetric paths accurately."
        )
    )
    local_gates_verified: bool = Field(
        default=True,
        description=(
            "True when local lint, 3-OS typecheck, native/Rust test, packaging, `validate_knowledge_tree`, and coarse-grained E2E execution evidence is verified "
            "(in `audit`/`review_pr` mode, True when `Maintainer` ran and reported the target's actual check outcomes accurately)."
        ),
    )
    pass1_findings: RequiredText = Field(
        description="Concrete Pass-1 findings across premise validity, symmetric paths, and error/rollback/concurrency branches."
    )
    pass1_defects: list[str] = Field(
        default_factory=list,
        description=(
            "Every concrete functional, concurrency, rollback, or symmetric-path defect in the candidate (`evolve` mode) "
            "or missed/misreported finding in `Maintainer`'s diagnostic/PR review deliverable (`audit`/`review_pr` mode); `[]` only when zero defects exist."
        ),
    )


class Pass2ArchitectureAndAgnosticismReview(BaseModel):
    """Pass-2 blind review: `git log -S/-L` historical invariants, blank-slate subtraction, directory boundaries, and optimization-task-agnosticism."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_pass2_architecture_review"

    inspected_files: list[str] = Field(
        default_factory=list,
        description="Real worktree or repository files inspected during Pass 2.",
    )
    historical_invariants_preserved: bool = Field(
        description=(
            "True when (in `evolve` mode) `git log -S/-L` historical OS, harness, numerical, lifecycle, and UX invariants remain intact, "
            "or (in `audit`/`review_pr` mode) `Maintainer`'s report audited historical invariants accurately."
        )
    )
    blank_slate_and_directory_clean: bool = Field(
        description=(
            "True when (in `evolve` mode) single-owner directory placement, overlay assimilation, `validate_knowledge_tree`, "
            "and blank-slate subtraction hold, or (in `audit`/`review_pr` mode) `Maintainer`'s report audited architectural/directory issues accurately."
        )
    )
    no_arbitrary_caps_or_magic_ceilings: bool = Field(
        default=True,
        description=(
            "True when zero arbitrary heuristic round, retry, word, or calendar ceilings (such as fixed `8 days` "
            "or `N rounds` cutoffs) were introduced as substitutes for causal state, event, or provider-driven termination."
        ),
    )
    optimization_task_agnostic: bool = Field(
        description=(
            "True when (in `evolve` mode) general runtime, TUI/reporting, and general workflows hold cleanly across `inference`, `design`, "
            "and `Kaggle` with zero single-task leakage, or (in `audit`/`review_pr` mode) `Maintainer`'s report audited task-agnosticism accurately."
        )
    )
    pass2_findings: RequiredText = Field(
        description="Concrete Pass-2 findings across historical invariants, blank-slate subtraction, directory boundaries, and optimization-task-agnosticism."
    )
    pass2_defects: list[str] = Field(
        default_factory=list,
        description=(
            "Every architectural, directory, historical-regression, `knowledge_base/`, ghost-folder, or task-bias defect in the candidate (`evolve` mode) "
            "or missed/misreported architectural finding in `Maintainer`'s diagnostic/PR report (`audit`/`review_pr` mode); `[]` only when zero defects exist."
        ),
    )


class Pass3CraftUiAndDocsReview(BaseModel):
    """Pass-3 blind review: command-backed audit of code style, naming, docstrings, UI/copy, anti-buzzword prose, and bold-free bilingual docs."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_pass3_craft_and_docs_review"

    checks_executed: list[str] = Field(
        default_factory=list,
        description="Actual `rg` or file-read commands run in Pass 3 to verify `_foo`, SPDX headers, docstrings, buzzwords, bold emphasis, and `*_zh.md` sync.",
    )
    code_style_and_docstrings_clean: bool = Field(
        description=(
            "True when (in `evolve` mode) unabbreviated names, zero `_foo` helpers, top-down ordering, Apache-2.0 SPDX headers, "
            "query/mutation separation, and ASCII flow docstrings hold, or (in `audit`/`review_pr` mode) `Maintainer`'s report audited code style accurately."
        )
    )
    ui_copy_and_bilingual_docs_clean: bool = Field(
        description=(
            "True when (in `evolve` mode) UI/copy is proportional and jolt-free without micro-print or AI buzzwords and `*.md` + `*_zh.md` docs "
            "are synced and free of `**` bold, or (in `audit`/`review_pr` mode) `Maintainer`'s report audited UI/copy/docs accurately."
        )
    )
    pass3_findings: RequiredText = Field(
        description="Concrete Pass-3 findings across code craft, UI/copy, anti-buzzword prose, and bilingual documentation."
    )
    pass3_defects: list[str] = Field(
        default_factory=list,
        description=(
            "Every naming, `_foo`, ordering, SPDX, docstring, UI, buzzword, or bold/bilingual doc defect in the candidate (`evolve` mode) "
            "or missed/misreported craft finding in `Maintainer`'s diagnostic/PR report (`audit`/`review_pr` mode); `[]` only when zero defects exist."
        ),
    )


class MaintenanceCheckDecision(BaseModel):
    """Pass-4 final blind verdict synthesizing Passes 1–3, local verification gates, and remote-PR authorization."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_check"

    approved: bool = Field(
        description=(
            "True only when Passes 1, 2, and 3 uncovered zero defects (`pass1..3_defects=[]`), remote-PR authorization holds, "
            "and (in `evolve` mode) all cleanliness and local verification gates pass."
        )
    )
    reason: RequiredText = Field(
        description="Concrete code-and-evidence justification or actionable rework instructions synthesizing Passes 1–4."
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact declared string from `constraints.stop_conditions` when `approved=True` satisfies one.",
    )


def validate_pass1_functional_review(
    workflow: ForersiMaintainWorkflow,
    review: Pass1FunctionalReview,
    *,
    base_directory: Path | None = None,
) -> Pass1FunctionalReview:
    """Require Pass 1 to read complete modified/owning modules on disk rather than diff-only snippets."""
    if not review.complete_modules_read:
        raise ToolError(
            "Pass 1 requires reading complete owning and caller files (never diff-only); "
            "record the files read in `complete_modules_read`."
        )
    verified_paths = resolve_existing_audit_paths(
        review.complete_modules_read,
        base_directory=base_directory,
    )
    if not verified_paths:
        raise ToolError(
            "None of the paths in `complete_modules_read` exist on disk; pass actual module paths read."
        )
    if not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`complete_modules_read` lists only derived summary reports (`record.md`, `report.md`, "
            "or `watchdog/` reviews); read the actual worktree source modules, templates, or docs directly."
        )
    if (
        workflow.checkpoint.active_mode == "evolve"
        and base_directory is not None
        and (base_directory / ".git").exists()
    ):
        base_revision = resolve_candidate_base_revision(workflow, base_directory)
        changed_paths = {
            str(changed_path.resolve())
            for changed_path in discover_git_changed_paths(
                base_directory,
                git_base=base_revision,
            )
            if changed_path.suffix in {".py", ".rs", ".j2", ".md"}
        }
        if changed_paths and not (set(verified_paths) & changed_paths):
            sample_changed = sorted(changed_paths)[:5]
            raise ToolError(
                "`complete_modules_read` does not include any modified file from the candidate "
                f"worktree diff ({sample_changed}); read the actual changed modules end to end."
            )
    cleaned_defects = [
        defect.strip() for defect in review.pass1_defects if defect and defect.strip()
    ]
    return review.model_copy(
        update={
            "complete_modules_read": verified_paths,
            "pass1_defects": cleaned_defects,
        }
    )


def validate_pass2_architecture_review(
    workflow: ForersiMaintainWorkflow,
    review: Pass2ArchitectureAndAgnosticismReview,
    *,
    base_directory: Path | None = None,
) -> Pass2ArchitectureAndAgnosticismReview:
    """Require Pass 2 to inspect real files on disk when auditing blank-slate architecture and task-agnosticism."""
    verified_paths = resolve_existing_audit_paths(
        review.inspected_files,
        base_directory=base_directory,
    )
    if not verified_paths:
        raise ToolError(
            "Pass 2 requires inspecting real worktree modules, prompts, or directories on disk; "
            "list existing paths in `inspected_files`."
        )
    if not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`inspected_files` lists only derived summary reports (`record.md`, `report.md`, or "
            "`watchdog/` reviews); inspect underlying worktree modules, prompts, or `knowledge_base/` files directly."
        )
    cleaned_defects = [
        defect.strip() for defect in review.pass2_defects if defect and defect.strip()
    ]
    if (
        workflow.checkpoint.active_mode == "evolve"
        and review.blank_slate_and_directory_clean
        and not cleaned_defects
        and base_directory is not None
    ):
        report = audit_fore_rsi_craft(
            base_directory,
            target_paths=verified_paths,
        )
        if report.hard_violations:
            raise ToolError(
                "Deterministic `craft_audit` detected hard violations in the inspected worktree "
                f"({list(report.hard_violations)}); set `blank_slate_and_directory_clean=False` "
                "and list them in `pass2_defects`."
            )
    return review.model_copy(
        update={
            "inspected_files": verified_paths,
            "pass2_defects": cleaned_defects,
        }
    )


def validate_pass3_craft_and_docs_review(
    workflow: ForersiMaintainWorkflow,
    review: Pass3CraftUiAndDocsReview,
    *,
    base_directory: Path | None = None,
    inspected_paths: Sequence[str] = (),
) -> Pass3CraftUiAndDocsReview:
    """Require Pass 3 to execute concrete searches/inspections across code craft, UI copy, and bilingual docs."""
    cleaned_checks = [check.strip() for check in review.checks_executed if check and check.strip()]
    if not cleaned_checks:
        raise ToolError(
            "Pass 3 requires running concrete `rg`, `craft_audit`, and file-inspection checks for `_foo`, "
            "SPDX headers, ASCII docstrings, buzzwords, bold emphasis, and `*_zh.md` sync; list them in `checks_executed`."
        )
    cleaned_defects = [
        defect.strip() for defect in review.pass3_defects if defect and defect.strip()
    ]
    if (
        workflow.checkpoint.active_mode == "evolve"
        and review.code_style_and_docstrings_clean
        and review.ui_copy_and_bilingual_docs_clean
        and not cleaned_defects
        and base_directory is not None
    ):
        report = audit_fore_rsi_craft(
            base_directory,
            target_paths=list(inspected_paths) if inspected_paths else None,
        )
        if report.hard_violations:
            raise ToolError(
                "Deterministic `craft_audit` detected hard craft/doc violations "
                f"({list(report.hard_violations)}); mark the failing cleanliness flag `False` "
                "and record them in `pass3_defects`."
            )
    return review.model_copy(
        update={
            "checks_executed": cleaned_checks,
            "pass3_defects": cleaned_defects,
        }
    )


def validate_maintenance_check(
    workflow: ForersiMaintainWorkflow,
    decision: MaintenanceCheckDecision,
    *,
    pass1: Pass1FunctionalReview | None = None,
    pass2: Pass2ArchitectureAndAgnosticismReview | None = None,
    pass3: Pass3CraftUiAndDocsReview | None = None,
    base_directory: Path | None = None,
) -> MaintenanceCheckDecision:
    """Enforce cross-pass zero-defect invariants and validate `confirmed_stop_condition`."""
    if decision.approved:
        active_mode = workflow.checkpoint.active_mode
        enforce_worktree_cleanliness_booleans = active_mode == "evolve"
        failed_gates: list[str] = []
        accumulated_defects: list[str] = []
        if pass1 is not None:
            if not pass1.premise_and_motivation_sound:
                failed_gates.append("Pass 1 `premise_and_motivation_sound=False`")
            if enforce_worktree_cleanliness_booleans:
                if not pass1.zero_ceremony_ux_and_crash_safe_state:
                    failed_gates.append("Pass 1 `zero_ceremony_ux_and_crash_safe_state=False`")
                if not pass1.symmetric_paths_verified:
                    failed_gates.append("Pass 1 `symmetric_paths_verified=False`")
                if not pass1.local_gates_verified:
                    failed_gates.append("Pass 1 `local_gates_verified=False`")
            accumulated_defects.extend(pass1.pass1_defects)
        if pass2 is not None:
            if enforce_worktree_cleanliness_booleans:
                if not pass2.historical_invariants_preserved:
                    failed_gates.append("Pass 2 `historical_invariants_preserved=False`")
                if not pass2.blank_slate_and_directory_clean:
                    failed_gates.append("Pass 2 `blank_slate_and_directory_clean=False`")
                if not pass2.no_arbitrary_caps_or_magic_ceilings:
                    failed_gates.append("Pass 2 `no_arbitrary_caps_or_magic_ceilings=False`")
                if not pass2.optimization_task_agnostic:
                    failed_gates.append("Pass 2 `optimization_task_agnostic=False`")
            accumulated_defects.extend(pass2.pass2_defects)
        if pass3 is not None:
            if enforce_worktree_cleanliness_booleans:
                if not pass3.code_style_and_docstrings_clean:
                    failed_gates.append("Pass 3 `code_style_and_docstrings_clean=False`")
                if not pass3.ui_copy_and_bilingual_docs_clean:
                    failed_gates.append("Pass 3 `ui_copy_and_bilingual_docs_clean=False`")
            accumulated_defects.extend(pass3.pass3_defects)
        if failed_gates or accumulated_defects:
            raise ToolError(
                "Cannot approve (`approved=True`) when earlier review passes failed gates or recorded defects "
                f"(failed_gates={failed_gates}, defects={accumulated_defects}). Set `approved=False` and "
                "return actionable rework instructions to `Maintainer`."
            )
        if enforce_worktree_cleanliness_booleans and base_directory is not None:
            stray_artifacts = find_stray_build_artifacts(base_directory)
            if stray_artifacts:
                raise ToolError(
                    "Cannot approve (`approved=True`) while temporary packaging/build artifacts "
                    f"remain in `{base_directory}` ({stray_artifacts}); bounce back to `Maintainer`."
                )

    clean_stop_condition = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if not decision.approved:
            raise ToolError("`confirmed_stop_condition` may only be set when `approved=True`.")
        revision = workflow.task.current_task
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} does not match declared "
                f"`constraints.stop_conditions`: {list(declared_conditions)}."
            )
    return decision.model_copy(
        update={
            "reason": decision.reason.strip(),
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def resolve_candidate_base_revision(
    workflow: ForersiMaintainWorkflow,
    base_directory: Path,
) -> str | None:
    """Return the primary repository `HEAD` commit SHA when auditing a separate candidate worktree."""
    raw_repository = workflow.checkpoint.repository_root
    if not raw_repository:
        return None
    repository_root = Path(raw_repository).expanduser().resolve()
    if not repository_root.is_dir() or repository_root == base_directory.expanduser().resolve():
        return None
    completed = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if completed.returncode != 0:
        return None
    base_commit = completed.stdout.strip()
    return base_commit or None


def resolve_existing_audit_paths(
    raw_paths: list[str],
    *,
    base_directory: Path | None = None,
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if not candidate_path.is_absolute() and base_directory is not None:
            candidate_path = base_directory / candidate_path
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return verified_paths
