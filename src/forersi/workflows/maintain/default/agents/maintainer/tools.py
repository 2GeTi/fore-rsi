# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional worktree allocation and multi-step turn schemas for `MaintainerAgent`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    provision_workspace_checkout,
    resolve_git_common_dir,
)
from forersi.workflows.maintain.craft_audit import (
    audit_fore_rsi_craft,
    find_stray_build_artifacts,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow
    from .agent import MaintainerAgent

__all__ = [
    "BlankSlateDesignPlan",
    "CraftAndSymmetrySelfAudit",
    "HistoryAndImpactAudit",
    "MaintenanceAction",
    "MaintenanceDeepIssueExcavation",
    "MaintenanceMode",
    "MaintenanceTurnDecision",
    "ModuleArchitectureSelfAudit",
    "WorktreeImplementationReport",
    "WorktreeVerificationReport",
    "commit_maintenance_turn",
    "create_maintenance_candidate",
    "resolve_active_maintainer_worktree",
    "validate_blank_slate_plan",
    "validate_craft_and_symmetry_self_audit",
    "validate_history_and_impact_audit",
    "validate_maintenance_deep_issue_excavation",
    "validate_module_architecture_self_audit",
    "validate_worktree_implementation_report",
    "validate_worktree_verification_report",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
REMOTE_PR_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:git\s+(?:\S+\s+)*push\b|gh\s+pr\s+(?:create|edit|merge|review|comment|close|reopen|ready)\b|gh\s+api\b[^\n]*\s(?:-X|--method)\s*(?:POST|PUT|PATCH|DELETE)\b)",
    re.IGNORECASE,
)

type MaintenanceMode = Literal["evolve", "audit", "review_pr"]
type MaintenanceAction = Literal[
    "continue_iteration",
    "retire_candidate",
    "promote_candidate",
    "finish",
]


class HistoryAndImpactAudit(BaseModel):
    """Step-1 pre-edit archaeology (`git log -S/-L`, CI, `--reference`) and live symmetric Impact audit."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_history_and_impact_audit"

    mode: MaintenanceMode = Field(
        description=(
            "'evolve' when discovering issues, polishing built-in workflows, consolidating `knowledge_base/`/tools, "
            "or refining ForeRSI code; 'audit' for read-only proactive problem discovery across `outputs/` trajectories "
            "and the repository; 'review_pr' when reviewing an existing PR."
        )
    )
    repository_root: RequiredText = Field(
        description="Absolute path of the ForeRSI Git repository root."
    )
    inspected_files_and_logs: list[str] = Field(
        default_factory=list,
        description="Complete files, `--reference` transcripts, or `git log` commands inspected in Step 1.",
    )
    historical_invariants_to_preserve: RequiredText = Field(
        description="Concrete OS, harness, lifecycle, numerical, or UX invariants uncovered from `git log` and docs."
    )
    symmetric_paths_to_sweep: list[str] = Field(
        default_factory=list,
        description="All sibling lifecycle/view/harness/OS/language surfaces that must stay consistent.",
    )
    initial_issues_found: list[str] = Field(
        default_factory=list,
        description="Every concrete bug, regression, task-bias leak, or craft defect uncovered in Step 1 (any entry triggers deep excavation).",
    )


class MaintenanceDeepIssueExcavation(BaseModel):
    """Dedicated deep-sweep step triggered whenever ANY defect, PR finding, or Checker/user correction is present."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_deep_issue_excavation"

    additional_inspected_files: list[str] = Field(
        default_factory=list,
        description="Absolute paths of initial drafts, untouched sibling modules, prompts, or docs audited during this deep sweep.",
    )
    earlier_missed_issues: list[str] = Field(
        default_factory=list,
        description="Sibling or earlier-draft defects uncovered across the codebase by treating the initial issue as a canary.",
    )
    deeper_root_cause: RequiredText = Field(
        description=(
            "Underlying architectural, lifecycle, or process root cause explaining why earlier "
            "design/review passes missed this class of issue and what first-principles workflow, "
            "prompt, or deterministic runtime invariant prevents the entire class going forward."
        ),
    )
    unified_fix_surfaces: list[str] = Field(
        default_factory=list,
        description="Complete set of modules, prompts, schemas, tests, and docs to resolve together in one clean cut.",
    )


class BlankSlateDesignPlan(BaseModel):
    """Step-3 principle-guided blank-slate design, 3-route comparison, and deletion plan."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_blank_slate_design_plan"

    motivation_and_premise_valid: bool = Field(
        description="True when the problem is real, reachable, and solved at the single owning boundary."
    )
    user_intent_and_protected_invariants: RequiredText = Field(
        description=(
            "Expansion of the terse user request into the full underlying goal, every implied "
            "symmetric sibling surface, and every existing safety, review, or runtime protection "
            "that MUST remain intact rather than being accidentally deleted or weakened."
        )
    )
    routes_compared_and_forward_simulation: RequiredText = Field(
        description=(
            "Explicit comparison of Route A (upstream state/data dissolution eliminating extra commands "
            "or wrappers), Route B (agent autonomy via primary context/tools/authority instead of rigid "
            "thresholds, scoring formulas, timers, or static keyword scanners), and Route C (additive "
            "deterministic plumbing), plus a 2-step forward simulation over long runs and unrelated tasks."
        )
    )
    historical_designs_and_pitfalls_checked: RequiredText = Field(
        description=(
            "Concrete check of both (a) historical design invariants protected by every touched/deleted "
            "path (`git log -S/-L`, PR rationale, subclass/hot-switch/3-OS/4-harness boundaries) and "
            "(b) previously falsified pitfalls (`outputs/` postmortems, archived workflows, reverted PRs, "
            "`meta-knowledge/`) plus 6-month scalability/multi-objective readiness."
        )
    )
    owning_modules_and_directory_plan: RequiredText = Field(
        description=(
            "Exact single-owner directory/module placement, anti-monolith decomposition of any "
            "multi-responsibility god-files (Python sub-modules or Rust `<module>/{mod.rs,...}`), "
            "cross-layer deduplication of shared parsers/state-machine helpers, top-down ordering, "
            "and public `__all__` boundaries."
        )
    )
    superseded_paths_to_delete: list[str] = Field(
        default_factory=list,
        description="Legacy shims, parallel branches, dead helpers, or redundant micro-tests verified safe to delete in the same cut.",
    )
    verification_plan: list[str] = Field(
        default_factory=list,
        description="Exact local formatter, linter, 3-OS typecheck, Rust/native test, packaging, and coarse-grained E2E commands to run.",
    )
    requires_new_worktree_execution: bool = Field(
        default=True,
        description=(
            "True when worktree edits, PR checkout, or local gate execution are still needed; "
            "False only when an already-`mature` candidate worktree satisfies the entire plan and the session is ready for `finish`."
        ),
    )


class WorktreeImplementationReport(BaseModel):
    """Step-4 isolated Git worktree implementation or PR checkout report before self-audit and gates."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_worktree_implementation_report"

    candidate_id: RequiredText = Field(
        description="Candidate `#ID` allocated via `create_maintenance_candidate` whose isolated worktree holds the change or PR checkout."
    )
    touched_or_reviewed_files: list[str] = Field(
        default_factory=list,
        description="Existing modified, added, or reviewed files inside the candidate worktree.",
    )
    deleted_paths: list[str] = Field(
        default_factory=list,
        description="Superseded files, shims, or ghost directories deleted inside the candidate worktree.",
    )
    implementation_summary: RequiredText = Field(
        description="Plain-language summary of the blank-slate edits and deletions (or checked-out PR files) completed in Step 4."
    )


class ModuleArchitectureSelfAudit(BaseModel):
    """Step-5 full-module reading, dead-code subtraction, and single-owner architecture self-audit."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_module_architecture_self_audit"

    inspected_complete_modules: list[str] = Field(
        default_factory=list,
        description="Complete modified/added/owning files read end to end inside the candidate worktree during Step 5.",
    )
    dead_and_redundant_code_cleanup_check: RequiredText = Field(
        description=(
            "Repo-wide `rg` caller trace across every touched, replaced, or newly added class, "
            "function, field, attribute, constant, `__all__` export, prompt variable, i18n key, "
            "and branch, confirming zero dead/unread fields or functions, zero superseded helpers "
            "kept alive only by `__all__` or old tests, and zero helpers duplicating an existing "
            "owning module."
        )
    )
    single_owner_decomposition_check: RequiredText = Field(
        description=(
            "Verification by reading the full execution flow that multi-responsibility god-files are "
            "split along single state/decision ownership (Python sub-modules or Rust "
            "`<module>/{mod.rs,...}`), shared parsers/cycle-runners/UI chrome live in one single "
            "owner, and zero mechanical helper fragmentation, 1-line forwarding shells, parallel "
            "mutable `dict`s, reverse `TYPE_CHECKING` host callbacks, or cross-module storage "
            "mutations exist."
        )
    )
    top_down_order_and_contracts_check: RequiredText = Field(
        description=(
            "Verification across touched Python and Rust files that primary state-owning classes and "
            "public entry functions sit on screen 1 ahead of stage helpers, all names are complete "
            "and unabbreviated (zero `_foo`, zero `sdir`/`wg`/`cur`/`hb`), and multi-stage flows "
            "carry code-aligned ASCII diagrams."
        )
    )
    unresolved_architecture_defects: list[str] = Field(
        default_factory=list,
        description=(
            "Remaining structural, dead-code, or modularity defects (`[]` in `evolve` mode after "
            "fixing every flaw in place; concrete target findings in `audit` or `review_pr` mode)."
        ),
    )


class CraftAndSymmetrySelfAudit(BaseModel):
    """Step-6 mandatory 5-dimension command-backed self-audit executed before local test gates."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_craft_and_symmetry_self_audit"

    inspection_commands_run: list[str] = Field(
        default_factory=list,
        description="Actual `rg`, `git diff`, or file-inspection commands run across the candidate worktree during Step 6.",
    )
    blank_slate_and_directory_audit: RequiredText = Field(
        description=(
            "Findings confirming single-owner directory placement, anti-monolith module decomposition "
            "(zero multi-responsibility god-file accumulation or duplicated parsers/cycle-runners/chrome "
            "blocks), assimilation of any evolved overlay workflows into first-party modules without overlay "
            "wrappers, `validate_knowledge_tree(..., source='builtin')` cleanliness on touched `knowledge_base/` "
            "trees, zero shims/monkey-patches/dead code, and zero `__pycache__` ghost folders."
        )
    )
    symmetric_and_cross_platform_audit: RequiredText = Field(
        description="Findings across `run/attach/standby/resume/hot-switch`, `active/dormant`, `horizontal/vertical`, 4 harnesses, 3 OSes, and packaging manifests."
    )
    optimization_task_agnosticism_audit: RequiredText = Field(
        description="Findings confirming general runtime, TUI, and workflows hold across `inference`, `design`, and `Kaggle` with zero single-task leakage."
    )
    code_style_and_docstrings_audit: RequiredText = Field(
        description="Findings confirming unabbreviated names, zero `_foo` helpers, top-down ordering, Apache-2.0 SPDX headers, ASCII flow docstrings, and query/mutation separation."
    )
    ui_copy_and_bilingual_docs_audit: RequiredText = Field(
        description="Findings confirming proportional jolt-free UI, zero defensive micro-print, zero banned buzzwords, zero `**` bold in Markdown docs, and native `*.md` + `*_zh.md` sync."
    )
    unresolved_defects: list[str] = Field(
        default_factory=list,
        description=(
            "Remaining defects uncovered in Step 6 (`[]` in `evolve` mode after fixing every hit in place; "
            "concrete repository/trajectory/PR findings in read-only `audit` or `review_pr` mode)."
        ),
    )


class WorktreeVerificationReport(BaseModel):
    """Step-7 full local verification gate execution and remote-PR authorization report."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_worktree_verification_report"

    candidate_id: RequiredText = Field(
        description="Candidate `#ID` allocated via `create_maintenance_candidate` whose isolated worktree holds the change or PR checkout."
    )
    commands_executed: list[str] = Field(
        default_factory=list,
        description="Actual local verification commands executed inside the candidate worktree.",
    )
    all_local_gates_passed: bool = Field(
        description="True only when every required lint, typecheck, native test, and E2E check passed locally."
    )
    remote_pr_action_taken: str | None = Field(
        default=None,
        description="Null when strictly local; otherwise exact authorized `gh pr` / `git push` action performed.",
    )
    summary_of_evidence: RequiredText = Field(
        description="Plain-language summary of code changes or PR findings and primary verification outcomes."
    )


class MaintenanceTurnDecision(BaseModel):
    """Step-8 final settlement decision for this `Maintainer` cycle."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_turn"

    action: MaintenanceAction = Field(
        description="'continue_iteration', 'retire_candidate', 'promote_candidate', or 'finish'."
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target candidate `#ID` for `retire_candidate`, `promote_candidate`, or `finish`.",
    )
    report_path: str | None = Field(
        default=None,
        description="Optional absolute path of the Markdown review written for this cycle.",
    )
    analysis_summary: RequiredText = Field(
        description="Plain-language summary of what changed or was reviewed, why it holds, and local validation proof."
    )
    experiment_summary: str | None = Field(
        default=None,
        description="Short single-line outcome label recorded on the candidate node.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='promote_candidate'` or `action='finish'` satisfies one.",
    )
    finalize_session: bool = Field(
        default=False,
        description=(
            "When `True` on `action='promote_candidate'`, conclude the maintenance session immediately "
            "once four-pass blind `Checker` approves this candidate into `'mature'`."
        ),
    )


async def create_maintenance_candidate(
    name: RequiredText,
    description: RequiredText,
    repository_path: str | None = None,
    git_revision: str = "HEAD",
    parent_exploration_ids: list[str] | None = None,
    *,
    maintainer: MaintainerAgent,
) -> dict[str, object]:
    """Allocate `#0` baseline reference or an isolated Git worktree candidate under `workspaces/<id>-<slug>/`."""
    workflow = maintainer.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot allocate a candidate before a task revision is active.")

    raw_repository = (
        repository_path.strip()
        if repository_path and repository_path.strip()
        else (workflow.checkpoint.repository_root or str(Path.cwd()))
    )
    repository_root = resolve_git_repository_root(Path(raw_repository))
    workflow.checkpoint.repository_root = str(repository_root)

    if workflow.exploration_pool.is_empty():
        baseline_item = ExplorationItem(
            exploration_id=BASELINE_ID,
            name="ForeRSI repository baseline",
            description=f"Clean `HEAD` baseline of `{repository_root}`.",
            status="mature",
            parent_exploration_ids=[],
            code_workspace_path=str(repository_root),
            experiment_result="succeeded",
            experiment_summary=f"Repository root `{repository_root.name}`.",
            analysis_summary="Registered ForeRSI repository baseline `#0`.",
            workgroup_name=maintainer.workgroup.workgroup_name,
            explorer_name=maintainer.agent_name,
            explorer_model=maintainer.agent_runtime.agent_config.model,
        )
        workflow.exploration_pool.add(
            baseline_item,
            task_revision_number=revision.revision_number,
            record_entry=f"# Baseline #0\n\n- Repository: `{repository_root}`\n",
        )

    parent_ids = list(
        dict.fromkeys(
            [
                parent_id.strip()
                for parent_id in (parent_exploration_ids or ())
                if parent_id and parent_id.strip()
            ]
            or [BASELINE_ID]
        )
    )
    for parent_id in parent_ids:
        parent_item = require_maintenance_candidate_item(workflow, parent_id)
        if parent_item.status != "mature":
            raise ToolError(
                f"Parent #{parent_id} has status {parent_item.status!r}; branch from a `'mature'` parent."
            )

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    clean_revision = git_revision.strip() or "HEAD"
    if clean_revision.startswith("-"):
        raise ToolError(
            f"Invalid `git_revision` {git_revision!r}; revision must not start with `-`."
        )

    existing_ids = [
        int(pool_item.exploration_id)
        for pool_item in workflow.exploration_pool.list()
        if pool_item.exploration_id is not None and pool_item.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    slug = (
        SLUG_CLEAN_RE.sub("-", submission.name.lower()).strip("-")[:36].strip("-")
        or "maintenance-change"
    )
    worktree_directory = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    primary_parent = require_maintenance_candidate_item(workflow, parent_ids[0])
    parent_workspace = (
        Path(primary_parent.code_workspace_path).resolve()
        if primary_parent.code_workspace_path and Path(primary_parent.code_workspace_path).is_dir()
        else repository_root
    )
    if clean_revision == "HEAD" and parent_ids[0] != BASELINE_ID and parent_workspace.is_dir():
        if not provision_workspace_checkout(
            parent_workspace, worktree_directory, overwrite_non_empty=True
        ):
            raise ToolError(
                f"Failed to provision candidate worktree from parent #{parent_ids[0]} (`{parent_workspace}`)."
            )
    else:
        common_directory = resolve_git_common_dir(repository_root) or repository_root
        with acquire_git_worktree_lock(common_directory):
            subprocess.run(
                ["git", "-C", str(repository_root), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            completed_process = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository_root),
                    "worktree",
                    "add",
                    "--detach",
                    str(worktree_directory),
                    clean_revision,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if completed_process.returncode != 0:
            raise ToolError(
                f"`git worktree add` failed for revision {clean_revision!r}: "
                f"{(completed_process.stderr or completed_process.stdout).strip()}"
            )

    candidate_item = ExplorationItem(
        exploration_id=next_id,
        name=submission.name,
        description=submission.description,
        status="exploring",
        parent_exploration_ids=parent_ids,
        code_workspace_path=str(worktree_directory),
        workgroup_name=maintainer.workgroup.workgroup_name,
        explorer_name=maintainer.agent_name,
        explorer_model=maintainer.agent_runtime.agent_config.model,
    )
    created_id = workflow.exploration_pool.add(
        candidate_item,
        task_revision_number=revision.revision_number,
        record_entry=f"# Candidate #{next_id}: {submission.name}\n\n{submission.description}\n",
    )
    maintainer.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    workflow.save_checkpoint()
    record_path = (
        workflow.exploration_pool.item_directory(created_id, candidate_item.name)
        / candidate_item.exploration_record_path
    )
    return {
        "candidate_id": created_id,
        "worktree_path": str(worktree_directory),
        "repository_root": str(repository_root),
        "record_path": str(record_path),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
    }


def commit_maintenance_turn(
    maintainer: MaintainerAgent,
    decision: MaintenanceTurnDecision,
) -> MaintenanceTurnDecision:
    """Validate final Step-8 turn settlement before retiring or invoking four-pass blind `Checker`."""
    workflow = maintainer.workflow
    clean_candidate_id = (
        decision.candidate_id.strip().lstrip("#")
        if decision.candidate_id and decision.candidate_id.strip()
        else maintainer.active_candidate_id
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not clean_candidate_id or clean_candidate_id == BASELINE_ID:
            raise ToolError(f"`{decision.action}` requires a derived candidate `#1+`.")
        candidate_item = require_maintenance_candidate_item(workflow, clean_candidate_id)
        if candidate_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_candidate_id} is already settled ({candidate_item.status})."
            )
        if decision.action == "promote_candidate":
            active_mode = (
                maintainer.current_audit.mode
                if maintainer.current_audit is not None
                else workflow.checkpoint.active_mode
            )
            if active_mode == "evolve":
                if (
                    maintainer.current_verification is not None
                    and not maintainer.current_verification.all_local_gates_passed
                ):
                    raise ToolError(
                        "Cannot promote candidate to `mature` in `evolve` mode while "
                        "`all_local_gates_passed` is False; fix failing local checks first or use `continue_iteration`."
                    )
                if (
                    maintainer.current_architecture_audit is not None
                    and maintainer.current_architecture_audit.unresolved_architecture_defects
                ):
                    raise ToolError(
                        "Cannot promote candidate in `evolve` mode while Step-5 "
                        "`unresolved_architecture_defects` remain "
                        f"({maintainer.current_architecture_audit.unresolved_architecture_defects}); "
                        "fix them in place or use `continue_iteration`."
                    )
                if (
                    maintainer.current_craft_audit is not None
                    and maintainer.current_craft_audit.unresolved_defects
                ):
                    raise ToolError(
                        "Cannot promote candidate in `evolve` mode while Step-6 `unresolved_defects` "
                        f"remain ({maintainer.current_craft_audit.unresolved_defects}); fix them in place "
                        "or use `continue_iteration`."
                    )
                if (
                    candidate_item.code_workspace_path
                    and Path(candidate_item.code_workspace_path).is_dir()
                ):
                    touched_targets = (
                        maintainer.current_implementation.touched_or_reviewed_files
                        if maintainer.current_implementation is not None
                        else None
                    )
                    deleted_targets = [
                        *(
                            maintainer.current_plan.superseded_paths_to_delete
                            if maintainer.current_plan is not None
                            else ()
                        ),
                        *(
                            maintainer.current_implementation.deleted_paths
                            if maintainer.current_implementation is not None
                            else ()
                        ),
                    ]
                    craft_report = audit_fore_rsi_craft(
                        Path(candidate_item.code_workspace_path),
                        target_paths=touched_targets,
                        expected_deleted_paths=deleted_targets,
                    )
                    if craft_report.hard_violations:
                        raise ToolError(
                            "Cannot promote candidate to `mature` in `evolve` mode; deterministic "
                            f"`craft_audit` violations remain: {list(craft_report.hard_violations)}"
                        )
                    stray_artifacts = find_stray_build_artifacts(
                        Path(candidate_item.code_workspace_path)
                    )
                    if stray_artifacts:
                        raise ToolError(
                            "Cannot promote candidate to `mature` while temporary packaging/build "
                            f"artifacts remain in the worktree ({stray_artifacts}); remove them first."
                        )
    elif decision.action == "finish":
        mature_derived = [
            pool_item
            for pool_item in workflow.exploration_pool.list()
            if pool_item.exploration_id != BASELINE_ID and pool_item.status == "mature"
        ]
        if not mature_derived:
            raise ToolError(
                "Promote at least one verified candidate or PR review report to `mature` via "
                "`promote_candidate` (audited by four-pass blind `Checker`) before calling `finish`."
            )
        if clean_candidate_id:
            chosen_item = require_maintenance_candidate_item(workflow, clean_candidate_id)
            if chosen_item.exploration_id == BASELINE_ID or chosen_item.status != "mature":
                clean_candidate_id = mature_derived[-1].exploration_id
        else:
            clean_candidate_id = mature_derived[-1].exploration_id

    clean_stop_condition = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if decision.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` is only valid on `promote_candidate` or `finish`."
            )
        revision = workflow.task.current_task
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} is not in declared "
                f"`stop_conditions`: {list(declared_conditions)}."
            )

    published_report_path: str | None = None
    raw_report = (
        decision.report_path.strip()
        if decision.report_path and decision.report_path.strip()
        else None
    )
    if raw_report is not None:
        try:
            published = maintainer.reports.publish(Path(raw_report), maintainer.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    return decision.model_copy(
        update={
            "candidate_id": clean_candidate_id,
            "report_path": published_report_path,
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def validate_history_and_impact_audit(
    maintainer: MaintainerAgent,
    audit: HistoryAndImpactAudit,
) -> HistoryAndImpactAudit:
    """Verify Step-1 repository root and required pre-edit history/symmetric-path evidence."""
    repository_root = resolve_git_repository_root(Path(audit.repository_root))
    maintainer.workflow.checkpoint.repository_root = str(repository_root)
    maintainer.workflow.checkpoint.active_mode = audit.mode
    cleaned_inspected = [
        entry.strip() for entry in audit.inspected_files_and_logs if entry and entry.strip()
    ]
    if not cleaned_inspected:
        raise ToolError(
            "Inspect real target modules, `git log -S/-L` history, or `--reference` transcripts "
            "firsthand and list them in `inspected_files_and_logs`."
        )
    if not filter_non_report_primary_paths(cleaned_inspected):
        raise ToolError(
            "`inspected_files_and_logs` lists only derived summary reports (`report.md`, "
            "`frontier_brief.md`, `record.md`, `experiment_report.md`, or `watchdog/` digests). "
            "Inspect underlying repository source modules, `git log -S/-L`, raw `runtime/harnesses/` "
            "transcripts, `lineage.sqlite3`, or raw `artifacts/` directly."
        )
    if not audit.symmetric_paths_to_sweep:
        raise ToolError(
            "List the symmetric sibling surfaces (`symmetric_paths_to_sweep`) affected by this change or PR."
        )
    cleaned_issues = [
        issue.strip() for issue in audit.initial_issues_found if issue and issue.strip()
    ]
    return audit.model_copy(
        update={
            "repository_root": str(repository_root),
            "initial_issues_found": cleaned_issues,
        }
    )


def validate_maintenance_deep_issue_excavation(
    maintainer: MaintainerAgent,
    excavation: MaintenanceDeepIssueExcavation,
) -> MaintenanceDeepIssueExcavation:
    """Verify Step-2 deep-sweep inspected real files on disk and listed unified fix surfaces."""
    repository_base = (
        Path(maintainer.workflow.checkpoint.repository_root)
        if maintainer.workflow.checkpoint.repository_root
        else Path.cwd()
    )
    cleaned_paths: list[str] = []
    for raw_path in excavation.additional_inspected_files:
        candidate_path = raw_path.strip()
        if not candidate_path:
            continue
        resolved = Path(candidate_path).expanduser()
        if not resolved.is_absolute():
            resolved = (repository_base / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected path `{candidate_path}` does not exist on disk; read real repository "
                "modules, prompts, or docs and pass their actual paths."
            )
        cleaned_paths.append(str(resolved))
    if not cleaned_paths:
        raise ToolError(
            "`additional_inspected_files` is empty: read untouched sibling modules, initial drafts, "
            "or docs on disk to uncover missed issues before planning the fix."
        )
    if not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`additional_inspected_files` lists only derived summary reports; inspect underlying "
            "repository modules, prompts, raw transcripts, or artifacts directly."
        )
    cleaned_surfaces = [
        surface.strip()
        for surface in excavation.unified_fix_surfaces
        if surface and surface.strip()
    ]
    if not cleaned_surfaces:
        raise ToolError(
            "List all files and symmetric surfaces to resolve together in `unified_fix_surfaces`."
        )
    cleaned_missed = [
        issue.strip() for issue in excavation.earlier_missed_issues if issue and issue.strip()
    ]
    return excavation.model_copy(
        update={
            "additional_inspected_files": cleaned_paths,
            "earlier_missed_issues": cleaned_missed,
            "unified_fix_surfaces": cleaned_surfaces,
        }
    )


def validate_blank_slate_plan(
    maintainer: MaintainerAgent,
    plan: BlankSlateDesignPlan,
) -> BlankSlateDesignPlan:
    """Ensure Step-3 plan includes concrete local verification commands and valid finish skipping."""
    if not plan.verification_plan:
        raise ToolError("Specify concrete local verification commands in `verification_plan`.")
    if not plan.requires_new_worktree_execution:
        has_mature_derived = any(
            pool_item.exploration_id != BASELINE_ID and pool_item.status == "mature"
            for pool_item in maintainer.workflow.exploration_pool.list()
        )
        if not has_mature_derived:
            raise ToolError(
                "`requires_new_worktree_execution=False` is only valid after at least one derived "
                "candidate worktree has been promoted to `'mature'`."
            )
    return plan


def validate_worktree_implementation_report(
    maintainer: MaintainerAgent,
    report: WorktreeImplementationReport,
) -> WorktreeImplementationReport:
    """Verify Step-4 candidate worktree allocation and real touched/deleted file paths."""
    workflow = maintainer.workflow
    candidate_id = report.candidate_id.strip().lstrip("#")
    if candidate_id == BASELINE_ID:
        raise ToolError(
            "Allocate a dedicated candidate worktree `#1+` via `create_maintenance_candidate` in Step 4."
        )
    candidate_item = require_maintenance_candidate_item(workflow, candidate_id)
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} worktree directory is missing on disk.")
    worktree_base = Path(candidate_item.code_workspace_path).resolve()
    cleaned_touched: list[str] = []
    for raw_path in report.touched_or_reviewed_files:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved = Path(cleaned).expanduser()
        if not resolved.is_absolute():
            resolved = (worktree_base / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Touched/reviewed path `{cleaned}` does not exist in worktree `{worktree_base}` "
                "(place deleted files in `deleted_paths`)."
            )
        cleaned_touched.append(str(resolved))
    cleaned_deleted = [path.strip() for path in report.deleted_paths if path and path.strip()]
    if not cleaned_touched and not cleaned_deleted:
        raise ToolError(
            "Record the real files modified, added, reviewed, or deleted in Step 4 "
            "(`touched_or_reviewed_files` / `deleted_paths`)."
        )
    maintainer.active_candidate_id = candidate_id
    return report.model_copy(
        update={
            "candidate_id": candidate_id,
            "touched_or_reviewed_files": cleaned_touched,
            "deleted_paths": cleaned_deleted,
        }
    )


def validate_module_architecture_self_audit(
    maintainer: MaintainerAgent,
    architecture_audit: ModuleArchitectureSelfAudit,
) -> ModuleArchitectureSelfAudit:
    """Enforce full-module reading and zero deterministic hygiene violations in Step 5."""
    workflow = maintainer.workflow
    active_mode = (
        maintainer.current_audit.mode
        if maintainer.current_audit is not None
        else workflow.checkpoint.active_mode
    )
    worktree_root = resolve_active_maintainer_worktree(maintainer)
    cleaned_modules: list[str] = []
    for raw_path in architecture_audit.inspected_complete_modules:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if not candidate_path.is_absolute():
            candidate_path = (worktree_root / candidate_path).resolve()
        if not candidate_path.exists():
            raise ToolError(
                f"Inspected module `{cleaned}` does not exist inside `{worktree_root}`; "
                "read actual worktree modules end to end in Step 5."
            )
        cleaned_modules.append(str(candidate_path))
    if not cleaned_modules:
        raise ToolError(
            "Step 5 requires reading complete touched/owning modules end to end; record them in "
            "`inspected_complete_modules`."
        )
    if not filter_non_report_primary_paths(cleaned_modules):
        raise ToolError(
            "`inspected_complete_modules` lists only derived summary reports (`record.md` / `report.md`); "
            "read the actual worktree source modules, templates, or repository docs end to end."
        )

    cleaned_defects = [
        defect.strip()
        for defect in architecture_audit.unresolved_architecture_defects
        if defect and defect.strip()
    ]
    if active_mode == "evolve":
        touched_targets = (
            maintainer.current_implementation.touched_or_reviewed_files
            if maintainer.current_implementation is not None
            else cleaned_modules
        )
        deleted_targets = [
            *(
                maintainer.current_plan.superseded_paths_to_delete
                if maintainer.current_plan is not None
                else ()
            ),
            *(
                maintainer.current_implementation.deleted_paths
                if maintainer.current_implementation is not None
                else ()
            ),
        ]
        craft_report = audit_fore_rsi_craft(
            worktree_root,
            target_paths=touched_targets,
            expected_deleted_paths=deleted_targets,
        )
        if craft_report.hard_violations and not cleaned_defects:
            raise ToolError(
                "Deterministic `craft_audit` detected hard violations in the candidate worktree "
                f"({list(craft_report.hard_violations)}); fix them in place inside `{worktree_root}` "
                "before submitting clean Step-5 architecture audit."
            )
    return architecture_audit.model_copy(
        update={
            "inspected_complete_modules": cleaned_modules,
            "unresolved_architecture_defects": cleaned_defects,
        }
    )


def validate_craft_and_symmetry_self_audit(
    maintainer: MaintainerAgent,
    craft_audit: CraftAndSymmetrySelfAudit,
) -> CraftAndSymmetrySelfAudit:
    """Require concrete search commands and zero deterministic `craft_audit` violations in Step 6."""
    workflow = maintainer.workflow
    active_mode = (
        maintainer.current_audit.mode
        if maintainer.current_audit is not None
        else workflow.checkpoint.active_mode
    )
    cleaned_commands = [
        command.strip()
        for command in craft_audit.inspection_commands_run
        if command and command.strip()
    ]
    if not cleaned_commands:
        raise ToolError(
            "Run concrete `rg`, `craft_audit`, `git status/diff`, and full-file checks across all "
            "dimensions in Step 6 and list them in `inspection_commands_run`."
        )
    cleaned_unresolved = [
        defect.strip() for defect in craft_audit.unresolved_defects if defect and defect.strip()
    ]
    if active_mode == "evolve" and not cleaned_unresolved:
        worktree_root = resolve_active_maintainer_worktree(maintainer)
        touched_targets = (
            maintainer.current_implementation.touched_or_reviewed_files
            if maintainer.current_implementation is not None
            else None
        )
        if touched_targets or maintainer.current_implementation is not None:
            deleted_targets = [
                *(
                    maintainer.current_plan.superseded_paths_to_delete
                    if maintainer.current_plan is not None
                    else ()
                ),
                *(
                    maintainer.current_implementation.deleted_paths
                    if maintainer.current_implementation is not None
                    else ()
                ),
            ]
            report = audit_fore_rsi_craft(
                worktree_root,
                target_paths=touched_targets,
                expected_deleted_paths=deleted_targets,
            )
            if report.hard_violations:
                raise ToolError(
                    "Deterministic `craft_audit` failed in Step 6 with hard violations "
                    f"{list(report.hard_violations)}; fix them in place inside `{worktree_root}` "
                    "before marking `unresolved_defects=[]`."
                )
    return craft_audit.model_copy(
        update={
            "inspection_commands_run": cleaned_commands,
            "unresolved_defects": cleaned_unresolved,
        }
    )


def validate_worktree_verification_report(
    maintainer: MaintainerAgent,
    report: WorktreeVerificationReport,
) -> WorktreeVerificationReport:
    """Verify Step-7 candidate worktree existence, local gates, and remote-PR authorization."""
    workflow = maintainer.workflow
    candidate_id = report.candidate_id.strip().lstrip("#")
    candidate_item = require_maintenance_candidate_item(workflow, candidate_id)
    if candidate_id == BASELINE_ID:
        raise ToolError(
            "Allocate a dedicated candidate worktree `#1+` via `create_maintenance_candidate` in Step 4."
        )
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} worktree directory is missing on disk.")
    if not report.commands_executed:
        raise ToolError(
            "Execute and record actual local verification commands in `commands_executed`."
        )
    active_mode = (
        maintainer.current_audit.mode
        if maintainer.current_audit is not None
        else workflow.checkpoint.active_mode
    )
    if active_mode == "evolve" and report.all_local_gates_passed:
        stray_artifacts = find_stray_build_artifacts(Path(candidate_item.code_workspace_path))
        if stray_artifacts:
            raise ToolError(
                "Remove temporary packaging/build artifacts before submitting Step-7 green "
                f"verification ({stray_artifacts})."
            )
    if not workflow.checkpoint.allow_remote_pr_actions:
        unauthorized_command = next(
            (
                command
                for command in report.commands_executed
                if REMOTE_PR_COMMAND_RE.search(command)
            ),
            None,
        )
        if report.remote_pr_action_taken or unauthorized_command is not None:
            raise ToolError(
                "Remote `git push` / `gh pr` actions are NOT authorized (`allow_remote_pr_actions=False`). "
                "Keep all commits and verification strictly local until the user explicitly authorizes PR actions."
            )
    maintainer.active_candidate_id = candidate_id
    return report.model_copy(update={"candidate_id": candidate_id})


def resolve_active_maintainer_worktree(maintainer: MaintainerAgent) -> Path:
    """Resolve the active candidate worktree directory (or fallback repository root) on disk."""
    candidate_id = (
        maintainer.current_implementation.candidate_id
        if maintainer.current_implementation is not None
        else maintainer.active_candidate_id
    )
    if candidate_id:
        try:
            item = maintainer.workflow.exploration_pool.get(candidate_id.strip().lstrip("#"))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                return Path(item.code_workspace_path).resolve()
        except FileNotFoundError:
            pass
    if maintainer.workflow.checkpoint.repository_root:
        repo_path = Path(maintainer.workflow.checkpoint.repository_root).expanduser().resolve()
        if repo_path.is_dir():
            return repo_path
    return Path.cwd().resolve()


def resolve_git_repository_root(candidate_path: Path) -> Path:
    """Resolve `candidate_path` to its enclosing Git repository top-level directory."""
    resolved = candidate_path.expanduser().resolve()
    if not resolved.exists():
        raise ToolError(f"Repository path does not exist: {resolved}")
    completed_process = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "--show-toplevel"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if completed_process.returncode != 0 or not completed_process.stdout.strip():
        raise ToolError(f"`{resolved}` is not inside a Git repository.")
    return Path(completed_process.stdout.strip()).resolve()


def require_maintenance_candidate_item(
    workflow: ForersiMaintainWorkflow, candidate_id: str
) -> ExplorationItem:
    """Look up `candidate_id` in `workflow.exploration_pool` or raise a `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        known_ids = [pool_item.exploration_id for pool_item in workflow.exploration_pool.list()]
        raise ToolError(
            f"Candidate #{candidate_id} not found (existing IDs: {known_ids})."
        ) from error
