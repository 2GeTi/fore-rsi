# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional worktree allocation and adaptive 3-stage turn schemas for `MaintainerAgent`."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationSubmission
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene, find_stray_build_artifacts
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    is_git_working_tree_dirty,
    provision_workspace_checkout,
    resolve_git_common_dir,
)
from forersi.workflows.rsi.change_ledger import compute_workspace_change_ledger, run_git_query

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow
    from .agent import MaintainerAgent

__all__ = [
    "MaintenanceTurnDecision",
    "ScopeAndDesignPlan",
    "WorktreeExecutionAndAudit",
    "commit_maintenance_turn",
    "create_maintenance_candidate",
    "enforce_evolve_worktree_cleanliness",
    "reset_maintenance_worktree_to_base",
    "resolve_active_maintainer_worktree",
    "resolve_parent_worktree_path",
    "resolve_worktree_base_revision",
    "validate_scope_and_design_plan",
    "validate_worktree_execution_and_audit",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
LINE_RANGE_ANCHOR_RE = re.compile(r"^[Ll]?(\d+)(?:-[Ll]?(\d+))?$")
NOOP_REPRO_COMMAND_RE = re.compile(
    r"^\s*(?:true|:|echo\b|printf\b|pwd\b|ls\b)(?:\s|$)", re.IGNORECASE
)
REMOTE_PR_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:git\s+(?:\S+\s+)*push\b|gh\s+pr\s+(?:create|edit|merge|review|comment|close|reopen|ready)\b|gh\s+api\b[^\n]*\s(?:-X|--method)\s*(?:POST|PUT|PATCH|DELETE)\b)",
    re.IGNORECASE,
)

type MaintenanceMode = Literal["evolve", "audit", "review_pr"]
type MaintenanceScope = Literal["small_local", "major_structural"]
type MaintenanceAction = Literal[
    "continue_iteration", "retire_candidate", "promote_candidate", "finish"
]


class ScopeAndDesignPlan(BaseModel):
    """Stage-1 primary archaeology, canary sweep, scope classification, and 3-route blank-slate plan."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_scope_and_design_plan"

    mode: MaintenanceMode
    scope: MaintenanceScope = "major_structural"
    repository_root: RequiredText
    inspected_primary_paths: list[str] = Field(default_factory=list)
    historical_invariants: RequiredText
    symmetric_surfaces: list[str] = Field(default_factory=list)
    design_and_routes: RequiredText
    superseded_paths_to_delete: list[str] = Field(default_factory=list)
    verification_plan: list[str] = Field(default_factory=list)
    requires_new_worktree_execution: bool = True


class WorktreeExecutionAndAudit(BaseModel):
    """Stage-2 isolated Git worktree implementation, full-module subtraction, and verification report."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_worktree_execution_and_audit"

    candidate_id: RequiredText
    touched_or_reviewed_files: list[str] = Field(default_factory=list)
    deleted_paths: list[str] = Field(default_factory=list)
    complete_modules_read: list[str] = Field(default_factory=list)
    commands_executed: list[str] = Field(default_factory=list)
    local_verification_passed: bool
    remote_pr_action_taken: str | None = None
    unresolved_defects: list[str] = Field(default_factory=list)
    zero_code_repro_command: str | None = None
    zero_code_disproof_log_evidence: str | None = None
    summary_of_evidence: RequiredText


class MaintenanceTurnDecision(BaseModel):
    """Stage-3 final settlement decision for this `Maintainer` cycle."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_turn"

    action: MaintenanceAction
    candidate_id: str | None = None
    report_path: str | None = None
    analysis_summary: RequiredText
    experiment_summary: str | None = None
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False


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
    if maintainer.active_step_name == "scope_and_design_plan":
        raise ToolError(
            "Complete Stage 1 (`submit_scope_and_design_plan`) before calling `create_maintenance_candidate` in Stage 2."
        )

    raw_repo = (
        repository_path.strip()
        if repository_path and repository_path.strip()
        else (workflow.checkpoint.repository_root or str(Path.cwd()))
    )
    repository_root = resolve_git_repository_root(Path(raw_repo))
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
            [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()] or [BASELINE_ID]
        )
    )
    for parent_id in parent_ids:
        parent_item = require_maintenance_candidate_item(workflow, parent_id)
        if parent_item.status != "mature":
            raise ToolError(
                f"Parent #{parent_id} has status {parent_item.status!r}; branch from `'mature'`."
            )

    try:
        submission = ExplorationSubmission(
            name=name.strip(), description=description.strip(), parent_exploration_ids=parent_ids
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    clean_revision = git_revision.strip() or "HEAD"
    if clean_revision.startswith("-"):
        raise ToolError(f"Invalid `git_revision` {git_revision!r}.")

    existing_ids = [
        int(p.exploration_id)
        for p in workflow.exploration_pool.list()
        if p.exploration_id is not None and p.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    slug = (
        SLUG_CLEAN_RE.sub("-", submission.name.lower()).strip("-")[:36].strip("-")
        or "maintenance-change"
    )
    worktree_dir = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    primary_parent = require_maintenance_candidate_item(workflow, parent_ids[0])
    parent_workspace = (
        Path(primary_parent.code_workspace_path).resolve()
        if primary_parent.code_workspace_path and Path(primary_parent.code_workspace_path).is_dir()
        else repository_root
    )
    if clean_revision == "HEAD" and parent_ids[0] != BASELINE_ID and parent_workspace.is_dir():
        if not provision_workspace_checkout(
            parent_workspace, worktree_dir, overwrite_non_empty=True
        ):
            raise ToolError(f"Failed to provision candidate worktree from `{parent_workspace}`.")
    else:
        common_dir = resolve_git_common_dir(repository_root) or repository_root
        with acquire_git_worktree_lock(common_dir):
            subprocess.run(
                ["git", "-C", str(repository_root), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository_root),
                    "worktree",
                    "add",
                    "--detach",
                    str(worktree_dir),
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
        if proc.returncode != 0:
            raise ToolError(
                f"`git worktree add` failed for {clean_revision!r}: {(proc.stderr or proc.stdout).strip()}"
            )

    candidate_item = ExplorationItem(
        exploration_id=next_id,
        name=submission.name,
        description=submission.description,
        status="exploring",
        parent_exploration_ids=parent_ids,
        code_workspace_path=str(worktree_dir),
        workgroup_name=maintainer.workgroup.workgroup_name,
        explorer_name=maintainer.agent_name,
        explorer_model=maintainer.agent_runtime.agent_config.model,
    )
    created_id = workflow.exploration_pool.add(
        candidate_item,
        task_revision_number=revision.revision_number,
        record_entry=f"# Candidate #{next_id}: {submission.name}\n\n{submission.description}\n",
    )
    if head_sha := run_git_query(worktree_dir, ["rev-parse", "HEAD"]).strip():
        workflow.checkpoint.candidate_base_revisions[created_id] = head_sha
    maintainer.active_candidate_id = created_id
    workflow.checkpoint.active_candidate_id = created_id
    maintainer.sync_turn_active_work_bindings()
    workflow.save_checkpoint()
    record_path = (
        workflow.exploration_pool.item_directory(created_id, candidate_item.name)
        / candidate_item.exploration_record_path
    )
    return {
        "candidate_id": created_id,
        "worktree_path": str(worktree_dir),
        "repository_root": str(repository_root),
        "record_path": str(record_path),
        "allow_remote_pr_actions": workflow.checkpoint.allow_remote_pr_actions,
    }


def validate_scope_and_design_plan(
    maintainer: MaintainerAgent,
    plan: ScopeAndDesignPlan,
) -> ScopeAndDesignPlan:
    """Verify Stage-1 repository root, real primary paths, symmetric sweep, and verification plan."""
    repository_root = resolve_git_repository_root(Path(plan.repository_root))
    maintainer.workflow.checkpoint.repository_root = str(repository_root)
    maintainer.workflow.checkpoint.active_mode = plan.mode
    cleaned_inspected = [e.strip() for e in plan.inspected_primary_paths if e and e.strip()]
    if not cleaned_inspected or not filter_non_report_primary_paths(cleaned_inspected):
        raise ToolError(
            "Inspect primary source modules, `git log -S/-L`, or raw transcripts in `inspected_primary_paths` (never derived reports alone)."
        )
    cleaned_surfaces = [s.strip() for s in plan.symmetric_surfaces if s and s.strip()]
    if not cleaned_surfaces:
        raise ToolError("List affected symmetric sibling surfaces in `symmetric_surfaces`.")
    cleaned_verif = [c.strip() for c in plan.verification_plan if c and c.strip()]
    if not cleaned_verif:
        raise ToolError("Specify concrete local verification commands in `verification_plan`.")
    if not plan.requires_new_worktree_execution:
        has_mature = any(
            p.exploration_id != BASELINE_ID and p.status == "mature"
            for p in maintainer.workflow.exploration_pool.list()
        )
        if not has_mature:
            raise ToolError(
                "`requires_new_worktree_execution=False` requires a `'mature'` derived candidate."
            )
    return plan.model_copy(
        update={
            "repository_root": str(repository_root),
            "inspected_primary_paths": cleaned_inspected,
            "symmetric_surfaces": cleaned_surfaces,
            "verification_plan": cleaned_verif,
        }
    )


def validate_worktree_execution_and_audit(
    maintainer: MaintainerAgent,
    report: WorktreeExecutionAndAudit,
) -> WorktreeExecutionAndAudit:
    """Verify Stage-2 candidate worktree edits, mechanical hygiene, clean tree, PR auth, and zero-code disproof."""
    workflow = maintainer.workflow
    candidate_id = report.candidate_id.strip().lstrip("#")
    if candidate_id == BASELINE_ID:
        raise ToolError(
            "Allocate a dedicated candidate worktree `#1+` via `create_maintenance_candidate`."
        )
    candidate_item = require_maintenance_candidate_item(workflow, candidate_id)
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} worktree directory is missing on disk.")
    worktree_base = Path(candidate_item.code_workspace_path).resolve()

    cleaned_touched = resolve_worktree_paths(
        report.touched_or_reviewed_files, worktree_base=worktree_base, label="Touched/reviewed path"
    )
    cleaned_deleted = [p.strip() for p in report.deleted_paths if p and p.strip()]
    if not cleaned_touched and not cleaned_deleted:
        raise ToolError("Record real files in `touched_or_reviewed_files` or `deleted_paths`.")
    cleaned_modules = resolve_worktree_paths(
        report.complete_modules_read, worktree_base=worktree_base, label="Complete module read"
    )
    if not cleaned_modules or not filter_non_report_primary_paths(cleaned_modules):
        raise ToolError("Read complete modified/owning source modules in `complete_modules_read`.")
    cleaned_commands = [c.strip() for c in report.commands_executed if c and c.strip()]
    if not cleaned_commands:
        raise ToolError("Execute and record local verification commands in `commands_executed`.")
    cleaned_defects = [d.strip() for d in report.unresolved_defects if d and d.strip()]

    active_mode = (
        maintainer.current_plan.mode
        if maintainer.current_plan is not None
        else workflow.checkpoint.active_mode
    )
    if active_mode == "evolve":
        deleted_targets = [
            *(
                maintainer.current_plan.superseded_paths_to_delete
                if maintainer.current_plan
                else ()
            ),
            *cleaned_deleted,
        ]
        enforce_evolve_worktree_cleanliness(
            worktree_base,
            target_paths=cleaned_touched or cleaned_modules,
            expected_deleted=deleted_targets,
            check_hygiene=not cleaned_defects,
            check_stray=report.local_verification_passed,
        )

    if not workflow.checkpoint.allow_remote_pr_actions and (
        report.remote_pr_action_taken
        or any(REMOTE_PR_COMMAND_RE.search(c) for c in cleaned_commands)
    ):
        raise ToolError(
            "Remote `git push` / `gh pr` actions are NOT authorized (`allow_remote_pr_actions=False`)."
        )

    clean_repro = (
        report.zero_code_repro_command.strip()
        if report.zero_code_repro_command and report.zero_code_repro_command.strip()
        else None
    )
    clean_log = (
        report.zero_code_disproof_log_evidence.strip()
        if report.zero_code_disproof_log_evidence and report.zero_code_disproof_log_evidence.strip()
        else None
    )
    if active_mode == "evolve":
        base_revision = resolve_worktree_base_revision(workflow, worktree_base, candidate_item)
        parent_worktree = resolve_parent_worktree_path(workflow, worktree_base, candidate_item)
        ledger = compute_workspace_change_ledger(
            worktree_base, base_directory=parent_worktree, git_base=base_revision
        )
        if (
            report.local_verification_passed
            and not cleaned_defects
            and not ledger.has_code_or_doc_changes
        ):
            disproof = validate_zero_code_closure_disproof(
                workflow,
                worktree_base=worktree_base,
                repro_command=clean_repro,
                disproof_log_evidence=clean_log,
                commands_executed=cleaned_commands,
            )
            workflow.checkpoint.zero_code_disproofs[candidate_id] = disproof
            clean_repro, clean_log = disproof["repro_command"], disproof["log_evidence"]
            workflow.save_checkpoint()
        elif (
            ledger.has_code_or_doc_changes
            and workflow.checkpoint.zero_code_disproofs.pop(candidate_id, None) is not None
        ):
            workflow.save_checkpoint()

    maintainer.active_candidate_id = candidate_id
    return report.model_copy(
        update={
            "candidate_id": candidate_id,
            "touched_or_reviewed_files": cleaned_touched,
            "deleted_paths": cleaned_deleted,
            "complete_modules_read": cleaned_modules,
            "commands_executed": cleaned_commands,
            "unresolved_defects": cleaned_defects,
            "zero_code_repro_command": clean_repro,
            "zero_code_disproof_log_evidence": clean_log,
        }
    )


def commit_maintenance_turn(
    maintainer: MaintainerAgent,
    decision: MaintenanceTurnDecision,
) -> MaintenanceTurnDecision:
    """Validate final Stage-3 turn settlement before retiring or invoking blind `Checker`."""
    workflow = maintainer.workflow
    candidate_id = (
        decision.candidate_id.strip().lstrip("#")
        if decision.candidate_id and decision.candidate_id.strip()
        else maintainer.active_candidate_id
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not candidate_id or candidate_id == BASELINE_ID:
            raise ToolError(f"`{decision.action}` requires a derived candidate `#1+`.")
        candidate_item = require_maintenance_candidate_item(workflow, candidate_id)
        if candidate_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{candidate_id} is already settled ({candidate_item.status})."
            )
        active_mode = (
            maintainer.current_plan.mode
            if maintainer.current_plan is not None
            else workflow.checkpoint.active_mode
        )
        if decision.action == "promote_candidate" and active_mode == "evolve":
            execution = maintainer.current_execution
            if execution is not None and not execution.local_verification_passed:
                raise ToolError(
                    "Cannot promote candidate in `evolve` mode while `local_verification_passed=False`."
                )
            if execution is not None and execution.unresolved_defects:
                raise ToolError(
                    f"Cannot promote candidate while `unresolved_defects` remain: {execution.unresolved_defects}"
                )
            if (
                candidate_item.code_workspace_path
                and Path(candidate_item.code_workspace_path).is_dir()
            ):
                worktree_directory = Path(candidate_item.code_workspace_path).resolve()
                deleted_targets = [
                    *(
                        maintainer.current_plan.superseded_paths_to_delete
                        if maintainer.current_plan
                        else ()
                    ),
                    *(execution.deleted_paths if execution is not None else ()),
                ]
                enforce_evolve_worktree_cleanliness(
                    worktree_directory,
                    target_paths=execution.touched_or_reviewed_files if execution else None,
                    expected_deleted=deleted_targets,
                )
                base_revision = resolve_worktree_base_revision(
                    workflow, worktree_directory, candidate_item
                )
                parent_worktree = resolve_parent_worktree_path(
                    workflow, worktree_directory, candidate_item
                )
                ledger = compute_workspace_change_ledger(
                    worktree_directory, base_directory=parent_worktree, git_base=base_revision
                )
                if (
                    not ledger.has_code_or_doc_changes
                    and candidate_id not in workflow.checkpoint.zero_code_disproofs
                ):
                    raise ToolError(
                        f"Candidate #{candidate_id} has zero Git diff in `evolve` mode without a verified zero-code disproof."
                    )
    elif decision.action == "finish":
        mature_derived = [
            item
            for item in workflow.exploration_pool.list()
            if item.exploration_id != BASELINE_ID and item.status == "mature"
        ]
        if not mature_derived:
            raise ToolError("Promote at least one candidate to `mature` before calling `finish`.")
        if candidate_id:
            chosen = require_maintenance_candidate_item(workflow, candidate_id)
            if chosen.exploration_id == BASELINE_ID or chosen.status != "mature":
                candidate_id = mature_derived[-1].exploration_id
        else:
            candidate_id = mature_derived[-1].exploration_id

    clean_stop = (
        decision.confirmed_stop_condition.strip()
        if decision.confirmed_stop_condition and decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if decision.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` is only valid on `promote_candidate` or `finish`."
            )
        revision = workflow.task.current_task
        declared = revision.task_submission.constraints.stop_conditions if revision else ()
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} is not in `stop_conditions`: {list(declared)}."
            )

    published_report_path: str | None = None
    if decision.report_path and decision.report_path.strip():
        try:
            published_report_path = str(
                maintainer.reports.publish(
                    Path(decision.report_path.strip()), maintainer.review_path
                )
            )
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    if decision.action == "continue_iteration" and candidate_id and candidate_id != BASELINE_ID:
        if require_maintenance_candidate_item(workflow, candidate_id).status not in (
            "mature",
            "retired",
        ):
            maintainer.active_candidate_id = candidate_id
            workflow.checkpoint.active_candidate_id = candidate_id
            maintainer.sync_turn_active_work_bindings()
    elif decision.action in ("retire_candidate", "promote_candidate") and candidate_id:
        maintainer.active_candidate_id = candidate_id
        maintainer.sync_turn_active_work_bindings()

    return decision.model_copy(
        update={
            "candidate_id": candidate_id,
            "report_path": published_report_path,
            "confirmed_stop_condition": clean_stop,
        }
    )


def enforce_evolve_worktree_cleanliness(
    worktree_base: Path,
    *,
    target_paths: Sequence[str] | None,
    expected_deleted: Sequence[str],
    check_hygiene: bool = True,
    check_stray: bool = True,
) -> None:
    """Enforce mechanical workflow hygiene and absence of stray build artifacts in `worktree_base`."""
    if check_hygiene:
        hygiene = check_workflow_hygiene(
            worktree_base,
            target_paths=list(target_paths) if target_paths else None,
            expected_deleted_paths=list(expected_deleted),
        )
        if hygiene.violations:
            raise ToolError(f"Mechanical hygiene checks failed: {list(hygiene.violations)}")
    if check_stray:
        stray = find_stray_build_artifacts(worktree_base)
        if stray:
            raise ToolError(
                f"Remove temporary packaging/build artifacts before submitting ({stray})."
            )


def resolve_active_maintainer_worktree(maintainer: MaintainerAgent) -> Path:
    """Resolve the active candidate worktree directory (or fallback repository root) on disk."""
    candidate_id = (
        maintainer.current_execution.candidate_id
        if maintainer.current_execution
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


def resolve_worktree_paths(raw_paths: list[str], *, worktree_base: Path, label: str) -> list[str]:
    """Validate and resolve relative or absolute existing file paths against `worktree_base`."""
    resolved_list: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        resolved = (
            candidate_path
            if candidate_path.is_absolute()
            else (worktree_base / candidate_path).resolve()
        )
        if not resolved.exists():
            raise ToolError(f"{label} `{cleaned}` does not exist inside `{worktree_base}`.")
        resolved_list.append(str(resolved))
    return resolved_list


def resolve_git_repository_root(candidate_path: Path) -> Path:
    """Resolve `candidate_path` to its enclosing Git repository top-level directory."""
    resolved = candidate_path.expanduser().resolve()
    if not resolved.exists():
        raise ToolError(f"Repository path does not exist: {resolved}")
    top = run_git_query(resolved, ["rev-parse", "--show-toplevel"]).strip()
    if not top:
        raise ToolError(f"`{resolved}` is not inside a Git repository.")
    return Path(top).resolve()


def resolve_parent_worktree_path(
    workflow: ForersiMaintainWorkflow,
    worktree_base: Path,
    candidate_item: ExplorationItem | None = None,
) -> Path | None:
    """Resolve a derived (`#1+`) parent worktree checkout directory, omitting `#0` host `repository_root`."""
    resolved_worktree = worktree_base.expanduser().resolve()
    item = candidate_item or next(
        (
            entry
            for entry in workflow.exploration_pool.list()
            if entry.code_workspace_path
            and Path(entry.code_workspace_path).resolve() == resolved_worktree
        ),
        None,
    )
    if item is not None:
        for parent_id in item.parent_exploration_ids:
            if parent_id == BASELINE_ID:
                continue
            try:
                parent_item = workflow.exploration_pool.get(parent_id)
            except FileNotFoundError:
                continue
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                resolved_parent = Path(parent_item.code_workspace_path).resolve()
                if resolved_parent != resolved_worktree:
                    return resolved_parent
    return None


def resolve_worktree_base_revision(
    workflow: ForersiMaintainWorkflow,
    worktree_base: Path,
    candidate_item: ExplorationItem | None = None,
) -> str | None:
    """Resolve the base Git revision against which `worktree_base` is diffed."""
    resolved_worktree = worktree_base.expanduser().resolve()
    item = candidate_item or next(
        (
            entry
            for entry in workflow.exploration_pool.list()
            if entry.code_workspace_path
            and Path(entry.code_workspace_path).resolve() == resolved_worktree
        ),
        None,
    )
    current_head = (
        run_git_query(resolved_worktree, ["rev-parse", "HEAD"]).strip()
        if (resolved_worktree / ".git").exists()
        else ""
    )
    recorded = (
        workflow.checkpoint.candidate_base_revisions.get(item.exploration_id, "").strip()
        if item is not None and item.exploration_id is not None
        else ""
    )
    if workflow.checkpoint.active_mode == "review_pr" and (
        not recorded or recorded == current_head
    ):
        for ref_candidate in ("origin/main", "main"):
            merge_base = run_git_query(
                resolved_worktree, ["merge-base", ref_candidate, "HEAD"]
            ).strip()
            if merge_base and merge_base != current_head:
                return merge_base
        if workflow.checkpoint.repository_root:
            repo_root = Path(workflow.checkpoint.repository_root).expanduser().resolve()
            repo_head = run_git_query(repo_root, ["rev-parse", "HEAD"]).strip()
            if repo_head and repo_head != current_head:
                merge_base = run_git_query(
                    resolved_worktree, ["merge-base", repo_head, "HEAD"]
                ).strip()
                return merge_base or repo_head
    if recorded:
        return recorded
    parent = resolve_parent_worktree_path(workflow, resolved_worktree, item)
    if (
        parent is not None
        and (parent / ".git").exists()
        and (sha := run_git_query(parent, ["rev-parse", "HEAD"]).strip())
    ):
        return sha
    if workflow.checkpoint.repository_root:
        repo_root = Path(workflow.checkpoint.repository_root).expanduser().resolve()
        if (repo_root / ".git").exists() and (
            sha := run_git_query(repo_root, ["rev-parse", "HEAD"]).strip()
        ):
            return sha
    return None


def validate_zero_code_closure_disproof(
    workflow: ForersiMaintainWorkflow,
    *,
    worktree_base: Path,
    repro_command: str | None,
    disproof_log_evidence: str | None,
    commands_executed: list[str],
) -> dict[str, str | None]:
    """Require zero-diff `evolve` closures to attach a reproduced command or exact `<file>:<line>` primary disproof."""
    valid_repro: str | None = None
    if repro_command:
        if NOOP_REPRO_COMMAND_RE.search(repro_command):
            raise ToolError(
                f"`zero_code_repro_command` ({repro_command!r}) cannot be a trivial shell no-op."
            )
        if not any(repro_command == cmd or repro_command in cmd for cmd in commands_executed):
            raise ToolError(
                f"`zero_code_repro_command` ({repro_command!r}) must appear in `commands_executed`."
            )
        valid_repro = repro_command

    valid_log: str | None = None
    if disproof_log_evidence:
        spec = disproof_log_evidence.strip()
        resolved_evidence: Path | None = None
        anchor = ""
        for index, char in enumerate(spec):
            if char != ":" or (index == 1 and spec[0].isalpha()):
                continue
            raw_path, candidate_anchor = spec[:index].strip(), spec[index + 1 :].strip()
            if not raw_path or not candidate_anchor:
                continue
            candidate_input = Path(raw_path).expanduser()
            candidates = (
                [candidate_input.resolve()]
                if candidate_input.is_absolute()
                else [
                    (worktree_base / candidate_input).resolve(),
                    (workflow.session_directory / candidate_input).resolve(),
                    *(
                        (ref.directory / candidate_input).resolve()
                        for ref in workflow.reference_sessions
                    ),
                ]
            )
            found = next((candidate for candidate in candidates if candidate.is_file()), None)
            if found is not None:
                resolved_evidence, anchor = found, candidate_anchor
                break
        if ":" not in spec:
            raise ToolError(
                "`zero_code_disproof_log_evidence` must be `<existing_primary_file>:<line_or_timestamp>`."
            )
        if (
            resolved_evidence is None
            or not anchor
            or not filter_non_report_primary_paths([str(resolved_evidence)])
        ):
            raise ToolError(
                "`zero_code_disproof_log_evidence` must point to an existing non-report primary file."
            )
        line_match = LINE_RANGE_ANCHOR_RE.fullmatch(anchor)
        if line_match is not None:
            start_no = int(line_match.group(1))
            end_no = int(line_match.group(2)) if line_match.group(2) else start_no
            total = max(
                1,
                len(resolved_evidence.read_text(encoding="utf-8", errors="replace").splitlines()),
            )
            if start_no < 1 or end_no < start_no or end_no > total:
                raise ToolError(
                    f"Line range `{anchor}` exceeds `{resolved_evidence}` ({total} lines)."
                )
        valid_log = f"{resolved_evidence}:{anchor}"

    if valid_repro is None and valid_log is None:
        raise ToolError(
            "Zero-code closure in `evolve` mode requires `zero_code_repro_command` (in `commands_executed`) "
            "or primary `<file>:<line_or_timestamp>` `zero_code_disproof_log_evidence`."
        )
    return {"repro_command": valid_repro, "log_evidence": valid_log}


def reset_maintenance_worktree_to_base(
    worktree_path: Path,
    *,
    parent_base: Path | None = None,
    git_base: str | None = None,
) -> None:
    """Hard-reset a misdirected/bloated candidate Git worktree back to its clean parent or base commit."""
    resolved_worktree = worktree_path.expanduser().resolve()
    if not resolved_worktree.is_dir():
        return
    resolved_parent = (
        parent_base.expanduser().resolve()
        if parent_base is not None and parent_base.is_dir()
        else None
    )
    if (
        resolved_parent is not None
        and resolved_parent != resolved_worktree
        and (
            (not (resolved_worktree / ".git").exists())
            or is_git_working_tree_dirty(resolved_parent)
        )
    ):
        provision_workspace_checkout(resolved_parent, resolved_worktree, overwrite_non_empty=True)
        return
    if (resolved_worktree / ".git").exists():
        target_revision = (git_base or "").strip()
        if (
            not target_revision
            and resolved_parent is not None
            and (resolved_parent / ".git").exists()
        ):
            target_revision = run_git_query(resolved_parent, ["rev-parse", "HEAD"]).strip()
        for command in (["reset", "--hard", target_revision or "HEAD"], ["clean", "-fdx"]):
            subprocess.run(
                ["git", "-C", str(resolved_worktree), *command],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )


def require_maintenance_candidate_item(
    workflow: ForersiMaintainWorkflow, candidate_id: str
) -> ExplorationItem:
    """Look up `candidate_id` in `workflow.exploration_pool` or raise a `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        known = [item.exploration_id for item in workflow.exploration_pool.list()]
        raise ToolError(f"Candidate #{candidate_id} not found (existing IDs: {known}).") from error
