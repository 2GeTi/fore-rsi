# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers, JSON submission schemas, and checkout-ownership guards for `ExplorerAgent`.

MCP tool docstrings (`submit_exploration_item`, `report_no_viable_direction`,
`submit_exploration_update`, `submit_next_action`) are presented directly to the Explorer
LLM; filesystem reservation and rollback invariants are documented in `#` comments and
helper docstrings below.
"""

import shutil
import subprocess
from collections.abc import Collection
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from fore_rsi.reporting import BASELINE_ID
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS
from fore_rsi.workflow_runtimes.experiment_report import (
    MetricTarget,
    validate_local_evidence,
)
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
    read_submission,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

from ...reference_adoption import (
    plan_reference_adoption,
    read_reference_adoption_draft,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.base_workflow import SharedCache

    from .agent import ExplorerAgent


type NextAction = Literal[
    "continue_exploration",
    "start_new_round",
    "advance_experiment",
    "retry_experiment",
    "finish",
]


class ExplorationProposal(ExplorationSubmission):
    """JSON payload written to the proposal draft file when registering `#0` or a candidate direction."""

    record: RequiredText


class ParentNote(BaseModel):
    """Attributed observation about an ancestor configuration discovered while implementing a child item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    note: RequiredText
    evidence: RequiredText


class ExplorationUpdate(BaseModel):
    """JSON payload (`exploration_update.json`) submitting implementation notes and experiment requirements."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    record: RequiredText
    experiment_spec: RequiredText | None = None
    required_units: PositiveInt | None = None
    target_metrics: list[MetricTarget] | None = None
    parent_notes: list[ParentNote] = Field(default_factory=list)


class ExplorationConclusion(BaseModel):
    """JSON payload (`exploration_conclusion.json`) recording analysis, adopted conditions, and next action."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    action: NextAction
    analysis_summary: RequiredText
    adopted_conditions: list[SingleLineText]
    publish: bool
    record: RequiredText | None = None


# ------------------------------------------------------------------
# Explorer MCP tools
# ------------------------------------------------------------------


async def submit_exploration_item(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the baseline or proposal from your assigned file and return the registered ID, workspace, and record path."""
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    assert explorer.submission_path is not None
    try:
        item = read_submission(explorer.submission_path, ExplorationProposal)
    except ValueError as error:
        raise ToolError(str(error)) from error
    exploration_pool = explorer.workflow.exploration_pool
    revision = explorer.workflow.task.current_task
    assert revision is not None
    try:
        validate_required_units(revision.task_submission, item.required_units)
    except ValueError as error:
        raise ToolError(str(error)) from error

    checkout: Path | None = None
    if item.code_workspace_path is not None:
        if not Path(item.code_workspace_path).is_absolute():
            raise ToolError("Supply an absolute code_workspace_path, or null for an auto-allocated workspace.")
        checkout = Path(item.code_workspace_path).resolve()

    # Stage 1: Validate parent lineage and workspace exclusivity (baseline `#0` vs candidate branch).
    if exploration_pool.is_empty():
        if checkout is None:
            raise ToolError("Supply an absolute code_workspace_path for baseline #0.")
        if same_directory(checkout, explorer.workspaces_directory):
            raise ToolError("Use a baseline checkout, not the shared workspaces directory itself.")
        if item.parent_exploration_ids:
            raise ToolError("The baseline must be the first item and have no parents.")
        require_populated_checkout(checkout)
        status = "exploring"  # Baseline `#0` enters static Checker review and optional measurement.
    else:
        required_parent_id = explorer.required_parent_exploration_id
        if required_parent_id is not None and required_parent_id not in item.parent_exploration_ids:
            raise ToolError(f"Include the completed item {required_parent_id} as a direct parent.")
        if not item.parent_exploration_ids:
            raise ToolError("Choose at least one parent for the proposed direction, such as the baseline.")
        existing_items = exploration_pool.list()
        items_by_id = {existing_item.exploration_id: existing_item for existing_item in existing_items}
        for parent_id in item.parent_exploration_ids:
            parent = items_by_id.get(parent_id)
            if parent is None:
                raise ToolError(f"Parent {parent_id!r} is not in this exploration pool.")
            # Parallel branches may fork from `#0`'s clean read-only checkout while `#0` is being measured.
            if parent.status == "mature" or parent_id == BASELINE_ID:
                continue
            # Allow continuations to build on a retired parent that completed analysis or experiments.
            if (parent_id == required_parent_id and parent.status == "retired"
                    and (parent.analysis_summary or parent.experiment_result)):
                continue
            if parent_id == required_parent_id:
                raise ToolError(f"Continuation parent {parent_id!r} must be mature or a completed retired item.")
            raise ToolError(f"Parent {parent_id!r} is not mature. Choose a mature item in this pool.")
        if checkout is not None:
            check_workspace_claim(
                checkout, existing_items, required_parent_id, explorer.workspaces_directory
            )
        status = "pending_confirmation"

    # Stage 2: Reserve or auto-allocate `<session>/workspaces/<id>-<name>` and register the node in SQLite.
    checker_member = next(
        (
            agent.agent_name
            for agent in explorer.workgroup.agents.values()
            if agent.role_name == "Checker"
        ),
        None,
    )
    exploration_item = ExplorationItem(
        **(
            item.model_dump(exclude={"record"})
            | {
                "code_workspace_path": str(checkout) if checkout is not None else None,
                "workgroup_name": explorer.workgroup.workgroup_name,
                "explorer_name": explorer.agent_name,
                "checker_name": checker_member,
            }
        ),
        status=status,
    )
    try:
        with ExitStack() as rollback:
            if status == "pending_confirmation" and checkout is not None and not checkout.exists():
                checkout.mkdir(parents=True, exist_ok=True)
                rollback.callback(
                    release_empty_checkout, str(checkout), explorer.workspaces_directory
                )
            exploration_item_id = exploration_pool.add(
                exploration_item,
                task_revision_number=revision.revision_number,
                record_entry=item.record,
                workspace_root=explorer.workspaces_directory if checkout is None else None,
            )
            rollback.pop_all()
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.current_exploration_item_id = exploration_item_id
    exploration_record_path = exploration_pool.exploration_record_path(exploration_item_id, name=item.name)
    return {
        "exploration_id": exploration_item_id,
        "code_workspace_path": str(exploration_item.code_workspace_path or ""),
        "exploration_record_path": str(exploration_record_path),
    }


async def report_no_viable_direction(reason: RequiredText, *, explorer: "ExplorerAgent") -> dict[str, bool]:
    """End this direction search without creating an item. Explain why no distinct, feasible work remains."""
    explorer.require_tool_submission(report_no_viable_direction.__name__)
    explorer.reported_no_viable_direction = True
    logger.info("{} found no viable direction: {}", explorer.get_full_name(), reason)
    return {"submitted": True}


async def submit_reference_adoption(*, explorer: "ExplorerAgent") -> dict[str, object]:
    """Read your reference-adoption plan from the assigned file and stage selected mature nodes for Checker review."""
    explorer.require_tool_submission(submit_reference_adoption.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no reference adoption can be submitted.")
    if not explorer.workflow.exploration_pool.is_empty():
        raise ToolError("Reference nodes can only be adopted before baseline #0 is registered.")
    assert explorer.submission_path is not None
    try:
        submission = read_reference_adoption_draft(explorer.submission_path)
        plan = plan_reference_adoption(submission, workflow=explorer.workflow)
    except ValueError as error:
        raise ToolError(str(error)) from error
    explorer.staged_reference_adoption = plan
    return {
        "staged_nodes": [
            {
                "reference_session": node.reference.name,
                "source_id": node.source_id,
                "new_id": node.new_id,
                "projected_parents": node.remapped_parents,
            }
            for node in plan.nodes
        ],
        "knowledge_sessions": [ref.name for ref in plan.knowledge_sessions],
    }


async def submit_exploration_update(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the assigned item file and submit its work and experiment plan for Checker review."""
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    assert exploration_item_id is not None and explorer.submission_path is not None
    exploration_pool = explorer.workflow.exploration_pool
    exploration_item = exploration_pool.get(exploration_item_id)
    if exploration_item.status != "exploring":
        raise ToolError("Only an active exploration item can submit work for review.")

    # Stage 1: Verify the claimed workspace still resolves to the registered path.
    assert exploration_item.code_workspace_path is not None
    checkout = Path(exploration_item.code_workspace_path)
    if checkout.resolve() != checkout:
        raise ToolError("Restore the registered checkout; its path now resolves elsewhere.")
    if exploration_item_id == BASELINE_ID:
        require_populated_checkout(checkout)
    elif not checkout.is_dir():
        raise ToolError(f"Prepare the registered workspace directory {checkout} before submitting.")

    # Stage 2: Validate `exploration_update.json`, verify parent note citations, and persist to `ExplorationPool`.
    # Invariant: `submitted_parent_entries` are stashed on `explorer` and written to parent records only
    # after Checker approves the implementation in `ExplorationSubflow.implement_and_review_item`.
    try:
        update = read_submission(explorer.submission_path, ExplorationUpdate)
        if update.exploration_id != exploration_item_id:
            raise ValueError(f"This file must describe exploration {exploration_item_id!r}.")
        has_experiment = bool(update.experiment_spec)
        effective_units = (
            (update.required_units or exploration_item.required_units)
            if has_experiment
            else 1
        )
        revision = explorer.workflow.task.current_task
        if has_experiment and revision is not None:
            validate_required_units(revision.task_submission, effective_units)
        ancestors = exploration_pool.ancestor_ids(exploration_item_id) if update.parent_notes else set()
        notes: dict[str, list[str]] = {}
        for note in update.parent_notes:
            if note.exploration_id not in ancestors:
                raise ValueError(f"Exploration {note.exploration_id!r} is not an ancestor of {exploration_item_id!r}.")
            validate_local_evidence(
                note.evidence, local_roots=(explorer.workflow.session_directory, checkout),
                relative_base=exploration_pool.item_directory(exploration_item_id, exploration_item.name),
            )
            notes.setdefault(note.exploration_id, []).append(f"{note.note}\n\nEvidence: {note.evidence}")
        parent_entries = {parent_id: "\n\n".join(entries) for parent_id, entries in notes.items()}
        if exploration_item_id == BASELINE_ID:
            heading = "Baseline evaluation request"
        else:
            stage_number = len(exploration_item.prior_stage_durations) + 1
            if exploration_item.experiment_result is not None:
                heading = "Experiment request revision"
            elif exploration_item.prior_stage_durations and has_experiment:
                heading = f"Stage {stage_number} submission"
            elif exploration_item.prior_stage_durations and not has_experiment:
                heading = f"Stage {stage_number} conclusion submission (no additional experiment)"
            else:
                heading = "Exploration submission"

        record = f"\n## {heading}\n\n{update.record}\n"
        for parent_id, entry in parent_entries.items():
            record += f"\n**Finding about parent #{parent_id}:**\n\n{entry}\n"
        if exploration_item.experiment_result is not None:
            if not update.experiment_spec:
                raise ValueError(
                    f"Experiment retry requires a non-null experiment_spec; conclude item #{exploration_item_id} instead if no run is needed."
                )
            exploration_pool.prepare_experiment_retry(
                exploration_item_id,
                experiment_spec=update.experiment_spec,
                record_entry=record,
                required_units=effective_units,
                target_metrics=update.target_metrics,
            )
        else:
            extra: dict[str, object] = {"required_units": effective_units}
            if update.target_metrics is not None:
                extra["target_metrics"] = update.target_metrics
            exploration_pool.update(
                exploration_item_id,
                record_entry=record,
                experiment_spec=update.experiment_spec,
                **extra,
            )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.submitted_parent_entries = parent_entries
    return {"exploration_id": exploration_item_id}


async def submit_next_action(*, explorer: "ExplorerAgent") -> dict[str, str]:
    """Read the item's conclusion file and pass its requested next action to the workflow."""
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None and explorer.submission_path is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)

    # Validate `exploration_conclusion.json`, ensure every adopted condition has all-valid metrics,
    # and persist `analysis_summary` and `adopted_conditions` before returning `action` to `conclude_item`.
    try:
        conclusion = read_submission(explorer.submission_path, ExplorationConclusion)
        if conclusion.exploration_id != item_id:
            raise ValueError(f"This file must describe exploration {item_id!r}.")
        if conclusion.action in ("retry_experiment", "advance_experiment"):
            if item.experiment_result is None:
                raise ValueError(
                    f"Cannot use {conclusion.action!r} when no experiment report has been recorded on this item."
                )
            if conclusion.adopted_conditions:
                raise ValueError(
                    f"Do not adopt conditions while requesting {conclusion.action!r}; continue iterating first and adopt when finalizing the node."
                )
            if item_id != BASELINE_ID and conclusion.publish:
                raise ValueError(
                    f"Set publish=false when requesting {conclusion.action!r}; publish only when finalizing the node."
                )
        elif item_id == BASELINE_ID and not conclusion.publish:
            raise ValueError(
                "Baseline item '0' must set publish=true so descendants retain the root reference node "
                "(or use action='retry_experiment' to fix broken baseline setup)."
            )
        elif item_id != BASELINE_ID and conclusion.publish:
            assert item.code_workspace_path is not None
            checkout = Path(item.code_workspace_path)
            if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
                raise ValueError(
                    f"Workspace {checkout} is empty; set publish=false when concluding an item without a reusable source checkout."
                )
        adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
        if unknown := set(conclusion.adopted_conditions).difference(adoptable_conditions):
            raise ValueError(f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}.")
        record = f"\n**Next action — {conclusion.action}:** {conclusion.analysis_summary}\n"
        if conclusion.record:
            record += f"\n{conclusion.record}\n"
        pool.update(
            item_id, record_entry=record, analysis_summary=conclusion.analysis_summary,
            adopted_conditions=list(dict.fromkeys(conclusion.adopted_conditions)),
        )
    except (OSError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.next_action = conclusion.action, conclusion.analysis_summary, conclusion.publish
    return {"action": conclusion.action}


# ------------------------------------------------------------------
# Candidate source-checkout claim and cleanup helpers
# ------------------------------------------------------------------


def check_workspace_claim(
    checkout: Path, existing_items: list[ExplorationItem], required_parent_id: str | None, workspaces_directory: Path,
) -> None:
    """Verify `checkout` is either an unused path under `workspaces_directory` or a valid retired-parent handoff.

    Called by `submit_exploration_item` for every non-baseline proposal with an explicit path.

    Ownership rules:
        `checkout` overlaps another item's parent/child path --> reject (`ToolError`)
        `checkout` matches an existing item's path:
            +-- single leaf owner is `required_parent_id` with `status == "retired"` --> allow handoff
            +-- otherwise (mature baseline, active peer, or already handed off)      --> reject
        `checkout` is unclaimed:
            +-- empty/non-existent path inside `<session>/workspaces/` --> allow new checkout
            +-- outside `workspaces_directory` or already non-empty    --> reject
    """
    existing = next(path for path in (checkout, *checkout.parents) if path.exists())
    if not existing.is_dir():
        raise ToolError(f"Cannot create a checkout at {checkout}: {existing} is not a directory.")
    if same_directory(checkout, workspaces_directory) or inside_directory(workspaces_directory, checkout):
        raise ToolError("Choose a checkout for this item, not the shared workspaces directory or its parent.")
    managed = inside_directory(checkout, workspaces_directory)
    checkout_history = []
    for item in existing_items:
        if not item.code_workspace_path:
            continue
        occupied = Path(item.code_workspace_path).resolve()
        if same_directory(occupied, checkout):
            checkout_history.append(item)
        elif inside_directory(checkout, occupied) or inside_directory(occupied, checkout):
            # Permit `<session>/workspaces/<candidate>` when session outputs live inside baseline `#0`'s repo.
            if not item.parent_exploration_ids and managed and inside_directory(workspaces_directory, occupied):
                continue
            raise ToolError(f"The checkout overlaps item {item.exploration_id} at {occupied}.")
    if checkout_history:
        # Invariant: Ancestors retain their historical `code_workspace_path`; only the unique leaf
        # of that path's lineage may transfer ownership, and only when retired for continuation.
        predecessors = {parent_id for item in checkout_history for parent_id in item.parent_exploration_ids}
        owners = [item for item in checkout_history if item.exploration_id not in predecessors]
        if len(owners) != 1 or owners[0].exploration_id != required_parent_id or owners[0].status != "retired":
            raise ToolError(
                f"Only a continuation of the current retired owner can reuse {checkout}. Choose an independent checkout."
            )
        if not checkout.is_dir():
            raise ToolError(f"Prepare the workspace directory {checkout} before submitting.")
    elif not managed:
        raise ToolError(f"Choose a new checkout under {workspaces_directory} or reuse the continuation parent's checkout.")
    elif checkout.is_dir() and any(checkout.iterdir()):
        raise ToolError("Choose an unused directory for the new checkout.")


def same_directory(left: Path, right: Path) -> bool:
    """Return True if `left` and `right` share the same path string or existing filesystem inode."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def inside_directory(path: Path, directory: Path) -> bool:
    """Return True if `directory` is an ancestor of `path` (by string or `samefile` identity)."""
    return any(same_directory(parent, directory) for parent in path.parents)


MAX_ARCHIVED_DIFF_BYTES = 512 * 1024


def release_empty_checkout(checkout_path: str | None, workspaces_directory: Path) -> None:
    """Remove an empty directory under `workspaces_directory` when a direction proposal is rejected or rolled back.

    Called by `submit_exploration_item`, `submit_direction_check`, and
    `ExplorationSubflow.retire_pending_direction`; never follows symlinks or deletes files.
    """
    if not checkout_path:
        return
    checkout = Path(checkout_path)
    with suppress(OSError):
        if checkout.is_symlink():
            return
        if inside_directory(checkout.resolve(), workspaces_directory.resolve()):
            checkout.rmdir()


def reclaim_retired_workspaces(
    pool: ExplorationPool,
    workspaces_directory: Path,
    *,
    protected_parent_ids: Collection[str] = (),
    shared_cache: "SharedCache | None" = None,
) -> list[str]:
    """Archive diffs (`workspace.patch`) and delete unreferenced `retired` workspaces.

    Called by `ExplorationSubflow.collect_finished_work` and `DefaultWorkflow.finalize_progress`
    so `<session>/workspaces/` holds only `#0`, `mature` checkouts, active branches, and `retired`
    parents awaiting an immediate `continue_exploration` handoff.
    """
    if not workspaces_directory.is_dir():
        return []
    code_root = workspaces_directory.resolve()
    items = pool.list()
    if not items:
        return []

    protected_ids = set(protected_parent_ids) | {BASELINE_ID}
    live_paths: list[Path] = []
    baseline_repo: Path | None = None
    for item in items:
        if not item.code_workspace_path:
            continue
        resolved = Path(item.code_workspace_path).resolve()
        if item.exploration_id == BASELINE_ID and (resolved / ".git").exists():
            baseline_repo = resolved
        if (
            item.exploration_id in protected_ids
            or item.cleanup_pending
            or item.status not in ("retired", "rejected")
        ):
            live_paths.append(resolved)

    reclaimed: list[str] = []
    seen_targets: set[Path] = set()
    pruned_git = False
    for item in reversed(items):
        if (
            item.status != "retired"
            or item.cleanup_pending
            or item.exploration_id is None
            or item.exploration_id in protected_ids
            or not item.code_workspace_path
        ):
            continue
        raw_path = Path(item.code_workspace_path)
        if raw_path.is_symlink() or not raw_path.is_dir():
            continue
        resolved = raw_path.resolve()
        if resolved in seen_targets:
            continue
        seen_targets.add(resolved)
        if not inside_directory(resolved, code_root) or same_directory(resolved, code_root):
            continue
        if any(
            same_directory(resolved, live)
            or inside_directory(live, resolved)
            or inside_directory(resolved, live)
            for live in live_paths
        ):
            continue

        item_dir = pool.item_directory(item.exploration_id, item.name)
        patch_file = item_dir / "workspace.patch"
        if item_dir.is_dir() and not patch_file.exists() and (resolved / ".git").exists():
            archive_retired_git_diff(resolved, patch_file)
        if (resolved / ".git").is_file():
            pruned_git = True
        shutil.rmtree(resolved, ignore_errors=True)
        if not resolved.exists():
            reclaimed.append(item.exploration_id)

    if pruned_git:
        if baseline_repo is not None:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["git", "-C", str(baseline_repo), "worktree", "prune"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
        if shared_cache is not None:
            shared_cache.prune_worktrees()
    return reclaimed


def archive_retired_git_diff(checkout: Path, patch_file: Path) -> None:
    """Save `git status --short` and `git diff HEAD` from `checkout` into `patch_file` before removal."""
    with suppress(OSError, subprocess.SubprocessError):
        status_proc = subprocess.run(
            ["git", "-C", str(checkout), "status", "--short"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        diff_proc = subprocess.run(
            ["git", "-C", str(checkout), "diff", "HEAD", "--no-ext-diff"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        sections: list[str] = []
        if status_proc.stdout.strip():
            sections.append(f"# git status --short\n{status_proc.stdout.rstrip()}\n")
        if diff_proc.stdout.strip():
            sections.append(diff_proc.stdout.rstrip() + "\n")
        if not sections:
            return
        combined = "\n".join(sections)
        encoded = combined.encode("utf-8")
        if len(encoded) > MAX_ARCHIVED_DIFF_BYTES:
            combined = (
                encoded[:MAX_ARCHIVED_DIFF_BYTES].decode("utf-8", errors="ignore")
                + "\n# [truncated]\n"
            )
        write_private_text(patch_file, combined)


def validate_required_units(task_submission: object, required_units: int) -> None:
    """Verify `required_units` fits within `experiment_resources.units` when Experimenters run in-team."""
    from fore_rsi.workflow_runtimes.task import TaskSubmission

    assert isinstance(task_submission, TaskSubmission)
    if task_submission.agent_team.roles.get("Experimenter"):
        configured_units = max(
            1, len(task_submission.constraints.resources.experiment_resources.units)
        )
        if required_units > configured_units:
            raise ValueError(
                f"required_units ({required_units}) exceeds the {configured_units} configured "
                "experiment_resources.units; keep required_units within the declared pool."
            )


def require_populated_checkout(checkout: Path) -> None:
    """Raise `ToolError` unless `checkout` is a directory containing at least one entry besides `.git`."""
    if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
        raise ToolError(f"Prepare the source files in {checkout} before submitting.")
