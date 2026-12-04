# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP tool handlers, Markdown draft readers, and checkout-ownership guards for `ExplorerAgent`.

Explorers write long Markdown bodies (`record`, `experiment_spec`) directly to assigned `.md`
files on disk and pass lightweight structured metadata as typed MCP tool parameters so multi-KB
prose and code blocks never require JSON string escaping. MCP tool docstrings are presented
directly to the Explorer LLM; filesystem reservation and rollback invariants are documented below.
"""

import os
import shutil
import subprocess
from collections.abc import Collection
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError

from fore_rsi.reporting import BASELINE_ID
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS
from fore_rsi.workflow_runtimes.experiment_report import (
    MetricTarget,
    validate_local_evidence,
)
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExperimentPriority,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

from ...reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    plan_reference_adoption,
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

MAX_MARKDOWN_DRAFT_BYTES = 1024 * 1024
MAX_ARCHIVED_DIFF_BYTES = 512 * 1024
SKIPPED_ARCHIVE_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
    }
)


class ParentNote(BaseModel):
    """Attributed observation about an ancestor configuration discovered while implementing a child item."""

    model_config = ConfigDict(extra="forbid", strict=True)

    exploration_id: RequiredText
    note: RequiredText
    evidence: RequiredText


# ------------------------------------------------------------------
# Explorer MCP tools
# ------------------------------------------------------------------


async def submit_exploration_item(
    name: SingleLineText,
    description: RequiredText,
    parent_exploration_ids: list[RequiredText] | None = None,
    code_workspace_path: str | None = None,
    required_units: PositiveInt = 1,
    experiment_priority: ExperimentPriority = "normal",
    estimated_seconds: PositiveInt | None = None,
    reusable_tags: list[SingleLineText] | None = None,
    target_metrics: list[MetricTarget] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Register baseline `#0` or a proposed direction after writing your Markdown record draft file.

    Write the detailed proposal/baseline Markdown directly to your assigned `record` `.md` file
    (and for `#0`, write the baseline `experiment_spec` Markdown to your assigned `spec` `.md` file
    when a baseline benchmark applies), then pass `name` (<= 14 Chinese or <= 28 English chars),
    `description` (2-3 plain-language bullets), `parent_exploration_ids`, `code_workspace_path`
    (absolute path for `#0`, or `null` to auto-allocate `<session>/workspaces/<id>-<name>`),
    `required_units`, optional `experiment_priority` (`"critical"`, `"high"`, `"normal"`, or `"low"`),
    optional `estimated_seconds` (fast screens schedule ahead of long runs), optional `reusable_tags`
    (warm services/caches this branch can reuse), and `target_metrics`. Returns the registered
    `exploration_id`, `code_workspace_path`, and `exploration_record_path`.
    """
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    try:
        record_text = read_markdown_draft(
            explorer.record_draft_path, required=True, label="record"
        )
        assert record_text is not None
        spec_text = (
            read_markdown_draft(
                explorer.spec_draft_path, required=False, label="experiment_spec"
            )
            if explorer.spec_draft_path is not None
            else None
        )
        item = ExplorationSubmission(
            name=name,
            description=description,
            parent_exploration_ids=list(parent_exploration_ids or ()),
            code_workspace_path=code_workspace_path,
            experiment_spec=spec_text,
            required_units=required_units,
            experiment_priority=experiment_priority,
            estimated_seconds=estimated_seconds,
            reusable_tags=list(reusable_tags or ()),
            target_metrics=list(target_metrics or ()),
        )
    except (OSError, ValidationError, ValueError) as error:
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
            if (
                parent_id == required_parent_id
                and parent.status == "retired"
                and (parent.analysis_summary or parent.experiment_result)
            ):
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
            item.model_dump()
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
                record_entry=record_text,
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


async def submit_reference_adoption(
    rationale: RequiredText,
    nodes: list[ReferenceNodeSelection] | None = None,
    knowledge_sessions: list[SingleLineText] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, object]:
    """Stage selected `mature` nodes and/or `knowledge_base/` sessions from `--reference` for Checker review.

    Pass `nodes=[{"session": "<ref>", "exploration_id": "0"}, ...]` (must include `'0'` when
    non-empty; use `[]` when importing only `knowledge_sessions`), `knowledge_sessions=["<ref>", ...]`,
    and a concise `rationale` justifying constraint and evaluation parity.
    """
    explorer.require_tool_submission(submit_reference_adoption.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no reference adoption can be submitted.")
    if not explorer.workflow.exploration_pool.is_empty():
        raise ToolError("Reference nodes can only be adopted before baseline #0 is registered.")
    try:
        submission = ReferenceAdoptionSubmission(
            nodes=list(nodes or ()),
            knowledge_sessions=list(knowledge_sessions or ()),
            rationale=rationale,
        )
        plan = plan_reference_adoption(submission, workflow=explorer.workflow)
    except (ValidationError, ValueError) as error:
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


async def submit_exploration_update(
    exploration_id: RequiredText,
    has_experiment: bool = True,
    required_units: PositiveInt | None = None,
    experiment_priority: ExperimentPriority | None = None,
    estimated_seconds: PositiveInt | None = None,
    reusable_tags: list[SingleLineText] | None = None,
    target_metrics: list[MetricTarget] | None = None,
    parent_notes: list[ParentNote] | None = None,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Submit an item's Markdown implementation notes and optional experiment spec for Checker review.

    Write implementation notes directly to your assigned `record` `.md` file, and when
    `has_experiment=True`, write the evaluation request directly to your assigned `spec` `.md` file
    (pass `has_experiment=False` when no measurement run is needed). Optionally supply
    `experiment_priority` (`"critical"`, `"high"`, `"normal"`, or `"low"`), `estimated_seconds`
    (so short fast screens schedule ahead of long benchmarks), and `reusable_tags` (warm services,
    loaded weights/datasets, or caches this run can reuse or leave hot).
    """
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    assert exploration_item_id is not None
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

    # Stage 2: Read `.md` draft files, verify parent note citations, and persist to `ExplorationPool`.
    # Invariant: `submitted_parent_entries` are stashed on `explorer` and written to parent records only
    # after Checker approves the implementation in `ExplorationSubflow.implement_and_review_item`.
    try:
        if exploration_id != exploration_item_id:
            raise ValueError(f"Submission must target active exploration {exploration_item_id!r}, not {exploration_id!r}.")
        record_text = read_markdown_draft(
            explorer.record_draft_path, required=True, label="record"
        )
        assert record_text is not None
        experiment_spec = (
            read_markdown_draft(
                explorer.spec_draft_path, required=True, label="experiment_spec"
            )
            if has_experiment
            else None
        )
        effective_units = (
            (required_units or exploration_item.required_units)
            if has_experiment
            else 1
        )
        revision = explorer.workflow.task.current_task
        if has_experiment and revision is not None:
            validate_required_units(revision.task_submission, effective_units)
        notes_list = list(parent_notes or ())
        ancestors = exploration_pool.ancestor_ids(exploration_item_id) if notes_list else set()
        notes: dict[str, list[str]] = {}
        for note in notes_list:
            if note.exploration_id not in ancestors:
                raise ValueError(f"Exploration {note.exploration_id!r} is not an ancestor of {exploration_item_id!r}.")
            validate_local_evidence(
                note.evidence,
                local_roots=(explorer.workflow.session_directory, checkout),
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
                heading = f"Stage {stage_number} submission (no experiment)"
            else:
                heading = "Exploration submission"

        record = f"\n## {heading}\n\n{record_text}\n"
        for parent_id, entry in parent_entries.items():
            record += f"\n**Finding about parent #{parent_id}:**\n\n{entry}\n"
        if exploration_item.experiment_result is not None:
            if not experiment_spec:
                raise ValueError(
                    f"Experiment retry requires has_experiment=true and a non-empty spec file; conclude item #{exploration_item_id} instead if no run is needed."
                )
            exploration_pool.prepare_experiment_retry(
                exploration_item_id,
                experiment_spec=experiment_spec,
                record_entry=record,
                required_units=effective_units,
                experiment_priority=experiment_priority,
                estimated_seconds=estimated_seconds,
                reusable_tags=list(reusable_tags) if reusable_tags is not None else None,
                target_metrics=target_metrics,
            )
        else:
            extra: dict[str, object] = {"required_units": effective_units}
            if experiment_priority is not None:
                extra["experiment_priority"] = experiment_priority
            if estimated_seconds is not None or not has_experiment:
                extra["estimated_seconds"] = estimated_seconds if has_experiment else None
            if reusable_tags is not None:
                extra["reusable_tags"] = list(reusable_tags)
            if target_metrics is not None:
                extra["target_metrics"] = target_metrics
            exploration_pool.update(
                exploration_item_id,
                record_entry=record,
                experiment_spec=experiment_spec,
                **extra,
            )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.submitted_parent_entries = parent_entries
    return {"exploration_id": exploration_item_id}


async def submit_next_action(
    exploration_id: RequiredText,
    action: NextAction,
    analysis_summary: RequiredText,
    adopted_conditions: list[SingleLineText],
    publish: bool,
    routine_retirement: bool = False,
    *,
    explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Record an item's conclusion, adopted conditions, and requested next workflow action.

    Optionally write detailed quantitative diagnostics directly to your assigned `conclusion` `.md`
    file before calling this tool; pass a 1-2 sentence plain-language `analysis_summary`,
    `adopted_conditions` (`valid`-measured conditions only, or `[]`), `publish` (`true` or `false`),
    and `action`. Set `routine_retirement` only after self-checking a diagnostic-only
    retirement with no new finding or fixable blocker. The subflow decides whether it needs review.
    """
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)

    # Validate conclusion invariants, ensure every adopted condition has all-valid metrics,
    # and persist `analysis_summary` and `adopted_conditions` before returning `action` to `conclude_item`.
    try:
        if exploration_id != item_id:
            raise ValueError(f"Submission must target active exploration {item_id!r}, not {exploration_id!r}.")
        if routine_retirement and (
            item_id == BASELINE_ID or action != "start_new_round" or publish or adopted_conditions
        ):
            raise ValueError(
                "routine_retirement requires a non-baseline item, start_new_round, publish=false, "
                "and no adopted conditions."
            )
        conclusion_record = read_markdown_draft(
            explorer.record_draft_path, required=routine_retirement, label="conclusion record"
        )
        if action in ("retry_experiment", "advance_experiment"):
            if item_id == BASELINE_ID and action == "advance_experiment":
                raise ValueError(
                    "Baseline item '0' cannot use 'advance_experiment'; use 'retry_experiment' to revise "
                    "baseline setup or finalize '#0' with publish=true."
                )
            if action == "retry_experiment" and item.experiment_result is None:
                raise ValueError(
                    "Cannot use 'retry_experiment' when no experiment report has been recorded on this item; "
                    "use 'advance_experiment' to continue to the next stage in place."
                )
            if adopted_conditions:
                raise ValueError(
                    f"Do not adopt conditions while requesting {action!r}; continue iterating first and adopt when finalizing the node."
                )
            if item_id != BASELINE_ID and publish:
                raise ValueError(
                    f"Set publish=false when requesting {action!r}; publish only when finalizing the node."
                )
        elif item_id == BASELINE_ID and not publish:
            raise ValueError(
                "Baseline item '0' must set publish=true so descendants retain the root reference node "
                "(or use action='retry_experiment' to fix broken baseline setup)."
            )
        elif item_id != BASELINE_ID and publish:
            assert item.code_workspace_path is not None
            checkout = Path(item.code_workspace_path)
            if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
                raise ValueError(
                    f"Workspace {checkout} is empty; set publish=false when concluding an item without a reusable source checkout."
                )
        adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
        if unknown := set(adopted_conditions).difference(adoptable_conditions):
            raise ValueError(f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}.")
        record = f"\n**Next action — {action}:** {analysis_summary}\n"
        if conclusion_record:
            record += f"\n{conclusion_record}\n"
        pool.update(
            item_id,
            record_entry=record,
            analysis_summary=analysis_summary,
            adopted_conditions=list(dict.fromkeys(adopted_conditions)),
        )
    except (OSError, ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error
    explorer.next_action = action, analysis_summary, publish, routine_retirement
    return {"action": action}


# ------------------------------------------------------------------
# Markdown draft reader and candidate checkout claim/cleanup helpers
# ------------------------------------------------------------------


def read_markdown_draft(path: Path | None, *, required: bool, label: str) -> str | None:
    """Read a regular UTF-8 Markdown draft file (`<= 1 MiB`), enforcing `required` non-emptiness."""
    if path is None or path.is_symlink() or not path.is_file():
        if required:
            raise ValueError(
                f"Write the Markdown {label} directly to `{path}` before calling this tool."
            )
        return None
    size = path.stat().st_size
    if size > MAX_MARKDOWN_DRAFT_BYTES:
        raise ValueError(
            f"Markdown {label} file `{path}` ({size} bytes) exceeds the 1 MiB limit; keep raw logs in artifacts or remote storage."
        )
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        if required:
            raise ValueError(f"Markdown {label} file `{path}` must not be empty.")
        return None
    return content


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
        if item_dir.is_dir() and not patch_file.exists():
            archive_retired_workspace(resolved, patch_file)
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


def archive_retired_workspace(checkout: Path, patch_file: Path) -> None:
    """Archive tracked diffs and untracked UTF-8 source files from `checkout` into `patch_file`.

    Called by `reclaim_retired_workspaces` right before `shutil.rmtree` deletes an unreferenced
    `retired` checkout so standalone kernels, helper scripts, and edits remain recoverable.

    Archive flow:
        `checkout/.git` exists --> `git status --short -uall` + `git diff HEAD`
                                   + `git ls-files --others --exclude-standard -z`
        plain helper directory --> walk non-symlink files (skipping cache/build dirs)
            --> format UTF-8 new-file unified diffs within `MAX_ARCHIVED_DIFF_BYTES`
            --> write `patch_file` (truncating cleanly if total exceeds `MAX_ARCHIVED_DIFF_BYTES`)
    """
    with suppress(OSError, subprocess.SubprocessError):
        checkout_root = checkout.resolve()
        status_header = ""
        diff_blocks: list[str] = []
        budget_bytes = 0
        untracked_rel_paths: list[str] = []

        if (checkout_root / ".git").exists():
            status_proc = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "-C",
                    str(checkout_root),
                    "status",
                    "--short",
                    "--untracked-files=all",
                ],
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
                [
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "-C",
                    str(checkout_root),
                    "diff",
                    "HEAD",
                    "--no-ext-diff",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            ls_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout_root),
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if status_proc.stdout.strip():
                status_header = f"# git status --short\n{status_proc.stdout.rstrip()}\n"
                budget_bytes += len(status_header.encode("utf-8"))
            if diff_proc.stdout.strip():
                tracked_diff = diff_proc.stdout.rstrip() + "\n"
                diff_blocks.append(tracked_diff)
                budget_bytes += len(tracked_diff.encode("utf-8"))
            if ls_proc.returncode == 0 and ls_proc.stdout:
                for raw_entry in ls_proc.stdout.split(b"\x00"):
                    if not raw_entry:
                        continue
                    with suppress(UnicodeDecodeError):
                        untracked_rel_paths.append(raw_entry.decode("utf-8"))
        else:
            for dirpath, dirnames, filenames in os.walk(checkout_root, followlinks=False):
                current_dir = Path(dirpath)
                dirnames[:] = sorted(
                    name
                    for name in dirnames
                    if name not in SKIPPED_ARCHIVE_DIRS and not (current_dir / name).is_symlink()
                )
                for filename in sorted(filenames):
                    candidate = current_dir / filename
                    if candidate.is_symlink():
                        continue
                    untracked_rel_paths.append(candidate.relative_to(checkout_root).as_posix())

        truncation_marker = "\n# [truncated]\n"
        reserved_bytes = (1 if status_header else 0) + len(truncation_marker.encode("utf-8"))
        truncated_early = False
        if tracked_blocks := list(diff_blocks):
            diff_blocks.clear()
            budget_bytes = len(status_header.encode("utf-8")) if status_header else 0
            for full_tracked in tracked_blocks:
                for file_patch in split_git_diff_blocks(full_tracked):
                    entry_bytes = len(file_patch.encode("utf-8"))
                    if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                        truncated_early = True
                        continue
                    diff_blocks.append(file_patch)
                    budget_bytes += entry_bytes
        for rel_str in untracked_rel_paths:
            if budget_bytes + reserved_bytes >= MAX_ARCHIVED_DIFF_BYTES:
                truncated_early = True
                break
            parts = rel_str.split("/")
            if not rel_str or any(part in ("", ".", "..") for part in parts):
                continue
            cur = checkout_root
            has_symlink = False
            for part in parts:
                cur = cur / part
                if cur.is_symlink():
                    has_symlink = True
                    break
            if has_symlink or not cur.is_file():
                continue
            try:
                st = cur.stat()
                if st.st_size > MAX_ARCHIVED_DIFF_BYTES:
                    truncated_early = True
                    continue
                raw = cur.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            executable = os.name != "nt" and bool(st.st_mode & 0o111)
            patch_entry = format_untracked_file_diff(rel_str, text, executable=executable)
            entry_bytes = len(patch_entry.encode("utf-8"))
            if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                truncated_early = True
                continue
            diff_blocks.append(patch_entry)
            budget_bytes += entry_bytes

        if status_header and diff_blocks:
            combined = f"{status_header}\n{''.join(diff_blocks)}"
        elif diff_blocks:
            combined = "".join(diff_blocks)
        elif status_header:
            combined = status_header
        else:
            return

        encoded = combined.encode("utf-8")
        if len(encoded) > MAX_ARCHIVED_DIFF_BYTES:
            limit = MAX_ARCHIVED_DIFF_BYTES - len(truncation_marker.encode("utf-8"))
            combined = encoded[:limit].decode("utf-8", errors="ignore").rstrip("\n") + truncation_marker
        elif truncated_early:
            combined = combined.rstrip("\n") + truncation_marker
        write_private_text(patch_file, combined, newline="\n")


def split_git_diff_blocks(tracked_diff: str) -> list[str]:
    """Split `git diff HEAD` output into complete per-file unified diff blocks."""
    if not tracked_diff:
        return []
    blocks: list[str] = []
    start = 0
    marker = "\ndiff --git "
    while (pos := tracked_diff.find(marker, start)) != -1:
        blocks.append(tracked_diff[start : pos + 1])
        start = pos + 1
    blocks.append(tracked_diff[start:])
    return blocks


def format_untracked_file_diff(rel_posix: str, text: str, *, executable: bool = False) -> str:
    """Format a `git apply`-compatible unified new-file diff for `rel_posix`."""
    mode = "100755" if executable else "100644"
    a_path = format_git_patch_path("a", rel_posix)
    b_path = format_git_patch_path("b", rel_posix)
    header = f"diff --git {a_path} {b_path}\nnew file mode {mode}\n"
    if not text:
        return header
    has_trailing_newline = text.endswith("\n")
    lines = text[:-1].split("\n") if has_trailing_newline else text.split("\n")
    count_spec = "1" if len(lines) == 1 else f"1,{len(lines)}"
    body = "".join(f"+{line}\n" for line in lines)
    if not has_trailing_newline:
        body += "\\ No newline at end of file\n"
    return f"{header}--- /dev/null\n+++ {b_path}\n@@ -0,0 +{count_spec} @@\n{body}"


def format_git_patch_path(prefix: str, rel_posix: str) -> str:
    """Format `<prefix>/<rel_posix>` for unified diff headers, C-quoting control/quote characters."""
    full_path = f"{prefix}/{rel_posix}"
    if not any(ord(ch) < 32 or ord(ch) == 127 or ch in {'"', "\\"} for ch in full_path):
        return full_path
    special = {
        "\\": "\\\\",
        '"': '\\"',
        "\a": "\\a",
        "\b": "\\b",
        "\f": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
        "\v": "\\v",
    }
    escaped = "".join(
        special[ch]
        if ch in special
        else (f"\\{ord(ch):03o}" if ord(ch) < 32 or ord(ch) == 127 else ch)
        for ch in full_path
    )
    return f'"{escaped}"'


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
