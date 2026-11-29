# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer tools for registering directions, submitting work for review, and recording conclusions."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import ExplorerAgent


type NextAction = Literal["continue_exploration", "start_new_round", "finish"]


async def submit_exploration_item(
    item: ExplorationSubmission, *, explorer: "ExplorerAgent"
) -> dict[str, str]:
    """Submit the baseline or a direction for review. Return its ID and absolute exploration_record_path.

    For the baseline, describe its revision and configuration, supply an empty parent list,
    and give the absolute path of the populated starting checkout. No experiment is needed.
    For a direction, name a distinct question or deliverable and how to judge it. Choose
    parent IDs from the mature items in this pool, including the baseline. A continuation
    must include the specified completed item as a direct parent; only that parent may be
    retired instead of mature. Give an unused path under the session's code directory for
    an independent working copy, or reuse the checkout still owned by that retired parent.
    The new item reserves the path; prepare or edit its files only after approval.

    Write the baseline notes or detailed proposal in the returned Markdown record before ending
    the turn. The Checker reviews that same item. The workflow assigns its ID and task revision.
    """
    explorer.require_tool_submission(submit_exploration_item.__name__)
    if explorer.workflow.task.should_stop:
        raise ToolError("The task has stopped; no new exploration can be registered.")
    exploration_pool = explorer.workflow.exploration_pool
    revision = explorer.workflow.task.current_task
    assert revision is not None
    if not item.code_workspace_path or not Path(item.code_workspace_path).is_absolute():
        raise ToolError("Supply an absolute code_workspace_path.")
    checkout = Path(item.code_workspace_path).resolve()

    if exploration_pool.is_empty():
        if same_directory(checkout, explorer.code_directory):
            raise ToolError("Use a baseline checkout, not the shared code directory itself.")
        if item.parent_exploration_ids:
            raise ToolError("The baseline must be the first item and have no parents.")
        require_populated_checkout(checkout)
        status = "mature"  # A stable reference; it has no measured result.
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
            if parent.status == "mature":
                continue
            # Older completed items may have a report but no structured conclusion.
            if (parent_id == required_parent_id and parent.status == "retired"
                    and (parent.analysis_summary or parent.experiment_result)):
                continue
            if parent_id == required_parent_id:
                raise ToolError(f"Continuation parent {parent_id!r} must be mature or a completed retired item.")
            raise ToolError(f"Parent {parent_id!r} is not mature. Choose a mature item in this pool.")
        check_workspace_claim(checkout, existing_items, required_parent_id, explorer.code_directory)
        status = "pending_confirmation"

    # MCP calls run on the workflow event loop. No await separates checking ownership from
    # registering the claim, so another Explorer sees it before it can claim the same path.
    exploration_item = ExplorationItem(**(item.model_dump() | {"code_workspace_path": str(checkout)}), status=status)
    try:
        exploration_item_id = exploration_pool.add(exploration_item, task_revision_number=revision.revision_number)
    except ValueError as error:
        raise ToolError(str(error)) from error
    explorer.current_exploration_item_id = exploration_item_id
    exploration_record_path = exploration_pool.exploration_record_path(exploration_item_id, name=item.name)
    return {"exploration_id": exploration_item_id, "exploration_record_path": str(exploration_record_path)}


async def report_no_viable_direction(reason: RequiredText, *, explorer: "ExplorerAgent") -> dict[str, bool]:
    """End this direction search without creating an item. Explain why no distinct, feasible work remains."""
    explorer.require_tool_submission(report_no_viable_direction.__name__)
    logger.info("{} found no viable direction: {}", explorer.get_full_name(), reason)
    return {"submitted": True}


async def submit_exploration_update(
    experiment_commands: list[RequiredText] | None = None, *, explorer: "ExplorerAgent"
) -> dict[str, str]:
    """Submit work in the registered checkout for Checker review and return the current item's ID.

    Record the deliverables, supporting evidence and open questions in the item's Markdown
    record first. When a new experiment is needed, give commands in the order the Experimenter
    should run them. Omit the commands or give [] when the evidence does not require a new
    experiment. Each submission replaces any commands from an earlier review."""
    explorer.require_tool_submission(submit_exploration_update.__name__)
    exploration_item_id = explorer.current_exploration_item_id
    assert exploration_item_id is not None
    exploration_pool = explorer.workflow.exploration_pool
    exploration_item = exploration_pool.get(exploration_item_id)
    if exploration_item.status != "exploring" or not exploration_item.parent_exploration_ids:
        raise ToolError("Only an active exploration item can submit work for review.")
    assert exploration_item.code_workspace_path is not None  # Registration claims the checkout before the first edit.
    checkout = Path(exploration_item.code_workspace_path)
    if checkout.resolve() != checkout:
        raise ToolError("Restore the registered checkout; its path now resolves elsewhere.")
    require_populated_checkout(checkout)
    exploration_pool.update(exploration_item_id, experiment_commands=experiment_commands or [])
    return {"exploration_id": exploration_item_id}


async def submit_next_action(
    action: NextAction, analysis_summary: RequiredText, adopted_conditions: list[RequiredText], publish: bool,
    *, explorer: "ExplorerAgent",
) -> dict[str, str]:
    """Record this item's conclusion for readers and return the next action to the workflow.

    Explain what the evidence supports and why it informs the decision. List only measured
    conditions in which you adopt this configuration; use [] if unmeasured or
    if none qualify. Preserving the checkout (publish=true) is independent of adoption.
    Use continue_exploration for a child of this item or start_new_round from mature parents.
    For either, name a distinct deliverable. Choose finish to request Checker approval to stop.
    """
    explorer.require_tool_submission(submit_next_action.__name__)
    item_id = explorer.current_exploration_item_id
    assert item_id is not None
    pool = explorer.workflow.exploration_pool
    item = pool.get(item_id)
    adoptable_conditions = item.adoptable_conditions if item.experiment_result else []
    if unknown := set(adopted_conditions).difference(adoptable_conditions):
        raise ToolError(f"Only conditions with valid measurements can be adopted. Check: {', '.join(sorted(unknown))}.")
    pool.update(item_id, analysis_summary=analysis_summary, adopted_conditions=list(dict.fromkeys(adopted_conditions)))
    explorer.next_action = action, analysis_summary, publish
    return {"action": action}


def check_workspace_claim(
    checkout: Path, existing_items: list[ExplorationItem], required_parent_id: str | None, code_directory: Path,
) -> None:
    """Check a new path or an exclusive handoff from the designated completed parent."""
    existing = next(path for path in (checkout, *checkout.parents) if path.exists())
    if not existing.is_dir():
        raise ToolError(f"Cannot create a checkout at {checkout}: {existing} is not a directory.")
    if same_directory(checkout, code_directory) or inside_directory(code_directory, checkout):
        raise ToolError("Choose a checkout for this item, not the shared code directory or its parent.")
    managed = inside_directory(checkout, code_directory)
    checkout_history = []
    for item in existing_items:
        if not item.code_workspace_path:
            continue
        occupied = Path(item.code_workspace_path).resolve()
        if same_directory(occupied, checkout):
            checkout_history.append(item)
        elif inside_directory(checkout, occupied) or inside_directory(occupied, checkout):
            # The workflow's code directory can live inside the task's baseline repository.
            if not item.parent_exploration_ids and managed and inside_directory(code_directory, occupied):
                continue
            raise ToolError(f"The checkout overlaps item {item.exploration_id} at {occupied}.")
    if checkout_history:
        # Ancestors keep their recorded paths after a handoff. Only a leaf of that path's
        # history can grant another handoff, and a pending claim already counts as a child.
        predecessors = {parent_id for item in checkout_history for parent_id in item.parent_exploration_ids}
        owners = [item for item in checkout_history if item.exploration_id not in predecessors]
        if len(owners) != 1 or owners[0].exploration_id != required_parent_id or owners[0].status != "retired":
            raise ToolError(
                f"Only a continuation of the current retired owner can reuse {checkout}. Choose an independent checkout."
            )
        require_populated_checkout(checkout)
    elif not managed:
        raise ToolError(f"Choose a new checkout under {code_directory} or reuse the continuation parent's checkout.")
    elif checkout.is_dir() and any(checkout.iterdir()):
        raise ToolError("Choose an unused directory for the new checkout.")


def same_directory(left: Path, right: Path) -> bool:
    """Compare path reservations by spelling or, for existing directories, by filesystem identity."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def inside_directory(path: Path, directory: Path) -> bool:
    """Recognize an alias of an existing ancestor even when the proposed leaf does not exist yet."""
    return any(same_directory(parent, directory) for parent in path.parents)


def require_populated_checkout(checkout: Path) -> None:
    """Reject a missing or empty source tree before it becomes a baseline or an experiment input."""
    if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
        raise ToolError(f"Prepare the source files in {checkout} before submitting.")
