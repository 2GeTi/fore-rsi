# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Candidate checkout ownership guards for `ExplorationPool` workspace claims."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workspace_provisioning import (
    archive_retired_workspace,
    frontier_leader_exploration_ids,
    inside_directory,
    reclaim_retired_workspaces,
    same_directory,
)

__all__ = [
    "archive_retired_workspace",
    "check_workspace_claim",
    "frontier_leader_exploration_ids",
    "inside_directory",
    "reclaim_retired_workspaces",
    "release_empty_checkout",
    "require_populated_checkout",
    "same_directory",
]


def check_workspace_claim(
    checkout: Path,
    existing_items: list[ExplorationItem],
    required_parent_id: str | None,
    workspaces_directory: Path,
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
    if same_directory(checkout, workspaces_directory) or inside_directory(
        workspaces_directory, checkout
    ):
        raise ToolError(
            "Choose a checkout for this item, not the shared workspaces directory or its parent."
        )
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
            if (
                not item.parent_exploration_ids
                and managed
                and inside_directory(workspaces_directory, occupied)
            ):
                continue
            raise ToolError(f"The checkout overlaps item {item.exploration_id} at {occupied}.")
    if checkout_history:
        # Invariant: Ancestors retain their historical `code_workspace_path`; only the unique leaf
        # of that path's lineage may transfer ownership, and only when retired for continuation.
        predecessors = {
            parent_id for item in checkout_history for parent_id in item.parent_exploration_ids
        }
        owners = [item for item in checkout_history if item.exploration_id not in predecessors]
        if (
            len(owners) != 1
            or owners[0].exploration_id != required_parent_id
            or owners[0].status != "retired"
        ):
            raise ToolError(
                f"Only a continuation of the current retired owner can reuse {checkout}. Choose an independent checkout."
            )
        if not checkout.is_dir():
            raise ToolError(f"Prepare the workspace directory {checkout} before submitting.")
    elif not managed:
        raise ToolError(
            f"Choose a new checkout under {workspaces_directory} or reuse the continuation parent's checkout."
        )
    elif checkout.is_dir() and any(checkout.iterdir()):
        raise ToolError("Choose an unused directory for the new checkout.")


def require_populated_checkout(checkout: Path) -> None:
    """Raise `ToolError` unless `checkout` is a directory containing at least one entry besides `.git`."""
    if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
        raise ToolError(f"Prepare the source files in {checkout} before submitting.")


def release_empty_checkout(checkout_path: str | None, workspaces_directory: Path) -> None:
    """Remove an empty directory under `workspaces_directory` when a proposal rolls back before implementation.

    Called by `submit_exploration_item` and `ExplorationSubflow.retire_pending_direction`; never
    follows symlinks or deletes files.
    """
    if not checkout_path:
        return
    checkout = Path(checkout_path)
    with suppress(OSError):
        if checkout.is_symlink():
            return
        if inside_directory(checkout.resolve(), workspaces_directory.resolve()):
            checkout.rmdir()
