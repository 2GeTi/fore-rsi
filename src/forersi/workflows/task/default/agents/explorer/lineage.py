# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared parent-lineage, primary-base checkout, and workspace-exclusivity guards for Explorer tools."""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.workspace_patches import resolve_parent_checkout_source
from forersi.workflow_runtimes.workspace_provisioning import (
    frontier_leader_exploration_ids,
    inside_directory,
    is_populated_checkout_directory,
    same_directory,
)

__all__ = [
    "compute_switched_parent_ids",
    "ensure_exclusive_managed_workspace",
    "find_unmerged_component_leaders",
    "resolve_ancestors_with_parents",
    "validate_candidate_parent_ids",
    "validate_primary_parent_checkout",
]


def validate_candidate_parent_ids(
    pool: ExplorationPool,
    raw_parent_ids: Sequence[str],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    required_parent_id: str | None = None,
    self_item_id: str | None = None,
    allowed_existing_parent_ids: Sequence[str] = (),
    preserve_primary_parent: bool = False,
) -> tuple[list[str], set[str]]:
    """Normalize and verify `raw_parent_ids` across registration, base switching, and submission.

    Called by `submit_exploration_item`, `switch_primary_parent`, and `submit_exploration_update`
    so parent-lineage rules stay identical across the lifecycle: enforces non-empty deduplicated
    IDs, optional primary-parent preservation, continuation requirements, secondary cherry-picking
    from completed retired nodes, and cycle checks. Returns `(normalized_parents, settled_trunk_ids)`.
    """
    parents = list(
        dict.fromkeys(pid.strip().lstrip("#").strip() for pid in raw_parent_ids if pid.strip())
    )
    if not parents:
        raise ToolError(
            "Choose at least one parent for the proposed direction, such as the baseline."
        )
    if self_item_id is not None and self_item_id in parents:
        raise ToolError(f"Exploration #{self_item_id} cannot list itself as a parent.")

    existing_parent_list = list(allowed_existing_parent_ids)
    if preserve_primary_parent and existing_parent_list and parents[0] != existing_parent_list[0]:
        raise ToolError(
            f"Keep the provisioned primary parent #{existing_parent_list[0]} first in "
            "`parent_exploration_ids`; only secondary integrated sources may be added or removed "
            "during submission."
        )

    if required_parent_id is not None and required_parent_id not in parents:
        required_item = items_by_id.get(required_parent_id)
        if required_item is None or required_item.status != "mature":
            raise ToolError(
                f"Include the completed item {required_parent_id} as a direct parent, "
                "or call `report_no_viable_direction` to release that retired continuation."
            )

    settled_trunk_ids = settled_trunk_exploration_ids(pool, items_by_id)
    existing_parent_set = set(existing_parent_list)
    for idx, parent_id in enumerate(parents):
        parent_item = items_by_id.get(parent_id)
        if parent_item is None:
            raise ToolError(f"Parent {parent_id!r} is not in this exploration pool.")
        if (
            parent_id in existing_parent_set
            or parent_id in settled_trunk_ids
            or is_screen_verified_lookahead(parent_id, items_by_id, settled_trunk_ids)
        ):
            continue
        has_completed_retired_artifacts = parent_item.status == "retired" and bool(
            parent_item.analysis_summary
            or parent_item.experiment_result
            or is_populated_checkout_directory(parent_item.code_workspace_path)
            or (pool.item_directory(parent_id, parent_item.name) / "workspace.patch").is_file()
        )
        if parent_id == required_parent_id and has_completed_retired_artifacts:
            continue
        if parent_id == required_parent_id:
            raise ToolError(
                f"Continuation parent {parent_id!r} must be mature or a completed retired item."
            )
        # Allow completed retired nodes as secondary cherry-pick sources once anchored on a valid
        # primary parent at `parents[0]`.
        if idx > 0 and has_completed_retired_artifacts:
            continue
        raise ToolError(
            f"Parent {parent_id!r} is not mature, a current metric-leading node, or a "
            "screen-verified in-flight lookahead branch rooted on `#0`/`mature`/metric-leading "
            "ancestors. Run at least one fast screening stage on an in-flight parent before "
            "opening deeper child layers from it."
        )

    if self_item_id is not None and self_item_id in resolve_ancestors_with_parents(
        pool, parents, items_by_id=items_by_id
    ):
        raise ToolError(
            f"Exploration #{self_item_id} cannot list a descendant in `parent_exploration_ids` "
            f"({parents})."
        )
    return parents, settled_trunk_ids


def resolve_ancestors_with_parents(
    pool: ExplorationPool,
    parents: Sequence[str],
    *,
    items_by_id: Mapping[str, ExplorationItem] | None = None,
) -> set[str]:
    """Return direct and transitive ancestor IDs reachable from `parents` in `pool`."""
    lookup = (
        items_by_id
        if items_by_id is not None
        else {it.exploration_id: it for it in pool.list() if it.exploration_id is not None}
    )
    ancestors: set[str] = set()
    frontier = list(parents)
    while frontier:
        current = frontier.pop()
        if current in ancestors:
            continue
        ancestors.add(current)
        parent_item = lookup.get(current)
        if parent_item is not None:
            frontier.extend(parent_item.parent_exploration_ids)
    return ancestors


async def validate_primary_parent_checkout(
    pool: ExplorationPool,
    parent_ids: Sequence[str],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    exclude_workspace: Path | None = None,
) -> None:
    """Verify `parent_ids[0]` resolves to a usable checkout unless it is a sole non-code milestone.

    Called by `submit_exploration_item` when a fresh workspace will be provisioned from
    `parent_ids[0]`. Rejects reclaimed parents whose `workspace.patch` cannot reconstruct cleanly
    and multi-parent proposals that place a non-code milestone ahead of a code-bearing parent.
    """
    primary_parent_id = parent_ids[0]
    primary_parent = items_by_id[primary_parent_id]
    primary_source = await asyncio.to_thread(
        resolve_parent_checkout_source,
        pool,
        primary_parent_id,
        exclude_workspace=exclude_workspace,
    )
    if primary_source is not None:
        return
    primary_patch_path = (
        pool.item_directory(primary_parent_id, primary_parent.name) / "workspace.patch"
    )
    if primary_parent.code_workspace_path or primary_patch_path.is_file():
        raise ToolError(
            f"Primary parent #{primary_parent_id} ({primary_parent.name}) has no live checkout "
            "and cannot be reconstructed cleanly from `workspace.patch`; place a parent with a "
            "live or reconstructible checkout first in `parent_exploration_ids`."
        )
    if len(parent_ids) >= 2:
        secondary_parent_ids = tuple(parent_ids[1:])
        has_checkout_sibling = await asyncio.to_thread(
            lambda: any(
                resolve_parent_checkout_source(
                    pool,
                    sibling_id,
                    exclude_workspace=exclude_workspace,
                )
                is not None
                for sibling_id in secondary_parent_ids
            )
        )
        if has_checkout_sibling:
            raise ToolError(
                f"Primary parent #{primary_parent_id} ({primary_parent.name}) is a non-code "
                "milestone without a checkout; place the parent whose checkout should initialize "
                "this workspace first in `parent_exploration_ids`."
            )


def ensure_exclusive_managed_workspace(
    raw_workspace_path: str | None,
    workspaces_directory: Path,
    *,
    item_id: str,
    existing_items: Sequence[ExplorationItem],
) -> Path:
    """Verify `raw_workspace_path` is a non-symlink managed directory owned exclusively by `item_id`."""
    if not raw_workspace_path:
        raise ToolError(
            f"Exploration #{item_id} has no assigned workspace directory to reprovision."
        )
    raw_checkout = Path(raw_workspace_path)
    if raw_checkout.is_symlink():
        raise ToolError("Cannot reprovision a symlink workspace path.")
    checkout = raw_checkout.resolve()
    workspaces_root = workspaces_directory.resolve()
    if not inside_directory(checkout, workspaces_root) or same_directory(checkout, workspaces_root):
        raise ToolError(
            f"Workspace {checkout} is outside {workspaces_root} and cannot be reprovisioned in place."
        )
    for other_item in existing_items:
        if other_item.exploration_id == item_id or not other_item.code_workspace_path:
            continue
        other_workspace = Path(other_item.code_workspace_path).resolve()
        if same_directory(other_workspace, checkout):
            raise ToolError(
                f"Workspace {checkout} is shared with #{other_item.exploration_id}; "
                "cannot overwrite a reused parent checkout when switching primary parent."
            )
        if inside_directory(checkout, other_workspace) or inside_directory(
            other_workspace, checkout
        ):
            if not other_item.parent_exploration_ids and inside_directory(
                workspaces_root, other_workspace
            ):
                continue
            raise ToolError(
                f"Workspace {checkout} overlaps #{other_item.exploration_id}; "
                "cannot overwrite an overlapping checkout when switching primary parent."
            )
    return checkout


def compute_switched_parent_ids(
    pool: ExplorationPool,
    *,
    existing_parents: Sequence[str],
    new_primary_id: str,
    items_by_id: Mapping[str, ExplorationItem],
    settled_trunk_ids: Collection[str],
    required_parent_id: str | None = None,
) -> list[str]:
    """Build the reordered parent list placing `new_primary_id` first while preserving continuation lineage.

    For single-parent nodes whose sole parent is an assigned non-mature continuation parent (or a
    legacy un-tagged retired non-trunk continuation parent), retains that parent as a secondary
    parent unless subsumed by `new_primary_id`'s ancestors so continuation invariants cannot be
    bypassed. For other single-parent nodes, replaces the sole parent cleanly; for multi-parent
    nodes, retains all non-subsumed secondary parents.
    """
    dedup_existing = list(dict.fromkeys(existing_parents))
    if len(dedup_existing) <= 1:
        if len(dedup_existing) == 1 and dedup_existing[0] != new_primary_id:
            sole_parent_id = dedup_existing[0]
            sole_parent = items_by_id.get(sole_parent_id)
            is_required_continuation = (
                required_parent_id == sole_parent_id
                and sole_parent is not None
                and sole_parent.status != "mature"
            ) or (
                required_parent_id is None
                and sole_parent is not None
                and sole_parent.status == "retired"
                and sole_parent_id not in settled_trunk_ids
            )
            if is_required_continuation and sole_parent_id not in pool.ancestor_ids(new_primary_id):
                return [new_primary_id, sole_parent_id]
        return [new_primary_id]

    other_parents = [parent_id for parent_id in dedup_existing if parent_id != new_primary_id]
    subsumed_ancestors = pool.ancestor_ids(new_primary_id)
    for parent_id in other_parents:
        with suppress(FileNotFoundError, KeyError):
            subsumed_ancestors |= pool.ancestor_ids(parent_id)
    return [
        new_primary_id,
        *(parent_id for parent_id in other_parents if parent_id not in subsumed_ancestors),
    ]


def find_unmerged_component_leaders(
    exploration_pool: ExplorationPool,
) -> list[dict[str, object]]:
    """Return `mature` per-metric leaders not yet combined into the primary `valid` leader trunk."""
    catalog = exploration_pool.comparison_catalog()
    if not catalog:
        return []
    items = exploration_pool.list()
    items_by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    raw_primary = str(catalog[0].get("best_source") or "").lstrip("#").strip()
    primary_id = raw_primary if raw_primary in items_by_id else BASELINE_ID
    primary_covered = (
        {primary_id, *exploration_pool.ancestor_ids(primary_id)}
        if primary_id in items_by_id and primary_id != BASELINE_ID
        else {BASELINE_ID}
    )

    leaders_by_id: dict[str, dict[str, object]] = {}
    for row in catalog:
        for source_key, value_key, gain_key, measurement_status in (
            ("best_source", "best_value", "best_vs_baseline", "valid"),
            (
                "best_reference_source",
                "best_reference_value",
                "best_reference_vs_baseline",
                "reference",
            ),
        ):
            raw_source = str(row.get(source_key) or "").lstrip("#").strip()
            if not raw_source or raw_source == BASELINE_ID or raw_source in primary_covered:
                continue
            candidate_item = items_by_id.get(raw_source)
            if candidate_item is None or candidate_item.status != "mature":
                continue
            entry = leaders_by_id.setdefault(
                raw_source,
                {
                    "exploration_id": raw_source,
                    "name": candidate_item.name,
                    "leading_metrics": [],
                },
            )
            metric_list = entry["leading_metrics"]
            if isinstance(metric_list, list):
                metric_list.append(
                    {
                        "condition": row.get("condition"),
                        "metric": row.get("metric"),
                        "status": measurement_status,
                        "value": row.get(value_key),
                        "vs_baseline": row.get(gain_key),
                    }
                )

    candidate_ids = set(leaders_by_id)
    if primary_id != BASELINE_ID and items_by_id[primary_id].status == "mature":
        candidate_ids.add(primary_id)
    has_reference_only_leader = len(leaders_by_id) == 1 and any(
        isinstance(metric_entry, dict) and metric_entry.get("status") == "reference"
        for row in leaders_by_id.values()
        if isinstance(row_metrics := row.get("leading_metrics"), list)
        for metric_entry in row_metrics
    )
    if len(candidate_ids) < 2 and not has_reference_only_leader:
        return []

    for active_item in items:
        if active_item.status in ACTIVE_EXPLORATION_STATUSES:
            active_ancestors = {
                *active_item.parent_exploration_ids,
                *(
                    exploration_pool.ancestor_ids(active_item.exploration_id)
                    if active_item.exploration_id
                    else ()
                ),
            }
            if candidate_ids.issubset(active_ancestors):
                return []

    if (
        primary_id != BASELINE_ID
        and primary_id not in leaders_by_id
        and items_by_id[primary_id].status == "mature"
        and leaders_by_id
    ):
        primary_item = items_by_id[primary_id]
        return [
            {
                "exploration_id": primary_id,
                "name": primary_item.name,
                "leading_metrics": [
                    {
                        "condition": catalog[0].get("condition"),
                        "metric": catalog[0].get("metric"),
                        "status": "valid",
                        "value": catalog[0].get("best_value"),
                        "vs_baseline": catalog[0].get("best_vs_baseline"),
                    }
                ],
            },
            *leaders_by_id.values(),
        ]
    return list(leaders_by_id.values())


# ------------------------------------------------------------------
# Trunk and screen-verified lookahead lineage helpers
# ------------------------------------------------------------------


def settled_trunk_exploration_ids(
    pool: ExplorationPool,
    items_by_id: Mapping[str, ExplorationItem],
) -> set[str]:
    """Return baseline `#0`, `mature` nodes, and preserved retired frontier leaders."""
    leader_ids = frontier_leader_exploration_ids(pool)
    return {
        exploration_id
        for exploration_id, existing_item in items_by_id.items()
        if exploration_id == BASELINE_ID
        or existing_item.status == "mature"
        or (existing_item.status == "retired" and exploration_id in leader_ids)
    }


def is_screen_verified_lookahead(
    item_id: str,
    items_by_id: Mapping[str, ExplorationItem],
    settled_trunk_ids: frozenset[str] | set[str],
    *,
    visiting: frozenset[str] = frozenset(),
) -> bool:
    """Return True when `item_id` is an active screen-measured branch rooted on `settled_trunk_ids`."""
    if item_id in settled_trunk_ids:
        return True
    if item_id in visiting:
        return False
    candidate = items_by_id.get(item_id)
    if (
        candidate is None
        or candidate.status not in ACTIVE_EXPLORATION_STATUSES
        or not is_populated_checkout_directory(candidate.code_workspace_path)
        or not candidate.prior_stage_evaluations
        or not candidate.parent_exploration_ids
    ):
        return False
    latest_stage = candidate.prior_stage_evaluations[-1]
    if not any(
        measurement.status != "failed" and measurement.value is not None
        for measurement in latest_stage.measurements
    ):
        return False
    next_visiting = visiting | {item_id}
    return all(
        is_screen_verified_lookahead(
            parent_id,
            items_by_id,
            settled_trunk_ids,
            visiting=next_visiting,
        )
        for parent_id in candidate.parent_exploration_ids
    )
