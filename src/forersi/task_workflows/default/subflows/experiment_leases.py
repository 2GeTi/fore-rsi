# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared resource-pool lease exclusivity, warm lineage state, and pending queue snapshots."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID, comparison_key, relative_improvement_percent
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.trajectory_digest import summarize_explorer_model_yield

from ..agents.experimenter import ExperimenterAgent
from ..workspaces import frontier_leader_exploration_ids
from .experiment_tracking import UnitWarmState

if TYPE_CHECKING:
    from .experiment_subflow import ExperimentSubflow

__all__ = [
    "WARM_REUSE_WINDOW_SECONDS",
    "cleanup_blocked_units",
    "clear_member_deferrals",
    "describe_member_runs",
    "describe_member_warm_state",
    "describe_peer_runs",
    "describe_warm_units",
    "detach_member_warm_ownership",
    "detect_measurement_anomalies",
    "free_units",
    "free_units_excluding",
    "interrupted_item_units",
    "member_leased_units",
    "member_warm_affinity",
    "ordered_waiting_ids",
    "queued_experiment_summaries",
    "record_unit_warm_state",
    "resolve_queue_blocker",
    "resource_assignments",
    "retired_non_leader_ancestors",
    "reusable_member_units",
    "time_weighted_unit_utilization",
    "unblock_satisfied_deferrals",
    "unit_warm_level",
    "validate_lease_units",
    "watchdog_snapshot",
]

WARM_REUSE_WINDOW_SECONDS = 900.0


# ------------------------------------------------------------------
# Queue arrival order (`#0` / resumed head) and warm lineage state
# ------------------------------------------------------------------


def ordered_waiting_ids(
    subflow: ExperimentSubflow,
    *,
    now: float | None = None,
) -> tuple[str, ...]:
    """Return unassigned queued IDs with mandatory `#0`/resumed items first and candidates in arrival order."""
    stamp = monotonic() if now is None else now
    head: list[str] = []
    candidates: list[str] = []
    for item_id, entry in subflow.entries.items():
        if not entry.is_team_waiting or entry.retry_not_before > stamp:
            continue
        if item_id == BASELINE_ID or entry.resume_pin is not None:
            head.append(item_id)
        else:
            candidates.append(item_id)
    return (*head, *candidates)


def unit_warm_level(
    subflow: ExperimentSubflow,
    item: ExplorationItem,
    unit: str,
    free_set: set[str],
    now: float,
) -> int:
    """Return lineage warm-reuse level (`0..3`) between `item` and physical `unit`."""
    warm = subflow.unit_warm_states.get(unit)
    if warm is None or unit not in subflow.resource_units:
        return 0
    if unit in free_set and (now - warm.updated_at) > WARM_REUSE_WINDOW_SECONDS:
        return 0
    if item.exploration_id is not None and item.exploration_id == warm.last_item_id:
        return 3
    if (
        warm.last_item_id is not None
        and warm.last_item_id != BASELINE_ID
        and warm.last_item_id in item.parent_exploration_ids
    ):
        return 2
    shared_parents = (frozenset(item.parent_exploration_ids) - {BASELINE_ID}) & (
        warm.lineage_ids - {BASELINE_ID}
    )
    return 1 if shared_parents else 0


def member_warm_affinity(
    subflow: ExperimentSubflow,
    item: ExplorationItem,
    member: ExperimenterAgent,
    free_pool: Collection[str],
    now: float,
) -> int:
    """Score how strongly `member` owns a currently accessible warm unit matching `item`."""
    free_set = set(free_pool)
    accessible = free_set | set(member_leased_units(subflow, member))
    best = 0
    for unit in accessible:
        warm = subflow.unit_warm_states.get(unit)
        if warm is None or warm.owner is not member:
            continue
        best = max(best, unit_warm_level(subflow, item, unit, free_set, now))
    return best


def record_unit_warm_state(
    subflow: ExperimentSubflow,
    units: Collection[str],
    *,
    owner: ExperimenterAgent,
    item_id: str,
    parent_ids: Sequence[str],
    note: str,
    now: float | None = None,
) -> None:
    """Stamp `UnitWarmState` onto `units` for `item_id` and its `parent_ids`."""
    stamp = monotonic() if now is None else now
    lineage = frozenset({item_id, *parent_ids})
    for unit in units:
        subflow.unit_warm_states[unit] = UnitWarmState(
            owner=owner,
            last_item_id=item_id,
            lineage_ids=lineage,
            note=note,
            updated_at=stamp,
        )


def detach_member_warm_ownership(subflow: ExperimentSubflow, member: ExperimenterAgent) -> None:
    """Clear `owner` references to a retired/failed `member` while keeping unit cache warmth."""
    for warm in subflow.unit_warm_states.values():
        if warm.owner is member:
            warm.owner = None


def describe_warm_units(subflow: ExperimentSubflow) -> list[dict[str, object]] | None:
    """Return fresh warm lineage snapshots across all shared resource units, or `None`."""
    now = monotonic()
    free_set = set(free_units(subflow))
    snapshots: list[dict[str, object]] = []
    for unit, warm in subflow.unit_warm_states.items():
        if unit not in subflow.resource_units:
            continue
        age = now - warm.updated_at
        if unit in free_set and age > WARM_REUSE_WINDOW_SECONDS:
            continue
        snapshots.append({
            "unit": unit,
            "is_free": unit in free_set,
            "last_owner": warm.owner.get_full_name() if warm.owner is not None else None,
            "last_exploration_id": warm.last_item_id,
            "age_seconds": int(max(0.0, age)),
            "note": warm.note,
        })
    return snapshots or None


def describe_member_warm_state(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
) -> list[dict[str, object]] | None:
    """Return fresh per-unit warm lineage snapshots last touched by `member`, or `None`."""
    now = monotonic()
    leased_by_member = set(member_leased_units(subflow, member))
    snapshots: list[dict[str, object]] = []
    for unit, warm in subflow.unit_warm_states.items():
        if warm.owner is not member or unit not in subflow.resource_units:
            continue
        age = now - warm.updated_at
        if unit not in leased_by_member and age > WARM_REUSE_WINDOW_SECONDS:
            continue
        snapshots.append({
            "unit": unit,
            "last_exploration_id": warm.last_item_id,
            "age_seconds": int(max(0.0, age)),
            "note": warm.note,
        })
    return snapshots or None


# ------------------------------------------------------------------
# Shared resource-pool exclusivity and lease validation
# ------------------------------------------------------------------


def free_units(subflow: ExperimentSubflow) -> tuple[str, ...]:
    """Return configured resource unit IDs not currently leased or reserved by an interrupted run."""
    return free_units_excluding(subflow, None)


def free_units_excluding(
    subflow: ExperimentSubflow,
    exclude_item_id: str | None,
) -> tuple[str, ...]:
    """Return configured unit IDs free when ignoring `exclude_item_id`'s own lease/resume pin."""
    claimed = {
        unit
        for item_id, entry in subflow.entries.items()
        if item_id != exclude_item_id
        for unit in entry.claimed_units(subflow.resource_units)
    }
    return tuple(unit for unit in subflow.resource_units if unit not in claimed)


def member_leased_units(subflow: ExperimentSubflow, member: ExperimenterAgent) -> tuple[str, ...]:
    """Return valid unit IDs currently leased across all active assignments owned by `member`."""
    units = [
        unit
        for entry in subflow.entries.values()
        if entry.is_active_assignment and entry.owner is member
        for unit in entry.leased_units
    ]
    return tuple(unit for unit in dict.fromkeys(units) if unit in subflow.resource_units)


def reusable_member_units(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
) -> tuple[str, ...]:
    """Return valid unit IDs leased by `member`'s active runs and free of cleanup holds."""
    blocked = cleanup_blocked_units(subflow)
    return tuple(unit for unit in member_leased_units(subflow, member) if unit not in blocked)


def cleanup_blocked_units(subflow: ExperimentSubflow) -> set[str]:
    """Return valid unit IDs locked by unconfirmed `cleanup_pending` holds."""
    return {
        unit
        for entry in subflow.entries.values()
        if entry.mode == "team" and entry.phase == "cleanup_pending"
        for unit in entry.leased_units
        if unit in subflow.resource_units
    }


def cleanup_unit_blocker(subflow: ExperimentSubflow, unit: str) -> str | None:
    """Return the `cleanup_pending` item ID locking `unit`, or `None`."""
    for item_id, entry in subflow.entries.items():
        if entry.mode == "team" and entry.phase == "cleanup_pending" and unit in entry.leased_units:
            return item_id
    return None


def interrupted_unit_blocker(
    subflow: ExperimentSubflow,
    unit: str,
    requester: ExperimenterAgent,
    target_id: str,
) -> str | None:
    """Return the resumed queued item ID reserving `unit` for another member/item, or `None`."""
    identities = {requester.get_full_name(), requester.agent_name}
    for item_id, entry in subflow.entries.items():
        if (
            item_id == target_id
            or not entry.is_team_waiting
            or entry.resume_pin is None
        ):
            continue
        if unit in entry.resume_pin.units and entry.resume_pin.owner not in identities:
            return item_id
    return None


def other_member_leasing_unit(
    subflow: ExperimentSubflow,
    unit: str,
    requester: ExperimenterAgent,
) -> ExperimenterAgent | None:
    """Return another active `ExperimenterAgent` currently leasing `unit`, or `None`."""
    for entry in subflow.entries.values():
        if (
            entry.is_active_assignment
            and entry.owner is not None
            and entry.owner is not requester
            and unit in entry.leased_units
        ):
            return entry.owner
    return None


def interrupted_item_units(
    subflow: ExperimentSubflow,
    item_id: str,
    member: ExperimenterAgent,
) -> tuple[str, ...]:
    """Return valid, unblocked resume-pinned units for `item_id` when resumed by `member`."""
    entry = subflow.entries.get(item_id)
    if entry is None or entry.resume_pin is None or not entry.resume_pin.units:
        return ()
    blocked = cleanup_blocked_units(subflow)
    return tuple(
        unit
        for unit in dict.fromkeys(entry.resume_pin.units)
        if unit in subflow.resource_units
        and unit not in blocked
        and other_member_leasing_unit(subflow, unit, member) is None
        and interrupted_unit_blocker(subflow, unit, member, item_id) is None
    )


def validate_lease_units(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    target_id: str,
    resource_ids: list[str],
    *,
    allow_new_free_units: bool,
) -> tuple[str, ...]:
    """Validate `resource_ids` for `target_id` on `member` against shared-pool exclusivity."""
    requested = tuple(dict.fromkeys(resource_ids))
    if not requested:
        raise ValueError(
            "resource_ids cannot be empty for an active experiment. "
            "Call track_experiment(..., state='waiting_for_capacity') to defer an unstarted item."
        )
    target_entry = subflow.entries.get(target_id)
    target_leased = target_entry.leased_units if target_entry is not None else ()
    allowed_existing = set(target_leased) | set(reusable_member_units(subflow, member))
    for unit in requested:
        if unit not in subflow.resource_units:
            raise ValueError(
                f"Unknown resource {unit!r}. Choose from {', '.join(subflow.resource_units)}."
            )
        if (
            unit not in target_leased
            and (blocker_item := cleanup_unit_blocker(subflow, unit)) is not None
        ):
            raise ValueError(
                f"{unit} is held by unsettled experiment #{blocker_item} awaiting cleanup confirmation "
                f"(verify host cleanup and call confirm_experiment_cleanup first)."
            )
        if (
            interrupted_item := interrupted_unit_blocker(subflow, unit, member, target_id)
        ) is not None:
            raise ValueError(
                f"{unit} is reserved for interrupted experiment #{interrupted_item} until inspected."
            )
        if (other_owner := other_member_leasing_unit(subflow, unit, member)) is not None:
            raise ValueError(
                f"{unit} is currently leased by {other_owner.get_full_name()}. "
                f"Free shared-pool units: {list(free_units(subflow)) or 'none'}."
            )
        if not allow_new_free_units and allowed_existing and unit not in allowed_existing:
            raise ValueError(
                f"Cannot expand lease to {unit!r} during a settle-only retry turn; "
                f"keep within {sorted(allowed_existing)}."
            )
    return requested


def unblock_satisfied_deferrals(
    subflow: ExperimentSubflow,
    *,
    released_owner: ExperimenterAgent | None = None,
    exclude_item_id: str | None = None,
) -> None:
    """Wake `waiting_for_capacity` items whose `required_units` now fit in `free_units`."""
    if released_owner is not None:
        clear_member_deferrals(subflow, released_owner)
    free_count = len(free_units(subflow))
    if free_count <= 0:
        return
    total_units = max(1, len(subflow.resource_units))
    for item_id, entry in subflow.entries.items():
        if item_id == exclude_item_id or not entry.deferred_by:
            continue
        raw_need = max(1, subflow.exploration_pool.get(item_id).required_units)
        needed = 1 if raw_need > total_units else raw_need
        if free_count >= needed:
            entry.deferred_by.clear()
            entry.retry_not_before = 0.0


def clear_member_deferrals(subflow: ExperimentSubflow, member: ExperimenterAgent) -> None:
    """Clear `waiting_for_capacity` deferrals recorded by `member` after capacity frees up."""
    for entry in subflow.entries.values():
        entry.deferred_by.discard(member)


def resource_assignments(subflow: ExperimentSubflow) -> dict[str, tuple[str, ...]]:
    """Return `{owner_or_hold: leased_unit_ids}` across resident members and cleanup holds."""
    assignments: dict[str, tuple[str, ...]] = {
        member.get_full_name(): member_leased_units(subflow, member)
        for member in subflow.members
    }
    for item_id in sorted(
        eid
        for eid, entry in subflow.entries.items()
        if entry.mode == "team" and entry.phase == "cleanup_pending"
    ):
        units = subflow.entries[item_id].claimed_units(subflow.resource_units)
        if units:
            assignments[f"cleanup-pending #{item_id}"] = units
    return assignments


def resolve_queue_blocker(subflow: ExperimentSubflow) -> str | None:
    """Return an operator-visible blocker banner when queued items are stalled on cleanup holds."""
    waiting = subflow.unassigned_waiting_ids
    has_external = any(e.mode == "external" for e in subflow.entries.values())
    has_active = any(e.is_active_assignment for e in subflow.entries.values())
    if (
        not waiting
        or not subflow.can_start_measurements
        or has_external
        or subflow.busy_members
        or has_active
        or not subflow.members
    ):
        return None
    live_members = [
        member
        for member in subflow.members
        if member.state not in (AgentState.RETIRED, AgentState.FAILED)
    ]
    if not live_members:
        return "All Experimenter agents failed; run `forersi resume` or revise the task to recover."
    cleanup_ids = sorted(
        eid
        for eid, entry in subflow.entries.items()
        if entry.mode == "team" and entry.phase == "cleanup_pending"
    )
    if cleanup_ids:
        hold_list = ", ".join(f"#{cid}" for cid in cleanup_ids)
        return (
            f"Item {waiting[0]} is waiting for resources held by unconfirmed cleanup ({hold_list}). "
            "Verify host cleanup and call confirm_experiment_cleanup."
        )
    return None


# ------------------------------------------------------------------
# Pure read-only run, peer, queue, and Watchdog snapshots
# ------------------------------------------------------------------


def describe_member_runs(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
    *,
    exclude_id: str | None = None,
) -> list[dict[str, object]]:
    """Build read-only snapshots of `member`'s active background runs for prompts and `list_experiments`."""
    now = monotonic()
    entries: list[dict[str, object]] = []
    for item_id, entry in subflow.entries.items():
        if (
            item_id == exclude_id
            or entry.phase != "running"
            or entry.owner is not member
            or entry.running is None
        ):
            continue
        run = entry.running
        item = subflow.exploration_pool.get(item_id)
        artifacts_dir: Path = (
            subflow.exploration_pool.item_directory(item_id, item.name) / "artifacts"
        ).resolve()
        entries.append({
            "exploration_id": item_id,
            "name": item.name,
            "estimated_seconds": item.estimated_seconds,
            "elapsed_seconds": int(max(0.0, now - run.started_at)),
            "pid": run.pid,
            "pid_running": run.is_pid_alive(),
            "wake_reason": run.wake_reason,
            "seconds_until_check": int(max(0.0, run.next_check_at - now)),
            "units": list(entry.leased_units),
            "experiment_commands": list(item.experiment_commands),
            "note": run.note,
            "code_workspace_path": item.code_workspace_path,
            "artifacts_directory": str(artifacts_dir),
            "exploration_record_path": str(
                subflow.exploration_pool.exploration_record_path(item_id, name=item.name)
            ),
            "report_path": str(
                subflow.exploration_pool.item_file(
                    item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
                )
            ),
            "report_markdown_path": str(
                subflow.exploration_pool.item_file(
                    item_id, EXPERIMENT_REPORT_MARKDOWN_FILENAME, name=item.name
                )
            ),
        })
    return entries


def describe_peer_runs(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent,
) -> list[dict[str, object]]:
    """Build read-only placement snapshots of peer Experimenters' active or launching runs."""
    now = monotonic()
    entries: list[dict[str, object]] = []
    for item_id, entry in subflow.entries.items():
        if not entry.is_active_assignment or entry.owner is None or entry.owner is member:
            continue
        item = subflow.exploration_pool.get(item_id)
        if entry.phase == "running" and entry.running is not None:
            started = entry.running.started_at
            note = entry.running.note
        else:
            started = entry.started_at if entry.started_at is not None else now
            note = (
                f"launching: {entry.launch_note}"
                if entry.launch_note
                else "launching in parallel turn"
            )
        entries.append({
            "owner": entry.owner.get_full_name(),
            "exploration_id": item_id,
            "name": item.name,
            "state": entry.phase,
            "units": list(entry.leased_units),
            "elapsed_seconds": int(max(0.0, now - started)),
            "estimated_seconds": item.estimated_seconds,
            "note": note,
        })
    return entries


def queued_experiment_summaries(
    subflow: ExperimentSubflow,
    member: ExperimenterAgent | None = None,
    *,
    exclude_id: str | None = None,
) -> list[dict[str, object]]:
    """Return candidate menu metadata for unassigned queued items in arrival order."""
    entries: list[dict[str, object]] = []
    now = monotonic()
    free_set = set(free_units(subflow))
    ordered = ordered_waiting_ids(subflow, now=now)
    items_by_id: dict[str, ExplorationItem] = {}
    leader_ids: set[str] = set()
    if ordered:
        items_by_id = {
            it.exploration_id: it
            for it in subflow.exploration_pool.list()
            if it.exploration_id is not None
        }
        leader_ids = frontier_leader_exploration_ids(subflow.exploration_pool)
    for item_id in ordered:
        if item_id == exclude_id:
            continue
        entry = subflow.entries[item_id]
        item = items_by_id.get(item_id) or subflow.exploration_pool.get(item_id)
        warm_matches = [
            {
                "unit": unit,
                "warm_level": lvl,
                "last_exploration_id": (
                    st.last_item_id if (st := subflow.unit_warm_states.get(unit)) is not None else None
                ),
            }
            for unit in free_set
            if (lvl := unit_warm_level(subflow, item, unit, free_set, now)) >= 1
        ]
        warm_matches.sort(key=lambda w: (-int(w["warm_level"]), str(w["unit"])))  # type: ignore[arg-type]
        row: dict[str, object] = {
            "exploration_id": item_id,
            "name": item.name,
            "description": item.description,
            "parents": list(item.parent_exploration_ids),
            "required_units": item.required_units,
            "prior_stages": len(item.prior_stage_durations),
            "code_workspace_path": item.code_workspace_path,
            "exploration_record_path": str(
                subflow.exploration_pool.exploration_record_path(item_id, name=item.name)
            ),
        }
        retired_ancestors = retired_non_leader_ancestors(
            subflow.exploration_pool,
            item_id,
            items_by_id=items_by_id,
            leader_ids=leader_ids,
        )
        if retired_ancestors:
            row["retired_ancestors"] = retired_ancestors
        if item.prior_stage_durations:
            row["prior_stage_durations"] = list(item.prior_stage_durations)
        if item.target_metrics:
            row["target_metrics"] = [
                t.model_dump(exclude_none=True) for t in item.target_metrics
            ]
        if entry.hint.priority == "high":
            row["requested_direction"] = True
        if entry.hint.evaluation_mode is not None:
            row["evaluation_mode"] = entry.hint.evaluation_mode
        if item.estimated_seconds is not None:
            row["estimated_seconds"] = item.estimated_seconds
        if warm_matches:
            row["warm_free_units"] = warm_matches
        if item.experiment_spec:
            row["spec_preview"] = " ".join(item.experiment_spec.split())[:180]
        if entry.deferred_by:
            row["coalescing_capacity"] = True
        if member is not None:
            row["deferred_on_you"] = member in entry.deferred_by
        entries.append(row)
    return entries


def retired_non_leader_ancestors(
    pool: ExplorationPool,
    item_id: str,
    *,
    items_by_id: dict[str, ExplorationItem],
    leader_ids: set[str],
) -> list[str]:
    """Return sorted `retired`/`rejected` ancestor IDs of `item_id` excluding `#0` and metric leaders."""
    return sorted(
        anc_id
        for anc_id in pool.ancestor_ids(item_id)
        if anc_id != BASELINE_ID
        and anc_id not in leader_ids
        and (anc := items_by_id.get(anc_id)) is not None
        and anc.status in ("retired", "rejected")
    )


def time_weighted_unit_utilization(
    subflow: ExperimentSubflow,
    *,
    items: Sequence[ExplorationItem] | None = None,
    now: float | None = None,
) -> tuple[int, int, float | None]:
    """Compute `(settled_unit_seconds, total_unit_seconds_with_in_flight, utilization_ratio)`.

    Counts both completed `total_experiment_seconds * required_units` and elapsed unit-seconds on
    currently `running` or `cleanup_pending` leases so long multi-GPU runs never look idle while
    still in flight.
    """
    resolved_now = monotonic() if now is None else now
    in_flight_unit_seconds = 0.0
    for entry in subflow.entries.values():
        if entry.started_at is not None and entry.phase in ("running", "cleanup_pending"):
            held = len(entry.claimed_units(subflow.resource_units))
            in_flight_unit_seconds += max(0.0, resolved_now - entry.started_at) * max(1, held)
    resolved_items = items if items is not None else subflow.exploration_pool.list()
    settled_unit_seconds = sum(
        it.total_experiment_seconds() * max(1, it.required_units)
        for it in resolved_items
        if it.total_experiment_seconds() > 0
    )
    total_unit_seconds = settled_unit_seconds + round(in_flight_unit_seconds)
    total_units = max(1, len(subflow.resource_units))
    elapsed = max(0.0, subflow.workflow.task.elapsed_seconds)
    ratio = (
        min(1.0, total_unit_seconds / (elapsed * total_units))
        if elapsed >= 60.0
        else None
    )
    return settled_unit_seconds, total_unit_seconds, ratio


def watchdog_snapshot(subflow: ExperimentSubflow) -> dict[str, object]:
    """Return running-experiment durations, leases, multi-unit utilization, and ruler anomalies."""
    now = monotonic()
    running = []
    for item_id, entry in subflow.entries.items():
        if entry.phase != "running" or entry.running is None or entry.owner is None:
            continue
        run = entry.running
        item = subflow.exploration_pool.get(item_id)
        running.append({
            "exploration_id": item_id,
            "name": item.name,
            "owner": entry.owner.get_full_name(),
            "estimated_seconds": item.estimated_seconds,
            "units": list(entry.leased_units),
            "elapsed_seconds": int(max(0.0, now - run.started_at)),
            "wake_reason": run.wake_reason,
            "note": run.note,
        })

    items = subflow.exploration_pool.list()
    total_units = max(1, len(subflow.resource_units))
    elapsed = max(0.0, subflow.workflow.task.elapsed_seconds)
    exp_durations: list[int] = []
    explore_durations: list[int] = []
    for item in items:
        exp_secs = item.total_experiment_seconds()
        if exp_secs > 0:
            exp_durations.append(exp_secs)
        if item.exploration_id != BASELINE_ID and item.status in ("mature", "retired"):
            node_secs = item.node_duration_seconds(elapsed if elapsed > 0 else None)
            if node_secs is not None and node_secs > exp_secs:
                explore_durations.append(node_secs - exp_secs)

    _, total_unit_seconds, raw_ratio = time_weighted_unit_utilization(
        subflow, items=items, now=now
    )
    unit_utilization = round(raw_ratio, 3) if raw_ratio is not None else None
    anomalies = [msg for _, msg in detect_measurement_anomalies(subflow.exploration_pool)]
    cached_usage = getattr(subflow.workflow, "cached_usage_summary", None)
    model_yield = summarize_explorer_model_yield(
        items,
        leader_ids=frontier_leader_exploration_ids(
            subflow.exploration_pool,
            include_reference=False,
        ),
        by_node=cached_usage.by_node if cached_usage is not None else None,
    )
    return {
        "free_resources": list(free_units(subflow)),
        "active_leases": resource_assignments(subflow),
        "running_experiments": running,
        "queued_experiments": queued_experiment_summaries(subflow),
        "explorer_model_yield": model_yield,
        "hardware_utilization": {
            "total_units": total_units,
            "active_leased_units": sum(len(units) for units in resource_assignments(subflow).values()),
            "unit_seconds_total": total_unit_seconds,
            "time_weighted_unit_utilization": unit_utilization,
            "avg_experiment_seconds": (
                round(sum(exp_durations) / len(exp_durations)) if exp_durations else None
            ),
            "avg_explore_seconds": (
                round(sum(explore_durations) / len(explore_durations))
                if explore_durations
                else None
            ),
        },
        "measurement_anomalies": anomalies,
    }


def detect_measurement_anomalies(pool: ExplorationPool) -> list[tuple[str, str]]:
    """Detect deterministic ruler cliffs, metric collisions, split signals, and multi-round churn."""
    items = pool.list()
    baseline = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_metrics: dict[tuple[str, str, str, str], ExperimentMetricResult] = {}
    if baseline is not None:
        for row in baseline.measurements:
            if row.status in ("valid", "reference") and row.value is not None:
                base_metrics[comparison_key(row)] = row

    anomalies: list[tuple[str, str]] = []
    by_metric: dict[tuple[str, str, str, str], list[tuple[str, float, float | None]]] = {}

    for item in items:
        cid = item.exploration_id
        if cid is None or cid == BASELINE_ID:
            continue
        by_cond_gains: dict[str, tuple[list[str], list[str]]] = {}
        for row in item.measurements:
            if row.status not in ("valid", "reference") or row.value is None:
                continue
            key = comparison_key(row)
            base_row = base_metrics.get(key)
            gain = (
                relative_improvement_percent(row, base_row.value)
                if (base_row is not None and base_row.value is not None)
                else None
            )
            by_metric.setdefault(key, []).append((cid, float(row.value), gain))
            if gain is not None:
                improved, regressed = by_cond_gains.setdefault(row.condition, ([], []))
                if gain >= 3.0:
                    improved.append(f"{row.metric} ({gain:+.1f}%)")
                elif gain <= -15.0:
                    regressed.append(f"{row.metric} ({gain:+.1f}%)")

        for condition, (improved, regressed) in by_cond_gains.items():
            if improved and regressed:
                anom_key = f"split:{cid}:{condition}"
                anom_msg = (
                    f"Split-signal divergence on #{cid} ({condition}): improved "
                    f"{', '.join(improved[:2])} vs #0 while {', '.join(regressed[:2])} "
                    "dropped sharply; inspect raw per-sample artifacts for evaluation-window "
                    "truncation/early-stop cliffs or peel off the winning sub-mechanism in-node."
                )
                anomalies.append((anom_key, anom_msg))

        prior_retries = pool.archived_attempt_count(cid, name=item.name)
        rounds = len(item.prior_stage_durations) + prior_retries
        if rounds >= 3 and item.status != "mature":
            has_valid = any(m.status == "valid" for m in item.measurements)
            if not has_valid:
                anom_key = f"churn:{cid}:{rounds}"
                anom_msg = (
                    f"Multi-round churn on #{cid} ({item.name}, {rounds} stages/retries with "
                    "zero valid benchmark completion); audit whether multiple coupled "
                    "subsystems or missing <60s real-asset stress checks are blocking progress."
                )
                anomalies.append((anom_key, anom_msg))

    for key, observations in by_metric.items():
        if len(observations) < 2:
            continue
        condition, metric, unit, _ = key
        regressed_obs = [
            (cid, val, gain)
            for cid, val, gain in observations
            if gain is not None
            and gain <= -5.0
            and abs(val) not in (0.0, 1.0, 100.0)
        ]
        if len(regressed_obs) < 2:
            continue
        regressed_obs.sort(key=lambda t: t[1])
        cluster: list[tuple[str, float, float]] = [regressed_obs[0]]  # type: ignore[list-item]
        for cid, val, gain in regressed_obs[1:]:
            anchor_val = cluster[0][1]
            denom = max(abs(anchor_val), abs(val), 1e-9)
            if abs(val - anchor_val) / denom <= 0.0005:
                cluster.append((cid, val, float(gain)))  # type: ignore[arg-type]
            else:
                if len(cluster) >= 2:
                    break
                cluster = [(cid, val, float(gain))]  # type: ignore[list-item]
        if len(cluster) >= 2:
            cids = [c[0] for c in cluster]
            rep_val, rep_gain = cluster[0][1], cluster[0][2]
            anom_key = f"collision:{condition}:{metric}:{round(rep_val, 3)}:{','.join(sorted(cids))}"
            anom_msg = (
                f"Suspicious cross-node metric collision on {condition} · {metric}: distinct "
                f"nodes {', '.join('#' + c for c in cids)} landed on nearly identical regressed "
                f"value ~{rep_val:.6g} {unit} ({rep_gain:+.1f}% vs #0); audit evaluation "
                "wrapper scripts and raw per-sample artifacts for timeout/grace-cliff "
                "truncation or cold-JIT contamination."
            )
            anomalies.append((anom_key, anom_msg))
    return anomalies
