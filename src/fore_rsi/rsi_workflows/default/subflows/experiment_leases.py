# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared resource-pool lease exclusivity, warm lineage affinity, and dispatch ordering."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import AgentState
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem

from ..agents.experimenter import ExperimenterAgent
from .experiment_tracking import ExperimentEntry, UnitWarmState

if TYPE_CHECKING:
    from .experiment_subflow import ExperimentSubflow

__all__ = [
    "MAX_FAST_LANE_BYPASSES",
    "WARM_REUSE_WINDOW_SECONDS",
    "cleanup_blocked_units",
    "clear_member_deferrals",
    "describe_member_runs",
    "describe_member_warm_state",
    "describe_peer_runs",
    "detach_member_warm_ownership",
    "free_units",
    "free_units_excluding",
    "interrupted_item_units",
    "item_dispatch_key",
    "member_leased_units",
    "member_warm_affinity",
    "ordered_waiting_ids",
    "queued_experiment_summaries",
    "record_fast_lane_dispatch",
    "record_unit_warm_state",
    "resolve_queue_blocker",
    "resource_assignments",
    "reusable_member_units",
    "unblock_satisfied_deferrals",
    "unit_warm_level",
    "validate_lease_units",
    "watchdog_snapshot",
]

MAX_FAST_LANE_BYPASSES = 3
WARM_REUSE_WINDOW_SECONDS = 900.0


# ------------------------------------------------------------------
# Deterministic dispatch ordering and warm lineage affinity
# ------------------------------------------------------------------


def ordered_waiting_ids(
    subflow: ExperimentSubflow,
    *,
    active_warm_members: Sequence[ExperimenterAgent] = (),
    free_pool: Collection[str] = (),
    now: float | None = None,
) -> tuple[str, ...]:
    """Order unassigned queued IDs by `#0`/resumed head, dispatch tuple, and FIFO arrival."""
    stamp = monotonic() if now is None else now
    head: list[str] = []
    candidates: list[tuple[tuple[int, int, int, int, int, int], int, str]] = []
    for queue_index, (item_id, entry) in enumerate(subflow.entries.items()):
        if not entry.is_team_waiting:
            continue
        if item_id == BASELINE_ID or entry.resume_pin is not None:
            head.append(item_id)
            continue
        item = subflow.exploration_pool.get(item_id)
        key = item_dispatch_key(
            subflow,
            item,
            entry=entry,
            active_warm_members=active_warm_members,
            free_pool=free_pool,
            now=stamp,
        )
        candidates.append((key, queue_index, item_id))
    candidates.sort()
    return (*head, *(row[2] for row in candidates))


def item_dispatch_key(
    subflow: ExperimentSubflow,
    item: ExplorationItem,
    *,
    entry: ExperimentEntry | None = None,
    active_warm_members: Sequence[ExperimenterAgent] = (),
    free_pool: Collection[str] = (),
    now: float | None = None,
) -> tuple[int, int, int, int, int, int]:
    """Return deterministic dispatch tuple `(starved_gate, -hot_unit, -hot_owner, tier, mode, est)`.

    Orders `#0`/resumed items first in `ordered_waiting_ids`, then:
        1. `starved_gate`: promotes runnable items bypassed `>= MAX_FAST_LANE_BYPASSES` times
        2. `-hot_unit` / `-hot_owner`: grabs ephemeral warm state (`advance_experiment` on the
           same node `3`, or direct child `2`) while its physical unit is still free in `free_pool`
        3. `tier`: compounds high-leverage work (`high` priority, multi-parent syntheses, and
           fast stage screens `0`; targeted `"screen"` checks, stage promotions, and coalescing
           multi-unit runs `1`; normal full evaluations `2`; `low` priority `3`)
        4. `mode` / `est`: runs fast screens ahead of full benchmarks before FIFO tie-breaking
    """
    stamp = monotonic() if now is None else now
    item_id = item.exploration_id or ""
    resolved = entry if entry is not None else subflow.entries.get(item_id)
    bypasses = resolved.bypasses if resolved is not None else 0
    starved_gate = 0 if bypasses >= MAX_FAST_LANE_BYPASSES else 1

    free_set = set(free_pool)
    best_free_unit = max(
        (unit_warm_level(subflow, item, u, free_set, stamp) for u in free_pool),
        default=0,
    )
    hot_unit = best_free_unit if best_free_unit >= 2 else 0
    idle_set = set(active_warm_members)
    hot_owner = (
        1
        if hot_unit >= 2
        and any(
            (st := subflow.unit_warm_states.get(u)) is not None
            and st.owner in idle_set
            and unit_warm_level(subflow, item, u, free_set, stamp) == best_free_unit
            for u in free_pool
        )
        else 0
    )

    priority = resolved.hint.priority if resolved is not None else "normal"
    eval_mode = resolved.hint.evaluation_mode if resolved is not None else None
    is_synthesis = len(item.parent_exploration_ids) > 1
    is_stage_promo = any(s > 0 for s in item.prior_stage_durations)
    is_coalescing = bool(resolved is not None and resolved.deferred_by) or (
        max(1, item.required_units) > 1 and bypasses >= 1
    )
    is_screen = eval_mode == "screen"
    if priority == "high" or is_synthesis or (is_stage_promo and is_screen):
        tier = 0
    elif is_screen or is_stage_promo or is_coalescing:
        tier = 1
    elif priority == "low":
        tier = 3
    else:
        tier = 2

    mode_rank = 0 if is_screen else (1 if eval_mode is None else 2)
    est_rank = item.estimated_seconds if item.estimated_seconds is not None else 300
    return (starved_gate, -hot_unit, -hot_owner, tier, mode_rank, est_rank)


def record_fast_lane_dispatch(subflow: ExperimentSubflow, dispatched_id: str) -> None:
    """Increment anti-starvation counters only on older runnable items bypassed by `dispatched_id`."""
    dispatched_entry = subflow.entries.get(dispatched_id)
    if dispatched_entry is None:
        return
    dispatched_entry.bypasses = 0
    if dispatched_id == BASELINE_ID or dispatched_entry.resume_pin is not None:
        return
    total_units = max(1, len(subflow.resource_units))
    healthy_pool_size = max(1, total_units - len(cleanup_blocked_units(subflow)))
    free_pool = free_units(subflow)
    now = monotonic()
    active_members = [
        m
        for m in subflow.members
        if m not in subflow.busy_members and m.state not in (AgentState.RETIRED, AgentState.FAILED)
    ]
    dispatched_key = item_dispatch_key(
        subflow,
        subflow.exploration_pool.get(dispatched_id),
        entry=dispatched_entry,
        active_warm_members=active_members,
        free_pool=free_pool,
        now=now,
    )
    for older_id, older_entry in subflow.entries.items():
        if older_id == dispatched_id:
            break
        if (
            not older_entry.is_team_waiting
            or older_id == BASELINE_ID
            or older_entry.resume_pin is not None
        ):
            continue
        older_item = subflow.exploration_pool.get(older_id)
        raw_need = max(1, older_item.required_units)
        older_need = 1 if raw_need > total_units else raw_need
        if older_need > healthy_pool_size:
            continue
        older_key = item_dispatch_key(
            subflow,
            older_item,
            entry=older_entry,
            active_warm_members=active_members,
            free_pool=free_pool,
            now=now,
        )
        if dispatched_key < older_key:
            older_entry.bypasses += 1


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
        or subflow.pending_team_revision is not None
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
        return "All Experimenter agents failed; run `fore-rsi resume` or revise the task to recover."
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
            note = "launching in parallel turn"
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
    """Return concise metadata for unassigned queued items in dispatch priority order."""
    entries: list[dict[str, object]] = []
    active_members = [
        m
        for m in subflow.members
        if m not in subflow.busy_members and m.state not in (AgentState.RETIRED, AgentState.FAILED)
    ]
    ordered = ordered_waiting_ids(
        subflow,
        active_warm_members=active_members or ([member] if member is not None else ()),
        free_pool=free_units(subflow),
    )
    for item_id in ordered:
        if item_id == exclude_id:
            continue
        entry = subflow.entries[item_id]
        item = subflow.exploration_pool.get(item_id)
        row: dict[str, object] = {
            "exploration_id": item_id,
            "name": item.name,
            "parents": list(item.parent_exploration_ids),
            "priority": entry.hint.priority,
            "required_units": item.required_units,
            "prior_stages": len(item.prior_stage_durations),
        }
        if entry.hint.evaluation_mode is not None:
            row["evaluation_mode"] = entry.hint.evaluation_mode
        if item.estimated_seconds is not None:
            row["estimated_seconds"] = item.estimated_seconds
        if item.experiment_spec:
            row["spec_preview"] = " ".join(item.experiment_spec.split())[:140]
        if member is not None:
            row["deferred_on_you"] = member in entry.deferred_by
        entries.append(row)
    return entries


def watchdog_snapshot(subflow: ExperimentSubflow) -> dict[str, object]:
    """Return read-only running-experiment durations, resource leases, and queue depth for Watchdog audits."""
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
    return {
        "free_resources": list(free_units(subflow)),
        "active_leases": resource_assignments(subflow),
        "running_experiments": running,
        "queued_experiments": queued_experiment_summaries(subflow),
    }
