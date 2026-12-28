# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live experiment-slot, local-host, and inner-experiment telemetry for `Work progress`.

Resolves configured vs provisioned vs actively leased experiment units from `<session>/runtime/task/`
and `<session>/runtime/workflow/checkpoint.json` (delegating outer Workflow-layer `rsi-default` views to
their active inner task session when present), pairs them with zero-subprocess local host CPU/RAM/SSD
headroom, and snapshots the active inner experiment session's frontier metrics and live GPU queue for
Workflow-layer `Overview` and `Progress charts`.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    evaluate_landmark_gaps,
    group_measurements,
    improvement_percent,
)
from forersi.sessions.location import (
    resolve_remote_ssh_mirror,
    session_logical_name,
)
from forersi.sessions.remote_responder import (
    REMOTE_HOST_RESOURCES_RELATIVE_PATH,
    sample_host_resources,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    PhaseTimingPollCache,
    extract_active_leases_from_snapshots,
    is_active_lease_standby,
    is_co_lease_standby_node,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    extract_managed_checkpoint_refs,
    file_stat_signature,
    read_json_object,
    resolve_session_ref_dir,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.task_state import (
    REFERENCE_LANDMARKS_FILENAME,
    read_reference_landmarks,
)

__all__ = [
    "ComputeSlotRow",
    "HostResourceSnapshot",
    "InnerActiveItemRow",
    "InnerExperimentPulse",
    "InnerFrontierMetricRow",
    "ResourceTelemetrySnapshot",
    "compact_deployment_summary",
    "read_inner_experiment_pulse",
    "read_resource_telemetry",
]

type SlotState = Literal["in_use", "online", "standby"]

HOST_CACHE_TTL_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class ComputeSlotRow:
    """Status and active lease metadata for one configured or provisioned experiment resource unit."""

    unit_id: str
    state: SlotState
    active_item_id: str | None = None
    active_owner: str = ""
    spec: str = ""


@dataclass(frozen=True, slots=True)
class HostResourceSnapshot:
    """Zero-subprocess workstation or remote SSH host CPU, memory, GPU, and filesystem headroom."""

    os_arch: str
    cpu_cores: int
    load_1m: float | None
    ram_total_gib: float | None
    disk_free_gib: float
    disk_total_gib: float
    disk_used_pct: float
    remote_ssh_target: str | None = None
    ram_available_gib: float | None = None
    gpu_summary: str = ""

    @property
    def has_telemetry(self) -> bool:
        """Return whether this snapshot contains real CPU, GPU, or filesystem telemetry."""
        return self.cpu_cores > 0 or self.disk_total_gib > 0.0 or bool(self.gpu_summary)


@dataclass(frozen=True, slots=True)
class ResourceTelemetrySnapshot:
    """Combined experiment resource pool status and local host headroom for `Work progress`."""

    source_session_name: str
    is_delegated_inner: bool
    configured_count: int
    online_count: int
    in_use_count: int
    deployment_summary: str
    slots: tuple[ComputeSlotRow, ...]
    host: HostResourceSnapshot
    deployment_details: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class InnerFrontierMetricRow:
    """Primary benchmark metric comparison (`#0` baseline vs best valid inner measurement & external anchors)."""

    condition: str
    metric: str
    unit: str
    baseline_value: float | None
    best_value: float
    gain_pct: float | None
    best_item_id: str
    best_item_mature: bool
    best_new_item_id: str | None = None
    best_new_value: float | None = None
    best_new_mature: bool = False
    vs_floor_pct: float | None = None
    vs_floor_summary: str = ""
    vs_target_pct: float | None = None
    vs_target_summary: str = ""


@dataclass(frozen=True, slots=True)
class InnerActiveItemRow:
    """Live or queued inner experiment item surfaced on Workflow-layer `Overview`."""

    item_id: str
    name: str
    status: str
    has_valid_measurements: bool
    leased_units: tuple[str, ...] = ()
    owner: str = ""


@dataclass(frozen=True, slots=True)
class InnerExperimentPulse:
    """Cached live snapshot of an outer Workflow-layer session's active inner experiment session."""

    session_name: str
    directory: Path
    observing_candidate_id: str | None
    total_count: int
    mature_count: int
    experimenting_count: int
    queued_count: int
    exploring_count: int
    pending_review_count: int
    retired_count: int
    items: tuple[ExplorationItem, ...]
    baselines: dict[ComparisonKey, MeasuredBaseline]
    comparable_groups: dict[ComparisonKey, list[Observation]]
    frontier_metrics: tuple[InnerFrontierMetricRow, ...]
    active_feed: tuple[InnerActiveItemRow, ...]


@dataclass(slots=True)
class CachedResourceEntry:
    """`mtime_ns`-keyed cache record for `read_resource_telemetry`."""

    signature: tuple[object, ...]
    host_checked_at: float
    snapshot: ResourceTelemetrySnapshot


@dataclass(slots=True)
class CachedInnerPulseEntry:
    """`mtime_ns`-keyed cache record for `read_inner_experiment_pulse`."""

    signature: tuple[object, ...]
    pulse: InnerExperimentPulse | None


RESOURCE_CACHE: dict[Path, CachedResourceEntry] = {}
INNER_PULSE_CACHE: dict[Path, CachedInnerPulseEntry] = {}


def read_resource_telemetry(
    session_directory: Path,
    items: Sequence[ExplorationItem] = (),
) -> ResourceTelemetrySnapshot:
    """Resolve configured/online/in-use experiment units and local host telemetry in `<0.5ms`.

    Resolution flow:
        read `<session>/runtime/workflow/checkpoint.json`
            --> [has `active_inner_session` on disk] --> delegate slot & lease lookup to inner dir
            --> diff `revision_1.json` (configured pool) vs latest `revision_N.json` (online pool)
            --> overlay active leases from `checkpoint.json` (`interrupted_runs`) + `experimenting`
            --> attach 5s-cached local workstation CPU / RAM / SSD usage
    """
    session_root = session_directory.resolve()
    target_dir, delegated = resolve_compute_owner_directory(session_root)
    remote_ssh_target, remote_mirror_root = resolve_remote_ssh_mirror(session_root)
    sig = compute_files_signature(
        session_root,
        target_dir,
        items,
        remote_mirror_root=remote_mirror_root if remote_ssh_target is not None else None,
    )
    now = time.monotonic()
    cached = RESOURCE_CACHE.get(session_root)
    if (
        cached is not None
        and cached.signature == sig
        and (
            remote_ssh_target is not None or (now - cached.host_checked_at) < HOST_CACHE_TTL_SECONDS
        )
    ):
        return cached.snapshot

    configured_units, online_units, deployment_summary, deployment_details = (
        read_revision_resource_pools(target_dir)
    )
    leased_by_unit, unmapped_leases = read_active_unit_leases(
        target_dir,
        fallback_items=items if not delegated else (),
    )

    all_unit_specs: dict[str, str] = {}
    for uid, spec in configured_units.items():
        all_unit_specs[uid] = spec
    for uid, spec in online_units.items():
        all_unit_specs[uid] = spec or all_unit_specs.get(uid, "")
    for uid in leased_by_unit:
        all_unit_specs.setdefault(uid, "")

    online_keys = set(online_units.keys()) | set(leased_by_unit.keys())
    remaining_unmapped = list(unmapped_leases)
    slot_rows: list[ComputeSlotRow] = []
    for uid, spec in all_unit_specs.items():
        lease = leased_by_unit.get(uid)
        if lease is None and uid in online_keys and remaining_unmapped:
            lease = remaining_unmapped.pop(0)
        if lease is not None:
            item_id, owner = lease
            slot_rows.append(
                ComputeSlotRow(
                    unit_id=uid,
                    state="in_use",
                    active_item_id=item_id,
                    active_owner=short_agent_name(owner),
                    spec=compact_unit_spec(spec),
                )
            )
        elif uid in online_keys:
            slot_rows.append(
                ComputeSlotRow(
                    unit_id=uid,
                    state="online",
                    spec=compact_unit_spec(spec),
                )
            )
        else:
            slot_rows.append(
                ComputeSlotRow(
                    unit_id=uid,
                    state="standby",
                    spec=compact_unit_spec(spec),
                )
            )

    state_rank: dict[SlotState, int] = {"in_use": 0, "online": 1, "standby": 2}
    slot_rows.sort(key=lambda r: (state_rank[r.state], r.unit_id))

    configured_count = max(len(all_unit_specs), len(online_keys))
    online_count = len(online_keys)
    in_use_count = sum(1 for r in slot_rows if r.state == "in_use")
    if in_use_count == 0 and unmapped_leases:
        in_use_count = len(unmapped_leases)

    if remote_ssh_target is not None:
        host = _parse_host_resource_snapshot(
            read_json_object(remote_mirror_root / REMOTE_HOST_RESOURCES_RELATIVE_PATH) or {},
            remote_ssh_target=remote_ssh_target,
        )
    else:
        host = (
            cached.snapshot.host
            if (
                cached is not None
                and cached.snapshot.host.remote_ssh_target is None
                and (now - cached.host_checked_at) < HOST_CACHE_TTL_SECONDS
            )
            else _parse_host_resource_snapshot(sample_host_resources(target_dir))
        )
    snapshot = ResourceTelemetrySnapshot(
        source_session_name=session_logical_name(target_dir),
        is_delegated_inner=delegated,
        configured_count=configured_count,
        online_count=online_count,
        in_use_count=in_use_count,
        deployment_summary=deployment_summary,
        deployment_details=deployment_details,
        slots=tuple(slot_rows),
        host=host,
    )
    RESOURCE_CACHE[session_root] = CachedResourceEntry(
        signature=sig,
        host_checked_at=now,
        snapshot=snapshot,
    )
    return snapshot


def read_inner_experiment_pulse(session_directory: Path) -> InnerExperimentPulse | None:
    """Return a cached live snapshot of an outer RSI session's active inner experiment session."""
    session_root = session_directory.resolve()
    outer_ckpt = read_json_object(
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
    )
    if not outer_ckpt:
        return None
    target_dir, delegated = resolve_compute_owner_directory(session_root, outer_ckpt=outer_ckpt)
    if not delegated:
        return None

    db_path = target_dir / "explorations" / "lineage.sqlite3"
    inner_ckpt_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
    inner_states_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    landmarks_path = target_dir / "shared" / REFERENCE_LANDMARKS_FILENAME
    inner_task_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    rev_sigs: list[tuple[str, tuple[int, int] | None]] = []
    if inner_task_dir.is_dir():
        with suppress(OSError):
            for rev_p in sorted(inner_task_dir.glob("revision_*.json")):
                rev_sigs.append((rev_p.name, file_stat_signature(rev_p)))
    sig = (
        file_stat_signature(
            session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        ),
        target_dir,
        file_stat_signature(db_path),
        file_stat_signature(inner_ckpt_path),
        file_stat_signature(inner_states_path),
        file_stat_signature(landmarks_path),
        tuple(rev_sigs),
    )
    cached = INNER_PULSE_CACHE.get(session_root)
    if cached is not None and cached.signature == sig:
        return cached.pulse

    if not db_path.is_file():
        INNER_PULSE_CACHE[session_root] = CachedInnerPulseEntry(signature=sig, pulse=None)
        return None

    try:
        inner_items = ExplorationPool(target_dir, read_only=True).list()
    except (OSError, sqlite3.Error, ValueError, TypeError):
        INNER_PULSE_CACHE[session_root] = CachedInnerPulseEntry(signature=sig, pulse=None)
        return None

    if not inner_items:
        INNER_PULSE_CACHE[session_root] = CachedInnerPulseEntry(signature=sig, pulse=None)
        return None

    baseline_index, groups = group_measurements(inner_items)
    comparable = comparable_groups(inner_items, groups)
    baselines = {
        key: baseline
        for key, observations in groups.items()
        if (baseline := comparison_baseline(observations, baseline_index)) is not None
    }
    inner_timing_ctx = PhaseTimingPollCache(target_dir).poll()
    landmarks = read_reference_landmarks(target_dir)

    mature_count = 0
    experimenting_count = 0
    queued_count = 0
    exploring_count = 0
    pending_review_count = 0
    retired_count = 0
    for it in inner_items:
        st = (
            "queued_for_experiment" if is_co_lease_standby_node(it, inner_timing_ctx) else it.status
        )
        has_valid = any(m.status == "valid" and m.value is not None for m in it.measurements)
        if st == "mature":
            mature_count += 1
        elif st == "experimenting":
            experimenting_count += 1
        elif st == "queued_for_experiment":
            queued_count += 1
        elif st == "pending_confirmation" or (st == "exploring" and has_valid):
            pending_review_count += 1
        elif st in ("retired", "rejected"):
            retired_count += 1
        else:
            exploring_count += 1

    items_by_id = {it.exploration_id: it for it in inner_items if it.exploration_id}
    by_cond_rows: dict[str, list[InnerFrontierMetricRow]] = {}
    for key, observations in comparable.items():
        condition, metric, unit, direction = key
        baseline = baselines.get(key)
        base_val = float(baseline.value) if baseline is not None else None
        best_obs: Observation | None = None
        best_gain: float | None = None
        best_new_obs: Observation | None = None
        for obs in observations:
            if (
                obs.exploration_id == BASELINE_ID
                or obs.measurement.status != "valid"
                or obs.measurement.value is None
            ):
                continue
            val = float(obs.measurement.value)
            if best_new_obs is None or best_new_obs.measurement.value is None:
                best_new_obs = obs
            else:
                prev_val = float(best_new_obs.measurement.value)
                if (direction == "higher" and val > prev_val) or (
                    direction != "higher" and val < prev_val
                ):
                    best_new_obs = obs
            gain = improvement_percent(obs.measurement, baseline)
            if (gain is not None and gain > 0.0 and (best_gain is None or gain > best_gain)) or (
                base_val is None and best_obs is None
            ):
                best_obs = obs
                best_gain = gain
        if best_obs is not None and best_obs.measurement.value is not None:
            owner_item = items_by_id.get(best_obs.exploration_id)
            best_val_f = float(best_obs.measurement.value)
            gaps = evaluate_landmark_gaps(key, best_val_f, landmarks)
            row = InnerFrontierMetricRow(
                condition=condition,
                metric=metric,
                unit=unit or "",
                baseline_value=base_val,
                best_value=best_val_f,
                gain_pct=best_gain,
                best_item_id=best_obs.exploration_id,
                best_item_mature=bool(owner_item and owner_item.status == "mature"),
                vs_floor_pct=(
                    gaps.vs_floor.relative_vs_anchor_pct if gaps.vs_floor is not None else None
                ),
                vs_floor_summary=(
                    gaps.vs_floor.format_clause(include_label=True, is_zh=False)
                    if gaps.vs_floor is not None
                    else ""
                ),
                vs_target_pct=(
                    gaps.vs_target.relative_vs_anchor_pct if gaps.vs_target is not None else None
                ),
                vs_target_summary=(
                    gaps.vs_target.format_clause(include_label=True, is_zh=False)
                    if gaps.vs_target is not None
                    else ""
                ),
            )
            by_cond_rows.setdefault(condition, []).append(row)
        elif base_val is not None:
            new_owner = (
                items_by_id.get(best_new_obs.exploration_id) if best_new_obs is not None else None
            )
            best_new_val_f = (
                float(best_new_obs.measurement.value)
                if best_new_obs is not None and best_new_obs.measurement.value is not None
                else None
            )
            anchor_probe_val = best_new_val_f if best_new_val_f is not None else float(base_val)
            gaps = evaluate_landmark_gaps(key, anchor_probe_val, landmarks)
            row = InnerFrontierMetricRow(
                condition=condition,
                metric=metric,
                unit=unit or "",
                baseline_value=base_val,
                best_value=float(base_val),
                gain_pct=None,
                best_item_id=BASELINE_ID,
                best_item_mature=True,
                best_new_item_id=(
                    best_new_obs.exploration_id
                    if best_new_obs is not None and best_new_obs.measurement.value is not None
                    else None
                ),
                best_new_value=best_new_val_f,
                best_new_mature=bool(new_owner and new_owner.status == "mature"),
                vs_floor_pct=(
                    gaps.vs_floor.relative_vs_anchor_pct if gaps.vs_floor is not None else None
                ),
                vs_floor_summary=(
                    gaps.vs_floor.format_clause(include_label=True, is_zh=False)
                    if gaps.vs_floor is not None
                    else ""
                ),
                vs_target_pct=(
                    gaps.vs_target.relative_vs_anchor_pct if gaps.vs_target is not None else None
                ),
                vs_target_summary=(
                    gaps.vs_target.format_clause(include_label=True, is_zh=False)
                    if gaps.vs_target is not None
                    else ""
                ),
            )
            by_cond_rows.setdefault(condition, []).append(row)

    for cond_list in by_cond_rows.values():
        cond_list.sort(
            key=lambda r: (
                0 if (r.gain_pct is not None and r.gain_pct >= 0.05) else 1,
                -(r.gain_pct or 0.0),
            )
        )
    frontier_rows: list[InnerFrontierMetricRow] = []
    cond_queues = list(by_cond_rows.values())
    round_idx = 0
    while len(frontier_rows) < 6 and any(round_idx < len(q) for q in cond_queues):
        for q in cond_queues:
            if round_idx < len(q):
                frontier_rows.append(q[round_idx])
                if len(frontier_rows) >= 6:
                    break
        round_idx += 1

    feed_candidates: list[tuple[int, int, InnerActiveItemRow]] = []
    for idx, it in enumerate(inner_items):
        eid = it.exploration_id or ""
        if not eid or eid == BASELINE_ID or it.status in ("mature", "retired", "rejected"):
            continue
        has_valid = any(m.status == "valid" and m.value is not None for m in it.measurements)
        lease = inner_timing_ctx.active_leases_by_node.get(eid)
        owner = short_agent_name(
            (lease.owner if lease is not None else "")
            or it.experimenter_name
            or it.explorer_name
            or ""
        )
        eff_status = (
            "queued_for_experiment" if is_co_lease_standby_node(it, inner_timing_ctx) else it.status
        )
        units = lease.units if (lease is not None and eff_status != "queued_for_experiment") else ()
        if eff_status == "experimenting":
            prio = 0
        elif eff_status == "pending_confirmation" or has_valid:
            prio = 1
        elif eff_status == "queued_for_experiment":
            prio = 2
        else:
            prio = 3
        feed_candidates.append(
            (
                prio,
                -idx,
                InnerActiveItemRow(
                    item_id=eid,
                    name=it.name,
                    status=eff_status,
                    has_valid_measurements=has_valid,
                    leased_units=units,
                    owner=owner,
                ),
            )
        )
    feed_candidates.sort(key=lambda entry: (entry[0], entry[1]))
    active_feed = tuple(entry[2] for entry in feed_candidates[:6])

    obs_cid = str(outer_ckpt.get("observing_candidate_id") or "").strip() or None
    pulse = InnerExperimentPulse(
        session_name=session_logical_name(target_dir),
        directory=target_dir,
        observing_candidate_id=obs_cid,
        total_count=len(inner_items),
        mature_count=mature_count,
        experimenting_count=experimenting_count,
        queued_count=queued_count,
        exploring_count=exploring_count,
        pending_review_count=pending_review_count,
        retired_count=retired_count,
        items=tuple(inner_items),
        baselines=baselines,
        comparable_groups=comparable,
        frontier_metrics=tuple(frontier_rows),
        active_feed=active_feed,
    )
    INNER_PULSE_CACHE[session_root] = CachedInnerPulseEntry(signature=sig, pulse=pulse)
    return pulse


def resolve_compute_owner_directory(
    session_root: Path,
    *,
    outer_ckpt: Mapping[str, Any] | None = None,
) -> tuple[Path, bool]:
    """Return `(owner_session_dir, is_delegated_inner)` for experiment slot & inner pulse lookups."""
    ckpt = (
        outer_ckpt
        if outer_ckpt is not None
        else read_json_object(
            session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        )
    )
    if not ckpt:
        return session_root, False
    managed_refs, active_ref = extract_managed_checkpoint_refs(ckpt)
    candidates = [
        *([active_ref] if active_ref else ()),
        *(ref for ref in reversed(managed_refs) if ref != active_ref),
    ]
    output_root = session_root.parent
    sub_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    for ref in candidates:
        resolved = resolve_session_ref_dir(
            ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if (
            resolved is not None
            and resolved.is_dir()
            and (resolved / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json").is_file()
        ):
            return resolved, True
    return session_root, False


def read_revision_resource_pools(
    target_dir: Path,
) -> tuple[dict[str, str], dict[str, str], str, tuple[tuple[str, str], ...]]:
    """Read `(configured_units, online_units, deployment_summary, deployment_details)` from revisions."""
    task_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if not task_dir.is_dir():
        return {}, {}, "", ()
    rev_files: list[tuple[int, Path]] = []
    with suppress(OSError):
        for path in task_dir.iterdir():
            if path.name.startswith("revision_") and path.suffix == ".json":
                num_part = path.stem.removeprefix("revision_")
                if num_part.isdigit():
                    rev_files.append((int(num_part), path))
    if not rev_files:
        return {}, {}, "", ()
    rev_files.sort(key=lambda pair: pair[0])

    first_units, first_deploy, first_details = extract_revision_units_and_deploy(rev_files[0][1])
    if len(rev_files) == 1:
        return first_units, dict(first_units), first_deploy, first_details

    latest_units, latest_deploy, latest_details = extract_revision_units_and_deploy(rev_files[-1][1])
    configured = dict(first_units)
    for _, mid_path in rev_files[1:]:
        mid_units, _, _ = extract_revision_units_and_deploy(mid_path)
        for uid, spec in mid_units.items():
            configured[uid] = spec or configured.get(uid, "")
    return (
        configured,
        latest_units,
        (latest_deploy or first_deploy),
        (latest_details or first_details),
    )


def extract_revision_units_and_deploy(
    rev_path: Path,
) -> tuple[dict[str, str], str, tuple[tuple[str, str], ...]]:
    """Parse `experiment_resources.units`, 1-line `deployment_summary`, and structured details."""
    raw = read_json_object(rev_path)
    if not raw:
        return {}, "", ()
    sub = raw.get("task_submission")
    body = sub if isinstance(sub, Mapping) else raw
    constraints = body.get("constraints")
    if not isinstance(constraints, Mapping):
        return {}, "", ()
    resources = constraints.get("resources")
    if not isinstance(resources, Mapping):
        return {}, "", ()

    units_out: dict[str, str] = {}
    exp_res = resources.get("experiment_resources")
    if isinstance(exp_res, Mapping):
        raw_units = exp_res.get("units")
        if isinstance(raw_units, Mapping):
            for k, v in raw_units.items():
                uid = str(k).strip()
                if uid:
                    units_out[uid] = format_resource_value(v)
        elif isinstance(raw_units, list):
            for entry in raw_units:
                uid = str(entry).strip()
                if uid:
                    units_out[uid] = ""

    deploy_summary = ""
    deploy_details: list[tuple[str, str]] = []
    dep_res = resources.get("deployment_resources")
    if isinstance(dep_res, Mapping):
        for preferred_key in (
            "cluster_topology",
            "topology",
            "cluster",
            "gpu",
            "serving_target",
            "per_node_spec",
            "hardware",
            "target",
        ):
            val = dep_res.get(preferred_key)
            if isinstance(val, str) and val.strip():
                deploy_summary = " ".join(val.split())
                break
        for k, v in dep_res.items():
            formatted = format_resource_value(v)
            if formatted:
                clean_key = str(k).strip().replace("_", " ")
                deploy_details.append((clean_key, formatted))
        if not deploy_summary and deploy_details:
            deploy_summary = deploy_details[0][1]
    elif isinstance(dep_res, str):
        deploy_summary = " ".join(dep_res.split())
        if deploy_summary:
            deploy_details.append(("", deploy_summary))
    return units_out, deploy_summary, tuple(deploy_details)


_LONG_PAREN_RE = re.compile(r"\s*\([^()]{44,}\)")


def compact_deployment_summary(summary: str, *, max_chars: int = 84) -> str:
    """Distill a verbose cluster topology line into a crisp 1-line hardware/deployment summary."""
    cleaned = " ".join(summary.split()).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    stripped = " ".join(_LONG_PAREN_RE.sub("", cleaned).split()).strip(" ,;:")
    candidate = stripped if len(stripped) >= 16 else cleaned
    return compact_unit_spec(candidate, max_chars=max_chars)


def read_active_unit_leases(
    target_dir: Path,
    *,
    fallback_items: Sequence[ExplorationItem] = (),
) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str]]]:
    """Return `(leased_by_unit_id, unmapped_item_owner_leases)` for currently running experiments."""
    leased_by_unit: dict[str, tuple[str, str]] = {}
    unmapped: list[tuple[str, str]] = []
    states = read_json_object(target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
    ckpt = read_json_object(
        target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
    )
    active_leases = extract_active_leases_from_snapshots(states, ckpt)
    ordered_leases = sorted(
        active_leases.items(),
        key=lambda kv: (
            1 if is_active_lease_standby(kv[0], active_leases) else 0,
            kv[1].order_index,
        ),
    )
    for item_id, lease in ordered_leases:
        if lease.units:
            for uid in lease.units:
                leased_by_unit.setdefault(uid, (item_id, lease.owner))
        elif not is_active_lease_standby(item_id, active_leases):
            unmapped.append((item_id, lease.owner))

    has_authoritative_live_leases = isinstance(states, Mapping) and isinstance(
        states.get("hardware_leases"), list
    )
    if not active_leases and not has_authoritative_live_leases:
        pool_items: Sequence[ExplorationItem] = fallback_items
        if not pool_items:
            db_path = target_dir / "explorations" / "lineage.sqlite3"
            if db_path.is_file():
                with suppress(OSError, sqlite3.Error, ValueError, TypeError):
                    pool_items = ExplorationPool(target_dir, read_only=True).list()
        for it in pool_items:
            eid = it.exploration_id or ""
            if it.status == "experimenting" and eid:
                unmapped.append((eid, it.experimenter_name or ""))
    return leased_by_unit, unmapped


def _parse_host_resource_snapshot(
    payload: Mapping[str, object],
    *,
    remote_ssh_target: str | None = None,
) -> HostResourceSnapshot:
    """Convert a `sample_host_resources` dict or mirrored JSON payload into `HostResourceSnapshot`."""
    raw_cores = payload.get("cpu_cores")
    cpu_cores = (
        raw_cores
        if isinstance(raw_cores, int) and not isinstance(raw_cores, bool) and raw_cores > 0
        else 0
    )
    disk_total = _parse_optional_float(payload.get("disk_total_gib")) or 0.0
    gpu_summary = " ".join(str(payload.get("gpu_summary") or "").split())
    if cpu_cores <= 0 and disk_total <= 0.0 and not gpu_summary:
        return HostResourceSnapshot(
            os_arch="",
            cpu_cores=0,
            load_1m=None,
            ram_total_gib=None,
            disk_free_gib=0.0,
            disk_total_gib=0.0,
            disk_used_pct=0.0,
            remote_ssh_target=remote_ssh_target,
        )
    disk_free = max(0.0, _parse_optional_float(payload.get("disk_free_gib")) or 0.0)
    disk_used_pct = max(0.0, _parse_optional_float(payload.get("disk_used_pct")) or 0.0)
    ram_total = _parse_optional_float(payload.get("ram_total_gib"))
    ram_avail = _parse_optional_float(payload.get("ram_available_gib"))
    if ram_avail is not None and ram_avail < 0.0:
        ram_avail = None
    return HostResourceSnapshot(
        os_arch=str(payload.get("os_arch") or "").strip(),
        cpu_cores=cpu_cores,
        load_1m=_parse_optional_float(payload.get("load_1m")),
        ram_total_gib=ram_total,
        disk_free_gib=disk_free,
        disk_total_gib=max(0.0, disk_total),
        disk_used_pct=disk_used_pct,
        remote_ssh_target=remote_ssh_target,
        ram_available_gib=ram_avail,
        gpu_summary=gpu_summary,
    )


def _parse_optional_float(raw: object) -> float | None:
    """Convert numeric JSON values to `float`, ignoring booleans and non-finite inputs."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def compute_files_signature(
    session_root: Path,
    target_dir: Path,
    items: Sequence[ExplorationItem],
    *,
    remote_mirror_root: Path | None = None,
) -> tuple[object, ...]:
    """Build a lightweight stat signature across task revisions, checkpoints, and remote host telemetry."""
    task_dir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    task_stats: list[tuple[str, int, int]] = []
    if task_dir.is_dir():
        with suppress(OSError):
            for p in sorted(task_dir.iterdir()):
                if p.name.startswith("revision_") and p.suffix == ".json":
                    st = p.stat()
                    task_stats.append((p.name, st.st_mtime_ns, st.st_size))
    exp_ids = tuple(
        (it.exploration_id, it.experimenter_name) for it in items if it.status == "experimenting"
    )
    remote_host_sig = (
        file_stat_signature(remote_mirror_root / REMOTE_HOST_RESOURCES_RELATIVE_PATH)
        if remote_mirror_root is not None
        else None
    )
    return (
        file_stat_signature(session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json"),
        remote_host_sig,
        file_stat_signature(
            session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        ),
        target_dir,
        tuple(task_stats),
        file_stat_signature(
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow" / "checkpoint.json"
        ),
        file_stat_signature(target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"),
        file_stat_signature(target_dir / "explorations" / "lineage.sqlite3"),
        exp_ids,
    )


def format_resource_value(raw: object) -> str:
    """Flatten a unit specification string or dict into a clean single-line description."""
    if isinstance(raw, str):
        return " ".join(raw.split())
    if isinstance(raw, Mapping):
        parts = [f"{k}={v}" for k, v in raw.items() if v is not None and str(v).strip()]
        return ", ".join(parts)
    return str(raw).strip() if raw is not None else ""


def compact_unit_spec(spec: str, max_chars: int = 76) -> str:
    """Trim a verbose unit specification at a clean clause or word boundary."""
    cleaned = " ".join(spec.split())
    if len(cleaned) <= max_chars:
        return cleaned
    budget = max(1, max_chars - 1)
    window = cleaned[:budget]
    min_cut = max_chars // 2
    cut = -1
    for sep in (", ", "; ", " "):
        pos = window.rfind(sep)
        if pos >= min_cut:
            cut = pos
            break
    stem = (window[:cut] if cut > 0 else window).rstrip(" ,;:/-(")
    if " " in stem:
        head, last_tok = stem.rsplit(" ", 1)
        if last_tok.isdigit() and len(head) >= min_cut:
            stem = head.rstrip(" ,;:/-(")
    if stem.count("(") > stem.count(")") and len(stem) + 2 <= max_chars:
        return f"{stem}…)"
    return f"{stem}…"


def short_agent_name(raw_owner: str) -> str:
    """Extract the bare member name from `'experimenters/experimenter-2'`."""
    cleaned = raw_owner.strip()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned
