# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live experiment-slot, local-host, and inner-experiment telemetry for `Work progress`."""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from forersi import reporting as _rep
from forersi.config import WorkflowConfig
from forersi.reporting.task_report import build_report_comparison_groups
from forersi.sessions.location import resolve_remote_ssh_mirror, session_logical_name
from forersi.sessions.remote_responder import (
    REMOTE_HOST_RESOURCES_RELATIVE_PATH,
    sample_host_resources,
)
from forersi.ui.tui.work_progress.session import node_timing as _nt
from forersi.ui.tui.work_progress.session import subworkflows as _sw
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

__all__ = [
    "ComputeSlotRow",
    "HostResourceSnapshot",
    "InnerActiveItemRow",
    "InnerExperimentPulse",
    "InnerFrontierMetricRow",
    "ResourceTelemetrySnapshot",
    "build_inner_experiment_pulse",
    "build_resource_telemetry",
    "parse_host_resource_snapshot",
    "read_resource_telemetry",
    "resolve_compute_owner_directory",
]

type SlotState = Literal["in_use", "online", "standby"]
_SLOT_RANK: dict[SlotState, int] = {"in_use": 0, "online": 1, "standby": 2}
_DEPLOY_KEYS = ("gpu", "serving_target", "per_node_spec", "hardware", "target")


@dataclass(frozen=True, slots=True)
class ComputeSlotRow:
    unit_id: str
    state: SlotState
    active_item_id: str | None = None
    active_owner: str = ""
    spec: str = ""


@dataclass(frozen=True, slots=True)
class HostResourceSnapshot:
    os_arch: str = ""
    cpu_cores: int = 0
    load_1m: float | None = None
    ram_total_gib: float | None = None
    disk_free_gib: float = 0.0
    disk_total_gib: float = 0.0
    disk_used_pct: float = 0.0
    remote_ssh_target: str | None = None
    ram_available_gib: float | None = None
    gpu_summary: str = ""

    @property
    def has_telemetry(self) -> bool:
        return self.cpu_cores > 0 or self.disk_total_gib > 0.0 or bool(self.gpu_summary)


@dataclass(frozen=True, slots=True)
class ResourceTelemetrySnapshot:
    source_session_name: str = ""
    is_delegated_inner: bool = False
    configured_count: int = 0
    online_count: int = 0
    in_use_count: int = 0
    deployment_summary: str = ""
    slots: tuple[ComputeSlotRow, ...] = ()
    host: HostResourceSnapshot = HostResourceSnapshot()


@dataclass(frozen=True, slots=True)
class InnerFrontierMetricRow:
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
    best_item_reference: bool = False
    best_new_reference: bool = False


@dataclass(frozen=True, slots=True)
class InnerActiveItemRow:
    item_id: str
    name: str
    status: str
    has_valid_measurements: bool
    leased_units: tuple[str, ...] = ()
    owner: str = ""


@dataclass(frozen=True, slots=True)
class InnerExperimentPulse:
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
    baselines: dict[_rep.ComparisonKey, _rep.MeasuredBaseline]
    comparable_groups: dict[_rep.ComparisonKey, list[_rep.Observation]]
    frontier_metrics: tuple[InnerFrontierMetricRow, ...]
    active_feed: tuple[InnerActiveItemRow, ...]
    reference_count: int = 0


def resolve_compute_owner_directory(
    session_root: Path, *, outer_ckpt: Mapping[str, Any] | None = None
) -> tuple[Path, bool]:
    rt = WorkflowConfig.RUNTIME_DIR_NAME
    ckpt = (
        outer_ckpt
        if outer_ckpt is not None
        else _sw.read_json_object(session_root / rt / "workflow" / "checkpoint.json")
    )
    if not ckpt:
        return session_root, False
    managed, active = _sw.extract_managed_checkpoint_refs(ckpt)
    cands = [*([active] if active else ()), *(r for r in reversed(managed) if r != active)]
    out_r, sub_r = session_root.parent, session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    for ref in cands:
        res = _sw.resolve_session_ref_dir(
            ref, session_root=session_root, output_root=out_r, sub_root=sub_r
        )
        if res is not None and res.is_dir() and (res / rt / "workflow.json").is_file():
            return res, True
    return session_root, False


def build_resource_telemetry(
    target_dir: Path,
    *,
    delegated: bool,
    configured_units: Mapping[str, str],
    online_units: Mapping[str, str],
    deployment_summary: str,
    raw_ckpt: Mapping[str, object] | None,
    fallback_items: Sequence[ExplorationItem],
    host: HostResourceSnapshot,
    live: bool = True,
) -> ResourceTelemetrySnapshot:
    leased, unmapped = _extract_unit_leases(raw_ckpt, fallback_items) if live else ({}, [])
    specs = {
        **configured_units,
        **{u: s or configured_units.get(u, "") for u, s in online_units.items()},
    }
    for uid in leased:
        specs.setdefault(uid, "")
    online = set(online_units) | set(leased)
    rem = list(unmapped)
    rows: list[ComputeSlotRow] = []
    for uid, spec in specs.items():
        lse = leased.get(uid) or (rem.pop(0) if uid in online and rem else None)
        cs = " ".join(spec.split())
        cs = cs if len(cs) <= 72 else f"{cs[:69]}..."
        if lse:
            rows.append(
                ComputeSlotRow(uid, "in_use", lse[0], lse[1].strip().rsplit("/", 1)[-1], cs)
            )
        else:
            rows.append(ComputeSlotRow(uid, "online" if uid in online else "standby", spec=cs))
    rows.sort(key=lambda r: (_SLOT_RANK[r.state], r.unit_id))
    in_use = sum(r.state == "in_use" for r in rows) or len(unmapped)
    return ResourceTelemetrySnapshot(
        session_logical_name(target_dir),
        delegated,
        max(len(specs), len(online)),
        len(online),
        in_use,
        deployment_summary,
        tuple(rows),
        host,
    )


def read_resource_telemetry(
    session_directory: Path,
    items: Sequence[ExplorationItem] = (),
    *,
    outer_ckpt: Mapping[str, Any] | None = None,
    raw_ckpt: Mapping[str, object] | None = None,
    cached_host: HostResourceSnapshot | None = None,
) -> ResourceTelemetrySnapshot:
    root = session_directory.resolve()
    tdir, delegated = resolve_compute_owner_directory(root, outer_ckpt=outer_ckpt)
    rt = tdir / WorkflowConfig.RUNTIME_DIR_NAME
    remote_ssh, mirror = resolve_remote_ssh_mirror(root)
    conf, online, deploy = read_revision_resource_pools(tdir)
    ckpt = (
        raw_ckpt
        if (raw_ckpt is not None and not delegated)
        else _sw.read_json_object(rt / "workflow" / "checkpoint.json")
    )
    fb: Sequence[ExplorationItem] = () if delegated else items
    if not fb and (tdir / "explorations" / "lineage.sqlite3").is_file():
        with suppress(OSError, sqlite3.Error, ValueError, TypeError):
            fb = ExplorationPool(tdir, read_only=True).list()
    if cached_host is not None:
        host = cached_host
    elif remote_ssh is not None:
        raw_h = _sw.read_json_object(mirror / REMOTE_HOST_RESOURCES_RELATIVE_PATH) or {}
        host = parse_host_resource_snapshot(raw_h, remote_ssh_target=remote_ssh)
    else:
        host = parse_host_resource_snapshot(sample_host_resources(tdir))
    wf_rec = _sw.read_json_object(rt / "workflow.json")
    target_live = wf_rec is None or wf_rec.get("state") == "running"
    return build_resource_telemetry(
        tdir,
        delegated=delegated,
        configured_units=conf,
        online_units=online,
        deployment_summary=deploy,
        raw_ckpt=ckpt,
        fallback_items=fb,
        host=host,
        live=target_live,
    )


def build_inner_experiment_pulse(
    *,
    target_dir: Path,
    outer_ckpt: Mapping[str, Any],
    inner_items: Sequence[ExplorationItem],
    inner_timing_ctx: _nt.SessionPhaseTimingContext,
    landmarks: Any,
) -> InnerExperimentPulse | None:
    if not inner_items:
        return None
    items_l = list(inner_items)
    base_idx, comp = build_report_comparison_groups(items_l, include_stage_history=True)
    bases = {
        k: b
        for k, obs in comp.items()
        if (b := _rep.comparison_baseline(obs, base_idx)) is not None
    }

    cnt: Counter[str] = Counter()
    feed: list[tuple[int, int, InnerActiveItemRow]] = []
    for idx, it in enumerate(inner_items):
        st = (
            "queued_for_experiment"
            if _nt.is_co_lease_standby_node(it, inner_timing_ctx)
            else it.status
        )
        has_v = any(m.status == "valid" and m.value is not None for m in it.measurements)
        if st in ("mature", "reference", "experimenting", "queued_for_experiment"):
            cnt[st] += 1
        elif st == "pending_confirmation" or (st == "exploring" and has_v):
            cnt["review"] += 1
        elif st in ("retired", "rejected"):
            cnt["retired"] += 1
        else:
            cnt["exploring"] += 1
        eid = it.exploration_id
        if (
            eid
            and eid != _rep.BASELINE_ID
            and it.status not in ("mature", "reference", "retired", "rejected")
        ):
            lse = inner_timing_ctx.active_leases_by_node.get(eid)
            prio = (
                0
                if st == "experimenting"
                else (
                    1
                    if st == "pending_confirmation" or has_v
                    else (2 if st == "queued_for_experiment" else 3)
                )
            )
            own = (
                ((lse.owner if lse else "") or it.experimenter_name or it.explorer_name or "")
                .strip()
                .rsplit("/", 1)[-1]
            )
            units = lse.units if (lse and st != "queued_for_experiment") else ()
            feed.append((prio, -idx, InnerActiveItemRow(eid, it.name, st, has_v, units, own)))

    by_id = {it.exploration_id: it for it in inner_items if it.exploration_id is not None}
    by_cond: dict[str, list[InnerFrontierMetricRow]] = {}
    for key, obs_l in comp.items():
        if (row := _frontier_row(key, obs_l, bases.get(key), by_id, landmarks)) is not None:
            by_cond.setdefault(key[0], []).append(row)
    qs = list(by_cond.values())
    frontier = [
        q[i] for i in range(max((len(q) for q in qs), default=0)) for q in qs if i < len(q)
    ][:6]
    feed.sort(key=lambda e: (e[0], e[1]))
    ro = outer_ckpt.get("observing_candidate_id")
    obs_cid = (
        None if (ro is None or isinstance(ro, bool) or not str(ro).strip()) else str(ro).strip()
    )
    return InnerExperimentPulse(
        session_logical_name(target_dir),
        target_dir,
        obs_cid,
        len(inner_items),
        cnt["mature"],
        cnt["experimenting"],
        cnt["queued_for_experiment"],
        cnt["exploring"],
        cnt["review"],
        cnt["retired"],
        tuple(inner_items),
        bases,
        comp,
        tuple(frontier),
        tuple(e[2] for e in feed[:6]),
        reference_count=cnt["reference"],
    )


def _frontier_row(
    key: _rep.ComparisonKey,
    obs_l: Sequence[_rep.Observation],
    base: _rep.MeasuredBaseline | None,
    by_id: Mapping[str, ExplorationItem],
    landmarks: Any,
) -> InnerFrontierMetricRow | None:
    cond, metric, unit, direction = key
    base_v = float(base.value) if base is not None else None
    b_obs, b_gain, b_oriented = None, None, None
    b_new, b_new_oriented = None, None
    for obs in obs_l:
        own = by_id.get(obs.exploration_id)
        if (
            obs.exploration_id == _rep.BASELINE_ID
            or obs.measurement.status != "valid"
            or obs.measurement.value is None
            or (own is not None and own.status in ("retired", "rejected"))
        ):
            continue
        v = float(obs.measurement.value)
        oriented = v if direction == "higher" else -v
        if b_new_oriented is None or oriented > b_new_oriented:
            b_new, b_new_oriented = obs, oriented
        if base_v is None:
            if b_oriented is None or oriented > b_oriented:
                b_obs, b_gain, b_oriented = obs, None, oriented
        elif base_v == 0.0:
            if oriented > 0.0 and (b_oriented is None or oriented > b_oriented):
                b_obs, b_gain, b_oriented = obs, None, oriented
        else:
            g = _rep.improvement_percent(obs.measurement, base)
            if g is not None and g > 0.0 and (b_gain is None or g > b_gain):
                b_obs, b_gain = obs, g

    if b_obs is not None and b_obs.measurement.value is not None:
        v, own = float(b_obs.measurement.value), by_id.get(b_obs.exploration_id)
        vals = (
            v,
            b_gain,
            b_obs.exploration_id,
            bool(own and own.status == "mature"),
            bool(own and own.status == "reference"),
            None,
            None,
            False,
            False,
            v,
        )
    elif base_v is not None:
        nv = (
            float(b_new.measurement.value)
            if (b_new and b_new.measurement.value is not None)
            else None
        )
        no = by_id.get(b_new.exploration_id) if b_new else None
        vals = (
            base_v,
            None,
            _rep.BASELINE_ID,
            True,
            False,
            b_new.exploration_id if (b_new and nv is not None) else None,
            nv,
            bool(no and no.status == "mature"),
            bool(no and no.status == "reference"),
            nv if nv is not None else base_v,
        )
    else:
        return None
    gaps = _rep.evaluate_landmark_gaps(key, vals[9], landmarks)
    vf, vt = gaps.vs_floor, gaps.vs_target
    return InnerFrontierMetricRow(
        cond,
        metric,
        unit or "",
        base_v,
        vals[0],
        vals[1],
        vals[2],
        vals[3],
        vals[5],
        vals[6],
        vals[7],
        vf.relative_vs_anchor_pct if vf else None,
        vf.format_clause(include_label=True, is_zh=False) if vf else "",
        vt.relative_vs_anchor_pct if vt else None,
        vt.format_clause(include_label=True, is_zh=False) if vt else "",
        best_item_reference=vals[4],
        best_new_reference=vals[8],
    )


def read_revision_resource_pools(target_dir: Path) -> tuple[dict[str, str], dict[str, str], str]:
    tdir = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if not tdir.is_dir():
        return {}, {}, ""
    revs: list[tuple[int, Path]] = []
    with suppress(OSError):
        for p in tdir.iterdir():
            num = p.stem.removeprefix("revision_")
            if p.name.startswith("revision_") and p.suffix == ".json" and num.isdigit():
                revs.append((int(num), p))
    configured: dict[str, str] = {}
    latest_u: dict[str, str] = {}
    deploy = ""
    for _, path in sorted(revs):
        units, dep = _extract_revision_units(path)
        for uid, spec in units.items():
            configured[uid] = spec or configured.get(uid, "")
        latest_u, deploy = units, dep or deploy
    return configured, latest_u, deploy


def parse_host_resource_snapshot(
    payload: Mapping[str, object], *, remote_ssh_target: str | None = None
) -> HostResourceSnapshot:
    rc = payload.get("cpu_cores")
    cores = rc if isinstance(rc, int) and not isinstance(rc, bool) and rc > 0 else 0
    dt = _opt_float(payload.get("disk_total_gib")) or 0.0
    gpu = " ".join(str(payload.get("gpu_summary") or "").split())
    if cores <= 0 and dt <= 0.0 and not gpu:
        return HostResourceSnapshot(remote_ssh_target=remote_ssh_target)
    ra = _opt_float(payload.get("ram_available_gib"))
    return HostResourceSnapshot(
        str(payload.get("os_arch") or "").strip(),
        cores,
        _opt_float(payload.get("load_1m")),
        _opt_float(payload.get("ram_total_gib")),
        max(0.0, _opt_float(payload.get("disk_free_gib")) or 0.0),
        max(0.0, dt),
        max(0.0, _opt_float(payload.get("disk_used_pct")) or 0.0),
        remote_ssh_target,
        None if (ra is not None and ra < 0.0) else ra,
        gpu,
    )


def _extract_revision_units(rev_path: Path) -> tuple[dict[str, str], str]:
    raw = _sw.read_json_object(rev_path)
    if not raw:
        return {}, ""
    body = raw.get("task_submission") if isinstance(raw.get("task_submission"), Mapping) else raw
    cons = body.get("constraints") if isinstance(body, Mapping) else None
    res = cons.get("resources") if isinstance(cons, Mapping) else None
    if not isinstance(res, Mapping):
        return {}, ""
    units: dict[str, str] = {}
    if isinstance(exp_r := res.get("experiment_resources"), Mapping):
        ru = exp_r.get("units")
        if isinstance(ru, Mapping):
            for k, v in ru.items():
                if uid := str(k).strip():
                    units[uid] = (
                        " ".join(v.split())
                        if isinstance(v, str)
                        else (
                            ", ".join(
                                f"{a}={b}" for a, b in v.items() if b is not None and str(b).strip()
                            )[:96]
                            if isinstance(v, Mapping)
                            else ("" if v is None else str(v))
                        )
                    )
        elif isinstance(ru, list):
            for e in ru:
                if e is not None and not isinstance(e, bool) and (uid := str(e).strip()):
                    units[uid] = ""
    dep, deploy = res.get("deployment_resources"), ""
    if isinstance(dep, Mapping):
        deploy = next(
            (
                " ".join(v.split())
                for k in _DEPLOY_KEYS
                if isinstance(v := dep.get(k), str) and v.strip()
            ),
            "",
        )
        if not deploy:
            bits = [
                f"{k}: {v}"
                for k, v in dep.items()
                if isinstance(v, str | int | float) and not isinstance(v, bool) and str(v).strip()
            ][:2]
            deploy = ", ".join(bits)
    elif isinstance(dep, str):
        deploy = " ".join(dep.split())
    return units, deploy


def _extract_unit_leases(
    raw_ckpt: Mapping[str, object] | None,
    fallback_items: Sequence[ExplorationItem],
) -> tuple[dict[str, tuple[str, str]], list[tuple[str, str]]]:
    leased: dict[str, tuple[str, str]] = {}
    unmapped: list[tuple[str, str]] = []
    leases = _nt.extract_active_leases_from_snapshots(raw_ckpt)
    ordered = sorted(
        leases.items(),
        key=lambda kv: (1 if _nt.is_active_lease_standby(kv[0], leases) else 0, kv[1].order_index),
    )
    for iid, lse in ordered:
        if lse.units:
            for uid in lse.units:
                leased.setdefault(uid, (iid, lse.owner))
        elif not _nt.is_active_lease_standby(iid, leases):
            unmapped.append((iid, lse.owner))
    if not leases:
        unmapped.extend(
            (it.exploration_id, it.experimenter_name or "")
            for it in fallback_items
            if it.status == "experimenting" and it.exploration_id is not None
        )
    return leased, unmapped


def _opt_float(val: object) -> float | None:
    return float(val) if isinstance(val, int | float) and not isinstance(val, bool) else None
