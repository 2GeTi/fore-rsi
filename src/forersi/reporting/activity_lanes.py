# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner per-member activity timeline model assembled from structured runtime ledgers."""

from __future__ import annotations

import hashlib
import pkgutil
import sqlite3
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from forersi.agent_runtimes.usage.store import (
    AGENT_NUMBER_SUFFIX_RE,
    infer_role_name,
    localize_role_noun,
    parse_member_seat_and_generation,
    stat_sig,
    workgroup_rank,
)
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    read_fast_initial_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.sessions.location import discover_managed_inner_session_dirs, session_logical_name
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.task import (
    ActiveClockWindow,
    read_task_active_windows,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_latest_task_revision
from forersi.workflow_runtimes.loader import discover_builtin_workflows
from forersi.workflow_runtimes.monitoring.activity_log import (
    ACTIVITY_LOG_FILENAME,
    ActivityRecord,
    normalize_role_activity_kind,
    read_activity_records,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.types import RoleActivityKind

type NodeLifecycleOutcome = Literal["mature", "retired", "rejected", "active"]

__all__ = [
    "ActivityLane",
    "ActivitySpan",
    "NodeLifecycleOutcome",
    "PauseSeam",
    "RoleActivityKind",
    "SessionActivityTimeline",
    "extract_session_activity_timeline",
]

_MAX_SINGLE_LANES = 10
_MAX_TWO_LAYER_LANES = 12
_MAX_CACHED_TIMELINES = 16
_CACHE_LOCK = threading.Lock()
_TIMELINE_CACHE: OrderedDict[
    tuple[Path, Path | None], tuple[tuple[object, ...], SessionActivityTimeline]
] = OrderedDict()


@dataclass(frozen=True, slots=True)
class ActivitySpan:
    """One active interval `[start_seconds, end_seconds]` on the session's pause-excluded clock."""

    start_seconds: float
    end_seconds: float
    kind: RoleActivityKind
    node_id: str | None = None
    node_outcome: NodeLifecycleOutcome | None = None
    is_background_compute: bool = False
    is_intervention: bool = False


@dataclass(frozen=True, slots=True)
class PauseSeam:
    """Collapsed offline pause/resume boundary recorded by `Task` in `runtime/task/elapsed.json`."""

    active_seconds: float
    wall_pause_seconds: float


@dataclass(frozen=True, slots=True)
class ActivityLane:
    """Time-aligned horizontal track for one member, folded pool tail, or configured-idle role."""

    lane_id: str
    label: str
    group_label: str
    role: str
    kind: RoleActivityKind
    spans: tuple[ActivitySpan, ...]
    active_work_seconds: float = 0.0
    turns: int = 0
    cost_usd: float = 0.0
    has_cost: bool = False
    intervention_count: int = 0
    is_configured_idle: bool = False


@dataclass(frozen=True, slots=True)
class SessionActivityTimeline:
    """Time-aligned multi-role activity timeline shared by `report.md` and `ProgressChartsView`."""

    end_seconds: float
    is_two_layer: bool = False
    outer_label: str = ""
    inner_label: str = ""
    lanes: tuple[ActivityLane, ...] = ()
    pause_seams: tuple[PauseSeam, ...] = ()
    cache_digest: str = ""

    @property
    def has_lanes(self) -> bool:
        return any(bool(ln.spans) for ln in self.lanes) and self.end_seconds > 0.0


@dataclass(slots=True)
class _Builder:
    workgroup: str
    agent: str
    role: str
    kind: RoleActivityKind
    spans: list[ActivitySpan] = field(default_factory=list)
    pre_clock_seconds: float = 0.0
    usage: TokenUsage = field(default_factory=TokenUsage)
    recorded_interventions: int = 0
    is_configured_idle: bool = False


@dataclass(frozen=True, slots=True)
class _Inputs:
    directory: Path
    items: tuple[ExplorationItem, ...]
    usage: SessionUsageSummary | None
    records: tuple[ActivityRecord, ...]
    end_seconds: float
    windows: tuple[ActiveClockWindow, ...]
    pause_seams: tuple[PauseSeam, ...]


def extract_session_activity_timeline(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    active_seconds: float | None = None,
    outer_session_directory: Path | None = None,
    is_zh: bool = False,
) -> SessionActivityTimeline:
    """Extract a read-only `SessionActivityTimeline` aligned strictly to `session_directory`'s clock."""
    primary_dir = session_directory.resolve()
    resolved_outer = (
        outer_session_directory.resolve()
        if outer_session_directory is not None and outer_session_directory.resolve() != primary_dir
        else None
    )
    inners = discover_managed_inner_session_dirs(primary_dir)
    q_clock = (
        int(active_seconds // 15.0) * 15
        if (active_seconds and active_seconds > 0.0)
        else (0 if active_seconds is not None else None)
    )
    sig = (
        is_zh,
        q_clock,
        _dir_stat_sig(primary_dir),
        _dir_stat_sig(resolved_outer) if resolved_outer is not None else None,
        tuple((d, _dir_stat_sig(d)) for d in inners),
    )
    cache_key = (primary_dir, resolved_outer)
    with _CACHE_LOCK:
        if (cached := _TIMELINE_CACHE.get(cache_key)) is not None and cached[0] == sig:
            _TIMELINE_CACHE.move_to_end(cache_key)
            return cached[1]

    primary = _load_inputs(primary_dir, items=items, usage=usage, explicit_active=active_seconds)
    timeline: SessionActivityTimeline | None = None
    if primary.end_seconds <= 0.0:
        timeline = SessionActivityTimeline(end_seconds=0.0)
    else:
        pair = (
            (primary_dir, tuple(inners[-2:]))
            if inners
            else (
                (resolved_outer, (primary_dir,))
                if (resolved_outer and resolved_outer.is_dir())
                else None
            )
        )
        if pair is not None:
            timeline = _assemble_two_layer(
                primary, outer_dir=pair[0], inner_dirs=pair[1], is_zh=is_zh
            )
        if timeline is None:
            lanes = _extract_lanes(
                primary,
                target_end=primary.end_seconds,
                project=lambda s: max(0.0, min(primary.end_seconds, s)),
                group_label="",
                keep_short_coord=False,
            )
            bounded = tuple(_bound_lanes(lanes, max_lanes=_MAX_SINGLE_LANES, is_zh=is_zh))
            timeline = SessionActivityTimeline(
                end_seconds=primary.end_seconds,
                lanes=bounded,
                pause_seams=primary.pause_seams,
                cache_digest=_visual_digest(
                    bounded, primary.pause_seams, end_seconds=primary.end_seconds, is_zh=is_zh
                ),
            )

    with _CACHE_LOCK:
        _TIMELINE_CACHE[cache_key] = (sig, timeline)
        _TIMELINE_CACHE.move_to_end(cache_key)
        while len(_TIMELINE_CACHE) > _MAX_CACHED_TIMELINES:
            _TIMELINE_CACHE.popitem(last=False)
    return timeline


def _assemble_two_layer(
    target: _Inputs, *, outer_dir: Path, inner_dirs: Sequence[Path], is_zh: bool
) -> SessionActivityTimeline | None:
    def _inp(d: Path) -> _Inputs:
        return target if d == target.directory else _load_inputs(d)

    def _proj(src: _Inputs, *, is_inner: bool) -> Callable[[float], float]:
        if src.directory == target.directory:
            return lambda s: max(0.0, min(target.end_seconds, s))
        return _cross_projector(
            src.end_seconds, src.windows, target.end_seconds, target.windows, is_inner=is_inner
        )

    o_inp = _inp(outer_dir)
    o_lanes = _extract_lanes(
        o_inp,
        target_end=target.end_seconds,
        project=_proj(o_inp, is_inner=False),
        group_label="外层工作流" if is_zh else "outer",
        keep_short_coord=True,
    )
    i_lanes: list[ActivityLane] = []
    for idir in inner_dirs:
        i_inp = _inp(idir)
        i_lanes.extend(
            _extract_lanes(
                i_inp,
                target_end=target.end_seconds,
                project=_proj(i_inp, is_inner=True),
                group_label=session_logical_name(idir),
                keep_short_coord=False,
            )
        )
    if not o_lanes or not i_lanes:
        return None
    kept_o = _bound_lanes(o_lanes, max_lanes=4, is_zh=is_zh)
    kept_i = _bound_lanes(
        i_lanes, max_lanes=max(4, _MAX_TWO_LAYER_LANES - len(kept_o)), is_zh=is_zh
    )
    combined = tuple([*kept_o, *kept_i])
    olbl, ilbl = session_logical_name(outer_dir), session_logical_name(inner_dirs[-1])
    return SessionActivityTimeline(
        end_seconds=target.end_seconds,
        is_two_layer=True,
        outer_label=olbl,
        inner_label=ilbl,
        lanes=combined,
        pause_seams=target.pause_seams,
        cache_digest=_visual_digest(
            combined,
            target.pause_seams,
            end_seconds=target.end_seconds,
            is_two_layer=True,
            outer_label=olbl,
            inner_label=ilbl,
            is_zh=is_zh,
        ),
    )


def _load_inputs(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    explicit_active: float | None = None,
) -> _Inputs:
    if items is not None:
        own_items = tuple(items)
    elif (session_dir / "explorations" / "lineage.sqlite3").is_file():
        own_items = ()
        with suppress(OSError, sqlite3.Error, ValueError, TypeError):
            own_items = tuple(ExplorationPool(session_dir, read_only=True).list())
    else:
        own_items = ()

    own_usage = usage
    if own_usage is None or own_usage.is_empty:
        own_usage = read_fast_initial_session_usage(session_dir, items=own_items)
        if own_usage is None:
            with suppress(OSError, sqlite3.Error, ValueError):
                if not (c := collect_session_usage(session_dir, items=own_items)).is_empty:
                    own_usage = c
            own_usage = own_usage or usage

    records = list(read_activity_records(session_dir))
    for b in discover_session_subworkflows(session_dir):
        if b.directory.is_dir() and b.directory != session_dir:
            for r in read_activity_records(b.directory):
                qwg = r.workgroup if b.name.startswith("sidecar-") else f"{b.name}/{r.workgroup}"
                records.append(replace(r, workgroup=qwg))
    rec_tuple = tuple(records)

    saved_elapsed, windows = read_task_active_windows(session_dir)
    max_item = max(
        (
            float(v)
            for it in own_items
            for v in (
                it.started_at_seconds,
                it.measured_at_seconds,
                it.completed_at_seconds,
                *(s.measured_at_seconds for s in it.prior_stage_evaluations),
            )
            if v is not None
        ),
        default=0.0,
    )
    end_sec = max(
        explicit_active or 0.0,
        float(own_usage.active_seconds) if (own_usage and own_usage.active_seconds) else 0.0,
        saved_elapsed or 0.0,
        max_item,
        max((r.end_seconds for r in rec_tuple), default=0.0),
        max((w.end_elapsed for w in windows), default=0.0),
    )
    min_pause = max(60.0, end_sec * 0.10)
    seams = tuple(
        PauseSeam(
            round(windows[i - 1].end_elapsed, 2),
            round(windows[i].wall_start - windows[i - 1].wall_end, 1),
        )
        for i in range(1, len(windows))
        if (windows[i].wall_start - windows[i - 1].wall_end) >= min_pause
        and (end_sec * 0.02) <= windows[i - 1].end_elapsed <= (end_sec * 0.98)
    )
    return _Inputs(session_dir, own_items, own_usage, rec_tuple, end_sec, windows, seams)


def _extract_lanes(
    inp: _Inputs,
    *,
    target_end: float,
    project: Callable[[float], float],
    group_label: str,
    keep_short_coord: bool,
) -> list[ActivityLane]:
    role_kinds, states = _read_role_kinds_and_states(inp.directory)
    role_lookup = {r.lower(): r for r in role_kinds}
    declared_lower = {r.lower(): k for r, k in role_kinds.items()}
    builders: dict[tuple[str, str], _Builder] = {}

    def _rkind(
        role: str, *, explicit: RoleActivityKind | None = None, fb: RoleActivityKind = "working"
    ) -> RoleActivityKind:
        return explicit if explicit is not None else declared_lower.get(role.lower(), fb)

    def _ensure(
        wg: str,
        ag: str,
        *,
        role: str = "",
        explicit: RoleActivityKind | None = None,
        fb: RoleActivityKind = "working",
    ) -> _Builder:
        nwg = (
            wg.split("/", 1)[1]
            if ("/" in wg.strip() and wg.strip().split("/", 1)[0].startswith("sidecar-"))
            else wg.strip()
        )
        if ag == AUTO_EVAL_AGENT_NAME:
            nwg, ag, role, fb = (
                "experimenters",
                AUTO_EVAL_AGENT_NAME,
                role or "Experimenter",
                "measuring",
            )
        r_role = role or infer_role_name(ag, role_lookup)
        r_kind = _rkind(r_role, explicit=explicit, fb=fb)
        if (b := builders.get((nwg, ag))) is None:
            b = builders[(nwg, ag)] = _Builder(nwg, ag, r_role, r_kind)
        else:
            if explicit is not None:
                b.kind = explicit
            elif b.kind == "working" and fb != "working" and b.role.lower() not in declared_lower:
                b.kind = fb
            if role and b.role == infer_role_name(ag, {}):
                b.role, b.kind = role, _rkind(role, explicit=explicit, fb=b.kind)
        return b

    if inp.usage is not None:
        for m in inp.usage.members:
            b = _ensure(m.workgroup, m.agent, role=m.role)
            b.usage = b.usage.add(m.usage)

    has_live = False
    for st in states:
        wg, ag = str(st.get("workgroup") or "").strip(), str(st.get("agent") or "").strip()
        if not wg or not ag:
            continue
        ek = (
            normalize_role_activity_kind(st["activity_kind"])
            if isinstance(st.get("activity_kind"), str)
            else None
        )
        b = _ensure(wg, ag, role=str(st.get("role") or "").strip(), explicit=ek)
        ts = st.get("turn_started_at_seconds")
        if (
            str(st.get("state") or "").lower() == "running"
            and isinstance(ts, int | float)
            and inp.end_seconds > float(ts)
        ):
            has_live = True
            items_raw = st.get("item_ids")
            nid = (
                str(items_raw[0]).strip().lstrip("#")
                if isinstance(items_raw, list) and items_raw and str(items_raw[0]).strip()
                else None
            )
            p0, p1 = project(float(ts)), project(inp.end_seconds)
            if p1 > p0:
                b.spans.append(ActivitySpan(p0, p1, b.kind, node_id=nid))

    has_struct = bool(inp.records) or has_live
    outcomes: dict[str, NodeLifecycleOutcome] = {}
    leases: dict[str, list[ActivitySpan]] = defaultdict(list)

    def _split_ref(raw: str, default_role: str) -> tuple[str, str]:
        cleaned = raw.strip()
        wg, ag = cleaned.rsplit("/", 1) if "/" in cleaned else ("", cleaned)
        ag = ag.strip()
        if ag == AUTO_EVAL_AGENT_NAME:
            return ("experimenters", AUTO_EVAL_AGENT_NAME)
        if wg.strip():
            nwg = (
                wg.split("/", 1)[1]
                if wg.strip().split("/", 1)[0].startswith("sidecar-")
                else wg.strip()
            )
            return (nwg, ag)
        return next(
            ((k_wg, k_ag) for k_wg, k_ag in builders if k_ag == ag), (default_role.lower(), ag)
        )

    for it in inp.items:
        if (eid := it.exploration_id) is None:
            continue
        out: NodeLifecycleOutcome = (
            it.status if it.status in ("mature", "rejected", "retired") else "active"
        )
        outcomes[eid] = out
        t_start = (
            project(float(it.started_at_seconds)) if it.started_at_seconds is not None else None
        )
        t_meas = (
            project(float(it.measured_at_seconds)) if it.measured_at_seconds is not None else None
        )
        if it.experimenter_name:
            ewg, eag = _split_ref(it.experimenter_name, "Experimenter")
            _ensure(ewg, eag, fb="measuring")
            for stg in it.prior_stage_evaluations:
                if (
                    stg.measured_at_seconds is not None
                    and (sd := stg.effective_duration_seconds()) > 0
                ):
                    s0, s1 = (
                        project(max(0.0, float(stg.measured_at_seconds) - float(sd))),
                        project(float(stg.measured_at_seconds)),
                    )
                    if s1 > s0:
                        leases[eag].append(ActivitySpan(s0, s1, "measuring", eid, out, True))
            for rt in it.prior_retry_evaluations:
                if rt.measured_at_seconds is not None and rt.duration_seconds > 0:
                    r0, r1 = (
                        project(
                            max(0.0, float(rt.measured_at_seconds) - float(rt.duration_seconds))
                        ),
                        project(float(rt.measured_at_seconds)),
                    )
                    if r1 > r0:
                        leases[eag].append(ActivitySpan(r0, r1, "measuring", eid, out, True))
            dur = float(it.current_experiment_seconds())
            if t_meas is not None and (dur > 0.0 or (has_struct and t_start is not None)):
                l0 = (
                    project(max(0.0, float(it.measured_at_seconds or 0.0) - dur))
                    if dur > 0.0
                    else (t_start if t_start is not None else t_meas)
                )
                if t_meas > l0:
                    leases[eag].append(ActivitySpan(l0, t_meas, "measuring", eid, out, True))
            elif (
                has_struct
                and it.status == "experimenting"
                and t_start is not None
                and target_end > t_start
            ):
                leases[eag].append(
                    ActivitySpan(t_start, target_end, "measuring", eid, "active", True)
                )

    if has_struct:
        for rec in inp.records:
            inline = rec.step == "inline_fast_screen"
            b = _ensure(
                rec.workgroup,
                rec.agent,
                role=rec.role,
                explicit=None if inline else rec.kind,
                fb="working" if inline else rec.kind,
            )
            p0, p1 = project(rec.start_seconds), project(rec.end_seconds)
            b.pre_clock_seconds += max(0.0, rec.pre_clock_seconds)
            if p1 > p0:
                nid = rec.node_ids[0] if rec.node_ids else None
                b.recorded_interventions += int(rec.is_intervention)
                b.spans.append(
                    ActivitySpan(
                        p0,
                        p1,
                        rec.kind,
                        nid,
                        outcomes.get(nid) if nid else None,
                        False,
                        rec.is_intervention,
                    )
                )
        active_roles = {
            b.role.lower()
            for b in builders.values()
            if b.spans or b.usage.turns > 0 or leases.get(b.agent)
        }
        for role_name in _read_configured_roles(inp.directory):
            if role_name.lower() not in active_roles and _rkind(role_name) != "coordinating":
                _ensure(
                    role_name.lower(), role_name.lower(), role=role_name
                ).is_configured_idle = True
    else:
        for it in inp.items:
            if (
                it.exploration_id
                and it.explorer_name
                and it.started_at_seconds is not None
                and it.completed_at_seconds is not None
                and it.completed_at_seconds > it.started_at_seconds
            ):
                ex_wg, ex_ag = _split_ref(it.explorer_name, "Explorer")
                b = _ensure(ex_wg, ex_ag)
                p0, p1 = (
                    project(float(it.started_at_seconds)),
                    project(float(it.completed_at_seconds)),
                )
                if p1 > p0:
                    b.spans.append(
                        ActivitySpan(
                            p0, p1, b.kind, it.exploration_id, outcomes.get(it.exploration_id)
                        )
                    )

    lanes: list[ActivityLane] = []
    for (wg, ag), b in builders.items():
        fg = _flatten_spans(b.spans)
        bg = _flatten_spans(leases[ag]) if (b.kind == "measuring" and ag in leases) else ()
        all_sp = (*bg, *fg)
        if not all_sp and b.pre_clock_seconds <= 0.0 and not b.is_configured_idle:
            continue
        if (
            b.kind == "coordinating"
            and not keep_short_coord
            and len(builders) >= 5
            and (
                ((fg[-1].end_seconds - fg[0].start_seconds) if fg else 0.0) + b.pre_clock_seconds
                <= inp.end_seconds * 0.03
            )
        ):
            continue
        fg_work = sum(max(0.0, s.end_seconds - s.start_seconds) for s in fg) + b.pre_clock_seconds
        bg_work = sum(max(0.0, s.end_seconds - s.start_seconds) for s in bg)
        lanes.append(
            ActivityLane(
                lane_id=f"{group_label}:{wg}/{ag}" if group_label else f"{wg}/{ag}",
                label=ag,
                group_label=group_label,
                role=b.role,
                kind=b.kind,
                spans=all_sp,
                active_work_seconds=round(max(fg_work, bg_work), 1),
                turns=b.usage.turns,
                cost_usd=b.usage.cost_usd,
                has_cost=b.usage.has_cost,
                intervention_count=max(
                    b.recorded_interventions, sum(1 for s in fg if s.is_intervention)
                ),
                is_configured_idle=b.is_configured_idle,
            )
        )
    if not any(bool(ln.spans) for ln in lanes):
        return []
    merged = _merge_seat_generations(lanes)
    merged.sort(key=_lane_sort_key)
    return merged


def _read_role_kinds_and_states(
    session_dir: Path,
) -> tuple[dict[str, RoleActivityKind], list[Mapping[str, Any]]]:
    kinds: dict[str, RoleActivityKind] = {"Coordinator": "coordinating"}
    members: list[Mapping[str, Any]] = []
    if isinstance(
        wf := read_json_object(session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json"),
        Mapping,
    ):
        builtins = discover_builtin_workflows()
        for rk in (wf.get("workflow_spec"), wf.get("workflow_name")):
            if (k := str(rk or "").strip()) and (decl := builtins.get(k)) is not None:
                with suppress(Exception):
                    kinds.update(pkgutil.resolve_name(decl.target).declared_role_activity_kinds())
                    break
    scan_dirs = [
        session_dir,
        *(
            b.directory
            for b in discover_session_subworkflows(session_dir)
            if b.directory.is_dir() and b.directory != session_dir
        ),
    ]
    for sdir in scan_dirs:
        raw = read_json_object(sdir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
        if not isinstance(raw, Mapping):
            continue
        if isinstance(rm := raw.get("role_activity_kinds"), Mapping):
            for rn, rk in rm.items():
                if isinstance(rn, str) and rn.strip():
                    kinds[rn.strip()] = normalize_role_activity_kind(rk)
        if isinstance(ml := raw.get("members"), list):
            for e in ml:
                if isinstance(e, Mapping):
                    if (
                        isinstance(rl := e.get("role"), str)
                        and rl.strip()
                        and isinstance(ak := e.get("activity_kind"), str)
                    ):
                        kinds.setdefault(rl.strip(), normalize_role_activity_kind(ak))
                    if sdir == session_dir or sdir.name.startswith("sidecar-"):
                        members.append(e)
    return kinds, members


def _cross_projector(
    src_end: float,
    src_wins: Sequence[ActiveClockWindow],
    dst_end: float,
    dst_wins: Sequence[ActiveClockWindow],
    *,
    is_inner: bool,
) -> Callable[[float], float]:
    if not src_wins or not dst_wins:
        offset = max(0.0, dst_end - src_end) if is_inner else -max(0.0, src_end - dst_end)
        return lambda s: max(0.0, min(dst_end, s + offset))

    def _project(src_el: float) -> float:
        clamped, wall = max(0.0, src_el), src_wins[-1].wall_end
        for w in src_wins:
            if clamped <= w.end_elapsed:
                frac = max(
                    0.0,
                    min(
                        1.0,
                        (clamped - w.start_elapsed) / max(1e-6, w.end_elapsed - w.start_elapsed),
                    ),
                )
                wall = w.wall_start + frac * max(0.0, w.wall_end - w.wall_start)
                break
        if wall <= dst_wins[0].wall_start:
            return 0.0
        for i, dw in enumerate(dst_wins):
            if wall <= dw.wall_end:
                if wall <= dw.wall_start:
                    return dw.start_elapsed
                frac = max(
                    0.0, min(1.0, (wall - dw.wall_start) / max(1e-6, dw.wall_end - dw.wall_start))
                )
                return max(
                    0.0,
                    min(
                        dst_end,
                        dw.start_elapsed + frac * max(0.0, dw.end_elapsed - dw.start_elapsed),
                    ),
                )
            if i + 1 < len(dst_wins) and wall < dst_wins[i + 1].wall_start:
                return dst_wins[i + 1].start_elapsed
        return dst_end

    return _project


def _read_configured_roles(session_dir: Path) -> list[str]:
    payload = read_latest_task_revision(session_dir)
    team = payload.get("agent_team") if isinstance(payload, Mapping) else None
    roles = team.get("roles") if isinstance(team, Mapping) else None
    if not isinstance(roles, Mapping):
        return []
    return [
        rn.strip()
        for rn, allocs in roles.items()
        if isinstance(rn, str)
        and rn.strip()
        and (
            not isinstance(allocs, list)
            or not allocs
            or any(isinstance(a, Mapping) and a.get("quota") != 0 for a in allocs)
        )
    ]


def _merge_seat_generations(lanes: Sequence[ActivityLane]) -> list[ActivityLane]:
    bare = {(ln.lane_id.rsplit("/", 1)[0], ln.label) for ln in lanes}
    seats: dict[tuple[str, str, int], list[ActivityLane]] = defaultdict(list)
    for ln in lanes:
        wg = ln.lane_id.rsplit("/", 1)[0]
        stem, seat, gen = parse_member_seat_and_generation(ln.label)
        if gen == 1 and seat > 0 and (wg, stem) in bare:
            seat = 0
        seats[(wg, stem, seat)].append(ln)
    merged: list[ActivityLane] = []
    for (_, stem, seat), gens in seats.items():
        if len(gens) == 1:
            merged.append(gens[0])
            continue
        bg = [s for g in gens for s in g.spans if s.is_background_compute]
        fg = [s for g in gens for s in g.spans if not s.is_background_compute]
        merged.append(
            replace(
                gens[0],
                label=f"{stem}-{seat}" if seat > 0 else stem,
                spans=(*_flatten_spans(bg), *_flatten_spans(fg)),
                active_work_seconds=round(sum(g.active_work_seconds for g in gens), 1),
                turns=sum(g.turns for g in gens),
                cost_usd=sum(g.cost_usd for g in gens),
                has_cost=any(g.has_cost for g in gens),
                intervention_count=sum(g.intervention_count for g in gens),
                is_configured_idle=False,
            )
        )
    return merged


def _flatten_spans(spans: Sequence[ActivitySpan]) -> tuple[ActivitySpan, ...]:
    def _style(s: ActivitySpan) -> tuple[object, ...]:
        return (s.kind, s.node_id, s.node_outcome, s.is_background_compute, s.is_intervention)

    ordered = sorted(
        (s for s in spans if s.end_seconds > s.start_seconds + 1e-4),
        key=lambda s: (round(s.start_seconds, 3), -int(s.is_intervention), -s.end_seconds),
    )
    out: list[ActivitySpan] = []
    for sp in ordered:
        tails: list[ActivitySpan] = []
        while out and out[-1].end_seconds > sp.start_seconds + 1e-3:
            prev = out.pop()
            if _style(prev) == _style(sp):
                sp = replace(
                    prev,
                    start_seconds=min(prev.start_seconds, sp.start_seconds),
                    end_seconds=max(prev.end_seconds, sp.end_seconds),
                )
                continue
            if prev.start_seconds < sp.start_seconds - 1e-3:
                out.append(replace(prev, end_seconds=sp.start_seconds))
            if prev.end_seconds > sp.end_seconds + 1e-3:
                tails.append(replace(prev, start_seconds=sp.end_seconds))
        if out and sp.start_seconds <= out[-1].end_seconds + 1e-3 and _style(out[-1]) == _style(sp):
            out[-1] = replace(out[-1], end_seconds=max(out[-1].end_seconds, sp.end_seconds))
        else:
            s0 = max(sp.start_seconds, out[-1].end_seconds) if out else sp.start_seconds
            if sp.end_seconds > s0 + 1e-4:
                out.append(replace(sp, start_seconds=s0))
        out.extend(reversed(tails))
    return tuple(out)


def _lane_sort_key(lane: ActivityLane) -> tuple[int, str, int, int, str]:
    order: dict[RoleActivityKind, int] = {
        "coordinating": 0,
        "supervising": 1,
        "working": 2,
        "measuring": 3,
        "reviewing": 4,
        "oversight": 5,
    }
    stem, seat, gen = parse_member_seat_and_generation(lane.label)
    return (
        order.get(lane.kind, 6 + workgroup_rank(lane.lane_id.split("/", 1)[0])),
        stem,
        seat,
        gen,
        lane.label,
    )


def _bound_lanes(
    lanes: Sequence[ActivityLane], *, max_lanes: int, is_zh: bool
) -> list[ActivityLane]:
    result = list(lanes)
    if len(result) <= max_lanes:
        return result
    by_role: dict[tuple[str, str], list[ActivityLane]] = defaultdict(list)
    for ln in result:
        by_role[(ln.group_label, ln.role)].append(ln)
    while len(result) > max_lanes:
        lkey, grp = max(by_role.items(), key=lambda kv: len(kv[1]))
        if len(grp) <= 2:
            break
        keep_n = min(4, max(1, len(grp) - (len(result) - max_lanes) - 1))
        kept_ids = {
            ln.lane_id
            for ln in sorted(
                grp, key=lambda x: (x.active_work_seconds, x.cost_usd, x.turns), reverse=True
            )[:keep_n]
        }
        tail = [ln for ln in grp if ln.lane_id not in kept_ids]
        if len(tail) <= 1:
            break
        sample = tail[0]
        stem = AGENT_NUMBER_SUFFIX_RE.sub("", sample.label) or sample.role.lower()
        folded = ActivityLane(
            lane_id=f"{sample.group_label}:folded-{sample.role.lower()}",
            label=f"其余 {len(tail)} 名{localize_role_noun(sample.role or stem, 'zh')}"
            if is_zh
            else f"{stem} (+{len(tail)})",
            group_label=sample.group_label,
            role=sample.role,
            kind=sample.kind,
            spans=_flatten_spans(
                [
                    ActivitySpan(s.start_seconds, s.end_seconds, sample.kind)
                    for ln in tail
                    for s in ln.spans
                    if not s.is_background_compute
                ]
            ),
            active_work_seconds=round(sum(ln.active_work_seconds for ln in tail), 1),
            turns=sum(ln.turns for ln in tail),
            cost_usd=sum(ln.cost_usd for ln in tail),
            has_cost=any(ln.has_cost for ln in tail),
            intervention_count=sum(ln.intervention_count for ln in tail),
        )
        by_role[lkey] = [*[ln for ln in grp if ln.lane_id in kept_ids], folded]
        tail_ids = {ln.lane_id for ln in tail}
        first_pos = next(i for i, ln in enumerate(result) if ln.lane_id in (kept_ids | tail_ids))
        result = [ln for ln in result if ln.lane_id not in tail_ids]
        result.insert(
            max(
                (i + 1 for i, ln in enumerate(result) if ln.lane_id in kept_ids), default=first_pos
            ),
            folded,
        )
    return result[:max_lanes]


def _visual_digest(
    lanes: Sequence[ActivityLane],
    seams: Sequence[PauseSeam],
    *,
    end_seconds: float,
    is_two_layer: bool = False,
    outer_label: str = "",
    inner_label: str = "",
    is_zh: bool = False,
) -> str:
    if not lanes:
        return ""
    hb = (
        max(30, int(end_seconds // 30) * 30)
        if end_seconds < 120
        else (
            max(120, int(end_seconds // 120) * 120)
            if end_seconds < 7200
            else max(7200, int(end_seconds // 600) * 600)
        )
    )
    sq = 5.0 if end_seconds < 120 else (15.0 if end_seconds < 7200 else max(30.0, hb / 240.0))
    payload = (
        is_zh,
        is_two_layer,
        outer_label,
        inner_label,
        hb,
        tuple((round(sm.active_seconds / sq), round(sm.wall_pause_seconds / 60)) for sm in seams),
        tuple(
            (
                ln.lane_id,
                ln.label,
                ln.kind,
                ln.is_configured_idle,
                ln.intervention_count,
                round(ln.active_work_seconds / sq),
                round(ln.cost_usd, 2),
                tuple(
                    (
                        round(min(s.start_seconds, hb) / sq),
                        round(min(s.end_seconds, hb) / sq),
                        s.kind,
                        s.node_id,
                        s.node_outcome,
                        s.is_background_compute,
                        s.is_intervention,
                    )
                    for s in ln.spans
                    if s.start_seconds <= hb
                ),
            )
            for ln in lanes
        ),
    )
    return hashlib.blake2s(repr(payload).encode("utf-8"), digest_size=8).hexdigest()


def _dir_stat_sig(session_dir: Path) -> tuple[object, ...]:
    rt = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    keys = (
        rt / ACTIVITY_LOG_FILENAME,
        rt / "usage.json",
        rt / "agent_states.json",
        rt / "workflow.json",
        rt / "subworkflows.json",
        rt / "workflow" / "checkpoint.json",
        rt / "task" / "elapsed.json",
        session_dir / "explorations" / "lineage.sqlite3",
        session_dir / "explorations" / "lineage.sqlite3-wal",
    )
    subs: list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]] = []
    if (sr := session_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).is_dir():
        with suppress(OSError):
            for c in sorted(sr.iterdir()):
                if c.is_dir():
                    subs.append(
                        (
                            c.name,
                            stat_sig(c / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVITY_LOG_FILENAME),
                            stat_sig(c / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"),
                        )
                    )
    return (tuple(stat_sig(p) for p in keys), tuple(subs))
