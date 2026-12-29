# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner per-member activity timeline model and structured runtime ledger assembly.

Assembles `SessionActivityTimeline` strictly from structured runtime-owned contracts without
parsing `workflow.log` prose, reading private harness JSONL transcripts, or dynamically importing
external `workflow.py` files:
  1. `runtime/activity.jsonl` (`workflow_runtimes.activity_log`) + live `turn_started_at_seconds`
     in `runtime/agent_states.json`: exact `[start_seconds, end_seconds]` intervals and node
     bindings recorded by `BaseAgent` on the pause-excluded active clock.
  2. `role_activity_kinds` in `runtime/agent_states.json` (with built-in workflow declaration
     lookup for older sessions): workflow-declared `RoleActivityKind` per role.
  3. `runtime/task/elapsed.json` (`read_task_active_windows`) and `read_latest_task_revision`:
     active clock horizon, offline pause/resume boundaries, cross-layer `rsi-default` active-clock
     projection, and read-only configured roles with zero runs.
  4. `ExplorationPool` (`lineage.sqlite3`) and `SessionUsageSummary` (`agent_runtimes.usage`):
     node settlement outcomes, benchmark compute-lease windows, per-member turns/USD spend, and
     strictly recorded node-interval fallback when `runtime/activity.jsonl` is absent.
"""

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
from forersi.sessions.location import (
    discover_managed_inner_session_dirs,
    session_logical_name,
)
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.task import (
    ActiveClockWindow,
    read_task_active_windows,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_latest_task_revision
from forersi.workflow_runtimes.monitoring.activity_log import (
    ACTIVITY_LOG_FILENAME,
    ActivityRecord,
    normalize_role_activity_kind,
    read_activity_records,
)
from forersi.workflow_runtimes.runtime.loader import discover_builtin_workflows
from forersi.workflow_runtimes.runtime.subworkflows import discover_session_subworkflows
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

_MAX_SINGLE_LAYER_LANES = 10
_MAX_TWO_LAYER_LANES = 12
_MAX_INDIVIDUAL_POOL_MEMBERS_WHEN_FOLDING = 4
_MAX_CACHED_TIMELINES = 128

_TIMELINE_CACHE_LOCK = threading.Lock()
_TIMELINE_CACHE: OrderedDict[
    tuple[Path, Path | None],
    tuple[tuple[object, ...], SessionActivityTimeline],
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
        """Return `True` when at least one timed activity lane is present."""
        return any(bool(ln.spans) for ln in self.lanes) and self.end_seconds > 0.0


@dataclass(slots=True)
class _MemberTimelineBuilder:
    """Accumulates structured spans, usage, and recorded pulse counts for `(workgroup, agent)`."""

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
class _LoadedSessionInputs:
    """Preloaded structured runtime artifacts and clock horizon for one session directory."""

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
    """Extract a cached `SessionActivityTimeline` aligned strictly to `session_directory`'s clock."""
    primary_dir = session_directory.resolve()
    resolved_outer = (
        outer_session_directory.resolve()
        if outer_session_directory is not None and outer_session_directory.resolve() != primary_dir
        else None
    )
    managed_inners = discover_managed_inner_session_dirs(primary_dir)
    quantized_clock = (
        int(active_seconds // 15.0) * 15
        if (active_seconds is not None and active_seconds > 0.0)
        else (0 if active_seconds is not None else None)
    )
    sig = (
        is_zh,
        quantized_clock,
        _single_dir_stat_signature(primary_dir),
        _single_dir_stat_signature(resolved_outer) if resolved_outer is not None else None,
        tuple((d, _single_dir_stat_signature(d)) for d in managed_inners),
    )
    cache_key = (primary_dir, resolved_outer)
    with _TIMELINE_CACHE_LOCK:
        cached = _TIMELINE_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            _TIMELINE_CACHE.move_to_end(cache_key)
            return cached[1]

    primary = _load_session_inputs(
        primary_dir,
        items=items,
        usage=usage,
        explicit_active_seconds=active_seconds,
    )
    timeline: SessionActivityTimeline | None = None
    if primary.end_seconds <= 0.0:
        timeline = SessionActivityTimeline(end_seconds=0.0)
    else:
        two_layer_pair = (
            (primary_dir, tuple(managed_inners[-2:]))
            if managed_inners
            else (
                (resolved_outer, (primary_dir,))
                if (resolved_outer is not None and resolved_outer.is_dir())
                else None
            )
        )
        if two_layer_pair is not None:
            timeline = _assemble_two_layer_timeline(
                target=primary,
                outer_dir=two_layer_pair[0],
                inner_dirs=two_layer_pair[1],
                is_zh=is_zh,
            )
        if timeline is None:
            single_lanes = _extract_session_lanes(
                primary,
                target_end=primary.end_seconds,
                project_time=lambda sec: max(0.0, min(primary.end_seconds, sec)),
                group_label="",
                keep_short_coordinator=False,
            )
            bounded = tuple(
                _bound_lane_pool_count(single_lanes, max_lanes=_MAX_SINGLE_LAYER_LANES, is_zh=is_zh)
            )
            timeline = SessionActivityTimeline(
                end_seconds=primary.end_seconds,
                lanes=bounded,
                pause_seams=primary.pause_seams,
                cache_digest=_visual_timeline_digest(
                    bounded,
                    primary.pause_seams,
                    end_seconds=primary.end_seconds,
                    is_zh=is_zh,
                ),
            )

    with _TIMELINE_CACHE_LOCK:
        _TIMELINE_CACHE[cache_key] = (sig, timeline)
        _TIMELINE_CACHE.move_to_end(cache_key)
        while len(_TIMELINE_CACHE) > _MAX_CACHED_TIMELINES:
            _TIMELINE_CACHE.popitem(last=False)
    return timeline


def _assemble_two_layer_timeline(
    *,
    target: _LoadedSessionInputs,
    outer_dir: Path,
    inner_dirs: Sequence[Path],
    is_zh: bool,
) -> SessionActivityTimeline | None:
    """Project `outer_dir` and `inner_dirs` onto `target`'s active clock and bound both pools."""

    def inputs_for(sdir: Path) -> _LoadedSessionInputs:
        return target if sdir == target.directory else _load_session_inputs(sdir)

    def projector_for(src: _LoadedSessionInputs, *, src_is_inner: bool) -> Callable[[float], float]:
        if src.directory == target.directory:
            return lambda sec: max(0.0, min(target.end_seconds, sec))
        return _build_cross_session_projector(
            src_end=src.end_seconds,
            src_windows=src.windows,
            dst_end=target.end_seconds,
            dst_windows=target.windows,
            src_is_inner=src_is_inner,
        )

    outer_inputs = inputs_for(outer_dir)
    outer_lanes = _extract_session_lanes(
        outer_inputs,
        target_end=target.end_seconds,
        project_time=projector_for(outer_inputs, src_is_inner=False),
        group_label="外层工作流" if is_zh else "outer",
        keep_short_coordinator=True,
    )
    inner_lanes: list[ActivityLane] = []
    for inner_dir in inner_dirs:
        in_inputs = inputs_for(inner_dir)
        inner_lanes.extend(
            _extract_session_lanes(
                in_inputs,
                target_end=target.end_seconds,
                project_time=projector_for(in_inputs, src_is_inner=True),
                group_label=session_logical_name(inner_dir),
                keep_short_coordinator=False,
            )
        )

    if not outer_lanes or not inner_lanes:
        return None

    kept_outer = _bound_lane_pool_count(outer_lanes, max_lanes=4, is_zh=is_zh)
    kept_inner = _bound_lane_pool_count(
        inner_lanes,
        max_lanes=max(4, _MAX_TWO_LAYER_LANES - len(kept_outer)),
        is_zh=is_zh,
    )
    combined = tuple([*kept_outer, *kept_inner])
    outer_lbl = session_logical_name(outer_dir)
    inner_lbl = session_logical_name(inner_dirs[-1])
    return SessionActivityTimeline(
        end_seconds=target.end_seconds,
        is_two_layer=True,
        outer_label=outer_lbl,
        inner_label=inner_lbl,
        lanes=combined,
        pause_seams=target.pause_seams,
        cache_digest=_visual_timeline_digest(
            combined,
            target.pause_seams,
            end_seconds=target.end_seconds,
            is_two_layer=True,
            outer_label=outer_lbl,
            inner_label=inner_lbl,
            is_zh=is_zh,
        ),
    )


def _load_session_inputs(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
    usage: SessionUsageSummary | None = None,
    explicit_active_seconds: float | None = None,
) -> _LoadedSessionInputs:
    """Load read-only pool items, usage, activity ledger, and active-clock horizon for `session_dir`."""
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
                collected = collect_session_usage(session_dir, items=own_items)
                if not collected.is_empty:
                    own_usage = collected
            if own_usage is None:
                own_usage = usage

    own_records = _collect_structured_records(session_dir)
    own_end, own_windows, own_seams = _resolve_session_clock_horizon(
        session_dir,
        items=own_items,
        usage=own_usage,
        records=own_records,
        explicit_active_seconds=explicit_active_seconds,
    )
    return _LoadedSessionInputs(
        directory=session_dir,
        items=own_items,
        usage=own_usage,
        records=own_records,
        end_seconds=own_end,
        windows=own_windows,
        pause_seams=own_seams,
    )


def _extract_session_lanes(
    inputs: _LoadedSessionInputs,
    *,
    target_end: float,
    project_time: Callable[[float], float],
    group_label: str,
    keep_short_coordinator: bool,
) -> list[ActivityLane]:
    """Assemble sorted `ActivityLane`s containing strictly recorded timestamps."""
    session_dir = inputs.directory
    own_end = inputs.end_seconds
    role_kinds, member_states = _read_declared_role_kinds_and_states(session_dir)
    role_name_lookup = {r.lower(): r for r in role_kinds}
    declared_roles_lower = {r.lower(): k for r, k in role_kinds.items()}
    builders: dict[tuple[str, str], _MemberTimelineBuilder] = {}

    def resolve_kind(
        role: str,
        *,
        explicit_kind: RoleActivityKind | None = None,
        fallback_kind: RoleActivityKind = "working",
    ) -> RoleActivityKind:
        if explicit_kind is not None:
            return explicit_kind
        return declared_roles_lower.get(role.lower(), fallback_kind)

    def ensure_builder(
        workgroup: str,
        agent: str,
        *,
        role: str = "",
        explicit_kind: RoleActivityKind | None = None,
        fallback_kind: RoleActivityKind = "working",
    ) -> _MemberTimelineBuilder:
        norm_wg = _normalize_workgroup_key(workgroup)
        if agent == AUTO_EVAL_AGENT_NAME:
            norm_wg, agent = "experimenters", AUTO_EVAL_AGENT_NAME
            role = role or "Experimenter"
            fallback_kind = "measuring"
        key = (norm_wg, agent)
        existing = builders.get(key)
        resolved_role = role or infer_role_name(agent, role_name_lookup)
        resolved_kind = resolve_kind(
            resolved_role, explicit_kind=explicit_kind, fallback_kind=fallback_kind
        )
        if existing is None:
            existing = _MemberTimelineBuilder(
                workgroup=norm_wg,
                agent=agent,
                role=resolved_role,
                kind=resolved_kind,
            )
            builders[key] = existing
        else:
            if explicit_kind is not None:
                existing.kind = explicit_kind
            elif (
                existing.kind == "working"
                and fallback_kind != "working"
                and existing.role.lower() not in declared_roles_lower
            ):
                existing.kind = fallback_kind
            if role and existing.role == infer_role_name(agent, {}):
                existing.role = role
                existing.kind = resolve_kind(
                    role, explicit_kind=explicit_kind, fallback_kind=existing.kind
                )
        return existing

    if inputs.usage is not None:
        for member in inputs.usage.members:
            b = ensure_builder(member.workgroup, member.agent, role=member.role)
            b.usage = b.usage.add(member.usage)

    has_live_inflight = False
    for st_entry in member_states:
        wg = str(st_entry.get("workgroup") or "").strip()
        ag = str(st_entry.get("agent") or "").strip()
        if not wg or not ag:
            continue
        rl = str(st_entry.get("role") or "").strip()
        raw_kind = st_entry.get("activity_kind")
        exp_kind = normalize_role_activity_kind(raw_kind) if isinstance(raw_kind, str) else None
        b = ensure_builder(wg, ag, role=rl, explicit_kind=exp_kind)
        turn_start = st_entry.get("turn_started_at_seconds")
        if (
            str(st_entry.get("state") or "").lower() == "running"
            and isinstance(turn_start, int | float)
            and own_end > float(turn_start)
        ):
            has_live_inflight = True
            raw_items = st_entry.get("item_ids")
            first_nid = (
                str(raw_items[0]).strip().lstrip("#")
                if isinstance(raw_items, list) and raw_items and str(raw_items[0]).strip()
                else None
            )
            p0, p1 = project_time(float(turn_start)), project_time(own_end)
            if p1 > p0:
                b.spans.append(ActivitySpan(p0, p1, b.kind, node_id=first_nid))

    has_structured_activity = bool(inputs.records) or has_live_inflight
    outcomes_by_id: dict[str, NodeLifecycleOutcome] = {}
    compute_leases_by_agent: dict[str, list[ActivitySpan]] = defaultdict(list)

    for item in inputs.items:
        eid = item.exploration_id
        if eid is None:
            continue
        outcome: NodeLifecycleOutcome = (
            item.status if item.status in ("mature", "rejected", "retired") else "active"
        )
        outcomes_by_id[eid] = outcome
        t_start = (
            project_time(float(item.started_at_seconds))
            if item.started_at_seconds is not None
            else None
        )
        t_meas = (
            project_time(float(item.measured_at_seconds))
            if item.measured_at_seconds is not None
            else None
        )
        if item.experimenter_name:
            em_wg, em_ag = _split_member_ref(
                item.experimenter_name, builders, default_role="Experimenter"
            )
            ensure_builder(em_wg, em_ag, fallback_kind="measuring")
            for stg in item.prior_stage_evaluations:
                stg_dur = stg.effective_duration_seconds()
                if stg.measured_at_seconds is not None and stg_dur > 0:
                    s_end = project_time(float(stg.measured_at_seconds))
                    s_start = project_time(
                        max(0.0, float(stg.measured_at_seconds) - float(stg_dur))
                    )
                    if s_end > s_start:
                        compute_leases_by_agent[em_ag].append(
                            ActivitySpan(s_start, s_end, "measuring", eid, outcome, True)
                        )
            for rt in item.prior_retry_evaluations:
                if rt.measured_at_seconds is not None and rt.duration_seconds > 0:
                    r_end = project_time(float(rt.measured_at_seconds))
                    r_start = project_time(
                        max(0.0, float(rt.measured_at_seconds) - float(rt.duration_seconds))
                    )
                    if r_end > r_start:
                        compute_leases_by_agent[em_ag].append(
                            ActivitySpan(r_start, r_end, "measuring", eid, outcome, True)
                        )
            dur = float(item.current_experiment_seconds())
            if t_meas is not None and (
                dur > 0.0 or (has_structured_activity and t_start is not None)
            ):
                l_start = (
                    project_time(max(0.0, float(item.measured_at_seconds or 0.0) - dur))
                    if dur > 0.0
                    else (t_start if t_start is not None else t_meas)
                )
                if t_meas > l_start:
                    compute_leases_by_agent[em_ag].append(
                        ActivitySpan(l_start, t_meas, "measuring", eid, outcome, True)
                    )
            elif (
                has_structured_activity
                and item.status == "experimenting"
                and t_start is not None
                and target_end > t_start
            ):
                compute_leases_by_agent[em_ag].append(
                    ActivitySpan(t_start, target_end, "measuring", eid, "active", True)
                )

    if has_structured_activity:
        for rec in inputs.records:
            is_inline_eval_on_worker = rec.step == "inline_fast_screen"
            b = ensure_builder(
                rec.workgroup,
                rec.agent,
                role=rec.role,
                explicit_kind=None if is_inline_eval_on_worker else rec.kind,
                fallback_kind="working" if is_inline_eval_on_worker else rec.kind,
            )
            p0, p1 = project_time(rec.start_seconds), project_time(rec.end_seconds)
            if rec.pre_clock_seconds > 0.0:
                b.pre_clock_seconds += rec.pre_clock_seconds
            if p1 > p0:
                nid = rec.node_ids[0] if rec.node_ids else None
                if rec.is_intervention:
                    b.recorded_interventions += 1
                b.spans.append(
                    ActivitySpan(
                        start_seconds=p0,
                        end_seconds=p1,
                        kind=rec.kind,
                        node_id=nid,
                        node_outcome=outcomes_by_id.get(nid) if nid is not None else None,
                        is_intervention=rec.is_intervention,
                    )
                )
    else:
        for item in inputs.items:
            if (
                item.exploration_id is None
                or not item.explorer_name
                or item.started_at_seconds is None
                or item.completed_at_seconds is None
                or item.completed_at_seconds <= item.started_at_seconds
            ):
                continue
            ex_wg, ex_ag = _split_member_ref(item.explorer_name, builders, default_role="Explorer")
            ex_b = ensure_builder(ex_wg, ex_ag)
            p0 = project_time(float(item.started_at_seconds))
            p1 = project_time(float(item.completed_at_seconds))
            if p1 > p0:
                ex_b.spans.append(
                    ActivitySpan(
                        p0,
                        p1,
                        ex_b.kind,
                        node_id=item.exploration_id,
                        node_outcome=outcomes_by_id.get(item.exploration_id),
                    )
                )

    if has_structured_activity:
        active_roles_lower = {
            b.role.lower()
            for b in builders.values()
            if b.spans or b.usage.turns > 0 or compute_leases_by_agent.get(b.agent)
        }
        for conf_role in _read_configured_roles_from_task(session_dir):
            if (
                conf_role.lower() not in active_roles_lower
                and resolve_kind(conf_role) != "coordinating"
            ):
                idle_b = ensure_builder(conf_role.lower(), conf_role.lower(), role=conf_role)
                idle_b.is_configured_idle = True

    lanes: list[ActivityLane] = []
    for (wg, ag), b in builders.items():
        fg_spans = _flatten_spans(b.spans)
        bg_spans = (
            _flatten_spans(compute_leases_by_agent[ag])
            if (b.kind == "measuring" and ag in compute_leases_by_agent)
            else ()
        )
        all_spans = (*bg_spans, *fg_spans)
        if not all_spans and b.pre_clock_seconds <= 0.0 and not b.is_configured_idle:
            continue
        if (
            b.kind == "coordinating"
            and not keep_short_coordinator
            and len(builders) >= 5
            and (
                (
                    (fg_spans[-1].end_seconds - fg_spans[0].start_seconds)
                    if fg_spans
                    else 0.0
                )
                + b.pre_clock_seconds
                <= own_end * 0.03
            )
        ):
            continue

        fg_work = (
            sum(max(0.0, sp.end_seconds - sp.start_seconds) for sp in fg_spans)
            + b.pre_clock_seconds
        )
        bg_work = sum(max(0.0, sp.end_seconds - sp.start_seconds) for sp in bg_spans)
        recorded_iv = sum(1 for sp in fg_spans if sp.is_intervention)
        lanes.append(
            ActivityLane(
                lane_id=f"{group_label}:{wg}/{ag}" if group_label else f"{wg}/{ag}",
                label=ag,
                group_label=group_label,
                role=b.role,
                kind=b.kind,
                spans=all_spans,
                active_work_seconds=round(max(fg_work, bg_work), 1),
                turns=b.usage.turns,
                cost_usd=b.usage.cost_usd,
                has_cost=b.usage.has_cost,
                intervention_count=max(b.recorded_interventions, recorded_iv),
                is_configured_idle=b.is_configured_idle,
            )
        )

    if not any(bool(ln.spans) for ln in lanes):
        return []
    seat_lanes = _merge_seat_generations(lanes)
    seat_lanes.sort(key=_lane_display_sort_key)
    return seat_lanes


def _collect_structured_records(session_dir: Path) -> tuple[ActivityRecord, ...]:
    """Read `runtime/activity.jsonl` plus any standalone child subworkflow activity ledgers."""
    records = list(read_activity_records(session_dir))
    for binding in discover_session_subworkflows(session_dir):
        if binding.directory.is_dir() and binding.directory != session_dir:
            for sub_rec in read_activity_records(binding.directory):
                qualified_wg = (
                    sub_rec.workgroup
                    if binding.name.startswith("sidecar-")
                    else f"{binding.name}/{sub_rec.workgroup}"
                )
                records.append(replace(sub_rec, workgroup=qualified_wg))
    return tuple(records)


def _read_declared_role_kinds_and_states(
    session_dir: Path,
) -> tuple[dict[str, RoleActivityKind], list[Mapping[str, Any]]]:
    """Read `{role_name: RoleActivityKind}` from built-in declarations and `agent_states.json`.

    Never dynamically imports external `.py` workflow specs from `workflow.json` during read-only
    chart or TUI rendering; falls back from `workflow_spec` to `workflow_name` across built-in
    workflows and trusts persisted `role_activity_kinds` for custom workflows.
    """
    role_kinds: dict[str, RoleActivityKind] = {"Coordinator": "coordinating"}
    member_entries: list[Mapping[str, Any]] = []

    wf_meta = read_json_object(session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "workflow.json")
    if isinstance(wf_meta, Mapping):
        builtins = discover_builtin_workflows()
        for raw_key in (wf_meta.get("workflow_spec"), wf_meta.get("workflow_name")):
            key = str(raw_key or "").strip()
            if key and (decl := builtins.get(key)) is not None:
                with suppress(Exception):
                    wf_cls = pkgutil.resolve_name(decl.target)
                    role_kinds.update(wf_cls.declared_role_activity_kinds())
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
        raw_states = read_json_object(sdir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json")
        if not isinstance(raw_states, Mapping):
            continue
        if isinstance(raw_map := raw_states.get("role_activity_kinds"), Mapping):
            for rname, rkind in raw_map.items():
                if isinstance(rname, str) and rname.strip():
                    role_kinds[rname.strip()] = normalize_role_activity_kind(rkind)
        if isinstance(raw_members := raw_states.get("members"), list):
            for entry in raw_members:
                if isinstance(entry, Mapping):
                    if (
                        isinstance(rl := entry.get("role"), str)
                        and rl.strip()
                        and isinstance(ak := entry.get("activity_kind"), str)
                    ):
                        role_kinds.setdefault(rl.strip(), normalize_role_activity_kind(ak))
                    if sdir == session_dir or sdir.name.startswith("sidecar-"):
                        member_entries.append(entry)
    return role_kinds, member_entries


def _resolve_session_clock_horizon(
    session_dir: Path,
    *,
    items: Sequence[ExplorationItem],
    usage: SessionUsageSummary | None,
    records: Sequence[ActivityRecord],
    explicit_active_seconds: float | None,
) -> tuple[float, tuple[ActiveClockWindow, ...], tuple[PauseSeam, ...]]:
    """Resolve `(end_seconds, active_windows, pause_seams)` from `Task`'s `elapsed.json`."""
    saved_elapsed, windows = read_task_active_windows(session_dir)
    max_item_sec = max(
        (
            float(val)
            for it in items
            for val in (
                it.started_at_seconds,
                it.measured_at_seconds,
                it.completed_at_seconds,
                *(stg.measured_at_seconds for stg in it.prior_stage_evaluations),
            )
            if val is not None
        ),
        default=0.0,
    )
    end_seconds = max(
        explicit_active_seconds or 0.0,
        float(usage.active_seconds) if (usage is not None and usage.active_seconds) else 0.0,
        saved_elapsed or 0.0,
        max_item_sec,
        max((r.end_seconds for r in records), default=0.0),
        max((w.end_elapsed for w in windows), default=0.0),
    )

    min_pause_wall = max(60.0, end_seconds * 0.10)
    pause_seams = tuple(
        PauseSeam(
            active_seconds=round(windows[idx - 1].end_elapsed, 2),
            wall_pause_seconds=round(windows[idx].wall_start - windows[idx - 1].wall_end, 1),
        )
        for idx in range(1, len(windows))
        if (windows[idx].wall_start - windows[idx - 1].wall_end) >= min_pause_wall
        and (end_seconds * 0.02) <= windows[idx - 1].end_elapsed <= (end_seconds * 0.98)
    )
    return end_seconds, windows, pause_seams


def _build_cross_session_projector(
    *,
    src_end: float,
    src_windows: Sequence[ActiveClockWindow],
    dst_end: float,
    dst_windows: Sequence[ActiveClockWindow],
    src_is_inner: bool,
) -> Callable[[float], float]:
    """Project `src` active seconds onto `dst` active seconds via `Task`'s `active_windows`."""
    if not src_windows or not dst_windows:
        offset = max(0.0, dst_end - src_end) if src_is_inner else -max(0.0, src_end - dst_end)
        return lambda sec: max(0.0, min(dst_end, sec + offset))

    def project_clock(src_elapsed: float) -> float:
        clamped = max(0.0, src_elapsed)
        wall_epoch = src_windows[-1].wall_end
        for win in src_windows:
            if clamped <= win.end_elapsed:
                span_el = max(1e-6, win.end_elapsed - win.start_elapsed)
                frac = max(0.0, min(1.0, (clamped - win.start_elapsed) / span_el))
                wall_epoch = win.wall_start + frac * max(0.0, win.wall_end - win.wall_start)
                break
        if wall_epoch <= dst_windows[0].wall_start:
            return 0.0
        for idx, dwin in enumerate(dst_windows):
            if wall_epoch <= dwin.wall_end:
                if wall_epoch <= dwin.wall_start:
                    return dwin.start_elapsed
                wall_span = max(1e-6, dwin.wall_end - dwin.wall_start)
                frac = max(0.0, min(1.0, (wall_epoch - dwin.wall_start) / wall_span))
                mapped = dwin.start_elapsed + frac * max(0.0, dwin.end_elapsed - dwin.start_elapsed)
                return max(0.0, min(dst_end, mapped))
            if idx + 1 < len(dst_windows) and wall_epoch < dst_windows[idx + 1].wall_start:
                return dst_windows[idx + 1].start_elapsed
        return dst_end

    return project_clock


def _read_configured_roles_from_task(session_dir: Path) -> list[str]:
    """Read team roles configured with nonzero quota purely read-only from `revision_<N>.json`."""
    payload = read_latest_task_revision(session_dir)
    if not isinstance(payload, Mapping):
        return []
    team = payload.get("agent_team")
    roles_raw = team.get("roles") if isinstance(team, Mapping) else None
    if not isinstance(roles_raw, Mapping):
        return []
    return [
        role_name.strip()
        for role_name, allocations in roles_raw.items()
        if isinstance(role_name, str)
        and role_name.strip()
        and (
            not isinstance(allocations, list)
            or not allocations
            or any(isinstance(a, Mapping) and a.get("quota") != 0 for a in allocations)
        )
    ]


def _merge_seat_generations(lanes: Sequence[ActivityLane]) -> list[ActivityLane]:
    """Fold rotated generations of one seat (`watchdog-1`, `watchdog-1-2`, ...) into one lane.

    Called by `_extract_session_lanes` before sorting. Seat rotation retires a conversation right
    as its successor starts, so generations of one seat take turns on the timeline; one lane per
    generation left most of every row empty and pushed the score curve into a short strip. The
    merged lane keeps the seat name (`watchdog-1`, or the bare `coordinator` for seatless roles)
    and sums active work, spend, and interventions across generations.
    """
    bare_names = {(lane.lane_id.rsplit("/", 1)[0], lane.label) for lane in lanes}
    seats: dict[tuple[str, str, int], list[ActivityLane]] = {}
    for lane in lanes:
        workgroup_key = lane.lane_id.rsplit("/", 1)[0]
        stem, seat, generation = parse_member_seat_and_generation(lane.label)
        if generation == 1 and seat > 0 and (workgroup_key, stem) in bare_names:
            # `coordinator-2` is the second generation of the seatless `coordinator`.
            seat = 0
        seats.setdefault((workgroup_key, stem, seat), []).append(lane)

    merged: list[ActivityLane] = []
    for (_, stem, seat), generations in seats.items():
        if len(generations) == 1:
            merged.append(generations[0])
            continue
        first = generations[0]
        background = [sp for ln in generations for sp in ln.spans if sp.is_background_compute]
        foreground = [sp for ln in generations for sp in ln.spans if not sp.is_background_compute]
        merged.append(
            replace(
                first,
                label=f"{stem}-{seat}" if seat > 0 else stem,
                spans=(*_flatten_spans(background), *_flatten_spans(foreground)),
                active_work_seconds=round(sum(ln.active_work_seconds for ln in generations), 1),
                turns=sum(ln.turns for ln in generations),
                cost_usd=sum(ln.cost_usd for ln in generations),
                has_cost=any(ln.has_cost for ln in generations),
                intervention_count=sum(ln.intervention_count for ln in generations),
                is_configured_idle=False,
            )
        )
    return merged


def _flatten_spans(spans: Sequence[ActivitySpan]) -> tuple[ActivitySpan, ...]:
    """Merge or clip spans via a sorted 1D sweep onto a strictly non-overlapping track."""

    def same_style(a: ActivitySpan, b: ActivitySpan) -> bool:
        return (
            a.kind,
            a.node_id,
            a.node_outcome,
            a.is_background_compute,
            a.is_intervention,
        ) == (
            b.kind,
            b.node_id,
            b.node_outcome,
            b.is_background_compute,
            b.is_intervention,
        )

    ordered = sorted(
        (sp for sp in spans if sp.end_seconds > sp.start_seconds + 1e-4),
        key=lambda sp: (round(sp.start_seconds, 3), -int(sp.is_intervention), -sp.end_seconds),
    )
    out: list[ActivitySpan] = []
    for sp in ordered:
        tails: list[ActivitySpan] = []
        while out and out[-1].end_seconds > sp.start_seconds + 1e-3:
            prev = out.pop()
            if same_style(prev, sp):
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
            elif not sp.is_intervention and prev.is_intervention:
                sp = replace(prev, start_seconds=sp.start_seconds, end_seconds=sp.end_seconds)
        if out and sp.start_seconds <= out[-1].end_seconds + 1e-3 and same_style(out[-1], sp):
            out[-1] = replace(out[-1], end_seconds=max(out[-1].end_seconds, sp.end_seconds))
        else:
            s0 = max(sp.start_seconds, out[-1].end_seconds) if out else sp.start_seconds
            if sp.end_seconds > s0 + 1e-4:
                out.append(replace(sp, start_seconds=s0))
        out.extend(reversed(tails))
    return tuple(out)


def _normalize_workgroup_key(workgroup: str) -> str:
    """Unify `sidecar-*/<pool>` workgroups with their attached parent workgroup key."""
    cleaned = workgroup.strip()
    if "/" in cleaned and cleaned.split("/", 1)[0].startswith("sidecar-"):
        return cleaned.split("/", 1)[1]
    return cleaned


def _split_member_ref(
    raw: str,
    existing_builders: Mapping[tuple[str, str], _MemberTimelineBuilder],
    *,
    default_role: str,
) -> tuple[str, str]:
    """Resolve `'workgroup/agent'` or unqualified `'agent'` against already-known workgroups."""
    cleaned = raw.strip()
    if "/" in cleaned:
        wg, ag = cleaned.rsplit("/", 1)
        norm_wg, clean_ag = _normalize_workgroup_key(wg), ag.strip()
    else:
        norm_wg, clean_ag = "", cleaned
    if clean_ag == AUTO_EVAL_AGENT_NAME:
        return ("experimenters", AUTO_EVAL_AGENT_NAME)
    if norm_wg:
        return (norm_wg, clean_ag)
    for wg, ag in existing_builders:
        if ag == clean_ag:
            return (wg, ag)
    return (default_role.lower(), clean_ag)


def _lane_display_sort_key(lane: ActivityLane) -> tuple[int, str, int, int, str]:
    """Sort lanes deterministically by `RoleActivityKind` stage and numeric member suffix."""
    order: dict[RoleActivityKind, int] = {
        "coordinating": 0,
        "supervising": 1,
        "working": 2,
        "measuring": 3,
        "reviewing": 4,
        "oversight": 5,
    }
    kind_rank = order.get(lane.kind, 6 + workgroup_rank(lane.lane_id.split("/", 1)[0]))
    role_stem, seat_num, gen_num = parse_member_seat_and_generation(lane.label)
    return (kind_rank, role_stem, seat_num, gen_num, lane.label)


def _bound_lane_pool_count(
    lanes: Sequence[ActivityLane],
    *,
    max_lanes: int,
    is_zh: bool,
) -> list[ActivityLane]:
    """Fold tail members of oversized same-role pools (`> max_lanes`) right after kept members."""
    result = list(lanes)
    if len(result) <= max_lanes:
        return result

    by_role: dict[tuple[str, str], list[ActivityLane]] = defaultdict(list)
    for ln in result:
        by_role[(ln.group_label, ln.role)].append(ln)

    while len(result) > max_lanes:
        largest_key, largest_group = max(by_role.items(), key=lambda pair: len(pair[1]))
        if len(largest_group) <= 2:
            break
        keep_n = min(
            _MAX_INDIVIDUAL_POOL_MEMBERS_WHEN_FOLDING,
            max(1, len(largest_group) - (len(result) - max_lanes) - 1),
        )
        ranked = sorted(
            largest_group,
            key=lambda ln: (ln.active_work_seconds, ln.cost_usd, ln.turns),
            reverse=True,
        )
        kept_set = {ln.lane_id for ln in ranked[:keep_n]}
        kept_ordered = [ln for ln in largest_group if ln.lane_id in kept_set]
        folded_tail = [ln for ln in largest_group if ln.lane_id not in kept_set]
        if len(folded_tail) <= 1:
            break

        sample = folded_tail[0]
        role_stem = AGENT_NUMBER_SUFFIX_RE.sub("", sample.label) or sample.role.lower()
        folded_label = (
            f"其余 {len(folded_tail)} 名{localize_role_noun(sample.role or role_stem, 'zh')}"
            if is_zh
            else f"{role_stem} (+{len(folded_tail)})"
        )
        folded_spans = _flatten_spans(
            [
                ActivitySpan(sp.start_seconds, sp.end_seconds, sample.kind)
                for ln in folded_tail
                for sp in ln.spans
                if not sp.is_background_compute
            ]
        )
        folded_lane = ActivityLane(
            lane_id=f"{sample.group_label}:folded-{sample.role.lower()}",
            label=folded_label,
            group_label=sample.group_label,
            role=sample.role,
            kind=sample.kind,
            spans=folded_spans,
            active_work_seconds=round(sum(ln.active_work_seconds for ln in folded_tail), 1),
            turns=sum(ln.turns for ln in folded_tail),
            cost_usd=sum(ln.cost_usd for ln in folded_tail),
            has_cost=any(ln.has_cost for ln in folded_tail),
            intervention_count=sum(ln.intervention_count for ln in folded_tail),
        )
        by_role[largest_key] = [*kept_ordered, folded_lane]
        folded_ids = {ln.lane_id for ln in folded_tail}
        first_group_pos = next(
            i for i, ln in enumerate(result) if ln.lane_id in (kept_set | folded_ids)
        )
        result = [ln for ln in result if ln.lane_id not in folded_ids]
        insert_pos = max(
            (i + 1 for i, ln in enumerate(result) if ln.lane_id in kept_set),
            default=first_group_pos,
        )
        result.insert(insert_pos, folded_lane)

    return result[:max_lanes]


def _visual_timeline_digest(
    lanes: Sequence[ActivityLane],
    pause_seams: Sequence[PauseSeam],
    *,
    end_seconds: float,
    is_two_layer: bool = False,
    outer_label: str = "",
    inner_label: str = "",
    is_zh: bool = False,
) -> str:
    """Hash quantized plotted lane geometry and right-gutter display buckets (free of raw `mtime_ns`)."""
    if not lanes:
        return ""
    if end_seconds < 120.0:
        horizon_bucket, span_q = max(30, int(end_seconds // 30.0) * 30), 5.0
    elif end_seconds < 7200.0:
        horizon_bucket, span_q = max(120, int(end_seconds // 120.0) * 120), 15.0
    else:
        horizon_bucket = max(7200, int(end_seconds // 600.0) * 600)
        span_q = max(30.0, float(horizon_bucket) / 240.0)

    def dur_tag(sec: float) -> tuple[str, int] | None:
        if sec <= 0.0:
            return None
        if sec < 60.0:
            return ("s", max(1, round(sec / 5.0) * 5))
        if sec < 3600.0:
            step_m = 1 if horizon_bucket < 1800 else 5
            return ("m", max(1, round(sec / 60.0 / step_m) * step_m))
        hrs = sec / 3600.0
        return ("h10", round(hrs)) if hrs >= 10.0 else ("h1", round(hrs * 10.0))

    cap = float(horizon_bucket)
    visual_lanes: list[tuple[object, ...]] = []
    for ln in lanes:
        fg_s = bg_s = 0.0
        spans_sig: list[tuple[object, ...]] = []
        for sp in ln.spans:
            if sp.start_seconds > cap:
                continue
            s0, s1 = min(sp.start_seconds, cap), min(sp.end_seconds, cap)
            if sp.is_background_compute:
                bg_s += max(0.0, s1 - s0)
            else:
                fg_s += max(0.0, s1 - s0)
            spans_sig.append(
                (
                    round(s0 / span_q),
                    round(s1 / span_q),
                    sp.kind,
                    sp.node_id,
                    sp.node_outcome,
                    sp.is_background_compute,
                    sp.is_intervention,
                )
            )
        eff_work = max(fg_s, bg_s) if ln.spans else ln.active_work_seconds
        cost_str = (
            ""
            if (not ln.has_cost or ln.cost_usd <= 0.0)
            else (
                f"{ln.cost_usd:.0f}"
                if ln.cost_usd >= 100
                else (
                    f"{ln.cost_usd:.1f}"
                    if ln.cost_usd >= 10
                    else (f"{ln.cost_usd:.2f}" if ln.cost_usd >= 0.1 else f"{ln.cost_usd:.3f}")
                )
            )
        )
        visual_lanes.append(
            (
                ln.lane_id,
                ln.label,
                ln.group_label,
                ln.role,
                ln.kind,
                ln.is_configured_idle,
                ln.intervention_count,
                dur_tag(eff_work),
                cost_str,
                tuple(spans_sig),
            )
        )

    payload = (
        is_zh,
        is_two_layer,
        outer_label,
        inner_label,
        horizon_bucket,
        tuple(
            (round(sm.active_seconds / span_q), dur_tag(sm.wall_pause_seconds))
            for sm in pause_seams
        ),
        tuple(visual_lanes),
    )
    return hashlib.blake2s(repr(payload).encode("utf-8"), digest_size=8).hexdigest()


def _single_dir_stat_signature(session_dir: Path) -> tuple[object, ...]:
    """Build a fast `stat()` signature covering all structured files that feed `activity_lanes`."""
    rt = session_dir / WorkflowConfig.RUNTIME_DIR_NAME
    key_files = (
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
    file_sigs = tuple(stat_sig(p) for p in key_files)
    sub_sigs: list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]] = []
    sub_root = session_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if sub_root.is_dir():
        with suppress(OSError):
            for child in sorted(sub_root.iterdir()):
                if child.is_dir():
                    sub_sigs.append(
                        (
                            child.name,
                            stat_sig(
                                child / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVITY_LOG_FILENAME
                            ),
                            stat_sig(child / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"),
                        )
                    )
    return (file_sigs, tuple(sub_sigs))
