# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner per-phase exploration node lifecycle timing and card phase-row formatters.

Resolves the four lifecycle phases (`exploring`, `queued`, `experimenting`, `reviewing`) plus
`total_seconds`, `co_lease_standby`, and `active_phase` for every `ExplorationItem` across both
live sessions and historical `lineage.sqlite3` databases:
  1. `ExplorationPool` (`prior_stage_evaluations`, `prior_retry_evaluations`, and current-round
     measurements) paired with `runtime/activity.jsonl` (`ActivityRecord` intervals on the
     pause-excluded active clock): exact `Explorer`/`Supervisor`/`Maintainer`/`Knowledge`
     exploring spans, multi-round experiment spans, blind `Checker` review spans, and historical
     queue-gap derivation for legacy databases.
  2. `runtime/agent_states.json` and `runtime/workflow/checkpoint.json`: in-flight `running`
     turn start timestamps (including `Experimenter` foreground turns), active hardware lease
     execution metadata (`units`, `pid`, `pid_running`, `experiment_commands`, `shared_pipeline`,
     `co_lease_standby`) distinguishing true hardware execution from co-leased standby waiting,
     calibrated pre-run `estimated_seconds`, live queue starts, and settled `node_queued_seconds`.
  3. `runtime/task/elapsed.json`: pause-excluded session active clock anchor `(end_elapsed,
     wall_end)` allowing `WorkProgressApp` to advance minute-granularity phase timings smoothly
     while `workflow_state == RUNNING` and freeze cleanly whenever paused or settled.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from rich.text import Text

from forersi.agent_runtimes.usage_store import (
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.workflow_runtimes.activity_log import (
    ACTIVITY_LOG_FILENAME,
    read_activity_records,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_minute_duration,
    merge_closed_active_work_interval,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task import (
    ActiveClockWindow,
    project_wall_epoch_to_active_clock,
    read_task_active_windows,
)
from forersi.workflow_runtimes.task_state import TASK_DIR_NAME, TASK_ELAPSED_FILENAME

from .i18n import COLOR_AMBER, COLOR_BLUE, COLOR_SKY, DisplayStatus
from .subworkflow_sessions import file_stat_signature, read_json_file_dict

type ActiveNodePhase = Literal["exploring", "queued", "experimenting", "reviewing"]

_EXPLORING_ACTIVITY_KINDS: frozenset[str] = frozenset({"working", "supervising", "execution"})
_REVIEW_ACTIVITY_KINDS: frozenset[str] = frozenset({"reviewing", "verification"})

_ACTIVE_PHASE_STYLES: dict[ActiveNodePhase, str] = {
    "exploring": f"bold {COLOR_BLUE}",
    "queued": f"bold {COLOR_AMBER}",
    "experimenting": f"bold {COLOR_SKY}",
    "reviewing": f"bold {COLOR_SKY}",
}

__all__ = [
    "ActiveNodePhase",
    "LiveActiveClock",
    "NodePhaseTimings",
    "PhaseTimingPollCache",
    "SessionPhaseTimingContext",
    "extract_active_leases_from_snapshots",
    "format_card_phase_breakdown_row",
    "format_card_total_status_parts",
    "is_active_lease_standby",
    "is_co_lease_standby_node",
    "minute_display_bucket",
    "provisional_timing_signature",
    "reserved_card_status_template",
    "resolve_node_phase_timings",
    "resolve_provisional_elapsed_seconds",
]


@dataclass(frozen=True, slots=True)
class _ActiveLeaseTiming:
    """Hardware lease facts distinguishing active execution from co-leased batch standby."""

    owner: str = ""
    started_at_elapsed: float | None = None
    started_at_epoch: float | None = None
    estimated_seconds: int | None = None
    live_target_seconds: int | None = None
    execution_mode: str | None = None
    units: tuple[str, ...] = ()
    pid: int | None = None
    pid_running: bool = False
    has_commands: bool = False
    shared_pipeline: bool = False
    co_lease_standby: bool | None = None
    is_inline_fast_screen: bool = False
    order_index: int = 0

    @property
    def is_executing_on_hardware(self) -> bool:
        """Return `True` when this lease has launched a benchmark process or command set."""
        return self.pid is not None or self.pid_running or self.has_commands


@dataclass(frozen=True, slots=True)
class NodePhaseTimings:
    """Resolved per-phase durations (integer seconds) and single active focus for one node."""

    exploring_seconds: int = 0
    queued_seconds: int = 0
    experiment_seconds: int = 0
    review_seconds: int = 0
    total_seconds: int = 0
    estimated_experiment_seconds: int | None = None
    active_phase: ActiveNodePhase | None = None
    co_lease_standby: bool = False
    has_exploring_history: bool = False
    has_queued_history: bool = False
    has_experiment_history: bool = False
    has_review_history: bool = False

    def display_signature(self) -> tuple[object, ...]:
        """Return the minute-bucketed display tuple so 1s polls skip no-op UI re-renders."""
        return (
            self.active_phase,
            self.co_lease_standby,
            minute_display_bucket(self.exploring_seconds),
            minute_display_bucket(self.queued_seconds),
            minute_display_bucket(self.experiment_seconds),
            minute_display_bucket(self.review_seconds),
            minute_display_bucket(self.total_seconds),
            (
                minute_display_bucket(self.estimated_experiment_seconds)
                if self.estimated_experiment_seconds is not None
                else None
            ),
            self.has_exploring_history,
            self.has_queued_history,
            self.has_experiment_history,
            self.has_review_history,
        )


@dataclass(frozen=True, slots=True)
class SessionPhaseTimingContext:
    """Immutable off-thread index of session activity intervals, queue waits, and active leases."""

    has_activity_ledger: bool = False
    saved_elapsed: float | None = None
    elapsed_anchor: tuple[float, float] | None = None
    active_windows: tuple[ActiveClockWindow, ...] = ()
    closed_exploring_by_node: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    multi_exploring_credit_by_node: Mapping[str, float] = field(default_factory=dict)
    closed_measuring_by_node: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    closed_inline_measuring_by_node: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    closed_review_by_node: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    multi_review_credit_by_node: Mapping[str, float] = field(default_factory=dict)
    live_turn_starts_by_node: Mapping[str, tuple[tuple[ActiveNodePhase, float], ...]] = field(
        default_factory=dict
    )
    sole_measuring_turn_nodes: frozenset[str] = field(default_factory=frozenset)
    lead_measuring_turn_nodes: frozenset[str] = field(default_factory=frozenset)
    queued_starts_by_node: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    recorded_queued_by_node: Mapping[str, float] = field(default_factory=dict)
    active_leases_by_node: Mapping[str, _ActiveLeaseTiming] = field(default_factory=dict)
    closed_prenode_by_seat: Mapping[tuple[str, str, int], tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    prenode_settled_by_seat: Mapping[tuple[str, str, int], float] = field(default_factory=dict)

    def lease_status_signature(
        self,
    ) -> tuple[tuple[str, bool | None, bool, str | None, int | None], ...]:
        """Return clock-free active lease standby, mode, and minute-bucketed estimate flags."""
        return tuple(
            (
                node_id,
                lease.co_lease_standby,
                lease.is_executing_on_hardware,
                lease.execution_mode,
                (
                    minute_display_bucket(eff_est)
                    if (
                        eff_est := (
                            lease.live_target_seconds
                            if lease.live_target_seconds is not None
                            else lease.estimated_seconds
                        )
                    )
                    is not None
                    else None
                ),
            )
            for node_id, lease in sorted(self.active_leases_by_node.items())
        )


@dataclass(slots=True)
class LiveActiveClock:
    """Monotonic 1-second active session clock interpolator freezing cleanly when paused."""

    _anchor_base: float | None = None
    _anchor_mono: float = 0.0
    _high_water: float | None = None
    last_tick_second: int = -1

    def reset_live_watermark(self) -> None:
        """Clear live interpolation high-water mark once a session pauses or finishes."""
        self._high_water = None
        self.last_tick_second = -1

    def resolve(
        self,
        *,
        show_live_progress: bool,
        workflow_state: WorkflowState | None,
        context: SessionPhaseTimingContext,
        fallback_active_seconds: float | None,
        has_running_member_turns: bool,
        now_epoch: float | None = None,
    ) -> float | None:
        """Return monotonic active seconds while running, or static saved elapsed when paused."""
        if not show_live_progress:
            return (
                context.saved_elapsed
                if context.saved_elapsed is not None
                else fallback_active_seconds
            )
        current_epoch = time.time() if now_epoch is None else now_epoch
        candidate: float | None = None
        if workflow_state == WorkflowState.RUNNING and context.elapsed_anchor is not None:
            saved_elapsed, wall_end = context.elapsed_anchor
            candidate = saved_elapsed + max(0.0, current_epoch - wall_end)
        else:
            raw_base = (
                context.saved_elapsed
                if context.saved_elapsed is not None
                else fallback_active_seconds
            )
            if raw_base is not None:
                base_active = float(raw_base)
                now_mono = time.monotonic()
                if self._anchor_base != base_active:
                    self._anchor_base = base_active
                    self._anchor_mono = now_mono
                has_live_work = bool(
                    context.live_turn_starts_by_node
                    or context.active_leases_by_node
                    or context.queued_starts_by_node
                    or has_running_member_turns
                )
                candidate = (
                    base_active + max(0.0, now_mono - self._anchor_mono)
                    if has_live_work
                    else base_active
                )
        if candidate is None:
            return None
        if self._high_water is not None and candidate < self._high_water:
            return self._high_water
        self._high_water = candidate
        return candidate


class PhaseTimingPollCache:
    """Incremental mtime-guarded builder for `SessionPhaseTimingContext` inside `SessionPollCache`."""

    def __init__(self, session_directory: Path) -> None:
        self.bind(session_directory)

    def bind(self, session_directory: Path) -> None:
        """Bind file paths and reset incremental signatures for `session_directory`."""
        self.session_directory = session_directory.resolve()
        runtime_dir = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME
        self.activity_path = runtime_dir / ACTIVITY_LOG_FILENAME
        self.agent_states_path = runtime_dir / "agent_states.json"
        self.checkpoint_path = runtime_dir / "workflow" / "checkpoint.json"
        self.elapsed_path = runtime_dir / TASK_DIR_NAME / TASK_ELAPSED_FILENAME
        self._activity_sig: object = None
        self._has_activity = False
        self._closed_exploring: dict[str, tuple[tuple[float, float], ...]] = {}
        self._multi_exploring: dict[str, float] = {}
        self._closed_measuring: dict[str, tuple[tuple[float, float], ...]] = {}
        self._closed_inline_measuring: dict[str, tuple[tuple[float, float], ...]] = {}
        self._closed_review: dict[str, tuple[tuple[float, float], ...]] = {}
        self._multi_review: dict[str, float] = {}
        self._closed_prenode: dict[tuple[str, str, int], tuple[tuple[float, float], ...]] = {}
        self._combined_sig: object = None
        self._cached_context = SessionPhaseTimingContext()

    def poll(
        self,
        *,
        raw_agent_states: Mapping[str, object] | None = None,
        raw_checkpoint: Mapping[str, object] | None = None,
    ) -> SessionPhaseTimingContext:
        """Refresh changed disk inputs off-thread and return an immutable `SessionPhaseTimingContext`."""
        sub_bindings = discover_session_subworkflows(self.session_directory)
        sub_act_sigs = tuple(
            (
                b.directory,
                file_stat_signature(
                    b.directory / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVITY_LOG_FILENAME
                ),
            )
            for b in sub_bindings
            if b.directory.is_dir() and b.directory != self.session_directory
        )
        act_sig = (file_stat_signature(self.activity_path), sub_act_sigs)
        states_sig = file_stat_signature(self.agent_states_path)
        ckpt_sig = file_stat_signature(self.checkpoint_path)
        elapsed_sig = file_stat_signature(self.elapsed_path)

        combined = (act_sig, states_sig, ckpt_sig, elapsed_sig)
        if combined == self._combined_sig:
            return self._cached_context

        saved_elapsed: float | None = None
        active_windows: tuple[ActiveClockWindow, ...] = ()
        elapsed_anchor: tuple[float, float] | None = None
        if elapsed_sig is not None:
            saved_elapsed, active_windows = read_task_active_windows(self.session_directory)
            if saved_elapsed is not None and active_windows:
                last_win = active_windows[-1]
                if last_win.wall_end > 0.0:
                    elapsed_anchor = (float(saved_elapsed), float(last_win.wall_end))

        if act_sig != self._activity_sig:
            self._rebuild_activity_index(sub_bindings)
            self._activity_sig = act_sig

        states = (
            raw_agent_states
            if raw_agent_states is not None
            else (read_json_file_dict(self.agent_states_path) if states_sig is not None else None)
        )
        ckpt = (
            raw_checkpoint
            if raw_checkpoint is not None
            else (read_json_file_dict(self.checkpoint_path) if ckpt_sig is not None else None)
        )

        live_turns: dict[str, list[tuple[ActiveNodePhase, float]]] = defaultdict(list)
        sole_measuring: set[str] = set()
        lead_measuring: set[str] = set()
        queued_starts: dict[str, tuple[float | None, float | None]] = {}
        recorded_queued: dict[str, float] = {}
        prenode_settled: dict[tuple[str, str, int], float] = {}

        if isinstance(ckpt, Mapping):
            lead_settled = _optional_nonneg_float(ckpt.get("prenode_settled_at_elapsed"))
            if lead_settled is not None and lead_settled > 0.0:
                prenode_settled[("supervisors", "supervisor", 1)] = lead_settled
                prenode_settled[("maintainers", "maintainer", 1)] = lead_settled
                for ck_key, ck_val in ckpt.items():
                    if (
                        ck_key.endswith("_name")
                        and ck_key not in ("coordinator_name", "checker_name")
                        and isinstance(ck_val, str)
                        and ck_val.strip()
                    ):
                        role_stem = ck_key.removesuffix("_name")
                        wg_hint, bare_ag = split_member_reference(ck_val)
                        ag_name = bare_ag or ck_val.strip()
                        wg_name = wg_hint or (
                            "knowledge" if role_stem == "knowledge" else f"{role_stem}s"
                        )
                        skey = _canonical_prenode_seat_key(wg_name, ag_name)
                        prenode_settled[skey] = max(prenode_settled.get(skey, 0.0), lead_settled)
            if isinstance(expl_slots := ckpt.get("explorer_pool_slots"), list):
                for entry in expl_slots:
                    if not isinstance(entry, Mapping):
                        continue
                    ex_name = str(entry.get("explorer_name") or "").strip()
                    slot_settled = _optional_nonneg_float(entry.get("prenode_settled_at_elapsed"))
                    if ex_name and slot_settled is not None and slot_settled > 0.0:
                        skey = _canonical_prenode_seat_key("explorers", ex_name)
                        prenode_settled[skey] = max(prenode_settled.get(skey, 0.0), slot_settled)
            raw_nq = ckpt.get("node_queued_seconds")
            if isinstance(raw_nq, Mapping):
                for raw_eid, raw_sec in raw_nq.items():
                    eid = str(raw_eid).strip().lstrip("#")
                    if (
                        eid
                        and isinstance(raw_sec, int | float)
                        and not isinstance(raw_sec, bool)
                        and float(raw_sec) > 0.0
                    ):
                        recorded_queued[eid] = float(raw_sec)
            raw_q_el = ckpt.get("queued_since_elapsed")
            if isinstance(raw_q_el, Mapping):
                for raw_eid, raw_sec in raw_q_el.items():
                    eid = str(raw_eid).strip().lstrip("#")
                    if eid and isinstance(raw_sec, int | float) and not isinstance(raw_sec, bool):
                        queued_starts[eid] = (max(0.0, float(raw_sec)), None)

        extra_state_maps: list[Mapping[str, object]] = []
        for b in sub_bindings:
            if (
                b.directory.is_dir()
                and b.directory != self.session_directory
                and b.name.startswith("sidecar-")
            ):
                sub_st = read_json_file_dict(
                    b.directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
                )
                if isinstance(sub_st, Mapping):
                    extra_state_maps.append(sub_st)

        scan_state_maps = [
            *([states] if isinstance(states, Mapping) else ()),
            *extra_state_maps,
        ]
        active_leases = extract_active_leases_from_snapshots(
            states if isinstance(states, Mapping) else None,
            ckpt if isinstance(ckpt, Mapping) else None,
            extra_state_maps,
        )

        for st_map in scan_state_maps:
            raw_nq = st_map.get("node_queued_seconds")
            if isinstance(raw_nq, Mapping):
                for raw_eid, raw_sec in raw_nq.items():
                    eid = str(raw_eid).strip().lstrip("#")
                    if eid and isinstance(raw_sec, int | float) and not isinstance(raw_sec, bool):
                        recorded_queued[eid] = max(recorded_queued.get(eid, 0.0), float(raw_sec))

            raw_oq = st_map.get("ordered_queued_experiments")
            if isinstance(raw_oq, list):
                for entry in raw_oq:
                    if not isinstance(entry, Mapping):
                        continue
                    eid = str(entry.get("item_id") or "").strip().lstrip("#")
                    if not eid:
                        continue
                    q_el = _optional_nonneg_float(entry.get("queued_at_elapsed"))
                    q_ep = _optional_pos_float(entry.get("queued_at_epoch"))
                    prev_el, prev_ep = queued_starts.get(eid, (None, None))
                    queued_starts[eid] = (
                        q_el if q_el is not None else prev_el,
                        q_ep if q_ep is not None else prev_ep,
                    )

            raw_members = st_map.get("members")
            if isinstance(raw_members, list):
                for member in raw_members:
                    if not isinstance(member, Mapping):
                        continue
                    if str(member.get("state") or "").lower() != "running":
                        continue
                    t_start = _optional_nonneg_float(member.get("turn_started_at_seconds"))
                    if t_start is None:
                        continue
                    raw_ids = member.get("item_ids")
                    if not isinstance(raw_ids, list) or not raw_ids:
                        continue
                    clean_ids = [
                        str(nid).strip().lstrip("#")
                        for nid in raw_ids
                        if isinstance(nid, str | int) and str(nid).strip()
                    ]
                    if not clean_ids:
                        continue
                    kind = str(member.get("activity_kind") or "working").strip().lower()
                    role = str(member.get("role") or "").strip().lower()
                    phase: ActiveNodePhase | None = None
                    if kind in _REVIEW_ACTIVITY_KINDS or role == "checker":
                        phase = "reviewing"
                    elif kind == "measuring" or role == "experimenter":
                        phase = "experimenting"
                        lead_measuring.add(clean_ids[0])
                        if len(clean_ids) == 1:
                            sole_measuring.add(clean_ids[0])
                    elif kind in _EXPLORING_ACTIVITY_KINDS:
                        phase = "exploring"
                    if phase is not None:
                        for eid in clean_ids:
                            live_turns[eid].append((phase, t_start))

        self._combined_sig = combined
        self._cached_context = SessionPhaseTimingContext(
            has_activity_ledger=self._has_activity,
            saved_elapsed=saved_elapsed,
            elapsed_anchor=elapsed_anchor,
            active_windows=active_windows,
            closed_exploring_by_node=self._closed_exploring,
            multi_exploring_credit_by_node=self._multi_exploring,
            closed_measuring_by_node=self._closed_measuring,
            closed_inline_measuring_by_node=self._closed_inline_measuring,
            closed_review_by_node=self._closed_review,
            multi_review_credit_by_node=self._multi_review,
            live_turn_starts_by_node={k: tuple(v) for k, v in live_turns.items()},
            sole_measuring_turn_nodes=frozenset(sole_measuring),
            lead_measuring_turn_nodes=frozenset(lead_measuring),
            queued_starts_by_node=queued_starts,
            recorded_queued_by_node=recorded_queued,
            active_leases_by_node=active_leases,
            closed_prenode_by_seat=self._closed_prenode,
            prenode_settled_by_seat=prenode_settled,
        )
        return self._cached_context

    def _rebuild_activity_index(
        self,
        sub_bindings: Sequence[object],
    ) -> None:
        """Index `runtime/activity.jsonl` (and sidecar ledgers) into merged per-node 1D intervals."""
        records = list(read_activity_records(self.session_directory))
        for binding in sub_bindings:
            b_dir = getattr(binding, "directory", None)
            b_name = str(getattr(binding, "name", "") or "")
            if (
                isinstance(b_dir, Path)
                and b_dir.is_dir()
                and b_dir != self.session_directory
                and b_name.startswith("sidecar-")
            ):
                records.extend(read_activity_records(b_dir))

        exp_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
        exp_multi_credit: dict[str, float] = defaultdict(float)
        meas_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
        inline_meas_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
        rev_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
        rev_multi_credit: dict[str, float] = defaultdict(float)
        prenode_intervals: dict[tuple[str, str, int], list[tuple[float, float]]] = defaultdict(list)

        for rec in records:
            if rec.end_seconds <= rec.start_seconds:
                continue
            seat_key = _canonical_prenode_seat_key(rec.workgroup, rec.agent)
            if not rec.node_ids:
                if rec.kind in _EXPLORING_ACTIVITY_KINDS:
                    prenode_intervals[seat_key] = merge_closed_active_work_interval(
                        prenode_intervals[seat_key],
                        rec.start_seconds,
                        rec.end_seconds,
                    )
                continue
            prenode_intervals.pop(seat_key, None)
            kind = rec.kind
            role_low = rec.role.lower()
            span = rec.end_seconds - rec.start_seconds
            if kind in _REVIEW_ACTIVITY_KINDS or role_low == "checker":
                if len(rec.node_ids) == 1:
                    nid = rec.node_ids[0]
                    rev_intervals[nid] = merge_closed_active_work_interval(
                        rev_intervals[nid], rec.start_seconds, rec.end_seconds
                    )
                else:
                    share = span / len(rec.node_ids)
                    for nid in rec.node_ids:
                        rev_multi_credit[nid] += share
            elif kind == "measuring" or role_low == "experimenter":
                if len(rec.node_ids) == 1:
                    nid = rec.node_ids[0]
                    if rec.step == "inline_fast_screen":
                        inline_meas_intervals[nid] = merge_closed_active_work_interval(
                            inline_meas_intervals[nid], rec.start_seconds, rec.end_seconds
                        )
                    else:
                        meas_intervals[nid] = merge_closed_active_work_interval(
                            meas_intervals[nid], rec.start_seconds, rec.end_seconds
                        )
            elif kind in _EXPLORING_ACTIVITY_KINDS:
                if len(rec.node_ids) == 1:
                    nid = rec.node_ids[0]
                    exp_intervals[nid] = merge_closed_active_work_interval(
                        exp_intervals[nid], rec.start_seconds, rec.end_seconds
                    )
                else:
                    share = span / len(rec.node_ids)
                    for nid in rec.node_ids:
                        exp_multi_credit[nid] += share

        self._has_activity = bool(records) or self.activity_path.is_file()
        self._closed_exploring = {k: tuple(v) for k, v in exp_intervals.items()}
        self._multi_exploring = dict(exp_multi_credit)
        self._closed_measuring = {k: tuple(v) for k, v in meas_intervals.items()}
        self._closed_inline_measuring = {k: tuple(v) for k, v in inline_meas_intervals.items()}
        self._closed_review = {k: tuple(v) for k, v in rev_intervals.items()}
        self._multi_review = dict(rev_multi_credit)
        self._closed_prenode = {k: tuple(v) for k, v in prenode_intervals.items() if v}


def extract_active_leases_from_snapshots(
    primary_states: Mapping[str, object] | None,
    raw_checkpoint: Mapping[str, object] | None,
    extra_state_maps: Sequence[Mapping[str, object]] = (),
) -> dict[str, _ActiveLeaseTiming]:
    """Merge active hardware leases from `agent_states.json` (authoritative) and `checkpoint.json`."""
    ckpt_leases: dict[str, _ActiveLeaseTiming] = {}
    lease_seq = 0
    if isinstance(raw_checkpoint, Mapping) and isinstance(
        raw_ir := raw_checkpoint.get("interrupted_runs"), Mapping
    ):
        for raw_eid, entry in raw_ir.items():
            eid = str(raw_eid).strip().lstrip("#")
            if not eid or not isinstance(entry, Mapping):
                continue
            raw_cmds = entry.get("experiment_commands")
            has_cmds = isinstance(raw_cmds, list) and any(
                isinstance(c, str) and bool(c.strip()) for c in raw_cmds
            )
            raw_standby = entry.get("co_lease_standby")
            raw_exec_mode = str(entry.get("execution_mode") or "").strip() or None
            ckpt_leases[eid] = _ActiveLeaseTiming(
                owner=str(entry.get("owner") or "").strip(),
                started_at_elapsed=_optional_nonneg_float(entry.get("started_at_elapsed")),
                started_at_epoch=_optional_pos_float(entry.get("started_at_epoch")),
                estimated_seconds=_optional_pos_int(entry.get("estimated_seconds")),
                live_target_seconds=_optional_pos_int(entry.get("live_target_seconds")),
                execution_mode=raw_exec_mode,
                units=_clean_unit_tuple(entry.get("units")),
                pid=_optional_pos_int(entry.get("pid")),
                pid_running=False,
                has_commands=has_cmds,
                shared_pipeline=bool(entry.get("shared_pipeline")),
                co_lease_standby=raw_standby if isinstance(raw_standby, bool) else None,
                is_inline_fast_screen=bool(entry.get("is_inline_fast_screen")),
                order_index=lease_seq,
            )
            lease_seq += 1

    has_primary_live_list = isinstance(primary_states, Mapping) and isinstance(
        primary_states.get("hardware_leases"), list
    )
    active_leases: dict[str, _ActiveLeaseTiming] = (
        {} if has_primary_live_list else dict(ckpt_leases)
    )

    scan_maps = [
        *([primary_states] if isinstance(primary_states, Mapping) else ()),
        *extra_state_maps,
    ]
    for st_map in scan_maps:
        raw_hl = st_map.get("hardware_leases")
        if not isinstance(raw_hl, list):
            continue
        for entry in raw_hl:
            if not isinstance(entry, Mapping):
                continue
            eid = str(entry.get("item_id") or "").strip().lstrip("#")
            if not eid:
                continue
            prev = active_leases.get(eid) or ckpt_leases.get(eid)
            owner = str(entry.get("owner") or "").strip() or (prev.owner if prev else "")
            s_el = _optional_nonneg_float(entry.get("started_at_elapsed"))
            s_ep = _optional_pos_float(entry.get("started_at_epoch"))
            est = _optional_pos_int(entry.get("estimated_seconds"))
            live_tgt = _optional_pos_int(entry.get("live_target_seconds"))
            exec_mode = str(entry.get("execution_mode") or "").strip() or None
            units = _clean_unit_tuple(entry.get("units"))
            pid = _optional_pos_int(entry.get("pid"))
            pid_running = bool(entry.get("pid_running"))
            raw_cmds = entry.get("experiment_commands")
            has_cmds = (
                isinstance(raw_cmds, list)
                and any(isinstance(c, str) and bool(c.strip()) for c in raw_cmds)
            ) or (prev.has_commands if prev is not None else False)
            shared = bool(entry.get("shared_pipeline")) or (
                prev.shared_pipeline if prev is not None else False
            )
            raw_standby = entry.get("co_lease_standby")
            standby = (
                raw_standby
                if isinstance(raw_standby, bool)
                else (prev.co_lease_standby if prev is not None else None)
            )
            inline_fast = bool(entry.get("is_inline_fast_screen")) or (
                prev.is_inline_fast_screen if prev is not None else False
            )
            order_idx = prev.order_index if prev is not None else lease_seq
            if prev is None:
                lease_seq += 1
            active_leases[eid] = _ActiveLeaseTiming(
                owner=owner,
                started_at_elapsed=(
                    s_el if s_el is not None else (prev.started_at_elapsed if prev else None)
                ),
                started_at_epoch=(
                    s_ep if s_ep is not None else (prev.started_at_epoch if prev else None)
                ),
                estimated_seconds=(
                    est if est is not None else (prev.estimated_seconds if prev else None)
                ),
                live_target_seconds=(
                    live_tgt
                    if live_tgt is not None
                    else (
                        prev.live_target_seconds
                        if (prev is not None and "live_target_seconds" not in entry)
                        else None
                    )
                ),
                execution_mode=(
                    exec_mode if exec_mode is not None else (prev.execution_mode if prev else None)
                ),
                units=units or (prev.units if prev is not None else ()),
                pid=pid if pid is not None else (prev.pid if prev is not None else None),
                pid_running=pid_running,
                has_commands=has_cmds,
                shared_pipeline=shared,
                co_lease_standby=standby,
                is_inline_fast_screen=inline_fast,
                order_index=order_idx,
            )

    if len(active_leases) > 1:
        lease_items = list(active_leases.items())
        for idx, (eid_a, lease_a) in enumerate(lease_items):
            if lease_a.shared_pipeline:
                continue
            for _, lease_b in lease_items[idx + 1 :]:
                if (
                    bool(set(lease_a.units) & set(lease_b.units))
                    if (lease_a.units and lease_b.units)
                    else True
                ):
                    active_leases[eid_a] = replace(lease_a, shared_pipeline=True)
                    break
    return active_leases


def is_active_lease_standby(
    eid: str,
    active_leases: Mapping[str, _ActiveLeaseTiming],
) -> bool:
    """Return `True` when `eid`'s hardware lease is waiting behind an overlapping active lease."""
    lease = active_leases.get(eid)
    if lease is None:
        return False
    if lease.co_lease_standby is not None:
        return bool(lease.co_lease_standby)
    if lease.is_executing_on_hardware:
        return False
    self_key = (
        lease.started_at_elapsed if lease.started_at_elapsed is not None else float("inf"),
        lease.order_index,
    )
    for other_eid, other in active_leases.items():
        if other_eid == eid:
            continue
        overlaps = (
            bool(set(other.units) & set(lease.units)) if (other.units and lease.units) else True
        )
        if not overlaps:
            continue
        if other.is_executing_on_hardware:
            return True
        other_key = (
            other.started_at_elapsed if other.started_at_elapsed is not None else float("inf"),
            other.order_index,
        )
        if other_key < self_key:
            return True
    return False


def is_co_lease_standby_node(
    item: ExplorationItem | None,
    context: SessionPhaseTimingContext,
) -> bool:
    """Return `True` when an `"experimenting"` DB item is waiting in co-lease standby."""
    if (
        item is None
        or item.exploration_id is None
        or item.status != "experimenting"
        or item.branch_stop_reason
    ):
        return False
    eid = item.exploration_id
    if eid in context.active_leases_by_node:
        return is_active_lease_standby(eid, context.active_leases_by_node)
    if context.active_leases_by_node:
        return eid not in context.sole_measuring_turn_nodes
    has_live_meas = any(
        ph == "experimenting" for ph, _ in context.live_turn_starts_by_node.get(eid, ())
    )
    return bool(has_live_meas and eid not in context.lead_measuring_turn_nodes)


def format_card_total_status_parts(
    raw_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    timings: NodePhaseTimings,
    *,
    language: UiLanguage = "en",
    compact: bool = False,
    reused_label: str = "",
) -> tuple[str, str]:
    """Return `(status_text, total_clause)` for the card status row (`实验中`, `共 2h 18m`)."""
    if item is None:
        return (raw_label, "")
    show_total = (
        timings.total_seconds > 0
        or timings.active_phase is not None
        or (
            not item.reused_from
            and status
            in (
                "exploring",
                "approved",
                "queued_for_experiment",
                "experimenting",
                "pending_confirmation",
            )
            and (
                timings.has_exploring_history
                or timings.has_queued_history
                or timings.has_experiment_history
                or timings.has_review_history
            )
        )
    )
    if show_total:
        dur = format_minute_duration(timings.total_seconds)
        if language == "zh":
            return (raw_label, dur if compact else f"共 {dur}")
        return (raw_label, dur if compact else f"total {dur}")
    if item.reused_from and reused_label:
        return (raw_label, reused_label)
    return (raw_label, "")


def reserved_card_status_template(
    raw_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    timings: NodePhaseTimings,
    *,
    language: UiLanguage = "en",
    compact: bool = False,
    reused_label: str = "",
) -> str:
    """Return the anti-jitter status+total reservation string for `measure_card_natural_width`."""
    status_text, total_clause = format_card_total_status_parts(
        raw_label,
        item,
        status,
        timings,
        language=language,
        compact=compact,
        reused_label=reused_label,
    )
    if not total_clause:
        return status_text
    if timings.active_phase is None:
        return f"{status_text}  {total_clause}"
    dur_template = "99h 59m" if timings.total_seconds >= 36_000 else "9h 59m"
    if language == "zh":
        reserved_clause = dur_template if compact else f"共 {dur_template}"
    else:
        reserved_clause = dur_template if compact else f"total {dur_template}"
    return f"{status_text}  {reserved_clause}"


def format_card_phase_breakdown_row(
    timings: NodePhaseTimings,
    *,
    status: DisplayStatus | None,
    language: UiLanguage,
    inner_width: int,
    muted: bool = False,
) -> Text | None:
    """Build a 1-line per-phase summary listing only active or occurred phases within `inner_width`."""
    is_zh = language == "zh"
    show_estimate = bool(
        timings.estimated_experiment_seconds
        and (
            timings.active_phase == "experimenting"
            or (status == "experimenting" and not timings.co_lease_standby)
        )
    )
    est_val = (
        format_minute_duration(timings.estimated_experiment_seconds)
        if show_estimate and timings.estimated_experiment_seconds is not None
        else ""
    )

    raw_phases: tuple[tuple[ActiveNodePhase, str, str, str, int, bool], ...] = (
        (
            "exploring",
            "探索" if is_zh else "Explore",
            "探索" if is_zh else "Explore",
            "探索" if is_zh else "Exp",
            timings.exploring_seconds,
            timings.has_exploring_history,
        ),
        (
            "queued",
            "排队" if is_zh else "Queue",
            "排队" if is_zh else "Queue",
            "排队" if is_zh else "Queue",
            timings.queued_seconds,
            timings.has_queued_history,
        ),
        (
            "experimenting",
            "实验" if is_zh else "Experiment",
            "实验" if is_zh else "Eval",
            "实验" if is_zh else "Eval",
            timings.experiment_seconds,
            timings.has_experiment_history,
        ),
        (
            "reviewing",
            "审查" if is_zh else "Review",
            "审查" if is_zh else "Review",
            "审查" if is_zh else "Rev",
            timings.review_seconds,
            timings.has_review_history,
        ),
    )
    present = [entry for entry in raw_phases if entry[5]]
    if not present:
        return None

    paused_focus: ActiveNodePhase | None = None
    if timings.active_phase is None and not muted:
        if status == "queued_for_experiment" or timings.co_lease_standby:
            paused_focus = "queued"
        elif status == "experimenting":
            paused_focus = "experimenting"
        elif status == "pending_confirmation":
            paused_focus = "reviewing"
        elif status in ("exploring", "approved"):
            paused_focus = "exploring"

    full_est = (f" (预计 {est_val})" if is_zh else f" (est. {est_val})") if est_val else ""
    short_est = f"/{est_val}" if est_val else ""
    layout_variants: tuple[tuple[int, str, str], ...] = (
        (1, "  ", full_est),
        (2, "  ", full_est),
        (3, "  ", full_est),
        (3, "  ", short_est),
        (3, " ", short_est),
        (3, " ", ""),
    )

    chosen_variant = layout_variants[-1]
    for variant in layout_variants:
        label_idx, sep, est_sfx = variant
        plain_parts: list[str] = []
        for entry in present:
            p_key = entry[0]
            lbl = entry[label_idx]
            dur_txt = format_minute_duration(entry[4])
            sfx = est_sfx if p_key == "experimenting" else ""
            plain_parts.append(f"{lbl} {dur_txt}{sfx}")
        if Text(sep.join(plain_parts), no_wrap=True).cell_len <= inner_width:
            chosen_variant = variant
            break

    label_idx, sep, est_sfx = chosen_variant
    line = Text(no_wrap=True)
    for idx, entry in enumerate(present):
        if idx > 0:
            line.append(sep, style="dim")
        p_key = entry[0]
        lbl = entry[label_idx]
        dur_txt = format_minute_duration(entry[4])
        sfx = est_sfx if p_key == "experimenting" else ""
        if timings.active_phase == p_key and not muted:
            p_style = _ACTIVE_PHASE_STYLES[p_key]
            line.append(f"{lbl} {dur_txt}", style=p_style)
            if sfx:
                est_style = COLOR_SKY if sfx.startswith(" (") else p_style
                line.append(sfx, style=est_style)
        elif paused_focus == p_key:
            line.append(f"{lbl} ", style="dim")
            line.append(f"{dur_txt}{sfx}", style="")
        else:
            line.append(f"{lbl} {dur_txt}{sfx}", style="dim")

    if line.cell_len > inner_width:
        line.truncate(inner_width, overflow="ellipsis")
    return line


def resolve_node_phase_timings(
    item: ExplorationItem | None,
    *,
    status: DisplayStatus | None,
    subphase: str | None,
    inactive: bool,
    show_live_progress: bool,
    live_active_seconds: float | None,
    now_epoch: float,
    context: SessionPhaseTimingContext,
) -> NodePhaseTimings:
    """Resolve `NodePhaseTimings` (`Explore`, `Queue`, `Experiment`, `Review`, `Total`) in O(1)."""
    if item is None or item.exploration_id is None:
        return NodePhaseTimings()
    eid = item.exploration_id
    co_lease_standby = is_co_lease_standby_node(item, context)

    active_phase: ActiveNodePhase | None = None
    if (
        show_live_progress
        and not inactive
        and not item.branch_stop_reason
        and status not in ("mature", "retired", "rejected", "blocked", None)
    ):
        if status == "queued_for_experiment" or co_lease_standby:
            active_phase = "queued"
        elif status == "experimenting":
            active_phase = "experimenting"
        elif subphase == "reviewing":
            active_phase = "reviewing"
        elif status == "pending_confirmation":
            active_phase = (
                "reviewing"
                if any(ph == "reviewing" for ph, _ in context.live_turn_starts_by_node.get(eid, ()))
                else None
            )
        elif status in ("exploring", "approved") and subphase is None:
            active_phase = "exploring"

    closed_exp = list(context.closed_exploring_by_node.get(eid, ()))
    closed_meas = context.closed_measuring_by_node.get(eid, ())
    closed_inline_meas = context.closed_inline_measuring_by_node.get(eid, ())
    closed_rev = list(context.closed_review_by_node.get(eid, ()))
    live_turns = context.live_turn_starts_by_node.get(eid, ())
    lease_info = context.active_leases_by_node.get(eid)

    # 1. Exploring phase seconds (carving out nested in-turn `inline_fast_screen` evaluation spans)
    exp_intervals = list(closed_exp)
    has_open_live_exp = active_phase == "exploring" or bool(
        lease_info is not None and lease_info.is_inline_fast_screen and not co_lease_standby
    )
    if has_open_live_exp and live_active_seconds is not None:
        live_exp_starts = [ts for ph, ts in live_turns if ph == "exploring"]
        if live_exp_starts:
            for ts in live_exp_starts:
                if live_active_seconds > ts:
                    exp_intervals = merge_closed_active_work_interval(
                        exp_intervals, ts, live_active_seconds
                    )
        elif item.active_work_started_at_seconds is not None:
            ts = float(item.active_work_started_at_seconds)
            if live_active_seconds > ts:
                exp_intervals = merge_closed_active_work_interval(
                    exp_intervals, ts, live_active_seconds
                )
        elif (
            not exp_intervals
            and item.started_at_seconds is not None
            and item.total_experiment_seconds() == 0
        ):
            ts = float(item.started_at_seconds)
            if live_active_seconds > ts:
                exp_intervals = merge_closed_active_work_interval(
                    exp_intervals, ts, live_active_seconds
                )

    nested_carveouts: list[tuple[float, float]] = list(closed_inline_meas)
    for ms, me in closed_meas:
        if any(es - 0.5 <= ms and me <= ee + 0.5 for es, ee in exp_intervals):
            nested_carveouts = merge_closed_active_work_interval(nested_carveouts, ms, me)
    if (
        lease_info is not None
        and lease_info.is_inline_fast_screen
        and not co_lease_standby
        and live_active_seconds is not None
    ):
        inline_live_start = lease_info.started_at_elapsed
        if inline_live_start is None and lease_info.started_at_epoch is not None:
            inline_live_start = project_wall_epoch_to_active_clock(
                lease_info.started_at_epoch,
                context.active_windows,
                current_elapsed=live_active_seconds,
                clock_running=show_live_progress,
                now_epoch=now_epoch,
            )
        if inline_live_start is not None and live_active_seconds > inline_live_start:
            nested_carveouts = merge_closed_active_work_interval(
                nested_carveouts, inline_live_start, live_active_seconds
            )
    if exp_intervals and nested_carveouts:
        exp_intervals = _subtract_1d_intervals(exp_intervals, nested_carveouts)

    if exp_intervals or context.multi_exploring_credit_by_node.get(eid, 0.0) > 0.0:
        exploring_float = sum(max(0.0, e - s) for s, e in exp_intervals) + float(
            context.multi_exploring_credit_by_node.get(eid, 0.0)
        )
    elif not context.has_activity_ledger:
        fallback_clock = live_active_seconds if active_phase == "exploring" else None
        raw_node = float(item.node_duration_seconds(fallback_clock) or 0)
        exploring_float = max(0.0, raw_node - float(item.total_experiment_seconds()))
    elif (
        item.active_work_seconds is not None
        and not closed_meas
        and not closed_inline_meas
        and not closed_rev
        and item.total_experiment_seconds() == 0
    ):
        exploring_float = float(item.active_work_seconds)
        if (
            active_phase == "exploring"
            and item.active_work_started_at_seconds is not None
            and live_active_seconds is not None
        ):
            exploring_float += max(
                0.0, live_active_seconds - float(item.active_work_started_at_seconds)
            )
    else:
        exploring_float = 0.0

    # 2. Experiment phase seconds & display-only anti-inversion estimate
    raw_round_estimate = (
        lease_info.live_target_seconds
        if (lease_info is not None and lease_info.live_target_seconds is not None)
        else (
            lease_info.estimated_seconds
            if (lease_info is not None and lease_info.estimated_seconds is not None)
            else (
                item.estimated_seconds
                if item.estimated_seconds is not None
                else item.expected_duration_seconds
            )
        )
    )

    if item.status == "experimenting" and not co_lease_standby:
        prior_completed_exp = _completed_experiment_round_seconds(
            item,
            closed_exp=closed_exp,
            closed_meas=closed_meas,
            closed_inline_meas=closed_inline_meas,
            exclude_open_live_round=True,
        )
        live_run = 0.0
        if (
            lease_info is not None
            and lease_info.started_at_elapsed is not None
            and live_active_seconds is not None
        ):
            live_run = max(0.0, live_active_seconds - lease_info.started_at_elapsed)
        elif lease_info is not None and lease_info.started_at_epoch is not None:
            projected_start = project_wall_epoch_to_active_clock(
                lease_info.started_at_epoch,
                context.active_windows,
                current_elapsed=live_active_seconds,
                clock_running=show_live_progress,
                now_epoch=now_epoch,
            )
            if projected_start is not None and live_active_seconds is not None:
                live_run = max(0.0, live_active_seconds - projected_start)
            elif show_live_progress:
                live_run = max(0.0, now_epoch - lease_info.started_at_epoch)
        elif (
            live_meas_starts := [ts for ph, ts in live_turns if ph == "experimenting"]
        ) and live_active_seconds is not None:
            live_run = max(0.0, live_active_seconds - min(live_meas_starts))
        elif closed_meas:
            last_exp_end = closed_exp[-1][1] if closed_exp else 0.0
            post_handoff_meas = [(s, e) for s, e in closed_meas if s >= last_exp_end - 1.0]
            if post_handoff_meas:
                first_m_start = post_handoff_meas[0][0]
                if show_live_progress and live_active_seconds is not None:
                    live_run = max(0.0, live_active_seconds - first_m_start)
                else:
                    live_run = max(0.0, post_handoff_meas[-1][1] - first_m_start)
        elif show_live_progress and live_active_seconds is not None:
            fallback_start = (
                float(item.active_work_started_at_seconds)
                if item.active_work_started_at_seconds is not None
                else (
                    closed_exp[-1][1]
                    if closed_exp
                    else (
                        float(item.started_at_seconds)
                        if item.started_at_seconds is not None
                        else live_active_seconds
                    )
                )
            )
            live_run = max(0.0, live_active_seconds - fallback_start)
        experiment_float = prior_completed_exp + live_run
        if raw_round_estimate is not None:
            effective_round_est = _resolve_live_round_display_estimate(
                int(raw_round_estimate),
                live_run,
                show_live_progress=show_live_progress,
            )
            estimated_exp: int | None = max(0, round(prior_completed_exp)) + effective_round_est
        else:
            estimated_exp = None
    else:
        experiment_float = _completed_experiment_round_seconds(
            item,
            closed_exp=closed_exp,
            closed_meas=closed_meas,
            closed_inline_meas=closed_inline_meas,
            exclude_open_live_round=False,
        )
        if raw_round_estimate is not None and item.status in (
            "queued_for_experiment",
            "experimenting",
        ):
            prior_completed_exp = _completed_experiment_round_seconds(
                item,
                closed_exp=closed_exp,
                closed_meas=closed_meas,
                closed_inline_meas=closed_inline_meas,
                exclude_open_live_round=True,
            )
            estimated_exp = max(0, round(prior_completed_exp)) + int(raw_round_estimate)
        else:
            estimated_exp = raw_round_estimate

    # 3. Queued phase seconds (including co-leased standby waiting behind an active sibling)
    live_exp_turn_starts = tuple(ts for ph, ts in live_turns if ph == "exploring")
    derived_queued = _derive_historical_queued_seconds(
        item,
        closed_exp=closed_exp,
        closed_meas=closed_meas,
        closed_inline_meas=closed_inline_meas,
        live_exp_starts=live_exp_turn_starts,
        lease_info=None if co_lease_standby else lease_info,
        co_lease_standby=co_lease_standby,
        active_windows=context.active_windows,
        clock_running=show_live_progress,
        live_active_seconds=live_active_seconds,
        now_epoch=now_epoch,
    )
    base_queued = max(float(context.recorded_queued_by_node.get(eid, 0.0)), derived_queued)

    live_queued = 0.0
    if co_lease_standby:
        if (
            lease_info is not None
            and lease_info.started_at_elapsed is not None
            and live_active_seconds is not None
        ):
            live_queued = max(0.0, live_active_seconds - lease_info.started_at_elapsed)
        elif lease_info is not None and lease_info.started_at_epoch is not None:
            projected_s = project_wall_epoch_to_active_clock(
                lease_info.started_at_epoch,
                context.active_windows,
                current_elapsed=live_active_seconds,
                clock_running=show_live_progress,
                now_epoch=now_epoch,
            )
            if projected_s is not None and live_active_seconds is not None:
                live_queued = max(0.0, live_active_seconds - projected_s)
            elif show_live_progress:
                live_queued = max(0.0, now_epoch - lease_info.started_at_epoch)
        else:
            live_queued = _live_open_queue_wait(
                item,
                eid=eid,
                closed_exp=closed_exp,
                closed_meas=closed_meas,
                context=context,
                show_live_progress=show_live_progress,
                live_active_seconds=live_active_seconds,
                now_epoch=now_epoch,
            )
    elif item.status == "queued_for_experiment" or status == "queued_for_experiment":
        live_queued = _live_open_queue_wait(
            item,
            eid=eid,
            closed_exp=closed_exp,
            closed_meas=closed_meas,
            context=context,
            show_live_progress=show_live_progress,
            live_active_seconds=live_active_seconds,
            now_epoch=now_epoch,
        )
    queued_float = base_queued + live_queued

    # 4. Review phase seconds
    rev_intervals = list(closed_rev)
    if active_phase == "reviewing" and live_active_seconds is not None:
        live_rev_starts = [ts for ph, ts in live_turns if ph == "reviewing"]
        if live_rev_starts:
            for ts in live_rev_starts:
                if live_active_seconds > ts:
                    rev_intervals = merge_closed_active_work_interval(
                        rev_intervals, ts, live_active_seconds
                    )
        else:
            rev_anchor = max(
                closed_exp[-1][1] if closed_exp else 0.0,
                float(item.measured_at_seconds or 0.0),
                float(item.started_at_seconds or 0.0),
            )
            if rev_anchor > 0.0 and live_active_seconds > rev_anchor:
                rev_intervals = merge_closed_active_work_interval(
                    rev_intervals, rev_anchor, live_active_seconds
                )
    review_float = sum(max(0.0, e - s) for s, e in rev_intervals) + float(
        context.multi_review_credit_by_node.get(eid, 0.0)
    )

    exp_s = max(0, round(exploring_float))
    que_s = max(0, round(queued_float))
    run_s = max(0, round(experiment_float))
    rev_s = max(0, round(review_float))
    tot_s = exp_s + que_s + run_s + rev_s

    # Never report `<1m` for a completed/unstarted phase whose elapsed duration is 0 seconds.
    has_exp_hist = (
        active_phase == "exploring"
        or exp_s > 0
        or (
            not item.reused_from
            and status in ("exploring", "approved")
            and item.started_at_seconds is not None
        )
    )
    has_que_hist = (
        active_phase == "queued"
        or status == "queued_for_experiment"
        or co_lease_standby
        or que_s > 0
    )
    has_run_hist = (
        active_phase == "experimenting"
        or (item.status == "experimenting" and not co_lease_standby)
        or run_s > 0
    )
    has_rev_hist = (
        active_phase == "reviewing"
        or status == "pending_confirmation"
        or subphase in ("reviewing", "queued_for_review")
        or rev_s > 0
    )

    return NodePhaseTimings(
        exploring_seconds=exp_s,
        queued_seconds=que_s,
        experiment_seconds=run_s,
        review_seconds=rev_s,
        total_seconds=tot_s,
        estimated_experiment_seconds=estimated_exp,
        active_phase=active_phase,
        co_lease_standby=co_lease_standby,
        has_exploring_history=has_exp_hist,
        has_queued_history=has_que_hist,
        has_experiment_history=has_run_hist,
        has_review_history=has_rev_hist,
    )


def _live_open_queue_wait(
    item: ExplorationItem,
    *,
    eid: str,
    closed_exp: Sequence[tuple[float, float]],
    closed_meas: Sequence[tuple[float, float]],
    context: SessionPhaseTimingContext,
    show_live_progress: bool,
    live_active_seconds: float | None,
    now_epoch: float,
) -> float:
    """Compute open queue/standby wait delta on the pause-excluded active session clock."""
    q_info = context.queued_starts_by_node.get(eid)
    if q_info is not None and q_info[0] is not None and live_active_seconds is not None:
        return max(0.0, live_active_seconds - q_info[0])
    if q_info is not None and q_info[1] is not None:
        projected_q = project_wall_epoch_to_active_clock(
            q_info[1],
            context.active_windows,
            current_elapsed=live_active_seconds,
            clock_running=show_live_progress,
            now_epoch=now_epoch,
        )
        if projected_q is not None and live_active_seconds is not None:
            return max(0.0, live_active_seconds - projected_q)
        if show_live_progress:
            return max(0.0, now_epoch - q_info[1])
    if live_active_seconds is not None:
        last_exp_end = closed_exp[-1][1] if closed_exp else 0.0
        post_handoff_meas_ends = (
            [e for s, e in closed_meas if s >= last_exp_end - 1.0]
            if eid in context.recorded_queued_by_node
            else []
        )
        q_anchor = (
            max(post_handoff_meas_ends)
            if post_handoff_meas_ends
            else (
                last_exp_end
                if closed_exp
                else (
                    float(item.started_at_seconds)
                    if item.started_at_seconds is not None
                    else live_active_seconds
                )
            )
        )
        return max(0.0, live_active_seconds - q_anchor)
    return 0.0


def _subtract_1d_intervals(
    base: Sequence[tuple[float, float]],
    carveouts: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract sorted/merged 1D `carveouts` from `base`, keeping positive segments."""
    if not base or not carveouts:
        return list(base)
    remaining = list(base)
    for cs, ce in carveouts:
        if ce <= cs:
            continue
        nxt: list[tuple[float, float]] = []
        for bs, be in remaining:
            if be <= cs or bs >= ce:
                nxt.append((bs, be))
                continue
            if bs < cs:
                nxt.append((bs, cs))
            if ce < be:
                nxt.append((ce, be))
        remaining = nxt
        if not remaining:
            break
    return [seg for seg in remaining if seg[1] - seg[0] > 1e-6]


def _is_nested_in_turn_eval(
    meas_at: float,
    dur_s: float,
    *,
    closed_exp: Sequence[tuple[float, float]],
    closed_inline_meas: Sequence[tuple[float, float]],
    live_exp_starts: Sequence[float] = (),
    live_active_seconds: float | None = None,
) -> bool:
    """Return `True` when `(meas_at, dur_s)` executed inline inside an exploring turn."""
    eval_start = meas_at - max(0.0, float(dur_s))
    if any(
        abs(me - meas_at) <= 2.5 or (ms - 1.5 <= eval_start and meas_at <= me + 2.5)
        for ms, me in closed_inline_meas
    ):
        return True
    if any(es - 0.5 <= eval_start and meas_at <= ee + 0.5 for es, ee in closed_exp):
        return True
    return bool(
        live_exp_starts
        and any(
            ts - 0.5 <= eval_start
            and (live_active_seconds is None or meas_at <= live_active_seconds + 2.5)
            for ts in live_exp_starts
        )
    )


def _completed_experiment_round_seconds(
    item: ExplorationItem,
    *,
    closed_exp: Sequence[tuple[float, float]],
    closed_meas: Sequence[tuple[float, float]],
    closed_inline_meas: Sequence[tuple[float, float]] = (),
    exclude_open_live_round: bool,
) -> float:
    """Reconcile completed multi-round experiment seconds across stages, retries, inline screens, and solo bounces."""
    db_exp_secs = float(item.current_experiment_seconds())
    all_closed_meas = (*closed_meas, *closed_inline_meas)
    if not closed_exp:
        base_total = float(item.total_experiment_seconds())
        if exclude_open_live_round and item.status in ("queued_for_experiment", "experimenting"):
            base_total = max(0.0, base_total - db_exp_secs)
        if base_total > 0.0:
            return base_total
        if not exclude_open_live_round and item.measurements and all_closed_meas:
            return sum(max(0.0, e - s) for s, e in all_closed_meas)
        return 0.0

    windows: list[tuple[float, float]] = []
    if closed_meas and closed_meas[0][0] < closed_exp[0][0] - 1.0:
        windows.append((0.0, closed_exp[0][0]))
    for idx, (_, exp_end) in enumerate(closed_exp):
        next_start = closed_exp[idx + 1][0] if idx + 1 < len(closed_exp) else float("inf")
        windows.append((exp_end, next_start))

    recorded_evals: list[tuple[float | None, float]] = [
        (
            float(st.measured_at_seconds) if st.measured_at_seconds is not None else None,
            float(st.effective_duration_seconds()),
        )
        for st in item.prior_stage_evaluations
    ]
    for rt in item.prior_retry_evaluations:
        recorded_evals.append(
            (
                float(rt.measured_at_seconds) if rt.measured_at_seconds is not None else None,
                float(max(0, rt.duration_seconds)),
            )
        )
    if item.measured_at_seconds is not None:
        m_at = float(item.measured_at_seconds)
        keep_current = (
            not exclude_open_live_round
            or item.status not in ("queued_for_experiment", "experimenting")
            or m_at < closed_exp[-1][1] + 2.0
            or _is_nested_in_turn_eval(
                m_at,
                db_exp_secs,
                closed_exp=closed_exp,
                closed_inline_meas=closed_inline_meas,
            )
        )
        if keep_current:
            recorded_evals.append((m_at, db_exp_secs))
    elif not exclude_open_live_round and db_exp_secs > 0.0:
        recorded_evals.append((None, db_exp_secs))

    inline_recorded_secs = 0.0
    consumed_inline_spans: set[int] = set()
    win_recorded_secs = [0.0] * len(windows)
    win_has_recorded = [False] * len(windows)
    unanchored_durs: list[float] = []
    for meas_at, dur_s in recorded_evals:
        if meas_at is None:
            if dur_s > 0.0:
                unanchored_durs.append(dur_s)
            continue
        if _is_nested_in_turn_eval(
            meas_at,
            dur_s,
            closed_exp=closed_exp,
            closed_inline_meas=closed_inline_meas,
        ):
            matched_idx = next(
                (
                    i
                    for i, (ms, me) in enumerate(closed_inline_meas)
                    if i not in consumed_inline_spans
                    and (
                        abs(me - meas_at) <= 2.5
                        or (ms - 1.5 <= meas_at - max(0.0, dur_s) and meas_at <= me + 2.5)
                    )
                ),
                None,
            )
            if matched_idx is not None:
                consumed_inline_spans.add(matched_idx)
                ms, me = closed_inline_meas[matched_idx]
                inline_recorded_secs += dur_s if dur_s > 0.0 else max(0.0, me - ms)
            else:
                inline_recorded_secs += dur_s
            continue
        target_idx: int | None = None
        for idx, (w_start, _) in enumerate(windows):
            if w_start <= meas_at + 2.0:
                target_idx = idx
        if target_idx is None:
            if dur_s > 0.0:
                unanchored_durs.append(dur_s)
            continue
        win_has_recorded[target_idx] = True
        if dur_s > 0.0:
            win_recorded_secs[target_idx] += dur_s
        else:
            w_start, w_end = windows[target_idx]
            win_recorded_secs[target_idx] += sum(
                max(0.0, min(me, w_end) - max(ms, w_start))
                for ms, me in closed_meas
                if me > w_start - 1.0 and ms < w_end + 1.0
            )

    for i, (ms, me) in enumerate(closed_inline_meas):
        if i not in consumed_inline_spans:
            inline_recorded_secs += max(0.0, me - ms)

    unrecorded_win_solos: list[float] = []
    max_closed_idx = len(windows) - 1 if exclude_open_live_round else len(windows)
    for idx in range(max_closed_idx):
        if win_has_recorded[idx]:
            continue
        w_start, w_end = windows[idx]
        if (
            w_end == float("inf")
            and item.status in ("exploring", "approved", "queued_for_experiment", "experimenting")
            and not item.measurements
        ):
            continue
        win_solo = sum(
            max(0.0, min(me, w_end) - max(ms, w_start))
            for ms, me in closed_meas
            if me > w_start - 1.0 and ms < w_end + 1.0
        )
        unrecorded_win_solos.append(win_solo)

    # Pair any legacy timestamp-less retry records in chronological attempt order against
    # active unrecorded evaluation windows so subsequent pre-report bounce windows stay intact.
    active_unrec_solos = [s for s in unrecorded_win_solos if s > 0.0]
    paired_extra = 0.0
    pair_count = max(len(unanchored_durs), len(active_unrec_solos))
    for p_idx in range(pair_count):
        u_dur = unanchored_durs[p_idx] if p_idx < len(unanchored_durs) else 0.0
        s_dur = active_unrec_solos[p_idx] if p_idx < len(active_unrec_solos) else 0.0
        paired_extra += max(u_dur, s_dur)

    return inline_recorded_secs + sum(win_recorded_secs) + paired_extra


def _derive_historical_queued_seconds(
    item: ExplorationItem,
    *,
    closed_exp: Sequence[tuple[float, float]],
    closed_meas: Sequence[tuple[float, float]],
    closed_inline_meas: Sequence[tuple[float, float]] = (),
    live_exp_starts: Sequence[float] = (),
    lease_info: _ActiveLeaseTiming | None,
    co_lease_standby: bool = False,
    active_windows: Sequence[ActiveClockWindow],
    clock_running: bool,
    live_active_seconds: float | None,
    now_epoch: float,
) -> float:
    """Derive active-clock queue wait gaps between Explorer handoff and Experimenter claim for legacy DB rows."""
    if not closed_exp or item.reused_from:
        return 0.0
    total_q = 0.0
    eval_windows: list[tuple[float, int]] = [
        (float(st.measured_at_seconds), st.effective_duration_seconds())
        for st in item.prior_stage_evaluations
        if st.measured_at_seconds is not None
    ]
    for rt in item.prior_retry_evaluations:
        if rt.measured_at_seconds is not None:
            eval_windows.append((float(rt.measured_at_seconds), int(rt.duration_seconds)))
    if (
        item.status != "experimenting" or co_lease_standby
    ) and item.measured_at_seconds is not None:
        eval_windows.append((float(item.measured_at_seconds), item.current_experiment_seconds()))

    used_enq_ends: set[float] = set()
    for meas_at, dur_s in eval_windows:
        if _is_nested_in_turn_eval(
            meas_at,
            float(dur_s),
            closed_exp=closed_exp,
            closed_inline_meas=closed_inline_meas,
            live_exp_starts=live_exp_starts,
            live_active_seconds=live_active_seconds,
        ):
            continue
        max_handoff_clock = (meas_at - float(dur_s) + 2.0) if dur_s > 0 else (meas_at + 0.5)
        prior_ends = [e for _, e in closed_exp if e <= max_handoff_clock and e not in used_enq_ends]
        if not prior_ends and dur_s > 0:
            prior_ends = [e for _, e in closed_exp if e <= meas_at + 0.5 and e not in used_enq_ends]
        if not prior_ends:
            continue
        t_enq = prior_ends[-1]
        used_enq_ends.add(t_enq)
        candidates: list[float] = []
        if dur_s > 0:
            candidates.append(max(t_enq, meas_at - float(dur_s)))
        first_m = next((s for s, _ in closed_meas if t_enq - 1.0 <= s <= meas_at + 1.0), None)
        if first_m is not None:
            candidates.append(max(t_enq, first_m))
        if candidates:
            claim_t = min(candidates)
            total_q += max(0.0, claim_t - t_enq)

    if (
        item.status == "experimenting"
        and lease_info is not None
        and not lease_info.is_inline_fast_screen
    ):
        unused_ends = [e for _, e in closed_exp if e not in used_enq_ends]
        if unused_ends:
            t_enq = unused_ends[-1]
            used_enq_ends.add(t_enq)
            claim_t: float | None = None
            if lease_info.started_at_elapsed is not None:
                claim_t = lease_info.started_at_elapsed
            elif lease_info.started_at_epoch is not None:
                claim_t = project_wall_epoch_to_active_clock(
                    lease_info.started_at_epoch,
                    active_windows,
                    current_elapsed=live_active_seconds,
                    clock_running=clock_running,
                    now_epoch=now_epoch,
                )
            if claim_t is None and closed_meas:
                claim_t = next((s for s, _ in closed_meas if s >= t_enq - 1.0), None)
            if claim_t is not None and claim_t > t_enq:
                total_q += claim_t - t_enq

    for idx, (_, exp_end) in enumerate(closed_exp[:-1]):
        if exp_end in used_enq_ends:
            continue
        next_exp_start = closed_exp[idx + 1][0]
        retry_claim = next(
            (s for s, _ in closed_meas if exp_end - 1.0 <= s < next_exp_start),
            None,
        )
        if retry_claim is not None and retry_claim > exp_end:
            used_enq_ends.add(exp_end)
            total_q += retry_claim - exp_end

    return total_q


def _resolve_live_round_display_estimate(
    base_estimate_seconds: int,
    live_run_seconds: float,
    *,
    show_live_progress: bool,
) -> int:
    """Compute a proportional anti-inversion display ceiling without inflating sub-minute runs at t=0.

    Keeps sub-minute fast-screen and `hot_reload` estimates (`<= 30s`) intact until elapsed time
    genuinely reaches `90%` of `base_estimate_seconds`, then extends smoothly by `15%` (bounded to
    `[5s, 60s]`) so neither sub-minute `<1m` badges nor multi-minute `15m (est. 16m)` labels invert.
    """
    base = max(1, int(base_estimate_seconds))
    live_round_s = max(0, round(live_run_seconds))
    if not show_live_progress or live_run_seconds <= 0.0:
        return max(base, live_round_s)
    lead_window = min(15.0, float(base) * 0.1)
    if live_run_seconds >= max(1.0, float(base) - lead_window):
        headroom = min(60, max(5, round(float(base) * 0.15)))
        return max(base, live_round_s + headroom)
    return max(base, live_round_s)


def resolve_provisional_elapsed_seconds(
    turn_started_at_seconds: float | None,
    *,
    workgroup: str,
    agent: str,
    step: str = "",
    show_live_progress: bool,
    live_active_seconds: float | None,
    context: SessionPhaseTimingContext,
) -> tuple[int, bool]:
    """Resolve `(elapsed_seconds, has_elapsed)` for the current pre-node cycle on the active clock."""
    _ = step
    seat_key = _canonical_prenode_seat_key(workgroup, agent)
    watermark = context.prenode_settled_by_seat.get(seat_key, 0.0)
    intervals: list[tuple[float, float]] = [
        (max(start_s, watermark), end_s)
        for start_s, end_s in context.closed_prenode_by_seat.get(seat_key, ())
        if end_s > watermark + 1e-3
    ]
    if turn_started_at_seconds is not None and live_active_seconds is not None:
        eff_start = max(turn_started_at_seconds, watermark)
        if live_active_seconds > eff_start:
            intervals = merge_closed_active_work_interval(
                intervals,
                eff_start,
                live_active_seconds,
            )
    total_float = sum(max(0.0, end_s - start_s) for start_s, end_s in intervals)
    total_s = max(0, round(total_float))
    has_elapsed = (show_live_progress and turn_started_at_seconds is not None) or total_s > 0
    return (total_s, has_elapsed)


def provisional_timing_signature(
    elapsed_seconds: int,
    *,
    has_elapsed: bool,
) -> tuple[bool, int]:
    """Return the minute-bucketed display signature for a provisional card's elapsed timer."""
    return (has_elapsed, minute_display_bucket(elapsed_seconds) if has_elapsed else -1)


def minute_display_bucket(seconds: int) -> int:
    """Return the integer minute bucket matching `format_minute_duration` (`0` for `<1m`)."""
    total = max(0, int(seconds))
    return 0 if total < 60 else (total + 30) // 60


def _canonical_prenode_seat_key(workgroup: str, agent: str) -> tuple[str, str, int]:
    """Normalize `(workgroup, agent)` across `-2`/`-3` seat rotations into one canonical seat key."""
    prefix, seat_num, _ = parse_member_seat_and_generation(agent)
    if seat_num > 0:
        return (workgroup.strip(), prefix.strip().lower(), seat_num)
    return (workgroup.strip(), agent.strip().lower(), 0)


def _clean_unit_tuple(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        return ()
    return tuple(str(u).strip() for u in raw if isinstance(u, str) and str(u).strip())


def _optional_nonneg_float(raw: object) -> float | None:
    if isinstance(raw, int | float) and not isinstance(raw, bool) and float(raw) >= 0.0:
        return float(raw)
    return None


def _optional_pos_float(raw: object) -> float | None:
    if isinstance(raw, int | float) and not isinstance(raw, bool) and float(raw) > 0.0:
        return float(raw)
    return None


def _optional_pos_int(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None
