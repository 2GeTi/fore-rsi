# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner per-phase exploration node lifecycle timing and equal-width stopwatch formatters.

Resolves the four lifecycle phases (`exploring`, `queued`, `experimenting`, `reviewing`) plus
`total_seconds` and `active_phase` for every `ExplorationItem` across both live sessions and
historical `lineage.sqlite3` databases with zero SQLite schema changes:
  1. `runtime/activity.jsonl` (`ActivityRecord` intervals on the pause-excluded active clock):
     exact `Explorer`/`Supervisor`/`Maintainer`/`Curator` exploring spans and blind `Checker`
     review spans, plus historical queue-gap derivation for sessions recorded before explicit
     queue-wait checkpointing.
  2. `runtime/agent_states.json` and `runtime/workflow/checkpoint.json`: in-flight `running`
     turn start timestamps, active experiment lease start timestamps and calibrated pre-run
     `estimated_seconds`, live `queued_at_elapsed` / `queued_at_epoch`, and accumulated
     `node_queued_seconds`.
  3. `runtime/task/elapsed.json`: pause-excluded session active clock anchor `(end_elapsed,
     wall_end)` allowing `WorkProgressApp` to interpolate a smooth 1-second monotonic active
     clock while `workflow_state == RUNNING` and freeze cleanly whenever paused or settled.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.activity_log import (
    ACTIVITY_LOG_FILENAME,
    read_activity_records,
)
from forersi.workflow_runtimes.exploration_pool import (
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    merge_closed_active_work_interval,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task import (
    ActiveClockWindow,
    project_wall_epoch_to_active_clock,
    read_task_active_windows,
)
from forersi.workflow_runtimes.task_state import TASK_DIR_NAME, TASK_ELAPSED_FILENAME

from .i18n import DisplayStatus
from .subworkflow_sessions import file_stat_signature, read_json_file_dict

type ActiveNodePhase = Literal["exploring", "queued", "experimenting", "reviewing"]

MAX_PHASE_DURATION_TEMPLATE = "99h59m59s"
MAX_EXPERIMENT_PHASE_TEMPLATE = "99h59m59s / ~99h59m59s"

_EXPLORING_ACTIVITY_KINDS: frozenset[str] = frozenset({"working", "supervising", "execution"})
_REVIEW_ACTIVITY_KINDS: frozenset[str] = frozenset({"reviewing", "verification"})

__all__ = [
    "MAX_EXPERIMENT_PHASE_TEMPLATE",
    "MAX_PHASE_DURATION_TEMPLATE",
    "ActiveNodePhase",
    "NodePhaseTimings",
    "PhaseTimingPollCache",
    "SessionPhaseTimingContext",
    "format_card_phase_status_label",
    "format_phase_duration",
    "reserved_card_status_template",
    "resolve_node_phase_timings",
]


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
    has_exploring_history: bool = False
    has_queued_history: bool = False
    has_experiment_history: bool = False
    has_review_history: bool = False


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
    closed_review_by_node: Mapping[str, tuple[tuple[float, float], ...]] = field(
        default_factory=dict
    )
    multi_review_credit_by_node: Mapping[str, float] = field(default_factory=dict)
    live_turn_starts_by_node: Mapping[str, tuple[tuple[ActiveNodePhase, float], ...]] = field(
        default_factory=dict
    )
    queued_starts_by_node: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    recorded_queued_by_node: Mapping[str, float] = field(default_factory=dict)
    active_leases_by_node: Mapping[str, tuple[float | None, float | None, int | None]] = field(
        default_factory=dict
    )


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
        self._closed_review: dict[str, tuple[tuple[float, float], ...]] = {}
        self._multi_review: dict[str, float] = {}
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
                file_stat_signature(b.directory / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVITY_LOG_FILENAME),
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

        saved_elapsed: float | None = None
        active_windows: tuple[ActiveClockWindow, ...] = ()
        elapsed_anchor: tuple[float, float] | None = None
        if elapsed_sig is not None:
            saved_elapsed, active_windows = read_task_active_windows(self.session_directory)
            if saved_elapsed is not None and active_windows:
                last_win = active_windows[-1]
                if last_win.wall_end > 0.0:
                    elapsed_anchor = (float(saved_elapsed), float(last_win.wall_end))

        live_turns: dict[str, list[tuple[ActiveNodePhase, float]]] = defaultdict(list)
        queued_starts: dict[str, tuple[float | None, float | None]] = {}
        recorded_queued: dict[str, float] = {}
        active_leases: dict[str, tuple[float | None, float | None, int | None]] = {}

        if isinstance(ckpt, Mapping):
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
            raw_ir = ckpt.get("interrupted_runs")
            if isinstance(raw_ir, Mapping):
                for raw_eid, entry in raw_ir.items():
                    eid = str(raw_eid).strip().lstrip("#")
                    if not eid or not isinstance(entry, Mapping):
                        continue
                    s_el = _optional_nonneg_float(entry.get("started_at_elapsed"))
                    s_ep = _optional_pos_float(entry.get("started_at_epoch"))
                    est = _optional_pos_int(entry.get("estimated_seconds"))
                    active_leases[eid] = (s_el, s_ep, est)

        scan_state_maps: list[Mapping[str, object]] = []
        if isinstance(states, Mapping):
            scan_state_maps.append(states)
        for b in sub_bindings:
            if b.directory.is_dir() and b.directory != self.session_directory and b.name.startswith("sidecar-"):
                sub_st = read_json_file_dict(
                    b.directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
                )
                if isinstance(sub_st, Mapping):
                    scan_state_maps.append(sub_st)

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

            raw_hl = st_map.get("hardware_leases")
            if isinstance(raw_hl, list):
                for entry in raw_hl:
                    if not isinstance(entry, Mapping):
                        continue
                    eid = str(entry.get("item_id") or "").strip().lstrip("#")
                    if not eid:
                        continue
                    prev_el, prev_ep, prev_est = active_leases.get(eid, (None, None, None))
                    s_el = _optional_nonneg_float(entry.get("started_at_elapsed"))
                    s_ep = _optional_pos_float(entry.get("started_at_epoch"))
                    est = _optional_pos_int(entry.get("estimated_seconds"))
                    active_leases[eid] = (
                        s_el if s_el is not None else prev_el,
                        s_ep if s_ep is not None else prev_ep,
                        est if est is not None else prev_est,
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
            closed_review_by_node=self._closed_review,
            multi_review_credit_by_node=self._multi_review,
            live_turn_starts_by_node={k: tuple(v) for k, v in live_turns.items()},
            queued_starts_by_node=queued_starts,
            recorded_queued_by_node=recorded_queued,
            active_leases_by_node=active_leases,
        )
        return self._cached_context

    def _rebuild_activity_index(self, sub_bindings: Sequence[object]) -> None:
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
        rev_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
        rev_multi_credit: dict[str, float] = defaultdict(float)

        for rec in records:
            if not rec.node_ids or rec.end_seconds <= rec.start_seconds:
                continue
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
                for nid in rec.node_ids:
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
        self._closed_review = {k: tuple(v) for k, v in rev_intervals.items()}
        self._multi_review = dict(rev_multi_credit)


def format_phase_duration(seconds: int) -> str:
    """Format `seconds` into equal-width zero-padded chronometer digits (`00m09s`, `01h02m05s`)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:02d}m{secs:02d}s"


def reserved_card_status_template(
    raw_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    has_estimate: bool = False,
) -> str:
    """Return the maximum-width status string for `measure_card_natural_width` anti-jitter reservation."""
    if item is None:
        return raw_label
    if status == "experimenting" and (has_estimate or item.estimated_seconds):
        return f"{raw_label} {MAX_EXPERIMENT_PHASE_TEMPLATE}"
    return f"{raw_label} {MAX_PHASE_DURATION_TEMPLATE}"


def format_card_phase_status_label(
    raw_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    timings: NodePhaseTimings,
    *,
    reused_label: str = "",
) -> str:
    """Format the single-focus card status line: active phase while running, total once settled."""
    if item is None:
        return raw_label

    phase = timings.active_phase
    if phase == "exploring":
        return f"{raw_label} {format_phase_duration(timings.exploring_seconds)}"
    if phase == "queued":
        return f"{raw_label} {format_phase_duration(timings.queued_seconds)}"
    if phase == "experimenting":
        cur = format_phase_duration(timings.experiment_seconds)
        if timings.estimated_experiment_seconds:
            est = format_phase_duration(timings.estimated_experiment_seconds)
            return f"{raw_label} {cur} / ~{est}"
        return f"{raw_label} {cur}"
    if phase == "reviewing":
        return f"{raw_label} {format_phase_duration(timings.review_seconds)}"

    # Paused / stopped in-flight phases freeze on their current phase without ticking.
    if status in ("exploring", "approved") and timings.has_exploring_history:
        return f"{raw_label} {format_phase_duration(timings.exploring_seconds)}"
    if status == "queued_for_experiment" and timings.has_queued_history:
        return f"{raw_label} {format_phase_duration(timings.queued_seconds)}"
    if status == "experimenting":
        cur = format_phase_duration(timings.experiment_seconds)
        if timings.estimated_experiment_seconds:
            est = format_phase_duration(timings.estimated_experiment_seconds)
            return f"{raw_label} {cur} / ~{est}"
        if timings.has_experiment_history:
            return f"{raw_label} {cur}"
    if status == "pending_confirmation" and timings.has_review_history:
        return f"{raw_label} {format_phase_duration(timings.review_seconds)}"

    if timings.total_seconds > 0:
        return f"{raw_label} {format_phase_duration(timings.total_seconds)}"
    if item.reused_from and reused_label:
        return f"{raw_label} {reused_label}"
    return raw_label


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

    active_phase: ActiveNodePhase | None = None
    if (
        show_live_progress
        and not inactive
        and not item.branch_stop_reason
        and status not in ("mature", "retired", "rejected", "blocked", None)
    ):
        if status == "queued_for_experiment":
            active_phase = "queued"
        elif status == "experimenting":
            active_phase = "experimenting"
        elif status == "pending_confirmation" or subphase == "blind_check":
            active_phase = "reviewing"
        elif status in ("exploring", "approved") and subphase != "waiting":
            active_phase = "exploring"

    closed_exp = list(context.closed_exploring_by_node.get(eid, ()))
    closed_meas = context.closed_measuring_by_node.get(eid, ())
    closed_rev = list(context.closed_review_by_node.get(eid, ()))
    live_turns = context.live_turn_starts_by_node.get(eid, ())
    lease_info = context.active_leases_by_node.get(eid)

    # 1. Exploring phase seconds
    exp_intervals = list(closed_exp)
    if active_phase == "exploring" and live_active_seconds is not None:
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

    # 2. Experiment phase seconds & calibrated pre-run estimate
    estimated_exp = (
        lease_info[2]
        if (lease_info is not None and lease_info[2] is not None)
        else item.estimated_seconds
    )
    prior_stage_secs = float(
        sum(stage.duration_seconds for stage in item.prior_stage_evaluations if stage.duration_seconds > 0)
    )
    if status == "experimenting":
        live_run = 0.0
        if lease_info is not None and lease_info[0] is not None and live_active_seconds is not None:
            live_run = max(0.0, live_active_seconds - lease_info[0])
        elif lease_info is not None and lease_info[1] is not None:
            projected_start = project_wall_epoch_to_active_clock(
                lease_info[1],
                context.active_windows,
                current_elapsed=live_active_seconds,
                clock_running=show_live_progress,
                now_epoch=now_epoch,
            )
            if projected_start is not None and live_active_seconds is not None:
                live_run = max(0.0, live_active_seconds - projected_start)
            elif show_live_progress:
                live_run = max(0.0, now_epoch - lease_info[1])
        elif closed_meas:
            last_exp_end = closed_exp[-1][1] if closed_exp else 0.0
            post_handoff_meas = [(s, e) for s, e in closed_meas if s >= last_exp_end - 1.0]
            if post_handoff_meas:
                first_m_start = post_handoff_meas[0][0]
                if show_live_progress and live_active_seconds is not None:
                    live_run = max(0.0, live_active_seconds - first_m_start)
                else:
                    live_run = max(0.0, post_handoff_meas[-1][1] - first_m_start)
        experiment_float = prior_stage_secs + live_run
    else:
        completed_exp = float(item.total_experiment_seconds())
        if completed_exp <= 0.0 and item.measurements and closed_meas:
            completed_exp = sum(max(0.0, e - s) for s, e in closed_meas)
        experiment_float = completed_exp

    # 3. Queued phase seconds
    if eid in context.recorded_queued_by_node:
        base_queued = float(context.recorded_queued_by_node[eid])
    else:
        base_queued = _derive_historical_queued_seconds(
            item,
            closed_exp=closed_exp,
            closed_meas=closed_meas,
            lease_info=lease_info,
            active_windows=context.active_windows,
            clock_running=show_live_progress,
            live_active_seconds=live_active_seconds,
            now_epoch=now_epoch,
        )
    live_queued = 0.0
    if status == "queued_for_experiment":
        q_info = context.queued_starts_by_node.get(eid)
        if q_info is not None and q_info[0] is not None and live_active_seconds is not None:
            live_queued = max(0.0, live_active_seconds - q_info[0])
        elif q_info is not None and q_info[1] is not None:
            projected_q = project_wall_epoch_to_active_clock(
                q_info[1],
                context.active_windows,
                current_elapsed=live_active_seconds,
                clock_running=show_live_progress,
                now_epoch=now_epoch,
            )
            if projected_q is not None and live_active_seconds is not None:
                live_queued = max(0.0, live_active_seconds - projected_q)
            elif show_live_progress:
                live_queued = max(0.0, now_epoch - q_info[1])
        elif show_live_progress and live_active_seconds is not None:
            q_anchor = (
                closed_exp[-1][1]
                if closed_exp
                else (
                    float(item.started_at_seconds)
                    if item.started_at_seconds is not None
                    else live_active_seconds
                )
            )
            live_queued = max(0.0, live_active_seconds - q_anchor)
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

    is_settled = item.status in SETTLED_EXPLORATION_STATUSES
    has_exp_hist = (
        active_phase == "exploring"
        or exp_s > 0
        or (not item.reused_from and (item.started_at_seconds is not None or is_settled))
    )
    has_run_hist = (
        active_phase == "experimenting"
        or status == "experimenting"
        or run_s > 0
        or bool(item.measurements or item.prior_stage_evaluations or item.experiment_result)
    )
    has_que_tracking = context.has_activity_ledger or (eid in context.recorded_queued_by_node)
    has_que_hist = (
        active_phase == "queued"
        or status == "queued_for_experiment"
        or que_s > 0
        or (has_que_tracking and has_run_hist and not item.reused_from)
    )
    has_rev_hist = (
        active_phase == "reviewing"
        or status == "pending_confirmation"
        or subphase == "blind_check"
        or rev_s > 0
        or (
            context.has_activity_ledger
            and (
                bool(item.checker_name or item.checker_model)
                or (status in ("mature", "rejected") and eid != BASELINE_ID and not item.reused_from)
            )
        )
    )

    return NodePhaseTimings(
        exploring_seconds=exp_s,
        queued_seconds=que_s,
        experiment_seconds=run_s,
        review_seconds=rev_s,
        total_seconds=tot_s,
        estimated_experiment_seconds=estimated_exp,
        active_phase=active_phase,
        has_exploring_history=has_exp_hist,
        has_queued_history=has_que_hist,
        has_experiment_history=has_run_hist,
        has_review_history=has_rev_hist,
    )


def _derive_historical_queued_seconds(
    item: ExplorationItem,
    *,
    closed_exp: Sequence[tuple[float, float]],
    closed_meas: Sequence[tuple[float, float]],
    lease_info: tuple[float | None, float | None, int | None] | None,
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
        (float(st.measured_at_seconds), int(st.duration_seconds or 0))
        for st in item.prior_stage_evaluations
        if st.measured_at_seconds is not None
    ]
    if item.status != "experimenting" and item.measured_at_seconds is not None:
        eval_windows.append(
            (float(item.measured_at_seconds), int(item.experiment_duration_seconds or 0))
        )

    used_enq_ends: set[float] = set()
    for meas_at, dur_s in eval_windows:
        max_handoff_clock = (meas_at - float(dur_s) + 2.0) if dur_s > 0 else (meas_at + 0.5)
        prior_ends = [
            e for _, e in closed_exp if e <= max_handoff_clock and e not in used_enq_ends
        ]
        if not prior_ends and dur_s > 0:
            prior_ends = [
                e for _, e in closed_exp if e <= meas_at + 0.5 and e not in used_enq_ends
            ]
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

    if item.status == "experimenting":
        unused_ends = [e for _, e in closed_exp if e not in used_enq_ends]
        if unused_ends:
            t_enq = unused_ends[-1]
            used_enq_ends.add(t_enq)
            claim_t: float | None = None
            if lease_info is not None and lease_info[0] is not None:
                claim_t = lease_info[0]
            elif lease_info is not None and lease_info[1] is not None:
                claim_t = project_wall_epoch_to_active_clock(
                    lease_info[1],
                    active_windows,
                    current_elapsed=live_active_seconds,
                    clock_running=clock_running,
                    now_epoch=now_epoch,
                )
            if claim_t is None and closed_meas:
                claim_t = next((s for s, _ in closed_meas if s >= t_enq - 1.0), None)
            if claim_t is not None and claim_t > t_enq:
                total_q += claim_t - t_enq

    # Also account for unarchived `retry_experiment` / bounced queue cycles where an Experimenter
    # measurement turn occurred strictly between two Explorer turns on this node.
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
