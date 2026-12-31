# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure per-phase exploration node lifecycle timing and card phase-row formatters."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from rich.cells import cell_len
from rich.text import Text

from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import UiLanguage
from forersi.ui.tui.work_progress.i18n import COLOR_AMBER, COLOR_BLUE, COLOR_SKY, DisplayStatus
from forersi.ui.tui.work_progress.session.subworkflows import clean_node_id as _clean_id
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_minute_duration,
    merge_closed_active_work_interval,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    ActiveClockWindow,
    project_wall_epoch_to_active_clock,
)
from forersi.workflow_runtimes.types import WorkflowState

type ActiveNodePhase = Literal["exploring", "queued", "experimenting", "reviewing"]
type _Iv = tuple[float, float]

_EXP_KINDS = frozenset({"working", "supervising", "execution"})
_REV_KINDS = frozenset({"reviewing", "verification"})
_ACTIVE_TIMED = frozenset(
    {
        "selecting",
        "exploring",
        "approved",
        "queued_for_experiment",
        "experimenting",
        "pending_confirmation",
    }
)
_TERMINAL = frozenset({"mature", "reference", "retired", "rejected", "blocked", None})
_PHASE_STYLES: dict[ActiveNodePhase, str] = {
    "exploring": f"bold {COLOR_BLUE}",
    "queued": f"bold {COLOR_AMBER}",
    "experimenting": f"bold {COLOR_SKY}",
    "reviewing": f"bold {COLOR_SKY}",
}

__all__ = [
    "ActiveNodePhase",
    "LiveActiveClock",
    "NodePhaseTimings",
    "SessionPhaseTimingContext",
    "build_phase_timing_context",
    "extract_active_leases_from_snapshots",
    "format_card_phase_breakdown_row",
    "format_card_total_status_parts",
    "index_activity_records",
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
    owner: str = ""
    started_at_elapsed: float | None = None
    started_at_epoch: float | None = None
    estimated_seconds: int | None = None
    live_target_seconds: int | None = None
    execution_mode: str | None = None
    units: tuple[str, ...] = ()
    pid: int | None = None
    has_commands: bool = False
    shared_pipeline: bool = False
    co_lease_standby: bool | None = None
    is_inline_fast_screen: bool = False
    order_index: int = 0

    @property
    def is_executing_on_hardware(self) -> bool:
        return self.pid is not None or self.has_commands


@dataclass(frozen=True, slots=True)
class ActivityIndex:
    has_ledger: bool = False
    closed_exploring: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    multi_exploring: Mapping[str, float] = field(default_factory=dict)
    closed_measuring: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_lead_measuring: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_inline_measuring: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_review: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    multi_review: Mapping[str, float] = field(default_factory=dict)
    closed_prenode: Mapping[tuple[str, str, int], tuple[_Iv, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NodePhaseTimings:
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
        est = self.estimated_experiment_seconds
        return (
            self.active_phase,
            self.co_lease_standby,
            minute_display_bucket(self.exploring_seconds),
            minute_display_bucket(self.queued_seconds),
            minute_display_bucket(self.experiment_seconds),
            minute_display_bucket(self.review_seconds),
            minute_display_bucket(self.total_seconds),
            minute_display_bucket(est) if est is not None else None,
            self.has_exploring_history,
            self.has_queued_history,
            self.has_experiment_history,
            self.has_review_history,
        )


@dataclass(frozen=True, slots=True)
class SessionPhaseTimingContext:
    has_activity_ledger: bool = False
    saved_elapsed: float | None = None
    elapsed_anchor: tuple[float, float] | None = None
    active_windows: tuple[ActiveClockWindow, ...] = ()
    closed_exploring_by_node: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    multi_exploring_credit_by_node: Mapping[str, float] = field(default_factory=dict)
    closed_measuring_by_node: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_lead_measuring_by_node: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_inline_measuring_by_node: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    closed_review_by_node: Mapping[str, tuple[_Iv, ...]] = field(default_factory=dict)
    multi_review_credit_by_node: Mapping[str, float] = field(default_factory=dict)
    live_turn_starts_by_node: Mapping[str, tuple[tuple[ActiveNodePhase, float], ...]] = field(
        default_factory=dict
    )
    queued_starts_by_node: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    recorded_queued_by_node: Mapping[str, float] = field(default_factory=dict)
    active_leases_by_node: Mapping[str, _ActiveLeaseTiming] = field(default_factory=dict)
    closed_prenode_by_seat: Mapping[tuple[str, str, int], tuple[_Iv, ...]] = field(
        default_factory=dict
    )
    prenode_settled_by_seat: Mapping[tuple[str, str, int], float] = field(default_factory=dict)

    def lease_status_signature(
        self,
    ) -> tuple[tuple[str, bool | None, bool, str | None, int | None], ...]:
        return tuple(
            (
                nid,
                lse.co_lease_standby,
                lse.is_executing_on_hardware,
                lse.execution_mode,
                minute_display_bucket(eff)
                if (
                    eff := lse.live_target_seconds
                    if lse.live_target_seconds is not None
                    else lse.estimated_seconds
                )
                is not None
                else None,
            )
            for nid, lse in sorted(self.active_leases_by_node.items())
        )


@dataclass(slots=True)
class LiveActiveClock:
    _anchor_base: float | None = None
    _anchor_mono: float = 0.0
    _high_water: float | None = None
    last_tick_second: int = -1

    def reset_live_watermark(self) -> None:
        self._high_water, self.last_tick_second = None, -1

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
        if not show_live_progress:
            return (
                context.saved_elapsed
                if context.saved_elapsed is not None
                else fallback_active_seconds
            )
        now = time.time() if now_epoch is None else now_epoch
        cand: float | None = None
        if workflow_state == WorkflowState.RUNNING and context.elapsed_anchor is not None:
            cand = context.elapsed_anchor[0] + max(0.0, now - context.elapsed_anchor[1])
        else:
            raw_b = (
                context.saved_elapsed
                if context.saved_elapsed is not None
                else fallback_active_seconds
            )
            if raw_b is not None:
                base, mono = float(raw_b), time.monotonic()
                if self._anchor_base != base:
                    self._anchor_base, self._anchor_mono = base, mono
                live = bool(
                    context.live_turn_starts_by_node
                    or context.active_leases_by_node
                    or context.queued_starts_by_node
                    or has_running_member_turns
                )
                cand = base + max(0.0, mono - self._anchor_mono) if live else base
        if cand is None:
            return None
        if self._high_water is not None and cand < self._high_water:
            return self._high_water
        self._high_water = cand
        return cand


def index_activity_records(
    records: Sequence[Any], *, has_ledger_file: bool = False
) -> ActivityIndex:
    exp_iv: dict[str, list[_Iv]] = defaultdict(list)
    exp_m: dict[str, float] = defaultdict(float)
    meas_iv: dict[str, list[_Iv]] = defaultdict(list)
    lead_meas_iv: dict[str, list[_Iv]] = defaultdict(list)
    in_iv: dict[str, list[_Iv]] = defaultdict(list)
    rev_iv: dict[str, list[_Iv]] = defaultdict(list)
    rev_m: dict[str, float] = defaultdict(float)
    pre_iv: dict[tuple[str, str, int], list[_Iv]] = defaultdict(list)

    for r in records:
        if r.end_seconds <= r.start_seconds:
            continue
        sk = _seat_key(r.workgroup, r.agent)
        if not r.node_ids:
            if r.kind in _EXP_KINDS:
                pre_iv[sk] = merge_closed_active_work_interval(
                    pre_iv[sk], r.start_seconds, r.end_seconds
                )
            continue
        pre_iv.pop(sk, None)
        n, share = len(r.node_ids), (r.end_seconds - r.start_seconds) / len(r.node_ids)
        kind, rlow = r.kind, r.role.lower()
        if kind in _REV_KINDS or rlow == "checker":
            iv_map, m_map = rev_iv, rev_m
        elif kind == "measuring" or rlow == "experimenter":
            if n == 1:
                tgt = in_iv if r.step == "inline_fast_screen" else meas_iv
                tgt[r.node_ids[0]] = merge_closed_active_work_interval(
                    tgt[r.node_ids[0]], r.start_seconds, r.end_seconds
                )
            elif r.step != "inline_fast_screen":
                for nid in r.node_ids:
                    lead_meas_iv[nid] = merge_closed_active_work_interval(
                        lead_meas_iv[nid], r.start_seconds, r.end_seconds
                    )
            continue
        elif kind in _EXP_KINDS:
            iv_map, m_map = exp_iv, exp_m
        else:
            continue
        if n == 1:
            iv_map[r.node_ids[0]] = merge_closed_active_work_interval(
                iv_map[r.node_ids[0]], r.start_seconds, r.end_seconds
            )
        else:
            for nid in r.node_ids:
                m_map[nid] += share

    return ActivityIndex(
        bool(records) or has_ledger_file,
        {k: tuple(v) for k, v in exp_iv.items()},
        dict(exp_m),
        {k: tuple(v) for k, v in meas_iv.items()},
        {k: tuple(v) for k, v in lead_meas_iv.items()},
        {k: tuple(v) for k, v in in_iv.items()},
        {k: tuple(v) for k, v in rev_iv.items()},
        dict(rev_m),
        {k: tuple(v) for k, v in pre_iv.items() if v},
    )


def build_phase_timing_context(
    *,
    activity_index: ActivityIndex,
    saved_elapsed: float | None,
    active_windows: tuple[ActiveClockWindow, ...],
    raw_agent_states: Mapping[str, object] | None,
    raw_checkpoint: Mapping[str, object] | None,
    extra_state_maps: Sequence[Mapping[str, object]] = (),
) -> SessionPhaseTimingContext:
    anchor = (
        (float(saved_elapsed), float(active_windows[-1].wall_end))
        if saved_elapsed is not None and active_windows and active_windows[-1].wall_end > 0.0
        else None
    )
    live_turns: dict[str, list[tuple[ActiveNodePhase, float]]] = defaultdict(list)
    q_starts: dict[str, tuple[float | None, float | None]] = {}
    rec_q: dict[str, float] = {}
    pre_set: dict[tuple[str, str, int], float] = {}

    if isinstance(raw_checkpoint, Mapping):
        if (ls := _opt_nonneg(raw_checkpoint.get("prenode_settled_at_elapsed"))) and ls > 0.0:
            pre_set[("supervisors", "supervisor", 1)] = pre_set[
                ("maintainers", "maintainer", 1)
            ] = ls
            for k, v in raw_checkpoint.items():
                if (
                    k.endswith("_name")
                    and k not in ("coordinator_name", "checker_name")
                    and isinstance(v, str)
                    and v.strip()
                ):
                    stem = k.removesuffix("_name")
                    wh, bare = split_member_reference(v)
                    sk = _seat_key(
                        wh or ("knowledge" if stem == "knowledge" else f"{stem}s"),
                        bare or v.strip(),
                    )
                    pre_set[sk] = max(pre_set.get(sk, 0.0), ls)
        raw_slots = raw_checkpoint.get("explorer_pool_slots")
        for e in raw_slots if isinstance(raw_slots, list) else ():
            if (
                isinstance(e, Mapping)
                and (en := str(e.get("explorer_name") or "").strip())
                and (ss := _opt_nonneg(e.get("prenode_settled_at_elapsed")))
                and ss > 0.0
            ):
                sk = _seat_key("explorers", en)
                pre_set[sk] = max(pre_set.get(sk, 0.0), ss)
        if isinstance(qe := raw_checkpoint.get("queued_since_elapsed"), Mapping):
            for rk, rv in qe.items():
                if (eid := _clean_id(rk)) and (sec := _opt_nonneg(rv)) is not None:
                    q_starts[eid] = (sec, None)

    all_maps = [
        m for m in (raw_checkpoint, raw_agent_states, *extra_state_maps) if isinstance(m, Mapping)
    ]
    for sm in all_maps:
        if isinstance(nq := sm.get("node_queued_seconds"), Mapping):
            for rk, rv in nq.items():
                if (eid := _clean_id(rk)) and (sec := _opt_nonneg(rv)) is not None:
                    rec_q[eid] = max(rec_q.get(eid, 0.0), sec)
    for sm in [m for m in (raw_agent_states, *extra_state_maps) if isinstance(m, Mapping)]:
        raw_ms = sm.get("members")
        for m in raw_ms if isinstance(raw_ms, list) else ():
            if not isinstance(m, Mapping) or str(m.get("state") or "").lower() != "running":
                continue
            ts, rids = _opt_nonneg(m.get("turn_started_at_seconds")), m.get("item_ids")
            if (
                ts is None
                or not isinstance(rids, list)
                or not (cids := [c for x in rids if (c := _clean_id(x))])
            ):
                continue
            kind, role = (
                str(m.get("activity_kind") or "working").strip().lower(),
                str(m.get("role") or "").strip().lower(),
            )
            phase: ActiveNodePhase | None = None
            if kind in _REV_KINDS or role == "checker":
                phase = "reviewing"
            elif kind == "measuring" or role == "experimenter":
                phase = "experimenting"
            elif kind in _EXP_KINDS:
                phase = "exploring"
            if phase:
                for eid in cids:
                    live_turns[eid].append((phase, ts))

    leases = extract_active_leases_from_snapshots(raw_checkpoint)
    return SessionPhaseTimingContext(
        activity_index.has_ledger,
        saved_elapsed,
        anchor,
        active_windows,
        activity_index.closed_exploring,
        activity_index.multi_exploring,
        activity_index.closed_measuring,
        activity_index.closed_lead_measuring,
        activity_index.closed_inline_measuring,
        activity_index.closed_review,
        activity_index.multi_review,
        {k: tuple(v) for k, v in live_turns.items()},
        q_starts,
        rec_q,
        leases,
        activity_index.closed_prenode,
        pre_set,
    )


def _parse_lease(e: Mapping[str, object], seq: int) -> _ActiveLeaseTiming:
    rc = e.get("experiment_commands")
    has_c = isinstance(rc, list) and any(isinstance(c, str) and bool(c.strip()) for c in rc)
    sb = e.get("co_lease_standby")
    return _ActiveLeaseTiming(
        str(e.get("owner") or "").strip(),
        _opt_nonneg(e.get("started_at_elapsed")),
        _opt_pos_f(e.get("started_at_epoch")),
        _opt_pos_i(e.get("estimated_seconds")),
        _opt_pos_i(e.get("live_target_seconds")),
        str(e.get("execution_mode") or "").strip() or None,
        _clean_units(e.get("units")),
        _opt_pos_i(e.get("pid")),
        has_c,
        bool(e.get("shared_pipeline")),
        sb if isinstance(sb, bool) else None,
        bool(e.get("is_inline_fast_screen")),
        seq,
    )


def extract_active_leases_from_snapshots(
    raw_checkpoint: Mapping[str, object] | None,
) -> dict[str, _ActiveLeaseTiming]:
    active: dict[str, _ActiveLeaseTiming] = {}
    seq = 0
    if isinstance(raw_checkpoint, Mapping) and isinstance(
        ir := raw_checkpoint.get("interrupted_runs"), Mapping
    ):
        for rk, e in ir.items():
            if (eid := _clean_id(rk)) and isinstance(e, Mapping):
                active[eid] = _parse_lease(e, seq)
                seq += 1
    if len(active) > 1:
        items = list(active.items())
        for i, (eid_a, la) in enumerate(items):
            if not la.shared_pipeline and any(
                bool(la.units and lb.units and (set(la.units) & set(lb.units)))
                for _, lb in items[i + 1 :]
            ):
                active[eid_a] = replace(la, shared_pipeline=True)
    return active


def is_active_lease_standby(eid: str, active_leases: Mapping[str, _ActiveLeaseTiming]) -> bool:
    lse = active_leases.get(eid)
    if lse is None:
        return False
    if lse.co_lease_standby is not None:
        return bool(lse.co_lease_standby)
    if lse.is_executing_on_hardware:
        return False
    skey = (
        lse.started_at_elapsed if lse.started_at_elapsed is not None else float("inf"),
        lse.order_index,
    )
    for oid, o in active_leases.items():
        if oid == eid or not (o.units and lse.units and (set(o.units) & set(lse.units))):
            continue
        okey = (
            o.started_at_elapsed if o.started_at_elapsed is not None else float("inf"),
            o.order_index,
        )
        if o.is_executing_on_hardware or okey < skey:
            return True
    return False


def is_co_lease_standby_node(
    item: ExplorationItem | None, context: SessionPhaseTimingContext
) -> bool:
    if (
        not item
        or not item.exploration_id
        or item.status != "experimenting"
        or item.branch_stop_reason
    ):
        return False
    eid = item.exploration_id
    if eid in context.active_leases_by_node:
        return is_active_lease_standby(eid, context.active_leases_by_node)
    return False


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
    if item is None:
        return (raw_label, "")
    has_h = (
        timings.has_exploring_history
        or timings.has_queued_history
        or timings.has_experiment_history
        or timings.has_review_history
    )
    if (
        timings.total_seconds > 0
        or timings.active_phase is not None
        or (not item.reused_from and status in _ACTIVE_TIMED and has_h)
    ):
        dur = format_minute_duration(timings.total_seconds)
        return (
            raw_label,
            dur if compact else (f"共 {dur}" if language == "zh" else f"total {dur}"),
        )
    return (raw_label, reused_label) if (item.reused_from and reused_label) else (raw_label, "")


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
    st_t, tot = format_card_total_status_parts(
        raw_label,
        item,
        status,
        timings,
        language=language,
        compact=compact,
        reused_label=reused_label,
    )
    if not tot:
        return st_t
    if timings.active_phase is None:
        return f"{st_t}  {tot}"
    tpl = "99h 59m" if timings.total_seconds >= 36_000 else "9h 59m"
    return f"{st_t}  {tpl if compact else (f'共 {tpl}' if language == 'zh' else f'total {tpl}')}"


def format_card_phase_breakdown_row(
    timings: NodePhaseTimings,
    *,
    status: DisplayStatus | None,
    language: UiLanguage,
    inner_width: int,
    muted: bool = False,
) -> Text | None:
    zh = language == "zh"
    est_s = timings.estimated_experiment_seconds
    show_est = bool(
        est_s
        and est_s > 0
        and (
            timings.active_phase == "experimenting"
            or (status == "experimenting" and not timings.co_lease_standby)
        )
    )
    est_v = format_minute_duration(est_s) if (show_est and est_s) else ""
    specs: tuple[tuple[ActiveNodePhase, str, str, str, int, bool], ...] = (
        (
            "exploring",
            "探索" if zh else "Explore",
            "探索" if zh else "Explore",
            "探索" if zh else "Exp",
            timings.exploring_seconds,
            timings.has_exploring_history,
        ),
        (
            "queued",
            "排队" if zh else "Queue",
            "排队" if zh else "Queue",
            "排队" if zh else "Queue",
            timings.queued_seconds,
            timings.has_queued_history,
        ),
        (
            "experimenting",
            "实验" if zh else "Experiment",
            "实验" if zh else "Eval",
            "实验" if zh else "Eval",
            timings.experiment_seconds,
            timings.has_experiment_history,
        ),
        (
            "reviewing",
            "审查" if zh else "Review",
            "审查" if zh else "Review",
            "审查" if zh else "Rev",
            timings.review_seconds,
            timings.has_review_history,
        ),
    )
    present = [e for e in specs if e[5]]
    if not present:
        return None
    p_focus: ActiveNodePhase | None = None
    if timings.active_phase is None and not muted:
        p_focus = (
            "queued"
            if (status == "queued_for_experiment" or timings.co_lease_standby)
            else (
                "experimenting"
                if status == "experimenting"
                else (
                    "reviewing"
                    if status == "pending_confirmation"
                    else ("exploring" if status in ("selecting", "exploring", "approved") else None)
                )
            )
        )
    fe = (f" (预计 {est_v})" if zh else f" (est. {est_v})") if est_v else ""
    se = f"/{est_v}" if est_v else ""
    variants = (
        (1, "  ", fe),
        (2, "  ", fe),
        (3, "  ", fe),
        (3, "  ", se),
        (3, " ", se),
        (3, " ", ""),
    )
    li, sep, sfx_e = next(
        (
            v
            for v in variants
            if cell_len(
                v[1].join(
                    f"{e[v[0]]} {format_minute_duration(e[4])}{v[2] if e[0] == 'experimenting' else ''}"
                    for e in present
                )
            )
            <= inner_width
        ),
        variants[-1],
    )
    line = Text(no_wrap=True)
    for i, e in enumerate(present):
        if i:
            line.append(sep, style="dim")
        pk, dur, lbl, sfx = (
            e[0],
            format_minute_duration(e[4]),
            e[li],
            (sfx_e if e[0] == "experimenting" else ""),
        )
        if timings.active_phase == pk and not muted:
            st = _PHASE_STYLES[pk]
            line.append(f"{lbl} {dur}", style=st)
            if sfx:
                overrun = bool(
                    pk == "experimenting" and est_s and timings.experiment_seconds > est_s
                )
                line.append(
                    sfx,
                    style=(COLOR_AMBER if overrun else (COLOR_SKY if sfx.startswith(" (") else st)),
                )
        elif p_focus == pk:
            line.append(f"{lbl} ", style="dim")
            line.append(f"{dur}{sfx}", style="")
        else:
            line.append(f"{lbl} {dur}{sfx}", style="dim")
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
    """Compute per-phase durations (exploring, queued, experiment, review) for one node.

    Called by `WorkProgressApp.resolve_item_phase_timings`, `ExplorationGraph`, and `ProgressDetails`.
    Combines closed activity-ledger intervals, live running turns, active hardware leases, and
    co-lease standby wait time without double-counting nested inline fast screens.
    """
    if item is None or item.exploration_id is None:
        return NodePhaseTimings()
    item_id = item.exploration_id
    standby = is_co_lease_standby_node(item, context)
    live_turns = context.live_turn_starts_by_node.get(item_id, ())
    has_live_review = any(phase == "reviewing" for phase, _ in live_turns)

    node_is_live = (
        show_live_progress
        and not inactive
        and not item.branch_stop_reason
        and status not in _TERMINAL
    )
    can_show_frozen_open = (
        not show_live_progress and not item.branch_stop_reason and status not in _TERMINAL
    )
    open_phase_clock = (
        live_active_seconds
        if node_is_live
        else (context.saved_elapsed if can_show_frozen_open else None)
    )

    active_phase: ActiveNodePhase | None = None
    if node_is_live:
        if status == "queued_for_experiment" or standby or subphase == "queued_for_review":
            active_phase = "queued"
        elif status == "experimenting":
            active_phase = "experimenting"
        elif subphase == "reviewing" or status == "pending_confirmation":
            active_phase = "reviewing" if has_live_review else "queued"
        elif status in ("selecting", "exploring", "approved") and subphase is None:
            active_phase = "exploring"

    closed_exploring = list(context.closed_exploring_by_node.get(item_id, ()))
    closed_measuring = context.closed_measuring_by_node.get(item_id, ())
    closed_lead_measuring = context.closed_lead_measuring_by_node.get(item_id, ())
    closed_inline = context.closed_inline_measuring_by_node.get(item_id, ())
    closed_review = list(context.closed_review_by_node.get(item_id, ()))
    active_lease = context.active_leases_by_node.get(item_id)
    live_seconds = live_active_seconds
    is_live_inline = bool(
        node_is_live and active_lease and active_lease.is_inline_fast_screen and not standby
    )

    # 1. Exploring (carving out nested inline fast screens)
    exploring_intervals = list(closed_exploring)
    if (active_phase == "exploring" or is_live_inline) and live_seconds is not None:
        if explore_starts := [ts for phase, ts in live_turns if phase == "exploring"]:
            for start_ts in explore_starts:
                if live_seconds > start_ts:
                    exploring_intervals = merge_closed_active_work_interval(
                        exploring_intervals, start_ts, live_seconds
                    )
        elif item.active_work_started_at_seconds is not None and live_seconds > float(
            item.active_work_started_at_seconds
        ):
            exploring_intervals = merge_closed_active_work_interval(
                exploring_intervals, float(item.active_work_started_at_seconds), live_seconds
            )
        elif (
            not exploring_intervals
            and item.started_at_seconds is not None
            and item.total_experiment_seconds() == 0
            and live_seconds > float(item.started_at_seconds)
        ):
            exploring_intervals = merge_closed_active_work_interval(
                exploring_intervals, float(item.started_at_seconds), live_seconds
            )
    carveouts = list(closed_inline)
    for meas_start, meas_end in closed_measuring:
        if any(
            exp_start - 0.5 <= meas_start and meas_end <= exp_end + 0.5
            for exp_start, exp_end in exploring_intervals
        ):
            carveouts = merge_closed_active_work_interval(carveouts, meas_start, meas_end)
    if (
        is_live_inline
        and active_lease
        and live_seconds is not None
        and (
            inline_start := _start_sec(
                active_lease.started_at_elapsed,
                active_lease.started_at_epoch,
                context,
                live_seconds,
                show_live_progress,
                now_epoch,
            )
        )
        is not None
        and live_seconds > inline_start
    ):
        carveouts = merge_closed_active_work_interval(carveouts, inline_start, live_seconds)
    if exploring_intervals and carveouts:
        exploring_intervals = _subtract_1d(exploring_intervals, carveouts)
    if exploring_intervals or context.multi_exploring_credit_by_node.get(item_id, 0.0) > 0.0:
        exploring_float = _sum_ivs(exploring_intervals) + float(
            context.multi_exploring_credit_by_node.get(item_id, 0.0)
        )
    elif not context.has_activity_ledger:
        exploring_float = max(
            0.0,
            float(
                item.node_duration_seconds(live_seconds if active_phase == "exploring" else None)
                or 0
            )
            - float(item.total_experiment_seconds()),
        )
    elif (
        item.active_work_seconds is not None
        and not closed_measuring
        and not closed_inline
        and not closed_review
        and item.total_experiment_seconds() == 0
    ):
        delta = (
            max(0.0, live_seconds - float(item.active_work_started_at_seconds))
            if (
                active_phase == "exploring"
                and item.active_work_started_at_seconds is not None
                and live_seconds is not None
            )
            else 0.0
        )
        exploring_float = float(item.active_work_seconds) + delta
    else:
        exploring_float = 0.0

    # 2. Experiment & honest estimate (never auto-inflated; Experimenter updates via schedule_checkin)
    raw_estimate = (
        active_lease.live_target_seconds
        if (active_lease and active_lease.live_target_seconds is not None)
        else (
            active_lease.estimated_seconds
            if (active_lease and active_lease.estimated_seconds is not None)
            else (
                item.estimated_seconds
                if item.estimated_seconds is not None
                else item.expected_duration_seconds
            )
        )
    )
    if item.status == "experimenting" and not standby and (node_is_live or can_show_frozen_open):
        prior_secs = _completed_round_secs(
            item, closed_exploring, closed_measuring, closed_inline, exclude_open=True
        )
        live_run_secs = _live_lease_elapsed(
            active_lease,
            item,
            closed_exploring,
            closed_measuring,
            closed_lead_measuring,
            live_turns,
            context,
            node_is_live,
            open_phase_clock,
            now_epoch,
        )
        experiment_float = prior_secs + live_run_secs
        estimated_exp = (
            (max(0, round(prior_secs)) + int(raw_estimate)) if raw_estimate is not None else None
        )
    else:
        experiment_float = _completed_round_secs(
            item, closed_exploring, closed_measuring, closed_inline, exclude_open=False
        )
        estimated_exp = (
            (
                max(
                    0,
                    round(
                        _completed_round_secs(
                            item,
                            closed_exploring,
                            closed_measuring,
                            closed_inline,
                            exclude_open=True,
                        )
                    ),
                )
                + int(raw_estimate)
            )
            if (
                raw_estimate is not None
                and item.status in ("queued_for_experiment", "experimenting")
            )
            else raw_estimate
        )

    # 3. Queued (recorded + historical gap + live wait)
    explore_turn_starts = tuple(ts for phase, ts in live_turns if phase == "exploring")
    measure_turn_starts = tuple(ts for phase, ts in live_turns if phase == "experimenting")
    historical_queue = _historical_queued_secs(
        item,
        closed_exploring,
        closed_measuring,
        closed_lead_measuring,
        closed_inline,
        explore_turn_starts,
        measure_turn_starts,
        None if standby else active_lease,
        standby,
        context,
        node_is_live,
        open_phase_clock,
        now_epoch,
    )
    live_queue = 0.0
    if standby and (node_is_live or can_show_frozen_open):
        standby_elapsed = (
            _elapsed_since(
                active_lease.started_at_elapsed,
                active_lease.started_at_epoch,
                context,
                open_phase_clock,
                node_is_live,
                now_epoch,
            )
            if active_lease
            else None
        )
        live_queue = (
            standby_elapsed
            if standby_elapsed is not None
            else _open_queue_wait(
                item,
                item_id,
                closed_exploring,
                closed_measuring,
                closed_lead_measuring,
                context,
                node_is_live,
                open_phase_clock,
                now_epoch,
            )
        )
    elif (node_is_live or can_show_frozen_open) and (
        item.status == "queued_for_experiment"
        or status == "queued_for_experiment"
        or active_phase == "queued"
    ):
        live_queue = _open_queue_wait(
            item,
            item_id,
            closed_exploring,
            closed_measuring,
            closed_lead_measuring,
            context,
            node_is_live,
            open_phase_clock,
            now_epoch,
        )
    queued_float = (
        max(float(context.recorded_queued_by_node.get(item_id, 0.0)), historical_queue) + live_queue
    )

    # 4. Review
    review_intervals = list(closed_review)
    if active_phase == "reviewing" and live_seconds is not None:
        for start_ts in (ts for phase, ts in live_turns if phase == "reviewing"):
            if live_seconds > start_ts:
                review_intervals = merge_closed_active_work_interval(
                    review_intervals, start_ts, live_seconds
                )
    review_float = _sum_ivs(review_intervals) + float(
        context.multi_review_credit_by_node.get(item_id, 0.0)
    )

    exploring_secs = max(0, round(exploring_float))
    queued_secs = max(0, round(queued_float))
    experiment_secs = max(0, round(experiment_float))
    review_secs = max(0, round(review_float))
    return NodePhaseTimings(
        exploring_secs,
        queued_secs,
        experiment_secs,
        review_secs,
        exploring_secs + queued_secs + experiment_secs + review_secs,
        estimated_exp,
        active_phase,
        standby,
        active_phase == "exploring"
        or exploring_secs > 0
        or (
            not item.reused_from
            and status in ("selecting", "exploring", "approved")
            and item.started_at_seconds is not None
        ),
        active_phase == "queued" or status == "queued_for_experiment" or standby or queued_secs > 0,
        active_phase == "experimenting"
        or (item.status == "experimenting" and not standby)
        or experiment_secs > 0,
        active_phase == "reviewing"
        or status == "pending_confirmation"
        or subphase in ("reviewing", "queued_for_review")
        or review_secs > 0,
    )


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
    _ = step
    sk = _seat_key(workgroup, agent)
    wm = context.prenode_settled_by_seat.get(sk, 0.0)
    ivs = [(max(s, wm), e) for s, e in context.closed_prenode_by_seat.get(sk, ()) if e > wm + 1e-3]
    effective_clock = live_active_seconds if show_live_progress else context.saved_elapsed
    if (
        turn_started_at_seconds is not None
        and effective_clock is not None
        and effective_clock > max(turn_started_at_seconds, wm)
    ):
        ivs = merge_closed_active_work_interval(
            ivs, max(turn_started_at_seconds, wm), effective_clock
        )
    tot = max(0, round(_sum_ivs(ivs)))
    return (tot, (show_live_progress and turn_started_at_seconds is not None) or tot > 0)


def provisional_timing_signature(elapsed_seconds: int, *, has_elapsed: bool) -> tuple[bool, int]:
    return (has_elapsed, minute_display_bucket(elapsed_seconds) if has_elapsed else -1)


def minute_display_bucket(seconds: int) -> int:
    total = max(0, int(seconds))
    return 0 if total < 60 else (total + 30) // 60


def _sum_ivs(ivs: Sequence[_Iv]) -> float:
    return sum(max(0.0, e - s) for s, e in ivs)


def _start_sec(
    el: float | None,
    ep: float | None,
    ctx: SessionPhaseTimingContext,
    live_s: float | None,
    live: bool,
    now: float,
) -> float | None:
    if el is not None:
        return el
    return (
        project_wall_epoch_to_active_clock(
            ep, ctx.active_windows, current_elapsed=live_s, clock_running=live, now_epoch=now
        )
        if ep is not None
        else None
    )


def _elapsed_since(
    el: float | None,
    ep: float | None,
    ctx: SessionPhaseTimingContext,
    live_s: float | None,
    live: bool,
    now: float,
) -> float | None:
    if (st := _start_sec(el, ep, ctx, live_s, live, now)) is not None and live_s is not None:
        return max(0.0, live_s - st)
    return max(0.0, now - ep) if (ep is not None and live) else None


def _live_lease_elapsed(
    lease: _ActiveLeaseTiming | None,
    item: ExplorationItem,
    c_exp: Sequence[_Iv],
    c_meas: Sequence[_Iv],
    c_lead_meas: Sequence[_Iv],
    turns: Sequence[tuple[ActiveNodePhase, float]],
    ctx: SessionPhaseTimingContext,
    live: bool,
    live_s: float | None,
    now: float,
) -> float:
    if (
        lease
        and (
            v := _elapsed_since(
                lease.started_at_elapsed, lease.started_at_epoch, ctx, live_s, live, now
            )
        )
        is not None
    ):
        return v
    last_e = c_exp[-1][1] if c_exp else 0.0
    post = [iv for iv in (*c_meas, *c_lead_meas) if iv[0] >= last_e - 1.0]
    starts = [ts for ph, ts in turns if ph == "experimenting"]
    if post:
        starts.append(min(s for s, _ in post))
    if starts and live and live_s is not None:
        return max(0.0, live_s - min(starts))
    if post:
        return max(0.0, max(e for _, e in post) - min(s for s, _ in post))
    if starts and live_s is not None:
        return max(0.0, live_s - min(starts))
    if live and live_s is not None:
        fb = (
            float(item.active_work_started_at_seconds)
            if item.active_work_started_at_seconds is not None
            else (
                c_exp[-1][1]
                if c_exp
                else (
                    float(item.started_at_seconds)
                    if item.started_at_seconds is not None
                    else live_s
                )
            )
        )
        return max(0.0, live_s - fb)
    return 0.0


def _open_queue_wait(
    item: ExplorationItem,
    eid: str,
    c_exp: Sequence[_Iv],
    c_meas: Sequence[_Iv],
    c_lead_meas: Sequence[_Iv],
    ctx: SessionPhaseTimingContext,
    live: bool,
    live_s: float | None,
    now: float,
) -> float:
    if (qi := ctx.queued_starts_by_node.get(eid)) is not None and (
        v := _elapsed_since(qi[0], qi[1], ctx, live_s, live, now)
    ) is not None:
        return v
    if live_s is None:
        return 0.0
    anchors = []
    if c_exp:
        anchors.append(c_exp[-1][1])
        if eid in ctx.recorded_queued_by_node or item.status == "pending_confirmation":
            anchors.extend(e for s, e in (*c_meas, *c_lead_meas) if s >= c_exp[-1][1] - 1.0)
    if item.status == "pending_confirmation" and item.measured_at_seconds is not None:
        anchors.append(float(item.measured_at_seconds))
    if item.started_at_seconds is not None:
        anchors.append(float(item.started_at_seconds))
    return max(0.0, live_s - (max(anchors) if anchors else live_s))


def _subtract_1d(base: Sequence[_Iv], carveouts: Sequence[_Iv]) -> list[_Iv]:
    rem = list(base)
    for cs, ce in carveouts:
        if ce <= cs or not rem:
            continue
        nxt = []
        for bs, be in rem:
            if be <= cs or bs >= ce:
                nxt.append((bs, be))
            else:
                if bs < cs:
                    nxt.append((bs, cs))
                if ce < be:
                    nxt.append((ce, be))
        rem = nxt
    return [seg for seg in rem if seg[1] - seg[0] > 1e-6]


def _is_nested_eval(
    m_at: float,
    dur: float,
    c_exp: Sequence[_Iv],
    c_in: Sequence[_Iv],
    live_exp: Sequence[float] = (),
    live_s: float | None = None,
) -> bool:
    st = m_at - max(0.0, dur)
    return (
        any(abs(me - m_at) <= 2.5 or (ms - 1.5 <= st and m_at <= me + 2.5) for ms, me in c_in)
        or any(es - 0.5 <= st and m_at <= ee + 0.5 for es, ee in c_exp)
        or bool(
            live_exp
            and any(ts - 0.5 <= st and (live_s is None or m_at <= live_s + 2.5) for ts in live_exp)
        )
    )


def _completed_round_secs(
    item: ExplorationItem,
    c_exp: Sequence[_Iv],
    c_meas: Sequence[_Iv],
    c_in: Sequence[_Iv],
    *,
    exclude_open: bool,
) -> float:
    db_exp = float(item.current_experiment_seconds())
    tot = float(item.total_experiment_seconds())
    if exclude_open and item.status in ("queued_for_experiment", "experimenting"):
        ma = float(item.measured_at_seconds) if item.measured_at_seconds is not None else None
        keep_cur = (
            ma is not None
            and bool(c_exp)
            and (ma < c_exp[-1][1] + 2.0 or _is_nested_eval(ma, db_exp, c_exp, c_in))
        )
        if not keep_cur:
            tot = max(0.0, tot - db_exp)
    if exclude_open and c_exp:
        cutoff = c_exp[-1][1] - 1.0
        closed_m = [(s, e) for s, e in c_meas if e <= cutoff]
    else:
        closed_m = list(c_meas)
    ledger = _sum_ivs(c_in) + (
        _sum_ivs(closed_m) if (item.measurements or not exclude_open) else 0.0
    )
    return max(tot, ledger)


def _historical_queued_secs(
    item: ExplorationItem,
    c_exp: Sequence[_Iv],
    c_meas: Sequence[_Iv],
    c_lead_meas: Sequence[_Iv],
    c_in: Sequence[_Iv],
    live_exp: Sequence[float],
    live_meas: Sequence[float],
    lease: _ActiveLeaseTiming | None,
    standby: bool,
    ctx: SessionPhaseTimingContext,
    live: bool,
    live_s: float | None,
    now: float,
) -> float:
    if not c_exp or item.reused_from:
        return 0.0
    all_meas = sorted((*c_meas, *c_lead_meas))
    evals = [
        (float(s.measured_at_seconds), float(s.effective_duration_seconds()))
        for s in item.prior_stage_evaluations
        if s.measured_at_seconds is not None
    ]
    evals.extend(
        (float(r.measured_at_seconds), float(max(0, r.duration_seconds)))
        for r in item.prior_retry_evaluations
        if r.measured_at_seconds is not None
    )
    if (item.status != "experimenting" or standby) and item.measured_at_seconds is not None:
        evals.append((float(item.measured_at_seconds), float(item.current_experiment_seconds())))
    tot_q, used = 0.0, set()
    for ma, dur in evals:
        if _is_nested_eval(ma, dur, c_exp, c_in, live_exp, live_s):
            continue
        lim = (ma - dur + 2.0) if dur > 0 else (ma + 0.5)
        pe = [e for _, e in c_exp if e <= lim and e not in used] or (
            [e for _, e in c_exp if e <= ma + 0.5 and e not in used] if dur > 0 else []
        )
        if not pe:
            continue
        enq = pe[-1]
        used.add(enq)
        cands = [max(enq, ma - dur)] if dur > 0 else []
        if (fm := next((s for s, _ in all_meas if enq - 1.0 <= s <= ma + 1.0), None)) is not None:
            cands.append(max(enq, fm))
        if cands:
            tot_q += max(0.0, min(cands) - enq)
    if (
        item.status == "experimenting"
        and not standby
        and not (lease and lease.is_inline_fast_screen)
        and (un := [e for _, e in c_exp if e not in used])
    ):
        enq = un[-1]
        used.add(enq)
        ct = (
            _start_sec(lease.started_at_elapsed, lease.started_at_epoch, ctx, live_s, live, now)
            if lease
            else None
        )
        if ct is None:
            meas_starts = [s for s, _ in all_meas if s >= enq - 1.0]
            meas_starts.extend(ts for ts in live_meas if ts >= enq - 1.0)
            ct = min(meas_starts) if meas_starts else None
        if ct is not None and ct > enq:
            tot_q += ct - enq
    for i, (_, ee) in enumerate(c_exp[:-1]):
        if (
            ee not in used
            and (rc := next((s for s, _ in all_meas if ee - 1.0 <= s < c_exp[i + 1][0]), None))
            is not None
            and rc > ee
        ):
            used.add(ee)
            tot_q += rc - ee
    return tot_q


def _seat_key(wg: str, ag: str) -> tuple[str, str, int]:
    pref, seat, _ = parse_member_seat_and_generation(ag)
    return (
        (wg.strip(), pref.strip().lower(), seat)
        if seat > 0
        else (wg.strip(), ag.strip().lower(), 0)
    )


def _clean_units(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list | tuple):
        return ()
    return tuple(
        str(u).strip() for u in raw if u is not None and not isinstance(u, bool) and str(u).strip()
    )


def _opt_nonneg(raw: object) -> float | None:
    return (
        float(raw)
        if isinstance(raw, int | float) and not isinstance(raw, bool) and float(raw) >= 0.0
        else None
    )


def _opt_pos_f(raw: object) -> float | None:
    return (
        float(raw)
        if isinstance(raw, int | float) and not isinstance(raw, bool) and float(raw) > 0.0
        else None
    )


def _opt_pos_i(raw: object) -> int | None:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None
