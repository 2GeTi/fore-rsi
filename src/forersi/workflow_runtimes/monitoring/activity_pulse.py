# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-level in-flight activity pulses, lease classification, workspace diffs, and wakeups.

Aggregates incremental transcript cursors (`TranscriptCursorStore`), `usage` summaries, read-only
`agent_states.json` / `ExplorationPool` snapshots, and `mtime`-gated `git diff --numstat` deltas
into immutable `MemberInFlightPulse` snapshots and watermark-debounced supervisor wakeup signals.

Sampling & wakeup flow:
    sample_session(session_dir)
      --> load agent_states.json, live leases, ExplorationPool items, session usage
      --> advance private TranscriptCursorStore per active/queued member
      --> carry cumulative turn counts across restarts/rotations (_NodeTurnCarryState)
      --> sample mtime-gated workspace diff for writable roles only
      +-> return tuple[MemberInFlightPulse, ...]
    evaluate_wakeup_signals(session_key, pulses)
      --> align restart-stable (step, item_ids) watermarks
      --> emit debounced compaction, error-streak, unprobed-edit, churn, & idle-lease signals
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from forersi.agent_runtimes.usage.store import MemberUsage, stat_sig
from forersi.agent_runtimes.usage.summary import SessionUsageSummary, collect_session_usage
from forersi.utils.process import is_pid_alive
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.monitoring.member_tool_counts import (
    list_cached_member_transcript_files,
)
from forersi.workflow_runtimes.monitoring.transcript_cursor import (
    TranscriptCursorStore,
    TranscriptIncrementalCursor,
)
from forersi.workflow_runtimes.workspaces.diff_collector import collect_git_ref_file_deltas

__all__ = [
    "InFlightPulseMonitor",
    "InFlightWakeCriteria",
    "MemberInFlightPulse",
    "load_agent_states_payload",
    "read_agent_state_rows",
    "read_pool_items_safe",
    "resolve_live_transcript_path",
]

_PASSIVE_CHURN_EXEMPT_STEPS = frozenset({"await_experiment", "check_experiments", "blind_check"})
_READ_ONLY_WORKSPACE_ROLES = frozenset(
    {"experimenter", "checker", "watchdog", "auditor", "knowledge"}
)
_HARD_EMERGENCY_ERROR_STREAK = 10
_HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK = 8


@dataclass(frozen=True, slots=True)
class MemberInFlightPulse:
    """Immutable physical telemetry snapshot for one active or queued workflow member."""

    member: str
    role: str | None = None
    specialty: str | None = None
    mounted_skills: tuple[str, ...] = ()
    mounted_knowledge: tuple[str, ...] = ()
    state: str = "unknown"
    step: str | None = None
    turn_started_at_seconds: float | None = None
    item_ids: tuple[str, ...] = ()
    transcript_path: str | None = None
    active_tokens: int = 0
    active_cost_usd: float = 0.0
    latest_prompt_tokens: int = 0
    compaction_events: int = 0
    call_count: int = 0
    turn_tool_calls: int = 0
    turn_read_calls: int = 0
    turn_write_calls: int = 0
    turn_exec_calls: int = 0
    turn_file_slice_reads: int = 0
    turn_micro_slice_reads: int = 0
    tool_calls_total: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    external_research_calls: int = 0
    external_fetch_commands: int = 0
    silent_tool_step_streak: int = 0
    cache_sources_read: tuple[str, ...] = ()
    knowledge_articles_read: tuple[str, ...] = ()
    shared_artifacts_read: tuple[str, ...] = ()
    mounted_skills_read: tuple[str, ...] = ()
    diagnostic_commands_run: tuple[str, ...] = ()
    fetched_external_tokens: tuple[str, ...] = ()
    leased_units: tuple[str, ...] = ()
    running_leased_units: tuple[str, ...] = ()
    idle_leased_units: tuple[str, ...] = ()
    compactions_since_principle_read: int = 0
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    writes_since_last_exec: int = 0
    workspace_files_changed: int = 0
    workspace_added_lines: int = 0
    workspace_deleted_lines: int = 0
    workspace_untracked_files: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize this pulse snapshot for `target_context` JSON artifacts."""
        data = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}
        data["active_cost_usd"] = round(self.active_cost_usd, 6)
        return data


@dataclass(frozen=True, slots=True)
class InFlightWakeCriteria:
    """Configurable progression watermarks emitting event-driven supervisor wakeups (never hard kills)."""

    min_error_streak: int = 8
    min_repeated_error_signature_streak: int = 6
    min_unprobed_writes: int = 6
    step_churn_tool_calls: int = 64
    max_turn_micro_slice_reads: int = 16
    min_idle_lease_turn_calls: int = 14
    min_idle_lease_micro_slice_reads: int = 10


@dataclass(frozen=True, slots=True)
class _TurnCounts:
    """Immutable 6-tuple of per-step tool counters carried across transcript rotations."""

    tool_calls: int = 0
    read_calls: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    file_slice_reads: int = 0
    micro_slice_reads: int = 0

    @classmethod
    def from_cursor(cls, cursor: TranscriptIncrementalCursor) -> _TurnCounts:
        return cls(
            tool_calls=cursor.turn_tool_calls,
            read_calls=cursor.turn_read_calls,
            write_calls=cursor.turn_write_calls,
            exec_calls=cursor.turn_exec_calls,
            file_slice_reads=cursor.turn_file_slice_reads,
            micro_slice_reads=cursor.turn_micro_slice_reads,
        )

    def __add__(self, other: _TurnCounts) -> _TurnCounts:
        return _TurnCounts(
            tool_calls=self.tool_calls + other.tool_calls,
            read_calls=self.read_calls + other.read_calls,
            write_calls=self.write_calls + other.write_calls,
            exec_calls=self.exec_calls + other.exec_calls,
            file_slice_reads=self.file_slice_reads + other.file_slice_reads,
            micro_slice_reads=self.micro_slice_reads + other.micro_slice_reads,
        )


@dataclass(slots=True)
class _NodeTurnCarryState:
    """Cumulative per-`(item_ids, step)` tool-count offset preserved across restarts and rotations."""

    scope_key: tuple[tuple[str, ...], str]
    last_tx_path: str = ""
    offset: _TurnCounts = _TurnCounts()
    last_cursor: _TurnCounts = _TurnCounts()


@dataclass(slots=True)
class _MemberWakeWatermark:
    """Per-member wakeup progression watermarks preventing repeated wakeups on unchanged state."""

    transcript_path: str = ""
    compaction_events: int = 0
    alerted_compaction_count: int = 0
    error_streak_watermark: int = 0
    unprobed_writes_watermark: int = 0
    turn_anchor: tuple[str, tuple[str, ...]] = ("", ())
    last_turn_tool_calls: int = 0
    turn_churn_watermark: int = 0
    turn_micro_slice_watermark: int = 0
    idle_lease_calls_watermark: int = 0
    idle_lease_slices_watermark: int = 0

    def reset_turn_watermarks(self, turn_anchor: tuple[str, tuple[str, ...]]) -> None:
        """Reset single-turn tool-churn and idle-lease watermarks on a new step or node."""
        self.turn_anchor = turn_anchor
        self.turn_churn_watermark = 0
        self.turn_micro_slice_watermark = 0
        self.idle_lease_calls_watermark = 0
        self.idle_lease_slices_watermark = 0


@dataclass(frozen=True, slots=True)
class _RawOwnerLease:
    """Raw hardware lease state read from `agent_states.json` or `checkpoint.json`."""

    units: tuple[str, ...]
    has_pid: bool
    pid_alive: bool
    interrupted: bool
    co_lease_standby: bool = False


class InFlightPulseMonitor:
    """Incremental zero-LLM pulse sampler and watermark evaluator for active workflow sessions."""

    MAX_CACHED_CURSORS = 2048
    MAX_CACHED_DIFFS = 512

    def __init__(self, criteria: InFlightWakeCriteria | None = None) -> None:
        """Initialize private transcript cursor store, workspace diff cache, and wakeup watermarks."""
        self._criteria = criteria or InFlightWakeCriteria()
        self._lock = threading.Lock()
        self._cursor_store = TranscriptCursorStore(max_cached_cursors=self.MAX_CACHED_CURSORS)
        self._workspace_diff_cache: OrderedDict[
            Path,
            tuple[tuple[object, ...], tuple[int, int, int, int]],
        ] = OrderedDict()
        self._wake_watermarks: OrderedDict[tuple[str, str], _MemberWakeWatermark] = OrderedDict()
        self._node_turn_carry: OrderedDict[tuple[str, str], _NodeTurnCarryState] = OrderedDict()

    def sample_session(
        self,
        session_dir: Path,
        *,
        live_agents: Sequence[Mapping[str, object]] | None = None,
        items: Sequence[ExplorationItem] | None = None,
        states_payload: Mapping[str, object] | None = None,
        usage_summary: SessionUsageSummary | None = None,
    ) -> tuple[MemberInFlightPulse, ...]:
        """Incrementally sample `MemberInFlightPulse` snapshots for running and queued members.

        Called on worker threads by `SessionMonitor`, `sidecar-watchdog`, and `telemetry_snapshot`.
        Pure read-only inspection of disk state; updates only internal seek cursors, `mtime`-gated
        workspace diff cache, and rotation-carry offsets. Returns `()` when `session_dir` is absent
        or has no running/queued members.
        """
        resolved_session = session_dir.expanduser().resolve()
        if not resolved_session.is_dir():
            return ()

        resolved_states = (
            states_payload
            if states_payload is not None
            else load_agent_states_payload(resolved_session)
        )
        agent_rows = (
            list(live_agents)
            if live_agents is not None
            else _extract_agent_state_rows(resolved_states)
        )
        active_rows = [
            row for row in agent_rows if str(row.get("state") or "") in ("running", "queued")
        ]
        if not active_rows:
            return ()

        leases_by_owner = _read_live_leases_by_owner(
            resolved_session, states_payload=resolved_states
        )
        resolved_items = (
            list(items) if items is not None else read_pool_items_safe(resolved_session)
        )
        items_by_id = {item.exploration_id: item for item in resolved_items if item.exploration_id}
        resolved_usage = (
            usage_summary
            if usage_summary is not None
            else collect_session_usage(resolved_session, items=resolved_items)
        )
        members_by_name: dict[str, MemberUsage] = {
            f"{m.workgroup}/{m.agent}": m for m in resolved_usage.members
        }

        pulses: list[MemberInFlightPulse] = []
        for row in active_rows:
            member_name = str(row.get("member") or "").strip()
            if not member_name:
                continue
            raw_ts = row.get("turn_started_at_seconds")
            turn_started = (
                float(raw_ts)
                if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
                else None
            )
            item_ids = _dedup_str_tuple(row.get("item_ids"))
            raw_spec = row.get("specialty")
            specialty = raw_spec.strip() if isinstance(raw_spec, str) and raw_spec.strip() else None
            raw_role = str(row["role"]).strip() if row.get("role") else None
            step_name = str(row["step"]) if row.get("step") else None
            member_usage = members_by_name.get(member_name)
            prompt_trace = member_usage.active_prompt_trace if member_usage is not None else None
            compactions_now = prompt_trace.compaction_events if prompt_trace is not None else 0

            tx_path = resolve_live_transcript_path(
                resolved_session, member_name, row.get("transcript_path")
            )
            cur = (
                self._cursor_store.advance(tx_path, current_compactions=compactions_now)
                if tx_path is not None
                else TranscriptIncrementalCursor()
            )
            owner_leases = leases_by_owner.get(
                member_name, leases_by_owner.get(member_name.rsplit("/", 1)[-1], ())
            )
            run_u, idle_u = _classify_owner_leased_units(
                owner_leases, has_open_exec=cur.has_open_exec_tool
            )
            ws_path = (
                None
                if (raw_role and raw_role.lower() in _READ_ONLY_WORKSPACE_ROLES)
                else _resolve_bound_workspace_path(item_ids, items_by_id)
            )
            f_chg, add_l, del_l, untr_f = (
                self._sample_workspace_diff(
                    ws_path, write_calls=cur.write_calls, exec_calls=cur.exec_calls
                )
                if ws_path is not None
                else (0, 0, 0, 0)
            )
            comp_since_read = (
                max(0, compactions_now - cur.last_principle_read_compaction)
                if cur.last_principle_read_compaction >= 0
                else compactions_now
            )
            eff_turn = self._resolve_cumulative_turn_counts(
                session_root=resolved_session,
                member_name=member_name,
                step=step_name,
                item_ids=item_ids,
                tx_path=tx_path,
                cur=cur,
                current_compactions=compactions_now,
            )
            pulses.append(
                MemberInFlightPulse(
                    member=member_name,
                    role=raw_role,
                    specialty=specialty,
                    mounted_skills=_dedup_str_tuple(row.get("skills")),
                    mounted_knowledge=_dedup_str_tuple(row.get("knowledge")),
                    state=str(row.get("state") or "running"),
                    step=step_name,
                    turn_started_at_seconds=turn_started,
                    item_ids=item_ids,
                    transcript_path=str(tx_path) if tx_path is not None else None,
                    active_tokens=member_usage.usage.total_tokens
                    if member_usage is not None
                    else 0,
                    active_cost_usd=member_usage.usage.cost_usd
                    if member_usage is not None
                    else 0.0,
                    latest_prompt_tokens=(
                        prompt_trace.latest_prompt_tokens if prompt_trace is not None else 0
                    ),
                    compaction_events=compactions_now,
                    call_count=prompt_trace.call_count if prompt_trace is not None else 0,
                    turn_tool_calls=eff_turn.tool_calls,
                    turn_read_calls=eff_turn.read_calls,
                    turn_write_calls=eff_turn.write_calls,
                    turn_exec_calls=eff_turn.exec_calls,
                    turn_file_slice_reads=eff_turn.file_slice_reads,
                    turn_micro_slice_reads=eff_turn.micro_slice_reads,
                    tool_calls_total=cur.tool_calls_total,
                    write_calls=cur.write_calls,
                    exec_calls=cur.exec_calls,
                    external_research_calls=cur.external_research_calls,
                    external_fetch_commands=cur.external_fetch_commands,
                    silent_tool_step_streak=cur.silent_tool_step_streak,
                    cache_sources_read=cur.cache_sources_read,
                    knowledge_articles_read=cur.knowledge_articles_read,
                    shared_artifacts_read=cur.shared_artifacts_read,
                    mounted_skills_read=cur.mounted_skills_read,
                    diagnostic_commands_run=cur.diagnostic_commands_run,
                    fetched_external_tokens=cur.fetched_external_tokens,
                    leased_units=tuple(dict.fromkeys((*run_u, *idle_u))),
                    running_leased_units=run_u,
                    idle_leased_units=idle_u,
                    compactions_since_principle_read=comp_since_read,
                    consecutive_tool_error_streak=cur.consecutive_tool_error_streak,
                    repeated_error_signature_streak=cur.repeated_error_signature_streak,
                    writes_since_last_exec=cur.writes_since_last_exec,
                    workspace_files_changed=f_chg,
                    workspace_added_lines=add_l,
                    workspace_deleted_lines=del_l,
                    workspace_untracked_files=untr_f,
                )
            )
        return tuple(pulses)

    def seed_baseline(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
    ) -> None:
        """Record initial per-member watermarks at the start of a wakeup wait window.

        Called by `SessionMonitor.wait_for_wakeup` and `wait_for_watchdog_anomaly`. Preserves
        step-churn and idle-lease watermarks across wait windows on the same `(step, item_ids)`
        anchor so repeated check-ins do not re-fire on unchanged tool counts.
        """
        with self._lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                tx = pulse.transcript_path or ""
                anchor = _pulse_turn_anchor(pulse)
                prior = self._wake_watermarks.get(key)
                same_tx = prior is not None and prior.transcript_path == tx
                wm = _MemberWakeWatermark(
                    transcript_path=tx,
                    compaction_events=pulse.compaction_events,
                    alerted_compaction_count=(
                        prior.alerted_compaction_count if same_tx and prior is not None else 0
                    ),
                    error_streak_watermark=max(
                        pulse.consecutive_tool_error_streak,
                        pulse.repeated_error_signature_streak,
                    ),
                    unprobed_writes_watermark=pulse.writes_since_last_exec,
                    turn_anchor=anchor,
                    last_turn_tool_calls=pulse.turn_tool_calls,
                )
                if (
                    prior is not None
                    and prior.turn_anchor == anchor
                    and pulse.turn_tool_calls >= prior.last_turn_tool_calls
                ):
                    wm.turn_churn_watermark = prior.turn_churn_watermark
                    wm.turn_micro_slice_watermark = prior.turn_micro_slice_watermark
                    wm.idle_lease_calls_watermark = prior.idle_lease_calls_watermark
                    wm.idle_lease_slices_watermark = prior.idle_lease_slices_watermark
                self._wake_watermarks[key] = wm
                self._wake_watermarks.move_to_end(key)
                while len(self._wake_watermarks) > self.MAX_CACHED_CURSORS:
                    self._wake_watermarks.popitem(last=False)

    def evaluate_wakeup_signals(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
        *,
        criteria: InFlightWakeCriteria | None = None,
        exempt_edit_roles: frozenset[str] | set[str] = frozenset(),
        suppress_routine_members: frozenset[str] | set[str] = frozenset(),
        idle_eval_units: tuple[int, int] = (0, 0),
    ) -> list[str]:
        """Return watermark-debounced mid-turn supervisor wakeup reasons for `pulses`.

        Called by `SessionMonitor.wait_for_wakeup` and `wait_for_watchdog_anomaly`. Mutates
        only `self._wake_watermarks` under `self._lock`. Hard emergency tool-error floors
        remain active even for members in `suppress_routine_members`.
        """
        signals: list[str] = []
        crit = criteria or self._criteria
        free_u, total_u = idle_eval_units
        all_eval_units_idle = total_u > 0 and free_u >= total_u
        with self._lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                wm = self._ensure_watermark_locked(key, pulse)
                suppressed = pulse.member in suppress_routine_members
                role_name = (pulse.role or "").strip()
                is_coord = _is_coordinator_member(role_name, pulse.member)
                is_readonly = role_name.lower() in _READ_ONLY_WORKSPACE_ROLES
                is_exempt = bool(role_name and role_name in exempt_edit_roles)
                step_key = wm.turn_anchor[0]
                streak = max(
                    pulse.consecutive_tool_error_streak,
                    pulse.repeated_error_signature_streak,
                )

                clean_full_block_turn = (
                    pulse.turn_read_calls > 0
                    and pulse.turn_micro_slice_reads == 0
                    and streak == 0
                    and (
                        crit.min_unprobed_writes <= 0
                        or pulse.writes_since_last_exec < crit.min_unprobed_writes
                    )
                )
                is_explorer_active_step = role_name == "Explorer" and step_key in (
                    "select_direction",
                    "implement_and_probe",
                )
                idle_eval_explorer_grind = all_eval_units_idle and is_explorer_active_step
                if crit.step_churn_tool_calls <= 0:
                    effective_churn_stride = 0
                elif idle_eval_explorer_grind and (
                    pulse.turn_micro_slice_reads > 0 or pulse.turn_exec_calls == 0
                ):
                    effective_churn_stride = max(1, crit.step_churn_tool_calls // 2)
                elif idle_eval_explorer_grind:
                    effective_churn_stride = max(1, round(crit.step_churn_tool_calls * 0.65))
                elif clean_full_block_turn:
                    effective_churn_stride = crit.step_churn_tool_calls * 2
                else:
                    effective_churn_stride = crit.step_churn_tool_calls

                effective_slice_stride = max(0, crit.max_turn_micro_slice_reads)

                # Stage: Multi-compaction degradation signal.
                if (
                    not suppressed
                    and not is_coord
                    and pulse.compaction_events > wm.alerted_compaction_count
                    and pulse.compaction_events >= 2
                    and (
                        pulse.writes_since_last_exec >= (crit.min_unprobed_writes or 6)
                        or pulse.turn_tool_calls >= (effective_churn_stride or 64)
                    )
                ):
                    wm.alerted_compaction_count = pulse.compaction_events
                    signals.append(
                        f"inflight_multi_compaction_degradation({pulse.member},"
                        f"compactions={pulse.compaction_events},calls={pulse.call_count},"
                        f"prompt_tokens={pulse.latest_prompt_tokens})"
                    )

                # Stage: Tool-error streak (emergency floor stays live even when routine muted).
                if streak == 0:
                    wm.error_streak_watermark = 0
                else:
                    sig_fl = (
                        _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK
                        if suppressed or crit.min_repeated_error_signature_streak <= 0
                        else min(
                            crit.min_repeated_error_signature_streak,
                            _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK,
                        )
                    )
                    err_fl = (
                        _HARD_EMERGENCY_ERROR_STREAK
                        if suppressed or crit.min_error_streak <= 0
                        else min(crit.min_error_streak, _HARD_EMERGENCY_ERROR_STREAK)
                    )
                    eff_fl = sig_fl if pulse.repeated_error_signature_streak >= sig_fl else err_fl
                    if streak >= max(eff_fl, wm.error_streak_watermark * 2):
                        wm.error_streak_watermark = streak
                        signals.append(
                            f"inflight_tool_error_streak({pulse.member},streak={streak})"
                        )

                # Stage: Unprobed code edits for writable worker roles.
                if pulse.writes_since_last_exec == 0 or is_exempt or is_readonly or is_coord:
                    wm.unprobed_writes_watermark = 0
                elif (
                    not suppressed
                    and crit.min_unprobed_writes > 0
                    and pulse.writes_since_last_exec
                    >= max(crit.min_unprobed_writes, wm.unprobed_writes_watermark * 2)
                ):
                    wm.unprobed_writes_watermark = pulse.writes_since_last_exec
                    signals.append(
                        f"inflight_unprobed_edits({pulse.member},"
                        f"writes={pulse.writes_since_last_exec},"
                        f"added_lines={pulse.workspace_added_lines})"
                    )

                # Stage: Step churn and narrow micro-slice checkpoints.
                if (
                    not suppressed
                    and not is_exempt
                    and not is_coord
                    and pulse.state == "running"
                    and step_key not in _PASSIVE_CHURN_EXEMPT_STEPS
                ):
                    next_wm = _advance_stride_watermark(
                        pulse.turn_tool_calls,
                        wm.turn_churn_watermark,
                        effective_churn_stride,
                    )
                    next_sl = _advance_stride_watermark(
                        pulse.turn_micro_slice_reads,
                        wm.turn_micro_slice_watermark,
                        effective_slice_stride,
                    )
                    if idle_eval_explorer_grind and (next_wm is not None or next_sl is not None):
                        if next_wm is not None:
                            wm.turn_churn_watermark = next_wm
                        if next_sl is not None:
                            wm.turn_micro_slice_watermark = next_sl
                        signals.append(
                            f"idle_units_with_inflight_explorer_grind("
                            f"member={pulse.member},step={pulse.step or step_key or 'active'},"
                            f"free_units={free_u}/{total_u},"
                            f"turn_tool_calls={pulse.turn_tool_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                            f"turn_execs={pulse.turn_exec_calls})"
                        )
                    else:
                        if next_wm is not None:
                            wm.turn_churn_watermark = next_wm
                            signals.append(
                                f"inflight_step_churn_checkpoint({pulse.member},"
                                f"step={pulse.step or 'active'},turn_tool_calls={pulse.turn_tool_calls},"
                                f"turn_reads={pulse.turn_read_calls},"
                                f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                                f"total_tool_calls={pulse.tool_calls_total})"
                            )
                        if next_sl is not None:
                            wm.turn_micro_slice_watermark = next_sl
                            signals.append(
                                f"inflight_micro_slice_churn({pulse.member},"
                                f"step={pulse.step or 'active'},"
                                f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                                f"turn_file_slices={pulse.turn_file_slice_reads},"
                                f"turn_reads={pulse.turn_read_calls})"
                            )

                # Stage: Idle hardware lease churn.
                if (
                    pulse.idle_leased_units
                    and not suppressed
                    and not is_exempt
                    and not is_coord
                    and pulse.state == "running"
                ):
                    new_sl = _advance_stride_watermark(
                        pulse.turn_micro_slice_reads,
                        wm.idle_lease_slices_watermark,
                        crit.min_idle_lease_micro_slice_reads,
                    )
                    new_cl = _advance_stride_watermark(
                        pulse.turn_tool_calls,
                        wm.idle_lease_calls_watermark,
                        crit.min_idle_lease_turn_calls,
                    )
                    if new_sl is not None or new_cl is not None:
                        if new_sl is not None:
                            wm.idle_lease_slices_watermark = new_sl
                        if new_cl is not None:
                            wm.idle_lease_calls_watermark = new_cl
                        signals.append(
                            f"inflight_idle_lease_churn({pulse.member},"
                            f"step={pulse.step or 'active'},"
                            f"idle_units={list(pulse.idle_leased_units)},"
                            f"turn_tool_calls={pulse.turn_tool_calls},"
                            f"turn_reads={pulse.turn_read_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads})"
                        )
        return signals

    def _ensure_watermark_locked(
        self,
        key: tuple[str, str],
        pulse: MemberInFlightPulse,
    ) -> _MemberWakeWatermark:
        """Fetch or align the `_MemberWakeWatermark` for `key` while holding `self._lock`."""
        tx_key = pulse.transcript_path or ""
        anchor = _pulse_turn_anchor(pulse)
        wm = self._wake_watermarks.get(key)
        if wm is None:
            wm = self._wake_watermarks[key] = _MemberWakeWatermark(
                transcript_path=tx_key,
                turn_anchor=anchor,
            )
        else:
            if wm.transcript_path != tx_key:
                wm.transcript_path = tx_key
                wm.compaction_events = 0
                wm.alerted_compaction_count = 0
                wm.error_streak_watermark = 0
                wm.unprobed_writes_watermark = 0
            if wm.turn_anchor != anchor:
                wm.reset_turn_watermarks(anchor)
        self._wake_watermarks.move_to_end(key)
        while len(self._wake_watermarks) > self.MAX_CACHED_CURSORS:
            self._wake_watermarks.popitem(last=False)
        wm.last_turn_tool_calls = max(wm.last_turn_tool_calls, pulse.turn_tool_calls)
        wm.compaction_events = max(wm.compaction_events, pulse.compaction_events)
        return wm

    def _resolve_cumulative_turn_counts(
        self,
        *,
        session_root: Path,
        member_name: str,
        step: str | None,
        item_ids: tuple[str, ...],
        tx_path: Path | None,
        cur: TranscriptIncrementalCursor,
        current_compactions: int,
    ) -> _TurnCounts:
        """Compute node-cumulative turn counts across host restarts and transcript rotations."""
        current = _TurnCounts.from_cursor(cur)
        step_key = (step or "").strip().lower()
        scope_key = (item_ids, step_key)
        tx_str = str(tx_path) if tx_path is not None else ""
        carry_key = (str(session_root), member_name)

        with self._lock:
            existing = self._node_turn_carry.get(carry_key)
            need_archive_scan = existing is None or existing.scope_key != scope_key

        # Across host restarts on a rotated transcript, recover matching trailing counts from
        # prior saved transcripts only on cold start or scope change (never on hot 0.4s polls).
        archived_carry = _TurnCounts()
        if (
            need_archive_scan
            and "/" in member_name
            and tx_path is not None
            and (item_ids or cur.active_step_signature)
        ):
            wg, ag = member_name.split("/", 1)
            saved_files = list_cached_member_transcript_files(session_root, wg, ag)
            resolved_cur = tx_path.resolve()
            prior_files = [p for p in saved_files if p.resolve() != resolved_cur]
            target_sig = cur.active_step_signature
            if not target_sig and item_ids and step_key:
                target_sig = f"{step_key}:#{item_ids[0]}"
            if prior_files and target_sig:
                for prev_path in reversed(prior_files[-4:]):
                    prev_cur = self._cursor_store.advance(
                        prev_path,
                        current_compactions=current_compactions,
                    )
                    if prev_cur.active_step_signature == target_sig:
                        archived_carry = archived_carry + _TurnCounts.from_cursor(prev_cur)
                    else:
                        break

        with self._lock:
            carry = self._node_turn_carry.get(carry_key)
            if carry is None or carry.scope_key != scope_key:
                carry = _NodeTurnCarryState(
                    scope_key=scope_key,
                    last_tx_path=tx_str,
                    offset=archived_carry,
                    last_cursor=current,
                )
                self._node_turn_carry[carry_key] = carry
            else:
                rotated_or_reset = (
                    (bool(tx_str) and bool(carry.last_tx_path) and tx_str != carry.last_tx_path)
                    or current.tool_calls < carry.last_cursor.tool_calls
                )
                if rotated_or_reset:
                    carry.offset = carry.offset + carry.last_cursor
                carry.last_tx_path = tx_str or carry.last_tx_path
                carry.last_cursor = current
            self._node_turn_carry.move_to_end(carry_key)
            while len(self._node_turn_carry) > self.MAX_CACHED_CURSORS:
                self._node_turn_carry.popitem(last=False)
            return carry.offset + current

    def _sample_workspace_diff(
        self,
        workspace_path: Path,
        *,
        write_calls: int,
        exec_calls: int,
    ) -> tuple[int, int, int, int]:
        """Return `(files_changed, added_lines, deleted_lines, untracked_files)` gated on `mtime`."""
        resolved = workspace_path.expanduser().resolve()
        git_entry = resolved / ".git"
        if not resolved.is_dir() or not git_entry.exists():
            return (0, 0, 0, 0)

        git_index = git_entry / "index" if git_entry.is_dir() else git_entry
        stamp = (stat_sig(resolved), stat_sig(git_index), write_calls, exec_calls)
        with self._lock:
            cached = self._workspace_diff_cache.get(resolved)
            if cached is not None and cached[0] == stamp:
                self._workspace_diff_cache.move_to_end(resolved)
                return cached[1]

        collected = collect_git_ref_file_deltas(resolved, diff_ref="HEAD")
        if collected is None:
            result = (0, 0, 0, 0)
        else:
            tracked, untracked = collected
            result = (
                len(tracked) + len(untracked),
                sum(add for _, add, _ in tracked) + sum(add for _, add, _ in untracked),
                sum(rem for _, _, rem in tracked),
                len(untracked),
            )
        with self._lock:
            self._workspace_diff_cache[resolved] = (stamp, result)
            self._workspace_diff_cache.move_to_end(resolved)
            while len(self._workspace_diff_cache) > self.MAX_CACHED_DIFFS:
                self._workspace_diff_cache.popitem(last=False)
        return result


# ------------------------------------------------------------------
# Read-only session state, pool, and transcript-path helpers
# ------------------------------------------------------------------


_AGENT_STATES_CACHE_LOCK = threading.Lock()
_AGENT_STATES_CACHE: OrderedDict[Path, tuple[tuple[int, int, int], Mapping[str, object]]] = (
    OrderedDict()
)
_MAX_CACHED_AGENT_STATES = 128


def load_agent_states_payload(session_dir: Path) -> Mapping[str, object] | None:
    """Load `runtime/agent_states.json` with `(mtime_ns, size, ino)` caching without mutating disk."""
    states_file = session_dir / "runtime" / "agent_states.json"
    try:
        st = os.stat(states_file)
    except OSError:
        with _AGENT_STATES_CACHE_LOCK:
            _AGENT_STATES_CACHE.pop(states_file, None)
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    sig = (st.st_mtime_ns, st.st_size, st.st_ino)
    with _AGENT_STATES_CACHE_LOCK:
        cached = _AGENT_STATES_CACHE.get(states_file)
        if cached is not None and cached[0] == sig:
            _AGENT_STATES_CACHE.move_to_end(states_file)
            return cached[1]
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(states_file.read_text(encoding="utf-8"))
        if isinstance(parsed, Mapping):
            with _AGENT_STATES_CACHE_LOCK:
                _AGENT_STATES_CACHE[states_file] = (sig, parsed)
                _AGENT_STATES_CACHE.move_to_end(states_file)
                while len(_AGENT_STATES_CACHE) > _MAX_CACHED_AGENT_STATES:
                    _AGENT_STATES_CACHE.popitem(last=False)
            return parsed
    return None


def read_agent_state_rows(session_dir: Path) -> list[dict[str, object]]:
    """Read `runtime/agent_states.json` member entries without mutating disk."""
    return _extract_agent_state_rows(load_agent_states_payload(session_dir))


def read_pool_items_safe(session_dir: Path) -> list[ExplorationItem]:
    """Read `ExplorationPool` items read-only without deep-copying when `lineage.sqlite3` exists."""
    if not (session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
        return []
    with suppress(OSError, sqlite3.Error, ValueError):
        items, _ = ExplorationPool(session_dir, read_only=True).read_progress()
        return items
    return []


def resolve_live_transcript_path(
    session_dir: Path,
    member_name: str,
    reported_path: object,
) -> Path | None:
    """Resolve the active on-disk JSONL transcript file for `member_name`."""
    if (
        isinstance(reported_path, str)
        and reported_path.strip()
        and (candidate := Path(reported_path.strip())).is_file()
    ):
        return candidate
    if "/" in member_name:
        wg, ag = member_name.split("/", 1)
        if files := list_cached_member_transcript_files(session_dir, wg, ag):
            return files[-1]
    return None


# ------------------------------------------------------------------
# Internal normalization, lease classification, and watermark helpers
# ------------------------------------------------------------------


def _advance_stride_watermark(value: int, watermark: int, stride: int) -> int | None:
    """Return the stepped watermark multiple when `value` crosses the next `stride` target."""
    if stride <= 0:
        return None
    target = watermark + stride if watermark > 0 else stride
    return (value // stride) * stride if value >= target else None


def _is_coordinator_member(role_name: str, member_name: str) -> bool:
    """Return `True` when `(role_name, member_name)` identifies a `Coordinator` seat."""
    return (
        role_name.lower() == "coordinator"
        or member_name == "global/coordinator"
        or member_name.endswith("/coordinator")
    )


def _dedup_str_tuple(raw: object) -> tuple[str, ...]:
    """Coerce a JSON list/tuple of string tags into a deduplicated non-empty tuple."""
    if not isinstance(raw, list | tuple):
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in raw if str(item).strip()))


def _pulse_turn_anchor(pulse: MemberInFlightPulse) -> tuple[str, tuple[str, ...]]:
    """Build the restart-stable `(step, item_ids)` identity tuple for a worker turn."""
    return ((pulse.step or "").strip().lower(), pulse.item_ids)


def _extract_agent_state_rows(payload: Mapping[str, object] | None) -> list[dict[str, object]]:
    """Normalize `members` entries from a decoded `agent_states.json` payload."""
    if not isinstance(payload, Mapping) or not isinstance(members := payload.get("members"), list):
        return []
    return [
        {
            "member": f"{wg}/{ag}",
            "role": entry.get("role"),
            "specialty": entry.get("specialty"),
            "skills": entry.get("skills") or [],
            "knowledge": entry.get("knowledge") or [],
            "state": entry.get("state"),
            "step": entry.get("step"),
            "turn_started_at_seconds": entry.get("turn_started_at_seconds"),
            "item_ids": entry.get("item_ids") or [],
            "transcript_path": entry.get("transcript_path"),
        }
        for entry in members
        if isinstance(entry, Mapping)
        and (wg := str(entry.get("workgroup") or "").strip())
        and (ag := str(entry.get("agent") or "").strip())
    ]


def _classify_owner_leased_units(
    leases: Sequence[_RawOwnerLease],
    *,
    has_open_exec: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split leased units into `(running, idle)`, excluding standby co-leases and active units."""
    running_list: list[str] = []
    idle_candidates: list[str] = []
    for lease in leases:
        if lease.co_lease_standby and not lease.interrupted:
            continue
        is_running = not lease.interrupted and (lease.pid_alive if lease.has_pid else has_open_exec)
        target = running_list if is_running else idle_candidates
        for unit in lease.units:
            if unit not in target:
                target.append(unit)
    running_set = set(running_list)
    idle_list = [u for u in idle_candidates if u not in running_set]
    return tuple(running_list), tuple(idle_list)


def _read_live_leases_by_owner(
    session_dir: Path,
    *,
    states_payload: Mapping[str, object] | None = None,
) -> dict[str, tuple[_RawOwnerLease, ...]]:
    """Map owner identity to raw hardware leases from `agent_states.json` or `checkpoint.json`."""
    payload = (
        states_payload if states_payload is not None else load_agent_states_payload(session_dir)
    )
    raw_leases: list[Mapping[str, object]] = []
    if isinstance(payload, Mapping) and isinstance(hl := payload.get("hardware_leases"), list):
        raw_leases = [row for row in hl if isinstance(row, Mapping)]
    if (
        not raw_leases
        and (ckpt_file := session_dir / "runtime" / "workflow" / "checkpoint.json").is_file()
    ):
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if isinstance(ckpt, Mapping) and isinstance(
                ir := ckpt.get("interrupted_runs"), Mapping
            ):
                raw_leases = [row for row in ir.values() if isinstance(row, Mapping)]

    grouped: dict[str, list[_RawOwnerLease]] = {}
    for row in raw_leases:
        owner = str(row.get("owner") or "").strip()
        units = _dedup_str_tuple(row.get("units"))
        if not owner or not units:
            continue
        pid = row.get("pid")
        has_pid = pid is not None and not isinstance(pid, bool)
        pid_alive = (
            isinstance(pid, int) and is_pid_alive(pid)
            if has_pid
            else bool(row.get("pid_running"))
        )
        lease_obj = _RawOwnerLease(
            units=units,
            has_pid=has_pid,
            pid_alive=pid_alive,
            interrupted=bool(row.get("interrupted")),
            co_lease_standby=bool(row.get("co_lease_standby")),
        )
        for key in {owner, owner.rsplit("/", 1)[-1]}:
            grouped.setdefault(key, []).append(lease_obj)
    return {key: tuple(entries) for key, entries in grouped.items()}


def _resolve_bound_workspace_path(
    item_ids: Sequence[str],
    items_by_id: Mapping[str, ExplorationItem],
) -> Path | None:
    """Resolve the first existing Git workspace directory bound to `item_ids`."""
    for item_id in item_ids:
        item = items_by_id.get(item_id)
        if (
            item is not None
            and item.code_workspace_path
            and (cand := Path(item.code_workspace_path)).is_dir()
        ):
            return cand
    return None
