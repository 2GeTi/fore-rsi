# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-agent turn, step, and multi-step cycle active-work tracking on the session clock.

`TurnActiveWorkTracker` brackets active LLM turn attempts (excluding transient retry/backoff
sleeps and idle waits), preserves pre-binding unbound segments across validation retries and
multi-step `ResumableCycleSession` stages (including pre-edit companion `Checker` challenges),
and transitions 1D `ExplorationPool` spans immediately on mid-turn tool bindings.
"""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = ["TurnActiveWorkTracker"]


@dataclass
class TurnActiveWorkTracker:
    """Own live per-node active-work bindings across one agent step or multi-step cycle."""

    unbound_segments: list[tuple[float, float]] = field(default_factory=list)
    first_unbound_started_clock: float | None = None
    last_unbound_target_id: str | None = None
    attempt_active: bool = False
    parent_span_opened: bool = False
    attempt_started_clock: float = 0.0
    attempt_started_monotonic: float = 0.0
    started_before_clock: bool = False
    segment_started_clock: float = 0.0
    span_started_clock: float = 0.0
    bound_ids: tuple[str, ...] = ()
    step_unsynced_credited_by_node: dict[str, float] = field(default_factory=dict)
    activity_slice_start: float = 0.0
    activity_slice_ids: tuple[str, ...] = ()
    completed_activity_slices: list[tuple[tuple[str, ...], float, float, float]] = field(
        default_factory=list
    )

    def drain_activity_slices(self) -> tuple[tuple[tuple[str, ...], float, float, float], ...]:
        """Return and clear `(node_ids, start_clock, end_clock, pre_clock_seconds)` slices."""
        drained = tuple(self.completed_activity_slices)
        self.completed_activity_slices.clear()
        return drained

    def drain_unsynced_credits(self) -> dict[str, float]:
        """Return and clear accumulated unsynced per-node credits when the outermost scope exits."""
        snapshot = dict(self.step_unsynced_credited_by_node)
        self.step_unsynced_credited_by_node.clear()
        return snapshot

    def flush_unbound_segments(
        self,
        workflow: BaseWorkflow,
        target_ids: Sequence[str],
    ) -> None:
        """Claim queued `unbound_segments` onto `target_ids` via 1D pool union deduplication."""
        if not self.unbound_segments or not target_ids:
            return
        pending = tuple(self.unbound_segments)
        self.unbound_segments.clear()
        earliest = self.first_unbound_started_clock
        for unbound_start, unbound_end in pending:
            if unbound_end > unbound_start:
                self.record_multi_node_credit(
                    workflow,
                    target_ids,
                    started_clock=unbound_start,
                    ended_clock=unbound_end,
                    earliest_started_at=earliest,
                )

    def record_multi_node_credit(
        self,
        workflow: BaseWorkflow,
        target_ids: Sequence[str],
        *,
        started_clock: float,
        ended_clock: float,
        earliest_started_at: float | None = None,
    ) -> None:
        """Credit `[started_clock, ended_clock]` across `target_ids` and record unsynced totals."""
        for node_id, seconds in workflow.credit_multi_node_segment(
            target_ids,
            started_clock=started_clock,
            ended_clock=ended_clock,
            earliest_started_at=earliest_started_at,
        ).items():
            self.step_unsynced_credited_by_node[node_id] = (
                self.step_unsynced_credited_by_node.get(node_id, 0.0) + seconds
            )

    def begin_attempt(
        self,
        workflow: BaseWorkflow,
        initial_raw_ids: Sequence[str],
        *,
        track_node_work: bool = True,
    ) -> None:
        """Open live active-work tracking at the start of one LLM turn attempt."""
        now = workflow.sample_active_work_clock()
        clean_initial = tuple(dict.fromkeys(node_id for node_id in initial_raw_ids if node_id))
        self.attempt_active = True
        self.attempt_started_clock = now
        self.attempt_started_monotonic = _sample_suspend_free_monotonic()
        self.started_before_clock = not workflow.is_active_work_clock_running()
        self.segment_started_clock = now
        self.span_started_clock = now
        self.activity_slice_start = now
        self.activity_slice_ids = clean_initial
        self.completed_activity_slices.clear()
        self.parent_span_opened = workflow.begin_parent_subworkflow_active_work()
        if not track_node_work:
            self.bound_ids = ()
            return
        self.bound_ids = clean_initial
        if not clean_initial and self.first_unbound_started_clock is None:
            self.first_unbound_started_clock = now
        if clean_initial:
            self.last_unbound_target_id = None
            self.flush_unbound_segments(workflow, clean_initial)
            self.first_unbound_started_clock = None
            if len(clean_initial) == 1:
                self.span_started_clock = now
                workflow.begin_member_active_work(clean_initial, started_at_elapsed=now)

    def sync_bindings(
        self,
        workflow: BaseWorkflow,
        new_raw_ids: Sequence[str],
        *,
        track_node_work: bool = True,
    ) -> None:
        """Transition 1D pool active-work spans immediately when node bindings change mid-turn."""
        if not self.attempt_active:
            return
        new_ids = tuple(dict.fromkeys(node_id for node_id in new_raw_ids if node_id))
        now: float | None = None
        if new_ids != self.activity_slice_ids:
            now = workflow.sample_active_work_clock()
            if not self.activity_slice_ids and new_ids:
                self.activity_slice_ids = new_ids
            else:
                slice_pre_clock = 0.0
                if self.started_before_clock and self.activity_slice_start == 0.0:
                    wall_elapsed = max(
                        0.0, _sample_suspend_free_monotonic() - self.attempt_started_monotonic
                    )
                    clock_elapsed = max(0.0, now - self.attempt_started_clock)
                    slice_pre_clock = max(0.0, wall_elapsed - clock_elapsed)
                    self.started_before_clock = False
                if now > self.activity_slice_start or slice_pre_clock > 0.0:
                    self.completed_activity_slices.append(
                        (self.activity_slice_ids, self.activity_slice_start, now, slice_pre_clock)
                    )
                self.activity_slice_start = now
                self.activity_slice_ids = new_ids
        if not track_node_work or new_ids == self.bound_ids:
            return
        if now is None:
            now = workflow.sample_active_work_clock()
        old_ids = self.bound_ids
        segment_start = self.segment_started_clock
        if not old_ids:
            earliest = self.first_unbound_started_clock
            self.flush_unbound_segments(workflow, new_ids)
            self.first_unbound_started_clock = None
            self.last_unbound_target_id = None
            self.bound_ids = new_ids
            self.segment_started_clock = now
            if len(new_ids) == 1:
                self.span_started_clock = segment_start
                workflow.begin_member_active_work(new_ids, started_at_elapsed=segment_start)
            else:
                self.record_multi_node_credit(
                    workflow,
                    new_ids,
                    started_clock=segment_start,
                    ended_clock=now,
                    earliest_started_at=earliest,
                )
            return
        self.close_bound_segment(workflow, old_ids, segment_start=segment_start, ended_clock=now)
        self.bound_ids = new_ids
        self.segment_started_clock = now
        self.last_unbound_target_id = None
        if not new_ids:
            self.first_unbound_started_clock = now
        elif len(new_ids) == 1:
            self.span_started_clock = now
            workflow.begin_member_active_work(new_ids, started_at_elapsed=now)

    def close_bound_segment(
        self,
        workflow: BaseWorkflow,
        bound_ids: tuple[str, ...],
        *,
        segment_start: float,
        ended_clock: float,
    ) -> None:
        """Close one active single-node span or multi-node slice ending at `ended_clock`."""
        if len(bound_ids) == 1:
            bound_id = bound_ids[0]
            workflow.end_member_active_work_span(bound_id, ended_at_elapsed=ended_clock)
            span_seconds = max(0.0, ended_clock - self.span_started_clock)
            if span_seconds > 0.0:
                self.step_unsynced_credited_by_node[bound_id] = (
                    self.step_unsynced_credited_by_node.get(bound_id, 0.0) + span_seconds
                )
        elif len(bound_ids) > 1:
            self.record_multi_node_credit(
                workflow,
                bound_ids,
                started_clock=segment_start,
                ended_clock=ended_clock,
            )

    def end_attempt(
        self,
        workflow: BaseWorkflow,
        current_raw_ids: Sequence[str],
        *,
        track_node_work: bool = True,
    ) -> tuple[dict[str, float], float, float]:
        """Close the active turn attempt and return `(reported_credits, started_clock, ended_clock)`."""
        self.sync_bindings(workflow, current_raw_ids, track_node_work=track_node_work)
        now = workflow.sample_active_work_clock()
        pre_clock_seconds = 0.0
        if self.started_before_clock and self.attempt_started_clock == 0.0:
            wall_elapsed = max(
                0.0, _sample_suspend_free_monotonic() - self.attempt_started_monotonic
            )
            clock_elapsed = max(0.0, now - self.attempt_started_clock)
            pre_clock_seconds = max(0.0, wall_elapsed - clock_elapsed)
        if now > self.activity_slice_start or pre_clock_seconds > 0.0:
            self.completed_activity_slices.append(
                (self.activity_slice_ids, self.activity_slice_start, now, pre_clock_seconds)
            )
        started_clock = self.attempt_started_clock
        if track_node_work:
            old_ids = self.bound_ids
            segment_start = self.segment_started_clock
            if not old_ids:
                if now > segment_start:
                    if self.last_unbound_target_id:
                        self.record_multi_node_credit(
                            workflow,
                            (self.last_unbound_target_id,),
                            started_clock=segment_start,
                            ended_clock=now,
                        )
                    else:
                        self.unbound_segments.append((segment_start, now))
            else:
                self.close_bound_segment(
                    workflow, old_ids, segment_start=segment_start, ended_clock=now
                )
        if self.parent_span_opened:
            self.parent_span_opened = False
            workflow.end_parent_subworkflow_active_work()
        credited_snapshot = dict(self.step_unsynced_credited_by_node)
        self.bound_ids = ()
        self.last_unbound_target_id = None
        self.attempt_active = False
        self.started_before_clock = False
        self.segment_started_clock = now
        if not self.unbound_segments:
            self.step_unsynced_credited_by_node.clear()
        reported = {} if self.unbound_segments else credited_snapshot
        return reported, started_clock, now


def _sample_suspend_free_monotonic() -> float:
    """Sample a monotonic clock in seconds that excludes host sleep/hibernate time."""
    if sys.platform == "win32":
        ticks = ctypes.c_uint64(0)
        try:
            if ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
                return float(ticks.value) / 10_000_000.0
        except (AttributeError, OSError):
            pass
    return time.monotonic()
