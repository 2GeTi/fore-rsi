# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-agent turn, step, and multi-step cycle active-work tracking on the session clock.

`TurnActiveWorkTracker` brackets active LLM turn attempts (excluding transient retry/backoff
sleeps and idle waits), preserves pre-binding unbound segments across validation retries and
multi-step `ResumableCycleSession` stages (including pre-edit companion `Checker` challenges),
and transitions 1D `ExplorationPool` spans immediately on mid-turn tool bindings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base_workflow import BaseWorkflow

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
    segment_started_clock: float = 0.0
    span_started_clock: float = 0.0
    bound_ids: tuple[str, ...] = ()
    step_unsynced_credited_by_node: dict[str, float] = field(default_factory=dict)

    def has_unbound_segments(self) -> bool:
        """Return whether this scope currently holds unattributed pre-binding segments."""
        return bool(self.unbound_segments)

    def record_companion_unbound_segments(
        self,
        segments: Sequence[tuple[float, float]],
    ) -> None:
        """Adopt pre-binding active turn intervals from a companion challenge turn into this cycle."""
        for raw_start, raw_end in segments:
            segment_start = float(raw_start)
            segment_end = float(raw_end)
            if segment_end <= segment_start:
                continue
            self.unbound_segments.append((segment_start, segment_end))
            if (
                self.first_unbound_started_clock is None
                or segment_start < self.first_unbound_started_clock
            ):
                self.first_unbound_started_clock = segment_start

    def drain_unsynced_credits(self) -> dict[str, float]:
        """Return and clear accumulated unsynced per-node credits when the outermost scope exits."""
        snapshot = dict(self.step_unsynced_credited_by_node)
        self.step_unsynced_credited_by_node.clear()
        return snapshot

    def inflight_seconds_by_node(self, now_clock: float) -> dict[str, float]:
        """Return per-node active seconds accumulated or currently open in an active attempt."""
        if not self.attempt_active:
            return {}
        inflight: dict[str, float] = {
            node_id: float(seconds)
            for node_id, seconds in self.step_unsynced_credited_by_node.items()
            if node_id and seconds > 0.0
        }
        if len(self.bound_ids) == 1:
            bound_id = self.bound_ids[0]
            open_seconds = max(0.0, float(now_clock) - self.span_started_clock)
            if bound_id and open_seconds > 0.0:
                inflight[bound_id] = inflight.get(bound_id, 0.0) + open_seconds
        elif len(self.bound_ids) > 1:
            share_seconds = max(0.0, float(now_clock) - self.segment_started_clock) / len(
                self.bound_ids
            )
            if share_seconds > 0.0:
                for bound_id in self.bound_ids:
                    inflight[bound_id] = inflight.get(bound_id, 0.0) + share_seconds
        return inflight

    def has_pending_work_for_node(
        self,
        candidate_id: str,
        *,
        already_deducted: float = 0.0,
    ) -> bool:
        """Return whether this scope holds open, unbound, or un-deducted work affecting `candidate_id`."""
        if self.unbound_segments:
            return True
        if not self.attempt_active:
            return False
        return (
            not self.bound_ids
            or candidate_id in self.bound_ids
            or (self.step_unsynced_credited_by_node.get(candidate_id, 0.0) - already_deducted)
            > 1e-6
        )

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
        self.attempt_active = True
        self.attempt_started_clock = now
        self.segment_started_clock = now
        self.span_started_clock = now
        self.parent_span_opened = workflow.begin_parent_subworkflow_active_work()
        if not track_node_work:
            self.bound_ids = ()
            return
        initial_ids = tuple(dict.fromkeys(node_id for node_id in initial_raw_ids if node_id))
        self.bound_ids = initial_ids
        if not initial_ids and self.first_unbound_started_clock is None:
            self.first_unbound_started_clock = now
        if initial_ids:
            self.last_unbound_target_id = None
            self.flush_unbound_segments(workflow, initial_ids)
            self.first_unbound_started_clock = None
            if len(initial_ids) == 1:
                self.span_started_clock = now
                workflow.begin_member_active_work(initial_ids, started_at_elapsed=now)

    def sync_bindings(
        self,
        workflow: BaseWorkflow,
        new_raw_ids: Sequence[str],
        *,
        track_node_work: bool = True,
    ) -> None:
        """Transition 1D pool active-work spans immediately when node bindings change mid-turn."""
        if not self.attempt_active or not track_node_work:
            return
        new_ids = tuple(dict.fromkeys(node_id for node_id in new_raw_ids if node_id))
        if new_ids == self.bound_ids:
            return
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

    def attribute_unbound(self, workflow: BaseWorkflow, exploration_id: str) -> None:
        """Flush any currently unbound turn segment onto `exploration_id` (triage / return / `#0`)."""
        clean_id = exploration_id.strip().lstrip("#")
        if not clean_id or not self.attempt_active or self.bound_ids:
            return
        now = workflow.sample_active_work_clock()
        segment_start = self.segment_started_clock
        earliest_unbound = self.first_unbound_started_clock
        self.flush_unbound_segments(workflow, (clean_id,))
        self.first_unbound_started_clock = now
        self.segment_started_clock = now
        self.last_unbound_target_id = clean_id
        if now > segment_start:
            self.record_multi_node_credit(
                workflow,
                (clean_id,),
                started_clock=segment_start,
                ended_clock=now,
                earliest_started_at=earliest_unbound,
            )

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
        self.segment_started_clock = now
        if not self.unbound_segments:
            self.step_unsynced_credited_by_node.clear()
        reported = {} if self.unbound_segments else credited_snapshot
        return reported, started_clock, now
