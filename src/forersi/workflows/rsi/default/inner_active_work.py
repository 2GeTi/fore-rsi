# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner inner-session active-work watermark synchronizer for `RsiDefaultWorkflow`.

Seeds initial `0.0s` inner watermarks, replays `.workflow-switch` and rollback transition
segments, deducts concurrent outer-turn overlap via `OuterOverlapLedger`, and credits
per-inner-session `active_seconds` deltas onto `ExplorationPool`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    read_active_elapsed_seconds,
    read_saved_session_usage,
)
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    resolve_monitored_session_target,
)

from .inner_sessions import (
    OuterAttemptOverlapState,
    OuterOverlapLedger,
    active_candidate_id_for_snapshot,
    canonical_inner_session_key,
    collect_transition_segments,
    match_candidate_id_for_workflow_path,
    read_inner_process_identity,
)

__all__ = ["InnerSessionActiveWorkSync"]

SETTLED_STATUSES = ("mature", "retired", "rejected")


@dataclass
class InnerSyncRequest:
    """Sync inputs plus mutable watermark and remaining-overlap maps for one sync pass."""

    watermarks: dict[str, float]
    candidate_sessions: Mapping[str, Sequence[str]]
    has_pending_outer_work: Callable[[str | None], bool]
    candidate_id: str | None
    usage_by_directory: Mapping[Path, SessionUsageSummary] | None
    notify: bool
    min_delta_seconds: float
    remaining_overlap: dict[str, float]
    attempt_state: OuterAttemptOverlapState | None


@dataclass
class InnerSessionObservation:
    """Observed clock, candidate binding, and liveness for one inner session during a sync pass."""

    resolved: Path
    session_key: str
    snapshot: SessionSnapshot
    active_id: str | None
    current_seconds: float
    is_running: bool
    ran_during_step: bool


class InnerSessionActiveWorkSync:
    """Synchronize detached inner-session active work and outer-turn overlaps onto `ExplorationPool`."""

    def __init__(self, overlap_ledger: OuterOverlapLedger) -> None:
        """Bind outer RSI directories, `exploration_pool`, and `inner_monitor` from `overlap_ledger`."""
        self.session_directory = overlap_ledger.session_directory
        self.workspaces_directory = overlap_ledger.workspaces_directory
        self.exploration_pool = overlap_ledger.exploration_pool
        self.inner_monitor = overlap_ledger.inner_monitor

    def sync(
        self,
        *,
        managed_sessions: Sequence[str],
        watermarks: dict[str, float],
        candidate_sessions: Mapping[str, Sequence[str]],
        has_pending_outer_work: Callable[[str | None], bool],
        save_checkpoint: Callable[[], None],
        storage_abandoned: bool = False,
        candidate_id: str | None = None,
        usage_by_directory: Mapping[Path, SessionUsageSummary] | None = None,
        notify: bool = True,
        min_delta_seconds: float = 0.0,
        overlap_by_candidate: Mapping[str, float] | None = None,
        attempt_state: OuterAttemptOverlapState | None = None,
    ) -> None:
        """Credit per-inner-session `active_seconds` deltas strictly onto each session's live candidate."""
        if not managed_sessions or storage_abandoned:
            return
        self_resolved = self.session_directory.resolve()
        output_root = self_resolved.parent
        remaining_overlap = {
            key: float(val)
            for key, val in (overlap_by_candidate or {}).items()
            if key and val > 0.0
        }
        request = InnerSyncRequest(
            watermarks,
            candidate_sessions,
            has_pending_outer_work,
            candidate_id,
            usage_by_directory,
            notify,
            max(0.0, float(min_delta_seconds)),
            remaining_overlap,
            attempt_state,
        )
        changed, seen = False, set[Path]()
        for session_ref in tuple(managed_sessions):
            with suppress(OSError, ValueError):
                resolved = resolve_monitored_session_target(output_root, session_ref)[2].resolve()
                if resolved != self_resolved and resolved not in seen:
                    seen.add(resolved)
                    changed = (
                        self.sync_single_session(session_ref, resolved, output_root, request)
                        or changed
                    )
        if changed:
            save_checkpoint()

    def initialize_watermark(
        self, session: InnerSessionObservation, request: InnerSyncRequest
    ) -> tuple[float | None, bool]:
        """Resolve or persist initial watermark for `session.session_key` (including `0.0s` at launch)."""
        prior_watermark = request.watermarks.get(session.session_key)
        if prior_watermark is None and str(session.resolved) in request.watermarks:
            prior_watermark = request.watermarks.pop(str(session.resolved))
            request.watermarks[session.session_key] = prior_watermark
            return prior_watermark, True
        if prior_watermark is not None:
            return prior_watermark, False
        bound_other = any(
            key != session.active_id
            and any(
                canonical_inner_session_key(self.session_directory, ref) == session.session_key
                for ref in refs
            )
            for key, refs in request.candidate_sessions.items()
        )
        if bound_other or session.active_id is None:
            request.watermarks[session.session_key] = round(session.current_seconds, 3)
            return None, True
        snapshot = session.snapshot
        seeded = (
            round(snapshot.active_workflow_switched_at_seconds, 3)
            if snapshot.active_workflow_status in ("active", "rolled_back", None)
            and snapshot.active_workflow_switched_at_seconds is not None
            else 0.0
        )
        request.watermarks[session.session_key] = seeded
        return seeded, True

    def replay_transitions(
        self, session: InnerSessionObservation, prior_watermark: float, request: InnerSyncRequest
    ) -> tuple[float, bool, bool, bool]:
        """Credit pre-switch segments; return `(watermark, switched_mid_sync, blocked, changed)`."""
        transitions = collect_transition_segments(
            session.resolved, session.snapshot, prior_watermark=prior_watermark
        )
        switched_mid_sync, changed = False, False
        pool_items = self.exploration_pool.list()
        for previous_path, switched_at in transitions:
            if switched_at <= prior_watermark:
                continue
            previous_id = match_candidate_id_for_workflow_path(
                previous_path,
                session_directory=self.session_directory,
                workspaces_directory=self.workspaces_directory,
                pool_items=pool_items,
            )
            if request.has_pending_outer_work(previous_id) or request.has_pending_outer_work(
                session.active_id
            ):
                return prior_watermark, switched_mid_sync, True, changed
            segment_end = min(session.current_seconds, switched_at)
            if previous_id is not None and segment_end > prior_watermark:
                segment_seconds = max(0.0, segment_end - prior_watermark)
                consumed = (
                    min(request.remaining_overlap.get(previous_id, 0.0), segment_seconds)
                    if session.ran_during_step
                    else 0.0
                )
                if consumed > 0.0:
                    request.remaining_overlap[previous_id] = round(
                        max(0.0, request.remaining_overlap[previous_id] - consumed), 3
                    )
                with suppress(FileNotFoundError, KeyError):
                    previous_item = self.exploration_pool.get(previous_id)
                    pre_delta = round(segment_seconds - consumed, 3)
                    if pre_delta > 0.0 and (
                        previous_id == BASELINE_ID or previous_item.status not in SETTLED_STATUSES
                    ):
                        self.exploration_pool.record_active_work_seconds(
                            previous_id, pre_delta, notify=request.notify
                        )
            prior_watermark = round(switched_at, 3)
            request.watermarks[session.session_key] = prior_watermark
            switched_mid_sync, changed = True, True
        return prior_watermark, switched_mid_sync, False, changed

    def sync_single_session(
        self, session_ref: str, resolved: Path, output_root: Path, request: InnerSyncRequest
    ) -> bool:
        """Synchronize watermarks and transition segments for one detached inner session."""
        snapshot = self.inner_monitor.snapshot(session_ref)
        if snapshot is None or not snapshot.exists:
            return False
        active_id = active_candidate_id_for_snapshot(
            snapshot,
            session_directory=self.session_directory,
            workspaces_directory=self.workspaces_directory,
            pool_items=self.exploration_pool.list(),
        )
        session_key = str(resolved) if resolved.parent != output_root else snapshot.session_name
        usage = (
            request.usage_by_directory.get(resolved)
            if request.usage_by_directory is not None
            else None
        ) or read_saved_session_usage(resolved)
        elapsed = read_active_elapsed_seconds(resolved, None, usage)
        raw_clocks = (
            elapsed,
            usage.active_seconds if usage is not None else None,
            snapshot.active_workflow_switched_at_seconds,
        )
        current_seconds = max(
            (float(val) for val in raw_clocks if val is not None and val > 0), default=0.0
        )
        is_running = snapshot.state == WorkflowState.RUNNING.value
        ran_during_step = is_running or (
            request.attempt_state is not None
            and current_seconds > request.attempt_state.initial_watermarks.get(session_key, 0.0)
        )
        session = InnerSessionObservation(
            resolved, session_key, snapshot, active_id, current_seconds, is_running, ran_during_step
        )
        prior_watermark, changed = self.initialize_watermark(session, request)
        if prior_watermark is None:
            return changed
        prior_watermark, switched_mid_sync, blocked, replayed = self.replay_transitions(
            session, prior_watermark, request
        )
        changed = changed or replayed
        if blocked or request.has_pending_outer_work(active_id):
            return changed
        return (
            self.credit_active_segment(session, prior_watermark, switched_mid_sync, request)
            or changed
        )

    def credit_active_segment(
        self,
        session: InnerSessionObservation,
        prior_watermark: float,
        switched_mid_sync: bool,
        request: InnerSyncRequest,
    ) -> bool:
        """Advance `session.session_key`'s watermark and credit uncovered active seconds."""
        overlap = (
            float(request.remaining_overlap.get(session.active_id, 0.0))
            if session.active_id is not None and session.ran_during_step
            else 0.0
        )
        current_pid, current_created_at = read_inner_process_identity(session.resolved)
        if overlap > 0.0 and (
            not session.is_running
            or switched_mid_sync
            or (
                request.attempt_state is not None
                and session.active_id is not None
                and (session.session_key, session.active_id, current_pid, current_created_at)
                not in request.attempt_state.initial_running_inner
            )
        ):
            overlap = min(overlap, max(0.0, session.current_seconds - prior_watermark))
        max_live_clock = (
            session.current_seconds + 30.0 if session.is_running else session.current_seconds
        )
        effective_watermark = (
            round(min(max_live_clock, prior_watermark + overlap), 3)
            if overlap > 0.0
            else prior_watermark
        )
        if session.active_id is not None and effective_watermark > prior_watermark:
            request.remaining_overlap[session.active_id] = round(
                max(
                    0.0,
                    request.remaining_overlap.get(session.active_id, 0.0)
                    - (effective_watermark - prior_watermark),
                ),
                3,
            )
        target_watermark = round(max(session.current_seconds, effective_watermark), 3)
        active_id = session.active_id
        active_item = None
        if active_id is not None:
            try:
                active_item = self.exploration_pool.get(active_id)
            except FileNotFoundError:
                return False
        if (
            active_id is None
            or active_item is None
            or (active_id != BASELINE_ID and active_item.status in SETTLED_STATUSES)
        ):
            if target_watermark > prior_watermark:
                request.watermarks[session.session_key] = target_watermark
                return True
            return False
        delta = round(session.current_seconds - effective_watermark, 3)
        below_threshold = delta < request.min_delta_seconds and (
            request.candidate_id is None or active_id != request.candidate_id
        )
        if delta <= 0.0 or below_threshold:
            if effective_watermark > prior_watermark:
                request.watermarks[session.session_key] = target_watermark
                return True
            return False
        with suppress(KeyError):
            self.exploration_pool.record_active_work_seconds(
                active_id, delta, notify=request.notify
            )
        request.watermarks[session.session_key] = target_watermark
        return True
