# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner coupled outer+inner budget enforcement and one-shot spend-checkpoint controller.

Owns all live coupled-session budget watermarks, background off-loop polling tasks, and
`runtime/operator_pause.json` (`pause_at_cost_usd`) synchronization for `TaskPoolWorkflow`:

    usage callback (`on_usage_updated`)
        --> record/sync `Task` usage
        --> [watcher active] project monotonic in-memory coupled snapshot & mark dirty
        --> [watcher inactive] synchronous coupled budget resolution
        --> enforce combined budget stop, spend-checkpoint pause, or per-harness failover

    0.1s stop watcher (`step_background_poll`)
        --> drain completed off-loop `resolve_effective_session_budget_and_usage` task
            --> `workflow.on_coupled_budget_snapshot(eff)` + `workflow.poll_pause_at_cost_limit(...)`
        --> launch next singleflight `asyncio.to_thread` poll every `COUPLED_BUDGET_POLL_INTERVAL_SECONDS`
            (or immediately when dirty)
    shutdown (`cancel_background_poll`)
        --> cancel and drain any in-flight poll task cleanly
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskStop
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.runtime.operator_pause import (
    operator_pause_record_path,
    read_operator_pause_state,
    write_operator_pause_state,
)
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "CoupledBudgetGuard",
]


class CoupledBudgetGuard:
    """Single-owner controller for coupled outer+inner budgets and operator spend checkpoints."""

    def __init__(self, workflow: TaskPoolWorkflow) -> None:
        """Bind coupled-budget watermarks, background poll handle, and operator-pause caches."""
        self._workflow = workflow
        self._operator_pause_file_sig: tuple[int, int, int] | None = None
        self._outer_operator_pause_cache: tuple[
            Path | None, tuple[int, int, int] | None, tuple[int, float] | None
        ] = (None, None, None)
        self._live_outer_pause_latch: tuple[Path, int, float] | None = None
        self._latest_coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None
        self._coupled_budget_task: asyncio.Task[EffectiveSessionBudgetSnapshot] | None = None
        self._coupled_budget_dirty = False
        self._coupled_watcher_active = False

    # ------------------------------------------------------------------
    # Read-only state accessors
    # ------------------------------------------------------------------

    @property
    def latest_coupled_snapshot(self) -> EffectiveSessionBudgetSnapshot | None:
        """Return the most recent monotonically merged coupled-session budget snapshot."""
        return self._latest_coupled_snapshot

    @property
    def coupled_watcher_active(self) -> bool:
        """Return `True` while the background stop-watcher drives off-loop coupled budget polls."""
        return self._coupled_watcher_active

    def mark_coupled_dirty(self) -> None:
        """Request an immediate off-loop coupled-session budget refresh on the next watcher tick."""
        self._coupled_budget_dirty = True

    # ------------------------------------------------------------------
    # Background watcher lifecycle (`watch_stop_requests`)
    # ------------------------------------------------------------------

    def begin_watcher(self) -> None:
        """Mark off-loop coupled-session budget polling active inside `watch_stop_requests`."""
        self._coupled_watcher_active = True

    def step_background_poll(self, now_mono: float, last_poll_mono: float) -> float:
        """Advance singleflight off-loop coupled budget polling and return updated `last_poll_mono`.

        Called by `pool_lifecycle.watch_stop_requests` on every active tick. Consumes completed
        background snapshots through `workflow.on_coupled_budget_snapshot` and
        `workflow.poll_pause_at_cost_limit` without blocking the event loop, then launches the next
        singleflight `asyncio.to_thread` poll when dirty or due.
        """
        wf = self._workflow
        if self._coupled_budget_task is not None and self._coupled_budget_task.done():
            finished_task = self._coupled_budget_task
            self._coupled_budget_task = None
            try:
                eff = finished_task.result()
            except asyncio.CancelledError:
                eff = None
            except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
                logger.warning("Background coupled-session budget check skipped: {}", error)
                eff = None
            if eff is not None and not wf.shutting_down:
                wf.on_coupled_budget_snapshot(eff)
                wf.poll_pause_at_cost_limit(coupled_snapshot=eff)
        elif wf.pause_at_cost_usd is not None:
            wf.poll_pause_at_cost_limit(coupled_snapshot=self._latest_coupled_snapshot)

        if (
            not wf.shutting_down
            and not wf.subworkflow_reparse_task
            and wf.task.recorded_stop is None
            and self._coupled_budget_task is None
            and (
                self._coupled_budget_dirty
                or (now_mono - last_poll_mono >= wf.COUPLED_BUDGET_POLL_INTERVAL_SECONDS)
            )
        ):
            self._coupled_budget_dirty = False
            last_poll_mono = now_mono
            own_snapshot = wf.cached_usage_summary
            elapsed_snapshot = wf.task.elapsed_seconds
            self._coupled_budget_task = asyncio.create_task(
                asyncio.to_thread(
                    resolve_effective_session_budget_and_usage,
                    wf.session_directory,
                    own_usage=own_snapshot,
                    active_seconds=elapsed_snapshot,
                ),
                name="coupled-budget-poll",
            )
        return last_poll_mono

    async def cancel_background_poll(self) -> None:
        """Deactivate watcher mode and cancel/drain any in-flight coupled budget poll task."""
        self._coupled_watcher_active = False
        pending_task = self._coupled_budget_task
        self._coupled_budget_task = None
        if pending_task is not None and not pending_task.done():
            pending_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await pending_task

    # ------------------------------------------------------------------
    # Usage enforcement and coupled snapshot projection
    # ------------------------------------------------------------------

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce cumulative whole-task, coupled outer+inner, spend-pause, and per-harness caps.

        Called by `TaskPoolWorkflow.on_usage_updated` whenever usage telemetry advances. During
        `subworkflow_reparse_task`, syncs usage passively without tripping stop conditions; once
        active, projects coupled snapshots monotonically in memory when the watcher is active and
        dispatches per-harness failover tasks when individual harness budgets exhaust.
        """
        wf = self._workflow
        if wf.shutting_down:
            return
        if wf.subworkflow_reparse_task:
            wf.task.sync_usage(
                total_tokens=summary.total.total_tokens,
                cost_usd=summary.total.cost_usd,
                by_harness=summary.by_harness,
                priced_tokens=summary.total.priced_tokens,
                unpriced_tokens=summary.total.unpriced_tokens,
            )
            return
        wf.task.record_usage(
            total_tokens=summary.total.total_tokens,
            cost_usd=summary.total.cost_usd,
            by_harness=summary.by_harness,
            priced_tokens=summary.total.priced_tokens,
            unpriced_tokens=summary.total.unpriced_tokens,
        )
        if self._coupled_watcher_active and wf.active_event.is_set():
            self._coupled_budget_dirty = True
            eff = self._latest_coupled_snapshot
            if eff is not None and eff.is_coupled:
                projected_eff = self.merge_coupled_snapshot_monotonically(
                    eff,
                    own_override=summary,
                )
                eff = wf.on_coupled_budget_snapshot(projected_eff)
        else:
            eff = self.check_coupled_budget_limit(own_usage=summary)
        effective_cost = (
            max(wf.task.used_cost_usd, eff.combined_usage.total.cost_usd)
            if eff is not None and eff.is_coupled
            else max(wf.task.used_cost_usd, summary.total.cost_usd)
        )
        if wf.task.should_stop or self.check_pause_at_cost_limit(
            effective_cost,
            coupled_snapshot=eff,
        ):
            return
        for hk, reason in wf.task.exhausted_harness_budgets().items():
            if hk not in wf.agent_scheduler.exhausted_harnesses:
                wf.subflow_tasks.create_task(wf.handle_harness_budget_exhausted(hk, reason))

    def merge_coupled_snapshot_monotonically(
        self,
        eff: EffectiveSessionBudgetSnapshot,
        *,
        own_override: SessionUsageSummary | None = None,
    ) -> EffectiveSessionBudgetSnapshot:
        """Keep coupled spend, token, and elapsed watermarks monotonic against newer in-memory usage."""
        if not eff.is_coupled:
            return eff
        wf = self._workflow
        live_own = own_override if own_override is not None else wf.cached_usage_summary
        own_delta_cost = 0.0
        own_delta_tokens = 0
        merged_own = eff.own_usage
        if live_own is not None:
            own_delta_cost = max(0.0, live_own.total.cost_usd - eff.own_usage.total.cost_usd)
            own_delta_tokens = max(
                0, live_own.total.total_tokens - eff.own_usage.total.total_tokens
            )
            if (
                live_own.total.cost_usd >= eff.own_usage.total.cost_usd
                and live_own.total.total_tokens >= eff.own_usage.total.total_tokens
            ):
                merged_own = live_own

        prior = self._latest_coupled_snapshot
        same_scope_prior = (
            prior
            if (
                prior is not None
                and prior.is_coupled
                and prior.authoritative_session_directory == eff.authoritative_session_directory
            )
            else None
        )
        merged_cost = max(
            eff.combined_usage.total.cost_usd + own_delta_cost,
            same_scope_prior.combined_usage.total.cost_usd if same_scope_prior is not None else 0.0,
        )
        merged_tokens = max(
            eff.combined_usage.total.total_tokens + own_delta_tokens,
            same_scope_prior.combined_usage.total.total_tokens
            if same_scope_prior is not None
            else 0,
        )
        extra_tokens = max(0, merged_tokens - eff.combined_usage.total.total_tokens)
        merged_elapsed = max(
            eff.effective_elapsed_seconds,
            wf.task.elapsed_seconds,
            same_scope_prior.effective_elapsed_seconds if same_scope_prior is not None else 0.0,
        )
        if (
            merged_own is eff.own_usage
            and merged_cost == eff.combined_usage.total.cost_usd
            and extra_tokens == 0
            and merged_elapsed == eff.effective_elapsed_seconds
        ):
            return eff
        merged_combined = (
            replace(
                eff.combined_usage,
                total=replace(
                    eff.combined_usage.total,
                    cost_usd=merged_cost,
                    input_tokens=eff.combined_usage.total.input_tokens + extra_tokens,
                ),
            )
            if (merged_cost != eff.combined_usage.total.cost_usd or extra_tokens > 0)
            else eff.combined_usage
        )
        return EffectiveSessionBudgetSnapshot(
            session_directory=eff.session_directory,
            authoritative_session_directory=eff.authoritative_session_directory,
            is_coupled=eff.is_coupled,
            is_outer_session=eff.is_outer_session,
            budgets=eff.budgets,
            own_usage=merged_own,
            combined_usage=merged_combined,
            effective_elapsed_seconds=merged_elapsed,
            outer_session_directory=eff.outer_session_directory,
            managed_inner_directories=eff.managed_inner_directories,
        )

    def apply_coupled_snapshot(
        self,
        eff: EffectiveSessionBudgetSnapshot | None,
    ) -> EffectiveSessionBudgetSnapshot | None:
        """Apply a pre-computed `EffectiveSessionBudgetSnapshot` in memory without disk I/O."""
        wf = self._workflow
        if eff is not None:
            eff = self.merge_coupled_snapshot_monotonically(eff)
            self._latest_coupled_snapshot = eff
        if (
            eff is None
            or not eff.is_coupled
            or wf.shutting_down
            or wf.subworkflow_reparse_task
            or wf.task.recorded_stop is not None
        ):
            return eff
        budgets = eff.budgets
        combined = eff.combined_usage
        rev = wf.task.current_task
        rev_num = rev.revision_number if rev is not None else 1
        if budgets.cost_budget is not None and combined.total.cost_usd >= budgets.cost_budget:
            wf.task.record_stop(
                TaskStop(
                    cause="budget",
                    reason=(
                        f"Combined outer+inner cost budget reached "
                        f"({format_usd(combined.total.cost_usd)} / {format_usd(budgets.cost_budget)})."
                    ),
                    revision_number=rev_num,
                )
            )
        elif (
            budgets.token_budget is not None and combined.total.total_tokens >= budgets.token_budget
        ):
            wf.task.record_stop(
                TaskStop(
                    cause="budget",
                    reason=(
                        f"Combined outer+inner token budget reached "
                        f"({format_token_count(combined.total.total_tokens)} / {format_token_count(budgets.token_budget)})."
                    ),
                    revision_number=rev_num,
                )
            )
        elif (
            budgets.time_budget is not None and eff.effective_elapsed_seconds >= budgets.time_budget
        ):
            wf.task.record_stop(
                TaskStop(
                    cause="deadline",
                    reason=(
                        f"Combined outer+inner time budget reached "
                        f"({eff.effective_elapsed_seconds:.0f}s / {budgets.time_budget:.0f}s)."
                    ),
                    revision_number=rev_num,
                )
            )
        return eff

    def check_coupled_budget_limit(
        self,
        own_usage: SessionUsageSummary | None = None,
    ) -> EffectiveSessionBudgetSnapshot | None:
        """Enforce the authoritative outer `TaskRevision` budget across coupled outer+inner RSI processes."""
        wf = self._workflow
        if wf.shutting_down or wf.subworkflow_reparse_task or wf.task.recorded_stop is not None:
            return None
        eff = resolve_effective_session_budget_and_usage(
            wf.session_directory,
            own_usage=own_usage if own_usage is not None else wf.cached_usage_summary,
            active_seconds=wf.task.elapsed_seconds,
        )
        return wf.on_coupled_budget_snapshot(eff)

    # ------------------------------------------------------------------
    # One-shot `runtime/operator_pause.json` (`pause_at_cost_usd`) control
    # ------------------------------------------------------------------

    def sync_external_pause_at_cost(self, *, force: bool = False) -> None:
        """Reload `pause_at_cost_usd` when `runtime/operator_pause.json` is updated by TUI or SSH."""
        wf = self._workflow
        if wf.shutting_down or wf.storage_abandoned:
            return
        sig = self._stat_operator_pause_file()
        if not force and sig == self._operator_pause_file_sig:
            return
        self._operator_pause_file_sig = sig
        if sig is None:
            wf.pause_at_cost_usd = None
            return
        wf.pause_at_cost_usd = read_operator_pause_state(wf.session_directory).pause_at_cost_usd

    def consume_operator_pause_on_activation(self, *, preserve_pause_at_cost: bool) -> None:
        """Reconcile `runtime/operator_pause.json` when transitioning from standby into `RUNNING`."""
        wf = self._workflow
        if wf.storage_abandoned:
            wf.pause_at_cost_usd = None
            return
        disk_state = read_operator_pause_state(wf.session_directory)
        next_target = (
            disk_state.pause_at_cost_usd
            if (preserve_pause_at_cost or disk_state.armed_for_next_resume)
            else None
        )
        write_operator_pause_state(
            wf.session_directory,
            pause_at_cost_usd=next_target,
            armed_for_next_resume=False,
            triggered_pause=None,
        )
        wf.pause_at_cost_usd = next_target
        self._operator_pause_file_sig = self._stat_operator_pause_file()

    def check_pause_at_cost_limit(
        self,
        current_cost_usd: float,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> bool:
        """Trigger a clean lossless review pause once `current_cost_usd` reaches the active watermark."""
        wf = self._workflow
        target, from_outer = self._resolve_effective_pause_target(coupled_snapshot)
        if (
            target is None
            or wf.shutting_down
            or wf.standby
            or wf.run_settlement.is_latched
            or current_cost_usd < target
        ):
            return False
        if from_outer:
            self._live_outer_pause_latch = None
        self._trigger_spend_checkpoint_pause(current_cost_usd, target)
        return True

    def poll_pause_at_cost_limit(
        self,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> None:
        """Re-evaluate local or authoritative outer `pause_at_cost_usd` against effective spend."""
        wf = self._workflow
        if wf.shutting_down or wf.standby or wf.run_settlement.is_latched:
            return
        eff = coupled_snapshot
        if eff is None:
            if self._coupled_watcher_active and wf.active_event.is_set():
                eff = self._latest_coupled_snapshot
            else:
                eff = resolve_effective_session_budget_and_usage(
                    wf.session_directory,
                    own_usage=wf.cached_usage_summary,
                    active_seconds=wf.task.elapsed_seconds,
                )
        target, _ = self._resolve_effective_pause_target(eff)
        if target is None:
            return
        if eff is not None and eff.is_coupled:
            effective_cost = max(wf.task.used_cost_usd, eff.combined_usage.total.cost_usd)
        else:
            cached_cost = (
                wf.cached_usage_summary.total.cost_usd
                if wf.cached_usage_summary is not None
                else 0.0
            )
            effective_cost = max(wf.task.used_cost_usd, cached_cost)
        self.check_pause_at_cost_limit(effective_cost, coupled_snapshot=eff)

    # ------------------------------------------------------------------
    # Private operator-pause statting, outer mirroring, and pause latch
    # ------------------------------------------------------------------

    def _stat_operator_pause_file(
        self,
        session_directory: Path | None = None,
    ) -> tuple[int, int, int] | None:
        """Return `(mtime_ns, size, inode)` for `runtime/operator_pause.json`, or `None` if absent."""
        target_dir = (
            self._workflow.session_directory if session_directory is None else session_directory
        )
        try:
            st = operator_pause_record_path(target_dir).stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def _read_coupled_outer_pause_at_cost(
        self,
        outer_session_dir: Path | None,
    ) -> float | None:
        """Read the authoritative outer session's active `pause_at_cost_usd` watermark safely.

        Only mirrors the outer watermark while the outer session is actively `RUNNING` (and not
        parked with `armed_for_next_resume=True`), or when this inner process already observed that
        exact `(outer_dir, rev)` watermark while the outer session was `RUNNING` before an abrupt
        mid-run outer crash (`INTERRUPTED`). Standalone `forersi resume --session <inner>` while
        the outer session is stopped/standby never inherits a stale unconsumed outer watermark.
        """
        if outer_session_dir is None:
            return None
        resolved_outer = outer_session_dir.resolve()
        sig = self._stat_operator_pause_file(resolved_outer)
        cached_dir, cached_sig, cached_entry = self._outer_operator_pause_cache
        if cached_dir == resolved_outer and cached_sig == sig:
            entry = cached_entry
        else:
            if sig is None:
                entry = None
            else:
                state = read_operator_pause_state(resolved_outer)
                entry = (
                    (state.rev, state.pause_at_cost_usd)
                    if state.pause_at_cost_usd is not None and not state.armed_for_next_resume
                    else None
                )
            self._outer_operator_pause_cache = (resolved_outer, sig, entry)
        if entry is None:
            if (
                self._live_outer_pause_latch is not None
                and self._live_outer_pause_latch[0] == resolved_outer
            ):
                self._live_outer_pause_latch = None
            return None

        outer_rev, outer_target = entry
        observed_state = WorkflowState.UNKNOWN
        with suppress(OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            rec = read_workflow_session(resolved_outer)
            if isinstance(rec, Mapping):
                observed_state = WorkflowState(str(rec.get("state") or WorkflowState.UNKNOWN.value))
        if observed_state == WorkflowState.RUNNING:
            self._live_outer_pause_latch = (resolved_outer, outer_rev, outer_target)
            return outer_target
        if observed_state == WorkflowState.INTERRUPTED and self._live_outer_pause_latch == (
            resolved_outer,
            outer_rev,
            outer_target,
        ):
            return outer_target
        return None

    def _resolve_effective_pause_target(
        self,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> tuple[float | None, bool]:
        """Return `(pause_target_usd, from_outer_watermark)` picking the tighter active ceiling."""
        local_target = self._workflow.pause_at_cost_usd
        outer_target: float | None = None
        if (
            coupled_snapshot is not None
            and coupled_snapshot.is_coupled
            and not coupled_snapshot.is_outer_session
            and coupled_snapshot.outer_session_directory is not None
        ):
            outer_target = self._read_coupled_outer_pause_at_cost(
                coupled_snapshot.outer_session_directory
            )
        if local_target is not None and outer_target is not None:
            if outer_target < local_target:
                return outer_target, True
            return local_target, False
        if outer_target is not None:
            return outer_target, True
        if local_target is not None:
            return local_target, False
        return None, False

    def _trigger_spend_checkpoint_pause(
        self,
        current_cost_usd: float,
        target_cost_usd: float,
    ) -> None:
        """Consume `pause_at_cost_usd`, record operator-only details, and pause cleanly without `TaskStop`."""
        wf = self._workflow
        wf.pause_at_cost_usd = None
        if not wf.storage_abandoned:
            write_operator_pause_state(
                wf.session_directory,
                pause_at_cost_usd=None,
                armed_for_next_resume=False,
                triggered_pause=(current_cost_usd, target_cost_usd),
            )
            self._operator_pause_file_sig = self._stat_operator_pause_file()
        wf.enter_operator_pause("Paused by user request.")
