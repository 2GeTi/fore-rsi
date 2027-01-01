# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lean resident attachment mounting `SidecarKnowledgeLiveWorkflow` onto parent sessions.

Wakeup lifecycle (zero idle polling, zero online Checker loop):
    1. `#0` baseline settles --> async opening pioneer turn (`opening_pioneer_done=True`).
    2. Afterward, sleep at 0 CPU / 0 tokens until either a direct teammate/`Watchdog`/`Coordinator`
       message arrives OR new settled nodes exist and the gentle periodic interval has elapsed.
    3. Unified 2-compaction 55% lossless rotation via `rotate_lead_if_needed`.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_state import (
    knowledge_curation_requests_path,
    pop_knowledge_curation_request,
)
from forersi.workflow_runtimes.knowledge.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.subworkflows import (
    await_attached_subworkflow_startup,
    is_attached_parent_stopping,
    publish_attached_sidecar_submission,
    stop_and_reclaim_attached_sidecar,
    stop_attached_subworkflow_task,
    subworkflows_directory,
)

from ..agents import KnowledgeAgent
from .workflow import (
    DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS,
    DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS,
    SidecarKnowledgeLiveWorkflow,
    evaluate_live_wake,
    has_settled_baseline,
    normalize_focus_note,
    resolve_last_positive_settled_count,
    resolve_live_pacing_params,
    resolve_live_wake_reason,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME",
    "CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS",
    "AttachedKnowledgeLiveSidecar",
    "build_knowledge_live_sidecar_submission",
]

ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME = "sidecar-knowledge-live"
CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS = 300.0


class AttachedKnowledgeLiveSidecar:
    """Drive `<session>/subworkflows/sidecar-knowledge-live/` via one zero-idle-spin coroutine."""

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        *,
        interval_seconds: float = DEFAULT_LIVE_KNOWLEDGE_INTERVAL_SECONDS,
    ) -> None:
        self.parent = parent
        self.interval_seconds = max(60.0, float(interval_seconds))
        self.wake_event = asyncio.Event()
        self.flush_event = asyncio.Event()
        self._start_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._curation_lock = asyncio.Lock()
        self.subworkflow: SidecarKnowledgeLiveWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self._synced_revision_number = 0
        self._synced_role_allocations: tuple[AgentAllocation, ...] = ()
        self._synced_prompts_dirs: tuple[Path, ...] = ()
        self._pending_focuses: list[str] = []
        self._pending_watchdog_notes: list[tuple[str, bool, str]] = []
        self._periodic_wait_interval_seconds: float | None = None
        self.closing = False
        self._closing_event = asyncio.Event()

    def is_enabled(self) -> bool:
        """Return `True` when `Knowledge` sidecar is active or enabled on the parent task revision."""
        if self.closing or self._closing_event.is_set():
            return False
        rev = self.parent.task.current_task
        if rev is None:
            return True
        return build_knowledge_live_sidecar_submission(self.parent, rev) is not None

    async def enqueue_watchdog_note(
        self,
        message: str,
        *,
        urgent: bool = False,
        sender: str = "watchdogs/watchdog-1",
    ) -> bool:
        """Deliver a Watchdog note immediately if running, or buffer until `sidecar-knowledge-live` starts."""
        cleaned = message.strip()
        if not cleaned:
            return False
        sub_wf = self.subworkflow
        note_reason = "watchdog_guidance" if sender.startswith("watchdogs/") else "team_message"
        if sub_wf is not None and not sub_wf.shutting_down:
            await sub_wf.wake_lead_member(
                note_reason,
                cleaned,
                steer=urgent,
                sender=sender,
            )
            self.wake_event.set()
            return True
        for idx, (existing_msg, existing_urgent, existing_sender) in enumerate(
            self._pending_watchdog_notes
        ):
            if existing_msg == cleaned and existing_sender == sender:
                if urgent and not existing_urgent:
                    self._pending_watchdog_notes[idx] = (cleaned, True, sender)
                self.wake_event.set()
                return True
        self._pending_watchdog_notes.append((cleaned, urgent, sender))
        self.wake_event.set()
        return True

    async def _flush_pending_watchdog_notes(self, sub_wf: SidecarKnowledgeLiveWorkflow) -> None:
        if not self._pending_watchdog_notes:
            return
        queued = list(self._pending_watchdog_notes)
        self._pending_watchdog_notes.clear()
        for msg, urgent, sender in queued:
            note_reason = "watchdog_guidance" if sender.startswith("watchdogs/") else "team_message"
            await sub_wf.wake_lead_member(note_reason, msg, steer=urgent, sender=sender)

    def _is_stopping(self, *, allow_natural_completion: bool = False) -> bool:
        return (
            self.closing
            or self._closing_event.is_set()
            or is_attached_parent_stopping(
                self.parent,
                allow_natural_completion=allow_natural_completion,
            )
        )

    def notify_progress(self) -> None:
        """Wake the background coroutine when `#0` settles, a node settles, or a message arrives."""
        self.wake_event.set()

    def request_flush(self, *, scout_focus: str | None = None) -> None:
        """Request an immediate `knowledge-1` pass with an optional colleague/Watchdog focus note."""
        if (cleaned := normalize_focus_note(scout_focus)) and cleaned not in self._pending_focuses:
            self._pending_focuses.append(cleaned)
        self.flush_event.set()
        self.wake_event.set()

    def request_scout(self, focus: str) -> None:
        """Queue a targeted blind-spot research focus for `knowledge-1` and wake immediately."""
        if cleaned := normalize_focus_note(focus):
            if cleaned not in self._pending_focuses:
                self._pending_focuses.append(cleaned)
            self.wake_event.set()

    async def run(self) -> None:
        """Single background `while` loop sleeping at 0 CPU unless new settled nodes await the gentle timer."""
        self.wake_event.set()
        consecutive_errors = 0
        while not self._is_stopping():
            wait_timeout: float | None = None
            if (
                self._periodic_wait_interval_seconds is not None
                and self.subworkflow is not None
                and self.subworkflow.checkpoint.last_turn_epoch > 0.0
            ):
                elapsed = max(0.0, time.time() - self.subworkflow.checkpoint.last_turn_epoch)
                wait_timeout = min(
                    self._periodic_wait_interval_seconds,
                    max(1.0, self._periodic_wait_interval_seconds - elapsed),
                )

            waiter = self.parent.wait_for_first_signal(
                self.wake_event.wait(),
                self.parent.stop_requested.wait(),
                self.parent.task.wait_for_stop(),
                self._closing_event.wait(),
            )
            if wait_timeout is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(waiter, timeout=wait_timeout)
            else:
                await waiter

            self.wake_event.clear()
            explicit = self.flush_event.is_set()
            self.flush_event.clear()
            try:
                await self.maybe_curate(explicit_flush=explicit)
                consecutive_errors = 0
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling() == 0 and self._is_stopping():
                    return
                raise
            except Exception:
                consecutive_errors += 1
                backoff = (
                    600.0
                    if consecutive_errors > 5
                    else min(300.0, 15.0 * (2 ** (consecutive_errors - 1)))
                )
                logger.opt(exception=True).warning(
                    "Background `sidecar-knowledge-live` pass failed on {} "
                    "(streak={}, cooling down {:.0f}s)",
                    self.parent.session_directory,
                    consecutive_errors,
                    backoff,
                )
                if self._is_stopping():
                    return
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.parent.wait_for_first_signal(
                            self.parent.stop_requested.wait(),
                            self.parent.task.wait_for_stop(),
                            self._closing_event.wait(),
                        ),
                        timeout=backoff,
                    )
                if not self._is_stopping():
                    if explicit:
                        self.flush_event.set()
                    self.wake_event.set()

    def _parent_blocked_by_budget_quota_or_stop(self) -> bool:
        if (
            self._is_stopping(allow_natural_completion=True)
            or self.parent.operator_pause_reason is not None
            or self.parent.stop_reason is not None
        ):
            return True
        recorded = self.parent.task.recorded_stop
        if recorded is not None and recorded.cause != "condition":
            return True
        rev = self.parent.task.current_task
        return rev is None or _remaining_parent_budgets(self.parent, rev) is None

    async def flush_tail_before_closeout(
        self,
        *,
        timeout_seconds: float = CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS,
    ) -> bool:
        """Run one bounded final pass on normal session completion if new nodes settled since last turn."""
        if self._parent_blocked_by_budget_quota_or_stop():
            return False
        self.flush_event.clear()
        rev = self.parent.task.current_task
        rem_budgets = _remaining_parent_budgets(self.parent, rev) if rev is not None else None
        if rem_budgets is None:
            return False
        rem_time = rem_budgets[0]
        bounded_timeout = (
            min(timeout_seconds, max(5.0, rem_time)) if rem_time is not None else timeout_seconds
        )
        curate_task = asyncio.create_task(
            self.maybe_curate(explicit_flush=True, allow_proactive_scouting=False)
        )
        stop_wait = asyncio.create_task(self.parent.stop_requested.wait())
        try:
            done, _ = await asyncio.wait(
                {curate_task, stop_wait},
                timeout=bounded_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if curate_task in done:
                if curate_task.cancelled():
                    current = asyncio.current_task()
                    if current is not None and current.cancelling() > 0:
                        raise asyncio.CancelledError()
                    return False
                return curate_task.result()
            curate_task.cancel()
            await asyncio.gather(curate_task, return_exceptions=True)
            return False
        except asyncio.CancelledError:
            curate_task.cancel()
            await asyncio.gather(curate_task, return_exceptions=True)
            current = asyncio.current_task()
            if current is not None and current.cancelling() == 0 and self._is_stopping():
                return False
            raise
        except Exception:
            logger.opt(exception=True).warning(
                "Closeout tail knowledge flush failed on {}",
                self.parent.session_directory,
            )
            return False
        finally:
            if not stop_wait.done():
                stop_wait.cancel()
                await asyncio.gather(stop_wait, return_exceptions=True)

    async def maybe_curate(
        self,
        *,
        explicit_flush: bool = False,
        allow_proactive_scouting: bool = True,
    ) -> bool:
        """Start `sidecar-knowledge-live` at 0 tokens and run a turn on `#0` ready, message, or gentle timer."""
        async with self._curation_lock:
            if self._parent_blocked_by_budget_quota_or_stop():
                self._periodic_wait_interval_seconds = None
                return False
            revision = self.parent.task.current_task
            if revision is None:
                self._periodic_wait_interval_seconds = None
                return False

            if (
                allow_proactive_scouting
                and knowledge_curation_requests_path(self.parent.session_directory).is_file()
            ):
                ext_req = pop_knowledge_curation_request(self.parent.session_directory)
                if ext_req is not None:
                    if ext_req.flush_unsettled_batch:
                        explicit_flush = True
                    for foc in ext_req.scout_focuses:
                        if foc not in self._pending_focuses:
                            self._pending_focuses.append(foc)

            if build_knowledge_live_sidecar_submission(self.parent, revision) is None:
                self._periodic_wait_interval_seconds = None
                if self.subworkflow is not None or self.runner_task is not None:
                    await self.sync_with_parent(revision)
                    await self._stop_and_reclaim_if_disabled(
                        reason="Knowledge role disabled on parent session"
                    )
                return False

            sub_wf = await self._ensure_started(
                allow_natural_completion=not allow_proactive_scouting
            )
            if sub_wf is None:
                return False

            if allow_proactive_scouting and self._pending_focuses:
                queued_now = list(self._pending_focuses)
                self._pending_focuses.clear()
                for focus in queued_now:
                    sub_wf.enqueue_focus(focus)

            await self.sync_with_parent(revision)
            if not sub_wf.agent_scheduler.has_healthy_role_quota(KnowledgeAgent):
                self._periodic_wait_interval_seconds = None
                return False

            items = await asyncio.to_thread(self.parent.exploration_pool.list)
            baseline_positive, migrated = resolve_last_positive_settled_count(
                sub_wf.checkpoint,
                items,
            )
            if migrated:
                sub_wf.save_checkpoint()

            policy_fn = getattr(self.parent, "effective_exploration_policy", None)
            policy = policy_fn() if callable(policy_fn) else None
            raw_kb_interval = (
                getattr(policy, "knowledge_curation_interval", None) if policy is not None else None
            )
            kb_interval: int | None = (
                max(0, int(raw_kb_interval))
                if isinstance(raw_kb_interval, int) and not isinstance(raw_kb_interval, bool)
                else None
            )
            periodic_enabled = kb_interval is None or kb_interval > 0
            explorer_slots_fn = getattr(self.parent, "authorized_explorer_slots", None)
            explorer_slots = int(explorer_slots_fn()) if callable(explorer_slots_fn) else 1
            eff_interval, eff_retired_cooldown, eff_proactive = await asyncio.to_thread(
                resolve_live_pacing_params,
                self.parent.session_directory,
                items=items,
                base_interval_seconds=self.interval_seconds,
                time_budget_seconds=revision.task_submission.constraints.time_budget,
                elapsed_seconds=self.parent.task.elapsed_seconds,
                explorer_slots=explorer_slots,
                allow_proactive_scouting=allow_proactive_scouting,
            )
            baseline_settled = has_settled_baseline(items)
            wake_eval = evaluate_live_wake(
                items,
                last_seen_settled_count=sub_wf.checkpoint.last_seen_settled_count,
                last_positive_settled_count=baseline_positive,
                last_turn_epoch=sub_wf.checkpoint.last_turn_epoch,
                opening_pioneer_done=sub_wf.checkpoint.opening_pioneer_done,
                interval_seconds=eff_interval,
                retired_cooldown_seconds=eff_retired_cooldown,
                kb_interval=kb_interval,
                require_interval_for_positive_when_unbounded=True,
                allow_proactive_scouting=eff_proactive,
                seen_disproved_node_ids=sub_wf.checkpoint.seen_disproved_node_ids,
            )
            has_new_settled = wake_eval.settled_delta > 0
            msg_debounce = (
                min(DEFAULT_TEAM_MESSAGE_DEBOUNCE_SECONDS, eff_interval)
                if allow_proactive_scouting
                else 0.0
            )
            has_message, msg_wait_interval = sub_wf.classify_pending_live_messages(
                debounce_seconds=msg_debounce,
            )
            opening_due = (
                periodic_enabled
                and allow_proactive_scouting
                and not sub_wf.checkpoint.opening_pioneer_done
                and baseline_settled
            )
            periodic_due = wake_eval.periodic_due
            resumed_draft_due = sub_wf.has_unfinished_draft()
            closeout_due = not allow_proactive_scouting and explicit_flush and has_new_settled

            if not (
                has_message
                or explicit_flush
                or resumed_draft_due
                or wake_eval.disproof_due
                or opening_due
                or periodic_due
                or closeout_due
            ):
                # Arm timer when waiting for time alone will satisfy periodic curation or debounced chat.
                candidates = [
                    w for w in (wake_eval.wait_interval_seconds, msg_wait_interval) if w is not None
                ]
                self._periodic_wait_interval_seconds = min(candidates) if candidates else None
                return False
            if (
                not allow_proactive_scouting
                and not closeout_due
                and not has_message
                and not resumed_draft_due
                and not wake_eval.disproof_due
            ):
                self._periodic_wait_interval_seconds = None
                return False

            self._periodic_wait_interval_seconds = None
            wake_reason = resolve_live_wake_reason(
                has_message=has_message,
                resumed_draft_due=resumed_draft_due,
                disproof_due=wake_eval.disproof_due,
                opening_due=opening_due,
                closeout_due=closeout_due,
                explicit_flush=explicit_flush,
                is_stagnation_scouting_turn=wake_eval.is_stagnation_scouting_turn,
            )
            parent_ckpt = getattr(self.parent, "checkpoint", None)
            parent_net = (getattr(parent_ckpt, "network_reachability", "") or "").strip()
            net_state = parent_net or await asyncio.to_thread(probe_network_reachability)

            outcome = await sub_wf.curate_live_turn(
                sub_wf.active_workspace_id,
                wake_reason=wake_reason,
                focuses=tuple(sub_wf.checkpoint.pending_focuses),
                settled_count=wake_eval.settled_count,
                positive_settled_count=wake_eval.positive_settled_count,
                is_stagnation_scouting_turn=wake_eval.is_stagnation_scouting_turn,
                network_reachability=net_state,
                baseline_settled=baseline_settled,
                disproved_node_ids=wake_eval.pending_disproved_node_ids,
            )
            # Re-wake immediately on urgent Watchdog/Coordinator steers, or arm debounce for routine chat.
            post_msg_ready, post_msg_wait = sub_wf.classify_pending_live_messages(
                debounce_seconds=msg_debounce,
            )
            if post_msg_ready:
                self.wake_event.set()
            elif post_msg_wait is not None:
                self._periodic_wait_interval_seconds = post_msg_wait
            return outcome.published

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Resolve active parent or live `runtime/active_workflow.json` overlay prompt roots."""
        active_hook = getattr(self.parent, "active_prompts_dirs", None)
        raw = active_hook() if callable(active_hook) else self.parent.prompts_dirs
        return tuple(Path(p).resolve() for p in raw)

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize latest parent `TaskRevision`, `Knowledge` quota, exhaustion, and prompts."""
        async with self._sync_lock:
            sub_wf = self.subworkflow
            if sub_wf is None or sub_wf.shutting_down or self.closing:
                return
            active_rev = revision or self.parent.task.current_task
            if active_rev is not None:
                prompts_dirs = self.resolve_parent_prompts()
                if prompts_dirs != self._synced_prompts_dirs:
                    sub_wf.parent_prompts_dirs = prompts_dirs
                    self._synced_prompts_dirs = prompts_dirs
                new_sub = build_knowledge_live_sidecar_submission(
                    self.parent,
                    active_rev,
                    allow_zero_quota=True,
                )
                if new_sub is not None:
                    next_allocs = tuple(new_sub.agent_team.roles.get(KnowledgeAgent.role_name, ()))
                    if (
                        active_rev.revision_number != self._synced_revision_number
                        or next_allocs != self._synced_role_allocations
                    ):
                        await publish_attached_sidecar_submission(
                            self.parent,
                            sub_wf,
                            new_submission=new_sub,
                            constraints=active_rev.task_submission.constraints,
                            zero_preserve_role=KnowledgeAgent.role_name,
                        )
                        self._synced_revision_number = active_rev.revision_number
                        self._synced_role_allocations = next_allocs
                        await sub_wf.retire_over_quota_workgroup_seats(
                            sub_wf.lead_workgroup_name,
                            KnowledgeAgent,
                        )
            await sub_wf.agent_scheduler.sync_exhaustion_from(self.parent.agent_scheduler)
            sub_wf.publish_agent_states()
            await sync_workflow_sidebar_panes(sub_wf)

    async def close(self, *, completed: bool = False) -> None:
        """Stop the resident `SidecarKnowledgeLiveWorkflow` cleanly when parent exits."""
        self.closing = True
        self._closing_event.set()
        self.wake_event.set()
        try:
            await stop_attached_subworkflow_task(
                self.subworkflow,
                self.runner_task,
                reason="Parent session closing",
                completed=completed,
            )
        finally:
            self.runner_task = None
            self.subworkflow = None

    async def _stop_and_reclaim_if_disabled(self, *, reason: str) -> None:
        async with self._start_lock:
            await stop_and_reclaim_attached_sidecar(
                parent=self.parent,
                subworkflow=self.subworkflow,
                runner_task=self.runner_task,
                subworkflow_name=ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME,
                reason=reason,
            )
            self.runner_task = None
            self.subworkflow = None
            self._synced_revision_number = 0
            self._synced_role_allocations = ()
            self._synced_prompts_dirs = ()

    async def _ensure_started(
        self,
        *,
        allow_natural_completion: bool = False,
    ) -> SidecarKnowledgeLiveWorkflow | None:
        async with self._start_lock:
            revision = self.parent.task.current_task
            if revision is None or self._is_stopping(
                allow_natural_completion=allow_natural_completion
            ):
                return None
            if (
                self.subworkflow is not None
                and self.runner_task is not None
                and not self.runner_task.done()
                and not self.subworkflow.shutting_down
            ):
                await self._flush_pending_watchdog_notes(self.subworkflow)
                return self.subworkflow

            submission = build_knowledge_live_sidecar_submission(self.parent, revision)
            if submission is None:
                return None
            prompts_dirs = self.resolve_parent_prompts()
            ready_event = asyncio.Event()

            def configure(sub_base: BaseWorkflow) -> None:
                assert isinstance(sub_base, SidecarKnowledgeLiveWorkflow)
                sub_base.attached_parent = self.parent
                sub_base.attached_ready = ready_event
                sub_base.cached_standby_targets = self.parent.cached_standby_targets
                sub_base.parent_prompts_dirs = prompts_dirs
                sub_base.on_session_knowledge_refreshed()
                sub_base.on_operator_interrupt = self.notify_progress
                self.subworkflow = sub_base

            existing_record = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            runner_task = asyncio.create_task(
                self.parent.run_subworkflow(
                    SidecarKnowledgeLiveWorkflow,
                    task=submission,
                    name=ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME,
                    resume=True if existing_record.is_file() else None,
                    configure_workflow=configure,
                )
            )
            self.runner_task = runner_task
            try:
                started_subworkflow = await await_attached_subworkflow_startup(
                    sidecar_name=ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME,
                    parent=self.parent,
                    runner_task=runner_task,
                    ready_event=ready_event,
                    closing_event=self._closing_event,
                    subworkflow_getter=lambda: self.subworkflow,
                    allow_natural_completion=allow_natural_completion,
                )
            except asyncio.CancelledError:
                if self.runner_task is runner_task:
                    self.runner_task = None
                    self.subworkflow = None
                current = asyncio.current_task()
                if (
                    current is not None
                    and current.cancelling() == 0
                    and self._is_stopping(allow_natural_completion=allow_natural_completion)
                ):
                    return None
                raise
            except BaseException:
                if self.runner_task is runner_task:
                    self.runner_task = None
                    self.subworkflow = None
                raise

            self._synced_revision_number = revision.revision_number
            self._synced_role_allocations = tuple(
                submission.agent_team.roles.get(KnowledgeAgent.role_name, ())
            )
            self._synced_prompts_dirs = prompts_dirs
            await self._flush_pending_watchdog_notes(started_subworkflow)
            return started_subworkflow


def _remaining_parent_budgets(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> tuple[float | None, int | None, float | None] | None:
    constraints = revision.task_submission.constraints
    rem_time = (
        float(constraints.time_budget) - float(parent.task.elapsed_seconds)
        if constraints.time_budget is not None
        else None
    )
    if rem_time is not None and rem_time <= 0.0:
        return None
    rem_tokens = (
        int(constraints.token_budget) - int(parent.task.used_tokens)
        if constraints.token_budget is not None
        else None
    )
    if rem_tokens is not None and rem_tokens <= 0:
        return None
    rem_cost = (
        round(float(constraints.cost_budget) - float(parent.task.used_cost_usd), 6)
        if constraints.cost_budget is not None
        else None
    )
    if rem_cost is not None and rem_cost <= 0.0:
        return None
    return (rem_time, rem_tokens, rem_cost)


def build_knowledge_live_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
    *,
    allow_zero_quota: bool = False,
) -> TaskSubmission | None:
    """Derive a budget-neutral `TaskSubmission` for `SidecarKnowledgeLiveWorkflow` (`Knowledge` seat only)."""
    if not allow_zero_quota and _remaining_parent_budgets(parent, revision) is None:
        return None
    parent_sub = revision.task_submission
    effective_roles = parent.effective_revision_team_roles(revision)
    raw_allocs = list(effective_roles.get("Knowledge", ()))
    if raw_allocs and not any(a.quota != 0 for a in raw_allocs) and not allow_zero_quota:
        return None
    if not raw_allocs:
        donors = [
            a
            for donor_role in ("Explorer", "Supervisor", "Maintainer", "Experimenter", "Watchdog")
            for a in effective_roles.get(donor_role, ())
            if a.quota != 0
        ]
        if not donors:
            return None
        raw_allocs = [
            donors[0].model_copy(
                update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
            )
        ]

    knowledge_allocs = [
        alloc.model_copy(
            update={
                "quota": 1 if alloc.quota != 0 else 0,
                "specialty": "",
                "skills": (),
                "knowledge": (),
            }
        )
        for alloc in raw_allocs
    ]
    default_harness = canonical_harness_name(parent.default_agent_config.harness)
    seen_models = {
        (
            canonical_harness_name(a.harness) if a.harness is not None else default_harness,
            a.model,
            a.effort,
        )
        for a in knowledge_allocs
    }
    for donor_role, donor_allocs in effective_roles.items():
        if donor_role in ("Coordinator", "Knowledge"):
            continue
        for donor in donor_allocs:
            key = (
                canonical_harness_name(donor.harness)
                if donor.harness is not None
                else default_harness,
                donor.model,
                donor.effort,
            )
            if key not in seen_models:
                seen_models.add(key)
                knowledge_allocs.append(
                    donor.model_copy(
                        update={"quota": 0, "specialty": "", "skills": (), "knowledge": ()}
                    )
                )

    return parent_sub.model_copy(
        update={
            "agent_team": parent_sub.agent_team.model_copy(
                update={"roles": {KnowledgeAgent.role_name: knowledge_allocs}}
            ),
            "constraints": parent_sub.constraints.model_copy(
                update={"time_budget": None, "token_budget": None, "cost_budget": None}
            ),
        }
    )
