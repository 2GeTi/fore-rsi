# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident single-coroutine attachment mounting `SidecarKnowledgeLiveWorkflow` onto parent sessions."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.exploration_pool import resolve_item_knowledge_refs
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.exploration_pool.task_state import (
    knowledge_curation_requests_path,
    pop_knowledge_curation_request,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.roster import (
    is_kernel_inference_or_rsi_task,
    is_opus_model,
)
from forersi.workflow_runtimes.knowledge.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    read_checkpoint_json,
    resolve_session_proportional_pacing,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    summarize_full_evaluation_durations,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.runtime.subworkflows import (
    await_attached_subworkflow_startup,
    is_attached_parent_stopping,
    publish_attached_sidecar_submission,
    read_persisted_session_references,
    stop_and_reclaim_attached_sidecar,
    stop_attached_subworkflow_task,
    subworkflows_directory,
)
from forersi.workflows.sidecar.checker.attach import (
    build_checker_sidecar_submission,
)

from ..agents import (
    STAGING_STATE_FILENAME,
    KnowledgeAgent,
    read_staged_knowledge_state,
)
from ..dossier import collect_settled_empirical_node_ids
from .workflow import (
    ProactiveScoutPlan,
    SidecarKnowledgeLiveWorkflow,
    evaluate_proactive_scout_plan,
    normalize_scout_focus,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow
    from forersi.workflow_runtimes.runtime.subworkflows import SubworkflowResult
    from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar

__all__ = [
    "ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME",
    "CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS",
    "AttachedKnowledgeLiveSidecar",
    "build_knowledge_live_sidecar_submission",
]

ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME = "sidecar-knowledge-live"
CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS = 600.0
_MAX_ATTACHED_CONSECUTIVE_FAULTS = 3
_ATTACHED_FAULT_BACKOFF_BASE_SECONDS = 15.0
_ATTACHED_FAULT_BACKOFF_MAX_SECONDS = 300.0


class AttachedKnowledgeLiveSidecar:
    """Drive `<session>/subworkflows/sidecar-knowledge-live/` via one background `while` coroutine."""

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        *,
        checker_sidecar: AttachedCheckerSidecar | None = None,
    ) -> None:
        self.parent = parent
        self.checker_sidecar = checker_sidecar
        self.wake_event = asyncio.Event()
        self.flush_event = asyncio.Event()
        self._start_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._curation_lock = asyncio.Lock()
        self.subworkflow: SidecarKnowledgeLiveWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self._synced_revision_number = 0
        self._synced_role_allocations: tuple[
            tuple[AgentAllocation, ...],
            tuple[AgentAllocation, ...],
        ] = ((), ())
        self._synced_prompts_dirs: tuple[Path, ...] = ()
        self._pending_scout_focuses: list[str] = []
        self._consecutive_faults: int = 0
        self._fault_backoff_until: float = 0.0
        self._exhausted_fault_trigger: tuple[object, ...] | None = None
        self.closing = False
        self._closing_event = asyncio.Event()

    def _is_stopping(self, *, allow_natural_completion: bool = False) -> bool:
        """Return `True` when this sidecar or `self.parent` is shutting down or stopping."""
        return (
            self.closing
            or self._closing_event.is_set()
            or is_attached_parent_stopping(
                self.parent,
                allow_natural_completion=allow_natural_completion,
            )
        )

    def notify_progress(self) -> None:
        """Signal that opening `target_profile.md` landed, an empirical node settled, or cadence changed."""
        self.wake_event.set()

    def request_flush(self, *, scout_focus: str | None = None) -> None:
        """Request an immediate curation and/or targeted blind-spot scouting pass."""
        if (
            cleaned := normalize_scout_focus(scout_focus)
        ) and cleaned not in self._pending_scout_focuses:
            self._pending_scout_focuses.append(cleaned)
        self.flush_event.set()
        self._fault_backoff_until = 0.0
        self._exhausted_fault_trigger = None
        self.wake_event.set()

    def request_scout(self, focus: str) -> None:
        """Queue a bounded non-blocking blind-spot scouting focus for `knowledge-1`."""
        if cleaned := normalize_scout_focus(focus):
            if cleaned not in self._pending_scout_focuses:
                self._pending_scout_focuses.append(cleaned)
            self.wake_event.set()

    async def run(self) -> None:
        """Single background `while` loop comparing settled pool IDs against `processed_node_ids`."""
        self.wake_event.set()
        while not self._is_stopping():
            await self.parent.wait_for_first_signal(
                self.wake_event.wait(),
                self.parent.stop_requested.wait(),
                self.parent.task.wait_for_stop(),
            )
            self.wake_event.clear()
            explicit = self.flush_event.is_set()
            self.flush_event.clear()
            try:
                await self.maybe_curate(explicit_flush=explicit)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling() == 0 and self._is_stopping():
                    return
                raise
            except Exception as err:
                self._consecutive_faults += 1
                backoff_s = min(
                    _ATTACHED_FAULT_BACKOFF_MAX_SECONDS,
                    _ATTACHED_FAULT_BACKOFF_BASE_SECONDS
                    * (2 ** max(0, self._consecutive_faults - 1)),
                )
                self._fault_backoff_until = monotonic() + backoff_s
                logger.opt(exception=True).warning(
                    "Background `sidecar-knowledge-live` curation pass failed on {} "
                    "(consecutive fault #{}, backing off {:.0f}s)",
                    self.parent.session_directory,
                    self._consecutive_faults,
                    backoff_s,
                )
                if self._consecutive_faults >= _MAX_ATTACHED_CONSECUTIVE_FAULTS:
                    notify_fn = getattr(self.parent, "request_watchdog_review", None)
                    if callable(notify_fn):
                        notify_fn(
                            f"sidecar_knowledge_live_fault_streak(count={self._consecutive_faults},"
                            f"error={type(err).__name__}: {str(err)[:160]})",
                            urgent=False,
                        )

    def _parent_blocked_by_budget_quota_or_stop(self) -> bool:
        """Return `True` when `parent` is stopping on operator pause/stop, quota exhaustion, or budget/deadline caps."""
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
        if rev is None:
            return True
        return _remaining_parent_budgets(self.parent, rev) is None

    async def flush_tail_before_closeout(
        self,
        *,
        timeout_seconds: float = CLOSEOUT_KNOWLEDGE_FLUSH_TIMEOUT_SECONDS,
    ) -> bool:
        """Flush unprocessed empirical nodes under a bounded timeout when `parent` closes out normally."""
        if self._parent_blocked_by_budget_quota_or_stop():
            return False
        interval = resolve_exploration_cadence_policy(
            self.parent.session_directory
        ).knowledge_curation_interval
        if interval <= 0 and not self.flush_event.is_set():
            has_disproof = await asyncio.to_thread(
                self._has_unprocessed_disproved_knowledge_ref_sync
            )
            if not has_disproof:
                return False
        self.flush_event.clear()
        rev = self.parent.task.current_task
        rem_budgets = _remaining_parent_budgets(self.parent, rev) if rev is not None else None
        if rem_budgets is None:
            return False
        rem_time, _, _ = rem_budgets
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
            if not stop_wait.done():
                logger.warning(
                    "Closeout tail knowledge flush exceeded {:.1f}s timeout on {}; skipping without blocking closeout.",
                    bounded_timeout,
                    self.parent.session_directory,
                )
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

    def _has_disk_pending_scout_focuses_sync(self) -> bool:
        """Return `True` when the persisted sidecar checkpoint holds deferred `pending_scout_focuses`."""
        sidecar_dir = (
            subworkflows_directory(self.parent.session_directory)
            / ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME
        )
        saved_ckpt = read_checkpoint_json(sidecar_dir)
        raw_focuses = saved_ckpt.get("pending_scout_focuses")
        return isinstance(raw_focuses, list) and any(
            isinstance(foc, str) and foc.strip() for foc in raw_focuses
        )

    def _has_unprocessed_disproved_knowledge_ref_sync(self) -> bool:
        """Return `True` when any unprocessed settled empirical node flags `is_disproved=True` on a knowledge card."""
        if self.parent.exploration_pool.is_empty():
            return False
        items = self.parent.exploration_pool.list()
        settled_ids = collect_settled_empirical_node_ids(items)
        if not settled_ids:
            return False
        if self.subworkflow is not None:
            done_set = set(self.subworkflow.checkpoint.processed_node_ids)
        else:
            sidecar_dir = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME
            )
            saved_ckpt = read_checkpoint_json(sidecar_dir)
            raw_done = saved_ckpt.get("processed_node_ids")
            done_set = (
                {str(nid).strip() for nid in raw_done if str(nid).strip()}
                if isinstance(raw_done, list)
                else set()
            )
        items_by_id = {eid: item for item in items if (eid := (item.exploration_id or "").strip())}
        return any(
            is_disproved
            for nid in settled_ids
            if nid not in done_set and (item := items_by_id.get(nid)) is not None
            for _, is_disproved in resolve_item_knowledge_refs(item)
        )

    async def maybe_curate(
        self,
        *,
        explicit_flush: bool = False,
        allow_proactive_scouting: bool = True,
    ) -> bool:
        """Ensure 0-token readiness when enabled and run `curate_live_turn` when curation or scouting is due.

        Called by `AttachedKnowledgeLiveSidecar.run` on startup, task revisions, `target_profile.md`
        completion, node settlements, and explicit flushes/scouts, plus `flush_tail_before_closeout`
        (which passes `allow_proactive_scouting=False` so closeout flushes only unprocessed settled
        empirical nodes without running terminal blind-spot scouting).

        Readiness & dual-duty flow:
            check parent budget/quota/stop guard --> read cadence policy & revision
                +-- [interval <= 0 & not explicit_flush & no pending scout] or [zero Knowledge/donor quota]
                    --> stop active subworkflow & reclaim empty zero-history shell --> return False
                +-> ensure `<session>/subworkflows/sidecar-knowledge-live/` ready at 0 LLM tokens
                    --> flush buffered `_pending_scout_focuses` & sync quotas/sidebar state
                    --> inspect unsettled empirical nodes AND `evaluate_proactive_scout_plan`
                    +-- [batch due or deduplicated scout due] --> unified `curate_live_turn`
        """
        async with self._curation_lock:
            if self._parent_blocked_by_budget_quota_or_stop():
                return False
            revision = self.parent.task.current_task
            if (
                revision is not None
                and allow_proactive_scouting
                and knowledge_curation_requests_path(self.parent.session_directory).is_file()
            ):
                ext_req = pop_knowledge_curation_request(self.parent.session_directory)
                if ext_req is not None:
                    if ext_req.flush_unsettled_batch:
                        explicit_flush = True
                    for foc in ext_req.scout_focuses:
                        if foc not in self._pending_scout_focuses:
                            self._pending_scout_focuses.append(foc)
            cadence = resolve_exploration_cadence_policy(self.parent.session_directory)
            interval = cadence.knowledge_curation_interval
            has_pending_scouts = allow_proactive_scouting and (
                bool(self._pending_scout_focuses)
                or (
                    self.subworkflow is not None
                    and bool(self.subworkflow.checkpoint.pending_scout_focuses)
                )
                or (
                    self.subworkflow is None
                    and await asyncio.to_thread(self._has_disk_pending_scout_focuses_sync)
                )
            )
            pending_sub_steering = bool(
                self.subworkflow is not None
                and (
                    (self.subworkflow.checkpoint.pending_feedback or "").strip()
                    or "team_message_received" in self.subworkflow.checkpoint.pending_wake_reasons
                )
            )
            sidecar_wf_runtime = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_KNOWLEDGE_LIVE_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            )
            disk_staged_state = await asyncio.to_thread(
                read_staged_knowledge_state,
                sidecar_wf_runtime / STAGING_STATE_FILENAME,
            )
            has_pending_review = bool(
                disk_staged_state is not None and disk_staged_state.status == "pending_review"
            )
            has_pending_draft = bool(
                disk_staged_state is not None and disk_staged_state.status == "drafting"
            )
            has_explicit_request = (
                explicit_flush
                or has_pending_scouts
                or pending_sub_steering
                or has_pending_review
                or has_pending_draft
            )
            disproof_urgent_wake = False
            if interval <= 0 and not has_explicit_request:
                disproof_urgent_wake = await asyncio.to_thread(
                    self._has_unprocessed_disproved_knowledge_ref_sync
                )
            if interval <= 0 and not has_explicit_request and not disproof_urgent_wake:
                if self.subworkflow is not None or self.runner_task is not None:
                    if revision is not None:
                        await self.sync_with_parent(revision)
                    await self._stop_and_reclaim_if_disabled(
                        reason="Live knowledge curation interval set to 0"
                    )
                return False
            if revision is None:
                return False
            if not allow_proactive_scouting and not has_pending_review:
                items_precheck = await asyncio.to_thread(self.parent.exploration_pool.list)
                settled_precheck = collect_settled_empirical_node_ids(items_precheck)
                if not settled_precheck:
                    return False
                if self.subworkflow is not None:
                    done_precheck = set(self.subworkflow.checkpoint.processed_node_ids)
                    if not any(nid not in done_precheck for nid in settled_precheck):
                        return False
            if build_knowledge_live_sidecar_submission(self.parent, revision) is None:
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
            if allow_proactive_scouting and self._pending_scout_focuses:
                queued_now = list(self._pending_scout_focuses)
                self._pending_scout_focuses.clear()
                for focus in queued_now:
                    sub_wf.enqueue_scout_focus(focus)
            allow_zero_interval = (
                explicit_flush
                or disproof_urgent_wake
                or pending_sub_steering
                or has_pending_review
                or has_pending_draft
                or (allow_proactive_scouting and bool(sub_wf.checkpoint.pending_scout_focuses))
            )
            try:
                await self.sync_with_parent(
                    revision,
                    allow_curation_when_zero_interval=allow_zero_interval,
                )
                if has_pending_review:
                    staged_state = await asyncio.to_thread(sub_wf.read_staged_state)
                    review_trigger_key: tuple[object, ...] = (
                        "pending_review",
                        staged_state.base_tree_digest if staged_state is not None else "",
                        tuple(staged_state.changed_files) if staged_state is not None else (),
                        (sub_wf.checkpoint.pending_feedback or "").strip(),
                        tuple(sub_wf.checkpoint.pending_wake_reasons),
                    )
                    if not explicit_flush:
                        if (
                            self._exhausted_fault_trigger is not None
                            and self._exhausted_fault_trigger == review_trigger_key
                        ):
                            return False
                        if self._fault_backoff_until > monotonic():
                            return False
                    try:
                        resumed_outcome = await sub_wf.resume_pending_live_review(
                            sub_wf.active_workspace_id
                        )
                    except Exception:
                        if self._consecutive_faults + 1 >= _MAX_ATTACHED_CONSECUTIVE_FAULTS:
                            self._exhausted_fault_trigger = review_trigger_key
                        raise
                    self._consecutive_faults = 0
                    self._fault_backoff_until = 0.0
                    self._exhausted_fault_trigger = None
                    if (
                        resumed_outcome is not None
                        and not explicit_flush
                        and not has_pending_scouts
                    ):
                        return resumed_outcome.approved
                if not sub_wf.agent_scheduler.has_healthy_role_quota(KnowledgeAgent):
                    return False
                items = await asyncio.to_thread(self.parent.exploration_pool.list)
                settled_ids = collect_settled_empirical_node_ids(items)
                done_set = set(sub_wf.checkpoint.processed_node_ids)
                unprocessed = [nid for nid in settled_ids if nid not in done_set]
                has_steering = bool(
                    (sub_wf.checkpoint.pending_feedback or "").strip()
                    or "team_message_received" in sub_wf.checkpoint.pending_wake_reasons
                )

                full_node_p50, _ = summarize_full_evaluation_durations(
                    items,
                    active_seconds=self.parent.task.elapsed_seconds,
                )
                eval_durs = sorted(
                    float(it.total_experiment_seconds())
                    for it in items
                    if it.reused_from is None and it.total_experiment_seconds() > 0
                )
                eval_p50 = eval_durs[len(eval_durs) // 2] if eval_durs else None
                pacing = await asyncio.to_thread(
                    resolve_session_proportional_pacing,
                    self.parent.session_directory,
                    usage=self.parent.cached_usage_summary,
                    active_seconds=self.parent.task.elapsed_seconds,
                    eval_duration_p50_seconds=eval_p50,
                    node_duration_p50_seconds=full_node_p50,
                )
                net_state: str | None = None
                if allow_proactive_scouting:
                    parent_ckpt = getattr(self.parent, "checkpoint", None)
                    parent_net = (getattr(parent_ckpt, "network_reachability", "") or "").strip()
                    net_state = parent_net or await asyncio.to_thread(probe_network_reachability)
                    configured_refs = bool(self.parent.reference_sessions) or bool(
                        read_persisted_session_references(self.parent.session_directory)
                    )
                    parent_experiments = getattr(self.parent, "experiments", None)
                    ref_adoption_resolved = (
                        bool(parent_experiments.reference_adoption_resolved)
                        if parent_experiments is not None
                        and hasattr(parent_experiments, "reference_adoption_resolved")
                        else None
                    )
                    scout_plan = await asyncio.to_thread(
                        evaluate_proactive_scout_plan,
                        target_session_dir=self.parent.session_directory,
                        items=items,
                        interval=interval,
                        impasse_streak=cadence.impasse_restudy_streak,
                        network_reachability=net_state,
                        scouted_signatures=sub_wf.checkpoint.scouted_trigger_signatures,
                        pending_focuses=sub_wf.checkpoint.pending_scout_focuses,
                        curation_turn_number=sub_wf.checkpoint.curation_turn_number,
                        processed_node_ids=sub_wf.checkpoint.processed_node_ids,
                        has_configured_references=configured_refs,
                        reference_adoption_resolved=ref_adoption_resolved,
                        primary_study_in_progress=_is_foundation_primary_study_in_progress(
                            self.parent
                        ),
                        workflow_name=self.parent.workflow_name,
                        pacing=pacing,
                    )
                else:
                    scout_plan = ProactiveScoutPlan()

                items_by_id = {
                    eid: item for item in items if (eid := (item.exploration_id or "").strip())
                }
                has_disproved_knowledge_ref = any(
                    is_disproved
                    for nid in unprocessed
                    if (item := items_by_id.get(nid)) is not None
                    for _, is_disproved in resolve_item_knowledge_refs(item)
                )
                kb_dilation = pacing.knowledge_overhead_dilation
                if pacing.overhead_dilation > 1.35:
                    kb_dilation = max(kb_dilation, pacing.overhead_dilation)
                effective_interval = (
                    max(interval, math.ceil(interval * kb_dilation))
                    if interval > 0
                    and (pacing.spend_confidence >= 0.35 or pacing.overhead_dilation > 1.35)
                    and kb_dilation > 1.05
                    else interval
                )
                batch_due = bool(unprocessed) and (
                    explicit_flush
                    or has_disproved_knowledge_ref
                    or (effective_interval > 0 and len(unprocessed) >= effective_interval)
                )
                if (
                    not batch_due
                    and not scout_plan.should_scout
                    and not has_steering
                    and not has_pending_draft
                ):
                    return False

                has_primary_trigger = batch_due or scout_plan.should_scout or has_steering
                trigger_key: tuple[object, ...] = (
                    (
                        tuple(unprocessed) if batch_due else (),
                        scout_plan.trigger_signatures,
                        (sub_wf.checkpoint.pending_feedback or "").strip(),
                        tuple(sub_wf.checkpoint.pending_wake_reasons),
                    )
                    if has_primary_trigger
                    else ("pending_draft",)
                )
                if not explicit_flush:
                    if (
                        self._exhausted_fault_trigger is not None
                        and self._exhausted_fault_trigger == trigger_key
                    ):
                        return False
                    if self._fault_backoff_until > monotonic():
                        return False

                batch_for_turn = (
                    unprocessed
                    if (
                        batch_due
                        or (
                            (scout_plan.should_scout or has_steering or has_pending_draft)
                            and bool(unprocessed)
                        )
                    )
                    else ()
                )
                try:
                    outcome = await sub_wf.curate_live_turn(
                        sub_wf.active_workspace_id,
                        batch_node_ids=batch_for_turn,
                        scout_plan=scout_plan,
                        network_reachability=net_state,
                        pacing=pacing,
                    )
                except Exception:
                    if self._consecutive_faults + 1 >= _MAX_ATTACHED_CONSECUTIVE_FAULTS:
                        self._exhausted_fault_trigger = trigger_key
                    raise
                self._consecutive_faults = 0
                self._fault_backoff_until = 0.0
                self._exhausted_fault_trigger = None
                return outcome.approved
            finally:
                latest_interval = resolve_exploration_cadence_policy(
                    self.parent.session_directory
                ).knowledge_curation_interval
                if (
                    latest_interval <= 0
                    and not self.closing
                    and not self._pending_scout_focuses
                    and (
                        self.subworkflow is None
                        or not self.subworkflow.checkpoint.pending_scout_focuses
                    )
                ):
                    await self._stop_and_reclaim_if_disabled(
                        reason="Manual knowledge pass finished while automatic interval is 0"
                    )

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Resolve active parent or live `.workflow-switch` overlay prompt roots."""
        active_hook = getattr(self.parent, "active_prompts_dirs", None)
        raw = active_hook() if callable(active_hook) else self.parent.prompts_dirs
        return tuple(Path(p).resolve() for p in raw)

    async def sync_with_parent(
        self,
        revision: TaskRevision | None = None,
        *,
        allow_curation_when_zero_interval: bool = False,
    ) -> None:
        """Synchronize latest parent `TaskRevision`, `Knowledge`/`Checker` quotas, exhaustion, and prompts."""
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
                    interval = resolve_exploration_cadence_policy(
                        self.parent.session_directory
                    ).knowledge_curation_interval
                    if (
                        interval <= 0
                        and not allow_curation_when_zero_interval
                        and any(
                            a.quota != 0
                            for a in new_sub.agent_team.roles.get(KnowledgeAgent.role_name, ())
                        )
                    ):
                        zeroed_kb = [
                            a.model_copy(update={"quota": 0})
                            for a in new_sub.agent_team.roles.get(KnowledgeAgent.role_name, ())
                        ]
                        updated_roles = {
                            **new_sub.agent_team.roles,
                            KnowledgeAgent.role_name: zeroed_kb,
                        }
                        new_sub = new_sub.model_copy(
                            update={
                                "agent_team": new_sub.agent_team.model_copy(
                                    update={"roles": updated_roles}
                                )
                            }
                        )
                    next_allocs = (
                        tuple(new_sub.agent_team.roles.get(KnowledgeAgent.role_name, ())),
                        tuple(new_sub.agent_team.roles.get("Checker", ())),
                    )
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
            if sub_wf._owned_checker_sidecar is not None:
                await sub_wf._owned_checker_sidecar.sync_with_parent(sub_wf.task.current_task)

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
        """Stop the attached `SidecarKnowledgeLiveWorkflow` when disabled and reclaim empty shells."""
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
            self._synced_role_allocations = ((), ())
            self._synced_prompts_dirs = ()

    async def _ensure_started(
        self,
        *,
        allow_natural_completion: bool = False,
    ) -> SidecarKnowledgeLiveWorkflow | None:
        """Start `<session>/subworkflows/sidecar-knowledge-live/` at 0 LLM tokens when enabled."""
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
                sub_base.parent_checker_sidecar = self.checker_sidecar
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
            self._synced_role_allocations = (
                tuple(submission.agent_team.roles.get(KnowledgeAgent.role_name, ())),
                tuple(submission.agent_team.roles.get("Checker", ())),
            )
            self._synced_prompts_dirs = prompts_dirs
            return started_subworkflow


def _is_foundation_primary_study_in_progress(parent: TaskPoolWorkflow) -> bool:
    """Return `True` while a parent `Explorer` slot is mid-round in foundation `STUDY_PRIMARY`."""
    explorers = getattr(parent, "explorers", None)
    owner_idx = getattr(explorers, "primary_study_owner_slot", None)
    if owner_idx is None:
        return False
    slots = getattr(explorers, "slots", ())
    if not (0 <= int(owner_idx) < len(slots)):
        return False
    owner_slot = slots[int(owner_idx)]
    slot_state = str(getattr(owner_slot, "state", "") or "").lower()
    if not slot_state.endswith("study_primary"):
        return False
    study_mode = str(getattr(owner_slot, "study_mode", "") or "cold_start")
    if study_mode not in ("cold_start", "calibrate_baseline"):
        return False
    slot_agent = getattr(owner_slot, "agent", None)
    next_state = getattr(slot_agent, "step_next_state", None)
    return next_state is None or str(next_state).lower().endswith("study_primary")


def _remaining_parent_budgets(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> tuple[float | None, int | None, float | None] | None:
    """Compute remaining `(time_budget, token_budget, cost_budget)` from `parent`, or `None` if exhausted."""
    constraints = revision.task_submission.constraints
    rem_time: float | None = None
    if constraints.time_budget is not None:
        rem_time = float(constraints.time_budget) - float(parent.task.elapsed_seconds)
        if rem_time <= 0.0:
            return None
    rem_tokens: int | None = None
    if constraints.token_budget is not None:
        rem_tokens = int(constraints.token_budget) - int(parent.task.used_tokens)
        if rem_tokens <= 0:
            return None
    rem_cost: float | None = None
    if constraints.cost_budget is not None:
        rem_cost = round(float(constraints.cost_budget) - float(parent.task.used_cost_usd), 6)
        if rem_cost <= 0.0:
            return None
    return (rem_time, rem_tokens, rem_cost)


def build_knowledge_live_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
    *,
    allow_zero_quota: bool = False,
) -> TaskSubmission | None:
    """Derive a budget-neutral `TaskSubmission` for `SidecarKnowledgeLiveWorkflow` preserving cross-family `Checker`."""
    if not allow_zero_quota and _remaining_parent_budgets(parent, revision) is None:
        return None
    parent_sub = revision.task_submission
    effective_roles = parent.effective_revision_team_roles(revision)
    raw_allocs = list(effective_roles.get("Knowledge", ()))
    if raw_allocs and not any(a.quota != 0 for a in raw_allocs) and not allow_zero_quota:
        return None
    avoid_opus = is_kernel_inference_or_rsi_task(
        workflow_name=parent.workflow_name,
        knowledge=getattr(parent, "knowledge", ()),
        skills=getattr(parent, "skills", ()),
        goal=parent_sub.goal,
        task_comments=parent_sub.task_comments,
    )
    if not raw_allocs:
        donors = [
            a
            for donor_role in ("Explorer", "Supervisor", "Maintainer", "Experimenter", "Watchdog")
            for a in effective_roles.get(donor_role, ())
            if a.quota != 0
        ]
        if not donors:
            return None
        chosen_donor = next(
            (a for a in donors if not (avoid_opus and is_opus_model(a.model))),
            donors[0],
        )
        raw_allocs = [
            chosen_donor.model_copy(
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

    def alloc_family(alloc: AgentAllocation) -> str:
        return infer_model_family(
            canonical_harness_name(alloc.harness) if alloc.harness is not None else default_harness,
            alloc.model,
        )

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
            donor_key = (
                canonical_harness_name(donor.harness)
                if donor.harness is not None
                else default_harness,
                donor.model,
                donor.effort,
            )
            if donor_key in seen_models:
                continue
            seen_models.add(donor_key)
            knowledge_allocs.append(
                donor.model_copy(
                    update={"quota": 0, "specialty": "", "skills": (), "knowledge": ()}
                )
            )

    derived_checker_sub = build_checker_sidecar_submission(parent, revision)
    checker_allocs = [
        alloc.model_copy(
            update={
                "specialty": "",
                "skills": (),
                "knowledge": (),
            }
        )
        for alloc in derived_checker_sub.agent_team.roles.get("Checker", ())
    ]
    active_kb_families = list(
        dict.fromkeys(alloc_family(a) for a in knowledge_allocs if a.quota != 0)
    )
    active_ck_families = list(
        dict.fromkeys(alloc_family(a) for a in checker_allocs if a.quota != 0)
    )
    if (
        len(active_kb_families) == 1
        and active_ck_families
        and set(active_ck_families) <= {active_kb_families[0]}
    ):
        kb_fam = active_kb_families[0]
        authorized_donors = [
            a
            for donor_role in (
                "Checker",
                "Explorer",
                "Supervisor",
                "Maintainer",
                "Experimenter",
                "Watchdog",
            )
            for a in effective_roles.get(donor_role, ())
            if a.quota != 0
        ]
        eligible_donors = [
            a for a in authorized_donors if not (avoid_opus and is_opus_model(a.model))
        ] or authorized_donors
        cross_checker = next(
            (cand for cand in eligible_donors if alloc_family(cand) != kb_fam),
            None,
        )
        if cross_checker is not None:
            preserved_checker_quota: int | str = (
                "unlimited"
                if any(a.quota == "unlimited" for a in checker_allocs)
                else max(
                    1,
                    sum(
                        int(a.quota)
                        for a in checker_allocs
                        if isinstance(a.quota, int) and a.quota > 0
                    ),
                )
            )
            promoted = cross_checker.model_copy(
                update={
                    "quota": preserved_checker_quota,
                    "specialty": "",
                    "skills": (),
                    "knowledge": (),
                }
            )
            promoted_key = (
                canonical_harness_name(promoted.harness)
                if promoted.harness is not None
                else default_harness,
                promoted.model,
                promoted.effort,
            )
            checker_allocs = [
                promoted,
                *[
                    a.model_copy(
                        update={"quota": 0, "specialty": "", "skills": (), "knowledge": ()}
                    )
                    for a in checker_allocs
                    if (
                        canonical_harness_name(a.harness)
                        if a.harness is not None
                        else default_harness,
                        a.model,
                        a.effort,
                    )
                    != promoted_key
                ],
            ]

    sidecar_roles: dict[str, list[AgentAllocation]] = {
        KnowledgeAgent.role_name: knowledge_allocs,
    }
    if checker_allocs:
        sidecar_roles["Checker"] = checker_allocs
    sidecar_team = parent_sub.agent_team.model_copy(update={"roles": sidecar_roles})
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={
            "time_budget": None,
            "token_budget": None,
            "cost_budget": None,
        }
    )
    return parent_sub.model_copy(
        update={"agent_team": sidecar_team, "constraints": sidecar_constraints}
    )
