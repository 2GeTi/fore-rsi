# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` with 100% fault isolation."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.handoffs.roster import (
    KERNEL_INFERENCE_OR_RSI_KEYWORDS,
    MAX_ON_DEMAND_PARALLEL_CHECKERS,
    derive_checker_sidecar_allocations,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTurnError,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.subworkflows import (
    await_attached_subworkflow_startup,
    is_attached_parent_stopping,
    publish_attached_sidecar_submission,
    stop_and_reclaim_attached_sidecar,
    stop_attached_subworkflow_task,
    subworkflows_directory,
)
from forersi.workflow_runtimes.workspaces.provisioning import remove_provisioned_workspace

from .checker import (
    REVIEW_HISTORY_DIR_NAME,
    CheckerAgent,
    ConclusionValidator,
    PublicationCandidateSpec,
    PublicationCheck,
    PublicationVerdict,
    TaskStopConfirmation,
    find_persisted_checker_verdict,
    is_verified_zero_code_diff_candidate,
    provision_verification_workspace,
)
from .workflow import SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
REVIEW_DURATIONS_FILENAME = "review_durations.jsonl"
FAST_DECISION_SECONDS_THRESHOLD = 45.0
FAST_DECISION_DRIFT_STREAK = 3


class AttachedCheckerSidecar:
    """Mount and drive concurrent cross-family blind `Checker` turns with full fault isolation."""

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        *,
        parent_prompts_getter: Callable[[], Sequence[Path]] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> None:
        self.parent = parent
        self.parent_prompts_getter = parent_prompts_getter
        self.validate_conclusion_fn = validate_conclusion_fn

        self.subworkflow: SidecarCheckerWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self.start_lock = asyncio.Lock()
        self.sync_lock = asyncio.Lock()
        self.synced_revision_number = -1
        self.synced_checker_allocations: tuple[AgentAllocation, ...] = ()
        self.synced_prompts_dirs: tuple[Path, ...] = ()
        self._synced_exhaustion_signature: (
            tuple[frozenset[tuple[str, str | None]], tuple[tuple[str, str], ...]] | None
        ) = None
        self._initial_sync_done = False
        self.verification_seq = 0
        self.fast_decision_streak = 0
        self._active_reviews = 0
        self._pending_watchdog_notes: list[tuple[str, bool, str]] = []
        self.closing = False
        self._closing_event = asyncio.Event()

    async def enqueue_watchdog_note(
        self,
        message: str,
        *,
        urgent: bool = False,
        sender: str = "watchdogs/watchdog-1",
    ) -> bool:
        """Deliver a Watchdog note immediately if running, or buffer until `sidecar-checker` starts."""
        cleaned = message.strip()
        if not cleaned:
            return False
        sub_wf = self.subworkflow
        if sub_wf is not None and not sub_wf.shutting_down:
            await sub_wf.wake_lead_member(
                "watchdog_guidance",
                cleaned,
                steer=urgent,
                sender=sender,
            )
            return True
        for idx, (existing_msg, existing_urgent, existing_sender) in enumerate(
            self._pending_watchdog_notes
        ):
            if existing_msg == cleaned and existing_sender == sender:
                if urgent and not existing_urgent:
                    self._pending_watchdog_notes[idx] = (cleaned, True, sender)
                return True
        self._pending_watchdog_notes.append((cleaned, urgent, sender))
        return True

    async def _flush_pending_watchdog_notes(self, sub_wf: SidecarCheckerWorkflow) -> None:
        if not self._pending_watchdog_notes:
            return
        queued = list(self._pending_watchdog_notes)
        self._pending_watchdog_notes.clear()
        for msg, urgent, sender in queued:
            await sub_wf.wake_lead_member("watchdog_guidance", msg, steer=urgent, sender=sender)

    def _is_stopping(self, *, allow_natural_completion: bool = False) -> bool:
        return (
            self.closing
            or self._closing_event.is_set()
            or is_attached_parent_stopping(
                self.parent,
                allow_natural_completion=allow_natural_completion,
            )
        )

    # ------------------------------------------------------------------
    # Primary public review and shutdown entry points
    # ------------------------------------------------------------------

    async def review_publication(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        author: BaseAgent | None = None,
    ) -> tuple[PublicationCheck, str, str | None]:
        """Run fresh blind `Checker` verification with isolated checkouts and fault isolation.

        Review lifecycle:
            ensure_started() + sync_with_parent()
                --> provision isolated read-only checkout(s)
                --> execute cross-family Checker turn (parallel across backlog)
                +-- [AgentQuotaExhaustedError / AgentTurnError] --> propagate directly so caller
                |   handles quota failover and `_checker_fault_streaks`
                +-- [sidecar infra fault] --> reset sidecar only when no sibling reviews are active
                |   (else retire only the faulted seat) and retry once
                +-> record_review_duration() --> remove temporary checkout(s) in finally
        """
        last_error: Exception | None = None
        for attempt in range(2):
            acquired_checkers: list[CheckerAgent] = []
            try:
                self._active_reviews += 1
                try:
                    return await self._review_publication_once(
                        specs,
                        author=author,
                        acquired_sink=acquired_checkers,
                    )
                finally:
                    self._active_reviews = max(0, self._active_reviews - 1)
            except (asyncio.CancelledError, AgentQuotaExhaustedError, AgentTurnError):
                raise
            except Exception as exc:
                last_error = exc
                if self._is_stopping():
                    raise
                logger.warning(
                    "Attached sidecar-checker fault on attempt {} ({}); recovering without affecting siblings.",
                    attempt + 1,
                    exc,
                )
                sub_wf = self.subworkflow
                reset_done = await self._reset_faulted_sidecar(reason=f"checker fault: {exc}")
                if not reset_done and sub_wf is not None and acquired_checkers:
                    with suppress(Exception):
                        await sub_wf.retire_faulted_checker_seat(acquired_checkers[-1])

        # Only non-turn sidecar infrastructure failures reach here; wake Watchdog to inspect.
        notify_fn = getattr(self.parent, "request_watchdog_review", None)
        if callable(notify_fn):
            notify_fn(
                f"Checker sidecar failed twice ({last_error}); isolated without interrupting parent workers.",
                urgent=True,
            )
        fallback = PublicationCheck(
            verdicts=[
                PublicationVerdict(
                    exploration_item_id=spec.exploration_id,
                    next_step="work",
                    outcome="revise",
                    feedback=(
                        "Blind review encountered a temporary checker sidecar fault and did not "
                        "complete. Re-submit once ready without changing verified work."
                    ),
                    reason=f"Isolated sidecar-checker fault: {last_error}",
                )
                for spec in specs
            ]
        )
        return fallback, "checkers/checker-fallback", None

    def _review_history_directory(self) -> Path:
        """Resolve `<sidecar-checker>/runtime/workflow/review_history` even before sidecar startup."""
        runtime_dir = (
            self.subworkflow.workflow_runtime_directory
            if self.subworkflow is not None
            else (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            )
        )
        return runtime_dir / REVIEW_HISTORY_DIR_NAME

    async def _review_publication_once(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        author: BaseAgent | None = None,
        acquired_sink: list[CheckerAgent] | None = None,
    ) -> tuple[PublicationCheck, str, str | None]:
        if specs and all(spec.submission_token.strip() for spec in specs):
            history_dir = self._review_history_directory()
            replayed_verdicts: list[PublicationVerdict] = []
            replayed_stop: TaskStopConfirmation | None = None
            replayed_checker_name = ""
            replayed_checker_model: str | None = None
            all_replayed = True
            for spec in specs:
                matched = await asyncio.to_thread(
                    find_persisted_checker_verdict,
                    history_dir,
                    spec.exploration_id,
                    spec.submission_token,
                )
                if matched is None:
                    all_replayed = False
                    break
                verdict, stop_conf, c_name, c_model = matched
                replayed_verdicts.append(verdict)
                if stop_conf is not None and replayed_stop is None:
                    replayed_stop = stop_conf
                if not replayed_checker_name:
                    replayed_checker_name = c_name
                    replayed_checker_model = c_model
            if all_replayed and replayed_verdicts:
                logger.info(
                    "Replayed persisted Checker verdict(s) for {} with 0 LLM calls.",
                    ", ".join(f"#{s.exploration_id}" for s in specs),
                )
                return (
                    PublicationCheck(
                        verdicts=replayed_verdicts,
                        stop_confirmation=replayed_stop,
                    ),
                    replayed_checker_name or "checkers/checker-replay",
                    replayed_checker_model,
                )

        sub_wf = await self.ensure_started()

        provisioned_dirs: list[Path] = []
        enriched_specs: list[PublicationCandidateSpec] = []
        pool = self.parent.exploration_pool
        try:
            spec_items: list[tuple[PublicationCandidateSpec, ExplorationItem, bool]] = []
            for spec in specs:
                item = pool.get(spec.exploration_id)
                zero_diff = await asyncio.to_thread(
                    is_verified_zero_code_diff_candidate,
                    pool,
                    item,
                    is_baseline=spec.is_baseline,
                )
                spec_items.append((spec, item, zero_diff))

            async def _run_with_deferred_provision(c: CheckerAgent) -> PublicationCheck:
                if not enriched_specs:
                    prepared: list[PublicationCandidateSpec] = []
                    for spec, item, zero_diff in spec_items:
                        verify_ws: Path | None = None
                        if (
                            not zero_diff
                            and item.code_workspace_path
                            and Path(item.code_workspace_path).is_dir()
                        ):
                            self.verification_seq += 1
                            verify_ws = await asyncio.to_thread(
                                provision_verification_workspace,
                                sub_wf.workspaces_directory,
                                Path(item.code_workspace_path),
                                sequence_number=self.verification_seq,
                                exploration_id=spec.exploration_id,
                            )
                            if verify_ws is not None:
                                provisioned_dirs.append(verify_ws)
                        prepared.append(
                            replace(
                                spec,
                                verification_workspace=verify_ws,
                                is_zero_code_diff=zero_diff,
                            )
                        )
                    enriched_specs[:] = prepared
                return await c.verify_publication_batch(
                    enriched_specs,
                    validate_conclusion_fn=self.validate_conclusion_fn,
                )

            queue_started_clock = self.parent.sample_active_work_clock()
            checker, check, active_review_s, queue_wait_s = await self.execute_with_failover_timed(
                author=author,
                queue_started_clock=queue_started_clock,
                candidate_ids=tuple(s.exploration_id for s in specs),
                is_baseline=any(s.is_baseline for s in specs),
                run_fn=_run_with_deferred_provision,
                acquired_sink=acquired_sink,
                sync_parent=False,
            )
            self.record_review_duration(
                checker,
                enriched_specs,
                check,
                active_review_s,
                queue_wait_seconds=queue_wait_s,
            )
            resolved_model = (
                checker.agent_runtime.model_selection()[0]
                or checker.agent_runtime.agent_config.model
            )
            return check, checker.get_full_name(), resolved_model
        finally:
            for verify_dir in provisioned_dirs:
                with suppress(OSError, subprocess.SubprocessError):
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

    async def _reset_faulted_sidecar(self, *, reason: str) -> bool:
        """Tear down a faulted `SidecarCheckerWorkflow` only when no sibling reviews are in flight."""
        async with self.start_lock:
            if self._active_reviews > 0 or (
                self.subworkflow is not None
                and (
                    self.subworkflow.has_active_checker_leases()
                    or bool(self.subworkflow._inflight_reviews)
                )
            ):
                logger.warning(
                    "Deferring sidecar-checker reset ({}) while sibling Checker review(s) remain active.",
                    reason,
                )
                return False
            with suppress(Exception):
                await stop_attached_subworkflow_task(
                    self.subworkflow,
                    self.runner_task,
                    reason=reason,
                    completed=False,
                    timeout_seconds=5.0,
                )
            self.runner_task = None
            self.subworkflow = None
            self.synced_revision_number = -1
            self.synced_checker_allocations = ()
            self.synced_prompts_dirs = ()
            self._synced_exhaustion_signature = None
            self._initial_sync_done = False
            return True

    async def close(self, *, completed: bool = False) -> None:
        """Shut down the resident `SidecarCheckerWorkflow` cleanly when parent exits."""
        self.closing = True
        self._closing_event.set()
        sub_wf = self.subworkflow
        if sub_wf is not None:
            await sub_wf.notify_checker_pool_waiters()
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

    # ------------------------------------------------------------------
    # Sidecar startup, parent sync, cross-family leasing, and telemetry
    # ------------------------------------------------------------------

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        raw = (
            self.parent_prompts_getter()
            if self.parent_prompts_getter is not None
            else self.parent.prompts_dirs
        )
        return tuple(Path(p).resolve() for p in raw)

    async def ensure_ready_if_enabled(
        self,
        revision: TaskRevision | None = None,
    ) -> SidecarCheckerWorkflow | None:
        """Initialize `<session>/subworkflows/sidecar-checker/` at 0 LLM tokens when enabled."""
        active_rev = revision or self.parent.task.current_task
        if active_rev is None or self._is_stopping():
            return None
        submission = build_checker_sidecar_submission(self.parent, active_rev)
        if not any(
            alloc.quota != 0
            for alloc in submission.agent_team.roles.get(CheckerAgent.role_name, ())
        ):
            if self.subworkflow is not None or self.runner_task is not None:
                await self.sync_with_parent(active_rev)
                await self._stop_and_reclaim_if_disabled(
                    reason="Checker role disabled on parent session"
                )
            return None
        try:
            return await self.ensure_started()
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() == 0 and self._is_stopping():
                return None
            raise

    async def _stop_and_reclaim_if_disabled(self, *, reason: str) -> None:
        async with self.start_lock:
            if self.subworkflow is not None and self.subworkflow.has_active_checker_leases():
                return
            await stop_and_reclaim_attached_sidecar(
                parent=self.parent,
                subworkflow=self.subworkflow,
                runner_task=self.runner_task,
                subworkflow_name=ATTACHED_SIDECAR_NAME,
                reason=reason,
            )
            self.runner_task = None
            self.subworkflow = None
            self.synced_revision_number = -1
            self.synced_checker_allocations = ()
            self.synced_prompts_dirs = ()
            self._synced_exhaustion_signature = None
            self._initial_sync_done = False

    async def ensure_started(
        self,
        *,
        allow_natural_completion: bool = False,
        sync_parent: bool = True,
    ) -> SidecarCheckerWorkflow:
        """Start or reuse `<session>/subworkflows/sidecar-checker/` at 0 idle LLM tokens."""
        async with self.start_lock:
            if self._is_stopping(allow_natural_completion=allow_natural_completion):
                raise asyncio.CancelledError(
                    "Aborted `sidecar-checker` startup because parent session is stopping."
                )
            revision = self.parent.task.current_task
            if revision is None:
                raise RuntimeError("Cannot start `sidecar-checker` before a TaskRevision exists.")
            if (
                self.subworkflow is not None
                and self.runner_task is not None
                and not self.runner_task.done()
                and not self.subworkflow.shutting_down
            ):
                if sync_parent:
                    await self.sync_with_parent(revision)
                await self._flush_pending_watchdog_notes(self.subworkflow)
                return self.subworkflow

            submission = build_checker_sidecar_submission(self.parent, revision)
            prompts_dirs = self.resolve_parent_prompts()
            ready_event = asyncio.Event()

            def configure(sub_base: BaseWorkflow) -> None:
                assert isinstance(sub_base, SidecarCheckerWorkflow)
                sub_base.attached_parent = self.parent
                sub_base.attached_ready = ready_event
                sub_base.cached_standby_targets = self.parent.cached_standby_targets
                sub_base.parent_prompts_dirs = prompts_dirs
                self.subworkflow = sub_base

            existing_record = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            runner_task = asyncio.create_task(
                self.parent.run_subworkflow(
                    SidecarCheckerWorkflow,
                    task=submission,
                    name=ATTACHED_SIDECAR_NAME,
                    resume=True if existing_record.is_file() else None,
                    configure_workflow=configure,
                )
            )
            self.runner_task = runner_task
            try:
                started_subworkflow = await await_attached_subworkflow_startup(
                    sidecar_name=ATTACHED_SIDECAR_NAME,
                    parent=self.parent,
                    runner_task=runner_task,
                    ready_event=ready_event,
                    closing_event=self._closing_event,
                    subworkflow_getter=lambda: self.subworkflow,
                    allow_natural_completion=allow_natural_completion,
                )
            except BaseException:
                if self.runner_task is runner_task:
                    self.runner_task = None
                    self.subworkflow = None
                raise

            self.synced_revision_number = revision.revision_number
            self.synced_checker_allocations = tuple(
                submission.agent_team.roles.get(CheckerAgent.role_name, ())
            )
            self.synced_prompts_dirs = prompts_dirs
            await self.sync_with_parent(revision)
            await self._flush_pending_watchdog_notes(started_subworkflow)
            return started_subworkflow

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize `TaskRevision`, role quotas, model exhaustion, and overlay prompts."""
        async with self.sync_lock:
            sub_wf = self.subworkflow
            if sub_wf is None or sub_wf.shutting_down or self.closing:
                return
            prompts_changed = False
            submission_changed = False
            active_rev = revision or self.parent.task.current_task
            if active_rev is not None:
                prompts_dirs = self.resolve_parent_prompts()
                if prompts_dirs != self.synced_prompts_dirs:
                    sub_wf.parent_prompts_dirs = prompts_dirs
                    self.synced_prompts_dirs = prompts_dirs
                    prompts_changed = True
                new_sub = build_checker_sidecar_submission(self.parent, active_rev)
                next_checker_allocs = tuple(
                    new_sub.agent_team.roles.get(CheckerAgent.role_name, ())
                )
                if (
                    active_rev.revision_number != self.synced_revision_number
                    or next_checker_allocs != self.synced_checker_allocations
                ):
                    await publish_attached_sidecar_submission(
                        self.parent,
                        sub_wf,
                        new_submission=new_sub,
                        constraints=active_rev.task_submission.constraints,
                        zero_preserve_role=CheckerAgent.role_name,
                    )
                    self.synced_revision_number = active_rev.revision_number
                    self.synced_checker_allocations = next_checker_allocs
                    submission_changed = True
            exhaustion_changed = await sub_wf.agent_scheduler.sync_exhaustion_from(
                self.parent.agent_scheduler
            )
            exhaustion_sig = (
                frozenset(sub_wf.agent_scheduler.exhausted_models),
                tuple(sorted(sub_wf.agent_scheduler.exhausted_harnesses.items())),
            )
            exhaustion_updated = exhaustion_changed or (
                exhaustion_sig != self._synced_exhaustion_signature
            )
            if (
                not prompts_changed
                and not submission_changed
                and not exhaustion_updated
                and self._initial_sync_done
            ):
                return
            self._synced_exhaustion_signature = exhaustion_sig
            retired = await sub_wf.retire_over_quota_idle_checkers(sync_tools=True)
            if submission_changed or exhaustion_updated or retired:
                await sub_wf.notify_checker_pool_waiters()
            sub_wf.publish_agent_states()
            await sync_workflow_sidebar_panes(sub_wf)
            self._initial_sync_done = True

    async def acquire_checker(
        self,
        *,
        author: BaseAgent | None = None,
        allow_natural_completion: bool = False,
        is_baseline: bool = False,
        sync_parent: bool = True,
    ) -> CheckerAgent:
        """Lease a cross-family `CheckerAgent` from `SidecarCheckerWorkflow`'s single-owner pool."""
        sub_wf = await self.ensure_started(
            allow_natural_completion=allow_natural_completion,
            sync_parent=sync_parent,
        )
        author_family = (
            infer_model_family(
                canonical_harness_name(author.agent_runtime.agent_config.harness),
                author.agent_runtime.agent_config.model,
            )
            if author is not None
            else None
        )
        return await sub_wf.acquire_checker_seat(
            workspace_id=sub_wf.active_workspace_id or "",
            author_family=author_family,
            is_baseline=is_baseline,
            is_stopping=lambda: self._is_stopping(
                allow_natural_completion=allow_natural_completion
            ),
        )

    async def release_checker(self, checker: CheckerAgent) -> None:
        """Release a leased `CheckerAgent` and reclaim the sidecar if disabled."""
        sub_wf = self.subworkflow
        became_idle = await sub_wf.release_checker_seat(checker) if sub_wf is not None else True
        if (
            became_idle
            and not self.closing
            and self.subworkflow is not None
            and not any(a.quota != 0 for a in self.synced_checker_allocations)
        ):
            await self.ensure_ready_if_enabled()

    async def execute_with_failover_timed[T](
        self,
        *,
        author: BaseAgent | None,
        queue_started_clock: float,
        candidate_ids: Sequence[str],
        run_fn: Callable[[CheckerAgent], Any],
        allow_natural_completion: bool = False,
        is_baseline: bool = False,
        acquired_sink: list[CheckerAgent] | None = None,
        sync_parent: bool = True,
    ) -> tuple[CheckerAgent, T, float, float]:
        """Run `run_fn(checker)` while tracking queue wait separately from active review time."""
        sub_wf = await self.ensure_started(
            allow_natural_completion=allow_natural_completion,
            sync_parent=sync_parent,
        )
        credited_queue_s = 0.0
        wait_cursor = queue_started_clock
        active_review_s = 0.0

        def _on_acquired(checker: CheckerAgent) -> None:
            nonlocal credited_queue_s
            if acquired_sink is not None:
                acquired_sink.append(checker)
            wait_delta = max(0.0, self.parent.sample_active_work_clock() - wait_cursor)
            if wait_delta > 0.0:
                credited_queue_s = round(credited_queue_s + wait_delta, 3)
                for cid in candidate_ids:
                    if cid and cid != BASELINE_ID:
                        self.parent.record_node_queued_wait(cid, wait_delta)

        def _on_attempt_end() -> None:
            nonlocal wait_cursor
            wait_cursor = self.parent.sample_active_work_clock()

        async def _timed_invoke(checker: CheckerAgent) -> T:
            nonlocal active_review_s
            active_t0 = monotonic()
            result: T = await run_fn(checker)
            active_review_s = round(max(0.0, monotonic() - active_t0), 3)
            return result

        checker, result = await sub_wf.run_resilient_checker_turn(
            self.parent.active_workspace_id or "",
            _timed_invoke,
            acquire_checker=lambda: self.acquire_checker(
                author=author,
                allow_natural_completion=allow_natural_completion,
                is_baseline=is_baseline,
                sync_parent=False,
            ),
            release_checker=self.release_checker,
            retire_faulted_checker=lambda c, _reason: sub_wf.retire_faulted_checker_seat(c),
            on_acquired=_on_acquired,
            on_attempt_end=_on_attempt_end,
            after_quota_failover=sub_wf.record_active_checker_seats,
            sync_target_scheduler=self.parent.agent_scheduler,
            is_stopping=lambda: self._is_stopping(
                allow_natural_completion=allow_natural_completion
            ),
            retry_delay_seconds=2.0,
        )
        return checker, result, active_review_s, credited_queue_s

    def record_review_duration(
        self,
        checker: CheckerAgent,
        specs: Sequence[PublicationCandidateSpec],
        check: PublicationCheck,
        elapsed_seconds: float,
        *,
        queue_wait_seconds: float = 0.0,
    ) -> None:
        """Append `review_durations.jsonl` and alert Watchdog on fast rubber-stamp streaks."""
        sub_wf = self.subworkflow
        if sub_wf is None:
            return
        non_base = [v for v in check.verdicts if v.exploration_item_id != BASELINE_ID]
        if not non_base:
            return
        log_path = sub_wf.workflow_runtime_directory / REVIEW_DURATIONS_FILENAME
        row = {
            "timestamp": datetime.now(UTC).isoformat(),
            "checker": checker.get_full_name(),
            "model": (
                checker.agent_runtime.model_selection()[0]
                or checker.agent_runtime.agent_config.model
            ),
            "candidates": [s.exploration_id for s in specs],
            "elapsed_seconds": elapsed_seconds,
            "queue_wait_seconds": round(max(0.0, queue_wait_seconds), 3),
            "outcomes": {v.exploration_item_id: v.outcome for v in non_base},
        }
        try:
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        except OSError as error:
            logger.warning("Failed to append Checker review duration to {}: {}", log_path, error)

        spec_by_id = {s.exploration_id: s for s in specs}
        all_expected_fast_zero_diff = all(
            (spec := spec_by_id.get(v.exploration_item_id)) is not None
            and spec.is_zero_code_diff
            and v.outcome in ("reference", "retire")
            for v in non_base
        )
        all_rubber_stampable = all(v.outcome in ("mature", "reference", "retire") for v in non_base)
        if (
            not all_expected_fast_zero_diff
            and all_rubber_stampable
            and elapsed_seconds < FAST_DECISION_SECONDS_THRESHOLD
        ):
            self.fast_decision_streak += 1
            if self.fast_decision_streak >= FAST_DECISION_DRIFT_STREAK:
                notify_fn = getattr(self.parent, "request_watchdog_review", None)
                if callable(notify_fn):
                    notify_fn(
                        f"Checker settled {self.fast_decision_streak} reviews in a row under "
                        f"{FAST_DECISION_SECONDS_THRESHOLD:.0f}s; spot-check recently accepted "
                        "and retired nodes against raw artifacts.",
                        urgent=True,
                    )
        elif not all_expected_fast_zero_diff:
            self.fast_decision_streak = 0


def _is_kernel_inference_or_rsi_task(
    parent: TaskPoolWorkflow,
    submission: TaskSubmission,
) -> bool:
    wf_low = (parent.workflow_name or "").strip().lower()
    if "inference" in wf_low or "rsi" in wf_low:
        return True
    mounted_tokens = {
        str(entry).strip().lower()
        for entry in (*getattr(parent, "knowledge", ()), *getattr(parent, "skills", ()))
    }
    if any("inference" in tok or "rsi" in tok for tok in mounted_tokens):
        return True
    haystack = " ".join((submission.goal, *submission.task_comments)).lower()
    return any(keyword in haystack for keyword in KERNEL_INFERENCE_OR_RSI_KEYWORDS)


def build_checker_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission:
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow`."""
    parent_sub = revision.task_submission
    effective_roles = parent.effective_revision_team_roles(revision)
    required_roles = set(getattr(parent, "required_team_role_names", ()))
    default_harness = canonical_harness_name(parent.default_agent_config.harness)
    checker_allocs = derive_checker_sidecar_allocations(
        effective_roles,
        default_harness=default_harness,
        checker_required=("Checker" in required_roles),
        avoid_opus=_is_kernel_inference_or_rsi_task(parent, parent_sub),
        max_parallel_checkers=MAX_ON_DEMAND_PARALLEL_CHECKERS,
    )
    sidecar_team = parent_sub.agent_team.model_copy(
        update={"roles": {CheckerAgent.role_name: checker_allocs}}
    )
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={"time_budget": None, "token_budget": None, "cost_budget": None}
    )
    return parent_sub.model_copy(
        update={"agent_team": sidecar_team, "constraints": sidecar_constraints}
    )
