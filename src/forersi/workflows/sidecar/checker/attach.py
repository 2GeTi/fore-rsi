# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` onto parent workflows."""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.handoffs.roster import (
    MAX_ON_DEMAND_PARALLEL_CHECKERS,
    derive_checker_sidecar_allocations,
    is_kernel_inference_or_rsi_task,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.runtime.subworkflows import (
    await_attached_subworkflow_startup,
    is_attached_parent_stopping,
    publish_attached_sidecar_submission,
    stop_and_reclaim_attached_sidecar,
    stop_attached_subworkflow_task,
    subworkflows_directory,
)
from forersi.workflow_runtimes.workspaces.provisioning import remove_provisioned_workspace

from .checker import (
    CheckerAgent,
    ConclusionValidator,
    KnowledgeCheckVerdict,
    KnowledgeReviewSpec,
    PublicationCandidateSpec,
    PublicationCheck,
    provision_verification_workspace,
)
from .workflow import REVIEW_DURATIONS_FILENAME, SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow
    from forersi.workflow_runtimes.runtime.subworkflows import SubworkflowResult

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "REVIEW_DURATIONS_FILENAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
FAST_APPROVAL_SECONDS_THRESHOLD = 45.0
FAST_APPROVAL_DRIFT_STREAK = 3


class AttachedCheckerSidecar:
    """Mount and drive concurrent cross-family blind `Checker` turns under `<session>/subworkflows/sidecar-checker/`."""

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
        self.verification_seq = 0
        self.fast_approval_streak = 0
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

    # ------------------------------------------------------------------
    # Primary public review and shutdown entry points
    # ------------------------------------------------------------------

    async def review_publication(
        self,
        specs: Sequence[PublicationCandidateSpec],
        *,
        author: BaseAgent | None = None,
    ) -> tuple[PublicationCheck, str, str | None]:
        """Run fresh blind `Checker` verification with isolated checkouts for `#1+` candidates.

        Called by `ExplorerBlindCheckRunner.execute_step`. Always removes temporary read-only
        verification workspaces on exit and wakes `Watchdog` if repeated `<45s` approvals suggest
        rubber-stamp drift:

            ensure_started() + sync_with_parent()
                --> provision isolated verification checkout(s) for #0..#N
                --> execute_with_failover(acquire cross-family Checker -> verify_publication_batch)
                --> record_review_duration() --> remove verification checkout(s) in finally
        """
        queue_started_clock = self.parent.sample_active_work_clock()
        sub_wf = await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)

        provisioned_dirs: list[Path] = []
        enriched_specs: list[PublicationCandidateSpec] = []
        pool = self.parent.exploration_pool
        try:
            for spec in specs:
                verify_ws: Path | None = None
                item = pool.get(spec.exploration_id)
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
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
                enriched_specs.append(replace(spec, verification_workspace=verify_ws))

            checker, check, active_review_s, queue_wait_s = await self.execute_with_failover_timed(
                author=author,
                queue_started_clock=queue_started_clock,
                candidate_ids=tuple(s.exploration_id for s in enriched_specs),
                run_fn=lambda c: c.verify_publication_batch(
                    enriched_specs,
                    validate_conclusion_fn=self.validate_conclusion_fn,
                ),
            )
            self.record_review_duration(
                checker,
                enriched_specs,
                check,
                active_review_s,
                queue_wait_seconds=queue_wait_s,
            )
            return check, checker.get_full_name(), checker.agent_runtime.agent_config.model
        finally:
            for verify_dir in provisioned_dirs:
                with suppress(OSError, subprocess.SubprocessError):
                    await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

    async def review_reference_adoption(
        self,
        explorer: BaseAgent,
        plan_summary: str,
    ) -> tuple[bool, str, str, str | None]:
        """Run a fresh blind `Checker` verification on a `--reference` frontier adoption plan."""
        queue_started_clock = self.parent.sample_active_work_clock()
        sub_wf = await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)
        checker, decision, active_review_s, queue_wait_s = await self.execute_with_failover_timed(
            author=explorer,
            queue_started_clock=queue_started_clock,
            candidate_ids=(),
            run_fn=lambda c: c.verify_reference_adoption(plan_summary),
        )
        sub_wf.append_review_duration_record(
            review_kind="reference",
            checker=checker,
            active_seconds=active_review_s,
            approved=decision.approved,
            queue_wait_seconds=queue_wait_s,
        )
        return (
            decision.approved,
            decision.reason,
            checker.get_full_name(),
            checker.agent_runtime.agent_config.model,
        )

    async def review_knowledge_turn(
        self,
        spec: KnowledgeReviewSpec,
        *,
        author: BaseAgent | None = None,
    ) -> tuple[KnowledgeCheckVerdict, str, str | None]:
        """Run a fresh cross-family blind `Checker` verification on a `knowledge-1` turn diff."""
        queue_started_clock = self.parent.sample_active_work_clock()
        sub_wf = await self.ensure_started(allow_natural_completion=True)
        await self.sync_with_parent(self.parent.task.current_task)
        checker, verdict, active_review_s, queue_wait_s = await self.execute_with_failover_timed(
            author=author,
            queue_started_clock=queue_started_clock,
            candidate_ids=(),
            run_fn=lambda c: c.verify_knowledge_turn(spec),
            allow_natural_completion=True,
        )
        sub_wf.append_review_duration_record(
            review_kind="knowledge",
            checker=checker,
            active_seconds=active_review_s,
            approved=verdict.approved,
            queue_wait_seconds=queue_wait_s,
            extra_fields={
                "mode": spec.mode,
                "target_knowledge_dir": str(spec.target_knowledge_dir),
                "changed_files": list(
                    dict.fromkeys(
                        (*spec.turn_diff.added, *spec.turn_diff.modified, *spec.turn_diff.removed)
                    )
                ),
            },
        )
        return verdict, checker.get_full_name(), checker.agent_runtime.agent_config.model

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
    # Read-only prompt root resolution
    # ------------------------------------------------------------------

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Resolve active parent/overlay prompt roots."""
        raw = (
            self.parent_prompts_getter()
            if self.parent_prompts_getter is not None
            else self.parent.prompts_dirs
        )
        return tuple(Path(p).resolve() for p in raw)

    # ------------------------------------------------------------------
    # Sidecar startup, parent sync, cross-family leasing, and telemetry
    # ------------------------------------------------------------------

    async def ensure_ready_if_enabled(
        self,
        revision: TaskRevision | None = None,
    ) -> SidecarCheckerWorkflow | None:
        """Initialize `<session>/subworkflows/sidecar-checker/` at 0 LLM tokens when `Checker` is enabled.

        Called by `TaskDefaultWorkflow.run_workflow` upon task activation and across task/overlay
        revision hooks so `sidecar-checker` (`checker-1` sleeping) is immediately visible in the
        left sidebar without spawning any LLM CLI process until a blind review is requested.
        """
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
        except TimeoutError as timeout_err:
            logger.warning(
                "Pre-warming `sidecar-checker` timed out ({}); parent session continues and "
                "`sidecar-checker` will retry lazily on the first blind review.",
                timeout_err,
            )
            notify_fn = getattr(self.parent, "request_watchdog_review", None)
            if callable(notify_fn):
                notify_fn(
                    f"sidecar_checker_startup_timeout: {timeout_err}",
                    urgent=False,
                )
            return None
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling() == 0 and self._is_stopping():
                return None
            raise

    async def _stop_and_reclaim_if_disabled(self, *, reason: str) -> None:
        """Stop an idle attached `SidecarCheckerWorkflow` on zero quota and reclaim empty shells."""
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

    async def ensure_started(
        self,
        *,
        allow_natural_completion: bool = False,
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
                await self.sync_with_parent(revision)
                return self.subworkflow

            submission = build_checker_sidecar_submission(self.parent, revision)
            prompts_dirs = self.resolve_parent_prompts()
            ready_event = asyncio.Event()

            def configure(sub_base: BaseWorkflow) -> None:
                assert isinstance(sub_base, SidecarCheckerWorkflow)
                sub_base.attached_parent = self.parent
                sub_base.attached_ready = ready_event
                sub_base.team_quotas.cached_standby_targets = (
                    self.parent.team_quotas.cached_standby_targets
                )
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
            return started_subworkflow

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize `TaskRevision`, role quotas, model exhaustion, and overlay prompts."""
        async with self.sync_lock:
            sub_wf = self.subworkflow
            if sub_wf is None or sub_wf.shutting_down or self.closing:
                return
            active_rev = revision or self.parent.task.current_task
            if active_rev is not None:
                prompts_dirs = self.resolve_parent_prompts()
                if prompts_dirs != self.synced_prompts_dirs:
                    sub_wf.parent_prompts_dirs = prompts_dirs
                    self.synced_prompts_dirs = prompts_dirs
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
            await sub_wf.agent_scheduler.sync_exhaustion_from(self.parent.agent_scheduler)
            await sub_wf.retire_over_quota_idle_checkers(sync_tools=True)
            await sub_wf.notify_checker_pool_waiters()
            sub_wf.publish_agent_states()
            await sync_workflow_sidebar_panes(sub_wf)

    async def acquire_checker(
        self,
        *,
        author: BaseAgent | None = None,
        allow_natural_completion: bool = False,
    ) -> CheckerAgent:
        """Lease a cross-family `CheckerAgent` from `SidecarCheckerWorkflow`'s single-owner pool."""
        sub_wf = await self.ensure_started(allow_natural_completion=allow_natural_completion)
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

    async def execute_with_failover[T](
        self,
        *,
        author: BaseAgent | None,
        run_fn: Callable[[CheckerAgent], Any],
        allow_natural_completion: bool = False,
    ) -> tuple[CheckerAgent, T]:
        """Run `run_fn(checker)` with local fresh-session respawn, transient retry, and quota failover."""
        checker, result, _, _ = await self.execute_with_failover_timed(
            author=author,
            queue_started_clock=self.parent.sample_active_work_clock(),
            candidate_ids=(),
            run_fn=run_fn,
            allow_natural_completion=allow_natural_completion,
        )
        return checker, result

    async def execute_with_failover_timed[T](
        self,
        *,
        author: BaseAgent | None,
        queue_started_clock: float,
        candidate_ids: Sequence[str],
        run_fn: Callable[[CheckerAgent], Any],
        allow_natural_completion: bool = False,
    ) -> tuple[CheckerAgent, T, float, float]:
        """Run `run_fn(checker)` while strictly splitting lock-queue wait from active blind-review seconds."""
        sub_wf = await self.ensure_started(allow_natural_completion=allow_natural_completion)
        credited_queue_s = 0.0
        wait_cursor = queue_started_clock
        active_review_s = 0.0

        def _on_acquired(_checker: CheckerAgent) -> None:
            nonlocal credited_queue_s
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
        """Append `review_durations.jsonl` and notify urgent Watchdog anomaly on fast-approval streaks."""
        sub_wf = self.subworkflow
        if sub_wf is None:
            return
        non_base = [v for v in check.verdicts if v.exploration_item_id != BASELINE_ID]
        if non_base:
            sub_wf.append_review_duration_record(
                review_kind="publication",
                checker=checker,
                active_seconds=elapsed_seconds,
                approved=all(v.approved for v in non_base),
                candidates=[s.exploration_id for s in specs],
                queue_wait_seconds=queue_wait_seconds,
            )
            if (
                all(v.approved for v in non_base)
                and elapsed_seconds < FAST_APPROVAL_SECONDS_THRESHOLD
            ):
                self.fast_approval_streak += 1
                if self.fast_approval_streak >= FAST_APPROVAL_DRIFT_STREAK:
                    notify_fn = getattr(self.parent, "request_watchdog_review", None)
                    if callable(notify_fn):
                        notify_fn(
                            f"Checker fast-approval streak ({self.fast_approval_streak} approvals under "
                            f"{FAST_APPROVAL_SECONDS_THRESHOLD:.0f}s); audit recent `mature` nodes for rubber-stamp drift.",
                            urgent=True,
                        )
            else:
                self.fast_approval_streak = 0


def build_checker_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission:
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow` strictly within authorized `team_roles`."""
    parent_sub = revision.task_submission
    effective_roles = parent.team_quotas.effective_revision_roles(revision)
    required_roles = set(getattr(parent, "required_team_role_names", ()))
    default_harness = canonical_harness_name(parent.default_agent_config.harness)
    checker_allocs = derive_checker_sidecar_allocations(
        effective_roles,
        default_harness=default_harness,
        checker_required=("Checker" in required_roles),
        avoid_opus=is_kernel_inference_or_rsi_task(
            workflow_name=parent.workflow_name,
            knowledge=getattr(parent, "knowledge", ()),
            skills=getattr(parent, "skills", ()),
            goal=parent_sub.goal,
            task_comments=parent_sub.task_comments,
        ),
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
