# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` onto parent workflows."""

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
from forersi.agent_runtimes.saved_transcript import list_saved_member_transcript_files
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation, infer_model_family
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.seat_roster import (
    KERNEL_INFERENCE_OR_RSI_KEYWORDS,
    MAX_ON_DEMAND_PARALLEL_CHECKERS,
    derive_checker_sidecar_allocations,
)
from forersi.workflow_runtimes.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.subworkflows import (
    reclaim_disabled_subworkflow_if_empty,
    subworkflows_directory,
)
from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission
from forersi.workflow_runtimes.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
)
from forersi.workflow_runtimes.workspace_provisioning import remove_provisioned_workspace

from .checker import (
    CheckerAgent,
    ConclusionValidator,
    KnowledgeCheckVerdict,
    KnowledgeReviewSpec,
    PublicationCandidateSpec,
    PublicationCheck,
    provision_verification_workspace,
)
from .workflow import SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow
    from forersi.workflow_runtimes.workgroup import Workgroup

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
REVIEW_DURATIONS_FILENAME = "review_durations.jsonl"
FAST_APPROVAL_SECONDS_THRESHOLD = 45.0
FAST_APPROVAL_DRIFT_STREAK = 3
MAX_FRESH_CHECKER_RESPAWNS = 1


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
        self.lease_lock = asyncio.Lock()
        self.pool_condition = asyncio.Condition(self.lease_lock)
        self.busy_checkers: set[CheckerAgent] = set()
        self._unconstructed_spawns = 0
        self.synced_revision_number = -1
        self.synced_checker_allocations: tuple[AgentAllocation, ...] = ()
        self.synced_prompts_dirs: tuple[Path, ...] = ()
        self.verification_seq = 0
        self.fast_approval_streak = 0
        self.closing = False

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

        Called by `ExplorerPoolDriver.execute_blind_check_step`. Always removes temporary read-only
        verification workspaces on exit and wakes `Watchdog` if repeated `<45s` approvals suggest
        rubber-stamp drift:

            ensure_started() + sync_with_parent()
                --> provision isolated verification checkout(s) for #0..#N
                --> execute_with_failover(acquire cross-family Checker -> verify_publication_batch)
                --> record_review_duration() --> remove verification checkout(s) in finally
        """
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

            t0 = monotonic()
            checker, check = await self.execute_with_failover(
                author=author,
                run_fn=lambda c: c.verify_publication_batch(
                    enriched_specs,
                    validate_conclusion_fn=self.validate_conclusion_fn,
                ),
            )
            elapsed_s = round(monotonic() - t0, 3)
            self.record_review_duration(checker, enriched_specs, check, elapsed_s)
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
        await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)
        checker, decision = await self.execute_with_failover(
            author=explorer,
            run_fn=lambda c: c.verify_reference_adoption(plan_summary),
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
        await self.ensure_started()
        await self.sync_with_parent(self.parent.task.current_task)
        checker, verdict = await self.execute_with_failover(
            author=author,
            run_fn=lambda c: c.verify_knowledge_turn(spec),
        )
        return verdict, checker.get_full_name(), checker.agent_runtime.agent_config.model

    async def close(self, *, completed: bool = False) -> None:
        """Shut down the resident `SidecarCheckerWorkflow` cleanly when parent exits."""
        self.closing = True
        sub_wf = self.subworkflow
        if sub_wf is not None:
            sub_wf.attached_close_event.set()
            if completed:
                sub_wf.notify_operator_interrupt()
            else:
                sub_wf.request_operator_stop("Parent session closing")
        if self.runner_task is not None and not self.runner_task.done():
            with suppress(TimeoutError, asyncio.CancelledError, OSError, RuntimeError):
                await asyncio.wait_for(self.runner_task, timeout=10.0)
            if not self.runner_task.done():
                self.runner_task.cancel()
                await asyncio.gather(self.runner_task, return_exceptions=True)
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
        if (
            active_rev is None
            or self.closing
            or self.parent.shutting_down
            or self.parent.stop_requested.is_set()
            or self.parent.task.should_stop
        ):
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
        return await self.ensure_started()

    async def _stop_and_reclaim_if_disabled(self, *, reason: str) -> None:
        """Stop an idle attached `SidecarCheckerWorkflow` on zero quota and reclaim empty shells."""
        async with self.start_lock:
            async with self.pool_condition:
                if self.busy_checkers or self._unconstructed_spawns > 0:
                    return
            sub_wf = self.subworkflow
            runner_task = self.runner_task
            if sub_wf is not None:
                sub_wf.attached_close_event.set()
                sub_wf.request_operator_stop(reason)
            if runner_task is not None and not runner_task.done():
                with suppress(TimeoutError, asyncio.CancelledError, OSError, RuntimeError):
                    await asyncio.wait_for(runner_task, timeout=10.0)
                if not runner_task.done():
                    runner_task.cancel()
                    await asyncio.gather(runner_task, return_exceptions=True)
            self.runner_task = None
            self.subworkflow = None
            self.synced_revision_number = -1
            self.synced_checker_allocations = ()
            self.synced_prompts_dirs = ()
            await reclaim_disabled_subworkflow_if_empty(
                self.parent.session_directory,
                ATTACHED_SIDECAR_NAME,
                terminal_session_name=(
                    self.parent.terminal_session_name if self.parent.active_workspace_id else None
                ),
            )

    async def ensure_started(self) -> SidecarCheckerWorkflow:
        """Start or reuse `<session>/subworkflows/sidecar-checker/` at 0 idle LLM tokens."""
        async with self.start_lock:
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

            self.closing = False
            submission = build_checker_sidecar_submission(self.parent, revision)
            prompts_dirs = self.resolve_parent_prompts()

            def configure(sub_base: BaseWorkflow) -> None:
                assert isinstance(sub_base, SidecarCheckerWorkflow)
                sub_base.attached_parent = self.parent
                sub_base.cached_standby_targets = self.parent.cached_standby_targets
                sub_base.parent_prompts_dirs = prompts_dirs
                self.subworkflow = sub_base

            existing_record = (
                subworkflows_directory(self.parent.session_directory)
                / ATTACHED_SIDECAR_NAME
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            self.runner_task = asyncio.create_task(
                self.parent.run_subworkflow(
                    SidecarCheckerWorkflow,
                    task=submission,
                    name=ATTACHED_SIDECAR_NAME,
                    resume=True if existing_record.is_file() else None,
                    configure_workflow=configure,
                )
            )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 30.0
            while True:
                if self.subworkflow is not None and self.subworkflow.attached_ready.is_set():
                    break
                if self.runner_task.done():
                    self.runner_task.result()
                    raise RuntimeError("`sidecar-checker` exited before becoming ready.")
                if loop.time() >= deadline:
                    raise TimeoutError("Timed out waiting for `sidecar-checker` startup.")
                await asyncio.sleep(0.02)

            assert self.subworkflow is not None
            self.synced_revision_number = revision.revision_number
            self.synced_checker_allocations = tuple(
                submission.agent_team.roles.get(CheckerAgent.role_name, ())
            )
            self.synced_prompts_dirs = prompts_dirs
            await self.sync_with_parent(revision)
            return self.subworkflow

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
                    sub_wf.cached_standby_targets = self.parent.cached_standby_targets
                    effective = await sub_wf.with_standby_harness_allocations(
                        sub_wf.effective_team_roles(new_sub.agent_team.roles),
                        constraints=active_rev.task_submission.constraints,
                    )
                    if not any(a.quota != 0 for a in next_checker_allocs):
                        zeroed_checkers = [
                            a.model_copy(update={"quota": 0})
                            for a in (
                                next_checker_allocs or effective.get(CheckerAgent.role_name, ())
                            )
                        ]
                        effective[CheckerAgent.role_name] = zeroed_checkers or [
                            AgentAllocation(
                                model=self.parent.config.entry_model or "gpt-5.4",
                                effort=self.parent.config.entry_effort or "medium",
                                quota=0,
                            )
                        ]
                    async with sub_wf.agent_scheduler.role_quota_update(
                        effective,
                        auto_compact_tokens=new_sub.agent_team.effective_auto_compact_tokens,
                        elastic_slots=new_sub.agent_team.elastic_slots,
                    ):
                        sub_wf.task.publish_task(new_sub)
                    self.synced_revision_number = active_rev.revision_number
                    self.synced_checker_allocations = next_checker_allocs
            await sub_wf.agent_scheduler.sync_exhaustion_from(self.parent.agent_scheduler)
            if (
                group := sub_wf.workgroups.workgroups_by_name.get(sub_wf.checker_workgroup_name)
            ) is not None:
                await self._retire_over_quota_idle_checkers(sub_wf, group, sync_tools=True)
            sub_wf.publish_agent_states()
            await sync_workflow_sidebar_panes(sub_wf)

    async def _retire_over_quota_idle_checkers(
        self,
        sub_wf: SidecarCheckerWorkflow,
        group: Workgroup,
        *,
        sync_tools: bool = False,
    ) -> bool:
        """Retire over-quota idle/unspawned `CheckerAgent` seats via `LeadCheckerPoolWorkflow`."""
        async with self.pool_condition:
            busy_snapshot = frozenset(self.busy_checkers)
        mutated = await sub_wf.retire_over_quota_workgroup_seats(
            group.workgroup_name,
            CheckerAgent,
            exclude_members=busy_snapshot,
            sync_extra_tools=sync_tools,
            persist_checkpoint=False,
        )
        if mutated:
            await sub_wf.record_active_checker_seats()
        return mutated

    async def acquire_checker(self, *, author: BaseAgent | None = None) -> CheckerAgent:
        """Lease a cross-family `CheckerAgent` up to active `Checker` quota."""
        sub_wf = await self.ensure_started()
        author_family: str | None = None
        if author is not None:
            cfg = author.agent_runtime.agent_config
            author_family = infer_model_family(canonical_harness_name(cfg.harness), cfg.model)

        group = sub_wf.workgroups.ensure(sub_wf.checker_workgroup_name)
        while True:
            await group.reactivate_members(sub_wf)
            await self._retire_over_quota_idle_checkers(sub_wf, group)
            evict_same_family: CheckerAgent | None = None
            async with self.pool_condition:
                candidates = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if m not in self.busy_checkers
                    and not m.is_starting
                    and not m.agent_runtime.closed
                    and m.state.is_dispatchable_idle
                ]
                cross_family_idle = (
                    next(
                        (
                            m
                            for m in candidates
                            if infer_model_family(
                                canonical_harness_name(m.agent_runtime.agent_config.harness),
                                m.agent_runtime.agent_config.model,
                            )
                            != author_family
                        ),
                        None,
                    )
                    if author_family is not None
                    else (candidates[0] if candidates else None)
                )
                if cross_family_idle is not None:
                    self.busy_checkers.add(cross_family_idle)
                    return cross_family_idle

                max_cap = sub_wf.agent_scheduler.max_concurrent_role(CheckerAgent)
                live_members = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if not m.agent_runtime.closed and not m.state.is_terminal
                ]
                current_count = len(live_members) + self._unconstructed_spawns
                can_spawn = max_cap == "unlimited" or current_count < max(1, int(max_cap))
                if author_family is not None:
                    sched = sub_wf.agent_scheduler
                    has_cross_slot = sched.has_healthy_cross_family_slot(
                        CheckerAgent, author_family
                    )
                    if can_spawn and sched.has_free_cross_family_slot(CheckerAgent, author_family):
                        self._unconstructed_spawns += 1
                    else:
                        has_live_cross = any(
                            infer_model_family(
                                canonical_harness_name(m.agent_runtime.agent_config.harness),
                                m.agent_runtime.agent_config.model,
                            )
                            != author_family
                            for m in live_members
                        )
                        if has_live_cross or (self._unconstructed_spawns > 0 and has_cross_slot):
                            await self.pool_condition.wait()
                            continue
                        if not can_spawn and candidates and has_cross_slot:
                            evict_same_family = candidates[0]
                            self.busy_checkers.add(evict_same_family)
                        elif candidates:
                            chosen = candidates[0]
                            self.busy_checkers.add(chosen)
                            return chosen
                        elif not can_spawn:
                            await self.pool_condition.wait()
                            continue
                        else:
                            self._unconstructed_spawns += 1
                else:
                    if not can_spawn:
                        await self.pool_condition.wait()
                        continue
                    self._unconstructed_spawns += 1

            if evict_same_family is not None:
                try:
                    await self._retire_faulted_checker_seat(sub_wf, evict_same_family)
                finally:
                    async with self.pool_condition:
                        self.busy_checkers.discard(evict_same_family)
                        self.pool_condition.notify_all()
                continue

            constructed_holder: list[CheckerAgent] = []
            unconstructed_claimed = False

            def _claim_constructed(
                member: CheckerAgent,
                holder: list[CheckerAgent] = constructed_holder,
            ) -> None:
                nonlocal unconstructed_claimed
                holder.append(member)
                self.busy_checkers.add(member)
                if not unconstructed_claimed:
                    unconstructed_claimed = True
                    self._unconstructed_spawns = max(0, self._unconstructed_spawns - 1)

            created: CheckerAgent | None = None
            try:
                created = await sub_wf.agent_scheduler.create_agent(
                    agent_class=CheckerAgent,
                    workgroup=group,
                    workflow=sub_wf,
                    workspace_id=sub_wf.active_workspace_id or "",
                    is_entry_agent=False,
                    preferred_exclude_family=author_family,
                    on_constructed=_claim_constructed,
                )
            except BaseException:
                async with self.pool_condition:
                    for stale_member in constructed_holder:
                        self.busy_checkers.discard(stale_member)
                    self.pool_condition.notify_all()
                raise
            finally:
                async with self.pool_condition:
                    if not unconstructed_claimed:
                        self._unconstructed_spawns = max(0, self._unconstructed_spawns - 1)
                    if created is not None:
                        self.busy_checkers.add(created)
                    self.pool_condition.notify_all()
                if created is not None:
                    await sub_wf.record_active_checker_seats()
            assert created is not None
            return created

    async def release_checker(self, checker: CheckerAgent) -> None:
        """Release a leased `CheckerAgent` and wake queued verification callers."""
        became_idle = False
        async with self.pool_condition:
            self.busy_checkers.discard(checker)
            became_idle = not self.busy_checkers and self._unconstructed_spawns == 0
            self.pool_condition.notify_all()
        if (
            became_idle
            and not self.closing
            and self.subworkflow is not None
            and not any(a.quota != 0 for a in self.synced_checker_allocations)
        ):
            await self.ensure_ready_if_enabled()

    async def _retire_faulted_checker_seat(
        self,
        sub_wf: SidecarCheckerWorkflow,
        checker: CheckerAgent,
    ) -> None:
        """Archive `checker`'s usage/transcript and rotate its seat name onto a fresh successor."""
        with suppress(OSError, ValueError):
            sub_wf.record_member_turn_usage(checker)
        prior_name = checker.agent_name
        checker_group = checker.workgroup
        next_name = checker_group.allocate_successor_member_name(prior_name)
        if prior_name in checker_group.agents:
            await checker_group.discard_member(checker, forget_saved_name=True)
        if next_name not in checker_group.saved_member_names:
            checker_group.saved_member_names.append(next_name)
        if sub_wf.checkpoint.checker_name in (None, prior_name):
            sub_wf.checkpoint.checker_name = next_name
        await sub_wf.record_active_checker_seats()

    async def execute_with_failover[T](
        self,
        *,
        author: BaseAgent | None,
        run_fn: Callable[[CheckerAgent], Any],
    ) -> tuple[CheckerAgent, T]:
        """Run `run_fn(checker)` with local fresh-session respawn, transient retry, and quota failover."""
        sub_wf = await self.ensure_started()
        attempts = 0
        fresh_respawns = 0
        while True:
            checker: CheckerAgent | None = None
            try:
                checker = await self.acquire_checker(author=author)
                result: T = await run_fn(checker)
                return checker, result
            except AgentTransientTurnError as transient_err:
                attempts += 1
                if checker is not None and (
                    checker.agent_runtime.closed or checker.state.is_terminal
                ):
                    await self._retire_faulted_checker_seat(sub_wf, checker)
                if attempts >= sub_wf.config.max_attempts:
                    if (
                        fresh_respawns < MAX_FRESH_CHECKER_RESPAWNS
                        and not self.closing
                        and not sub_wf.shutting_down
                        and not sub_wf.stop_requested.is_set()
                        and is_conversation_local_turn_fault(
                            transient_err,
                            model_verified=(
                                checker.ensure_model_verified_from_history()
                                if checker is not None
                                else True
                            ),
                            include_exhausted_transient=True,
                        )
                    ):
                        fresh_respawns += 1
                        attempts = 0
                        if checker is not None:
                            await self._retire_faulted_checker_seat(sub_wf, checker)
                        logger.warning(
                            "Checker transient recovery exhausted on {}; archived session and respawning a fresh blank-slate Checker once: {}",
                            checker.get_full_name() if checker is not None else "sidecar-checker",
                            transient_err,
                        )
                        continue
                    raise
                await asyncio.sleep(2.0)
            except AgentQuotaExhaustedError as quota_err:
                exhausted_checker = checker or (
                    quota_err.agent if isinstance(quota_err.agent, CheckerAgent) else None
                )
                before_replace: Callable[[], Any] | None = None
                if exhausted_checker is not None:

                    async def assign_checker_successor(
                        target_checker: CheckerAgent = exhausted_checker,
                    ) -> None:
                        prior_name = target_checker.agent_name
                        checker_group = target_checker.workgroup
                        prior_files = target_checker.agent_runtime.conversation_files() or tuple(
                            await asyncio.to_thread(
                                list_saved_member_transcript_files,
                                sub_wf.session_directory,
                                checker_group.workgroup_name,
                                prior_name,
                            )
                        )
                        if prior_name not in checker_group.agents and not prior_files:
                            return
                        checker_group.consume_saved_member_name(prior_name)
                        if prior_name not in checker_group.agents and prior_files:
                            full_key = target_checker.get_full_name()
                            checker_group.retired_records[full_key] = tuple(
                                dict.fromkeys(
                                    (*checker_group.retired_records.get(full_key, ()), *prior_files)
                                )
                            )
                        next_name = checker_group.allocate_successor_member_name(prior_name)
                        if next_name not in checker_group.saved_member_names:
                            checker_group.saved_member_names.append(next_name)
                        if sub_wf.checkpoint.checker_name in (None, prior_name):
                            sub_wf.checkpoint.checker_name = next_name

                    before_replace = assign_checker_successor

                live_to_discard = (
                    exhausted_checker
                    if (
                        exhausted_checker is not None
                        and exhausted_checker.agent_name in exhausted_checker.workgroup.agents
                    )
                    else None
                )
                if not await sub_wf.resolve_quota_exhaustion(
                    live_to_discard,
                    quota_err,
                    required_roles=(CheckerAgent,),
                    sync_target_scheduler=self.parent.agent_scheduler,
                    before_replace=before_replace,
                ):
                    raise
                await sub_wf.record_active_checker_seats()
            except RuntimeError as rt_err:
                workflow_stopping = (
                    self.closing or sub_wf.shutting_down or sub_wf.stop_requested.is_set()
                )
                if is_closed_runtime_turn_race(
                    rt_err,
                    checker,
                    workflow_stopping=workflow_stopping,
                ):
                    if checker is not None and checker.agent_name in checker.workgroup.agents:
                        await checker.workgroup.discard_member(checker)
                    continue
                verified = (
                    checker.ensure_model_verified_from_history() if checker is not None else True
                )
                if not workflow_stopping and is_conversation_local_turn_fault(
                    rt_err,
                    model_verified=verified,
                ):
                    if checker is not None:
                        await self._retire_faulted_checker_seat(sub_wf, checker)
                    if fresh_respawns < MAX_FRESH_CHECKER_RESPAWNS:
                        fresh_respawns += 1
                        logger.warning(
                            "Checker {} encountered local session/submission fault; archived usage and retrying once in a fresh zero-context Checker session: {}",
                            checker.get_full_name() if checker is not None else "sidecar-checker",
                            rt_err,
                        )
                        continue
                raise
            finally:
                if checker is not None:
                    await self.release_checker(checker)

    def record_review_duration(
        self,
        checker: CheckerAgent,
        specs: Sequence[PublicationCandidateSpec],
        check: PublicationCheck,
        elapsed_seconds: float,
    ) -> None:
        """Append `review_durations.jsonl` and notify urgent Watchdog anomaly on fast-approval streaks."""
        sub_wf = self.subworkflow
        if sub_wf is None:
            return
        non_base = [v for v in check.verdicts if v.exploration_item_id != BASELINE_ID]
        if non_base:
            log_path = sub_wf.workflow_runtime_directory / REVIEW_DURATIONS_FILENAME
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            row = {
                "timestamp": datetime.now(UTC).isoformat(),
                "checker": checker.get_full_name(),
                "model": checker.agent_runtime.agent_config.model,
                "candidates": [s.exploration_id for s in specs],
                "elapsed_seconds": elapsed_seconds,
                "all_approved": all(v.approved for v in non_base),
            }
            with suppress(OSError), log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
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


def _is_kernel_inference_or_rsi_task(
    parent: TaskPoolWorkflow,
    submission: TaskSubmission,
) -> bool:
    """Return `True` when `parent` or `submission` targets kernels, LLM serving, or RSI evolution."""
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
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow` strictly within authorized `team_roles`."""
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
