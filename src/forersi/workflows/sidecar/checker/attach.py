# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Resident companion `AttachedCheckerSidecar` mounting `SidecarCheckerWorkflow` onto task workflows."""

from __future__ import annotations

import asyncio
import shutil
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage_store import TokenUsage
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.agent_scheduler import (
    AgentAllocation,
    infer_model_family,
)
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    BaseAgent,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission

from .agents.checker import CheckerAgent, PublicationCandidateSpec
from .agents.checker.tools import ConclusionValidator
from .agents.verifier import VerifierAgent
from .subflows.checker_subflow import provision_verification_workspace
from .workflow import SidecarCheckerWorkflow

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "ATTACHED_SIDECAR_NAME",
    "AttachedCheckerSidecar",
    "build_checker_sidecar_submission",
]

ATTACHED_SIDECAR_NAME = "sidecar-checker"
MAX_PUBLICATION_BATCH_SIZE = 4
BATCH_COALESCE_WINDOW_SECONDS = 2.0


@dataclass(slots=True)
class PendingPublicationRequest:
    """One candidate awaiting blind `Checker` batch verification after passing Step-1 `Verifier`."""

    author: BaseAgent
    spec: PublicationCandidateSpec
    future: asyncio.Future[tuple[dict[str, Any] | None, bool]] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class AttachedCheckerSidecar:
    """Mount and drive `SidecarCheckerWorkflow` under `<session>/subworkflows/sidecar-checker/`.

    Verification pipeline:
        `review_reference_adoption` / `#0` `review_publication`
            --> fast 1-step blind cross-family `Checker` review
        candidate `#1+` `review_publication` (`publish=True` or `is_finish=True`)
            --> Step 1: warm `VerifierAgent` inside isolated `<sidecar>/workspaces/<n>-verify-node-<id>/`
                  +-- `passed=False` --> bounce immediately in 1 turn (`approved=False`)
                  +-- `passed=True`  --> enqueue onto coalesced Step 2 blind `Checker` batch queue
            --> Step 2: fresh-context cross-family `CheckerAgent` (`reset_conversation`)
                  --> two-phase `stage_task_stop` / `commit_publication_check` / `apply_task_stop`
    """

    def __init__(
        self,
        parent: TaskPoolWorkflow,
        workspace_id: str,
        *,
        parent_prompts_getter: Callable[[], Sequence[Path]] | None = None,
        conversation_records_getter: Callable[[], dict[str, tuple[str, tuple[Path, ...]]]]
        | None = None,
        active_concluders_checker: Callable[[], bool] | None = None,
        validate_conclusion_fn: ConclusionValidator | None = None,
    ) -> None:
        """Bind `parent` task workflow hooks and initialize lazy sidecar runner state."""
        self.parent = parent
        self.workspace_id = workspace_id
        self.parent_prompts_getter = parent_prompts_getter
        self.conversation_records_getter = conversation_records_getter
        self.active_concluders_checker = active_concluders_checker
        self.validate_conclusion_fn = validate_conclusion_fn

        self.subworkflow: SidecarCheckerWorkflow | None = None
        self.runner_task: asyncio.Task[SubworkflowResult] | None = None
        self.start_lock = asyncio.Lock()
        self.verifier_lock = asyncio.Lock()
        self.checker_lock = asyncio.Lock()

        self.pending_publications: deque[PendingPublicationRequest] = deque()
        self.batch_event = asyncio.Event()
        self.concluder_progress_event = asyncio.Event()
        self.batch_worker_task: asyncio.Task[None] | None = None
        self.synced_revision_number: int = -1
        self.synced_prompts_dirs: tuple[Path, ...] = ()
        self.closing = False

    def notify_concluder_progress(self) -> None:
        """Wake the batch coalescer immediately when a sibling Explorer finishes concluding."""
        self.concluder_progress_event.set()

    async def ensure_started(self) -> SidecarCheckerWorkflow:
        """Lazily launch `<session>/subworkflows/sidecar-checker/` on first verification demand."""
        async with self.start_lock:
            revision = self.parent.task.current_task
            if revision is None:
                raise RuntimeError(
                    "Cannot start `sidecar-checker` before a TaskRevision is active."
                )

            if (
                self.subworkflow is not None
                and self.runner_task is not None
                and not self.runner_task.done()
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
                if sub_base.task.recorded_stop is not None:
                    sub_base.task.clear_stop()
                if sub_base.prior_state == WorkflowState.COMPLETED:
                    sub_base.prior_state = WorkflowState.STOPPED
                self.subworkflow = sub_base

            self.runner_task = asyncio.create_task(
                self.parent.run_subworkflow(
                    SidecarCheckerWorkflow,
                    task=submission,
                    name=ATTACHED_SIDECAR_NAME,
                    configure_workflow=configure,
                )
            )
            while True:
                if self.subworkflow is not None and self.subworkflow.attached_ready.is_set():
                    break
                if self.runner_task.done():
                    self.runner_task.result()
                    raise RuntimeError("`sidecar-checker` exited before becoming ready.")
                await asyncio.sleep(0.02)

            assert self.subworkflow is not None
            self.synced_revision_number = revision.revision_number
            self.synced_prompts_dirs = prompts_dirs
            if self.batch_worker_task is None or self.batch_worker_task.done():
                self.batch_worker_task = asyncio.create_task(self.run_publication_batch_worker())
            return self.subworkflow

    async def sync_with_parent(self, revision: TaskRevision | None = None) -> None:
        """Synchronize `TaskRevision`, role allocations, and overlay prompt directories onto `subworkflow`."""
        sub_wf = self.subworkflow
        if sub_wf is None or sub_wf.shutting_down or self.closing:
            return
        sub_wf.agent_scheduler.exhausted_models.update(self.parent.agent_scheduler.exhausted_models)
        active_rev = revision or self.parent.task.current_task
        if active_rev is None:
            return
        prompts_dirs = self.resolve_parent_prompts()
        prompts_changed = prompts_dirs != self.synced_prompts_dirs
        if prompts_changed:
            sub_wf.parent_prompts_dirs = prompts_dirs
            self.synced_prompts_dirs = prompts_dirs
            for member in (
                *sub_wf.agent_scheduler.active_agents,
                *sub_wf.agent_scheduler.dormant_agents,
            ):
                if (
                    isinstance(member, (VerifierAgent, CheckerAgent))
                    and member.state != AgentState.RUNNING
                ):
                    member.refresh_system_prompt()

        if active_rev.revision_number != self.synced_revision_number:
            new_sub = build_checker_sidecar_submission(self.parent, active_rev)
            sub_wf.cached_standby_targets = self.parent.cached_standby_targets
            effective_roles = await sub_wf.with_standby_harness_allocations(
                sub_wf.effective_team_roles(new_sub.agent_team.roles),
                constraints=active_rev.task_submission.constraints,
            )
            async with sub_wf.agent_scheduler.role_quota_update(
                effective_roles,
                context_window_tokens=new_sub.agent_team.effective_context_window_tokens,
                auto_compact_percent=new_sub.agent_team.effective_auto_compact_percent,
                elastic_slots=new_sub.agent_team.elastic_slots,
            ):
                sub_wf.task.publish_task(new_sub)
            self.synced_revision_number = active_rev.revision_number
            await self.reconcile_idle_members()

    async def reconcile_idle_members(self) -> None:
        """Close idle `Verifier`/`Checker` members whose model/config no longer matches active quota."""
        sub_wf = self.subworkflow
        if sub_wf is None or sub_wf.shutting_down:
            return
        revision = self.parent.task.current_task
        if revision is not None and revision.revision_number != self.synced_revision_number:
            await self.sync_with_parent(revision)
            return
        for group_name in (sub_wf.lead_workgroup_name, sub_wf.checker_workgroup_name):
            group = sub_wf.workgroups.workgroups_by_name.get(group_name)
            if (
                group is not None
                and group.agents
                and not any(m.state == AgentState.RUNNING for m in group.agents.values())
                and not sub_wf.agent_scheduler.can_reuse_workgroup(group)
            ):
                await group.close_members()

    async def review_reference_adoption(
        self,
        explorer: BaseAgent,
        plan_summary: str,
    ) -> tuple[bool, str, str, str | None]:
        """Run a fast 1-step blind `Checker` audit on a `--reference` adoption plan.

        Returns `(approved, reason, checker_name, checker_model)`.
        """
        sub_wf = await self.ensure_started()
        revision = self.parent.task.current_task
        assert revision is not None
        author_family = agent_model_family(explorer)

        async with self.checker_lock:
            usage_before = sub_wf.collect_usage().total
            try:
                checker, verdict = await self.run_distinct_checker_turn(
                    sub_wf,
                    prefer_exclude_family=author_family,
                    invoke=lambda active_checker: active_checker.review_reference_adoption(
                        target_session_dir=self.parent.session_directory,
                        revision=revision,
                        plan_summary=plan_summary,
                        reference_sessions=self.parent.reference_sessions,
                    ),
                )
            finally:
                self.attribute_sidecar_delta(sub_wf, usage_before, (BASELINE_ID,))
            checker_model, _ = checker.agent_runtime.model_selection()
            approved, reason = verdict
            return approved, reason, checker.agent_name, checker_model

    async def review_publication(
        self,
        explorer: BaseAgent,
        item_id: str,
        conclusion: str,
        *,
        publish: bool,
        is_finish: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Verify `item_id` via adaptive 1-step (`#0`) or 2-step (`Verifier -> Checker` for `#1+`) gate."""
        if self.parent.task.should_stop or self.parent.shutting_down:
            return None, False

        sub_wf = await self.ensure_started()
        is_baseline = item_id == BASELINE_ID
        probe_summary: str | None = None

        if not is_baseline and (publish or is_finish):
            probe_decision = await self.run_candidate_verifier_step(
                sub_wf,
                item_id=item_id,
                conclusion=conclusion,
                publish=publish,
                is_finish=is_finish,
            )
            if probe_decision is None:
                return None, False
            if not probe_decision.passed:
                return (
                    {
                        "approved": False,
                        "made_progress": False,
                        "adopted_conditions": [],
                        "invalidate_measurements": probe_decision.invalidate_measurements,
                        "reason": f"[Verifier probe] {probe_decision.probe_summary}",
                    },
                    False,
                )
            probe_summary = probe_decision.probe_summary

        req = PendingPublicationRequest(
            author=explorer,
            spec=PublicationCandidateSpec(
                item_id=item_id,
                publish=publish,
                is_finish=is_finish,
                is_baseline=is_baseline,
                conclusion=conclusion,
                probe_summary=probe_summary,
            ),
        )
        self.pending_publications.append(req)
        self.batch_event.set()
        return await req.future

    async def close(self) -> None:
        """Drain or cancel pending review futures and shut down the resident `SidecarCheckerWorkflow`."""
        self.closing = True
        self.batch_event.set()
        self.concluder_progress_event.set()
        while self.pending_publications:
            req = self.pending_publications.popleft()
            if not req.future.done():
                req.future.set_result((None, False))
        if self.batch_worker_task is not None:
            if not self.batch_worker_task.done():
                self.batch_worker_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self.batch_worker_task
            self.batch_worker_task = None
        if self.subworkflow is not None:
            self.subworkflow.attached_close_event.set()
        if self.runner_task is not None:
            with suppress(asyncio.CancelledError):
                await self.runner_task
            self.runner_task = None
        self.subworkflow = None

    # ------------------------------------------------------------------
    # Internal Step-1 Verifier execution, Step-2 batch coalescing, and failover
    # ------------------------------------------------------------------

    async def run_candidate_verifier_step(
        self,
        sub_wf: SidecarCheckerWorkflow,
        *,
        item_id: str,
        conclusion: str,
        publish: bool,
        is_finish: bool,
    ):
        """Execute Step-1 isolated `VerifierAgent` probe on candidate `#1+`."""
        async with self.verifier_lock:
            if self.parent.task.should_stop or self.parent.shutting_down or self.closing:
                return None
            revision = self.parent.task.current_task
            if revision is None:
                return None
            await self.sync_with_parent(revision)
            candidate = self.parent.exploration_pool.get(item_id)
            conv_records = (
                self.conversation_records_getter()
                if self.conversation_records_getter is not None
                else {}
            )
            transient_failures = 0
            while not self.parent.task.should_stop and not self.closing:
                usage_before = sub_wf.collect_usage().total
                verify_dir = await provision_verification_workspace(sub_wf, candidate)
                try:
                    verifier = await sub_wf.ensure_verifier_member("")
                    return await verifier.verify_candidate(
                        target_session_dir=self.parent.session_directory,
                        target_pool=self.parent.exploration_pool,
                        revision=revision,
                        candidate=candidate,
                        conclusion=conclusion,
                        publish=publish,
                        is_finish=is_finish,
                        verification_workspace=verify_dir,
                        conversation_records=conv_records,
                    )
                except AgentTransientTurnError as transient_err:
                    transient_failures += 1
                    sub_wf.save_checkpoint()
                    if transient_failures >= self.parent.config.max_attempts:
                        raise
                    logger.warning(
                        "Verifier probe on #{} hit transient error ({}/{}); retrying in 15s: {}",
                        item_id,
                        transient_failures,
                        self.parent.config.max_attempts,
                        transient_err,
                    )
                    await asyncio.sleep(15.0)
                except AgentQuotaExhaustedError as quota_err:
                    self.propagate_exhausted_model(quota_err)
                    if not await sub_wf.failover_exhausted_agent(
                        quota_err,
                        required_roles=(VerifierAgent,),
                    ):
                        raise
                finally:
                    if verify_dir is not None:
                        shutil.rmtree(verify_dir, ignore_errors=True)
                    self.attribute_sidecar_delta(sub_wf, usage_before, (item_id,))
            return None

    async def run_publication_batch_worker(self) -> None:
        """Coalesce concurrent Step-2 `PublicationCheck` requests and audit them in batches."""
        while not self.closing and not self.parent.shutting_down:
            if not self.pending_publications:
                self.batch_event.clear()
                if self.pending_publications or self.closing:
                    continue
                await self.batch_event.wait()
                continue

            if (
                len(self.pending_publications) < MAX_PUBLICATION_BATCH_SIZE
                and self.active_concluders_checker is not None
                and self.active_concluders_checker()
            ):
                self.concluder_progress_event.clear()
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        self.concluder_progress_event.wait(),
                        timeout=BATCH_COALESCE_WINDOW_SECONDS,
                    )

            batch: list[PendingPublicationRequest] = []
            seen_item_ids: set[str] = set()
            while self.pending_publications and len(batch) < MAX_PUBLICATION_BATCH_SIZE:
                head = self.pending_publications[0]
                if head.spec.item_id in seen_item_ids:
                    break
                seen_item_ids.add(head.spec.item_id)
                batch.append(self.pending_publications.popleft())
            if not batch:
                continue

            await self.execute_publication_batch(batch)

    async def execute_publication_batch(
        self,
        batch: Sequence[PendingPublicationRequest],
    ) -> None:
        """Run blind cross-family `Checker` review on `batch` with two-phase `TaskStop` commit."""
        sub_wf = self.subworkflow
        revision = self.parent.task.current_task
        if sub_wf is None or revision is None or self.parent.task.should_stop or self.closing:
            for req in batch:
                if not req.future.done():
                    req.future.set_result((None, False))
            return

        async with self.checker_lock:
            await self.sync_with_parent(revision)
            specs = tuple(req.spec for req in batch)
            node_ids = tuple(req.spec.item_id for req in batch)
            author_family = next(
                (fam for req in batch if (fam := agent_model_family(req.author)) is not None),
                None,
            )
            conv_records = (
                self.conversation_records_getter()
                if self.conversation_records_getter is not None
                else {}
            )
            usage_before = sub_wf.collect_usage().total
            try:
                _, (results_by_id, stop_conf) = await self.run_distinct_checker_turn(
                    sub_wf,
                    prefer_exclude_family=author_family,
                    invoke=lambda active_checker: active_checker.review_publication_batch(
                        target_session_dir=self.parent.session_directory,
                        target_pool=self.parent.exploration_pool,
                        revision=revision,
                        specs=specs,
                        conversation_records=conv_records,
                        validate_conclusion_fn=self.validate_conclusion_fn,
                    ),
                )
            except BaseException as exc:
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
                return
            finally:
                self.attribute_sidecar_delta(sub_wf, usage_before, node_ids)

            stopped_by_checker = False
            if stop_conf is not None:
                for spec in specs:
                    verdict_row = results_by_id.get(spec.item_id)
                    if verdict_row is None or not verdict_row.get("approved"):
                        continue
                    made_prog = bool(verdict_row.get("made_progress"))
                    label = (
                        "Published mature"
                        if spec.publish
                        else ("Progress" if made_prog else "No new progress")
                    )
                    if spec.is_baseline:
                        self.parent.exploration_pool.append_record(
                            BASELINE_ID,
                            f"\n**{label}:** {verdict_row['reason']}\n",
                        )
                        self.parent.exploration_pool.update(BASELINE_ID, status="mature")
                    else:
                        self.parent.exploration_pool.update(
                            spec.item_id,
                            record_entry=f"\n**{label}:** {verdict_row['reason']}\n",
                            status="mature" if spec.publish else "retired",
                        )
                stopped_by_checker = self.parent.task.confirm_stop_condition(
                    revision,
                    stop_conf.stop_condition,
                    stop_conf.reason,
                )

            sub_wf.save_checkpoint()
            for req in batch:
                if not req.future.done():
                    req.future.set_result((results_by_id.get(req.spec.item_id), stopped_by_checker))

    async def run_distinct_checker_turn[VerdictT](
        self,
        sub_wf: SidecarCheckerWorkflow,
        *,
        prefer_exclude_family: str | None,
        invoke: Callable[[CheckerAgent], Any],
    ) -> tuple[CheckerAgent, VerdictT]:
        """Acquire a blind `CheckerAgent` (preferring a family distinct from `prefer_exclude_family`) and invoke it."""
        transient_failures = 0
        while True:
            checker = await ensure_distinct_checker_member(
                sub_wf,
                "",
                prefer_exclude_family=prefer_exclude_family,
            )
            try:
                verdict = await invoke(checker)
                return checker, verdict
            except AgentTransientTurnError as transient_err:
                transient_failures += 1
                sub_wf.save_checkpoint()
                if transient_failures >= self.parent.config.max_attempts:
                    raise
                logger.warning(
                    "Checker audit hit transient error ({}/{}); retrying in 15s: {}",
                    transient_failures,
                    self.parent.config.max_attempts,
                    transient_err,
                )
                await asyncio.sleep(15.0)
            except AgentQuotaExhaustedError as quota_err:
                self.propagate_exhausted_model(quota_err)
                if not await sub_wf.failover_exhausted_agent(
                    quota_err,
                    required_roles=(CheckerAgent,),
                ):
                    raise

    def propagate_exhausted_model(self, error: AgentQuotaExhaustedError) -> None:
        """Mirror depleted `(harness, model)` keys onto `parent.agent_scheduler` for unified tracking."""
        if error.agent is not None:
            cfg = error.agent.agent_runtime.agent_config
            self.parent.agent_scheduler.exhausted_models.add(
                (canonical_harness_name(cfg.harness), cfg.model)
            )

    def attribute_sidecar_delta(
        self,
        sub_wf: SidecarCheckerWorkflow,
        usage_before: TokenUsage,
        node_ids: Sequence[str],
    ) -> None:
        """Fold `sub_wf`'s turn token/USD delta across `node_ids` in `parent.by_node_usage`."""
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if not clean_ids or self.parent.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            delta = sub_wf.collect_usage().total.subtract(usage_before)
            if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
                return
            self.parent.ensure_node_usage_loaded()
            for nid, share in zip(clean_ids, delta.split(len(clean_ids)), strict=True):
                self.parent.by_node_usage[nid] = self.parent.by_node_usage.get(
                    nid, TokenUsage()
                ).add(share)
            self.parent.refresh_from_subworkflow_usage()

    def resolve_parent_prompts(self) -> tuple[Path, ...]:
        """Return active parent/overlay prompt directories for `checker/` and `verifier/` overrides."""
        if self.parent_prompts_getter is not None:
            return tuple(Path(p).resolve() for p in self.parent_prompts_getter())
        return tuple(Path(p).resolve() for p in self.parent.prompts_dirs)


def build_checker_sidecar_submission(
    parent: TaskPoolWorkflow,
    revision: TaskRevision,
) -> TaskSubmission:
    """Derive a budget-neutral `TaskSubmission` for `SidecarCheckerWorkflow` from `revision`."""
    parent_sub = revision.task_submission
    effective_parent_roles = parent.effective_team_roles(parent_sub.agent_team.roles)
    raw_checker_allocs = list(effective_parent_roles.get("Checker", ()))
    if not any(alloc.quota != 0 for alloc in raw_checker_allocs):
        fallback_kwargs: dict[str, object] = {"quota": 1}
        if parent.config.harness in ("pi", "codex", "claude", "agy", "antigravity"):
            fallback_kwargs["harness"] = parent.config.harness
        if parent.config.entry_model:
            fallback_kwargs["model"] = parent.config.entry_model
        if parent.config.entry_effort is not None:
            fallback_kwargs["effort"] = parent.config.entry_effort
        raw_checker_allocs = [AgentAllocation.model_validate(fallback_kwargs), *raw_checker_allocs]

    verifier_allocs = [
        alloc.model_copy(update={"quota": 1 if alloc.quota != 0 else 0})
        for alloc in raw_checker_allocs
    ]
    sidecar_team = parent_sub.agent_team.model_copy(
        update={
            "roles": {
                VerifierAgent.role_name: verifier_allocs,
                CheckerAgent.role_name: raw_checker_allocs,
            },
        }
    )
    sidecar_constraints = parent_sub.constraints.model_copy(
        update={
            "time_budget": None,
            "token_budget": None,
            "cost_budget": None,
        }
    )
    return parent_sub.model_copy(
        update={
            "agent_team": sidecar_team,
            "constraints": sidecar_constraints,
        }
    )


async def ensure_distinct_checker_member(
    sub_wf: SidecarCheckerWorkflow,
    workspace_id: str,
    *,
    prefer_exclude_family: str | None,
) -> CheckerAgent:
    """Ensure a healthy `CheckerAgent` in `checkers`, rotating idle single-family matches when diverse quota exists."""
    group = sub_wf.workgroups.ensure(sub_wf.checker_workgroup_name)
    await group.reactivate_members(sub_wf)
    if group.agents and not sub_wf.agent_scheduler.can_reuse_workgroup(group):
        await group.close_members()

    existing = group.members_of_role(CheckerAgent)
    if existing:
        current = existing[0]
        if (
            prefer_exclude_family is not None
            and agent_model_family(current) == prefer_exclude_family
            and has_alternative_checker_family(sub_wf, prefer_exclude_family)
        ):
            await group.close_members()
        else:
            return current

    created = await sub_wf.agent_scheduler.create_agent(
        agent_class=CheckerAgent,
        workgroup=group,
        workflow=sub_wf,
        workspace_id=workspace_id,
        is_entry_agent=False,
        saved_agent_name=sub_wf.checkpoint.checker_name,
        preferred_exclude_family=prefer_exclude_family,
    )
    sub_wf.checkpoint.checker_name = created.agent_name
    return created


def has_alternative_checker_family(
    sub_wf: SidecarCheckerWorkflow,
    exclude_family: str,
) -> bool:
    """Return True when `Checker` allocations include a healthy model outside `exclude_family`."""
    revision = sub_wf.task.current_task
    if revision is None:
        return False
    allocs = sub_wf.effective_team_roles(revision.task_submission.agent_team.roles).get(
        CheckerAgent.role_name,
        (),
    )
    for alloc in allocs:
        if alloc.quota == 0:
            continue
        harness = canonical_harness_name(alloc.harness or sub_wf.config.harness_or_default)
        if (harness, alloc.model) in sub_wf.agent_scheduler.exhausted_models:
            continue
        fam = infer_model_family(harness, alloc.model)
        if fam is not None and fam != exclude_family:
            return True
    return False


def agent_model_family(agent: BaseAgent | None) -> str | None:
    """Return the inferred vendor/model family of `agent`, or `None`."""
    if agent is None:
        return None
    cfg = agent.agent_runtime.agent_config
    return infer_model_family(canonical_harness_name(cfg.harness), cfg.model)
