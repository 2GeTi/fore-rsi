# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Three-round online workflow evolution subflow (`bootstrap -> probe -> co_evolve`).

`MetaEvolutionSubflow` drives Layer-2 RSI (`<= 3` revisions) concurrently with Layer-1 execution:
  1. `bootstrap` (`v1`): calibrates `<session>/meta_workflow/<slug>/` from the task file and any
     `--reference` sessions concurrently with `#0` baseline warm-up while capping Explorer
     concurrency to `PROBE_EXPLORER_CAP` (`2`) for lightweight initial probing.
  2. `probe` (`v2`): wakes as soon as Probe Wave 1 produces settled/screened trajectories or
     tool/review friction, runs `MetaArchitect` -> `MetaChecker` with full trajectory forensics,
     hot-mounts `v2` live across active Layer-1 agents, and lifts `explorer_quota_cap` to unleash
     the full configured team quota.
  3. `co_evolve` (`v3` or `converged`): wakes after substantial post-`v2` frontier/audit evidence
     accumulates, applies final workflow refinements (or marks `converged=True`), and parks the
     `meta` workgroup dormant for the remainder of the session.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from time import monotonic
from typing import TYPE_CHECKING, ClassVar

from loguru import logger

from fore_rsi.agent_runtimes.saved_transcript import discover_saved_members
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import (
    AgentTransientTurnError,
    extract_quota_errors,
)
from fore_rsi.workflow_runtimes.meta_workflow_store import (
    MetaActiveStage,
    MetaRevisionStage,
)
from fore_rsi.workflow_runtimes.trajectory_digest import (
    build_trajectory_digest,
    summarize_log_friction,
)
from fore_rsi.workflow_runtimes.watchdog_reports import WatchdogReports
from fore_rsi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agents import (
    MetaArchitectAgent,
    MetaCheckerAgent,
    WorkflowEvolutionSubmission,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fore_rsi.workflow_runtimes.task import TaskRevision
    from fore_rsi.workflow_runtimes.workgroup import Workgroup

    from .workflow import MetaWorkflowMixin

__all__ = [
    "META_WORKGROUP_NAME",
    "PROBE_EXPLORER_CAP",
    "MetaEvolutionSubflow",
]

META_WORKGROUP_NAME = "meta"
PROBE_EXPLORER_CAP = 2
META_ROLES = (MetaArchitectAgent, MetaCheckerAgent)


class MetaEvolutionSubflow:
    """Coordinate bounded `v1 -> v2 -> v3` online workflow evolution alongside Layer-1 execution.

    Evolution lifecycle:
        `prepare_for_launch()` (synchronous, `< 1ms`)
            +-- `revision == 0` --> scaffold `<slug>/`, mark `bootstrapping`, cap Explorer quota (`2`)
            +-- `revision >= 1` --> restore `v1..v3` overlay on resume (`cap=2` iff `revision==1` & !converged)
        `run(start_revision)` (supervised concurrently with `#0`, `ExplorationSubflow`, & stop waiters)
            --> [`revision == 0`] `run_round("bootstrap")` --> commit & hot-mount `v1` (`probing`)
            --> [`revision == 1` & !converged] `wait_for_probe_evidence()`
                --> mark `evolving_probe` --> `run_round("probe")` --> lift Explorer cap (`None`)
                --> commit & hot-mount `v2` (`observing` or `converged`) --> park `meta` dormant
            --> [`revision == 2` & !converged] `wait_for_coevolve_evidence()`
                --> mark `evolving_coevolve` --> `run_round("co_evolve")`
                --> commit `v3` (or `mark_converged`) --> park `meta` dormant
    """

    POLL_INTERVAL_SECONDS: ClassVar[float] = 5.0
    COEVOLVE_MIN_SETTLED_DELTA: ClassVar[int] = 3

    def __init__(self, workflow: MetaWorkflowMixin, workspace_id: str) -> None:
        """Bind `workflow` and `workspace_id` for the `meta` workgroup."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.workgroup: Workgroup | None = None

    def prepare_for_launch(self) -> None:
        """Scaffold or remount `<session>/meta_workflow/` and install probe caps before Layer 1 starts."""
        manifest = self.workflow.meta_store.ensure_scaffold()
        if manifest.revision >= 1:
            cap = PROBE_EXPLORER_CAP if (manifest.revision == 1 and not manifest.converged) else None
            stage: MetaActiveStage = (
                "converged"
                if manifest.converged or manifest.revision >= manifest.max_revisions
                else ("probing" if manifest.revision == 1 else "observing")
            )
            self.workflow.meta_store.set_active_stage(manifest, stage)
            self.workflow.set_explorer_quota_cap(cap)
            self.workflow.mount_evolved_package(manifest)
            return

        self.workflow.meta_store.set_active_stage(manifest, "bootstrapping")
        self.workflow.set_explorer_quota_cap(PROBE_EXPLORER_CAP)

    async def run(self, start_revision: TaskRevision | None = None) -> None:
        """Drive `v1` (`bootstrap`), `v2` (`probe`), and `v3` (`co_evolve`) concurrently with Layer 1."""
        try:
            pre_v1_progress: dict[str, tuple[str, int]] = {}
            pre_v1_friction = 0
            # Stage 1: Bootstrap initial `v1` concurrently with `#0` baseline warm-up on cold starts.
            manifest = self.workflow.meta_store.ensure_scaffold()
            if manifest.revision == 0 and not manifest.converged and not self.should_stop():
                revision = self.workflow.task.current_task or start_revision
                if revision is None:
                    return
                self.publish_stage("bootstrapping")
                submission = await self.run_round(stage="bootstrap", task_revision=revision)
                if submission is None:
                    self.workflow.set_explorer_quota_cap(None)
                    if not self.should_stop():
                        self.publish_stage("converged")
                    return
                pool_items = self.workflow.exploration_pool.list()
                pre_v1_progress = {
                    item.exploration_id: (item.status, len(item.prior_stage_durations))
                    for item in pool_items
                    if item.exploration_id is not None and item.exploration_id != BASELINE_ID
                }
                _, pre_v1_friction, _ = self.evidence_counters()
                manifest = self.workflow.meta_store.ensure_scaffold()
                manifest = self.workflow.meta_store.commit_revision(
                    manifest,
                    stage="bootstrap",
                    summary=submission.summary,
                    changed_files=submission.changed_files,
                    converged=submission.converged,
                    nudges_count=len(submission.nudges),
                    suggested_directions_count=len(submission.suggested_directions),
                    pool_item_count=len(pool_items),
                )
                if manifest.converged:
                    self.workflow.set_explorer_quota_cap(None)
                await self.workflow.apply_evolved_revision(manifest, submission)
                self.workflow.save_checkpoint()

            # Stage 2: Observe Probe Wave 1, then evolve `v2` and lift the Explorer concurrency cap.
            manifest = self.workflow.meta_store.ensure_scaffold()
            if manifest.revision == 1 and not manifest.converged and not self.should_stop():
                self.publish_stage("probing")
                await self.wait_for_probe_evidence(
                    pre_v1_progress=pre_v1_progress,
                    friction_watermark=pre_v1_friction,
                )
                if self.should_stop():
                    return
                revision = self.workflow.task.current_task
                if revision is None:
                    return
                self.publish_stage("evolving_probe")
                submission = await self.run_round(stage="probe", task_revision=revision)
                self.workflow.set_explorer_quota_cap(None)
                if submission is not None:
                    manifest = self.workflow.meta_store.ensure_scaffold()
                    if submission.converged and not submission.changed_files:
                        manifest = self.workflow.meta_store.mark_converged(
                            manifest, note=submission.summary
                        )
                    else:
                        manifest = self.workflow.meta_store.commit_revision(
                            manifest,
                            stage="probe",
                            summary=submission.summary,
                            changed_files=submission.changed_files,
                            converged=submission.converged,
                            nudges_count=len(submission.nudges),
                            suggested_directions_count=len(submission.suggested_directions),
                            pool_item_count=len(self.workflow.exploration_pool.list()),
                        )
                    await self.workflow.apply_evolved_revision(manifest, submission)
                    self.workflow.save_checkpoint()
                elif not self.should_stop():
                    self.publish_stage("observing")

            # Stage 3: Observe post-`v2` frontier progress, apply at most one `v3` refinement, and park.
            manifest = self.workflow.meta_store.ensure_scaffold()
            if manifest.revision == 2 and not manifest.converged and not self.should_stop():
                self.publish_stage("observing")
                settled_watermark, friction_watermark, watchdog_watermark = self.evidence_counters()
                await self.wait_for_coevolve_evidence(
                    settled_watermark=settled_watermark,
                    friction_watermark=friction_watermark,
                    watchdog_watermark=watchdog_watermark,
                )
                if self.should_stop():
                    return
                revision = self.workflow.task.current_task
                if revision is None:
                    return
                self.publish_stage("evolving_coevolve")
                submission = await self.run_round(stage="co_evolve", task_revision=revision)
                if submission is not None:
                    manifest = self.workflow.meta_store.ensure_scaffold()
                    if submission.converged and not submission.changed_files:
                        manifest = self.workflow.meta_store.mark_converged(
                            manifest, note=submission.summary
                        )
                    else:
                        manifest = self.workflow.meta_store.commit_revision(
                            manifest,
                            stage="co_evolve",
                            summary=submission.summary,
                            changed_files=submission.changed_files,
                            converged=True,
                            nudges_count=len(submission.nudges),
                            suggested_directions_count=len(submission.suggested_directions),
                            pool_item_count=len(self.workflow.exploration_pool.list()),
                        )
                    await self.workflow.apply_evolved_revision(manifest, submission)
                    self.workflow.save_checkpoint()
                elif not self.should_stop():
                    self.publish_stage("observing")
        finally:
            if not self.workflow.storage_abandoned:
                manifest_final = self.workflow.meta_store.read_manifest()
                if manifest_final is not None and manifest_final.is_evolving_round:
                    fallback_stage: MetaActiveStage = (
                        "converged"
                        if manifest_final.converged
                        else (
                            "bootstrapping"
                            if manifest_final.revision == 0
                            else ("probing" if manifest_final.revision == 1 else "observing")
                        )
                    )
                    self.workflow.meta_store.set_active_stage(manifest_final, fallback_stage)
            if (
                self.workgroup is not None
                and self.workgroup.agents
                and not self.workflow.shutting_down
            ):
                with suppress(Exception):
                    await self.workgroup.park_members()

    def publish_stage(self, stage: MetaActiveStage) -> None:
        """Persist `manifest.active_stage` and trigger a live report refresh."""
        manifest = self.workflow.meta_store.ensure_scaffold()
        if manifest.active_stage != stage:
            self.workflow.meta_store.set_active_stage(manifest, stage)
            self.workflow.request_report_refresh()

    async def run_round(
        self,
        *,
        stage: MetaRevisionStage,
        task_revision: TaskRevision,
    ) -> WorkflowEvolutionSubmission | None:
        """Execute one `MetaArchitect` -> `MetaChecker` cycle and park `meta` dormant afterwards."""
        group = await self.ensure_active_meta_workgroup()
        if group is None:
            return None
        try:
            architect = group.member(MetaArchitectAgent)
            checker = group.member(MetaCheckerAgent)
            await architect.reset_conversation_if_bloated()
            await checker.reset_conversation_if_bloated()
            self.workflow.refresh_source_guard()

            digest = build_trajectory_digest(
                self.workflow.session_directory,
                reference_sessions=self.workflow.reference_sessions,
            )
            digest_json = json.dumps(digest, ensure_ascii=False, indent=2)
            review_limit = max(1, min(self.workflow.config.max_attempts, 2))
            feedback: str | None = None
            latest: WorkflowEvolutionSubmission | None = None

            for attempt in range(1, review_limit + 1):
                if self.should_stop():
                    return None
                if stage == "bootstrap":
                    latest = await architect.bootstrap_workflow(
                        task_revision=task_revision,
                        checker_feedback=feedback,
                    )
                else:
                    latest = await architect.evolve_workflow(
                        stage=stage,
                        task_revision=task_revision,
                        digest_json=digest_json,
                        checker_feedback=feedback,
                    )
                if latest is None or self.should_stop():
                    return None
                decision = await checker.check_evolution(
                    stage=stage,
                    task_revision=task_revision,
                    submission=latest,
                    digest_json=digest_json,
                )
                if decision is None:
                    logger.warning(
                        "MetaChecker returned no decision on {} attempt {}/{}; accepting validated package.",
                        stage,
                        attempt,
                        review_limit,
                    )
                    return latest
                approved, feedback = decision
                if approved:
                    return latest
                logger.info(
                    "MetaChecker requested revision on {} (attempt {}/{}): {}",
                    stage,
                    attempt,
                    review_limit,
                    feedback[:200],
                )
            return None
        except AgentTransientTurnError as error:
            logger.warning("Meta-evolution round {} deferred after transient turn error: {}", stage, error)
            return None
        except BaseException as error:
            if not isinstance(error, asyncio.CancelledError) and (
                quota_errors := extract_quota_errors(error)
            ):
                for item in quota_errors:
                    if item.agent is not None:
                        await self.workflow.agent_scheduler.report_quota_exhausted(item.agent)
                logger.warning(
                    "Meta-evolution round {} skipped after model quota exhaustion: {}",
                    stage,
                    quota_errors[0],
                )
                return None
            raise
        finally:
            if group.agents and not self.workflow.shutting_down:
                await group.park_members()

    async def ensure_active_meta_workgroup(self) -> Workgroup | None:
        """Create or reactivate the `meta` workgroup with live `MetaArchitect` and `MetaChecker`."""
        saved_names: dict[str, str] | None = None
        if self.workflow.resume:
            saved_names = dict(self.workflow.checkpoint.meta_members) or discover_meta_saved_names(
                self.workflow.session_directory
            )
        group = self.workgroup or self.workflow.workgroups.workgroups_by_name.get(
            META_WORKGROUP_NAME
        )
        if group is None:
            group = await self.workflow.workgroups.create(
                workspace_id=self.workspace_id,
                workgroup_name=META_WORKGROUP_NAME,
                saved_agent_names=saved_names,
            )
        elif saved_names and not group.saved_agent_names:
            group.saved_agent_names.update(saved_names)
        self.workgroup = group
        if group.agents and not group.has_active_members(META_ROLES):
            await group.reactivate_members(self.workflow)
        missing = [
            role
            for role in META_ROLES
            if not group.has_active_members((role,))
        ]
        if missing:
            if not self.workflow.agent_scheduler.has_healthy_quota(missing):
                return None
            await group.start_members(self.workflow, missing, workspace_id=self.workspace_id)
            self.workflow.save_checkpoint()
        return group

    async def wait_for_probe_evidence(
        self,
        *,
        pre_v1_progress: Mapping[str, tuple[str, int]] | None = None,
        friction_watermark: int = 0,
    ) -> None:
        """Block until Probe Wave 1 produces post-`v1` candidate/screening trajectories or friction."""
        prior_progress = pre_v1_progress or {}
        baseline_settled_at: float | None = None
        while not self.should_stop():
            items = self.workflow.exploration_pool.list()
            baseline_done = self.workflow.exploration.baseline_settled or any(
                item.exploration_id == BASELINE_ID and item.status in ("mature", "retired")
                for item in items
            )
            if baseline_done and baseline_settled_at is None:
                baseline_settled_at = monotonic()
            non_baseline_evidence = any(
                item.exploration_id is not None
                and item.exploration_id != BASELINE_ID
                and not item.reused_from
                and (
                    item.status in ("mature", "retired", "rejected")
                    or len(item.prior_stage_durations) >= 1
                )
                and (item.status, len(item.prior_stage_durations))
                != prior_progress.get(item.exploration_id)
                for item in items
            )
            _, friction_count, _ = self.evidence_counters()
            window_elapsed = (
                baseline_settled_at is not None
                and (monotonic() - baseline_settled_at) >= self.workflow.probe_window_seconds
            )
            if (
                (baseline_done and non_baseline_evidence)
                or (friction_count - friction_watermark) >= 2
                or window_elapsed
            ):
                return
            await self.wait_on_meta_wake()

    async def wait_for_coevolve_evidence(
        self,
        *,
        settled_watermark: int,
        friction_watermark: int,
        watchdog_watermark: int,
    ) -> None:
        """Block until substantial post-`v2` exploration outcomes, Watchdog audits, or friction arrive."""
        while not self.should_stop():
            settled, friction, watchdog_count = self.evidence_counters()
            if (
                (settled - settled_watermark) >= self.COEVOLVE_MIN_SETTLED_DELTA
                or (friction - friction_watermark) >= 3
                or watchdog_count > watchdog_watermark
            ):
                return
            await self.wait_on_meta_wake()

    def evidence_counters(self) -> tuple[int, int, int]:
        """Return `(settled_items_count, log_friction_count, watchdog_reports_count)`."""
        items = self.workflow.exploration_pool.list()
        settled = sum(1 for item in items if item.status in ("mature", "retired", "rejected"))
        friction_map = summarize_log_friction(
            WorkflowRunner.host_log_path(self.workflow.session_directory)
        )
        rej = friction_map.get("recent_tool_rejections")
        retries = friction_map.get("step_retry_events")
        friction = (len(rej) if isinstance(rej, list) else 0) + (
            len(retries) if isinstance(retries, list) else 0
        )
        watchdog_count = len(WatchdogReports(self.workflow.session_directory).list())
        return settled, friction, watchdog_count

    async def wait_on_meta_wake(self) -> None:
        """Sleep until `meta_wake` fires or `POLL_INTERVAL_SECONDS` elapses."""
        self.workflow.meta_wake.clear()
        with suppress(TimeoutError):
            await asyncio.wait_for(
                self.workflow.meta_wake.wait(),
                timeout=self.POLL_INTERVAL_SECONDS,
            )

    def should_stop(self) -> bool:
        """Return whether the workflow or task is stopping."""
        return (
            self.workflow.shutting_down
            or self.workflow.task.should_stop
            or self.workflow.stop_requested.is_set()
        )


def discover_meta_saved_names(session_directory: Path) -> dict[str, str]:
    """Recover saved `metaarchitect-*` and `metachecker-*` identities from `<session>/runtime/harnesses/`."""
    saved: dict[str, str] = {}
    for workgroup_name, agent_name in sorted(discover_saved_members(session_directory)):
        if workgroup_name != META_WORKGROUP_NAME:
            continue
        if (
            agent_name.startswith("metaarchitect-")
            and MetaArchitectAgent.role_name not in saved
        ):
            saved[MetaArchitectAgent.role_name] = agent_name
        elif (
            agent_name.startswith("metachecker-")
            and MetaCheckerAgent.role_name not in saved
        ):
            saved[MetaCheckerAgent.role_name] = agent_name
    return saved
