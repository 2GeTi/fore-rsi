# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Three-round online workflow evolution subflow (`bootstrap -> probe -> co_evolve`).

`MetaEvolutionSubflow` drives Layer-2 RSI (`<= 3` revisions) while Layer 1 runs continuously:
  1. `bootstrap` (`v1`): calibrates `<session>/meta_workflow/<slug>/` from the task file and any
     `--reference` sessions before exploration begins, capping Explorer concurrency to
     `PROBE_EXPLORER_CAP` (`2`) for lightweight initial probing.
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
from .package_store import MetaRevisionStage

if TYPE_CHECKING:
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
        `bootstrap_before_exploration()`
            +-- `revision == 0` --> cap Explorer quota (`2`) --> `MetaArchitect` -> `MetaChecker`
            |                       --> commit & hot-mount `v1` --> park `meta` dormant
            +-- `revision >= 1` --> restore `v1..v3` overlay on resume (`cap=2` iff `revision==1` & !converged)
        `run()` (concurrent with Layer 1)
            --> [`revision == 1` & !converged] `wait_for_probe_evidence()`
                --> `run_round("probe")` --> commit & hot-mount `v2` --> lift Explorer cap (`None`)
                --> park `meta` dormant
            --> [`revision == 2` & !converged] `wait_for_coevolve_evidence()`
                --> `run_round("co_evolve")` --> commit `v3` (or `mark_converged`) --> park `meta` dormant
    """

    POLL_INTERVAL_SECONDS: ClassVar[float] = 5.0
    COEVOLVE_MIN_SETTLED_DELTA: ClassVar[int] = 3

    def __init__(self, workflow: MetaWorkflowMixin, workspace_id: str) -> None:
        """Bind `workflow` and `workspace_id` for the `meta` workgroup."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.workgroup: Workgroup | None = None

    async def bootstrap_before_exploration(self, start_revision: TaskRevision) -> None:
        """Prepare `v1` before Layer-1 exploration starts, or remount saved `v1..v3` on resume."""
        manifest = self.workflow.meta_store.ensure_scaffold()
        if manifest.revision >= 1:
            cap = PROBE_EXPLORER_CAP if (manifest.revision == 1 and not manifest.converged) else None
            self.workflow.set_explorer_quota_cap(cap)
            self.workflow.mount_evolved_package(manifest)
            return

        self.workflow.set_explorer_quota_cap(PROBE_EXPLORER_CAP)
        submission = await self.run_round(stage="bootstrap", task_revision=start_revision)
        if submission is None:
            self.workflow.set_explorer_quota_cap(None)
            return
        updated = self.workflow.meta_store.commit_revision(
            manifest,
            stage="bootstrap",
            summary=submission.summary,
            changed_files=submission.changed_files,
            converged=submission.converged,
            nudges_count=len(submission.nudges),
            suggested_directions_count=len(submission.suggested_directions),
        )
        if updated.converged:
            self.workflow.set_explorer_quota_cap(None)
        await self.workflow.apply_evolved_revision(updated, submission)

    async def run(self) -> None:
        """Monitor live Layer-1 trajectories and execute Round 2 (`probe`) and Round 3 (`co_evolve`)."""
        try:
            manifest = self.workflow.meta_store.ensure_scaffold()
            if manifest.revision == 1 and not manifest.converged and not self.should_stop():
                await self.wait_for_probe_evidence()
                if self.should_stop():
                    return
                revision = self.workflow.task.current_task
                if revision is None:
                    return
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
                        )
                    await self.workflow.apply_evolved_revision(manifest, submission)

            manifest = self.workflow.meta_store.ensure_scaffold()
            if manifest.revision == 2 and not manifest.converged and not self.should_stop():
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
                        )
                    await self.workflow.apply_evolved_revision(manifest, submission)
        finally:
            if (
                self.workgroup is not None
                and self.workgroup.agents
                and not self.workflow.shutting_down
            ):
                with suppress(Exception):
                    await self.workgroup.park_members()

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
        saved_names = (
            discover_meta_saved_names(self.workflow.session_directory)
            if self.workflow.resume
            else None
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
        return group

    async def wait_for_probe_evidence(self) -> None:
        """Block until Probe Wave 1 produces real candidate/screening trajectories or friction."""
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
                item.exploration_id != BASELINE_ID
                and (
                    item.status in ("mature", "retired", "rejected")
                    or len(item.prior_stage_durations) >= 1
                )
                for item in items
            )
            _, friction_count, _ = self.evidence_counters()
            window_elapsed = (
                baseline_settled_at is not None
                and (monotonic() - baseline_settled_at) >= self.workflow.probe_window_seconds
            )
            if (baseline_done and non_baseline_evidence) or friction_count >= 2 or window_elapsed:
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
