# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Task-layer `TaskDefaultWorkflow` uniting declarative small-step state graphs and Stigmergy.

Preserves the public Custom Workflow SDK (`docs/workflows.md`), SQLite/JSON storage schemas,
`Work progress` TUI `team_graph_metadata()`, and `forersi run/attach/standby/resume/stop/--reference`:

    Coordinator (submit_task)
        --> ExplorerPoolDriver (EXPLORER_STATE_GRAPH slots)
            +-- ExperimenterDriver (per-seat runtime/eval/workers/<seat>/ & open queue)
            +-- AttachedCheckerSidecar (fresh cross-family blind promotion & stop checks)
            +-- AttachedWatchdogSidecar (anomaly-triggered steer, kick_and_respawn & pool repair)
            +-> AttachedKnowledgeLiveSidecar (zero-idle-token empirical knowledge curation)
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import sys
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.tools.tool_mcp import AgentTool
from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    resolve_canonical_member_target,
)
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import (
    read_session_workflow_record,
)
from forersi.utils.paths import remove_directory_tree
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes._run_settlement import (
    drain_tasks_uncancelled,
    run_teardown_sequence,
)
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import redact_worker_budget_figures
from forersi.workflow_runtimes.coordinator_agent import record_operator_intent
from forersi.workflow_runtimes.coordinator_loop import run_resident_coordinator_loop
from forersi.workflow_runtimes.evaluation.report import (
    private_eval_directory_for_session,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    record_markdown as render_exploration_record_markdown,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskStop
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ExplorationCadencePolicy,
    resolve_default_knowledge_curation_interval,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    retire_unspawned_member_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    archive_and_reset_git_workspace,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    NETWORK_REACHABILITY_ENV_VAR,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.member_snapshot import build_saved_member_state_entry
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.task_pool_workflow import (
    SESSION_RECOVERY_COALESCE_KEY,
    TaskPoolWorkflow,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.change_summary import (
    collect_workspace_numstat_lines,
    resolve_clean_parent_git_commit,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    resolve_git_head,
)
from forersi.workflow_runtimes.workspaces.reclamation import (
    reclaim_retired_workspaces,
)
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.checker.checker import CheckerOutcome
from forersi.workflows.sidecar.knowledge.live.attach import AttachedKnowledgeLiveSidecar
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EXPLORERS_WORKGROUP_NAME,
    EvaluationMode,
    TaskDefaultWorkflowCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .experimenter_driver import (
    ExperimenterDriver,
    _is_diagnostic_or_early_stop_label,
    cleanup_eval_workers_on_stop,
    clear_eval_cleanup_marker,
    grant_eval_cleanup_trust,
)
from .explorer_driver import ExplorerPoolDriver
from .state_machine import ExperimenterStep, ExplorerSlot, ExplorerStep
from .tools import CoordinatorAgent, ExperimenterAgent, ExplorerAgent

__all__ = [
    "TaskDefaultWorkflow",
    "WorkflowValidationError",
]


class WorkflowValidationError(ValueError):
    """Intentional workflow submission rejection raised by `validate_*` hooks."""


class TaskDefaultWorkflow(TaskPoolWorkflow):
    """Task-layer workflow driven by declarative multi-branch small-step state graphs and Stigmergy."""

    workflow_name = "task-default"
    OPERATOR_INTENT_FILENAME: ClassVar[str] = "operator_intent.md"
    TARGET_PROFILE_FILENAME: ClassVar[str] = "target_profile.md"
    REFERENCE_LANDMARKS_FILENAME: ClassVar[str] = "reference_landmarks.json"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("general",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    uses_resident_coordinator: ClassVar[bool] = True
    explorer_quota_cap: int | None = None
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Checker", "Watchdog", "Knowledge"})
    required_team_role_names: ClassVar[tuple[str, ...]] = ("Explorer", "Checker")
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset(
        {
            ExplorerAgent.role_name,
            ExperimenterAgent.role_name,
        }
    )

    exploration_roles = (ExplorerAgent,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        ExplorerAgent.role_name: ExplorerAgent,
        ExperimenterAgent.role_name: ExperimenterAgent,
    }

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.operator_intent_path = (
            self.session_directory / self.OPERATOR_INTENT_FILENAME
        ).resolve()
        self.target_profile_path = (self.session_directory / self.TARGET_PROFILE_FILENAME).resolve()
        self.reference_landmarks_path = (
            self.session_directory / self.REFERENCE_LANDMARKS_FILENAME
        ).resolve()
        self.eval_directory = (self.runtime_directory / "eval").resolve()
        self.private_eval_directory = private_eval_directory_for_session(self.session_directory)
        self.checkpoint = TaskDefaultWorkflowCheckpoint()
        self.coordinator: CoordinatorAgent | None = None

        self.explorer_quota_cap: int | None = type(self).explorer_quota_cap

        self.checker_sidecar = AttachedCheckerSidecar(
            self,
            parent_prompts_getter=self.active_prompts_dirs,
            validate_conclusion_fn=lambda item, outcome, summary: (
                self.validate_conclusion_submission(
                    item,
                    outcome=outcome,
                    analysis_summary=summary,
                )
            ),
        )
        self.knowledge_live_sidecar = AttachedKnowledgeLiveSidecar(self)
        self.experiments = ExperimenterDriver(self)
        self.explorers = ExplorerPoolDriver(self)
        self._active_pool_workspace_id: str | None = None
        self._pool_tasks: set[asyncio.Task[Any]] = set()
        self._pool_tasks_changed = asyncio.Event()

    # ------------------------------------------------------------------
    # Primary lifecycle entry points and offline session recovery
    # ------------------------------------------------------------------

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume, dynamic worker pools, and attached sidecars.

        Called by `BaseWorkflow.run()` inside the active MCP host and task group.

        Execution flow:
            restore_saved_state (if resume/standby) --> start Coordinator
                --> spawn stop/resume/report watchers + receive_task
                --> wait_until_active & TaskRevision ready --> sync hardware units & start clock
                --> run ExplorerSlot loops + Experimenter workers + Watchdog sidecar + extra workers
                --> on stop signal or worker fault: cancel workers & close Checker sidecar
                --> finalize_run_outcome() (None on confirmed completion, STOPPED on pause/stop)
        """
        if self.task.current_task is not None and not self.subworkflow_reparse_task:
            await self.apply_saved_task_quotas(self.task.current_task)
        if self.resume or self.standby:
            self.restore_saved_state()
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED)
        )
        self.awaiting_operator_update = needs_operator_update
        self.can_clear_task_stop = bool(self.resume or self.standby)

        coordinator = await self.start_coordinator_or_standby(
            CoordinatorAgent,
            workspace_id,
            saved_coordinator_name=self.checkpoint.coordinator_name,
        )
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.add_to_inbox(
                self.build_resume_notice(needs_operator_update),
                coalesce_key=SESSION_RECOVERY_COALESCE_KEY,
            )

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        self.subflow_tasks.create_task(self.publish_task_reports())
        needs_reparse = bool(self.subworkflow_reparse_task)
        if self.is_resident_coordinator_enabled():
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if needs_reparse
                else None
            )
            if not needs_reparse:
                self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))
        else:
            receive_task_worker = self.subflow_tasks.create_task(coordinator.receive_task())
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        if (
            not self.standby
            and not needs_operator_update
            and (
                (self.task.current_task is not None and not needs_reparse)
                or self.config.task is not None
            )
        ):
            await self.activate_from_coordinator()

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if (
                self.was_activated
                and not self.standby
                and self.task.recorded_stop is not None
                and not self.task.recorded_stop.is_budget_limit
                and not self.storage_abandoned
            ):
                return await self._finalize_pre_pool_terminal_stop()
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        if needs_reparse and receive_task_worker is not None:
            stop_task = asyncio.create_task(self.stop_requested.wait())
            try:
                await asyncio.wait(
                    {receive_task_worker, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
            if receive_task_worker.done() and not receive_task_worker.cancelled():
                if (err := receive_task_worker.exception()) is not None:
                    raise err
                self.subworkflow_reparse_task = False
                if self.is_resident_coordinator_enabled():
                    self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))

        revision = self.task.current_task or await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            if (
                self.was_activated
                and not self.standby
                and self.task.recorded_stop is not None
                and not self.task.recorded_stop.is_budget_limit
                and not self.storage_abandoned
            ):
                return await self._finalize_pre_pool_terminal_stop()
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        self.was_activated = True
        self.awaiting_operator_update = False
        self.can_clear_task_stop = False
        clear_eval_cleanup_marker(self.session_directory)
        grant_eval_cleanup_trust(self.session_directory)
        if not self.subworkflow_reparse_task:
            await self.apply_saved_task_quotas(revision)
        self.sync_exploration_policy_from_revision()
        self._reconcile_unspawned_pool_quotas()
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()

        self._active_pool_workspace_id = workspace_id
        self._pool_tasks.clear()
        self._pool_tasks_changed.clear()
        stop_waiter = asyncio.create_task(
            self.wait_for_first_signal(
                self.task.wait_for_stop(),
                self.stop_requested.wait(),
            )
        )
        settled_return: Literal[WorkflowState.STOPPED] | None = None
        try:
            self.ensure_worker_pool_capacity()
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)
            await self.checker_sidecar.ensure_ready_if_enabled(revision)
            if not self.should_stop_execution():
                self.spawn_pool_worker_task(run_attached_watchdog_sidecar(self))
                self.spawn_pool_worker_task(self.knowledge_live_sidecar.run())
                for extra_coro in self.extra_subflow_workers(workspace_id, revision):
                    self.spawn_pool_worker_task(extra_coro)

            while not stop_waiter.done() and not self.should_stop_execution() and self._pool_tasks:
                self._pool_tasks_changed.clear()
                change_waiter = asyncio.create_task(self._pool_tasks_changed.wait())
                try:
                    done, _ = await asyncio.wait(
                        {*tuple(self._pool_tasks), stop_waiter, change_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not change_waiter.done():
                        change_waiter.cancel()
                        await asyncio.gather(change_waiter, return_exceptions=True)
                for finished in done:
                    if finished in (stop_waiter, change_waiter):
                        continue
                    self._pool_tasks.discard(finished)
                    if (
                        not finished.cancelled()
                        and (worker_err := finished.exception()) is not None
                    ):
                        raise worker_err
                if self.should_stop_execution():
                    break
        finally:
            self._active_pool_workspace_id = None
            active_exc = sys.exc_info()[1]
            self._latch_pool_primary_exit(active_exc)
            if active_exc is not None and not self._run_settlement.is_completed:
                self.pausing_on_shutdown = True
            active_handles = tuple(self._pool_tasks)
            self._pool_tasks.clear()
            self.explorers.clear_slot_tasks()
            wave_handles = self.experiments.clear_worker_tasks()
            concluding_completed = self.is_concluding_as_completed(active_exc)

            async def _finalize_if_clean_exit() -> None:
                nonlocal settled_return
                if active_exc is None or (
                    isinstance(active_exc, asyncio.CancelledError)
                    and not self.standby
                    and not self.storage_abandoned
                ):
                    settled_return = await self.finalize_run_outcome()

            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled(
                    (stop_waiter, *active_handles, *wave_handles),
                    cancel=True,
                ),
                lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),
                lambda: self.checker_sidecar.close(completed=concluding_completed),
                _finalize_if_clean_exit,
            )

        return settled_return

    async def _finalize_pre_pool_terminal_stop(self) -> Literal[WorkflowState.STOPPED] | None:
        """Run full terminal finalization when a non-budget `TaskStop` halts before pool startup."""
        self._latch_pool_primary_exit(None)
        settled_return: Literal[WorkflowState.STOPPED] | None = WorkflowState.STOPPED

        async def _finalize() -> None:
            nonlocal settled_return
            settled_return = await self.finalize_run_outcome()

        await run_teardown_sequence(_finalize)
        return settled_return

    def _latch_pool_primary_exit(self, active_exception: BaseException | None) -> None:
        """Idempotently latch `TaskDefaultWorkflow`'s primary outcome before sidecar/lease teardown."""
        if active_exception is not None:
            self._run_settlement.latch_exception(self, active_exception)
            return
        task_stop = self.task.recorded_stop
        if task_stop is None:
            outcome_text = (
                None
                if self._silent_operator_pause
                else (
                    self.operator_pause_reason
                    or "Workflow paused before completion. Run `forersi resume` to continue."
                )
            )
            self._run_settlement.latch_outcome(self, completed=False, report_outcome=outcome_text)
            return
        if task_stop.is_budget_limit:
            self._run_settlement.latch_outcome(
                self,
                completed=False,
                report_outcome=task_stop.reason,
            )
            self.mark_session_stopping_mode("pause")
            self.publish_agent_states(paused_all=True)
            return
        outcome_text = (
            f"{task_stop.reason}\n\n{task_stop.evidence}"
            if task_stop.evidence
            else task_stop.reason
        )
        self._run_settlement.latch_outcome(
            self,
            completed=task_stop.cause != "operator",
            report_outcome=outcome_text,
        )

    def is_greenfield_task(self) -> bool:
        """Return `True` when the task's working directory has no pre-existing baseline codebase.

        Checks the real launch `working_directory` (never the isolated empty `agent_working_directory`),
        excludes ForeRSI outputs/caches and `--task` file itself, and returns `False` when `--reference`
        sessions, existing external repo env paths, or remote Git/SSH codebase URLs are declared.
        """
        if self.reference_sessions:
            return False
        record = read_session_workflow_record(self.session_directory) or {}
        raw_wd = record.get("working_directory")
        root_wd = (
            Path(raw_wd.strip()).expanduser().resolve()
            if isinstance(raw_wd, str) and raw_wd.strip()
            else self.working_directory
        )
        if root_wd is None or not root_wd.is_dir():
            return False

        task_file_resolved: Path | None = None
        if self.config.task is not None:
            with suppress(OSError, ValueError):
                task_file_resolved = Path(self.config.task).expanduser().resolve()

        ignored = {
            ".git",
            ".gitignore",
            ".ds_store",
            "readme.md",
            "readme.txt",
            "license",
            "license.md",
            "license.txt",
            "outputs",
            "cache",
            "tmp",
        }
        session_root = self.session_directory.resolve()
        cache_root = self.shared_cache.root.resolve()
        with suppress(OSError):
            for entry in root_wd.iterdir():
                if entry.name.lower() in ignored or entry.name.startswith("."):
                    continue
                resolved_entry = entry.resolve()
                if task_file_resolved is not None and resolved_entry == task_file_resolved:
                    continue
                if session_root.is_relative_to(resolved_entry) or cache_root.is_relative_to(
                    resolved_entry
                ):
                    continue
                return False

        # Guard against brownfield tasks whose codebase lives remotely (Git/SSH URL or external repo env path).
        repo_env_key_tokens = (
            "repo",
            "codebase",
            "project",
            "source",
            "src",
            "workspace",
            "work_dir",
            "target_dir",
        )
        rev = self.task.current_task
        if rev is not None:
            for env_key, env_val in rev.task_submission.environment_variables.items():
                if not (isinstance(env_val, str) and env_val.strip()):
                    continue
                with suppress(OSError, ValueError):
                    env_path = Path(env_val.strip()).expanduser().resolve()
                    if (
                        not env_path.is_dir()
                        or env_path.is_relative_to(session_root)
                        or env_path.is_relative_to(cache_root)
                    ):
                        continue
                    key_low = str(env_key).lower()
                    if (env_path / ".git").exists() or any(
                        tok in key_low for tok in repo_env_key_tokens
                    ):
                        return False
        text_blobs: list[str] = []
        if rev is not None:
            text_blobs.append(rev.task_submission.goal)
            text_blobs.extend(rev.task_submission.task_comments)
        elif task_file_resolved is not None and task_file_resolved.is_file():
            with suppress(OSError, UnicodeError):
                text_blobs.append(task_file_resolved.read_text(encoding="utf-8", errors="ignore"))
        combined_low = "\n".join(text_blobs).lower()
        return not (
            re.search(
                r"(?:\bgit\s+clone\b|\bgit@[^\s]+|\bssh://[^\s]+|\S+\.git\b|"
                r"\b(?:clone|checkout|fork|pull|optimize|modify|fix|debug|benchmark)\b"
                r"[^.\n]{0,80}https?://(?:github|gitlab)\.com/)",
                combined_low,
            )
            is not None
        )

    async def finalize_run_outcome(self) -> Literal[WorkflowState.STOPPED] | None:
        """Settle terminal stop vs resumable pause vs natural completion on exit."""
        task_stop = self.task.recorded_stop
        if task_stop is None:
            self.save_checkpoint()
            if not self._silent_operator_pause:
                self.report_outcome = (
                    self.operator_pause_reason
                    or "Workflow paused before completion. Run `forersi resume` to continue."
                )
            return WorkflowState.STOPPED

        if task_stop.is_budget_limit:
            self.save_checkpoint()
            self.report_outcome = task_stop.reason
            return WorkflowState.STOPPED

        reason = task_stop.reason
        await self.cleanup_stopped_session_resources(
            self.session_directory,
            reason=f"Workflow finalized ({task_stop.cause}): {reason}",
            retire=False,
        )
        self.experiments.fifo_queue.clear()
        worker_reason = redact_worker_budget_figures(reason)
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = item.exploration_id == BASELINE_ID and (
                    not item.experiment_spec
                    or any(m.status == "valid" and m.value is not None for m in item.measurements)
                    or item.has_clean_experiment_result()
                )
                self.exploration_pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=None if baseline_ok else worker_reason,
                )
        self.workgroups.clear_pending_inboxes()
        self.save_checkpoint()
        self.report_outcome = f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        reclaim_task = asyncio.create_task(
            asyncio.to_thread(
                reclaim_retired_workspaces,
                self.exploration_pool,
                self.workspaces_directory,
                shared_cache=self.shared_cache,
            )
        )
        await drain_tasks_uncancelled((reclaim_task,), cancel=False)
        return WorkflowState.STOPPED if task_stop.cause == "operator" else None

    async def close_workflow(self) -> None:
        """Close `Task` submission intake, wake pool monitors, and drain attached sidecars."""
        self.watchdog_wake.set()
        concluding_completed = self.is_concluding_as_completed()
        await run_teardown_sequence(
            lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),
            lambda: self.checker_sidecar.close(completed=concluding_completed),
            super().close_workflow,
        )

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `TaskDefaultWorkflowCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"({error}); delete it with 'forersi delete --session {session_directory.name}'."
            ) from error

    @classmethod
    async def cleanup_stopped_session_resources(
        cls,
        session_directory: Path,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Run optional `runtime/eval/workers/<seat>/cleanup.sh` scripts on explicit stop or delete."""
        await super().cleanup_stopped_session_resources(
            session_directory,
            reason=reason,
            retire=retire,
        )
        await cleanup_eval_workers_on_stop(session_directory, reason=reason)
        if retire:
            priv_dir = private_eval_directory_for_session(session_directory)
            if priv_dir.exists():
                await asyncio.to_thread(remove_directory_tree, priv_dir, ignore_errors=True)

    @classmethod
    def _reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        ckpt = load_checkpoint(session_directory)
        ckpt.pending_agent_inboxes.clear()
        save_checkpoint(session_directory, ckpt)

    # ------------------------------------------------------------------
    # Read-only session, quota, TUI, telemetry, and briefing queries
    # ------------------------------------------------------------------

    @property
    def active_pool_workspace_id(self) -> str | None:
        """Return `workspace_id` while the active worker pool is running inside `run_workflow`."""
        return self._active_pool_workspace_id

    def spawn_pool_worker_task(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Register and wake supervision on a worker coroutine inside `run_workflow`'s live task pool."""
        task_handle = asyncio.create_task(coro)
        self._pool_tasks.add(task_handle)
        self._pool_tasks_changed.set()
        return task_handle

    def ensure_worker_pool_capacity(self) -> None:
        """Align `ExplorerSlot` and `Experimenter` worker coroutines with current authorized capacities."""
        self.explorers.ensure_slot_capacity(self.authorized_explorer_slots())
        if self.experiments.ensure_worker_capacity(self.authorized_experimenter_slots()):
            self.save_checkpoint()

    def should_stop_execution(self) -> bool:
        """Return `True` when shutdown, operator pause, or a terminal `TaskStop` has latched."""
        return self.shutting_down or self.stop_requested.is_set() or self.task.should_stop

    def has_baseline_item(self) -> bool:
        """Return `True` when `#0` exists in `ExplorationPool`."""
        try:
            self.exploration_pool.get(BASELINE_ID)
            return True
        except FileNotFoundError:
            return False

    def has_team_experimenter(self) -> bool:
        """Return `True` when `Experimenter` holds active quota in the current `TaskRevision`."""
        rev = self.task.current_task
        if rev is None:
            return True
        eff = self.effective_revision_team_roles(rev)
        return any(a.quota != 0 for a in eff.get(ExperimenterAgent.role_name, ()))

    def authorized_explorer_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Explorer` count (`>= 1`)."""
        raw_cap = self.agent_scheduler.max_role_slots(ExplorerAgent)
        cap = 4 if raw_cap is None else max(1, int(raw_cap))
        if self.explorer_quota_cap is not None:
            cap = min(cap, max(1, int(self.explorer_quota_cap)))
        return cap

    def authorized_experimenter_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Experimenter` count."""
        if not self.has_team_experimenter():
            return 0
        raw_cap = self.agent_scheduler.max_role_slots(ExperimenterAgent)
        return 1 if raw_cap is None else max(1, int(raw_cap))

    def effective_exploration_policy(self) -> ExplorationCadencePolicy:
        """Resolve active synthesis concurrency, merge spacing, direction-selection concurrency, and knowledge thresholds."""
        rev = self.task.current_task
        ckpt_data = self.checkpoint.model_dump(mode="json")
        policy = resolve_exploration_cadence_policy(
            self.session_directory,
            revision_payload=rev.task_submission.model_dump(mode="json")
            if rev is not None
            else None,
            revision_number=rev.revision_number if rev is not None else 0,
            checkpoint_data=ckpt_data,
        )
        if self.checkpoint.knowledge_curation_interval_override is None and (
            rev is None or rev.task_submission.constraints.knowledge_curation_interval is None
        ):
            dyn_kb = resolve_default_knowledge_curation_interval(
                self.session_directory,
                payload=rev.task_submission.model_dump(mode="json") if rev is not None else None,
                explorer_slots=self.authorized_explorer_slots(),
            )
            if dyn_kb != policy.knowledge_curation_interval:
                return replace(policy, knowledge_curation_interval=dyn_kb)
        return policy

    def sync_exploration_policy_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Preserve Watchdog cadence overrides across unrelated revisions while yielding to explicit edits."""
        self._sync_checkpoint_cadence_overrides(
            (
                "max_inflight_syntheses",
                "min_non_merge_nodes_between_syntheses",
                "max_concurrent_direction_selections",
                "knowledge_curation_interval",
                "watchdog_reflection_interval",
            ),
            previous=previous,
            current=current,
        )
        self.explorers.notify_direction_selection_limit_changed()

    def apply_watchdog_exploration_policy(
        self,
        *,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        max_concurrent_direction_selections: int | None = None,
        knowledge_curation_interval: int | None = None,
        watchdog_reflection_interval: int | None = None,
    ) -> dict[str, int]:
        """Atomically persist Watchdog-tuned synthesis, direction concurrency, knowledge, and reflection cadence overrides."""
        applied = self._apply_watchdog_cadence_overrides(
            max_inflight_syntheses=max_inflight_syntheses,
            min_non_merge_nodes_between_syntheses=min_non_merge_nodes_between_syntheses,
            max_concurrent_direction_selections=max_concurrent_direction_selections,
            knowledge_curation_interval=knowledge_curation_interval,
            watchdog_reflection_interval=watchdog_reflection_interval,
            persist_synthesis_fields=True,
        )
        if applied:
            self.explorers.notify_direction_selection_limit_changed()
            self.explorers.wake_all()
            self.request_report_refresh()
        return applied

    def on_coordinator_resumed(self) -> None:
        """Wake `Explorer` and `Experimenter` pools after `Coordinator.resume_workflow`."""
        self.explorers.wake_all()
        self.experiments.notify_queue()

    async def handle_approved_candidate_closeout(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        is_base: bool,
        stop_confirmation: Any,
        reason: str,
    ) -> None:
        """Route approved `mature` closeout candidates to Coordinator sign-off or `TaskStop`."""
        _ = is_base
        cond = stop_confirmation.stop_condition if stop_confirmation else None
        ev = stop_confirmation.reason if stop_confirmation else reason
        is_closeout = stop_confirmation is not None
        if is_closeout and self.is_resident_coordinator_enabled() and self.coordinator is not None:
            cp = self.checkpoint
            cp.pending_closeout_candidate_id, cp.pending_stop_condition = eid, cond
            cp.pending_stop_evidence = ev
            self.save_checkpoint()
            clause = f"confirmed `{cond}`" if cond else "confirmed whole-task closeout"
            self.emit_coordinator_event(
                kind="closeout_request",
                source="blind-checker",
                candidate_id=eid,
                coalesce_key="active_closeout",
                summary=f"Blind Checker promoted `#{eid}` (`{item.name}`) to `mature` and {clause}: {ev}",
            )
        elif is_closeout:
            await self.knowledge_live_sidecar.flush_tail_before_closeout()
            rev = self.task.current_task
            self.task.record_stop(
                TaskStop(
                    cause="condition",
                    reason=cond or "Verified final candidate deliverable",
                    revision_number=rev.revision_number if rev is not None else 1,
                    evidence=ev,
                )
            )

    def _iter_active_saved_member_specs(
        self,
    ) -> list[tuple[str, str, str, str, str | None, tuple[str, ...]]]:
        """Collect `(workgroup, agent_name, role_name, live_state, step, item_ids)` across active slots."""
        specs: list[tuple[str, str, str, str, str | None, tuple[str, ...]]] = []
        seen: set[tuple[str, str]] = set()
        desired_exp_slots = (
            self.explorers.desired_active_slots() if self.task.current_task is not None else 0
        )

        def add_explorer_spec(
            explorer_name: str,
            step_val: str | None,
            is_waiting: bool,
            active_id: str | None,
        ) -> None:
            pair = (EXPLORERS_WORKGROUP_NAME, explorer_name)
            if not explorer_name or pair in seen:
                return
            seen.add(pair)
            specs.append(
                (
                    EXPLORERS_WORKGROUP_NAME,
                    explorer_name,
                    ExplorerAgent.role_name,
                    "waiting" if is_waiting else "sleeping",
                    step_val if is_waiting else None,
                    (active_id,) if active_id else (),
                )
            )

        if self.explorers.slots:
            for slot in tuple(self.explorers.slots):
                if slot.agent is not None:
                    if slot.agent.state in (AgentState.RETIRED, AgentState.FAILED):
                        continue
                    explorer_name = slot.agent.agent_name
                else:
                    if not (
                        bool(slot.saved_agent_name)
                        or slot.active_item_id is not None
                        or slot.slot_index < desired_exp_slots
                    ):
                        continue
                    explorer_name = self.explorers.resolve_slot_seat_name(
                        slot.slot_index,
                        slot.saved_agent_name,
                    )
                add_explorer_spec(
                    explorer_name,
                    str(slot.state),
                    slot.is_waiting_externally,
                    slot.active_item_id,
                )
        else:
            saved_names = list(self.checkpoint.explorer_pool_agents)
            for idx in range(max(len(saved_names), desired_exp_slots)):
                explicit = saved_names[idx] if idx < len(saved_names) else None
                add_explorer_spec(
                    self.explorers.resolve_slot_seat_name(idx, explicit or None),
                    None,
                    False,
                    None,
                )

        if self.has_team_experimenter():
            exp_names = self.experiments.active_slot_agent_names() or list(
                self.checkpoint.experimenter_pool_agents
            )
            for exp_name in exp_names:
                if not exp_name:
                    continue
                pair = (EXPERIMENTERS_WORKGROUP_NAME, exp_name)
                if pair in seen:
                    continue
                seen.add(pair)
                is_waiting = self.experiments.has_pending_checkin(exp_name)
                specs.append(
                    (
                        EXPERIMENTERS_WORKGROUP_NAME,
                        exp_name,
                        ExperimenterAgent.role_name,
                        "waiting" if is_waiting else "sleeping",
                        ExperimenterStep.RUN_EXPERIMENT.value if is_waiting else None,
                        tuple(self.experiments.claimed_candidate_ids_for_seat(exp_name)),
                    )
                )
        return specs

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup, agent)` identities active when paused for `standby` pane mounting."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return set()
        paused: set[tuple[str, str]] = set()
        coord_name = (
            self.coordinator.agent_name
            if self.coordinator is not None
            else self.checkpoint.coordinator_name
        )
        if coord_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, coord_name))
        for wg_name, ag_name, _, _, _, _ in self._iter_active_saved_member_specs():
            paused.add((wg_name, ag_name))
        return paused

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return {}
        states: dict[tuple[str, str], str] = {}
        coord_name = (
            self.coordinator.agent_name
            if self.coordinator is not None
            else self.checkpoint.coordinator_name
        )
        if coord_name:
            states[self.config.GLOBAL_WORKGROUP_NAME, coord_name] = "ready"
        worker_paused = self.workers_paused_awaiting_resume
        for wg_name, ag_name, _, live_state, _, _ in self._iter_active_saved_member_specs():
            states[wg_name, ag_name] = "paused" if worker_paused else live_state
        return states

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for active slots whose agents have not spawned yet."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return ()
        entries: list[dict[str, object]] = []
        for (
            wg_name,
            ag_name,
            role_name,
            live_state,
            step,
            item_ids,
        ) in self._iter_active_saved_member_specs():
            group = self.workgroups.workgroups_by_name.get(wg_name)
            if group is not None and ag_name in group.agents:
                continue
            entries.append(
                build_saved_member_state_entry(
                    self,
                    workgroup=wg_name,
                    agent_name=ag_name,
                    role_name=role_name,
                    state=live_state,
                    step=step,
                    item_ids=item_ids,
                    paused_all=paused_all,
                )
            )
        return entries

    def owns_workgroup_member_names_externally(self, workgroup_name: str) -> bool:
        """Manage `explorers` and `experimenters` seat identities exclusively in per-slot state."""
        return workgroup_name in (EXPLORERS_WORKGROUP_NAME, EXPERIMENTERS_WORKGROUP_NAME)

    def bound_unspawned_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved slot/worker member names awaiting lazy instantiation in `workgroup_name`."""
        names: list[str] = list(super().bound_unspawned_member_names(workgroup_name))
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if workgroup_name == EXPLORERS_WORKGROUP_NAME:
            if self.explorers.slots:
                names.extend(
                    slot.saved_agent_name for slot in self.explorers.slots if slot.saved_agent_name
                )
            else:
                names.extend(name for name in self.checkpoint.explorer_pool_agents if name)
        elif workgroup_name == EXPERIMENTERS_WORKGROUP_NAME and self.has_team_experimenter():
            if self.experiments.saved_agent_names:
                names.extend(self.experiments.saved_agent_names)
            else:
                names.extend(self.checkpoint.experimenter_pool_agents)
        return tuple(
            dict.fromkeys(
                name
                for name in names
                if name and (group is None or not group.is_member_retired(name))
            )
        )

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved and 0-token steerable member names belonging to `workgroup_name`."""
        names: list[str] = list(self.bound_unspawned_member_names(workgroup_name))
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if workgroup_name == EXPLORERS_WORKGROUP_NAME:
            names.extend(self.explorers.active_slot_agent_names())
        elif workgroup_name == EXPERIMENTERS_WORKGROUP_NAME and self.has_team_experimenter():
            names.extend(self.experiments.active_slot_agent_names())
        return tuple(
            dict.fromkeys(
                name
                for name in names
                if name and (group is None or not group.is_member_retired(name))
            )
        )

    def logical_workgroup_names(self) -> tuple[str, ...]:
        """Include `explorers` and `experimenters` pools even before their first member spawns."""
        extra = [EXPLORERS_WORKGROUP_NAME]
        if self.has_team_experimenter():
            extra.append(EXPERIMENTERS_WORKGROUP_NAME)
        return tuple(dict.fromkeys((*super().logical_workgroup_names(), *extra)))

    def team_graph_metadata(self) -> dict[str, object]:
        """Publish live topology, slot scaling, and hardware queues for `Work progress -> Agent team`."""
        items = self.exploration_pool.list()
        queued_ids = [
            it.exploration_id
            for it in items
            if it.exploration_id and it.status == "queued_for_experiment"
        ]
        running_explorer_item_ids = {
            slot.active_item_id
            for slot in self.explorers.slots
            if slot.active_item_id
            and slot.agent is not None
            and slot.agent.state == AgentState.RUNNING
        }
        pending_conclusions = [
            it.exploration_id
            for it in items
            if it.exploration_id
            and it.status in ("exploring", "selecting")
            and (
                bool(it.experiment_result)
                or bool(it.measurements)
                or it.measured_at_seconds is not None
            )
            and it.exploration_id not in running_explorer_item_ids
        ]
        pending_reviews = [
            f"#{it.exploration_id}"
            for it in items
            if it.exploration_id and it.status == "pending_confirmation"
        ]
        authors = {
            it.exploration_id: it.explorer_name
            for it in items
            if it.exploration_id and it.explorer_name
        }
        desired = self.explorers.desired_active_slots() if self.task.current_task else 0
        max_auth = self.authorized_explorer_slots() if self.task.current_task else 0
        active_explorers = sum(
            1
            for s in self.explorers.slots
            if s.agent is not None and s.agent.state == AgentState.RUNNING
        )
        meta: dict[str, object] = {
            "explorer_slots": [active_explorers, max_auth],
            "pending_explorer_slots": max(0, desired - len(self.explorers.slots)),
            "queued_experiment_ids": queued_ids,
            "pending_conclusion_ids": pending_conclusions,
            "experiment_authors": authors,
            "authored_workgroups": [EXPLORERS_WORKGROUP_NAME],
            "control_pools": ["watchdogs", "checkers", "knowledge"],
        }
        if pending_reviews:
            meta["pool_queues"] = {"checkers": pending_reviews}
        return meta

    def pace_telemetry(self) -> dict[str, object] | None:
        """Return O(1) session budgets, runtime, queue depth, and spend telemetry."""
        rev = self.task.current_task
        if rev is None:
            return None
        eff = resolve_effective_session_budget_and_usage(
            self.session_directory,
            own_usage=self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        budgets = eff.budgets
        combined = eff.combined_usage.total
        return {
            "elapsed_seconds": round(eff.effective_elapsed_seconds, 1),
            "time_budget_seconds": budgets.time_budget,
            "used_tokens": combined.total_tokens if eff.is_coupled else self.task.used_tokens,
            "token_budget": budgets.token_budget,
            "used_cost_usd": round(
                combined.cost_usd if eff.is_coupled else self.task.used_cost_usd,
                4,
            ),
            "cost_budget_usd": budgets.cost_budget,
            "experiment_queue_depth": len(self.experiments.fifo_queue),
            "desired_active_explorers": self.explorers.desired_active_slots(),
        }

    def comparison_catalog_summary(self, *, max_inline_series: int = 16) -> list[dict[str, object]]:
        """Build compact `#0` baseline, frontier, and external reference-frame rows for role prompts."""
        catalog_rows = self.exploration_pool.comparison_catalog()
        if not catalog_rows:
            return []
        items = self.exploration_pool.list()
        primary_pairs: set[tuple[str, str]] = set()
        mature_conds: set[str] = set()
        for it in items:
            if it.status in (
                "selecting",
                "exploring",
                "queued_for_experiment",
                "experimenting",
                "mature",
                "reference",
            ):
                for tm in it.target_metrics:
                    primary_pairs.add((tm.condition, tm.metric))
            if it.status == "mature":
                for m in it.measurements:
                    if m.status == "valid" and m.value is not None:
                        mature_conds.add(m.condition)

        ranked: list[tuple[tuple[int, int, int], dict[str, object]]] = []
        unmatched_rows: list[dict[str, object]] = []
        mature_seen: dict[str, int] = {}
        for idx, entry in enumerate(catalog_rows):
            if "unmatched_external_landmarks" in entry:
                unmatched_rows.append(dict(entry))
                continue
            best_val = entry.get("best_value")
            best_src = entry.get("best_source")
            best_is_reference = False
            if best_val is None:
                base_v = entry.get("baseline_value")
                if base_v is not None:
                    best_val = base_v
                    best_src = entry.get("baseline_source") or f"#{BASELINE_ID}"
                    best_is_reference = "(reference)" in str(best_src)
                else:
                    ref_v = entry.get("best_reference_value")
                    if ref_v is None:
                        continue
                    best_val = ref_v
                    raw_ref_src = entry.get("best_reference_source")
                    ref_id = (
                        str(raw_ref_src).strip().lstrip("#")
                        if raw_ref_src is not None
                        else BASELINE_ID
                    )
                    best_src = f"#{ref_id} (reference only)"
                    best_is_reference = True
            best_item_id = (
                str(best_src).strip().lstrip("#").split()[0]
                if best_src is not None
                else BASELINE_ID
            )
            condition = str(entry.get("condition") or "")
            metric = str(entry.get("metric") or "")
            row: dict[str, object] = {
                "condition": condition,
                "metric": metric,
                "unit": str(entry.get("unit") or ""),
                "direction": str(entry.get("direction") or "higher"),
                "baseline_value": entry.get("baseline_value"),
                "baseline_settled": bool(entry.get("baseline_settled")),
                "best_value": best_val,
                "best_item_id": best_item_id,
                "best_source": str(best_src) if best_src is not None else f"#{best_item_id}",
                "best_is_reference": best_is_reference,
            }
            if entry.get("best_reference_value") is not None:
                row["best_reference_value"] = entry.get("best_reference_value")
                row["best_reference_source"] = entry.get("best_reference_source")
            if raw_landmarks := entry.get("landmarks"):
                row["landmarks"] = raw_landmarks
            if strongest_floor := entry.get("strongest_floor"):
                row["strongest_floor"] = strongest_floor
                vs_floor = entry.get("best_vs_floor")
                fl_pct = (
                    vs_floor.get("relative_vs_anchor_pct")
                    if isinstance(vs_floor, Mapping)
                    else None
                )
                row["best_vs_floor_pct"] = (
                    round(float(fl_pct), 2) if isinstance(fl_pct, (int, float)) else None
                )
            if strongest_target := entry.get("strongest_target"):
                row["strongest_target"] = strongest_target
                vs_target = entry.get("best_vs_target")
                tg_pct = (
                    vs_target.get("relative_vs_anchor_pct")
                    if isinstance(vs_target, Mapping)
                    else None
                )
                row["best_vs_target_pct"] = (
                    round(float(tg_pct), 2) if isinstance(tg_pct, (int, float)) else None
                )
            is_mature_lead = False
            if condition in mature_conds and mature_seen.get(condition, 0) < 2:
                mature_seen[condition] = mature_seen.get(condition, 0) + 1
                is_mature_lead = True
            if row.get("landmarks") or (condition, metric) in primary_pairs or is_mature_lead:
                tier = 0
            elif entry.get("baseline_value") is not None:
                tier = 1
            else:
                tier = 2
            advanced_rank = 0 if best_item_id != BASELINE_ID else 1
            ranked.append(((tier, advanced_rank, idx), row))

        if max_inline_series > 0 and len(ranked) > max_inline_series:
            selected = sorted(ranked, key=lambda r: r[0])[:max_inline_series]
            selected.sort(key=lambda r: r[0][2])
            catalog = [r for _, r in selected]
            catalog.append(
                {
                    "omitted_diagnostic_series": len(ranked) - len(selected),
                    "exploration_map_path": str(self.exploration_map_path),
                }
            )
            catalog.extend(unmatched_rows)
            return catalog
        return [r for _, r in ranked] + unmatched_rows

    def active_workflow_source(self) -> str:
        """Return active workflow spec governing newly created nodes."""
        return str(self.config.workflow_name)

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Return active prompt directories for this workflow."""
        return tuple(Path(p).resolve() for p in self.prompts_dirs)

    def default_compaction_reanchor_paths(self, target_agent: BaseAgent) -> tuple[Path, ...]:
        """Return built-in Stigmergy priority paths (excluding inline `operator_intent.md`) after compaction."""
        priority = [
            path
            for path in (
                self.target_profile_path,
                self.knowledge_store.session_index_path,
                self.reference_landmarks_path,
                self.exploration_map_path,
            )
            if path.is_file()
        ]
        for extra in super().compaction_reanchor_paths(target_agent):
            if len(priority) >= 6:
                break
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    # ------------------------------------------------------------------
    # State mutations, checkpointing, and Watchdog actions
    # ------------------------------------------------------------------

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect bound Explorer slots and queued evaluations."""
        protected = super().live_protected_workspace_ids()
        for slot in tuple(self.explorers.slots):
            if slot.active_item_id:
                protected.add(slot.active_item_id)
        protected.update(tuple(self.experiments.fifo_queue))
        return protected

    def resolve_saved_member_agent_config(
        self,
        role_name: str,
        agent_name: str,
        *,
        preferred_harness: str | None = None,
    ) -> AgentConfig | None:
        """Resolve atomic `(harness, model, effort)` for unspawned slot/worker seats and retired members."""
        base_cfg = super().resolve_saved_member_agent_config(
            role_name,
            agent_name,
            preferred_harness=preferred_harness,
        )
        if preferred_harness is not None or role_name not in (
            ExplorerAgent.role_name,
            ExperimenterAgent.role_name,
        ):
            return base_cfg
        is_explorer = role_name == ExplorerAgent.role_name
        role_cls = ExplorerAgent if is_explorer else ExperimenterAgent
        role_quotas = self.agent_scheduler.role_quotas_snapshot(role_cls)
        first_healthy = next(
            (
                s
                for s, lim in tuple(role_quotas.items())
                if lim != 0 and not self.agent_scheduler.is_pair_exhausted(s[0], s[1])
            ),
            None,
        )
        if not is_explorer:
            exp_slot = next(
                (
                    s
                    for s in tuple(self.experiments._slots.values())
                    if s.seat_name == agent_name or s.saved_agent_name == agent_name
                ),
                None,
            )
            pref = (
                exp_slot.preferred_settings[0]
                if (exp_slot is not None and exp_slot.preferred_settings is not None)
                else None
            )
            prof = (
                exp_slot.preferred_settings[1]
                if (exp_slot is not None and exp_slot.preferred_settings is not None)
                else None
            )
            if pref is None and base_cfg is not None:
                pref = (canonical_harness_name(base_cfg.harness), base_cfg.model, base_cfg.effort)
            chosen = (
                pref
                if (
                    pref is not None
                    and role_quotas.get(pref, 0) != 0
                    and not self.agent_scheduler.is_pair_exhausted(pref[0], pref[1])
                )
                else (first_healthy or pref)
            )
            if chosen is None or chosen[1] is None:
                return base_cfg
            return AgentConfig(
                harness=chosen[0],
                model=chosen[1],
                effort=chosen[2],
                max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
                auto_compact_tokens=self.agent_scheduler.auto_compact_tokens,
                specialty=prof[0] if prof is not None else (base_cfg.specialty if base_cfg else ""),
                skills=prof[1] if prof is not None else (base_cfg.skills if base_cfg else ()),
                knowledge=prof[2] if prof is not None else (base_cfg.knowledge if base_cfg else ()),
            )
        slot = next(
            (
                s
                for s in tuple(self.explorers.slots)
                if self.explorers.resolve_slot_seat_name(s.slot_index, s.saved_agent_name)
                == agent_name
            ),
            None,
        )
        if slot is None and not any(s[1] is not None for s in tuple(role_quotas)):
            return base_cfg
        pref = slot.preferred_settings if slot is not None else None
        if pref is None and slot is not None and slot.active_item_id:
            with suppress(FileNotFoundError):
                if m := self.exploration_pool.get(slot.active_item_id).explorer_model:
                    pref = next(
                        (s for s, lim in tuple(role_quotas.items()) if lim != 0 and s[1] == m),
                        None,
                    )
        if pref is None and base_cfg is not None:
            pref = (canonical_harness_name(base_cfg.harness), base_cfg.model, base_cfg.effort)
        chosen = (
            pref
            if (
                pref is not None
                and role_quotas.get(pref, 0) != 0
                and not self.agent_scheduler.is_pair_exhausted(pref[0], pref[1])
            )
            else (first_healthy or pref)
        )
        if chosen is None or chosen[1] is None:
            return base_cfg
        prof = slot.preferred_profile if slot is not None else None
        return AgentConfig(
            harness=chosen[0],
            model=chosen[1],
            effort=chosen[2],
            max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
            auto_compact_tokens=self.agent_scheduler.auto_compact_tokens,
            specialty=prof[0] if prof is not None else (base_cfg.specialty if base_cfg else ""),
            skills=prof[1] if prof is not None else (base_cfg.skills if base_cfg else ()),
            knowledge=prof[2] if prof is not None else (base_cfg.knowledge if base_cfg else ()),
        )

    def save_checkpoint(self) -> None:
        """Atomically persist `<session>/runtime/workflow/checkpoint.json`."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records = self._collect_checkpoint_retired_records(self.checkpoint.retired_records)
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name,
                    self.checkpoint.coordinator_name,
                ),
                "experimenter_env_ready": self.experiments.env_ready,
                "experimenter_pool_agents": self.experiments.snapshot_agent_names(),
                "experimenter_checkins": self.experiments.snapshot_checkins(),
                "experimenter_claims": self.experiments.snapshot_claims(),
                "experiment_started_at_elapsed": (
                    self.experiments.snapshot_experiment_started_at_elapsed()
                ),
                "explorer_pool_agents": self.explorers.snapshot_agent_names(),
                "queued_experiments": self.experiments.snapshot_queue(),
                "queued_run_dirs": self.experiments.snapshot_queued_run_dirs(),
                "explorer_active_steps": self.explorers.snapshot_active_steps(),
                "experiment_return_steps": self.explorers.snapshot_experiment_return_steps(),
                "pending_checks": self.explorers.snapshot_pending_checks(),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
                "coordinator_settled_event_ids": list(self.coordinator_settled_event_ids),
                "coordinator_decision_log": list(self.coordinator_decision_log),
                "coordinator_open_watchpoints": list(self.coordinator_open_watchpoints),
            }
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    def has_pending_closeout_request(self) -> bool:
        """Return `True` when a promoted candidate is awaiting `VERIFY_CLOSEOUT` sign-off."""
        return bool(
            self.checkpoint.pending_closeout_candidate_id and self.task.recorded_stop is None
        )

    def pending_closeout_candidate_id(self) -> str | None:
        """Return the exploration item ID currently awaiting `VERIFY_CLOSEOUT`, if any."""
        return self.checkpoint.pending_closeout_candidate_id

    def describe_pending_closeout_request(self) -> str:
        """Describe a persisted closeout audit request after `forersi resume`."""
        cid = self.checkpoint.pending_closeout_candidate_id
        cond = (self.checkpoint.pending_stop_condition or "").strip()
        ev = (self.checkpoint.pending_stop_evidence or "").strip()
        if cond:
            prefix = f"Candidate `#{cid}` stop condition `{cond}`: "
        else:
            prefix = f"Candidate `#{cid}` closeout verification: "
        return prefix + (ev or "Verify deliverables on disk against `operator_intent.md`.")

    def enqueue_coordinator_followup_directions(
        self,
        directions: Sequence[str],
        *,
        source_summary: str = "",
    ) -> None:
        """Push resident `Coordinator` follow-up directions into `checkpoint.requested_directions` and wake slots."""
        cleaned = [d.strip() for d in directions if d and d.strip()]
        if not cleaned:
            return
        claimed = {
            s.suggested_direction
            for s in tuple(self.explorers.slots)
            if not self.explorers.slot_has_committed_direction(s) and s.suggested_direction
        }
        for direction in cleaned:
            if direction not in claimed and direction not in self.checkpoint.requested_directions:
                self.checkpoint.requested_directions.append(direction)
        _ = source_summary
        self.explorers.wake_all()

    async def apply_coordinator_closeout_verdict(
        self,
        *,
        approved: bool,
        summary: str,
        followup_directions: Sequence[str] = (),
    ) -> dict[str, object]:
        """Execute `TaskStop` on `approved=True`, or resume slots on `False`."""
        pending_cid = self.checkpoint.pending_closeout_candidate_id
        verified_cid = (
            getattr(self.coordinator, "active_closeout_candidate_id", None)
            if self.coordinator is not None
            else None
        )
        cid = verified_cid or pending_cid
        stop_cond = self.checkpoint.pending_stop_condition
        prior_evidence = (self.checkpoint.pending_stop_evidence or "").strip()

        if approved:
            await self.knowledge_live_sidecar.flush_tail_before_closeout()
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                matches_pending = (
                    verified_cid is None or pending_cid is None or pending_cid == verified_cid
                )
                merged_evidence = (
                    f"{prior_evidence}\nCoordinator closeout verification: {summary}".strip()
                    if (matches_pending and prior_evidence)
                    else summary
                )
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=(
                            (stop_cond if matches_pending else None)
                            or "Coordinator verified final closeout"
                        ),
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=merged_evidence,
                    )
                )
            self.checkpoint.pending_closeout_candidate_id = None
            self.checkpoint.pending_stop_condition = None
            self.checkpoint.pending_stop_evidence = None
            self._record_active_coordinator_event_ids()
            self.save_checkpoint()
            return {"approved": True, "candidate_id": cid, "summary": summary}

        preserve_newer_pending = (
            verified_cid is not None and pending_cid is not None and pending_cid != verified_cid
        )
        if not preserve_newer_pending:
            self.checkpoint.pending_closeout_candidate_id = None
            self.checkpoint.pending_stop_condition = None
            self.checkpoint.pending_stop_evidence = None
        cleaned_dirs = [d.strip() for d in followup_directions if d and d.strip()] or [summary]
        self.enqueue_coordinator_followup_directions(cleaned_dirs, source_summary=summary)
        record_operator_intent(
            self.session_directory,
            source="Coordinator closeout follow-up",
            note=(
                f"Hold off on closing out `#{cid or '?'}`: items still open:\n{summary}\n"
                + "\n".join(f"- {d}" for d in cleaned_dirs)
            ),
        )
        await self.relay_operator_intent_update(
            f"Hold off on closing out `#{cid or '?'}`: items still open:\n{summary}",
            sender="coordinator",
        )
        self._record_active_coordinator_event_ids()
        self.save_checkpoint()
        return {"approved": False, "candidate_id": cid, "followup_directions": cleaned_dirs}

    def restore_saved_state(self) -> None:
        """Restore `checkpoint.json`, member counters, retired transcripts, and subflow drivers."""
        self.checkpoint = load_checkpoint(self.session_directory)
        self._restore_common_checkpoint_fields(
            self.checkpoint,
            coordinator_role_name=CoordinatorAgent.role_name,
        )
        if self.has_baseline_item():
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(BASELINE_ID).status == "mature":
                    self.checkpoint.baseline_settled = True
        self.sync_exploration_policy_from_revision()
        self.experiments.restore_from_checkpoint()
        self.explorers.restore_from_checkpoint()
        if any(slot.saved_agent_name for slot in self.explorers.slots):
            self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        if self.experiments.saved_agent_names:
            self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)

    async def relay_operator_intent_update(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake idle pools and `Watchdog` after an `operator_intent.md` update without preempting active turns."""
        _ = sender
        cleaned = notice.strip()
        if not cleaned or self.shutting_down:
            return []
        if self.watchdog_sidecar_running:
            self.request_watchdog_review("operator_intent_updated")
        self.explorers.wake_all()
        self.experiments.notify_queue()
        self.save_checkpoint()
        return []

    def notify_operator_direction_queued(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake idle `Explorer` slots so `SELECT_DIRECTION` picks up `checkpoint.requested_directions`."""
        _ = sender
        if not notice.strip() or self.shutting_down:
            return []
        self.explorers.wake_all()
        self.save_checkpoint()
        return []

    async def reconcile_live_quota_recovery(self) -> bool:
        """Restore recovered primary quotas, rotate excess fallback workers, and wake waiting loops."""
        recovered = await super().reconcile_live_quota_recovery()
        if not recovered or self.shutting_down:
            return recovered
        if (checker_sub := self.checker_sidecar.subworkflow) is not None:
            await checker_sub.agent_scheduler.sync_exhaustion_from(self.agent_scheduler)
            if hasattr(checker_sub, "notify_checker_pool_waiters"):
                await checker_sub.notify_checker_pool_waiters()
        if self.knowledge_live_sidecar.subworkflow is not None:
            await self.knowledge_live_sidecar.subworkflow.agent_scheduler.sync_exhaustion_from(
                self.agent_scheduler
            )
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        self.explorers.wake_all()
        self.experiments.notify_queue()
        self.coordinator_wake_event.set()
        return True

    async def _notify_experiment_resources_updated(self, revision: TaskRevision) -> None:
        """Deliver a concise inbox notice to active `Experimenter` seats when `experiment_resources` changes."""
        if not self.has_team_experimenter() or self.shutting_down:
            return
        units = revision.task_submission.constraints.resources.experiment_resources.units
        if units:
            unit_list = ", ".join(f"`{uid}`" for uid in sorted(units))
            units_clause = f" ({len(units)} unit(s): {unit_list})"
        else:
            units_clause = " (no explicit units declared; default exclusive allocation)"
        notice = (
            f"Task revision #{revision.revision_number} updated "
            f"`constraints.resources.experiment_resources`{units_clause}. "
            "Re-read the updated resource units before scheduling or claiming new runs."
        )
        exp_group = self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
        live_by_name: dict[str, BaseAgent] = {
            member.agent_name: member
            for member in exp_group.agents.values()
            if not member.agent_runtime.closed
            and member.state not in (AgentState.RETIRED, AgentState.FAILED)
        }
        notified: set[str] = set()
        for agent_name, member in live_by_name.items():
            full_name = member.get_full_name()
            await self.deliver_agent_notice(
                member,
                notice,
                sender="coordinator",
                steer=False,
                recipient=full_name,
            )
            notified.add(agent_name)
        for seat_name in self.experiments.active_slot_agent_names():
            if not seat_name or seat_name in notified:
                continue
            exp_group.stash_saved_inbox(
                seat_name,
                [
                    {
                        "sender": "coordinator",
                        "message": notice,
                        "recipient": f"{EXPERIMENTERS_WORKGROUP_NAME}/{seat_name}",
                    }
                ],
            )
            notified.add(seat_name)

    async def on_coordinator_task_revised(
        self,
        previous: TaskRevision,
        current: TaskRevision,
    ) -> None:
        """Sync role pools; notify idle loops quietly only when non-scheduling requirements changed."""
        self.sync_exploration_policy_from_revision(previous=previous, current=current)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(current)
        await self.knowledge_live_sidecar.sync_with_parent(current)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        resources_changed = (
            previous.task_submission.constraints.resources.experiment_resources
            != current.task_submission.constraints.resources.experiment_resources
        )
        if resources_changed:
            await self._notify_experiment_resources_updated(current)
        self.watchdog_wake.set()
        if not self.same_task_requirements(previous, current):
            notice = (
                f"Task requirements updated to revision #{current.revision_number} in "
                f"`{self.operator_intent_path}`."
            )
            await self.relay_operator_intent_update(notice, sender="coordinator")
            if resources_changed:
                self.experiments.notify_queue(force_recheck=True)
            return
        self.explorers.wake_all()
        self.experiments.notify_queue(force_recheck=resources_changed)
        self.save_checkpoint()

    def _reconcile_unspawned_pool_quotas(self) -> None:
        """Align unspawned `Explorer` and `Experimenter` saved slots with current role quotas."""
        if self.task.current_task is None or self.subworkflow_reparse_task:
            return
        self.explorers._trim_idle_slots(self.authorized_explorer_slots())
        self.checkpoint.explorer_pool_agents = self.explorers.snapshot_agent_names()
        desired_workers = self.authorized_experimenter_slots()
        trimmed = self.experiments._trim_unspawned_over_quota_saved_names(desired_workers)
        scaled_up = self.experiments.ensure_saved_slot_names(desired_workers)
        if trimmed or scaled_up:
            self.checkpoint.experimenter_pool_agents = list(self.experiments.saved_agent_names)
            self.save_checkpoint()

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply external `TaskRevision` quota edits and trim idle saved pool seats in `standby`."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await self.apply_saved_task_quotas(revision)
        self.sync_exploration_policy_from_revision(previous=prior_revision, current=revision)
        self._reconcile_unspawned_pool_quotas()
        self.publish_agent_states(paused_all=self.standby)
        await sync_workflow_sidebar_panes(self)

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates, rotating idle over-quota workers immediately."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await super().on_external_task_revision(revision)
        self.sync_exploration_policy_from_revision(previous=prior_revision, current=revision)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(revision)
        await self.knowledge_live_sidecar.sync_with_parent(revision)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        resources_changed = (
            prior_revision is not None
            and prior_revision.task_submission.constraints.resources.experiment_resources
            != revision.task_submission.constraints.resources.experiment_resources
        )
        if resources_changed:
            await self._notify_experiment_resources_updated(revision)
        self.watchdog_wake.set()
        self.explorers.wake_all()
        self.experiments.notify_queue(force_recheck=resources_changed)
        self.save_checkpoint()

    def notify_team_message_received(
        self,
        *,
        direct: bool,
        urgent: bool,
        target: str | None = None,
    ) -> None:
        """Wake resting `Coordinator`, `Explorer`, or `Experimenter` seats when addressed directly."""
        if not direct:
            return
        wg_part, sep, _ = (target or "").partition("/")
        clean_wg = wg_part.strip() if sep else ""
        if clean_wg == self.config.GLOBAL_WORKGROUP_NAME:
            super().notify_team_message_received(direct=direct, urgent=urgent, target=target)
        elif clean_wg == EXPLORERS_WORKGROUP_NAME:
            self.explorers.wake_all()
        elif clean_wg == EXPERIMENTERS_WORKGROUP_NAME:
            self.experiments.notify_queue()
        else:
            super().notify_team_message_received(direct=direct, urgent=urgent, target=target)
            self.explorers.wake_all()
            self.experiments.notify_queue()

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver `Watchdog` guidance via queued `inbox` (default) or urgent `preempt_and_steer`."""
        delivered: list[str] = []
        woke_explorer = False
        woke_experimenter = False
        workgroup_members = tuple(
            member for wg in tuple(self.workgroups.values()) for member in wg.agents.values()
        )
        eligible_members = tuple(
            m
            for m in dict.fromkeys(
                (
                    *tuple(self.agent_scheduler.active_agents),
                    *tuple(self.agent_scheduler.dormant_agents),
                    *workgroup_members,
                )
            )
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in eligible_members}
        live_canonical = tuple(members_by_full)
        root_wf = self.team_root_workflow()
        for raw_target, text in steers.items():
            target = raw_target.strip().strip("\"'`").strip()
            matched_full = resolve_canonical_member_target(target, live_canonical)
            member = members_by_full.get(matched_full) if matched_full is not None else None
            if member is not None:
                full_name = member.get_full_name()
                if preempt:
                    await member.preempt_and_steer(text, sender=sender)
                    delivered.append(full_name)
                else:
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    if await self.deliver_agent_notice(
                        member,
                        text,
                        sender=sender,
                        steer=False,
                        recipient=full_name,
                    ):
                        delivered.append(full_name)
                if member.role_name == ExplorerAgent.role_name:
                    woke_explorer = True
                elif member.role_name == ExperimenterAgent.role_name:
                    woke_experimenter = True
                continue

            slot = self._match_watchdog_explorer_slot(target)
            if slot is not None:
                saved_short = self.explorers.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                )
                slot.saved_agent_name = saved_short
                full_name = f"{EXPLORERS_WORKGROUP_NAME}/{saved_short}"
                root_wf.shared_docs.append_message(
                    sender=sender,
                    scope="member",
                    audience=full_name,
                    message=text,
                )
                exp_group = self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                exp_group.stash_saved_inbox(
                    saved_short,
                    [{"sender": sender, "message": text, "recipient": full_name}],
                )
                self.save_checkpoint()
                delivered.append(full_name)
                woke_explorer = True
                continue

            experimenter_short = self._match_watchdog_experimenter_seat(target)
            if experimenter_short is not None:
                if (
                    worker_idx := self.experiments._worker_index_for_seat(experimenter_short)
                ) is not None:
                    self.experiments._set_worker_saved_agent_name(
                        worker_idx,
                        experimenter_short,
                    )
                full_name = f"{EXPERIMENTERS_WORKGROUP_NAME}/{experimenter_short}"
                root_wf.shared_docs.append_message(
                    sender=sender,
                    scope="member",
                    audience=full_name,
                    message=text,
                )
                exp_group = self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
                exp_group.stash_saved_inbox(
                    experimenter_short,
                    [{"sender": sender, "message": text, "recipient": full_name}],
                )
                self.save_checkpoint()
                delivered.append(full_name)
                woke_experimenter = True
        if woke_explorer:
            self.explorers.wake_all()
        if woke_experimenter:
            self.experiments.notify_queue()
        return delivered

    def _match_watchdog_explorer_slot(self, target: str) -> ExplorerSlot | None:
        """Resolve an `ExplorerSlot` by live/saved seat, predecessor generation, slot alias, or `#<item_id>`."""
        if ExplorerAgent.role_name not in self.watchdog_preemptable_role_names:
            return None
        clean = target.strip().strip("\"'`").strip()
        if not clean:
            return None
        item_token = clean.lstrip("#") if clean.startswith("#") else ""
        slots = tuple(self.explorers.slots)
        slot_by_canonical: dict[str, ExplorerSlot] = {}
        for slot in slots:
            if slot.agent is not None and clean in (
                slot.agent.get_full_name(),
                slot.agent.agent_name,
            ):
                return slot
            default_short = (
                slot.agent.agent_name
                if slot.agent is not None
                and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                else self.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
            )
            full_key = f"{EXPLORERS_WORKGROUP_NAME}/{default_short}"
            slot_by_canonical[full_key] = slot
            aliases = {
                default_short,
                full_key,
                f"slot-{slot.slot_index}",
                f"{EXPLORERS_WORKGROUP_NAME}/slot-{slot.slot_index}",
                f"explorer-{slot.slot_index + 1}",
                f"{EXPLORERS_WORKGROUP_NAME}/explorer-{slot.slot_index + 1}",
            }
            if clean in aliases:
                return slot
            if item_token and slot.active_item_id == item_token:
                return slot
        resolved_full = resolve_canonical_member_target(clean, tuple(slot_by_canonical))
        return slot_by_canonical.get(resolved_full) if resolved_full is not None else None

    def _match_watchdog_experimenter_seat(self, target: str) -> str | None:
        """Resolve a 0-token waiting `Experimenter` seat name across predecessor generations and `_`/`-`."""
        if ExperimenterAgent.role_name not in self.watchdog_preemptable_role_names:
            return None
        clean = target.strip().strip("\"'`").strip()
        if not clean:
            return None
        slot_names = self.experiments.active_slot_agent_names()
        if not slot_names:
            return None
        canonical_by_full = {
            f"{EXPERIMENTERS_WORKGROUP_NAME}/{short_name}": short_name for short_name in slot_names
        }
        resolved_full = resolve_canonical_member_target(clean, tuple(canonical_by_full))
        return canonical_by_full.get(resolved_full) if resolved_full is not None else None

    def _resolve_item_patch_base(self, item: ExplorationItem) -> tuple[str | None, str | None]:
        """Resolve `(base_workspace_path, base_git_commit)` from `item`'s clean parent node or root checkout."""
        item_ws = (
            Path(item.code_workspace_path).resolve()
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else None
        )
        parent_ids: list[str] = []
        if item.provisioned_from_parent_id:
            parent_ids.append(item.provisioned_from_parent_id)
        for pid in item.parent_exploration_ids:
            if pid and pid not in parent_ids:
                parent_ids.append(pid)
        if item.exploration_id != BASELINE_ID and BASELINE_ID not in parent_ids:
            parent_ids.append(BASELINE_ID)
        for pid in parent_ids:
            with suppress(FileNotFoundError):
                parent_item = self.exploration_pool.get(pid)
                parent_ws_path = (
                    Path(parent_item.code_workspace_path).resolve()
                    if parent_item.code_workspace_path
                    and Path(parent_item.code_workspace_path).is_dir()
                    else None
                )
                parent_fp = (
                    parent_item.verified_workspace_fingerprint
                    or parent_item.submitted_workspace_fingerprint
                )
                parent_commit = (
                    resolve_clean_parent_git_commit(
                        item_ws,
                        baseline_workspace_path=parent_ws_path,
                        baseline_fingerprint=parent_fp,
                    )
                    if item_ws is not None
                    else (resolve_git_head(parent_ws_path) if parent_ws_path is not None else None)
                )
                if parent_ws_path is not None or parent_commit is not None:
                    return (
                        str(parent_ws_path) if parent_ws_path is not None else None,
                        parent_commit,
                    )
        record = read_session_workflow_record(self.session_directory) or {}
        raw_wd = record.get("working_directory")
        if isinstance(raw_wd, str) and raw_wd.strip():
            root_path = Path(raw_wd.strip()).expanduser()
            if root_path.is_dir():
                resolved_root = root_path.resolve()
                return str(resolved_root), resolve_git_head(resolved_root)
        return None, None

    def _enrich_preserved_node_briefing(
        self,
        slot: ExplorerSlot,
        briefing: Turn1Briefing,
        *,
        archive_patch: str | None,
    ) -> Turn1Briefing:
        """Append live workspace diff summary, safety patch path, and preserved slot drafts to `briefing`."""
        facts = list(briefing.verified_code_and_env_facts)
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.exploration_pool.get(slot.active_item_id)
                item_dir = self.exploration_pool.item_directory(slot.active_item_id)
                ws_block = ""
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                    if ws_lines:
                        ws_block = "\n" + "\n".join(ws_lines)
                patch_note = f" | safety_patch=`{archive_patch}`" if archive_patch else ""
                facts.append(
                    VerifiedFact(
                        source=str((item_dir / item.exploration_record_path).resolve()),
                        fact=(
                            f"Preserved candidate `#{slot.active_item_id}` (`{item.name}`) in step "
                            f"`{slot.state}` (workspace=`{item.code_workspace_path}`{patch_note}). "
                            f"Inspect existing edits before modifying or submitting.{ws_block}"
                        ),
                    )
                )
        return briefing.model_copy(update={"verified_code_and_env_facts": tuple(facts)})

    async def execute_watchdog_kick(
        self,
        target_member: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
        requires_restudy: bool,
        preserve_node: bool = False,
        sender: str,
    ) -> bool:
        """Execute `<1s` decentralized `kick_and_respawn` on `target_member` and tear down held leases."""
        target = target_member.strip().strip("\"'`").strip()
        slot = self._match_watchdog_explorer_slot(target)
        if slot is not None:
            # Serialize under the slot lock and apply `kick_and_respawn` + `apply_kick_transition`
            # BEFORE removing from the experiment queue or signaling `item_events[active_eid]` so a
            # woken `AWAIT_EXPERIMENT` slot can never allocate and immediately retire `#N+1`.
            async with self.explorers._slot_lock(slot.slot_index):
                if slot.state in (ExplorerStep.BLIND_CHECK, ExplorerStep.AWAIT_EXPERIMENT):
                    return False

                slot_short_name = (
                    slot.agent.agent_name
                    if slot.agent is not None
                    else self.explorers.resolve_slot_seat_name(
                        slot.slot_index, slot.saved_agent_name
                    )
                )
                effective_preserve = (
                    True
                    if slot.active_item_id == BASELINE_ID
                    else (preserve_node and slot.active_item_id is not None)
                )
                active_eid = slot.active_item_id
                reset_ws: str | None = None
                snapshot_ws: str | None = None
                archive_patch: str | None = None
                base_ws: str | None = None
                base_commit: str | None = None

                if active_eid:
                    with suppress(FileNotFoundError):
                        item = self.exploration_pool.get(active_eid)
                        base_ws, base_commit = await asyncio.to_thread(
                            self._resolve_item_patch_base,
                            item,
                        )
                        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                            attempts_dir = (
                                self.exploration_pool.item_directory(active_eid) / "attempts"
                            )
                            seq = (
                                len(list(attempts_dir.glob("attempt-*.patch"))) + 1
                                if attempts_dir.is_dir()
                                else 1
                            )
                            archive_patch = str(attempts_dir / f"attempt-{seq}.patch")
                            if effective_preserve:
                                snapshot_ws = item.code_workspace_path
                            else:
                                reset_ws = item.code_workspace_path

                if slot.state in (ExplorerStep.BLIND_CHECK, ExplorerStep.AWAIT_EXPERIMENT):
                    return False

                if effective_preserve:
                    slot.kick_preserve_node = True
                    slot.kick_reset_target = (
                        ExplorerStep.STUDY
                        if slot.state == ExplorerStep.STUDY
                        else ExplorerStep.WORK
                    )
                    briefing = await asyncio.to_thread(
                        self._enrich_preserved_node_briefing,
                        slot,
                        briefing,
                        archive_patch=archive_patch,
                    )
                else:
                    slot.kick_preserve_node = False
                    if requires_restudy or (preserve_node and slot.state == ExplorerStep.STUDY):
                        reset_target = ExplorerStep.STUDY
                    else:
                        reset_target = self.explorers.default_reset_origin()
                    slot.kick_reset_target = reset_target

                def _cleanup_kicked_experiment_queue() -> None:
                    if not active_eid:
                        return
                    if active_eid != BASELINE_ID:
                        with suppress(FileNotFoundError):
                            active_item = self.exploration_pool.get(active_eid)
                            if active_item.status in ("queued_for_experiment", "experimenting"):
                                if effective_preserve:
                                    self.exploration_pool.update(
                                        active_eid,
                                        status=(
                                            "exploring"
                                            if active_item.direction_committed
                                            else "selecting"
                                        ),
                                        experiment_result=None,
                                        experiment_summary=(
                                            f"Interrupted for clean Turn-1 continuation: {reason}"
                                        ),
                                    )
                                else:
                                    self.exploration_pool.update(
                                        active_eid,
                                        status="retired",
                                        branch_stop_reason=redact_worker_budget_figures(
                                            f"Watchdog circuit-breaker respawn: {reason}"
                                        ),
                                    )
                        self.experiments.remove_from_queue(active_eid)
                    elif ev := self.experiments.item_events.get(active_eid):
                        ev.set()

                live_agent = slot.agent
                if live_agent is not None:
                    directive = KickDirective(
                        reason=reason,
                        sender=sender,
                        briefing=briefing,
                        reset_workspace_path=reset_ws,
                        snapshot_workspace_path=snapshot_ws,
                        archive_patch_path=archive_patch,
                        base_workspace_path=base_ws,
                        base_git_commit=base_commit,
                    )
                    was_mid_turn = (
                        live_agent.foreground_turn_lock.locked()
                        or live_agent.agent_runtime.turn_active
                    )
                    kicked = await live_agent.kick_and_respawn(directive)
                    if kicked or slot.agent is not None:
                        if kicked and not was_mid_turn:
                            self.explorers.apply_kick_transition(
                                slot,
                                preserve=effective_preserve,
                                reason=reason,
                            )
                            _cleanup_kicked_experiment_queue()
                            self.save_checkpoint()
                        elif kicked:
                            _cleanup_kicked_experiment_queue()
                        self.explorers.wake_all()
                        return kicked
                    slot_short_name = slot.saved_agent_name or live_agent.agent_name

                base_checkout = Path(base_ws) if base_ws else None
                if reset_ws:
                    await asyncio.to_thread(
                        archive_and_reset_git_workspace,
                        Path(reset_ws),
                        Path(archive_patch) if archive_patch else None,
                        base_checkout=base_checkout,
                        base_git_commit=base_commit,
                    )
                elif snapshot_ws and archive_patch:
                    await asyncio.to_thread(
                        snapshot_git_workspace_patch,
                        Path(snapshot_ws),
                        Path(archive_patch),
                        base_checkout=base_checkout,
                        base_git_commit=base_commit,
                    )

                exp_group = self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                next_short = await asyncio.to_thread(
                    retire_unspawned_member_onto_successor_seat,
                    self,
                    exp_group,
                    slot_short_name,
                    role_name=ExplorerAgent.role_name,
                    reason=reason,
                    briefing=briefing,
                    kind=briefing.kind,
                    force_advance=(active_eid is not None),
                )
                slot.saved_agent_name = next_short
                self.explorers.apply_kick_transition(
                    slot,
                    preserve=effective_preserve,
                    reason=reason,
                )
                _cleanup_kicked_experiment_queue()
                self.save_checkpoint()
                self.publish_agent_states()
                await sync_workflow_sidebar_panes(self)
                self.explorers.wake_all()
                return True

        workgroup_exp_members = tuple(
            member for wg in tuple(self.workgroups.values()) for member in wg.agents.values()
        )
        live_exp_members = tuple(
            m
            for m in dict.fromkeys(
                (
                    *tuple(self.agent_scheduler.active_agents),
                    *tuple(self.agent_scheduler.dormant_agents),
                    *workgroup_exp_members,
                )
            )
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name == ExperimenterAgent.role_name
            and m.role_name in self.watchdog_preemptable_role_names
        )
        exp_by_full = {m.get_full_name(): m for m in live_exp_members}
        matched_exp_full = resolve_canonical_member_target(target, tuple(exp_by_full))
        exp_member = exp_by_full.get(matched_exp_full) if matched_exp_full is not None else None
        if exp_member is not None:
            kicked = await exp_member.kick_and_respawn(
                KickDirective(
                    reason=reason,
                    sender=sender,
                    briefing=briefing,
                )
            )
            self.experiments.notify_queue(force_recheck=True)
            return kicked

        experimenter_short = self._match_watchdog_experimenter_seat(target)
        if experimenter_short is None:
            return False

        exp_group = self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
        worker_idx = self.experiments._worker_index_for_seat(experimenter_short)
        if worker_idx is None:
            worker_idx = max(0, parse_member_seat_and_generation(experimenter_short)[1] - 1)
        next_exp_short = await asyncio.to_thread(
            retire_unspawned_member_onto_successor_seat,
            self,
            exp_group,
            experimenter_short,
            role_name=ExperimenterAgent.role_name,
            reason=reason,
            briefing=briefing,
            kind=briefing.kind,
        )
        self.experiments._set_worker_saved_agent_name(worker_idx, next_exp_short)
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        self.experiments.notify_queue(force_recheck=True)
        return True

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        """Apply verified measurement invalidation, `mature` demotion, or quota repair."""
        invalidated, demoted = self._apply_watchdog_pool_mutations(
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            reason=reason,
        )
        affected_ids = {
            raw_id.strip().lstrip("#")
            for raw_id in (*invalidate_node_ids, *demote_mature_node_ids)
            if raw_id.strip().lstrip("#") and raw_id.strip().lstrip("#") != BASELINE_ID
        }
        for eid in affected_ids:
            self.experiments.remove_from_queue(eid)
        if invalidated:
            inv_set = set(invalidated)
            for slot in tuple(self.explorers.slots):
                if slot.active_item_id not in inv_set:
                    continue
                async with self.explorers._slot_lock(slot.slot_index):
                    old_eid = slot.active_item_id
                    if old_eid not in inv_set:
                        continue
                    slot_task = self.explorers._slot_tasks.get(slot.slot_index)
                    slot_task_running = slot_task is not None and not slot_task.done()
                    notice = f"Watchdog invalidated node #{old_eid}: {reason}"
                    if slot_task_running and slot.state == ExplorerStep.BLIND_CHECK:
                        continue
                    if slot_task_running and slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                        slot.feedback = notice
                        slot.kick_reset_target = self.explorers.default_reset_origin()
                        continue
                    live_agent = slot.agent
                    mid_turn = live_agent is not None and (
                        live_agent.foreground_turn_lock.locked()
                        or live_agent.agent_runtime.turn_active
                    )
                    if slot_task_running and mid_turn and live_agent is not None:
                        slot.kick_preserve_node = False
                        slot.kick_reset_target = self.explorers.default_reset_origin()
                        clean_goal = notice.replace("```", "")
                        briefing = Turn1Briefing(
                            kind="boundary",
                            clarified_stage_goal=clean_goal,
                            verified_code_and_env_facts=(
                                VerifiedFact(
                                    source=str(self.exploration_map_path),
                                    fact=f"Node #{old_eid} was invalidated and retired by Watchdog ({reason}).",
                                ),
                            ),
                            invariants_and_acceptance=(
                                "Start fresh from SELECT_DIRECTION using verified frontier parents.",
                            ),
                        )
                        await live_agent.kick_and_respawn(
                            KickDirective(
                                reason=notice,
                                sender="watchdogs/watchdog",
                                briefing=briefing,
                            )
                        )
                        continue
                    if (
                        slot_task_running
                        and live_agent is not None
                        and live_agent.state in (AgentState.RUNNING, AgentState.QUEUED)
                    ):
                        slot.feedback = notice
                        await self.deliver_agent_notice(
                            live_agent,
                            notice,
                            sender="watchdogs/watchdog",
                            steer=True,
                        )
                        continue
                    slot.active_item_id = None
                    slot.pending_check = None
                    slot.experiment_return_step = None
                    slot.feedback = notice
                    slot.state = self.explorers.default_reset_origin()
        updated_quotas = await self.apply_watchdog_role_quotas(
            role_quotas,
            required_role_names=self.required_team_role_names,
        )
        if updated_quotas:
            self.ensure_worker_pool_capacity()
            if rev := self.task.current_task:
                await self.checker_sidecar.ensure_ready_if_enabled(rev)
            self.notify_knowledge_curation_progress()
            self.watchdog_wake.set()
            await self.explorers.rotate_over_quota_idle_agents()
            await self.experiments.rotate_over_quota_idle_agents()
            self.experiments.notify_queue()
        self.explorers.wake_all()
        if invalidated or demoted or updated_quotas:
            self.save_checkpoint()
        if demoted:
            self.notify_knowledge_curation_progress()
        return {
            "invalidated": invalidated,
            "demoted": demoted,
            "updated_role_quotas": updated_quotas,
        }

    # ------------------------------------------------------------------
    # Public Custom Workflow SDK hooks (`docs/workflows.md`)
    # ------------------------------------------------------------------

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize Stigmergy task requirements, profile, runbook, and exploration map paths."""
        if agent.role_name == "Checker":
            return ()
        return self.default_compaction_reanchor_paths(agent)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return task-pool Turn-1 handoff sections for non-blind roles."""
        if agent.role_name == "Checker":
            return ()
        return super().handoff_sections(agent)

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return non-entry team role allocations derived from `TaskSubmission.agent_team.roles`."""
        return {
            name: list(allocs)
            for name, allocs in roles.items()
            if name != CoordinatorAgent.role_name
        }

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return workflow-injected extra MCP tools for `agent`."""
        return super().extra_role_tools(agent)

    def extra_subflow_workers(
        self,
        workspace_id: str,
        start_revision: TaskRevision,
    ) -> Sequence[Coroutine[Any, Any, object]]:
        """Return any subclass background coroutines supervised alongside exploration."""
        _ = workspace_id, start_revision
        return ()

    def validate_direction_submission(
        self,
        submission: ExplorationSubmission,
        record_markdown: str | None = None,
    ) -> None:
        """Validate a derived candidate direction proposal before SQLite registration."""
        effective_record = (
            render_exploration_record_markdown(
                ExplorationItem(**submission.model_dump(), status="exploring")
            )
            if record_markdown is None
            else record_markdown
        )
        if not effective_record.strip():
            raise WorkflowValidationError(
                "Provide a non-empty mechanism hypothesis and expected net delta in `description`."
            )
        if (
            submission.code_workspace_path is not None
            and not Path(submission.code_workspace_path).expanduser().is_dir()
        ):
            raise WorkflowValidationError(
                f"Declared `code_workspace_path` does not exist on disk: `{submission.code_workspace_path}`."
            )

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str | None = None,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Validate physical submission contracts before queuing an experiment."""
        if not item.direction_committed:
            if evaluation_mode is not None and not (experiment_spec or "").strip():
                raise WorkflowValidationError(
                    "Pass a non-empty `experiment_spec` describing the profiling or diagnostic check to run on this pre-commit node."
                )
            return
        effective_record = (
            render_exploration_record_markdown(item) if record_markdown is None else record_markdown
        )
        if not effective_record.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `description` and concise `probe_summary` when submitting an exploration update."
            )
        if (
            evaluation_mode is not None
            and not (experiment_spec or "").strip()
            and not item.target_metrics
        ):
            raise WorkflowValidationError(
                "Pass concrete evaluation flags/invariants in `experiment_spec` or declare `target_metrics` before queuing an experiment."
            )

    def validate_conclusion_submission(
        self,
        item: ExplorationItem,
        *,
        outcome: CheckerOutcome | None = None,
        analysis_summary: str = "",
        conclusion_markdown: str | None = None,
    ) -> None:
        """Validate workspace integrity and fingerprint alignment for `mature` and `reference` settlements."""
        _ = analysis_summary, conclusion_markdown
        if outcome not in ("mature", "reference"):
            return
        if outcome == "mature":
            if not item.direction_committed:
                raise WorkflowValidationError(
                    f"Cannot promote pre-commit node `#{item.exploration_id}` to `mature`; "
                    "pre-commit nodes can only settle as `reference` or `retire`."
                )
            if item.drifted_during_measurement() or (
                item.verified_workspace_fingerprint
                and item.submitted_workspace_fingerprint
                and item.verified_workspace_fingerprint != item.submitted_workspace_fingerprint
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` to `mature` because its workspace "
                    "fingerprint drifted from the measured checkout "
                    f"(`submitted={item.submitted_workspace_fingerprint}`, "
                    f"`verified={item.verified_workspace_fingerprint}`). Re-evaluate the current "
                    "checkout first."
                )
            has_results = bool(item.experiment_results)
            has_measurements = bool(item.measurements)
            if self.has_team_experimenter() and not (
                has_results or has_measurements or item.experiment_result == "succeeded"
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` to `mature` without settled "
                    "measurements or objective experiment results from `Experimenter`."
                )
            if has_measurements and not any(
                m.status != "failed" and m.value is not None for m in item.measurements
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` to `mature` when recorded "
                    "measurements contain only failed or empty values."
                )
            if has_results:
                if all(
                    rec.early_stopped or any(v is False for v in rec.checks.values())
                    for rec in item.experiment_results
                ):
                    raise WorkflowValidationError(
                        f"Cannot promote `#{item.exploration_id}` to `mature` when every submitted "
                        "experiment result is `early_stopped` or has failing checks."
                    )
                latest_by_canonical_label: dict[str, Any] = {}
                for rec in item.experiment_results:
                    if not _is_diagnostic_or_early_stop_label(rec.label):
                        latest_by_canonical_label[rec.label] = rec
                failed_canonical = [
                    label
                    for label, rec in latest_by_canonical_label.items()
                    if rec.early_stopped or any(v is False for v in rec.checks.values())
                ]
                if failed_canonical:
                    labels_text = ", ".join(f"`{lbl}`" for lbl in failed_canonical)
                    raise WorkflowValidationError(
                        f"Cannot promote `#{item.exploration_id}` to `mature` because the latest "
                        f"canonical experiment result for {labels_text} was `early_stopped` or "
                        "had failing checks."
                    )
            if (
                self.has_team_experimenter()
                and item.code_workspace_path
                and item.verified_workspace_fingerprint is None
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` to `mature` without settled measurements "
                    "or objective experiment results matching its verified workspace fingerprint."
                )
        if item.code_workspace_path:
            ws_dir = Path(item.code_workspace_path).expanduser()
            if not ws_dir.is_dir():
                raise WorkflowValidationError(
                    f"Cannot settle `#{item.exploration_id}` as `{outcome}` because its checkout "
                    f"`{item.code_workspace_path}` is missing on disk."
                )
            check_verified = outcome == "mature" and bool(item.verified_workspace_fingerprint)
            check_submitted = bool(item.submitted_workspace_fingerprint)
            if check_verified or check_submitted:
                live_fp = compute_workspace_fingerprint(ws_dir.resolve())
                if check_verified and live_fp != item.verified_workspace_fingerprint:
                    raise WorkflowValidationError(
                        f"Cannot promote `#{item.exploration_id}` to `mature` because live "
                        f"checkout `{ws_dir}` (`{live_fp}`) was modified after measurement "
                        f"(`verified={item.verified_workspace_fingerprint}`). Re-evaluate or "
                        "revert unmeasured edits first."
                    )
                if check_submitted and live_fp != item.submitted_workspace_fingerprint:
                    raise WorkflowValidationError(
                        f"Cannot settle `#{item.exploration_id}` as `{outcome}` because live "
                        f"checkout `{ws_dir}` (`{live_fp}`) was modified after submission "
                        f"(`submitted={item.submitted_workspace_fingerprint}`). Re-submit and "
                        "verify the current checkout first."
                    )

    def effective_sidebar_wait_target(
        self,
        agent: BaseAgent,
        state: str | None = None,
    ) -> str:
        """Resolve specific node/stage wait target tokens (`eval:#12`, `review:#12`, `review`, `eval`)."""
        if self.shutting_down or self.standby:
            return ""
        eff_state = state if state is not None else self.effective_sidebar_state(agent)
        if eff_state not in ("waiting", "queued", "sleeping"):
            return ""
        for slot in tuple(self.explorers.slots):
            if slot.agent is agent:
                nid = slot.active_item_id
                if slot.state == ExplorerStep.AWAIT_EXPERIMENT and nid:
                    return f"eval:#{nid}"
                if slot.state == ExplorerStep.BLIND_CHECK and nid:
                    return f"review:#{nid}"
                if eff_state == "queued":
                    return "slot"
                break
        if agent.role_name == "Experimenter" and eff_state in ("waiting", "queued"):
            if claimed := self.experiments.claimed_candidate_ids_for_seat(agent.agent_name):
                return f"eval:#{claimed[0]}"
            if unclaimed := self.experiments.first_unclaimed_candidate_id(agent.agent_name):
                return f"eval:#{unclaimed}"
            return "eval"
        if agent.role_name == "Checker" and eff_state in ("waiting", "queued"):
            with suppress(OSError, sqlite3.Error):
                for it in self.exploration_pool.list():
                    if it.exploration_id and it.status == "pending_confirmation":
                        return f"review:#{it.exploration_id}"
            return "review"
        return super().effective_sidebar_wait_target(agent, eff_state)

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into `render_role_prompt` (excluding `private_eval`)."""
        policy = self.effective_exploration_policy()
        return {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "exploration_map_path": self.exploration_map_path,
            "pool_directory": self.exploration_pool.directory.resolve(),
            "shared_cache": self.shared_cache,
            "research_dir": self.research_directory,
            "research_repos_dir": self.research_repos_dir,
            "research_literature_dir": self.research_literature_dir,
            "operator_intent_path": self.operator_intent_path,
            "operator_intent_exists": self.operator_intent_path.is_file(),
            "target_profile_path": self.target_profile_path,
            "target_profile_exists": self.target_profile_path.is_file(),
            "reference_landmarks_path": self.reference_landmarks_path,
            "reference_landmarks_exists": self.reference_landmarks_path.is_file(),
            "knowledge_index_exists": self.knowledge_store.session_index_path.is_file(),
            "eval_directory": self.eval_directory,
            "eval_workers_directory": self.experiments.eval_workers_root(),
            "network_reachability": (
                self.checkpoint.network_reachability
                or os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
                or "unknown"
            ),
            "knowledge_store": self.knowledge_store,
            "reference_sessions": self.reference_sessions,
            "session_skills": self.session_skills,
            "session_skills_directory": (
                (self.session_skills_root / "skills").resolve() if self.session_skills else None
            ),
            "session_knowledge": self.session_knowledge,
            "session_knowledge_directory": (
                self.session_knowledge_root.resolve() if self.session_knowledge else None
            ),
            "has_experimenter": self.has_team_experimenter(),
            "exploration_policy": policy,
            "max_inflight_syntheses": policy.max_inflight_syntheses,
            "min_non_merge_nodes_between_syntheses": policy.min_non_merge_nodes_between_syntheses,
            "max_concurrent_direction_selections": policy.max_concurrent_direction_selections,
            "knowledge_curation_interval": policy.knowledge_curation_interval,
            "watchdog_reflection_interval": policy.watchdog_reflection_interval,
        }

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across `self.prompts_dirs` with merged workflow context."""
        _ = exploration_id
        merged: dict[str, object] = {
            **self.extra_prompt_context(),
            **(context or {}),
        }
        self._apply_coordinator_prompt_defaults(template, merged)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)
