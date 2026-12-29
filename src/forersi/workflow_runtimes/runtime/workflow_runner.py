# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Supervise one live workflow session's host process, MCP server, and `runtime/workflow.json` state.

Session-record inspection/validation lives in `session_records.py`, out-of-band host stopping and
storage deletion live in `session_teardown.py`, and operator spend checkpoints live in
`operator_pause.py`. `WorkflowRunner` exclusively owns the live host execution lifecycle.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

import psutil
from loguru import logger

from forersi.config import Config, WorkflowConfig
from forersi.sessions.location import (
    prune_orphan_session_cwds,
    resolve_session_agent_working_directory,
    session_orphan_gc_output_dirs,
)
from forersi.sessions.portability.relocation import rebase_relocated_session_directory
from forersi.sessions.snapshots import snapshot_portable_session_assets
from forersi.utils.paths import resolve_project_path, safe_expanduser, write_private_text
from forersi.utils.process import process_create_time
from forersi.utils.terminal import terminal_socket_path
from forersi.workflow_runtimes.base_workflow import ReferenceSession
from forersi.workflow_runtimes.runtime.loader import (
    archive_prior_session_workflow,
    canonicalize_workflow_spec,
)
from forersi.workflow_runtimes.runtime.operator_lifecycle import (
    coordinator_rotate_request_path,
    poll_workflow_operator_chat_lifecycle,
)
from forersi.workflow_runtimes.runtime.operator_pause import (
    OperatorPauseState,
    read_operator_pause_state,
    resolve_initial_operator_pause_state,
)
from forersi.workflow_runtimes.runtime.session_config import (
    parse_saved_reference_sessions,
    resolve_reference_sessions,
)
from forersi.workflow_runtimes.runtime.session_records import (
    canonicalize_recorded_harness,
    observe_workflow_state,
    resume_request_path,
    session_directory,
    session_record_path,
    stop_request_path,
)
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.agent_runtimes.tools.tool_mcp import ToolMcpHost
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "WorkflowRunner",
]


class _RunnerMode(StrEnum):
    """Mutually exclusive launch mode validated at `WorkflowRunner.__init__` boundary."""

    NEW = "new"
    RESUME = "resume"
    STANDBY = "standby"


@dataclass(frozen=True, slots=True)
class _ResolvedLaunchState:
    """Immutable session metadata resolved once before instantiating `BaseWorkflow`."""

    mode: _RunnerMode
    prior_state: WorkflowState | None
    saved_reason: str | None
    saved_record: dict[str, object] | None
    reference_sessions: tuple[ReferenceSession, ...]
    working_directory: Path
    cache_dir: Path
    auto_resume_configured: bool
    saved_operator_pause: OperatorPauseState


class WorkflowRunner:
    """Supervise startup, execution, cooperative stop, and state persistence for one live host.

    Owned by the detached host (`forersi.sessions.host`) and subworkflow launcher
    (`runtime/subworkflows.py`).
    """

    def __init__(
        self,
        workflow_class: type[BaseWorkflow],
        workflow_config: WorkflowConfig,
        session_name: str | None,
        output_dir: Path,
        *,
        cache_dir: Path | None = None,
        resume: bool = False,
        standby: bool = False,
        workflow_spec: str | None = None,
        shared_tool_mcp_host: ToolMcpHost | None = None,
        parent_node_id: str | None = None,
        override_references: bool = False,
        auto_resume_configured: bool = False,
        elastic_slots_configured: bool = False,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Validate launch mode, bind `<output_dir>/<session>/runtime/workflow.json`, and build `workflow`."""
        if standby and not resume:
            raise ValueError("Standby mode requires resume=True on an existing saved session.")
        mode = (
            _RunnerMode.STANDBY if standby else (_RunnerMode.RESUME if resume else _RunnerMode.NEW)
        )
        self.session_name = (
            session_name if session_name is not None else Config.DEFAULT_SESSION_NAME
        )
        self.session_dir = session_directory(output_dir, self.session_name).resolve()
        self.record_path = session_record_path(output_dir, self.session_name).resolve()
        self.resume = mode is not _RunnerMode.NEW
        self.workflow_spec = workflow_spec or workflow_config.workflow_name
        self.parent_node_id = (
            parent_node_id.strip() if parent_node_id and parent_node_id.strip() else None
        )
        self._owns_mcp_host = shared_tool_mcp_host is None
        self._initial_record_written = False
        self._host_process: psutil.Process | None = None

        launch = _resolve_launch_state(
            mode=mode,
            session_name=self.session_name,
            session_dir=self.session_dir,
            record_path=self.record_path,
            output_dir=output_dir,
            cache_dir=cache_dir,
            workflow_config=workflow_config,
            workflow_spec=self.workflow_spec,
            override_references=override_references,
            auto_resume_configured=auto_resume_configured,
            elastic_slots_configured=elastic_slots_configured,
        )
        self.prior_state: WorkflowState | None = launch.prior_state
        self.auto_resume_configured = launch.auto_resume_configured
        self.reference_sessions = launch.reference_sessions
        self.working_directory = launch.working_directory

        self.workflow = workflow_class(
            workflow_config,
            session_directory=self.session_dir,
            cache_directory=launch.cache_dir,
        )
        (
            self.workflow.session_uuid,
            self.workflow.agent_working_directory,
            self.workflow.context_scope_root,
        ) = resolve_session_agent_working_directory(
            self.session_dir,
            binds_launch_repository_cwd=self.workflow.binds_launch_repository_cwd,
            launch_working_directory=self.working_directory,
            record=(
                launch.saved_record
                if launch.saved_record is not None
                else {"session_uuid": self.workflow.session_uuid}
            ),
        )
        if shared_tool_mcp_host is not None:
            self.workflow.tool_mcp_host = shared_tool_mcp_host
        self.workflow.bind_reference_sessions(self.reference_sessions)
        self.workflow.resume = self.resume
        self.workflow.standby = mode is _RunnerMode.STANDBY
        initial_pause = resolve_initial_operator_pause_state(
            self.session_dir,
            workflow_config,
            resume=self.resume,
            standby=mode is _RunnerMode.STANDBY,
            saved_state=launch.saved_operator_pause,
            preserve_pause_at_cost=preserve_pause_at_cost,
        )
        self.workflow.pause_at_cost_usd = initial_pause.pause_at_cost_usd
        if mode is _RunnerMode.RESUME and launch.saved_record is not None:
            _sync_resumed_task_preferences(
                self.workflow,
                workflow_config,
                saved_record=launch.saved_record,
                auto_resume_configured=auto_resume_configured,
                elastic_slots_configured=elastic_slots_configured,
            )
        self.workflow.prior_state = self.prior_state
        if mode is _RunnerMode.STANDBY and launch.saved_reason:
            self.workflow.stop_reason = launch.saved_reason
        self.workflow.on_resumed = self._activate_running_state

    async def run(
        self,
        workspace_id: str,
        *,
        on_started: Callable[[], None] | None = None,
    ) -> WorkflowState:
        """Serve MCP endpoints, supervise `self.workflow.run`, and persist the terminal `WorkflowState`.

        Called by `sessions.host.run_interactive_host` and `runtime.subworkflows.execute_subworkflow`.

        Runner lifecycle:
            unlink stale `.stop-<pid>` / `.resume-request` / `.stop-request` / rotate marker
                --> write runtime/workflow.json (RUNNING or standby prior_state)
                --> enter AsyncExitStack (serve `tool_mcp_host` when owned)
                --> _run_supervised_workflow(workspace_id, process, stop_request)
                    +-- normal return    --> apply_before_persistence --> persist COMPLETED / STOPPED
                    +-- standby untouched--> restore prior_state with process=None
                    +-- CancelledError   --> resolve_exception_state  --> persist STOPPED --> re-raise
                    +-- unhandled error  --> resolve_exception_state  --> persist FAILED  --> re-raise
            finally: flush_usage_async(force=True) if active & not abandoned --> unlink `.stop-<pid>`
        """
        process = psutil.Process()
        self._host_process = process
        stop_request = self.record_path.with_name(f".stop-{process.pid}")
        with suppress(OSError):
            stop_request.unlink(missing_ok=True)

        # Stage: drop resume/stop requests addressed to an earlier host before publishing this
        # host's identity, so a request written after publication is never discarded.
        for stale_marker in (
            resume_request_path(self.session_dir),
            stop_request_path(self.session_dir),
            coordinator_rotate_request_path(self.session_dir),
        ):
            with suppress(OSError):
                stale_marker.unlink(missing_ok=True)

        if self.workflow.standby and self.prior_state is not None:
            self._write_session_record(self.prior_state, process, standby=True)
        else:
            self._write_session_record(WorkflowState.RUNNING, process)
            with suppress(OSError):
                await asyncio.to_thread(
                    prune_orphan_session_cwds,
                    extra_output_dirs=session_orphan_gc_output_dirs(self.session_dir),
                    keep_uuids=(self.workflow.session_uuid,),
                )

        try:
            async with AsyncExitStack() as stack:
                if self._owns_mcp_host:
                    await stack.enter_async_context(self.workflow.tool_mcp_host.serve())
                if on_started is not None:
                    on_started()
                outcome = await self._run_supervised_workflow(workspace_id, process, stop_request)
        except BaseException as error:
            final_state, swallow = self.workflow.run_settlement.resolve_exception_state(
                self.workflow,
                error,
                stop_marker_exists=stop_request.is_file(),
            )
            self._persist_terminal_record_if_owned(final_state, process)
            if not swallow:
                raise
            return final_state
        else:
            final_state = self.workflow.run_settlement.apply_before_persistence(
                self.workflow,
                fallback_outcome=outcome,
                stop_marker_exists=stop_request.is_file(),
            )
            self._persist_terminal_record_if_owned(final_state, process)
            return final_state
        finally:
            caught_flush_cancel = False
            if (
                not self.workflow.standby
                and not self.workflow.storage_abandoned
                and self.record_path.is_file()
            ):
                # Break import cycle with quota_monitor -> subworkflows -> run_settlement.
                from forersi.workflow_runtimes.runtime.run_settlement import (
                    drain_tasks_uncancelled,
                )

                async def _flush_final_usage() -> None:
                    with suppress(OSError, ValueError):
                        await self.workflow.flush_usage_async(force=True)

                flush_task = asyncio.create_task(_flush_final_usage())
                caught_flush_cancel = await drain_tasks_uncancelled((flush_task,), cancel=False)
            self._host_process = None
            with suppress(OSError):
                stop_request.unlink(missing_ok=True)
            if caught_flush_cancel:
                raise asyncio.CancelledError()

    # ------------------------------------------------------------------
    # Private live-host supervision and session record persistence
    # ------------------------------------------------------------------

    def _activate_running_state(self) -> None:
        """Transition a standby host to active `RUNNING` in `runtime/workflow.json` once resumed."""
        self.workflow.standby = False
        self.workflow.stop_reason = None
        try:
            self.workflow.cache_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.warning(
                "Could not ensure shared cache directory {}: {}",
                self.workflow.cache_directory,
                error,
            )
        if self._host_process is not None:
            self._write_session_record(WorkflowState.RUNNING, self._host_process)

    def _persist_terminal_record_if_owned(
        self,
        final_state: WorkflowState,
        process: psutil.Process,
    ) -> None:
        """Persist `final_state` only when session storage was neither deleted nor superseded."""
        # Invariant: never recreate `runtime/workflow.json` if the session directory was deleted
        # or superseded by another host while this process was shutting down.
        if not self.workflow.storage_abandoned and self.record_path.is_file():
            record_proc = None if self.workflow.standby else process
            self._write_session_record(final_state, record_proc)

    async def _run_supervised_workflow(
        self,
        workspace_id: str,
        process: psutil.Process,
        stop_request: Path,
    ) -> WorkflowState:
        """Run `self.workflow.run` while monitoring cooperative stops, record ownership, and terminal liveness."""
        terminal_socket = terminal_socket_path(self.workflow.terminal_session_name)
        had_terminal_socket = bool(workspace_id) and terminal_socket.exists()
        self.workflow.expected_terminal_socket = terminal_socket if had_terminal_socket else None
        host_pid = process.pid
        workflow = asyncio.create_task(self.workflow.run(workspace_id))
        workflow_cancel_sent = False

        def stop_marker_exists() -> bool:
            return stop_request.is_file()

        def cancel_workflow_once() -> None:
            nonlocal workflow_cancel_sent
            if not workflow_cancel_sent:
                workflow_cancel_sent = True
                if not workflow.done():
                    workflow.cancel()

        async def watch_host_lifecycle() -> None:
            ownership_deadline = monotonic() + 2.0
            while True:
                await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)
                if stop_marker_exists() or self.workflow.is_operator_host_stopping():
                    self.workflow.mark_host_cancelled()
                    cancel_workflow_once()
                    return
                if had_terminal_socket and not terminal_socket.exists():
                    logger.warning(
                        "Terminal socket {} disappeared; stopping workflow host {} for session {!r}.",
                        terminal_socket,
                        host_pid,
                        self.session_name,
                    )
                    self.workflow.mark_host_cancelled()
                    cancel_workflow_once()
                    return
                now = monotonic()
                if now < ownership_deadline:
                    continue
                ownership_deadline = now + 2.0
                if not self._owns_session_record(host_pid):
                    logger.warning(
                        "Session record {} disappeared or was superseded; stopping orphaned host {}.",
                        self.record_path,
                        host_pid,
                    )
                    self.workflow.storage_abandoned = True
                    self.workflow.shutting_down = True
                    cancel_workflow_once()
                    return
                with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
                    await poll_workflow_operator_chat_lifecycle(self.workflow)

        watcher = asyncio.create_task(watch_host_lifecycle())
        outer_cancelled = False
        try:
            await asyncio.wait((workflow,))
        except asyncio.CancelledError:
            outer_cancelled = True
            workflow_failed_on_its_own = (
                workflow.done() and not workflow.cancelled() and workflow.exception() is not None
            )
            current_task = asyncio.current_task()
            if (
                self.workflow.is_operator_host_stopping()
                or stop_marker_exists()
                or (
                    not workflow_failed_on_its_own
                    and current_task is not None
                    and current_task.cancelling() > 0
                )
            ):
                self.workflow.mark_host_cancelled()
            cancel_workflow_once()
        finally:
            if not watcher.done():
                watcher.cancel()
            # Invariant: drain `workflow` and `watcher` via `asyncio.wait` without re-cancelling
            # `workflow`, so `BaseWorkflow.run()`'s `finally:` (`close_members` and
            # `after_run_teardown` `report.md` publication) always completes even when `SIGTERM`
            # or parent task cancellation arrives milliseconds after `.stop-<pid>`.
            while not workflow.done() or not watcher.done():
                pending = tuple(task for task in (workflow, watcher) if not task.done())
                if not pending:
                    break
                try:
                    await asyncio.wait(pending)
                except asyncio.CancelledError:
                    outer_cancelled = True
                    if self.workflow.is_operator_host_stopping() or stop_marker_exists():
                        self.workflow.mark_host_cancelled()
                    cancel_workflow_once()
            if watcher.done() and not watcher.cancelled():
                watcher_exc = watcher.exception()
                if watcher_exc is not None:
                    logger.opt(exception=watcher_exc).warning(
                        "Host lifecycle watcher exited unexpectedly for {!r}: {}",
                        self.session_name,
                        watcher_exc,
                    )
            self.workflow.expected_terminal_socket = None

        workflow_error = None if workflow.cancelled() else workflow.exception()
        if workflow_error is not None:
            if (
                not self.workflow.run_settlement.is_latched
                and not outer_cancelled
                and (self.workflow.is_operator_host_stopping() or stop_marker_exists())
            ):
                self.workflow.mark_host_cancelled()
                return WorkflowState.STOPPED
            raise workflow_error
        if outer_cancelled:
            raise asyncio.CancelledError()
        if workflow.cancelled():
            if not self.workflow.storage_abandoned:
                self.workflow.mark_host_cancelled()
            return WorkflowState.STOPPED
        return self.workflow.run_settlement.apply_before_persistence(
            self.workflow,
            fallback_outcome=workflow.result(),
            stop_marker_exists=stop_marker_exists(),
        )

    def _owns_session_record(self, host_pid: int) -> bool:
        """Return False if `self.record_path` was deleted or replaced by a different host PID."""
        if not self.record_path.is_file():
            return False
        try:
            data = json.loads(self.record_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        except (OSError, UnicodeError, json.JSONDecodeError):
            return True
        if not isinstance(data, dict):
            return False
        return data.get("pid") == host_pid or data.get("standby_pid") == host_pid

    def _write_session_record(
        self,
        state: WorkflowState,
        process: psutil.Process | None,
        *,
        standby: bool = False,
    ) -> None:
        """Atomically write `runtime/workflow.json` with session identity, paths, config, and host PID."""
        from forersi.workflow_runtimes.exploration_pool.task import Task

        workflow_config = self.workflow.config
        task_store = getattr(self.workflow, "task", None)
        has_revision_auto_resume = False
        if isinstance(task_store, Task):
            task_store.reload_external_revisions()
            if (current_revision := task_store.current_task) is not None:
                revision_auto_resume = (
                    current_revision.task_submission.constraints.auto_resume_on_quota_reset
                )
                if revision_auto_resume is not None:
                    workflow_config.auto_resume_on_quota_reset = bool(revision_auto_resume)
                    has_revision_auto_resume = True
                revision_elastic = current_revision.task_submission.agent_team.elastic_slots
                if revision_elastic is not None:
                    workflow_config.elastic_slots = bool(revision_elastic)

        if has_revision_auto_resume or workflow_config.auto_resume_on_quota_reset:
            self.auto_resume_configured = True

        prior_paused_at = self._reconcile_prior_record_preferences(
            state=state,
            process=process,
            standby=standby,
            workflow_config=workflow_config,
            has_revision_auto_resume=has_revision_auto_resume,
        )

        canonical_harness = canonicalize_recorded_harness(
            self.workflow.default_agent_config.harness,
            fallback=self.workflow.default_agent_config.harness,
        )
        record: dict[str, object] = {
            "session_name": self.session_name,
            "workflow_name": self.workflow.workflow_name,
            "workflow_spec": self.workflow_spec,
            "harness": canonical_harness,
            "entry_model": workflow_config.entry_model,
            "entry_effort": workflow_config.entry_effort,
            "max_attempts": workflow_config.max_attempts,
            "elastic_slots": workflow_config.elastic_slots,
            "auto_resume_on_quota_reset": workflow_config.auto_resume_on_quota_reset,
            "supports_progress_charts": self.workflow.supports_progress_charts,
            "task": str(workflow_config.task) if workflow_config.task is not None else None,
            "session_uuid": self.workflow.session_uuid,
            "cache_dir": str(self.workflow.cache_directory),
            "working_directory": str(self.working_directory),
            "agent_working_directory": str(self.workflow.agent_working_directory),
            "context_scope_root": str(self.workflow.context_scope_root),
            "binds_launch_repository_cwd": self.workflow.binds_launch_repository_cwd,
            "python_executable": sys.executable,
            "state": state,
        }
        if self.auto_resume_configured:
            record["auto_resume_configured"] = True
        if self.parent_node_id is not None:
            record["parent_node_id"] = self.parent_node_id
        if self.reference_sessions:
            record["references"] = [
                {"name": reference.name, "directory": str(reference.directory)}
                for reference in self.reference_sessions
            ]
        if self.workflow.session_skills:
            record["skills"] = [skill.slug for skill in self.workflow.session_skills]
        if self.workflow.session_knowledge:
            record["knowledge"] = [kb.slug for kb in self.workflow.session_knowledge]
        custom_kb_dirs = [
            str(Path(p).resolve()) for p in getattr(self.workflow, "custom_knowledge_dirs", ())
        ]
        if custom_kb_dirs:
            record["knowledge_dirs"] = custom_kb_dirs
        if state != WorkflowState.RUNNING:
            if self.workflow.stop_reason:
                record["stop_reason"] = self.workflow.stop_reason
            record["paused_at"] = (
                prior_paused_at
                if (
                    prior_paused_at is not None
                    and (standby or process is None or self.workflow.standby)
                )
                else time.time()
            )
        if standby and process is not None:
            record["standby_pid"] = process.pid
            record["standby_created_at"] = process_create_time(process)
        elif process is not None:
            record["pid"] = process.pid
            record["process_created_at"] = process_create_time(process)
        is_shutdown_write = state != WorkflowState.RUNNING and self._initial_record_written
        host_stopping = self.workflow.is_operator_host_stopping()
        pausing_shutdown = is_shutdown_write and (
            host_stopping or self.workflow.pausing_on_shutdown
        )
        write_private_text(self.record_path, json.dumps(record, indent=2) + "\n")
        self._initial_record_written = True
        snapshot_portable_session_assets(
            self.session_dir,
            task_path=workflow_config.task,
            workflow_spec=self.workflow_spec,
            refresh_static_specs=not is_shutdown_write,
            include_baseline_workspace=not pausing_shutdown,
            include_git_lineage=not pausing_shutdown,
            include_harness_storage=not (
                is_shutdown_write and self.workflow.usage_ledger.has_completed_shutdown_snapshot
            ),
        )
        if state == WorkflowState.RUNNING and not standby and process is not None:
            from forersi.workflow_runtimes.handoffs.quota_recovery import (
                spawn_detached_host_guardian,
                stop_detached_recovery_helpers,
            )

            if workflow_config.auto_resume_on_quota_reset:
                spawn_detached_host_guardian(self.session_name, self.session_dir)
            else:
                stop_detached_recovery_helpers(self.session_dir)

    def _reconcile_prior_record_preferences(
        self,
        *,
        state: WorkflowState,
        process: psutil.Process | None,
        standby: bool,
        workflow_config: WorkflowConfig,
        has_revision_auto_resume: bool,
    ) -> float | None:
        """Preserve externally toggled `auto_resume` and original `paused_at` across metadata writes."""
        if not self.record_path.is_file():
            return None
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            prior_stat = self.record_path.stat()
            prior_raw = json.loads(self.record_path.read_text(encoding="utf-8"))
            if not isinstance(prior_raw, dict):
                return None
            prior_configured = bool(prior_raw.get("auto_resume_configured"))
            if prior_configured:
                self.auto_resume_configured = True
            if not has_revision_auto_resume and (
                standby
                or process is None
                or self.workflow.standby
                or (self._initial_record_written and prior_configured)
                or (state != WorkflowState.RUNNING and prior_configured)
            ):
                saved_auto_resume = prior_raw.get("auto_resume_on_quota_reset")
                if isinstance(saved_auto_resume, bool):
                    workflow_config.auto_resume_on_quota_reset = saved_auto_resume
            if (
                state != WorkflowState.RUNNING
                and str(prior_raw.get("state") or "") != WorkflowState.RUNNING.value
            ):
                saved_paused_at = prior_raw.get("paused_at")
                if (
                    isinstance(saved_paused_at, int | float)
                    and not isinstance(saved_paused_at, bool)
                    and math.isfinite(float(saved_paused_at))
                    and float(saved_paused_at) > 0.0
                ):
                    return float(saved_paused_at)
                return prior_stat.st_mtime_ns / 1_000_000_000.0
        return None


# ------------------------------------------------------------------
# Private launch-boundary parsing helpers
# ------------------------------------------------------------------


def _resolve_launch_state(
    *,
    mode: _RunnerMode,
    session_name: str,
    session_dir: Path,
    record_path: Path,
    output_dir: Path,
    cache_dir: Path | None,
    workflow_config: WorkflowConfig,
    workflow_spec: str,
    override_references: bool,
    auto_resume_configured: bool,
    elastic_slots_configured: bool,
) -> _ResolvedLaunchState:
    """Resolve immutable launch metadata for `NEW`, `RESUME`, or `STANDBY` before workflow construction."""
    working_directory = Path.cwd().resolve()
    resolved_cache = (
        cache_dir.resolve() if cache_dir is not None else resolve_project_path(Path("./cache"))
    )
    effective_auto_resume_configured = auto_resume_configured or bool(
        workflow_config.auto_resume_on_quota_reset
    )
    if mode is _RunnerMode.NEW:
        if record_path.exists():
            raise ValueError(
                f"Session {session_name!r} already exists; use 'forersi resume' or choose a new session name."
            )
        references = resolve_reference_sessions(
            workflow_config.references,
            output_dir,
            cache_dir=resolved_cache,
        )
        return _ResolvedLaunchState(
            mode=mode,
            prior_state=None,
            saved_reason=None,
            saved_record=None,
            reference_sessions=references,
            working_directory=working_directory,
            cache_dir=resolved_cache,
            auto_resume_configured=effective_auto_resume_configured,
            saved_operator_pause=OperatorPauseState(),
        )

    if not record_path.is_file():
        raise FileNotFoundError(f"Session {session_name!r} does not exist.")
    enclosing_parent = resolve_enclosing_parent_session_dir(session_dir)
    sibling_output_dir = (
        enclosing_parent.parent.resolve() if enclosing_parent is not None else output_dir.resolve()
    )
    rebase_relocated_session_directory(
        session_dir,
        output_dir=sibling_output_dir,
        cache_dir=cache_dir,
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise TypeError("Workflow record must contain a JSON object.")
    if bool(record.get("auto_resume_configured")):
        effective_auto_resume_configured = True
    if not auto_resume_configured and isinstance(record.get("auto_resume_on_quota_reset"), bool):
        workflow_config.auto_resume_on_quota_reset = bool(record["auto_resume_on_quota_reset"])
    if not elastic_slots_configured and isinstance(record.get("elastic_slots"), bool):
        workflow_config.elastic_slots = bool(record["elastic_slots"])
    if override_references and workflow_config.references:
        references = resolve_reference_sessions(
            workflow_config.references,
            output_dir,
            cache_dir=resolved_cache,
        )
    else:
        references = parse_saved_reference_sessions(
            record.get("references"),
            output_dir=sibling_output_dir,
            session_root=session_dir,
        )
    if isinstance(saved_working_dir := record.get("working_directory"), str) and saved_working_dir:
        candidate_working_dir = Path(saved_working_dir)
        if candidate_working_dir.is_dir():
            working_directory = candidate_working_dir.resolve()
    if (
        cache_dir is None
        and isinstance(saved_cache := record.get("cache_dir"), str)
        and saved_cache
        and (expanded_cache := safe_expanduser(saved_cache)) is not None
    ):
        resolved_cache = expanded_cache.resolve()
    observed = observe_workflow_state(
        WorkflowState(record.get("state", WorkflowState.UNKNOWN)),
        record.get("pid"),
        record.get("process_created_at"),
    )
    if observed == WorkflowState.RUNNING:
        raise ValueError(f"Session {session_name!r} is already running.")
    if observed == WorkflowState.UNKNOWN:
        raise ValueError(f"Session {session_name!r} has no known execution state.")

    saved_spec = str(record.get("workflow_spec") or record.get("workflow_name") or "").strip()
    if mode is _RunnerMode.RESUME and saved_spec:
        with suppress(OSError, ValueError):
            if canonicalize_workflow_spec(workflow_spec) != canonicalize_workflow_spec(saved_spec):
                archive_prior_session_workflow(
                    session_dir,
                    workflow_spec,
                    action="resume_reload",
                )
    raw_reason = record.get("stop_reason")
    saved_reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None
    return _ResolvedLaunchState(
        mode=mode,
        prior_state=observed,
        saved_reason=saved_reason,
        saved_record=record,
        reference_sessions=references,
        working_directory=working_directory,
        cache_dir=resolved_cache,
        auto_resume_configured=effective_auto_resume_configured,
        saved_operator_pause=read_operator_pause_state(session_dir),
    )


def _sync_resumed_task_preferences(
    workflow: BaseWorkflow,
    workflow_config: WorkflowConfig,
    *,
    saved_record: dict[str, object],
    auto_resume_configured: bool,
    elastic_slots_configured: bool,
) -> None:
    """Propagate changed runtime quota/slot flags into the resumed workflow's `Task` store."""
    from forersi.workflow_runtimes.exploration_pool.task import Task

    task_store = getattr(workflow, "task", None)
    if not isinstance(task_store, Task) or task_store.current_task is None:
        return
    sync_auto = (
        workflow_config.auto_resume_on_quota_reset
        if (
            auto_resume_configured
            or saved_record.get("auto_resume_on_quota_reset")
            != workflow_config.auto_resume_on_quota_reset
        )
        else None
    )
    sync_elastic = (
        workflow_config.elastic_slots
        if (
            elastic_slots_configured
            or saved_record.get("elastic_slots") != workflow_config.elastic_slots
        )
        else None
    )
    if sync_auto is not None or sync_elastic is not None:
        task_store.update_runtime_preferences(
            auto_resume_on_quota_reset=sync_auto,
            elastic_slots=sync_elastic,
        )
