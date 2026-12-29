# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner out-of-band session host stopping and full session storage deletion.

Owns cooperative/forced host termination (`stop_workflow_session`) and cascading session tree
removal (`delete_workflow_session`), including all-OS `.stop-<pid>` markers, descendant-first
process-tree kill, relocated record reconciliation, native harness thread removal, and external/
shared-cache Git worktree pruning.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, cast

import psutil
from loguru import logger

from forersi.config import AgentConfig, WorkflowConfig
from forersi.sessions.location import (
    cleanup_session_agent_working_directories,
    is_directory_usable_for_cache,
    is_relocated_session_directory,
    owns_native_harness_storage,
)
from forersi.utils.paths import (
    read_json_object,
    remove_directory_tree,
    resolve_project_path,
    safe_expanduser,
    write_private_text,
)
from forersi.workflow_runtimes.runtime.session_records import (
    harnesses_directory,
    has_valid_process_identity,
    matching_workflow_process,
    observe_workflow_state,
    resolve_saved_workflow_class,
    session_directory,
    session_record_path,
)
from forersi.workflow_runtimes.types import BASELINE_ID, WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "cleanup_subworkflow_stopped_resources",
    "delete_workflow_session",
    "finalize_paused_workflow_session",
    "stop_workflow_session",
]

_HOST_PROCESS_FIELDS = ("pid", "process_created_at")
_STANDBY_PROCESS_FIELDS = ("standby_pid", "standby_created_at")
_ALL_PROCESS_FIELDS = (*_HOST_PROCESS_FIELDS, *_STANDBY_PROCESS_FIELDS)


async def stop_workflow_session(
    session_name: str,
    output_dir: Path,
    *,
    best_effort: bool = False,
    allow_relocated_record: bool = False,
    teardown_leases: bool = True,
) -> WorkflowState | None:
    """Signal a running or standby workflow host to stop and wait until its cleanup finishes.

    Called by `sessions.manager` (`stop` / `delete`), `sessions.host`, and Layer-2 inner-session
    orchestration. Rejects stopping the caller's own PID.

    Stop flow:
        read runtime/workflow.json (missing -> return None)
            --> relocated copy --> scrub PIDs & reconcile RUNNING -> STOPPED locally
            --> already terminal & no standby_pid --> optional lease teardown --> return state
            --> write `.stop-<pid>` markers (all OSes) & send SIGTERM on POSIX
                --> poll until process exits
                +-- STOP_TIMEOUT elapsed --> kill recursive descendants first, then host (+5s reap)
            --> re-read runtime/workflow.json --> reconcile INTERRUPTED / stale standby
            --> optional lease teardown --> finally unlink `.stop-<pid>` markers
    """
    session_dir = session_directory(output_dir, session_name)
    record_path = session_record_path(output_dir, session_name)
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, json.JSONDecodeError):
        if best_effort:
            return None
        raise
    if not isinstance(record, dict):
        if best_effort:
            return None
        raise ValueError(f"Workflow record for session {session_name!r} is malformed.")

    relocated = is_relocated_session_directory(session_dir, record)
    if not allow_relocated_record and not relocated and record.get("session_name") != session_name:
        if not best_effort:
            raise ValueError(f"Workflow record does not belong to session {session_name!r}.")
        return None

    try:
        state = WorkflowState(record.get("state", WorkflowState.UNKNOWN))
    except ValueError:
        if not best_effort:
            raise
        state = WorkflowState.UNKNOWN
    if state == WorkflowState.UNKNOWN and not best_effort:
        raise ValueError(f"Workflow session {session_name!r} has no known execution state.")

    if relocated:
        if best_effort:
            return WorkflowState.STOPPED
        settled_state = WorkflowState.STOPPED if state == WorkflowState.RUNNING else state
        record_mutated = _scrub_record_fields(record, _ALL_PROCESS_FIELDS)
        if record.get("session_name") != session_name:
            record["session_name"] = session_name
            record_mutated = True
        if state == WorkflowState.RUNNING:
            record["state"] = WorkflowState.STOPPED.value
            record_mutated = True
        if record_mutated:
            write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        return settled_state

    from forersi.workflow_runtimes.handoffs.quota_recovery import stop_detached_recovery_helpers

    stop_detached_recovery_helpers(session_dir)

    standby_pid = record.get("standby_pid")
    standby_created_at = record.get("standby_created_at")
    has_standby = has_valid_process_identity(standby_pid, standby_created_at)
    if state not in (WorkflowState.RUNNING, WorkflowState.UNKNOWN) and not has_standby:
        if not best_effort and teardown_leases:
            workflow_cls = resolve_saved_workflow_class(session_dir, record)
            await workflow_cls.cleanup_stopped_session_resources(
                session_dir,
                reason=f"Explicit stop on paused session {session_name!r}",
            )
        return state

    targets: list[tuple[int, float]] = []
    for raw_pid, raw_created_at in (
        (record.get("pid"), record.get("process_created_at")),
        (standby_pid, standby_created_at),
    ):
        if has_valid_process_identity(raw_pid, raw_created_at):
            pair = (cast(int, raw_pid), cast(float, raw_created_at))
            if pair not in targets:
                targets.append(pair)
    if not targets:
        if state == WorkflowState.RUNNING and not best_effort:
            raise ValueError(f"Workflow session {session_name!r} has no valid host identity.")
        return None if state == WorkflowState.UNKNOWN else state

    if any(pid == os.getpid() for pid, _ in targets):
        raise RuntimeError("Cancel the local runner task instead of stopping its own host.")

    stop_markers: list[Path] = []
    try:
        for pid, _ in targets:
            stop_marker = record_path.with_name(f".stop-{pid}")
            try:
                write_private_text(stop_marker, "stop\n")
                stop_markers.append(stop_marker)
            except OSError as error:
                if not best_effort:
                    raise
                logger.warning("Failed to write stop marker {}: {}", stop_marker, error)

        for pid, created_at in targets:
            await _terminate_and_wait_host_process(pid, created_at, session_name=session_name)

        stop_detached_recovery_helpers(session_dir)

        if best_effort:
            try:
                settled = read_json_object(record_path)
                if settled is not None and (
                    settled.get("state") == WorkflowState.RUNNING.value
                    or any(field in settled for field in _ALL_PROCESS_FIELDS)
                ):
                    if settled.get("state") == WorkflowState.RUNNING.value:
                        settled["state"] = WorkflowState.STOPPED.value
                    _scrub_record_fields(settled, _ALL_PROCESS_FIELDS)
                    write_private_text(record_path, json.dumps(settled, indent=2) + "\n")
            except OSError as error:
                logger.warning("Failed to persist stopped state to {}: {}", record_path, error)
            return WorkflowState.STOPPED

        final_record = json.loads(record_path.read_text(encoding="utf-8"))
        if not allow_relocated_record and final_record["session_name"] != session_name:
            raise RuntimeError(f"Workflow session {session_name!r} changed while stopping.")
        final_state = observe_workflow_state(
            WorkflowState(final_record["state"]),
            final_record.get("pid"),
            final_record.get("process_created_at"),
        )
        stale_standby = any(field in final_record for field in _STANDBY_PROCESS_FIELDS)
        if final_state == WorkflowState.INTERRUPTED or stale_standby:
            if final_state == WorkflowState.INTERRUPTED:
                final_record["state"] = WorkflowState.STOPPED
                final_state = WorkflowState.STOPPED
                _scrub_record_fields(final_record, _HOST_PROCESS_FIELDS)
            _scrub_record_fields(final_record, _STANDBY_PROCESS_FIELDS)
            write_private_text(record_path, json.dumps(final_record, indent=2) + "\n")
        if teardown_leases:
            workflow_cls = resolve_saved_workflow_class(session_dir, final_record)
            await workflow_cls.cleanup_stopped_session_resources(
                session_dir,
                reason=f"Session {session_name!r} stopped via CLI",
            )
        return final_state
    finally:
        for stop_marker in stop_markers:
            with suppress(OSError):
                stop_marker.unlink(missing_ok=True)


async def delete_workflow_session(session_name: str, output_dir: Path) -> None:
    """Stop `session_name`, release external harness threads, and remove `<output_dir>/<session_name>`.

    Called by `sessions.manager.delete_session`. Preserves shared caches under `--cache-dir` and
    only touches host-local git refs or `SharedCache` worktrees when `owns_native_harness_storage`
    confirms the directory is not a relocated foreign copy.

    Deletion flow:
        stop_workflow_session(best_effort=True)
            --> BFS discover session + nested `subworkflows/*`
            --> collect harness runtimes & external git common dirs (tolerating corrupt SQLite)
            --> cleanup git refs --> cleanup stopped workflow resources (retire=True)
            --> remove_workflow_storage() on discovered harness adapters
            --> remove isolated agent cwds & directory tree --> prune external & shared-cache worktrees
    """
    await stop_workflow_session(session_name, output_dir, best_effort=True)
    session_dir = session_directory(output_dir, session_name)
    record_path = session_record_path(output_dir, session_name)

    from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
    from forersi.workflow_runtimes.base_workflow import SharedCache
    from forersi.workflow_runtimes.exploration_pool import (
        EXPLORATION_DB_FILENAME,
        EXPLORATIONS_DIR_NAME,
        ExplorationPool,
    )
    from forersi.workflow_runtimes.exploration_pool.git_lineage import (
        cleanup_deleted_session_git_refs,
    )
    from forersi.workflow_runtimes.workspaces.provisioning import (
        prune_git_common_dir,
        resolve_git_common_dir,
    )

    def _discover_targets_and_cleanup_git_refs():
        recorded_harness: object = None
        saved_cache_dir: object = None
        if record_path.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if isinstance(record, dict):
                    recorded_harness = record.get("harness", AgentConfig.harness)
                    saved_cache_dir = record.get("cache_dir")

        discovered_runtimes = {get_agent_runtime_class("codex")}
        if isinstance(recorded_harness, str) and recorded_harness:
            with suppress(ValueError):
                discovered_runtimes.add(get_agent_runtime_class(recorded_harness))

        targets = _collect_subworkflow_tree(session_dir)
        owned_targets: list[Path] = []
        external_common_dirs: set[Path] = set()
        resolved_session_dir = session_dir.resolve() if session_dir.exists() else session_dir

        for target_dir in targets:
            harnesses_root = harnesses_directory(target_dir)
            if harnesses_root.is_dir():
                for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
                    if (harnesses_root / storage_dir).is_dir():
                        discovered_runtimes.add(get_agent_runtime_class(harness_key))
            if not owns_native_harness_storage(target_dir):
                continue
            owned_targets.append(target_dir)
            if (target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
                with suppress(OSError, sqlite3.Error, ValueError):
                    for item in ExplorationPool(target_dir, read_only=True).list():
                        if item.code_workspace_path:
                            common = resolve_git_common_dir(Path(item.code_workspace_path))
                            if common is not None and not common.is_relative_to(
                                resolved_session_dir
                            ):
                                external_common_dirs.add(common)

        resolved_cache_root = (
            expanded_saved_cache.resolve()
            if isinstance(saved_cache_dir, str)
            and saved_cache_dir
            and is_directory_usable_for_cache(saved_cache_dir)
            and (expanded_saved_cache := safe_expanduser(saved_cache_dir)) is not None
            else resolve_project_path(Path("./cache"))
        )
        if owned_targets:
            cleanup_deleted_session_git_refs(
                owned_targets,
                external_common_dirs=external_common_dirs,
                cache_root=resolved_cache_root,
            )
        return (
            targets,
            owned_targets,
            external_common_dirs,
            discovered_runtimes,
            resolved_cache_root,
        )

    (
        cleanup_targets,
        owned_cleanup_targets,
        external_git_common_dirs,
        runtime_classes,
        cache_root,
    ) = await asyncio.to_thread(_discover_targets_and_cleanup_git_refs)
    for target_dir in cleanup_targets:
        target_cls = resolve_saved_workflow_class(target_dir)
        await target_cls.cleanup_stopped_session_resources(
            target_dir,
            reason=f"Session {session_name!r} deleted",
            retire=True,
        )
        for runtime_class in runtime_classes:
            await runtime_class.remove_workflow_storage(target_dir)

    def _remove_files_and_prune_worktrees() -> None:
        cleanup_session_agent_working_directories(session_dir)
        remove_directory_tree(session_dir)
        for common_dir in external_git_common_dirs:
            prune_git_common_dir(common_dir)
        if owned_cleanup_targets:
            SharedCache(cache_root).prune_worktrees()

    await asyncio.to_thread(_remove_files_and_prune_worktrees)


async def cleanup_subworkflow_stopped_resources(
    session_directory: Path,
    *,
    reason: str,
    retire: bool = False,
) -> None:
    """Cascade explicit stop or delete resource cleanup across direct `subworkflows/*` children."""
    sub_root = session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if not sub_root.is_dir():
        return
    resolved_self = session_directory.resolve() if session_directory.exists() else session_directory
    child_dirs: list[Path] = []
    with suppress(OSError):
        child_dirs = [
            entry
            for entry in sorted(sub_root.iterdir())
            if entry.is_dir() and not entry.is_symlink()
        ]
    for child_dir in child_dirs:
        if child_dir.resolve() == resolved_self:
            continue
        child_cls = resolve_saved_workflow_class(child_dir)
        await child_cls.cleanup_stopped_session_resources(
            child_dir,
            reason=reason,
            retire=retire,
        )


async def finalize_paused_workflow_session(
    workflow_cls: type[BaseWorkflow],
    session_directory: Path,
    reason: str,
    *,
    owns_exploration_pool: bool = True,
    workspaces_dir_name: str = WorkflowConfig.WORKSPACES_DIR_NAME,
    reset_checkpoint: Callable[[Path], None] | None = None,
    extra_cleanup_paths: Sequence[Path] = (),
) -> None:
    """Finalize an already-paused session offline from `forersi stop` or the UI.

    Single-owner implementation shared by `BaseWorkflow.finalize_paused_session_stop` and
    `TaskPoolWorkflow.finalize_paused_session_stop`. Records the operator stop, retires active
    explorations when the workflow owns an exploration pool, cascades resource cleanup across
    subworkflows, optionally resets paused checkpoints and control files, reclaims retired
    workspaces, updates `runtime/workflow.json` to `STOPPED`, and renders the final `report.md`.
    """
    from forersi.workflow_runtimes.exploration_pool import (
        ACTIVE_EXPLORATION_STATUSES,
        EXPLORATION_DB_FILENAME,
        EXPLORATIONS_DIR_NAME,
        ExplorationPool,
    )
    from forersi.workflow_runtimes.exploration_pool.task import Task
    from forersi.workflow_runtimes.knowledge.store import (
        KnowledgeStore,
        discover_persisted_session_knowledge_roots,
    )
    from forersi.workflow_runtimes.monitoring.budget_pacing import redact_worker_budget_figures
    from forersi.workflow_runtimes.runtime.session_records import session_record_file
    from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

    task = Task(session_directory, auto_start_clock=False)
    if task.current_task is None:
        return
    stop = task.record_operator_stop(reason.strip())
    db_path = session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    has_owned_pool = owns_exploration_pool or db_path.is_file()
    pool = ExplorationPool(
        session_directory,
        read_only=not has_owned_pool,
        elapsed_clock=lambda: task.elapsed_seconds,
    )
    if has_owned_pool:
        pool.clear_open_active_work_spans()
        worker_stop_reason = redact_worker_budget_figures(stop.reason)
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = (
                    owns_exploration_pool
                    and item.exploration_id == BASELINE_ID
                    and (
                        not item.experiment_spec
                        or any(m.status == "valid" for m in item.measurements)
                    )
                )
                pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=worker_stop_reason,
                )
    await workflow_cls.cleanup_stopped_session_resources(
        session_directory,
        reason=f"Workflow finalized (operator): {stop.reason}",
        retire=True,
    )
    if reset_checkpoint is not None:
        reset_checkpoint(session_directory)

    goal = task.current_task.task_submission.goal

    def _finalize_on_disk() -> None:
        record_path = session_record_file(session_directory)
        try:
            record = read_json_object(record_path)
            if record is not None:
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop.reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        except OSError as error:
            logger.warning("Failed to finalize workflow record at {}: {}", record_path, error)
        for cleanup_path in extra_cleanup_paths:
            with suppress(OSError):
                cleanup_path.unlink(missing_ok=True)
        reclaim_retired_workspaces(
            pool,
            (session_directory / workspaces_dir_name).resolve(),
        )
        persisted_roots = discover_persisted_session_knowledge_roots(session_directory)
        package_roots = persisted_roots or tuple(getattr(workflow_cls, "knowledge_dirs", ()))
        workflow_cls.render_session_report(
            pool,
            goal,
            outcome=stop.reason,
            knowledge_store=KnowledgeStore(session_directory, package_roots=package_roots),
        )

    await asyncio.to_thread(_finalize_on_disk)


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------


def _scrub_record_fields(record: dict[str, object], fields: tuple[str, ...]) -> bool:
    """Remove `fields` from `record` in place and return whether any field was present."""
    mutated = False
    for field_name in fields:
        if field_name in record:
            record.pop(field_name, None)
            mutated = True
    return mutated


async def _terminate_and_wait_host_process(
    pid: int,
    created_at: float,
    *,
    session_name: str,
) -> None:
    """Signal one host process (POSIX `SIGTERM`) and wait up to `STOP_TIMEOUT_SECONDS` before force-kill.

    Kills recursive descendants before killing the host process so tool commands spawned by
    app-server style runtimes are not re-parented and orphaned.
    """
    try:
        process = matching_workflow_process(pid, created_at)
    except psutil.AccessDenied as error:
        raise RuntimeError(
            f"Cannot inspect workflow host process {pid} for session {session_name!r}."
        ) from error
    if process is None:
        return
    if os.name != "nt":
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied as error:
            raise RuntimeError(
                f"Cannot stop workflow host process {pid} for session {session_name!r}."
            ) from error
    deadline = monotonic() + WorkflowConfig.STOP_TIMEOUT_SECONDS
    killed = False
    poll_interval = 0.015
    while True:
        try:
            current = matching_workflow_process(pid, created_at)
        except psutil.AccessDenied:
            current = None
        if current is None:
            break
        if not killed and monotonic() >= deadline:
            logger.warning(
                "Workflow host {} for session {!r} did not exit within {:.0f}s; killing its process tree.",
                pid,
                session_name,
                WorkflowConfig.STOP_TIMEOUT_SECONDS,
            )
            # Kill descendants first: once the host dies they are re-parented and can no longer
            # be found, leaving tool commands from app-server style runtimes behind.
            try:
                descendants = current.children(recursive=True)
            except psutil.Error:
                descendants = []
            for descendant in descendants:
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    descendant.kill()
            try:
                current.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            killed = True
            deadline = monotonic() + 5.0
        elif killed and monotonic() >= deadline:
            break
        await asyncio.sleep(poll_interval)
        poll_interval = min(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS, poll_interval * 1.8)


def _collect_subworkflow_tree(session_dir: Path) -> list[Path]:
    """Return `session_dir` followed by all nested non-symlink `subworkflows/*` directories (BFS)."""
    discovered: list[Path] = []
    pending: deque[Path] = deque([session_dir])
    seen: set[Path] = set()
    while pending:
        current = pending.popleft()
        resolved = current.resolve() if current.exists() else current
        if resolved in seen:
            continue
        seen.add(resolved)
        discovered.append(current)
        sub_root = current / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if sub_root.is_dir():
            with suppress(OSError):
                pending.extend(
                    entry
                    for entry in sorted(sub_root.iterdir())
                    if entry.is_dir() and not entry.is_symlink()
                )
    return discovered
