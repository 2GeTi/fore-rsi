# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner session layout paths, host process liveness, and `runtime/workflow.json` reads/writes.

Owns canonical session path resolution, PID liveness reconciliation, saved record inspection and
schema validation, and atomic field updates without holding live host state or CLI option parsing.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

import psutil
from loguru import logger

from forersi.config import AgentConfig, WorkflowConfig
from forersi.sessions.location import (
    is_relocated_session_directory,
    rebase_workflow_spec,
)
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.process import process_create_time
from forersi.workflow_runtimes.runtime.subworkflows import resolve_session_sibling_root
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "canonicalize_recorded_harness",
    "display_session_name",
    "harnesses_directory",
    "has_valid_process_identity",
    "host_log_path",
    "infer_saved_workflow_name",
    "is_saved_session_compatible",
    "list_workflow_sessions",
    "matching_workflow_process",
    "observe_workflow_state",
    "read_workflow_session",
    "resolve_saved_workflow_class",
    "resume_request_path",
    "runtime_directory",
    "session_directory",
    "session_record_file",
    "session_record_path",
    "stop_request_path",
    "update_session_record_fields",
    "validate_reference_session_directory",
    "validate_saved_session_directory",
]


# ------------------------------------------------------------------
# Canonical session directory and control-marker paths
# ------------------------------------------------------------------


def session_directory(output_dir: Path, session_name: str) -> Path:
    """Validate `session_name` as a single path component and return `<output_dir>/<session_name>`."""
    if session_name in {"", ".", ".."} or Path(session_name).name != session_name:
        raise ValueError("Workflow session name must be a single directory name.")
    return output_dir / session_name


def runtime_directory(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime` holding host, harness, task, and workflow internals."""
    return session_dir / WorkflowConfig.RUNTIME_DIR_NAME


def harnesses_directory(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime/harnesses` holding per-CLI adapter bindings."""
    return runtime_directory(session_dir) / WorkflowConfig.HARNESSES_DIR_NAME


def session_record_file(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime/workflow.json` for an already-resolved session directory."""
    return runtime_directory(session_dir) / WorkflowConfig.SESSION_RECORD_NAME


def session_record_path(output_dir: Path, session_name: str) -> Path:
    """Validate `session_name` and return `<output_dir>/<session_name>/runtime/workflow.json`."""
    return session_record_file(session_directory(output_dir, session_name))


def host_log_path(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime/workflow.log` for detached host diagnostics."""
    return runtime_directory(session_dir) / WorkflowConfig.HOST_LOG_NAME


def resume_request_path(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime/.resume-request` for standby wakeups."""
    return runtime_directory(session_dir) / WorkflowConfig.RESUME_REQUEST_NAME


def stop_request_path(session_dir: Path) -> Path:
    """Return `<session_dir>/runtime/.stop-request` for UI pause/terminate requests."""
    return runtime_directory(session_dir) / WorkflowConfig.STOP_REQUEST_NAME


def display_session_name(session_dir: Path) -> str:
    """Return user-facing session name (`remote_session_name` on `--ssh` mirrors, else directory name)."""
    record = read_json_object(session_record_file(session_dir))
    if record is not None:
        remote_name = record.get("remote_session_name")
        if isinstance(remote_name, str) and remote_name.strip():
            return remote_name.strip()
    return session_dir.name


def canonicalize_recorded_harness(
    raw_harness: object,
    *,
    fallback: str = AgentConfig.harness,
) -> str:
    """Normalize a recorded harness string via `canonical_harness_name`, tolerating unknown aliases."""
    from forersi.agent_runtimes import canonical_harness_name

    text = str(raw_harness or fallback)
    with suppress(ValueError):
        return canonical_harness_name(text)
    return text


# ------------------------------------------------------------------
# Host process identity and liveness reconciliation
# ------------------------------------------------------------------


def has_valid_process_identity(pid: object, process_created_at: object) -> bool:
    """Return whether `(pid, process_created_at)` holds a positive integer PID and finite timestamp."""
    if type(pid) is not int or pid <= 0 or type(process_created_at) not in (int, float):
        return False
    assert isinstance(process_created_at, int | float)
    return math.isfinite(process_created_at)


def matching_workflow_process(pid: int, process_created_at: float) -> psutil.Process | None:
    """Return the live non-zombie `psutil.Process` matching `(pid, process_created_at)`, or `None`."""
    try:
        process = psutil.Process(pid)
        if (
            process_create_time(process) == process_created_at
            and process.is_running()
            and process.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
        ):
            return process
    except psutil.NoSuchProcess:
        pass
    return None


def observe_workflow_state(
    state: WorkflowState,
    pid: object,
    process_created_at: object,
) -> WorkflowState:
    """Resolve a recorded `RUNNING` state to `RUNNING`, `INTERRUPTED`, or `UNKNOWN` via PID check."""
    if state != WorkflowState.RUNNING:
        return state
    if not has_valid_process_identity(pid, process_created_at):
        return WorkflowState.UNKNOWN
    try:
        process = matching_workflow_process(cast(int, pid), cast(float, process_created_at))
    except psutil.AccessDenied:
        return WorkflowState.UNKNOWN
    return WorkflowState.RUNNING if process is not None else WorkflowState.INTERRUPTED


# ------------------------------------------------------------------
# Saved session record reads, listings, inference, validation, and updates
# ------------------------------------------------------------------


def read_workflow_session(session_dir: Path) -> dict[str, object] | None:
    """Read `runtime/workflow.json` in `session_dir` and reconcile `running` against the host PID.

    Called by CLI/TUI viewers, `sessions.host`, `sessions.manager`, `SessionMonitor`, and sidecars.
    Preserves recorded state verbatim for `--ssh` mirrors and downgrades stale `RUNNING` records
    in relocated copies to `STOPPED` with `standby_live=False` so local PIDs are never probed.
    """
    record_file = session_record_file(session_dir)
    try:
        content = record_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    record = json.loads(content)
    if not isinstance(record, dict):
        raise TypeError("Workflow record must contain a JSON object.")
    is_ssh_mirror = bool(
        isinstance(record.get("remote_ssh_target"), str) and record["remote_ssh_target"]
    )
    relocated = is_relocated_session_directory(session_dir, record)
    effective_session_name = (
        session_dir.name
        if relocated and not is_ssh_mirror and session_dir.name
        else record["session_name"]
    )
    session: dict[str, object] = {
        "session_name": effective_session_name,
        "workflow_name": infer_saved_workflow_name(session_dir, record),
    }
    if isinstance(workflow_spec := record.get("workflow_spec"), str) and workflow_spec:
        session["workflow_spec"] = workflow_spec
    if isinstance(saved_harness := record.get("harness"), str) and saved_harness.strip():
        session["harness"] = canonicalize_recorded_harness(
            saved_harness.strip(),
            fallback=saved_harness,
        )
    if "state" in record:
        recorded_state = WorkflowState(record["state"])
        if is_ssh_mirror:
            session["state"] = recorded_state.value
        elif relocated:
            session["state"] = (
                WorkflowState.STOPPED.value
                if recorded_state == WorkflowState.RUNNING
                else recorded_state.value
            )
        else:
            session["state"] = observe_workflow_state(
                recorded_state,
                record.get("pid"),
                record.get("process_created_at"),
            ).value
    for str_field in (
        "stop_reason",
        "working_directory",
        "session_uuid",
        "agent_working_directory",
        "context_scope_root",
        "stopping_mode",
        "cache_dir",
    ):
        if isinstance(value := record.get(str_field), str) and value:
            session[str_field] = value
    for bool_field in ("binds_launch_repository_cwd", "supports_progress_charts"):
        if isinstance(flag := record.get(bool_field), bool):
            session[bool_field] = flag
    if is_ssh_mirror:
        session["remote_ssh_target"] = record["remote_ssh_target"]
        if (
            isinstance(remote_session_name := record.get("remote_session_name"), str)
            and remote_session_name
        ):
            session["remote_session_name"] = remote_session_name
        session["standby_live"] = bool(record.get("standby_live"))
        return session
    if relocated:
        session["standby_live"] = False
        return session
    standby_pid = record.get("standby_pid")
    standby_created_at = record.get("standby_created_at")
    standby_live = False
    if has_valid_process_identity(standby_pid, standby_created_at):
        try:
            standby_live = (
                matching_workflow_process(cast(int, standby_pid), cast(float, standby_created_at))
                is not None
            )
        except psutil.AccessDenied:
            standby_live = False
    session["standby_live"] = standby_live
    return session


def list_workflow_sessions(output_dir: Path) -> list[dict[str, object]]:
    """Return readable session summaries under `output_dir`, marking incompatible records cleanly."""
    try:
        session_directories = sorted(output_dir.iterdir())
    except FileNotFoundError:
        return []

    sessions: list[dict[str, object]] = []
    for session_dir in session_directories:
        if not session_dir.is_dir():
            continue
        record_path = session_record_path(output_dir, session_dir.name)
        try:
            session = read_workflow_session(session_dir)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raw = read_json_object(record_path)
            if (
                raw is not None
                and isinstance(raw.get("session_name"), str)
                and isinstance(raw.get("workflow_name"), str)
            ):
                sessions.append(
                    {
                        "session_name": session_dir.name,
                        "workflow_name": raw["workflow_name"],
                        "state": "incompatible",
                    }
                )
                continue
            logger.warning("Skipping unreadable workflow record {}: {}", record_path, error)
            continue
        if session is not None:
            if session.get(
                "state"
            ) != WorkflowState.RUNNING.value and not is_saved_session_compatible(session_dir):
                session["state"] = "incompatible"
            sessions.append(session)
    return sessions


def infer_saved_workflow_name(
    session_dir: Path | None,
    record: Mapping[str, object] | None = None,
) -> str:
    """Infer saved `workflow_name` from `record` or legacy `checkpoint.json` keys.

    Preserves compatibility across saved sessions and minimal fixtures created before
    `WorkflowConfig.DEFAULT_WORKFLOW_NAME` switched to `'rsi-default'`.
    """
    effective_record = record
    if effective_record is None and session_dir is not None:
        effective_record = read_json_object(session_record_file(session_dir))
    if isinstance(effective_record, Mapping):
        saved_name = effective_record.get("workflow_name")
        if isinstance(saved_name, str) and saved_name.strip():
            return saved_name.strip()
    if session_dir is not None:
        checkpoint_file = (
            runtime_directory(session_dir)
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / "checkpoint.json"
        )
        checkpoint = read_json_object(checkpoint_file)
        if checkpoint is not None:
            if "active_inner_session" in checkpoint or "managed_inner_sessions" in checkpoint:
                return "rsi-default"
            if "processed_node_ids" in checkpoint and "knowledge_name" in checkpoint:
                return "sidecar-knowledge-live"
            if "survey_screening_completed" in checkpoint:
                return "sidecar-knowledge-survey"
            if "target_knowledge_dir" in checkpoint and "knowledge_name" in checkpoint:
                return "sidecar-knowledge-distill"
            if "active_candidate_id" in checkpoint:
                return "forersi-maintain"
            if "verification_number" in checkpoint:
                return "sidecar-checker"
            if "target_session" in checkpoint:
                return "sidecar-watchdog"
    return WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK


def resolve_saved_workflow_class(
    session_dir: Path,
    record: Mapping[str, object] | None = None,
) -> type[BaseWorkflow]:
    """Resolve the concrete `BaseWorkflow` subclass recorded for `session_dir`, falling back to `BaseWorkflow`."""
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow
    from forersi.workflow_runtimes.runtime.loader import load_workflow_class

    effective_record = record
    if effective_record is None:
        with suppress(OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            effective_record = read_workflow_session(session_dir)
    workflow_name = infer_saved_workflow_name(session_dir, effective_record)
    raw_spec = str(
        (effective_record.get("workflow_spec") if isinstance(effective_record, Mapping) else "")
        or workflow_name
    ).strip()
    session_root = session_dir.resolve() if session_dir.exists() else session_dir
    spec = rebase_workflow_spec(
        raw_spec,
        fallback_workflow_name=workflow_name,
        session_root=session_root,
        output_root=resolve_session_sibling_root(session_root),
    )
    for candidate_spec in dict.fromkeys((spec, workflow_name)):
        if not candidate_spec:
            continue
        with suppress(
            ImportError,
            AttributeError,
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            SyntaxError,
        ):
            return load_workflow_class(candidate_spec)
    return BaseWorkflow


def validate_reference_session_directory(session_dir: Path) -> dict[str, object]:
    """Validate `runtime/workflow.json`, harness name, and cross-workflow stores in `session_dir`.

    Called by `resolve_reference_sessions` (`--reference`, read-only without loading
    `checkpoint.json`) and by `validate_saved_session_directory` before checkpoint checks.
    """
    from forersi.agent_runtimes import canonical_harness_name
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

    record = json.loads(session_record_file(session_dir).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise TypeError("Workflow record must contain a JSON object.")
    canonical_harness_name(str(record.get("harness") or AgentConfig.harness))
    BaseWorkflow.validate_saved_session(session_dir)
    return record


def validate_saved_session_directory(session_dir: Path) -> None:
    """Validate `runtime/workflow.json`, harness name, stores, and resumable workflow checkpoint."""
    from forersi.workflow_runtimes.runtime.loader import validate_saved_workflow_session

    record = validate_reference_session_directory(session_dir)
    workflow_name = infer_saved_workflow_name(session_dir, record)
    raw_spec = str(record.get("workflow_spec") or workflow_name).strip()
    session_root = session_dir.resolve()
    spec = rebase_workflow_spec(
        raw_spec,
        fallback_workflow_name=workflow_name,
        session_root=session_root,
        output_root=resolve_session_sibling_root(session_root),
    )
    if spec:
        with suppress(ImportError, AttributeError):
            validate_saved_workflow_session(spec, session_dir)


def is_saved_session_compatible(session_dir: Path) -> bool:
    """Return whether `session_dir`'s persisted record, harness, and stores match current schemas."""
    try:
        validate_saved_session_directory(session_dir)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, IndexError):
        return False
    return True


def update_session_record_fields(
    session_dir: Path,
    updates: Mapping[str, object],
    *,
    output_dir: Path | None = None,
    preserve_mtime_when_not_running: bool = True,
) -> None:
    """Atomically update fields in `runtime/workflow.json` while preserving paused countdown `mtime`.

    Called by `task_submission.py`, `quota_recovery.py`, and `budget/modal.py`. Skips writes when
    all requested fields already match and restores `atime`/`mtime` on non-running records.
    """
    if not updates:
        return
    candidates = [session_record_file(session_dir)]
    if output_dir is not None:
        with suppress(ValueError):
            candidates.append(session_record_path(output_dir, session_dir.name))
    seen_paths: set[Path] = set()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved_path = candidate.resolve()
        if resolved_path in seen_paths:
            continue
        seen_paths.add(resolved_path)
        try:
            original_stat = resolved_path.stat()
            payload = json.loads(resolved_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            if all(payload.get(key) == value for key, value in updates.items()):
                continue
            preserve_mtime = preserve_mtime_when_not_running and (
                str(payload.get("state") or "") != WorkflowState.RUNNING.value
            )
            for key, value in updates.items():
                payload[key] = value
            write_private_text(
                resolved_path,
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            )
            if preserve_mtime:
                os.utime(
                    resolved_path,
                    ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                )
        except (OSError, ValueError):
            continue
