# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-machine session directory relocation and continuously self-contained portable snapshots.

Ensures any `<output_dir>/<session>/` directory remains self-contained and location-independent on
disk at all times without separate export or import subcommands:
- External `--task` Markdown files, external directory-based `--workflow` specs, external `#0`
  baseline checkouts, and external CLI transcripts are snapshotted into `<session>/` automatically
  so copying `<session>/` directly (even mid-run or after an abrupt host crash) never orphans them.
- Opening or referencing `<session>/` across machines, OS users, or filesystems (via `--session` or
  `--reference` with a session name or directory path) automatically strips stale foreign-host locks
  and transient markers, rebases `runtime/workflow.json`, `runtime/active_workflow.json`,
  `runtime/subworkflows.json`, and `explorations/lineage.sqlite3` `code_workspace_path` entries,
  repairs dangling `workspaces/*/.git` worktree links, and reconciles host-local CLI conversations.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import Config, WorkflowConfig
from forersi.sessions.git_repair import repair_relocated_git_workspaces
from forersi.sessions.location import (
    HOST_LOCATION_MARKER_NAME,
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    PORTABLE_BASELINE_WORKSPACE_NAME,
    current_host_name,
    detect_unmarked_session_relocation,
    is_directory_usable_for_cache,
    is_foreign_os_path,
    is_inside,
    is_valid_terminal_session_name,
    looks_like_workflow_path_spec,
    rebase_session_internal_path,
    rebase_task_file_path,
    rebase_workflow_spec,
    rebase_workspace_path_string,
    resolve_archived_workflow_source,
    resolve_local_workflow_spec_dir,
    resolve_session_agent_working_directory,
    resolve_session_workspace_subpath,
    split_workflow_spec_class_suffix,
)
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool import sync_rebased_exploration_files
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "ResolvedSessionTarget",
    "inspect_cli_session_target",
    "materialize_cli_session_target",
    "rebase_relocated_session_directory",
    "resolve_cli_session_target",
]

TRANSIENT_RELOCATED_RUNTIME_NAMES = frozenset(
    {
        ".resume-request",
        ".stop-request",
        ".workflow-switch",
        ".quota-auto-resume.json",
        ".host-guardian.json",
        ".host-crash-recovery.json",
        ".workflow-boot.log",
    }
)


@dataclass(frozen=True)
class ResolvedSessionTarget:
    """Read-only resolution of a CLI `--session` or `--reference` argument before disk mutation."""

    session_name: str
    output_dir: Path
    session_directory: Path
    saved_record_exists: bool
    bind_storage: bool = True
    explicit_directory: bool = False
    rebase_on_materialize: bool = False
    stale_bound_output: Path | None = None


def inspect_cli_session_target(
    raw_session: str | None,
    output_dir: Path,
    *,
    bindings: Mapping[str, Path] | None = None,
    explicit_output_dir: bool = False,
    allow_new_directory: bool = False,
    bind_storage: bool = True,
    allow_bound_fallback: bool = False,
) -> ResolvedSessionTarget:
    """Inspect `--session` or `--reference` (`name | dir_path`) without rebasing files or mutating SQLite.

    Pure read-only target resolution flow:
        classify `raw_session`
            +-- `None` (`Config.DEFAULT_SESSION_NAME`) --> `inspect_named_session_target(..., allow_cwd_lookup=False)`
            +-- explicit directory path (`/`, `\\`, `~`, `.`)
            |       --> `inspect_explicit_session_directory` (leaf-name & collision rules)
            +-- bare session name
                    --> `inspect_named_session_target` (binding -> `<output_dir>/<name>` -> optional bound fallback -> `<cwd>/<name>`)
        --> return `ResolvedSessionTarget` (committed later by `materialize_cli_session_target`)
    """
    # Break import cycle with sessions.manager -> workflow_runner -> session_portability.
    from forersi.sessions.manager import read_session_bindings

    expanded_output = safe_expanduser(output_dir)
    if expanded_output is None:
        raise ValueError(f"Invalid --output-dir path: {str(output_dir)!r}.")
    resolved_output = expanded_output.resolve()
    active_bindings = read_session_bindings() if bindings is None else bindings
    if raw_session is None:
        return inspect_named_session_target(
            Config.DEFAULT_SESSION_NAME,
            resolved_output=resolved_output,
            active_bindings=active_bindings,
            explicit_output_dir=explicit_output_dir,
            bind_storage=bind_storage,
            allow_cwd_lookup=False,
            allow_bound_fallback=allow_bound_fallback,
        )

    cleaned = raw_session.strip()
    if not cleaned:
        raise ValueError("--session cannot be empty.")
    expanded = safe_expanduser(cleaned)
    if expanded is None:
        raise ValueError(f"Invalid --session path: {raw_session!r}.")
    is_explicit_path = (
        "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."} or expanded.is_absolute()
    )
    if is_explicit_path:
        return inspect_explicit_session_directory(
            raw_session,
            cleaned=cleaned,
            expanded=expanded,
            active_bindings=active_bindings,
            allow_new_directory=allow_new_directory,
            bind_storage=bind_storage,
        )
    return inspect_named_session_target(
        cleaned,
        resolved_output=resolved_output,
        active_bindings=active_bindings,
        explicit_output_dir=explicit_output_dir,
        bind_storage=bind_storage,
        allow_cwd_lookup=True,
        allow_bound_fallback=allow_bound_fallback,
    )


def materialize_cli_session_target(
    target: ResolvedSessionTarget,
    *,
    cache_dir: Path | None = None,
) -> tuple[str, Path]:
    """Commit relocated-session rebasing and optional `sessions.sqlite3` bindings."""
    # Break import cycle with sessions.manager -> workflow_runner -> session_portability.
    from forersi.sessions.manager import bind_session_storage, unbind_session_storage

    if target.bind_storage and target.stale_bound_output is not None:
        unbind_session_storage(target.session_name, target.stale_bound_output)
    if target.saved_record_exists and target.rebase_on_materialize:
        rebase_relocated_session_directory(
            target.session_directory,
            output_dir=target.output_dir,
            cache_dir=cache_dir,
        )
        if target.bind_storage:
            bind_session_storage(target.session_name, target.output_dir)
    return target.session_name, target.output_dir


def resolve_cli_session_target(
    raw_session: str | None,
    output_dir: Path,
    *,
    cache_dir: Path | None = None,
    explicit_output_dir: bool = False,
    allow_new_directory: bool = False,
    bind_storage: bool = True,
    allow_bound_fallback: bool = False,
) -> tuple[str, Path]:
    """Resolve `--session` or `--reference` (`name | dir_path`) on disk.

    Resolution flow:
        `inspect_cli_session_target` (pure read-only target verification)
            --> `materialize_cli_session_target` (rebase relocated paths + optional SQLite bind)
    """
    inspected = inspect_cli_session_target(
        raw_session,
        output_dir,
        explicit_output_dir=explicit_output_dir,
        allow_new_directory=allow_new_directory,
        bind_storage=bind_storage,
        allow_bound_fallback=allow_bound_fallback,
    )
    return materialize_cli_session_target(inspected, cache_dir=cache_dir)


def rebase_relocated_session_directory(
    session_directory: Path,
    *,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> bool:
    """Rebase persisted paths, SQLite workspaces, worktree `.git` links, and harness IDs if relocated.

    Stamps `<session>/runtime/.host-location.json` strictly after every relocation step succeeds
    so transient I/O, SQLite, or Git repair failures never lock in a half-migrated session.

    Rebasing flow:
        check `<session>/runtime/.host-location.json` against `(hostname, session_root)`
            +-- matches & `!force` --> return `False` in `<1 ms`
            +-- missing / mismatch / `force`:
                --> compute rebased `runtime/workflow.json` fields in memory (`session_name`, PIDs, `task`, `cache_dir`, `workflow_spec`)
                --> clean foreign-host transient markers/locks (`clean_relocated_transient_markers`)
                --> rebase `active_workflow.json`, `subworkflows.json`, `checkpoint.json`, and `lineage.sqlite3`
                --> repair `workspaces/*/.git` worktree links (preserving parent-child Git ancestry)
                --> invoke `AgentRuntime.reconcile_relocated_storage` across all installed adapters
                +-- all steps succeeded --> persist `runtime/workflow.json`, stamp `.host-location.json` & return `True`
                +-- any step failed     --> preserve pending relocation signal, skip stamp (next open retries), return `False`
    """
    return (
        _rebase_relocated_session_directory(
            session_directory,
            output_dir=output_dir,
            cache_dir=cache_dir,
            force=force,
        )
        == "rebased"
    )


def _read_optional_json_dict(
    path: Path,
    *,
    label: str,
) -> tuple[dict[str, object] | None, bool]:
    """Read an optional JSON object from `path`, returning `(None, True)` only when absent.

    Logs a warning and returns `(None, False)` on I/O errors (`PermissionError`, `EIO`), corrupt
    UTF-8/JSON, or non-object payloads so relocation retries fail closed instead of crashing or
    silently skipping broken files.
    """
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, True
    except (OSError, UnicodeError) as error:
        logger.warning("Failed to read {} ({}): {}", label, path, error)
        return None, False
    try:
        parsed = json.loads(raw_text)
    except ValueError as error:
        logger.warning("Failed to parse {} ({}): {}", label, path, error)
        return None, False
    if not isinstance(parsed, dict):
        logger.warning("Expected JSON object in {} ({}); skipping relocation stamp.", label, path)
        return None, False
    return parsed, True


def _rebase_relocated_session_directory(
    session_directory: Path,
    *,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> Literal["rebased", "up_to_date", "failed"]:
    """Execute relocation rebase steps and report whether the session was rebased, already current, or failed."""
    if not session_directory.is_dir():
        return "up_to_date"
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    record_file = runtime_directory / WorkflowConfig.SESSION_RECORD_NAME
    if not record_file.is_file():
        return "up_to_date"

    marker_file = runtime_directory / HOST_LOCATION_MARKER_NAME
    host_identifier = f"{current_host_name()}:{session_root}"
    prior_marker_location: str | None = None
    parsed_marker, marker_read_ok = _read_optional_json_dict(
        marker_file, label="host location marker"
    )
    if not marker_read_ok:
        return "failed"
    if parsed_marker is not None and isinstance(
        raw_marker_location := parsed_marker.get("host_location"), str
    ):
        prior_marker_location = raw_marker_location
        if not force and prior_marker_location == host_identifier:
            return "up_to_date"

    rebase_ok = True
    enclosing_parent = resolve_enclosing_parent_session_dir(session_root)
    enclosing_parent_copied = False
    if enclosing_parent is not None:
        parent_record_path = (
            enclosing_parent / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        parent_record, parent_read_ok = _read_optional_json_dict(
            parent_record_path, label="enclosing parent workflow record"
        )
        if not parent_read_ok:
            rebase_ok = False
        elif parent_record is not None:
            prior_parent_name = str(parent_record.get("session_name") or "").strip()
            if prior_parent_name and prior_parent_name != enclosing_parent.name:
                if not retarget_copied_parent_subworkflow_reference(
                    session_root,
                    prior_parent_name=prior_parent_name,
                    new_parent_root=enclosing_parent,
                ):
                    rebase_ok = False
                enclosing_parent_copied = True
    if enclosing_parent is not None and (
        output_dir is None or output_dir.resolve() == session_root.parent
    ):
        output_root = enclosing_parent.parent.resolve()
    else:
        output_root = (output_dir or session_root.parent).resolve()
    sibling_cache = (output_root.parent / "cache").resolve()
    fallback_cache = (
        cache_dir.resolve()
        if cache_dir is not None
        else (
            sibling_cache
            if is_directory_usable_for_cache(str(sibling_cache))
            else (Path.cwd() / "cache").resolve()
        )
    )

    try:
        original_stat = record_file.stat()
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed to read {} during session relocation: {}", record_file, error)
        return "failed"
    if not isinstance(record, dict):
        logger.warning(
            "Session record {} is not a JSON object; skipping relocation stamp.", record_file
        )
        return "failed"

    prior_session_name = str(record.get("session_name") or "").strip() or None
    name_changed = prior_session_name != session_root.name
    relocated_copy = (
        force
        or name_changed
        or enclosing_parent_copied
        or (
            prior_marker_location != host_identifier
            if prior_marker_location is not None
            else detect_unmarked_session_relocation(session_root, record)
        )
    )
    record_changed, effective_cache, workflow_name, workflow_source_map, is_ssh_mirror = (
        rebase_workflow_record_fields(
            record,
            session_root=session_root,
            output_root=output_root,
            fallback_cache=fallback_cache,
            original_mtime_ns=original_stat.st_mtime_ns,
            force=force,
            name_changed=name_changed,
            relocated_copy=relocated_copy,
            prior_session_name=prior_session_name,
        )
    )

    if (
        relocated_copy
        and not is_ssh_mirror
        and not clean_relocated_transient_markers(runtime_directory)
    ):
        rebase_ok = False

    if not is_ssh_mirror:
        if not rebase_workflow_archive_history(
            session_root,
            output_root=output_root,
            workflow_source_map=workflow_source_map,
            relocated_copy=relocated_copy,
            name_changed=name_changed,
            prior_session_name=prior_session_name,
        ):
            rebase_ok = False
        if not rebase_active_workflow_record(
            session_root,
            output_root=output_root,
            fallback_workflow_name=workflow_name,
            prefer_portable_overlay=relocated_copy,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        ):
            rebase_ok = False
    rebased_references = (
        record.get("references") if isinstance(record.get("references"), list) else None
    )
    if not _rebase_parent_outer_session_pointer(session_root, output_root=output_root):
        rebase_ok = False
    if not rebase_workflow_checkpoint_file(
        session_root,
        output_root=output_root,
        relocated_copy=relocated_copy,
        rebased_references=rebased_references,
        enclosing_parent=enclosing_parent,
    ):
        rebase_ok = False
    has_portable_baseline = (
        session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
    ).is_dir()
    if not rebase_subworkflow_records(
        session_root,
        output_root=output_root,
        cache_dir=effective_cache,
        force=force or relocated_copy,
        prior_parent_name=prior_session_name if name_changed else None,
    ):
        rebase_ok = False
    if not rebase_lineage_workspaces(
        session_root,
        prefer_portable_baseline=relocated_copy,
        workflow_source_map=workflow_source_map,
        output_root=output_root,
        prior_session_name=prior_session_name,
    ):
        rebase_ok = False
    if not is_ssh_mirror:
        if not repair_relocated_git_workspaces(
            session_root,
            cache_dir=effective_cache,
            isolate_external_worktrees=(
                force or name_changed or (relocated_copy and has_portable_baseline)
            ),
        ):
            rebase_ok = False
        if not reconcile_relocated_harness_storage(session_root):
            rebase_ok = False

    def _preserve_pending_relocation_marker() -> None:
        if not relocated_copy:
            return
        if prior_marker_location is None or prior_marker_location == host_identifier:
            try:
                write_private_text(
                    marker_file,
                    json.dumps({"host_location": ""}, ensure_ascii=False) + "\n",
                )
            except OSError:
                if prior_marker_location == host_identifier:
                    with suppress(OSError):
                        marker_file.unlink(missing_ok=True)

    if not rebase_ok:
        _preserve_pending_relocation_marker()
        logger.warning(
            "Skipping {} and {} commit for {} because one or more relocation rebase steps failed; "
            "next open will retry with original relocation indicators intact.",
            WorkflowConfig.SESSION_RECORD_NAME,
            HOST_LOCATION_MARKER_NAME,
            session_root,
        )
        return "failed"

    # Commit the rebased workflow record only after every downstream relocation step succeeded so
    # failed attempts preserve original `session_name` and relocation indicators for idempotent retry.
    if record_changed:
        try:
            write_private_text(record_file, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        except OSError as error:
            logger.warning("Failed to persist rebased workflow record {}: {}", record_file, error)
            _preserve_pending_relocation_marker()
            return "failed"
        else:
            try:
                os.utime(record_file, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            except OSError as error:
                logger.debug("Could not preserve mtime on rebased {}: {}", record_file, error)

    try:
        write_private_text(
            marker_file,
            json.dumps({"host_location": host_identifier}, ensure_ascii=False) + "\n",
        )
    except OSError as error:
        logger.warning("Failed to stamp {} for {}: {}", marker_file, session_root, error)
        return "failed"
    return "rebased"


def _rebase_parent_outer_session_pointer(session_root: Path, *, output_root: Path) -> bool:
    """Rebase `<session>/runtime/parent_outer_session.json` alongside sibling sessions in `output_root`."""
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        parent_outer_session_path,
        read_parent_outer_session_dir,
        write_parent_outer_session_pointer,
    )

    pointer_file = parent_outer_session_path(session_root)
    if not pointer_file.is_file():
        return True
    resolved_outer = read_parent_outer_session_dir(session_root, output_dir=output_root)
    if resolved_outer is not None:
        try:
            write_parent_outer_session_pointer(session_root, resolved_outer)
        except (OSError, ValueError) as error:
            logger.warning(
                "Failed to rebase parent outer session pointer {}: {}",
                pointer_file,
                error,
            )
            return False
    return True


def inspect_explicit_session_directory(
    raw_session: str,
    *,
    cleaned: str,
    expanded: Path,
    active_bindings: Mapping[str, Path],
    allow_new_directory: bool,
    bind_storage: bool,
) -> ResolvedSessionTarget:
    """Validate and inspect an explicit directory path passed to `--session` or `--reference`."""
    if expanded.is_symlink():
        raise ValueError(f"Session path cannot be a symbolic link: {expanded}")
    if expanded.exists() and not expanded.is_dir():
        raise ValueError(f"Session path is not a directory: {expanded}")
    resolved_directory = expanded.resolve()
    leaf_name = resolved_directory.name
    if not leaf_name or Path(leaf_name).name != leaf_name:
        raise ValueError(f"Invalid session directory path: {raw_session!r}")
    if bind_storage and not is_valid_terminal_session_name(leaf_name):
        raise ValueError(
            f"Directory name {leaf_name!r} is not a valid ForeRSI session name "
            "(use 1-64 ASCII letters, numbers, '.', '_', or '-', excluding 'help'; "
            f"rename {resolved_directory} first)."
        )
    parent_directory = resolved_directory.parent.resolve()
    record_file = (
        resolved_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if (
        not record_file.is_file()
        and resolved_directory.exists()
        and (not allow_new_directory or cleaned in {".", ".."} or any(resolved_directory.iterdir()))
    ):
        raise ValueError(
            f"Directory {resolved_directory} is not a ForeRSI session "
            f"(missing runtime/{WorkflowConfig.SESSION_RECORD_NAME})."
        )
    stale_bound: Path | None = None
    bound_output = active_bindings.get(leaf_name)
    if bound_output is not None and bound_output.resolve() != parent_directory:
        bound_record = (
            bound_output.resolve()
            / leaf_name
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if bound_record.is_file():
            if bind_storage:
                raise ValueError(
                    f"Session {leaf_name!r} already exists at {bound_output.resolve() / leaf_name}; "
                    f"rename {resolved_directory} or delete the existing session first."
                )
        else:
            stale_bound = bound_output
    return ResolvedSessionTarget(
        session_name=leaf_name,
        output_dir=parent_directory,
        session_directory=resolved_directory,
        saved_record_exists=record_file.is_file(),
        bind_storage=bind_storage,
        explicit_directory=True,
        rebase_on_materialize=record_file.is_file(),
        stale_bound_output=stale_bound,
    )


def inspect_named_session_target(
    session_name: str,
    *,
    resolved_output: Path,
    active_bindings: Mapping[str, Path],
    explicit_output_dir: bool,
    bind_storage: bool,
    allow_cwd_lookup: bool,
    allow_bound_fallback: bool = False,
) -> ResolvedSessionTarget:
    """Resolve a plain session name across `sessions.sqlite3`, `<output_dir>/<name>`, and `<cwd>/<name>`."""
    if bind_storage and not is_valid_terminal_session_name(session_name):
        raise ValueError(
            f"Session name {session_name!r} may only contain ASCII letters, numbers, '.', '_', "
            "and '-' (1-64 characters, excluding 'help')."
        )

    stale_bound_plain: Path | None = None
    live_bound_target: ResolvedSessionTarget | None = None
    bound_output = active_bindings.get(session_name)
    if bound_output is not None:
        resolved_bound = bound_output.resolve()
        bound_session_dir = (resolved_bound / session_name).resolve()
        if (
            bound_session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            if not explicit_output_dir or resolved_bound == resolved_output:
                return ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_session_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
            if bind_storage:
                raise ValueError(
                    f"Session {session_name!r} is already bound to {bound_session_dir}; "
                    "omit --output-dir to open that session, choose a new --session name, "
                    "or delete the existing session first."
                )
            if allow_bound_fallback:
                live_bound_target = ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_session_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
        else:
            stale_bound_plain = bound_output

    output_candidate = (resolved_output / session_name).resolve()
    if (
        output_candidate / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    ).is_file():
        return ResolvedSessionTarget(
            session_name=session_name,
            output_dir=resolved_output,
            session_directory=output_candidate,
            saved_record_exists=True,
            bind_storage=bind_storage,
            rebase_on_materialize=True,
            stale_bound_output=stale_bound_plain,
        )

    if live_bound_target is not None:
        return live_bound_target

    if allow_cwd_lookup and not explicit_output_dir:
        cwd_candidate = (Path.cwd() / session_name).resolve()
        if (
            cwd_candidate / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            parent_directory = cwd_candidate.parent.resolve()
            return ResolvedSessionTarget(
                session_name=session_name,
                output_dir=parent_directory,
                session_directory=cwd_candidate,
                saved_record_exists=True,
                bind_storage=bind_storage,
                rebase_on_materialize=True,
                stale_bound_output=stale_bound_plain,
            )

    return ResolvedSessionTarget(
        session_name=session_name,
        output_dir=resolved_output,
        session_directory=output_candidate,
        saved_record_exists=False,
        bind_storage=bind_storage,
        stale_bound_output=stale_bound_plain,
    )


def rebase_workflow_record_fields(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    fallback_cache: Path,
    original_mtime_ns: int,
    force: bool,
    name_changed: bool,
    relocated_copy: bool,
    prior_session_name: str | None = None,
) -> tuple[bool, Path, str, dict[str, str], bool]:
    """Rebase `runtime/workflow.json` fields in place and return `(changed, cache_dir, workflow_name, source_map, is_ssh)`."""
    # Break import cycle with `workflow_runtimes.runtime.session_records`.
    from forersi.workflow_runtimes.runtime.session_records import (
        has_valid_process_identity,
        infer_saved_workflow_name,
        matching_workflow_process,
    )

    record_changed = False
    if name_changed:
        record["session_name"] = session_root.name
        record_changed = True

    is_ssh_mirror = bool(
        isinstance(record.get("remote_ssh_target"), str) and record["remote_ssh_target"]
    )
    raw_state = str(record.get("state") or "")
    if is_ssh_mirror:
        for process_key in (
            "pid",
            "process_created_at",
            "standby_pid",
            "standby_created_at",
            "python_executable",
        ):
            if process_key in record:
                record.pop(process_key, None)
                record_changed = True
    elif relocated_copy:
        if raw_state == WorkflowState.RUNNING.value:
            record["state"] = WorkflowState.STOPPED.value
            record.setdefault("paused_at", original_mtime_ns / 1_000_000_000.0)
            record_changed = True
        for process_key in (
            "pid",
            "process_created_at",
            "standby_pid",
            "standby_created_at",
            "python_executable",
        ):
            if process_key in record:
                record.pop(process_key, None)
                record_changed = True
    elif "standby_pid" in record or "standby_created_at" in record:
        # Un-relocated local session: preserve dead-PID `state == "running"` records untouched so
        # `session_records.observe_workflow_state` classifies local crashes as `INTERRUPTED`.
        standby_pid = record.get("standby_pid")
        standby_created_at = record.get("standby_created_at")
        standby_live = (
            has_valid_process_identity(standby_pid, standby_created_at)
            and isinstance(standby_pid, int)
            and isinstance(standby_created_at, (int, float))
            and (matching_workflow_process(standby_pid, float(standby_created_at)) is not None)
        )
        if not standby_live:
            record.pop("standby_pid", None)
            record.pop("standby_created_at", None)
            record_changed = True

    saved_working_dir = record.get("working_directory")
    if isinstance(saved_working_dir, str) and saved_working_dir:
        rebased_working_dir = rebase_session_internal_path(saved_working_dir, session_root)
        if rebased_working_dir != saved_working_dir:
            rebased_working_path = Path(rebased_working_dir)
            if rebased_working_path.is_dir():
                resolved_working_dir = str(rebased_working_path.resolve())
                if resolved_working_dir != saved_working_dir:
                    record["working_directory"] = resolved_working_dir
                    record_changed = True
            else:
                fallback_working_dir = str(Path.cwd().resolve())
                if fallback_working_dir != saved_working_dir:
                    record["working_directory"] = fallback_working_dir
                    record_changed = True
        elif not Path(saved_working_dir).is_dir():
            record["working_directory"] = str(Path.cwd().resolve())
            record_changed = True

    if any(
        key in record
        for key in ("agent_working_directory", "session_uuid", "binds_launch_repository_cwd")
    ):
        effective_wd_str = record.get("working_directory")
        expanded_eff_wd = (
            safe_expanduser(effective_wd_str)
            if isinstance(effective_wd_str, str) and effective_wd_str.strip()
            else None
        )
        effective_wd = (
            expanded_eff_wd.resolve()
            if expanded_eff_wd is not None and expanded_eff_wd.is_dir()
            else Path.cwd().resolve()
        )
        healed_uuid, healed_agent_cwd, healed_scope = resolve_session_agent_working_directory(
            session_root,
            binds_launch_repository_cwd=bool(record.get("binds_launch_repository_cwd")),
            launch_working_directory=effective_wd,
            record=record,
        )
        if record.get("session_uuid") != healed_uuid:
            record["session_uuid"] = healed_uuid
            record_changed = True
        if record.get("agent_working_directory") != str(healed_agent_cwd):
            record["agent_working_directory"] = str(healed_agent_cwd)
            record_changed = True
        if record.get("context_scope_root") != str(healed_scope):
            record["context_scope_root"] = str(healed_scope)
            record_changed = True

    saved_cache = record.get("cache_dir")
    effective_cache = fallback_cache
    if isinstance(saved_cache, str) and saved_cache:
        if (
            not force
            and not relocated_copy
            and is_directory_usable_for_cache(saved_cache)
            and (expanded_cache := safe_expanduser(saved_cache)) is not None
        ):
            effective_cache = expanded_cache.resolve()
        elif str(fallback_cache) != saved_cache:
            record["cache_dir"] = str(fallback_cache)
            record_changed = True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task:
        rebased_internal_task = rebase_session_internal_path(saved_task, session_root)
        if rebased_internal_task != saved_task and Path(rebased_internal_task).is_file():
            resolved_internal_task = str(Path(rebased_internal_task).resolve())
            if resolved_internal_task != saved_task:
                record["task"] = resolved_internal_task
                record_changed = True
        else:
            task_candidate = safe_expanduser(saved_task)
            should_rebase_task = (
                task_candidate is None
                or not task_candidate.is_file()
                or (relocated_copy and not is_inside(task_candidate, session_root))
            )
            if should_rebase_task:
                rebased_task = rebase_task_file_path(
                    saved_task,
                    session_root=session_root,
                    prefer_portable=relocated_copy,
                )
                if rebased_task is not None and str(rebased_task) != saved_task:
                    record["task"] = str(rebased_task)
                    record_changed = True

    workflow_name = infer_saved_workflow_name(session_root, record)
    workflow_source_map: dict[str, str] = {}
    if not is_ssh_mirror:
        saved_spec = str(record.get("workflow_spec") or workflow_name)
        rebased_spec = rebase_workflow_spec(
            saved_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=output_root,
            prefer_portable=relocated_copy,
            prior_session_name=prior_session_name,
            allow_co_relocated_sibling=not name_changed,
        )
        rebased_spec_dir = resolve_local_workflow_spec_dir(rebased_spec)
        mapped_host_target = str(rebased_spec_dir) if rebased_spec_dir is not None else rebased_spec
        if saved_spec and mapped_host_target and saved_spec != mapped_host_target:
            register_workflow_source_alias(workflow_source_map, saved_spec, mapped_host_target)
        if rebased_spec != saved_spec:
            record["workflow_spec"] = rebased_spec
            record_changed = True

    if rebase_workflow_record_references(
        record,
        session_root=session_root,
        output_root=output_root,
        relocated_copy=relocated_copy,
    ):
        record_changed = True
    return record_changed, effective_cache, workflow_name, workflow_source_map, is_ssh_mirror


def rebase_workflow_record_references(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    relocated_copy: bool,
) -> bool:
    """Rebase `record['references']` onto sibling output directories or bound local sessions."""
    raw_references = record.get("references")
    if not isinstance(raw_references, list):
        return False
    rebased_references: list[dict[str, str]] = []
    references_changed = False
    for reference_entry in raw_references:
        if not isinstance(reference_entry, dict):
            continue
        reference_name = str(reference_entry.get("name") or "").strip()
        reference_dir = str(reference_entry.get("directory") or "").strip()
        if not reference_name:
            continue
        sibling_reference_dir = (output_root / reference_name).resolve()
        is_foreign_reference = is_foreign_os_path(reference_dir)
        candidate_reference_dir = (
            safe_expanduser(reference_dir) if reference_dir and not is_foreign_reference else None
        )
        if (
            relocated_copy
            and sibling_reference_dir.is_dir()
            and sibling_reference_dir != session_root
        ):
            resolved_sibling_text = str(sibling_reference_dir)
            rebased_references.append({"name": reference_name, "directory": resolved_sibling_text})
            if resolved_sibling_text != reference_dir:
                references_changed = True
        elif (
            reference_dir
            and not is_foreign_reference
            and candidate_reference_dir is not None
            and candidate_reference_dir.is_dir()
            and candidate_reference_dir.resolve() != session_root
        ):
            rebased_references.append(
                {"name": reference_name, "directory": str(candidate_reference_dir.resolve())}
            )
        elif sibling_reference_dir.is_dir() and sibling_reference_dir != session_root:
            rebased_references.append(
                {"name": reference_name, "directory": str(sibling_reference_dir)}
            )
            references_changed = True
        else:
            # Break import cycle with sessions.manager -> workflow_runner -> session_portability.
            from forersi.sessions.manager import resolve_session_storage

            bound_reference_dir: Path | None = None
            with suppress(OSError, sqlite3.Error):
                bound_root = resolve_session_storage(reference_name, output_root).resolve()
                candidate_bound = (bound_root / reference_name).resolve()
                if candidate_bound.is_dir() and candidate_bound != session_root:
                    bound_reference_dir = candidate_bound
            if bound_reference_dir is not None:
                rebased_references.append(
                    {"name": reference_name, "directory": str(bound_reference_dir)}
                )
                references_changed = True
            else:
                rebased_references.append({"name": reference_name, "directory": reference_dir})
    if references_changed:
        record["references"] = rebased_references
    return references_changed


def clean_relocated_transient_markers(runtime_directory: Path) -> bool:
    """Remove foreign-host transient request, guardian, watcher, and lock files from `runtime_directory`."""
    if not runtime_directory.is_dir():
        return True
    try:
        entries = list(runtime_directory.iterdir())
    except OSError as error:
        logger.warning(
            "Failed to list runtime directory {} while cleaning transient markers: {}",
            runtime_directory,
            error,
        )
        return False
    all_ok = True
    for entry in entries:
        if entry.is_dir():
            continue
        entry_name = entry.name
        if (
            entry_name in TRANSIENT_RELOCATED_RUNTIME_NAMES
            or entry_name.startswith(".stop-")
            or entry_name.endswith(".lock")
        ):
            try:
                entry.unlink(missing_ok=True)
            except OSError as error:
                logger.warning("Failed to remove relocated transient marker {}: {}", entry, error)
                all_ok = False
    return all_ok


def lookup_mapped_workflow_dir(
    raw_dir: str,
    workflow_source_map: Mapping[str, str] | None,
) -> Path | None:
    """Resolve `raw_dir` through `workflow_source_map` when an archived/rebased directory exists."""
    if not raw_dir or not workflow_source_map:
        return None
    stripped_path, _ = split_workflow_spec_class_suffix(raw_dir.strip())
    normalized = stripped_path.replace("\\", "/").rstrip("/")
    for candidate_key in (raw_dir.strip(), normalized, f"{normalized}/workflow.py"):
        mapped_target = workflow_source_map.get(candidate_key)
        if mapped_target:
            resolved_mapped = resolve_local_workflow_spec_dir(mapped_target)
            if resolved_mapped is not None:
                return resolved_mapped
    return None


def rebase_co_relocated_workspace_path_string(
    raw_path: str,
    *,
    session_root: Path,
    output_root: Path,
    name_changed: bool,
    prior_session_name: str | None,
) -> str | None:
    """Rebase `raw_path` onto `session_root` or an existing co-relocated sibling session under `output_root`."""
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    path_text, class_suffix = split_workflow_spec_class_suffix(cleaned)
    rebased_internal = rebase_session_internal_path(path_text, session_root)
    if rebased_internal != path_text and is_inside(Path(rebased_internal), session_root):
        return f"{rebased_internal}{class_suffix}"
    if name_changed:
        return None
    resolved_workspace = resolve_session_workspace_subpath(
        path_text,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
        require_own_session=False,
    )
    if resolved_workspace is not None:
        if (
            resolved_workspace.is_dir()
            and class_suffix
            and (resolved_workspace / "workflow.py").is_file()
        ):
            return f"{(resolved_workspace / 'workflow.py').resolve()}{class_suffix}"
        return f"{resolved_workspace}{class_suffix}"
    normalized = path_text.replace("\\", "/")
    path_parts = [part for part in normalized.split("/") if part]
    if WorkflowConfig.WORKSPACES_DIR_NAME not in path_parts:
        return None
    workspaces_index = (
        len(path_parts) - 1 - path_parts[::-1].index(WorkflowConfig.WORKSPACES_DIR_NAME)
    )
    if workspaces_index < 1 or workspaces_index + 1 >= len(path_parts):
        return None
    owner_session = path_parts[workspaces_index - 1]
    trailing_parts = path_parts[workspaces_index + 1 :]
    own_names = {session_root.name}
    if prior_session_name:
        own_names.add(prior_session_name)
    if owner_session in own_names:
        target = session_root.joinpath(WorkflowConfig.WORKSPACES_DIR_NAME, *trailing_parts)
        return f"{target}{class_suffix}"
    sibling_session_dir = output_root / owner_session
    if (sibling_session_dir / WorkflowConfig.RUNTIME_DIR_NAME).is_dir():
        target = sibling_session_dir.resolve().joinpath(
            WorkflowConfig.WORKSPACES_DIR_NAME, *trailing_parts
        )
        return f"{target}{class_suffix}"
    return None


def rebase_single_overlay_dir_field(
    raw_dir: str,
    *,
    session_root: Path,
    output_root: Path,
    fallback_workflow_name: str,
    portable_active: Path,
    allow_portable_active: bool,
    prefer_portable_overlay: bool,
    name_changed: bool,
    workflow_source_map: dict[str, str] | None,
    prior_session_name: str | None,
) -> Path | None:
    """Resolve a single `workflow_dir` / `fallback_dir` / `previous_workflow_dir` path on relocation."""
    rebased_internal = rebase_session_internal_path(raw_dir, session_root) if raw_dir else ""
    mapped_source_dir = lookup_mapped_workflow_dir(raw_dir, workflow_source_map)
    expanded_raw = safe_expanduser(raw_dir) if raw_dir else None
    raw_dir_is_dir = expanded_raw is not None and expanded_raw.is_dir()
    raw_dir_inside_session = expanded_raw is not None and is_inside(expanded_raw, session_root)
    in_session_dir: Path | None = None
    if (
        raw_dir
        and (prefer_portable_overlay or not raw_dir_is_dir)
        and not raw_dir_inside_session
    ):
        candidate_in_session = resolve_session_workspace_subpath(
            raw_dir,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=name_changed,
        )
        if candidate_in_session is not None:
            in_session_dir = resolve_local_workflow_spec_dir(str(candidate_in_session))
    should_rebase = bool(
        raw_dir
        and (
            not raw_dir_is_dir
            or (in_session_dir is not None and str(in_session_dir) != raw_dir)
            or (rebased_internal != raw_dir and not raw_dir_inside_session)
            or (
                prefer_portable_overlay
                and mapped_source_dir is not None
                and not raw_dir_inside_session
            )
            or (
                allow_portable_active
                and prefer_portable_overlay
                and (portable_active / "workflow.py").is_file()
                and not raw_dir_inside_session
            )
        )
    )
    if not should_rebase:
        if (
            allow_portable_active
            and raw_dir
            and workflow_source_map is not None
            and (portable_active / "workflow.py").is_file()
        ):
            register_workflow_source_alias(
                workflow_source_map, raw_dir, str(portable_active.resolve())
            )
        return Path(raw_dir) if raw_dir else None
    internal_resolved = (
        resolve_local_workflow_spec_dir(rebased_internal) if rebased_internal != raw_dir else None
    )
    if internal_resolved is not None:
        return internal_resolved
    if in_session_dir is not None:
        return in_session_dir
    if (
        allow_portable_active
        and prefer_portable_overlay
        and (portable_active / "workflow.py").is_file()
    ):
        return portable_active.resolve()
    if mapped_source_dir is not None:
        return mapped_source_dir
    if not allow_portable_active:
        sibling_workspace = resolve_session_workspace_subpath(
            raw_dir,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=False,
        )
        return (
            resolve_local_workflow_spec_dir(str(sibling_workspace))
            if sibling_workspace is not None
            else None
        )
    return resolve_relocated_active_overlay_dir(
        raw_dir,
        session_root=session_root,
        output_root=output_root,
        fallback_workflow_name=fallback_workflow_name,
        prior_session_name=prior_session_name,
    )


def rebase_active_workflow_record(
    session_root: Path,
    *,
    output_root: Path,
    fallback_workflow_name: str,
    prefer_portable_overlay: bool = False,
    name_changed: bool = False,
    workflow_source_map: dict[str, str] | None = None,
    prior_session_name: str | None = None,
) -> bool:
    """Rebase or retire broken cross-machine paths in `<session>/runtime/active_workflow.json`."""
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = runtime_dir / "active_workflow.json"
    if not active_path.is_file():
        return True
    try:
        payload = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed to read {} during relocation rebase: {}", active_path, error)
        return False
    if not isinstance(payload, dict):
        return True
    changed = False
    is_active_status = payload.get("status") == "active"
    portable_active = runtime_dir / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME

    workflow_dir = str(payload.get("workflow_dir") or "").strip()
    if workflow_dir:
        resolved_dir = rebase_single_overlay_dir_field(
            workflow_dir,
            session_root=session_root,
            output_root=output_root,
            fallback_workflow_name=fallback_workflow_name,
            portable_active=portable_active,
            allow_portable_active=is_active_status,
            prefer_portable_overlay=prefer_portable_overlay,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        )
        if resolved_dir is not None:
            if (
                workflow_source_map is not None
                and lookup_mapped_workflow_dir(workflow_dir, workflow_source_map) is None
            ):
                register_workflow_source_alias(workflow_source_map, workflow_dir, str(resolved_dir))
            if str(resolved_dir) != workflow_dir:
                payload["workflow_dir"] = str(resolved_dir)
                changed = True
        elif is_active_status:
            try:
                active_path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning(
                    "Failed to remove unresolvable active overlay record {}: {}",
                    active_path,
                    error,
                )
                return False
            return True
        else:
            rebased_missing = rebase_co_relocated_workspace_path_string(
                workflow_dir,
                session_root=session_root,
                output_root=output_root,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
            ) or rebase_session_internal_path(workflow_dir, session_root)
            if rebased_missing != workflow_dir:
                payload["workflow_dir"] = rebased_missing
                changed = True

    raw_host_spec = str(payload.get("host_workflow_spec") or "").strip()
    raw_host_norm = (
        split_workflow_spec_class_suffix(raw_host_spec)[0].replace("\\", "/").rstrip("/")
        if raw_host_spec
        else ""
    )
    for aux_key, use_portable in (
        ("fallback_dir", not is_active_status),
        ("previous_workflow_dir", False),
        ("snapshot_dir", False),
        ("fallback_snapshot_dir", False),
        ("previous_snapshot_dir", False),
    ):
        raw_aux = str(payload.get(aux_key) or "").strip()
        if not raw_aux:
            continue
        raw_aux_norm = split_workflow_spec_class_suffix(raw_aux)[0].replace("\\", "/").rstrip("/")
        matches_host_root = bool(
            raw_host_norm
            and raw_aux_norm
            and (
                raw_aux_norm == raw_host_norm
                or f"{raw_aux_norm}/workflow.py" == raw_host_norm
                or raw_aux_norm == f"{raw_host_norm}/workflow.py"
            )
        )
        effective_use_portable = use_portable and not matches_host_root
        resolved_aux = rebase_single_overlay_dir_field(
            raw_aux,
            session_root=session_root,
            output_root=output_root,
            fallback_workflow_name=fallback_workflow_name,
            portable_active=portable_active,
            allow_portable_active=effective_use_portable,
            prefer_portable_overlay=prefer_portable_overlay,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        )
        if resolved_aux is not None:
            if (
                workflow_source_map is not None
                and lookup_mapped_workflow_dir(raw_aux, workflow_source_map) is None
            ):
                register_workflow_source_alias(workflow_source_map, raw_aux, str(resolved_aux))
            if str(resolved_aux) != raw_aux:
                payload[aux_key] = str(resolved_aux)
                changed = True
        elif aux_key == "previous_workflow_dir":
            next_prev = rebase_co_relocated_workspace_path_string(
                raw_aux,
                session_root=session_root,
                output_root=output_root,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
            )
            if payload.get(aux_key) != next_prev:
                payload[aux_key] = next_prev
                changed = True
        else:
            payload[aux_key] = None
            changed = True
    host_spec = str(payload.get("host_workflow_spec") or "").strip()
    if host_spec:
        rebased_host = rebase_workflow_spec(
            host_spec,
            fallback_workflow_name=fallback_workflow_name,
            session_root=session_root,
            output_root=output_root,
            prefer_portable=prefer_portable_overlay,
            prior_session_name=prior_session_name,
            allow_co_relocated_sibling=not name_changed,
        )
        if rebased_host != host_spec:
            payload["host_workflow_spec"] = rebased_host
            changed = True
    if changed:
        try:
            write_private_text(
                active_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            )
        except OSError as error:
            logger.warning("Failed to write rebased {}: {}", active_path, error)
            return False
    return True


def register_workflow_source_alias(
    workflow_source_map: dict[str, str],
    raw_source: str,
    target_source: str,
) -> None:
    """Index normalized directory and `workflow.py` forms of `raw_source -> target_source`."""
    cleaned = raw_source.strip()
    if not cleaned or not target_source:
        return
    workflow_source_map[cleaned] = target_source
    stripped_path, _ = split_workflow_spec_class_suffix(cleaned)
    stripped = stripped_path.replace("\\", "/").rstrip("/")
    workflow_source_map[stripped] = target_source
    if stripped.endswith("/workflow.py"):
        workflow_source_map[stripped[: -len("/workflow.py")]] = target_source
    else:
        workflow_source_map[f"{stripped}/workflow.py"] = target_source


def rebase_workflow_archive_history(
    session_root: Path,
    *,
    workflow_source_map: dict[str, str],
    output_root: Path | None = None,
    relocated_copy: bool = False,
    name_changed: bool = False,
    prior_session_name: str | None = None,
) -> bool:
    """Rebase `runtime/workflow_archive/history.jsonl` and index archived workflow directory aliases."""
    history_path = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
    )
    if not history_path.is_file():
        return True
    try:
        raw_lines = history_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        logger.warning("Failed to read {} during relocation rebase: {}", history_path, error)
        return False
    effective_output_root = (output_root or session_root.parent).resolve()
    updated_lines: list[str] = []
    changed = False
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            updated_lines.append(stripped)
            continue
        if not isinstance(entry, dict):
            updated_lines.append(stripped)
            continue
        archived_raw = str(entry.get("archived_workflow_dir") or "").strip()
        rebased_archived = ""
        if archived_raw:
            rebased_archived = rebase_session_internal_path(archived_raw, session_root)
            if rebased_archived != archived_raw:
                entry["archived_workflow_dir"] = rebased_archived
                changed = True
        previous_spec = str(entry.get("previous_workflow_spec") or "").strip()
        if previous_spec:
            if rebased_archived and Path(rebased_archived).is_dir():
                register_workflow_source_alias(workflow_source_map, previous_spec, rebased_archived)
            previous_path_text, _ = split_workflow_spec_class_suffix(previous_spec)
            prev_expanded = safe_expanduser(previous_path_text)
            rebased_previous = (
                rebase_co_relocated_workspace_path_string(
                    previous_spec,
                    session_root=session_root,
                    output_root=effective_output_root,
                    name_changed=name_changed,
                    prior_session_name=prior_session_name,
                )
                if relocated_copy or prev_expanded is None or not prev_expanded.exists()
                else None
            )
            if rebased_previous is None:
                internal_prev = rebase_session_internal_path(previous_path_text, session_root)
                if internal_prev != previous_path_text:
                    _, prev_suffix = split_workflow_spec_class_suffix(previous_spec)
                    rebased_previous = f"{internal_prev}{prev_suffix}"
            if rebased_previous and rebased_previous != previous_spec:
                entry["previous_workflow_spec"] = rebased_previous
                changed = True
                if rebased_archived and Path(rebased_archived).is_dir():
                    register_workflow_source_alias(
                        workflow_source_map, rebased_previous, rebased_archived
                    )
        next_raw = str(entry.get("next_workflow_dir") or "").strip()
        if next_raw:
            next_path_text, _ = split_workflow_spec_class_suffix(next_raw)
            next_expanded = safe_expanduser(next_path_text)
            rebased_next = (
                rebase_co_relocated_workspace_path_string(
                    next_raw,
                    session_root=session_root,
                    output_root=effective_output_root,
                    name_changed=name_changed,
                    prior_session_name=prior_session_name,
                )
                if relocated_copy or next_expanded is None or not next_expanded.exists()
                else None
            )
            if rebased_next is None:
                rebased_next = rebase_session_internal_path(next_raw, session_root)
            if rebased_next != next_raw:
                entry["next_workflow_dir"] = rebased_next
                changed = True
        updated_lines.append(json.dumps(entry, ensure_ascii=False))
    if changed:
        try:
            write_private_text(
                history_path,
                "\n".join(updated_lines) + "\n",
                newline="\n",
            )
        except OSError as error:
            logger.warning("Failed to write rebased {}: {}", history_path, error)
            return False
    return True


def rebase_workflow_checkpoint_file(
    session_root: Path,
    *,
    output_root: Path,
    relocated_copy: bool,
    rebased_references: Sequence[object] | None = None,
    enclosing_parent: Path | None = None,
) -> bool:
    """Rebase session-internal and co-relocated session paths inside `runtime/workflow/checkpoint.json`."""
    checkpoint_path = (
        session_root
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not checkpoint_path.is_file():
        return True
    try:
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed to read {} during relocation rebase: {}", checkpoint_path, error)
        return False
    if not isinstance(payload, dict):
        return True
    changed = False

    def rebase_external_session_reference(raw_reference: str) -> str:
        cleaned = raw_reference.strip()
        if not cleaned:
            return raw_reference
        normalized = cleaned.replace("\\", "/").rstrip("/")
        leaf_name = normalized.rsplit("/", 1)[-1].strip()
        is_foreign_reference = is_foreign_os_path(cleaned)
        looks_like_path = is_foreign_reference or "/" in normalized
        if leaf_name and leaf_name not in {".", ".."}:
            expanded_ref = None if is_foreign_reference else safe_expanduser(cleaned)
            should_relocate = (
                relocated_copy
                or is_foreign_reference
                or expanded_ref is None
                or not expanded_ref.is_dir()
            )
            sibling = (output_root / leaf_name).resolve()
            if sibling != session_root and sibling.is_dir() and should_relocate:
                return str(sibling) if looks_like_path else leaf_name
            # Break import cycle with sessions.manager -> workflow_runner -> session_portability.
            from forersi.sessions.manager import resolve_session_storage

            with suppress(OSError, sqlite3.Error):
                bound_root = resolve_session_storage(leaf_name, output_root).resolve()
                bound_dir = (bound_root / leaf_name).resolve()
                if bound_dir != session_root and bound_dir.is_dir() and should_relocate:
                    return str(bound_dir)
        return raw_reference

    raw_target_session = payload.get("target_session")
    if isinstance(raw_target_session, str) and raw_target_session.strip():
        if enclosing_parent is not None and not rebased_references:
            rebased_target = str(enclosing_parent.resolve())
        else:
            rebased_target = rebase_external_session_reference(raw_target_session)
            if (
                rebased_target == raw_target_session
                and rebased_references
                and isinstance(rebased_references[0], dict)
            ):
                first_reference_dir = str(rebased_references[0].get("directory") or "").strip()
                expanded_target_session = safe_expanduser(raw_target_session)
                if (
                    first_reference_dir
                    and Path(first_reference_dir).is_dir()
                    and (
                        relocated_copy
                        or expanded_target_session is None
                        or not expanded_target_session.is_dir()
                    )
                ):
                    rebased_target = str(Path(first_reference_dir).resolve())
        if rebased_target != raw_target_session:
            payload["target_session"] = rebased_target
            changed = True

    raw_active_inner = payload.get("active_inner_session")
    if isinstance(raw_active_inner, str) and raw_active_inner.strip():
        rebased_active_inner = rebase_external_session_reference(raw_active_inner)
        if rebased_active_inner != raw_active_inner:
            payload["active_inner_session"] = rebased_active_inner
            changed = True

    raw_managed_inner = payload.get("managed_inner_sessions")
    if isinstance(raw_managed_inner, list):
        rebased_managed = [
            rebase_external_session_reference(item) if isinstance(item, str) else item
            for item in raw_managed_inner
        ]
        if rebased_managed != raw_managed_inner:
            payload["managed_inner_sessions"] = rebased_managed
            changed = True

    raw_candidate_inner = payload.get("candidate_inner_sessions")
    if isinstance(raw_candidate_inner, dict):
        rebased_candidate_map: dict[str, object] = {}
        for candidate_id, raw_list in raw_candidate_inner.items():
            if isinstance(raw_list, list):
                rebased_candidate_map[str(candidate_id)] = [
                    rebase_external_session_reference(item) if isinstance(item, str) else item
                    for item in raw_list
                ]
            else:
                rebased_candidate_map[str(candidate_id)] = raw_list
        if rebased_candidate_map != raw_candidate_inner:
            payload["candidate_inner_sessions"] = rebased_candidate_map
            changed = True

    def rebase_checkpoint_overlay_dir(raw_dir: str) -> str:
        rebased_ws = rebase_workspace_path_string(
            raw_dir,
            session_root,
            prefer_portable_baseline=relocated_copy,
        )
        if rebased_ws and rebased_ws != raw_dir:
            return rebased_ws
        return rebase_session_internal_path(raw_dir, session_root)

    raw_first_lap = payload.get("first_lap_hypothesis")
    if isinstance(raw_first_lap, dict):
        raw_switched = raw_first_lap.get("switched_workflow_dir")
        if isinstance(raw_switched, str) and raw_switched.strip():
            rebased_switched = rebase_checkpoint_overlay_dir(raw_switched)
            if rebased_switched != raw_switched:
                payload["first_lap_hypothesis"] = {
                    **raw_first_lap,
                    "switched_workflow_dir": rebased_switched,
                }
                changed = True

    raw_sleep_baselines = payload.get("last_review_sleep_baselines")
    if isinstance(raw_sleep_baselines, dict):
        rebased_sleep_baselines: dict[str, object] = {}
        for raw_session_key, raw_baseline in raw_sleep_baselines.items():
            if not isinstance(raw_session_key, str):
                continue
            rebased_key = rebase_external_session_reference(raw_session_key)
            entry_value: object = raw_baseline
            if isinstance(raw_baseline, dict):
                entry_copy = dict(raw_baseline)
                raw_overlay_dir = entry_copy.get("overlay_workflow_dir")
                if isinstance(raw_overlay_dir, str) and raw_overlay_dir.strip():
                    entry_copy["overlay_workflow_dir"] = rebase_checkpoint_overlay_dir(
                        raw_overlay_dir
                    )
                entry_value = entry_copy
            existing_entry = rebased_sleep_baselines.get(rebased_key)
            if (
                isinstance(existing_entry, dict)
                and isinstance(entry_value, dict)
                and isinstance(existing_entry.get("hardware_settled_items"), int)
                and isinstance(entry_value.get("hardware_settled_items"), int)
                and existing_entry["hardware_settled_items"]
                <= entry_value["hardware_settled_items"]
            ):
                continue
            rebased_sleep_baselines[rebased_key] = entry_value
        if rebased_sleep_baselines != raw_sleep_baselines:
            payload["last_review_sleep_baselines"] = rebased_sleep_baselines
            changed = True

    raw_retired = payload.get("retired_records")
    if isinstance(raw_retired, dict):
        rebased_retired: dict[str, list[str]] = {}
        retired_changed = False
        for member_name, raw_paths in raw_retired.items():
            if not isinstance(raw_paths, list):
                continue
            member_paths: list[str] = []
            for raw_item in raw_paths:
                if not isinstance(raw_item, str):
                    continue
                rebased_item = rebase_session_internal_path(raw_item, session_root)
                if rebased_item != raw_item:
                    retired_changed = True
                if rebased_item not in member_paths:
                    member_paths.append(rebased_item)
            rebased_retired[str(member_name)] = member_paths
        if retired_changed:
            payload["retired_records"] = rebased_retired
            changed = True

    raw_cycle = payload.get("pending_cycle_state")
    if isinstance(raw_cycle, dict):
        rebased_cycle = dict(raw_cycle)
        cycle_changed = False
        for report_path_key in ("draft_report_path", "review_path"):
            raw_report_path = rebased_cycle.get(report_path_key)
            if isinstance(raw_report_path, str) and raw_report_path.strip():
                rebased_report = rebase_session_internal_path(
                    raw_report_path,
                    session_root,
                    include_watchdog_reports=True,
                )
                if rebased_report != raw_report_path:
                    rebased_cycle[report_path_key] = rebased_report
                    cycle_changed = True
        if cycle_changed:
            payload["pending_cycle_state"] = rebased_cycle
            changed = True

    from forersi.workflow_runtimes.evaluation.readonly_integrity import (
        rebase_readonly_manifest_dict,
    )

    raw_det_sched = payload.get("deterministic_scheduler")
    if isinstance(raw_det_sched, dict):
        raw_nested_ro = raw_det_sched.get("readonly_manifest")
        if isinstance(raw_nested_ro, dict):
            rebased_nested_ro, nested_changed = rebase_readonly_manifest_dict(
                raw_nested_ro,
                session_root,
            )
            if nested_changed:
                payload["deterministic_scheduler"] = {
                    **raw_det_sched,
                    "readonly_manifest": rebased_nested_ro,
                }
                changed = True

    if relocated_copy:
        raw_interrupted = payload.get("interrupted_runs")
        if isinstance(raw_interrupted, dict):
            for run_entry in raw_interrupted.values():
                if isinstance(run_entry, dict):
                    if run_entry.get("pid") is not None:
                        run_entry["pid"] = None
                        changed = True
                    if run_entry.get("pid_created_at") is not None:
                        run_entry["pid_created_at"] = None
                        changed = True

    if changed:
        try:
            write_private_text(
                checkpoint_path,
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            )
        except OSError as error:
            logger.warning("Failed to write rebased checkpoint {}: {}", checkpoint_path, error)
            return False
    return True


def resolve_relocated_active_overlay_dir(
    raw_workflow_dir: str,
    *,
    session_root: Path,
    output_root: Path,
    fallback_workflow_name: str,
    prior_session_name: str | None = None,
) -> Path | None:
    """Resolve a relocated `.workflow-switch` `workflow_dir` via in-session/sibling workspaces or `portable_active_workflow`."""
    workspace_target = resolve_session_workspace_subpath(
        raw_workflow_dir,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
        require_own_session=False,
    )
    if workspace_target is not None:
        resolved_workspace = resolve_local_workflow_spec_dir(str(workspace_target))
        if resolved_workspace is not None:
            return resolved_workspace
    portable_active = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    )
    if (portable_active / "workflow.py").is_file():
        return portable_active.resolve()
    rebased = rebase_workflow_spec(
        raw_workflow_dir,
        fallback_workflow_name=fallback_workflow_name,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
    )
    return resolve_local_workflow_spec_dir(rebased)


def rebase_subworkflow_records(
    session_root: Path,
    *,
    output_root: Path | None = None,
    cache_dir: Path,
    force: bool = False,
    prior_parent_name: str | None = None,
) -> bool:
    """Rebase `<session>/runtime/subworkflows.json` and nested `<session>/subworkflows/*` directories."""
    effective_output_root = (output_root or session_root.parent).resolve()
    subworkflows_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    subworkflows_record = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SUBWORKFLOWS_RECORD_NAME
    )
    all_ok = True
    if subworkflows_record.is_file():
        try:
            payload = json.loads(subworkflows_record.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.warning(
                "Failed to read {} during relocation rebase: {}",
                subworkflows_record,
                error,
            )
            payload = None
            all_ok = False
        if isinstance(payload, dict) and isinstance(payload.get("subworkflows"), list):
            changed = False
            for entry in payload["subworkflows"]:
                if not isinstance(entry, dict):
                    continue
                sub_name = str(entry.get("name") or "").strip()
                raw_directory = str(entry.get("directory") or "").strip()
                if not sub_name:
                    continue
                local_subworkflow = (subworkflows_root / sub_name).resolve()
                normalized_raw = raw_directory.replace("\\", "/").rstrip("/")
                is_relocated_subworkflow_path = normalized_raw.endswith(
                    f"/{WorkflowConfig.SUBWORKFLOWS_DIR_NAME}/{sub_name}"
                )
                expanded_raw_dir = safe_expanduser(raw_directory) if raw_directory else None
                should_rebase_entry = (
                    not raw_directory
                    or local_subworkflow.is_dir()
                    or is_relocated_subworkflow_path
                    or expanded_raw_dir is None
                    or not expanded_raw_dir.is_dir()
                )
                if should_rebase_entry and raw_directory != str(local_subworkflow):
                    entry["directory"] = str(local_subworkflow)
                    changed = True
            if changed:
                try:
                    write_private_text(
                        subworkflows_record,
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    )
                except OSError as error:
                    logger.warning(
                        "Failed to write rebased subworkflows record {}: {}",
                        subworkflows_record,
                        error,
                    )
                    all_ok = False
    if subworkflows_root.is_dir():
        try:
            child_directories = sorted(subworkflows_root.iterdir())
        except OSError as error:
            logger.warning("Failed to list subworkflows under {}: {}", subworkflows_root, error)
            return False
        for child_directory in child_directories:
            if child_directory.is_dir():
                if (
                    prior_parent_name
                    and prior_parent_name != session_root.name
                    and not retarget_copied_parent_subworkflow_reference(
                        child_directory,
                        prior_parent_name=prior_parent_name,
                        new_parent_root=session_root,
                    )
                ):
                    all_ok = False
                if (
                    _rebase_relocated_session_directory(
                        child_directory,
                        output_dir=effective_output_root,
                        cache_dir=cache_dir,
                        force=force,
                    )
                    == "failed"
                ):
                    all_ok = False
    return all_ok


def retarget_copied_parent_subworkflow_reference(
    child_directory: Path,
    *,
    prior_parent_name: str,
    new_parent_root: Path,
) -> bool:
    """Rebind self-parent `references` and `target_session` when an enclosing parent session is copied under a new name."""
    all_ok = True
    record_file = (
        child_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    record, record_read_ok = _read_optional_json_dict(
        record_file, label="subworkflow workflow record"
    )
    if not record_read_ok:
        all_ok = False
    raw_refs = record.get("references") if record is not None else None
    if record is not None and isinstance(raw_refs, list):
        ref_changed = False
        for entry in raw_refs:
            if not isinstance(entry, dict):
                continue
            ref_name = str(entry.get("name") or "").strip()
            raw_dir = str(entry.get("directory") or "").strip()
            leaf = raw_dir.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            if ref_name == prior_parent_name or leaf == prior_parent_name:
                entry["name"] = new_parent_root.name
                entry["directory"] = str(new_parent_root.resolve())
                ref_changed = True
        if ref_changed:
            try:
                write_private_text(
                    record_file,
                    json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                )
            except OSError as error:
                logger.warning("Failed to retarget parent reference in {}: {}", record_file, error)
                all_ok = False
    checkpoint_file = (
        child_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    checkpoint, checkpoint_read_ok = _read_optional_json_dict(
        checkpoint_file, label="subworkflow checkpoint"
    )
    if not checkpoint_read_ok:
        all_ok = False
    if checkpoint is not None:
        raw_target = str(checkpoint.get("target_session") or "").strip()
        target_leaf = raw_target.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if target_leaf == prior_parent_name:
            checkpoint["target_session"] = str(new_parent_root.resolve())
            try:
                write_private_text(
                    checkpoint_file,
                    json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
                )
            except OSError as error:
                logger.warning(
                    "Failed to retarget checkpoint target_session in {}: {}",
                    checkpoint_file,
                    error,
                )
                all_ok = False
    return all_ok


def rebase_lineage_workspaces(
    session_root: Path,
    *,
    prefer_portable_baseline: bool = False,
    workflow_source_map: Mapping[str, str] | None = None,
    output_root: Path | None = None,
    prior_session_name: str | None = None,
) -> bool:
    """Rewrite relocated `code_workspace_path` and `workflow_source` entries inside `lineage.sqlite3`."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return True
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            has_workflow_source = "workflow_source" in columns
            rows = connection.execute(
                "SELECT exploration_id, code_workspace_path"
                + (", workflow_source" if has_workflow_source else ", NULL")
                + " FROM explorations"
            ).fetchall()
            workspace_updates: list[tuple[str, str]] = []
            source_updates: list[tuple[str, str]] = []
            for exploration_id, raw_workspace, raw_source in rows:
                if raw_workspace:
                    rebased = rebase_workspace_path_string(
                        str(raw_workspace),
                        session_root,
                        exploration_id=str(exploration_id),
                        prefer_portable_baseline=prefer_portable_baseline,
                    )
                    if rebased and rebased != raw_workspace:
                        workspace_updates.append((rebased, str(exploration_id)))
                if has_workflow_source and isinstance(raw_source, str) and raw_source.strip():
                    rebased_source = rebase_node_workflow_source(
                        raw_source,
                        session_root=session_root,
                        prefer_portable=prefer_portable_baseline,
                        workflow_source_map=workflow_source_map or {},
                        output_root=output_root or session_root.parent,
                        prior_session_name=prior_session_name,
                    )
                    if rebased_source != raw_source:
                        source_updates.append((rebased_source, str(exploration_id)))
            if workspace_updates or source_updates:
                with connection:
                    if workspace_updates:
                        connection.executemany(
                            "UPDATE explorations SET code_workspace_path = ? WHERE exploration_id = ?",
                            workspace_updates,
                        )
                    if source_updates:
                        connection.executemany(
                            "UPDATE explorations SET workflow_source = ? WHERE exploration_id = ?",
                            source_updates,
                        )
                updated_ids = [
                    *(eid for _, eid in workspace_updates),
                    *(eid for _, eid in source_updates),
                ]
                sync_rebased_exploration_files(session_root, connection, updated_ids)
        return True
    except (sqlite3.Error, OSError) as error:
        logger.warning(
            "Failed to rebase SQLite lineage workspaces for {}: {}", database_path, error
        )
        return False


def rebase_node_workflow_source(
    raw_source: str,
    *,
    session_root: Path,
    prefer_portable: bool,
    workflow_source_map: Mapping[str, str],
    output_root: Path,
    prior_session_name: str | None = None,
) -> str:
    """Rebase a node's pinned `ExplorationItem.workflow_source` onto portable or archived workflow dirs."""
    cleaned = raw_source.strip()
    if not cleaned:
        return raw_source
    source_path_text, _ = split_workflow_spec_class_suffix(cleaned)
    rebased_internal = rebase_session_internal_path(source_path_text, session_root)
    if rebased_internal != source_path_text:
        return rebased_internal
    if not looks_like_workflow_path_spec(source_path_text):
        return raw_source
    local_dir = resolve_local_workflow_spec_dir(source_path_text)
    if local_dir is not None and not prefer_portable and is_inside(local_dir, session_root):
        return str(local_dir)
    expanded_source = safe_expanduser(source_path_text)
    if prefer_portable and (expanded_source is None or not is_inside(expanded_source, session_root)):
        in_session_target = resolve_session_workspace_subpath(
            source_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=True,
        )
        if (
            in_session_target is not None
            and (resolved_in_session := resolve_local_workflow_spec_dir(str(in_session_target)))
            is not None
        ):
            return str(resolved_in_session)
    normalized_key = source_path_text.replace("\\", "/").rstrip("/")
    if prefer_portable or local_dir is None:
        mapped = workflow_source_map.get(cleaned) or workflow_source_map.get(normalized_key)
        if mapped:
            return mapped
        archived = resolve_archived_workflow_source(session_root, source_path_text)
        if archived is not None:
            return str(archived)
    if local_dir is None:
        workspace_target = resolve_session_workspace_subpath(
            source_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=False,
        )
        if (
            workspace_target is not None
            and (resolved_workspace := resolve_local_workflow_spec_dir(str(workspace_target)))
            is not None
        ):
            return str(resolved_workspace)
    return raw_source


def reconcile_relocated_harness_storage(session_root: Path) -> bool:
    """Delegate relocated conversation/thread reconciliation to each installed `AgentRuntime`."""
    harnesses_root = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return True
    all_ok = True
    for harness_key, storage_subdir in HARNESS_STORAGE_DIRS.items():
        if (harnesses_root / storage_subdir).is_dir():
            try:
                if (
                    get_agent_runtime_class(harness_key).reconcile_relocated_storage(session_root)
                    is False
                ):
                    all_ok = False
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                logger.warning(
                    "Failed to reconcile relocated {} storage for {}: {}",
                    harness_key,
                    session_root,
                    error,
                )
                all_ok = False
    return all_ok
