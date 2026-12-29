# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-machine session directory relocation orchestrator, subworkflow recursion, and SQLite/harness rebasing.

Owns the transactional relocation pipeline (`rebase_relocated_session_directory`), deferred atomic
`runtime/workflow.json` + `.host-location.json` commit with fail-closed retry preservation,
symlink-safe `<session>/subworkflows/*` recursion, `explorations/lineage.sqlite3` workspace/source
rebasing, Git worktree repair dispatch, and native harness storage reconciliation.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal

from loguru import logger

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import WorkflowConfig
from forersi.sessions.git_repair import repair_relocated_git_workspaces
from forersi.sessions.location import (
    HOST_LOCATION_MARKER_NAME,
    PORTABLE_BASELINE_WORKSPACE_NAME,
    current_host_name,
    detect_unmarked_session_relocation,
    is_directory_usable_for_cache,
    is_inside,
    rebase_workspace_path_string,
)
from forersi.sessions.portability.records import (
    clean_relocated_transient_markers,
    is_safe_single_segment,
    read_optional_json_dict,
    rebase_parent_outer_session_pointer,
    rebase_workflow_checkpoint_file,
    rebase_workflow_record_fields,
    retarget_copied_parent_subworkflow_reference,
    write_rebased_json_dict,
)
from forersi.sessions.portability.workflow_overlays import (
    rebase_active_workflow_record,
    rebase_node_workflow_source,
    rebase_workflow_archive_history,
    register_workflow_source_alias,
)
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool import sync_rebased_exploration_files
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir

__all__ = ["rebase_relocated_session_directory"]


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
                --> rebase `workflow_archive/history.jsonl`, `active_workflow.json`, `parent_outer_session.json`, `checkpoint.json`, `subworkflows.json`, and `lineage.sqlite3`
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
    parsed_marker, marker_read_ok = read_optional_json_dict(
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
        parent_record, parent_read_ok = read_optional_json_dict(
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
    except OSError as error:
        logger.warning("Failed to stat {} during session relocation: {}", record_file, error)
        return "failed"
    record, record_read_ok = read_optional_json_dict(record_file, label="session workflow record")
    if not record_read_ok or record is None:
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
    rebased_record = rebase_workflow_record_fields(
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
    workflow_source_map: dict[str, str] = {}
    if rebased_record.workflow_source_alias is not None:
        register_workflow_source_alias(workflow_source_map, *rebased_record.workflow_source_alias)

    if (
        relocated_copy
        and not rebased_record.is_ssh_mirror
        and not clean_relocated_transient_markers(runtime_directory)
    ):
        rebase_ok = False

    if not rebased_record.is_ssh_mirror:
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
            fallback_workflow_name=rebased_record.workflow_name,
            prefer_portable_overlay=relocated_copy,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        ):
            rebase_ok = False

    raw_references = record.get("references")
    rebased_references = raw_references if isinstance(raw_references, list) else None
    if not rebase_parent_outer_session_pointer(session_root, output_root=output_root):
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
    if not _rebase_subworkflow_records(
        session_root,
        output_root=output_root,
        cache_dir=rebased_record.effective_cache,
        force=force or relocated_copy,
        prior_parent_name=prior_session_name if name_changed else None,
    ):
        rebase_ok = False
    if not _rebase_lineage_workspaces(
        session_root,
        prefer_portable_baseline=relocated_copy,
        workflow_source_map=workflow_source_map,
        output_root=output_root,
        prior_session_name=prior_session_name,
    ):
        rebase_ok = False

    if not rebased_record.is_ssh_mirror:
        if not repair_relocated_git_workspaces(
            session_root,
            cache_dir=rebased_record.effective_cache,
            isolate_external_worktrees=(
                force or name_changed or (relocated_copy and has_portable_baseline)
            ),
        ):
            rebase_ok = False
        if not _reconcile_relocated_harness_storage(session_root):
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
    if rebased_record.record_changed:
        if not write_rebased_json_dict(record_file, record, label="session workflow record"):
            _preserve_pending_relocation_marker()
            return "failed"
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


def _rebase_subworkflow_records(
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
    payload, read_ok = read_optional_json_dict(
        subworkflows_record,
        label="subworkflows record",
        reject_non_dict=False,
    )
    if not read_ok:
        all_ok = False
    raw_subworkflows = payload.get("subworkflows") if payload is not None else None
    if payload is not None and isinstance(raw_subworkflows, list):
        changed = False
        for entry in raw_subworkflows:
            if not isinstance(entry, dict):
                continue
            sub_name = str(entry.get("name") or "").strip()
            raw_directory = str(entry.get("directory") or "").strip()
            if not is_safe_single_segment(sub_name):
                continue
            candidate_subworkflow = subworkflows_root / sub_name
            if candidate_subworkflow.is_symlink():
                continue
            local_subworkflow = candidate_subworkflow.resolve()
            if not is_inside(local_subworkflow, subworkflows_root):
                continue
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
        if changed and not write_rebased_json_dict(
            subworkflows_record, payload, label="subworkflows record"
        ):
            all_ok = False

    if subworkflows_root.is_dir():
        try:
            child_directories = sorted(subworkflows_root.iterdir())
        except OSError as error:
            logger.warning("Failed to list subworkflows under {}: {}", subworkflows_root, error)
            return False
        for child_directory in child_directories:
            if not child_directory.is_dir() or child_directory.is_symlink():
                continue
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


def _rebase_lineage_workspaces(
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


def _reconcile_relocated_harness_storage(session_root: Path) -> bool:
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
