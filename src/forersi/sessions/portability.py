# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-machine session directory relocation and strict write-checked rebasing (#52)."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import Config, WorkflowConfig, user_state_dir
from forersi.sessions.git_repair import repair_relocated_git_workspaces
from forersi.sessions.location import (
    HOST_LOCATION_MARKER_NAME,
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    PORTABLE_BASELINE_WORKSPACE_NAME,
    PORTABLE_TASK_FILENAME,
    SESSION_CWDS_DIR_NAME,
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
    resolve_enclosing_git_root,
    resolve_local_workflow_spec_dir,
    resolve_session_agent_working_directory,
    resolve_session_workspace_subpath,
    split_workflow_spec_class_suffix,
)
from forersi.utils.paths import read_json_object, safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool import sync_rebased_exploration_files
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "ResolvedSessionTarget",
    "inspect_cli_session_target",
    "materialize_cli_session_target",
    "rebase_relocated_session_directory",
    "resolve_cli_session_target",
]

_TRANSIENT_RELOCATED_RUNTIME_NAMES = frozenset(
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
    """Inspect `--session` or `--reference` (`name | dir_path`) without rebasing or mutating SQLite."""
    from forersi.sessions.manager import read_session_bindings

    resolved_output = safe_expanduser(output_dir).resolve()
    active_bindings = read_session_bindings() if bindings is None else bindings
    if raw_session is None:
        return _inspect_named_session_target(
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
    if "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."} or expanded.is_absolute():
        return _inspect_explicit_session_directory(
            raw_session,
            cleaned=cleaned,
            expanded=expanded,
            active_bindings=active_bindings,
            allow_new_directory=allow_new_directory,
            bind_storage=bind_storage,
        )
    return _inspect_named_session_target(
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
    from forersi.sessions.manager import bind_session_storage, unbind_session_storage

    if target.bind_storage and target.stale_bound_output is not None:
        unbind_session_storage(target.session_name, target.stale_bound_output)
    if target.saved_record_exists and target.rebase_on_materialize:
        rebase_relocated_session_directory(
            target.session_directory, output_dir=target.output_dir, cache_dir=cache_dir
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
    """Resolve `--session` or `--reference` (`name | dir_path`) on disk."""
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

    Returns `True` when the session was rebased and `.host-location.json` stamped cleanly, or
    `False` on no-op or write/repair failure. Never stamps `.host-location.json` when any write,
    SQLite update, subworkflow rebase, or Git repair fails (#52).
    """
    rebased, succeeded = _rebase_relocated_session_directory_status(
        session_directory, output_dir=output_dir, cache_dir=cache_dir, force=force
    )
    return rebased and succeeded


def _rebase_relocated_session_directory_status(
    session_directory: Path,
    *,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> tuple[bool, bool]:
    """Internal helper returning `(rebased, succeeded)` so callers distinguish no-op from error (#52)."""
    if not session_directory.is_dir():
        return False, True
    session_root = session_directory.resolve()
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    record_file = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
    if not record_file.is_file():
        return False, True

    from forersi.sessions.location import live_foreign_host_heartbeat

    if not force and (foreign := live_foreign_host_heartbeat(session_root)) is not None:
        raise RuntimeError(
            f"Session {session_root.name!r} is actively running on host {foreign[0]!r} "
            f"(pid={foreign[1]}); stop it there before rebasing or resuming from "
            f"{current_host_name()!r}."
        )

    marker_file = runtime_dir / HOST_LOCATION_MARKER_NAME
    host_id = f"{current_host_name()}:{session_root}"
    prior_marker: str | None = None
    if (parsed_marker := read_json_object(marker_file)) is not None and isinstance(
        parsed_marker.get("host_location"), str
    ):
        prior_marker = parsed_marker["host_location"]
        if not force and prior_marker == host_id:
            return False, True

    enclosing_parent = resolve_enclosing_parent_session_dir(session_root)
    enclosing_copied = False
    all_ok = True
    if enclosing_parent is not None:
        parent_rec = read_json_object(
            enclosing_parent / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        prior_parent = str(parent_rec.get("session_name") or "").strip() if parent_rec else ""
        if prior_parent and prior_parent != enclosing_parent.name:
            all_ok &= _retarget_copied_parent_subworkflow_reference(
                session_root, prior_parent_name=prior_parent, new_parent_root=enclosing_parent
            )
            enclosing_copied = True

    output_root = (
        enclosing_parent.parent.resolve()
        if enclosing_parent is not None
        and (output_dir is None or output_dir.resolve() == session_root.parent)
        else (output_dir or session_root.parent).resolve()
    )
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
        orig_stat = record_file.stat()
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed reading {}: {}", record_file, error)
        return False, False
    if not isinstance(record, dict):
        return False, False

    prior_name = str(record.get("session_name") or "").strip() or None
    name_changed = prior_name != session_root.name
    copied_from_existing = _is_same_machine_copied_session(prior_marker, record, session_root)
    relocated = (
        force
        or name_changed
        or enclosing_copied
        or copied_from_existing
        or (
            prior_marker != host_id
            if prior_marker is not None
            else detect_unmarked_session_relocation(session_root, record)
        )
    )
    rec_changed, eff_cache, eff_wd, wf_name, wf_source_map, is_ssh = _rebase_workflow_record_fields(
        record,
        session_root=session_root,
        output_root=output_root,
        fallback_cache=fallback_cache,
        original_mtime_ns=orig_stat.st_mtime_ns,
        force=force,
        name_changed=name_changed,
        relocated_copy=relocated,
        copied_from_existing=copied_from_existing,
        prior_session_name=prior_name,
    )
    if rec_changed:
        if _write_json_checked(record_file, record):
            with suppress(OSError):
                os.utime(record_file, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
        else:
            all_ok = False

    if relocated and not is_ssh:
        _clean_relocated_transient_markers(runtime_dir)

    if not is_ssh:
        all_ok &= _rebase_workflow_archive_history(
            session_root,
            output_root=output_root,
            workflow_source_map=wf_source_map,
            relocated_copy=relocated,
            name_changed=name_changed,
            prior_session_name=prior_name,
        )
        all_ok &= _rebase_active_workflow_record(
            session_root,
            output_root=output_root,
            fallback_workflow_name=wf_name,
            prefer_portable_overlay=relocated,
            name_changed=name_changed,
            workflow_source_map=wf_source_map,
            prior_session_name=prior_name,
        )

    if not is_ssh:
        all_ok &= _rebase_parent_outer_session_pointer(
            session_root,
            output_root=output_root,
            prefer_sibling=relocated,
        )
    rebased_refs = record.get("references") if isinstance(record.get("references"), list) else None
    all_ok &= _rebase_workflow_checkpoint_file(
        session_root,
        output_root=output_root,
        relocated_copy=relocated,
        rebased_references=rebased_refs,
        enclosing_parent=enclosing_parent,
        is_ssh=is_ssh,
        name_changed=name_changed,
        prior_session_name=prior_name,
        workflow_source_map=wf_source_map,
        working_directory=eff_wd,
    )
    all_ok &= _rebase_subworkflow_records(
        session_root,
        output_root=output_root,
        cache_dir=eff_cache,
        force=force or relocated,
        prior_parent_name=prior_name if name_changed else None,
    )
    all_ok &= _rebase_lineage_workspaces(
        session_root,
        prefer_portable_baseline=relocated,
        workflow_source_map=wf_source_map,
        output_root=output_root,
        prior_session_name=prior_name,
    )
    if not is_ssh:
        has_portable_base = (
            session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
        ).is_dir()
        all_ok &= repair_relocated_git_workspaces(
            session_root,
            cache_dir=eff_cache,
            isolate_external_worktrees=(
                force or name_changed or copied_from_existing or (relocated and has_portable_base)
            ),
        )
        all_ok &= _reconcile_relocated_harness_storage(session_root)

    if not all_ok:
        logger.warning(
            "Skipping {} stamp for {} because rebase hit write/repair errors.",
            HOST_LOCATION_MARKER_NAME,
            session_root,
        )
        return False, False
    stamped = _write_json_checked(marker_file, {"host_location": host_id}, compact=True)
    return stamped, stamped


# ------------------------------------------------------------------
# CLI target inspection helpers
# ------------------------------------------------------------------


def _inspect_explicit_session_directory(
    raw_session: str,
    *,
    cleaned: str,
    expanded: Path,
    active_bindings: Mapping[str, Path],
    allow_new_directory: bool,
    bind_storage: bool,
) -> ResolvedSessionTarget:
    if expanded.is_symlink():
        raise ValueError(f"Session path cannot be a symbolic link: {expanded}")
    if expanded.exists() and not expanded.is_dir():
        raise ValueError(f"Session path is not a directory: {expanded}")
    resolved_dir = expanded.resolve()
    leaf = resolved_dir.name
    if not leaf or Path(leaf).name != leaf:
        raise ValueError(f"Invalid session directory path: {raw_session!r}")
    if bind_storage and not is_valid_terminal_session_name(leaf):
        raise ValueError(
            f"Directory name {leaf!r} is not a valid ForeRSI session name "
            "(use 1-64 ASCII letters, numbers, '.', '_', or '-', excluding 'help'; "
            f"rename {resolved_dir} first)."
        )
    parent_dir = resolved_dir.parent.resolve()
    rec_file = resolved_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    if (
        not rec_file.is_file()
        and resolved_dir.exists()
        and (not allow_new_directory or cleaned in {".", ".."} or any(resolved_dir.iterdir()))
    ):
        raise ValueError(
            f"Directory {resolved_dir} is not a ForeRSI session "
            f"(missing runtime/{WorkflowConfig.SESSION_RECORD_NAME})."
        )
    stale_bound: Path | None = None
    bound_out = active_bindings.get(leaf)
    if bound_out is not None and bound_out.resolve() != parent_dir:
        bound_rec = (
            bound_out.resolve()
            / leaf
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if bound_rec.is_file():
            if bind_storage:
                raise ValueError(
                    f"Session {leaf!r} already exists at {bound_out.resolve() / leaf}; "
                    f"rename {resolved_dir} or delete the existing session first."
                )
        else:
            stale_bound = bound_out
    return ResolvedSessionTarget(
        session_name=leaf,
        output_dir=parent_dir,
        session_directory=resolved_dir,
        saved_record_exists=rec_file.is_file(),
        bind_storage=bind_storage,
        explicit_directory=True,
        rebase_on_materialize=rec_file.is_file(),
        stale_bound_output=stale_bound,
    )


def _inspect_named_session_target(
    session_name: str,
    *,
    resolved_output: Path,
    active_bindings: Mapping[str, Path],
    explicit_output_dir: bool,
    bind_storage: bool,
    allow_cwd_lookup: bool,
    allow_bound_fallback: bool = False,
) -> ResolvedSessionTarget:
    if bind_storage and not is_valid_terminal_session_name(session_name):
        raise ValueError(
            f"Session name {session_name!r} may only contain ASCII letters, numbers, '.', '_', "
            "and '-' (1-64 characters, excluding 'help')."
        )
    stale_bound: Path | None = None
    live_bound: ResolvedSessionTarget | None = None
    if (bound_out := active_bindings.get(session_name)) is not None:
        resolved_bound = bound_out.resolve()
        bound_dir = (resolved_bound / session_name).resolve()
        if (
            bound_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            if not explicit_output_dir or resolved_bound == resolved_output:
                return ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
            if bind_storage:
                raise ValueError(
                    f"Session {session_name!r} is already bound to {bound_dir}; "
                    "omit --output-dir to open that session, choose a new --session name, "
                    "or delete the existing session first."
                )
            if allow_bound_fallback:
                live_bound = ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
        else:
            stale_bound = bound_out

    out_cand = (resolved_output / session_name).resolve()
    if (out_cand / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME).is_file():
        return ResolvedSessionTarget(
            session_name=session_name,
            output_dir=resolved_output,
            session_directory=out_cand,
            saved_record_exists=True,
            bind_storage=bind_storage,
            rebase_on_materialize=True,
            stale_bound_output=stale_bound,
        )
    if live_bound is not None:
        return live_bound
    if allow_cwd_lookup and not explicit_output_dir:
        cwd_cand = (Path.cwd() / session_name).resolve()
        if (
            cwd_cand / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            return ResolvedSessionTarget(
                session_name=session_name,
                output_dir=cwd_cand.parent.resolve(),
                session_directory=cwd_cand,
                saved_record_exists=True,
                bind_storage=bind_storage,
                rebase_on_materialize=True,
                stale_bound_output=stale_bound,
            )
    return ResolvedSessionTarget(
        session_name=session_name,
        output_dir=resolved_output,
        session_directory=out_cand,
        saved_record_exists=False,
        bind_storage=bind_storage,
        stale_bound_output=stale_bound,
    )


# ------------------------------------------------------------------
# Stage helpers: checked JSON writes and per-artifact rebasers
# ------------------------------------------------------------------


def _write_json_checked(path: Path, payload: object, *, compact: bool = False) -> bool:
    try:
        text = (
            json.dumps(payload, ensure_ascii=False)
            if compact
            else json.dumps(payload, indent=2, ensure_ascii=False)
        )
        write_private_text(path, text + "\n")
        return True
    except OSError as error:
        logger.warning("Failed writing {}: {}", path, error)
        return False


def _is_same_machine_copied_session(
    prior_marker: str | None,
    record: Mapping[str, object],
    session_root: Path,
) -> bool:
    """Return True when the original session directory still exists at a different path on this host."""
    if prior_marker:
        prefix = f"{current_host_name()}:"
        if prior_marker.startswith(prefix):
            raw_prior = prior_marker.removeprefix(prefix).strip()
            if raw_prior and not is_foreign_os_path(raw_prior):
                with suppress(OSError):
                    prior_path = safe_expanduser(raw_prior).resolve()
                    if prior_path.is_dir() and prior_path != session_root:
                        return True

    candidate_uuid: str | None = None
    if isinstance(raw_u := record.get("session_uuid"), str) and raw_u.strip():
        candidate_uuid = raw_u.strip()
    elif isinstance(raw_cwd := record.get("agent_working_directory"), str) and raw_cwd.strip():
        norm = raw_cwd.strip().replace("\\", "/").rstrip("/")
        marker = f"/{SESSION_CWDS_DIR_NAME}/"
        if marker in norm:
            candidate_uuid = norm.rsplit(marker, 1)[-1].strip() or None
    if candidate_uuid and "/" not in candidate_uuid and "\\" not in candidate_uuid:
        owner_file = (
            user_state_dir() / SESSION_CWDS_DIR_NAME / candidate_uuid / ".owner.json"
        ).resolve()
        owner_payload = read_json_object(owner_file)
        raw_owner = owner_payload.get("session_dir") if isinstance(owner_payload, dict) else None
        if isinstance(raw_owner, str) and raw_owner.strip() and not is_foreign_os_path(raw_owner):
            with suppress(OSError):
                owner_path = safe_expanduser(raw_owner.strip()).resolve()
                if owner_path.is_dir() and owner_path != session_root:
                    return True
    return False


def _rebase_workflow_record_fields(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    fallback_cache: Path,
    original_mtime_ns: int,
    force: bool,
    name_changed: bool,
    relocated_copy: bool,
    copied_from_existing: bool,
    prior_session_name: str | None,
) -> tuple[bool, Path, Path, str, dict[str, str], bool]:
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    changed = False
    if name_changed:
        record["session_name"] = session_root.name
        changed = True
    is_ssh = bool(isinstance(record.get("remote_ssh_target"), str) and record["remote_ssh_target"])
    proc_keys = (
        "pid",
        "process_created_at",
        "standby_pid",
        "standby_created_at",
        "python_executable",
    )
    if is_ssh or relocated_copy:
        if (
            relocated_copy
            and not is_ssh
            and str(record.get("state") or "") == WorkflowState.RUNNING.value
        ):
            record["state"] = WorkflowState.STOPPED.value
            record.setdefault("paused_at", original_mtime_ns / 1_000_000_000.0)
            changed = True
        for k in proc_keys:
            if k in record:
                record.pop(k, None)
                changed = True
    elif "standby_pid" in record or "standby_created_at" in record:
        spid, screated = record.get("standby_pid"), record.get("standby_created_at")
        live = (
            WorkflowRunner.has_valid_process_identity(spid, screated)
            and isinstance(spid, int)
            and isinstance(screated, (int, float))
            and WorkflowRunner.matching_workflow_process(spid, float(screated)) is not None
        )
        if not live:
            record.pop("standby_pid", None)
            record.pop("standby_created_at", None)
            changed = True

    if isinstance(wd := record.get("working_directory"), str) and wd:
        rebased_wd = rebase_session_internal_path(wd, session_root)
        next_wd = (
            str(Path(rebased_wd).resolve())
            if rebased_wd != wd and Path(rebased_wd).is_dir()
            else (str(Path.cwd().resolve()) if not Path(wd).is_dir() or rebased_wd != wd else wd)
        )
        if next_wd != wd:
            record["working_directory"] = next_wd
            changed = True

    eff_wd_str = record.get("working_directory")
    eff_wd = (
        safe_expanduser(eff_wd_str).resolve()
        if isinstance(eff_wd_str, str)
        and eff_wd_str.strip()
        and safe_expanduser(eff_wd_str).is_dir()
        else Path.cwd().resolve()
    )

    if not is_ssh and any(
        k in record
        for k in ("agent_working_directory", "session_uuid", "binds_launch_repository_cwd")
    ):
        suuid, acwd, scope = resolve_session_agent_working_directory(
            session_root,
            binds_launch_repository_cwd=bool(record.get("binds_launch_repository_cwd")),
            launch_working_directory=eff_wd,
            record=record,
            allocate_fresh_uuid=(force or name_changed or copied_from_existing),
        )
        for k, v in (
            ("session_uuid", suuid),
            ("agent_working_directory", str(acwd)),
            ("context_scope_root", str(scope)),
        ):
            if record.get(k) != v:
                record[k] = v
                changed = True

    eff_cache = fallback_cache
    if isinstance(saved_cache := record.get("cache_dir"), str) and saved_cache:
        if not force and not relocated_copy and is_directory_usable_for_cache(saved_cache):
            eff_cache = safe_expanduser(saved_cache).resolve()
        elif str(fallback_cache) != saved_cache:
            record["cache_dir"] = str(fallback_cache)
            changed = True

    if isinstance(saved_task := record.get("task"), str) and saved_task:
        rebased_int = rebase_session_internal_path(saved_task, session_root)
        if rebased_int != saved_task and Path(rebased_int).is_file():
            if str(Path(rebased_int).resolve()) != saved_task:
                record["task"] = str(Path(rebased_int).resolve())
                changed = True
        elif (
            not safe_expanduser(saved_task).is_file()
            or (relocated_copy and not is_inside(safe_expanduser(saved_task), session_root))
        ) and (
            (
                rtask := rebase_task_file_path(
                    saved_task, session_root=session_root, prefer_portable=relocated_copy
                )
            )
            is not None
            and str(rtask) != saved_task
        ):
            record["task"] = str(rtask)
            changed = True

    wf_name = WorkflowRunner.infer_saved_workflow_name(session_root, record)
    wf_source_map: dict[str, str] = {}
    rebased_spec_dir: Path | None = None
    if not is_ssh:
        saved_spec = str(record.get("workflow_spec") or wf_name)
        rebased_spec = rebase_workflow_spec(
            saved_spec,
            fallback_workflow_name=wf_name,
            session_root=session_root,
            output_root=output_root,
            prefer_portable=relocated_copy,
            prior_session_name=prior_session_name,
            allow_co_relocated_sibling=not name_changed,
        )
        rebased_spec_dir = resolve_local_workflow_spec_dir(rebased_spec)
        target_str = str(rebased_spec_dir) if rebased_spec_dir is not None else rebased_spec
        if saved_spec and target_str and saved_spec != target_str:
            _register_workflow_source_alias(wf_source_map, saved_spec, target_str)
        if rebased_spec != saved_spec:
            record["workflow_spec"] = rebased_spec
            changed = True

    if not is_ssh and _rebase_workflow_record_knowledge_dirs(
        record,
        session_root=session_root,
        output_root=output_root,
        eff_wd=eff_wd,
        rebased_spec_dir=rebased_spec_dir,
        relocated_copy=relocated_copy,
        name_changed=name_changed,
        prior_session_name=prior_session_name,
    ):
        changed = True

    if not is_ssh and _rebase_workflow_record_references(
        record, session_root=session_root, output_root=output_root, relocated_copy=relocated_copy
    ):
        changed = True
    return changed, eff_cache, eff_wd, wf_name, wf_source_map, is_ssh


def _rebase_workflow_record_knowledge_dirs(
    record: dict[str, object],
    *,
    session_root: Path,
    output_root: Path,
    eff_wd: Path,
    rebased_spec_dir: Path | None,
    relocated_copy: bool,
    name_changed: bool,
    prior_session_name: str | None,
) -> bool:
    raw_kb_dirs = record.get("knowledge_dirs")
    if not isinstance(raw_kb_dirs, list):
        return False
    runtime_kb_root = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "knowledge"
    rebased_dirs: list[str] = []
    changed = False
    for entry in raw_kb_dirs:
        if not isinstance(entry, str) or not entry.strip():
            continue
        raw_kb = entry.strip()
        next_kb = _rebase_knowledge_dir_entry(
            raw_kb,
            session_root=session_root,
            output_root=output_root,
            eff_wd=eff_wd,
            runtime_kb_root=runtime_kb_root,
            rebased_spec_dir=rebased_spec_dir,
            relocated_copy=relocated_copy,
            name_changed=name_changed,
            prior_session_name=prior_session_name,
        )
        changed |= next_kb != entry
        if next_kb not in rebased_dirs:
            rebased_dirs.append(next_kb)
    if rebased_dirs != raw_kb_dirs:
        record["knowledge_dirs"] = rebased_dirs
        changed = True
    return changed


def _rebase_knowledge_dir_entry(
    raw_kb: str,
    *,
    session_root: Path,
    output_root: Path,
    eff_wd: Path,
    runtime_kb_root: Path,
    rebased_spec_dir: Path | None,
    relocated_copy: bool,
    name_changed: bool,
    prior_session_name: str | None,
) -> str:
    rebased_int = rebase_session_internal_path(raw_kb, session_root)
    if rebased_int != raw_kb and Path(rebased_int).is_dir():
        return str(Path(rebased_int).resolve())
    if (
        ws := resolve_session_workspace_subpath(
            raw_kb,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=name_changed,
        )
    ) is not None and ws.is_dir():
        return str(ws.resolve())
    foreign = is_foreign_os_path(raw_kb)
    existing_local = not foreign and safe_expanduser(raw_kb).is_dir()
    if existing_local and not relocated_copy:
        return str(safe_expanduser(raw_kb).resolve())
    norm = raw_kb.replace("\\", "/").rstrip("/")
    if rebased_spec_dir is not None and norm.endswith("/knowledge"):
        cand = (rebased_spec_dir / "knowledge").resolve()
        if cand.is_dir():
            return str(cand)
    if "/knowledge/" in norm:
        tail = norm.rsplit("/knowledge/", 1)[1].strip("/")
        if tail:
            for base in (
                *((rebased_spec_dir / "knowledge",) if rebased_spec_dir is not None else ()),
                runtime_kb_root,
                eff_wd / "knowledge",
                Path.cwd() / "knowledge",
            ):
                cand = (base / tail).resolve()
                if cand.is_dir():
                    return str(cand)
    leaf = norm.rsplit("/", 1)[-1].strip()
    if leaf and (cand := (runtime_kb_root / leaf).resolve()).is_dir():
        return str(cand)
    if existing_local:
        return str(safe_expanduser(raw_kb).resolve())
    return rebased_int if rebased_int != raw_kb else raw_kb


def _rebase_workflow_record_references(
    record: dict[str, object], *, session_root: Path, output_root: Path, relocated_copy: bool
) -> bool:
    raw_refs = record.get("references")
    if not isinstance(raw_refs, list):
        return False
    from forersi.sessions.manager import resolve_session_storage

    rebased: list[dict[str, str]] = []
    changed = False
    for entry in raw_refs:
        if not isinstance(entry, dict) or not (ref_name := str(entry.get("name") or "").strip()):
            continue
        ref_dir = str(entry.get("directory") or "").strip()
        sib = (output_root / ref_name).resolve()
        foreign = is_foreign_os_path(ref_dir)
        cand = safe_expanduser(ref_dir) if (ref_dir and not foreign) else Path()
        if relocated_copy and sib.is_dir() and sib != session_root:
            rebased.append({"name": ref_name, "directory": str(sib)})
            changed |= str(sib) != ref_dir
        elif ref_dir and not foreign and cand.is_dir() and cand.resolve() != session_root:
            rebased.append({"name": ref_name, "directory": str(cand.resolve())})
        elif sib.is_dir() and sib != session_root:
            rebased.append({"name": ref_name, "directory": str(sib)})
            changed = True
        else:
            bound_dir: Path | None = None
            with suppress(OSError, sqlite3.Error):
                b = (resolve_session_storage(ref_name, output_root).resolve() / ref_name).resolve()
                if b.is_dir() and b != session_root:
                    bound_dir = b
            if bound_dir is not None:
                rebased.append({"name": ref_name, "directory": str(bound_dir)})
                changed = True
            else:
                rebased.append({"name": ref_name, "directory": ref_dir})
    if changed:
        record["references"] = rebased
    return changed


def _clean_relocated_transient_markers(runtime_dir: Path) -> None:
    if not runtime_dir.is_dir():
        return
    with suppress(OSError):
        for entry in runtime_dir.iterdir():
            if not entry.is_dir() and (
                entry.name in _TRANSIENT_RELOCATED_RUNTIME_NAMES
                or entry.name.startswith(".stop-")
                or entry.name.endswith(".lock")
            ):
                with suppress(OSError):
                    entry.unlink(missing_ok=True)


def _register_workflow_source_alias(source_map: dict[str, str], raw: str, target: str) -> None:
    cleaned = raw.strip()
    if not cleaned or not target:
        return
    source_map[cleaned] = target
    stripped = split_workflow_spec_class_suffix(cleaned)[0].replace("\\", "/").rstrip("/")
    source_map[stripped] = target
    source_map[
        stripped.removesuffix("/workflow.py")
        if stripped.endswith("/workflow.py")
        else f"{stripped}/workflow.py"
    ] = target


def _lookup_mapped_workflow_dir(raw: str, source_map: Mapping[str, str] | None) -> Path | None:
    if not raw or not source_map:
        return None
    norm = split_workflow_spec_class_suffix(raw.strip())[0].replace("\\", "/").rstrip("/")
    for key in (raw.strip(), norm, f"{norm}/workflow.py"):
        if (mapped := source_map.get(key)) and (
            res := resolve_local_workflow_spec_dir(mapped)
        ) is not None:
            return res
    return None


def _rebase_co_relocated_ws_str(
    raw: str,
    *,
    session_root: Path,
    output_root: Path,
    name_changed: bool,
    prior_session_name: str | None,
) -> str | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    path_txt, suffix = split_workflow_spec_class_suffix(cleaned)
    rebased_int = rebase_session_internal_path(path_txt, session_root)
    if rebased_int != path_txt and is_inside(Path(rebased_int), session_root):
        return f"{rebased_int}{suffix}"
    if name_changed:
        return None
    if (
        ws := resolve_session_workspace_subpath(
            path_txt,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
        )
    ) is not None:
        if ws.is_dir() and suffix and (ws / "workflow.py").is_file():
            return f"{(ws / 'workflow.py').resolve()}{suffix}"
        return f"{ws}{suffix}"
    parts = [p for p in path_txt.replace("\\", "/").split("/") if p]
    if WorkflowConfig.WORKSPACES_DIR_NAME not in parts:
        return None
    idx = len(parts) - 1 - parts[::-1].index(WorkflowConfig.WORKSPACES_DIR_NAME)
    if idx < 1 or idx + 1 >= len(parts):
        return None
    owner, tail = parts[idx - 1], parts[idx + 1 :]
    if owner in {session_root.name, *([prior_session_name] if prior_session_name else ())}:
        return f"{session_root.joinpath(WorkflowConfig.WORKSPACES_DIR_NAME, *tail)}{suffix}"
    sib = output_root / owner
    if (sib / WorkflowConfig.RUNTIME_DIR_NAME).is_dir():
        return f"{sib.resolve().joinpath(WorkflowConfig.WORKSPACES_DIR_NAME, *tail)}{suffix}"
    return None


def _rebase_active_workflow_record(
    session_root: Path,
    *,
    output_root: Path,
    fallback_workflow_name: str,
    prefer_portable_overlay: bool,
    name_changed: bool,
    workflow_source_map: dict[str, str],
    prior_session_name: str | None,
) -> bool:
    rt = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = rt / "active_workflow.json"
    if not active_path.is_file():
        return True
    payload = read_json_object(active_path)
    if payload is None:
        return True
    is_active = payload.get("status") == "active"
    portable_active = rt / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    changed = False

    def _resolve_dir_field(raw: str, *, allow_portable: bool) -> Path | None:
        rebased_int = rebase_session_internal_path(raw, session_root)
        mapped = _lookup_mapped_workflow_dir(raw, workflow_source_map)
        in_sess: Path | None = None
        if (
            (prefer_portable_overlay or not Path(raw).is_dir())
            and not is_inside(safe_expanduser(raw), session_root)
            and (
                cand := resolve_session_workspace_subpath(
                    raw,
                    session_root=session_root,
                    output_root=output_root,
                    prior_session_name=prior_session_name,
                    require_own_session=name_changed,
                )
            )
            is not None
        ):
            in_sess = resolve_local_workflow_spec_dir(str(cand))
        needs = (
            not Path(raw).is_dir()
            or (in_sess is not None and str(in_sess) != raw)
            or (rebased_int != raw and not is_inside(safe_expanduser(raw), session_root))
            or (
                prefer_portable_overlay
                and mapped is not None
                and not is_inside(safe_expanduser(raw), session_root)
            )
            or (
                allow_portable
                and prefer_portable_overlay
                and (portable_active / "workflow.py").is_file()
                and not is_inside(Path(raw), session_root)
            )
        )
        if not needs:
            if allow_portable and (portable_active / "workflow.py").is_file():
                _register_workflow_source_alias(
                    workflow_source_map, raw, str(portable_active.resolve())
                )
            return Path(raw)
        if rebased_int != raw and (r := resolve_local_workflow_spec_dir(rebased_int)) is not None:
            return r
        if in_sess is not None:
            return in_sess
        if (
            allow_portable
            and prefer_portable_overlay
            and (portable_active / "workflow.py").is_file()
        ):
            return portable_active.resolve()
        if mapped is not None:
            return mapped
        sib = resolve_session_workspace_subpath(
            raw,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
        )
        if not allow_portable:
            return resolve_local_workflow_spec_dir(str(sib)) if sib is not None else None
        if sib is not None and (rs := resolve_local_workflow_spec_dir(str(sib))) is not None:
            return rs
        if (portable_active / "workflow.py").is_file():
            return portable_active.resolve()
        return resolve_local_workflow_spec_dir(
            rebase_workflow_spec(
                raw,
                fallback_workflow_name=fallback_workflow_name,
                session_root=session_root,
                output_root=output_root,
                prior_session_name=prior_session_name,
            )
        )

    for key, allow_port in (
        ("workflow_dir", is_active),
        ("fallback_dir", not is_active),
        ("previous_workflow_dir", False),
    ):
        raw_val = str(payload.get(key) or "").strip()
        if not raw_val:
            continue
        res = _resolve_dir_field(raw_val, allow_portable=allow_port)
        if res is not None:
            if _lookup_mapped_workflow_dir(raw_val, workflow_source_map) is None:
                _register_workflow_source_alias(workflow_source_map, raw_val, str(res))
            if str(res) != raw_val:
                payload[key] = str(res)
                changed = True
        elif key == "workflow_dir" and is_active:
            try:
                active_path.unlink(missing_ok=True)
                return True
            except OSError as error:
                logger.warning(
                    "Failed removing broken active_workflow.json {}: {}", active_path, error
                )
                return False
        elif key in ("workflow_dir", "previous_workflow_dir"):
            next_val = _rebase_co_relocated_ws_str(
                raw_val,
                session_root=session_root,
                output_root=output_root,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
            )
            if key == "workflow_dir" and next_val is None:
                next_val = rebase_session_internal_path(raw_val, session_root)
            if payload.get(key) != next_val:
                payload[key] = next_val
                changed = True
        else:
            payload[key] = None
            changed = True

    if host_spec := str(payload.get("host_workflow_spec") or "").strip():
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
    return _write_json_checked(active_path, payload) if changed else True


def _rebase_workflow_archive_history(
    session_root: Path,
    *,
    workflow_source_map: dict[str, str],
    output_root: Path,
    relocated_copy: bool,
    name_changed: bool,
    prior_session_name: str | None,
) -> bool:
    history_path = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
    )
    if not history_path.is_file():
        return True
    try:
        raw_lines = history_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return False
    updated: list[str] = []
    changed = False
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            updated.append(stripped)
            continue
        if not isinstance(entry, dict):
            updated.append(stripped)
            continue
        arch_raw = str(entry.get("archived_workflow_dir") or "").strip()
        rebased_arch = rebase_session_internal_path(arch_raw, session_root) if arch_raw else ""
        if rebased_arch != arch_raw:
            entry["archived_workflow_dir"] = rebased_arch
            changed = True
        for spec_key in ("previous_workflow_spec", "next_workflow_dir"):
            raw_spec = str(entry.get(spec_key) or "").strip()
            if not raw_spec:
                continue
            if (
                spec_key == "previous_workflow_spec"
                and rebased_arch
                and Path(rebased_arch).is_dir()
            ):
                _register_workflow_source_alias(workflow_source_map, raw_spec, rebased_arch)
            path_txt, suffix = split_workflow_spec_class_suffix(raw_spec)
            rebased_val = (
                _rebase_co_relocated_ws_str(
                    raw_spec,
                    session_root=session_root,
                    output_root=output_root,
                    name_changed=name_changed,
                    prior_session_name=prior_session_name,
                )
                if relocated_copy or not safe_expanduser(path_txt).exists()
                else None
            )
            if rebased_val is None:
                int_val = rebase_session_internal_path(path_txt, session_root)
                rebased_val = f"{int_val}{suffix}" if int_val != path_txt else raw_spec
            if rebased_val != raw_spec:
                entry[spec_key] = rebased_val
                changed = True
                if (
                    spec_key == "previous_workflow_spec"
                    and rebased_arch
                    and Path(rebased_arch).is_dir()
                ):
                    _register_workflow_source_alias(workflow_source_map, rebased_val, rebased_arch)
        updated.append(json.dumps(entry, ensure_ascii=False))
    if not changed:
        return True
    try:
        write_private_text(history_path, "\n".join(updated) + "\n", newline="\n")
        return True
    except OSError as error:
        logger.warning("Failed writing {}: {}", history_path, error)
        return False


def _rebase_parent_outer_session_pointer(
    session_root: Path,
    *,
    output_root: Path,
    prefer_sibling: bool = False,
) -> bool:
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        parent_outer_session_path,
        read_parent_outer_session_dir,
        write_parent_outer_session_pointer,
    )

    if not parent_outer_session_path(session_root).is_file():
        return True
    resolved_outer = read_parent_outer_session_dir(
        session_root,
        output_dir=output_root,
        prefer_sibling=prefer_sibling,
    )
    if resolved_outer is None:
        return True
    try:
        write_parent_outer_session_pointer(session_root, resolved_outer)
        return True
    except (OSError, ValueError) as error:
        logger.warning(
            "Failed rebasing parent outer session pointer in {}: {}", session_root, error
        )
        return False


def _rebase_workflow_checkpoint_file(
    session_root: Path,
    *,
    output_root: Path,
    relocated_copy: bool,
    rebased_references: Sequence[object] | None,
    enclosing_parent: Path | None,
    is_ssh: bool = False,
    name_changed: bool = False,
    prior_session_name: str | None = None,
    workflow_source_map: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> bool:
    ckpt_path = (
        session_root
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if not ckpt_path.is_file():
        return True
    payload = read_json_object(ckpt_path)
    if payload is None:
        return True
    from forersi.sessions.manager import resolve_session_storage

    changed = False

    def _rebase_ext(raw_ref: str) -> str:
        cleaned = raw_ref.strip()
        if not cleaned:
            return raw_ref
        norm = cleaned.replace("\\", "/").rstrip("/")
        leaf = norm.rsplit("/", 1)[-1].strip()
        foreign = is_foreign_os_path(cleaned)
        looks_path = foreign or "/" in norm
        if (
            leaf
            and leaf not in {".", ".."}
            and (relocated_copy or foreign or not safe_expanduser(cleaned).is_dir())
        ):
            sib = (output_root / leaf).resolve()
            if sib != session_root and sib.is_dir():
                return str(sib) if looks_path else leaf
            if not is_ssh:
                with suppress(OSError, sqlite3.Error):
                    bound = (resolve_session_storage(leaf, output_root).resolve() / leaf).resolve()
                    if bound != session_root and bound.is_dir():
                        return str(bound)
        return raw_ref

    def _rebase_workflow_dir_ref(raw_wf: str, *, inner_root: Path | None = None) -> str:
        cleaned = raw_wf.strip()
        if not cleaned:
            return raw_wf
        spec_path, suffix = split_workflow_spec_class_suffix(cleaned)
        if not looks_like_workflow_path_spec(spec_path):
            return raw_wf
        rebased_int = rebase_session_internal_path(spec_path, session_root)
        if rebased_int != spec_path and Path(rebased_int).exists():
            return f"{Path(rebased_int).resolve()}{suffix}"
        if inner_root is not None:
            rebased_inner = rebase_session_internal_path(spec_path, inner_root)
            if rebased_inner != spec_path and Path(rebased_inner).exists():
                return f"{Path(rebased_inner).resolve()}{suffix}"
        foreign = is_foreign_os_path(spec_path)
        if relocated_copy or foreign or not safe_expanduser(spec_path).exists():
            if (
                ws := resolve_session_workspace_subpath(
                    spec_path,
                    session_root=session_root,
                    output_root=output_root,
                    prior_session_name=prior_session_name,
                    require_own_session=name_changed,
                )
            ) is not None:
                if ws.is_dir() and suffix and (ws / "workflow.py").is_file():
                    return f"{(ws / 'workflow.py').resolve()}{suffix}"
                return f"{ws.resolve()}{suffix}"
            if (mapped := _lookup_mapped_workflow_dir(cleaned, workflow_source_map)) is not None:
                if suffix and (mapped / "workflow.py").is_file():
                    return f"{(mapped / 'workflow.py').resolve()}{suffix}"
                return f"{mapped}{suffix}"
            if (archived := resolve_archived_workflow_source(session_root, spec_path)) is not None:
                if suffix and (archived / "workflow.py").is_file():
                    return f"{(archived / 'workflow.py').resolve()}{suffix}"
                return f"{archived}{suffix}"
            if (
                co_rebased := _rebase_co_relocated_ws_str(
                    cleaned,
                    session_root=session_root,
                    output_root=output_root,
                    name_changed=name_changed,
                    prior_session_name=prior_session_name,
                )
            ) is not None:
                return co_rebased
        return raw_wf

    def _rebase_inner_task(raw_task: str, *, inner_root: Path | None = None) -> str:
        cleaned = raw_task.strip()
        if not cleaned:
            return raw_task
        rebased_int = rebase_session_internal_path(cleaned, session_root)
        if rebased_int != cleaned and Path(rebased_int).is_file():
            return str(Path(rebased_int).resolve())
        if inner_root is not None:
            rebased_inner = rebase_session_internal_path(cleaned, inner_root)
            if rebased_inner != cleaned and Path(rebased_inner).is_file():
                return str(Path(rebased_inner).resolve())
        foreign = is_foreign_os_path(cleaned)
        if relocated_copy or foreign or not safe_expanduser(cleaned).is_file():
            norm = cleaned.replace("\\", "/")
            if "/tasks/" in norm:
                tail = norm.split("/tasks/", 1)[1]
                for base in (working_directory, Path.cwd()):
                    if base is not None:
                        cand = (base / "tasks" / tail).resolve()
                        if cand.is_file():
                            return str(cand)
            from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
                builtin_task_name_for_path,
                discover_builtin_tasks,
            )

            if (bname := builtin_task_name_for_path(cleaned)) is not None and (
                bpath := discover_builtin_tasks().get(bname)
            ) is not None:
                return str(bpath)
            if inner_root is not None:
                inner_portable = (
                    inner_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / PORTABLE_TASK_FILENAME
                )
                if inner_portable.is_file():
                    return str(inner_portable.resolve())
        return raw_task

    if isinstance(raw_t := payload.get("target_session"), str) and raw_t.strip():
        if enclosing_parent is not None and not rebased_references:
            next_t = str(enclosing_parent.resolve())
        else:
            next_t = _rebase_ext(raw_t)
            if (
                next_t == raw_t
                and not is_ssh
                and rebased_references
                and isinstance(rebased_references[0], dict)
            ):
                first_dir = str(rebased_references[0].get("directory") or "").strip()
                if (
                    first_dir
                    and Path(first_dir).is_dir()
                    and (relocated_copy or not safe_expanduser(raw_t).is_dir())
                ):
                    next_t = str(Path(first_dir).resolve())
        if next_t != raw_t:
            payload["target_session"] = next_t
            changed = True

    if (
        isinstance(raw_ai := payload.get("active_inner_session"), str)
        and raw_ai.strip()
        and (next_ai := _rebase_ext(raw_ai)) != raw_ai
    ):
        payload["active_inner_session"] = next_ai
        changed = True
    if (
        isinstance(raw_si := payload.get("staged_inner_session"), str)
        and raw_si.strip()
        and (next_si := _rebase_ext(raw_si)) != raw_si
    ):
        payload["staged_inner_session"] = next_si
        changed = True

    active_inner_dir: Path | None = None
    for inner_key in ("active_inner_session", "staged_inner_session"):
        if isinstance(raw_inner := payload.get(inner_key), str) and raw_inner.strip():
            cand = (
                safe_expanduser(raw_inner)
                if ("/" in raw_inner or "\\" in raw_inner)
                else (output_root / raw_inner.strip())
            )
            if not is_foreign_os_path(raw_inner) and cand.is_dir():
                active_inner_dir = cand.resolve()
                break

    if (
        isinstance(raw_sw := payload.get("staged_inner_workflow"), str)
        and raw_sw.strip()
        and (next_sw := _rebase_workflow_dir_ref(raw_sw, inner_root=active_inner_dir)) != raw_sw
    ):
        payload["staged_inner_workflow"] = next_sw
        changed = True
    if (
        isinstance(raw_st := payload.get("staged_inner_task_file"), str)
        and raw_st.strip()
        and (next_st := _rebase_inner_task(raw_st, inner_root=active_inner_dir)) != raw_st
    ):
        payload["staged_inner_task_file"] = next_st
        changed = True
    if isinstance(raw_hyp := payload.get("first_lap_hypothesis"), dict):
        next_hyp = dict(raw_hyp)
        hyp_changed = False
        for hyp_key in ("switched_workflow_dir", "previous_workflow_dir"):
            if isinstance(raw_dir := next_hyp.get(hyp_key), str) and raw_dir.strip():
                next_dir = _rebase_workflow_dir_ref(raw_dir, inner_root=active_inner_dir)
                if next_dir != raw_dir:
                    next_hyp[hyp_key] = next_dir
                    hyp_changed = True
        if hyp_changed:
            payload["first_lap_hypothesis"] = next_hyp
            changed = True
    if isinstance(raw_rr := payload.get("repository_root"), str) and raw_rr.strip():
        next_rr = raw_rr
        rebased_rr_int = rebase_session_internal_path(raw_rr, session_root)
        if rebased_rr_int != raw_rr and Path(rebased_rr_int).is_dir():
            next_rr = str(Path(rebased_rr_int).resolve())
        elif is_foreign_os_path(raw_rr) or not safe_expanduser(raw_rr).is_dir():
            eff_base = working_directory if working_directory is not None else Path.cwd().resolve()
            git_root = resolve_enclosing_git_root(eff_base)
            portable_base = (
                session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
            )
            if (git_root / ".git").exists():
                next_rr = str(git_root)
            elif portable_base.is_dir():
                next_rr = str(portable_base.resolve())
            elif eff_base.is_dir():
                next_rr = str(eff_base.resolve())
        if next_rr != raw_rr:
            payload["repository_root"] = next_rr
            changed = True

    if isinstance(raw_mi := payload.get("managed_inner_sessions"), list):
        next_mi = [_rebase_ext(x) if isinstance(x, str) else x for x in raw_mi]
        if next_mi != raw_mi:
            payload["managed_inner_sessions"] = next_mi
            changed = True
    if isinstance(raw_ci := payload.get("candidate_inner_sessions"), dict):
        next_ci = {
            str(k): (
                [_rebase_ext(x) if isinstance(x, str) else x for x in v]
                if isinstance(v, list)
                else v
            )
            for k, v in raw_ci.items()
        }
        if next_ci != raw_ci:
            payload["candidate_inner_sessions"] = next_ci
            changed = True
    if isinstance(raw_wm := payload.get("inner_session_active_watermarks"), dict):
        next_wm: dict[str, object] = {}
        for k, v in raw_wm.items():
            if isinstance(k, str):
                rk = _rebase_ext(k)
                prev = next_wm.get(rk)
                next_wm[rk] = (
                    max(prev, v)
                    if isinstance(prev, int | float) and isinstance(v, int | float)
                    else v
                )
        if next_wm != raw_wm:
            payload["inner_session_active_watermarks"] = next_wm
            changed = True
    if isinstance(raw_ret := payload.get("retired_records"), dict):
        next_ret: dict[str, list[str]] = {}
        ret_changed = False
        for m, paths in raw_ret.items():
            if not isinstance(paths, list):
                continue
            dedup: list[str] = []
            for p in paths:
                if isinstance(p, str):
                    rp = rebase_session_internal_path(p, session_root)
                    ret_changed |= rp != p
                    if rp not in dedup:
                        dedup.append(rp)
            next_ret[str(m)] = dedup
        if ret_changed:
            payload["retired_records"] = next_ret
            changed = True
    if isinstance(raw_cyc := payload.get("pending_cycle_state"), dict):
        next_cyc = dict(raw_cyc)
        cyc_changed = False
        for k in ("draft_report_path", "review_path"):
            if isinstance(v := next_cyc.get(k), str) and v.strip():
                rv = rebase_session_internal_path(v, session_root, include_watchdog_reports=True)
                if rv != v:
                    next_cyc[k] = rv
                    cyc_changed = True
        if cyc_changed:
            payload["pending_cycle_state"] = next_cyc
            changed = True
    if relocated_copy and isinstance(raw_ir := payload.get("interrupted_runs"), dict):
        for entry in raw_ir.values():
            if isinstance(entry, dict):
                for pk in ("pid", "pid_created_at"):
                    if entry.get(pk) is not None:
                        entry[pk] = None
                        changed = True
    return _write_json_checked(ckpt_path, payload) if changed else True


def _rebase_subworkflow_records(
    session_root: Path,
    *,
    output_root: Path,
    cache_dir: Path,
    force: bool,
    prior_parent_name: str | None,
) -> bool:
    sub_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    sub_record = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SUBWORKFLOWS_RECORD_NAME
    )
    ok = True
    if (
        sub_record.is_file()
        and isinstance(payload := read_json_object(sub_record), dict)
        and isinstance(payload.get("subworkflows"), list)
    ):
        changed = False
        for entry in payload["subworkflows"]:
            if not isinstance(entry, dict) or not (
                sub_name := str(entry.get("name") or "").strip()
            ):
                continue
            raw_dir = str(entry.get("directory") or "").strip()
            local_sub = (sub_root / sub_name).resolve()
            norm_raw = raw_dir.replace("\\", "/").rstrip("/")
            if (
                not raw_dir
                or local_sub.is_dir()
                or norm_raw.endswith(f"/{WorkflowConfig.SUBWORKFLOWS_DIR_NAME}/{sub_name}")
                or not safe_expanduser(raw_dir).is_dir()
            ) and raw_dir != str(local_sub):
                entry["directory"] = str(local_sub)
                changed = True
        if changed:
            ok &= _write_json_checked(sub_record, payload)
    if sub_root.is_dir():
        for child in sorted(sub_root.iterdir()):
            if child.is_dir():
                if prior_parent_name and prior_parent_name != session_root.name:
                    ok &= _retarget_copied_parent_subworkflow_reference(
                        child, prior_parent_name=prior_parent_name, new_parent_root=session_root
                    )
                _, child_ok = _rebase_relocated_session_directory_status(
                    child, output_dir=output_root, cache_dir=cache_dir, force=force
                )
                ok &= child_ok
    return ok


def _retarget_copied_parent_subworkflow_reference(
    child_directory: Path, *, prior_parent_name: str, new_parent_root: Path
) -> bool:
    ok = True
    rec_file = (
        child_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if (rec := read_json_object(rec_file)) is not None and isinstance(
        refs := rec.get("references"), list
    ):
        changed = False
        for entry in refs:
            if not isinstance(entry, dict):
                continue
            ref_name = str(entry.get("name") or "").strip()
            leaf = (
                str(entry.get("directory") or "")
                .strip()
                .replace("\\", "/")
                .rstrip("/")
                .rsplit("/", 1)[-1]
            )
            if ref_name == prior_parent_name or leaf == prior_parent_name:
                entry["name"] = new_parent_root.name
                entry["directory"] = str(new_parent_root.resolve())
                changed = True
        if changed:
            ok &= _write_json_checked(rec_file, rec)
    ckpt_file = (
        child_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if (ckpt := read_json_object(ckpt_file)) is not None:
        raw_t = str(ckpt.get("target_session") or "").strip()
        if raw_t.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] == prior_parent_name:
            ckpt["target_session"] = str(new_parent_root.resolve())
            ok &= _write_json_checked(ckpt_file, ckpt)
    return ok


def _rebase_lineage_workspaces(
    session_root: Path,
    *,
    prefer_portable_baseline: bool,
    workflow_source_map: Mapping[str, str],
    output_root: Path,
    prior_session_name: str | None,
) -> bool:
    db_path = session_root / "explorations" / "lineage.sqlite3"
    if not db_path.is_file():
        return True
    try:
        with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(explorations)").fetchall()}
            has_src = "workflow_source" in cols
            rows = conn.execute(
                "SELECT exploration_id, code_workspace_path"
                + (", workflow_source" if has_src else ", NULL")
                + " FROM explorations"
            ).fetchall()
            ws_updates: list[tuple[str, str]] = []
            src_updates: list[tuple[str, str]] = []
            for eid, raw_ws, raw_src in rows:
                if raw_ws:
                    rebased = rebase_workspace_path_string(
                        str(raw_ws),
                        session_root,
                        exploration_id=str(eid),
                        prefer_portable_baseline=prefer_portable_baseline,
                    )
                    if rebased and rebased != raw_ws:
                        ws_updates.append((rebased, str(eid)))
                if has_src and isinstance(raw_src, str) and raw_src.strip():
                    rebased_src = _rebase_node_workflow_source(
                        raw_src,
                        session_root=session_root,
                        prefer_portable=prefer_portable_baseline,
                        workflow_source_map=workflow_source_map,
                        output_root=output_root,
                        prior_session_name=prior_session_name,
                    )
                    if rebased_src != raw_src:
                        src_updates.append((rebased_src, str(eid)))
            if ws_updates or src_updates:
                with conn:
                    if ws_updates:
                        conn.executemany(
                            "UPDATE explorations SET code_workspace_path = ? WHERE exploration_id = ?",
                            ws_updates,
                        )
                    if src_updates:
                        conn.executemany(
                            "UPDATE explorations SET workflow_source = ? WHERE exploration_id = ?",
                            src_updates,
                        )
                sync_rebased_exploration_files(
                    session_root, conn, [*(e for _, e in ws_updates), *(e for _, e in src_updates)]
                )
        return True
    except sqlite3.Error as error:
        logger.warning("Failed SQLite workspace rebase for {}: {}", db_path, error)
        return False


def _rebase_node_workflow_source(
    raw_source: str,
    *,
    session_root: Path,
    prefer_portable: bool,
    workflow_source_map: Mapping[str, str],
    output_root: Path,
    prior_session_name: str | None,
) -> str:
    cleaned = raw_source.strip()
    if not cleaned:
        return raw_source
    src_path = split_workflow_spec_class_suffix(cleaned)[0]
    rebased_int = rebase_session_internal_path(src_path, session_root)
    if rebased_int != src_path:
        return rebased_int
    if not looks_like_workflow_path_spec(src_path):
        return raw_source
    local_dir = resolve_local_workflow_spec_dir(src_path)
    if local_dir is not None and not prefer_portable and is_inside(local_dir, session_root):
        return str(local_dir)
    if (
        prefer_portable
        and not is_inside(safe_expanduser(src_path), session_root)
        and (
            in_ws := resolve_session_workspace_subpath(
                src_path,
                session_root=session_root,
                output_root=output_root,
                prior_session_name=prior_session_name,
                require_own_session=True,
            )
        )
        is not None
        and (res := resolve_local_workflow_spec_dir(str(in_ws))) is not None
    ):
        return str(res)
    norm_key = src_path.replace("\\", "/").rstrip("/")
    if prefer_portable or local_dir is None:
        if mapped := (workflow_source_map.get(cleaned) or workflow_source_map.get(norm_key)):
            return mapped
        if (archived := resolve_archived_workflow_source(session_root, src_path)) is not None:
            return str(archived)
    if (
        local_dir is None
        and (
            ws := resolve_session_workspace_subpath(
                src_path,
                session_root=session_root,
                output_root=output_root,
                prior_session_name=prior_session_name,
            )
        )
        is not None
        and (res := resolve_local_workflow_spec_dir(str(ws))) is not None
    ):
        return str(res)
    return raw_source


def _reconcile_relocated_harness_storage(session_root: Path) -> bool:
    harnesses = session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    if not harnesses.is_dir():
        return True
    ok = True
    for harness_key, subdir in HARNESS_STORAGE_DIRS.items():
        if (harnesses / subdir).is_dir():
            try:
                get_agent_runtime_class(harness_key).reconcile_relocated_storage(session_root)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                logger.warning(
                    "Failed reconciling {} storage in {}: {}", harness_key, session_root, error
                )
                ok = False
    return ok
