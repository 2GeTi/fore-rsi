# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous live portable snapshots keeping `<output_dir>/<session>/` self-contained on disk.

Snapshots external `--task` Markdown files, external directory-based `--workflow` specs, live
`.workflow-switch` overlays, external `#0` baseline checkouts, and host-local CLI transcripts
inside `<session>/` continuously so copying a session directory directly (even mid-run or after
an abrupt host crash) never leaves dangling external references.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from collections.abc import Collection, Mapping
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    HOST_LOCATION_MARKER_NAME,
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    PORTABLE_BASELINE_META_NAME,
    PORTABLE_BASELINE_WORKSPACE_NAME,
    PORTABLE_TASK_FILENAME,
    PORTABLE_WORKFLOW_DIR_NAME,
    current_host_name,
    is_inside,
    resolve_local_workflow_spec_dir,
)
from forersi.utils.paths import (
    remove_directory_tree,
    replace_path,
    safe_expanduser,
    write_private_bytes,
    write_private_text,
)
from forersi.workflow_runtimes.exploration_pool.git_lineage import snapshot_portable_git_lineage
from forersi.workflow_runtimes.exploration_pool.starter_tasks import builtin_task_data_files
from forersi.workflow_runtimes.workspaces.provisioning import list_non_ignored_workspace_files

__all__ = [
    "snapshot_active_workflow_overlay",
    "snapshot_external_baseline_workspace",
    "snapshot_portable_harness_storage",
    "snapshot_portable_session_assets",
]

PORTABLE_WORKFLOW_IGNORE = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)


def snapshot_portable_session_assets(
    session_directory: Path,
    *,
    task_path: Path | None = None,
    workflow_spec: str | None = None,
    refresh_static_specs: bool = True,
    include_baseline_workspace: bool = True,
    include_git_lineage: bool = True,
    include_harness_storage: bool = True,
) -> None:
    """Snapshot external `task_path`, `workflow_spec`, overlays, baseline, Git lineage, and transcripts.

    Callers on graceful shutdown pass `refresh_static_specs=False` and `include_harness_storage=False`
    (after `drain_and_snapshot_portable_storage` already mirrored transcripts post-close) — and skip
    heavy external baseline walks and `git bundle` exports while racing `STOP_TIMEOUT_SECONDS` — so
    final `workflow.json` publication never duplicates multi-second I/O.
    """
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    all_ok = True

    if task_path is not None:
        source_task = task_path.expanduser()
        portable_task = runtime_directory / "task" / PORTABLE_TASK_FILENAME
        if source_task.is_file() and (refresh_static_specs or not portable_task.is_file()):
            try:
                if not portable_task.is_file() or source_task.resolve() != portable_task.resolve():
                    portable_task.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(
                        portable_task,
                        source_task.read_text(encoding="utf-8"),
                        newline="\n",
                    )
            except (OSError, UnicodeError) as error:
                logger.warning(
                    "Failed to snapshot portable task {} -> {}: {}",
                    source_task,
                    portable_task,
                    error,
                )
                all_ok = False
            if not snapshot_builtin_task_data(source_task, portable_task.parent / "data"):
                all_ok = False

    if workflow_spec:
        spec_directory = resolve_local_workflow_spec_dir(workflow_spec)
        if spec_directory is not None and not is_inside(spec_directory, session_root):
            portable_workflow = runtime_directory / PORTABLE_WORKFLOW_DIR_NAME
            if refresh_static_specs or not portable_workflow.is_dir():
                copied_workflow = copy_portable_directory_atomic(
                    spec_directory,
                    portable_workflow,
                    session_root=session_root,
                    replace_existing=True,
                    mark_git_pointer=False,
                )
                if copied_workflow is None:
                    all_ok = False

    _, overlay_ok = _snapshot_active_workflow_overlay_checked(session_root)
    if not overlay_ok:
        all_ok = False
    if include_baseline_workspace:
        _, baseline_ok = _snapshot_external_baseline_workspace_checked(session_root)
        if not baseline_ok:
            all_ok = False
    if include_git_lineage:
        try:
            if snapshot_portable_git_lineage(session_root) is False:
                all_ok = False
        except (OSError, ValueError, RuntimeError) as error:
            logger.warning("Failed to snapshot portable Git lineage for {}: {}", session_root, error)
            all_ok = False
    if include_harness_storage and not _snapshot_portable_harness_storage_checked(
        session_root, stamp_marker=False
    ):
        all_ok = False

    if not all_ok:
        logger.warning(
            "Skipping {} stamp for {} because one or more portable snapshots failed.",
            HOST_LOCATION_MARKER_NAME,
            session_root,
        )
        return
    if not (include_baseline_workspace and include_git_lineage and include_harness_storage):
        return
    try:
        runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            runtime_directory / HOST_LOCATION_MARKER_NAME,
            json.dumps(
                {"host_location": f"{current_host_name()}:{session_root}"},
                ensure_ascii=False,
            )
            + "\n",
        )
    except OSError as error:
        logger.warning(
            "Failed to write {} for {}: {}",
            HOST_LOCATION_MARKER_NAME,
            session_root,
            error,
        )


def snapshot_active_workflow_overlay(session_directory: Path) -> Path | None:
    """Snapshot an external `.workflow-switch` `active_workflow.json` directory into `runtime/portable_active_workflow`."""
    return _snapshot_active_workflow_overlay_checked(session_directory)[0]


def _snapshot_active_workflow_overlay_checked(session_directory: Path) -> tuple[Path | None, bool]:
    """Snapshot an external overlay and return `(copied_path, succeeded)`."""
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = runtime_directory / "active_workflow.json"
    portable_active = runtime_directory / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    if not active_path.is_file():
        return None, True
    try:
        payload = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed to read {} for portable overlay snapshot: {}", active_path, error)
        return None, False
    if not isinstance(payload, dict):
        return None, True
    raw_snapshot_dir = (
        str(payload.get("snapshot_dir") or "").strip()
        if payload.get("status") == "active"
        else str(payload.get("fallback_snapshot_dir") or "").strip()
    )
    if raw_snapshot_dir:
        snap_candidate = resolve_local_workflow_spec_dir(raw_snapshot_dir)
        if snap_candidate is not None and is_inside(snap_candidate, session_root):
            if portable_active.exists():
                remove_directory_tree(portable_active, ignore_errors=True)
            return None, True
    raw_effective_dir = (
        str(payload.get("workflow_dir") or "").strip()
        if payload.get("status") == "active"
        else str(payload.get("fallback_dir") or "").strip()
    )
    spec_directory = resolve_local_workflow_spec_dir(raw_effective_dir)
    if spec_directory is None or is_inside(spec_directory, session_root):
        if portable_active.exists():
            remove_directory_tree(portable_active, ignore_errors=True)
        return None, True
    copied = copy_portable_directory_atomic(
        spec_directory,
        portable_active,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=False,
    )
    return copied, copied is not None


def snapshot_external_baseline_workspace(
    session_directory: Path,
    *,
    force: bool = False,
) -> Path | None:
    """Stage or refresh an external `#0` `code_workspace_path` into `workspaces/0-portable`.

    Refreshes `0-portable` whenever `#0` is reworked in-node or transitions to `status == 'mature'`,
    then short-circuits in O(1) once `#0` is settled as `'mature'` unless `#0`'s record changes.
    """
    return _snapshot_external_baseline_workspace_checked(session_directory, force=force)[0]


def _snapshot_external_baseline_workspace_checked(
    session_directory: Path,
    *,
    force: bool = False,
) -> tuple[Path | None, bool]:
    """Stage or refresh external `#0` into `workspaces/0-portable`, returning `(copied_path, succeeded)`."""
    session_root = session_directory.resolve()
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return None, True
    raw_baseline_path = ""
    baseline_status = ""
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            row = connection.execute(
                "SELECT status, code_workspace_path FROM explorations WHERE exploration_id = '0'"
            ).fetchone()
            if row:
                baseline_status = str(row[0] or "").strip()
                if row[1]:
                    raw_baseline_path = str(row[1]).strip()
    except sqlite3.Error as error:
        logger.warning(
            "Failed to read #0 baseline metadata from {}: {}",
            database_path,
            error,
        )
        return None, False
    if not raw_baseline_path:
        return None, True
    source_directory = safe_expanduser(raw_baseline_path)
    if source_directory is None or not source_directory.is_dir() or is_inside(
        source_directory, session_root
    ):
        return None, True

    resolved_source = source_directory.resolve()
    portable_target = (
        session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
    )
    meta_path = session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_BASELINE_META_NAME
    baseline_record_mtime_ns = baseline_record_mtime(session_root)
    saved_meta: dict[str, object] = {}
    if meta_path.is_file():
        try:
            parsed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed_meta, dict):
                saved_meta = parsed_meta
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            logger.warning(
                "Ignoring unreadable portable baseline metadata {}: {}", meta_path, error
            )

    if (
        not force
        and portable_target.is_dir()
        and baseline_status == "mature"
        and saved_meta.get("settled_mature") is True
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("record_mtime_ns") == baseline_record_mtime_ns
    ):
        return None, True

    current_signature = compute_portable_source_signature(
        resolved_source,
        session_root=session_root,
    )
    if current_signature is None:
        return None, False
    if (
        portable_target.is_dir()
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("signature") == current_signature
    ):
        if baseline_status == "mature" and saved_meta.get("settled_mature") is not True:
            meta_ok = write_portable_baseline_meta(
                meta_path,
                resolved_source=resolved_source,
                settled_mature=True,
                record_mtime_ns=baseline_record_mtime_ns,
                signature=current_signature,
            )
            return None, meta_ok
        return None, True

    copied = copy_portable_directory_atomic(
        resolved_source,
        portable_target,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=(resolved_source / ".git").exists(),
    )
    if copied is None:
        return None, False
    meta_ok = write_portable_baseline_meta(
        meta_path,
        resolved_source=resolved_source,
        settled_mature=baseline_status == "mature",
        record_mtime_ns=baseline_record_mtime_ns,
        signature=current_signature,
    )
    return copied, meta_ok


def snapshot_portable_harness_storage(
    session_directory: Path,
    *,
    dirty_members: Mapping[str, Collection[str]] | None = None,
    dirty_subworkflows: Collection[str] | None = None,
) -> bool:
    """Snapshot external native CLI transcripts into `session_directory` and child `subworkflows/*`.

    When `dirty_members` / `dirty_subworkflows` are provided (periodic background snapshots),
    mirrors only the mutated `(harness, member_stem)` pairs on `session_directory` and the
    mutated child subworkflow directories. When omitted (startup and shutdown full drains),
    performs a complete pass across every harness and subworkflow. Returns `True` only when every
    attempted harness snapshot and marker write succeeded.
    """
    return _snapshot_portable_harness_storage_checked(
        session_directory,
        stamp_marker=(dirty_members is None and dirty_subworkflows is None),
        dirty_members=dirty_members,
        dirty_subworkflows=dirty_subworkflows,
    )


def _snapshot_portable_harness_storage_checked(
    session_directory: Path,
    *,
    stamp_marker: bool,
    dirty_members: Mapping[str, Collection[str]] | None = None,
    dirty_subworkflows: Collection[str] | None = None,
) -> bool:
    """Snapshot native CLI transcripts and optionally stamp `.host-location.json` only on full success."""
    session_root = session_directory.resolve()
    root_runtime = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    root_marker = root_runtime / HOST_LOCATION_MARKER_NAME

    normalized_dirty_members: dict[str, frozenset[str]] | None = None
    if dirty_members is not None:
        staged: dict[str, set[str]] = {}
        for raw_key, stems in dirty_members.items():
            clean_stems = {str(s).strip() for s in stems if isinstance(s, str) and s.strip()}
            if not clean_stems:
                continue
            norm_key = raw_key.strip().lower()
            if norm_key == "antigravity":
                norm_key = "agy"
            elif norm_key == "claude_code":
                norm_key = "claude"
            staged.setdefault(norm_key, set()).update(clean_stems)
        normalized_dirty_members = {k: frozenset(v) for k, v in staged.items()}

    dirty_sub_set: frozenset[str] | None = (
        frozenset(s.strip() for s in dirty_subworkflows if s and s.strip())
        if dirty_subworkflows is not None
        else None
    )

    workflow_targets: list[tuple[Path, dict[str, frozenset[str]] | None]] = []
    if normalized_dirty_members is None or normalized_dirty_members:
        workflow_targets.append((session_root, normalized_dirty_members))
    subworkflows_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    all_ok = True
    if subworkflows_root.is_dir() and (dirty_sub_set is None or dirty_sub_set):
        try:
            for child_dir in sorted(subworkflows_root.iterdir()):
                if not child_dir.is_dir():
                    continue
                if dirty_sub_set is not None and child_dir.name not in dirty_sub_set:
                    continue
                workflow_targets.append((child_dir.resolve(), None))
        except OSError as error:
            logger.warning("Failed to list subworkflows under {}: {}", subworkflows_root, error)
            all_ok = False

    for target_dir, member_filter in workflow_targets:
        harnesses_root = (
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
        )
        for harness_key, storage_subdir in HARNESS_STORAGE_DIRS.items():
            if member_filter is not None:
                stems_for_harness = member_filter.get(storage_subdir)
                if not stems_for_harness:
                    continue
            else:
                stems_for_harness = None
            if harness_key == "codex" or (harnesses_root / storage_subdir).is_dir():
                try:
                    if (
                        get_agent_runtime_class(harness_key).snapshot_portable_storage(
                            target_dir,
                            member_stems=stems_for_harness,
                        )
                        is False
                    ):
                        all_ok = False
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                    logger.warning(
                        "Failed to snapshot portable {} storage for {}: {}",
                        harness_key,
                        target_dir,
                        error,
                    )
                    all_ok = False

    if (
        stamp_marker
        and all_ok
        and (root_runtime / WorkflowConfig.SESSION_RECORD_NAME).is_file()
        and not root_marker.is_file()
    ):
        try:
            write_private_text(
                root_marker,
                json.dumps(
                    {"host_location": f"{current_host_name()}:{session_root}"},
                    ensure_ascii=False,
                )
                + "\n",
            )
        except OSError as error:
            logger.warning(
                "Failed to write {} for {}: {}", HOST_LOCATION_MARKER_NAME, session_root, error
            )
            all_ok = False
    return all_ok


# ------------------------------------------------------------------
# Stage helpers: atomic directory staging and portable source signatures
# ------------------------------------------------------------------


def write_portable_baseline_meta(
    meta_path: Path,
    *,
    resolved_source: Path,
    settled_mature: bool,
    record_mtime_ns: int,
    signature: list[int],
) -> bool:
    """Persist `<session>/runtime/.portable-baseline.json` metadata, returning `True` on success."""
    try:
        meta_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            meta_path,
            json.dumps(
                {
                    "source": str(resolved_source),
                    "settled_mature": settled_mature,
                    "record_mtime_ns": record_mtime_ns,
                    "signature": signature,
                },
                ensure_ascii=False,
            )
            + "\n",
        )
        return True
    except OSError as error:
        logger.warning("Failed to persist portable baseline metadata {}: {}", meta_path, error)
        return False


def snapshot_builtin_task_data(source_task: Path, target_data_dir: Path) -> bool:
    """Copy declared packaged starter-task `data/` files into `<session>/runtime/task/data/` idempotently."""
    packaged_files = builtin_task_data_files(source_task)
    if not packaged_files:
        return True
    try:
        resolved_target = target_data_dir.resolve()
        for child in packaged_files:
            if child.parent.resolve() == resolved_target:
                continue
            destination = target_data_dir / child.name
            source_bytes = child.read_bytes()
            if (
                destination.is_file()
                and destination.stat().st_size == len(source_bytes)
                and destination.read_bytes() == source_bytes
            ):
                continue
            write_private_bytes(destination, source_bytes)
        return True
    except OSError as error:
        logger.warning(
            "Failed to snapshot starter-task data files for {} into {}: {}",
            source_task,
            target_data_dir,
            error,
        )
        return False


def collect_portable_excluded_roots(resolved_source: Path, session_root: Path) -> list[Path]:
    """Return ForeRSI session/output/cache roots that sit strictly inside `resolved_source`."""
    resolved_session = session_root.resolve()
    output_root = resolved_session.parent.resolve()
    candidates: list[Path] = [resolved_session, output_root]

    record_file = (
        resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_file.is_file():
            raw_record = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(raw_record, dict):
                saved_cache = raw_record.get("cache_dir")
                if (
                    isinstance(saved_cache, str)
                    and saved_cache.strip()
                    and (expanded_cache := safe_expanduser(saved_cache)) is not None
                ):
                    candidates.append(expanded_cache.resolve())
    sibling_cache = (output_root.parent / "cache").resolve()
    if any((sibling_cache / subdir).exists() for subdir in ("repos", "workflows", "build", "envs")):
        candidates.append(sibling_cache)

    excluded_roots: list[Path] = []
    for candidate_root in candidates:
        if (
            candidate_root != resolved_source
            and is_inside(candidate_root, resolved_source)
            and candidate_root not in excluded_roots
        ):
            excluded_roots.append(candidate_root)
    return excluded_roots


def copy_portable_directory_atomic(
    source_directory: Path,
    target_directory: Path,
    *,
    session_root: Path,
    replace_existing: bool,
    mark_git_pointer: bool,
) -> Path | None:
    """Atomically snapshot `source_directory` into `target_directory`, honoring `.gitignore` and exclusions."""
    staging_parent: Path | None = None
    resolved_source = source_directory
    try:
        resolved_source = source_directory.expanduser().resolve()
        excluded_roots = collect_portable_excluded_roots(resolved_source, session_root)
        relative_files = list_non_ignored_workspace_files(
            resolved_source,
            skipped_dirs=PORTABLE_WORKFLOW_IGNORE,
            excluded_roots=excluded_roots,
        )
        target_directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging_parent = Path(
            tempfile.mkdtemp(
                prefix=f".stage-{target_directory.name}-",
                dir=str(target_directory.parent),
            )
        )
        staged_target = staging_parent / target_directory.name
        staged_target.mkdir(mode=0o700, parents=True, exist_ok=True)
        for relative_posix in relative_files:
            source_file = resolved_source / relative_posix
            if source_file.is_symlink() or not source_file.is_file():
                continue
            destination_file = staged_target / relative_posix
            destination_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copy2(source_file, destination_file)
        if mark_git_pointer:
            write_private_text(
                staged_target / ".git",
                "gitdir: ./portable-external-baseline\n",
            )
        previous_backup: Path | None = None
        if target_directory.exists():
            if not replace_existing:
                return None
            previous_backup = staging_parent / f".previous-{target_directory.name}"
            replace_path(target_directory, previous_backup)
        try:
            replace_path(staged_target, target_directory)
        except OSError:
            if (
                previous_backup is not None
                and previous_backup.exists()
                and not target_directory.exists()
            ):
                try:
                    replace_path(previous_backup, target_directory)
                except OSError as rollback_error:
                    logger.error(
                        "Failed to restore previous portable snapshot backup {} -> {}: {}",
                        previous_backup,
                        target_directory,
                        rollback_error,
                    )
            raise
        return target_directory
    except OSError as error:
        logger.warning(
            "Failed to snapshot portable directory {} -> {}: {}",
            resolved_source,
            target_directory,
            error,
        )
        return None
    finally:
        if staging_parent is not None:
            remove_directory_tree(staging_parent, ignore_errors=True)


def baseline_record_mtime(session_root: Path) -> int:
    """Return `mtime_ns` of `<session>/explorations/0-*/record.md` (or `0` when absent)."""
    explorations_dir = session_root / "explorations"
    if not explorations_dir.is_dir():
        return 0
    with suppress(OSError):
        for entry in explorations_dir.iterdir():
            if entry.is_dir() and (entry.name == "0" or entry.name.startswith("0-")):
                record_md = entry / "record.md"
                if record_md.is_file():
                    return int(record_md.stat().st_mtime_ns)
    return 0


def compute_portable_source_signature(
    resolved_source: Path,
    *,
    session_root: Path,
) -> list[int] | None:
    """Compute `[file_count, total_bytes, xor_digest]` across portable `#0` files, or `None` on I/O error."""
    excluded_roots = collect_portable_excluded_roots(resolved_source, session_root)
    try:
        relative_files = list_non_ignored_workspace_files(
            resolved_source,
            skipped_dirs=PORTABLE_WORKFLOW_IGNORE,
            excluded_roots=excluded_roots,
        )
    except OSError as error:
        logger.warning("Failed to list portable source files under {}: {}", resolved_source, error)
        return None
    file_count = 0
    total_bytes = 0
    digest = 0
    for relative_posix in relative_files:
        candidate = resolved_source / relative_posix
        try:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            stat = candidate.stat()
        except OSError as error:
            logger.warning(
                "Failed to stat portable source file {} during signature computation: {}",
                candidate,
                error,
            )
            return None
        file_count += 1
        total_bytes += int(stat.st_size)
        path_hash = sum(
            (index + 1) * ord(character) for index, character in enumerate(relative_posix)
        )
        digest ^= (
            (int(stat.st_mtime_ns) * 1_000_003) ^ (int(stat.st_size) * 97_531) ^ path_hash
        ) & ((1 << 63) - 1)
    return [file_count, total_bytes, digest]
