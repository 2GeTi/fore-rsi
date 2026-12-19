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
import os
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import closing, suppress
from pathlib import Path

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import WorkflowConfig
from forersi.utils.paths import (
    remove_directory_tree,
    replace_path,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.git_lineage import snapshot_portable_git_lineage
from forersi.workflow_runtimes.session_location import (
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
from forersi.workflow_runtimes.starter_tasks import builtin_task_data_files

__all__ = [
    "snapshot_active_workflow_overlay",
    "snapshot_external_baseline_workspace",
    "snapshot_portable_harness_storage",
    "snapshot_portable_session_assets",
]

PORTABLE_WORKFLOW_IGNORE = (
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
)


def snapshot_portable_session_assets(
    session_directory: Path,
    *,
    task_path: Path | None = None,
    workflow_spec: str | None = None,
) -> None:
    """Snapshot external `task_path` and directory-based `workflow_spec` inside `<session>/runtime/`."""
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    if task_path is not None:
        source_task = task_path.expanduser()
        portable_task = runtime_directory / "task" / PORTABLE_TASK_FILENAME
        if source_task.is_file():
            with suppress(OSError):
                if not portable_task.is_file() or source_task.resolve() != portable_task.resolve():
                    portable_task.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(
                        portable_task,
                        source_task.read_text(encoding="utf-8"),
                        newline="\n",
                    )
            snapshot_builtin_task_data(source_task, portable_task.parent / "data")

    if workflow_spec:
        spec_directory = resolve_local_workflow_spec_dir(workflow_spec)
        if spec_directory is not None and not is_inside(spec_directory, session_root):
            portable_workflow = runtime_directory / PORTABLE_WORKFLOW_DIR_NAME
            copy_portable_directory_atomic(
                spec_directory,
                portable_workflow,
                session_root=session_root,
                replace_existing=True,
                mark_git_pointer=False,
            )

    snapshot_active_workflow_overlay(session_root)
    snapshot_external_baseline_workspace(session_root)
    snapshot_portable_git_lineage(session_root)
    snapshot_portable_harness_storage(session_root)
    with suppress(OSError):
        runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            runtime_directory / HOST_LOCATION_MARKER_NAME,
            json.dumps(
                {"host_location": f"{current_host_name()}:{session_root}"},
                ensure_ascii=False,
            )
            + "\n",
        )


def snapshot_active_workflow_overlay(session_directory: Path) -> Path | None:
    """Snapshot an external `.workflow-switch` `active_workflow.json` directory into `runtime/portable_active_workflow`."""
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = runtime_directory / "active_workflow.json"
    portable_active = runtime_directory / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    if not active_path.is_file():
        return None
    try:
        payload = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_effective_dir = (
        str(payload.get("workflow_dir") or "").strip()
        if payload.get("status") == "active"
        else str(payload.get("fallback_dir") or "").strip()
    )
    spec_directory = resolve_local_workflow_spec_dir(raw_effective_dir)
    if spec_directory is None or is_inside(spec_directory, session_root):
        if portable_active.exists():
            remove_directory_tree(portable_active, ignore_errors=True)
        return None
    return copy_portable_directory_atomic(
        spec_directory,
        portable_active,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=False,
    )


def snapshot_external_baseline_workspace(
    session_directory: Path,
    *,
    force: bool = False,
) -> Path | None:
    """Stage or refresh an external `#0` `code_workspace_path` into `workspaces/0-portable`.

    Refreshes `0-portable` whenever `#0` is reworked in-node or transitions to `status == 'mature'`,
    then short-circuits in O(1) once `#0` is settled as `'mature'` unless `#0`'s record changes.
    """
    session_root = session_directory.resolve()
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return None
    raw_baseline_path = ""
    baseline_status = ""
    with (
        suppress(sqlite3.Error),
        closing(sqlite3.connect(database_path, timeout=5.0)) as connection,
    ):
        row = connection.execute(
            "SELECT status, code_workspace_path FROM explorations WHERE exploration_id = '0'"
        ).fetchone()
        if row:
            baseline_status = str(row[0] or "").strip()
            if row[1]:
                raw_baseline_path = str(row[1]).strip()
    if not raw_baseline_path:
        return None
    source_directory = Path(raw_baseline_path).expanduser()
    if not source_directory.is_dir() or is_inside(source_directory, session_root):
        return None

    resolved_source = source_directory.resolve()
    portable_target = (
        session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
    )
    meta_path = session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_BASELINE_META_NAME
    baseline_record_mtime_ns = baseline_record_mtime(session_root)
    saved_meta: dict[str, object] = {}
    if meta_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed_meta, dict):
                saved_meta = parsed_meta

    if (
        not force
        and portable_target.is_dir()
        and baseline_status == "mature"
        and saved_meta.get("settled_mature") is True
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("record_mtime_ns") == baseline_record_mtime_ns
    ):
        return None

    current_signature = compute_portable_source_signature(
        resolved_source,
        session_root=session_root,
    )
    if (
        portable_target.is_dir()
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("signature") == current_signature
    ):
        if baseline_status == "mature" and saved_meta.get("settled_mature") is not True:
            with suppress(OSError):
                meta_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_private_text(
                    meta_path,
                    json.dumps(
                        {
                            "source": str(resolved_source),
                            "settled_mature": True,
                            "record_mtime_ns": baseline_record_mtime_ns,
                            "signature": current_signature,
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                )
        return None

    copied = copy_portable_directory_atomic(
        resolved_source,
        portable_target,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=(resolved_source / ".git").exists(),
    )
    if copied is not None:
        with suppress(OSError):
            meta_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(
                meta_path,
                json.dumps(
                    {
                        "source": str(resolved_source),
                        "settled_mature": baseline_status == "mature",
                        "record_mtime_ns": baseline_record_mtime_ns,
                        "signature": current_signature,
                    },
                    ensure_ascii=False,
                )
                + "\n",
            )
    return copied


def snapshot_portable_harness_storage(session_directory: Path) -> None:
    """Snapshot external native CLI transcripts into `session_directory` and any child `subworkflows/*`."""
    session_root = session_directory.resolve()
    root_runtime = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    root_marker = root_runtime / HOST_LOCATION_MARKER_NAME
    if (root_runtime / WorkflowConfig.SESSION_RECORD_NAME).is_file() and not root_marker.is_file():
        with suppress(OSError):
            write_private_text(
                root_marker,
                json.dumps(
                    {"host_location": f"{current_host_name()}:{session_root}"},
                    ensure_ascii=False,
                )
                + "\n",
            )
    workflow_targets = [session_root]
    subworkflows_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if subworkflows_root.is_dir():
        with suppress(OSError):
            for child_dir in sorted(subworkflows_root.iterdir()):
                if child_dir.is_dir():
                    workflow_targets.append(child_dir.resolve())

    for target_dir in workflow_targets:
        harnesses_root = (
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
        )
        for harness_key, storage_subdir in HARNESS_STORAGE_DIRS.items():
            if harness_key == "codex" or (harnesses_root / storage_subdir).is_dir():
                with suppress(Exception):
                    get_agent_runtime_class(harness_key).snapshot_portable_storage(target_dir)


def snapshot_builtin_task_data(source_task: Path, target_data_dir: Path) -> None:
    """Copy declared packaged starter-task `data/` files into `<session>/runtime/task/data/` idempotently.

    Scoped strictly to declared packaged starter files (`builtin_task_data_files`) so arbitrary
    user `data/` files are never copied, and skips files whose contents already match on disk.
    """
    packaged_files = builtin_task_data_files(source_task)
    if not packaged_files:
        return
    with suppress(OSError):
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


def collect_portable_excluded_roots(resolved_source: Path, session_root: Path) -> list[Path]:
    """Return ForeRSI session/output/cache roots that sit strictly inside `resolved_source`."""
    resolved_session = session_root.resolve()
    candidates: list[Path] = [resolved_session]
    output_root = resolved_session.parent.resolve()
    candidates.append(output_root)

    record_file = (
        resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_file.is_file():
            raw_record = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(raw_record, dict):
                saved_cache = raw_record.get("cache_dir")
                if isinstance(saved_cache, str) and saved_cache.strip():
                    candidates.append(Path(saved_cache).expanduser().resolve())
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
    """Atomically snapshot `source_directory` into `target_directory`, honoring `.gitignore` and excluding nested ForeRSI `outputs/`/`cache/`."""
    resolved_source = source_directory.expanduser().resolve()
    excluded_roots = collect_portable_excluded_roots(resolved_source, session_root)

    ignored_names = frozenset(PORTABLE_WORKFLOW_IGNORE)
    relative_files = enumerate_portable_relative_files(
        resolved_source,
        excluded_roots=excluded_roots,
        ignored_names=ignored_names,
    )

    staging_parent: Path | None = None
    try:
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
            with suppress(OSError):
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
                with suppress(OSError):
                    replace_path(previous_backup, target_directory)
            raise
        return target_directory
    except OSError:
        return None
    finally:
        if staging_parent is not None:
            remove_directory_tree(staging_parent, ignore_errors=True)


def enumerate_portable_relative_files(
    resolved_source: Path,
    *,
    excluded_roots: list[Path],
    ignored_names: frozenset[str],
) -> list[str]:
    """Return sorted relative POSIX file paths under `resolved_source`, honoring `.gitignore` and `excluded_roots`."""
    if (resolved_source / ".git").exists():
        with suppress(OSError, subprocess.SubprocessError):
            listed_process = subprocess.run(
                [
                    "git",
                    "-C",
                    str(resolved_source),
                    "ls-files",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                    "-z",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if listed_process.returncode == 0:
                selected_git_paths: list[str] = []
                seen_paths: set[str] = set()
                for raw_entry in listed_process.stdout.split(b"\x00"):
                    if not raw_entry:
                        continue
                    relative_posix = raw_entry.decode("utf-8", errors="surrogateescape").replace(
                        "\\", "/"
                    )
                    if relative_posix in seen_paths:
                        continue
                    parts = relative_posix.split("/")
                    if any(part in ("", ".", "..") or part in ignored_names for part in parts):
                        continue
                    candidate_file = resolved_source / relative_posix
                    if candidate_file.is_symlink() or not candidate_file.is_file():
                        continue
                    if any(is_inside(candidate_file, excluded) for excluded in excluded_roots):
                        continue
                    seen_paths.add(relative_posix)
                    selected_git_paths.append(relative_posix)
                selected_git_paths.sort()
                return selected_git_paths

    walked_paths: list[str] = []
    with suppress(OSError):
        for walk_root, directory_names, file_names in os.walk(resolved_source, followlinks=False):
            current_root = Path(walk_root)
            if any(is_inside(current_root, excluded) for excluded in excluded_roots):
                directory_names[:] = []
                continue
            directory_names[:] = [
                directory_name
                for directory_name in sorted(directory_names)
                if directory_name not in ignored_names
                and not (current_root / directory_name).is_symlink()
                and not any(
                    is_inside(current_root / directory_name, excluded)
                    for excluded in excluded_roots
                )
            ]
            for file_name in sorted(file_names):
                if file_name in ignored_names:
                    continue
                candidate_file = current_root / file_name
                if candidate_file.is_symlink():
                    continue
                if any(is_inside(candidate_file, excluded) for excluded in excluded_roots):
                    continue
                walked_paths.append(candidate_file.relative_to(resolved_source).as_posix())
    return walked_paths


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
) -> list[int]:
    """Compute `[file_count, total_bytes, xor_digest]` across portable `#0` files during baseline setup."""
    excluded_roots = collect_portable_excluded_roots(resolved_source, session_root)
    relative_files = enumerate_portable_relative_files(
        resolved_source,
        excluded_roots=excluded_roots,
        ignored_names=frozenset(PORTABLE_WORKFLOW_IGNORE),
    )
    file_count = 0
    total_bytes = 0
    digest = 0
    for relative_posix in relative_files:
        candidate = resolved_source / relative_posix
        with suppress(OSError):
            if candidate.is_symlink() or not candidate.is_file():
                continue
            stat = candidate.stat()
            file_count += 1
            total_bytes += int(stat.st_size)
            path_hash = sum(
                (index + 1) * ord(character) for index, character in enumerate(relative_posix)
            )
            digest ^= (
                (int(stat.st_mtime_ns) * 1_000_003) ^ (int(stat.st_size) * 97_531) ^ path_hash
            ) & ((1 << 63) - 1)
    return [file_count, total_bytes, digest]
