# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous live portable snapshots keeping `<output_dir>/<session>/` self-contained on disk."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
from collections.abc import Sequence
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
    AGENT_ACCESSIBLE_DIR_MODE,
    remove_directory_tree,
    replace_path,
    safe_expanduser,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import is_pid_alive
from forersi.workflow_runtimes.exploration_pool.git_lineage import snapshot_portable_git_lineage
from forersi.workflow_runtimes.exploration_pool.starter_tasks import builtin_task_data_files
from forersi.workflow_runtimes.workspaces.provisioning import list_non_ignored_workspace_files

__all__ = [
    "snapshot_active_workflow_overlay",
    "snapshot_external_baseline_workspace",
    "snapshot_portable_harness_storage",
    "snapshot_portable_session_assets",
]

_PORTABLE_WORKFLOW_META_NAME = ".portable-workflow.json"
_PORTABLE_ACTIVE_WORKFLOW_META_NAME = ".portable-active-workflow.json"
_STAGE_PID_RE = re.compile(r"-p(\d+)-")
_ACTIVE_STAGING_LOCK = threading.Lock()
_ACTIVE_STAGING_DIRS: set[Path] = set()

# Untracked/non-Git cache directories skipped during portable snapshots.
# Git-tracked files inside `build/`, `target/`, or `dist/` are ALWAYS preserved (#35).
_UNTRACKED_SNAPSHOT_IGNORE = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
        "target",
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
) -> None:
    """Snapshot external `--task`, `--workflow`, overlay, `#0`, Git lineage, and CLI transcripts.

    Only stamps `.host-location.json` when every requested write succeeds so write failures never
    freeze a half-snapshotted session (#52).
    """
    session_root = session_directory.resolve()
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    snapshot_ok = True

    if task_path is not None:
        source_task = safe_expanduser(task_path)
        portable_task = runtime_dir / "task" / PORTABLE_TASK_FILENAME
        if source_task.is_file():
            try:
                if not portable_task.is_file() or source_task.resolve() != portable_task.resolve():
                    portable_task.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(
                        portable_task,
                        source_task.read_text(encoding="utf-8"),
                        newline="\n",
                    )
                _snapshot_builtin_task_data(source_task, portable_task.parent / "data")
            except OSError as error:
                logger.warning("Failed to snapshot task file {}: {}", source_task, error)
                snapshot_ok = False

    if workflow_spec:
        spec_dir = resolve_local_workflow_spec_dir(workflow_spec)
        if spec_dir is not None and not is_inside(spec_dir, session_root):
            portable_workflow = runtime_dir / PORTABLE_WORKFLOW_DIR_NAME
            _, workflow_ok = _sync_portable_workflow_directory(
                spec_dir,
                portable_workflow,
                session_root=session_root,
                meta_path=runtime_dir / _PORTABLE_WORKFLOW_META_NAME,
            )
            snapshot_ok &= workflow_ok

    _, overlay_ok = _snapshot_active_workflow_overlay_checked(session_root)
    snapshot_ok &= overlay_ok
    _, baseline_ok = _snapshot_external_baseline_workspace_checked(session_root)
    snapshot_ok &= baseline_ok
    snapshot_ok &= snapshot_portable_git_lineage(session_root)
    snapshot_ok &= snapshot_portable_harness_storage(session_root)
    if snapshot_ok:
        _stamp_host_location_marker(runtime_dir, session_root)


def snapshot_active_workflow_overlay(session_directory: Path) -> Path | None:
    """Snapshot an external `runtime/active_workflow.json` workflow directory into `runtime/portable_active_workflow`."""
    copied, _ = _snapshot_active_workflow_overlay_checked(session_directory.resolve())
    return copied


def _snapshot_active_workflow_overlay_checked(session_root: Path) -> tuple[Path | None, bool]:
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = runtime_dir / "active_workflow.json"
    portable_active = runtime_dir / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    meta_path = runtime_dir / _PORTABLE_ACTIVE_WORKFLOW_META_NAME
    if not active_path.is_file():
        return None, True
    try:
        payload = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        logger.warning("Failed to read active workflow overlay {}: {}", active_path, error)
        return None, False
    if not isinstance(payload, dict):
        return None, True
    raw_dir = str(
        payload.get("workflow_dir" if payload.get("status") == "active" else "fallback_dir") or ""
    ).strip()
    spec_dir = resolve_local_workflow_spec_dir(raw_dir)
    if spec_dir is None or is_inside(spec_dir, session_root):
        if portable_active.exists():
            remove_directory_tree(portable_active, ignore_errors=True)
        with suppress(OSError):
            meta_path.unlink(missing_ok=True)
        return None, True
    return _sync_portable_workflow_directory(
        spec_dir,
        portable_active,
        session_root=session_root,
        meta_path=meta_path,
    )


def snapshot_external_baseline_workspace(
    session_directory: Path,
    *,
    force: bool = False,
) -> Path | None:
    """Stage or refresh an external `#0` `code_workspace_path` into `workspaces/0-portable`."""
    copied, _ = _snapshot_external_baseline_workspace_checked(
        session_directory.resolve(), force=force
    )
    return copied


def _snapshot_external_baseline_workspace_checked(
    session_root: Path,
    *,
    force: bool = False,
) -> tuple[Path | None, bool]:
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
                raw_baseline_path = str(row[1] or "").strip()
    except sqlite3.Error as error:
        logger.warning("Failed to query #0 baseline in {}: {}", database_path, error)
        return None, False
    if not raw_baseline_path:
        return None, True
    source_dir = safe_expanduser(raw_baseline_path)
    if not source_dir.is_dir() or is_inside(source_dir, session_root):
        return None, True

    resolved_source = source_dir.resolve()
    portable_target = (
        session_root / WorkflowConfig.WORKSPACES_DIR_NAME / PORTABLE_BASELINE_WORKSPACE_NAME
    )
    meta_path = session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_BASELINE_META_NAME
    record_mtime_ns = _baseline_record_mtime(session_root)
    saved_meta: dict[str, object] = {}
    if meta_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                saved_meta = parsed

    if (
        not force
        and portable_target.is_dir()
        and baseline_status == "mature"
        and saved_meta.get("settled_mature") is True
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("record_mtime_ns") == record_mtime_ns
    ):
        return None, True

    signature, relative_files = _compute_portable_source_signature_and_files(
        resolved_source, session_root=session_root
    )
    if (
        portable_target.is_dir()
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("signature") == signature
    ):
        if baseline_status == "mature" and (
            saved_meta.get("settled_mature") is not True
            or saved_meta.get("record_mtime_ns") != record_mtime_ns
        ):
            meta_ok = _write_portable_baseline_meta(
                meta_path,
                resolved_source=resolved_source,
                settled_mature=True,
                record_mtime_ns=record_mtime_ns,
                signature=signature,
            )
            return None, meta_ok
        return None, True

    copied = _copy_portable_directory_atomic(
        resolved_source,
        portable_target,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=(resolved_source / ".git").exists(),
        relative_files=relative_files,
    )
    if copied is None:
        return None, False
    meta_ok = _write_portable_baseline_meta(
        meta_path,
        resolved_source=resolved_source,
        settled_mature=baseline_status == "mature",
        record_mtime_ns=record_mtime_ns,
        signature=signature,
    )
    return copied, meta_ok


def snapshot_portable_harness_storage(session_directory: Path) -> bool:
    """Snapshot external native CLI transcripts into `session_directory` and child `subworkflows/*`.

    Never stamps `.host-location.json` prematurely (#52); returns `False` if any snapshot fails.
    """
    session_root = session_directory.resolve()
    all_ok = True
    targets = [session_root]
    sub_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if sub_root.is_dir():
        try:
            targets.extend(c.resolve() for c in sorted(sub_root.iterdir()) if c.is_dir())
        except OSError as error:
            logger.warning("Failed listing subworkflows under {}: {}", sub_root, error)
            all_ok = False

    for target_dir in targets:
        harnesses_root = (
            target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
        )
        for harness_key, subdir in HARNESS_STORAGE_DIRS.items():
            if harness_key == "codex" or (harnesses_root / subdir).is_dir():
                try:
                    get_agent_runtime_class(harness_key).snapshot_portable_storage(target_dir)
                except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                    logger.warning(
                        "Failed to snapshot {} portable storage in {}: {}",
                        harness_key,
                        target_dir,
                        error,
                    )
                    all_ok = False
    return all_ok


# ------------------------------------------------------------------
# Stage helpers: Git-tracked-safe listing and atomic directory staging
# ------------------------------------------------------------------


def _stamp_host_location_marker(runtime_dir: Path, session_root: Path) -> bool:
    """Write `<session>/runtime/.host-location.json`, returning `False` on `OSError`."""
    try:
        runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            runtime_dir / HOST_LOCATION_MARKER_NAME,
            json.dumps(
                {"host_location": f"{current_host_name()}:{session_root}"}, ensure_ascii=False
            )
            + "\n",
        )
        return True
    except OSError as error:
        logger.warning(
            "Failed to stamp {} in {}: {}", HOST_LOCATION_MARKER_NAME, runtime_dir, error
        )
        return False


def _write_portable_baseline_meta(
    meta_path: Path,
    *,
    resolved_source: Path,
    settled_mature: bool,
    record_mtime_ns: int,
    signature: list[int],
) -> bool:
    """Persist `<session>/runtime/.portable-baseline.json` metadata, returning `False` on write failure."""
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
        logger.warning("Failed to write portable baseline metadata {}: {}", meta_path, error)
        return False


def _snapshot_builtin_task_data(source_task: Path, target_data_dir: Path) -> None:
    """Copy declared packaged starter-task `data/` files into `<session>/runtime/task/data/`."""
    packaged_files = builtin_task_data_files(source_task)
    if not packaged_files:
        return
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


def _collect_portable_excluded_roots(resolved_source: Path, session_root: Path) -> list[Path]:
    """Return ForeRSI session/output/cache roots that sit strictly inside `resolved_source`."""
    resolved_session = session_root.resolve()
    output_root = resolved_session.parent.resolve()
    candidates: list[Path] = [resolved_session, output_root]
    record_file = (
        resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_file.is_file():
            raw = json.loads(record_file.read_text(encoding="utf-8"))
            if (
                isinstance(raw, dict)
                and isinstance(raw.get("cache_dir"), str)
                and raw["cache_dir"].strip()
            ):
                candidates.append(safe_expanduser(raw["cache_dir"]).resolve())
    sibling_cache = (output_root.parent / "cache").resolve()
    if any((sibling_cache / s).exists() for s in ("repos", "workflows", "build", "envs")):
        candidates.append(sibling_cache)
    return list(
        dict.fromkeys(
            cand
            for cand in candidates
            if cand != resolved_source and is_inside(cand, resolved_source)
        )
    )


def _read_portable_meta(meta_path: Path) -> dict[str, object]:
    """Read a portable snapshot metadata JSON file, returning `{}` on miss or parse error."""
    if not meta_path.is_file():
        return {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return {}


def _sync_portable_workflow_directory(
    source_directory: Path,
    target_directory: Path,
    *,
    session_root: Path,
    meta_path: Path,
) -> tuple[Path | None, bool]:
    """Copy `source_directory` into `target_directory` only when its source signature changed."""
    resolved_source = safe_expanduser(source_directory).resolve()
    saved_meta = _read_portable_meta(meta_path)
    signature, relative_files = _compute_portable_source_signature_and_files(
        resolved_source, session_root=session_root
    )
    if (
        target_directory.is_dir()
        and (target_directory / "workflow.py").is_file()
        and saved_meta.get("source") == str(resolved_source)
        and saved_meta.get("signature") == signature
    ):
        return target_directory, True

    copied = _copy_portable_directory_atomic(
        resolved_source,
        target_directory,
        session_root=session_root,
        replace_existing=True,
        mark_git_pointer=False,
        relative_files=relative_files,
    )
    if copied is None:
        return None, False
    try:
        meta_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            meta_path,
            json.dumps(
                {"source": str(resolved_source), "signature": signature},
                ensure_ascii=False,
            )
            + "\n",
        )
        return copied, True
    except OSError as error:
        logger.warning("Failed to write portable workflow metadata {}: {}", meta_path, error)
        return copied, False


def _prune_orphaned_staging_dirs(parent_dir: Path, *, target_name: str) -> None:
    """Remove leftover `.stage-<target_name>-*` directories from prior crashed/SIGKILL runs."""
    if not parent_dir.is_dir():
        return
    prefix = f".stage-{target_name}-"
    current_pid = os.getpid()
    with suppress(OSError):
        entries = list(parent_dir.iterdir())
    for entry in entries:
        if not entry.name.startswith(prefix) or entry.is_symlink() or not entry.is_dir():
            continue
        with suppress(OSError):
            resolved = entry.resolve()
            with _ACTIVE_STAGING_LOCK:
                if resolved in _ACTIVE_STAGING_DIRS:
                    continue
            pid_match = _STAGE_PID_RE.search(entry.name[len(prefix) - 1 :])
            if pid_match is not None:
                owner_pid = int(pid_match.group(1))
                if owner_pid != current_pid and is_pid_alive(owner_pid):
                    continue
            remove_directory_tree(entry, ignore_errors=True)


def _copy_portable_directory_atomic(
    source_directory: Path,
    target_directory: Path,
    *,
    session_root: Path,
    replace_existing: bool,
    mark_git_pointer: bool,
    relative_files: Sequence[str] | None = None,
) -> Path | None:
    """Atomically snapshot `source_directory` into `target_directory`, honoring Git tracking."""
    resolved_source = safe_expanduser(source_directory).resolve()
    if relative_files is None:
        excluded_roots = _collect_portable_excluded_roots(resolved_source, session_root)
        relative_files = list_non_ignored_workspace_files(
            resolved_source,
            skipped_dirs=_UNTRACKED_SNAPSHOT_IGNORE,
            excluded_roots=excluded_roots,
            use_git_ls_files=True,
        )

    staging_parent: Path | None = None
    resolved_staging: Path | None = None
    try:
        target_directory.parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
        _prune_orphaned_staging_dirs(target_directory.parent, target_name=target_directory.name)
        staging_parent = (
            target_directory.parent
            / f".stage-{target_directory.name}-p{os.getpid()}-{secrets.token_hex(6)}"
        )
        staging_parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, exist_ok=False)
        resolved_staging = staging_parent.resolve()
        with _ACTIVE_STAGING_LOCK:
            _ACTIVE_STAGING_DIRS.add(resolved_staging)
        staged = staging_parent / target_directory.name
        staged.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
        for rel_posix in relative_files:
            src_file = resolved_source / rel_posix
            if src_file.is_symlink() or not src_file.is_file():
                continue
            dst_file = staged / rel_posix
            dst_file.parent.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
        if mark_git_pointer:
            write_private_text(staged / ".git", "gitdir: ./portable-external-baseline\n")
        backup: Path | None = None
        if target_directory.exists():
            if not replace_existing:
                return None
            backup = staging_parent / f".previous-{target_directory.name}"
            replace_path(target_directory, backup)
        try:
            replace_path(staged, target_directory)
        except OSError:
            if backup is not None and backup.exists() and not target_directory.exists():
                with suppress(OSError):
                    replace_path(backup, target_directory)
            raise
        return target_directory
    except OSError as error:
        logger.warning("Failed to snapshot {} to {}: {}", resolved_source, target_directory, error)
        return None
    finally:
        if staging_parent is not None:
            remove_directory_tree(staging_parent, ignore_errors=True)
        if resolved_staging is not None:
            with _ACTIVE_STAGING_LOCK:
                _ACTIVE_STAGING_DIRS.discard(resolved_staging)


def _baseline_record_mtime(session_root: Path) -> int:
    """Return `mtime_ns` of `<session>/explorations/0/record.md` (or `0` when absent)."""
    record_md = session_root / "explorations" / "0" / "record.md"
    with suppress(OSError):
        if record_md.is_file():
            return int(record_md.stat().st_mtime_ns)
    return 0


def _compute_portable_source_signature_and_files(
    resolved_source: Path, *, session_root: Path
) -> tuple[list[int], list[str]]:
    """Return `([file_count, total_bytes, xor_digest], relative_files)` across portable files."""
    excluded_roots = _collect_portable_excluded_roots(resolved_source, session_root)
    relative_files = list_non_ignored_workspace_files(
        resolved_source,
        skipped_dirs=_UNTRACKED_SNAPSHOT_IGNORE,
        excluded_roots=excluded_roots,
        use_git_ls_files=True,
    )
    file_count = total_bytes = digest = 0
    for rel_posix in relative_files:
        candidate = resolved_source / rel_posix
        with suppress(OSError):
            if candidate.is_symlink() or not candidate.is_file():
                continue
            st = candidate.stat()
            file_count += 1
            total_bytes += int(st.st_size)
            path_hash = sum((idx + 1) * ord(ch) for idx, ch in enumerate(rel_posix))
            digest ^= (
                (int(st.st_mtime_ns) * 1_000_003) ^ (int(st.st_size) * 97_531) ^ path_hash
            ) & ((1 << 63) - 1)
    return [file_count, total_bytes, digest], relative_files
