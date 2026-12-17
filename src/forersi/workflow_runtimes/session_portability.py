# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-machine session directory relocation, portable asset snapshots, and `.tar.gz` export/import.

Ensures any `<output_dir>/<session>/` directory remains self-contained and location-independent:
- External `--task` Markdown files and external directory-based `--workflow` specs are snapshotted
  into `<session>/runtime/` when written so moving the session directory alone never orphans them.
- Moving `<session>/` across machines, OS users, or filesystems (via `scp`/`rsync` or
  `forersi export` / `forersi import`) automatically rebases `runtime/workflow.json`,
  `runtime/active_workflow.json`, `runtime/subworkflows.json`, `explorations/lineage.sqlite3`
  `code_workspace_path` entries, dangling `workspaces/*/.git` worktree pointers, and missing
  host-local CLI conversation bindings in place on first open.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes import HARNESS_STORAGE_DIRS, get_agent_runtime_class
from forersi.config import WorkflowConfig
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_ignored_fingerprint_rel_path,
    same_directory,
)

__all__ = [
    "export_session_archive",
    "import_session_archive",
    "is_directory_usable_for_cache",
    "rebase_relocated_session_directory",
    "rebase_task_file_path",
    "rebase_workflow_spec",
    "rebase_workspace_path_string",
    "snapshot_portable_session_assets",
]

HOST_LOCATION_MARKER_NAME = ".host-location.json"
PORTABLE_TASK_FILENAME = "source_task.md"
PORTABLE_WORKFLOW_DIR_NAME = "portable_workflow"
PORTABLE_WORKFLOW_IGNORE = (".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
TRANSIENT_ARCHIVE_NAMES = frozenset(
    {
        HOST_LOCATION_MARKER_NAME,
        ".resume-request",
        ".stop-request",
        ".workflow-switch",
        ".coordinator-prompts.jsonl",
        "__pycache__",
    }
)
WORKSPACES_SEGMENT_RE = re.compile(r"(?:^|[/\\])workspaces[/\\]([^/\\]+)$")
REPOS_WORKTREE_RE = re.compile(r"[/\\]repos[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$")
SESSION_WORKTREE_RE = re.compile(
    r"[/\\]workspaces[/\\]([^/\\]+)[/\\]\.git[/\\]worktrees[/\\]([^/\\]+)$"
)


def export_session_archive(
    session_name: str,
    output_dir: Path,
    *,
    archive_path: Path | None = None,
) -> Path:
    """Package `<output_dir>/<session_name>` into a self-contained portable `.tar.gz` bundle.

    Export flow:
        resolve `<output_dir>/<session_name>/runtime/workflow.json`
            --> `snapshot_portable_session_assets` (`source_task.md`, `portable_workflow/`)
            --> stream filtered `.tar.gz` into sibling temporary file (omitting locks & markers)
            --> atomic `replace_path` onto `destination_archive`
    """
    # Break import cycle with `sessions.manager` -> `workflow_runtimes.workflow_runner`.
    from forersi.sessions.manager import resolve_session_storage
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    resolved_output = resolve_session_storage(session_name, output_dir)
    session_directory = WorkflowRunner.session_directory(resolved_output, session_name).resolve()
    record_file = WorkflowRunner.session_record_path(resolved_output, session_name)
    if not record_file.is_file():
        raise ValueError(f"Session {session_name!r} was not found.")

    raw_record = json.loads(record_file.read_text(encoding="utf-8"))
    raw_task = raw_record.get("task")
    raw_workflow_spec = raw_record.get("workflow_spec")
    snapshot_portable_session_assets(
        session_directory,
        task_path=Path(raw_task) if isinstance(raw_task, str) and raw_task else None,
        workflow_spec=(
            str(raw_workflow_spec)
            if isinstance(raw_workflow_spec, str) and raw_workflow_spec
            else None
        ),
    )

    destination_archive = (
        archive_path.expanduser().resolve()
        if archive_path is not None
        else (Path.cwd() / f"{session_name}.forersi.tar.gz").resolve()
    )
    if is_inside(destination_archive, session_directory):
        raise ValueError(
            "Export archive path must lie outside the session directory being exported."
        )
    destination_archive.parent.mkdir(parents=True, exist_ok=True)

    def filter_archive_member(tar_member: tarfile.TarInfo) -> tarfile.TarInfo | None:
        base_name = Path(tar_member.name).name
        if (
            base_name in TRANSIENT_ARCHIVE_NAMES
            or base_name.startswith(".stop-")
            or base_name.endswith(".lock")
        ):
            return None
        if tar_member.issym() or tar_member.islnk():
            return None
        return tar_member

    with tempfile.NamedTemporaryFile(
        prefix=f".{destination_archive.name}.",
        suffix=".tmp",
        dir=str(destination_archive.parent),
        delete=False,
    ) as temp_handle:
        temp_archive_path = Path(temp_handle.name)
    try:
        with tarfile.open(temp_archive_path, mode="w:gz") as archive:
            archive.add(session_directory, arcname=session_name, filter=filter_archive_member)
        replace_path(temp_archive_path, destination_archive)
    except BaseException:
        with suppress(OSError):
            temp_archive_path.unlink(missing_ok=True)
        raise
    return destination_archive


def import_session_archive(
    archive_path: Path,
    output_dir: Path,
    *,
    session_name: str | None = None,
    cache_dir: Path | None = None,
) -> tuple[str, Path]:
    """Extract a `.forersi.tar.gz` session archive into `output_dir`, rebase paths, and bind storage.

    Import flow:
        validate `.tar.gz` entries (single root folder, zero traversal/symlinks)
            --> acquire `session_startup(target_name)` & check existing disk/SQLite bindings
            --> extract into temporary staging directory & verify `runtime/workflow.json`
            --> atomic `replace_path` onto `<output_dir>/<target_name>`
            --> `rebase_relocated_session_directory(..., force=True)` + `bind_session_storage`
    """
    # Break import cycle with `sessions.manager` -> `workflow_runtimes.workflow_runner`.
    from forersi.sessions.manager import (
        bind_session_storage,
        read_session_bindings,
        session_startup,
        unbind_session_storage,
    )

    source_archive = archive_path.expanduser().resolve()
    if not source_archive.is_file():
        raise ValueError(f"Archive file not found: {source_archive}")

    output_root = output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(source_archive, mode="r:*") as archive:
        archive_members = archive.getmembers()
        if not archive_members:
            raise ValueError(f"Archive {source_archive} is empty.")
        top_roots: set[str] = set()
        for archive_member in archive_members:
            relative_parts = Path(archive_member.name).parts
            if (
                not relative_parts
                or Path(archive_member.name).is_absolute()
                or ".." in relative_parts
                or archive_member.issym()
                or archive_member.islnk()
                or not (archive_member.isfile() or archive_member.isdir())
            ):
                raise ValueError(
                    f"Unsafe or unsupported archive entry in {source_archive}: {archive_member.name!r}"
                )
            top_roots.add(relative_parts[0])
        if len(top_roots) != 1:
            raise ValueError(
                f"Expected a single root session folder inside {source_archive}, found {sorted(top_roots)}."
            )
        archive_root_name = next(iter(top_roots))
        target_name = session_name or archive_root_name
        if target_name in {"", ".", ".."} or Path(target_name).name != target_name:
            raise ValueError(f"Invalid session name: {target_name!r}")

        target_directory = (output_root / target_name).resolve()
        with session_startup(target_name):
            if target_directory.exists():
                raise ValueError(
                    f"Session {target_name!r} already exists at {target_directory}; "
                    "pass '--session <new-name>' or delete the existing session first."
                )
            bound_output = read_session_bindings().get(target_name)
            if bound_output is not None and bound_output.resolve() != output_root:
                bound_session_dir = bound_output.resolve() / target_name
                if bound_session_dir.exists():
                    raise ValueError(
                        f"Session {target_name!r} is already bound to {bound_output}; "
                        "pass '--session <new-name>' or delete the existing session first."
                    )
                unbind_session_storage(target_name, bound_output)

            staging_parent = Path(
                tempfile.mkdtemp(prefix=f".import-{target_name}-", dir=str(output_root))
            )
            try:
                for archive_member in archive_members:
                    relative_subpath = Path(*Path(archive_member.name).parts[1:])
                    destination_path = (staging_parent / target_name / relative_subpath).resolve()
                    if not is_inside(destination_path, staging_parent):
                        raise ValueError(
                            f"Archive path escapes staging root: {archive_member.name!r}"
                        )
                    if archive_member.isdir():
                        destination_path.mkdir(parents=True, exist_ok=True)
                    elif archive_member.isfile():
                        destination_path.parent.mkdir(parents=True, exist_ok=True)
                        extracted_stream = archive.extractfile(archive_member)
                        if extracted_stream is not None:
                            with extracted_stream, destination_path.open("wb") as output_handle:
                                shutil.copyfileobj(extracted_stream, output_handle)
                            with suppress(OSError):
                                os.chmod(destination_path, archive_member.mode & 0o777)
                staged_session = staging_parent / target_name
                if not (
                    staged_session
                    / WorkflowConfig.RUNTIME_DIR_NAME
                    / WorkflowConfig.SESSION_RECORD_NAME
                ).is_file():
                    raise ValueError(
                        f"Archive {source_archive} does not contain runtime/{WorkflowConfig.SESSION_RECORD_NAME}."
                    )
                replace_path(staged_session, target_directory)
            finally:
                remove_directory_tree(staging_parent, ignore_errors=True)

            rebase_relocated_session_directory(
                target_directory,
                output_dir=output_root,
                cache_dir=cache_dir,
                force=True,
            )
            bind_session_storage(target_name, output_root)
    return target_name, target_directory


def rebase_relocated_session_directory(
    session_directory: Path,
    *,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
) -> bool:
    """Rebase persisted paths, SQLite workspaces, worktree `.git` links, and harness IDs if relocated.

    Rebasing flow:
        check `<session>/runtime/.host-location.json` against `(hostname, session_root)`
            +-- matches & `!force` --> return `False` in `<1 ms`
            +-- missing / mismatch / `force`:
                --> rewrite `runtime/workflow.json` (`session_name`, foreign PIDs, `task`, `cache_dir`, `workflow_spec`)
                --> rebase `active_workflow.json`, `subworkflows.json`, and `lineage.sqlite3` workspace paths
                --> repair `workspaces/*/.git` worktree links (preserving parent-child Git ancestry)
                --> invoke `AgentRuntime.reconcile_relocated_storage` across all installed adapters
                --> stamp `<session>/runtime/.host-location.json`
    """
    if not session_directory.is_dir():
        return False
    session_root = session_directory.resolve()
    runtime_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    record_file = runtime_directory / WorkflowConfig.SESSION_RECORD_NAME
    if not record_file.is_file():
        return False

    marker_file = runtime_directory / HOST_LOCATION_MARKER_NAME
    current_hostname = (
        os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    )
    host_identifier = f"{current_hostname}:{session_root}"
    prior_marker_location: str | None = None
    if marker_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_marker = json.loads(marker_file.read_text(encoding="utf-8"))
            if isinstance(parsed_marker, dict) and isinstance(
                parsed_marker.get("host_location"), str
            ):
                prior_marker_location = parsed_marker["host_location"]
                if not force and prior_marker_location == host_identifier:
                    return False

    output_root = (output_dir or session_root.parent).resolve()
    fallback_cache = (
        cache_dir.resolve() if cache_dir is not None else (output_root.parent / "cache").resolve()
    )

    try:
        original_stat = record_file.stat()
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(record, dict):
        return False

    # Break import cycle with `workflow_runtimes.workflow_runner`.
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    name_changed = record.get("session_name") != session_root.name
    relocated_copy = (
        force
        or name_changed
        or (prior_marker_location is not None and prior_marker_location != host_identifier)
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
        for process_key in ("pid", "process_created_at", "standby_pid", "standby_created_at"):
            if process_key in record:
                record.pop(process_key, None)
                record_changed = True
    elif relocated_copy:
        if raw_state == WorkflowState.RUNNING.value:
            record["state"] = WorkflowState.STOPPED.value
            record.setdefault("paused_at", original_stat.st_mtime_ns / 1_000_000_000.0)
            record_changed = True
        for process_key in ("pid", "process_created_at", "standby_pid", "standby_created_at"):
            if process_key in record:
                record.pop(process_key, None)
                record_changed = True
    else:
        if raw_state == WorkflowState.RUNNING.value:
            observed = WorkflowRunner.observe_workflow_state(
                WorkflowState.RUNNING,
                record.get("pid"),
                record.get("process_created_at"),
            )
            if observed != WorkflowState.RUNNING:
                record["state"] = WorkflowState.STOPPED.value
                record.pop("pid", None)
                record.pop("process_created_at", None)
                record.setdefault("paused_at", original_stat.st_mtime_ns / 1_000_000_000.0)
                record_changed = True
        if "standby_pid" in record or "standby_created_at" in record:
            standby_live = WorkflowRunner.has_valid_process_identity(
                record.get("standby_pid"), record.get("standby_created_at")
            ) and (
                WorkflowRunner.matching_workflow_process(
                    int(record["standby_pid"]), float(record["standby_created_at"])
                )
                is not None
            )
            if not standby_live:
                record.pop("standby_pid", None)
                record.pop("standby_created_at", None)
                record_changed = True

    saved_working_dir = record.get("working_directory")
    if (
        isinstance(saved_working_dir, str)
        and saved_working_dir
        and not Path(saved_working_dir).is_dir()
    ):
        record["working_directory"] = str(Path.cwd().resolve())
        record_changed = True

    saved_cache = record.get("cache_dir")
    effective_cache = fallback_cache
    if isinstance(saved_cache, str) and saved_cache:
        candidate_cache = Path(saved_cache).expanduser()
        if (
            not force
            and candidate_cache.is_dir()
            and is_directory_usable_for_cache(candidate_cache)
        ):
            effective_cache = candidate_cache.resolve()
        elif str(fallback_cache) != saved_cache:
            record["cache_dir"] = str(fallback_cache)
            record_changed = True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task and not Path(saved_task).expanduser().is_file():
        rebased_task = rebase_task_file_path(saved_task, session_root=session_root)
        if rebased_task is not None:
            record["task"] = str(rebased_task)
            record_changed = True

    workflow_name = str(record.get("workflow_name") or WorkflowConfig.DEFAULT_WORKFLOW_NAME)
    if not is_ssh_mirror:
        saved_spec = str(record.get("workflow_spec") or workflow_name)
        rebased_spec = rebase_workflow_spec(
            saved_spec,
            fallback_workflow_name=workflow_name,
            session_root=session_root,
            output_root=output_root,
        )
        if rebased_spec != saved_spec:
            record["workflow_spec"] = rebased_spec
            record_changed = True

    raw_references = record.get("references")
    if isinstance(raw_references, list):
        rebased_references: list[dict[str, str]] = []
        references_changed = False
        for reference_entry in raw_references:
            if not isinstance(reference_entry, dict):
                continue
            reference_name = str(reference_entry.get("name") or "").strip()
            reference_dir = str(reference_entry.get("directory") or "").strip()
            if not reference_name:
                continue
            candidate_reference_dir = Path(reference_dir).expanduser() if reference_dir else Path()
            if reference_dir and candidate_reference_dir.is_dir():
                rebased_references.append(
                    {"name": reference_name, "directory": str(candidate_reference_dir.resolve())}
                )
            elif (output_root / reference_name).is_dir():
                rebased_references.append(
                    {
                        "name": reference_name,
                        "directory": str((output_root / reference_name).resolve()),
                    }
                )
                references_changed = True
            else:
                rebased_references.append({"name": reference_name, "directory": reference_dir})
        if references_changed:
            record["references"] = rebased_references
            record_changed = True

    if record_changed:
        with suppress(OSError):
            write_private_text(record_file, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            os.utime(record_file, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    if not is_ssh_mirror:
        rebase_active_workflow_record(
            session_root,
            output_root=output_root,
            fallback_workflow_name=workflow_name,
        )
    rebase_subworkflow_records(session_root, cache_dir=effective_cache, force=force)
    rebase_lineage_workspaces(session_root)
    if not is_ssh_mirror:
        repair_relocated_git_workspaces(session_root, cache_dir=effective_cache)
        reconcile_relocated_harness_storage(session_root)

    with suppress(OSError):
        write_private_text(
            marker_file,
            json.dumps({"host_location": host_identifier}, ensure_ascii=False) + "\n",
        )
    return True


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
                    write_private_text(portable_task, source_task.read_text(encoding="utf-8"))

    if workflow_spec:
        spec_directory = resolve_local_workflow_spec_dir(workflow_spec)
        if spec_directory is not None and not is_inside(spec_directory, session_root):
            portable_workflow = runtime_directory / PORTABLE_WORKFLOW_DIR_NAME
            with suppress(OSError):
                if portable_workflow.exists():
                    remove_directory_tree(portable_workflow, ignore_errors=True)
                runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copytree(
                    spec_directory,
                    portable_workflow,
                    symlinks=False,
                    ignore_dangling_symlinks=True,
                    ignore=shutil.ignore_patterns(*PORTABLE_WORKFLOW_IGNORE),
                )

    snapshot_portable_harness_storage(session_root)


def rebase_workspace_path_string(raw_path: str | None, session_directory: Path) -> str | None:
    """Rebase `<any_prefix>/workspaces/<leaf>` onto `<session_directory>/workspaces/<leaf>` when relocated."""
    if not raw_path:
        return raw_path
    candidate = Path(raw_path)
    session_root = session_directory.resolve()
    local_workspaces = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if candidate.is_absolute() and candidate.exists():
        try:
            resolved = candidate.resolve()
            if resolved.is_relative_to(session_root):
                return str(resolved)
        except OSError:
            pass
    segment_match = WORKSPACES_SEGMENT_RE.search(raw_path.rstrip("/\\"))
    if segment_match is None:
        return raw_path
    leaf_name = segment_match.group(1)
    rebased_path = (local_workspaces / leaf_name).resolve()
    if rebased_path.exists() or not candidate.exists():
        return str(rebased_path)
    return raw_path


def rebase_task_file_path(raw_task: str, *, session_root: Path) -> Path | None:
    """Resolve a relocated task Markdown file from `./tasks/...` or `<session>/runtime/task/source_task.md`."""
    normalized_task = raw_task.replace("\\", "/")
    if "/tasks/" in normalized_task:
        relative_tail = normalized_task.split("/tasks/", 1)[1]
        working_candidate = (Path.cwd() / "tasks" / relative_tail).resolve()
        if working_candidate.is_file():
            return working_candidate
    portable_task = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "task" / PORTABLE_TASK_FILENAME
    if portable_task.is_file():
        return portable_task.resolve()
    return None


def rebase_workflow_spec(
    raw_spec: str,
    *,
    fallback_workflow_name: str,
    session_root: Path,
    output_root: Path,
) -> str:
    """Rebase a relocated directory/file `workflow_spec` or fall back cleanly to portable/built-in specs."""
    cleaned_spec = raw_spec.strip()
    if not cleaned_spec:
        return fallback_workflow_name
    if resolve_local_workflow_spec_dir(cleaned_spec) is not None:
        return cleaned_spec
    looks_like_path = (
        "/" in cleaned_spec
        or "\\" in cleaned_spec
        or cleaned_spec.endswith(".py")
        or (len(cleaned_spec) >= 2 and cleaned_spec[1] == ":")
    )
    if not looks_like_path:
        return cleaned_spec

    normalized_spec = cleaned_spec.replace("\\", "/")
    path_parts = [part for part in normalized_spec.split("/") if part]
    if "workspaces" in path_parts:
        workspaces_index = len(path_parts) - 1 - path_parts[::-1].index("workspaces")
        if workspaces_index >= 1 and workspaces_index + 1 < len(path_parts):
            owner_session = path_parts[workspaces_index - 1]
            candidate_leaf = path_parts[workspaces_index + 1]
            trailing_parts = path_parts[workspaces_index + 2 :]
            sibling_base = output_root / owner_session / "workspaces" / candidate_leaf
            sibling_target = (
                sibling_base.joinpath(*trailing_parts) if trailing_parts else sibling_base
            )
            if sibling_target.exists():
                return str(sibling_target.resolve())

    portable_directory = session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_WORKFLOW_DIR_NAME
    if (portable_directory / "workflow.py").is_file():
        return str((portable_directory / "workflow.py").resolve())

    archive_root = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive"
    if archive_root.is_dir():
        archived_snapshots = sorted(
            (
                entry
                for entry in archive_root.iterdir()
                if entry.is_dir() and (entry / "workflow.py").is_file()
            ),
            reverse=True,
        )
        if archived_snapshots:
            return str((archived_snapshots[0] / "workflow.py").resolve())

    return fallback_workflow_name


def is_directory_usable_for_cache(candidate: Path) -> bool:
    """Return whether `candidate` already exists or lies under an existing writable parent root."""
    try:
        if candidate.is_dir():
            return os.access(candidate, os.W_OK)
        parent = candidate.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        return parent.is_dir() and os.access(parent, os.W_OK)
    except OSError:
        return False


def resolve_local_workflow_spec_dir(workflow_spec: str) -> Path | None:
    """Return the workflow package directory when `workflow_spec` points to a local directory or `workflow.py`."""
    raw_value = workflow_spec.strip()
    if not raw_value:
        return None
    path_portion = raw_value
    if ":" in raw_value and not (
        len(raw_value) >= 2 and raw_value[1] == ":" and ":" not in raw_value[2:]
    ):
        prefix, _, _ = raw_value.rpartition(":")
        if prefix:
            path_portion = prefix
    candidate_path = Path(path_portion).expanduser()
    if candidate_path.is_file() and candidate_path.name == "workflow.py":
        return candidate_path.parent.resolve()
    if candidate_path.is_dir() and (candidate_path / "workflow.py").is_file():
        return candidate_path.resolve()
    return None


def is_inside(path: Path, root: Path) -> bool:
    """Return whether `path` resolves under `root`."""
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def rebase_active_workflow_record(
    session_root: Path,
    *,
    output_root: Path,
    fallback_workflow_name: str,
) -> None:
    """Rebase or retire broken cross-machine paths in `<session>/runtime/active_workflow.json`."""
    active_path = session_root / WorkflowConfig.RUNTIME_DIR_NAME / "active_workflow.json"
    if not active_path.is_file():
        return
    try:
        payload = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    changed = False
    workflow_dir = str(payload.get("workflow_dir") or "").strip()
    if workflow_dir and not Path(workflow_dir).is_dir():
        rebased = rebase_workflow_spec(
            workflow_dir,
            fallback_workflow_name=fallback_workflow_name,
            session_root=session_root,
            output_root=output_root,
        )
        resolved_dir = resolve_local_workflow_spec_dir(rebased)
        if resolved_dir is not None:
            payload["workflow_dir"] = str(resolved_dir)
            changed = True
        else:
            with suppress(OSError):
                active_path.unlink(missing_ok=True)
            return
    host_spec = str(payload.get("host_workflow_spec") or "").strip()
    if host_spec:
        rebased_host = rebase_workflow_spec(
            host_spec,
            fallback_workflow_name=fallback_workflow_name,
            session_root=session_root,
            output_root=output_root,
        )
        if rebased_host != host_spec:
            payload["host_workflow_spec"] = rebased_host
            changed = True
    if changed:
        with suppress(OSError):
            write_private_text(
                active_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
            )


def rebase_subworkflow_records(
    session_root: Path,
    *,
    cache_dir: Path,
    force: bool = False,
) -> None:
    """Rebase `<session>/runtime/subworkflows.json` and nested `<session>/subworkflows/*` directories."""
    subworkflows_root = session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    subworkflows_record = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SUBWORKFLOWS_RECORD_NAME
    )
    if subworkflows_record.is_file():
        try:
            payload = json.loads(subworkflows_record.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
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
                should_rebase_entry = (
                    not raw_directory
                    or local_subworkflow.is_dir()
                    or is_relocated_subworkflow_path
                    or not Path(raw_directory).expanduser().is_dir()
                )
                if should_rebase_entry and raw_directory != str(local_subworkflow):
                    entry["directory"] = str(local_subworkflow)
                    changed = True
            if changed:
                with suppress(OSError):
                    write_private_text(
                        subworkflows_record,
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    )
    if subworkflows_root.is_dir():
        for child_directory in sorted(subworkflows_root.iterdir()):
            if child_directory.is_dir():
                rebase_relocated_session_directory(
                    child_directory,
                    output_dir=subworkflows_root,
                    cache_dir=cache_dir,
                    force=force,
                )


def rebase_lineage_workspaces(session_root: Path) -> None:
    """Rewrite relocated `code_workspace_path` entries inside `explorations/lineage.sqlite3`."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            rows = connection.execute(
                "SELECT exploration_id, code_workspace_path FROM explorations "
                "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for exploration_id, raw_workspace in rows:
                rebased = rebase_workspace_path_string(str(raw_workspace), session_root)
                if rebased and rebased != raw_workspace:
                    updates.append((rebased, str(exploration_id)))
            if updates:
                with connection:
                    connection.executemany(
                        "UPDATE explorations SET code_workspace_path = ? WHERE exploration_id = ?",
                        updates,
                    )
    except sqlite3.Error as error:
        logger.debug("Skipping SQLite workspace rebase for {}: {}", database_path, error)


def repair_relocated_git_workspaces(session_root: Path, *, cache_dir: Path) -> None:
    """Re-link or materialize `.git` metadata for relocated `workspaces/*` checkouts.

    Preserves parent-child Git ancestry when converting dangling cross-machine worktrees: `#0` and
    `mature` parents commit their baseline snapshot first, while active/child checkouts anchor their
    `HEAD` onto their parent's commit so `git diff HEAD` and `workspace.patch` retain child edits.
    """
    workspaces_root = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
    if not workspaces_root.is_dir():
        return
    topology = read_lineage_workspace_topology(session_root)
    dangling_workspaces: list[Path] = []

    for workspace_dir in sorted(workspaces_root.iterdir()):
        if not workspace_dir.is_dir() or workspace_dir.is_symlink():
            continue
        dot_git = workspace_dir / ".git"
        if not dot_git.is_file():
            continue
        try:
            raw_pointer = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not raw_pointer.startswith("gitdir:"):
            continue
        old_target = raw_pointer.removeprefix("gitdir:").strip()
        resolved_dot_git = dot_git.resolve()
        normalized_target = old_target.replace("\\", "/")

        session_worktree_match = SESSION_WORKTREE_RE.search(normalized_target)
        if session_worktree_match is not None:
            base_workspace_name, worktree_name = (
                session_worktree_match.group(1),
                session_worktree_match.group(2),
            )
            local_worktree = (
                workspaces_root / base_workspace_name / ".git" / "worktrees" / worktree_name
            ).resolve()
            if local_worktree.is_dir():
                with suppress(OSError):
                    dot_git.write_text(f"gitdir: {local_worktree}\n", encoding="utf-8")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
                continue

        target_path = (
            (workspace_dir / old_target).resolve()
            if not Path(old_target).is_absolute()
            else Path(old_target)
        )
        if target_path.is_dir() and not is_worktree_admin_owned_elsewhere(
            target_path, resolved_dot_git
        ):
            back_pointer = target_path / "gitdir"
            if back_pointer.is_file():
                with suppress(OSError):
                    write_private_text(back_pointer, f"{resolved_dot_git}\n")
            continue

        worktree_match = REPOS_WORKTREE_RE.search(normalized_target)
        if worktree_match is not None:
            repository_name, worktree_name = worktree_match.group(1), worktree_match.group(2)
            local_worktree = (
                cache_dir / "repos" / repository_name / ".git" / "worktrees" / worktree_name
            ).resolve()
            if local_worktree.is_dir() and not is_worktree_admin_owned_elsewhere(
                local_worktree, resolved_dot_git
            ):
                with suppress(OSError):
                    dot_git.write_text(f"gitdir: {local_worktree}\n", encoding="utf-8")
                    write_private_text(local_worktree / "gitdir", f"{resolved_dot_git}\n")
                continue

        dangling_workspaces.append(workspace_dir.resolve())

    referenced_parents = {
        parent_dir for _, parent_dir in topology.values() if parent_dir is not None
    }

    def workspace_ancestor_depth(candidate: Path) -> int:
        depth = 0
        seen: set[Path] = {candidate}
        current = candidate
        while True:
            _, parent_dir = topology.get(current, ("", None))
            if parent_dir is None or parent_dir in seen:
                return depth
            seen.add(parent_dir)
            depth += 1
            current = parent_dir

    def workspace_priority(candidate: Path) -> tuple[int, int, str]:
        status_value, parent_dir = topology.get(candidate, ("", None))
        depth = workspace_ancestor_depth(candidate)
        tier = 0 if (parent_dir is None or status_value == "mature") else 1
        return (depth, tier, candidate.name)

    materialized_workspaces: set[Path] = set()
    for workspace_dir in sorted(dangling_workspaces, key=workspace_priority):
        status_value, parent_dir = topology.get(workspace_dir, ("", None))
        materialize_standalone_git_workspace(
            workspace_dir,
            parent_workspace=parent_dir,
            commit_snapshot=(
                status_value == "mature"
                or parent_dir is None
                or workspace_dir in referenced_parents
            ),
        )
        materialized_workspaces.add(workspace_dir)
    if materialized_workspaces:
        rebase_materialized_workspace_fingerprints(session_root, materialized_workspaces)


def is_worktree_admin_owned_elsewhere(admin_dir: Path, resolved_dot_git: Path) -> bool:
    """Return True when `admin_dir / 'gitdir'` still points to a different live checkout `.git` file."""
    back_pointer = admin_dir / "gitdir"
    if not back_pointer.is_file():
        return False
    try:
        raw_owner = back_pointer.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not raw_owner:
        return False
    owner_path = (
        (admin_dir / raw_owner).resolve()
        if not Path(raw_owner).is_absolute()
        else Path(raw_owner).resolve()
    )
    return owner_path.is_file() and not same_directory(owner_path, resolved_dot_git)


def read_lineage_workspace_topology(
    session_root: Path,
) -> dict[Path, tuple[str, Path | None]]:
    """Map `<workspace_dir>` to `(status, parent_workspace_dir)` from `explorations/lineage.sqlite3`."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return {}
    by_id: dict[str, tuple[str, list[str], Path]] = {}
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            has_provisioned_column = "provisioned_from_parent_id" in columns
            select_columns = (
                "exploration_id, status, parent_exploration_ids, provisioned_from_parent_id, code_workspace_path"
                if has_provisioned_column
                else "exploration_id, status, parent_exploration_ids, NULL, code_workspace_path"
            )
            rows = connection.execute(
                f"SELECT {select_columns} "
                "FROM explorations WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
            ).fetchall()
        for raw_id, raw_status, raw_parents, raw_provisioned_parent, raw_workspace in rows:
            workspace_path = Path(str(raw_workspace))
            if not workspace_path.is_dir():
                continue
            parent_ids: list[str] = []
            if isinstance(raw_provisioned_parent, str) and raw_provisioned_parent.strip():
                parent_ids.append(raw_provisioned_parent.strip())
            if isinstance(raw_parents, str) and raw_parents.strip():
                with suppress(json.JSONDecodeError):
                    parsed_parents = json.loads(raw_parents)
                    if isinstance(parsed_parents, list):
                        for parent_id in parsed_parents:
                            cleaned_parent_id = str(parent_id).strip()
                            if cleaned_parent_id and cleaned_parent_id not in parent_ids:
                                parent_ids.append(cleaned_parent_id)
            by_id[str(raw_id)] = (str(raw_status or ""), parent_ids, workspace_path.resolve())
    except sqlite3.Error:
        return {}

    topology: dict[Path, tuple[str, Path | None]] = {}
    for _, (status_value, parent_ids, workspace_dir) in by_id.items():
        parent_dir: Path | None = None
        for parent_id in parent_ids:
            if parent_id in by_id:
                parent_dir = by_id[parent_id][2]
                break
        if parent_dir is None and "0" in by_id and by_id["0"][2] != workspace_dir:
            parent_dir = by_id["0"][2]
        topology[workspace_dir] = (status_value, parent_dir)
    return topology


def materialize_standalone_git_workspace(
    workspace_dir: Path,
    *,
    parent_workspace: Path | None,
    commit_snapshot: bool,
) -> None:
    """Initialize `workspace_dir` as a standalone Git repo anchored on `parent_workspace` if available."""
    dot_git = workspace_dir / ".git"
    with suppress(OSError, subprocess.SubprocessError):
        dot_git.unlink(missing_ok=True)
        subprocess.run(
            ["git", "-C", str(workspace_dir), "init", "-q"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        anchored_on_parent = False
        if (
            parent_workspace is not None
            and parent_workspace != workspace_dir
            and (parent_workspace / ".git").is_dir()
        ):
            fetch_result = subprocess.run(
                ["git", "-C", str(workspace_dir), "fetch", "-q", str(parent_workspace), "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if fetch_result.returncode == 0:
                reset_result = subprocess.run(
                    ["git", "-C", str(workspace_dir), "reset", "--mixed", "-q", "FETCH_HEAD"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                anchored_on_parent = reset_result.returncode == 0
        if commit_snapshot or not anchored_on_parent:
            if anchored_on_parent:
                subprocess.run(
                    ["git", "-C", str(workspace_dir), "add", "-u"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30,
                    check=True,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            status_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(workspace_dir),
                    "status",
                    "--porcelain=v1",
                    "-z",
                    "--untracked-files=all",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            untracked_to_stage = [
                raw_path
                for token in status_proc.stdout.split(b"\x00")
                if len(token) >= 4
                and token[:2] == b"??"
                and not is_ignored_fingerprint_rel_path(
                    Path(
                        (raw_path := token[3:]).decode("utf-8", errors="surrogateescape")
                    ).as_posix(),
                    untracked=True,
                )
            ]
            if untracked_to_stage:
                subprocess.run(
                    [
                        "git",
                        "--literal-pathspecs",
                        "-C",
                        str(workspace_dir),
                        "add",
                        "--pathspec-from-file=-",
                        "--pathspec-file-nul",
                    ],
                    input=b"\x00".join(untracked_to_stage) + b"\x00",
                    capture_output=True,
                    timeout=30,
                    check=True,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(workspace_dir),
                    "-c",
                    "user.name=ForeRSI",
                    "-c",
                    "user.email=forersi@localhost",
                    "commit",
                    "-qm",
                    "Materialize portable workspace snapshot",
                    "--allow-empty",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )


def rebase_materialized_workspace_fingerprints(
    session_root: Path,
    materialized_workspaces: set[Path],
) -> None:
    """Refresh stored `git:` fingerprints after materializing dangling relocated Git worktrees."""
    database_path = session_root / "explorations" / "lineage.sqlite3"
    if not database_path.is_file():
        return
    try:
        with closing(sqlite3.connect(database_path, timeout=5.0)) as connection:
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(explorations)").fetchall()
            }
            if (
                "submitted_workspace_fingerprint" not in columns
                or "verified_workspace_fingerprint" not in columns
            ):
                return
            rows = connection.execute(
                "SELECT exploration_id, code_workspace_path, "
                "submitted_workspace_fingerprint, verified_workspace_fingerprint "
                "FROM explorations "
                "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
            ).fetchall()
            updates: list[tuple[str | None, str | None, str]] = []
            for raw_id, raw_workspace, raw_submitted, raw_verified in rows:
                workspace_path = Path(str(raw_workspace)).resolve()
                if workspace_path not in materialized_workspaces or not workspace_path.is_dir():
                    continue
                submitted_fp = str(raw_submitted) if isinstance(raw_submitted, str) else None
                verified_fp = str(raw_verified) if isinstance(raw_verified, str) else None
                if not (
                    (submitted_fp and submitted_fp.startswith("git:"))
                    or (verified_fp and verified_fp.startswith("git:"))
                ):
                    continue
                new_fp = compute_workspace_fingerprint(workspace_path)
                if new_fp is None or not new_fp.startswith("git:"):
                    continue
                next_submitted = submitted_fp
                next_verified = verified_fp
                if verified_fp and verified_fp.startswith("git:"):
                    next_verified = new_fp
                    if submitted_fp == verified_fp:
                        next_submitted = new_fp
                elif verified_fp is None and submitted_fp and submitted_fp.startswith("git:"):
                    next_submitted = new_fp
                if next_submitted != submitted_fp or next_verified != verified_fp:
                    updates.append((next_submitted, next_verified, str(raw_id)))
            if updates:
                connection.executemany(
                    "UPDATE explorations "
                    "SET submitted_workspace_fingerprint = ?, verified_workspace_fingerprint = ? "
                    "WHERE exploration_id = ?",
                    updates,
                )
                connection.commit()
    except sqlite3.Error as error:
        logger.debug("Skipping SQLite fingerprint rebase for {}: {}", database_path, error)


def snapshot_portable_harness_storage(session_root: Path) -> None:
    """Snapshot external native CLI transcripts into `session_root` and any child `subworkflows/*`."""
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


def reconcile_relocated_harness_storage(session_root: Path) -> None:
    """Delegate relocated conversation/thread reconciliation to each installed `AgentRuntime`."""
    harnesses_root = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return
    for harness_key, storage_subdir in HARNESS_STORAGE_DIRS.items():
        if (harnesses_root / storage_subdir).is_dir():
            get_agent_runtime_class(harness_key).reconcile_relocated_storage(session_root)
