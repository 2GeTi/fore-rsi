# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Git-workspace and session-scope rollback engine for unapproved Watchdog edits."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Collection, Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from forersi.config import WorkflowConfig
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_bytes
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.knowledge_base import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    KNOWLEDGE_BASE_DIR_NAME,
)
from forersi.workflow_runtimes.workspace_provisioning import is_ignored_fingerprint_rel_path

from .baseline_store import (
    SYMLINK_DIGEST_PREFIX,
    TargetMutableSnapshot,
    collect_git_workspace_change_sets,
    compute_entry_digest,
    normalize_rollback_path,
    read_git_head_commit,
    resolve_watchdog_target_path,
)

__all__ = [
    "rollback_unapproved_watchdog_edits",
]


def rollback_unapproved_watchdog_edits(
    baseline_snapshot: TargetMutableSnapshot | None,
    modified_paths: Sequence[str],
    target_dir: Path,
    *,
    allowed_concurrent_paths: Sequence[str] | None = None,
    allowed_head_reset_roots: Collection[Path] | None = None,
) -> list[str]:
    """Restore unapproved `modified_paths` (files, symlinks, or directories) across allowed Watchdog scopes.

    Rollback flow:
        expand in-scope files/symlinks/directories without dereferencing leaf symlinks
            --> reset Git `HEAD` drift or path-scoped `.git/index` entries
            --> per path:
                +-- inside snapshotted Git workspace --> `rollback_git_workspace_path`
                +-- inside `knowledge_base/`, `shared/`, `.workflow-switch`, or non-Git workspace
                    --> `rollback_session_scope_path` (restore blob/symlink or unlink & prune)
            --> prune genuinely empty non-protected directories deepest-first via `rmdir`
    """
    if baseline_snapshot is None or not modified_paths:
        return []
    resolved_target = target_dir.expanduser().resolve()
    backups_dir = (
        Path(baseline_snapshot.backup_directory).resolve()
        if baseline_snapshot.backup_directory
        else None
    )
    knowledge_base_root = (resolved_target / KNOWLEDGE_BASE_DIR_NAME).resolve()
    shared_root = (resolved_target / "shared").resolve()
    workspaces_root = (resolved_target / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()
    excluded_messages_dir = (shared_root / "messages").resolve()
    excluded_workgroups_dir = (shared_root / "workgroups").resolve()
    switch_file = normalize_rollback_path(
        resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
    )
    git_roots = {
        Path(raw_root).resolve(): head_commit
        for raw_root, head_commit in baseline_snapshot.git_workspaces.items()
    }
    non_git_roots = tuple(
        Path(raw_root).resolve() for raw_root in baseline_snapshot.non_git_workspaces
    )
    deleted_git_set = set(baseline_snapshot.deleted_git_paths)
    protected_roots = {
        knowledge_base_root,
        (knowledge_base_root / "knowledge").resolve(),
        (knowledge_base_root / "meta-knowledge").resolve(),
        shared_root,
        workspaces_root,
        *git_roots,
        *non_git_roots,
    }

    expanded_paths, empty_directories_to_prune = expand_rollback_targets(
        modified_paths,
        resolved_target=resolved_target,
        baseline_snapshot=baseline_snapshot,
        knowledge_base_root=knowledge_base_root,
        shared_root=shared_root,
        excluded_messages_dir=excluded_messages_dir,
        excluded_workgroups_dir=excluded_workgroups_dir,
        git_roots=git_roots,
        non_git_roots=non_git_roots,
        deleted_git_set=deleted_git_set,
        protected_roots=protected_roots,
        allowed_concurrent_paths=allowed_concurrent_paths,
    )
    permitted_head_resets = {
        git_root for git_root in git_roots if git_root.is_relative_to(resolved_target)
    }
    if allowed_head_reset_roots:
        permitted_head_resets.update(
            root.expanduser().resolve() for root in allowed_head_reset_roots
        )
    reset_git_roots, effective_git_heads = reset_affected_git_workspaces(
        expanded_paths,
        git_roots,
        permitted_head_resets=permitted_head_resets,
    )

    rolled_back: list[str] = [str(git_root) for git_root in reset_git_roots]
    seen_paths: set[str] = set()
    for resolved in expanded_paths:
        key = str(resolved)
        if key in seen_paths:
            continue
        seen_paths.add(key)

        matching_git_root = next(
            (
                git_root
                for git_root in git_roots
                if resolved != git_root and resolved.is_relative_to(git_root)
            ),
            None,
        )
        if matching_git_root is not None:
            if rollback_git_workspace_path(
                resolved,
                workspace_root=matching_git_root,
                head_commit=effective_git_heads.get(
                    matching_git_root, git_roots[matching_git_root]
                ),
                baseline_snapshot=baseline_snapshot,
                backups_dir=backups_dir,
                was_pre_deleted=key in deleted_git_set,
            ):
                rolled_back.append(key)
            continue

        if rollback_session_scope_path(
            resolved,
            baseline_snapshot=baseline_snapshot,
            backups_dir=backups_dir,
            switch_file=switch_file,
            knowledge_base_root=knowledge_base_root,
            shared_root=shared_root,
            workspaces_root=workspaces_root,
            excluded_messages_dir=excluded_messages_dir,
            excluded_workgroups_dir=excluded_workgroups_dir,
            non_git_roots=non_git_roots,
        ):
            rolled_back.append(key)

    for candidate_dir in sorted(
        empty_directories_to_prune, key=lambda path: len(path.parts), reverse=True
    ):
        if (
            candidate_dir not in protected_roots
            and candidate_dir.is_dir()
            and not candidate_dir.is_symlink()
            and not any(candidate_dir.iterdir())
        ):
            with suppress(OSError):
                candidate_dir.rmdir()
                dir_key = str(candidate_dir)
                if dir_key not in rolled_back:
                    rolled_back.append(dir_key)
    return rolled_back


def expand_rollback_targets(
    modified_paths: Sequence[str],
    *,
    resolved_target: Path,
    baseline_snapshot: TargetMutableSnapshot,
    knowledge_base_root: Path,
    shared_root: Path,
    excluded_messages_dir: Path,
    excluded_workgroups_dir: Path,
    git_roots: dict[Path, str],
    non_git_roots: tuple[Path, ...],
    deleted_git_set: set[str],
    protected_roots: set[Path],
    allowed_concurrent_paths: Sequence[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Expand `modified_paths` into changed leaf rollback targets and candidate empty directories.

    Expansion flow:
        each raw path --> resolve without dereferencing leaf symlink
            +-- existing in-scope directory --> `expand_existing_rollback_directory`
            +-- missing in-scope directory  --> `expand_deleted_rollback_directory`
            +-- explicit file or symlink    --> append directly
    """
    expanded_paths: list[Path] = []
    empty_directories_to_prune: list[Path] = []
    allowed_file_set = (
        {str(normalize_rollback_path(Path(raw))) for raw in allowed_concurrent_paths}
        if allowed_concurrent_paths is not None
        else None
    )
    git_changed_cache: list[set[str] | None] = [None]

    def resolve_git_changed_paths() -> set[str]:
        if git_changed_cache[0] is None:
            git_changed_cache[0] = collect_git_workspace_change_sets(baseline_snapshot)[0]
        return git_changed_cache[0]

    tracked_paths = set(baseline_snapshot.digests) | deleted_git_set
    if allowed_file_set is not None:
        tracked_paths |= allowed_file_set
    for raw_path in modified_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved = resolve_watchdog_target_path(
            cleaned,
            target_dir=resolved_target,
            tracked_paths=tracked_paths,
        )
        resolved_key = str(resolved)
        is_tracked_leaf = (
            resolved_key in baseline_snapshot.digests or resolved_key in deleted_git_set
        )
        if resolved.is_dir() and not resolved.is_symlink() and not is_tracked_leaf:
            if not is_rollback_directory_in_scope(
                resolved,
                knowledge_base_root=knowledge_base_root,
                shared_root=shared_root,
                excluded_messages_dir=excluded_messages_dir,
                excluded_workgroups_dir=excluded_workgroups_dir,
                git_roots=git_roots,
                non_git_roots=non_git_roots,
            ):
                continue
            expand_existing_rollback_directory(
                resolved,
                baseline_snapshot=baseline_snapshot,
                excluded_messages_dir=excluded_messages_dir,
                excluded_workgroups_dir=excluded_workgroups_dir,
                git_roots=git_roots,
                non_git_roots=non_git_roots,
                protected_roots=protected_roots,
                allowed_file_set=allowed_file_set,
                resolve_git_changed_paths=resolve_git_changed_paths,
                expanded_paths=expanded_paths,
                empty_directories_to_prune=empty_directories_to_prune,
            )
        elif (
            not resolved.exists()
            and not resolved.is_symlink()
            and not is_tracked_leaf
            and is_rollback_directory_in_scope(
                resolved,
                knowledge_base_root=knowledge_base_root,
                shared_root=shared_root,
                excluded_messages_dir=excluded_messages_dir,
                excluded_workgroups_dir=excluded_workgroups_dir,
                git_roots=git_roots,
                non_git_roots=non_git_roots,
            )
        ):
            expand_deleted_rollback_directory(
                resolved,
                baseline_snapshot=baseline_snapshot,
                git_roots=git_roots,
                allowed_file_set=allowed_file_set,
                resolve_git_changed_paths=resolve_git_changed_paths,
                expanded_paths=expanded_paths,
            )
        else:
            expanded_paths.append(resolved)
    return expanded_paths, empty_directories_to_prune


def expand_existing_rollback_directory(
    resolved: Path,
    *,
    baseline_snapshot: TargetMutableSnapshot,
    excluded_messages_dir: Path,
    excluded_workgroups_dir: Path,
    git_roots: dict[Path, str],
    non_git_roots: tuple[Path, ...],
    protected_roots: set[Path],
    allowed_file_set: set[str] | None,
    resolve_git_changed_paths: Callable[[], set[str]],
    expanded_paths: list[Path],
    empty_directories_to_prune: list[Path],
) -> None:
    """Collect changed leaf entries and prunable empty subdirectories inside an existing directory."""
    in_git_workspace = any(
        resolved == git_root or resolved.is_relative_to(git_root) for git_root in git_roots
    )
    if in_git_workspace:
        git_changed_paths = resolve_git_changed_paths()
        for changed_key in sorted(git_changed_paths):
            changed_path = Path(changed_key)
            if changed_path.is_relative_to(resolved) and (
                allowed_file_set is None or changed_key in allowed_file_set
            ):
                expanded_paths.append(changed_path)
    else:
        matching_non_git_root = next(
            (
                workspace_root
                for workspace_root in non_git_roots
                if resolved == workspace_root or resolved.is_relative_to(workspace_root)
            ),
            None,
        )
        for existing_key, baseline_digest in baseline_snapshot.digests.items():
            existing_path = Path(existing_key)
            if (
                existing_path.is_relative_to(resolved)
                and compute_entry_digest(existing_path) != baseline_digest
                and (allowed_file_set is None or existing_key in allowed_file_set)
            ):
                expanded_paths.append(existing_path)
        for child in sorted(resolved.rglob("*")):
            if not (child.is_symlink() or child.is_file()):
                continue
            resolved_child = normalize_rollback_path(child)
            child_key = str(resolved_child)
            if child_key in baseline_snapshot.digests:
                continue
            if (
                resolved_child.is_relative_to(excluded_messages_dir)
                or resolved_child.is_relative_to(excluded_workgroups_dir)
                or (
                    matching_non_git_root is None
                    and (
                        any(
                            part in IGNORED_KNOWLEDGE_ASSET_NAMES
                            for part in resolved_child.parts
                        )
                        or resolved_child.name.endswith(".pyc")
                    )
                )
                or (
                    matching_non_git_root is not None
                    and is_ignored_fingerprint_rel_path(
                        resolved_child.relative_to(matching_non_git_root).as_posix(),
                        untracked=True,
                    )
                )
            ):
                continue
            if allowed_file_set is not None and child_key not in allowed_file_set:
                continue
            expanded_paths.append(resolved_child)
    if resolved not in protected_roots:
        empty_directories_to_prune.append(resolved)
        for nested_entry in sorted(resolved.rglob("*")):
            if (
                nested_entry.is_dir()
                and not nested_entry.is_symlink()
                and nested_entry not in protected_roots
                and nested_entry.name != ".git"
                and ".git" not in nested_entry.parts
            ):
                empty_directories_to_prune.append(nested_entry.resolve())


def expand_deleted_rollback_directory(
    resolved: Path,
    *,
    baseline_snapshot: TargetMutableSnapshot,
    git_roots: dict[Path, str],
    allowed_file_set: set[str] | None,
    resolve_git_changed_paths: Callable[[], set[str]],
    expanded_paths: list[Path],
) -> None:
    """Collect deleted baseline descendants for a missing directory, preserving explicit deleted leaves."""
    in_git_workspace = any(
        resolved == git_root or resolved.is_relative_to(git_root) for git_root in git_roots
    )
    has_any_deleted_descendant = False
    if in_git_workspace:
        git_changed_paths = resolve_git_changed_paths()
        for changed_key in sorted(git_changed_paths):
            changed_path = Path(changed_key)
            if changed_path != resolved and changed_path.is_relative_to(resolved):
                has_any_deleted_descendant = True
                if allowed_file_set is None or changed_key in allowed_file_set:
                    expanded_paths.append(changed_path)
    else:
        for existing_key in baseline_snapshot.digests:
            existing_path = Path(existing_key)
            if existing_path != resolved and existing_path.is_relative_to(resolved):
                has_any_deleted_descendant = True
                if allowed_file_set is None or existing_key in allowed_file_set:
                    expanded_paths.append(existing_path)
    if not has_any_deleted_descendant:
        expanded_paths.append(resolved)


def reset_affected_git_workspaces(
    expanded_paths: Sequence[Path],
    git_roots: dict[Path, str],
    *,
    permitted_head_resets: set[Path],
) -> tuple[list[Path], dict[Path, str]]:
    """Reset committed Git `HEAD` drift (when authorized) or path-scoped `.git/index` entries."""
    relative_paths_by_git_root: dict[Path, list[str]] = {}
    for resolved in expanded_paths:
        matching_git_root = next(
            (
                git_root
                for git_root in git_roots
                if resolved == git_root or resolved.is_relative_to(git_root)
            ),
            None,
        )
        if matching_git_root is not None:
            entries = relative_paths_by_git_root.setdefault(matching_git_root, [])
            if resolved != matching_git_root:
                relative_posix = resolved.relative_to(matching_git_root).as_posix()
                if relative_posix not in entries:
                    entries.append(relative_posix)
    reset_head_roots: list[Path] = []
    effective_heads: dict[Path, str] = dict(git_roots)
    for git_root, relative_paths in relative_paths_by_git_root.items():
        did_reset_head, checkout_head = reset_git_workspace_index(
            git_root,
            git_roots[git_root],
            relative_paths,
            allow_head_reset=git_root in permitted_head_resets,
        )
        effective_heads[git_root] = checkout_head
        if did_reset_head:
            reset_head_roots.append(git_root)
    return reset_head_roots, effective_heads


def reset_git_workspace_index(
    workspace_root: Path,
    baseline_head: str,
    relative_paths: Sequence[str],
    *,
    allow_head_reset: bool,
) -> tuple[bool, str]:
    """Reset committed `HEAD` drift (when authorized) or path-scoped `.git/index` mutations, returning `(did_reset_head, checkout_head)`."""
    current_head = read_git_head_commit(workspace_root)
    if current_head is None:
        return False, baseline_head
    with suppress(OSError, subprocess.SubprocessError):
        if current_head != baseline_head and allow_head_reset:
            reset_process = subprocess.run(
                ["git", "-C", str(workspace_root), "reset", "--mixed", "-q", baseline_head],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=20,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if reset_process.returncode == 0:
                return True, baseline_head
        effective_head = current_head if current_head != baseline_head else baseline_head
        if relative_paths:
            subprocess.run(
                [
                    "git",
                    "--literal-pathspecs",
                    "-C",
                    str(workspace_root),
                    "reset",
                    "-q",
                    effective_head,
                    "--",
                    *relative_paths,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=20,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        return False, effective_head
    return False, baseline_head


def rollback_git_workspace_path(
    resolved_path: Path,
    *,
    workspace_root: Path,
    head_commit: str,
    baseline_snapshot: TargetMutableSnapshot,
    backups_dir: Path | None,
    was_pre_deleted: bool,
) -> bool:
    """Restore one modified, deleted, renamed, symlinked, or newly created entry inside a Git `workspace_root`."""
    key = str(resolved_path)
    if key in baseline_snapshot.digests:
        baseline_digest = baseline_snapshot.digests[key]
        if baseline_digest.startswith(SYMLINK_DIGEST_PREFIX):
            return restore_symlink_entry(resolved_path, baseline_digest)
        return backups_dir is not None and restore_backed_up_blob(
            backups_dir / baseline_digest,
            resolved_path,
        )
    if was_pre_deleted:
        with suppress(OSError):
            if resolved_path.is_dir() and not resolved_path.is_symlink():
                remove_directory_tree(resolved_path, ignore_errors=True)
            else:
                resolved_path.unlink(missing_ok=True)
            return not resolved_path.exists() and not resolved_path.is_symlink()
        return False

    relative_posix = resolved_path.relative_to(workspace_root).as_posix()
    with suppress(OSError, subprocess.SubprocessError):
        cat_check = subprocess.run(
            [
                "git",
                "-C",
                str(workspace_root),
                "cat-file",
                "-e",
                f"{head_commit}:{relative_posix}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if cat_check.returncode == 0:
            if resolved_path.is_symlink():
                resolved_path.unlink(missing_ok=True)
            elif resolved_path.is_dir():
                remove_directory_tree(resolved_path, ignore_errors=True)
            checkout_process = subprocess.run(
                [
                    "git",
                    "--literal-pathspecs",
                    "-C",
                    str(workspace_root),
                    "checkout",
                    head_commit,
                    "--",
                    relative_posix,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            if checkout_process.returncode == 0:
                return True
            show_process = subprocess.run(
                ["git", "-C", str(workspace_root), "show", f"{head_commit}:{relative_posix}"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            write_private_bytes(resolved_path, show_process.stdout)
            return True
    if resolved_path.is_symlink() or resolved_path.is_file():
        with suppress(OSError):
            resolved_path.unlink(missing_ok=True)
            prune_empty_ancestor_directories(resolved_path.parent, stop_root=workspace_root)
            return True
    return False


def rollback_session_scope_path(
    resolved: Path,
    *,
    baseline_snapshot: TargetMutableSnapshot,
    backups_dir: Path | None,
    switch_file: Path,
    knowledge_base_root: Path,
    shared_root: Path,
    workspaces_root: Path,
    excluded_messages_dir: Path,
    excluded_workgroups_dir: Path,
    non_git_roots: tuple[Path, ...],
) -> bool:
    """Restore or unlink one in-scope session or non-Git workspace entry."""
    matching_non_git_root = next(
        (
            workspace_root
            for workspace_root in non_git_roots
            if resolved != workspace_root and resolved.is_relative_to(workspace_root)
        ),
        None,
    )
    in_session_scope = (
        resolved == switch_file
        or (resolved != knowledge_base_root and resolved.is_relative_to(knowledge_base_root))
        or (
            resolved != shared_root
            and resolved.is_relative_to(shared_root)
            and not resolved.is_relative_to(excluded_messages_dir)
            and not resolved.is_relative_to(excluded_workgroups_dir)
        )
        or matching_non_git_root is not None
    )
    if not in_session_scope:
        return False

    key = str(resolved)
    if key in baseline_snapshot.digests:
        baseline_digest = baseline_snapshot.digests[key]
        if baseline_digest.startswith(SYMLINK_DIGEST_PREFIX):
            return restore_symlink_entry(resolved, baseline_digest)
        return backups_dir is not None and restore_backed_up_blob(
            backups_dir / baseline_digest,
            resolved,
        )
    if resolved.is_symlink() or resolved.is_file():
        with suppress(OSError):
            resolved.unlink(missing_ok=True)
            stop_root = matching_non_git_root or (
                knowledge_base_root
                if resolved.is_relative_to(knowledge_base_root)
                else shared_root
                if resolved.is_relative_to(shared_root)
                else workspaces_root
            )
            protected_dirs = (
                (
                    knowledge_base_root / "knowledge",
                    knowledge_base_root / "meta-knowledge",
                )
                if stop_root == knowledge_base_root
                else ()
            )
            prune_empty_ancestor_directories(
                resolved.parent,
                stop_root=stop_root,
                protected_dirs=protected_dirs,
            )
            return True
    return False


def restore_symlink_entry(destination: Path, symlink_digest: str) -> bool:
    """Restore a backed-up symlink recorded as `"symlink:<target>"` at `destination`."""
    link_target = symlink_digest.removeprefix(SYMLINK_DIGEST_PREFIX)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        if destination.is_symlink() or destination.is_file():
            destination.unlink(missing_ok=True)
        elif destination.is_dir():
            remove_directory_tree(destination, ignore_errors=True)
        os.symlink(link_target, destination)
        return True
    return False


def restore_backed_up_blob(blob_path: Path, destination: Path) -> bool:
    """Atomically restore `blob_path` onto `destination` regardless of file size."""
    if not blob_path.is_file():
        return False
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        shutil.copy2(blob_path, temporary_path)
        if destination.is_symlink():
            destination.unlink(missing_ok=True)
        elif destination.is_dir():
            remove_directory_tree(destination, ignore_errors=True)
        replace_path(temporary_path, destination)
        return True
    except OSError:
        return False
    finally:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)


def is_rollback_directory_in_scope(
    resolved_dir: Path,
    *,
    knowledge_base_root: Path,
    shared_root: Path,
    excluded_messages_dir: Path,
    excluded_workgroups_dir: Path,
    git_roots: dict[Path, str],
    non_git_roots: tuple[Path, ...],
) -> bool:
    """Return `True` when `resolved_dir` sits inside an eligible snapshotted Watchdog-rollback subtree."""
    return (
        resolved_dir.is_relative_to(knowledge_base_root)
        or (
            resolved_dir.is_relative_to(shared_root)
            and not resolved_dir.is_relative_to(excluded_messages_dir)
            and not resolved_dir.is_relative_to(excluded_workgroups_dir)
        )
        or any(resolved_dir.is_relative_to(git_root) for git_root in git_roots)
        or any(resolved_dir.is_relative_to(workspace_root) for workspace_root in non_git_roots)
    )


def prune_empty_ancestor_directories(
    start_dir: Path,
    *,
    stop_root: Path,
    protected_dirs: Sequence[Path] = (),
) -> None:
    """Remove empty newly created leaf directories upward toward `stop_root` without removing protected roots."""
    protected_set = {directory.resolve() for directory in protected_dirs}
    current = start_dir.resolve()
    resolved_stop = stop_root.resolve()
    while (
        current.is_dir()
        and current != resolved_stop
        and current not in protected_set
        and current.is_relative_to(resolved_stop)
        and not any(current.iterdir())
    ):
        with suppress(OSError):
            current.rmdir()
        current = current.parent
