# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Archived `workspace.patch` provenance, diff replay, parent provisioning, and retired reclamation."""

from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import tempfile
from collections import deque
from collections.abc import Collection, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    commit_dirty_git_checkout,
    frontier_leader_exploration_ids,
    inside_directory,
    is_git_commit_ancestor,
    is_git_working_tree_dirty,
    is_populated_checkout_directory,
    move_git_worktree,
    provision_workspace_checkout,
    prune_git_common_dir,
    prune_git_worktrees,
    read_git_worktree_admin_dir,
    remove_provisioned_workspace,
    repair_git_worktree,
    resolve_git_common_dir,
    resolve_git_head,
    safe_regular_checkout_file,
    same_directory,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import SharedCache

__all__ = [
    "apply_archived_workspace_patch",
    "archive_retired_workspace",
    "provision_workspace_from_parent",
    "reclaim_retired_workspaces",
    "replace_provisioned_workspace_from_parent",
    "resolve_parent_checkout_source",
]

MAX_ARCHIVED_DIFF_BYTES = 512 * 1024
IGNORED_MANIFEST_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a")
SKIPPED_ARCHIVE_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        "build",
        "dist",
    }
)


# ------------------------------------------------------------------
# Parent-based provisioning, safe replacement, and retired reclamation
# ------------------------------------------------------------------


def replace_provisioned_workspace_from_parent(
    pool: ExplorationPool,
    parent_id: str,
    dest_workspace: Path,
) -> bool:
    """Replace `dest_workspace` with a clean checkout of `parent_id`, restoring the old tree on failure.

    Called by `switch_primary_parent` so failed provisioning, OS file-lock conflicts, or Git
    worktrees with initialized submodules never leave an active candidate without its workspace.

    Replacement flow:
        check `dest_workspace`
            +-- absent              --> `provision_workspace_from_parent`
            +-- linked git worktree --> locked `git worktree move dest backup`
            |       +-- failed (e.g. submodules) --> backup worktree admin dir & `dest.rename(backup)`
            |       --> `provision_workspace_from_parent(dest)`
            |           +-- ok   --> remove `backup`/admin backup & prune worktrees
            |           +-- fail --> clean `dest`, restore admin dir + move/rename `backup` back & repair
            +-- plain / standalone  --> `dest.rename(backup)`
                                        --> `provision_workspace_from_parent(dest)`
                                            +-- ok   --> remove `backup`
                                            +-- fail --> clean `dest`, rename `backup` back --> False
    """
    if dest_workspace.is_symlink():
        return False
    resolved_dest = dest_workspace.resolve()
    if not resolved_dest.exists():
        return provision_workspace_from_parent(pool, parent_id, resolved_dest)

    suffix = uuid4().hex[:8]
    backup_workspace = resolved_dest.with_name(f".{resolved_dest.name}.switch-backup-{suffix}")
    old_common_dir = (
        resolve_git_common_dir(resolved_dest) if (resolved_dest / ".git").is_file() else None
    )
    moved_via_git = False
    old_admin_dir: Path | None = None
    admin_backup: Path | None = None

    if old_common_dir is not None and move_git_worktree(
        old_common_dir, resolved_dest, backup_workspace
    ):
        moved_via_git = True
    else:
        if old_common_dir is not None:
            old_admin_dir = read_git_worktree_admin_dir(resolved_dest, old_common_dir)
            if old_admin_dir is not None:
                admin_backup = resolved_dest.with_name(
                    f".{resolved_dest.name}.switch-admin-{suffix}"
                )
                try:
                    shutil.copytree(old_admin_dir, admin_backup)
                except OSError:
                    remove_directory_tree(admin_backup, ignore_errors=True)
                    return False
        try:
            resolved_dest.rename(backup_workspace)
        except OSError:
            if admin_backup is not None:
                remove_directory_tree(admin_backup, ignore_errors=True)
            return False
        if old_common_dir is not None and old_admin_dir is not None:
            with acquire_git_worktree_lock(old_common_dir):
                remove_directory_tree(old_admin_dir, ignore_errors=True)

    if provision_workspace_from_parent(pool, parent_id, resolved_dest):
        remove_directory_tree(backup_workspace, ignore_errors=True)
        if admin_backup is not None:
            remove_directory_tree(admin_backup, ignore_errors=True)
        if old_common_dir is not None:
            prune_git_common_dir(old_common_dir)
        return True

    if resolved_dest.exists():
        remove_provisioned_workspace(resolved_dest)
    if moved_via_git and old_common_dir is not None:
        move_git_worktree(old_common_dir, backup_workspace, resolved_dest)
    else:
        if (
            old_common_dir is not None
            and old_admin_dir is not None
            and admin_backup is not None
            and admin_backup.is_dir()
        ):
            with acquire_git_worktree_lock(old_common_dir):
                if old_admin_dir.exists():
                    remove_directory_tree(old_admin_dir, ignore_errors=True)
                with suppress(OSError):
                    shutil.copytree(admin_backup, old_admin_dir)
        with suppress(OSError):
            backup_workspace.rename(resolved_dest)
        if old_common_dir is not None and resolved_dest.is_dir():
            repair_git_worktree(old_common_dir, resolved_dest)
    if admin_backup is not None:
        remove_directory_tree(admin_backup, ignore_errors=True)
    return False


def provision_workspace_from_parent(
    pool: ExplorationPool,
    parent_id: str,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize `dest_workspace` from `parent_id`'s live checkout or reconstructed `workspace.patch`.

    Called by `ExplorationSubflow.ensure_candidate_workspace_provisioned` and
    `replace_provisioned_workspace_from_parent`. Cleans up `dest_workspace` if applying an archived
    patch fails.
    """
    if dest_workspace.is_symlink():
        return False
    resolved_dest = dest_workspace.resolve()
    source = resolve_parent_checkout_source(pool, parent_id, exclude_workspace=resolved_dest)
    if source is None:
        return False
    source_checkout, patch_path = source
    if not provision_workspace_checkout(
        source_checkout,
        resolved_dest,
        overwrite_non_empty=overwrite_non_empty,
    ):
        return False
    if patch_path is not None:
        try:
            apply_archived_workspace_patch(resolved_dest, patch_path)
        except (OSError, ValueError, subprocess.SubprocessError):
            remove_provisioned_workspace(resolved_dest, source_checkout)
            return False
    return True


def resolve_parent_checkout_source(
    pool: ExplorationPool,
    parent_id: str,
    *,
    exclude_workspace: Path | None = None,
) -> tuple[Path, Path | None] | None:
    """Resolve `(base_checkout, optional_patch)` needed to materialize `parent_id`'s exact tree.

    Called by candidate workspace provisioning, `switch_primary_parent`, and `--reference`
    adoption so reclaimed parents with a clean archived `workspace.patch` reconstruct directly
    instead of silently falling back to another parent.

    Resolution flow:
        lookup `parent_id` in `ExplorationPool`
            +-- live populated directory exists (excluding `exclude_workspace`) --> `(checkout, None)`
            +-- archived `workspace.patch` exists
                +-- `# base-parent-id:` recorded --> match that exact parent only
                +-- otherwise                    --> BFS live ancestors (`provisioned_from_parent_id`,
                                                     `parent_exploration_ids`, then `#0`) verifying
                                                     `# base-git-head:` & `git apply --check`
            +-- otherwise                        --> `None`
    """
    try:
        parent_item = pool.get(parent_id)
    except (FileNotFoundError, KeyError):
        return None

    excluded_workspace = exclude_workspace.resolve() if exclude_workspace is not None else None

    def populated_checkout(raw_path: str | None) -> Path | None:
        if not is_populated_checkout_directory(raw_path):
            return None
        assert raw_path is not None
        with suppress(OSError):
            resolved_candidate = Path(raw_path).resolve()
            if excluded_workspace is None or not same_directory(
                resolved_candidate, excluded_workspace
            ):
                return resolved_candidate
        return None

    if live_checkout := populated_checkout(parent_item.code_workspace_path):
        return live_checkout, None

    patch_path = pool.item_directory(parent_id, parent_item.name) / "workspace.patch"
    if not patch_path.is_file() or patch_path.is_symlink():
        return None
    patch_metadata = read_archived_patch_metadata(patch_path)

    def match_patch_base(ancestor_id: str) -> tuple[Path, Path] | None:
        if (
            patch_metadata.base_parent_id is not None
            and ancestor_id != patch_metadata.base_parent_id
        ):
            return None
        try:
            ancestor_item = pool.get(ancestor_id)
        except (FileNotFoundError, KeyError):
            return None
        resolved_ancestor = populated_checkout(ancestor_item.code_workspace_path)
        if resolved_ancestor is None:
            return None
        if (
            patch_metadata.base_git_head is not None
            and resolve_git_head(resolved_ancestor) != patch_metadata.base_git_head
        ):
            return None
        if can_apply_archived_workspace_patch(resolved_ancestor, patch_path):
            return resolved_ancestor, patch_path.resolve()
        return None

    if patch_metadata.base_parent_id is not None:
        return match_patch_base(patch_metadata.base_parent_id)

    initial_ancestors = list(
        dict.fromkeys(
            [
                *(
                    [parent_item.provisioned_from_parent_id]
                    if parent_item.provisioned_from_parent_id
                    else []
                ),
                *parent_item.parent_exploration_ids,
            ]
        )
    )
    queue: deque[str] = deque(initial_ancestors)
    visited: set[str] = {parent_id}
    while queue:
        ancestor_id = queue.popleft()
        if ancestor_id in visited:
            continue
        visited.add(ancestor_id)
        if matched := match_patch_base(ancestor_id):
            return matched
        with suppress(FileNotFoundError, KeyError):
            for next_ancestor_id in pool.get(ancestor_id).parent_exploration_ids:
                if next_ancestor_id not in visited:
                    queue.append(next_ancestor_id)
    if BASELINE_ID not in visited and (matched := match_patch_base(BASELINE_ID)):
        return matched
    return None


def reclaim_retired_workspaces(
    pool: ExplorationPool,
    workspaces_directory: Path,
    *,
    protected_parent_ids: Collection[str] = (),
    shared_cache: SharedCache | None = None,
) -> list[str]:
    """Archive diffs (`workspace.patch`) and delete unreferenced `retired` workspaces."""
    if not workspaces_directory.is_dir():
        return []
    workspaces_root = workspaces_directory.resolve()
    items = pool.list()
    if not items:
        return []

    items_by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    leader_ids = frontier_leader_exploration_ids(pool)
    durable_parent_ids = (
        {BASELINE_ID}
        | leader_ids
        | {
            item.exploration_id
            for item in items
            if item.exploration_id is not None and item.status == "mature"
        }
    )
    protected_ids = set(protected_parent_ids) | {BASELINE_ID} | leader_ids
    for item in items:
        if item.status not in ("retired", "rejected"):
            if item.parent_exploration_ids:
                protected_ids.update(item.parent_exploration_ids)
            if item.provisioned_from_parent_id:
                protected_ids.add(item.provisioned_from_parent_id)
    live_paths: list[Path] = []
    baseline_repo: Path | None = None
    for item in items:
        if not item.code_workspace_path:
            continue
        resolved = Path(item.code_workspace_path).resolve()
        if item.exploration_id == BASELINE_ID and (resolved / ".git").exists():
            baseline_repo = resolved
        if (
            item.exploration_id in protected_ids
            or item.cleanup_pending
            or item.status not in ("retired", "rejected")
        ):
            live_paths.append(resolved)

    reclaim_targets: list[tuple[ExplorationItem, Path]] = []
    seen_targets: set[Path] = set()
    for item in reversed(items):
        if (
            item.status not in ("retired", "rejected")
            or item.cleanup_pending
            or item.exploration_id is None
            or item.exploration_id in protected_ids
            or not item.code_workspace_path
        ):
            continue
        raw_path = Path(item.code_workspace_path)
        if raw_path.is_symlink() or not raw_path.is_dir():
            continue
        resolved = raw_path.resolve()
        if resolved in seen_targets:
            continue
        seen_targets.add(resolved)
        if not inside_directory(resolved, workspaces_root) or same_directory(
            resolved, workspaces_root
        ):
            continue
        if any(
            same_directory(resolved, live_path)
            or inside_directory(live_path, resolved)
            or inside_directory(resolved, live_path)
            for live_path in live_paths
        ):
            continue
        reclaim_targets.append((item, resolved))

    reclaiming_paths = [resolved for _, resolved in reclaim_targets]
    reclaimed: list[str] = []
    pruned_git = False
    for item, resolved in reclaim_targets:
        assert item.exploration_id is not None
        item_dir = pool.item_directory(item.exploration_id, item.name)
        patch_path = item_dir / "workspace.patch"
        if item_dir.is_dir() and not patch_path.exists():
            base_checkout, base_parent_id = resolve_reclaim_base_checkout(
                item,
                items_by_id,
                resolved,
                durable_parent_ids=durable_parent_ids,
                reclaiming_paths=reclaiming_paths,
            )
            archive_retired_workspace(
                resolved,
                patch_path,
                base_checkout=base_checkout,
                base_parent_id=base_parent_id,
            )
        if (resolved / ".git").is_file():
            pruned_git = True
        remove_directory_tree(resolved, ignore_errors=True)
        if not resolved.exists():
            reclaimed.append(item.exploration_id)

    if pruned_git:
        if baseline_repo is not None:
            prune_git_worktrees(baseline_repo)
        if shared_cache is not None:
            shared_cache.prune_worktrees()
    return reclaimed


# ------------------------------------------------------------------
# Patch archival and replay entry points
# ------------------------------------------------------------------


def archive_retired_workspace(
    checkout: Path,
    patch_file: Path,
    *,
    base_checkout: Path | None = None,
    base_parent_id: str | None = None,
) -> None:
    """Archive workspace diffs (`git diff` or parent-relative unified diffs) into `patch_file`.

    For Git checkouts with local commits ahead of a reachable `base_checkout` `HEAD`, diffs
    against that ancestor commit SHA and records it in `# base-git-head:` so committed work is
    preserved and reconstructible after reclamation; non-Git parents or diverged Git histories
    fall back to a parent-directory unified diff stamped with `# base-parent-id:`.
    """
    with suppress(OSError, subprocess.SubprocessError):
        if checkout.is_symlink() or not checkout.is_dir():
            return
        checkout_is_populated = is_populated_checkout_directory(checkout)
        checkout_root = checkout.resolve()
        status_header = ""
        diff_blocks: list[str] = []
        budget_bytes = 0
        untracked_rel_paths: list[str] = []

        resolved_base = (
            base_checkout.resolve()
            if is_populated_checkout_directory(base_checkout) and base_checkout is not None
            else None
        )
        valid_base_checkout = (
            resolved_base
            if resolved_base is not None and not same_directory(checkout_root, resolved_base)
            else None
        )
        use_parent_dir_diff = False
        used_parent_git_head = False
        if (checkout_root / ".git").exists():
            current_head = resolve_git_head(checkout_root)
            diff_base_head = current_head
            use_unborn_git_listing = False
            if valid_base_checkout is not None:
                parent_head = (
                    resolve_git_head(valid_base_checkout)
                    if (valid_base_checkout / ".git").exists()
                    else None
                )
                if (
                    parent_head is not None
                    and current_head is not None
                    and (
                        parent_head == current_head
                        or is_git_commit_ancestor(checkout_root, parent_head)
                    )
                ):
                    diff_base_head = parent_head
                    used_parent_git_head = True
                else:
                    use_parent_dir_diff = True
            elif current_head is None:
                use_unborn_git_listing = True

            if use_unborn_git_listing:
                untracked_rel_paths.extend(list_workspace_relative_paths(checkout_root))
            elif not use_parent_dir_diff:
                diff_target = diff_base_head or "HEAD"
                status_proc = subprocess.run(
                    [
                        "git",
                        "-c",
                        "core.quotepath=false",
                        "-C",
                        str(checkout_root),
                        "status",
                        "--short",
                        "--untracked-files=all",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                diff_proc = subprocess.run(
                    [
                        "git",
                        "-c",
                        "core.quotepath=false",
                        "-C",
                        str(checkout_root),
                        "diff",
                        diff_target,
                        "--no-ext-diff",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                ls_proc = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(checkout_root),
                        "ls-files",
                        "--others",
                        "--exclude-standard",
                        "-z",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                if diff_proc.stdout.strip():
                    tracked_diff = diff_proc.stdout.rstrip() + "\n"
                    diff_blocks.append(tracked_diff)
                    budget_bytes += len(tracked_diff.encode("utf-8"))
                if ls_proc.returncode == 0 and ls_proc.stdout:
                    for raw_entry in ls_proc.stdout.split(b"\x00"):
                        if not raw_entry:
                            continue
                        with suppress(UnicodeDecodeError):
                            untracked_rel_paths.append(raw_entry.decode("utf-8"))
                committed_status = ""
                if (
                    diff_base_head is not None
                    and current_head is not None
                    and diff_base_head != current_head
                ):
                    name_status_proc = subprocess.run(
                        [
                            "git",
                            "-c",
                            "core.quotepath=false",
                            "-C",
                            str(checkout_root),
                            "diff",
                            "--name-status",
                            diff_base_head,
                        ],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=10,
                        check=False,
                        creationflags=BACKGROUND_PROCESS_FLAGS,
                    )
                    committed_status = name_status_proc.stdout.strip()
                if (
                    status_proc.stdout.strip()
                    or committed_status
                    or diff_blocks
                    or untracked_rel_paths
                ):
                    header_parts: list[str] = []
                    if diff_base_head is not None:
                        header_parts.append(f"# base-git-head: {diff_base_head}")
                    if used_parent_git_head and base_parent_id:
                        header_parts.append(f"# base-git-parent-id: {base_parent_id}")
                    if status_proc.stdout.strip():
                        header_parts.append(f"# git status --short\n{status_proc.stdout.rstrip()}")
                    elif committed_status:
                        header_parts.append(f"# git diff --name-status\n{committed_status}")
                    if header_parts:
                        status_header = "\n".join(header_parts) + "\n"
                        budget_bytes += len(status_header.encode("utf-8"))
                elif (
                    checkout_is_populated
                    and valid_base_checkout is not None
                    and diff_base_head is not None
                    and status_proc.returncode == 0
                    and diff_proc.returncode == 0
                    and ls_proc.returncode == 0
                ):
                    parent_hint = (
                        f"# base-git-parent-id: {base_parent_id}\n"
                        if (used_parent_git_head and base_parent_id)
                        else ""
                    )
                    status_header = (
                        f"# base-git-head: {diff_base_head}\n{parent_hint}# clean-checkout: true\n"
                    )
                    budget_bytes += len(status_header.encode("utf-8"))

        if (not (checkout_root / ".git").exists() or use_parent_dir_diff) and (
            valid_base_checkout is not None
        ):
            base_files = set(list_workspace_relative_paths(valid_base_checkout))
            current_files = set(list_workspace_relative_paths(checkout_root))
            status_lines: list[str] = []
            parent_diffs: list[str] = []
            skipped_diff_entry = False
            for rel_str in sorted(base_files | current_files):
                in_base = rel_str in base_files
                in_current = rel_str in current_files
                if in_base and not in_current:
                    old_entry = read_utf8_archive_file(valid_base_checkout, rel_str)
                    if old_entry is None:
                        skipped_diff_entry = True
                        continue
                    old_text, old_exec = old_entry
                    status_lines.append(f"D  {rel_str}")
                    parent_diffs.append(
                        format_deleted_file_diff(rel_str, old_text, executable=old_exec)
                    )
                elif not in_base and in_current:
                    status_lines.append(f"A  {rel_str}")
                    untracked_rel_paths.append(rel_str)
                else:
                    old_path = safe_regular_checkout_file(valid_base_checkout, rel_str)
                    new_path = safe_regular_checkout_file(checkout_root, rel_str)
                    if old_path is None or new_path is None:
                        skipped_diff_entry = True
                        continue
                    try:
                        old_stat = old_path.stat()
                        new_stat = new_path.stat()
                        old_exec = os.name != "nt" and bool(old_stat.st_mode & 0o111)
                        new_exec = os.name != "nt" and bool(new_stat.st_mode & 0o111)
                        if (
                            old_stat.st_size == new_stat.st_size
                            and old_exec == new_exec
                            and old_stat.st_size <= MAX_ARCHIVED_DIFF_BYTES
                            and old_path.read_bytes() == new_path.read_bytes()
                        ):
                            continue
                    except OSError:
                        skipped_diff_entry = True
                        continue
                    old_entry = read_utf8_archive_file(valid_base_checkout, rel_str)
                    new_entry = read_utf8_archive_file(checkout_root, rel_str)
                    if old_entry is None or new_entry is None:
                        skipped_diff_entry = True
                        continue
                    old_text, old_exec = old_entry
                    new_text, new_exec = new_entry
                    old_norm = old_text.replace("\r\n", "\n")
                    new_norm = new_text.replace("\r\n", "\n")
                    if old_norm == new_norm and old_exec == new_exec:
                        continue
                    status_lines.append(f"M  {rel_str}")
                    parent_diffs.append(
                        format_modified_file_diff(
                            rel_str,
                            old_norm,
                            new_norm,
                            old_executable=old_exec,
                            new_executable=new_exec,
                        )
                    )
            if status_lines:
                base_prefix = f"# base-parent-id: {base_parent_id}\n" if base_parent_id else ""
                status_header = (
                    f"{base_prefix}# workspace diff vs parent\n" + "\n".join(status_lines) + "\n"
                )
                budget_bytes += len(status_header.encode("utf-8"))
            elif (
                checkout_is_populated
                and not skipped_diff_entry
                and not parent_diffs
                and not untracked_rel_paths
            ):
                base_prefix = f"# base-parent-id: {base_parent_id}\n" if base_parent_id else ""
                status_header = f"{base_prefix}# clean-checkout: true\n"
                budget_bytes += len(status_header.encode("utf-8"))
            if parent_diffs:
                joined_parent = "".join(parent_diffs)
                diff_blocks.append(joined_parent)
                budget_bytes += len(joined_parent.encode("utf-8"))
        elif not (checkout_root / ".git").exists():
            untracked_rel_paths.extend(list_workspace_relative_paths(checkout_root))

        truncation_marker = "\n# [truncated]\n"
        reserved_bytes = (1 if status_header else 0) + len(truncation_marker.encode("utf-8"))
        truncated_early = False
        if tracked_blocks := list(diff_blocks):
            diff_blocks.clear()
            budget_bytes = len(status_header.encode("utf-8")) if status_header else 0
            for full_tracked in tracked_blocks:
                for file_patch in split_git_diff_blocks(full_tracked):
                    entry_bytes = len(file_patch.encode("utf-8"))
                    if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                        truncated_early = True
                        continue
                    diff_blocks.append(file_patch)
                    budget_bytes += entry_bytes
        for rel_str in untracked_rel_paths:
            if budget_bytes + reserved_bytes >= MAX_ARCHIVED_DIFF_BYTES:
                truncated_early = True
                break
            current_file = safe_regular_checkout_file(checkout_root, rel_str)
            if current_file is None:
                continue
            try:
                if current_file.stat().st_size > MAX_ARCHIVED_DIFF_BYTES:
                    truncated_early = True
                    continue
            except OSError:
                continue
            entry_data = read_utf8_archive_file(checkout_root, rel_str)
            if entry_data is None:
                continue
            text, executable = entry_data
            patch_entry = format_untracked_file_diff(rel_str, text, executable=executable)
            entry_bytes = len(patch_entry.encode("utf-8"))
            if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                truncated_early = True
                continue
            diff_blocks.append(patch_entry)
            budget_bytes += entry_bytes

        if status_header and diff_blocks:
            combined = f"{status_header}\n{''.join(diff_blocks)}"
        elif diff_blocks:
            combined = "".join(diff_blocks)
        elif status_header:
            combined = status_header
        else:
            return

        encoded = combined.encode("utf-8")
        if len(encoded) > MAX_ARCHIVED_DIFF_BYTES:
            limit = MAX_ARCHIVED_DIFF_BYTES - len(truncation_marker.encode("utf-8"))
            combined = (
                encoded[:limit].decode("utf-8", errors="ignore").rstrip("\n") + truncation_marker
            )
        elif truncated_early:
            combined = combined.rstrip("\n") + truncation_marker
        write_private_text(patch_file, combined, newline="\n")


def apply_archived_workspace_patch(
    checkout: Path,
    patch_file: Path,
    *,
    commit_message: str | None = None,
) -> None:
    """Apply an archived `workspace.patch` onto `checkout` and optionally commit onto detached HEAD."""
    if checkout.is_symlink() or not checkout.is_dir():
        raise ValueError(f"Target checkout {checkout} is not a non-symlink directory.")
    patch_metadata = read_archived_patch_metadata(patch_file)
    resolved = checkout.resolve()
    has_git = (resolved / ".git").exists()
    if patch_metadata.is_clean_checkout:
        if patch_metadata.base_git_head is not None:
            if not has_git or resolve_git_head(resolved) != patch_metadata.base_git_head:
                raise ValueError(
                    f"Clean archived patch {patch_file} requires Git HEAD {patch_metadata.base_git_head}."
                )
            with suppress(OSError, subprocess.SubprocessError):
                reset_git_checkout_to_head(resolved)
        if commit_message:
            commit_dirty_git_checkout(resolved, commit_message)
        return
    diff_body = extract_archived_patch_diff(patch_file)
    if not diff_body:
        raise ValueError(f"Archived patch {patch_file} has no untruncated unified diff blocks.")
    if has_git and patch_metadata.is_git_head_diff:
        with suppress(OSError, subprocess.SubprocessError):
            reset_git_checkout_to_head(resolved)
    env = (
        None
        if has_git
        else {**os.environ, "GIT_CEILING_DIRECTORIES": str(resolved.parent.resolve())}
    )
    proc = subprocess.run(
        ["git", "-C", str(resolved), "apply", "--whitespace=nowarn", "-"],
        input=diff_body,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if (
        proc.returncode != 0
        and has_git
        and not patch_metadata.is_git_head_diff
        and patch_metadata.base_parent_id is None
    ):
        with suppress(OSError, subprocess.SubprocessError):
            reset_git_checkout_to_head(resolved)
            proc = subprocess.run(
                ["git", "-C", str(resolved), "apply", "--whitespace=nowarn", "-"],
                input=diff_body,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(f"Failed to reconstruct checkout from {patch_file}: {detail}")
    if commit_message:
        commit_dirty_git_checkout(resolved, commit_message)


# ------------------------------------------------------------------
# Base resolution, metadata parsing, and patch verification helpers
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ArchivedPatchMetadata:
    """Base provenance metadata parsed from comment headers in `workspace.patch`."""

    base_git_head: str | None = None
    base_parent_id: str | None = None
    is_git_head_diff: bool = False
    is_clean_checkout: bool = False


def resolve_reclaim_base_checkout(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    resolved_checkout: Path,
    *,
    durable_parent_ids: Collection[str] = (),
    reclaiming_paths: Collection[Path] = (),
) -> tuple[Path | None, str | None]:
    """Return `(base_checkout, base_parent_id)` for archiving a retired Git or plain workspace.

    Walks multi-hop ancestors via BFS (`provisioned_from_parent_id`, `parent_exploration_ids`,
    plus `BASELINE_ID`), preferring durable surviving checkouts (`BASELINE_ID`, `mature` nodes,
    and frontier leaders) ahead of transient retired parents so multi-hop retired chains remain
    reconstructible after intermediate parents are reclaimed.
    """
    initial_ancestors = list(
        dict.fromkeys(
            [
                *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else []),
                *item.parent_exploration_ids,
            ]
        )
    )
    queue: deque[str] = deque(initial_ancestors)
    visited: set[str] = {item.exploration_id} if item.exploration_id is not None else set()
    ordered_ancestor_ids: list[str] = []
    while queue:
        ancestor_id = queue.popleft()
        if ancestor_id in visited:
            continue
        visited.add(ancestor_id)
        ordered_ancestor_ids.append(ancestor_id)
        ancestor_item = items_by_id.get(ancestor_id)
        if ancestor_item is not None:
            if (
                ancestor_item.provisioned_from_parent_id
                and ancestor_item.provisioned_from_parent_id not in visited
            ):
                queue.append(ancestor_item.provisioned_from_parent_id)
            for next_parent_id in ancestor_item.parent_exploration_ids:
                if next_parent_id not in visited:
                    queue.append(next_parent_id)
    if BASELINE_ID not in visited:
        ordered_ancestor_ids.append(BASELINE_ID)

    checkout_has_git = (resolved_checkout / ".git").exists()
    current_head = resolve_git_head(resolved_checkout) if checkout_has_git else None
    best_candidate: tuple[int, Path, str] | None = None
    for parent_id in ordered_ancestor_ids:
        parent_item = items_by_id.get(parent_id)
        if parent_item is None or not is_populated_checkout_directory(
            parent_item.code_workspace_path
        ):
            continue
        assert parent_item.code_workspace_path is not None
        resolved_parent = Path(parent_item.code_workspace_path).resolve()
        if same_directory(resolved_checkout, resolved_parent):
            continue
        is_surviving = not any(
            same_directory(resolved_parent, target_path) for target_path in reclaiming_paths
        )
        is_durable = is_surviving and parent_id in durable_parent_ids
        if not checkout_has_git:
            rank = 0 if is_durable else (1 if is_surviving else 2)
        else:
            parent_head = (
                resolve_git_head(resolved_parent) if (resolved_parent / ".git").exists() else None
            )
            git_ancestry_match = (
                current_head is not None
                and parent_head is not None
                and (
                    parent_head == current_head
                    or is_git_commit_ancestor(resolved_checkout, parent_head)
                )
            )
            if git_ancestry_match and is_durable:
                rank = 0
            elif git_ancestry_match and is_surviving:
                rank = 1
            elif is_durable:
                rank = 2
            elif is_surviving:
                rank = 3
            elif git_ancestry_match:
                rank = 4
            else:
                rank = 5
        if rank == 0:
            return resolved_parent, parent_id
        if best_candidate is None or rank < best_candidate[0]:
            best_candidate = (rank, resolved_parent, parent_id)
    if best_candidate is not None:
        return best_candidate[1], best_candidate[2]
    return None, None


def can_apply_archived_workspace_patch(base_checkout: Path, patch_file: Path) -> bool:
    """Return True if `patch_file` applies cleanly (`git apply --check`) onto `base_checkout`."""
    if not is_populated_checkout_directory(base_checkout):
        return False
    patch_metadata = read_archived_patch_metadata(patch_file)
    resolved = base_checkout.resolve()
    has_git = (resolved / ".git").exists()
    if patch_metadata.base_git_head is not None and (
        not has_git or resolve_git_head(resolved) != patch_metadata.base_git_head
    ):
        return False
    if patch_metadata.is_clean_checkout:
        return True
    diff_body = extract_archived_patch_diff(patch_file)
    if not diff_body:
        return False
    if has_git and patch_metadata.is_git_head_diff and is_git_working_tree_dirty(resolved):
        return can_apply_patch_to_git_head(resolved, diff_body)
    env = (
        None
        if has_git
        else {**os.environ, "GIT_CEILING_DIRECTORIES": str(resolved.parent.resolve())}
    )
    try:
        proc = subprocess.run(
            ["git", "-C", str(resolved), "apply", "--check", "--whitespace=nowarn", "-"],
            input=diff_body,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode == 0:
        return True
    if not has_git or patch_metadata.base_parent_id is not None:
        return False
    return can_apply_patch_to_git_head(resolved, diff_body)


def can_apply_patch_to_git_head(repo_checkout: Path, diff_body: str) -> bool:
    """Return True if `diff_body` applies cleanly onto a temporary detached worktree at `HEAD`."""
    common_dir = resolve_git_common_dir(repo_checkout)
    if common_dir is None:
        return False
    temp_worktree = Path(tempfile.mkdtemp(prefix="forersi-patch-check-"))
    try:
        with acquire_git_worktree_lock(common_dir):
            add_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_checkout),
                    "worktree",
                    "add",
                    "--detach",
                    "--force",
                    str(temp_worktree),
                    "HEAD",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if add_proc.returncode != 0:
            return False
        check_proc = subprocess.run(
            ["git", "-C", str(temp_worktree), "apply", "--check", "--whitespace=nowarn", "-"],
            input=diff_body,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        return check_proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        remove_provisioned_workspace(temp_worktree, repo_checkout)


def reset_git_checkout_to_head(checkout: Path) -> None:
    """Reset tracked edits and remove untracked files on a freshly cloned Git `checkout`."""
    subprocess.run(
        ["git", "-C", str(checkout), "checkout", "--", "."],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=15,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    subprocess.run(
        ["git", "-C", str(checkout), "clean", "-fd"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=15,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )


def read_archived_patch_metadata(patch_file: Path) -> ArchivedPatchMetadata:
    """Parse optional base provenance comment lines preceding `diff --git ` in `patch_file`."""
    if not patch_file.is_file() or patch_file.is_symlink():
        return ArchivedPatchMetadata()
    base_git_head: str | None = None
    base_parent_id: str | None = None
    is_git_head_diff = False
    is_clean_checkout = False
    saw_diff_block = False
    saw_truncation = False
    try:
        with patch_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("diff --git "):
                    saw_diff_block = True
                    break
                stripped = line.strip()
                if stripped == "# [truncated]":
                    saw_truncation = True
                elif stripped.startswith("# base-git-head:"):
                    base_git_head = stripped.split(":", 1)[1].strip() or None
                    is_git_head_diff = True
                elif stripped.startswith("# base-parent-id:"):
                    base_parent_id = stripped.split(":", 1)[1].strip() or None
                elif stripped in ("# git status --short", "# git diff --name-status"):
                    is_git_head_diff = True
                elif stripped == "# clean-checkout: true":
                    is_clean_checkout = True
    except OSError:
        return ArchivedPatchMetadata()
    return ArchivedPatchMetadata(
        base_git_head=base_git_head,
        base_parent_id=base_parent_id,
        is_git_head_diff=is_git_head_diff,
        is_clean_checkout=is_clean_checkout and not saw_diff_block and not saw_truncation,
    )


def extract_archived_patch_diff(patch_file: Path) -> str | None:
    """Extract the untruncated `diff --git ...` body from an archived `workspace.patch` file."""
    if not patch_file.is_file() or patch_file.is_symlink():
        return None
    try:
        raw = patch_file.read_text(encoding="utf-8")
    except OSError:
        return None
    if not raw or "\n# [truncated]" in raw or raw.rstrip().endswith("# [truncated]"):
        return None
    if raw.startswith("diff --git "):
        return raw if raw.endswith("\n") else f"{raw}\n"
    diff_start = raw.find("\ndiff --git ")
    if diff_start < 0:
        return None
    diff_body = raw[diff_start + 1 :]
    return diff_body if diff_body.endswith("\n") else f"{diff_body}\n"


# ------------------------------------------------------------------
# Unified diff formatting and workspace file listing helpers
# ------------------------------------------------------------------


def list_workspace_relative_paths(root: Path, *, max_files: int | None = None) -> list[str]:
    """Return sorted non-symlink relative POSIX file paths under `root`, honoring `.gitignore`."""
    if (root / ".git").exists():
        with suppress(OSError, subprocess.SubprocessError):
            listed_process = subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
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
                git_paths: list[str] = []
                seen_relative_paths: set[str] = set()
                for raw_entry in listed_process.stdout.split(b"\x00"):
                    if not raw_entry:
                        continue
                    relative_path = raw_entry.decode("utf-8", errors="surrogateescape").replace(
                        "\\", "/"
                    )
                    if relative_path in seen_relative_paths or is_ignored_workspace_rel_path(
                        relative_path
                    ):
                        continue
                    candidate_path = root / relative_path
                    if candidate_path.is_symlink() or not candidate_path.is_file():
                        continue
                    seen_relative_paths.add(relative_path)
                    git_paths.append(relative_path)
                git_paths.sort()
                return git_paths[:max_files] if max_files is not None else git_paths

    rel_paths: list[str] = []
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current_dir = Path(dirpath)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in SKIPPED_ARCHIVE_DIRS and not (current_dir / name).is_symlink()
            )
            for filename in sorted(filenames):
                if max_files is not None and len(rel_paths) >= max_files:
                    return rel_paths
                candidate_path = current_dir / filename
                if candidate_path.is_symlink():
                    continue
                rel = candidate_path.relative_to(root).as_posix()
                if not is_ignored_workspace_rel_path(rel):
                    rel_paths.append(rel)
    return rel_paths


def is_ignored_workspace_rel_path(rel_str: str) -> bool:
    """Return True if `rel_str` is empty, unsafe, cached/compiled artifact noise, or inside `.git`."""
    if not rel_str or rel_str.endswith(IGNORED_MANIFEST_SUFFIXES):
        return True
    parts = rel_str.split("/")
    return any(part in ("", ".", "..") or part in SKIPPED_ARCHIVE_DIRS for part in parts)


def read_utf8_archive_file(root: Path, rel_str: str) -> tuple[str, bool] | None:
    """Read `root / rel_str` as `(utf8_text, is_executable)` when bounded, non-binary, and non-symlink."""
    target = safe_regular_checkout_file(root, rel_str)
    if target is None:
        return None
    try:
        file_stat = target.stat()
        if file_stat.st_size > MAX_ARCHIVED_DIFF_BYTES:
            return None
        raw = target.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text, (os.name != "nt" and bool(file_stat.st_mode & 0o111))


def split_git_diff_blocks(tracked_diff: str) -> list[str]:
    """Split `git diff` output into complete per-file unified diff blocks."""
    if not tracked_diff:
        return []
    blocks: list[str] = []
    start = 0
    marker = "\ndiff --git "
    while (pos := tracked_diff.find(marker, start)) != -1:
        blocks.append(tracked_diff[start : pos + 1])
        start = pos + 1
    blocks.append(tracked_diff[start:])
    return blocks


def format_untracked_file_diff(rel_posix: str, text: str, *, executable: bool = False) -> str:
    """Format a `git apply`-compatible unified new-file diff for `rel_posix`."""
    mode = "100755" if executable else "100644"
    a_path = format_git_patch_path("a", rel_posix)
    b_path = format_git_patch_path("b", rel_posix)
    header = f"diff --git {a_path} {b_path}\nnew file mode {mode}\n"
    normalized = text.replace("\r\n", "\n")
    if not normalized:
        return header
    has_trailing_newline = normalized.endswith("\n")
    lines = normalized[:-1].split("\n") if has_trailing_newline else normalized.split("\n")
    count_spec = "1" if len(lines) == 1 else f"1,{len(lines)}"
    body = "".join(f"+{line}\n" for line in lines)
    if not has_trailing_newline:
        body += "\\ No newline at end of file\n"
    return f"{header}--- /dev/null\n+++ {b_path}\n@@ -0,0 +{count_spec} @@\n{body}"


def format_deleted_file_diff(rel_posix: str, text: str, *, executable: bool = False) -> str:
    """Format a `git apply`-compatible unified deleted-file diff for `rel_posix`."""
    mode = "100755" if executable else "100644"
    a_path = format_git_patch_path("a", rel_posix)
    b_path = format_git_patch_path("b", rel_posix)
    header = f"diff --git {a_path} {b_path}\ndeleted file mode {mode}\n"
    normalized = text.replace("\r\n", "\n")
    if not normalized:
        return header
    has_trailing_newline = normalized.endswith("\n")
    lines = normalized[:-1].split("\n") if has_trailing_newline else normalized.split("\n")
    count_spec = "1" if len(lines) == 1 else f"1,{len(lines)}"
    body = "".join(f"-{line}\n" for line in lines)
    if not has_trailing_newline:
        body += "\\ No newline at end of file\n"
    return f"{header}--- {a_path}\n+++ /dev/null\n@@ -{count_spec} +0,0 @@\n{body}"


def format_modified_file_diff(
    rel_posix: str,
    old_text: str,
    new_text: str,
    *,
    old_executable: bool = False,
    new_executable: bool = False,
) -> str:
    """Format a `git apply`-compatible unified modified-file diff for `rel_posix`."""
    a_path = format_git_patch_path("a", rel_posix)
    b_path = format_git_patch_path("b", rel_posix)
    header = f"diff --git {a_path} {b_path}\n"
    if old_executable != new_executable:
        old_mode = "100755" if old_executable else "100644"
        new_mode = "100755" if new_executable else "100644"
        header += f"old mode {old_mode}\nnew mode {new_mode}\n"
    old_norm = old_text.replace("\r\n", "\n")
    new_norm = new_text.replace("\r\n", "\n")
    if old_norm == new_norm:
        return header
    hunks = list(
        difflib.unified_diff(
            split_normalized_diff_lines(old_norm),
            split_normalized_diff_lines(new_norm),
            fromfile=a_path,
            tofile=b_path,
            lineterm="\n",
        )
    )
    if not hunks:
        return header
    adjusted = [
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in hunks
    ]
    return header + "".join(adjusted)


def split_normalized_diff_lines(normalized: str) -> list[str]:
    """Split LF-normalized text strictly on `'\\n'`, keeping `'\\n'` only on terminated lines."""
    if not normalized:
        return []
    parts = normalized.split("\n")
    if parts[-1] == "":
        return [f"{part}\n" for part in parts[:-1]]
    return [*[f"{part}\n" for part in parts[:-1]], parts[-1]]


def format_git_patch_path(prefix: str, rel_posix: str) -> str:
    """Format `<prefix>/<rel_posix>` for unified diff headers, C-quoting control/quote characters."""
    full_path = f"{prefix}/{rel_posix}"
    if not any(ord(ch) < 32 or ord(ch) == 127 or ch in {'"', "\\"} for ch in full_path):
        return full_path
    special = {
        "\\": "\\\\",
        '"': '\\"',
        "\a": "\\a",
        "\b": "\\b",
        "\f": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
        "\v": "\\v",
    }
    escaped = "".join(
        special[ch]
        if ch in special
        else (f"\\{ord(ch):03o}" if ord(ch) < 32 or ord(ch) == 127 else ch)
        for ch in full_path
    )
    return f'"{escaped}"'
