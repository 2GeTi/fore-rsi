# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Parent-based workspace provisioning, archived `workspace.patch` replay, and checkout reclamation."""

from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.git_lineage import (
    acquire_session_lineage_lock,
    clone_git_workspace_from_bundle,
    commit_workspace_snapshot_ref,
    compute_refs_digest,
    ensure_session_snapshot_namespace,
    extract_namespace_from_snapshot_ref,
    fetch_git_snapshot_bundle_refs,
    iter_pool_git_repositories,
    iter_session_lineage_bundles,
    list_git_node_snapshot_refs,
    load_snapshot_cache,
    materialize_snapshot_ref_readonly,
    node_snapshot_ref_name,
    provision_workspace_from_git_ref,
    read_session_snapshot_namespace,
    resolve_git_ref_commit,
    resolve_node_snapshot_ref,
    restore_snapshot_base_head,
    save_snapshot_cache,
    snapshot_git_lineage_nodes,
    standalone_repo_holds_surviving_refs,
    sync_external_lineage_bundles,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    acquire_git_worktree_lock,
    commit_dirty_git_checkout,
    compute_workspace_fingerprint,
    frontier_leader_exploration_ids,
    has_nested_git_marker,
    inside_directory,
    is_git_commit_ancestor,
    is_git_working_tree_dirty,
    is_populated_checkout_directory,
    move_git_worktree,
    provision_workspace_checkout,
    provision_workspace_checkout_readonly,
    prune_git_common_dir,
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
    "resolve_live_item_checkout",
    "resolve_parent_checkout_source",
]

DEFAULT_RECENT_MATURE_WORKSPACE_RETENTION = 8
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

RECLAIM_WORKSPACES_GUARD = threading.Lock()
RECLAIM_WORKSPACES_LOCKS: dict[str, threading.Lock] = {}
ACTIVE_SWITCH_TEMP_GUARD = threading.Lock()
ACTIVE_SWITCH_TEMP_PATHS: set[Path] = set()
LIVE_CHECKOUT_ACCESS_GUARD = threading.Lock()
ACTIVE_CLONE_SOURCE_COUNTS: dict[Path, int] = {}
RECLAIMING_CHECKOUT_PATHS: set[Path] = set()


# ------------------------------------------------------------------
# Parent-based provisioning, safe replacement, and checkout reclamation
# ------------------------------------------------------------------


def replace_provisioned_workspace_from_parent(
    pool: ExplorationPool,
    parent_id: str,
    dest_workspace: Path,
) -> bool:
    """Replace `dest_workspace` with a clean checkout of `parent_id`, restoring the old tree on failure.

    Called by `switch_primary_parent` so failed provisioning, OS file-lock conflicts, or Git
    worktrees with initialized submodules never leave an active candidate without its workspace.
    """
    if dest_workspace.is_symlink():
        return False
    resolved_dest = dest_workspace.resolve()
    if not resolved_dest.exists():
        return provision_workspace_from_parent(pool, parent_id, resolved_dest)

    suffix = uuid4().hex[:8]
    backup_workspace = resolved_dest.with_name(f".{resolved_dest.name}.switch-backup-{suffix}")
    admin_backup_candidate = resolved_dest.with_name(f".{resolved_dest.name}.switch-admin-{suffix}")
    old_common_dir = (
        resolve_git_common_dir(resolved_dest) if (resolved_dest / ".git").is_file() else None
    )
    moved_via_git = False
    old_admin_dir: Path | None = None
    admin_backup: Path | None = None

    with track_active_switch_temp_paths(backup_workspace, admin_backup_candidate):
        if old_common_dir is not None and move_git_worktree(
            old_common_dir, resolved_dest, backup_workspace
        ):
            moved_via_git = True
        else:
            if old_common_dir is not None:
                old_admin_dir = read_git_worktree_admin_dir(resolved_dest, old_common_dir)
                if old_admin_dir is not None:
                    admin_backup = admin_backup_candidate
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
    read_only_source: bool = False,
) -> bool:
    """Materialize `dest_workspace` from `parent_id`'s live checkout, Git snapshot ref, or `workspace.patch`.

    When `read_only_source=True` (used by `--reference` adoption and read-only `sidecar-checker`),
    materializes a standalone Git checkout without mutating `pool`'s session or `.git` directories.
    """
    if dest_workspace.is_symlink():
        return False
    resolved_dest = dest_workspace.resolve()
    clone_fn = (
        provision_workspace_checkout_readonly if read_only_source else provision_workspace_checkout
    )

    live_checkout = resolve_live_item_checkout(pool, parent_id, exclude_workspace=resolved_dest)
    if live_checkout is not None:
        with acquire_live_clone_source(live_checkout) as pinned:
            if pinned:
                if clone_fn(
                    live_checkout,
                    resolved_dest,
                    overwrite_non_empty=overwrite_non_empty,
                ):
                    return True
                if live_checkout.is_dir():
                    return False

    node_snapshot = resolve_node_snapshot_ref(pool, parent_id, exclude_workspace=resolved_dest)
    if node_snapshot is not None:
        if read_only_source:
            if materialize_snapshot_ref_readonly(
                node_snapshot,
                resolved_dest,
                overwrite_non_empty=overwrite_non_empty,
            ):
                return True
        else:
            if node_snapshot.bundle_path is not None:
                bundle_ns = extract_namespace_from_snapshot_ref(node_snapshot.ref_name)
                if (
                    bundle_ns is not None
                    and node_snapshot.common_dir is not None
                    and inside_directory(node_snapshot.common_dir, pool.workspace)
                    and fetch_git_snapshot_bundle_refs(
                        node_snapshot.common_dir,
                        node_snapshot.bundle_path,
                        namespace=bundle_ns,
                    )
                    and provision_workspace_from_git_ref(
                        node_snapshot.common_dir,
                        node_snapshot.commit_sha,
                        resolved_dest,
                        overwrite_non_empty=overwrite_non_empty,
                    )
                ):
                    return True
                if clone_git_workspace_from_bundle(
                    node_snapshot.bundle_path,
                    node_snapshot.commit_sha,
                    resolved_dest,
                    overwrite_non_empty=overwrite_non_empty,
                ):
                    return True
            elif node_snapshot.common_dir is not None and provision_workspace_from_git_ref(
                node_snapshot.common_dir,
                node_snapshot.commit_sha,
                resolved_dest,
                overwrite_non_empty=overwrite_non_empty,
            ):
                return True

    for _ in range(2):
        source = resolve_parent_checkout_source(pool, parent_id, exclude_workspace=resolved_dest)
        if source is None:
            return False
        source_checkout, patch_path = source
        if not source_checkout.is_dir():
            return False
        with acquire_live_clone_source(source_checkout) as pinned:
            if not pinned:
                continue
            if not clone_fn(
                source_checkout,
                resolved_dest,
                overwrite_non_empty=overwrite_non_empty,
            ):
                return False
        if patch_path is not None:
            try:
                apply_archived_workspace_patch(resolved_dest, patch_path)
            except (OSError, ValueError, subprocess.SubprocessError):
                remove_provisioned_workspace(
                    resolved_dest,
                    None if read_only_source else source_checkout,
                )
                return False
        return True
    return False


def resolve_parent_checkout_source(
    pool: ExplorationPool,
    parent_id: str,
    *,
    exclude_workspace: Path | None = None,
) -> tuple[Path, Path | None] | None:
    """Resolve real on-disk `(source_path, optional_patch_file)` proving `parent_id` is reconstructible.

    Always returns real readable paths on disk (never synthetic `<bundle>/refs/...` paths or
    unpacked ref subpaths) and succeeds for relocated bundle-only sessions even when `repos == []`.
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
            if is_checkout_reclaiming(resolved_candidate):
                return None
            if excluded_workspace is None or not same_directory(
                resolved_candidate, excluded_workspace
            ):
                return resolved_candidate
        return None

    if live_checkout := populated_checkout(parent_item.code_workspace_path):
        return live_checkout, None

    patch_path = pool.item_directory(parent_id, parent_item.name) / "workspace.patch"
    has_patch_file = patch_path.is_file() and not patch_path.is_symlink()
    if not parent_item.code_workspace_path and not has_patch_file:
        return None
    patch_metadata = (
        read_archived_patch_metadata(patch_path) if has_patch_file else ArchivedPatchMetadata()
    )

    node_snapshot = resolve_node_snapshot_ref(pool, parent_id, exclude_workspace=excluded_workspace)
    if node_snapshot is not None:
        real_source = (
            node_snapshot.repo_checkout or node_snapshot.bundle_path or node_snapshot.common_dir
        )
        if real_source is not None and real_source.exists():
            real_patch = patch_path.resolve() if has_patch_file else None
            return real_source, real_patch

    if not has_patch_file:
        return None

    if patch_metadata.git_snapshot_commit or patch_metadata.git_snapshot_ref:
        target_ref = patch_metadata.git_snapshot_commit or patch_metadata.git_snapshot_ref
        assert target_ref is not None
        for common_dir, repo_checkout in iter_pool_git_repositories(
            pool,
            preferred_item_id=parent_id,
            exclude_workspace=excluded_workspace,
        ):
            if resolve_git_ref_commit(common_dir, target_ref) is not None:
                return repo_checkout, patch_path.resolve()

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
    recent_mature_retention: int = DEFAULT_RECENT_MATURE_WORKSPACE_RETENTION,
) -> list[str]:
    """Snapshot Git lineage refs, export portable bundles, sweep switch orphans, and reclaim eligible checkouts.

    Serialized across threads and OS processes via `acquire_session_lineage_lock` and
    `acquire_reclaim_workspace_lock`. Never deletes checkouts containing nested `.git`
    repositories/submodules, and never deletes historical `mature` checkouts without a verified
    snapshot ref (and portable bundle when backed by an external Git repository).
    """
    if not workspaces_directory.is_dir():
        return []
    workspaces_root = workspaces_directory.resolve()
    session_root = pool.workspace.resolve()
    with (
        acquire_session_lineage_lock(session_root),
        acquire_reclaim_workspace_lock(workspaces_root),
    ):
        orphaned_common_dirs = sweep_orphaned_switch_temp_dirs(workspaces_root)
        items = pool.list()
        if not items:
            prune_affected_git_repositories(orphaned_common_dirs, shared_cache=shared_cache)
            return []

        existing_checkout_by_id, git_common_by_id = collect_existing_checkouts(items)
        session_namespace_read = read_session_snapshot_namespace(pool)
        existing_refs_by_common: dict[Path, dict[str, str]] = {}
        if session_namespace_read is not None:
            for common_dir in dict.fromkeys(git_common_by_id.values()):
                existing_refs_by_common[common_dir] = list_git_node_snapshot_refs(
                    common_dir,
                    namespace=session_namespace_read,
                )

        items_by_id = {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        cache = load_snapshot_cache(session_root)
        bundle_paths = iter_session_lineage_bundles(session_root)
        leader_ids = frontier_leader_exploration_ids(pool)
        mature_protected_ids, retired_protected_ids, non_baseline_mature_items = (
            compute_reclaim_protection_sets(
                items,
                items_by_id=items_by_id,
                existing_checkout_by_id=existing_checkout_by_id,
                git_common_by_id=git_common_by_id,
                workspaces_root=workspaces_root,
                protected_parent_ids=protected_parent_ids,
                leader_ids=leader_ids,
                recent_mature_retention=recent_mature_retention,
                session_namespace=session_namespace_read,
                bundle_paths=bundle_paths,
            )
        )

        has_non_baseline_git_worktrees = any(item_id != BASELINE_ID for item_id in git_common_by_id)
        if not has_pending_reclamation_or_snapshot_work(
            session_root=session_root,
            items=items,
            non_baseline_mature_items=non_baseline_mature_items,
            existing_checkout_by_id=existing_checkout_by_id,
            git_common_by_id=git_common_by_id,
            existing_refs_by_common=existing_refs_by_common,
            workspaces_root=workspaces_root,
            mature_protected_ids=mature_protected_ids,
            retired_protected_ids=retired_protected_ids,
            has_non_baseline_git_worktrees=has_non_baseline_git_worktrees,
            cache=cache,
        ):
            prune_affected_git_repositories(orphaned_common_dirs, shared_cache=shared_cache)
            return []

        reclaim_targets, reclaim_target_ids, durable_git_common_by_id = build_reclaim_targets(
            items,
            existing_checkout_by_id=existing_checkout_by_id,
            git_common_by_id=git_common_by_id,
            workspaces_root=workspaces_root,
            mature_protected_ids=mature_protected_ids,
            retired_protected_ids=retired_protected_ids,
        )

        # Phase 1: Incrementally snapshot Git-backed settled nodes & sync external portable bundles.
        session_namespace: str | None = None
        committed_snapshots: dict[str, tuple[Path, str, str, str | None, str | None]] = {}
        failed_bundle_common_dirs: set[Path] = set()
        cache_dirty = False
        if durable_git_common_by_id and has_non_baseline_git_worktrees:
            session_namespace = ensure_session_snapshot_namespace(pool)
            committed_snapshots, snap_dirty = snapshot_git_lineage_nodes(
                session_root,
                items,
                items_by_id=items_by_id,
                existing_checkout_by_id=existing_checkout_by_id,
                durable_git_common_by_id=durable_git_common_by_id,
                existing_refs_by_common=existing_refs_by_common,
                session_namespace=session_namespace,
                cache=cache,
            )
            external_common_dirs = {
                common_dir
                for common_dir in durable_git_common_by_id.values()
                if not inside_directory(common_dir, session_root)
            }
            failed_bundle_common_dirs, bundle_dirty = sync_external_lineage_bundles(
                session_root,
                external_common_dirs=external_common_dirs,
                session_namespace=session_namespace,
                cache=cache,
            )
            cache_dirty = snap_dirty or bundle_dirty
        if cache_dirty:
            save_snapshot_cache(session_root, cache)

        # Phase 2: Archive diffs (`workspace.patch`) and remove verified reclaimed checkouts.
        durable_parent_ids = (
            {BASELINE_ID}
            | leader_ids
            | {
                item.exploration_id
                for item in items
                if item.exploration_id is not None
                and item.status == "mature"
                and item.exploration_id not in reclaim_target_ids
            }
        )
        reclaimed, pruned_common_dirs = execute_reclaim_targets(
            pool,
            reclaim_targets=reclaim_targets,
            items_by_id=items_by_id,
            existing_checkout_by_id=existing_checkout_by_id,
            git_common_by_id=git_common_by_id,
            committed_snapshots=committed_snapshots,
            failed_bundle_common_dirs=failed_bundle_common_dirs,
            durable_parent_ids=durable_parent_ids,
            session_namespace=session_namespace or session_namespace_read,
            bundle_paths=iter_session_lineage_bundles(session_root),
            initial_pruned_common_dirs=orphaned_common_dirs,
        )

        # Phase 3: Prune stale `.git/worktrees` metadata across all touched repositories.
        prune_affected_git_repositories(pruned_common_dirs, shared_cache=shared_cache)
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
    exploration_id: str | None = None,
    parent_snapshot_ref: str | None = None,
    snapshot_commit_sha: str | None = None,
    snapshot_namespace: str | None = None,
) -> str | None:
    """Archive workspace diffs (`refs/forersi/.../node-<id>` + incremental `git diff`, or unified diffs) into `patch_file`."""
    with suppress(OSError, subprocess.SubprocessError):
        if checkout.is_symlink() or not checkout.is_dir():
            return None
        checkout_is_populated = is_populated_checkout_directory(checkout)
        checkout_root = checkout.resolve()

        if (
            exploration_id is not None
            and snapshot_namespace is not None
            and (checkout_root / ".git").exists()
        ):
            common_dir = resolve_git_common_dir(checkout_root)
            is_durable_common = common_dir is not None and (
                exploration_id == BASELINE_ID
                or (
                    not same_directory(common_dir, checkout_root)
                    and not inside_directory(common_dir, checkout_root)
                )
            )
            if is_durable_common and common_dir is not None:
                ref_name = node_snapshot_ref_name(exploration_id, namespace=snapshot_namespace)
                committed_sha = snapshot_commit_sha or commit_workspace_snapshot_ref(
                    checkout_root,
                    ref_name=ref_name,
                    parent_ref=parent_snapshot_ref,
                    message=f"ForeRSI node #{exploration_id} snapshot",
                )
                if committed_sha is not None:
                    write_git_snapshot_patch_file(
                        common_dir,
                        checkout_root=checkout_root,
                        patch_file=patch_file,
                        ref_name=ref_name,
                        snapshot_sha=committed_sha,
                        parent_snapshot_ref=parent_snapshot_ref,
                        base_checkout=base_checkout,
                        base_parent_id=base_parent_id,
                    )
                    return committed_sha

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
        status_header = ""
        diff_blocks: list[str] = []
        untracked_rel_paths: list[str] = []
        use_parent_dir_diff = False

        if (checkout_root / ".git").exists():
            status_header, diff_blocks, untracked_rel_paths, use_parent_dir_diff = (
                collect_git_fallback_diff(
                    checkout_root,
                    valid_base_checkout=valid_base_checkout,
                    base_parent_id=base_parent_id,
                    checkout_is_populated=checkout_is_populated,
                )
            )

        if (not (checkout_root / ".git").exists() or use_parent_dir_diff) and (
            valid_base_checkout is not None
        ):
            status_header, dir_diffs, added_paths = collect_directory_fallback_diff(
                checkout_root,
                valid_base_checkout=valid_base_checkout,
                base_parent_id=base_parent_id,
                checkout_is_populated=checkout_is_populated,
            )
            diff_blocks.extend(dir_diffs)
            untracked_rel_paths.extend(added_paths)
        elif not (checkout_root / ".git").exists():
            untracked_rel_paths.extend(list_workspace_relative_paths(checkout_root))

        assemble_and_write_patch(
            checkout_root,
            patch_file,
            status_header=status_header,
            diff_blocks=diff_blocks,
            untracked_rel_paths=untracked_rel_paths,
        )
    return None


def apply_archived_workspace_patch(
    checkout: Path,
    patch_file: Path,
    *,
    commit_message: str | None = None,
) -> None:
    """Apply an archived `workspace.patch` (or its `# git-snapshot-commit:` ref) onto `checkout`."""
    if checkout.is_symlink() or not checkout.is_dir():
        raise ValueError(f"Target checkout {checkout} is not a non-symlink directory.")
    resolved = checkout.resolve()
    has_git = (resolved / ".git").exists()

    patch_metadata = read_archived_patch_metadata(patch_file)
    if has_git and (patch_metadata.git_snapshot_commit or patch_metadata.git_snapshot_ref):
        for candidate_ref in (
            patch_metadata.git_snapshot_commit,
            patch_metadata.git_snapshot_ref,
        ):
            if candidate_ref and checkout_git_snapshot_in_place(resolved, candidate_ref):
                if commit_message:
                    commit_dirty_git_checkout(resolved, commit_message)
                return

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
    if patch_metadata.base_git_head is not None and (
        not has_git or resolve_git_head(resolved) != patch_metadata.base_git_head
    ):
        raise ValueError(
            f"Archived patch {patch_file} requires Git HEAD {patch_metadata.base_git_head}."
        )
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
# Reclamation planning, execution, locking, and orphan cleanup helpers
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ArchivedPatchMetadata:
    """Base provenance metadata parsed from comment headers in `workspace.patch`."""

    base_git_head: str | None = None
    base_parent_id: str | None = None
    git_snapshot_ref: str | None = None
    git_snapshot_commit: str | None = None
    git_parent_ref: str | None = None
    is_git_head_diff: bool = False
    is_clean_checkout: bool = False


def collect_existing_checkouts(
    items: Sequence[ExplorationItem],
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Map live on-disk `exploration_id`s to resolved directories and durable Git `common_dir`s."""
    existing_checkout_by_id: dict[str, Path] = {}
    git_common_by_id: dict[str, Path] = {}
    for item in items:
        if item.exploration_id is None or not item.code_workspace_path:
            continue
        raw_path = Path(item.code_workspace_path)
        if raw_path.is_symlink() or not raw_path.is_dir():
            continue
        resolved = raw_path.resolve()
        existing_checkout_by_id[item.exploration_id] = resolved
        if (resolved / ".git").exists():
            common_dir = resolve_git_common_dir(resolved)
            if common_dir is not None and (
                item.exploration_id == BASELINE_ID
                or (
                    not same_directory(common_dir, resolved)
                    and not inside_directory(common_dir, resolved)
                )
            ):
                git_common_by_id[item.exploration_id] = common_dir
    return existing_checkout_by_id, git_common_by_id


def compute_reclaim_protection_sets(
    items: Sequence[ExplorationItem],
    *,
    items_by_id: Mapping[str, ExplorationItem],
    existing_checkout_by_id: Mapping[str, Path],
    git_common_by_id: Mapping[str, Path],
    workspaces_root: Path,
    protected_parent_ids: Collection[str],
    leader_ids: set[str],
    recent_mature_retention: int,
    session_namespace: str | None,
    bundle_paths: Sequence[Path],
) -> tuple[set[str], set[str], list[ExplorationItem]]:
    """Compute protected node ID sets for `mature` and `retired`/`rejected` reclamation."""
    retention_window = max(0, int(recent_mature_retention))
    non_baseline_mature_items = [
        item
        for item in items
        if item.status == "mature"
        and not item.cleanup_pending
        and item.exploration_id not in (None, BASELINE_ID)
        and item.exploration_id in existing_checkout_by_id
        and inside_directory(existing_checkout_by_id[item.exploration_id], workspaces_root)
        and not same_directory(existing_checkout_by_id[item.exploration_id], workspaces_root)
    ]
    active_referenced_ids: set[str] = set()
    for item in items:
        if item.status in ACTIVE_EXPLORATION_STATUSES:
            if item.parent_exploration_ids:
                active_referenced_ids.update(item.parent_exploration_ids)
            if item.provisioned_from_parent_id:
                active_referenced_ids.add(item.provisioned_from_parent_id)

    recent_mature_ids = {
        item.exploration_id
        for item in (non_baseline_mature_items[-retention_window:] if retention_window > 0 else ())
        if item.exploration_id is not None
    }
    mature_protected_ids = (
        set(protected_parent_ids)
        | {BASELINE_ID}
        | leader_ids
        | active_referenced_ids
        | recent_mature_ids
    )
    retired_protected_ids = (
        set(protected_parent_ids) | {BASELINE_ID} | leader_ids | active_referenced_ids
    )
    for item in items:
        if (
            item.status == "mature"
            and item.exploration_id in existing_checkout_by_id
            and item.exploration_id not in git_common_by_id
        ):
            if item.parent_exploration_ids:
                retired_protected_ids.update(item.parent_exploration_ids)
            if item.provisioned_from_parent_id:
                retired_protected_ids.add(item.provisioned_from_parent_id)
    for item in items:
        item_id = item.exploration_id
        if (
            item_id is None
            or item.status not in ("retired", "rejected")
            or item_id not in existing_checkout_by_id
        ):
            continue
        resolved = existing_checkout_by_id[item_id]
        if (resolved / ".git").is_dir() and standalone_repo_holds_surviving_refs(
            resolved,
            owner_item_id=item_id,
            items_by_id=items_by_id,
            existing_checkout_by_id=existing_checkout_by_id,
            session_namespace=session_namespace,
            bundle_paths=bundle_paths,
        ):
            retired_protected_ids.add(item_id)
    return mature_protected_ids, retired_protected_ids, non_baseline_mature_items


def is_cached_skipped_node(
    item_id: str,
    checkout: Path,
    common_dir: Path,
    cache: Mapping[str, Any],
) -> bool:
    """Return True if `item_id` was already skipped at this exact `(fingerprint, common_dir, nested_git)`."""
    skipped_map = cache.get("skipped_nodes")
    if not isinstance(skipped_map, Mapping):
        return False
    entry = skipped_map.get(item_id)
    if not isinstance(entry, Mapping):
        return False
    current_fp = compute_workspace_fingerprint(checkout)
    return (
        current_fp is not None
        and entry.get("fingerprint") == current_fp
        and entry.get("common_dir") == str(common_dir)
        and entry.get("has_nested_git") == has_nested_git_marker(checkout)
    )


def has_pending_reclamation_or_snapshot_work(
    *,
    session_root: Path,
    items: Sequence[ExplorationItem],
    non_baseline_mature_items: Sequence[ExplorationItem],
    existing_checkout_by_id: Mapping[str, Path],
    git_common_by_id: Mapping[str, Path],
    existing_refs_by_common: Mapping[Path, dict[str, str]],
    workspaces_root: Path,
    mature_protected_ids: set[str],
    retired_protected_ids: set[str],
    has_non_baseline_git_worktrees: bool,
    cache: Mapping[str, Any],
) -> bool:
    """Return True when retired/excess-mature checkouts, unsnapshotted Git nodes, or stale bundles exist."""
    for item in items:
        item_id = item.exploration_id
        if (
            item_id is None
            or item.cleanup_pending
            or item.status not in ("retired", "rejected")
            or item_id in retired_protected_ids
            or item_id not in existing_checkout_by_id
        ):
            continue
        resolved = existing_checkout_by_id[item_id]
        if (
            inside_directory(resolved, workspaces_root)
            and not same_directory(resolved, workspaces_root)
            and not has_nested_git_marker(resolved)
        ):
            return True

    for item in non_baseline_mature_items:
        item_id = item.exploration_id
        if (
            item_id is None
            or item_id in mature_protected_ids
            or item_id not in existing_checkout_by_id
            or item_id not in git_common_by_id
        ):
            continue
        resolved = existing_checkout_by_id[item_id]
        common_dir = git_common_by_id[item_id]
        if not has_nested_git_marker(resolved) and not is_cached_skipped_node(
            item_id, resolved, common_dir, cache
        ):
            return True

    if not has_non_baseline_git_worktrees:
        return False

    raw_nodes = cache.get("nodes")
    cached_nodes: Mapping[str, Any] = raw_nodes if isinstance(raw_nodes, Mapping) else {}
    for item in items:
        item_id = item.exploration_id
        if (
            item_id is None
            or item.cleanup_pending
            or item.status not in ("mature", "retired", "rejected")
            or item_id not in git_common_by_id
            or item_id not in existing_checkout_by_id
        ):
            continue
        common_dir = git_common_by_id[item_id]
        resolved = existing_checkout_by_id[item_id]
        existing_ref_sha = existing_refs_by_common.get(common_dir, {}).get(item_id)
        if existing_ref_sha is not None:
            cached_entry = cached_nodes.get(item_id)
            if (
                isinstance(cached_entry, Mapping)
                and cached_entry.get("commit_sha") == existing_ref_sha
                and cached_entry.get("common_dir") == str(common_dir)
                and (
                    item.verified_workspace_fingerprint is None
                    or cached_entry.get("fingerprint") == item.verified_workspace_fingerprint
                )
            ):
                continue
        if not has_nested_git_marker(resolved) and not is_cached_skipped_node(
            item_id, resolved, common_dir, cache
        ):
            return True

    raw_bundles = cache.get("bundles")
    bundles_meta: Mapping[str, Any] = raw_bundles if isinstance(raw_bundles, Mapping) else {}
    raw_failed = cache.get("failed_bundles")
    failed_meta: Mapping[str, Any] = raw_failed if isinstance(raw_failed, Mapping) else {}
    for common_dir in dict.fromkeys(git_common_by_id.values()):
        if inside_directory(common_dir, session_root):
            continue
        refs_map = existing_refs_by_common.get(common_dir, {})
        if not refs_map:
            continue
        digest = compute_refs_digest(refs_map)
        common_key = str(common_dir.resolve())
        saved = bundles_meta.get(common_key)
        saved_bundle = (
            Path(saved["bundle_path"])
            if isinstance(saved, Mapping) and isinstance(saved.get("bundle_path"), str)
            else None
        )
        if (
            isinstance(saved, Mapping)
            and saved.get("refs_digest") == digest
            and saved_bundle is not None
            and saved_bundle.is_file()
        ):
            continue
        if failed_meta.get(common_key) == digest:
            continue
        return True
    return False


def build_reclaim_targets(
    items: Sequence[ExplorationItem],
    *,
    existing_checkout_by_id: Mapping[str, Path],
    git_common_by_id: Mapping[str, Path],
    workspaces_root: Path,
    mature_protected_ids: set[str],
    retired_protected_ids: set[str],
) -> tuple[
    list[tuple[ExplorationItem, Path, bool, tuple[ExplorationItem, ...]]],
    set[str],
    dict[str, Path],
]:
    """Select non-overlapping, nested-Git-free reclaim targets and durable surviving `common_dir`s."""
    candidate_reclaim_ids: set[str] = set()
    for item in items:
        item_id = item.exploration_id
        if item_id is None or item.cleanup_pending or item_id not in existing_checkout_by_id:
            continue
        resolved = existing_checkout_by_id[item_id]
        if (
            not inside_directory(resolved, workspaces_root)
            or same_directory(resolved, workspaces_root)
            or has_nested_git_marker(resolved)
        ):
            continue
        if (item.status in ("retired", "rejected") and item_id not in retired_protected_ids) or (
            item.status == "mature"
            and item_id not in mature_protected_ids
            and item_id in git_common_by_id
        ):
            candidate_reclaim_ids.add(item_id)

    live_paths: list[Path] = []
    for item in items:
        if not item.code_workspace_path:
            continue
        item_id = item.exploration_id
        if item_id in candidate_reclaim_ids:
            continue
        resolved = Path(item.code_workspace_path).resolve()
        if (
            item_id in retired_protected_ids
            or item_id in mature_protected_ids
            or item.cleanup_pending
            or item.status not in ("retired", "rejected")
        ):
            live_paths.append(resolved)
            if item_id is not None and item_id in git_common_by_id:
                live_paths.append(git_common_by_id[item_id])

    grouped_candidates: dict[Path, list[ExplorationItem]] = {}
    for item in reversed(items):
        item_id = item.exploration_id
        if item_id is None or item_id not in candidate_reclaim_ids:
            continue
        resolved = existing_checkout_by_id[item_id]
        if any(
            same_directory(resolved, live_path)
            or inside_directory(live_path, resolved)
            or inside_directory(resolved, live_path)
            for live_path in live_paths
        ):
            continue
        grouped_candidates.setdefault(resolved, []).append(item)

    reclaim_targets: list[tuple[ExplorationItem, Path, bool, tuple[ExplorationItem, ...]]] = []
    for resolved, group in grouped_candidates.items():
        mature_members = [member for member in group if member.status == "mature"]
        primary_item = mature_members[0] if mature_members else group[0]
        reclaim_targets.append((primary_item, resolved, bool(mature_members), tuple(group)))

    reclaiming_paths = [resolved for _, resolved, _, _ in reclaim_targets]
    reclaim_target_ids = {
        member.exploration_id
        for _, _, _, group in reclaim_targets
        for member in group
        if member.exploration_id is not None
    }
    durable_git_common_by_id = {
        item_id: common_dir
        for item_id, common_dir in git_common_by_id.items()
        if not any(
            same_directory(common_dir, target_path) or inside_directory(common_dir, target_path)
            for target_path in reclaiming_paths
        )
    }
    return reclaim_targets, reclaim_target_ids, durable_git_common_by_id


def execute_reclaim_targets(
    pool: ExplorationPool,
    *,
    reclaim_targets: Sequence[tuple[ExplorationItem, Path, bool, tuple[ExplorationItem, ...]]],
    items_by_id: Mapping[str, ExplorationItem],
    existing_checkout_by_id: Mapping[str, Path],
    git_common_by_id: Mapping[str, Path],
    committed_snapshots: Mapping[str, tuple[Path, str, str, str | None, str | None]],
    failed_bundle_common_dirs: set[Path],
    durable_parent_ids: set[str],
    session_namespace: str | None,
    bundle_paths: Sequence[Path],
    initial_pruned_common_dirs: Collection[Path],
) -> tuple[list[str], set[Path]]:
    """Archive diffs and remove verified reclaim target directories safely."""
    reclaiming_paths = [resolved for _, resolved, _, _ in reclaim_targets]
    reclaimed: list[str] = []
    removed_ids: set[str] = set()
    pruned_common_dirs: set[Path] = set(initial_pruned_common_dirs)

    for item, resolved, is_mature_target, group_items in reclaim_targets:
        assert item.exploration_id is not None
        item_id = item.exploration_id
        if has_nested_git_marker(resolved):
            continue
        group_ids = {
            member.exploration_id for member in group_items if member.exploration_id is not None
        }
        if (resolved / ".git").is_dir() and (
            any(
                other_id not in group_ids
                and other_id not in removed_ids
                and (
                    same_directory(other_common, resolved)
                    or inside_directory(other_common, resolved)
                )
                for other_id, other_common in git_common_by_id.items()
            )
            or standalone_repo_holds_surviving_refs(
                resolved,
                owner_item_id=item_id,
                items_by_id=items_by_id,
                existing_checkout_by_id=existing_checkout_by_id,
                session_namespace=session_namespace,
                bundle_paths=bundle_paths,
            )
        ):
            continue

        snapshot_record = committed_snapshots.get(item_id)
        if snapshot_record is not None:
            common_dir, node_ref, snapshot_sha, _, _ = snapshot_record
            verified_sha = resolve_git_ref_commit(common_dir, node_ref)
            if verified_sha != snapshot_sha or common_dir in failed_bundle_common_dirs:
                if is_mature_target:
                    continue
                snapshot_record = None
            else:
                for member in group_items:
                    if member.exploration_id is None:
                        continue
                    member_id = member.exploration_id
                    member_dir = pool.item_directory(member_id, member.name)
                    member_patch = member_dir / "workspace.patch"
                    member_snap = committed_snapshots.get(member_id)
                    if member_snap is None:
                        continue
                    _, m_ref, m_sha, m_parent_ref, m_parent_id = member_snap
                    existing_meta = (
                        read_archived_patch_metadata(member_patch)
                        if member_patch.exists()
                        else None
                    )
                    if member_dir.is_dir() and (
                        existing_meta is None
                        or existing_meta.git_snapshot_ref != m_ref
                        or existing_meta.git_snapshot_commit != m_sha
                    ):
                        archive_retired_workspace(
                            resolved,
                            member_patch,
                            base_parent_id=m_parent_id,
                            exploration_id=member_id,
                            parent_snapshot_ref=m_parent_ref,
                            snapshot_commit_sha=m_sha,
                            snapshot_namespace=session_namespace,
                        )
                with claim_checkout_for_reclamation(resolved) as claimed:
                    if not claimed:
                        continue
                    if (resolved / ".git").is_file():
                        pruned_common_dirs.add(common_dir)
                    remove_directory_tree(resolved, ignore_errors=True)
                    if not resolved.exists():
                        reclaimed.append(item_id)
                        removed_ids.update(group_ids)
                continue

        if is_mature_target:
            # Never reclaim a historical `mature` checkout unless its Git snapshot ref is verified.
            continue

        for member in group_items:
            if member.exploration_id is None:
                continue
            member_dir = pool.item_directory(member.exploration_id, member.name)
            member_patch = member_dir / "workspace.patch"
            if member_dir.is_dir() and not member_patch.exists():
                base_checkout, base_parent_id = resolve_reclaim_base_checkout(
                    member,
                    items_by_id,
                    resolved,
                    durable_parent_ids=durable_parent_ids,
                    reclaiming_paths=reclaiming_paths,
                )
                archive_retired_workspace(
                    resolved,
                    member_patch,
                    base_checkout=base_checkout,
                    base_parent_id=base_parent_id,
                )
        with claim_checkout_for_reclamation(resolved) as claimed:
            if not claimed:
                continue
            if (resolved / ".git").is_file():
                target_common = resolve_git_common_dir(resolved)
                if target_common is not None:
                    pruned_common_dirs.add(target_common)
            remove_directory_tree(resolved, ignore_errors=True)
            if not resolved.exists():
                reclaimed.append(item_id)
                removed_ids.update(group_ids)

    return reclaimed, pruned_common_dirs


@contextmanager
def acquire_reclaim_workspace_lock(workspaces_root: Path) -> Generator[None]:
    """Serialize `reclaim_retired_workspaces` per resolved `workspaces_root` across threads."""
    key = str(workspaces_root.resolve())
    with RECLAIM_WORKSPACES_GUARD:
        lock = RECLAIM_WORKSPACES_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            RECLAIM_WORKSPACES_LOCKS[key] = lock
    with lock:
        yield


@contextmanager
def track_active_switch_temp_paths(*paths: Path) -> Generator[None]:
    """Register in-flight `switch_primary_parent` backup/admin paths so reclamation skips them."""
    resolved_paths = tuple(path.resolve() for path in paths)
    with ACTIVE_SWITCH_TEMP_GUARD:
        ACTIVE_SWITCH_TEMP_PATHS.update(resolved_paths)
    try:
        yield
    finally:
        with ACTIVE_SWITCH_TEMP_GUARD:
            ACTIVE_SWITCH_TEMP_PATHS.difference_update(resolved_paths)


def is_checkout_reclaiming(candidate: Path) -> bool:
    """Return True if `candidate` overlaps a directory currently being deleted by reclamation."""
    resolved = candidate.resolve()
    with LIVE_CHECKOUT_ACCESS_GUARD:
        return any(
            same_directory(resolved, active)
            or inside_directory(resolved, active)
            or inside_directory(active, resolved)
            for active in RECLAIMING_CHECKOUT_PATHS
        )


@contextmanager
def acquire_live_clone_source(candidate: Path) -> Generator[bool]:
    """Pin `candidate` against concurrent reclamation while `provision_workspace_from_parent` clones it."""
    resolved = candidate.resolve()
    acquired = False
    with LIVE_CHECKOUT_ACCESS_GUARD:
        if not any(
            same_directory(resolved, active)
            or inside_directory(resolved, active)
            or inside_directory(active, resolved)
            for active in RECLAIMING_CHECKOUT_PATHS
        ) and is_populated_checkout_directory(resolved):
            ACTIVE_CLONE_SOURCE_COUNTS[resolved] = ACTIVE_CLONE_SOURCE_COUNTS.get(resolved, 0) + 1
            acquired = True
    try:
        yield acquired
    finally:
        if acquired:
            with LIVE_CHECKOUT_ACCESS_GUARD:
                remaining = ACTIVE_CLONE_SOURCE_COUNTS.get(resolved, 0) - 1
                if remaining > 0:
                    ACTIVE_CLONE_SOURCE_COUNTS[resolved] = remaining
                else:
                    ACTIVE_CLONE_SOURCE_COUNTS.pop(resolved, None)


@contextmanager
def claim_checkout_for_reclamation(target: Path) -> Generator[bool]:
    """Mark `target` as reclaiming-in-progress if no concurrent clone reader currently pins it."""
    resolved = target.resolve()
    claimed = False
    with LIVE_CHECKOUT_ACCESS_GUARD:
        if not any(
            same_directory(resolved, pinned)
            or inside_directory(resolved, pinned)
            or inside_directory(pinned, resolved)
            for pinned in ACTIVE_CLONE_SOURCE_COUNTS
        ):
            RECLAIMING_CHECKOUT_PATHS.add(resolved)
            claimed = True
    try:
        yield claimed
    finally:
        if claimed:
            with LIVE_CHECKOUT_ACCESS_GUARD:
                RECLAIMING_CHECKOUT_PATHS.discard(resolved)


def sweep_orphaned_switch_temp_dirs(workspaces_root: Path) -> set[Path]:
    """Remove crashed `.switch-backup-*` / `.switch-admin-*` dirs not owned by an active switch."""
    affected_common_dirs: set[Path] = set()
    with suppress(OSError), os.scandir(workspaces_root) as entries:
        for entry in entries:
            name = entry.name
            if not name.startswith(".") or (
                ".switch-backup-" not in name and ".switch-admin-" not in name
            ):
                continue
            candidate = Path(entry.path)
            if candidate.is_symlink() or not candidate.is_dir():
                continue
            resolved = candidate.resolve()
            with ACTIVE_SWITCH_TEMP_GUARD:
                if resolved in ACTIVE_SWITCH_TEMP_PATHS:
                    continue
            if (resolved / ".git").is_file():
                common_dir = resolve_git_common_dir(resolved)
                if common_dir is not None:
                    affected_common_dirs.add(common_dir)
            remove_directory_tree(resolved, ignore_errors=True)
    return affected_common_dirs


def prune_affected_git_repositories(
    common_dirs: Collection[Path],
    *,
    shared_cache: SharedCache | None = None,
) -> None:
    """Prune stale Git worktree admin directories for each affected `common_dir` and `shared_cache`."""
    if not common_dirs:
        return
    for common_dir in dict.fromkeys(path.resolve() for path in common_dirs):
        prune_git_common_dir(common_dir)
    if shared_cache is not None:
        shared_cache.prune_worktrees()


def resolve_live_item_checkout(
    pool: ExplorationPool,
    item_id: str,
    *,
    exclude_workspace: Path | None = None,
) -> Path | None:
    """Return `item_id`'s live populated checkout path (excluding `exclude_workspace`), or `None`."""
    try:
        item = pool.get(item_id)
    except (FileNotFoundError, KeyError):
        return None
    if not is_populated_checkout_directory(item.code_workspace_path):
        return None
    assert item.code_workspace_path is not None
    with suppress(OSError):
        resolved = Path(item.code_workspace_path).resolve()
        if is_checkout_reclaiming(resolved):
            return None
        if exclude_workspace is None or not same_directory(resolved, exclude_workspace.resolve()):
            return resolved
    return None


# ------------------------------------------------------------------
# Diff generation, snapshot checkout, and patch metadata helpers
# ------------------------------------------------------------------


def write_git_snapshot_patch_file(
    common_dir: Path,
    *,
    checkout_root: Path,
    patch_file: Path,
    ref_name: str,
    snapshot_sha: str,
    parent_snapshot_ref: str | None,
    base_checkout: Path | None,
    base_parent_id: str | None,
) -> None:
    """Write `workspace.patch` with `# git-snapshot-ref:` headers and true incremental parent diff."""
    diff_base_commit: str | None = None
    resolved_parent_ref: str | None = None
    if parent_snapshot_ref:
        diff_base_commit = resolve_git_ref_commit(common_dir, parent_snapshot_ref)
        if diff_base_commit is not None:
            resolved_parent_ref = parent_snapshot_ref
    if (
        diff_base_commit is None
        and base_checkout is not None
        and is_populated_checkout_directory(base_checkout)
        and (base_checkout / ".git").exists()
    ):
        diff_base_commit = resolve_git_head(base_checkout.resolve())
    if diff_base_commit is None:
        diff_base_commit = resolve_git_head(checkout_root)

    header_lines: list[str] = [
        f"# git-snapshot-ref: {ref_name}",
        f"# git-snapshot-commit: {snapshot_sha}",
    ]
    if resolved_parent_ref is not None:
        header_lines.append(f"# git-parent-ref: {resolved_parent_ref}")
    if diff_base_commit is not None:
        header_lines.append(f"# base-git-head: {diff_base_commit}")
    if base_parent_id:
        header_lines.append(f"# base-git-parent-id: {base_parent_id}")

    diff_blocks: list[str] = []
    truncated_early = False
    if diff_base_commit is not None:
        name_status_proc = subprocess.run(
            [
                "git",
                "-c",
                "core.quotepath=false",
                "-C",
                str(common_dir),
                "diff",
                "--name-status",
                diff_base_commit,
                snapshot_sha,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        diff_proc = subprocess.run(
            [
                "git",
                "-c",
                "core.quotepath=false",
                "-C",
                str(common_dir),
                "diff",
                "--no-ext-diff",
                diff_base_commit,
                snapshot_sha,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        name_status_text = name_status_proc.stdout.strip()
        if name_status_text:
            header_lines.append(f"# git diff --name-status\n{name_status_text}")
        elif diff_proc.returncode == 0 and not diff_proc.stdout.strip():
            header_lines.append("# clean-checkout: true")

        status_header = "\n".join(header_lines) + "\n"
        truncation_marker = "\n# [truncated]\n"
        reserved_bytes = 1 + len(truncation_marker.encode("utf-8"))
        budget_bytes = len(status_header.encode("utf-8"))
        if diff_proc.returncode == 0 and diff_proc.stdout.strip():
            full_diff = diff_proc.stdout.rstrip() + "\n"
            for file_patch in split_git_diff_blocks(full_diff):
                if is_binary_git_diff_block(file_patch):
                    continue
                entry_bytes = len(file_patch.encode("utf-8"))
                if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                    truncated_early = True
                    continue
                diff_blocks.append(file_patch)
                budget_bytes += entry_bytes
    else:
        status_header = "\n".join(header_lines) + "\n"
        truncation_marker = "\n# [truncated]\n"

    combined = f"{status_header}\n{''.join(diff_blocks)}" if diff_blocks else status_header
    encoded = combined.encode("utf-8")
    if len(encoded) > MAX_ARCHIVED_DIFF_BYTES:
        limit = MAX_ARCHIVED_DIFF_BYTES - len(truncation_marker.encode("utf-8"))
        combined = encoded[:limit].decode("utf-8", errors="ignore").rstrip("\n") + truncation_marker
    elif truncated_early:
        combined = combined.rstrip("\n") + truncation_marker
    write_private_text(patch_file, combined, newline="\n")


def collect_git_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path | None,
    base_parent_id: str | None,
    checkout_is_populated: bool,
) -> tuple[str, list[str], list[str], bool]:
    """Collect unified diffs and untracked paths for a Git checkout without snapshot refs."""
    status_header = ""
    diff_blocks: list[str] = []
    untracked_rel_paths: list[str] = []
    use_parent_dir_diff = False
    used_parent_git_head = False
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
            and (parent_head == current_head or is_git_commit_ancestor(checkout_root, parent_head))
        ):
            diff_base_head = parent_head
            used_parent_git_head = True
        else:
            use_parent_dir_diff = True
    elif current_head is None:
        use_unborn_git_listing = True

    if use_unborn_git_listing:
        untracked_rel_paths.extend(list_workspace_relative_paths(checkout_root))
        return status_header, diff_blocks, untracked_rel_paths, use_parent_dir_diff
    if use_parent_dir_diff:
        return status_header, diff_blocks, untracked_rel_paths, True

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
        diff_blocks.append(diff_proc.stdout.rstrip() + "\n")
    if ls_proc.returncode == 0 and ls_proc.stdout:
        for raw_entry in ls_proc.stdout.split(b"\x00"):
            if raw_entry:
                with suppress(UnicodeDecodeError):
                    untracked_rel_paths.append(raw_entry.decode("utf-8"))

    status_header = build_git_fallback_status_header(
        checkout_root,
        diff_base_head=diff_base_head,
        current_head=current_head,
        base_parent_id=base_parent_id,
        used_parent_git_head=used_parent_git_head,
        checkout_is_populated=checkout_is_populated,
        has_valid_base=valid_base_checkout is not None,
        status_proc=status_proc,
        diff_proc=diff_proc,
        ls_proc=ls_proc,
        has_changes=bool(diff_blocks or untracked_rel_paths),
    )
    return status_header, diff_blocks, untracked_rel_paths, False


def build_git_fallback_status_header(
    checkout_root: Path,
    *,
    diff_base_head: str | None,
    current_head: str | None,
    base_parent_id: str | None,
    used_parent_git_head: bool,
    checkout_is_populated: bool,
    has_valid_base: bool,
    status_proc: subprocess.CompletedProcess[str],
    diff_proc: subprocess.CompletedProcess[str],
    ls_proc: subprocess.CompletedProcess[bytes],
    has_changes: bool,
) -> str:
    """Format provenance and status comment lines for a non-snapshot Git `workspace.patch`."""
    committed_status = ""
    if diff_base_head is not None and current_head is not None and diff_base_head != current_head:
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

    if status_proc.stdout.strip() or committed_status or has_changes:
        header_parts: list[str] = []
        if diff_base_head is not None:
            header_parts.append(f"# base-git-head: {diff_base_head}")
        if used_parent_git_head and base_parent_id:
            header_parts.append(f"# base-git-parent-id: {base_parent_id}")
        if status_proc.stdout.strip():
            header_parts.append(f"# git status --short\n{status_proc.stdout.rstrip()}")
        elif committed_status:
            header_parts.append(f"# git diff --name-status\n{committed_status}")
        return ("\n".join(header_parts) + "\n") if header_parts else ""
    if (
        checkout_is_populated
        and has_valid_base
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
        return f"# base-git-head: {diff_base_head}\n{parent_hint}# clean-checkout: true\n"
    return ""


def collect_directory_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path,
    base_parent_id: str | None,
    checkout_is_populated: bool,
) -> tuple[str, list[str], list[str]]:
    """Collect directory-to-directory unified diffs for non-Git or cross-repo checkouts."""
    base_files = set(list_workspace_relative_paths(valid_base_checkout))
    current_files = set(list_workspace_relative_paths(checkout_root))
    status_lines: list[str] = []
    parent_diffs: list[str] = []
    added_paths: list[str] = []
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
            parent_diffs.append(format_deleted_file_diff(rel_str, old_text, executable=old_exec))
        elif not in_base and in_current:
            status_lines.append(f"A  {rel_str}")
            added_paths.append(rel_str)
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

    status_header = ""
    base_prefix = f"# base-parent-id: {base_parent_id}\n" if base_parent_id else ""
    if status_lines:
        status_header = (
            f"{base_prefix}# workspace diff vs parent\n" + "\n".join(status_lines) + "\n"
        )
    elif checkout_is_populated and not skipped_diff_entry and not parent_diffs and not added_paths:
        status_header = f"{base_prefix}# clean-checkout: true\n"
    return status_header, (["".join(parent_diffs)] if parent_diffs else []), added_paths


def assemble_and_write_patch(
    checkout_root: Path,
    patch_file: Path,
    *,
    status_header: str,
    diff_blocks: Sequence[str],
    untracked_rel_paths: Sequence[str],
) -> None:
    """Enforce the 512 KiB archive byte cap across tracked/untracked diffs and write `patch_file`."""
    truncation_marker = "\n# [truncated]\n"
    reserved_bytes = (1 if status_header else 0) + len(truncation_marker.encode("utf-8"))
    truncated_early = False
    kept_blocks: list[str] = []
    budget_bytes = len(status_header.encode("utf-8")) if status_header else 0

    for full_tracked in diff_blocks:
        for file_patch in split_git_diff_blocks(full_tracked):
            entry_bytes = len(file_patch.encode("utf-8"))
            if budget_bytes + entry_bytes + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
                truncated_early = True
                continue
            kept_blocks.append(file_patch)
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
        kept_blocks.append(patch_entry)
        budget_bytes += entry_bytes

    if status_header and kept_blocks:
        combined = f"{status_header}\n{''.join(kept_blocks)}"
    elif kept_blocks:
        combined = "".join(kept_blocks)
    elif status_header:
        combined = status_header
    else:
        return

    encoded = combined.encode("utf-8")
    if len(encoded) > MAX_ARCHIVED_DIFF_BYTES:
        limit = MAX_ARCHIVED_DIFF_BYTES - len(truncation_marker.encode("utf-8"))
        combined = encoded[:limit].decode("utf-8", errors="ignore").rstrip("\n") + truncation_marker
    elif truncated_early:
        combined = combined.rstrip("\n") + truncation_marker
    write_private_text(patch_file, combined, newline="\n")


def is_binary_git_diff_block(file_patch: str) -> bool:
    """Return True when a per-file `git diff` block is a non-applicable binary placeholder."""
    return any(
        line.startswith(("Binary files ", "GIT binary patch")) for line in file_patch.splitlines()
    )


def checkout_git_snapshot_in_place(checkout: Path, commit_or_ref: str) -> bool:
    """Detach `checkout` onto `commit_or_ref` and restore its `Forersi-Base-Head` when present."""
    resolved_sha = resolve_git_ref_commit(checkout, commit_or_ref)
    if resolved_sha is None:
        return False
    with suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["git", "-C", str(checkout), "checkout", "--detach", "--force", "-q", resolved_sha],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if proc.returncode != 0:
            return False
        subprocess.run(
            ["git", "-C", str(checkout), "clean", "-fd"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        restore_snapshot_base_head(checkout, resolved_sha)
        return True
    return False


def resolve_reclaim_base_checkout(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    resolved_checkout: Path,
    *,
    durable_parent_ids: Collection[str] = (),
    reclaiming_paths: Collection[Path] = (),
) -> tuple[Path | None, str | None]:
    """Return `(base_checkout, base_parent_id)` for archiving a retired Git or plain workspace."""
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
    git_snapshot_ref: str | None = None
    git_snapshot_commit: str | None = None
    git_parent_ref: str | None = None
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
                elif stripped.startswith("# git-snapshot-ref:"):
                    git_snapshot_ref = stripped.split(":", 1)[1].strip() or None
                elif stripped.startswith("# git-snapshot-commit:"):
                    git_snapshot_commit = stripped.split(":", 1)[1].strip() or None
                elif stripped.startswith("# git-parent-ref:"):
                    git_parent_ref = stripped.split(":", 1)[1].strip() or None
                elif stripped.startswith("# base-git-head:"):
                    base_git_head = stripped.split(":", 1)[1].strip() or None
                    is_git_head_diff = True
                elif stripped.startswith(("# base-parent-id:", "# base-git-parent-id:")):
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
        git_snapshot_ref=git_snapshot_ref,
        git_snapshot_commit=git_snapshot_commit,
        git_parent_ref=git_parent_ref,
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
