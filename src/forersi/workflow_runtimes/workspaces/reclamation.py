# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Parent-based workspace provisioning, atomic parent switch replacement, and checkout reclamation."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger

from forersi.utils.paths import remove_directory_tree, replace_path
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    acquire_session_lineage_lock,
    clone_git_workspace_from_bundle,
    collect_existing_checkouts,
    compute_refs_digest,
    ensure_session_snapshot_namespace,
    extract_namespace_from_snapshot_ref,
    fetch_git_snapshot_bundle_refs,
    iter_lineage_ancestor_ids,
    iter_pool_git_repositories,
    iter_session_lineage_bundles,
    list_git_node_snapshot_refs,
    load_snapshot_cache,
    materialize_snapshot_ref_readonly,
    node_snapshot_ref_name,
    provision_workspace_from_git_ref,
    read_session_snapshot_namespace,
    repair_settled_workspaces_git_metadata,
    resolve_git_ref_commit,
    resolve_node_snapshot_ref,
    resolve_parent_snapshot_for_item,
    save_snapshot_cache,
    snapshot_git_lineage_nodes,
    standalone_repo_holds_surviving_refs,
    sync_external_lineage_bundles,
)
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.workspaces.patches import (
    ArchivedPatchMetadata,
    apply_archived_workspace_patch,
    archive_retired_workspace,
    can_apply_archived_workspace_patch,
    extract_archived_patch_diff,
    read_archived_patch_metadata,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    ensure_workspace_git_metadata,
    frontier_leader_exploration_ids,
    has_nested_git_marker,
    inside_directory,
    is_git_commit_ancestor,
    is_populated_checkout_directory,
    move_git_worktree,
    provision_workspace_checkout,
    provision_workspace_checkout_readonly,
    prune_git_common_dir,
    remove_git_worktree,
    remove_provisioned_workspace,
    resolve_git_common_dir,
    resolve_git_head,
    same_directory,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import SharedCache

__all__ = [
    "WorkspaceReplacement",
    "archive_pool_item_workspace",
    "ensure_pool_item_workspace_git_metadata",
    "provision_workspace_from_parent",
    "reclaim_retired_workspaces",
    "resolve_parent_checkout_source",
]

DEFAULT_RECENT_MATURE_WORKSPACE_RETENTION = 8
DEFAULT_LOW_DISK_FREE_GIB = 12.0
DEFAULT_CRITICAL_DISK_FREE_GIB = 6.0
LOW_DISK_MATURE_WORKSPACE_RETENTION = 2
_BYTES_PER_GIB = float(1024**3)


@dataclass(frozen=True, slots=True)
class WorkspaceDiskWaterline:
    """Host filesystem free-space classification guiding automatic CoW reclamation and alerts."""

    path: Path
    free_gib: float
    total_gib: float
    severity: Literal["ok", "low", "critical"]
    low_threshold_gib: float = DEFAULT_LOW_DISK_FREE_GIB
    critical_threshold_gib: float = DEFAULT_CRITICAL_DISK_FREE_GIB


def inspect_workspace_disk_waterline(
    path: Path,
    *,
    low_disk_free_gib: float = DEFAULT_LOW_DISK_FREE_GIB,
    critical_disk_free_gib: float = DEFAULT_CRITICAL_DISK_FREE_GIB,
) -> WorkspaceDiskWaterline | None:
    """Inspect host free disk space for `path` via `shutil.disk_usage`, returning `None` if unreadable."""
    probe = path.expanduser().resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError as error:
        logger.debug("Could not inspect host disk usage for {}: {}", probe, error)
        return None
    free_gib = round(max(0.0, usage.free / _BYTES_PER_GIB), 2)
    total_gib = round(max(0.0, usage.total / _BYTES_PER_GIB), 2)
    effective_low = max(0.0, float(low_disk_free_gib))
    effective_critical = max(0.0, min(effective_low, float(critical_disk_free_gib)))
    severity: Literal["ok", "low", "critical"]
    if free_gib < effective_critical:
        severity = "critical"
    elif free_gib < effective_low:
        severity = "low"
    else:
        severity = "ok"
    return WorkspaceDiskWaterline(
        path=probe,
        free_gib=free_gib,
        total_gib=total_gib,
        severity=severity,
        low_threshold_gib=effective_low,
        critical_threshold_gib=effective_critical,
    )


_RECLAIM_WORKSPACES_GUARD = threading.Lock()
_RECLAIM_WORKSPACES_LOCKS: dict[str, threading.Lock] = {}
_ACTIVE_SWITCH_TEMP_GUARD = threading.Lock()
_ACTIVE_SWITCH_TEMP_PATHS: set[Path] = set()
_LIVE_CHECKOUT_ACCESS_GUARD = threading.Lock()
_ACTIVE_CLONE_SOURCE_COUNTS: dict[Path, int] = {}
_RECLAIMING_CHECKOUT_PATHS: set[Path] = set()


@dataclass(frozen=True, slots=True)
class WorkspaceReplacement:
    """Hold a displaced checkout until its replacement and corresponding lineage have committed."""

    checkout: Path
    backup: Path | None = None
    common_dir: Path | None = None

    @classmethod
    def prepare(
        cls,
        pool: ExplorationPool,
        parent_id: str,
        dest_workspace: Path,
    ) -> WorkspaceReplacement | None:
        """Install a clean checkout of `parent_id` and return the pending replacement to settle.

        Replacement flow:
            verify `parent_id` source --> move old checkout aside in place --> provision new tree
                +-- failure --> restore old tree and Git registration
                +-- success --> retain backup until `discard()` or `restore()`
        """
        if dest_workspace.is_symlink():
            return None
        checkout = dest_workspace.resolve()
        if checkout.exists() and not checkout.is_dir():
            return None
        if resolve_parent_checkout_source(pool, parent_id, exclude_workspace=checkout) is None:
            return None
        replacement = cls.move_aside(checkout)
        if replacement is None:
            return None
        ready = False
        try:
            ready = provision_workspace_from_parent(pool, parent_id, checkout)
            return replacement if ready else None
        finally:
            if not ready:
                replacement.restore()

    def discard(self) -> None:
        """Release the displaced backup checkout after the caller has committed the replacement."""
        try:
            if self.backup is None:
                return
            if self.common_dir is None:
                remove_directory_tree(self.backup, ignore_errors=True)
            else:
                remove_git_worktree(self.common_dir, self.backup)
        finally:
            if self.backup is not None:
                unregister_active_switch_temp_path(self.backup)

    def restore(self) -> None:
        """Roll back a failed switch, retaining recovery files if the OS refuses restoration."""
        try:
            if self.checkout.exists():
                remove_provisioned_workspace(self.checkout)
            if self.checkout.exists():
                raise OSError(f"Cannot clear {self.checkout} for rollback. Backup: {self.backup}")
            if self.backup is None:
                return
            if self.common_dir is None:
                replace_path(self.backup, self.checkout)
            elif not move_git_worktree(self.common_dir, self.backup, self.checkout):
                logger.warning(
                    "Could not restore worktree {} via git, renaming backup", self.checkout
                )
                replace_path(self.backup, self.checkout)
        finally:
            if self.backup is not None and not self.backup.exists():
                unregister_active_switch_temp_path(self.backup)

    @classmethod
    def move_aside(cls, checkout: Path) -> WorkspaceReplacement | None:
        """Displace a linked Git worktree, standalone repo, plain directory, or absent checkout."""
        if not checkout.exists():
            return cls(checkout)
        backup = checkout.with_name(f".{checkout.name}.switch-backup-{uuid4().hex[:8]}")
        register_active_switch_temp_path(backup)
        moved = False
        try:
            if not (checkout / ".git").is_file():
                try:
                    replace_path(checkout, backup)
                except OSError:
                    return None
                moved = True
                return cls(checkout, backup)
            common_dir = resolve_git_common_dir(checkout)
            if common_dir is None or not move_git_worktree(common_dir, checkout, backup):
                return None
            moved = True
            return cls(checkout, backup, common_dir)
        finally:
            if not moved:
                unregister_active_switch_temp_path(backup)


# ------------------------------------------------------------------
# Read-only parent source resolution queries
# ------------------------------------------------------------------


def ensure_pool_item_workspace_git_metadata(pool: ExplorationPool, item: ExplorationItem) -> bool:
    """Repair missing `.git` metadata on `item`'s populated workspace using its parent or pool repo."""
    if not is_populated_checkout_directory(item.code_workspace_path):
        return False
    assert item.code_workspace_path is not None
    resolved_ws = Path(item.code_workspace_path).resolve()
    if (resolved_ws / ".git").exists():
        return resolve_git_common_dir(resolved_ws) is not None

    candidate_parent_ids = (
        *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else ()),
        *item.parent_exploration_ids,
    )
    parent_ws: Path | None = None
    for cand_pid in dict.fromkeys(candidate_parent_ids):
        live_cand = resolve_live_item_checkout(pool, cand_pid, exclude_workspace=resolved_ws)
        if live_cand is not None and (live_cand / ".git").exists():
            parent_ws = live_cand
            break

    repo_checkout: Path | None = None
    baseline_live = resolve_live_item_checkout(pool, BASELINE_ID, exclude_workspace=resolved_ws)
    if baseline_live is not None and (baseline_live / ".git").exists():
        repo_checkout = baseline_live
    elif parent_ws is None:
        repos = iter_pool_git_repositories(
            pool,
            preferred_item_id=BASELINE_ID,
            exclude_workspace=resolved_ws,
        )
        if repos:
            repo_checkout = repos[0][1]

    return ensure_workspace_git_metadata(
        resolved_ws,
        parent_workspace=parent_ws,
        repo_checkout=repo_checkout,
    )


def archive_pool_item_workspace(pool: ExplorationPool, item: ExplorationItem) -> Path:
    """Resolve `item`'s live parent checkout and archive its diff to `<item_dir>/workspace.patch`."""
    assert item.exploration_id is not None
    patch_path = pool.item_file(item.exploration_id, "workspace.patch")
    if not (item.code_workspace_path and Path(item.code_workspace_path).is_dir()):
        return patch_path
    resolved_ws = Path(item.code_workspace_path).resolve()
    candidate_parent_ids = (
        *([item.provisioned_from_parent_id] if item.provisioned_from_parent_id else ()),
        *item.parent_exploration_ids,
        BASELINE_ID,
    )
    base_live: Path | None = None
    base_pid: str | None = None
    for cand_pid in dict.fromkeys(candidate_parent_ids):
        if (
            live_cand := resolve_live_item_checkout(pool, cand_pid, exclude_workspace=resolved_ws)
        ) is not None:
            base_live, base_pid = live_cand, cand_pid
            break
    if is_populated_checkout_directory(resolved_ws) and not (resolved_ws / ".git").exists():
        ensure_pool_item_workspace_git_metadata(pool, item)
    with suppress(OSError, subprocess.SubprocessError, ValueError):
        archive_retired_workspace(
            resolved_ws,
            patch_path,
            base_checkout=base_live,
            base_parent_id=base_pid,
        )
    return patch_path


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

    patch_path = pool.item_directory(parent_id) / "workspace.patch"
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

    def lookup_parents(aid: str) -> Sequence[str]:
        with suppress(FileNotFoundError, KeyError):
            return pool.get(aid).parent_exploration_ids
        return ()

    initial_ancestors = [
        *(
            [parent_item.provisioned_from_parent_id]
            if parent_item.provisioned_from_parent_id
            else []
        ),
        *parent_item.parent_exploration_ids,
    ]
    for ancestor_id in iter_lineage_ancestor_ids(parent_id, initial_ancestors, lookup_parents):
        if matched := match_patch_base(ancestor_id):
            return matched
    return None


# ------------------------------------------------------------------
# Parent-based checkout provisioning and retired workspace reclamation
# ------------------------------------------------------------------


def provision_workspace_from_parent(
    pool: ExplorationPool,
    parent_id: str,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
    read_only_source: bool = False,
) -> bool:
    """Materialize `dest_workspace` from `parent_id`'s live checkout, Git snapshot ref, or `workspace.patch`."""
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


def reclaim_retired_workspaces(
    pool: ExplorationPool,
    workspaces_directory: Path,
    *,
    protected_parent_ids: Collection[str] = (),
    shared_cache: SharedCache | None = None,
    recent_mature_retention: int = DEFAULT_RECENT_MATURE_WORKSPACE_RETENTION,
    low_disk_free_gib: float = DEFAULT_LOW_DISK_FREE_GIB,
    critical_disk_free_gib: float = DEFAULT_CRITICAL_DISK_FREE_GIB,
) -> list[str]:
    """Snapshot Git lineage refs, export portable bundles, sweep switch orphans, and reclaim eligible checkouts.

    Serialized across threads and OS processes via `acquire_session_lineage_lock` and
    `acquire_reclaim_workspace_lock`. Automatically tightens historical non-leader `mature`
    workspace retention when host free disk space drops below `low_disk_free_gib` (`12 GiB`) or
    `critical_disk_free_gib` (`6 GiB`), reclaiming retired/rejected directories first while
    strictly protecting `#0`, leading `mature` frontier nodes, all active/parent-referenced
    checkouts, nested `.git` checkouts, and all `explorations/*/workspace.patch` & `record.md`
    records.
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

        initial_waterline = inspect_workspace_disk_waterline(
            workspaces_root,
            low_disk_free_gib=low_disk_free_gib,
            critical_disk_free_gib=critical_disk_free_gib,
        )
        effective_mature_retention = max(0, int(recent_mature_retention))
        if initial_waterline is not None:
            if initial_waterline.severity == "critical":
                effective_mature_retention = 0
            elif initial_waterline.severity == "low":
                effective_mature_retention = min(
                    effective_mature_retention,
                    LOW_DISK_MATURE_WORKSPACE_RETENTION,
                )

        existing_checkout_by_id, git_common_by_id = collect_existing_checkouts(items)
        session_namespace_read = read_session_snapshot_namespace(pool)
        existing_refs_by_common: dict[Path, dict[str, str]] = {}
        already_snapshotted_ids: set[str] = set()
        if session_namespace_read is not None:
            for common_dir in dict.fromkeys(git_common_by_id.values()):
                refs_map = list_git_node_snapshot_refs(
                    common_dir,
                    namespace=session_namespace_read,
                )
                existing_refs_by_common[common_dir] = refs_map
                already_snapshotted_ids.update(refs_map)

        # Never re-attach `.git` metadata to a settled checkout that already has an immutable
        # `node-<id>` snapshot ref: a missing `.git` on an already-snapshotted checkout indicates
        # a partially deleted tree that must never be re-snapshotted over its immutable ref.
        if repair_settled_workspaces_git_metadata(items, skip_ids=already_snapshotted_ids) > 0:
            existing_checkout_by_id, git_common_by_id = collect_existing_checkouts(items)
            if session_namespace_read is not None:
                for common_dir in dict.fromkeys(git_common_by_id.values()):
                    if common_dir not in existing_refs_by_common:
                        refs_map = list_git_node_snapshot_refs(
                            common_dir,
                            namespace=session_namespace_read,
                        )
                        existing_refs_by_common[common_dir] = refs_map
                        already_snapshotted_ids.update(refs_map)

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
                recent_mature_retention=effective_mature_retention,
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
            already_snapshotted_ids=already_snapshotted_ids,
        ):
            prune_affected_git_repositories(orphaned_common_dirs, shared_cache=shared_cache)
            if initial_waterline is not None and initial_waterline.severity != "ok":
                logger.warning(
                    "Low host disk space ({}, {:.2f} GiB free on {}); no additional unprotected "
                    "CoW workspaces are eligible for reclamation.",
                    initial_waterline.severity,
                    initial_waterline.free_gib,
                    workspaces_root,
                )
            return []

        reclaim_targets, reclaim_target_ids, durable_git_common_by_id = build_reclaim_targets(
            items,
            existing_checkout_by_id=existing_checkout_by_id,
            git_common_by_id=git_common_by_id,
            workspaces_root=workspaces_root,
            mature_protected_ids=mature_protected_ids,
            retired_protected_ids=retired_protected_ids,
            already_snapshotted_ids=already_snapshotted_ids,
        )

        # Phase 1: Incrementally snapshot Git-backed settled nodes & sync external portable bundles.
        # Existing immutable `node-<id>` snapshot refs are verified and preserved intact so a
        # partially-deleted or drifted checkout can never overwrite an already-committed snapshot.
        session_namespace: str | None = None
        committed_snapshots: dict[str, tuple[Path, str, str, str | None, str | None]] = {}
        failed_bundle_common_dirs: set[Path] = set()
        cache_dirty = False
        if session_namespace_read is not None:
            for item in items:
                item_id = item.exploration_id
                if (
                    item_id is None
                    or item.cleanup_pending
                    or item.status not in ("mature", "reference", "retired", "rejected")
                    or item_id not in already_snapshotted_ids
                ):
                    continue
                preferred_common = git_common_by_id.get(item_id)
                candidate_commons = (
                    [
                        preferred_common,
                        *(c for c in existing_refs_by_common if c != preferred_common),
                    ]
                    if preferred_common is not None and preferred_common in existing_refs_by_common
                    else list(existing_refs_by_common)
                )
                for common_dir in candidate_commons:
                    refs_map = existing_refs_by_common[common_dir]
                    existing_sha = refs_map.get(item_id)
                    if existing_sha is None:
                        continue
                    with suppress(ValueError):
                        node_ref = node_snapshot_ref_name(item_id, namespace=session_namespace_read)
                        if resolve_git_ref_commit(common_dir, node_ref) == existing_sha:
                            parent_ref_name, parent_id_used, _ = resolve_parent_snapshot_for_item(
                                item,
                                items_by_id=items_by_id,
                                refs_map=refs_map,
                                session_namespace=session_namespace_read,
                            )
                            committed_snapshots[item_id] = (
                                common_dir,
                                node_ref,
                                existing_sha,
                                parent_ref_name,
                                parent_id_used,
                            )
                            break

        if durable_git_common_by_id and has_non_baseline_git_worktrees:
            session_namespace = ensure_session_snapshot_namespace(pool)
            unsnapshotted_items = [
                item for item in items if item.exploration_id not in committed_snapshots
            ]
            newly_committed, snap_dirty = snapshot_git_lineage_nodes(
                session_root,
                unsnapshotted_items,
                items_by_id=items_by_id,
                existing_checkout_by_id=existing_checkout_by_id,
                durable_git_common_by_id=durable_git_common_by_id,
                existing_refs_by_common=existing_refs_by_common,
                session_namespace=session_namespace,
                cache=cache,
            )
            committed_snapshots = {**committed_snapshots, **newly_committed}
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
                and item.status in ("mature", "reference")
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
        if initial_waterline is not None and initial_waterline.severity != "ok":
            after_waterline = inspect_workspace_disk_waterline(
                workspaces_root,
                low_disk_free_gib=low_disk_free_gib,
                critical_disk_free_gib=critical_disk_free_gib,
            )
            after_gib = (
                after_waterline.free_gib
                if after_waterline is not None
                else initial_waterline.free_gib
            )
            after_sev = (
                after_waterline.severity
                if after_waterline is not None
                else initial_waterline.severity
            )
            logger.warning(
                "Low-disk CoW workspace reclamation ({} -> {}, {:.2f} -> {:.2f} GiB free on {}): "
                "reclaimed {} checkout(s) (effective mature retention={}).",
                initial_waterline.severity,
                after_sev,
                initial_waterline.free_gib,
                after_gib,
                workspaces_root,
                len(reclaimed),
                effective_mature_retention,
            )
        return reclaimed


# ------------------------------------------------------------------
# Reclamation planning, execution, locking, and orphan cleanup helpers
# ------------------------------------------------------------------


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
            item.status in ("mature", "reference")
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
        if item.reused_from and item_id not in git_common_by_id:
            # Keep standalone `--reference` imported snapshot checkouts intact so child nodes can
            # CoW-branch from them without falling back to a truncated text diff.
            retired_protected_ids.add(item_id)
            continue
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
    already_snapshotted_ids: Collection[str] = (),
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
            or (item_id not in git_common_by_id and item_id not in already_snapshotted_ids)
        ):
            continue
        resolved = existing_checkout_by_id[item_id]
        if has_nested_git_marker(resolved):
            continue
        if item_id in already_snapshotted_ids:
            return True
        common_dir = git_common_by_id[item_id]
        if not is_cached_skipped_node(item_id, resolved, common_dir, cache):
            return True

    if not has_non_baseline_git_worktrees:
        return False

    for item in items:
        item_id = item.exploration_id
        if (
            item_id is None
            or item.cleanup_pending
            or item.status not in ("mature", "reference", "retired", "rejected")
            or item_id not in git_common_by_id
            or item_id not in existing_checkout_by_id
        ):
            continue
        common_dir = git_common_by_id[item_id]
        resolved = existing_checkout_by_id[item_id]
        existing_ref_sha = existing_refs_by_common.get(common_dir, {}).get(item_id)
        if existing_ref_sha is not None:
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
    already_snapshotted_ids: Collection[str] = (),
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
            and (item_id in git_common_by_id or item_id in already_snapshotted_ids)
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
    item_order = {
        item.exploration_id: idx
        for idx, item in enumerate(items)
        if item.exploration_id is not None
    }
    for resolved, group in grouped_candidates.items():
        mature_members = [member for member in group if member.status == "mature"]
        primary_item = mature_members[0] if mature_members else group[0]
        reclaim_targets.append((primary_item, resolved, bool(mature_members), tuple(group)))
    # Reclaim oldest retired/rejected checkouts ahead of any eligible historical non-leader mature checkouts.
    reclaim_targets.sort(
        key=lambda entry: (
            1 if entry[2] else 0,
            min(
                (
                    item_order.get(member.exploration_id, len(items))
                    for member in entry[3]
                    if member.exploration_id is not None
                ),
                default=len(items),
            ),
        )
    )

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
            else:
                for member in group_items:
                    if member.exploration_id is None:
                        continue
                    member_id = member.exploration_id
                    member_dir = pool.item_directory(member_id)
                    member_patch = member_dir / "workspace.patch"
                    member_snap = committed_snapshots.get(member_id)
                    if member_snap is None:
                        continue
                    m_common_dir, m_ref, m_sha, m_parent_ref, m_parent_id = member_snap
                    existing_meta = (
                        read_archived_patch_metadata(member_patch)
                        if member_patch.exists()
                        else None
                    )
                    if member_dir.is_dir() and (
                        existing_meta is None
                        or existing_meta.git_snapshot_ref != m_ref
                        or existing_meta.git_snapshot_commit != m_sha
                        or (
                            m_parent_ref is not None
                            and existing_meta.git_parent_ref != m_parent_ref
                        )
                        or (m_parent_id is not None and existing_meta.base_parent_id != m_parent_id)
                    ):
                        archive_retired_workspace(
                            resolved,
                            member_patch,
                            base_parent_id=m_parent_id,
                            exploration_id=member_id,
                            parent_snapshot_ref=m_parent_ref,
                            snapshot_commit_sha=m_sha,
                            snapshot_namespace=session_namespace,
                            git_common_dir=m_common_dir,
                        )
                with claim_checkout_for_reclamation(resolved) as claimed:
                    if not claimed:
                        continue
                    if not (resolved / ".git").is_dir():
                        pruned_common_dirs.add(common_dir)
                    if _atomically_reclaim_directory(resolved):
                        reclaimed.append(item_id)
                        removed_ids.update(group_ids)
                continue

        if is_mature_target:
            # Never reclaim a historical `mature` checkout unless its Git snapshot ref is verified.
            continue

        for member in group_items:
            if member.exploration_id is None:
                continue
            member_dir = pool.item_directory(member.exploration_id)
            member_patch = member_dir / "workspace.patch"
            existing_meta = (
                read_archived_patch_metadata(member_patch) if member_patch.is_file() else None
            )
            has_usable_patch = (
                existing_meta is not None
                and (
                    existing_meta.is_clean_checkout
                    or existing_meta.is_unpopulated_workspace
                    or extract_archived_patch_diff(member_patch) is not None
                )
                and (
                    existing_meta.base_parent_id is None
                    or existing_meta.base_parent_id in durable_parent_ids
                )
            )
            if member_dir.is_dir() and not has_usable_patch:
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
            if _atomically_reclaim_directory(resolved):
                reclaimed.append(item_id)
                removed_ids.update(group_ids)

    return reclaimed, pruned_common_dirs


def resolve_reclaim_base_checkout(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
    resolved_checkout: Path,
    *,
    durable_parent_ids: Collection[str] = (),
    reclaiming_paths: Collection[Path] = (),
) -> tuple[Path | None, str | None]:
    """Return `(base_checkout, base_parent_id)` for archiving a retired Git or plain workspace."""

    def item_parents(node: ExplorationItem) -> list[str]:
        return [
            *([node.provisioned_from_parent_id] if node.provisioned_from_parent_id else []),
            *node.parent_exploration_ids,
        ]

    ordered_ancestor_ids = iter_lineage_ancestor_ids(
        item.exploration_id,
        item_parents(item),
        lambda aid: item_parents(anc) if (anc := items_by_id.get(aid)) is not None else (),
    )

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


@contextmanager
def acquire_reclaim_workspace_lock(workspaces_root: Path) -> Generator[None]:
    """Serialize `reclaim_retired_workspaces` per resolved `workspaces_root` across threads."""
    key = str(workspaces_root.resolve())
    with _RECLAIM_WORKSPACES_GUARD:
        lock = _RECLAIM_WORKSPACES_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _RECLAIM_WORKSPACES_LOCKS[key] = lock
    with lock:
        yield


def register_active_switch_temp_path(path: Path) -> None:
    """Register an in-flight `WorkspaceReplacement` backup path so reclamation skips it."""
    resolved = path.resolve()
    with _ACTIVE_SWITCH_TEMP_GUARD:
        _ACTIVE_SWITCH_TEMP_PATHS.add(resolved)


def unregister_active_switch_temp_path(path: Path) -> None:
    """Unregister a settled `WorkspaceReplacement` backup path."""
    resolved = path.resolve()
    with _ACTIVE_SWITCH_TEMP_GUARD:
        _ACTIVE_SWITCH_TEMP_PATHS.discard(resolved)


@contextmanager
def acquire_live_clone_source(candidate: Path) -> Generator[bool]:
    """Pin `candidate` against concurrent reclamation while `provision_workspace_from_parent` clones it."""
    resolved = candidate.resolve()
    acquired = False
    with _LIVE_CHECKOUT_ACCESS_GUARD:
        if not any(
            same_directory(resolved, active)
            or inside_directory(resolved, active)
            or inside_directory(active, resolved)
            for active in _RECLAIMING_CHECKOUT_PATHS
        ) and is_populated_checkout_directory(resolved):
            _ACTIVE_CLONE_SOURCE_COUNTS[resolved] = _ACTIVE_CLONE_SOURCE_COUNTS.get(resolved, 0) + 1
            acquired = True
    try:
        yield acquired
    finally:
        if acquired:
            with _LIVE_CHECKOUT_ACCESS_GUARD:
                remaining = _ACTIVE_CLONE_SOURCE_COUNTS.get(resolved, 0) - 1
                if remaining > 0:
                    _ACTIVE_CLONE_SOURCE_COUNTS[resolved] = remaining
                else:
                    _ACTIVE_CLONE_SOURCE_COUNTS.pop(resolved, None)


def is_checkout_reclaiming(candidate: Path) -> bool:
    """Return True if `candidate` overlaps a directory currently being deleted by reclamation."""
    resolved = candidate.resolve()
    with _LIVE_CHECKOUT_ACCESS_GUARD:
        return any(
            same_directory(resolved, active)
            or inside_directory(resolved, active)
            or inside_directory(active, resolved)
            for active in _RECLAIMING_CHECKOUT_PATHS
        )


@contextmanager
def claim_checkout_for_reclamation(target: Path) -> Generator[bool]:
    """Mark `target` as reclaiming-in-progress if no concurrent clone reader currently pins it."""
    resolved = target.resolve()
    claimed = False
    with _LIVE_CHECKOUT_ACCESS_GUARD:
        if not any(
            same_directory(resolved, pinned)
            or inside_directory(resolved, pinned)
            or inside_directory(pinned, resolved)
            for pinned in _ACTIVE_CLONE_SOURCE_COUNTS
        ):
            _RECLAIMING_CHECKOUT_PATHS.add(resolved)
            claimed = True
    try:
        yield claimed
    finally:
        if claimed:
            with _LIVE_CHECKOUT_ACCESS_GUARD:
                _RECLAIMING_CHECKOUT_PATHS.discard(resolved)


def _atomically_reclaim_directory(resolved: Path) -> bool:
    """Move `resolved` aside to a hidden `.reclaim-trash-*` sibling before `rmtree` to prevent half-deleted checkouts."""
    if not resolved.exists():
        return True
    trash_path = resolved.with_name(f".{resolved.name}.reclaim-trash-{uuid4().hex[:8]}")
    try:
        replace_path(resolved, trash_path)
    except OSError as error:
        logger.debug("Deferring reclamation of {} (atomic move-aside failed: {})", resolved, error)
        return False
    remove_directory_tree(trash_path, ignore_errors=True)
    return not resolved.exists()


def sweep_orphaned_switch_temp_dirs(workspaces_root: Path) -> set[Path]:
    """Remove crashed `.switch-backup-*`, `.switch-admin-*`, `.reclaim-trash-*`, or unowned `.select-slot-*` dirs."""
    affected_common_dirs: set[Path] = set()
    with suppress(OSError), os.scandir(workspaces_root) as entries:
        for entry in entries:
            name = entry.name
            if not name.startswith(".") or (
                ".switch-backup-" not in name
                and ".switch-admin-" not in name
                and ".reclaim-trash-" not in name
                and not name.startswith(".select-slot-")
            ):
                continue
            candidate = Path(entry.path)
            if candidate.is_symlink() or not candidate.is_dir():
                continue
            resolved = candidate.resolve()
            with _ACTIVE_SWITCH_TEMP_GUARD:
                if resolved in _ACTIVE_SWITCH_TEMP_PATHS:
                    continue
            if (resolved / ".git").is_file():
                common_dir = resolve_git_common_dir(resolved)
                if common_dir is not None:
                    remove_git_worktree(common_dir, resolved)
                    affected_common_dirs.add(common_dir)
                    continue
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
