# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Host-serialized Git worktree, CoW workspace provisioning, diff archival, and retired reclamation."""

from __future__ import annotations

import difflib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Collection, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationPool

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import SharedCache

__all__ = [
    "MAX_ARCHIVED_DIFF_BYTES",
    "SKIPPED_ARCHIVE_DIRS",
    "acquire_git_worktree_lock",
    "apply_archived_workspace_patch",
    "archive_retired_workspace",
    "can_apply_archived_workspace_patch",
    "clone_git_worktree_with_overlay",
    "commit_dirty_git_checkout",
    "extract_archived_patch_diff",
    "frontier_leader_exploration_ids",
    "inside_directory",
    "provision_workspace_checkout",
    "prune_git_common_dir",
    "prune_git_worktrees",
    "reclaim_retired_workspaces",
    "remove_provisioned_workspace",
    "resolve_git_common_dir",
    "same_directory",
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

IGNORED_OVERLAY_PARTS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

GIT_WORKTREE_GUARD = threading.Lock()
GIT_WORKTREE_LOCKS: dict[str, threading.Lock] = {}


def provision_workspace_checkout(
    source_workspace: Path,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize an isolated checkout at `dest_workspace` from `source_workspace`.

    Provisioning flow:
        validate `source_workspace` & `dest_workspace` (non-overlapping; empty unless `overwrite_non_empty`)
            +-- `(src / ".git").exists()` --> `clone_git_worktree_with_overlay` (locked per `common_dir`)
            +-- plain directory / fallback --> APFS `cp -cR` / Linux `cp --reflink=auto` CoW clone
                                               --> fallback `shutil.copytree` (excluding `.git`/caches)
    """
    if not source_workspace.is_dir() or source_workspace.is_symlink():
        return False
    src = source_workspace.resolve()
    dest = dest_workspace.resolve()
    if src == dest or dest.is_relative_to(src) or src.is_relative_to(dest):
        return False
    if dest.exists():
        if dest.is_symlink() or not dest.is_dir():
            return False
        if not overwrite_non_empty and any(dest.iterdir()):
            return False

    if (src / ".git").exists() and clone_git_worktree_with_overlay(src, dest):
        return True

    if dest.exists():
        remove_directory_tree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").exists() and clone_cow_directory(src, dest):
        return True
    if dest.exists():
        remove_directory_tree(dest, ignore_errors=True)
    shutil.copytree(
        src,
        dest,
        symlinks=False,
        ignore_dangling_symlinks=True,
        ignore=shutil.ignore_patterns(*IGNORED_OVERLAY_PARTS),
    )
    return True


def clone_git_worktree_with_overlay(src: Path, dest: Path) -> bool:
    """Create a locked detached `git worktree` at `dest` and replay dirty/untracked files from `src`."""
    try:
        rev_proc = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD", "--git-common-dir"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        lines = [line.strip() for line in rev_proc.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            return False
        head_rev = lines[0]
        common_dir = (src / lines[1]).resolve()
    except (OSError, subprocess.SubprocessError):
        return False

    try:
        if clone_cow_git_worktree(src, dest, common_dir, head_rev):
            return True
        with acquire_git_worktree_lock(common_dir):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(common_dir), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(common_dir),
                    "worktree",
                    "add",
                    "--detach",
                    str(dest),
                    head_rev,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        status_proc = subprocess.run(
            ["git", "-C", str(src), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False

    tokens = status_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        rel_str = entry[3:].decode("utf-8", errors="surrogateescape")
        # In `-z` porcelain v1, renames/copies emit `XY new_path\0orig_path\0`.
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            orig_str = tokens[idx].decode("utf-8", errors="surrogateescape")
            idx += 1
            orig_target = safe_checkout_entry(dest, orig_str)
            if orig_target is not None and (orig_target.is_symlink() or orig_target.is_file()):
                orig_target.unlink(missing_ok=True)
        rel_parts = Path(rel_str).parts
        if any(part in IGNORED_OVERLAY_PARTS for part in rel_parts):
            continue
        src_entry = safe_checkout_entry(src, rel_str)
        dest_entry = safe_checkout_entry(dest, rel_str)
        if src_entry is None or dest_entry is None:
            continue
        if src_entry.is_symlink():
            if dest_entry.is_symlink() or dest_entry.is_file():
                dest_entry.unlink(missing_ok=True)
            with suppress(OSError, ValueError):
                raw_target = os.readlink(src_entry)
                resolved_src = (src_entry.parent / raw_target).resolve(strict=False)
                if resolved_src.is_relative_to(src):
                    link_target = (
                        str(dest / resolved_src.relative_to(src))
                        if Path(raw_target).is_absolute()
                        else raw_target
                    )
                    dest_entry.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(link_target, dest_entry)
        elif src_entry.is_file():
            if dest_entry.is_symlink():
                dest_entry.unlink(missing_ok=True)
            dest_entry.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_entry, dest_entry)
        elif not src_entry.exists() and (dest_entry.is_symlink() or dest_entry.is_file()):
            dest_entry.unlink(missing_ok=True)
    return True


def remove_provisioned_workspace(
    dest_workspace: Path,
    source_workspace: Path | None = None,
) -> None:
    """Remove `dest_workspace` and run locked `git worktree prune` on its shared repository."""
    common_dir = resolve_git_common_dir(dest_workspace)
    if common_dir is None and source_workspace is not None:
        common_dir = resolve_git_common_dir(source_workspace)
    remove_directory_tree(dest_workspace, ignore_errors=True)
    if common_dir is not None:
        prune_git_common_dir(common_dir)


def prune_git_worktrees(repo_or_worktree: Path) -> None:
    """Prune stale Git worktree entries for `repo_or_worktree` under its `common_dir` lock."""
    common_dir = resolve_git_common_dir(repo_or_worktree)
    if common_dir is not None:
        prune_git_common_dir(common_dir)


def prune_git_common_dir(common_dir: Path) -> None:
    """Execute `git worktree prune` while holding the per-repository lock for `common_dir`."""
    with acquire_git_worktree_lock(common_dir), suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            ["git", "-C", str(common_dir), "worktree", "prune"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def resolve_git_common_dir(checkout: Path) -> Path | None:
    """Return the resolved Git `common_dir` for `checkout`, or `None` if not a Git repository."""
    if not checkout.exists():
        return None
    with suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--git-common-dir"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if raw := proc.stdout.strip():
            return (checkout / raw).resolve()
    return None


@contextmanager
def acquire_git_worktree_lock(common_dir: Path) -> Generator[None]:
    """Serialize `git worktree` mutations per `common_dir` across threads and OS processes."""
    key = str(common_dir.resolve())
    with GIT_WORKTREE_GUARD:
        thread_lock = GIT_WORKTREE_LOCKS.get(key)
        if thread_lock is None:
            thread_lock = threading.Lock()
            GIT_WORKTREE_LOCKS[key] = thread_lock
    with thread_lock:
        lock_file = common_dir / "forersi-worktree.lock"
        fd: int | None = None
        if os.name != "nt" and common_dir.is_dir():
            import fcntl

            with suppress(OSError):
                fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fd is not None:
                import fcntl

                with suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
                with suppress(OSError):
                    os.close(fd)


def has_nested_git_marker(root: Path) -> bool:
    """Return True if `root` has any `.git` entry below its top-level directory."""
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if Path(dirpath) != root and (".git" in dirnames or ".git" in filenames):
                return True
            dirnames[:] = [d for d in dirnames if d not in IGNORED_OVERLAY_PARTS]
    return False


def clone_cow_git_worktree(
    src: Path,
    dest: Path,
    common_dir: Path,
    head_rev: str,
) -> bool:
    """Provision a detached `git worktree` at `dest` via APFS `clonefile` / Linux `reflink` CoW."""
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        return False
    if has_nested_git_marker(src):
        return False
    entries = [str(entry) for entry in src.iterdir() if entry.name not in IGNORED_OVERLAY_PARTS]
    try:
        with acquire_git_worktree_lock(common_dir):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(common_dir), "worktree", "prune"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(common_dir),
                    "worktree",
                    "add",
                    "--no-checkout",
                    "--detach",
                    str(dest),
                    head_rev,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=30,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if entries:
            cp_cmd = (
                ["cp", "-cR", *entries, f"{dest}/"]
                if sys.platform == "darwin"
                else ["cp", "--reflink=auto", "-R", "-p", *entries, f"{dest}/"]
            )
            subprocess.run(
                cp_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=True,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        sanitize_cow_worktree_tree(src, dest)
        subprocess.run(
            ["git", "-C", str(dest), "reset", "--mixed", "-q", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False


def sanitize_cow_worktree_tree(src: Path, dest: Path) -> None:
    """Prune ignored cache dirs and drop or rewrite symlinks escaping `src` after a CoW clone."""
    for dirpath, dirnames, filenames in os.walk(dest, followlinks=False):
        parent = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = parent / dname
            if dname == ".git" and parent == dest:
                continue
            if dname in IGNORED_OVERLAY_PARTS and not dpath.is_symlink():
                shutil.rmtree(dpath, ignore_errors=True)
                continue
            if dpath.is_symlink():
                sanitize_cloned_symlink(src, dest, dpath)
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            if fname == ".git" and parent == dest:
                continue
            fpath = parent / fname
            if fpath.is_symlink():
                sanitize_cloned_symlink(src, dest, fpath)


def sanitize_cloned_symlink(src: Path, dest: Path, link_path: Path) -> None:
    """Keep intra-tree symlinks (rewriting absolute `src` targets to `dest`) and drop external links."""
    with suppress(OSError, ValueError):
        rel_parent = link_path.parent.relative_to(dest)
        raw_target = os.readlink(link_path)
        resolved_src = ((src / rel_parent) / raw_target).resolve(strict=False)
        if resolved_src.is_relative_to(src):
            if Path(raw_target).is_absolute():
                link_path.unlink(missing_ok=True)
                os.symlink(str(dest / resolved_src.relative_to(src)), link_path)
            return
    link_path.unlink(missing_ok=True)


def clone_cow_directory(src: Path, dest: Path) -> bool:
    """Clone `src` to `dest` via APFS `cp -cR` or Linux `cp --reflink=auto` when supported."""
    if dest.exists() or (src / ".git").exists() or has_nested_git_marker(src):
        return False
    cmd: list[str] | None = None
    if sys.platform == "darwin":
        cmd = ["cp", "-cR", str(src), str(dest)]
    elif sys.platform.startswith("linux"):
        cmd = ["cp", "--reflink=auto", "-R", "-p", str(src), str(dest)]
    if cmd is None:
        return False
    try:
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    sanitize_cow_worktree_tree(src, dest)
    return dest.is_dir()


def safe_checkout_entry(root: Path, rel_str: str) -> Path | None:
    """Return `root / rel_str` without resolving a leaf symlink when no parent escapes `root`."""
    rel = Path(rel_str)
    if rel.is_absolute() or not rel.parts:
        return None
    current = root
    for part in rel.parts[:-1]:
        if part in ("", ".", ".."):
            return None
        current = current / part
        if current.is_symlink():
            return None
    leaf = rel.parts[-1]
    if leaf in ("", ".", ".."):
        return None
    candidate = current / leaf
    try:
        if not candidate.parent.resolve().is_relative_to(root):
            return None
    except OSError:
        return None
    return candidate


def safe_regular_checkout_file(root: Path, rel_str: str) -> Path | None:
    """Return `root / rel_str` when every hop is symlink-free and ends at a regular file."""
    target = safe_checkout_entry(root, rel_str)
    if target is None or target.is_symlink() or not target.is_file():
        return None
    return target


def frontier_leader_exploration_ids(
    pool: ExplorationPool,
    *,
    include_reference: bool = True,
) -> set[str]:
    """Return non-baseline `exploration_id`s holding unbeaten `best_source` (or `best_reference_source`) records."""
    source_keys = (
        ("best_source", "best_reference_source") if include_reference else ("best_source",)
    )
    leaders: set[str] = set()
    for row in pool.comparison_catalog():
        for key in source_keys:
            source = row.get(key)
            if isinstance(source, str):
                norm = source.strip().lstrip("#")
                if norm and norm != BASELINE_ID:
                    leaders.add(norm)
    return leaders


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
    code_root = workspaces_directory.resolve()
    items = pool.list()
    if not items:
        return []

    items_by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    protected_ids = (
        set(protected_parent_ids) | {BASELINE_ID} | frontier_leader_exploration_ids(pool)
    )
    for item in items:
        if item.status not in ("retired", "rejected") and item.parent_exploration_ids:
            protected_ids.update(item.parent_exploration_ids)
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

    reclaimed: list[str] = []
    seen_targets: set[Path] = set()
    pruned_git = False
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
        if not inside_directory(resolved, code_root) or same_directory(resolved, code_root):
            continue
        if any(
            same_directory(resolved, live)
            or inside_directory(live, resolved)
            or inside_directory(resolved, live)
            for live in live_paths
        ):
            continue

        item_dir = pool.item_directory(item.exploration_id, item.name)
        patch_file = item_dir / "workspace.patch"
        if item_dir.is_dir() and not patch_file.exists():
            base_checkout: Path | None = None
            candidate_parent_ids = list(item.parent_exploration_ids)
            if item.exploration_id != BASELINE_ID and BASELINE_ID not in candidate_parent_ids:
                candidate_parent_ids.append(BASELINE_ID)
            for pid in candidate_parent_ids:
                parent_item = items_by_id.get(pid)
                if parent_item is None or not parent_item.code_workspace_path:
                    continue
                raw_parent = Path(parent_item.code_workspace_path)
                if raw_parent.is_symlink() or not raw_parent.is_dir():
                    continue
                resolved_parent = raw_parent.resolve()
                if not same_directory(resolved, resolved_parent):
                    base_checkout = resolved_parent
                    break
            archive_retired_workspace(resolved, patch_file, base_checkout=base_checkout)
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


def archive_retired_workspace(
    checkout: Path,
    patch_file: Path,
    *,
    base_checkout: Path | None = None,
) -> None:
    """Archive workspace diffs (`git diff` or parent-relative non-Git unified diffs) into `patch_file`."""
    with suppress(OSError, subprocess.SubprocessError):
        checkout_root = checkout.resolve()
        status_header = ""
        diff_blocks: list[str] = []
        budget_bytes = 0
        untracked_rel_paths: list[str] = []

        use_git_diff = (checkout_root / ".git").exists()
        diff_ref = "HEAD"
        if (
            use_git_diff
            and base_checkout is not None
            and not base_checkout.is_symlink()
            and base_checkout.is_dir()
            and (base_checkout / ".git").exists()
            and not same_directory(checkout_root, base_checkout.resolve())
        ):
            base_rev = subprocess.run(
                ["git", "-C", str(base_checkout.resolve()), "rev-parse", "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            cand_base = base_rev.stdout.strip() if base_rev.returncode == 0 else ""
            if cand_base:
                has_base = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(checkout_root),
                        "cat-file",
                        "-e",
                        f"{cand_base}^{{commit}}",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10,
                    check=False,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
                if has_base.returncode == 0:
                    diff_ref = cand_base
                else:
                    use_git_diff = False

        if use_git_diff:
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
                    diff_ref,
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
            if status_proc.stdout.strip():
                status_header = f"# git status --short\n{status_proc.stdout.rstrip()}\n"
                budget_bytes += len(status_header.encode("utf-8"))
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
        elif (
            base_checkout is not None
            and not base_checkout.is_symlink()
            and base_checkout.is_dir()
            and not same_directory(checkout_root, base_checkout.resolve())
        ):
            base_root = base_checkout.resolve()
            base_files = set(list_workspace_relative_paths(base_root))
            cur_files = set(list_workspace_relative_paths(checkout_root))
            status_lines: list[str] = []
            parent_diffs: list[str] = []
            for rel_str in sorted(base_files | cur_files):
                in_base = rel_str in base_files
                in_cur = rel_str in cur_files
                if in_base and not in_cur:
                    old_entry = read_utf8_archive_file(base_root, rel_str)
                    if old_entry is None:
                        continue
                    old_text, old_exec = old_entry
                    status_lines.append(f"D  {rel_str}")
                    parent_diffs.append(
                        format_deleted_file_diff(rel_str, old_text, executable=old_exec)
                    )
                elif not in_base and in_cur:
                    status_lines.append(f"A  {rel_str}")
                    untracked_rel_paths.append(rel_str)
                else:
                    old_path = safe_regular_checkout_file(base_root, rel_str)
                    new_path = safe_regular_checkout_file(checkout_root, rel_str)
                    if old_path is None or new_path is None:
                        continue
                    try:
                        old_st = old_path.stat()
                        new_st = new_path.stat()
                        old_exec = os.name != "nt" and bool(old_st.st_mode & 0o111)
                        new_exec = os.name != "nt" and bool(new_st.st_mode & 0o111)
                        if (
                            old_st.st_size == new_st.st_size
                            and old_exec == new_exec
                            and old_st.st_size <= MAX_ARCHIVED_DIFF_BYTES
                            and old_path.read_bytes() == new_path.read_bytes()
                        ):
                            continue
                    except OSError:
                        continue
                    old_entry = read_utf8_archive_file(base_root, rel_str)
                    new_entry = read_utf8_archive_file(checkout_root, rel_str)
                    if old_entry is None or new_entry is None:
                        continue
                    old_text, old_exec = old_entry
                    new_text, new_exec = new_entry
                    if old_text == new_text and old_exec == new_exec:
                        continue
                    status_lines.append(f"M  {rel_str}")
                    parent_diffs.append(
                        format_modified_file_diff(
                            rel_str,
                            old_text,
                            new_text,
                            old_executable=old_exec,
                            new_executable=new_exec,
                        )
                    )
            if status_lines:
                status_header = "# workspace diff vs parent\n" + "\n".join(status_lines) + "\n"
                budget_bytes += len(status_header.encode("utf-8"))
            if parent_diffs:
                joined_parent = "".join(parent_diffs)
                diff_blocks.append(joined_parent)
                budget_bytes += len(joined_parent.encode("utf-8"))
        else:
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
            cur = safe_regular_checkout_file(checkout_root, rel_str)
            if cur is None:
                continue
            try:
                if cur.stat().st_size > MAX_ARCHIVED_DIFF_BYTES:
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
    idx = raw.find("\ndiff --git ")
    if idx < 0:
        return None
    diff_body = raw[idx + 1 :]
    return diff_body if diff_body.endswith("\n") else f"{diff_body}\n"


def can_apply_archived_workspace_patch(base_checkout: Path, patch_file: Path) -> bool:
    """Return True if `patch_file` applies cleanly (`git apply --check`) onto `base_checkout`."""
    if not base_checkout.is_dir():
        return False
    diff_body = extract_archived_patch_diff(patch_file)
    if not diff_body:
        return False
    resolved = base_checkout.resolve()
    has_git = (resolved / ".git").exists()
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
    if not has_git:
        return False
    # `archive_workspace_patch` diffs Git worktrees against `HEAD`; when `base_checkout` (`#0`) has
    # uncommitted working-tree edits, check whether the patch applies cleanly onto `base_checkout`'s `HEAD`.
    common_dir = resolve_git_common_dir(resolved)
    if common_dir is None:
        return False
    tmp_wt = Path(tempfile.mkdtemp(prefix="forersi-patch-check-"))
    try:
        with acquire_git_worktree_lock(common_dir):
            wt_add = subprocess.run(
                [
                    "git",
                    "-C",
                    str(resolved),
                    "worktree",
                    "add",
                    "--detach",
                    "--force",
                    str(tmp_wt),
                    "HEAD",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        if wt_add.returncode != 0:
            return False
        retry = subprocess.run(
            ["git", "-C", str(tmp_wt), "apply", "--check", "--whitespace=nowarn", "-"],
            input=diff_body,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        return retry.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        remove_provisioned_workspace(tmp_wt, resolved)


def apply_archived_workspace_patch(
    checkout: Path,
    patch_file: Path,
    *,
    commit_message: str | None = None,
) -> None:
    """Apply an archived `workspace.patch` onto `checkout` and optionally commit onto detached HEAD."""
    diff_body = extract_archived_patch_diff(patch_file)
    if not diff_body:
        raise ValueError(f"Archived patch {patch_file} has no untruncated unified diff blocks.")
    resolved = checkout.resolve()
    has_git = (resolved / ".git").exists()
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
    if proc.returncode != 0 and has_git:
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["git", "-C", str(resolved), "checkout", "--", "."],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            subprocess.run(
                ["git", "-C", str(resolved), "clean", "-fd"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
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


def commit_dirty_git_checkout(checkout: Path, commit_message: str) -> None:
    """Commit any uncommitted changes on `checkout`'s detached HEAD so a seeded `#0` starts clean."""
    resolved = checkout.resolve()
    if not (resolved / ".git").exists():
        return
    with suppress(OSError, subprocess.SubprocessError):
        status = subprocess.run(
            ["git", "-C", str(resolved), "status", "--porcelain"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if not status.stdout.strip():
            return
        subprocess.run(
            ["git", "-C", str(resolved), "add", "-A"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=ForeRSI",
                "-c",
                "user.email=forersi@local",
                "-C",
                str(resolved),
                "commit",
                "-q",
                "--no-gpg-sign",
                "-m",
                commit_message,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )


def is_ignored_workspace_rel_path(rel_str: str) -> bool:
    """Return True if `rel_str` is empty, unsafe, cached/compiled artifact noise, or inside `.git`."""
    if not rel_str or rel_str.endswith(IGNORED_MANIFEST_SUFFIXES):
        return True
    parts = rel_str.split("/")
    return any(part in ("", ".", "..") or part in SKIPPED_ARCHIVE_DIRS for part in parts)


def same_directory(left: Path, right: Path) -> bool:
    """Return True if `left` and `right` share the same path string or existing filesystem inode."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def inside_directory(path: Path, directory: Path) -> bool:
    """Return True if `directory` is an ancestor of `path` (by string or `samefile` identity)."""
    return any(same_directory(parent, directory) for parent in path.parents)


def list_workspace_relative_paths(root: Path, *, max_files: int | None = None) -> list[str]:
    """Return sorted non-symlink relative POSIX file paths under `root`, honoring `.gitignore`."""
    if (root / ".git").exists():
        with suppress(OSError, subprocess.SubprocessError):
            listed = subprocess.run(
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
            if listed.returncode == 0:
                git_paths: list[str] = []
                seen_rel: set[str] = set()
                for raw_entry in listed.stdout.split(b"\x00"):
                    if not raw_entry:
                        continue
                    rel = raw_entry.decode("utf-8", errors="surrogateescape").replace("\\", "/")
                    if rel in seen_rel or is_ignored_workspace_rel_path(rel):
                        continue
                    candidate = root / rel
                    if candidate.is_symlink() or not candidate.is_file():
                        continue
                    seen_rel.add(rel)
                    git_paths.append(rel)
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
                candidate = current_dir / filename
                if candidate.is_symlink():
                    continue
                rel = candidate.relative_to(root).as_posix()
                if not is_ignored_workspace_rel_path(rel):
                    rel_paths.append(rel)
    return rel_paths


def read_utf8_archive_file(root: Path, rel_str: str) -> tuple[str, bool] | None:
    """Read `root / rel_str` as `(utf8_text, is_executable)` when bounded, non-binary, and non-symlink."""
    target = safe_regular_checkout_file(root, rel_str)
    if target is None:
        return None
    try:
        st = target.stat()
        if st.st_size > MAX_ARCHIVED_DIFF_BYTES:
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
    return text, (os.name != "nt" and bool(st.st_mode & 0o111))


def split_git_diff_blocks(tracked_diff: str) -> list[str]:
    """Split `git diff HEAD` output into complete per-file unified diff blocks."""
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
    old_has_nl = old_norm.endswith("\n")
    new_has_nl = new_norm.endswith("\n")
    old_lines = (
        [f"{ln}\n" for ln in (old_norm[:-1].split("\n") if old_has_nl else old_norm.split("\n"))]
        if old_norm
        else []
    )
    new_lines = (
        [f"{ln}\n" for ln in (new_norm[:-1].split("\n") if new_has_nl else new_norm.split("\n"))]
        if new_norm
        else []
    )
    hunks = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=a_path,
            tofile=b_path,
            lineterm="\n",
        )
    )
    if not hunks:
        return header
    if not old_has_nl or not new_has_nl:
        adjusted: list[str] = []
        for idx, line in enumerate(hunks):
            adjusted.append(line)
            is_last = idx == len(hunks) - 1
            if not old_has_nl and line.startswith("-") and not line.startswith("--- "):
                next_is_plus = not is_last and hunks[idx + 1].startswith("+")
                if is_last or next_is_plus:
                    adjusted.append("\\ No newline at end of file\n")
            elif (
                not new_has_nl and line.startswith("+") and not line.startswith("+++ ") and is_last
            ):
                adjusted.append("\\ No newline at end of file\n")
        hunks = adjusted
    return header + "".join(hunks)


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
