# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Host-serialized Git worktree, CoW workspace provisioning, diff archival, and retired reclamation."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Collection, Iterator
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
    "read_bounded_markdown",
    "reclaim_retired_workspaces",
    "remove_provisioned_workspace",
    "resolve_git_common_dir",
    "same_directory",
]

MAX_ARCHIVED_DIFF_BYTES = 512 * 1024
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
            if orig_target is not None and (
                orig_target.is_symlink() or orig_target.is_file()
            ):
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
def acquire_git_worktree_lock(common_dir: Path) -> Iterator[None]:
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


def clone_cow_directory(src: Path, dest: Path) -> bool:
    """Clone `src` to `dest` via APFS `cp -cR` or Linux `cp --reflink=auto` when supported."""
    if dest.exists() or has_symlinks_or_git(src):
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
    for cache_dir in list(dest.rglob("__pycache__")):
        if cache_dir.is_dir() and not cache_dir.is_symlink():
            shutil.rmtree(cache_dir, ignore_errors=True)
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


def has_symlinks_or_git(root: Path) -> bool:
    """Return True if `root` contains symlinks or nested `.git` markers requiring `copytree`."""
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            parent = Path(dirpath)
            if ".git" in dirnames or ".git" in filenames:
                return True
            for name in (*dirnames, *filenames):
                if (parent / name).is_symlink():
                    return True
    return False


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
            archive_retired_workspace(resolved, patch_file)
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


def archive_retired_workspace(checkout: Path, patch_file: Path) -> None:
    """Archive tracked diffs and untracked UTF-8 source files from `checkout` into `patch_file`."""
    with suppress(OSError, subprocess.SubprocessError):
        checkout_root = checkout.resolve()
        status_header = ""
        diff_blocks: list[str] = []
        budget_bytes = 0
        untracked_rel_paths: list[str] = []

        if (checkout_root / ".git").exists():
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
                    "HEAD",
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
        else:
            for dirpath, dirnames, filenames in os.walk(checkout_root, followlinks=False):
                current_dir = Path(dirpath)
                dirnames[:] = sorted(
                    name
                    for name in dirnames
                    if name not in SKIPPED_ARCHIVE_DIRS and not (current_dir / name).is_symlink()
                )
                for filename in sorted(filenames):
                    candidate = current_dir / filename
                    if candidate.is_symlink():
                        continue
                    untracked_rel_paths.append(candidate.relative_to(checkout_root).as_posix())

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
            parts = rel_str.split("/")
            if not rel_str or any(part in ("", ".", "..") for part in parts):
                continue
            cur = checkout_root
            has_symlink = False
            for part in parts:
                cur = cur / part
                if cur.is_symlink():
                    has_symlink = True
                    break
            if has_symlink or not cur.is_file():
                continue
            try:
                st = cur.stat()
                if st.st_size > MAX_ARCHIVED_DIFF_BYTES:
                    truncated_early = True
                    continue
                raw = cur.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            executable = os.name != "nt" and bool(st.st_mode & 0o111)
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
    if not base_checkout.is_dir() or not (base_checkout / ".git").exists():
        return False
    diff_body = extract_archived_patch_diff(patch_file)
    if not diff_body:
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", str(base_checkout.resolve()), "apply", "--check", "--whitespace=nowarn", "-"],
            input=diff_body,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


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


def read_bounded_markdown(path: Path | None, *, max_chars: int = 8_000) -> str | None:
    """Read a regular UTF-8 file up to `max_chars`, preserving head and tail when truncated."""
    if path is None or max_chars <= 0:
        return None
    head_budget = max(200, max_chars // 3)
    tail_budget = max(200, max_chars - head_budget)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        file_size = path.stat().st_size
        max_full_bytes = max(65_536, max_chars * 8)
        if file_size > max_full_bytes:
            head_bytes = (head_budget + 256) * 4
            tail_bytes = (tail_budget + 256) * 4
            with path.open("rb") as fh:
                raw_head = fh.read(head_bytes)
                fh.seek(max(0, file_size - tail_bytes))
                raw_tail = fh.read(tail_bytes)
            head_txt = raw_head.decode("utf-8", errors="replace").lstrip()[:head_budget].rstrip()
            tail_txt = raw_tail.decode("utf-8", errors="replace").rstrip()[-tail_budget:].lstrip()
            if not head_txt and not tail_txt:
                return None
            approx_omitted = max(
                1, file_size - len(head_txt.encode("utf-8")) - len(tail_txt.encode("utf-8"))
            )
            return (
                f"{head_txt}\n\n"
                f"... [truncated ~{approx_omitted} bytes; inspect `{path}` on disk if needed] ...\n\n"
                f"{tail_txt}"
            )
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    if len(text) <= max_chars:
        return text
    omitted = max(0, len(text) - head_budget - tail_budget)
    return (
        f"{text[:head_budget].rstrip()}\n\n"
        f"... [truncated {omitted} chars; inspect `{path}` on disk if needed] ...\n\n"
        f"{text[-tail_budget:].lstrip()}"
    )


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
