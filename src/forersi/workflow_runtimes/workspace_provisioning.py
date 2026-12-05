# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Host-serialized Git worktree and Copy-on-Write (CoW) workspace provisioning."""

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from forersi.utils.paths import remove_directory_tree
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "acquire_git_worktree_lock",
    "clone_git_worktree_with_overlay",
    "provision_workspace_checkout",
    "prune_git_common_dir",
    "prune_git_worktrees",
    "remove_provisioned_workspace",
    "resolve_git_common_dir",
]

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
