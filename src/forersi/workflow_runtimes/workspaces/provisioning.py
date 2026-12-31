# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Host-serialized Git worktree, CoW checkout provisioning, and workspace fingerprinting primitives.

Owns per-repository `git worktree` serialization (`acquire_git_worktree_lock`), binary-stdin Git
subprocess invocation (`run_git`), CoW/worktree/standalone checkout materialization, non-ignored
workspace file enumeration, and deterministic content fingerprinting.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from loguru import logger

from forersi.utils.paths import (
    exclusive_file_lock,
    remove_directory_tree,
    replace_path,
    write_private_bytes,
    write_private_text,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

__all__ = [
    "acquire_git_worktree_lock",
    "clean_git_subprocess_env",
    "commit_dirty_git_checkout",
    "compute_workspace_fingerprint",
    "ensure_workspace_git_metadata",
    "frontier_leader_exploration_ids",
    "has_nested_git_marker",
    "init_standalone_git_from_fetch",
    "inside_directory",
    "is_git_commit_ancestor",
    "is_git_working_tree_dirty",
    "is_ignored_fingerprint_rel_path",
    "is_imported_code_snapshot",
    "is_populated_checkout_directory",
    "is_screen_verified_lookahead",
    "list_non_ignored_workspace_files",
    "move_git_worktree",
    "provision_workspace_checkout",
    "provision_workspace_checkout_readonly",
    "prune_git_common_dir",
    "prune_git_worktrees",
    "remove_git_worktree",
    "remove_provisioned_workspace",
    "resolve_git_common_dir",
    "resolve_git_head",
    "run_git",
    "safe_checkout_entry",
    "safe_regular_checkout_file",
    "same_directory",
    "settled_trunk_exploration_ids",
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
MAX_FINGERPRINT_FILE_BYTES = 16 * 1024 * 1024
LARGE_FILE_SAMPLE_BYTES = 64 * 1024
MAX_FINGERPRINT_FILES = 10_000
FINGERPRINT_IGNORED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".so",
    ".o",
    ".a",
    ".dll",
    ".pyd",
    ".dylib",
    ".exe",
    ".cubin",
    ".ptx",
)
FINGERPRINT_SKIPPED_DIRS = frozenset(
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
        ".cache",
        ".torch_inductor",
        ".triton",
        "target",
        ".tox",
        ".nox",
        ".ccache",
        ".hypothesis",
        "htmlcov",
    }
)

_GIT_WORKTREE_LOCK_TIMEOUT_SECONDS = 120.0


class BytesHasher(Protocol):
    """Minimal incremental digest interface satisfied by `hashlib.sha256()` objects."""

    def update(self, data: bytes, /) -> None:
        """Feed `data` bytes into the running digest."""
        ...


# ------------------------------------------------------------------
# Public workspace provisioning, worktree lifecycle, and Git primitives
# ------------------------------------------------------------------


def provision_workspace_checkout(
    source_workspace: Path,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize an isolated checkout at `dest_workspace` from `source_workspace`.

    Called by Explorer/Maintenance workspace allocation and `workspace_patches`.

    Provisioning flow:
        validate `source_workspace` & `dest_workspace` (non-overlapping; empty unless `overwrite_non_empty`)
            +-- `(src / ".git").exists()` --> `clone_git_worktree_with_overlay` (locked per `common_dir`)
            +-- plain directory / fallback --> APFS `cp -cR` / Linux `cp --reflink=always` CoW clone
                                               --> fallback `shutil.copytree` (excluding `.git`/caches)
    """
    return materialize_workspace_checkout(
        source_workspace,
        dest_workspace,
        overwrite_non_empty=overwrite_non_empty,
        standalone_git=False,
    )


def provision_workspace_checkout_readonly(
    source_workspace: Path,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool = False,
) -> bool:
    """Materialize a standalone checkout at `dest_workspace` without mutating `source_workspace` or its `.git`.

    Called by `--reference` adoption and read-only `sidecar-checker` verification checkouts.
    """
    return materialize_workspace_checkout(
        source_workspace,
        dest_workspace,
        overwrite_non_empty=overwrite_non_empty,
        standalone_git=True,
    )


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
    with suppress(OSError, subprocess.SubprocessError), acquire_git_worktree_lock(common_dir):
        run_git(common_dir, ["worktree", "prune"], timeout=15)


def move_git_worktree(common_dir: Path, source: Path, destination: Path) -> bool:
    """Move a linked Git worktree aside or restore it without vacating its `<common_dir>/worktrees/<name>` slot.

    Move flow:
        `git worktree move` --> success
            +-- locked or contains submodules --> hold temporary `locked` marker
                --> `replace_path(source, destination)`
                --> rewrite `gitdir` backlink (and relative `.git` pointer if parent changed),
                    undoing rename on error
    """
    with acquire_git_worktree_lock(common_dir):
        if destination.exists():
            return False
        try:
            result = run_git(
                common_dir,
                ["worktree", "move", str(source), str(destination)],
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if result.returncode == 0:
            return True

        admin_dir = read_git_worktree_admin_dir(source, common_dir)
        if admin_dir is None:
            return False
        backlink = admin_dir / "gitdir"
        lock = admin_dir / "locked"
        source_git = source / ".git"
        try:
            previous = Path(backlink.read_text(encoding="utf-8").rstrip("\r\n"))
            if (admin_dir / previous).resolve() != source_git.resolve():
                return False
            source_git_bytes = source_git.read_bytes()
            forward_raw = source_git_bytes.decode("utf-8", errors="replace").strip()
            forward_target = (
                forward_raw.split(":", 1)[1].strip()
                if forward_raw.lower().startswith("gitdir:")
                else ""
            )
            resolved_source = source.resolve()
            resolved_dest_parent = destination.parent.resolve()
            resolved_dest = resolved_dest_parent / destination.name
            updated_forward: str | None = None
            if (
                forward_target
                and not Path(forward_target).is_absolute()
                and resolved_dest_parent != resolved_source.parent
            ):
                rel_admin = admin_dir.relative_to(resolved_dest, walk_up=True)
                updated_forward = f"gitdir: {rel_admin.as_posix()}\n"
            target = (resolved_dest if previous.is_absolute() else destination) / ".git"
            if not previous.is_absolute():
                target = (resolved_dest / ".git").relative_to(admin_dir, walk_up=True)
            temporary_lock = not lock.exists()
            if temporary_lock:
                lock.touch(exist_ok=False)
        except (OSError, ValueError):
            return False
        try:
            replace_path(source, destination)
        except OSError:
            return False
        else:
            dest_git = destination / ".git"
            forward_updated = False
            try:
                if updated_forward is not None:
                    write_private_text(dest_git, updated_forward, newline="\n")
                    forward_updated = True
                write_private_text(backlink, f"{target.as_posix()}\n", newline="\n")
            except OSError:
                if forward_updated:
                    with suppress(OSError):
                        write_private_bytes(dest_git, source_git_bytes)
                with suppress(OSError):
                    replace_path(destination, source)
                return False
            return True
        finally:
            if temporary_lock:
                try:
                    lock.unlink(missing_ok=True)
                except OSError as error:
                    logger.warning("Could not remove temporary worktree lock {}: {}", lock, error)


def remove_git_worktree(common_dir: Path, backup: Path) -> None:
    """Remove a displaced linked Git worktree (including locked backups) under `common_dir`'s lock."""
    with acquire_git_worktree_lock(common_dir):
        admin_dir = read_git_worktree_admin_dir(backup, common_dir)
        try:
            run_git(
                common_dir,
                ["worktree", "remove", "--force", "--force", str(backup)],
                timeout=30,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning("Could not remove worktree {} via git, falling back: {}", backup, error)
            remove_directory_tree(backup, ignore_errors=True)
            if admin_dir is not None:
                with suppress(OSError):
                    (admin_dir / "locked").unlink(missing_ok=True)
            with suppress(OSError, subprocess.SubprocessError):
                run_git(common_dir, ["worktree", "prune"], timeout=15)


@contextmanager
def acquire_git_worktree_lock(common_dir: Path) -> Generator[None]:
    """Serialize `git worktree` mutations per `common_dir` across threads and OS processes."""
    resolved = common_dir.resolve()
    if resolved.is_dir():
        with exclusive_file_lock(
            resolved / "forersi-worktree.lock",
            timeout_seconds=_GIT_WORKTREE_LOCK_TIMEOUT_SECONDS,
        ):
            yield
    else:
        yield


def clean_git_subprocess_env() -> dict[str, str]:
    """Return a copy of `os.environ` stripped of ambient `GIT_*` index/dir overrides."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in {"GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE"}
    }


def run_git(
    cwd: Path | None,
    args: Sequence[str],
    *,
    git_flags: Sequence[str] = (),
    input_text: str | None = None,
    input_bytes: bytes | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
    check: bool = False,
    binary: bool = False,
) -> subprocess.CompletedProcess[Any]:
    """Run one non-interactive `git` subprocess without Windows text-mode CRLF `stdin` translation."""
    if input_text is not None and input_bytes is not None:
        raise ValueError("Pass at most one of `input_text` or `input_bytes` to `run_git`.")
    cmd = ["git", *git_flags, *(["-C", str(cwd)] if cwd is not None else []), *args]
    stdin_bytes = input_text.encode("utf-8") if input_text is not None else input_bytes
    proc = subprocess.run(
        cmd,
        stdin=None if stdin_bytes is not None else subprocess.DEVNULL,
        input=stdin_bytes,
        capture_output=True,
        env=dict(env) if env is not None else None,
        timeout=timeout,
        check=False,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    if binary:
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        return proc
    stdout_text = proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    stderr_text = proc.stderr.decode("utf-8", errors="replace").replace("\r\n", "\n")
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=stdout_text, stderr=stderr_text
        )
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout_text, stderr_text)


def prepare_clean_destination(dest: Path, *, overwrite_non_empty: bool) -> bool:
    """Validate `dest` for standalone materialization, clearing it first only when `overwrite_non_empty` is set."""
    if not dest.exists():
        return True
    if not dest.is_dir() or (not overwrite_non_empty and any(dest.iterdir())):
        return False
    remove_directory_tree(dest, ignore_errors=True)
    return not dest.exists()


def init_standalone_git_from_fetch(
    dest: Path,
    source: Path,
    refspec: str,
    *,
    target_ref: str = "FETCH_HEAD",
    fallback_fetch_head: bool = False,
    overwrite_non_empty: bool = False,
) -> str | None:
    """Initialize a standalone Git repo at `dest`, fetch `refspec` from `source`, and detach onto `target_ref`.

    Cleans `dest` automatically on any fetch, verification, or checkout failure and returns the
    checked-out commit SHA (or `None` when validation or Git commands fail).
    """
    if not prepare_clean_destination(dest, overwrite_non_empty=overwrite_non_empty):
        return None
    try:
        dest.mkdir(parents=True, exist_ok=True)
        run_git(dest, ["init", "--quiet"], timeout=30, check=True)
        run_git(dest, ["config", "core.autocrlf", "false"], timeout=15, check=True)
        run_git(
            dest,
            ["fetch", "--no-tags", "--quiet", str(source), refspec],
            timeout=60,
            check=True,
        )
        candidate_refs = (
            (target_ref, "FETCH_HEAD")
            if fallback_fetch_head and target_ref != "FETCH_HEAD"
            else (target_ref,)
        )
        resolved_sha: str | None = None
        for ref_candidate in candidate_refs:
            verify_proc = run_git(
                dest,
                ["rev-parse", "--verify", f"{ref_candidate}^{{commit}}"],
                timeout=10,
            )
            if verify_proc.returncode == 0 and (sha := verify_proc.stdout.strip()):
                resolved_sha = sha
                break
        if resolved_sha is None:
            remove_directory_tree(dest, ignore_errors=True)
            return None
        run_git(
            dest,
            ["checkout", "--detach", "--force", "-q", resolved_sha],
            timeout=60,
            check=True,
        )
        return resolved_sha
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        return None


# ------------------------------------------------------------------
# Read-only Git, frontier-lineage, path, and fingerprint queries
# ------------------------------------------------------------------


def resolve_git_common_dir(checkout: Path) -> Path | None:
    """Return the resolved Git `common_dir` for `checkout`, or `None` if not a Git repository."""
    if not checkout.exists():
        return None
    dot_git = checkout / ".git"
    if not dot_git.exists():
        return None
    with suppress(OSError):
        if dot_git.is_dir():
            return dot_git.resolve()
        if dot_git.is_file():
            raw_line = dot_git.read_text(encoding="utf-8", errors="ignore").splitlines()
            first = raw_line[0].strip() if raw_line else ""
            if first.startswith("gitdir:"):
                gitdir_raw = first[len("gitdir:") :].strip()
                if gitdir_raw:
                    gitdir_path = Path(gitdir_raw)
                    if not gitdir_path.is_absolute():
                        gitdir_path = checkout / gitdir_path
                    resolved_gitdir = gitdir_path.resolve()
                    commondir_file = resolved_gitdir / "commondir"
                    if commondir_file.is_file():
                        common_raw = commondir_file.read_text(
                            encoding="utf-8", errors="ignore"
                        ).strip()
                        if common_raw:
                            common_path = Path(common_raw)
                            if not common_path.is_absolute():
                                common_path = resolved_gitdir / common_path
                            return common_path.resolve()
                    if resolved_gitdir.is_dir():
                        return resolved_gitdir
    with suppress(OSError, subprocess.SubprocessError):
        resolved_checkout = checkout.resolve()
        proc = run_git(
            resolved_checkout,
            ["rev-parse", "--git-common-dir"],
            env={
                **clean_git_subprocess_env(),
                "GIT_CEILING_DIRECTORIES": str(resolved_checkout.parent),
            },
            timeout=10,
            check=True,
        )
        if raw := proc.stdout.strip():
            return (resolved_checkout / raw).resolve()
    return None


def resolve_git_head(checkout: Path) -> str | None:
    """Return the resolved `HEAD` commit SHA for `checkout`, or `None` if unavailable."""
    if not (checkout / ".git").exists():
        return None
    with suppress(OSError, subprocess.SubprocessError):
        resolved_checkout = checkout.resolve()
        proc = run_git(
            resolved_checkout,
            ["rev-parse", "HEAD"],
            env={
                **clean_git_subprocess_env(),
                "GIT_CEILING_DIRECTORIES": str(resolved_checkout.parent),
            },
            timeout=10,
            check=True,
        )
        if sha := proc.stdout.strip():
            return sha
    return None


def is_git_working_tree_dirty(checkout: Path) -> bool:
    """Return True if Git `checkout` has tracked modifications or untracked files."""
    try:
        proc = run_git(
            checkout,
            ["status", "--porcelain", "--untracked-files=all"],
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(proc.stdout.strip())


def is_git_commit_ancestor(checkout: Path, base_commit: str) -> bool:
    """Return True if `base_commit` is an ancestor of `HEAD` inside Git `checkout`."""
    try:
        proc = run_git(
            checkout,
            ["merge-base", "--is-ancestor", base_commit, "HEAD"],
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def commit_dirty_git_checkout(checkout: Path, commit_message: str) -> None:
    """Commit any uncommitted changes on `checkout`'s detached HEAD so a seeded `#0` starts clean."""
    resolved = checkout.resolve()
    if not (resolved / ".git").exists():
        return
    with suppress(OSError, subprocess.SubprocessError):
        status = run_git(resolved, ["status", "--porcelain"], timeout=10)
        if not status.stdout.strip():
            return
        run_git(resolved, ["add", "-A"], timeout=15, check=True)
        run_git(
            resolved,
            ["commit", "-q", "--no-gpg-sign", "--no-verify", "-m", commit_message],
            git_flags=("-c", "user.name=ForeRSI", "-c", "user.email=forersi@local"),
            timeout=15,
            check=True,
        )


def ensure_workspace_git_metadata(
    workspace: Path,
    *,
    parent_workspace: Path | None = None,
    repo_checkout: Path | None = None,
) -> bool:
    """Attach linked `.git` worktree metadata to a populated `workspace` whose `.git` was stripped.

    Called before snapshotting, archiving, or submitting a populated workspace so accidental
    `cp -a` / `rsync --delete` overwrites recover fast Git lineage without touching any working-tree
    files. Leaves plain non-Git sessions untouched when neither `parent_workspace` nor `repo_checkout`
    points to a valid Git checkout.

    Repair flow:
        validate populated non-symlink `workspace` missing `.git`
            --> resolve durable `(common_dir, head_rev)` from `parent_workspace` or `repo_checkout`
            --> lock `common_dir` --> `git worktree prune`
            --> `git worktree add --no-checkout --detach <tmp_wt> <head_rev>`
            --> bind `workspace/.git` <-> `<admin_dir>/gitdir` --> `git reset --mixed -q HEAD`
        [any error] --> unlink `workspace/.git` if newly created & prune `common_dir` (files untouched)
    """
    if workspace.is_symlink() or not is_populated_checkout_directory(workspace):
        return False
    resolved = workspace.resolve()
    resolved_git = resolved / ".git"
    if resolved_git.exists() or resolved_git.is_symlink():
        common = resolve_git_common_dir(resolved) if resolved_git.exists() else None
        if common is not None:
            admin = read_git_worktree_admin_dir(resolved, common)
            if admin is None:
                return True
            back_ptr = admin / "gitdir"
            if back_ptr.is_file():
                with suppress(OSError):
                    raw_recorded = back_ptr.read_text(encoding="utf-8", errors="replace").strip()
                    if raw_recorded:
                        recorded = Path(raw_recorded)
                        resolved_recorded = (
                            recorded.resolve()
                            if recorded.is_absolute()
                            else (admin / recorded).resolve()
                        )
                        if resolved_recorded == resolved_git.resolve():
                            return True
            # Copied sibling `.git` file pointing at another worktree's admin dir; unlink & repair cleanly.
            if resolved_git.is_file() or resolved_git.is_symlink():
                with suppress(OSError):
                    resolved_git.unlink(missing_ok=True)
        elif resolved_git.is_file() or resolved_git.is_symlink():
            with suppress(OSError):
                resolved_git.unlink(missing_ok=True)
        else:
            return False
    if resolved_git.exists() or resolved_git.is_symlink():
        return False

    anchor_common: Path | None = None
    anchor_head: str | None = None
    for candidate in (parent_workspace, repo_checkout):
        if candidate is None or candidate.is_symlink() or not candidate.is_dir():
            continue
        resolved_anchor = candidate.resolve()
        if (
            same_directory(resolved_anchor, resolved)
            or inside_directory(resolved_anchor, resolved)
            or not (resolved_anchor / ".git").exists()
        ):
            continue
        common_dir = resolve_git_common_dir(resolved_anchor)
        head_rev = resolve_git_head(resolved_anchor)
        if (
            common_dir is not None
            and head_rev is not None
            and not same_directory(common_dir, resolved)
            and not inside_directory(common_dir, resolved)
        ):
            anchor_common = common_dir
            anchor_head = head_rev
            break
    if anchor_common is None or anchor_head is None:
        return False

    created_git_pointer = False
    try:
        with acquire_git_worktree_lock(anchor_common):
            if resolved_git.exists():
                return resolve_git_common_dir(resolved) is not None
            with tempfile.TemporaryDirectory(prefix="forersi-git-repair-") as temp_root:
                temp_wt = Path(temp_root) / (resolved.name or f"wt-{uuid4().hex[:8]}")
                run_git(anchor_common, ["worktree", "prune"], timeout=15)
                run_git(
                    anchor_common,
                    ["worktree", "add", "--no-checkout", "--detach", str(temp_wt), anchor_head],
                    timeout=30,
                    check=True,
                )
                admin_dir = read_git_worktree_admin_dir(temp_wt, anchor_common)
                if admin_dir is None:
                    raise OSError(f"Missing Git worktree admin dir for {temp_wt}")
                resolved_admin = admin_dir.resolve()
                write_private_text(
                    resolved_git,
                    f"gitdir: {resolved_admin.as_posix()}\n",
                    newline="\n",
                )
                created_git_pointer = True
                write_private_text(
                    resolved_admin / "gitdir",
                    f"{resolved_git.as_posix()}\n",
                    newline="\n",
                )
        # Rebuild the worktree's private index OUTSIDE the shared `common_dir` lock.
        if not resolved_git.is_file():
            raise OSError(f"Missing repaired .git pointer at {resolved_git}")
        run_git(
            resolved,
            ["reset", "--mixed", "-q", "HEAD"],
            env={**clean_git_subprocess_env(), "GIT_CEILING_DIRECTORIES": str(resolved.parent)},
            timeout=30,
            check=True,
        )
        if (
            resolve_git_head(resolved) != anchor_head
            or resolve_git_common_dir(resolved) != anchor_common
        ):
            raise OSError(f"Repaired Git metadata failed verification for {resolved}")
        logger.info(
            "Repaired missing .git worktree metadata for {} from {} (HEAD={}).",
            resolved,
            anchor_common,
            anchor_head[:12],
        )
        return True
    except (OSError, subprocess.SubprocessError) as error:
        if created_git_pointer:
            with suppress(OSError):
                resolved_git.unlink(missing_ok=True)
        with (
            suppress(OSError, subprocess.SubprocessError),
            acquire_git_worktree_lock(anchor_common),
        ):
            run_git(anchor_common, ["worktree", "prune"], timeout=15)
        logger.warning("Could not repair missing .git metadata for {}: {}", resolved, error)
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


def is_imported_code_snapshot(pool: ExplorationPool, item: ExplorationItem) -> bool:
    """Return True when `item` is an imported `--reference` code snapshot rather than a code-free audit row."""
    if item.reused_from is None or item.exploration_id is None:
        return False
    if item.code_workspace_path:
        return True
    return (pool.item_directory(item.exploration_id) / "workspace.patch").is_file()


def settled_trunk_exploration_ids(
    pool: ExplorationPool,
    items_by_id: Mapping[str, ExplorationItem],
    *,
    leader_ids: Collection[str] | None = None,
) -> set[str]:
    """Return baseline `#0`, `mature` and `reference` nodes, preserved retired frontier leaders, and imported `--reference` code snapshots."""
    resolved_leaders = (
        set(leader_ids) if leader_ids is not None else frontier_leader_exploration_ids(pool)
    )
    return {
        exploration_id
        for exploration_id, existing_item in items_by_id.items()
        if exploration_id == BASELINE_ID
        or existing_item.status in ("mature", "reference")
        or (
            existing_item.status == "retired"
            and not existing_item.cleanup_pending
            and (
                exploration_id in resolved_leaders or is_imported_code_snapshot(pool, existing_item)
            )
        )
    }


def is_screen_verified_lookahead(
    item_id: str,
    items_by_id: Mapping[str, ExplorationItem],
    settled_trunk_ids: frozenset[str] | set[str],
    *,
    visiting: frozenset[str] = frozenset(),
) -> bool:
    """Return True when `item_id` is an active screen-measured branch rooted on `settled_trunk_ids`."""
    if item_id in settled_trunk_ids:
        return True
    if item_id in visiting:
        return False
    candidate = items_by_id.get(item_id)
    if (
        candidate is None
        or candidate.status not in ("exploring", "queued_for_experiment", "experimenting")
        or not is_populated_checkout_directory(candidate.code_workspace_path)
        or not candidate.prior_stage_evaluations
        or not candidate.parent_exploration_ids
    ):
        return False
    latest_stage = candidate.prior_stage_evaluations[-1]
    if not any(
        measurement.status != "failed" and measurement.value is not None
        for measurement in latest_stage.measurements
    ):
        return False
    next_visiting = visiting | {item_id}
    return all(
        is_screen_verified_lookahead(
            parent_id,
            items_by_id,
            settled_trunk_ids,
            visiting=next_visiting,
        )
        for parent_id in candidate.parent_exploration_ids
    )


def is_populated_checkout_directory(raw_path: str | Path | None) -> bool:
    """Return True if `raw_path` is a non-symlink directory containing at least one non-`.git` entry."""
    if not raw_path:
        return False
    candidate = Path(raw_path)
    with suppress(OSError):
        return (
            not candidate.is_symlink()
            and candidate.is_dir()
            and any(entry.name != ".git" for entry in candidate.iterdir())
        )
    return False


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


def inside_directory(path: Path, directory: Path) -> bool:
    """Return True if `directory` is an ancestor of `path` (by string or `samefile` identity)."""
    return any(same_directory(parent, directory) for parent in path.parents)


def same_directory(left: Path, right: Path) -> bool:
    """Return True if `left` and `right` share the same path string or existing filesystem inode."""
    if str(left) == str(right):
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def list_non_ignored_workspace_files(
    root: Path,
    *,
    skipped_dirs: Collection[str],
    ignored_suffixes: tuple[str, ...] = (),
    excluded_roots: Sequence[Path] = (),
    max_files: int | None = None,
    use_git_ls_files: bool = True,
    skip_egg_info: bool = False,
) -> list[str]:
    """Return sorted non-symlink relative POSIX file paths under `root`, honoring `.gitignore` and exclusions."""
    resolved_root = root.resolve()
    skipped_set = frozenset(skipped_dirs)
    lower_suffixes = tuple(suffix.lower() for suffix in ignored_suffixes)
    resolved_excluded = tuple(path.resolve() for path in excluded_roots)
    excluded_prefixes: tuple[str, ...] = ()
    if resolved_excluded:
        if any(
            resolved_root == excluded or resolved_root.is_relative_to(excluded)
            for excluded in resolved_excluded
        ):
            return []
        excluded_prefixes = tuple(
            excluded.relative_to(resolved_root).as_posix()
            for excluded in resolved_excluded
            if excluded.is_relative_to(resolved_root)
        )

    def is_excluded_rel_posix(rel_posix: str) -> bool:
        return bool(excluded_prefixes) and any(
            rel_posix == prefix or rel_posix.startswith(f"{prefix}/")
            for prefix in excluded_prefixes
        )

    def is_excluded_path(candidate: Path) -> bool:
        return bool(resolved_excluded) and any(
            candidate == excluded or candidate.is_relative_to(excluded)
            for excluded in resolved_excluded
        )

    def is_skipped_rel_path(rel_posix: str, *, apply_skipped_dirs: bool = True) -> bool:
        if not rel_posix:
            return True
        if lower_suffixes and rel_posix.lower().endswith(lower_suffixes):
            return True
        parts = rel_posix.split("/")
        return any(
            part in ("", ".", "..", ".git")
            or (apply_skipped_dirs and part in skipped_set)
            or (apply_skipped_dirs and skip_egg_info and part.lower().endswith(".egg-info"))
            for part in parts
        )

    if use_git_ls_files and (resolved_root / ".git").exists():
        with suppress(OSError, subprocess.SubprocessError):
            # Split `--cached` vs `--others` so Git-tracked source files inside `build/`, `dist/`,
            # or `target/` are NEVER skipped during snapshots or retired-workspace archival (#35).
            tracked_proc = run_git(
                resolved_root,
                ["ls-files", "--cached", "-z"],
                timeout=15,
                binary=True,
            )
            others_proc = run_git(
                resolved_root,
                ["ls-files", "--others", "--exclude-standard", "-z"],
                timeout=15,
                binary=True,
            )
            if tracked_proc.returncode == 0 and others_proc.returncode == 0:
                git_paths: list[str] = []
                seen_paths: set[str] = set()
                for proc, apply_skipped_dirs in ((tracked_proc, False), (others_proc, True)):
                    for raw_entry in proc.stdout.split(b"\x00"):
                        if not raw_entry:
                            continue
                        rel_posix = raw_entry.decode("utf-8", errors="surrogateescape").replace(
                            "\\", "/"
                        )
                        if (
                            rel_posix in seen_paths
                            or is_excluded_rel_posix(rel_posix)
                            or is_skipped_rel_path(rel_posix, apply_skipped_dirs=apply_skipped_dirs)
                        ):
                            continue
                        candidate = resolved_root / rel_posix
                        if candidate.is_symlink() or not candidate.is_file():
                            continue
                        seen_paths.add(rel_posix)
                        git_paths.append(rel_posix)
                git_paths.sort()
                return git_paths[:max_files] if max_files is not None else git_paths

    rel_paths: list[str] = []
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            current_dir = Path(dirpath)
            if is_excluded_path(current_dir):
                dirnames[:] = []
                continue
            dirnames[:] = [
                name
                for name in sorted(dirnames)
                if name not in skipped_set
                and not (skip_egg_info and name.lower().endswith(".egg-info"))
                and not (current_dir / name).is_symlink()
                and not is_excluded_path(current_dir / name)
            ]
            for filename in sorted(filenames):
                if max_files is not None and len(rel_paths) >= max_files:
                    return rel_paths
                if filename in skipped_set:
                    continue
                candidate = current_dir / filename
                if candidate.is_symlink() or is_excluded_path(candidate):
                    continue
                rel_posix = candidate.relative_to(resolved_root).as_posix()
                if not is_skipped_rel_path(rel_posix):
                    rel_paths.append(rel_posix)
    return rel_paths


def compute_workspace_fingerprint(checkout: Path) -> str | None:
    """Return a deterministic content fingerprint for `checkout` (`git:<head>[+<sha>]` or `tree:<sha>`).

    Called via `asyncio.to_thread` from Explorer, Experimenter, and Checker boundaries to
    verify that a delivered checkout matches its submitted or measured code state while ignoring
    compiled/cache artifacts and `.gitignore`d outputs.
    """
    if checkout.is_symlink() or not checkout.is_dir():
        return None
    resolved = checkout.resolve()
    if (resolved / ".git").exists():
        head_rev = resolve_git_head(resolved)
        if head_rev is not None:
            return compute_git_workspace_fingerprint(resolved, head_rev)
    return compute_tree_workspace_fingerprint(resolved)


def is_ignored_fingerprint_rel_path(rel_str: str, *, untracked: bool = True) -> bool:
    """Return True if `rel_str` is unsafe, or (when `untracked`) an ignored build/runtime artifact."""
    if not rel_str:
        return True
    parts = rel_str.split("/")
    if any(part in ("", ".", "..", ".git") for part in parts):
        return True
    if not untracked:
        return False
    if rel_str.lower().endswith(FINGERPRINT_IGNORED_SUFFIXES):
        return True
    return any(
        part in FINGERPRINT_SKIPPED_DIRS or part.lower().endswith(".egg-info") for part in parts
    )


# ------------------------------------------------------------------
# Stage helpers: checkout materialization, CoW cloning, and digesting
# ------------------------------------------------------------------


def materialize_workspace_checkout(
    source_workspace: Path,
    dest_workspace: Path,
    *,
    overwrite_non_empty: bool,
    standalone_git: bool,
) -> bool:
    """Shared Git/CoW/copytree provisioning implementation for linked and standalone checkouts."""
    if (
        not source_workspace.is_dir()
        or source_workspace.is_symlink()
        or dest_workspace.is_symlink()
    ):
        return False
    src = source_workspace.resolve()
    dest = dest_workspace.resolve()
    if src == dest or dest.is_relative_to(src) or src.is_relative_to(dest):
        return False
    if dest.exists():
        if not dest.is_dir():
            return False
        if not overwrite_non_empty and any(dest.iterdir()):
            return False

    if (src / ".git").exists():
        git_cloner = (
            clone_standalone_git_with_overlay if standalone_git else clone_git_worktree_with_overlay
        )
        if git_cloner(src, dest):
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


def read_git_worktree_admin_dir(checkout: Path, common_dir: Path) -> Path | None:
    """Return the `<common_dir>/worktrees/<name>` admin directory linked by `checkout / '.git'`."""
    git_pointer = checkout / ".git"
    if not git_pointer.is_file() or git_pointer.is_symlink():
        return None
    with suppress(OSError):
        raw_line = git_pointer.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_line.lower().startswith("gitdir:"):
            return None
        target_raw = raw_line.split(":", 1)[1].strip()
        if not target_raw:
            return None
        admin_dir = (checkout / target_raw).resolve()
        worktrees_root = (common_dir / "worktrees").resolve()
        if admin_dir.is_dir() and admin_dir.parent == worktrees_root:
            return admin_dir
    return None


def clone_git_worktree_with_overlay(src: Path, dest: Path) -> bool:
    """Create a locked detached `git worktree` at `dest` and replay dirty/untracked files from `src`."""
    try:
        rev_proc = run_git(
            src,
            ["rev-parse", "HEAD", "--git-common-dir"],
            timeout=15,
            check=True,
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
            run_git(common_dir, ["worktree", "prune"], timeout=15)
            run_git(
                common_dir,
                ["worktree", "add", "--detach", str(dest), head_rev],
                timeout=60,
                check=True,
            )
        copy_git_dirty_overlay(src, dest)
        return True
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False


def clone_standalone_git_with_overlay(src: Path, dest: Path) -> bool:
    """Clone `src` into a standalone Git repo at `dest` via read-only `git fetch`, replaying dirty files."""
    if resolve_git_head(src) is None:
        return False
    if init_standalone_git_from_fetch(dest, src, "HEAD", overwrite_non_empty=True) is None:
        return False
    try:
        copy_git_dirty_overlay(src, dest)
        return True
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        return False


def copy_git_dirty_overlay(src: Path, dest: Path) -> None:
    """Replay dirty, deleted, and untracked entries from Git checkout `src` onto `dest`."""
    status_proc = run_git(
        src,
        ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
        timeout=30,
        check=True,
        binary=True,
    )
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
        if any(part in IGNORED_OVERLAY_PARTS for part in Path(rel_str).parts):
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


_COW_UNSUPPORTED_DEV_PAIRS: set[tuple[int, int]] = set()


def _cow_dev_pair(src: Path, dest_parent: Path) -> tuple[int, int] | None:
    try:
        probe = dest_parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        return (src.stat().st_dev, probe.stat().st_dev)
    except OSError:
        return None


def _is_cow_unsupported_cp_error(error: subprocess.CalledProcessError) -> bool:
    """Return True when `cp -cR` / `cp --reflink=always` failed due to unsupported CoW semantics."""
    raw_stderr = error.stderr
    stderr_text = (
        raw_stderr.decode("utf-8", errors="replace")
        if isinstance(raw_stderr, bytes)
        else str(raw_stderr or "")
    ).lower()
    return any(
        needle in stderr_text
        for needle in (
            "operation not supported",
            "not supported",
            "cross-device link",
            "function not implemented",
            "failed to clone",
            "illegal option",
            "unrecognized option",
            "invalid option",
        )
    )


def clone_cow_git_worktree(
    src: Path,
    dest: Path,
    common_dir: Path,
    head_rev: str,
) -> bool:
    """Provision a detached `git worktree` at `dest` via APFS `clonefile` / Linux `reflink` CoW."""
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        return False
    dev_pair = _cow_dev_pair(src, dest.parent)
    if dev_pair is not None and dev_pair in _COW_UNSUPPORTED_DEV_PAIRS:
        return False
    if has_nested_git_marker(src):
        return False
    entries = [str(entry) for entry in src.iterdir() if entry.name not in IGNORED_OVERLAY_PARTS]
    try:
        with acquire_git_worktree_lock(common_dir):
            if dest.exists():
                remove_directory_tree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dev_pair = _cow_dev_pair(src, dest.parent) or dev_pair
            if dev_pair is not None and dev_pair in _COW_UNSUPPORTED_DEV_PAIRS:
                return False
            run_git(common_dir, ["worktree", "prune"], timeout=15)
            run_git(
                common_dir,
                ["worktree", "add", "--no-checkout", "--detach", str(dest), head_rev],
                timeout=30,
                check=True,
            )
        if entries:
            cp_cmd = (
                ["cp", "-cR", *entries, f"{dest}/"]
                if sys.platform == "darwin"
                else ["cp", "--reflink=always", "-R", "-p", *entries, f"{dest}/"]
            )
            try:
                subprocess.run(
                    cp_cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    env={**os.environ, "LC_ALL": "C"},
                    timeout=60,
                    check=True,
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            except subprocess.CalledProcessError as cp_error:
                if dev_pair is not None and _is_cow_unsupported_cp_error(cp_error):
                    _COW_UNSUPPORTED_DEV_PAIRS.add(dev_pair)
                raise
        sanitize_cow_worktree_tree(src, dest)
        run_git(
            dest,
            ["reset", "--mixed", "-q", "HEAD"],
            env={**clean_git_subprocess_env(), "GIT_CEILING_DIRECTORIES": str(dest.parent)},
            timeout=30,
            check=True,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        remove_provisioned_workspace(dest, src)
        return False


def clone_cow_directory(src: Path, dest: Path) -> bool:
    """Clone `src` to `dest` via APFS `cp -cR` or Linux `cp --reflink=always` when supported."""
    if dest.exists() or (src / ".git").exists() or has_nested_git_marker(src):
        return False
    dev_pair = _cow_dev_pair(src, dest.parent)
    if dev_pair is not None and dev_pair in _COW_UNSUPPORTED_DEV_PAIRS:
        return False
    cmd: list[str] | None = None
    if sys.platform == "darwin":
        cmd = ["cp", "-cR", str(src), str(dest)]
    elif sys.platform.startswith("linux"):
        cmd = ["cp", "--reflink=always", "-R", "-p", str(src), str(dest)]
    if cmd is None:
        return False
    try:
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env={**os.environ, "LC_ALL": "C"},
            timeout=60,
            check=True,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except subprocess.CalledProcessError as cp_error:
        if dev_pair is not None and _is_cow_unsupported_cp_error(cp_error):
            _COW_UNSUPPORTED_DEV_PAIRS.add(dev_pair)
        remove_directory_tree(dest, ignore_errors=True)
        return False
    except (OSError, subprocess.SubprocessError):
        remove_directory_tree(dest, ignore_errors=True)
        return False
    sanitize_cow_worktree_tree(src, dest)
    return dest.is_dir()


def has_nested_git_marker(root: Path) -> bool:
    """Return True if `root` has any `.git` entry below its top-level directory."""
    skip_dirs = IGNORED_OVERLAY_PARTS | FINGERPRINT_SKIPPED_DIRS
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if Path(dirpath) != root and (".git" in dirnames or ".git" in filenames):
                return True
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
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


def compute_git_workspace_fingerprint(resolved: Path, head_rev: str) -> str | None:
    """Hash Git `head_rev` plus non-ignored dirty, deleted, and untracked entries under `resolved`."""
    try:
        status_proc = run_git(
            resolved,
            ["status", "--porcelain=v1", "-z", "--untracked-files=all"],
            timeout=30,
            check=True,
            binary=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    dirty_paths: set[str] = set()
    tokens = status_proc.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        is_untracked = xy == "??"
        rel_posix = Path(entry[3:].decode("utf-8", errors="surrogateescape")).as_posix()
        if not is_ignored_fingerprint_rel_path(rel_posix, untracked=is_untracked):
            dirty_paths.add(rel_posix)
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            orig_posix = Path(tokens[idx].decode("utf-8", errors="surrogateescape")).as_posix()
            idx += 1
            if not is_ignored_fingerprint_rel_path(orig_posix, untracked=False):
                dirty_paths.add(orig_posix)

    if not dirty_paths:
        return f"git:{head_rev[:12]}"
    if len(dirty_paths) > MAX_FINGERPRINT_FILES:
        log_fingerprint_file_overflow(resolved, dirty_paths, is_git_workspace=True)
        return None

    hasher = hashlib.sha256()
    hasher.update(head_rev.encode("ascii"))
    hasher.update(b"\x00")
    for rel_posix in sorted(dirty_paths):
        hash_workspace_entry(hasher, resolved, rel_posix)
    return f"git:{head_rev[:12]}+{hasher.hexdigest()[:16]}"


def compute_tree_workspace_fingerprint(resolved: Path) -> str | None:
    """Hash non-ignored regular files under a non-Git workspace directory `resolved`."""
    rel_paths = list_non_ignored_workspace_files(
        resolved,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        max_files=MAX_FINGERPRINT_FILES + 1,
        use_git_ls_files=False,
        skip_egg_info=True,
    )
    if len(rel_paths) > MAX_FINGERPRINT_FILES:
        log_fingerprint_file_overflow(resolved, rel_paths, is_git_workspace=False)
        return None
    hasher = hashlib.sha256()
    for rel_posix in rel_paths:
        hash_workspace_entry(hasher, resolved, rel_posix)
    return f"tree:{hasher.hexdigest()[:16]}"


def log_fingerprint_file_overflow(
    checkout: Path,
    candidate_paths: Collection[str],
    *,
    is_git_workspace: bool,
) -> None:
    """Emit an actionable warning naming the directories that overflowed `MAX_FINGERPRINT_FILES`."""
    dir_counts: Counter[str] = Counter()
    for rel_posix in candidate_paths:
        parts = [part for part in rel_posix.split("/") if part]
        if len(parts) <= 1:
            bucket = "(root)"
        elif len(parts) == 2:
            bucket = f"{parts[0]}/"
        else:
            bucket = f"{parts[0]}/{parts[1]}/"
        dir_counts[bucket] += 1
    top_dirs = ", ".join(f"`{folder}` ({count})" for folder, count in dir_counts.most_common(5))
    guidance = (
        "Add generated outputs or cache directories to `.gitignore` so drift detection stays active."
        if is_git_workspace
        else "Move or clean large generated output directories outside the workspace so drift "
        "detection stays active."
    )
    logger.warning(
        "Workspace fingerprint overflow for {}: {} candidate files exceed MAX_FINGERPRINT_FILES ({}); "
        "top directories: {}. {}",
        checkout,
        len(candidate_paths),
        MAX_FINGERPRINT_FILES,
        top_dirs or "(none)",
        guidance,
    )


def hash_workspace_entry(hasher: BytesHasher, root: Path, rel_posix: str) -> None:
    """Feed one normalized `(path, kind, mode, content-or-stat)` record into `hasher`."""
    hasher.update(rel_posix.encode("utf-8", errors="surrogateescape"))
    hasher.update(b"\x00")
    entry = safe_checkout_entry(root, rel_posix)
    if entry is None or (not entry.exists() and not entry.is_symlink()):
        hasher.update(b"D\x00")
        return
    if entry.is_symlink():
        hasher.update(b"L\x00")
        with suppress(OSError):
            hasher.update(os.readlink(entry).encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\x00")
        return
    if not entry.is_file():
        hasher.update(b"O\x00")
        return
    try:
        st = entry.stat()
        executable = b"1" if (os.name != "nt" and bool(st.st_mode & 0o111)) else b"0"
        if st.st_size > MAX_FINGERPRINT_FILE_BYTES:
            hasher.update(b"B")
            hasher.update(executable)
            hasher.update(f":{st.st_size}\x00".encode("ascii"))
            with entry.open("rb") as stream:
                hasher.update(stream.read(LARGE_FILE_SAMPLE_BYTES))
                hasher.update(b"\x00")
                stream.seek(-LARGE_FILE_SAMPLE_BYTES, os.SEEK_END)
                hasher.update(stream.read(LARGE_FILE_SAMPLE_BYTES))
            hasher.update(b"\x00")
            return
        hasher.update(b"F")
        hasher.update(executable)
        hasher.update(b"\x00")
        with entry.open("rb") as stream:
            while chunk := stream.read(65536):
                hasher.update(chunk)
        hasher.update(b"\x00")
    except OSError:
        hasher.update(b"E\x00")
