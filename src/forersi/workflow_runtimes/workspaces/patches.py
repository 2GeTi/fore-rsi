# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stateless workspace diff archival, provenance metadata parsing, and patch replay."""

from __future__ import annotations

import difflib
import os
import subprocess
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Literal, overload

from forersi.utils.paths import write_private_bytes
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    commit_workspace_snapshot_ref,
    node_snapshot_ref_name,
    read_snapshot_base_head,
    resolve_git_ref_commit,
    restore_snapshot_base_head,
)
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflow_runtimes.workspaces.provisioning import (
    acquire_git_worktree_lock,
    commit_dirty_git_checkout,
    inside_directory,
    is_git_commit_ancestor,
    is_git_working_tree_dirty,
    is_populated_checkout_directory,
    list_non_ignored_workspace_files,
    remove_provisioned_workspace,
    resolve_git_common_dir,
    resolve_git_head,
    run_git,
    safe_regular_checkout_file,
    same_directory,
)

__all__ = [
    "IGNORED_MANIFEST_SUFFIXES",
    "MAX_ARCHIVED_DIFF_BYTES",
    "SKIPPED_ARCHIVE_DIRS",
    "ArchivedPatchMetadata",
    "apply_archived_workspace_patch",
    "archive_retired_workspace",
    "can_apply_archived_workspace_patch",
    "extract_archived_patch_diff",
    "read_archived_patch_metadata",
    "run_archived_patch",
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


@dataclass(frozen=True, slots=True)
class ArchivedPatchMetadata:
    """Base provenance metadata parsed from comment headers in `workspace.patch`."""

    base_git_head: str | None = None
    base_parent_id: str | None = None
    git_snapshot_ref: str | None = None
    git_snapshot_commit: str | None = None
    git_parent_ref: str | None = None
    is_git_head_diff: bool = False
    is_clean_checkout: bool = False
    is_unpopulated_workspace: bool = False


# ------------------------------------------------------------------
# Read-only patch metadata, diff extraction, and applicability checks
# ------------------------------------------------------------------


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
    is_unpopulated_workspace = False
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
                elif stripped == "# unpopulated-workspace: true":
                    is_unpopulated_workspace = True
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
        is_unpopulated_workspace=(
            is_unpopulated_workspace and not saw_diff_block and not saw_truncation
        ),
    )


def extract_archived_patch_diff(patch_file: Path) -> bytes | None:
    """Extract untruncated diff bytes without universal-newline `\\r` stripping."""
    if not patch_file.is_file() or patch_file.is_symlink():
        return None
    try:
        raw = patch_file.read_bytes()
    except OSError:
        return None
    if (
        not raw
        or raw.startswith(b"# [truncated]")
        or b"\n# [truncated]" in raw
        or raw.rstrip().endswith(b"# [truncated]")
    ):
        return None
    if not raw.startswith(b"diff --git "):
        diff_start = raw.find(b"\ndiff --git ")
        if diff_start < 0:
            return None
        raw = raw[diff_start + 1 :]
    return raw if raw.endswith(b"\n") else raw + b"\n"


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
    try:
        proc = run_archived_patch(resolved, diff_body, check_only=True)
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode == 0:
        return True
    if not has_git or patch_metadata.base_parent_id is not None:
        return False
    return can_apply_patch_to_git_head(resolved, diff_body)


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
    git_common_dir: Path | None = None,
) -> str | None:
    """Archive workspace diffs (`refs/forersi/.../node-<id>` + incremental `git diff`, or unified diffs) into `patch_file`."""
    with suppress(OSError, subprocess.SubprocessError):
        if checkout.is_symlink() or not checkout.is_dir():
            return None
        checkout_root = checkout.resolve()
        has_git_marker = (checkout_root / ".git").exists()
        verified_common_dir = (
            git_common_dir.resolve()
            if (
                git_common_dir is not None
                and not git_common_dir.is_symlink()
                and git_common_dir.is_dir()
            )
            else None
        )
        verified_snapshot_sha = (
            resolve_git_ref_commit(verified_common_dir, snapshot_commit_sha)
            if (
                exploration_id is not None
                and snapshot_namespace is not None
                and snapshot_commit_sha is not None
                and verified_common_dir is not None
            )
            else None
        )
        has_verified_snapshot = verified_snapshot_sha is not None
        checkout_is_populated = is_populated_checkout_directory(checkout)
        if not checkout_is_populated and not has_verified_snapshot:
            base_prefix = f"# base-parent-id: {base_parent_id}\n" if base_parent_id else ""
            assemble_and_write_patch(
                checkout_root,
                patch_file,
                status_header=f"{base_prefix}# unpopulated-workspace: true\n",
                diff_blocks=(),
                untracked_rel_paths=(),
            )
            return None

        if (
            exploration_id is not None
            and snapshot_namespace is not None
            and (has_git_marker or has_verified_snapshot)
        ):
            common_dir = (
                verified_common_dir
                if has_verified_snapshot
                else resolve_git_common_dir(checkout_root)
            )
            is_durable_common = common_dir is not None and (
                exploration_id == BASELINE_ID
                or (
                    not same_directory(common_dir, checkout_root)
                    and not inside_directory(common_dir, checkout_root)
                )
            )
            if is_durable_common and common_dir is not None:
                ref_name = node_snapshot_ref_name(exploration_id, namespace=snapshot_namespace)
                committed_sha = (
                    verified_snapshot_sha
                    or snapshot_commit_sha
                    or commit_workspace_snapshot_ref(
                        checkout_root,
                        ref_name=ref_name,
                        parent_ref=parent_snapshot_ref,
                        message=f"ForeRSI node #{exploration_id} snapshot",
                    )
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
        diff_blocks: list[bytes] = []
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

        skipped_diff_entry = False
        if (not (checkout_root / ".git").exists() or use_parent_dir_diff) and (
            valid_base_checkout is not None
        ):
            status_header, dir_diffs, added_paths, skipped_diff_entry = (
                collect_directory_fallback_diff(
                    checkout_root,
                    valid_base_checkout=valid_base_checkout,
                    base_parent_id=base_parent_id,
                    checkout_is_populated=checkout_is_populated,
                    include_skipped=True,
                )
            )
            diff_blocks.extend(dir_diffs)
            untracked_rel_paths.extend(added_paths)
        elif not (checkout_root / ".git").exists():
            untracked_rel_paths.extend(
                list_non_ignored_workspace_files(
                    checkout_root,
                    skipped_dirs=SKIPPED_ARCHIVE_DIRS,
                    ignored_suffixes=IGNORED_MANIFEST_SUFFIXES,
                )
            )

        assemble_and_write_patch(
            checkout_root,
            patch_file,
            status_header=status_header,
            diff_blocks=diff_blocks,
            untracked_rel_paths=untracked_rel_paths,
            force_truncated=skipped_diff_entry,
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
    proc = run_archived_patch(resolved, diff_body)
    if (
        proc.returncode != 0
        and has_git
        and not patch_metadata.is_git_head_diff
        and patch_metadata.base_parent_id is None
    ):
        with suppress(OSError, subprocess.SubprocessError):
            reset_git_checkout_to_head(resolved)
            proc = run_archived_patch(resolved, diff_body)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise ValueError(f"Failed to reconstruct checkout from {patch_file}: {detail}")
    if commit_message:
        commit_dirty_git_checkout(resolved, commit_message)


def run_archived_patch(
    checkout: Path,
    diff_body: bytes,
    *,
    check_only: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    """Check or replay raw diff bytes, independent of the host's checkout newline defaults."""
    env = None
    if not (checkout / ".git").exists():
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(checkout.parent.resolve())}
    arguments = ["apply", "--whitespace=nowarn"]
    if check_only:
        arguments.append("--check")
    timeout = 15 if check_only else 30

    def apply(autocrlf: str) -> subprocess.CompletedProcess[bytes]:
        return run_git(
            checkout,
            [*arguments, "-"],
            git_flags=("-c", f"core.autocrlf={autocrlf}"),
            input_bytes=diff_body,
            env=env,
            timeout=timeout,
            binary=True,
        )

    result = apply("false")
    return result if result.returncode == 0 else apply("input")


# ------------------------------------------------------------------
# Diff generation, snapshot checkout, and byte-capped assembly helpers
# ------------------------------------------------------------------


def can_apply_patch_to_git_head(repo_checkout: Path, diff_body: bytes) -> bool:
    """Return True if `diff_body` applies cleanly onto a temporary detached worktree at `HEAD`."""
    common_dir = resolve_git_common_dir(repo_checkout)
    if common_dir is None:
        return False
    temp_worktree = Path(tempfile.mkdtemp(prefix="forersi-patch-check-"))
    try:
        with acquire_git_worktree_lock(common_dir):
            add_proc = run_git(
                repo_checkout,
                ["worktree", "add", "--detach", "--force", str(temp_worktree), "HEAD"],
                timeout=15,
            )
        if add_proc.returncode != 0:
            return False
        check_proc = run_archived_patch(temp_worktree, diff_body, check_only=True)
        return check_proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        remove_provisioned_workspace(temp_worktree, repo_checkout)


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
    if diff_base_commit is None:
        base_head = read_snapshot_base_head(common_dir, snapshot_sha)
        if base_head is not None:
            diff_base_commit = resolve_git_ref_commit(common_dir, base_head)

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

    diff_blocks: list[bytes] = []
    if diff_base_commit is not None:
        name_status_proc = run_git(
            common_dir,
            ["diff", "--name-status", diff_base_commit, snapshot_sha],
            git_flags=("-c", "core.quotepath=false"),
            timeout=15,
        )
        diff_proc = run_git(
            common_dir,
            ["diff", "--no-ext-diff", diff_base_commit, snapshot_sha],
            git_flags=("-c", "core.quotepath=false", "-c", "core.autocrlf=false"),
            timeout=30,
            binary=True,
        )
        name_status_text = name_status_proc.stdout.strip()
        if name_status_text:
            header_lines.append(f"# git diff --name-status\n{name_status_text}")
        elif diff_proc.returncode == 0 and not diff_proc.stdout.strip():
            header_lines.append("# clean-checkout: true")
        if diff_proc.returncode == 0 and diff_proc.stdout:
            diff_blocks = [
                block
                for block in split_git_diff_blocks(diff_proc.stdout)
                if not is_binary_git_diff_block(block)
            ]

    assemble_and_write_patch(
        checkout_root,
        patch_file,
        status_header="\n".join(header_lines) + "\n",
        diff_blocks=diff_blocks,
        untracked_rel_paths=(),
    )


def collect_git_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path | None,
    base_parent_id: str | None,
    checkout_is_populated: bool,
) -> tuple[str, list[bytes], list[str], bool]:
    """Collect unified diffs and untracked paths for a Git checkout without snapshot refs."""
    status_header = ""
    diff_blocks: list[bytes] = []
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
        untracked_rel_paths.extend(
            list_non_ignored_workspace_files(
                checkout_root,
                skipped_dirs=SKIPPED_ARCHIVE_DIRS,
                ignored_suffixes=IGNORED_MANIFEST_SUFFIXES,
            )
        )
        return status_header, diff_blocks, untracked_rel_paths, use_parent_dir_diff
    if use_parent_dir_diff:
        return status_header, diff_blocks, untracked_rel_paths, True

    diff_target = diff_base_head or "HEAD"
    status_proc = run_git(
        checkout_root,
        ["status", "--short", "--untracked-files=all"],
        git_flags=("-c", "core.quotepath=false"),
        timeout=10,
    )
    diff_proc = run_git(
        checkout_root,
        ["diff", diff_target, "--no-ext-diff"],
        git_flags=("-c", "core.quotepath=false", "-c", "core.autocrlf=false"),
        timeout=10,
        binary=True,
    )
    ls_proc = run_git(
        checkout_root,
        ["ls-files", "--others", "--exclude-standard", "-z"],
        timeout=10,
        binary=True,
    )
    if diff_proc.stdout:
        diff_blocks.extend(split_git_diff_blocks(diff_proc.stdout))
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
    diff_proc: subprocess.CompletedProcess[bytes],
    ls_proc: subprocess.CompletedProcess[bytes],
    has_changes: bool,
) -> str:
    """Format provenance and status comment lines for a non-snapshot Git `workspace.patch`."""
    committed_status = ""
    if diff_base_head is not None and current_head is not None and diff_base_head != current_head:
        name_status_proc = run_git(
            checkout_root,
            ["diff", "--name-status", diff_base_head],
            git_flags=("-c", "core.quotepath=false"),
            timeout=10,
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


@overload
def collect_directory_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path,
    base_parent_id: str | None,
    checkout_is_populated: bool,
    include_skipped: Literal[False] = False,
) -> tuple[str, list[bytes], list[str]]: ...


@overload
def collect_directory_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path,
    base_parent_id: str | None,
    checkout_is_populated: bool,
    include_skipped: Literal[True],
) -> tuple[str, list[bytes], list[str], bool]: ...


def collect_directory_fallback_diff(
    checkout_root: Path,
    *,
    valid_base_checkout: Path,
    base_parent_id: str | None,
    checkout_is_populated: bool,
    include_skipped: bool = False,
) -> tuple[str, list[bytes], list[str]] | tuple[str, list[bytes], list[str], bool]:
    """Collect directory-to-directory unified diffs for non-Git or cross-repo checkouts."""
    base_prefix = f"# base-parent-id: {base_parent_id}\n" if base_parent_id else ""
    if not checkout_is_populated:
        header = f"{base_prefix}# unpopulated-workspace: true\n"
        return (header, [], [], False) if include_skipped else (header, [], [])
    current_files = set(
        list_non_ignored_workspace_files(
            checkout_root,
            skipped_dirs=SKIPPED_ARCHIVE_DIRS,
            ignored_suffixes=IGNORED_MANIFEST_SUFFIXES,
        )
    )
    if not current_files:
        header = f"{base_prefix}# unpopulated-workspace: true\n"
        return (header, [], [], False) if include_skipped else (header, [], [])
    base_files = set(
        list_non_ignored_workspace_files(
            valid_base_checkout,
            skipped_dirs=SKIPPED_ARCHIVE_DIRS,
            ignored_suffixes=IGNORED_MANIFEST_SUFFIXES,
        )
    )
    status_lines: list[str] = []
    parent_diffs: list[bytes] = []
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
            status_lines.append(f"D  {rel_str}")
            parent_diffs.append(format_workspace_file_diff(rel_str, old_entry, None))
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
            if old_entry == new_entry:
                continue
            status_lines.append(f"M  {rel_str}")
            parent_diffs.append(format_workspace_file_diff(rel_str, old_entry, new_entry))

    status_header = ""
    if status_lines:
        status_header = (
            f"{base_prefix}# workspace diff vs parent\n" + "\n".join(status_lines) + "\n"
        )
    elif checkout_is_populated and not skipped_diff_entry and not parent_diffs and not added_paths:
        status_header = f"{base_prefix}# clean-checkout: true\n"
    if include_skipped:
        return status_header, parent_diffs, added_paths, skipped_diff_entry
    return status_header, parent_diffs, added_paths


def assemble_and_write_patch(
    checkout_root: Path,
    patch_file: Path,
    *,
    status_header: str,
    diff_blocks: Sequence[bytes],
    untracked_rel_paths: Sequence[str],
    force_truncated: bool = False,
) -> None:
    """Enforce the 512 KiB archive byte cap across tracked/untracked diffs and write `patch_file`."""
    truncation_marker = b"\n# [truncated]\n"
    header = status_header.encode("utf-8")
    reserved_bytes = (1 if header else 0) + len(truncation_marker)
    truncated_early = bool(force_truncated)
    kept_blocks: list[bytes] = []
    budget_bytes = len(header)

    for file_patch in diff_blocks:
        if budget_bytes + len(file_patch) + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
            truncated_early = True
            continue
        kept_blocks.append(file_patch)
        budget_bytes += len(file_patch)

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
            truncated_early = True
            continue
        entry_data = read_utf8_archive_file(checkout_root, rel_str)
        if entry_data is None:
            truncated_early = True
            continue
        patch_entry = format_workspace_file_diff(rel_str, None, entry_data)
        if budget_bytes + len(patch_entry) + reserved_bytes > MAX_ARCHIVED_DIFF_BYTES:
            truncated_early = True
            continue
        kept_blocks.append(patch_entry)
        budget_bytes += len(patch_entry)

    if not header and not kept_blocks:
        if truncated_early:
            write_private_bytes(patch_file, b"# [truncated]\n")
        return
    separator = b"\n" if header and kept_blocks else b""
    combined = header + separator + b"".join(kept_blocks)
    if len(combined) > MAX_ARCHIVED_DIFF_BYTES:
        limit = MAX_ARCHIVED_DIFF_BYTES - len(truncation_marker)
        combined = combined[:limit].decode("utf-8", errors="ignore").encode("utf-8")
        truncated_early = True
    if truncated_early:
        combined = combined.rstrip(b"\n") + truncation_marker
    write_private_bytes(patch_file, combined)


def checkout_git_snapshot_in_place(checkout: Path, commit_or_ref: str) -> bool:
    """Detach `checkout` onto `commit_or_ref` and restore its `Forersi-Base-Head` when present."""
    resolved_sha = resolve_git_ref_commit(checkout, commit_or_ref)
    if resolved_sha is None:
        return False
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(
            checkout,
            ["checkout", "--detach", "--force", "-q", resolved_sha],
            timeout=30,
        )
        if proc.returncode != 0:
            return False
        run_git(checkout, ["clean", "-fd"], timeout=15)
        restore_snapshot_base_head(checkout, resolved_sha)
        return True
    return False


def reset_git_checkout_to_head(checkout: Path) -> None:
    """Reset tracked edits and remove untracked files on a freshly cloned Git `checkout`."""
    run_git(checkout, ["checkout", "--", "."], timeout=15)
    run_git(checkout, ["clean", "-fd"], timeout=15)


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


def is_binary_git_diff_block(file_patch: bytes) -> bool:
    """Return True when a per-file `git diff` block is a non-applicable binary placeholder."""
    return any(
        line.startswith((b"Binary files ", b"GIT binary patch")) for line in file_patch.splitlines()
    )


def split_git_diff_blocks(tracked_diff: bytes) -> list[bytes]:
    """Split `git diff` output into complete per-file unified diff blocks."""
    if not tracked_diff:
        return []
    blocks: list[bytes] = []
    start = 0
    marker = b"\ndiff --git "
    while (pos := tracked_diff.find(marker, start)) != -1:
        blocks.append(tracked_diff[start : pos + 1])
        start = pos + 1
    tail = tracked_diff[start:]
    blocks.append(tail if tail.endswith(b"\n") else tail + b"\n")
    return blocks


def format_workspace_file_diff(
    rel_posix: str,
    before: tuple[str, bool] | None,
    after: tuple[str, bool] | None,
) -> bytes:
    """Format an added, deleted, or modified UTF-8 file diff, preserving exact line endings and mode."""
    a_path = format_git_patch_path("a", rel_posix)
    b_path = format_git_patch_path("b", rel_posix)
    header = f"diff --git {a_path} {b_path}\n"
    old_text, old_executable = before or ("", False)
    new_text, new_executable = after or ("", False)
    old_mode = "100755" if old_executable else "100644"
    new_mode = "100755" if new_executable else "100644"
    if before is None:
        header += f"new file mode {new_mode}\n"
        a_path = "/dev/null"
    elif after is None:
        header += f"deleted file mode {old_mode}\n"
        b_path = "/dev/null"
    elif old_mode != new_mode:
        header += f"old mode {old_mode}\nnew mode {new_mode}\n"

    # Split strictly on LF so `\r` stays in the file payload for CRLF lines.
    hunks = difflib.unified_diff(
        StringIO(old_text, newline="\n").readlines(),
        StringIO(new_text, newline="\n").readlines(),
        fromfile=a_path,
        tofile=b_path,
    )
    body = "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n" for line in hunks
    )
    return (header + body).encode("utf-8")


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
