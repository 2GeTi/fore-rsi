# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Candidate checkout ownership guards, diff archival, and retired workspace reclamation."""

from __future__ import annotations

import os
import subprocess
from contextlib import suppress
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workspace_provisioning import (
    SKIPPED_ARCHIVE_DIRS,
    archive_retired_workspace,
    frontier_leader_exploration_ids,
    inside_directory,
    read_bounded_markdown,
    reclaim_retired_workspaces,
    same_directory,
)

__all__ = [
    "archive_retired_workspace",
    "check_workspace_claim",
    "frontier_leader_exploration_ids",
    "inside_directory",
    "read_bounded_markdown",
    "reclaim_retired_workspaces",
    "release_empty_checkout",
    "require_populated_checkout",
    "same_directory",
    "summarize_workspace_diff",
]


def check_workspace_claim(
    checkout: Path,
    existing_items: list[ExplorationItem],
    required_parent_id: str | None,
    workspaces_directory: Path,
) -> None:
    """Verify `checkout` is either an unused path under `workspaces_directory` or a valid retired-parent handoff.

    Called by `submit_exploration_item` for every non-baseline proposal with an explicit path.

    Ownership rules:
        `checkout` overlaps another item's parent/child path --> reject (`ToolError`)
        `checkout` matches an existing item's path:
            +-- single leaf owner is `required_parent_id` with `status == "retired"` --> allow handoff
            +-- otherwise (mature baseline, active peer, or already handed off)      --> reject
        `checkout` is unclaimed:
            +-- empty/non-existent path inside `<session>/workspaces/` --> allow new checkout
            +-- outside `workspaces_directory` or already non-empty    --> reject
    """
    existing = next(path for path in (checkout, *checkout.parents) if path.exists())
    if not existing.is_dir():
        raise ToolError(f"Cannot create a checkout at {checkout}: {existing} is not a directory.")
    if same_directory(checkout, workspaces_directory) or inside_directory(
        workspaces_directory, checkout
    ):
        raise ToolError(
            "Choose a checkout for this item, not the shared workspaces directory or its parent."
        )
    managed = inside_directory(checkout, workspaces_directory)
    checkout_history = []
    for item in existing_items:
        if not item.code_workspace_path:
            continue
        occupied = Path(item.code_workspace_path).resolve()
        if same_directory(occupied, checkout):
            checkout_history.append(item)
        elif inside_directory(checkout, occupied) or inside_directory(occupied, checkout):
            # Permit `<session>/workspaces/<candidate>` when session outputs live inside baseline `#0`'s repo.
            if (
                not item.parent_exploration_ids
                and managed
                and inside_directory(workspaces_directory, occupied)
            ):
                continue
            raise ToolError(f"The checkout overlaps item {item.exploration_id} at {occupied}.")
    if checkout_history:
        # Invariant: Ancestors retain their historical `code_workspace_path`; only the unique leaf
        # of that path's lineage may transfer ownership, and only when retired for continuation.
        predecessors = {
            parent_id for item in checkout_history for parent_id in item.parent_exploration_ids
        }
        owners = [item for item in checkout_history if item.exploration_id not in predecessors]
        if (
            len(owners) != 1
            or owners[0].exploration_id != required_parent_id
            or owners[0].status != "retired"
        ):
            raise ToolError(
                f"Only a continuation of the current retired owner can reuse {checkout}. Choose an independent checkout."
            )
        if not checkout.is_dir():
            raise ToolError(f"Prepare the workspace directory {checkout} before submitting.")
    elif not managed:
        raise ToolError(
            f"Choose a new checkout under {workspaces_directory} or reuse the continuation parent's checkout."
        )
    elif checkout.is_dir() and any(checkout.iterdir()):
        raise ToolError("Choose an unused directory for the new checkout.")


def require_populated_checkout(checkout: Path) -> None:
    """Raise `ToolError` unless `checkout` is a directory containing at least one entry besides `.git`."""
    if not checkout.is_dir() or not any(path.name != ".git" for path in checkout.iterdir()):
        raise ToolError(f"Prepare the source files in {checkout} before submitting.")


def release_empty_checkout(checkout_path: str | None, workspaces_directory: Path) -> None:
    """Remove an empty directory under `workspaces_directory` when a proposal rolls back before implementation.

    Called by `submit_exploration_item` and `ExplorationSubflow.retire_pending_direction`; never
    follows symlinks or deletes files.
    """
    if not checkout_path:
        return
    checkout = Path(checkout_path)
    with suppress(OSError):
        if checkout.is_symlink():
            return
        if inside_directory(checkout.resolve(), workspaces_directory.resolve()):
            checkout.rmdir()


def summarize_workspace_diff(
    checkout_path: str | Path | None,
    *,
    parent_checkout_path: str | Path | None = None,
    max_chars: int = 4_000,
) -> str | None:
    """Return a parent-aware workspace change manifest without inlining truncated diff hunks.

    Called by `CheckerAgent.review_publications` and cold-fallback `ExplorerAgent.conclude_exploration`
    so reviewers see exact modified/added/deleted file paths (relative to the primary parent checkout
    when available on disk, plus cumulative `git diff HEAD --stat`) and open complete owning modules
    and untouched upstream/downstream callers directly instead of anchoring on 3-line diff snippets.
    """
    if not checkout_path or max_chars <= 0:
        return None
    try:
        checkout = Path(checkout_path)
        if checkout.is_symlink() or not checkout.is_dir():
            return None
        checkout_root = checkout.resolve()
    except OSError:
        return None

    parent_root: Path | None = None
    if parent_checkout_path:
        with suppress(OSError):
            parent_cand = Path(parent_checkout_path)
            if not parent_cand.is_symlink() and parent_cand.is_dir():
                resolved_parent = parent_cand.resolve()
                if resolved_parent != checkout_root:
                    parent_root = resolved_parent

    sections: list[str] = []
    has_git = (checkout_root / ".git").exists()

    if has_git:
        try:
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
                timeout=5,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            stat_proc = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "-C",
                    str(checkout_root),
                    "diff",
                    "HEAD",
                    "--stat",
                    "--no-ext-diff",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        except (OSError, subprocess.SubprocessError):
            return None

        status_text = status_proc.stdout.strip()
        stat_text = stat_proc.stdout.strip()

        if parent_root is not None and (parent_root / ".git").exists():
            parent_delta = compare_git_worktree_to_parent(checkout_root, parent_root)
            if parent_delta:
                sections.append(parent_delta)
        elif status_text:
            annotated = annotate_git_short_status(checkout_root, status_text)
            sections.append(f"# Changed files in `{checkout_root}`\n{annotated}")

        if stat_text:
            heading = (
                "# Cumulative git diff HEAD --stat"
                if parent_root is not None
                else "# git diff HEAD --stat"
            )
            sections.append(f"{heading}\n{stat_text}")

        if not sections:
            return (
                f"(clean working tree vs HEAD — inspect `{checkout_root}` and `git log -n 3` "
                "if local commits exist)"
            )
    else:
        plain_manifest = summarize_plain_directory_changes(checkout_root, parent_root)
        if not plain_manifest:
            return None
        sections.append(plain_manifest)

    footer = (
        f"# Read complete modified/new files and untouched callers/callees in `{checkout_root}` "
        "directly (never review from partial diffs alone)."
    )
    body = "\n\n".join([*sections, footer])
    if len(body) <= max_chars:
        return body
    trimmed_limit = max(120, max_chars - len(footer) - 48)
    return f"{body[:trimmed_limit].rstrip()}\n... [manifest truncated]\n\n{footer}"


def git_dirty_relative_paths(checkout_root: Path) -> tuple[str | None, set[str]]:
    """Return `(head_sha, dirty_or_untracked_relative_paths)` for `checkout_root`."""
    head_sha: str | None = None
    paths: set[str] = set()
    try:
        head_proc = subprocess.run(
            ["git", "-C", str(checkout_root), "rev-parse", "HEAD"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if head_proc.returncode == 0:
            head_sha = head_proc.stdout.strip() or None
        porcelain = subprocess.run(
            [
                "git",
                "-C",
                str(checkout_root),
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return head_sha, paths
    tokens = porcelain.stdout.split(b"\x00")
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2].decode("ascii", errors="replace")
        rel = entry[3:].decode("utf-8", errors="replace")
        if not is_ignored_manifest_rel_path(rel):
            paths.add(rel)
        if ("R" in xy or "C" in xy) and idx < len(tokens):
            orig = tokens[idx].decode("utf-8", errors="replace")
            idx += 1
            if not is_ignored_manifest_rel_path(orig):
                paths.add(orig)
    return head_sha, paths


def compare_git_worktree_to_parent(checkout_root: Path, parent_root: Path) -> str | None:
    """Format file-level `A`/`M`/`D` changes in `checkout_root` relative to `parent_root`."""
    cand_head, cand_dirty = git_dirty_relative_paths(checkout_root)
    parent_head, parent_dirty = git_dirty_relative_paths(parent_root)
    candidate_paths = set(cand_dirty) | set(parent_dirty)
    if cand_head and parent_head and cand_head != parent_head:
        with suppress(OSError, subprocess.SubprocessError):
            commit_diff = subprocess.run(
                [
                    "git",
                    "-c",
                    "core.quotepath=false",
                    "-C",
                    str(checkout_root),
                    "diff",
                    "--name-only",
                    parent_head,
                    cand_head,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            for line in commit_diff.stdout.splitlines():
                clean_rel = line.strip()
                if clean_rel and not is_ignored_manifest_rel_path(clean_rel):
                    candidate_paths.add(clean_rel)
    if not candidate_paths:
        return None
    changed_lines, inherited = diff_relative_file_sets(
        checkout_root, parent_root, sorted(candidate_paths), inherited_candidates=cand_dirty
    )
    out = [f"# Changes vs primary parent checkout (`{parent_root}`)"]
    if changed_lines:
        out.extend(changed_lines)
    else:
        out.append("(no file differences vs primary parent checkout)")
    if inherited:
        preview = ", ".join(inherited[:6])
        if len(inherited) > 6:
            preview += f", +{len(inherited) - 6} more"
        out.append(f"({len(inherited)} dirty file(s) inherited unchanged from parent: {preview})")
    return "\n".join(out)


def annotate_git_short_status(checkout_root: Path, status_text: str) -> str:
    """Append line/byte counts to `git status --short` rows so reviewers gauge file scope."""
    lines: list[str] = []
    for raw_line in status_text.splitlines():
        if len(raw_line) < 4:
            lines.append(raw_line)
            continue
        rel = raw_line[3:].strip()
        if " -> " in rel:
            rel = rel.rsplit(" -> ", 1)[-1].strip()
        rel = rel.strip('"')
        if is_ignored_manifest_rel_path(rel):
            continue
        size_tag = describe_manifest_file(resolve_manifest_file(checkout_root, rel))
        lines.append(f"{raw_line} ({size_tag})" if size_tag else raw_line)
    return "\n".join(lines) if lines else status_text


def summarize_plain_directory_changes(checkout_root: Path, parent_root: Path | None) -> str | None:
    """Summarize source files or parent-relative `A`/`M`/`D` changes in a non-Git CoW directory."""
    cand_files = walk_manifest_relative_paths(checkout_root)
    if parent_root is not None:
        parent_files = walk_manifest_relative_paths(parent_root)
        union_paths = sorted(cand_files | parent_files)
        if not union_paths:
            return None
        changed_lines, _ = diff_relative_file_sets(
            checkout_root, parent_root, union_paths, inherited_candidates=set()
        )
        out = [f"# Changes vs primary parent checkout (`{parent_root}`)"]
        out.extend(changed_lines or ["(no file differences vs primary parent checkout)"])
        return "\n".join(out)
    if not cand_files:
        return None
    out = [f"# Workspace files (`{checkout_root}`)"]
    for rel in sorted(cand_files)[:40]:
        tag = describe_manifest_file(resolve_manifest_file(checkout_root, rel))
        out.append(f"  {rel} ({tag})" if tag else f"  {rel}")
    if len(cand_files) > 40:
        out.append(f"  ... (+{len(cand_files) - 40} more files)")
    return "\n".join(out)


def diff_relative_file_sets(
    checkout_root: Path,
    parent_root: Path,
    rel_paths: list[str],
    *,
    inherited_candidates: set[str],
) -> tuple[list[str], list[str]]:
    """Compare `rel_paths` between `checkout_root` and `parent_root`, returning `(changed, inherited)`."""
    changed: list[str] = []
    inherited: list[str] = []
    for rel in rel_paths:
        cand_file = resolve_manifest_file(checkout_root, rel)
        parent_file = resolve_manifest_file(parent_root, rel)
        if cand_file is not None and parent_file is None:
            tag = describe_manifest_file(cand_file)
            changed.append(f"A {rel} ({tag})" if tag else f"A {rel}")
        elif cand_file is None and parent_file is not None:
            changed.append(f"D {rel}")
        elif cand_file is not None and parent_file is not None:
            if files_equal_fast(cand_file, parent_file):
                if rel in inherited_candidates:
                    inherited.append(rel)
            else:
                tag = describe_manifest_file(cand_file)
                changed.append(f"M {rel} ({tag})" if tag else f"M {rel}")
    return changed, inherited


def walk_manifest_relative_paths(root: Path, *, max_files: int = 2_000) -> set[str]:
    """Collect up to `max_files` non-ignored regular relative paths inside `root`."""
    collected: set[str] = set()
    with suppress(OSError):
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            cur_dir = Path(dirpath)
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIPPED_ARCHIVE_DIRS and not (cur_dir / d).is_symlink()
            )
            for fname in sorted(filenames):
                if len(collected) >= max_files:
                    return collected
                fpath = cur_dir / fname
                if fpath.is_symlink():
                    continue
                rel = fpath.relative_to(root).as_posix()
                if not is_ignored_manifest_rel_path(rel):
                    collected.add(rel)
    return collected


def is_ignored_manifest_rel_path(rel_str: str) -> bool:
    """Return True if `rel_str` is empty, unsafe, cached/compiled artifact noise, or inside `.git`."""
    if not rel_str or rel_str.endswith((".pyc", ".pyo", ".so", ".o", ".a")):
        return True
    parts = rel_str.split("/")
    return any(part in ("", ".", "..") or part in SKIPPED_ARCHIVE_DIRS for part in parts)


def resolve_manifest_file(root: Path, rel_str: str) -> Path | None:
    """Resolve `root / rel_str` when every hop is symlink-free and ends at a regular file."""
    cur = root
    for part in rel_str.split("/"):
        if part in ("", ".", ".."):
            return None
        cur = cur / part
        if cur.is_symlink():
            return None
    return cur if cur.is_file() else None


def describe_manifest_file(file_path: Path | None) -> str | None:
    """Return a compact `<N> lines` or `<bytes> bytes` descriptor for `file_path`."""
    if file_path is None:
        return None
    try:
        size = file_path.stat().st_size
        if size > 512 * 1024:
            return f"{size} bytes"
        raw = file_path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return f"{len(raw)} bytes"
    line_count = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
    return f"{line_count} lines"


def files_equal_fast(left: Path, right: Path) -> bool:
    """Return True when `left` and `right` have identical byte length and contents."""
    try:
        st_l = left.stat()
        st_r = right.stat()
        if st_l.st_size != st_r.st_size:
            return False
        if st_l.st_size > 8 * 1024 * 1024:
            return st_l.st_mtime_ns == st_r.st_mtime_ns
        return left.read_bytes() == right.read_bytes()
    except OSError:
        return False
