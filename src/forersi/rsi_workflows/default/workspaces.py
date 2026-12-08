# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Candidate checkout ownership guards, diff archival, and retired workspace reclamation."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Collection
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.workspace_provisioning import prune_git_worktrees

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import SharedCache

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


def frontier_leader_exploration_ids(
    pool: ExplorationPool,
    *,
    include_reference: bool = True,
) -> set[str]:
    """Return non-baseline `exploration_id`s holding unbeaten `best_source` (or baseline-key `best_reference_source`) records."""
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
    """Archive diffs (`workspace.patch`) and delete unreferenced `retired` workspaces.

    Called by `ExplorationSubflow.collect_finished_work` and `DefaultWorkflow.finalize_progress`
    so `<session>/workspaces/` holds only `#0`, `mature` checkouts, active branches, current
    metric-leading (`best_source`) checkouts, and `retired` parents awaiting an immediate
    `continue_exploration` handoff.
    """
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


def read_bounded_markdown(path: Path | None, *, max_chars: int = 8_000) -> str | None:
    """Read a regular UTF-8 file up to `max_chars`, preserving head and tail when truncated.

    Called by `CheckerAgent` and `ExplorerAgent` to inline compact `record.md`,
    `experiment_report.md`, and `frontier_brief.md` snapshots directly into turn prompts so
    zero-context reviewers and concluding Explorers avoid redundant file-read tool round-trips.
    """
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
            approx_omitted = max(1, file_size - len(head_txt.encode("utf-8")) - len(tail_txt.encode("utf-8")))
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


def archive_retired_workspace(checkout: Path, patch_file: Path) -> None:
    """Archive tracked diffs and untracked UTF-8 source files from `checkout` into `patch_file`.

    Called by `reclaim_retired_workspaces` right before `shutil.rmtree` deletes an unreferenced
    `retired` checkout so standalone kernels, helper scripts, and edits remain recoverable.

    Archive flow:
        `checkout/.git` exists --> `git status --short -uall` + `git diff HEAD`
                                   + `git ls-files --others --exclude-standard -z`
        plain helper directory --> walk non-symlink files (skipping cache/build dirs)
            --> format UTF-8 new-file unified diffs within `MAX_ARCHIVED_DIFF_BYTES`
            --> write `patch_file` (truncating cleanly if total exceeds `MAX_ARCHIVED_DIFF_BYTES`)
    """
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
