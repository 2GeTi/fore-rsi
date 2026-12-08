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


def frontier_leader_exploration_ids(pool: ExplorationPool) -> set[str]:
    """Return non-baseline `exploration_id`s currently holding `best_source` on any catalog metric."""
    leaders: set[str] = set()
    for row in pool.comparison_catalog():
        best_source = row.get("best_source")
        if isinstance(best_source, str):
            norm = best_source.strip().lstrip("#")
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
        if item.status in ("retired", "rejected") or not item.parent_exploration_ids:
            continue
        if not item.code_workspace_path:
            protected_ids.update(item.parent_exploration_ids)
            continue
        cand_dir = Path(item.code_workspace_path)
        if not cand_dir.is_dir() or not any(cand_dir.iterdir()):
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
    max_chars: int = 12_000,
) -> str | None:
    """Return a bounded change-index snapshot (`git status`, `git diff HEAD`, and untracked UTF-8 files).

    Called by `CheckerAgent.review_publications` and `ExplorerAgent.conclude_exploration` as an
    initial change map; reviewers still open full modified/new files and untouched caller/callee
    modules on disk to verify whole-module structure and cross-boundary invariants.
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
    if not (checkout_root / ".git").exists():
        return None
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
            timeout=5,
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
            timeout=5,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    status_text = status_proc.stdout.strip()
    stat_text = stat_proc.stdout.strip()
    diff_parts: list[str] = [diff_proc.stdout.strip()] if diff_proc.stdout.strip() else []

    if ls_proc.returncode == 0 and ls_proc.stdout:
        untracked_budget = max_chars * 4
        used_untracked = 0
        for raw_entry in ls_proc.stdout.split(b"\x00"):
            if not raw_entry or used_untracked >= untracked_budget:
                continue
            try:
                rel_str = raw_entry.decode("utf-8")
            except UnicodeDecodeError:
                continue
            parts = rel_str.split("/")
            if (
                not rel_str
                or any(part in ("", ".", "..") or part in SKIPPED_ARCHIVE_DIRS for part in parts)
                or rel_str.endswith((".pyc", ".pyo", ".so", ".o", ".a"))
            ):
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
                if st.st_size > untracked_budget:
                    diff_parts.append(
                        f"diff --git a/{rel_str} b/{rel_str}\n"
                        f"# [new untracked file ({st.st_size} bytes); read `{cur}` directly]"
                    )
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
            entry_patch = format_untracked_file_diff(rel_str, text, executable=executable).strip()
            diff_parts.append(entry_patch)
            used_untracked += len(entry_patch)

    diff_text = "\n\n".join(part for part in diff_parts if part)
    if not status_text and not diff_text:
        return f"(clean working tree vs HEAD — inspect `{checkout_root}` and `git log -n 3` if local commits exist)"

    sections: list[str] = []
    if status_text:
        sections.append(f"# git status --short\n{status_text}")
    if stat_text:
        sections.append(f"# git diff HEAD --stat\n{stat_text}")
    header = "\n\n".join(sections)
    if not diff_text:
        return header[:max_chars]
    remaining = max_chars - len(header) - 32
    if remaining <= 400:
        return f"{header}\n\n# [diff omitted for size; inspect `{checkout_root}` directly]"
    if len(diff_text) <= remaining:
        return f"{header}\n\n{diff_text}" if header else diff_text
    return (
        f"{header}\n\n{diff_text[:remaining].rstrip()}\n"
        f"... [diff truncated at {max_chars} chars; inspect `{checkout_root}` on demand]"
    )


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
