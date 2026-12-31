# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Physical parent-baseline workspace diff and candidate coordinate builders.

Computes exact per-file `+added/-deleted` line deltas and post-edit `Lstart-Lend` coordinates for
candidate workspaces across clean Git parent commits, dirty-overlay or non-Git workspace trees,
and archived `workspace.patch` snapshots without `HEAD`-vs-`HEAD` blind spots.
"""

from __future__ import annotations

import difflib
import re
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, cast

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool.git_lineage import resolve_node_snapshot_ref
from forersi.workflow_runtimes.workspaces.provisioning import (
    FINGERPRINT_IGNORED_SUFFIXES,
    FINGERPRINT_SKIPPED_DIRS,
    is_git_working_tree_dirty,
    is_populated_checkout_directory,
    list_non_ignored_workspace_files,
    resolve_git_head,
    run_git,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

MAX_DIFFABLE_TEXT_BYTES = 2 * 1024 * 1024
WORKSPACE_PATCH_FILENAME = "workspace.patch"
_UNSET_PARENT = object()
_SETTLED_CACHE_MAXSIZE = 512
_SETTLED_CACHE_LOCK = threading.Lock()
_SETTLED_DIFF_CACHE: OrderedDict[tuple[object, ...], object] = OrderedDict()
_UNIFIED_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_MAX_COORDINATE_FILES = 24
_MAX_SPANS_PER_FILE = 8
_MAX_ARTIFACT_INVENTORY_ENTRIES = 24

__all__ = [
    "WORKSPACE_PATCH_FILENAME",
    "collect_candidate_diff_coordinates",
    "collect_git_ref_file_deltas",
    "collect_workspace_numstat_lines",
    "collect_workspace_tree_file_deltas",
    "resolve_clean_parent_git_commit",
    "summarize_artifacts_inventory",
]


def collect_workspace_file_deltas(
    workspace_path: Path | None,
    *,
    baseline_workspace_path: Path | None = None,
    baseline_fingerprint: str | None = None,
    archived_patch_path: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return exact `(relative_path, added_lines, deleted_lines)` file deltas against the physical parent baseline."""
    if workspace_path is None or not workspace_path.is_dir():
        if archived_patch_path is not None and archived_patch_path.is_file():
            return parse_archived_patch_file_deltas(archived_patch_path) or ()
        return ()
    if not is_populated_checkout_directory(workspace_path):
        return ()

    has_git_checkout = (workspace_path / ".git").exists()
    clean_parent_commit = resolve_clean_parent_git_commit(
        workspace_path,
        baseline_workspace_path=baseline_workspace_path,
        baseline_fingerprint=baseline_fingerprint,
    )
    if clean_parent_commit is not None:
        git_deltas = collect_git_ref_file_deltas(workspace_path, diff_ref=clean_parent_commit)
        if git_deltas is not None:
            tracked, untracked = git_deltas
            return (*tracked, *untracked)

    if (
        baseline_workspace_path is not None
        and baseline_workspace_path.is_dir()
        and baseline_workspace_path.resolve() != workspace_path.resolve()
    ):
        modified, deleted_files, created = collect_workspace_tree_file_deltas(
            baseline_workspace_path,
            workspace_path,
        )
        return (
            *modified,
            *((rel, 0, del_lines) for rel, del_lines in deleted_files),
            *((rel, add_lines, 0) for rel, add_lines in created),
        )

    if archived_patch_path is not None and archived_patch_path.is_file():
        return parse_archived_patch_file_deltas(archived_patch_path) or ()

    if has_git_checkout and resolve_git_head(workspace_path) is not None:
        git_deltas = collect_git_ref_file_deltas(workspace_path, diff_ref="HEAD")
        if git_deltas is not None:
            tracked, untracked = git_deltas
            return (*tracked, *untracked)

    return ()


def collect_workspace_numstat_lines(
    workspace_path: Path,
    *,
    max_files: int = 16,
    baseline_workspace_path: Path | None = None,
    baseline_fingerprint: str | None = None,
    archived_patch_path: Path | None = None,
    baseline_label: str = "HEAD",
) -> list[str]:
    """Render per-file `+added/-deleted` workspace diff lines against the physical parent baseline.

    Selects the single physically authoritative baseline for `workspace_path`:
      1. When `workspace_path` has been reclaimed, parses `archived_patch_path` (`workspace.patch`).
      2. When `workspace_path` is a Git checkout and its parent settled at a clean Git commit
         (`baseline_fingerprint == 'git:<sha>'` without dirty `'+'`, or clean `baseline_workspace_path`
         HEAD reachable in the shared object store), runs `git diff --numstat <sha>` (covering both
         candidate commits and uncommitted working-tree edits) plus untracked file line counts.
      3. When either workspace is non-Git (such as `rsi-default` workflow drafts) or the parent
         carried uncommitted/untracked overlay files, computes an exact non-ignored workspace tree
         diff against `baseline_workspace_path`.
      4. On `#0` (no parent baseline), summarizes uncommitted `git diff --numstat HEAD` + untracked
         files for Git checkouts or total non-ignored file/line counts for plain directories.
    """
    if not workspace_path.is_dir():
        if archived_patch_path is not None and archived_patch_path.is_file():
            return format_archived_patch_numstat_lines(
                archived_patch_path,
                baseline_label=baseline_label,
                max_files=max_files,
            )
        return [f"- checkout `{workspace_path}` is not present on disk"]
    if not is_populated_checkout_directory(workspace_path):
        return [f"- workspace `{workspace_path}` is unpopulated (0 files vs {baseline_label})"]

    has_git_checkout = (workspace_path / ".git").exists()
    is_root_baseline = (
        baseline_label == "HEAD" and baseline_workspace_path is None and not baseline_fingerprint
    )

    if is_root_baseline:
        if has_git_checkout and resolve_git_head(workspace_path) is not None:
            git_lines = format_git_ref_numstat_lines(
                workspace_path,
                diff_ref="HEAD",
                diff_label="HEAD",
                max_files=max_files,
            )
            if git_lines is not None:
                return git_lines
        return format_plain_workspace_inventory_lines(workspace_path, max_files=max_files)

    clean_parent_commit = resolve_clean_parent_git_commit(
        workspace_path,
        baseline_workspace_path=baseline_workspace_path,
        baseline_fingerprint=baseline_fingerprint,
    )
    if clean_parent_commit is not None:
        git_lines = format_git_ref_numstat_lines(
            workspace_path,
            diff_ref=clean_parent_commit,
            diff_label=f"{baseline_label} ({clean_parent_commit[:8]})",
            max_files=max_files,
        )
        if git_lines is not None:
            return git_lines

    if (
        baseline_workspace_path is not None
        and baseline_workspace_path.is_dir()
        and baseline_workspace_path.resolve() != workspace_path.resolve()
    ):
        return format_workspace_tree_diff_lines(
            baseline_workspace_path,
            workspace_path,
            baseline_label=baseline_label,
            max_files=max_files,
        )

    if archived_patch_path is not None and archived_patch_path.is_file():
        return format_archived_patch_numstat_lines(
            archived_patch_path,
            baseline_label=baseline_label,
            max_files=max_files,
        )

    if has_git_checkout and resolve_git_head(workspace_path) is not None:
        git_lines = format_git_ref_numstat_lines(
            workspace_path,
            diff_ref="HEAD",
            diff_label="HEAD",
            max_files=max_files,
        )
        if git_lines is not None:
            return git_lines

    return format_plain_workspace_inventory_lines(workspace_path, max_files=max_files)


def resolve_clean_parent_git_commit(
    workspace_path: Path,
    *,
    baseline_workspace_path: Path | None,
    baseline_fingerprint: str | None,
) -> str | None:
    """Return an immutable reachable Git commit SHA only when the parent baseline had no dirty overlay."""
    if not (workspace_path / ".git").exists():
        return None
    candidate_sha: str | None = None
    if (
        baseline_fingerprint
        and baseline_fingerprint.startswith("git:")
        and "+" not in baseline_fingerprint
    ):
        raw_sha = baseline_fingerprint.removeprefix("git:").strip()
        if raw_sha:
            candidate_sha = raw_sha
    elif (
        baseline_workspace_path is not None
        and baseline_workspace_path.is_dir()
        and baseline_workspace_path.resolve() != workspace_path.resolve()
        and (baseline_workspace_path / ".git").exists()
        and not is_git_working_tree_dirty(baseline_workspace_path)
    ):
        candidate_sha = resolve_git_head(baseline_workspace_path)

    if not candidate_sha:
        return None
    with suppress(OSError, subprocess.SubprocessError):
        verify = run_git(
            workspace_path,
            ["cat-file", "-e", f"{candidate_sha}^{{commit}}"],
            timeout=4.0,
        )
        if verify.returncode == 0:
            return candidate_sha
    return None


def _format_summary_tail(entries: Sequence[str], limit: int) -> str:
    """Join up to `limit` summary tokens with an optional `(+N more)` suffix."""
    shown = list(entries[:limit])
    extra = f" (+{len(entries) - len(shown)} more)" if len(entries) > len(shown) else ""
    return ", ".join(shown) + extra


def format_git_ref_numstat_lines(
    workspace_path: Path,
    *,
    diff_ref: str,
    diff_label: str,
    max_files: int,
) -> list[str] | None:
    """Run `git diff --numstat <diff_ref>` + untracked file line counts, returning `None` on Git failure."""
    collected = collect_git_ref_file_deltas(workspace_path, diff_ref=diff_ref)
    if collected is None:
        return None
    tracked, untracked = collected
    t_add, t_rem = sum(a for _, a, _ in tracked), sum(r for _, _, r in tracked)
    u_add = sum(a for _, a, _ in untracked)
    u_txt = (
        f"{len(untracked)} untracked new file(s) (+{u_add} lines)"
        if untracked
        else "0 untracked new file(s)"
    )
    lines = [
        f"- workspace `{workspace_path}` changes vs {diff_label} (use only to locate files, "
        f"then read full modules): {len(tracked)} tracked file(s) (+{t_add}/-{t_rem} lines), {u_txt}"
    ]
    if tracked:
        lines.append(
            "  modified files: "
            + _format_summary_tail([f"`{r}` (+{a}/-{d})" for r, a, d in tracked], max_files)
        )
    if untracked:
        lines.append(
            "  new untracked files: "
            + _format_summary_tail([f"`{r}` (+{a}L)" for r, a, _ in untracked], 8)
        )
    if (
        not tracked
        and not untracked
        and (inv := format_core_source_inventory_line(workspace_path, max_files=min(max_files, 10)))
    ):
        lines.append(inv)
    return lines


def format_workspace_tree_diff_lines(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
    *,
    baseline_label: str,
    max_files: int,
) -> list[str]:
    """Compute exact `+added/-deleted` line deltas across non-ignored files between two directories."""
    modified, deleted_files, created = collect_workspace_tree_file_deltas(
        baseline_workspace_path,
        candidate_workspace_path,
    )
    mod_count = len(modified) + len(deleted_files)
    mod_add = sum(a for _, a, _ in modified)
    mod_del = sum(r for _, _, r in modified) + sum(d for _, d in deleted_files)
    mod_entries = [
        summary
        for _, summary in sorted(
            [
                *((r, f"`{r}` (+{a}/-{d})") for r, a, d in modified),
                *((r, f"`{r}` (deleted -{d}L)") for r, d in deleted_files),
            ]
        )
    ]
    new_add = sum(a for _, a in created)
    new_txt = f"{len(created)} new file(s) (+{new_add} lines)" if created else "0 new file(s)"
    lines = [
        f"- workspace `{candidate_workspace_path}` changes vs {baseline_label} (use only to locate "
        f"files, then read full modules): {mod_count} modified/deleted file(s) "
        f"(+{mod_add}/-{mod_del} lines), {new_txt}"
    ]
    if mod_entries:
        lines.append("  modified files: " + _format_summary_tail(mod_entries, max_files))
    if created:
        lines.append(
            "  new files: " + _format_summary_tail([f"`{r}` (+{a}L)" for r, a in created], 8)
        )
    if (
        mod_count == 0
        and not created
        and (
            inv := format_core_source_inventory_line(
                candidate_workspace_path, max_files=min(max_files, 10)
            )
        )
    ):
        lines.append(inv)
    return lines


def format_core_source_inventory_line(
    workspace_path: Path,
    *,
    max_files: int = 10,
) -> str:
    """List core non-ignored source files in `workspace_path` when direct parent delta is `+0/-0`."""
    rel_files = list_non_ignored_workspace_files(
        workspace_path,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        skip_egg_info=True,
    )
    if not rel_files:
        return ""
    ranked: list[tuple[int, str]] = []
    total_lines = 0
    for rel_posix in rel_files:
        line_count, is_binary = classify_file_text_line_count(workspace_path / rel_posix)
        if not is_binary:
            total_lines += line_count
            ranked.append((line_count, rel_posix))
    if not ranked:
        return ""
    ranked.sort(key=lambda entry: (-entry[0], entry[1]))
    shown = [f"`{rel_posix}` ({line_count}L)" for line_count, rel_posix in ranked[:max_files]]
    extra = f" (+{len(ranked) - len(shown)} more)" if len(ranked) > len(shown) else ""
    return (
        f"  current workspace source inventory ({len(ranked)} file(s), {total_lines} lines): "
        + ", ".join(shown)
        + extra
    )


def format_plain_workspace_inventory_lines(
    workspace_path: Path,
    *,
    max_files: int,
) -> list[str]:
    """Summarize non-ignored file and line counts for a root non-Git baseline workspace."""
    rel_files = list_non_ignored_workspace_files(
        workspace_path,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        skip_egg_info=True,
    )
    total_lines = 0
    shown: list[str] = []
    for rel_posix in rel_files:
        line_count = read_file_text_line_count(workspace_path / rel_posix)
        total_lines += line_count
        if len(shown) < min(max_files, 8):
            shown.append(f"`{rel_posix}` ({line_count}L)")
    lines = [
        f"- baseline workspace `{workspace_path}`: {len(rel_files)} non-ignored file(s) "
        f"({total_lines} lines)"
    ]
    if shown:
        extra = f" (+{len(rel_files) - len(shown)} more)" if len(rel_files) > len(shown) else ""
        lines.append("  files: " + ", ".join(shown) + extra)
    return lines


def collect_git_ref_file_deltas(
    workspace_path: Path,
    *,
    diff_ref: str,
) -> tuple[tuple[tuple[str, int, int], ...], tuple[tuple[str, int, int], ...]] | None:
    """Return `(tracked_deltas, untracked_deltas)` from `git diff --numstat <diff_ref>` + untracked files."""
    try:
        numstat = run_git(
            workspace_path,
            ["diff", "--no-renames", "--numstat", "-z", diff_ref],
            git_flags=("-c", "core.quotePath=false"),
            timeout=4.0,
        )
        if numstat.returncode != 0:
            return None
        tracked: list[tuple[str, int, int]] = []
        for row in numstat.stdout.split("\0"):
            if not row:
                continue
            parts = row.split("\t", 2)
            if len(parts) == 3:
                added_str, deleted_str, relative_file = parts
                added = int(added_str) if added_str.isdigit() else 0
                deleted = int(deleted_str) if deleted_str.isdigit() else 0
                tracked.append((relative_file, added, deleted))
        untracked: list[tuple[str, int, int]] = []
        untracked_proc = run_git(
            workspace_path,
            ["ls-files", "-z", "--others", "--exclude-standard"],
            git_flags=("-c", "core.quotePath=false"),
            timeout=4.0,
        )
        if untracked_proc.returncode == 0:
            for rel_untracked in untracked_proc.stdout.split("\0"):
                if rel_untracked:
                    untracked.append(
                        (
                            rel_untracked,
                            read_file_text_line_count(workspace_path / rel_untracked),
                            0,
                        )
                    )
        return tuple(tracked), tuple(untracked)
    except (OSError, subprocess.SubprocessError):
        return None


def _collect_git_dirty_and_head_delta_paths(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
) -> set[str] | None:
    """Return candidate relative POSIX paths that can differ between two Git checkouts, or `None`."""
    if (
        not (baseline_workspace_path / ".git").exists()
        or not (candidate_workspace_path / ".git").exists()
    ):
        return None
    base_head = resolve_git_head(baseline_workspace_path)
    cand_head = resolve_git_head(candidate_workspace_path)
    if not base_head or not cand_head:
        return None
    try:
        if (
            run_git(
                candidate_workspace_path,
                ["cat-file", "-e", f"{base_head}^{{commit}}"],
                timeout=4.0,
            ).returncode
            != 0
        ):
            return None
        candidate_paths: set[str] = set()
        if base_head != cand_head:
            between = run_git(
                candidate_workspace_path,
                ["diff", "--no-renames", "--name-only", "-z", base_head, cand_head],
                timeout=4.0,
            )
            if between.returncode != 0:
                return None
            candidate_paths.update(p for p in between.stdout.split("\0") if p)
        for ws in (baseline_workspace_path, candidate_workspace_path):
            dirty = run_git(ws, ["diff", "--no-renames", "--name-only", "-z", "HEAD"], timeout=4.0)
            untracked = run_git(
                ws,
                ["ls-files", "-z", "--others", "--exclude-standard"],
                timeout=4.0,
            )
            if dirty.returncode != 0 or untracked.returncode != 0:
                return None
            candidate_paths.update(p for p in dirty.stdout.split("\0") if p)
            candidate_paths.update(p for p in untracked.stdout.split("\0") if p)
        return candidate_paths
    except (OSError, subprocess.SubprocessError):
        return None


def _is_non_ignored_rel_posix(rel_posix: str) -> bool:
    """Return whether `rel_posix` passes `FINGERPRINT_SKIPPED_DIRS` and `FINGERPRINT_IGNORED_SUFFIXES`."""
    norm = rel_posix.replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = norm.split("/")
    for directory_part in parts[:-1]:
        low = directory_part.lower()
        if low in FINGERPRINT_SKIPPED_DIRS or directory_part.endswith(".egg-info"):
            return False
    leaf = parts[-1]
    return Path(leaf).suffix.lower() not in FINGERPRINT_IGNORED_SUFFIXES


def collect_workspace_tree_file_deltas(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
) -> tuple[
    tuple[tuple[str, int, int], ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
]:
    """Return `(modified_deltas, deleted_files, created_files)` across non-ignored directory trees."""
    git_delta_paths = _collect_git_dirty_and_head_delta_paths(
        baseline_workspace_path,
        candidate_workspace_path,
    )
    if git_delta_paths is not None:
        baseline_map: dict[str, Path] = {}
        candidate_map: dict[str, Path] = {}
        for raw_rel in git_delta_paths:
            rel_posix = raw_rel.replace("\\", "/").strip("/")
            if not _is_non_ignored_rel_posix(rel_posix):
                continue
            b_path = baseline_workspace_path / rel_posix
            if not b_path.is_symlink() and b_path.is_file():
                baseline_map[rel_posix] = b_path
            c_path = candidate_workspace_path / rel_posix
            if not c_path.is_symlink() and c_path.is_file():
                candidate_map[rel_posix] = c_path
    else:
        baseline_rel_files = list_non_ignored_workspace_files(
            baseline_workspace_path,
            skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
            ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
            skip_egg_info=True,
        )
        candidate_rel_files = list_non_ignored_workspace_files(
            candidate_workspace_path,
            skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
            ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
            skip_egg_info=True,
        )
        baseline_map = {
            rel_posix: baseline_workspace_path / rel_posix for rel_posix in baseline_rel_files
        }
        candidate_map = {
            rel_posix: candidate_workspace_path / rel_posix for rel_posix in candidate_rel_files
        }
    modified: list[tuple[str, int, int]] = []
    deleted_files: list[tuple[str, int]] = []
    created_files: list[tuple[str, int]] = []
    for rel_posix in sorted(set(baseline_map) | set(candidate_map)):
        base_file = baseline_map.get(rel_posix)
        cand_file = candidate_map.get(rel_posix)
        if base_file is not None and cand_file is not None:
            added, deleted, changed = diff_two_files_line_counts(base_file, cand_file)
            if changed:
                modified.append((rel_posix, added, deleted))
        elif base_file is not None:
            deleted_files.append((rel_posix, read_file_text_line_count(base_file)))
        elif cand_file is not None:
            created_files.append((rel_posix, read_file_text_line_count(cand_file)))
    return tuple(modified), tuple(deleted_files), tuple(created_files)


def parse_archived_patch_file_deltas(
    patch_path: Path,
) -> tuple[tuple[str, int, int], ...] | None:
    """Parse `(relative_path, added_lines, deleted_lines)` tuples from an archived `workspace.patch`."""
    entries: list[tuple[str, int, int]] = []
    current_file: str | None = None
    added = 0
    deleted = 0
    try:
        patch_text = patch_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    for raw_line in patch_text.splitlines():
        if current_file is None and raw_line.strip() == "# unpopulated-workspace: true":
            return ()
        if raw_line.startswith("diff --git "):
            if current_file is not None:
                entries.append((current_file, added, deleted))
            current_file = None
            added = 0
            deleted = 0
            tokens = raw_line.split()
            if len(tokens) >= 4:
                current_file = tokens[3].removeprefix("b/")
        elif raw_line.startswith("+++ "):
            target = raw_line.removeprefix("+++ ").split("\t", 1)[0].strip()
            if target != "/dev/null":
                current_file = target.removeprefix("b/")
        elif raw_line.startswith("--- "):
            source = raw_line.removeprefix("--- ").split("\t", 1)[0].strip()
            if current_file is None and source != "/dev/null":
                current_file = source.removeprefix("a/")
        elif current_file is not None:
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added += 1
            elif raw_line.startswith("-") and not raw_line.startswith("---"):
                deleted += 1
    if current_file is not None:
        entries.append((current_file, added, deleted))
    return tuple(entries)


def format_archived_patch_numstat_lines(
    patch_path: Path,
    *,
    baseline_label: str,
    max_files: int,
) -> list[str]:
    """Render per-file `+added/-deleted` summary lines from an archived `workspace.patch`."""
    parsed = parse_archived_patch_file_deltas(patch_path)
    if parsed is None:
        return [f"- archived diff (`{patch_path.name}`): (unreadable)"]
    entries = list(parsed)
    total_added = sum(entry[1] for entry in entries)
    total_deleted = sum(entry[2] for entry in entries)
    lines = [
        f"- archived changes vs {baseline_label} in `{patch_path.name}`: "
        f"{len(entries)} file(s) (+{total_added}/-{total_deleted} lines)"
    ]
    if entries:
        lines.append(
            "  modified files: "
            + _format_summary_tail([f"`{n}` (+{a}/-{d})" for n, a, d in entries], max_files)
        )
    return lines


def classify_file_text_line_count(file_path: Path) -> tuple[int, bool]:
    """Return `(line_count, is_binary_or_oversized)` for `file_path`."""
    try:
        stat_result = file_path.stat()
        if stat_result.st_size <= 0:
            return 0, False
        if stat_result.st_size > MAX_DIFFABLE_TEXT_BYTES:
            return 0, True
        raw_bytes = file_path.read_bytes()
    except OSError:
        return 0, False
    if b"\x00" in raw_bytes[:8192]:
        return 0, True
    return len(raw_bytes.decode("utf-8", errors="replace").splitlines()), False


def read_file_text_line_count(file_path: Path) -> int:
    """Count lines in a non-binary regular file up to `MAX_DIFFABLE_TEXT_BYTES`."""
    line_count, _ = classify_file_text_line_count(file_path)
    return line_count


def diff_two_files_line_counts(old_file: Path, new_file: Path) -> tuple[int, int, bool]:
    """Return `(added_lines, deleted_lines, is_modified)` comparing `old_file` to `new_file`."""
    try:
        old_stat = old_file.stat()
        new_stat = new_file.stat()
        if old_stat.st_size > MAX_DIFFABLE_TEXT_BYTES or new_stat.st_size > MAX_DIFFABLE_TEXT_BYTES:
            changed = old_stat.st_size != new_stat.st_size
            return 0, 0, changed
        old_bytes = old_file.read_bytes()
        new_bytes = new_file.read_bytes()
    except OSError:
        return 0, 0, False

    if old_bytes == new_bytes:
        return 0, 0, False
    if b"\x00" in old_bytes[:8192] or b"\x00" in new_bytes[:8192]:
        return 0, 0, True

    old_lines = old_bytes.decode("utf-8", errors="replace").splitlines()
    new_lines = new_bytes.decode("utf-8", errors="replace").splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    added = 0
    deleted = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            deleted += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            deleted += i2 - i1
        elif tag == "insert":
            added += j2 - j1
    return added, deleted, True


def _build_diff_coordinates_against_anchor(
    checkout: Path,
    *,
    base_ws: Path | None,
    base_fp: str | None,
    base_label: str,
    patch_arg: Path | None = None,
    fallback_deltas: Sequence[tuple[str, int, int]] = (),
    fallback_label_note: str = "",
) -> tuple[str, tuple[str, ...]]:
    """Format `(changed_files_summary, changed_file_coordinates)` comparing `checkout` to `base_label`."""
    clean_commit = (
        resolve_clean_parent_git_commit(
            checkout,
            baseline_workspace_path=base_ws,
            baseline_fingerprint=base_fp,
        )
        if checkout.is_dir()
        else None
    )
    has_base_tree = bool(
        base_ws is not None
        and base_ws.is_dir()
        and checkout.is_dir()
        and base_ws.resolve() != checkout.resolve()
    )
    has_archived_patch = bool(patch_arg is not None and patch_arg.is_file())
    fell_back_to_head = bool(
        checkout.is_dir()
        and clean_commit is None
        and not has_base_tree
        and not has_archived_patch
        and (checkout / ".git").exists()
        and resolve_git_head(checkout) is not None
    )
    effective_base_label = "`HEAD`" if fell_back_to_head else base_label
    deltas = collect_workspace_file_deltas(
        checkout if checkout.is_dir() else None,
        baseline_workspace_path=base_ws,
        baseline_fingerprint=base_fp,
        archived_patch_path=patch_arg,
    )
    used_fallback = False
    if not deltas and fallback_deltas:
        deltas = tuple(fallback_deltas)
        used_fallback = True
    if not deltas:
        if checkout.is_dir() and not is_populated_checkout_directory(checkout):
            summary = f"unpopulated workspace `{checkout}` (0 files vs {effective_base_label})"
        elif checkout.is_dir():
            summary = f"0 modified or new files in `{checkout}` vs {effective_base_label}"
        else:
            summary = f"checkout `{checkout}` unavailable on disk"
        return summary, ()

    total_added = sum(add for _, add, _ in deltas)
    total_deleted = sum(rem for _, _, rem in deltas)
    if used_fallback:
        clean_commit = None
    git_spans_by_rel: dict[str, tuple[str, ...]] = {}
    if clean_commit is not None:
        with suppress(OSError, subprocess.SubprocessError):
            proc = run_git(
                checkout,
                ["diff", "--no-renames", "--unified=0", "--no-color", clean_commit],
                git_flags=("-c", "core.quotePath=false"),
                timeout=4.0,
            )
            if proc.returncode == 0:
                git_spans_by_rel = _parse_unified_diff_line_spans(proc.stdout)
    patch_spans_by_rel: dict[str, tuple[str, ...]] = {}
    if not git_spans_by_rel and base_ws is None and patch_arg is not None and not used_fallback:
        with suppress(OSError):
            patch_spans_by_rel = _parse_unified_diff_line_spans(
                patch_arg.read_text(encoding="utf-8", errors="replace")
            )

    ordered_deltas = sorted(deltas, key=lambda row: (-(row[1] + row[2]), row[0]))
    coord_rows: list[str] = []
    for rel_posix, added, deleted in ordered_deltas[:_MAX_COORDINATE_FILES]:
        cand_file = (checkout / rel_posix).resolve() if checkout.is_dir() else Path(rel_posix)
        cand_exists = checkout.is_dir() and cand_file.is_file()
        cur_lines = read_file_text_line_count(cand_file) if cand_exists else 0
        if base_ws is not None and not used_fallback:
            base_file = base_ws / rel_posix
            parent_lines = read_file_text_line_count(base_file) if base_file.is_file() else 0
        elif checkout.is_dir() and clean_commit is not None:
            cat_ok = False
            with suppress(OSError, subprocess.SubprocessError):
                cat_ok = (
                    run_git(
                        checkout, ["cat-file", "-t", f"{clean_commit}:{rel_posix}"], timeout=2.0
                    ).returncode
                    == 0
                )
            parent_lines = (
                max(0, cur_lines - added + deleted)
                if (cat_ok and cand_exists)
                else (deleted if cat_ok else 0)
            )
        else:
            parent_lines = max(0, cur_lines - added + deleted) if cand_exists else deleted

        spans = git_spans_by_rel.get(rel_posix)
        if (
            spans is None
            and base_ws is not None
            and not used_fallback
            and cand_exists
            and (base_ws / rel_posix).is_file()
        ):
            spans = _diff_two_files_line_spans(base_ws / rel_posix, cand_file)
        if spans is None:
            spans = patch_spans_by_rel.get(rel_posix)
        span_txt = f"; changed spans: {', '.join(spans)}" if spans else ""
        if not cand_exists and deleted > 0:
            coord_rows.append(
                f"`{rel_posix}` (deleted vs {effective_base_label}: `{parent_lines} -> 0` lines, `-{deleted}`)"
            )
        elif parent_lines == 0 and added > 0 and deleted == 0:
            coord_rows.append(f"`{cand_file}` (new file: `0 -> {cur_lines}` lines, `+{added}`)")
        else:
            coord_rows.append(
                f"`{cand_file}` (`{parent_lines} -> {cur_lines}` lines, `+{added}/-{deleted}`{span_txt})"
            )
    if len(ordered_deltas) > _MAX_COORDINATE_FILES:
        coord_rows.append(
            f"... +{len(ordered_deltas) - _MAX_COORDINATE_FILES} additional changed file(s) under `{checkout}`"
        )
    label_clause = (
        fallback_label_note
        if (used_fallback and fallback_label_note)
        else f"vs {effective_base_label}"
    )
    summary = (
        f"{len(deltas)} file(s) changed {label_clause} (`+{total_added}/-{total_deleted}` lines)"
    )
    return summary, tuple(coord_rows)


def collect_candidate_diff_coordinates(
    pool: ExplorationPool,
    item: ExplorationItem,
    checkout: Path,
) -> dict[str, object]:
    """Compute parent workspace paths, primary-parent `Lstart-Lend` coordinates, and `#0 -> candidate` coordinates."""
    eid = item.exploration_id or ""
    parent_ids = list(dict.fromkeys(item.parent_exploration_ids))
    anchor_ids = list(parent_ids)
    if eid != BASELINE_ID and BASELINE_ID not in anchor_ids:
        anchor_ids.append(BASELINE_ID)

    parent_coordinates: list[str] = []
    resolved_anchors: dict[str, tuple[ExplorationItem, Path | None, Path | None]] = {}
    for pid in anchor_ids:
        with suppress(FileNotFoundError):
            p_item = pool.get(pid)
            p_dir = pool.item_directory(pid, p_item.name)
            p_ws = (
                Path(p_item.code_workspace_path).resolve()
                if p_item.code_workspace_path and Path(p_item.code_workspace_path).is_dir()
                else None
            )
            p_patch = p_dir / WORKSPACE_PATCH_FILENAME
            p_patch_resolved = p_patch.resolve() if p_patch.is_file() else None
            resolved_anchors[pid] = (p_item, p_ws, p_patch_resolved)
            role_tag = (
                "baseline `#0`"
                if pid == BASELINE_ID and pid not in parent_ids
                else f"parent `#{pid}`"
            )
            if p_ws is not None:
                parent_coordinates.append(f"{role_tag} (`{p_item.name}`): `{p_ws}`")
            elif p_patch_resolved is not None:
                parent_coordinates.append(
                    f"{role_tag} (`{p_item.name}`): reclaimed checkout (archived patch `{p_patch_resolved}`)"
                )

    base_id = (
        item.provisioned_from_parent_id
        if item.provisioned_from_parent_id in resolved_anchors
        else (
            parent_ids[0]
            if parent_ids and parent_ids[0] in resolved_anchors
            else (BASELINE_ID if eid != BASELINE_ID and BASELINE_ID in resolved_anchors else None)
        )
    )
    base_ws: Path | None = None
    base_fp: str | None = None
    if base_id is not None:
        b_item, base_ws, _ = resolved_anchors[base_id]
        base_fp = b_item.verified_workspace_fingerprint or b_item.submitted_workspace_fingerprint
        if (
            base_ws is None
            and (not base_fp or "+" in base_fp or not base_fp.startswith("git:"))
            and (snap := resolve_node_snapshot_ref(pool, base_id)) is not None
            and snap.commit_sha
        ):
            base_fp = f"git:{snap.commit_sha}"

    item_dir = pool.item_directory(eid, item.name) if eid else checkout
    archived_patch = item_dir / WORKSPACE_PATCH_FILENAME
    patch_arg = archived_patch if archived_patch.is_file() else None
    base_label = f"`#{base_id}`" if base_id is not None else "`HEAD`"
    primary_summary, primary_coords = _build_diff_coordinates_against_anchor(
        checkout,
        base_ws=base_ws,
        base_fp=base_fp,
        base_label=base_label,
        patch_arg=patch_arg,
    )

    baseline_summary = ""
    baseline_coords: tuple[str, ...] = ()
    if (
        eid != BASELINE_ID
        and BASELINE_ID in resolved_anchors
        and (base_id != BASELINE_ID or len(parent_ids) > 1)
    ):
        root_item, root_ws, _ = resolved_anchors[BASELINE_ID]
        root_fp = (
            root_item.verified_workspace_fingerprint or root_item.submitted_workspace_fingerprint
        )
        if (
            root_ws is None
            and (not root_fp or "+" in root_fp or not root_fp.startswith("git:"))
            and (root_snap := resolve_node_snapshot_ref(pool, BASELINE_ID)) is not None
            and root_snap.commit_sha
        ):
            root_fp = f"git:{root_snap.commit_sha}"
        items_by_id = {it.exploration_id: it for it in pool.list() if it.exploration_id}
        cum_label, cum_deltas = resolve_cumulative_baseline_deltas(
            pool,
            items_by_id,
            item,
            workspace_override=checkout if checkout.is_dir() else None,
        )
        baseline_summary, baseline_coords = _build_diff_coordinates_against_anchor(
            checkout,
            base_ws=root_ws,
            base_fp=root_fp,
            base_label="`#0`",
            patch_arg=None,
            fallback_deltas=cum_deltas,
            fallback_label_note=cum_label,
        )

    return {
        "parent_coordinates": tuple(parent_coordinates),
        "changed_files_summary": primary_summary,
        "changed_file_coordinates": primary_coords,
        "baseline_changed_files_summary": baseline_summary,
        "baseline_changed_file_coordinates": baseline_coords,
    }


def _parse_unified_diff_line_spans(diff_text: str) -> dict[str, tuple[str, ...]]:
    """Extract bounded per-file post-edit `Lstart-Lend` spans from unified-0 diff output."""
    spans_by_file: dict[str, list[str]] = {}
    current_rel: str | None = None
    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            tokens = raw_line.split()
            current_rel = tokens[3].removeprefix("b/") if len(tokens) >= 4 else None
        elif raw_line.startswith("+++ "):
            target = raw_line.removeprefix("+++ ").split("\t", 1)[0].strip()
            current_rel = None if target == "/dev/null" else target.removeprefix("b/")
        elif current_rel is not None and raw_line.startswith("@@ "):
            if (match := _UNIFIED_HUNK_HEADER_RE.match(raw_line)) is None:
                continue
            new_start = int(match.group(3))
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            file_spans = spans_by_file.setdefault(current_rel, [])
            if new_count <= 0:
                file_spans.append(f"L{max(1, new_start)} (deletion)")
            elif new_count == 1:
                file_spans.append(f"L{new_start}")
            else:
                file_spans.append(f"L{new_start}-L{new_start + new_count - 1}")
    return {
        rel: (
            (*spans[:_MAX_SPANS_PER_FILE], f"+{len(spans) - _MAX_SPANS_PER_FILE} hunks")
            if len(spans) > _MAX_SPANS_PER_FILE
            else tuple(spans)
        )
        for rel, spans in spans_by_file.items()
        if spans
    }


def _diff_two_files_line_spans(base_file: Path, cand_file: Path) -> tuple[str, ...]:
    """Compute post-edit `Lstart-Lend` spans between two text files up to `MAX_DIFFABLE_TEXT_BYTES`."""
    try:
        if (
            base_file.stat().st_size > MAX_DIFFABLE_TEXT_BYTES
            or cand_file.stat().st_size > MAX_DIFFABLE_TEXT_BYTES
        ):
            return ()
        old_bytes = base_file.read_bytes()
        new_bytes = cand_file.read_bytes()
    except OSError:
        return ()
    if b"\x00" in old_bytes[:4096] or b"\x00" in new_bytes[:4096]:
        return ()
    matcher = difflib.SequenceMatcher(
        a=old_bytes.decode("utf-8", errors="replace").splitlines(),
        b=new_bytes.decode("utf-8", errors="replace").splitlines(),
        autojunk=False,
    )
    spans: list[str] = []
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        start_line = j1 + 1
        count = j2 - j1
        spans.append(
            f"L{max(1, start_line)} (deletion)"
            if count <= 0
            else (f"L{start_line}" if count == 1 else f"L{start_line}-L{j2}")
        )
    return (
        (*spans[:_MAX_SPANS_PER_FILE], f"+{len(spans) - _MAX_SPANS_PER_FILE} hunks")
        if len(spans) > _MAX_SPANS_PER_FILE
        else tuple(spans)
    )


def summarize_artifacts_inventory(artifacts_dir: Path) -> tuple[str, ...]:
    """List existing files under `artifacts_dir` with physical byte sizes and text line counts."""
    if not artifacts_dir.is_dir():
        return ()
    entries: list[tuple[str, int, int, bool]] = []
    stack = [artifacts_dir]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            if child.name.startswith(".") or child.is_symlink():
                continue
            if child.is_dir():
                stack.append(child)
            elif child.is_file():
                try:
                    size_bytes = child.stat().st_size
                except OSError:
                    continue
                line_count, is_binary = classify_file_text_line_count(child)
                entries.append(
                    (child.relative_to(artifacts_dir).as_posix(), size_bytes, line_count, is_binary)
                )
    entries.sort(key=lambda row: (row[0].count("/"), row[0]))
    formatted: list[str] = []
    for rel_posix, size_bytes, line_count, is_binary in entries[:_MAX_ARTIFACT_INVENTORY_ENTRIES]:
        size_txt = (
            f"{size_bytes}B"
            if size_bytes < 1024
            else (
                f"{size_bytes / 1024:.1f}KB"
                if size_bytes < 1024 * 1024
                else f"{size_bytes / (1024 * 1024):.1f}MB"
            )
        )
        detail = f"{size_txt}, binary/large" if is_binary else f"{line_count}L, {size_txt}"
        formatted.append(f"`{(artifacts_dir / rel_posix).resolve()}` ({detail})")
    if len(entries) > _MAX_ARTIFACT_INVENTORY_ENTRIES:
        formatted.append(
            f"... +{len(entries) - _MAX_ARTIFACT_INVENTORY_ENTRIES} more file(s) under `{artifacts_dir.resolve()}`"
        )
    return tuple(formatted)


# ------------------------------------------------------------------
# Settled-node diff LRU cache & `#0 -> candidate` cumulative deltas
# ------------------------------------------------------------------


def _immutable_item_fp(item: ExplorationItem | None) -> str | None:
    """Return a stable content fingerprint strictly for settled `mature`, `reference`, or `retired` nodes."""
    if item is None or item.status not in ("mature", "reference", "retired"):
        return None
    fp = (item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint or "").strip()
    return fp or None


def resolve_parent_exploration_item(
    item: ExplorationItem,
    items_by_id: Mapping[str, ExplorationItem],
) -> ExplorationItem | None:
    """Resolve `item`'s physical provisioned or primary parent item from `items_by_id`."""
    if (item.exploration_id or "").strip() == BASELINE_ID:
        return None
    pid = item.provisioned_from_parent_id or (
        item.parent_exploration_ids[0] if item.parent_exploration_ids else None
    )
    return items_by_id.get(pid) if pid else items_by_id.get(BASELINE_ID)


def _cached_settled_item_diff[ValT](
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    tag_key: str,
    fn: Callable[[Path | None, Path | None, str | None, str, Path | None], ValT],
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
    workspace_override: Path | None = None,
) -> ValT:
    """Resolve `item` vs parent paths/fingerprints and memoize settled-node diffs in O(1)."""
    ws_p = workspace_override or (
        Path(item.code_workspace_path) if item.code_workspace_path else None
    )
    p_it = (
        resolve_parent_exploration_item(item, items_by_id)
        if parent is _UNSET_PARENT
        else cast("ExplorationItem | None", parent)
    )
    b_ws = Path(p_it.code_workspace_path) if p_it and p_it.code_workspace_path else None
    b_fp = (
        (p_it.verified_workspace_fingerprint or p_it.submitted_workspace_fingerprint or None)
        if p_it
        else None
    )
    if (
        pool is not None
        and p_it is not None
        and p_it.exploration_id
        and (b_ws is None or not b_ws.is_dir())
        and (not b_fp or "+" in b_fp or not b_fp.startswith("git:"))
        and (snap := resolve_node_snapshot_ref(pool, p_it.exploration_id)) is not None
        and snap.commit_sha
    ):
        b_fp = f"git:{snap.commit_sha}"
    b_lbl = f"#{p_it.exploration_id}" if p_it and p_it.exploration_id else "HEAD"
    pf: Path | None = None
    if use_patch and pool is not None and item.exploration_id:
        cand = pool.item_file(item.exploration_id, WORKSPACE_PATCH_FILENAME, name=item.name)
        if cand.is_file():
            pf = cand
    n_fp, p_fp, ws_ok = (
        _immutable_item_fp(item),
        _immutable_item_fp(p_it),
        bool(ws_p and ws_p.is_dir()),
    )
    key: tuple[object, ...] | None = None
    if workspace_override is None and n_fp and (p_it is None or p_fp) and (ws_ok or pf is not None):
        pm = pf.stat().st_mtime_ns if (not ws_ok and pf is not None and pf.exists()) else 0
        key = (
            tag_key,
            f"{ws_p}|{ws_ok}|{n_fp}",
            f"{b_ws}|{bool(b_ws and b_ws.is_dir())}|{p_fp or b_fp}",
            f"{pf}|{pm}",
        )
        with _SETTLED_CACHE_LOCK:
            if (hit := _SETTLED_DIFF_CACHE.get(key)) is not None:
                _SETTLED_DIFF_CACHE.move_to_end(key)
                return cast(ValT, hit)
    val = fn(ws_p, b_ws, b_fp, b_lbl, pf)
    if key is not None:
        with _SETTLED_CACHE_LOCK:
            _SETTLED_DIFF_CACHE[key] = val
            _SETTLED_DIFF_CACHE.move_to_end(key)
            while len(_SETTLED_DIFF_CACHE) > _SETTLED_CACHE_MAXSIZE:
                _SETTLED_DIFF_CACHE.popitem(last=False)
    return val


def collect_item_workspace_deltas(
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    *,
    parent: object = _UNSET_PARENT,
    use_patch: bool = True,
    workspace_override: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Compute `(relative_path, added_lines, deleted_lines)` for `item` with settled-node memoization."""
    return _cached_settled_item_diff(
        pool,
        items_by_id,
        item,
        "deltas",
        lambda ws, bws, bfp, _, pf: collect_workspace_file_deltas(
            ws, baseline_workspace_path=bws, baseline_fingerprint=bfp, archived_patch_path=pf
        ),
        parent=parent,
        use_patch=use_patch,
        workspace_override=workspace_override,
    )


def resolve_cumulative_baseline_deltas(
    pool: ExplorationPool | None,
    items_by_id: Mapping[str, ExplorationItem],
    item: ExplorationItem,
    *,
    workspace_override: Path | None = None,
) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    """Compute `#0 -> item` cumulative `(rel_path, added, deleted)` deltas even across reclaimed checkouts."""
    root_base = items_by_id.get(BASELINE_ID)
    if root_base is not None:
        direct = collect_item_workspace_deltas(
            pool,
            items_by_id,
            item,
            parent=root_base,
            use_patch=False,
            workspace_override=workspace_override,
        )
        if direct:
            return "exact vs `#0`", direct

    merged: OrderedDict[str, tuple[int, int]] = OrderedDict()
    chain: list[ExplorationItem] = []
    cur: ExplorationItem | None = item
    seen: set[str] = set()
    while (
        cur is not None
        and cur.exploration_id
        and cur.exploration_id != BASELINE_ID
        and cur.exploration_id not in seen
    ):
        seen.add(cur.exploration_id)
        chain.append(cur)
        cur = resolve_parent_exploration_item(cur, items_by_id)
    for node in reversed(chain):
        ovr = workspace_override if node.exploration_id == item.exploration_id else None
        for rel, add, rem in collect_item_workspace_deltas(
            pool, items_by_id, node, use_patch=True, workspace_override=ovr
        ):
            pa, pr = merged.get(rel, (0, 0))
            merged[rel] = (pa + add, pr + rem)
    label = "exact vs `#0`" if len(chain) <= 1 else "accumulated across `#0` lineage steps"
    return label, tuple((rel, a, r) for rel, (a, r) in merged.items())
