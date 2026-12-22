# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Physical parent-baseline workspace diff and `<session>/shared/` change ledger builders.

Computes exact per-file `+added/-deleted` line deltas for candidate workspaces (across clean Git
parent commits, dirty-overlay or non-Git workspace trees, and archived `workspace.patch` snapshots)
and for `<session>/shared/` artifacts (against `runtime/reference_shared_archive/<ref>/` or the
empty cold-start baseline) without `HEAD`-vs-`HEAD` blind spots or arbitrary `mtime` heuristics.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.oversight_spend import resolve_session_reference_directory
from forersi.workflow_runtimes.session_location import read_session_workflow_record
from forersi.workflow_runtimes.shared_docs import (
    EPHEMERAL_SHARED_DIRS,
    MESSAGES_DIR_NAME,
    SHARED_DIR_NAME,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    FINGERPRINT_IGNORED_SUFFIXES,
    FINGERPRINT_SKIPPED_DIRS,
    is_git_working_tree_dirty,
    list_non_ignored_workspace_files,
    resolve_git_head,
    run_git,
)

MAX_DIFFABLE_TEXT_BYTES = 2 * 1024 * 1024
REFERENCE_SHARED_ARCHIVE_DIR_NAME = "reference_shared_archive"
WORKSPACE_PATCH_FILENAME = "workspace.patch"

__all__ = [
    "WORKSPACE_PATCH_FILENAME",
    "collect_session_shared_diff_lines",
    "collect_subsystem_caller_graph",
    "collect_workspace_file_deltas",
    "collect_workspace_numstat_lines",
    "compute_session_tree_review_digest",
    "resolve_clean_parent_git_commit",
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


def collect_session_shared_diff_lines(
    session_dir: Path,
    *,
    max_files: int = 12,
) -> list[str]:
    """Render physical `<session>/shared/` modifications since `--reference` baseline or session creation.

    Uses two deterministic physical baselines (zero `mtime` heuristics or arbitrary scan caps):
      1. When the session inherited `--reference`, diffs non-ephemeral files in `<session>/shared/`
         against `<session>/runtime/reference_shared_archive/<ref>/` (or the upstream reference's
         `shared/` before adoption), reporting exact `+added/-deleted` line deltas and unchanged count.
      2. On a cold-start session with no `--reference`, `<session>/shared/` began physically empty,
         so every non-ephemeral file present was authored during this session (`+lines/-0`).
    """
    shared_dir = session_dir / SHARED_DIR_NAME
    if not shared_dir.is_dir():
        return []
    if (shared_dir / ".git").exists() and resolve_git_head(shared_dir) is not None:
        git_lines = format_git_ref_numstat_lines(
            shared_dir,
            diff_ref="HEAD",
            diff_label="shared-HEAD",
            max_files=max_files,
        )
        if git_lines is not None:
            return git_lines

    current_files = list_non_ephemeral_shared_files(shared_dir)
    reference_baseline = resolve_reference_shared_baseline(session_dir)
    if reference_baseline is not None:
        reference_label, baseline_shared_dir = reference_baseline
        baseline_files = list_non_ephemeral_shared_files(baseline_shared_dir)
        unchanged_count = 0
        total_added = 0
        total_deleted = 0
        changed_summaries: list[str] = []
        changed_total = 0

        for rel_posix in sorted(set(baseline_files) | set(current_files)):
            base_file = baseline_files.get(rel_posix)
            cur_file = current_files.get(rel_posix)
            if base_file is not None and cur_file is not None:
                added, deleted, changed = diff_two_files_line_counts(base_file, cur_file)
                if not changed:
                    unchanged_count += 1
                    continue
                changed_total += 1
                total_added += added
                total_deleted += deleted
                if len(changed_summaries) < max_files:
                    changed_summaries.append(f"`shared/{rel_posix}` (+{added}/-{deleted})")
            elif cur_file is not None:
                added = read_file_text_line_count(cur_file)
                changed_total += 1
                total_added += added
                if len(changed_summaries) < max_files:
                    changed_summaries.append(f"`shared/{rel_posix}` (+{added}L new)")
            elif base_file is not None:
                deleted = read_file_text_line_count(base_file)
                changed_total += 1
                total_deleted += deleted
                if len(changed_summaries) < max_files:
                    changed_summaries.append(f"`shared/{rel_posix}` (-{deleted}L deleted)")

        if changed_total == 0:
            if unchanged_count == 0:
                return []
            return [
                f"- `shared/` compared with reference baseline `{reference_label}`: "
                f"no modified or new files ({unchanged_count} inherited unchanged)."
            ]
        extra = (
            f" (+{changed_total - len(changed_summaries)} more)"
            if changed_total > len(changed_summaries)
            else ""
        )
        return [
            f"- `shared/` compared with reference baseline `{reference_label}`: "
            f"{changed_total} file(s) changed (+{total_added}/-{total_deleted} lines; "
            f"{unchanged_count} inherited unchanged): " + ", ".join(changed_summaries) + extra
        ]

    if not current_files:
        return []
    authored_entries: list[tuple[bool, int, str]] = []
    total_authored_lines = 0
    for rel_posix, file_path in current_files.items():
        line_count, is_binary = classify_file_text_line_count(file_path)
        total_authored_lines += line_count
        authored_entries.append((is_binary, line_count, rel_posix))
    authored_entries.sort(key=lambda item: (item[0], item[2].count("/"), item[2]))
    shown = [
        f"`shared/{rel_posix}` (binary)" if is_binary else f"`shared/{rel_posix}` (+{line_count}L)"
        for is_binary, line_count, rel_posix in authored_entries[:max_files]
    ]
    extra = (
        f" (+{len(authored_entries) - max_files} more)" if len(authored_entries) > max_files else ""
    )
    return [
        f"- `shared/` files written since session start: {len(authored_entries)} file(s) "
        f"(+{total_authored_lines}/-0 lines): " + ", ".join(shown) + extra
    ]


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
        and not baseline_fingerprint.endswith("+")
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
    tracked_added = sum(add for _, add, _ in tracked)
    tracked_deleted = sum(rem for _, _, rem in tracked)
    tracked_summaries = [f"`{rel}` (+{add}/-{rem})" for rel, add, rem in tracked[:max_files]]
    untracked_added = sum(add for _, add, _ in untracked)
    untracked_summaries = [f"`{rel}` (+{add}L)" for rel, add, _ in untracked[:8]]

    untracked_clause = (
        f"{len(untracked)} untracked new file(s) (+{untracked_added} lines)"
        if untracked
        else "0 untracked new file(s)"
    )
    lines = [
        f"- workspace `{workspace_path}` changes vs {diff_label} (use only to locate files, "
        f"then read full modules): {len(tracked)} tracked file(s) "
        f"(+{tracked_added}/-{tracked_deleted} lines), {untracked_clause}"
    ]
    if tracked_summaries:
        suffix = (
            f" (+{len(tracked) - len(tracked_summaries)} more)"
            if len(tracked) > len(tracked_summaries)
            else ""
        )
        lines.append("  modified files: " + ", ".join(tracked_summaries) + suffix)
    if untracked_summaries:
        more_untracked = (
            f" (+{len(untracked) - len(untracked_summaries)} more)"
            if len(untracked) > len(untracked_summaries)
            else ""
        )
        lines.append("  new untracked files: " + ", ".join(untracked_summaries) + more_untracked)
    if not tracked and not untracked:
        inventory_line = format_core_source_inventory_line(
            workspace_path,
            max_files=min(max_files, 10),
        )
        if inventory_line:
            lines.append(inventory_line)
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
    modified_count = len(modified) + len(deleted_files)
    modified_added = sum(add for _, add, _ in modified)
    modified_deleted = sum(rem for _, _, rem in modified) + sum(
        del_lines for _, del_lines in deleted_files
    )
    all_mod_entries = sorted(
        [
            *((rel, f"`{rel}` (+{add}/-{rem})") for rel, add, rem in modified),
            *((rel, f"`{rel}` (deleted -{del_lines}L)") for rel, del_lines in deleted_files),
        ],
        key=lambda item: item[0],
    )
    modified_summaries = [summary for _, summary in all_mod_entries[:max_files]]

    new_count = len(created)
    new_added = sum(add for _, add in created)
    new_summaries = [f"`{rel}` (+{add}L)" for rel, add in created[:8]]

    new_clause = (
        f"{new_count} new file(s) (+{new_added} lines)" if new_count > 0 else "0 new file(s)"
    )
    lines = [
        f"- workspace `{candidate_workspace_path}` changes vs {baseline_label} (use only to locate "
        f"files, then read full modules): {modified_count} modified/deleted file(s) "
        f"(+{modified_added}/-{modified_deleted} lines), {new_clause}"
    ]
    if modified_summaries:
        extra = (
            f" (+{modified_count - len(modified_summaries)} more)"
            if modified_count > len(modified_summaries)
            else ""
        )
        lines.append("  modified files: " + ", ".join(modified_summaries) + extra)
    if new_summaries:
        extra_new = (
            f" (+{new_count - len(new_summaries)} more)" if new_count > len(new_summaries) else ""
        )
        lines.append("  new files: " + ", ".join(new_summaries) + extra_new)
    if modified_count == 0 and new_count == 0:
        inventory_line = format_core_source_inventory_line(
            candidate_workspace_path,
            max_files=min(max_files, 10),
        )
        if inventory_line:
            lines.append(inventory_line)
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
        numstat = run_git(workspace_path, ["diff", "--numstat", diff_ref], timeout=4.0)
        if numstat.returncode != 0:
            return None
        tracked: list[tuple[str, int, int]] = []
        for row in numstat.stdout.splitlines():
            parts = row.strip().split("\t", 2)
            if len(parts) == 3:
                added_str, deleted_str, relative_file = parts
                added = int(added_str) if added_str.isdigit() else 0
                deleted = int(deleted_str) if deleted_str.isdigit() else 0
                tracked.append((relative_file, added, deleted))
        untracked: list[tuple[str, int, int]] = []
        untracked_proc = run_git(
            workspace_path,
            ["ls-files", "--others", "--exclude-standard"],
            timeout=4.0,
        )
        if untracked_proc.returncode == 0:
            for entry in untracked_proc.stdout.splitlines():
                rel_untracked = entry.strip()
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


def collect_workspace_tree_file_deltas(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
) -> tuple[
    tuple[tuple[str, int, int], ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
]:
    """Return `(modified_deltas, deleted_files, created_files)` across non-ignored directory trees."""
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
        shown = [f"`{name}` (+{add_n}/-{del_n})" for name, add_n, del_n in entries[:max_files]]
        extra = f" (+{len(entries) - max_files} more)" if len(entries) > max_files else ""
        lines.append("  modified files: " + ", ".join(shown) + extra)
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


def list_non_ephemeral_shared_files(shared_root: Path) -> dict[str, Path]:
    """Enumerate non-ephemeral regular files under `shared_root` keyed by relative POSIX path."""
    if not shared_root.is_dir():
        return {}
    skipped_dir_names = (
        EPHEMERAL_SHARED_DIRS | FINGERPRINT_SKIPPED_DIRS | frozenset({MESSAGES_DIR_NAME})
    )
    discovered: dict[str, Path] = {}
    stack = [shared_root]
    while stack:
        current_dir = stack.pop()
        try:
            entries = sorted(current_dir.iterdir(), key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name.endswith(".lock"):
                continue
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if name.lower() not in skipped_dir_names and not name.endswith(".egg-info"):
                    stack.append(entry)
            elif entry.is_file():
                if entry.suffix.lower() in FINGERPRINT_IGNORED_SUFFIXES:
                    continue
                rel_posix = entry.relative_to(shared_root).as_posix()
                discovered[rel_posix] = entry
    return discovered


def resolve_reference_shared_baseline(session_dir: Path) -> tuple[str, Path] | None:
    """Locate the pre-session `--reference` `shared/` snapshot directory for `session_dir`, if any."""
    session_record = read_session_workflow_record(session_dir)
    raw_references = (
        session_record.get("references") if isinstance(session_record, Mapping) else None
    )
    reference_list = (
        [ref.strip() for ref in raw_references if isinstance(ref, str) and ref.strip()]
        if isinstance(raw_references, list)
        else []
    )
    archive_root = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / REFERENCE_SHARED_ARCHIVE_DIR_NAME
    if archive_root.is_dir():
        for ref in reference_list:
            leaf = Path(ref.replace("\\", "/").rstrip("/")).name
            candidate_archive = archive_root / leaf
            if candidate_archive.is_dir():
                return leaf, candidate_archive
        with suppress(OSError):
            subdirs = sorted(
                (
                    entry
                    for entry in archive_root.iterdir()
                    if entry.is_dir() and not entry.name.startswith(".")
                ),
                key=lambda entry: entry.name,
            )
            if subdirs:
                return subdirs[0].name, subdirs[0]

    for ref in reference_list:
        ref_session_dir = resolve_session_reference_directory(session_dir.parent, ref)
        if ref_session_dir is not None and ref_session_dir != session_dir.resolve():
            ref_shared = ref_session_dir / SHARED_DIR_NAME
            if ref_shared.is_dir():
                return ref_session_dir.name, ref_shared
    return None


_NON_PY_SYMBOL_DEF_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:export\s+)?(?:async\s+)?(?:fn|struct|enum|trait|class|interface|def)\s+([A-Za-z_][A-Za-z0-9_]{2,})\b",
    re.MULTILINE,
)


def collect_subsystem_caller_graph(
    workspace_path: Path | None,
    touched_relative_paths: Sequence[str],
    *,
    max_symbols: int = 6,
    max_callers_per_symbol: int = 5,
) -> dict[str, object]:
    """Map upstream local module imports and downstream workspace callers for modified symbols."""
    if workspace_path is None or not workspace_path.is_dir() or not touched_relative_paths:
        return {"upstream_dependencies": (), "downstream_callers": ()}

    root = workspace_path.expanduser().resolve()
    rel_list = list_non_ignored_workspace_files(
        root,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        skip_egg_info=True,
    )
    if not rel_list:
        return {"upstream_dependencies": (), "downstream_callers": ()}
    all_files = {rel_posix: root / rel_posix for rel_posix in rel_list}

    module_stem_to_rel: dict[str, str] = {}
    dotted_to_rel: dict[str, str] = {}
    for rel_posix in all_files:
        rel_obj = Path(rel_posix)
        if rel_obj.suffix.lower() == ".py":
            no_ext = rel_posix.removesuffix(".py")
            parts = [p for p in no_ext.split("/") if p and p != "__init__"]
            if parts:
                dotted_to_rel[".".join(parts)] = rel_posix
                if parts[0] == "src" and len(parts) > 1:
                    dotted_to_rel[".".join(parts[1:])] = rel_posix
                module_stem_to_rel.setdefault(parts[-1], rel_posix)

    touched_set = {str(p).replace("\\", "/").strip("/") for p in touched_relative_paths if p}
    defined_symbols: list[tuple[str, str]] = []
    seen_symbols: set[str] = set()
    upstream_deps: list[str] = []

    for rel_posix in sorted(touched_set):
        file_path = all_files.get(rel_posix)
        if file_path is None or not file_path.is_file():
            continue
        try:
            if file_path.stat().st_size > MAX_DIFFABLE_TEXT_BYTES:
                continue
            source_text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        if file_path.suffix.lower() == ".py":
            with suppress(SyntaxError, ValueError):
                tree = ast.parse(source_text, filename=rel_posix)
                for node in tree.body:
                    if (
                        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                        and len(node.name) >= 3
                        and node.name not in seen_symbols
                    ):
                        seen_symbols.add(node.name)
                        defined_symbols.append((node.name, rel_posix))
                for sub in ast.walk(tree):
                    imported_mod: str | None = None
                    if isinstance(sub, ast.ImportFrom) and sub.module:
                        imported_mod = sub.module
                    elif isinstance(sub, ast.Import):
                        for alias in sub.names:
                            if alias.name in dotted_to_rel:
                                target_rel = dotted_to_rel[alias.name]
                                if (
                                    target_rel not in touched_set
                                    and target_rel not in upstream_deps
                                ):
                                    upstream_deps.append(target_rel)
                    if imported_mod:
                        target_rel = dotted_to_rel.get(imported_mod) or module_stem_to_rel.get(
                            imported_mod.rsplit(".", 1)[-1]
                        )
                        if (
                            target_rel
                            and target_rel not in touched_set
                            and target_rel not in upstream_deps
                        ):
                            upstream_deps.append(target_rel)
        else:
            for match in _NON_PY_SYMBOL_DEF_RE.finditer(source_text):
                sym = match.group(1)
                if sym not in seen_symbols:
                    seen_symbols.add(sym)
                    defined_symbols.append((sym, rel_posix))

    selected_symbols = defined_symbols[:max_symbols]
    if not selected_symbols:
        return {
            "upstream_dependencies": tuple(upstream_deps[:6]),
            "downstream_callers": (),
        }

    symbol_patterns = {sym: re.compile(rf"\b{re.escape(sym)}\b") for sym, _ in selected_symbols}
    callers_by_symbol: dict[str, list[str]] = {sym: [] for sym, _ in selected_symbols}

    scanned = 0
    for rel_posix, candidate_file in sorted(all_files.items()):
        if scanned >= 600:
            break
        if candidate_file.suffix.lower() in FINGERPRINT_IGNORED_SUFFIXES:
            continue
        try:
            if candidate_file.stat().st_size > MAX_DIFFABLE_TEXT_BYTES:
                continue
            raw_bytes = candidate_file.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes[:4096]:
            continue
        scanned += 1
        text = raw_bytes.decode("utf-8", errors="replace")
        for sym, origin_rel in selected_symbols:
            if rel_posix == origin_rel or len(callers_by_symbol[sym]) >= max_callers_per_symbol:
                continue
            if sym in text and symbol_patterns[sym].search(text):
                callers_by_symbol[sym].append(rel_posix)

    downstream = tuple(
        (sym, origin_rel, tuple(callers_by_symbol[sym]))
        for sym, origin_rel in selected_symbols
        if callers_by_symbol[sym]
    )
    return {
        "upstream_dependencies": tuple(upstream_deps[:6]),
        "downstream_callers": downstream,
    }


def compute_session_tree_review_digest(
    session_directory: Path,
    *,
    workspace_path: Path | None = None,
) -> tuple[str, dict[str, str]]:
    """Compute a deterministic SHA-256 content digest across the active workspace and `shared/`."""
    resolved_session = session_directory.expanduser().resolve()
    file_digests: dict[str, str] = {}

    if workspace_path is not None and workspace_path.is_dir():
        ws_root = workspace_path.expanduser().resolve()
        ws_rels = list_non_ignored_workspace_files(
            ws_root,
            skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
            ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
            skip_egg_info=True,
        )
        for rel_posix in sorted(ws_rels):
            file_path = ws_root / rel_posix
            with suppress(OSError):
                st = file_path.stat()
                if st.st_size <= MAX_DIFFABLE_TEXT_BYTES:
                    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
                else:
                    digest = f"size:{st.st_size}:mtime:{st.st_mtime_ns}"
                file_digests[f"ws:{rel_posix}"] = digest

    shared_root = resolved_session / SHARED_DIR_NAME
    for rel_posix, file_path in sorted(list_non_ephemeral_shared_files(shared_root).items()):
        with suppress(OSError):
            st = file_path.stat()
            if st.st_size <= MAX_DIFFABLE_TEXT_BYTES:
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
            else:
                digest = f"size:{st.st_size}:mtime:{st.st_mtime_ns}"
            file_digests[f"shared:{rel_posix}"] = digest

    overall_hasher = hashlib.sha256()
    for key, val in sorted(file_digests.items()):
        overall_hasher.update(f"{key}={val}\n".encode())
    return overall_hasher.hexdigest()[:16], file_digests
