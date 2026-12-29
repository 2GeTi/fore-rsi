# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Physical Git subprocess and filesystem workspace/shared diff collection.

Single owner of pool-free physical change inspection:
  - clean parent Git commit verification (`resolve_clean_parent_git_commit`)
  - single-pass baseline resolution (`collect_workspace_diff`) across Git parent commits,
    dirty-overlay/non-Git directory trees, archived `workspace.patch` files, and `HEAD`
  - NUL-delimited Git numstat, unified-0 span, and path-union queries (`core.quotePath=false`)
  - `<session>/shared/` reference-archive baseline diffing (`collect_session_shared_diff_lines`)
  - modified-symbol upstream/downstream caller-graph extraction and review tree SHA-256 digests
"""

from __future__ import annotations

import ast
import hashlib
import re
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.sessions.location import read_session_workflow_record
from forersi.workflow_runtimes.knowledge.shared_docs import (
    EPHEMERAL_SHARED_DIRS,
    MESSAGES_DIR_NAME,
    SHARED_DIR_NAME,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import resolve_session_reference_directory
from forersi.workflow_runtimes.workspaces.diff_format import (
    MAX_DIFFABLE_TEXT_BYTES,
    UnifiedDiffFileInfo,
    WorkspaceDiffCollection,
    classify_file_text_line_count,
    diff_two_files_line_counts,
    format_shared_authored_lines,
    format_shared_reference_diff_lines,
    format_workspace_diff_numstat_lines,
    parse_archived_patch_file_deltas,
    parse_unified_diff_line_spans,
    read_file_text_line_count,
)
from forersi.workflow_runtimes.workspaces.provisioning import (
    FINGERPRINT_IGNORED_SUFFIXES,
    FINGERPRINT_SKIPPED_DIRS,
    is_git_working_tree_dirty,
    list_non_ignored_workspace_files,
    resolve_git_head,
    run_git,
)

_REFERENCE_SHARED_ARCHIVE_DIR_NAME = "reference_shared_archive"
_GIT_QUOTE_OFF_FLAGS: tuple[str, ...] = ("-c", "core.quotePath=false")
_NON_PY_SYMBOL_DEF_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:export\s+)?(?:async\s+)?(?:fn|struct|enum|trait|class|interface|def)\s+([A-Za-z_][A-Za-z0-9_]{2,})\b",
    re.MULTILINE,
)

__all__ = [
    "collect_git_ref_file_deltas",
    "collect_git_unified_diff_spans",
    "collect_session_shared_diff_lines",
    "collect_subsystem_caller_graph",
    "collect_workspace_diff",
    "collect_workspace_file_deltas",
    "collect_workspace_numstat_lines",
    "compute_session_tree_review_digest",
    "git_commit_contains_path",
    "list_non_ephemeral_shared_files",
    "resolve_clean_parent_git_commit",
]


# ------------------------------------------------------------------
# Single physical baseline resolver and public workspace diff queries
# ------------------------------------------------------------------


def _collect_patch_diff(
    patch_path: Path,
    baseline_label: str,
) -> WorkspaceDiffCollection:
    parsed = parse_archived_patch_file_deltas(patch_path)
    return WorkspaceDiffCollection(
        source="archived_patch",
        diff_label=baseline_label,
        tracked_or_modified=parsed or (),
        archived_patch_path=patch_path,
        patch_readable=parsed is not None,
    )


def _try_git_diff_collection(
    workspace_path: Path,
    *,
    diff_ref: str,
    diff_label: str,
    is_root_baseline: bool = False,
) -> WorkspaceDiffCollection | None:
    git_deltas = collect_git_ref_file_deltas(workspace_path, diff_ref=diff_ref)
    if git_deltas is None:
        return None
    tracked, untracked = git_deltas
    return WorkspaceDiffCollection(
        source="git_ref",
        diff_label=diff_label,
        clean_git_ref=diff_ref,
        tracked_or_modified=tracked,
        created_or_untracked=untracked,
        is_root_baseline=is_root_baseline,
    )


def collect_workspace_diff(
    workspace_path: Path | None,
    *,
    baseline_workspace_path: Path | None = None,
    baseline_fingerprint: str | None = None,
    archived_patch_path: Path | None = None,
    baseline_label: str = "HEAD",
    root_baseline_skips_patch: bool = False,
) -> WorkspaceDiffCollection:
    """Resolve one authoritative physical baseline for `workspace_path` and collect its deltas.

    Baseline priority:
      1. Missing directory -> archived `workspace.patch` if present, else `source="missing"`.
      2. Root baseline (when `root_baseline_skips_patch=True`) -> Git `HEAD` or plain inventory.
      3. Reachable clean parent Git commit -> `git diff --numstat <sha>` + untracked files.
      4. Distinct `baseline_workspace_path` directory -> exact non-ignored tree diff (accelerated
         via Git path union when both directories share a Git object store).
      5. Archived `workspace.patch` file -> parsed patch deltas.
      6. Fallback Git `HEAD` diff, or plain non-ignored workspace inventory.
    """
    if workspace_path is None or not workspace_path.is_dir():
        if archived_patch_path is not None and archived_patch_path.is_file():
            return _collect_patch_diff(archived_patch_path, baseline_label)
        return WorkspaceDiffCollection(source="missing", diff_label=baseline_label)

    has_git_checkout = (workspace_path / ".git").exists()
    is_root_baseline = (
        baseline_label == "HEAD" and baseline_workspace_path is None and not baseline_fingerprint
    )
    if is_root_baseline and root_baseline_skips_patch:
        if (
            has_git_checkout
            and resolve_git_head(workspace_path) is not None
            and (
                git_diff := _try_git_diff_collection(
                    workspace_path, diff_ref="HEAD", diff_label="HEAD", is_root_baseline=True
                )
            )
        ):
            return git_diff
        return WorkspaceDiffCollection(
            source="plain_inventory", diff_label="HEAD", is_root_baseline=True
        )

    clean_parent_commit = resolve_clean_parent_git_commit(
        workspace_path,
        baseline_workspace_path=baseline_workspace_path,
        baseline_fingerprint=baseline_fingerprint,
    )
    if clean_parent_commit is not None and (
        git_diff := _try_git_diff_collection(
            workspace_path,
            diff_ref=clean_parent_commit,
            diff_label=f"{baseline_label} ({clean_parent_commit[:8]})",
        )
    ):
        return git_diff

    if (
        baseline_workspace_path is not None
        and baseline_workspace_path.is_dir()
        and baseline_workspace_path.resolve() != workspace_path.resolve()
    ):
        modified, deleted_files, created = _collect_workspace_tree_file_deltas(
            baseline_workspace_path, workspace_path
        )
        return WorkspaceDiffCollection(
            source="tree",
            diff_label=baseline_label,
            tracked_or_modified=modified,
            deleted_files=deleted_files,
            created_or_untracked=tuple((rel, add_lines, 0) for rel, add_lines in created),
        )

    if archived_patch_path is not None and archived_patch_path.is_file():
        return _collect_patch_diff(archived_patch_path, baseline_label)

    if (
        has_git_checkout
        and resolve_git_head(workspace_path) is not None
        and (
            git_diff := _try_git_diff_collection(
                workspace_path,
                diff_ref="HEAD",
                diff_label="HEAD",
                is_root_baseline=is_root_baseline,
            )
        )
    ):
        return git_diff

    return WorkspaceDiffCollection(
        source="plain_inventory",
        diff_label=baseline_label,
        is_root_baseline=is_root_baseline,
    )


def collect_workspace_file_deltas(
    workspace_path: Path | None,
    *,
    baseline_workspace_path: Path | None = None,
    baseline_fingerprint: str | None = None,
    archived_patch_path: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return exact `(relative_path, added_lines, deleted_lines)` file deltas against the physical parent baseline."""
    return collect_workspace_diff(
        workspace_path,
        baseline_workspace_path=baseline_workspace_path,
        baseline_fingerprint=baseline_fingerprint,
        archived_patch_path=archived_patch_path,
    ).flat_deltas()


def collect_workspace_numstat_lines(
    workspace_path: Path,
    *,
    max_files: int = 16,
    baseline_workspace_path: Path | None = None,
    baseline_fingerprint: str | None = None,
    archived_patch_path: Path | None = None,
    baseline_label: str = "HEAD",
    include_unchanged_inventory: bool = True,
) -> list[str]:
    """Render per-file `+added/-deleted` workspace diff lines against the physical parent baseline."""
    diff = collect_workspace_diff(
        workspace_path,
        baseline_workspace_path=baseline_workspace_path,
        baseline_fingerprint=baseline_fingerprint,
        archived_patch_path=archived_patch_path,
        baseline_label=baseline_label,
        root_baseline_skips_patch=True,
    )
    needs_inventory = include_unchanged_inventory and (
        diff.source == "plain_inventory"
        or (diff.source in ("git_ref", "tree") and not diff.has_changes)
    )
    inventory_rel_files = _list_workspace_source_files(workspace_path) if needs_inventory else ()
    return format_workspace_diff_numstat_lines(
        workspace_path,
        diff,
        max_files=max_files,
        include_unchanged_inventory=include_unchanged_inventory,
        inventory_rel_files=inventory_rel_files,
    )


# ------------------------------------------------------------------
# Git subprocess queries and non-ignored directory tree diffing
# ------------------------------------------------------------------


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
        candidate_sha = baseline_fingerprint.removeprefix("git:").strip() or None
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
        if (
            run_git(
                workspace_path, ["cat-file", "-e", f"{candidate_sha}^{{commit}}"], timeout=4.0
            ).returncode
            == 0
        ):
            return candidate_sha
    return None


def _run_git_nul_rows(
    workspace_path: Path,
    args: Sequence[str],
    *,
    timeout: float = 4.0,
) -> list[str] | None:
    """Run a NUL-delimited `git` query with `core.quotePath=false`, returning `None` on failure."""
    try:
        proc = run_git(workspace_path, args, git_flags=_GIT_QUOTE_OFF_FLAGS, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return [row for row in proc.stdout.split("\0") if row] if proc.returncode == 0 else None


def collect_git_ref_file_deltas(
    workspace_path: Path,
    *,
    diff_ref: str,
) -> tuple[tuple[tuple[str, int, int], ...], tuple[tuple[str, int, int], ...]] | None:
    """Return `(tracked_deltas, untracked_deltas)` from `git diff --numstat <diff_ref>` + untracked files."""
    numstat_rows = _run_git_nul_rows(
        workspace_path, ["diff", "--no-renames", "--numstat", "-z", diff_ref]
    )
    if numstat_rows is None:
        return None
    tracked: list[tuple[str, int, int]] = []
    for row in numstat_rows:
        parts = row.split("\t", 2)
        if len(parts) == 3:
            added_str, deleted_str, relative_file = parts
            tracked.append(
                (
                    relative_file,
                    int(added_str) if added_str.isdigit() else 0,
                    int(deleted_str) if deleted_str.isdigit() else 0,
                )
            )
    untracked_rows = _run_git_nul_rows(
        workspace_path, ["ls-files", "-z", "--others", "--exclude-standard"]
    )
    untracked = [
        (rel, read_file_text_line_count(workspace_path / rel), 0) for rel in (untracked_rows or ())
    ]
    return tuple(tracked), tuple(untracked)


def collect_git_unified_diff_spans(
    workspace_path: Path,
    *,
    diff_ref: str,
) -> dict[str, UnifiedDiffFileInfo]:
    """Run `git diff --unified=0` against `diff_ref` and parse per-file `Lstart-Lend` spans."""
    with suppress(OSError, subprocess.SubprocessError):
        proc = run_git(
            workspace_path,
            ["diff", "--no-renames", "--unified=0", "--no-color", diff_ref],
            git_flags=_GIT_QUOTE_OFF_FLAGS,
            timeout=4.0,
        )
        if proc.returncode == 0:
            return parse_unified_diff_line_spans(proc.stdout)
    return {}


def git_commit_contains_path(workspace_path: Path, commit_sha: str, rel_posix: str) -> bool:
    """Return True when `commit_sha:rel_posix` exists as an object in `workspace_path`'s Git store."""
    with suppress(OSError, subprocess.SubprocessError):
        return (
            run_git(
                workspace_path, ["cat-file", "-t", f"{commit_sha}:{rel_posix}"], timeout=2.0
            ).returncode
            == 0
        )
    return False


def _collect_git_dirty_and_head_delta_paths(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
) -> set[str] | None:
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
    except (OSError, subprocess.SubprocessError):
        return None

    candidate_paths: set[str] = set()
    if base_head != cand_head:
        between_rows = _run_git_nul_rows(
            candidate_workspace_path,
            ["diff", "--no-renames", "--name-only", "-z", base_head, cand_head],
        )
        if between_rows is None:
            return None
        candidate_paths.update(between_rows)

    for ws in (baseline_workspace_path, candidate_workspace_path):
        dirty_rows = _run_git_nul_rows(ws, ["diff", "--no-renames", "--name-only", "-z", "HEAD"])
        untracked_rows = _run_git_nul_rows(ws, ["ls-files", "-z", "--others", "--exclude-standard"])
        if dirty_rows is None or untracked_rows is None:
            return None
        candidate_paths.update(dirty_rows)
        candidate_paths.update(untracked_rows)
    return candidate_paths


def _is_non_ignored_rel_posix(rel_posix: str) -> bool:
    norm = rel_posix.replace("\\", "/").strip("/")
    if not norm:
        return False
    parts = norm.split("/")
    for directory_part in parts[:-1]:
        if directory_part.lower() in FINGERPRINT_SKIPPED_DIRS or directory_part.endswith(
            ".egg-info"
        ):
            return False
    return Path(parts[-1]).suffix.lower() not in FINGERPRINT_IGNORED_SUFFIXES


def _list_workspace_source_files(workspace_path: Path) -> list[str]:
    return list_non_ignored_workspace_files(
        workspace_path,
        skipped_dirs=FINGERPRINT_SKIPPED_DIRS,
        ignored_suffixes=FINGERPRINT_IGNORED_SUFFIXES,
        skip_egg_info=True,
    )


def _collect_workspace_tree_file_deltas(
    baseline_workspace_path: Path,
    candidate_workspace_path: Path,
) -> tuple[
    tuple[tuple[str, int, int], ...],
    tuple[tuple[str, int], ...],
    tuple[tuple[str, int], ...],
]:
    git_delta_paths = _collect_git_dirty_and_head_delta_paths(
        baseline_workspace_path, candidate_workspace_path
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
        baseline_map = {
            rel: baseline_workspace_path / rel
            for rel in _list_workspace_source_files(baseline_workspace_path)
        }
        candidate_map = {
            rel: candidate_workspace_path / rel
            for rel in _list_workspace_source_files(candidate_workspace_path)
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


# ------------------------------------------------------------------
# `<session>/shared/` reference baseline diffing
# ------------------------------------------------------------------


def list_non_ephemeral_shared_files(shared_root: Path) -> dict[str, Path]:
    """Enumerate non-ephemeral regular files under `shared_root` keyed by relative POSIX path."""
    if not shared_root.is_dir():
        return {}
    skipped_dirs = EPHEMERAL_SHARED_DIRS | FINGERPRINT_SKIPPED_DIRS | frozenset({MESSAGES_DIR_NAME})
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
            if name.startswith(".") or name.endswith(".lock") or entry.is_symlink():
                continue
            if entry.is_dir():
                if name.lower() not in skipped_dirs and not name.endswith(".egg-info"):
                    stack.append(entry)
            elif entry.is_file() and entry.suffix.lower() not in FINGERPRINT_IGNORED_SUFFIXES:
                discovered[entry.relative_to(shared_root).as_posix()] = entry
    return discovered


def _resolve_reference_shared_baseline(session_dir: Path) -> tuple[str, Path] | None:
    session_record = read_session_workflow_record(session_dir)
    raw_refs = session_record.get("references") if isinstance(session_record, Mapping) else None
    reference_list = (
        [ref.strip() for ref in raw_refs if isinstance(ref, str) and ref.strip()]
        if isinstance(raw_refs, list)
        else []
    )
    archive_root = (
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / _REFERENCE_SHARED_ARCHIVE_DIR_NAME
    )
    if archive_root.is_dir():
        for ref in reference_list:
            leaf = Path(ref.replace("\\", "/").rstrip("/")).name
            if (cand := archive_root / leaf).is_dir():
                return leaf, cand
        with suppress(OSError):
            subdirs = sorted(
                (e for e in archive_root.iterdir() if e.is_dir() and not e.name.startswith(".")),
                key=lambda e: e.name,
            )
            if subdirs:
                return subdirs[0].name, subdirs[0]

    for ref in reference_list:
        ref_session_dir = resolve_session_reference_directory(session_dir.parent, ref)
        if (
            ref_session_dir is not None
            and ref_session_dir != session_dir.resolve()
            and (ref_shared := ref_session_dir / SHARED_DIR_NAME).is_dir()
        ):
            return ref_session_dir.name, ref_shared
    return None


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
    if (
        (shared_dir / ".git").exists()
        and resolve_git_head(shared_dir) is not None
        and (
            git_diff := _try_git_diff_collection(
                shared_dir, diff_ref="HEAD", diff_label="shared-HEAD"
            )
        )
        is not None
    ):
        inv_files = _list_workspace_source_files(shared_dir) if not git_diff.has_changes else ()
        return format_workspace_diff_numstat_lines(
            shared_dir,
            git_diff,
            max_files=max_files,
            include_unchanged_inventory=True,
            inventory_rel_files=inv_files,
        )

    current_files = list_non_ephemeral_shared_files(shared_dir)
    if (reference_baseline := _resolve_reference_shared_baseline(session_dir)) is not None:
        reference_label, baseline_shared_dir = reference_baseline
        baseline_files = list_non_ephemeral_shared_files(baseline_shared_dir)
        unchanged_count = total_added = total_deleted = changed_total = 0
        changed_summaries: list[str] = []

        for rel_posix in sorted(set(baseline_files) | set(current_files)):
            base_file, cur_file = baseline_files.get(rel_posix), current_files.get(rel_posix)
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

        return format_shared_reference_diff_lines(
            reference_label,
            changed_summaries=changed_summaries,
            changed_total=changed_total,
            unchanged_count=unchanged_count,
            total_added=total_added,
            total_deleted=total_deleted,
        )

    if not current_files:
        return []
    authored_entries: list[tuple[bool, int, str]] = []
    total_authored_lines = 0
    for rel_posix, file_path in current_files.items():
        line_count, is_binary = classify_file_text_line_count(file_path)
        total_authored_lines += line_count
        authored_entries.append((is_binary, line_count, rel_posix))
    return format_shared_authored_lines(
        authored_entries,
        total_authored_lines=total_authored_lines,
        max_files=max_files,
    )


# ------------------------------------------------------------------
# Subsystem caller-graph extraction and review tree digesting
# ------------------------------------------------------------------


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
    rel_list = _list_workspace_source_files(root)
    if not rel_list:
        return {"upstream_dependencies": (), "downstream_callers": ()}
    all_files = {rel_posix: root / rel_posix for rel_posix in rel_list}

    module_stem_to_rel: dict[str, str] = {}
    dotted_to_rel: dict[str, str] = {}
    for rel_posix in all_files:
        if Path(rel_posix).suffix.lower() == ".py":
            parts = [p for p in rel_posix.removesuffix(".py").split("/") if p and p != "__init__"]
            if parts:
                dotted_to_rel[".".join(parts)] = rel_posix
                if parts[0] == "src" and len(parts) > 1:
                    dotted_to_rel[".".join(parts[1:])] = rel_posix
                module_stem_to_rel.setdefault(parts[-1], rel_posix)

    touched_set = {str(p).replace("\\", "/").strip("/") for p in touched_relative_paths if p}
    defined_symbols: list[tuple[str, str]] = []
    seen_symbols: set[str] = set()
    upstream_deps: list[str] = []

    def _record_upstream(target_rel: str | None) -> None:
        if target_rel and target_rel not in touched_set and target_rel not in upstream_deps:
            upstream_deps.append(target_rel)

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
                    if isinstance(sub, ast.ImportFrom) and sub.module:
                        _record_upstream(
                            dotted_to_rel.get(sub.module)
                            or module_stem_to_rel.get(sub.module.rsplit(".", 1)[-1])
                        )
                    elif isinstance(sub, ast.Import):
                        for alias in sub.names:
                            _record_upstream(dotted_to_rel.get(alias.name))
        else:
            for match in _NON_PY_SYMBOL_DEF_RE.finditer(source_text):
                sym = match.group(1)
                if sym not in seen_symbols:
                    seen_symbols.add(sym)
                    defined_symbols.append((sym, rel_posix))

    selected_symbols = defined_symbols[:max_symbols]
    if not selected_symbols:
        return {"upstream_dependencies": tuple(upstream_deps[:6]), "downstream_callers": ()}

    symbol_patterns = {sym: re.compile(rf"\b{re.escape(sym)}\b") for sym, _ in selected_symbols}
    callers_by_symbol: dict[str, list[str]] = {sym: [] for sym, _ in selected_symbols}

    scanned = 0
    for rel_posix, candidate_file in sorted(all_files.items()):
        if scanned >= 600:
            break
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
    return {"upstream_dependencies": tuple(upstream_deps[:6]), "downstream_callers": downstream}


def _digest_file_entry(file_path: Path) -> str | None:
    with suppress(OSError):
        st = file_path.stat()
        if st.st_size <= MAX_DIFFABLE_TEXT_BYTES:
            return hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
        return f"size:{st.st_size}:mtime:{st.st_mtime_ns}"
    return None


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
        for rel_posix in sorted(_list_workspace_source_files(ws_root)):
            if (digest := _digest_file_entry(ws_root / rel_posix)) is not None:
                file_digests[f"ws:{rel_posix}"] = digest

    shared_root = resolved_session / SHARED_DIR_NAME
    for rel_posix, file_path in sorted(list_non_ephemeral_shared_files(shared_root).items()):
        if (digest := _digest_file_entry(file_path)) is not None:
            file_digests[f"shared:{rel_posix}"] = digest

    overall_hasher = hashlib.sha256()
    for key, val in sorted(file_digests.items()):
        overall_hasher.update(f"{key}={val}\n".encode())
    return overall_hasher.hexdigest()[:16], file_digests
